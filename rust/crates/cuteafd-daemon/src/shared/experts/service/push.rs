//! Namespace-required EXL3 startup transaction; GPU owners stay on the worker thread.
#[cfg(test)]
mod tests;
use crate::shared::memory::Tag;
use super::{LoadPath, NativeExpertServiceConfig, SparkAdmissionBudget};
use crate::shared::{experts::{exl3::Exl3Weights, layer::ExpertLoadBudget}, memory::{
    device::Device, push_consumer, push_exl3::RankPlan, push_initialize,
    weight_arena::{ExpectedCoverage, LoadingArena},
}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{push_ring::{RegisteredRing, DEFAULT_SLOT_BYTES, DEFAULT_SLOTS}, NativeLibrary};
use cuteafd_loader::{push_load::{JoinArgs, PushClient}, OfficialV41Catalog};
use cuteafd_transport::worker_selection::push::{self, Offer};
use std::{net::TcpStream, os::fd::AsRawFd, rc::Rc};

pub(super) fn load<'a>(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig, layers: &[usize], budgets: &[ExpertLoadBudget],
    resident: usize, admitted: &SparkAdmissionBudget, stream: &mut TcpStream)
    -> Result<Option<Vec<Exl3Weights<'a>>>> {
    let Some(((plan, checked), credentials)) = plan_offer(&config.snapshot, stream, |root, host| {
        let plan = RankPlan::new(catalog, layers, config.world, config.rank, resident)?;
        let checked = plan.checked(catalog, &root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file| cuteafd_loader::push_load::is_push_shard(&root.join(file))),
            "push source is not a SparkNest shard");
        let host_budget = budgets.iter().map(|b| b.read_scratch_bytes).max().unwrap_or(0);
        let headroom = super::spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
        let pack_scratch = plan.residencies.iter().map(|r| r.packing_scratch_bytes()).max().unwrap_or(0);
        // Startup packing finishes and frees the one projection scratch before
        // executing any runtime waves, so it shares the admitted runtime headroom.
        ensure!(pack_scratch <= headroom, "Ergo packed transform exceeds admitted startup headroom");
        let peak = load_peak(plan.layout.bytes(), plan.validation.bytes(), host_budget, headroom)?;
        let available = admit(library, config.rank, admitted, plan.layout.bytes(), headroom, peak)?;
        tracing::info!(rank = config.rank, resident_bytes = plan.layout.bytes(),
            ring_bytes = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES, validation_bytes = plan.validation.bytes(),
            headroom_bytes = headroom, load_peak_bytes = peak, available_bytes = available,
            "Spark push admitted independent ring and validation host memory");
        let offer = Offer { rank: config.rank, host: host.into(), arena_bytes: plan.layout.logical_bytes() as u64,
            placement: plan.placement.clone() };
        Ok(((plan, checked), offer))
    })? else { return Ok(None); };
    required_receive(receive(library, plan, &checked, budgets, config.rank, &PushClient::default(), stream, credentials))
}

#[derive(Debug, thiserror::Error)]
#[error("Spark {phase} panicked: {message}")]
pub(super) struct StartupPanic {
    phase: &'static str,
    message: String,
}

pub(super) fn catch_startup<T>(phase: &'static str, work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|payload| {
        let message = payload.downcast_ref::<String>().cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|value| (*value).to_owned()))
            .unwrap_or_else(|| "non-string panic payload".into());
        Err(StartupPanic { phase, message }.into())
    })
}

/// Decline before returning a startup error, so other ranks leave Begin cleanly.
/// No allocation occurs for snapshots outside a SparkNest namespace.
pub(super) fn plan_offer<T>(snapshot: &std::path::Path, stream: &mut TcpStream,
    plan: impl FnOnce(&std::path::Path, &str) -> Result<(T, Offer)>)
    -> Result<Option<(T, cuteafd_loader::push_load::Credentials)>> {
    plan_offer_namespace(snapshot, stream, cuteafd_loader::push_load::namespace(snapshot), plan)
}

fn plan_offer_namespace<T>(snapshot: &std::path::Path, stream: &mut TcpStream,
    namespace: std::io::Result<(std::path::PathBuf, String)>,
    plan: impl FnOnce(&std::path::Path, &str) -> Result<(T, Offer)>)
    -> Result<Option<(T, cuteafd_loader::push_load::Credentials)>> {
    use crate::shared::experts::rtx::push::{PushPolicy, PushStartupError};
    let planned = catch_startup("push planning", || -> Result<_> {
        match namespace {
            Ok((root, host)) => PushPolicy::Required.plan(|| plan(&root, &host)).map_err(Into::into),
            Err(error) => {
                PushPolicy::from_namespace(snapshot, Err(error))?;
                Ok(None)
            }
        }
    });
    let offer = match &planned {
        Ok(Some((_, offer))) => Ok(offer.clone()),
        Ok(None) => Err("snapshot is not a SparkNest namespace".into()),
        Err(error) => Err(format!("{error:#}")),
    };
    let begin = push::offer_with(stream, offer).map_err(PushStartupError::Delivery)?;
    let Some((planned, _)) = planned? else { return Ok(None); };
    match begin {
        push::Begin::Join(credentials) => Ok(Some((planned, credentials))),
        push::Begin::Declined(cause) => Err(PushStartupError::Uncommitted(Some(cause)).into()),
    }
}

/// Receive routines return only after the whole group commits or drains.
pub(super) fn required_receive<T>(received: Result<Option<T>>) -> Result<Option<T>> {
    crate::shared::experts::rtx::push::PushPolicy::Required.committed(received).map_err(Into::into)
}

// Push and mount are alternative loaders. Charge the actual push transient,
// not the mount loader's pinned staging, against the unified host/device pool.
pub(super) fn load_peak(resident: usize, validation: usize, validation_budget: usize,
    headroom: usize) -> Result<usize> {
    ensure!(validation <= validation_budget,
        "push validation needs {validation} bytes but only {validation_budget} bytes of read scratch are admitted");
    DEFAULT_SLOTS.checked_mul(DEFAULT_SLOT_BYTES)
        .and_then(|ring| resident.checked_add(ring))
        .and_then(|bytes| bytes.checked_add(validation))
        .and_then(|bytes| bytes.checked_add(headroom))
        .context("Spark push load peak overflow")
}

/// Push-path worker admission, run while planning the offer so a refusal
/// declines the group before any rank allocates. The serve peak is the
/// mount path's serving owners over the arena this push lands.
pub(super) fn admit(library: &NativeLibrary, rank: usize, admitted: &SparkAdmissionBudget,
    resident: usize, headroom: usize, load_peak: usize) -> Result<usize> {
    super::admit_worker_peak(library, rank, LoadPath::Push, load_peak,
        admitted.serve_peak_for(resident, headroom)?)
}

/// Join a SparkNest host-arena push pass (e.g. Remote Engram into a Spark `ThpHostArena`),
/// verify complete disjoint coverage, and honor the whole-group commit/drain barrier (Decision #163).
///
/// Works identically for empty-selection ranks (`expected.bytes() == 0`), returning
/// `Ok(Some(DeliveredHostArena))` with `delivered_bytes == 0` once the group commits.
#[allow(dead_code)]
pub(crate) fn receive_host_arena(
    library: &NativeLibrary,
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    expected: ExpectedCoverage,
    rank_id: usize,
    client: &PushClient,
    stream: &mut TcpStream,
    credentials: cuteafd_loader::push_load::Credentials,
) -> Result<Option<crate::shared::memory::push_host_arena::DeliveredHostArena>> {
    receive_host_arena_with_ring(
        library,
        backing,
        expected,
        rank_id,
        client,
        stream,
        credentials,
        DEFAULT_SLOTS,
        DEFAULT_SLOT_BYTES,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn receive_host_arena_with_ring(
    library: &NativeLibrary,
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    expected: ExpectedCoverage,
    rank_id: usize,
    client: &PushClient,
    stream: &mut TcpStream,
    credentials: cuteafd_loader::push_load::Credentials,
    slots: usize,
    slot_bytes: usize,
) -> Result<Option<crate::shared::memory::push_host_arena::DeliveredHostArena>> {
    use crate::shared::memory::push_host_arena::HostArenaPushDestination;
    let cuteafd_loader::push_load::Credentials {
        group,
        token,
        rank: member,
    } = credentials;
    let device = Device {
        library,
        id: library.cuda_get_device()?,
    };
    let joined = (|| -> Result<_> {
        let destination = HostArenaPushDestination::new(device, backing, expected)?;
        let ring = RegisteredRing::new(
            library,
            slots,
            slot_bytes,
            Tag::staging("remote-arena/engram-push-ring"),
        )?;
        let rank = client.join(JoinArgs {
            group,
            token,
            rank: member,
            ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?,
            slot_bytes: u32::try_from(ring.slot_bytes())?,
        })?;
        Ok((destination, ring, rank))
    })();
    push::joined_with(
        stream,
        joined
            .as_ref()
            .map(|_| ())
            .map_err(|error| format!("{error:#}")),
    )?;
    let candidate = joined.and_then(|(destination, ring, rank)| {
        push_consumer::consume(device, destination, ring, rank, slots)
    });
    if let Err(error) = &candidate {
        tracing::warn!(
            group,
            rank = rank_id,
            %error,
            "Spark host-arena push candidate rejected"
        );
    }
    if push::completed_with(
        stream,
        candidate
            .as_ref()
            .map(|_| ())
            .map_err(|error| format!("{error:#}")),
    )? {
        return Ok(Some(candidate?));
    }
    drop(candidate);
    ensure!(
        !library.is_quarantined_after_failed_drain(),
        "failed push drain prevents safe startup cleanup"
    );
    push::drained(stream)?;
    Ok(None)
}

/// Join, verify delivery coverage, build unpublished owners and wait for group commit.
pub(super) fn receive_arena<'a,T>(library: &'a NativeLibrary,
    layout: crate::shared::memory::weight_arena::ArenaLayout,
    checked: &cuteafd_loader::push_load::builder::CheckedPlan, rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
    tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    initialize: impl FnOnce(crate::shared::memory::weight_arena::DeliveredArena<'a>) -> Result<T>,
) -> Result<Option<T>> {
    let expected=ExpectedCoverage::from_plan(checked,u32::try_from(rank_id)?)?;
    receive_covered_arena(library,layout,expected,rank_id,client,stream,credentials,tag,initialize)
}

pub(super) fn receive_covered_arena<'a,T>(library: &'a NativeLibrary,
    layout: crate::shared::memory::weight_arena::ArenaLayout,
    expected: ExpectedCoverage, rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
    tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    initialize: impl FnOnce(crate::shared::memory::weight_arena::DeliveredArena<'a>) -> Result<T>,
) -> Result<Option<T>> {
    let cuteafd_loader::push_load::Credentials { group, token, rank: member } = credentials;
    let device = Device { library, id: library.cuda_get_device()? };
    let joined = (|| -> Result<_> {
        let arena = LoadingArena::new(device, layout, expected, tag)?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let rank = client.join(JoinArgs { group, token, rank: member, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)|
        initialize(push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?));
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, %error, "Spark push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        return Ok(Some(candidate?));
    }
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream)?;
    Ok(None)
}

fn receive<'a>(library: &'a NativeLibrary, plan: RankPlan,
    checked: &cuteafd_loader::push_load::builder::CheckedPlan, budgets: &[ExpertLoadBudget],
    rank_id: usize, client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
) -> Result<Option<Vec<Exl3Weights<'a>>>> {
    let cuteafd_loader::push_load::Credentials { group, token, rank: member } = credentials;
    tracing::info!(group, rank = rank_id, "Spark push rank joining load group");
    let device = Device { library, id: library.cuda_get_device()? };
    let joined = (|| -> Result<_> {
        let expected = ExpectedCoverage::from_plan(checked, u32::try_from(rank_id)?)?;
        let arena = LoadingArena::new(device, plan.layout.clone(), expected, cuteafd_core::memory_layout::ArenaTag::experts("experts/spark-exl3-push"))?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let rank = client.join(JoinArgs { group, token,
            rank: member, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)| {
        let delivered = push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?;
        let initialize = plan.residencies.iter().enumerate().map(|(region, residency)|
            push_initialize::Layer::Exl3 { region, residency }).collect::<Vec<_>>();
        let pack_scratch = plan.residencies.iter().map(|r| r.packing_scratch_bytes()).max().unwrap_or(0);
        let ready = Rc::new(push_initialize::initialize(delivered, &initialize, Some(&plan.validation), pack_scratch)?);
        plan.residencies.into_iter().zip(budgets).enumerate().map(|(region, (layout, &budget))|
            Exl3Weights::from_push(ready.clone(), region, layout, budget)).collect::<Result<Vec<_>>>()
    });
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, %error, "Spark push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        let weights = candidate?;
        tracing::info!(group, rank = rank_id, layers = weights.len(), "Spark EXL3 push committed; publishing ready rank arena");
        return Ok(Some(weights));
    }
    // Drop every rank-arena reference before the drained acknowledgment. The
    // coordinator releases failed startup only after all ranks cross this barrier.
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream)?;
    tracing::info!(group, rank = rank_id, "whole Spark push group discarded before startup failure");
    Ok(None)
}
