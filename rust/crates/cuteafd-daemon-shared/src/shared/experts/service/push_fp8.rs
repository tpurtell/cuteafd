//! Namespace-required FP8-family Spark startup transaction.
#[cfg(test)]
#[path = "push_fp8/tests.rs"]
mod tests;
use crate::shared::memory::Tag;
use super::{modules::Fp8Group, NativeExpertServiceConfig, SparkAdmissionBudget};
use crate::shared::{
    experts::fp8::Fp8Layer,
    memory::{
        device::Device,
        push_consumer,
        push_fp8::RankPlan,
        push_initialize,
        weight_arena::{ExpectedCoverage, LoadingArena},
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES},
    NativeLibrary,
};
use cuteafd_loader_placement::{push_load::JoinArgs, push_load::PushClient, OfficialV41Catalog};
use cuteafd_transport::worker_selection::push::{self, Offer};
use std::{net::TcpStream, os::fd::AsRawFd, rc::Rc};
use cuteafd_core::memory_layout::ArenaTag;

pub(super) fn load<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig,
    groups: &[Fp8Group],
    resident: usize,
    read_scratch: usize,
    admitted: &SparkAdmissionBudget,
    stream: &mut TcpStream,
) -> Result<Option<Vec<Fp8Layer<'a>>>> {
    let mut layers = groups.iter()
        .flat_map(|group| group.layers.iter().map(|&layer| (layer, group.slicing)))
        .collect::<Vec<_>>();
    layers.sort_unstable_by_key(|&(layer, _)| layer);
    load_layers(library, catalog, config, &layers, resident, read_scratch, admitted, stream)
}

/// Native expert push is independent of the selected execution package.
/// The exact layer/slice descriptors, not a code module, own the arena.
/// `read_scratch` is the host read scratch the caller admitted for mount; the
/// post-Done validation scratch replaces it and must fit within it.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_layers<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig,
    layers: &[(usize, cuteafd_loader_placement::formats::fp8_experts::Slicing)],
    resident: usize,
    read_scratch: usize,
    admitted: &SparkAdmissionBudget,
    stream: &mut TcpStream,
) -> Result<Option<Vec<Fp8Layer<'a>>>> {
    let Some(((plan, expected), credentials)) = super::push::plan_offer(&config.snapshot, stream, |root, host| {
        let plan = RankPlan::new(catalog, layers, config.world, config.rank, resident)?;
        let checked = plan.checked(catalog, &root, config.world, config.rank)?;
        ensure!(
            checked
                .plan
                .files
                .iter()
                .all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
            "native push source is not a SparkNest shard"
        );
        // Execution scratch is allocated only after the weight transaction completes.
        let headroom = super::spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
        ensure!(plan.host_scratch <= read_scratch, "push validation needs {} bytes but only {read_scratch} bytes of read scratch are admitted",
            plan.host_scratch);
        let expected = ExpectedCoverage::from_plan(&checked, u32::try_from(config.rank)?)?;
        let peak = plan.layout.bytes().checked_add(plan.spark_receiver_bytes(&expected)?).and_then(|bytes| bytes.checked_add(headroom))
            .context("Spark push load peak overflow")?;
        // The configured budget first, then what is free now. The coverage list is already resident in the live sample.
        super::check_worker_peaks(config.rank, super::LoadPath::Push, peak, admitted.serve_peak_for(plan.layout.bytes(), headroom)?, config.device_budget)?;
        let available = super::push::admit(library, config.rank, admitted, plan.layout.bytes(), headroom, peak - expected.heap_bytes())?;
        tracing::info!(
            rank = config.rank,
            resident_bytes = plan.layout.bytes(),
            ring_bytes = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES,
            coverage_bytes = expected.heap_bytes(),
            validation_bytes = plan.host_scratch,
            read_scratch_bytes = read_scratch,
            headroom_bytes = headroom,
            load_peak_bytes = peak,
            available_bytes = available,
            "Spark native push admitted"
        );
        let offer = Offer {
            rank: config.rank,
            host: host.into(),
            arena_bytes: plan.layout.logical_bytes() as u64,
            placement: plan.placement.clone(),
        };
        Ok(((plan, expected), offer))
    })? else { return Ok(None); };
    super::push::required_receive(receive(library, plan, expected, config.rank,
        &PushClient::default(), stream, credentials))
}

fn receive<'a>(
    library: &'a NativeLibrary,
    plan: RankPlan,
    expected: ExpectedCoverage,
    rank_id: usize,
    client: &PushClient,
    stream: &mut TcpStream,
    credentials: cuteafd_loader_placement::push_load::Credentials,
) -> Result<Option<Vec<Fp8Layer<'a>>>> {
    let cuteafd_loader_placement::push_load::Credentials { group, token, rank: member } = credentials;
    let device = Device {
        library,
        id: library.cuda_get_device()?,
    };
    tracing::info!(
        group,
        rank = rank_id,
        "Spark native push rank joining load group"
    );
    let joined = (|| -> Result<_> {
        let started = std::time::Instant::now();
        let arena = LoadingArena::new(device, plan.arena_layout(device.id)?, expected, ArenaTag::experts("experts/spark-fp8"))?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let allocated = started.elapsed();
        let rank = client.join(JoinArgs {
            group,
            token,
            rank: member,
            ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?,
            slot_bytes: u32::try_from(ring.slot_bytes())?,
        })?;
        tracing::info!(group, rank = rank_id, arena_ms = allocated.as_millis() as u64,
            join_ms = (started.elapsed() - allocated).as_millis() as u64, "Spark native push rank joined");
        Ok((arena, ring, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)| {
        let delivered = push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?;
        let initializers = plan
            .layers
            .iter()
            .map(|layer| &layer.initialize)
            .collect::<Vec<_>>();
        // Move descriptors only after consuming all fragments; no view exists before Done.
        let initializers = initializers
            .into_iter()
            .map(|layer| match layer {
                push_initialize::Layer::Fp8 {
                    widen,
                    scalars,
                    scalar_convention,
                    inputs,
                    expand,
                } => push_initialize::Layer::Fp8 {
                    widen: widen.clone(),
                    scalars: scalars.clone(),
                    scalar_convention: *scalar_convention,
                    inputs: inputs.clone(),
                    expand: expand.clone(),
                },
                _ => unreachable!("native rank contains non-native initializer"),
            })
            .collect::<Vec<_>>();
        let ready = Rc::new(push_initialize::initialize(
            delivered,
            &initializers,
            None,
            0,
        )?);
        plan.layers
            .iter()
            .enumerate()
            .map(|(region, layer)| {
                Fp8Layer::from_push(
                    ready.clone(),
                    region,
                    layer,
                    plan.layout.region(region)?.start,
                )
            })
            .collect::<Result<Vec<_>>>()
    });
    if let Err(error) = &candidate {
        tracing::warn!(group, rank = rank_id, error = %super::push::candidate_diagnostic(error), "Spark native push candidate rejected");
    }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        let layers = candidate?;
        tracing::info!(
            group,
            rank = rank_id,
            layers = layers.len(),
            "Spark native push committed; publishing ready rank arena"
        );
        return Ok(Some(layers));
    }
    drop(candidate);
    ensure!(
        !library.is_quarantined_after_failed_drain(),
        "failed push drain prevents safe startup cleanup"
    );
    push::drained(stream).context("native push fallback drain barrier")?;
    Ok(None)
}
