//! Namespace-required native Spark load; execution views exist only after Done.
use crate::shared::memory::Tag;
use super::{ExpertLayer, ExpertWeights, NativeExpertServiceConfig, SparkAdmissionBudget};
use crate::shared::{experts::layer::ExpertLoadBudget, memory::{device::Device,
    push_consumer, push_initialize, push_native::RankPlan,
    weight_arena::ExpectedCoverage}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{NativeLibrary, push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES}};
use cuteafd_loader_placement::{OfficialV41Catalog, push_load::JoinArgs, push_load::PushClient};
use cuteafd_transport::worker_selection::push::{self, Offer};
use std::{net::TcpStream, os::fd::AsRawFd, rc::Rc};

pub(super) fn load<'a>(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig, resident: usize, admitted: &SparkAdmissionBudget,
    stream: &mut TcpStream)
    -> Result<Option<Vec<ExpertWeights<'a>>>> {
    let Some(((plan, expected, selections, budgets), credentials)) = super::push::plan_offer(&config.snapshot, stream, |root, host| {
        let selections = config.resident_layers(catalog.routed_experts().layers)?.into_iter()
            .map(|layer| config.selection(layer)).collect::<Result<Vec<_>>>()?;
        let mut slices = Vec::new();
        let mut budgets = Vec::new();
        for &selection in &selections {
            let info = selection.select_info(library, config.compiled_capacity()?, catalog.nvfp4().is_some())?;
            let budget = ExpertWeights::plan(library, catalog, selection)?;
            slices.push(cuteafd_core::SparkSlice { unit_map: None, layer: selection.layer() as u32,
                first: u32::try_from(selection.native_shard()?.first)?, width: info.logical_intermediate,
                stored_width: info.kernel_intermediate, tiers: vec![], projection_counts: vec![] });
            budgets.push(budget);
        }
        let plan = RankPlan::new(catalog, &slices, config.world, config.rank, resident)?;
        let checked = plan.checked(catalog, &root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
            "native push source is not a SparkNest shard");
        let expected = ExpectedCoverage::from_plan(&checked, u32::try_from(config.rank)?)?;
        drop(checked);
        let headroom = super::spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
        let peak = load_peak(plan.layout.bytes(), plan.scratch, plan.host_scratch, expected.heap_bytes(), headroom)?;
        let live = super::push::live_load_peak(config.rank, peak, admitted.serve_peak_for(plan.layout.bytes(), headroom)?,
            config.device_budget, expected.heap_bytes())?;
        let available = super::push::admit(library, config.rank, admitted, plan.layout.bytes(), headroom, live)?;
        let offer = Offer { rank: config.rank, host: host.into(), arena_bytes: plan.logical_bytes(),
            placement: plan.placement.clone() };
        tracing::info!(rank = config.rank, resident_bytes = resident, transform_bytes = plan.scratch,
            available_bytes = available, coverage_bytes = expected.heap_bytes(), host_scratch_bytes = plan.host_scratch, load_peak_bytes = peak, "Spark native planes push admitted");
        Ok(((plan, expected, selections, budgets), offer))
    })? else { return Ok(None); };
    super::push::required_receive(receive(library, plan, expected, &selections, &budgets, config.rank,
        &PushClient::default(), stream, credentials))
}

/// The push load transient plus the device transform scratch that coexists
/// with the delivered arena until initialization finishes.
fn load_peak(resident: usize, scratch: usize, host: usize, coverage: usize, headroom: usize) -> Result<usize> {
    super::push::load_peak(resident, host, host, headroom)?
        .checked_add(scratch).and_then(|bytes| bytes.checked_add(coverage)).context("native receiver peak overflow")
}

fn receive<'a>(library: &'a NativeLibrary, plan: RankPlan,
    expected: ExpectedCoverage,
    selections: &[ExpertLayer], budgets: &[ExpertLoadBudget], rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials)
    -> Result<Option<Vec<ExpertWeights<'a>>>> {
    let cuteafd_loader_placement::push_load::Credentials { group, token, rank: member } = credentials;
    let device = Device { library, id: library.cuda_get_device()? };
    tracing::info!(group, rank = rank_id, "Spark native planes push rank joining load group");
    let joined = (|| -> Result<_> {
        let arena = plan.scales.destination(device, plan.layout.clone(), expected)?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let rank = client.join(JoinArgs { group, token, rank: member,
            ring_fd: ring.fd().as_raw_fd(), slots: u32::try_from(ring.slots())?,
            slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)| {
        let delivered = push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?;
        let initializers = plan.layers.iter().enumerate().map(|(region, layer)|
            push_initialize::Layer::Native { region, layout: &layer.planes, scalars: layer.scalars.clone() })
            .collect::<Vec<_>>();
        let ready = Rc::new(push_initialize::initialize(delivered, &initializers, None, plan.scratch)?);
        ensure!(selections.len() == plan.layers.len() && budgets.len() == selections.len(),
            "native push publication layer count differs");
        plan.layers.iter().zip(selections).zip(budgets).enumerate()
            .map(|(region, ((layer, &selection), &budget))|
                ExpertWeights::from_push(library, ready.clone(), region, selection, &layer.planes, budget))
            .collect::<Result<Vec<_>>>()
    });
    if let Err(error) = &candidate {
        tracing::warn!(group, rank = rank_id, error = %super::push::candidate_diagnostic(error), "Spark native planes push candidate rejected");
    }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        let weights = candidate?;
        tracing::info!(group, rank = rank_id, layers = weights.len(),
            "Spark native planes push committed; publishing ready rank arena");
        return Ok(Some(weights));
    }
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream).context("native planes push failure drain barrier")?;
    Ok(None)
}

#[cfg(test)]
#[path = "push_native/tests.rs"]
mod tests;
