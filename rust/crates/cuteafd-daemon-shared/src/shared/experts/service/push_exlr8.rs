//! Namespace-required EXLR8 transaction; no execution view exists before Done.
#[cfg(test)]
#[path = "push_exlr8/tests.rs"]
mod tests;
use super::{NativeExpertServiceConfig, SparkAdmissionBudget};
use crate::shared::{experts::{exlr8::Exlr8Weights, layer::ExpertLoadBudget}, memory::{
    push_exlr8::RankPlan, push_initialize,
}};
use anyhow::{ensure, Result};
use cuteafd_ffi::NativeLibrary;
#[cfg(test)]
use cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES;
use cuteafd_loader::{plan::exlr8::residency::Residency, push_load::PushClient};
use cuteafd_transport::worker_selection::push::Offer;
use std::{net::TcpStream, rc::Rc};
use cuteafd_core::memory_layout::ArenaTag;

#[allow(clippy::too_many_arguments)]
pub(super) fn load<'a>(library: &'a NativeLibrary, config: &NativeExpertServiceConfig,
    residencies: &[Residency], budgets: &[ExpertLoadBudget], resident: usize,
    workspace: usize, retained_host: usize, descriptors: usize, admitted: &SparkAdmissionBudget,
    stream: &mut TcpStream,
) -> Result<Option<Vec<Exlr8Weights<'a>>>> {
    let Some(((plan, checked), credentials)) = super::push::plan_offer(&config.snapshot, stream, |root, host| {
        let plan = RankPlan::from_residencies(&config.snapshot, residencies.to_vec(), resident)?;
        let checked = plan.checked(&config.snapshot, &root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file|
            cuteafd_loader::push_load::is_push_shard(&root.join(file))), "EXLR8 push source is not a SparkNest shard");
        // Original plans stay alive until the group commits or drains.
        let headroom = super::spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
        let extra = workspace.checked_add(retained_host.checked_mul(2).ok_or_else(||
            anyhow::anyhow!("EXLR8 retained host overflow"))?)
            .and_then(|n| n.checked_add(descriptors))
            .and_then(|n| n.checked_add(headroom))
            .ok_or_else(|| anyhow::anyhow!("EXLR8 push headroom overflow"))?;
        let peak = super::push::load_peak(plan.layout.bytes(), 0, 0, extra)?;
        super::push::admit(library, config.rank, admitted, plan.layout.bytes(), headroom, peak)?;
        tracing::info!(rank = config.rank, resident_bytes = plan.layout.bytes(),
            load_peak_bytes = peak, "Spark EXLR8 push admitted");
        let offer = Offer { rank: config.rank, host: host.into(), arena_bytes: plan.layout.logical_bytes() as u64,
            placement: plan.placement.clone() };
        Ok(((plan, checked), offer))
    })? else { return Ok(None); };
    super::push::required_receive(receive(library, plan, &checked, budgets, config.rank,
        &PushClient::default(), stream, credentials))
}

fn receive<'a>(library: &'a NativeLibrary, plan: RankPlan,
    checked: &cuteafd_loader::push_load::builder::CheckedPlan, budgets: &[ExpertLoadBudget],
    rank_id: usize, client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
) -> Result<Option<Vec<Exlr8Weights<'a>>>> {
    super::push::receive_arena(library,plan.layout.clone(),checked,rank_id,client,stream,credentials,
        ArenaTag::experts("experts/spark-exlr8"), |delivered| {
        let initializers = plan.residencies.iter().enumerate().map(|(region, residency)|
            push_initialize::Layer::Exlr8 { region, residency }).collect::<Vec<_>>();
        let ready = Rc::new(push_initialize::initialize(delivered, &initializers, None, 0)?);
        plan.residencies.into_iter().zip(budgets).enumerate().map(|(region, (layout, &budget))|
            Exlr8Weights::from_push(ready.clone(), region, layout, budget)).collect::<Result<Vec<_>>>()
    })
}
