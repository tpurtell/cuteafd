//! Qwen4 MoE Spark ranks of a push group. Each rank's unit-major arena is planned from the
//! model geometry and delivered from the same source windows the direct mount reads; only
//! the first_unit lookups are generated on the receiving rank.
use super::weight_arena::ArenaLayout;
use anyhow::{ensure, Context, Result};
use cuteafd_loader::families::qwen4::Qwen4Config;
use cuteafd_loader::placement::families::qwen4::moe_experts::{mount::ExpertSources, ExpertArena, ExpertHome};
use cuteafd_loader::push_load::{builder::{Builder, CheckedPlan}, PushClient, PushGroup};
use cuteafd_transport::worker_selection::push::{Offer, Placement};
use sha2::{Digest, Sha256};
use std::{ops::Range, path::Path};

/// One Spark rank's target set, its receiving arena and the placement it offers.
pub(crate) struct RankPlan {
    pub arena: ExpertArena,
    pub layout: ArenaLayout,
    pub placement: Vec<Placement>,
}

impl RankPlan {
    /// The arena of `layers` on Spark `rank` of `world`. Both the worker's offer and the
    /// coordinator's group plan come from here, so the placements match by construction.
    pub(crate) fn new(geometry: &Qwen4Config, layers: Range<usize>, world: usize, rank: usize) -> Result<Self> {
        let mut sets = ExpertArena::assigned(geometry, ExpertHome::Spark { world, rank }, layers, false)?;
        ensure!(sets.len() == 1, "Qwen4 MoE Spark rank plans one target set");
        let arena = sets.pop().context("Qwen4 MoE Spark target set missing")?;
        let layout = crate::shared::experts::qwen4_moe::push_layout(&arena)?;
        let placement = arena.layers.iter().map(|layer| {
            let slice = layer.spark_slice()?;
            // Seal the admitted slice and this layer's packed destination planes.
            let mut hash = Sha256::new();
            hash.update(serde_json::to_vec(&slice)?);
            for plane in ["first_unit", "gate", "gate_scale", "up", "up_scale", "down", "down_scale"] {
                let view = arena.layout.view(&format!("{}.{plane}", layer.map().layer)).context("missing packed expert view")?;
                hash.update(format!("{plane}:{}+{};", view.offset(), view.bytes()));
            }
            Ok(Placement { slice: slice.into(), fingerprint: format!("{:x}", hash.finalize()) })
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { arena, layout, placement })
    }

    /// This rank's checked entries alone, against a group of `world` ranks.
    pub(crate) fn checked(&self, sources: &ExpertSources, root: &Path, world: usize, rank: usize) -> Result<CheckedPlan> {
        let mut arenas = vec![0; world];
        *arenas.get_mut(rank).context("Qwen4 MoE push rank outside group")? = self.layout.logical_bytes() as u64;
        let mut builder = Builder::new(root, arenas);
        sources.append_push(&self.arena, &mut builder, u32::try_from(rank)?, 0)?;
        Ok(builder.finish()?)
    }
}

/// The whole group's plan: every offer must be exactly the rank the admission assigned.
fn checked_plan(root: &Path, sources: &ExpertSources, layers: Range<usize>,
    assignments: &[cuteafd_loader::placement::SparkAssignment], offers: &[Offer]) -> Result<CheckedPlan> {
    let world = assignments.len();
    ensure!(offers.len() == world, "Qwen4 MoE push world differs from admission");
    let mut builder = Builder::new(root, offers.iter().map(|offer| offer.arena_bytes).collect());
    for (rank, (offer, assignment)) in offers.iter().zip(assignments).enumerate() {
        let plan = RankPlan::new(&sources.inventory().geometry, layers.clone(), world, rank)?;
        ensure!(assignment.resident_bytes == plan.arena.layout.bytes() as u64,
            "Qwen4 MoE push arena differs from admission");
        super::push_exl3::validate_offer(offer, rank, assignment, &plan.placement, plan.layout.logical_bytes() as u64)?;
        sources.append_push(&plan.arena, &mut builder, u32::try_from(rank)?, 0)?;
    }
    Ok(builder.finish()?)
}

pub(crate) fn prepare(snapshot: &Path, layers: Range<usize>,
    assignments: &[cuteafd_loader::placement::SparkAssignment], offers: &[Offer]) -> Result<PushGroup> {
    let (root, _) = cuteafd_loader::push_load::namespace(snapshot)?;
    let sources = ExpertSources::open(snapshot)?;
    let checked = checked_plan(&root, &sources, layers, assignments, offers)?;
    ensure!(checked.plan.files.iter().all(|file| cuteafd_loader::push_load::is_push_shard(&root.join(file))),
        "Qwen4 MoE push source is not a SparkNest shard");
    let ranks = offers.iter().map(|offer| Ok(cuteafd_loader::push_load::proto::RankSpec {
        rank: u32::try_from(offer.rank)?, host: offer.host.clone(), arena_bytes: offer.arena_bytes,
    })).collect::<Result<Vec<_>>>()?;
    let group = PushClient::default().create(ranks, checked.plan.files.clone())?;
    checked.upload(&group)?;
    Ok(group)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::placement::SparkAssignment;

    #[test]
    fn worker_offers_match_the_admitted_rank_arena_and_seal_each_rank() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?)?;
        let plans = (0..5).map(|rank| RankPlan::new(&cfg, 3..40, 5, rank)).collect::<Result<Vec<_>>>()?;
        for (rank, plan) in plans.iter().enumerate() {
            assert_eq!(plan.layout.bytes(), plan.arena.layout.bytes());
            assert_eq!(plan.layout.logical_bytes(), plan.arena.layout.bytes());
            let assignment = SparkAssignment { rank: rank as u32, resident_bytes: plan.arena.layout.bytes() as u64,
                slices: plan.arena.layers.iter().map(|layer| layer.spark_slice().map(Into::into)).collect::<Result<_, _>>()?,
                io: Default::default() };
            let offer = Offer { rank, host: "spark".into(), arena_bytes: plan.layout.logical_bytes() as u64,
                placement: plan.placement.clone() };
            super::super::push_exl3::validate_offer(&offer, rank, &assignment, &plan.placement, offer.arena_bytes)?;
            let other = (rank + 1) % plans.len();
            let mut foreign = offer.clone();
            foreign.placement = plans[other].placement.clone();
            assert!(super::super::push_exl3::validate_offer(&foreign, rank, &assignment, &plan.placement,
                offer.arena_bytes).is_err());
            assert_ne!(plan.placement[0].fingerprint, plans[other].placement[0].fingerprint);
        }
        assert!(RankPlan::new(&cfg, 0..41, 5, 0).is_err(), "Spark ranks never hold the MTP layer");
        Ok(())
    }
}
