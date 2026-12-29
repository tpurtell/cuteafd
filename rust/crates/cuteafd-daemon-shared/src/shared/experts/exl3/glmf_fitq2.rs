//! Bind native GLM Flash FITQ 2.0 planes (slot packages, `#1106`) to the routed
//! executor. No tensor catalog, weight repacking or layer-local CUDA allocations.
//!
//! Preserves GLM Flash's exact prefix discovery and gated input-major contract.
//! Residency construction and rank-wide arena mounting are [`super::fitq2`]'s.
use anyhow::{Context, Result, ensure};
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::routed_programs;
use cuteafd_loader_io::formats::fitq2::slots::SlotPrograms;
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, RoutedLayerStaging, plan_routed_layer_staging_ep, slot_layer_tiers},
    plan::checkpoint::CheckpointView,
};
use std::collections::BTreeSet;

/// Resolve the checkpoint's slot programs once for the rank, including when the
/// selected suffix contains fewer distinct codes than the full checkpoint.
pub(in crate::shared::experts) fn plans(
    view: &CheckpointView,
    layers: &[usize],
    world: usize,
    rank: usize,
    policy: cuteafd_loader_placement::plan::fitq_prefill::Policy,
    spark: bool,
) -> Result<(SlotPrograms, Vec<RoutedLayerStaging>)> {
    let programs = routed_programs(view)?.context("missing GLM Flash FITQ 2.0 routed layers")?;
    let plans = layers.iter()
        .map(|&layer| plan(view, layer, world, rank, policy, spark, programs))
        .collect::<Result<_>>()?;
    Ok((programs, plans))
}

fn plan(
    view: &CheckpointView,
    layer: usize,
    world: usize,
    rank: usize,
    policy: cuteafd_loader_placement::plan::fitq_prefill::Policy,
    spark: bool,
    programs: SlotPrograms,
) -> Result<RoutedLayerStaging> {
    let geometry = ExpertGeometry::GLM5_FLASH;
    let records = &view.fitq2().context("missing FITQ 2.0 manifest")?.records;
    let short = format!("model.layers.{layer}.mlp");
    let long = format!("model.language_model.layers.{layer}.mlp");
    let mut names = [short, long].into_iter().filter(|name| {
        let prefix = format!("{name}.experts.");
        records
            .range(prefix.clone()..)
            .next()
            .is_some_and(|(key, _)| key.starts_with(&prefix))
    });
    let prefix = names.next().context("missing GLM Flash routed layer")?;
    ensure!(names.next().is_none(), "ambiguous GLM Flash layer {layer}");
    let (routed_tp, tp_rank, ep_groups, ep_rank) = if spark {
        let split = cuteafd_core::tp_units::fitq_spark_split(world, geometry.intermediate as usize)
            .map_err(|_| anyhow::anyhow!(
                "{prefix}: invalid GLM Flash FITQ 2.0 Spark world {world}"
            ))?;
        let (ep_rank, tp_rank) = split
            .rank_coords(rank)
            .map_err(|_| anyhow::anyhow!("{prefix}: invalid GLM Flash FITQ 2.0 Spark rank {rank}/{world}"))?;
        (split.tp, tp_rank, split.ep, ep_rank)
    } else {
        (world, rank, 1, 0)
    };
    let expected_experts = cuteafd_core::tp_units::fitq_ep_group_size(
        geometry.experts as usize,
        ep_groups,
        ep_rank,
    )
    .map_err(|_| anyhow::anyhow!("{prefix}: invalid GLM Flash EP group {ep_rank}/{ep_groups}"))?;
    let plan = plan_routed_layer_staging_ep(
        view,
        &prefix,
        routed_tp,
        tp_rank,
        ep_groups,
        ep_rank,
        spark,
        policy.routed(),
        ExpertTileOrder::InputMajor,
    )?;
    plan.verify_accounting()?;
    let markers: Vec<usize> = plan.tiers.iter().map(|t| t.marker as usize).collect();
    let local_codes: BTreeSet<usize> = markers.iter().copied().collect();
    let expected_tiers = slot_layer_tiers(programs, &local_codes)?;
    ensure!(
        plan.hidden == geometry.hidden as usize
            && plan.experts == expected_experts
            && plan.global_intermediate == geometry.intermediate as usize
            && plan.gated
            && plan.tile_order == ExpertTileOrder::InputMajor
            && markers == expected_tiers,
        "{prefix}: expected gated input-major GLM Flash FITQ 2.0 experts matching {programs:?}"
    );
    Ok(plan)
}
