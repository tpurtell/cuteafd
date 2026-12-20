//! Bind the native GLM Flash Q2/Q3 planes to the existing routed executor.
//! No legacy tensor catalog, weight repacking or layer-local CUDA allocations.
//!
//! Delegates residency construction and rank-wide arena mounting directly to
//! [`super::fitq2`] while preserving GLM Flash's exact prefix discovery and
//! gated `fq2+fq3` input-major contract.
use super::{V41Exl3Layer, V41Exl3Residency, fitq2};
use anyhow::{Context, Result, ensure};
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_io::formats::exl3_storage::FITQ_FQ_TIERS;
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, RoutedLayerStaging, plan_routed_layer_staging},
    plan::checkpoint::CheckpointView,
};

fn residency(layer: usize, plan: &RoutedLayerStaging) -> Result<V41Exl3Residency> {
    plan.verify_accounting()?;
    ensure!(
        plan.gated
            && plan.tile_order == ExpertTileOrder::InputMajor
            && plan.tiers.iter().map(|t| t.marker as usize).eq(FITQ_FQ_TIERS),
        "{}: expected gated input-major FITQ 2.0 fq2/fq3 experts",
        plan.layer_prefix
    );
    fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), plan)
}

pub(in crate::shared::experts) fn plan(
    view: &CheckpointView,
    layer: usize,
    world: usize,
    rank: usize,
    a8: bool,
) -> Result<(RoutedLayerStaging, V41Exl3Residency)> {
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
    let plan = plan_routed_layer_staging(
        view,
        &prefix,
        world,
        rank,
        false,
        a8,
        ExpertTileOrder::InputMajor,
    )?;
    ensure!(
        plan.hidden == geometry.hidden as usize
            && plan.experts == geometry.experts as usize
            && plan.global_intermediate == geometry.intermediate as usize,
        "{prefix}: incorrect GLM Flash geometry"
    );
    let layout = residency(layer, &plan)?;
    Ok((plan, layout))
}
