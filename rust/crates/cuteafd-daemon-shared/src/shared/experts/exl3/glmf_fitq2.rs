//! Bind native GLM Flash FITQ 2.0 planes (paired `fq2+fq3` or 3–4 code slot
//! packages, `#1106`) to the existing routed executor. No legacy tensor
//! catalog, weight repacking or layer-local CUDA allocations.
//!
//! Preserves GLM Flash's exact prefix discovery and gated input-major contract
//! while reusing the shared `#1053(g)` pair-vs-slots rule and delegating
//! residency construction and rank-wide arena mounting directly to [`super::fitq2`].
use anyhow::{Context, Result, ensure};
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::routed_programs;
use cuteafd_loader_placement::{
    formats::fitq2::{
        ExpertTileOrder, Fitq2RoutedAbi, Fitq2RoutedPrograms, RoutedLayerStaging, plan_routed_layer_staging_abi,
    },
    plan::checkpoint::CheckpointView,
};
use std::collections::BTreeSet;

/// Resolve the manifest-wide ABI once for the rank, including when the
/// selected suffix contains fewer distinct codes than the full checkpoint.
pub(in crate::shared::experts) fn plans(
    view: &CheckpointView,
    layers: &[usize],
    world: usize,
    rank: usize,
    policy: cuteafd_loader_placement::plan::fitq_prefill::Policy,
    spark: bool,
) -> Result<(Fitq2RoutedPrograms, Vec<RoutedLayerStaging>)> {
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
    programs: Fitq2RoutedPrograms,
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
    let plan = plan_routed_layer_staging_abi(
        view,
        &prefix,
        world,
        rank,
        1,
        0,
        spark,
        policy.routed(),
        ExpertTileOrder::InputMajor,
        programs.abi(),
    )?;
    plan.verify_accounting()?;
    let markers: Vec<usize> = plan.tiers.iter().map(|t| t.marker as usize).collect();
    let local_codes: BTreeSet<usize> = markers.iter().copied().collect();
    let expected_tiers = programs.layer_tiers(&local_codes)?;
    ensure!(
        plan.hidden == geometry.hidden as usize
            && plan.experts == geometry.experts as usize
            && plan.global_intermediate == geometry.intermediate as usize
            && plan.gated
            && plan.tile_order == ExpertTileOrder::InputMajor
            && plan.abi == programs.abi()
            && markers == expected_tiers
            && (programs.abi() != Fitq2RoutedAbi::Slots || markers.len() == local_codes.len()),
        "{prefix}: expected gated input-major GLM Flash FITQ 2.0 experts matching {programs:?}"
    );
    Ok(plan)
}

/// Reopen the planes after the dense sink verified coverage. The absolute
/// checkpoint key identifies NextN, while the executor uses draft stage zero.
pub(in crate::shared::experts) fn draft_views<'a>(
    plan: &RoutedLayerStaging,
    arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
) -> Result<(usize, super::Exl3Weights<'a>)> {
    use super::{ArenaOwner, ExpertLoadBudget, V41Exl3Layer, WeightBuffer, fitq2};
    let V41Exl3Layer::Backbone(layer) = fitq2::parse_fitq2_layer_prefix(&plan.layer_prefix)? else {
        anyhow::bail!("expected absolute GLM Flash NextN layer");
    };
    ensure!(
        plan.layer_prefix == format!("model.language_model.layers.{layer}.mlp")
            && plan.world == 1
            && plan.rank == 0
            && !plan.spark
            && plan.gated
            && arena.tag().kind == cuteafd_core::memory_layout::MemoryKind::DrafterWeights,
        "expected whole GLM Flash NextN draft bank"
    );
    fitq2::verify_fitq2_ep_expert_block(plan, 0, 1, plan.experts)?;
    let mut layout = fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), plan)?;
    layout.layer = V41Exl3Layer::Dspark(0);
    let views = layout
        .buffers
        .iter()
        .map(|spec| arena.view(&spec.name, spec.bytes))
        .collect::<Result<Vec<_>>>()?;
    let buffers = views
        .iter()
        .map(|v| WeightBuffer { buffer: v.buffer })
        .collect();
    Ok((
        layer,
        super::Exl3Weights {
            buffers,
            layout,
            _arena: ArenaOwner::Fitq2 {
                views,
                tile_order: plan.tile_order,
                spark: false,
            },
            // The combined draft arena is already charged in full.
            budget: ExpertLoadBudget {
                resident_bytes: 0,
                device_staging_bytes: 0,
                pinned_host_bytes: 0,
                read_scratch_bytes: 0,
            },
            fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(),
        },
    ))
}
