//! Which installed programs run the experts of a GLM-5.4 package, on cards and on Sparks, and what they allocate.
//!
//! The experts prefill and decode in INT8, and nothing else: a launch that has no INT8 program for a part of its
//! experts is refused by name, before any weight is read. [`RoutedBank::open`] is the one check of the memory plan and
//! of the start.
//!
//! The looped layers run twice per step on one set of weights. Weights go by physical layer, everything that belongs
//! to one call (its rows, routes, wave and replies) by logical layer.
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{expert_geometry::SparkWorkspaceBytes, Exl3RowPolicy, ExpertGeometry, SparkExecutions};
use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::{code_kind, SlotKernel}};
use cuteafd_loader_placement::formats::fitq2::{
    fitq2_layer_codes, plan_routed_layer_staging_abi, ExpertTileOrder, Fitq2RoutedPrograms, RoutedLayerStaging,
};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_placement::plan::fitq_decode::{self, RoutedPrograms};
use cuteafd_loader_placement::plan::fitq_prefill::{self, Policy, Request};
use cuteafd_loader_placement::serving_capacity::{
    exl3_rtx_output_bytes, Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout,
};
use cuteafd_loader_plan::plan::{
    fitq_bank::{
        load_installed_manifests, offline_capacity_manifest, package_root_beside, pkg_root_has_spark_layouts,
        spark_program_workspace_bound, OfflineRecipe, RoutedLayout, TileOrder,
    },
    spark_executions::admit_family,
};

use super::{catalog, Catalog, LayerPlan};

pub const GEOMETRY: ExpertGeometry = ExpertGeometry::GLM5;

/// Sparks that can share the experts.
pub const SPARK_WORLDS: [usize; 2] = [2, 4];

/// What the experts run.
pub const PROGRAMS: RoutedPrograms = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false };

/// What a launch asks of the installed programs.
#[derive(Debug, Clone, Copy)]
pub struct RoutedRequest<'a> {
    /// `PROGRAMS.json`; the routed package lies beside it.
    pub programs: &'a Path,
    /// Cards that share each layer they hold: 1 or 2.
    pub cards: usize,
    /// Sparks that share each layer they hold; 0 when the cards hold every layer.
    pub sparks: usize,
    /// Most rows one expert batch has.
    pub rows: usize,
    pub decode_rows: usize,
    pub prefill: Request,
    pub decode: fitq_decode::Request,
}

/// The checked programs of a launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedBank {
    /// The routed package; each rank's layout is a directory in it.
    pub package: PathBuf,
    pub routed: Fitq2RoutedPrograms,
    pub cards: usize,
    pub sparks: usize,
    pub rows: usize,
    pub tile_order: ExpertTileOrder,
    /// This build holds the Sparks' layouts. Without them each Spark checks its own, and
    /// [`Self::spark_workspace`] bounds what they allocate.
    pub sparks_installed: bool,
}

impl RoutedBank {
    pub fn open(view: &CheckpointView, catalog: &Catalog, launch: &RoutedRequest<'_>) -> Result<Self> {
        let RoutedRequest { cards, sparks, rows, decode_rows, .. } = *launch;
        ensure!(matches!(cards, 1 | 2), "GLM-5.4's experts run on 1 or 2 cards, not on {cards}");
        check_sparks(sparks)?;
        check_buffer_turns(catalog, &LayerPlan::new(&catalog.cfg))?;
        ensure!((1..=rows).contains(&decode_rows), "{decode_rows} decode rows do not fit expert batches of {rows} rows");
        check_request(launch.prefill, launch.decode, decode_rows)?;
        check_codes(fitq2_layer_codes(view)?.into_values().flatten())?;
        view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?.a8.require_a8()
            .context("GLM-5.4's experts run in INT8 only")?;
        let routed = catalog.routed_programs(view)?.for_family(crate::plan::ID)?;

        let name = package_name(routed);
        let package = package_root_beside(launch.programs, &name)?;
        ensure!(package.is_dir(), "this build has no expert programs {name} for GLM-5.4: {} is missing", package.display());
        let capacities = PROGRAMS.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?;
        let mut order = TileOrder::default();
        layout(routed, cards, false).check_programs(&package.join(card_layout(cards)), &capacities, PROGRAMS, &mut order)?;
        let sparks_installed = pkg_root_has_spark_layouts(&package, sparks)?;
        for rank in (0..sparks).filter(|_| sparks_installed) {
            layout(routed, sparks, true).check_programs(&package.join(spark_layout(sparks, rank)), &capacities, PROGRAMS, &mut order)?;
        }
        let tile_order = order.get().context("no expert program was checked")?;
        Ok(Self { package, routed, cards, sparks, rows, tile_order, sparks_installed })
    }

    /// The programs of every card.
    pub fn card_dir(&self) -> PathBuf {
        self.package.join(card_layout(self.cards))
    }

    /// The programs of one Spark, if this build holds them.
    pub fn spark_dir(&self, rank: usize) -> PathBuf {
        self.package.join(spark_layout(self.sparks, rank))
    }

    /// What the executions of one Spark allocate: exact from its layout, else from the exporter's recipe.
    pub fn spark_workspace(&self, rank: usize, executions: &SparkExecutions) -> Result<SparkWorkspaceBytes> {
        ensure!(rank < self.sparks, "Spark {rank} of {}", self.sparks);
        spark_program_workspace_bound(GEOMETRY, executions, PROGRAMS, |capacities| {
            if self.sparks_installed { return load_installed_manifests(&self.spark_dir(rank), capacities, PROGRAMS); }
            let rank = layout(self.routed, self.sparks, true);
            Ok(capacities.iter().map(|&capacity| offline_capacity_manifest(GEOMETRY, OfflineRecipe::Slots { spark: true },
                rank.width, rank.experts, capacity, PROGRAMS.slot_kernel(capacity) == SlotKernel::A8Prefill)).collect())
        })
    }

    /// What the programs of one card allocate: scratch, and the replies.
    pub fn card_workspace(&self) -> Result<[usize; 2]> {
        self.card_workspace_for_rows(self.rows)
    }

    /// What the programs of one card allocate for batches of up to `rows` rows: scratch and replies.
    pub fn card_workspace_for_rows(&self, rows: usize) -> Result<[usize; 2]> {
        let scratch = self.card_scratch_for_rows(rows)?.iter().try_fold(0u64, |sum, &bytes| sum.checked_add(bytes)).context("expert scratch overflow")?;
        Ok([scratch.try_into()?, exl3_rtx_output_bytes(rows as u64, GEOMETRY.hidden.into())?.try_into()?])
    }

    /// Every single allocation of the scratch on one card.
    pub fn card_scratch(&self) -> Result<Vec<u64>> {
        self.card_scratch_for_rows(self.rows)
    }

    /// Every single allocation of the scratch on one card for batches of up to `rows` rows.
    pub fn card_scratch_for_rows(&self, rows: usize) -> Result<Vec<u64>> {
        ensure!((1..=self.rows).contains(&rows), "card expert rows {rows} outside 1..={}", self.rows);
        let capacities = PROGRAMS.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?;
        let manifests = load_installed_manifests(&self.card_dir(), &capacities, PROGRAMS)?;
        let align = Exl3WorkspaceAlign::for_rtx_geometry(GEOMETRY);
        Ok(Exl3WorkspaceLayout::from_manifests_with_align(&manifests, true, Exl3Epilogue::Sum, align)?.requests())
    }

    /// Balanced `#1520` / `#1567` startup fill across GLM-5.4's non-pinned routed layers, prioritizing
    /// looped layers (`calls > 1`, e.g. `L26..=53`, `PRIORITY_TIER_HIGH`) ahead of standard routed
    /// layers (`PRIORITY_TIER_STANDARD`) on every round, then staging their exact FITQ 2.0 partial
    /// descriptors on `(world, rank)`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_balanced_partial_fill(
        &self,
        view: &CheckpointView,
        catalog: &Catalog,
        plan: &LayerPlan,
        pinned_whole: &std::collections::BTreeSet<usize>,
        budget: &cuteafd_core::expert_cache::StartupFillBudget,
        expert_order: Option<&std::collections::BTreeMap<usize, Vec<usize>>>,
    ) -> Result<(
        cuteafd_core::expert_cache::StartupFillPlan,
        Vec<(usize, RoutedLayerStaging)>,
        Vec<cuteafd_core::expert_cache::StartupLayerSpec>,
    )> {
        let specs = startup_fill_specs(view, catalog, plan, pinned_whole, self.cards, 0)?;
        let fill_plan = cuteafd_core::expert_cache::plan_balanced_static_startup_fill(&specs, budget, expert_order)?;
        let prefixes: std::collections::BTreeMap<usize, String> = (0..catalog.cfg.layers)
            .filter(|&layer| catalog.cfg.is_moe(layer))
            .map(|layer| (layer, catalog::routed_prefix(layer)))
            .collect();
        let staged = cuteafd_loader_placement::formats::fitq2::plan_fitq2_static_startup_fill(
            view,
            &fill_plan,
            &prefixes,
            self.cards,
            0,
            true,
            self.tile_order,
        )?;
        Ok((fill_plan, staged, specs))
    }

    /// The experts of physical `layers` on one card.
    pub fn card_layers(&self, view: &CheckpointView, rank: usize, layers: &[usize]) -> Result<Vec<(usize, RoutedLayerStaging)>> {
        self.staged(view, rank, self.cards, false, layers)
    }

    /// The experts of physical `layers` on one Spark.
    pub fn spark_layers(&self, view: &CheckpointView, rank: usize, layers: &[usize]) -> Result<Vec<(usize, RoutedLayerStaging)>> {
        self.staged(view, rank, self.sparks, true, layers)
    }

    fn staged(&self, view: &CheckpointView, rank: usize, world: usize, spark: bool, layers: &[usize])
        -> Result<Vec<(usize, RoutedLayerStaging)>> {
        layers.iter().map(|&layer| Ok((layer, plan_routed_layer_staging_abi(view, &catalog::routed_prefix(layer), world,
            rank, 1, 0, spark, true, self.tile_order, self.routed.abi())?))).collect()
    }
}

/// The executions a Spark binds for decode steps of up to `decode_rows` rows and `waves` prefill units of `rows` rows. A
/// looped layer sends two waves per step, one after the other, so it needs no more of them.
pub fn spark_executions(rows: usize, decode_rows: usize, waves: usize) -> Result<SparkExecutions> {
    let exports = PROGRAMS.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), 4096)?;
    let executions = admit_family(crate::plan::ID, &exports, Some(decode_rows.try_into()?), rows as u64, waves as u64)?;
    PROGRAMS.check_spark_executions(&executions)?;
    Ok(executions)
}

/// Refuses a number of Sparks that can't hold the experts or has no programs. The coordinator and every Spark check it.
pub fn check_sparks(sparks: usize) -> Result<()> {
    match sparks {
        0 | 2 | 4 => Ok(()),
        1 => bail!("GLM-5.4's experts do not fit on 1 Spark; they run on {SPARK_WORLDS:?} Sparks"),
        3 => bail!("GLM-5.4's experts do not run on 3 Sparks: 2048 columns make 16 blocks of 128, which 3 Sparks can't \
            share evenly, and FITQ 2.0 packages are only split evenly; they run on {SPARK_WORLDS:?} Sparks"),
        _ => bail!("GLM-5.4's experts run on {SPARK_WORLDS:?} Sparks, not on {sparks}"),
    }
}

/// Refuses a compressed prefill reply of the Sparks: the INT8 prefill adds the experts in its core, so nothing is left to
/// compress. Decode replies can be `fp8` or `nvfp4`.
pub fn check_replies(sparks: usize, replies: cuteafd_core::spark_reply::SparkReplyFormats) -> Result<()> {
    fitq_prefill::check_spark_replies(Request::Int8, Some(Exl3Codebook::FitqF32), sparks > 0, replies.prefill(false))
}

/// Refuses 16-bit experts, and decode steps wider than two launches of the INT8 decode kernels.
fn check_request(prefill: Request, decode: fitq_decode::Request, decode_rows: usize) -> Result<()> {
    ensure!(prefill.routed() != Request::Exact, "{}={prefill} asks for 16-bit experts. INT8 is the only choice for \
        GLM-5.4's experts: set their part to int8, or leave it at auto", fitq_prefill::KEY);
    ensure!(decode.routed != fitq_prefill::Mode::Exact, "{}={decode} asks for 16-bit experts. INT8 is the only choice \
        for GLM-5.4's experts: set their part to int8, or leave it at auto", fitq_decode::KEY);
    ensure!(decode_rows <= fitq_decode::STRIPED_MAX_ROWS, "DECODE_ROWS is {decode_rows}, and INT8 decode of GLM-5.4's \
        experts stops at {} rows", fitq_decode::STRIPED_MAX_ROWS);
    Ok(())
}

/// Refuses a package with a code that an INT8 program has no form of.
fn check_codes(codes: impl IntoIterator<Item = usize>) -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    let decoded = SlotKernel::A8Decode.menu(SlotClass::H);
    let mut refused = codes.into_iter().filter(|code| !decoded.contains(code)).collect::<Vec<_>>();
    refused.sort_unstable();
    refused.dedup();
    ensure!(refused.is_empty(), "GLM-5.4's experts run in INT8 only, and the INT8 decode has no program for {}; encode \
        them in other codes", refused.iter().map(|&code| code_kind(code).map_or_else(|| format!("code {code}"), str::to_owned))
            .collect::<Vec<_>>().join(", "));
    Ok(())
}

/// The physical layers with experts in the order they go to the card: first those that a step calls most often.
///
/// A layer on the card saves the same time on each call, and each layer takes the same room, so a looped layer brings
/// twice as much. Where the card is what a step waits for, it costs twice as much instead; then fewer layers belong on
/// the card, not other ones.
pub fn onboard_order(catalog: &Catalog, plan: &LayerPlan) -> Vec<usize> {
    let mut layers = (0..catalog.cfg.layers).filter(|&layer| catalog.cfg.is_moe(layer)).collect::<Vec<_>>();
    layers.sort_by_key(|&layer| (std::cmp::Reverse(calls(plan, layer)), layer));
    layers
}

/// Deterministic startup fill specs for GLM-5.4 (`#1520` Step 2): looped layers (`calls > 1`,
/// e.g. `L26..53`) receive [`PRIORITY_TIER_HIGH`] bottom-up, followed by standard routed layers
/// (`PRIORITY_TIER_STANDARD`) bottom-up. Header-only (zero weight reads).
pub fn startup_fill_specs(
    view: &CheckpointView,
    catalog: &Catalog,
    plan: &LayerPlan,
    pinned_whole: &std::collections::BTreeSet<usize>,
    world: usize,
    rank: usize,
) -> Result<Vec<cuteafd_core::expert_cache::StartupLayerSpec>> {
    use cuteafd_core::expert_cache::{PRIORITY_TIER_HIGH, PRIORITY_TIER_STANDARD};
    let layers: Vec<(usize, String, u8, bool)> = (0..catalog.cfg.layers)
        .filter(|&layer| catalog.cfg.is_moe(layer))
        .map(|layer| {
            let tier = if calls(plan, layer) > 1 {
                PRIORITY_TIER_HIGH
            } else {
                PRIORITY_TIER_STANDARD
            };
            (layer, catalog::routed_prefix(layer), tier, pinned_whole.contains(&layer))
        })
        .collect();
    cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        view, &layers, world, rank,
    )
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted whenever `EXPERT_SWAP_BOUNDARY != off` on
/// GLM-5.4 until `#1568` live GPU qualification clears it.
pub fn expert_swap_unqualified_warning(
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    sparks: usize,
) -> cuteafd_core::unqualified_work::UnqualifiedWorkWarning {
    cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        crate::plan::ID,
        format!("boundary={boundary}/1xRTX+{sparks}xSpark"),
        "GLM-5.4 EXPERT_SWAP_BOUNDARY is implemented under #1567 and pending live GPU qualification (#1568)",
    )
}

/// How often a step calls the experts of a physical layer.
pub fn calls(plan: &LayerPlan, layer: usize) -> usize {
    plan.runs(layer).count()
}

/// The shared expert path keeps two buffers per lane and takes them in turn by the parity of the physical layer. A
/// call may use its buffer only while the next call uses the other one.
pub fn check_buffer_turns(catalog: &Catalog, plan: &LayerPlan) -> Result<()> {
    let calls = plan.layers.iter().filter(|layer| catalog.cfg.is_moe(layer.physical)).collect::<Vec<_>>();
    for pair in calls.windows(2) {
        ensure!(pair[0].physical % 2 != pair[1].physical % 2, "logical layers {} and {} call the experts of layers {} and \
            {} in a row, which take the same buffer: a loop needs an even number of layers", pair[0].logical,
            pair[1].logical, pair[0].physical, pair[1].physical);
    }
    Ok(())
}

/// The directory of the routed package that `routed` runs.
pub fn package_name(routed: Fitq2RoutedPrograms) -> String {
    Exl3Codebook::FitqF32.package_name("glm", routed.bits())
}

fn card_layout(cards: usize) -> String { format!("rtx-tp{cards}") }

fn spark_layout(sparks: usize, rank: usize) -> String { format!("tp{sparks}-rank{rank}") }

fn layout(routed: Fitq2RoutedPrograms, world: usize, spark: bool) -> RoutedLayout {
    RoutedLayout {
        geometry: GEOMETRY,
        width: GEOMETRY.intermediate as usize / world,
        experts: GEOMETRY.experts as usize,
        routed,
        spark,
    }
}

#[cfg(test)]
mod tests;
