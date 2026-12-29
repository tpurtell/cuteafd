//! Which installed programs run the experts of a FITQ 2.0 package, on cards and on Sparks, and what they allocate.
//!
//! [`RoutedBank::open`] checks all of it from files, before any weight is read. The memory plan and the start both
//! go through it, so they refuse the same launches and take the same programs, sizes and tile order.
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_geometry::SparkWorkspaceBytes, Exl3RowPolicy, ExpertGeometry, SparkExecutions, SparkReplyFormat};
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_io::formats::fitq2::slots::SlotPrograms;
use cuteafd_loader_placement::formats::fitq2::{ExpertTileOrder, RoutedLayerStaging};
use cuteafd_loader_placement::placement::Onboard;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_placement::plan::fitq_decode::{self, Decode, NoInt8, RoutedPrograms};
use cuteafd_loader_placement::plan::fitq_prefill::{self, Policy, Request};
use cuteafd_loader_placement::serving_capacity::{
    exl3_rtx_output_bytes, Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout,
};
use cuteafd_loader_plan::plan::fitq_bank::{
    bank_a8_decode, bank_ships_a8, check_spark_decode_layers, load_installed_manifests, offline_capacity_manifest, package_root_beside,
    pkg_root_has_spark_layouts, spark_program_workspace_bound, RoutedLayout, TileOrder,
};
use serde_json::Value;

use super::{Catalog, ExpertRank};

pub const GEOMETRY: ExpertGeometry = ExpertGeometry::HY4_FLASH;

/// Sparks that can share the experts (`1..=8`, via the universal `tp = gcd(N, U)` rule).
pub const SPARK_WORLDS: [usize; 8] = cuteafd_core::tp_units::FITQ_SPARK_WORLDS;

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
    /// What the experts decode in.
    pub decode: Policy,
    pub prefill_reply: SparkReplyFormat,
}

/// The checked programs of a launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedBank {
    /// The routed package; each rank's layout is a directory in it.
    pub package: PathBuf,
    pub routed: SlotPrograms,
    pub cards: usize,
    pub sparks: usize,
    pub rows: usize,
    /// What the cards run, by row count.
    pub programs: RoutedPrograms,
    /// First absent program when the build alone made automatic RTX prefill fall back to A16.
    pub missing_card_a8: Option<PathBuf>,
    pub spark_prefill: Policy,
    pub tile_order: ExpertTileOrder,
    /// This build holds the Sparks' layouts. Without them each Spark checks its own, and
    /// [`Self::spark_workspace`] bounds what they allocate.
    pub sparks_installed: bool,
    /// Why the Sparks' layouts of this build can't decode in INT8 where the cards do: an INT8 decode program is missing
    /// or broken.
    pub spark_decode_refusal: Option<String>,
}

impl RoutedBank {
    pub fn open(view: &CheckpointView, catalog: &Catalog, launch: &RoutedRequest<'_>) -> Result<Self> {
        let routed = catalog.routed_programs()?;
        let RoutedRequest { cards, sparks, rows, decode_rows, .. } = *launch;
        ensure!(matches!(cards, 1 | 2), "Hy4-flash FITQ 2.0 experts run on 1 or 2 cards, not on {cards}");
        ensure!(sparks == 0 || SPARK_WORLDS.contains(&sparks),
            "Hy4-flash FITQ 2.0 experts run on {SPARK_WORLDS:?} Sparks, not on {sparks}");
        ensure!((1..=rows).contains(&decode_rows), "{decode_rows} decode rows do not fit expert batches of {rows} rows");
        let prefill = eligible_prefill(view, decode_rows, launch.prefill)?;
        Decode { core: Policy::Exact, routed: launch.decode }.check_routed_rows(decode_rows)?;
        if launch.decode == Policy::Int8 { check_decode_blocks(view)?; }
        fitq_prefill::check_spark_replies(launch.prefill, Some(Exl3Codebook::FitqF32), sparks > 0, launch.prefill_reply)?;

        let name = package_name(routed);
        let package = package_root_beside(launch.programs, &name)?;
        ensure!(package.is_dir(), "this build has no expert programs {name} for Hy4-flash: {} is missing", package.display());
        let capacities = Exl3RowPolicy::for_geometry(GEOMETRY).capacities(rows)?;
        let sparks_installed = pkg_root_has_spark_layouts(&package, sparks)?;
        let spark_dirs = || (0..sparks).map(|rank| package.join(spark_layout(sparks, rank)));

        let card_dir = package.join(card_layout(cards));
        ensure!(card_dir.is_dir(), "this build has no expert programs for {cards} cards: {} is missing", card_dir.display());
        for dir in spark_dirs().filter(|_| sparks_installed) {
            ensure!(dir.is_dir(), "this build has no expert programs for one of {sparks} Sparks: {} is missing", dir.display());
        }
        let card_a8 = bank_ships_a8(prefill, std::iter::once(card_dir.clone()), &capacities)?;
        let card_prefill = prefill.routed_for(Some(Exl3Codebook::FitqF32), card_a8)?;
        // Partial banks were refused above. A narrow launch may need no A8 programs at all.
        let missing_card_a8 = if prefill.routed() == Request::Auto && !card_a8 {
            capacities.iter().copied().find(|&c| Policy::Int8.routed_a8(c))
                .map(|c| card_dir.join(Policy::Int8.routed_export(c)).join("v41_exl3.json"))
        } else { None };
        let spark_prefill = if sparks == 0 { Policy::Exact } else {
            // A Spark without local layouts here checks its own INT8 programs when it loads.
            let spark_ships_a8 = !sparks_installed || bank_ships_a8(prefill, spark_dirs(), &capacities)?;
            prefill.routed_for_spark_slots(spark_ships_a8)?
        };

        // The cards' layout is checked even when the Sparks hold every layer: it fixes the tile order.
        let mut order = TileOrder::default();
        let programs = RoutedPrograms { prefill: card_prefill, decode: launch.decode, c6_decode: routed.c6_decode };
        let ladder = Exl3RowPolicy::for_geometry(GEOMETRY);
        if launch.decode == Policy::Int8 {
            let int8 = int8_decode_capacities(programs, rows)?;
            bank_a8_decode(&card_dir, &int8)?.decode("hy4f")?;
        }
        let card = layout(routed, cards, false);
        card.check_bank(&card_dir, &capacities, card_prefill, &mut order)?;
        for capacity in programs.capacities(ladder, rows)? {
            if !programs.c6(capacity) && !programs.a8_decode(capacity) && capacities.contains(&capacity) { continue; }
            card.check_installed(&card_dir, &programs.export(capacity), capacity, programs.slot_kernel(capacity), &mut order)?;
        }
        if sparks_installed {
            for dir in spark_dirs() {
                layout(routed, sparks, true).check_bank(&dir, &capacities, spark_prefill, &mut order)?;
            }
        }
        let tile_order = order.get().context("no expert program was checked")?;
        let mut bank = Self { package, routed, cards, sparks, rows, programs, missing_card_a8, spark_prefill, tile_order,
            sparks_installed, spark_decode_refusal: None };
        if sparks_installed && launch.decode == Policy::Int8 {
            bank.spark_decode_refusal = bank.check_spark_decode(&mut order).err().map(|error| format!("{error:#}"));
        }
        Ok(bank)
    }

    /// The INT8 decode programs of every Spark.
    fn check_spark_decode(&self, order: &mut TileOrder) -> Result<()> {
        (0..self.sparks).try_for_each(|rank| layout(self.routed, self.sparks, true)
            .check_int8_decode(&self.spark_dir(rank), self.rows, self.spark_programs(), order))
    }

    /// The solver spends spare memory on KV first. Exclude an unusable Spark suffix before that choice,
    /// without moving any layer explicitly pinned to the Sparks.
    pub fn cards_only_reason(&self, onboard: Onboard, routed: usize) -> Result<Option<String>> {
        let Some(why) = &self.spark_decode_refusal else { return Ok(None) };
        if let Onboard::Layers(count) = onboard {
            self.check_spark_layers(routed.saturating_sub(count))?;
            return Ok(None);
        }
        let reason = format!("every expert layer has to go on the cards because this build has only some of the INT8 \
            decode programs for the Sparks: {why}. Rebuild the Sparks' package {} with hy4f in CUTEAFD_FITQ_A8_DECODE \
            or decode the experts at 16 bits with {}=core:int8,rtx:exact", package_name(self.routed), fitq_decode::KEY);
        Ok(Some(reason))
    }

    /// Refuses a placement with expert `layers` on Sparks whose layouts lack an INT8 decode program. The cards alone run
    /// with such a build.
    pub fn check_spark_layers(&self, layers: usize) -> Result<()> {
        check_spark_decode_layers(self.spark_decode_refusal.as_deref(), layers, "hy4f", &package_name(self.routed))
    }

    /// What the Sparks run, by row count. C6 has programs for the cards only.
    pub fn spark_programs(&self) -> RoutedPrograms {
        RoutedPrograms { prefill: self.spark_prefill, decode: self.programs.decode, c6_decode: false }
    }

    /// The capacities a Spark's executions are chosen from.
    pub fn spark_exports(&self) -> Result<Vec<u32>> {
        self.spark_programs().capacities(Exl3RowPolicy::for_geometry(GEOMETRY), 4096)
    }

    /// The setting default for a launch that explicitly requested A16. Only the report asks for this.
    pub fn auto_card_prefill(&self, view: &CheckpointView, decode_rows: usize) -> Result<Policy> {
        let prefill = eligible_prefill(view, decode_rows, Request::Auto)?;
        let capacities = Exl3RowPolicy::for_geometry(GEOMETRY).capacities(self.rows)?;
        let ships = bank_ships_a8(prefill, std::iter::once(self.card_dir()), &capacities)?;
        prefill.routed_for(Some(Exl3Codebook::FitqF32), ships)
    }

    /// What `EXL3_DECODE=auto` gives the experts of this launch. A build with only some of the programs, which `auto`
    /// refuses, counts as INT8, as it does for prefill. Only the report asks for this.
    pub fn auto_decode(&self, view: &CheckpointView, decode_rows: usize) -> Result<Policy> {
        let int8 = Decode { core: Policy::Exact, routed: Policy::Int8 };
        if int8.check_routed_rows(decode_rows).is_err() || check_decode_blocks(view).is_err() {
            return Ok(Policy::Exact);
        }
        let programs = RoutedPrograms { decode: Policy::Int8, ..self.programs };
        Ok(if bank_a8_decode(&self.card_dir(), &int8_decode_capacities(programs, self.rows)?)?.has_any() { Policy::Int8 } else { Policy::Exact })
    }

    /// The Spark setting default for a launch that explicitly requested A16. Only the report asks for this.
    pub fn auto_spark_prefill(&self, view: &CheckpointView, decode_rows: usize) -> Result<Policy> {
        if self.sparks == 0 { return Ok(Policy::Exact); }
        let prefill = eligible_prefill(view, decode_rows, Request::Auto)?;
        let capacities = Exl3RowPolicy::for_geometry(GEOMETRY).capacities(self.rows)?;
        let spark_dirs = (0..self.sparks).map(|rank| self.spark_dir(rank));
        let ships = !self.sparks_installed || bank_ships_a8(prefill, spark_dirs, &capacities)?;
        prefill.routed_for_spark_slots(ships)
    }

    /// The programs of every card.
    pub fn card_dir(&self) -> PathBuf {
        self.package.join(card_layout(self.cards))
    }

    /// The programs of one Spark, if this build holds them.
    pub fn spark_dir(&self, rank: usize) -> PathBuf {
        self.package.join(spark_layout(self.sparks, rank))
    }

    /// What the programs of one card allocate: scratch, and the replies.
    pub fn card_workspace(&self) -> Result<[usize; 2]> {
        self.card_workspace_for_rows(self.rows)
    }

    /// What the programs of one card allocate for batches of up to `rows` rows: scratch, and the replies.
    pub fn card_workspace_for_rows(&self, rows: usize) -> Result<[usize; 2]> {
        let scratch = self
            .card_scratch_for_rows(rows)?
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .context("expert scratch overflow")?;
        Ok([
            scratch.try_into()?,
            exl3_rtx_output_bytes(rows as u64, GEOMETRY.hidden.into())?.try_into()?,
        ])
    }

    /// Every single allocation of the scratch on one card.
    pub fn card_scratch(&self) -> Result<Vec<u64>> {
        self.card_scratch_for_rows(self.rows)
    }

    /// Every single allocation of the scratch on one card for batches of up to `rows` rows.
    pub fn card_scratch_for_rows(&self, rows: usize) -> Result<Vec<u64>> {
        ensure!(
            (1..=self.rows).contains(&rows),
            "card expert rows {rows} outside 1..={}",
            self.rows
        );
        let capacities = self.programs.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?;
        let manifests = load_installed_manifests(&self.card_dir(), &capacities, self.programs)?;
        let align = Exl3WorkspaceAlign::for_rtx_geometry(GEOMETRY);
        Ok(Exl3WorkspaceLayout::from_manifests_with_align(&manifests, true, Exl3Epilogue::Sum, align)?.requests())
    }

    /// Balanced `#1520` / `#1572` startup fill across Hy4-flash's non-pinned routed layers,
    /// then staging their exact FITQ 2.0 partial slot-ABI descriptors on GPU 0.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_balanced_partial_fill(
        &self,
        view: &CheckpointView,
        catalog: &Catalog,
        pinned_whole: &std::collections::BTreeSet<usize>,
        budget: &cuteafd_core::expert_cache::StartupFillBudget,
        expert_order: Option<&std::collections::BTreeMap<usize, Vec<usize>>>,
    ) -> Result<(
        cuteafd_core::expert_cache::StartupFillPlan,
        Vec<(usize, RoutedLayerStaging)>,
        Vec<cuteafd_core::expert_cache::StartupLayerSpec>,
    )> {
        let specs = startup_fill_specs(view, catalog, pinned_whole, self.cards, 0)?;
        let fill_plan =
            cuteafd_core::expert_cache::plan_balanced_static_startup_fill(&specs, budget, expert_order)?;
        let prefixes: std::collections::BTreeMap<usize, String> = catalog
            .cfg
            .routed_layers()
            .into_iter()
            .map(|layer| (layer, format!("model.layers.{layer}.mlp")))
            .collect();
        let a8 = self.programs.prefill.routed() || self.programs.decode.routed();
        let staged = cuteafd_loader_placement::formats::fitq2::plan_fitq2_static_startup_fill(
            view,
            &fill_plan,
            &prefixes,
            self.cards,
            0,
            a8,
            self.tile_order,
        )?;
        Ok((fill_plan, staged, specs))
    }

    /// What the executions of one Spark allocate: exact from its layout, else from the exporter's recipe.
    pub fn spark_workspace(&self, rank: usize, executions: &SparkExecutions) -> Result<SparkWorkspaceBytes> {
        ensure!(rank < self.sparks, "Spark {rank} of {}", self.sparks);
        spark_program_workspace_bound(GEOMETRY, executions, self.spark_programs(), |capacities| {
            if self.sparks_installed && self.spark_decode_refusal.is_none() {
                return load_installed_manifests(&self.spark_dir(rank), capacities, self.spark_programs());
            }
            Ok(capacities.iter().map(|&capacity| self.spark_manifest(capacity)).collect())
        })
    }

    fn spark_manifest(&self, capacity: u32) -> Value {
        let rank = layout(self.routed, self.sparks, true);
        offline_capacity_manifest(GEOMETRY, true, rank.width, rank.experts, capacity, self.spark_prefill.routed_a8(capacity))
    }

    /// The experts of `layers` on one card. Prefill and decode are resolved apart, and either in INT8 needs its blocks.
    pub fn card_layers(&self, view: &CheckpointView, catalog: &Catalog, rank: usize, layers: &[usize])
        -> Result<Vec<(usize, RoutedLayerStaging)>> {
        self.staged(view, catalog, ExpertRank { rank, world: self.cards, spark: false },
            self.programs.prefill.routed() || self.programs.decode.routed(), layers)
    }

    /// The experts of `layers` on one Spark, whose blocks INT8 needs in either phase as on a card.
    pub fn spark_layers(&self, view: &CheckpointView, catalog: &Catalog, rank: usize, layers: &[usize])
        -> Result<Vec<(usize, RoutedLayerStaging)>> {
        self.staged(view, catalog, ExpertRank { rank, world: self.sparks, spark: true },
            self.spark_programs().staging_policy().routed(), layers)
    }

    fn staged(&self, view: &CheckpointView, catalog: &Catalog, at: ExpertRank, a8: bool, layers: &[usize])
        -> Result<Vec<(usize, RoutedLayerStaging)>> {
        ensure!(at.rank < at.world, "expert rank {} of {}", at.rank, at.world);
        layers.iter().map(|&layer| {
            Ok((layer, catalog.routed_layer(view, layer, at, a8, self.tile_order)?))
        }).collect()
    }
}

/// The INT8 decode programs an executor of `rows` rows binds.
fn int8_decode_capacities(programs: RoutedPrograms, rows: usize) -> Result<Vec<u32>> {
    Ok(programs.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?.into_iter()
        .filter(|&capacity| programs.a8_decode(capacity)).collect())
}

fn eligible_prefill(view: &CheckpointView, decode_rows: usize, requested: Request) -> Result<Request> {
    use crate::placement::families::hy4_flash::WIDE_DECODE_ROWS;

    // Decode and prefill share a program per capacity. A wider split-K export would
    // also need to keep decode out of the INT8 prefill programs above m128.
    const _: () = assert!(WIDE_DECODE_ROWS <= fitq_prefill::ROUTED_DECODE_ROWS);
    ensure!(decode_rows <= WIDE_DECODE_ROWS as usize,
        "Hy4-flash DECODE_ROWS={decode_rows} exceeds the split-K decode export limit of {WIDE_DECODE_ROWS} rows");
    if let Err(why) = view.fitq2().context("not a FITQ 2.0 package")?.a8.require_a8() {
        ensure!(requested.routed() != Request::Int8, "{}={requested} refused: {why:#}", fitq_prefill::KEY);
        return Ok(Request::Exact);
    }
    Ok(requested)
}

/// INT8 decode quantizes activations per (row, 128 columns), in the dense core and in the experts, so a package made for
/// other blocks decodes in 16 bits. One that declares no block size has 128.
pub fn check_decode_blocks(view: &CheckpointView) -> Result<()> {
    view.fitq2().context("not a FITQ 2.0 package")?.a8.require_a8()
        .map_err(|error| NoInt8(format!("the checkpoint's activation blocks rule it out ({error:#})")).into())
}

/// Exact header-only [`cuteafd_core::expert_cache::StartupLayerSpec`]s for Hy4-flash routed layers
/// (`#1520` / `#1572`). Every routed layer runs once per step (`PRIORITY_TIER_STANDARD`).
pub fn startup_fill_specs(
    view: &CheckpointView,
    catalog: &Catalog,
    pinned_whole: &std::collections::BTreeSet<usize>,
    world: usize,
    rank: usize,
) -> Result<Vec<cuteafd_core::expert_cache::StartupLayerSpec>> {
    let layers: Vec<(usize, String, u8, bool)> = catalog
        .cfg
        .routed_layers()
        .into_iter()
        .map(|layer| {
            (
                layer,
                format!("model.layers.{layer}.mlp"),
                cuteafd_core::expert_cache::PRIORITY_TIER_STANDARD,
                pinned_whole.contains(&layer),
            )
        })
        .collect();
    cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        view, &layers, world, rank,
    )
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted whenever `EXPERT_SWAP_BOUNDARY != off` on
/// Hy4-flash for unmeasured cells.
///
/// `1×RTX + 2×Sparks` (`sparks == 2`) passed all 5 live GPU qualification gates in `#1573` for
/// `static` (with or without DFly2) and `on` (without DFly2), returning `None`. Untested Spark
/// counts (`sparks != 2`) and `on + DFly2` continue emitting `[UNQUALIFIED_WORK]` until `#1520`
/// Step 4 live GPU fixed-snapshot `R_t` verify-vs-serial-decode qualification clears them.
pub fn expert_swap_unqualified_warning(
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    sparks: usize,
    dfly2: bool,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    if !boundary.is_enabled() {
        return None;
    }
    if sparks == 2 && !(boundary.is_online() && dfly2) {
        return None;
    }
    let suffix = if dfly2 { "+dfly2" } else { "" };
    let detail = if boundary.is_online() && dfly2 {
        if sparks == 2 {
            "Hy4-flash EXPERT_SWAP_BOUNDARY=on + DFly2 is implemented under #1520 Step 4 (Option C3) and pending live GPU fixed-snapshot R_t verify-vs-serial-decode qualification (#1573 qualified static with/without DFly2 and on without DFly2 on 1xRTX+2xSpark)"
        } else {
            "Hy4-flash EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark without on+DFly2 (#1573); this Spark topology and on+DFly2 combination await live GPU fixed-snapshot R_t qualification (#1520 Step 4)"
        }
    } else {
        "Hy4-flash EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark (#1573); this Spark topology is unmeasured"
    };
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        "hy4_flash",
        format!("boundary={boundary}/1xRTX+{sparks}xSpark{suffix}"),
        detail,
    ))
}
/// The directory of the routed package that `routed` runs.
pub fn package_name(routed: SlotPrograms) -> String {
    Exl3Codebook::FitqF32.package_name("hy4f", routed.class.menu())
}

fn card_layout(cards: usize) -> String { format!("rtx-tp{cards}") }

fn spark_layout(sparks: usize, rank: usize) -> String { format!("tp{sparks}-rank{rank}") }

fn layout(routed: SlotPrograms, world: usize, spark: bool) -> RoutedLayout {
    if spark {
        let split = cuteafd_core::tp_units::fitq_spark_split(world, GEOMETRY.intermediate as usize)
            .expect("validated Hy4-flash Spark world");
        let experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(GEOMETRY.experts as usize, split.ep)
            .expect("validated Hy4-flash EP group count");
        return RoutedLayout {
            geometry: GEOMETRY,
            width: split.width,
            experts,
            routed,
            spark,
        };
    }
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
