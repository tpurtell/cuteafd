//! The routed experts of the official Ling-3.3-flash checkpoint: E4M3 with one F32 scale per 128 x 128 block, run as
//! stored by the shared FP8 expert kernels, and what they allocate on the cards and on the Sparks.
//!
//! Two packages, one per activation: `fp8-ling33` (`L4..63`) and `fp8-ling33_post10` (`L64..71`, clamp 10). Every Spark
//! holds a slice of every expert, as whole blocks of 128 of the 1280 intermediate rows, for 1 to 8 Sparks. Where 10 blocks
//! do not divide evenly, the wider slices rotate with the layer.
use super::{catalog::Catalog, routed::{ActivationClass, GEOMETRY}, Ling33Config};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_geometry::SparkWorkspaceBytes,
    spark_executions::{segment_input_bytes, wave_staging_layout, MAX_MERGED_UNITS},
    OwnerBytes, SparkExecutions,
};
use cuteafd_loader_placement::{
    formats::fp8_experts::{ExpertFormat, Fp8ExpertTensors, Slicing},
    placement::rtx_onboard::{fp8_package, fp8_workspace_requests},
    plan::{
        checkpoint::{Checkpoint, CheckpointView},
        experts_core::{spark_recipe, SparkRecipe},
    },
    serving_capacity::{expert_weight_arena_id, fp8_expert_regions, fp8moe_workspace::fp8moe_tp2_workspace, WeightArenaLayout},
};
use cuteafd_loader_io::RoutedExpertShape;
use cuteafd_loader_plan::plan::spark_executions::admit_family;
use std::{collections::BTreeSet, path::{Path, PathBuf}};

/// Rows the FP8 expert packages of Ling-3.3 are compiled for, as `LING33_FP8_CAPACITIES` of `spark_packages.py` has them.
pub const CAPACITIES: [u32; 8] = [1, 16, 64, 128, 256, 1024, 2752, 4096];
/// Most Sparks one layer is shared by.
pub const MAX_SPARKS: usize = 8;
/// A rank owns whole scale blocks.
pub const SLICING: Slicing = Slicing::Blocks(128);

impl ActivationClass {
    /// The FP8 expert package's name for its geometry.
    pub const fn fp8_family(self) -> &'static str { cuteafd_core::ExpertGeometry::LING33_FP8_PACKAGES[self as usize].1 }
}

/// Both packages, as the plan and the Spark recipes name them.
pub fn package() -> String {
    ActivationClass::ALL.map(|class| format!("{}:fp8", class.fp8_family())).join(" + ")
}

/// The routed experts of a Ling-3.3-flash launch from the vendor's checkpoint.
#[derive(Debug, Clone)]
pub struct Fp8Bank {
    pub tensors: Fp8ExpertTensors,
    /// `PROGRAMS.json`; the `fp8/` packages lie beside it.
    pub programs: PathBuf,
    pub cards: usize,
    pub sparks: usize,
    /// Most rows in one expert batch.
    pub rows: usize,
    /// `None` without Sparks.
    pub recipe: Option<SparkRecipe>,
}

/// What one rank needs while it loads its layers, one projection after the other.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fp8Load {
    pub host: u64,
    pub pinned: u64,
}

impl Fp8Load {
    pub fn total(self) -> u64 {
        self.host + self.pinned
    }
}

/// The routed experts of `cfg`, for the shared FP8 expert reader.
pub fn shape(cfg: &Ling33Config) -> RoutedExpertShape {
    RoutedExpertShape {
        layers: cfg.layers,
        first_layer: cfg.routed_layers()[0],
        experts: cfg.experts,
        topk: cfg.topk,
        hidden: cfg.hidden,
        intermediate: cfg.moe_intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: GEOMETRY.activation,
    }
}

pub fn check_sparks(sparks: usize) -> Result<()> {
    ensure!(
        sparks <= MAX_SPARKS,
        "the official Ling-3.3-flash checkpoint runs on 0 to {MAX_SPARKS} Sparks, not on {sparks}"
    );
    Ok(())
}

/// The Spark's decode and prefill programs for these rows.
pub fn spark_executions(rows: usize, decode_rows: usize, waves: usize) -> Result<SparkExecutions> {
    admit_family(crate::plan::ID, &CAPACITIES, Some(decode_rows.try_into()?), rows as u64, waves as u64)
}

/// What an FP8 expert program takes as scratch for `rows` rows on a slice of `width` intermediate rows, at most.
///
/// The Spark packages are not on the coordinator, so nothing here can read their manifests. For every routed pair of a row
/// the scratch holds the row twice and the slice six times in bytes; the rest is index tables. The test compares it with
/// what the export recorded.
pub fn spark_scratch_bound(rows: u64, width: u64) -> u64 {
    let pairs = rows * u64::from(GEOMETRY.topk);
    (pairs * (2 * u64::from(GEOMETRY.hidden) + 6 * width)).div_ceil(8) * 9 + (1 << 20)
}

impl Fp8Bank {
    pub fn open(
        view: &CheckpointView,
        catalog: &Catalog,
        programs: &Path,
        cards: usize,
        sparks: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(matches!(cards, 1 | 2), "Ling-3.3-flash routed experts run on 1 or 2 cards, not on {cards}");
        check_sparks(sparks)?;
        let checkpoint = Checkpoint::open_metadata_view(view)?;
        Self::open_with_checkpoint(&checkpoint, catalog, programs, cards, sparks, rows)
    }

    pub fn open_with_checkpoint(
        checkpoint: &Checkpoint,
        catalog: &Catalog,
        programs: &Path,
        cards: usize,
        sparks: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(matches!(cards, 1 | 2), "Ling-3.3-flash routed experts run on 1 or 2 cards, not on {cards}");
        check_sparks(sparks)?;
        let tensors = Fp8ExpertTensors::read_with_checkpoint(shape(&catalog.cfg), checkpoint)
            .context("the routed experts of Ling-3.3-flash")?;
        Self::open_with_tensors(tensors, catalog, programs, cards, sparks, rows)
    }

    pub fn open_with_tensors(
        tensors: Fp8ExpertTensors,
        catalog: &Catalog,
        programs: &Path,
        cards: usize,
        sparks: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(matches!(cards, 1 | 2), "Ling-3.3-flash routed experts run on 1 or 2 cards, not on {cards}");
        check_sparks(sparks)?;
        let cfg = &catalog.cfg;
        ensure!(
            tensors.format() == ExpertFormat::Fp8Block128,
            "the routed experts of the official Ling-3.3-flash checkpoint are FP8, not {:?}",
            tensors.format()
        );
        for layer in cfg.routed_layers() {
            ensure!(
                tensors.activation(layer) == cfg.activation(layer, false),
                "layer {layer}: the expert reader has activation {:?}, the configuration {:?}",
                tensors.activation(layer),
                cfg.activation(layer, false)
            );
        }
        let recipe = (sparks > 0).then(|| spark_recipe(&package(), cfg.moe_intermediate, sparks)).transpose()?;
        if let Some(recipe) = &recipe {
            ensure!(recipe.slicing == SLICING, "the Spark recipe slices Ling-3.3-flash by {:?}", recipe.slicing);
        }
        let bank = Self { tensors, programs: programs.into(), cards, sparks, rows, recipe };
        bank.card_workspace(&ActivationClass::ALL)?;
        Ok(bank)
    }

    /// The scratch and the output on one card. Its expert launches run one after the other, both packages in the same
    /// scratch, however many prefill units are in flight.
    pub fn card_workspace(&self, classes: &[ActivationClass]) -> Result<[u64; 2]> {
        let mut widest = 0;
        for class in classes {
            let requests =
                fp8_workspace_requests(&self.tensors, Some(&self.programs), self.rows as u64, self.cards, class.fp8_family())?;
            widest = widest.max(requests[0]);
        }
        if classes.is_empty() {
            return Ok([0, 0]);
        }
        let (scratch, output, _) =
            fp8moe_tp2_workspace(widest.try_into()?, self.tensors.shape().hidden, self.rows)?;
        Ok([scratch as u64, output as u64])
    }

    /// The cards' programs for the layers of `class`, which the workspace above was read from.
    pub fn card_package(&self, class: ActivationClass) -> Result<PathBuf> {
        Ok(fp8_package(&self.tensors, Some(&self.programs), class.fp8_family())?.join(format!("tp{}", self.cards)))
    }

    /// Weights and scales of `layer` on rank `rank` of `world`, as every loader lays them out.
    pub fn regions(&self, layer: usize, world: usize, rank: usize) -> Result<Vec<(String, usize)>> {
        fp8_expert_regions(&self.tensors, &[layer], world, rank, SLICING)
    }

    /// The one arena of a rank's layers, whose regions are given layer by layer.
    pub fn arena(device: i32, layers: &[Vec<(String, usize)>]) -> Result<WeightArenaLayout> {
        let regions = layers.concat();
        WeightArenaLayout::new(expert_weight_arena_id("fp8", device, &regions)?, regions)
    }

    pub fn load(&self, layer: usize, world: usize, rank: usize) -> Result<Fp8Load> {
        let load = self.tensors.for_layer_metadata(layer)?.layer_load(layer, world, rank, SLICING)?;
        Ok(Fp8Load { host: load.host as u64, pinned: load.pinned as u64 })
    }

    /// How many packages Spark `rank` runs `layers` with: one for each activation at each width it has of them.
    pub fn spark_packages(&self, rank: usize, layers: &[usize]) -> Result<usize> {
        let recipe = self.recipe.as_ref().context("a launch without Sparks has no Spark packages")?;
        layers.iter().map(|&layer| {
            let width = recipe.width_for_layer(rank, layer).with_context(|| format!("the Spark recipe has no rank {rank}"))?;
            Ok((width, self.tensors.layer_package_family(layer)?))
        }).collect::<Result<BTreeSet<_>>>().map(|packages| packages.len())
    }

    /// What the executions of one Spark allocate for `packages`, as the worker sums it: the scratch once for each
    /// execution, inputs, routes and outputs for each package.
    pub fn spark_workspace(&self, executions: &SparkExecutions, packages: usize) -> Result<SparkWorkspaceBytes> {
        let recipe = self.recipe.as_ref().context("a launch without Sparks has no Spark workspace")?;
        let width = *recipe.stored_widths.iter().max().context("the Spark recipe has no ranks")? as u64;
        let (hidden, topk) = (self.tensors.shape().hidden, self.tensors.shape().topk);
        let row = u32::try_from(hidden + hidden / 32)?;
        executions
            .workspace_bytes(|extent| {
                let capacity = extent.capacity as usize;
                let mut rows = u64::from(extent.compiled);
                let mut io = cuteafd_ffi::fp8_moe::fp8_slot_io_bytes(hidden, topk, true, false, capacity)? as u64;
                let mut pinned = u64::from(extent.staging_rows) * topk as u64 * 8;
                // Two prefill units that wait together run in one launch, which reads its rows by address.
                if let Some(merged) = extent.segment_rows() {
                    rows = rows.max(u64::from(merged));
                    let staging = wave_staging_layout(extent, row, topk.try_into()?, MAX_MERGED_UNITS)
                        .context("Spark wave staging overflow")?;
                    let staged = extent.staged_rows().context("a merged prefill wave has no staged rows")?;
                    let input = segment_input_bytes(extent.capacity, staged, row, None).context("Spark wave input overflow")?;
                    io += staging.table_bytes + input - u64::from(extent.capacity) * u64::from(row);
                    pinned += staging.pinned_per_unit;
                }
                Ok::<_, anyhow::Error>(OwnerBytes {
                    scratch: spark_scratch_bound(rows, width),
                    io: io * packages as u64,
                    pinned_staging: pinned * packages as u64,
                })
            })?
            .context("Spark workspace overflow")
    }
}
