//! Routed-expert package layouts this build's packagers produce, and the
//! slice arithmetic the expert staging uses. The planner's placement check
//! reads these, so it accepts exactly the layouts an image can carry.
//!
//! Export coverage is checkpoint-provenanced data shared with the packagers.
//! Admission compares descriptor ABI and native-unit width classes, retaining
//! real native-role geometry restrictions and deprecated NVFP4 coverage.

/// Spark worlds the expert transport runs.
pub const TRANSPORT_WORLDS: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// The stored intermediate slice of the widest rank of `tp`: whole `block`-row
/// blocks, as evenly as the blocks allow, padded to 128 rows. `None` when the
/// intermediate does not split into whole blocks over `tp` ranks.
/// `formats::fp8_experts::Fp8ExpertTensors::slice` stages exactly this width.
pub fn stored_slice(intermediate: usize, block: usize, tp: usize) -> Option<usize> {
    (tp > 0 && block > 0 && intermediate % block == 0 && intermediate / block >= tp)
        .then(|| ((intermediate / block).div_ceil(tp) * block).div_ceil(128) * 128)
}

/// A build recipe is independent of the coordinator's installed package tree.
/// Generic exact-width packages use one program per distinct rank extent;
/// native MXFP4 names its distinct logical/storage artifacts; NVFP4 stays frozen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkRecipe {
    pub slicing: crate::formats::fp8_experts::Slicing,
    pub widths: Vec<usize>,
    pub stored_widths: Vec<usize>,
    pub rule: cuteafd_core::tp_units::UnitRule,
    pub required_layouts: Vec<String>,
    pub native_artifacts: Vec<cuteafd_core::tp_units::NativeArtifact>,
    /// True when the package entry is backed by `scripts/build/spark-package-ranges.json`.
    pub exported: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InstalledSparkRecipeRefusal {
    #[error("missing installed Spark package artifact: {0}")]
    MissingArtifact(std::path::PathBuf),
    #[error("native Spark artifacts require shared-library metadata attestation, not a generic package directory")]
    NativeAttestationRequired,
    #[error("padded Spark storage conflicts with the recipe's unequal exact rank widths")]
    PaddedExactMismatch,
    #[error("Spark rank {rank} selected width {selected}, but the recipe requires {expected}")]
    WidthMismatch { rank: usize, selected: usize, expected: usize },
    #[error("Spark rank {rank} is outside recipe world {world}")]
    InvalidRank { rank: usize, world: usize },
}

impl SparkRecipe {
    fn same_ownership(&self, other: &Self) -> bool {
        let slicing_matches = self.slicing == other.slicing
            || (matches!(self.slicing, crate::formats::fp8_experts::Slicing::Blocks(_))
                && matches!(other.slicing, crate::formats::fp8_experts::Slicing::Blocks(_))
                && self.rule == cuteafd_core::tp_units::UnitRule::Contiguous
                && other.rule == cuteafd_core::tp_units::UnitRule::Contiguous);
        // Different native scale units can describe the same exact contiguous
        // source ranges in mixed-format layers; storage and packages must agree.
        slicing_matches && self.widths == other.widths && self.stored_widths == other.stored_widths && self.rule == other.rule
            && self.required_layouts == other.required_layouts && self.native_artifacts == other.native_artifacts
    }

    pub fn rank_for_layer(&self, rank: usize, layer: usize) -> usize {
        if self.rule == cuteafd_core::tp_units::UnitRule::LayerRotation {
            (rank + self.widths.len() - layer % self.widths.len()) % self.widths.len()
        } else { rank }
    }

    pub fn width_for_layer(&self, rank: usize, layer: usize) -> Option<usize> {
        if rank >= self.widths.len() { return None; }
        self.widths.get(self.rank_for_layer(rank, layer)).copied()
    }

    pub fn stored_width_for_layer(&self, rank: usize, layer: usize) -> Option<usize> {
        if rank >= self.widths.len() { return None; }
        self.stored_widths.get(self.rank_for_layer(rank, layer)).copied()
    }

    /// Validate an explicit Spark package root, never the coordinator tree.
    /// Installation can narrow a registered recipe but cannot create one.
    pub fn validate_installed(&self, root: &std::path::Path, rank: usize,
        selected_slicing: crate::formats::fp8_experts::Slicing, selected_width: usize)
        -> Result<(), InstalledSparkRecipeRefusal> {
        if !self.native_artifacts.is_empty() { return Err(InstalledSparkRecipeRefusal::NativeAttestationRequired); }
        if matches!(self.slicing, crate::formats::fp8_experts::Slicing::Blocks(_))
            && selected_slicing != self.slicing && self.widths.windows(2).any(|pair| pair[0] != pair[1]) {
            return Err(InstalledSparkRecipeRefusal::PaddedExactMismatch);
        }
        let expected = *self.stored_widths.get(rank).ok_or(InstalledSparkRecipeRefusal::InvalidRank {
            rank, world: self.widths.len(),
        })?;
        if selected_width != expected {
            return Err(InstalledSparkRecipeRefusal::WidthMismatch { rank, selected: selected_width, expected });
        }
        for layout in &self.required_layouts {
            let directory = root.join(layout);
            let artifact = directory.join("libcuteafd_fp8moe.so");
            let installed = if layout.contains("-rank") {
                // EXL3 links one module per capacity beneath each rank layout.
                std::fs::read_dir(&directory).ok().is_some_and(|entries| entries.flatten().any(|entry|
                    entry.file_name().to_str().is_some_and(|name| name.starts_with('m'))
                        && entry.path().join("libcuteafd_exl3.so").is_file()))
            } else { artifact.is_file() };
            if !installed {
                return Err(InstalledSparkRecipeRefusal::MissingArtifact(if layout.contains("-rank") {
                    directory
                } else { artifact }));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SparkRecipeRefusal {
    #[error("geometry-invalid: intermediate {intermediate} cannot give {world} ranks nonempty whole-{block} row slices")]
    GeometryInvalid { intermediate: usize, world: usize, block: usize },
    #[error("missing Spark package recipe: {package} TP{world}; export its balanced per-rank widths in package_exl3_aot.py (EXL3) or package_fp8_moe_aot.py (FP8/NVFP4), register spark_recipe, and include those layouts in the Spark image")]
    MissingPackage { package: String, world: usize },
    #[error("unknown Spark package recipe: {0}")]
    UnknownPackage(String),
    #[error("mixed Spark packages {package} require incompatible row ownership at TP{world}")]
    IncompatiblePackages { package: String, world: usize },
    #[error("{0}")]
    Placement(cuteafd_core::tp_units::UnitMapError),
    #[error("{package} TP{world} splits the intermediate unevenly, which needs compact EXL3 storage; FITQ routed experts have no compact form, so use a Spark count that divides the H128 units evenly")]
    UnevenFitq { package: String, world: usize },
    #[error("{package} TP{world} splits the intermediate unevenly, which needs compact EXL3 storage; Qwen4 MoE Spark layouts have none, so use a Spark count that divides the H128 units evenly (1, 2 or 4)")]
    UnevenWorld { package: String, world: usize },
    #[error("{package} TP{world}: Qwen4 MoE MCG/MUL1 K2/K3 and FITQ t2p5 EXL3 experts have no Spark layouts yet (#630, #631); the packager builds their even-world SM121 exports, but every routed layer stays on the RTX coordinators (--spark-ranks 0). The K4 packages and FITQ SyAv K2/K3 run on 1, 2 or 4 Sparks (#614, #726)")]
    Qwen4MoeK23Spark { package: String, world: usize },
}

/// Typed Spark recipe of a unit-major package (`qwen4moe:fp8`): each rank stores the
/// whole native units it owns of every present expert, packed in global expert order
/// behind a compact per-expert first-unit lookup, and binds one routed program per
/// static `(units per present expert, owned units)` rank geometry. Rank extents vary by
/// expert and layer, so a fixed-width [`SparkRecipe`] cannot describe this package.
/// The Spark runtime packs exactly these maps (`moe_experts::ExpertArena`); the sealed
/// ProgramKit attests each rank-layer binding when the placement adapter solves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitLookupRecipe {
    pub package: &'static str,
    pub world: usize,
    pub experts: usize,
    pub unit_columns: usize,
    pub units_per_expert: usize,
    pub rule: cuteafd_core::tp_units::UnitRule,
    /// Every static rank geometry `(units per present expert, owned units)` over all layer rotations.
    pub rank_geometries: std::collections::BTreeSet<(usize, usize)>,
}

impl UnitLookupRecipe {
    /// The unit map and compact lookup of `rank` in `layer`, as the Spark arena packs it.
    pub fn rank_layer(&self, rank: usize, layer: usize)
        -> Result<(cuteafd_core::tp_units::RankUnits, cuteafd_core::tp_units::CompactUnits), cuteafd_core::tp_units::UnitMapError> {
        let map = cuteafd_core::tp_units::RankUnits::new(self.rule, self.experts,
            self.units_per_expert * self.unit_columns, self.unit_columns, layer, self.world, rank)?;
        let compact = map.compact_first_units()?;
        Ok((map, compact))
    }

    /// The widest rank-layer's share of the routed source bytes.
    pub fn widest_share(&self) -> f64 {
        let widest = self.rank_geometries.iter().map(|&(_, owned)| owned).max().unwrap_or(0);
        widest as f64 / (self.experts * self.units_per_expert) as f64
    }
}

/// A Spark package recipe and its storage kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparkPackageRecipe {
    FixedWidth(SparkRecipe),
    UnitLookup(UnitLookupRecipe),
    /// Exact-width EXL3 activation classes indexed by the Spark union.
    LingBanks { widest: usize },
}

/// Resolve the registered storage kind before trying the generic package layouts.
pub fn spark_package_recipe(package: &str, intermediate: usize, world: usize)
    -> Result<SparkPackageRecipe, SparkRecipeRefusal> {
    let key = package.split_whitespace().next().unwrap_or(package);
    if !package.contains(" + ") && key == super::families::ling3::PACKAGE_EXL3 {
        use crate::families::ling3::weights::BLOCK;
        if intermediate != 1280 || !TRANSPORT_WORLDS.contains(&world) {
            return Err(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block: BLOCK });
        }
        return Ok(SparkPackageRecipe::LingBanks { widest: (intermediate / BLOCK).div_ceil(world) * BLOCK });
    }
    if !package.contains(" + ") && key == crate::placement::families::qwen4::moe_experts::PACKAGE {
        return qwen4moe_recipe(intermediate, world).map(SparkPackageRecipe::UnitLookup);
    }
    spark_recipe(package, intermediate, world).map(SparkPackageRecipe::FixedWidth)
}

/// `qwen4moe:fp8`: 256 experts of four 128-column E4M3 units (FP32 128x128 scales).
/// Every transport world gives each rank-layer one uniform present-expert count.
fn qwen4moe_recipe(intermediate: usize, world: usize) -> Result<UnitLookupRecipe, SparkRecipeRefusal> {
    use cuteafd_core::tp_units::unit_lookup_rule;
    const UNIT: usize = 128;
    let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
    let units = geometry.intermediate as usize / UNIT;
    if intermediate != geometry.intermediate as usize || !TRANSPORT_WORLDS.contains(&world) {
        return Err(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block: UNIT });
    }
    let mut recipe = UnitLookupRecipe {
        package: crate::placement::families::qwen4::moe_experts::PACKAGE,
        world,
        experts: geometry.experts as usize,
        unit_columns: UNIT,
        units_per_expert: units,
        rule: unit_lookup_rule(units, world),
        rank_geometries: Default::default(),
    };
    // Ownership depends on the layer only modulo the world.
    for layer in 0..world {
        for rank in 0..world {
            let (_, compact) = recipe.rank_layer(rank, layer).map_err(SparkRecipeRefusal::Placement)?;
            recipe.rank_geometries.insert((compact.units_per_present, compact.owned_units()));
        }
    }
    Ok(recipe)
}

/// Enumerate recipes from the format policy and checkpoint geometry.
pub fn spark_worlds(package: &str, intermediate: usize) -> Vec<usize> {
    TRANSPORT_WORLDS.into_iter().filter(|&world| spark_recipe(package, intermediate, world).is_ok()).collect()
}

/// Validate every hosted routed operand against its checkpoint family and derive
/// one qualified storage recipe without inspecting any installed package tree.
pub fn checkpoint_spark_recipe(checkpoint: &super::Checkpoint, world: usize, layers: &[usize]) -> anyhow::Result<SparkRecipe> {
    checkpoint_spark_recipe_impl(checkpoint, world, layers, false)
}

/// Header validation for Ergo's private, source-locked native registry only.
/// The generic serving package registry remains strict. The caller must
/// subsequently bind every actual typed program before admitting storage.
pub fn checkpoint_ergo_native_recipe(checkpoint: &super::Checkpoint, world: usize, layers: &[usize]) -> anyhow::Result<SparkRecipe> {
    checkpoint_spark_recipe_impl(checkpoint, world, layers, true)
}

fn checkpoint_spark_recipe_impl(checkpoint: &super::Checkpoint, world: usize, layers: &[usize],
    ergo_native: bool) -> anyhow::Result<SparkRecipe> {
    use anyhow::{ensure, Context};
    let family = super::family::detect(checkpoint).context("Spark admission: unsupported checkpoint family")?;
    ensure!(!ergo_native || family.id() == "ergo", "native Ergo recipe requires an Ergo checkpoint");
    let model = family.open(checkpoint)?;
    let intermediate = model.spec().moe.as_ref().context("Spark admission: checkpoint has no routed experts")?.intermediate;
    ensure!(!layers.is_empty() && layers.windows(2).all(|pair| pair[0] < pair[1]),
        "Spark admission: hosted layers must be nonempty, sorted and unique");
    for &layer in layers {
        ensure!(model.spec().layers.get(layer).is_some_and(|spec| spec.ffn == super::spec::FfnKind::Moe),
            "Spark admission: hosted layer {layer} is not a routed target layer");
    }
    let modelopt = crate::formats::modelopt::ModelOpt::read(&checkpoint.snapshot, &checkpoint.config)?;
    let required = super::files::required_tensors(checkpoint, super::files::ReadRole::Spark { rank: 0, world })?
        .into_iter().filter(|name| family.classify(model.spec(), name)
            .and_then(|role| role.layer).is_some_and(|layer| layers.binary_search(&layer).is_ok()))
        .collect::<std::collections::BTreeSet<_>>();
    for &layer in layers {
        ensure!(required.iter().any(|name| family.classify(model.spec(), name)
            .is_some_and(|role| role.layer == Some(layer))),
            "Spark admission: hosted layer {layer} has no routed expert headers");
    }
    let tensors = checkpoint.tensors.iter().filter(|tensor| required.contains(&tensor.meta.name))
        .cloned().collect::<Vec<_>>();
    let present = tensors.iter().map(|tensor| tensor.meta.name.as_str()).collect::<std::collections::BTreeSet<_>>();
    for name in &required {
        ensure!(present.contains(name.as_str()), "Spark admission: missing routed expert tensor header {name}");
    }
    let groups = super::format::group_by_stem(&tensors);
    ensure!(!groups.is_empty(), "Spark admission: missing routed expert tensor headers");
    let mut selected: Option<(String, SparkRecipe)> = None;
    for (stem, members) in groups {
        let member = members.values().next().context("Spark admission: empty routed operand")?;
        let role = family.classify(model.spec(), &member.meta.name)
            .context("Spark admission: routed operand lost its family role")?;
        let mut operand = super::format::detect(&members)?;
        if let Some(modelopt) = &modelopt {
            modelopt.check(&stem, &operand).map_err(anyhow::Error::msg)
                .with_context(|| format!("Spark admission tensor {stem}"))?;
        }
        model.accepts(&role, &stem, &mut operand).map_err(anyhow::Error::msg)
            .with_context(|| format!("Spark admission tensor {stem}"))?;
        let contract = model.experts(&operand)
            .with_context(|| format!("Spark admission tensor {stem}: no package for {}", operand.label()))?;
        let recipe = if ergo_native {
            // Actual SM121 registry has K32 native widths 1024, 672 and
            // 704 (MXFP4 TP4/6), and K128 widths 512/640/768/1024/2048/4096
            // for single-tier K4 MUL1. Pre-export sizing alone is not serving.
            let supported = if operand.is_mxfp4(32) {
                contract.package == "ergo:mxfp4" && crate::families::ergo::NativeSparkFormat::Mxfp4.supports(world)
            } else {
                operand.exl3_routed() == Some((4, crate::Exl3Codebook::Mul1))
                    && contract.package == "ergo:exl3-k45-mul1"
                    && crate::families::ergo::NativeSparkFormat::Exl3.supports(world)
            };
            ensure!(supported, "Ergo native Spark registry has no exact checkpoint program for {} TP{world}", contract.package);
            spark_recipe(&contract.package, intermediate, world)
        } else {
            spark_serving_recipe(&contract.package, intermediate, world)
        }.with_context(|| format!("Spark admission tensor {stem}"))?;
        ensure!(selected.as_ref().is_none_or(|(previous_pkg, previous)| {
            previous.same_ownership(&recipe)
                && (!previous_pkg.contains(":exl3-") || previous_pkg == &contract.package)
        }), "Spark admission tensor {stem}: routed formats require conflicting Spark recipes");
        selected = Some((contract.package, recipe));
    }
    selected.map(|(_, recipe)| recipe).context("Spark admission: missing routed expert storage recipe")
}

use cuteafd_core::tp_units::package_width_keys;

/// Central pre-export Spark slicing/world contract for Ergo (`ergo:mxfp4` TP2..=8 K32,
/// `ergo:exl3` TP1/2/4/6/7/8 K128 matching the exported `ergo_exl3_rank` widths) used
/// only when `spark-package-ranges.json` does not yet carry an exported Ergo entry.
/// Shared with header-only exact slicing in `formats::fp8_experts`. MXFP4's
/// provisional arithmetic/storage worlds are wider than the executable native
/// registry; serving admission uses `NativeSparkFormat::worlds`.
pub(crate) fn pre_export_ergo_policy(mxfp4: bool) -> (cuteafd_core::tp_units::NativeLayout, Vec<usize>, usize) {
    let unit = if mxfp4 { 32 } else { 128 };
    let exact_worlds = if mxfp4 { vec![2, 3, 4, 5, 6, 7, 8] }
        else { crate::families::ergo::NativeSparkFormat::Exl3.worlds().to_vec() };
    let policy = cuteafd_core::tp_units::NativeLayout {
        unit_columns: unit,
        legacy_unit_columns: unit,
        coverage_unit_columns: unit,
        storage_alignment: unit,
        exact_worlds: exact_worlds.clone(),
    };
    (policy, exact_worlds, 4096)
}

/// Whether `package` (`family:format`) is backed by an exported entry in
/// `scripts/build/spark-package-ranges.json` rather than a pre-export layout policy.
pub fn has_exported_spark_package(package: &str) -> bool {
    let key = package.split_whitespace().next().unwrap_or(package);
    let Some((family, format)) = key.split_once(':') else { return false; };
    let normalized = if format.starts_with("exl3-") { "exl3" } else if format == "nvfp4a4" { "nvfp4" } else { format };
    !cuteafd_core::tp_units::spark_package_entry(&format!("{family}:{normalized}"))["native_layout"].is_null()
}

/// Exported recipes admitted for Spark serving execution. Unlike `spark_recipe`,
/// provisional pre-export sizing policies are refused until package exports land.
pub fn spark_serving_recipe(package: &str, intermediate: usize, world: usize) -> Result<SparkRecipe, SparkRecipeRefusal> {
    if package.contains(" + ") {
        let mut packages = package.split(" + ");
        let first_key = packages.next().expect("nonempty package list");
        let first = spark_serving_recipe(first_key, intermediate, world)?;
        for key in packages {
            let other = spark_serving_recipe(key, intermediate, world)?;
            if !first.same_ownership(&other) || (first_key.contains(":exl3-") && key != first_key) {
                return Err(SparkRecipeRefusal::IncompatiblePackages { package: package.into(), world });
            }
        }
        return Ok(first);
    }
    let recipe = spark_recipe(package, intermediate, world)?;
    if !recipe.exported {
        let key = package.split_whitespace().next().unwrap_or(package);
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    }
    Ok(recipe)
}

/// Registered recipes only: optional installation checks cannot widen this set.
/// Step-5 TP6 geometry is registered for qualification; its hardware gate is pending.
/// Package availability is separate from the CPU-qualified transport range.
pub fn spark_recipe(package: &str, intermediate: usize, world: usize) -> Result<SparkRecipe, SparkRecipeRefusal> {
    use crate::formats::fp8_experts::Slicing;
    if package.contains(" + ") {
        let mut packages = package.split(" + ");
        let first_key = packages.next().expect("nonempty package list");
        let mut first = spark_recipe(first_key, intermediate, world)?;
        for key in packages {
            let other = spark_recipe(key, intermediate, world)?;
            if !first.same_ownership(&other) || (first_key.contains(":exl3-") && key != first_key) {
                return Err(SparkRecipeRefusal::IncompatiblePackages { package: package.into(), world });
            }
            first.exported &= other.exported;
        }
        return Ok(first);
    }
    let key = package.split_whitespace().next().unwrap_or(package);
    let (family, format) = key.split_once(':').ok_or_else(|| SparkRecipeRefusal::UnknownPackage(package.into()))?;
    // Its per-expert compact first-unit lookup has a separate typed recipe
    // (`spark_package_recipe`). A fixed-width serving recipe cannot describe or attest
    // this package, even at matching widths.
    if key == crate::placement::families::qwen4::moe_experts::PACKAGE {
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    }
    // Qwen4 MoE MC MCG/MUL1 K2 and FITQ t2p5/t3 packages have Spark exports but no Spark layouts
    // yet (#630, #631); the K4 packages (#614) and FITQ SyAv K2/K3 (#726) take the even worlds below.
    if family == "qwen4moe" && matches!(format, "exl3-k23" | "exl3-k23-mul1" | "exl3-k2p53-fitq") {
        return Err(SparkRecipeRefusal::Qwen4MoeK23Spark { package: key.into(), world });
    }
    let native = matches!(family, "v41" | "dsv4f" | "dsv4p");
    // MC-FITQ routed experts ship t4/t6 per geometry (exl3-glmf-k46-fitq, exl3-qwen4moe-k46-fitq)
    // and Qwen4 MoE SyAv t2/t3 (exl3-qwen4moe-k23-fitq, #726).
    let fitq = (format == "exl3-k46-fitq" && matches!(family, "glmf" | "qwen4moe"))
        || (family == "qwen4moe" && format == "exl3-k23-fitq");
    let exl3_tiers = format.strip_prefix("exl3-k").map(|rest| rest.strip_suffix("-mul1").unwrap_or(rest));
    let exl3 = fitq || exl3_tiers.is_some_and(|bits| (1..=2).contains(&bits.len())
        && bits.bytes().all(|bit| (b'2'..=b'6').contains(&bit))
        && (bits.len() == 1 || bits.as_bytes()[0] != bits.as_bytes()[1]))
        && (matches!(family, "dsv4p" | "glm" | "glmf" | "qwen4" | "kimik3" | "step5" | "muse" | "ml4" | "inkling2")
            || (matches!(family, "hy4f" | "hy4") && format.ends_with("-mul1"))
            // Qwen4 MoE MC quants: K4 experts on the two-tier K4/K5 MCG or MUL1 package.
            || (family == "qwen4moe" && matches!(format, "exl3-k45" | "exl3-k45-mul1"))
            // K4 checkpoint uses the two-tier K4/K5 MUL1 AOT package.
            // This is placement-only, not a serving-readiness switch.
            || (family == "ernie55f" && format == "exl3-k45-mul1")
            || (family == "ergo" && matches!(format, "exl3-k45-mul1" | "exl3-k4-mul1")));
    let nvfp4 = (matches!(format, "nvfp4" | "nvfp4a4") && matches!(family, "v41" | "glm" | "glmf" | "qwen4" | "minimax" | "inkling2"))
        || (family == "step5" && format == "nvfp4");
    // Inkling 2 MXFP8 experts (E4M3 + UE8M0 K32, W8A8) are an FP8-family package with a K32 wire.
    let mxfp8 = format == "mxfp8" && family == "inkling2";
    let mxfp4 = (format == "mxfp4" && (native || family == "ergo")) || (format == "fp8" && matches!(family, "mimof" | "mimop"));
    let fp8 = format == "fp8" && matches!(family, "mimo" | "glm" | "glmf" | "qwen4" | "step5");
    let bf16 = family == "step5" && format == "bf16";
    if !(exl3 || nvfp4 || mxfp4 || fp8 || bf16 || mxfp8) {
        return Err(SparkRecipeRefusal::UnknownPackage(package.into()));
    }
    let coverage_key = format!("{family}:{}", if exl3 { "exl3" } else if nvfp4 { "nvfp4" } else { format });
    let coverage = cuteafd_core::tp_units::spark_package_entry(&coverage_key);
    let exported = !coverage["native_layout"].is_null();
    let (policy, worlds, packaged_intermediate) = if exported {
        let policy = cuteafd_core::tp_units::native_layout(family, format);
        let worlds = coverage["worlds"].as_array().map(|values| values.iter()
            .filter_map(|value| value.as_u64().map(|value| value as usize)).collect::<Vec<_>>()).unwrap_or_default();
        let packaged_intermediate = coverage["intermediate"].as_u64().unwrap_or(0) as usize;
        (policy, worlds, packaged_intermediate)
    } else if family == "ergo" {
        pre_export_ergo_policy(mxfp4)
    } else {
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    };
    let block = if native && mxfp4 {
        cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world)
    } else { policy.ownership_unit(intermediate, world) };
    if !(1..=8).contains(&world) || intermediate == 0 || intermediate % block != 0 || intermediate / block < world {
        return Err(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block });
    }
    // Qwen4 MoE Spark layouts have no compact EXL3 storage for any codebook: only the worlds
    // that split its four H128 blocks evenly (1, 2, 4).
    if exl3 && family == "qwen4moe" && intermediate / block % world != 0 {
        return Err(SparkRecipeRefusal::UnevenWorld { package: key.into(), world });
    }
    // Retired packages cannot acquire new aliases without a rebuild. Their
    // exported worlds, not historical fidelity/card admission, remain usable.
    if coverage["deprecated"].as_bool() == Some(true) && !worlds.contains(&world) {
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    }
    let required = package_width_keys(intermediate, block, world, exl3, native, nvfp4 && !policy.exact_storage(world));
    let available = worlds.iter().flat_map(|&count|
        package_width_keys(packaged_intermediate, if native && mxfp4 { block } else { policy.ownership_unit(packaged_intermediate, count) },
            count, exl3, native, nvfp4 && !policy.exact_storage(count)))
        .collect::<std::collections::BTreeSet<_>>();
    if required.is_empty() || !required.iter().all(|width| available.contains(width)) {
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    }
    let compact = exl3 && intermediate / block % world != 0;
    // The FITQ kernels run over resident per-expert weights with no compact form.
    if fitq && compact {
        return Err(SparkRecipeRefusal::UnevenFitq { package: key.into(), world });
    }
    // EXL3 gathers whole trellis units per expert. Fixed-width kernels instead
    // rotate contiguous native-unit ranges by layer, retaining NVFP4 padding.
    let rule = if compact { cuteafd_core::tp_units::UnitRule::Rotated }
        else { cuteafd_core::tp_units::layer_rule(intermediate / block, world) };
    let native_artifacts = if native && mxfp4 {
        let hidden = match family { "v41" => 5120, "dsv4f" => 4096, "dsv4p" => 7168, _ => unreachable!() };
        cuteafd_core::tp_units::native_spark_artifacts(hidden, intermediate, world)
            .map_err(SparkRecipeRefusal::Placement)?
    } else { Vec::new() };
    let exact = policy.exact_storage(world) || exl3 || mxfp4
        || (!native && (!nvfp4 || intermediate % (policy.storage_alignment * world) == 0));
    let widths = if compact {
        vec![(intermediate / block).div_ceil(world) * block; world]
    } else if exact {
        (0..world).map(|rank| cuteafd_core::tp_units::RankUnits::new(rule, 1, intermediate, block, 0, world, rank)
            .map(|map| map.resident_units() * block).map_err(SparkRecipeRefusal::Placement)).collect::<Result<Vec<_>, _>>()?
    } else {
        vec![stored_slice(intermediate, block, world)
            .ok_or(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block })?; world]
    };
    let stored_widths: Vec<usize> = widths.iter().map(|&logical| {
        if !native_artifacts.is_empty() {
            native_artifacts.iter().find(|artifact| artifact.logical == logical).expect("derived artifact").stored
        } else if mxfp4 {
            let hidden = match family {
                "mimop" => 6144,
                "ergo" => 8192,
                _ => 4096,
            };
            cuteafd_core::mxfp4_layouts::generic_stored_width(hidden, logical)
        } else { logical }
    }).collect();
    let required_layouts = if !native_artifacts.is_empty() {
        native_artifacts.iter().map(|artifact| artifact.name.clone()).collect()
    } else if exl3 {
        let tag = if compact { "-compact" } else { "" };
        (0..world).map(|rank| format!("tp{world}{tag}-rank{rank}")).collect()
    } else if exact && (widths.iter().any(|width| *width != widths[0])
        || policy.exact_storage(world)) {
        let mut unique = stored_widths.clone(); unique.sort_unstable_by(|a, b| b.cmp(a)); unique.dedup();
        unique.into_iter().map(|width| format!("tp{world}-w{width}")).collect()
    } else { vec![format!("tp{world}")] };
    Ok(SparkRecipe { slicing: if exact { Slicing::Blocks(block) } else { Slicing::Padded }, widths, stored_widths, rule, required_layouts, native_artifacts, exported })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_spark_recipe(checkpoint: &super::super::Checkpoint, world: usize) -> anyhow::Result<SparkRecipe> {
        let family = super::super::family::detect(checkpoint).unwrap();
        let model = family.open(checkpoint)?;
        let layers = model.spec().layers.iter().enumerate()
            .filter_map(|(layer, spec)| (spec.ffn == super::super::spec::FfnKind::Moe).then_some(layer)).collect::<Vec<_>>();
        super::checkpoint_spark_recipe(checkpoint, world, &layers)
    }

    #[test]
    fn ernie55_flash_only_admits_published_mul1_spark_recipe() {
        use crate::formats::fp8_experts::Slicing;
        let package = "ernie55f:exl3-k45-mul1";
        assert_eq!(spark_worlds(package, 2048), (1..=8).collect::<Vec<_>>());
        let eight = spark_recipe(package, 2048, 8).unwrap();
        assert_eq!(eight.slicing, Slicing::Blocks(128));
        assert_eq!(eight.widths, vec![256; 8]);
        assert_eq!(eight.stored_widths, vec![256; 8]);
        assert_eq!(eight.required_layouts, (0..8).map(|rank| format!("tp8-rank{rank}")).collect::<Vec<_>>());
        for wrong in ["ernie55f:exl3-k4", "ernie55f:exl3-k4-mul1", "ernie55f:exl3-k5-mul1", "ernie55f:fp8"] {
            assert!(matches!(spark_recipe(wrong, 2048, 8), Err(SparkRecipeRefusal::UnknownPackage(_))));
        }
        assert!(spark_recipe(package, 2048, 9).is_err());
    }

    #[test]
    fn ergo_pre_export_policy_stays_explicit_and_shared_without_claiming_exported_registry() {
        use crate::formats::fp8_experts::Slicing;
        assert!(!has_exported_spark_package("ergo:mxfp4"));
        assert!(has_exported_spark_package("ergo:exl3-k45-mul1"));
        assert!(has_exported_spark_package("muse:exl3-k45"));
        let muse = spark_recipe("muse:exl3-k45", 4096, 4).unwrap();
        assert!(muse.exported);
        assert_eq!(spark_serving_recipe("muse:exl3-k45", 4096, 4).unwrap(), muse);

        let (mxfp4_policy, mxfp4_worlds, intermediate) = pre_export_ergo_policy(true);
        assert_eq!(intermediate, 4096);
        assert_eq!(mxfp4_worlds, vec![2, 3, 4, 5, 6, 7, 8]);
        assert!(spark_recipe("ergo:mxfp4", 4096, 1).is_err());
        for world in mxfp4_worlds {
            assert!(mxfp4_policy.exact_storage(world));
            let recipe = spark_recipe("ergo:mxfp4", 4096, world).unwrap();
            assert_eq!(recipe.slicing, Slicing::Blocks(32));
            assert!(!recipe.exported);
            assert!(matches!(
                spark_serving_recipe("ergo:mxfp4", 4096, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })
            ));
        }

        let (exl3_policy, exl3_worlds, _) = pre_export_ergo_policy(false);
        assert_eq!(exl3_worlds, vec![1, 2, 4, 6, 7, 8]);
        for world in [3, 5] {
            assert!(!exl3_policy.exact_storage(world));
            assert!(matches!(
                spark_recipe("ergo:exl3-k45-mul1", 4096, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })
            ));
            assert!(matches!(
                spark_serving_recipe("ergo:exl3-k45-mul1", 4096, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })
            ));
        }
        let exported_widths = [512, 640, 768, 1024, 2048, 4096];
        for world in exl3_worlds {
            assert!(exl3_policy.exact_storage(world));
            let recipe = spark_recipe("ergo:exl3-k45-mul1", 4096, world).unwrap();
            assert_eq!(recipe.slicing, Slicing::Blocks(128));
            assert!(recipe.exported);
            assert_eq!(
                spark_serving_recipe("ergo:exl3-k45-mul1", 4096, world).unwrap(),
                recipe
            );
            assert!(recipe.widths.iter().all(|w| exported_widths.contains(w)));
            assert!(recipe.stored_widths.iter().all(|w| exported_widths.contains(w)));
        }

        // Checkpoint/worker serving admission still rejects unexported MXFP4
        // while admitting the exported EXL3 K45 MUL1 package at TP6.
        {
            let dir = tempfile::tempdir().unwrap();
            crate::plan::testing::write_ergo_mxfp4_snapshot(dir.path());
            let headers = crate::plan::files::open_role(
                dir.path(),
                crate::plan::files::ReadRole::Spark { rank: 0, world: 4 },
            )
            .unwrap();
            let err = format!(
                "{:#}",
                super::checkpoint_spark_recipe(&headers, 4, &[1]).unwrap_err()
            );
            assert!(err.contains("ergo:mxfp4"), "expected ergo:mxfp4 refusal, got {err}");
        }
        {
            let dir = tempfile::tempdir().unwrap();
            crate::plan::testing::write_ergo_mc_snapshot(dir.path());
            let headers = crate::plan::files::open_role(
                dir.path(),
                crate::plan::files::ReadRole::Spark { rank: 0, world: 6 },
            )
            .unwrap();
            let recipe = super::checkpoint_spark_recipe(&headers, 6, &[1]).unwrap();
            assert!(recipe.exported);
            assert_eq!(recipe.widths, vec![768; 6]);
            assert_eq!(recipe.rule, cuteafd_core::tp_units::UnitRule::Rotated);
        }
    }

    #[test]
    fn minimax_nvfp4_retains_native_k16_ownership_and_h128_padding() {
        use crate::formats::fp8_experts::Slicing;
        assert!(spark_recipe("minimax:nvfp4a4", 3072, 1).is_err());
        for world in 2..=8 {
            let recipe = spark_recipe("minimax:nvfp4a4", 3072, world).unwrap();
            assert_eq!(recipe, spark_recipe("minimax:nvfp4", 3072, world).unwrap());
            assert!(recipe.widths.iter().sum::<usize>() >= 3072);
            assert!(recipe.widths.iter().all(|width| width % 16 == 0));
            assert!(recipe.stored_widths.iter().all(|width| width % 128 == 0));
            assert_eq!(recipe.slicing, if 3072 % (128 * world) == 0 { Slicing::Blocks(16) } else { Slicing::Padded });
        }
        let tp5 = spark_recipe("minimax:nvfp4a4", 3072, 5).unwrap();
        assert_eq!(tp5.widths, vec![640; 5]);
        assert_eq!(tp5.stored_widths, vec![640; 5]);
        assert_eq!(spark_recipe("minimax:nvfp4a4", 3072, 6).unwrap().widths, vec![512; 6]);
        assert!(spark_recipe("minimax:fp8", 3072, 4).is_err());
        assert!(spark_recipe("minimax:nvfp4a4", 3072, 9).is_err());
    }

    #[test]
    fn muse_slices_experts_like_every_exl3_family() {
        // I 4096 = 32 H128 units: TP4 even, TP6 compact (5 or 6 units per rank).
        let tp4 = spark_recipe("muse:exl3-k45", 4096, 4).unwrap();
        assert_eq!(tp4.widths, vec![1024; 4]);
        let tp6 = spark_recipe("muse:exl3-k45", 4096, 6).unwrap();
        assert!(tp6.required_layouts.iter().all(|l| l.starts_with("tp6-compact-rank")), "{:?}", tp6.required_layouts);
        // Odd worlds come from the shared range data (#941): a compact layout whose
        // stored width is the widest rank's ceil(32 / 5) = 7 blocks, rotated by layer.
        let tp5 = spark_recipe("muse:exl3-k45", 4096, 5).unwrap();
        assert_eq!(tp5.widths, vec![896; 5]);
        assert!(tp5.required_layouts.iter().all(|l| l.starts_with("tp5-compact-rank")), "{:?}", tp5.required_layouts);
    }

    #[test]
    fn balanced_mxfp4_tp6_rotates_one_exact_width_per_layer() {
        use cuteafd_core::tp_units::UnitRule;
        let recipe = spark_recipe("mimop:fp8", 2048, 6).unwrap();
        assert_eq!(recipe.slicing, crate::formats::fp8_experts::Slicing::Blocks(32));
        assert_eq!(recipe.rule, UnitRule::LayerRotation);
        assert_eq!(recipe.widths, [352, 352, 352, 352, 320, 320]);
        assert_eq!(recipe.stored_widths, recipe.widths);
        assert_eq!(recipe.required_layouts, ["tp6-w352", "tp6-w320"]);
        for layer in [0, 3, 40, 77] {
            let widths = (0..6).map(|rank| recipe.width_for_layer(rank, layer).unwrap()).collect::<Vec<_>>();
            assert_eq!(widths.iter().sum::<usize>(), 2048);
            assert_eq!(widths.iter().filter(|&&width| width == 352).count(), 4);
            for rank in 0..6 { assert_eq!(widths[(rank + layer) % 6], recipe.widths[rank]); }
        }
        for rank in 0..6 {
            assert_eq!((0..6).map(|layer| recipe.width_for_layer(rank, layer).unwrap()).sum::<usize>(), 2048);
        }
        assert_eq!(recipe.width_for_layer(6, 1), None);
        assert_eq!(spark_recipe("mimop:fp8", 2048, 2).unwrap().rule, UnitRule::Contiguous);
    }

    #[test]
    fn balanced_mimo_flash_tp3_rotates_exact_k32_widths() {
        use cuteafd_core::tp_units::UnitRule;
        let recipe = spark_recipe("mimof:fp8", 2048, 3).unwrap();
        assert_eq!(recipe.slicing, crate::formats::fp8_experts::Slicing::Blocks(32));
        assert_eq!(recipe.rule, UnitRule::LayerRotation);
        assert_eq!(recipe.widths, [704, 672, 672]);
        assert_eq!(recipe.required_layouts, ["tp3-w704", "tp3-w672"]);
        for layer in [0, 1, 2, 40, 77] {
            let widths = (0..3).map(|rank| recipe.width_for_layer(rank, layer).unwrap()).collect::<Vec<_>>();
            assert_eq!(widths.iter().sum::<usize>(), 2048);
            for rank in 0..3 { assert_eq!(widths[(rank + layer) % 3], recipe.widths[rank]); }
        }
        for rank in 0..3 {
            assert_eq!((0..3).map(|layer| recipe.width_for_layer(rank, layer).unwrap()).sum::<usize>(), 2048);
        }
        for world in [2, 4] {
            assert_eq!(spark_recipe("mimof:fp8", 2048, world).unwrap().rule, UnitRule::Contiguous);
        }
    }

    #[test]
    fn compact_exl3_recipe_uses_own_maximum_and_preserves_even_exports() {
        use cuteafd_core::tp_units::UnitRule;
        let recipe = spark_recipe("glm:exl3-k45", 2048, 6).unwrap();
        assert_eq!(recipe.rule, UnitRule::Rotated);
        assert_eq!(recipe.widths, [384; 6]);
        assert_eq!(recipe.required_layouts,
            (0..6).map(|rank| format!("tp6-compact-rank{rank}")).collect::<Vec<_>>());
        for (package, intermediate, world) in [("glm:exl3-k45", 2048, 4),
            ("v41:mxfp4", 2304, 6), ("step5:fp8", 1536, 6)] {
            assert_eq!(spark_recipe(package, intermediate, world).unwrap().rule, UnitRule::Contiguous);
        }
        assert_eq!(spark_recipe("glm:exl3-k34", 2048, 6).unwrap().rule, UnitRule::Rotated);
    }

    #[test]
    fn checkpoint_recipes_follow_headers_without_installed_packages() {
        use super::super::{testing as fixture, Checkpoint};
        let mut cases = vec![
            (fixture::mimo_flash_config(), fixture::mimo_flash_tensors(), "mimo:fp8", 2048, 4),
            (fixture::mimo_flash_mopd_config(), fixture::mimo_flash_mopd_tensors(), "mimof:fp8", 2048, 4),
            (fixture::mimo_pro_config(), fixture::mimo_pro_tensors(), "mimop:fp8", 2048, 6),
            (fixture::glm5_config(), fixture::glm5_tensors(|name, n, k| fixture::fp8(name, n, k, None)), "glm:fp8", 2048, 4),
            (fixture::glm5_config(), fixture::glm5_tensors(|name, n, k| fixture::exl3(name, n, k, 4)), "glm:exl3-k45", 2048, 4),
        ];
        let config = fixture::glm5_flash_config(2);
        cases.push((config.clone(), fixture::glm5_flash_tensors(&config), "glmf:fp8", 2048, 4));
        let prefix = "model.language_model.layers.0.mlp.experts.0";
        let tensors = [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)]
            .into_iter().flat_map(|(projection, n, k)| fixture::exl3(&format!("{prefix}.{projection}"), n, k, 4)).collect();
        cases.push((fixture::qwen4_config(1), tensors, "qwen4:exl3-k45", 640, 1));
        for (config, tensors, package, intermediate, world) in cases {
            let root = tempfile::tempdir().unwrap();
            fixture::write_snapshot(root.path(), &config, &tensors, None);
            let checkpoint = Checkpoint::open(root.path()).unwrap();
            assert_eq!(checkpoint_spark_recipe(&checkpoint, world).unwrap(),
                spark_recipe(package, intermediate, world).unwrap(), "{package}");
        }
    }

    #[test]
    fn checkpoint_recipes_refuse_missing_or_malformed_headers_and_unqualified_worlds() {
        use super::super::{testing as fixture, Checkpoint};
        let root = tempfile::tempdir().unwrap();
        fixture::write_snapshot(root.path(), &fixture::mimo_flash_config(), &fixture::mimo_flash_tensors(), None);
        let mut checkpoint = Checkpoint::open(root.path()).unwrap();
        assert!(format!("{:#}", checkpoint_spark_recipe(&checkpoint, 9).unwrap_err()).contains("geometry-invalid"));
        let index = checkpoint.tensors.iter().position(|tensor| tensor.meta.name.contains(".experts.")
            && tensor.meta.name.ends_with("weight_scale_inv")).unwrap();
        let removed = checkpoint.tensors.remove(index);
        let error = format!("{:#}", checkpoint_spark_recipe(&checkpoint, 4).unwrap_err());
        assert!(error.contains("missing routed expert tensor header") && error.contains(&removed.meta.name), "{error}");
        checkpoint.tensors.insert(index, removed);
        checkpoint.tensors[index].meta.shape = vec![1, 1];
        assert!(checkpoint_spark_recipe(&checkpoint, 4).is_err());
        checkpoint.tensors.clear();
        assert!(checkpoint_spark_recipe(&checkpoint, 4).is_err());
    }

    #[test]
    fn checkpoint_recipes_refuse_conflicting_storage_layouts() {
        use super::super::{testing as fixture, Checkpoint};
        let root = tempfile::tempdir().unwrap();
        let tensors = fixture::glm5_tensors(|name, n, k| {
            if name.ends_with("down_proj") { fixture::exl3(name, n, k, 4) }
            else { fixture::fp8(name, n, k, None) }
        });
        fixture::write_snapshot(root.path(), &fixture::glm5_config(), &tensors, None);
        let error = format!("{:#}", checkpoint_spark_recipe(&Checkpoint::open(root.path()).unwrap(), 4).unwrap_err());
        assert!(error.contains("conflicting Spark recipes"), "{error}");
    }

    #[test]
    fn recipes_preserve_exact_tp6_and_legacy_nvfp4() {
        use crate::formats::fp8_experts::Slicing;
        let step5 = spark_recipe("step5:fp8", 1536, 4).unwrap();
        assert_eq!(step5.slicing, Slicing::Blocks(128));
        assert_eq!(step5.widths, [384; 4]);
        assert_eq!(step5.required_layouts, ["tp4"]);
        let step5_tp6 = spark_recipe("step5:fp8", 1536, 6).unwrap();
        assert_eq!(step5_tp6.slicing, Slicing::Blocks(128));
        assert_eq!(step5_tp6.widths, [256; 6]);
        assert_eq!(step5_tp6.widths.iter().sum::<usize>(), 1536);
        assert_eq!(step5_tp6.required_layouts, ["tp6"]);
        assert_eq!(spark_worlds("step5:fp8", 1536), [4, 5, 6]);
        for world in 0..=8 {
            if !matches!(world, 4 | 5 | 6) { assert!(spark_recipe("step5:fp8", 1536, world).is_err()); }
            if matches!(world, 4 | 5 | 6) {
                assert_eq!(spark_recipe("step5:bf16", 1536, world).unwrap(),
                    spark_recipe("step5:fp8", 1536, world).unwrap());
            } else { assert!(spark_recipe("step5:bf16", 1536, world).is_err()); }
            if matches!(world, 4 | 6) {
                let nvfp4 = spark_recipe("step5:nvfp4", 1536, world).unwrap();
                assert_eq!(nvfp4.slicing, Slicing::Blocks(16));
                assert!(nvfp4.same_ownership(&spark_recipe("step5:fp8", 1536, world).unwrap()));
            } else { assert!(spark_recipe("step5:nvfp4", 1536, world).is_err()); }
            for format in ["nvfp4a4", "mxfp4"] {
                assert!(spark_recipe(&format!("step5:{format}"), 1536, world).is_err());
            }
            // EXL3 K4/K6 follows the shared width-class ranges (step5:exl3):
            // exact H128 slices where twelve blocks split evenly, compact
            // trellis widths elsewhere; one rank cannot hold every expert.
            let exl3 = spark_recipe("step5:exl3-k46", 1536, world);
            if (2..=6).contains(&world) {
                let recipe = exl3.unwrap();
                if 12 % world == 0 { assert_eq!(recipe.widths, vec![1536 / world; world]); }
                else { assert_eq!(recipe.widths, vec![12usize.div_ceil(world) * 128; world]); }
            } else { assert!(exl3.is_err()); }
            assert!(spark_recipe("step5:exl3-k47", 1536, world).is_err());
        }
        assert_eq!(spark_worlds("step5:exl3-k46", 1536), cuteafd_core::tp_units::spark_package_worlds("step5", "exl3"));
        assert_eq!(spark_worlds("step5:exl3-k46", 1536), [2, 3, 4, 5, 6]);
        for package in ["mimo:fp8", "glm:nvfp4", "glmf:exl3-k34", "qwen4:nvfp4"] {
            assert!(spark_recipe(package, 2048, 6).is_ok());
        }
        assert!(spark_worlds("v41:exl3-k23", 2304).is_empty());
        assert!(spark_worlds("dsv4f:exl3-k23", 2048).is_empty());
        assert_eq!(spark_worlds("v41:mxfp4", 2304), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(spark_worlds("v41:nvfp4", 2304), [2, 3, 4, 6]);
        for package in ["qwen4:nvfp4", "qwen4:exl3-k45", "qwen4:fp8"] {
            for world in [7, 8] {
                let refusal = spark_recipe(package, 640, world).unwrap_err();
                if package == "qwen4:nvfp4" {
                    assert!(matches!(refusal, SparkRecipeRefusal::MissingPackage { .. }));
                } else {
                    assert!(matches!(refusal, SparkRecipeRefusal::GeometryInvalid { .. }));
                }
            }
            match package {
                "qwen4:fp8" => assert!(spark_recipe(package, 640, 5).is_ok()),
                "qwen4:nvfp4" => assert!(matches!(spark_recipe(package, 640, 5), Err(SparkRecipeRefusal::MissingPackage { .. }))),
                _ => assert!(matches!(spark_recipe(package, 640, 5), Err(SparkRecipeRefusal::MissingPackage { .. }))),
            }
        }
    }

    #[test]
    fn deprecated_formats_admit_exported_widths_without_a_qualification_allowlist() {
        for (family, intermediate) in [("step5", 1536), ("glm", 2048), ("glmf", 2048),
            ("qwen4", 640), ("v41", 2304)] {
            let package = format!("{family}:nvfp4");
            for world in cuteafd_core::tp_units::spark_package_worlds(family, "nvfp4") {
                assert!(spark_recipe(&package, intermediate, world).is_ok(), "{package} TP{world}");
            }
        }
        assert!(spark_recipe("step5:nvfp4", 1536, 6).is_ok());
        assert!(spark_recipe("step5:bf16 + step5:nvfp4", 1536, 6).is_ok());
        for (package, intermediate, world) in [("step5:nvfp4", 1536, 5),
            ("qwen4:nvfp4", 640, 5), ("glmf:nvfp4", 2048, 7)] {
            assert!(matches!(spark_recipe(package, intermediate, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })), "{package} TP{world}");
        }
    }

    #[test]
    fn mixed_quantization_blocks_validate_every_package_and_row_range() {
        let packages = "inkling2:mxfp8 + inkling2:nvfp4a4";
        let mxfp8 = spark_recipe("inkling2:mxfp8", 2304, 6).unwrap();
        let nvfp4 = spark_recipe("inkling2:nvfp4a4", 2304, 6).unwrap();
        assert_ne!(mxfp8.slicing, nvfp4.slicing);
        assert!(mxfp8.same_ownership(&nvfp4));
        let four = spark_recipe(packages, 2304, 4).unwrap();
        assert_eq!(four.widths, vec![576; 4]);
        assert_eq!(four.stored_widths, vec![576; 4]);
        assert_eq!(four.required_layouts, vec!["tp4-w576"]);
        assert_eq!(four.slicing, crate::formats::fp8_experts::Slicing::Blocks(32));
        assert_eq!(four.rule, cuteafd_core::tp_units::UnitRule::Contiguous);
        assert_eq!(spark_recipe(packages, 2304, 6).unwrap(), mxfp8);
        assert_eq!(spark_recipe("inkling2:nvfp4a4 + inkling2:mxfp8", 2304, 6).unwrap(), nvfp4);
        assert!(matches!(spark_recipe("inkling2:mxfp8 + unknown:missing", 2304, 6),
            Err(SparkRecipeRefusal::UnknownPackage(_))));
        assert!(matches!(spark_recipe(packages, 2304, 5),
            Err(SparkRecipeRefusal::IncompatiblePackages { world: 5, .. })));
    }

    #[test]
    fn mixed_native_units_require_identical_exact_source_and_storage_ranges() {
        use crate::formats::fp8_experts::Slicing;
        use cuteafd_core::tp_units::UnitRule;
        let nvfp4 = spark_recipe("step5:nvfp4", 1536, 6).unwrap();
        let bf16 = spark_recipe("step5:bf16", 1536, 6).unwrap();
        assert!(nvfp4.same_ownership(&bf16));
        assert!(bf16.same_ownership(&nvfp4));
        let mut incompatible = bf16.clone();
        incompatible.slicing = Slicing::Padded;
        assert!(!nvfp4.same_ownership(&incompatible));
        incompatible = bf16.clone();
        incompatible.widths[0] += 128;
        assert!(!nvfp4.same_ownership(&incompatible));
        incompatible = bf16.clone();
        incompatible.rule = UnitRule::LayerRotation;
        assert!(!nvfp4.same_ownership(&incompatible));
        incompatible = bf16;
        incompatible.required_layouts = vec!["tp6-w256".into()];
        assert!(!nvfp4.same_ownership(&incompatible));
        let qwen = spark_recipe("qwen4:nvfp4", 640, 2).unwrap();
        assert_eq!(qwen.slicing, Slicing::Padded);
        assert_eq!(qwen.widths, [384, 384]);
    }

    #[test]
    fn installed_packages_cannot_hide_a_padded_rank_or_incomplete_tree() {
        use crate::formats::fp8_experts::Slicing;
        let root = tempfile::tempdir().unwrap();
        let recipe = spark_recipe("mimop:fp8", 2048, 6).unwrap();
        let put = |layout: &str, library: &str| {
            let directory = root.path().join(layout);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(directory.join(library), b"fixture").unwrap();
        };
        put("tp6", "libcuteafd_fp8moe.so");
        put("tp6-w352", "libcuteafd_fp8moe.so");
        assert!(matches!(recipe.validate_installed(root.path(), 0, Slicing::Blocks(32), 352),
            Err(InstalledSparkRecipeRefusal::MissingArtifact(_))));
        put("tp6-w320", "libcuteafd_fp8moe.so");
        assert!(recipe.validate_installed(root.path(), 0, Slicing::Blocks(32), 352).is_ok());
        assert!(matches!(recipe.validate_installed(root.path(), 0, Slicing::Blocks(32), 384),
            Err(InstalledSparkRecipeRefusal::WidthMismatch { .. })));
        assert!(recipe.validate_installed(root.path(), 4, Slicing::Blocks(32), 320).is_ok());
        assert!(matches!(recipe.validate_installed(root.path(), 4, Slicing::Blocks(32), 352),
            Err(InstalledSparkRecipeRefusal::WidthMismatch { .. })));
        assert!(matches!(recipe.validate_installed(root.path(), 6, Slicing::Blocks(32), 320),
            Err(InstalledSparkRecipeRefusal::InvalidRank { .. })));
        assert!(matches!(recipe.validate_installed(root.path(), 0, Slicing::Padded, 384),
            Err(InstalledSparkRecipeRefusal::PaddedExactMismatch)));
        let exl3 = spark_recipe("glm:exl3-k45", 2048, 6).unwrap();
        assert!(matches!(exl3.validate_installed(root.path(), 0, Slicing::Blocks(128), 384),
            Err(InstalledSparkRecipeRefusal::MissingArtifact(_))));
        for rank in 0..6 { put(&format!("tp6-compact-rank{rank}/m16"), "libcuteafd_exl3.so"); }
        assert!(exl3.validate_installed(root.path(), 5, Slicing::Blocks(128), 384).is_ok());
    }

    #[test]
    fn native_unit_and_compact_recipes_preserve_supported_worlds() {
        for (package, intermediate, world) in [
            ("glmf:nvfp4", 2048, 5), ("glmf:nvfp4a4", 2048, 5),
            ("qwen4:nvfp4", 640, 6), ("v41:mxfp4", 2304, 4),
        ] {
            assert!(spark_recipe(package, intermediate, world).is_ok());
        }
    }

    #[test]
    fn inventory_cells_use_format_native_units_for_both_rtx_counts() {
        use crate::formats::fp8_experts::Slicing;
        use cuteafd_core::tp_units::{RankUnits, UnitRule};
        let cases: &[(&str, usize, &[usize])] = &[
            ("v41:mxfp4", 2304, &[2, 3, 4, 5, 6, 7, 8]),
            ("v41:nvfp4", 2304, &[2, 3, 4, 6]),
            ("dsv4f:mxfp4", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("dsv4p:mxfp4", 3072, &[2, 3, 4, 5, 6, 7, 8]),
            ("dsv4p:exl3-k23", 3072, &[2, 3, 4, 5, 6, 7, 8]),
            ("glm:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glm:nvfp4", 2048, &[2, 3, 4, 6]),
            ("glm:exl3-k45", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glmf:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glmf:nvfp4", 2048, &[2, 3, 4, 5, 6]),
            ("glmf:exl3-k34", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glmf:exl3-k46-fitq", 2048, &[2, 4, 8]),
            ("mimo:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("mimof:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("mimop:fp8", 2048, &[2, 6, 7, 8]),
            ("qwen4:exl3-k45", 640, &[1, 2, 3, 4]),
            ("qwen4:nvfp4", 640, &[1, 2, 3, 4, 6]),
            ("qwen4:fp8", 640, &[1, 2, 3, 4, 5]),
            ("step5:fp8", 1536, &[4, 5, 6]),
            ("step5:bf16", 1536, &[4, 5, 6]),
            ("step5:nvfp4", 1536, &[4, 6]),
            ("kimik3:exl3-k23", 3072, &[6, 7, 8]),
        ];
        // Spark ownership is independent of the number of coordinator GPUs.
        for rtx in [1, 2] {
            for &(package, intermediate, worlds) in cases {
                for world in 1..=8 {
                    let result = spark_recipe(package, intermediate, world);
                    let context = format!("{package} I{intermediate} TP{world} RTX{rtx}");
                    assert_eq!(result.is_ok(), worlds.contains(&world), "{context}: {result:?}");
                    let Ok(recipe) = result else { continue };
                    let unit = if package.contains("nvfp4") { 16 }
                        else if package.ends_with("mxfp4") { cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world) }
                        else if matches!(package, "mimof:fp8" | "mimop:fp8") { 32 }
                        else { 128 };
                    if (intermediate / unit) % world == 0 {
                        assert_eq!(recipe.rule, UnitRule::Contiguous, "{context}");
                    }
                    for layer in 0..world {
                        let maps = (0..world).map(|rank| RankUnits::new(recipe.rule, 8,
                            intermediate, unit, layer, world, rank).unwrap()).collect::<Vec<_>>();
                        assert_eq!(maps.iter().map(RankUnits::resident_units).sum::<usize>(),
                            8 * intermediate / unit, "{context}");
                        for (rank, map) in maps.iter().enumerate() {
                            let stored = recipe.width_for_layer(rank, layer).unwrap();
                            let live = map.width_classes().keys().copied().max().unwrap();
                            assert!(stored >= live, "{context}");
                            if recipe.slicing == Slicing::Padded { assert_eq!(stored % 128, 0, "{context}"); }
                        }
                    }
                }
            }
        }
    }

    /// GLM Flash MC-FITQ routed experts run on Sparks at the worlds that split
    /// the 16 H128 units evenly, with the same exact per-rank layouts as MCG/MUL1;
    /// uneven worlds would need compact storage, which FITQ does not have.
    #[test]
    fn glm_flash_fitq_spark_recipe_takes_even_worlds_only() {
        use crate::formats::fp8_experts::Slicing;
        let package = "glmf:exl3-k46-fitq";
        assert_eq!(spark_worlds(package, 2048), vec![2, 4, 8]);
        for world in [2, 4, 8] {
            let fitq = spark_recipe(package, 2048, world).unwrap();
            let mcg = spark_recipe("glmf:exl3-k34", 2048, world).unwrap();
            assert_eq!((fitq.slicing, &fitq.widths, &fitq.required_layouts), (Slicing::Blocks(128), &vec![2048 / world; world],
                &(0..world).map(|rank| format!("tp{world}-rank{rank}")).collect::<Vec<_>>()));
            assert_eq!((fitq.widths, fitq.rule, fitq.required_layouts), (mcg.widths, mcg.rule, mcg.required_layouts));
        }
        for world in [3, 5, 6, 7] {
            assert!(matches!(spark_recipe(package, 2048, world), Err(SparkRecipeRefusal::UnevenFitq { .. })), "TP{world}");
        }
        // FITQ packages exist for GLM Flash K4/K6 only.
        for wrong in ["glm:exl3-k46-fitq", "glmf:exl3-k34-fitq", "glmf:exl3-k4-fitq", "dsv4p:exl3-k46-fitq"] {
            assert!(matches!(spark_recipe(wrong, 2048, 4), Err(SparkRecipeRefusal::UnknownPackage(_))), "{wrong}");
        }
    }

    /// Qwen4 MoE MC routed experts (MCG/MUL1/FITQ K4 and FITQ SyAv K2/K3) run on Sparks only at
    /// the worlds that split the four H128 units evenly, each rank one contiguous exact slice: no
    /// codebook has compact Spark storage for this geometry.
    #[test]
    fn qwen4moe_mc_spark_recipes_take_even_worlds_only() {
        use crate::formats::fp8_experts::Slicing;
        for package in [
            "qwen4moe:exl3-k45",
            "qwen4moe:exl3-k45-mul1",
            "qwen4moe:exl3-k46-fitq",
            "qwen4moe:exl3-k23-fitq",
        ] {
            assert_eq!(spark_worlds(package, 512), [1, 2, 4], "{package}");
            for world in [1, 2, 4] {
                let recipe = spark_serving_recipe(package, 512, world).unwrap();
                assert_eq!((recipe.slicing, &recipe.widths, recipe.rule, &recipe.required_layouts),
                    (Slicing::Blocks(128), &vec![512 / world; world], cuteafd_core::tp_units::UnitRule::Contiguous,
                        &(0..world).map(|rank| format!("tp{world}-rank{rank}")).collect::<Vec<_>>()), "{package} TP{world}");
            }
            assert!(matches!(spark_recipe(package, 512, 3), Err(SparkRecipeRefusal::UnevenWorld { .. })
                | Err(SparkRecipeRefusal::UnevenFitq { .. })), "{package}");
            for world in 5..=8 {
                assert!(matches!(spark_recipe(package, 512, world), Err(SparkRecipeRefusal::GeometryInvalid { .. })),
                    "{package} TP{world}");
            }
        }
        // The K4 experts ship on the two-tier K4/K5 package (MCG or MUL1) or the FITQ t4/t6 one.
        for wrong in ["qwen4moe:exl3-k34", "qwen4moe:exl3-k4", "qwen4moe:exl3-k45-fitq"] {
            assert!(matches!(spark_recipe(wrong, 512, 2), Err(SparkRecipeRefusal::UnknownPackage(_))), "{wrong}");
        }
        // MCG/MUL1 K2 and FITQ t2p5 have no Spark layouts yet (#630, #631): refused by name at
        // every world.
        for k23 in ["qwen4moe:exl3-k23", "qwen4moe:exl3-k23-mul1", "qwen4moe:exl3-k2p53-fitq"] {
            assert!(spark_worlds(k23, 512).is_empty(), "{k23}");
            for world in [1, 2, 4] {
                assert!(matches!(spark_recipe(k23, 512, world), Err(SparkRecipeRefusal::Qwen4MoeK23Spark { .. })),
                    "{k23} TP{world}");
            }
        }
    }

    #[test]
    fn native_artifacts_match_rotated_source_and_measured_storage() {
        use cuteafd_core::tp_units::{native_spark_artifacts, LayerShard};
        for (package, hidden, intermediate) in [("v41:mxfp4", 5120, 2304),
            ("dsv4f:mxfp4", 4096, 2048), ("dsv4p:mxfp4", 7168, 3072)] {
            for world in 2..=8 {
                let recipe = spark_recipe(package, intermediate, world).unwrap();
                assert_eq!(recipe.native_artifacts, native_spark_artifacts(hidden, intermediate, world).unwrap());
                for layer in [0, 1, 17, 63] {
                    for rank in 0..world {
                        let shard = LayerShard::new(intermediate, cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world), layer, world, rank).unwrap();
                        assert_eq!(recipe.width_for_layer(rank, layer), Some(shard.width));
                        assert_eq!(recipe.stored_width_for_layer(rank, layer),
                            cuteafd_core::mxfp4_layouts::stored_width(hidden, shard.width));
                    }
                }
                assert!(matches!(recipe.validate_installed(std::path::Path::new("/nonexistent"), 0,
                    recipe.slicing, recipe.widths[0]), Err(InstalledSparkRecipeRefusal::NativeAttestationRequired)));
            }
        }
    }

    #[test]
    fn recipe_worlds_keep_family_and_format_qualification_separate() {
        for intermediate in [640, 2048, 2304, 3072] {
            for package in ["mimo:fp8", "mimof:fp8", "mimop:fp8", "glm:nvfp4",
                "glmf:nvfp4a4", "glm:exl3-k34", "glmf:exl3-k34", "v41:mxfp4",
                "dsv4p:exl3-k23", "qwen4:exl3-k45", "qwen4:nvfp4"] {
                let worlds = spark_worlds(package, intermediate);
                if package.contains("nvfp4") {
                    assert!(!worlds.iter().any(|world| matches!(world, 7 | 8)));
                    if package != "glmf:nvfp4a4" { assert!(!worlds.contains(&5)); }
                }
                for world in worlds {
                    let recipe = spark_recipe(package, intermediate, world).unwrap();
                    assert_eq!(recipe.widths.len(), world);
                    assert!(recipe.widths.iter().all(|width| *width > 0 && width % 32 == 0));
                    if recipe.rule != cuteafd_core::tp_units::UnitRule::Rotated
                        && matches!(recipe.slicing, crate::formats::fp8_experts::Slicing::Blocks(_)) {
                        assert_eq!(recipe.widths.iter().sum::<usize>(), intermediate);
                    }
                }
            }
        }
        assert_eq!(spark_worlds("mimof:fp8", 2048), [2, 3, 4, 5, 6, 7, 8]);
        assert!(spark_recipe("mimof:fp8", 2048, 3).is_ok());
        assert_eq!(spark_worlds("mimop:fp8", 2048), [2, 6, 7, 8]);
        assert_eq!(spark_worlds("qwen4:exl3-k45", 640), [1, 2, 3, 4]);
        assert_eq!(spark_worlds("qwen4:nvfp4", 640), [1, 2, 3, 4, 6]);
        assert!(matches!(spark_recipe("unknown:fp8", 2048, 4),
            Err(SparkRecipeRefusal::UnknownPackage(_))));
    }

    #[test]
    fn package_layouts_follow_the_packagers() {
        // Only exact-even or explicitly qualified uneven kernels are admitted.
        assert_eq!(spark_worlds("mimo:fp8", 2048), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(spark_worlds("qwen4:fp8", 640), [1, 2, 3, 4, 5]);
        assert_eq!(spark_worlds("glm:exl3-k34", 2048), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(spark_worlds("qwen4:exl3-k45", 640), [1, 2, 3, 4]);
        assert_eq!(stored_slice(2048, 128, 6), Some(384));
        assert_eq!(stored_slice(2048, 32, 6), Some(384));
        assert_eq!(stored_slice(2304, 128, 4), Some(640));
        assert_eq!(stored_slice(640, 128, 6), None);
        assert_eq!(stored_slice(2048, 128, 0), None);
        assert_eq!(spark_worlds("qwen4:nvfp4", 640), [1, 2, 3, 4, 6]);
        assert_eq!(stored_slice(640, 16, 6), Some(128));
        assert_eq!(stored_slice(2048, 16, 6), Some(384));
    }
}

mod ling;
pub use ling::{LingHome, LingLayerBankRecipe, LingLayerBinding, LingRankBanks, checkpoint_ling_bank_recipe, ling_bank_recipe,
    ling_nextn_banks};
