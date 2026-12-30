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
    pub fn same_ownership(&self, other: &Self) -> bool {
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
    #[error("{package} TP{world}: Qwen4 MoE MCG/MUL1 K2/K3 EXL3 experts have no Spark layouts yet (#630). Use RTX coordinators (--spark-ranks 0). K4 packages run on 1, 2 or 4 Sparks.")]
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
}

/// Resolve the registered storage kind before trying the generic package layouts.
pub fn spark_package_recipe(package: &str, intermediate: usize, world: usize)
    -> Result<SparkPackageRecipe, SparkRecipeRefusal> {
    let key = package.split_whitespace().next().unwrap_or(package);
    if !package.contains(" + ") && key == crate::placement::shared_helpers::QWEN4_MOE_FP8_PACKAGE {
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
        package: crate::placement::shared_helpers::QWEN4_MOE_FP8_PACKAGE,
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


use cuteafd_core::tp_units::package_width_keys;

/// Central pre-export Spark slicing/world contract for Ergo (`ergo:mxfp4` TP2..=8 K32,
/// `ergo:exl3` TP1/2/4/6/7/8 K128 matching the exported `ergo_exl3_rank` widths) used
/// only when `spark-package-ranges.json` does not yet carry an exported Ergo entry.
/// Shared with header-only exact slicing in `formats::fp8_experts`. MXFP4's
/// provisional arithmetic/storage worlds are wider than the executable native
/// registry; serving admission uses `NativeSparkFormat::worlds`.
pub fn pre_export_ergo_policy(mxfp4: bool) -> (cuteafd_core::tp_units::NativeLayout, Vec<usize>, usize) {
    let unit = if mxfp4 { 32 } else { 128 };
    let exact_worlds = if mxfp4 { vec![2, 3, 4, 5, 6, 7, 8] }
        else { crate::family_options::NativeSparkFormat::Exl3.worlds().to_vec() };
    let policy = cuteafd_core::tp_units::NativeLayout {
        unit_columns: unit,
        legacy_unit_columns: unit,
        coverage_unit_columns: unit,
        storage_alignment: unit,
        exact_worlds: exact_worlds.clone(),
    };
    (policy, exact_worlds, 4096)
}

/// Central pre-export Spark slicing/world contract for NemoChonk EXL3/FITQ checkpoints
/// (`nemochonk_nano:exl3-*` 4096 = 32 H128 blocks, `nemochonk_flash:exl3-*` 7168 = 56 H128 blocks)
/// used only when `spark-package-ranges.json` does not yet carry an exported entry.
/// Offline planning can size balanced even-world placements; serving admission
/// (`spark_serving_recipe`) fails closed with `MissingPackage` until AOT packages land.
pub fn pre_export_nemochonk_exl3_policy(
    family: &str,
    fitq: bool,
) -> (cuteafd_core::tp_units::NativeLayout, Vec<usize>, usize) {
    let unit = 128usize;
    let intermediate = match family {
        "nemochonk_nano" => 4096,
        "nemochonk_flash" => 7168,
        _ => unreachable!(),
    };
    let blocks = intermediate / unit;
    let exact_worlds: Vec<usize> = TRANSPORT_WORLDS
        .into_iter()
        .filter(|&w| w <= blocks && (!fitq || blocks % w == 0))
        .collect();
    let policy = cuteafd_core::tp_units::NativeLayout {
        unit_columns: unit,
        legacy_unit_columns: unit,
        coverage_unit_columns: unit,
        storage_alignment: unit,
        exact_worlds: exact_worlds.clone(),
    };
    (policy, exact_worlds, intermediate)
}

fn native_slot_codebook(format: &str) -> Option<cuteafd_loader_io::Exl3Codebook> {
    use cuteafd_loader_io::Exl3Codebook;
    if !format.starts_with("exl3-k2") { return None; }
    [Exl3Codebook::Mul1, Exl3Codebook::Mcg].into_iter()
        .find(|book| book.native_slot_format().as_deref() == Some(format))
}

/// Whether `package` (`family:format`) is backed by an exported entry in
/// `scripts/build/spark-package-ranges.json` rather than a pre-export layout policy.
pub fn has_exported_spark_package(package: &str) -> bool {
    let key = package.split_whitespace().next().unwrap_or(package);
    let Some((family, format)) = key.split_once(':') else { return false; };
    if native_slot_codebook(format).is_some() { return false; }
    let normalized = if format.starts_with("exl3-") { "exl3" } else if format == "nvfp4a4" { "nvfp4" } else { format };
    !cuteafd_core::tp_units::spark_package_entry(&format!("{family}:{normalized}"))["native_layout"].is_null()
}

/// Native menus of registered EXL3 families have exact H128 cuts. Placement
/// and worker startup validate their installed rank manifests separately.
/// A pre-export sizing policy alone cannot authorize serving.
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
        let registered_menu = key.split_once(':').is_some_and(|(family, format)| {
            native_slot_codebook(format).is_some() && has_exported_spark_package(&format!("{family}:exl3"))
        });
        if !registered_menu {
            return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
        }
    }
    Ok(recipe)
}

/// Whether `(family, format)` selects an admitted MXFP4 Spark package: derived from
/// [`cuteafd_core::ExpertGeometry::by_package_family`]'s declared MXFP4 package family
/// and [`cuteafd_core::Mxfp4SparkPackage::recipe_format`], gated by exported coverage in
/// `scripts/build/spark-package-ranges.json` (plus Ergo's provisional pre-export policy).
fn is_mxfp4_spark_package(family: &str, format: &str) -> bool {
    let Some(geometry) = cuteafd_core::ExpertGeometry::by_package_family(family) else {
        return false;
    };
    if geometry.spark_package_family(true) != Some(family)
        || geometry.mxfp4_spark_package().recipe_format() != format
    {
        return false;
    }
    family == "ergo"
        || !cuteafd_core::tp_units::spark_package_entry(&format!("{family}:{format}"))["native_layout"]
            .is_null()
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
    if key == crate::placement::shared_helpers::QWEN4_MOE_FP8_PACKAGE {
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    }
    // Qwen4 MoE MC MCG/MUL1 K2/K3 packages have Spark exports but no Spark layouts.
    if family == "qwen4moe" && matches!(format, "exl3-k23" | "exl3-k23-mul1") {
        return Err(SparkRecipeRefusal::Qwen4MoeK23Spark { package: key.into(), world });
    }
    // Standalone native packages have no compact or row-addressed variants.
    // A paired export of the same family does not attest a native menu.
    if let Some(book) = native_slot_codebook(format) {
        let geometry = cuteafd_core::ExpertGeometry::by_package_family(family)
            .ok_or_else(|| SparkRecipeRefusal::UnknownPackage(package.into()))?;
        if geometry.partial_replies() || geometry.fp32_combined_reply()
            || (matches!(family, "v41" | "hy4" | "hy4f") && book != cuteafd_loader_io::Exl3Codebook::Mul1)
            || (!matches!(family, "nemochonk_nano" | "nemochonk_flash")
                && !has_exported_spark_package(&format!("{family}:exl3"))) {
            return Err(SparkRecipeRefusal::UnknownPackage(package.into()));
        }
        if !TRANSPORT_WORLDS.contains(&world) || intermediate != geometry.intermediate as usize
            || intermediate % (128 * world) != 0 {
            return Err(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block: 128 });
        }
        let widths = vec![intermediate / world; world];
        return Ok(SparkRecipe {
            slicing: Slicing::Blocks(128), stored_widths: widths.clone(), widths,
            rule: cuteafd_core::tp_units::UnitRule::Contiguous,
            required_layouts: (0..world).map(|rank| format!("tp{world}-rank{rank}")).collect(),
            native_artifacts: Vec::new(), exported: false,
        });
    }
    // Slot packages use their own class menu and one alias per physical
    // rank. Even a ragged world has no compact lookups or layer rotation.
    if family == "v41" && format.ends_with("-fitq") {
        use cuteafd_loader_io::{Exl3Codebook, formats::fitq2::slots::SlotClass};
        if !SlotClass::ALL.into_iter().any(|class|
            Exl3Codebook::FitqF32.package_name(family, class.menu()).replacen("exl3-v41-", "v41:exl3-", 1) == key)
        {
            return Err(SparkRecipeRefusal::UnknownPackage(package.into()));
        }
        if !TRANSPORT_WORLDS.contains(&world)
            || intermediate != cuteafd_core::ExpertGeometry::DEEPSEEK_V41.intermediate as usize {
            return Err(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block: 128 });
        }
        let widths = (0..world).map(|rank|
            crate::formats::fitq2::routed_shard(intermediate, world, rank)
                .map(|shard| shard.width).map_err(SparkRecipeRefusal::Placement)
        ).collect::<Result<Vec<_>, _>>()?;
        return Ok(SparkRecipe {
            slicing: Slicing::Blocks(128), stored_widths: widths.clone(), widths,
            rule: cuteafd_core::tp_units::UnitRule::Contiguous,
            required_layouts: (0..world).map(|rank| format!("tp{world}-rank{rank}")).collect(),
            native_artifacts: Vec::new(), exported: false,
        });
    }
    let native = matches!(family, "v41" | "dsv4f" | "dsv4p");
    let nemochonk = matches!(family, "nemochonk_nano" | "nemochonk_flash");
    let fitq = nemochonk && format.starts_with("exl3-k") && format.ends_with("-fitq");
    let exl3_tiers = format.strip_prefix("exl3-k").map(|rest| rest.strip_suffix("-mul1").unwrap_or(rest));
    // DeepSeek V4.1's half-rate MUL1 experts: K2.5 and K3 in one package (#887), and NemoChonk MUL1 K2.5+K3.
    let half_rate = matches!(family, "v41" | "nemochonk_nano" | "nemochonk_flash") && format == "exl3-k2p53-mul1";
    let exl3 = fitq || half_rate || exl3_tiers.is_some_and(|bits| (1..=2).contains(&bits.len())
        && bits.bytes().all(|bit| (b'2'..=b'6').contains(&bit))
        && (bits.len() == 1 || bits.as_bytes()[0] != bits.as_bytes()[1]))
        && (matches!(family, "dsv4p" | "glm" | "glmf" | "qwen4" | "kimik3" | "step5" | "muse" | "ml4" | "inkling2"
            | "nemochonk_nano" | "nemochonk_flash")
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
    let mxfp4 = is_mxfp4_spark_package(family, format);
    let fp8 = format == "fp8" && matches!(family, "mimo" | "glm" | "glmf" | "qwen4" | "step5" | "ling33" | "ling33_post10");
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
    } else if exl3 && nemochonk {
        pre_export_nemochonk_exl3_policy(family, fitq)
    } else {
        return Err(SparkRecipeRefusal::MissingPackage { package: key.into(), world });
    };
    let block = if native && mxfp4 {
        cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world)
    } else { policy.ownership_unit(intermediate, world) };
    if !(1..=8).contains(&world) || intermediate == 0 || intermediate % block != 0 || intermediate / block < world {
        return Err(SparkRecipeRefusal::GeometryInvalid { intermediate, world, block });
    }
    // The FITQ kernels run over resident per-expert weights with no compact form.
    if fitq && intermediate / block % world != 0 {
        return Err(SparkRecipeRefusal::UnevenFitq { package: key.into(), world });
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
            let hidden = cuteafd_core::ExpertGeometry::by_package_family(family)
                .map_or(4096, |geom| geom.hidden as usize);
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
    use crate::formats::fp8_experts::Slicing;

    #[test]
    fn native_exl3_menus_require_exact_even_layouts_without_claiming_paired_exports() {
        for (package, intermediate, worlds) in [
            ("v41:exl3-k22p53456-mul1", 2304, vec![1, 2, 3, 6]),
            ("glmf:exl3-k23456", 2048, vec![1, 2, 4, 8]),
        ] {
            assert_eq!(spark_worlds(package, intermediate), worlds);
            let recipe = spark_recipe(package, intermediate, 2).unwrap();
            assert_eq!(recipe.required_layouts, ["tp2-rank0", "tp2-rank1"]);
            assert_eq!(recipe.widths, [intermediate / 2; 2]);
            assert!(!recipe.exported && !has_exported_spark_package(package));
            let serving = spark_serving_recipe(&format!("{package} (expertd-native)"), intermediate, 2).unwrap();
            assert!(serving.same_ownership(&recipe) && !serving.exported);
            assert!(spark_serving_recipe(package, intermediate, 5).is_err());
        }
        for (family, width) in [("nemochonk_nano", 4096), ("nemochonk_flash", 7168)] {
            for format in ["exl3-k22p53456-mul1", "exl3-k23456"] {
                let package = format!("{family}:{format}");
                for world in [1, 2, 4] {
                    assert!(!spark_recipe(&package, width, world).unwrap().exported);
                    assert!(matches!(spark_serving_recipe(&package, width, world),
                        Err(SparkRecipeRefusal::MissingPackage { .. })));
                }
            }
        }
        for package in ["glmf:exl3-k234", "glmf:exl3-k23456-mul1", "v41:exl3-k23456",
            "muse:exl3-k23456", "ernie55f:exl3-k22p53456-mul1"] {
            assert!(matches!(spark_recipe(package, 2048, 2), Err(SparkRecipeRefusal::UnknownPackage(_))));
        }
    }

    #[test]
    fn v41_fitq2_slot_recipes_are_contiguous_and_unpadded() {
        use cuteafd_loader_io::{Exl3Codebook, formats::fitq2::slots::SlotClass};
        for class in SlotClass::ALL {
            let key = Exl3Codebook::FitqF32.package_name("v41", class.menu())
                .replacen("exl3-v41-", "v41:exl3-", 1);
            assert_eq!(spark_worlds(&key, 2304), TRANSPORT_WORLDS);
            for world in TRANSPORT_WORLDS {
                let recipe = spark_recipe(&key, 2304, world).unwrap();
                assert_eq!(recipe.widths.iter().sum::<usize>(), 2304);
                assert_eq!(recipe.widths, recipe.stored_widths);
                assert_eq!(recipe.rule, cuteafd_core::tp_units::UnitRule::Contiguous);
                assert!(recipe.widths.iter().all(|w| w % 128 == 0));
                if world == 4 {
                    assert_eq!(recipe.widths, [640, 640, 512, 512]);
                    assert_eq!(recipe.required_layouts[2], "tp4-rank2");
                }
            }
            assert!(spark_recipe(&key, 2048, 4).is_err());
        }
        assert!(spark_recipe("v41:exl3-k23-fitq", 2304, 4).is_err());
    }

    #[test]
    fn mxfp4_spark_package_eligibility_tracks_declared_contract_and_coverage() {
        // Exported MXFP4 packages (including W4A8 stream and legacy `:fp8` MXFP4) resolve
        // from ExpertGeometry + Mxfp4SparkPackage + spark-package-ranges.json coverage.
        for (package, intermediate, expected_worlds) in [
            ("v41:mxfp4", 2304, &[2usize, 3, 4, 5, 6, 7, 8][..]),
            ("dsv4f:mxfp4", 2048, &[2, 3, 4, 5, 6, 7, 8][..]),
            ("dsv4p:mxfp4", 3072, &[2, 3, 4, 5, 6, 7, 8][..]),
            ("nemochonk_nano:mxfp4", 4096, &[1, 2, 3, 4, 5, 6, 7, 8][..]),
            ("nemochonk_flash:mxfp4", 7168, &[2, 3, 4, 5, 6, 7, 8][..]),
            ("mimof:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8][..]),
            ("mimop:fp8", 2048, &[2, 6, 7, 8][..]),
        ] {
            let (family, format) = package.split_once(':').unwrap();
            assert!(is_mxfp4_spark_package(family, format), "{package}");
            assert_eq!(spark_worlds(package, intermediate), expected_worlds, "{package}");
            for &world in expected_worlds {
                let recipe = spark_serving_recipe(package, intermediate, world)
                    .unwrap_or_else(|err| panic!("{package} TP{world} should admit: {err}"));
                assert!(recipe.exported, "{package} TP{world}");
            }
        }
        // Unexported world on an exported MXFP4 package still fails closed with MissingPackage.
        assert!(matches!(
            spark_recipe("nemochonk_flash:mxfp4", 7168, 1),
            Err(SparkRecipeRefusal::MissingPackage { .. })
        ));
        // Pre-export Ergo MXFP4 stays admitted in planner recipes and refused for serving until exported.
        assert!(is_mxfp4_spark_package("ergo", "mxfp4"));
        let ergo = spark_recipe("ergo:mxfp4", 4096, 6).unwrap();
        assert!(!ergo.exported);
        assert!(matches!(
            spark_serving_recipe("ergo:mxfp4", 4096, 6),
            Err(SparkRecipeRefusal::MissingPackage { .. })
        ));
        // Plain FP8 MiMo V2 Flash (`mimo:fp8`) must NOT be misclassified as MXFP4 (`mimof:fp8`).
        assert!(!is_mxfp4_spark_package("mimo", "fp8"));
        let mimo_fp8 = spark_recipe("mimo:fp8", 2048, 4).unwrap();
        assert_eq!(mimo_fp8.slicing, Slicing::Blocks(128));
        // Unsupported families/formats must stay rejected as UnknownPackage.
        for unsupported in [
            "glm:mxfp4",
            "glmf:mxfp4",
            "qwen4:mxfp4",
            "qwen4moe:mxfp4",
            "step5:mxfp4",
            "kimik3:mxfp4",
            "inkling2:mxfp4",
            "mimo:mxfp4",
            "mimof:mxfp4",
            "mimop:mxfp4",
            "nemochonk_nano:fp8",
            "nemochonk_flash:fp8",
            "nemochonk_nano:nvfp4",
            "ergo:fp8",
            "v41:fp8",
            "unknown:mxfp4",
            "nemochonk_unknown:mxfp4",
        ] {
            let (family, format) = unsupported.split_once(':').unwrap();
            assert!(!is_mxfp4_spark_package(family, format), "{unsupported}");
            assert!(
                matches!(spark_recipe(unsupported, 4096, 4), Err(SparkRecipeRefusal::UnknownPackage(_))),
                "{unsupported} should be rejected as UnknownPackage"
            );
        }
        // Exhaustive contract/coverage cross-check over every declared geometry.
        for (geometry, family) in cuteafd_core::ExpertGeometry::FAMILIES {
            let mxfp4_family = geometry.spark_package_family(true).unwrap();
            let mxfp4_format = geometry.mxfp4_spark_package().recipe_format();
            let has_coverage = mxfp4_family == "ergo"
                || !cuteafd_core::tp_units::spark_package_entry(&format!(
                    "{mxfp4_family}:{mxfp4_format}"
                ))["native_layout"]
                .is_null();
            assert_eq!(
                is_mxfp4_spark_package(mxfp4_family, mxfp4_format),
                has_coverage,
                "{family} -> {mxfp4_family}:{mxfp4_format}"
            );
        }
    }
}
