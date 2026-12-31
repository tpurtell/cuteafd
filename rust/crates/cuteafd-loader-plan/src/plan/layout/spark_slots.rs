//! Conservative installed-package bounds until manifest-backed planning (#776).
use super::*;
use anyhow::Context;
use cuteafd_loader_placement::plan::fitq_decode::{Policy, RoutedPrograms};
use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
use cuteafd_loader_placement::placement::SparkWorkingSet;
use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;

/// Installed-package scratch census (#778, issuecomment-6401148082): every
/// shipped FP8-family package's scratch at each export capacity. A typed owner
/// is charged its compiled export's maximum over the family/format packages.
/// MiMo/Step rows include their BF16-input siblings.
pub const CENSUS_CAPACITIES: [u32; 9] = cuteafd_core::EXL3_CAPACITIES;

pub fn group_scratch(family: &str, format: ExpertFormat, width: u32, compiled: u32) -> anyhow::Result<u64> {
    use std::sync::OnceLock;
    static CENSUS: OnceLock<Vec<(String, String, Option<u32>, Vec<u64>)>> = OnceLock::new();
    let census = CENSUS.get_or_init(|| {
        let rows: Vec<serde_json::Value> = serde_json::from_str(include_str!("../../../../cuteafd-loader/src/plan/layout/spark_slot_census.json"))
            .expect("bundled Spark slot census is valid JSON");
        rows.into_iter().map(|row| (row["family"].as_str().unwrap_or_default().to_owned(),
            row["format"].as_str().unwrap_or_default().to_owned(),
            row["width"].as_u64().and_then(|width| width.try_into().ok()),
            row["scratch"].as_array().map(|values| values.iter().filter_map(serde_json::Value::as_u64).collect())
                .unwrap_or_default())).collect()
    });
    let format_name = match format {
        ExpertFormat::Fp8Block128 => "fp8", ExpertFormat::Mxfp4 => "mxfp4",
        ExpertFormat::Nvfp4 => "nvfp4", ExpertFormat::Bf16 => "bf16", ExpertFormat::Mxfp8 => "mxfp8",
    };
    let index = CENSUS_CAPACITIES.iter().position(|&rows| rows == compiled)
        .ok_or_else(|| anyhow::anyhow!("no Spark scratch census at export m{compiled}"))?;
    let has_widths = census.iter().any(|(f, k, width, _)| f == family && k == format_name && width.is_some());
    census.iter().filter(|(f, k, measured_width, _)| f == family && k == format_name
            && (!has_widths || *measured_width == Some(width)))
        .filter_map(|(.., scratch)| scratch.get(index).copied()).max()
        .ok_or_else(|| anyhow::anyhow!("no calibrated Spark slot scratch for {family}/{format:?} width{width}; add the package census or manifest-backed sizing (#776)"))
}

/// Stream-ordered device input/route/output planes of one owner at `rows`.
pub fn group_io_bytes(family: &str, format: ExpertFormat, geometry: cuteafd_core::ExpertGeometry, rows: u32) -> u64 {
    let hidden = u64::from(geometry.hidden);
    // BF16-input siblings are installed for block-FP8 MiMo/Step; NVFP4 and
    // BF16 weights consume BF16 directly. Other packages use FP8 K32 ingress.
    let bf16 = matches!(format, ExpertFormat::Nvfp4 | ExpertFormat::Bf16)
        || (matches!(family, "mimo_v2" | "step5") && format == ExpertFormat::Fp8Block128);
    let input = if bf16 { 2 * hidden } else { hidden + hidden / 32 };
    u64::from(rows) * (input + 8 * u64::from(geometry.topk) + 2 * hidden)
}

/// The worker's retained FP8-family groups for this rank: unequal rotated
/// widths and mixed weight formats each retain separate packages; repeated
/// layers of one group do not.
fn native_groups(input: &super::super::PlanInput, family: &str, working: &SparkWorkingSet, rank: usize)
    -> anyhow::Result<Option<(cuteafd_core::ExpertGeometry, Vec<(ExpertFormat, u32)>)>> {
    native_catalog_groups(input.expert_catalog()?, family, working, rank)
}

type NativeGroup = (ExpertFormat, Option<cuteafd_core::FfnActivation>, u32);

/// Derive the installed package's immutable identity once per layer and rank.
fn native_catalog_group(tensors: &cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors,
    family: &str, layer: usize, ranks: usize, rank: usize) -> anyhow::Result<Option<NativeGroup>> {
    if !tensors.has_layer(layer) { return Ok(None); }
    let shape = tensors.shape();
    let geom = shape.geometry()?;
    let view = tensors.for_layer_metadata(layer)?;
    let format = view.format();
    let of_layer = tensors.layer_package_family(layer)?;
    let (package_family, package_geom) = match of_layer.or_else(|| geom.spark_package_family(format == ExpertFormat::Mxfp4))
    {
        Some(resolved) => (resolved, geom),
        None => cuteafd_core::ExpertGeometry::by_package_family(family)
            .and_then(|canonical| {
                canonical
                    .spark_package_family(format == ExpertFormat::Mxfp4)
                    .map(|resolved| (resolved, canonical))
            })
            .ok_or_else(|| anyhow::anyhow!("unsupported {family} Spark expert geometry {geom:?}"))?,
    };
    let format_name = match format {
        ExpertFormat::Nvfp4 => "nvfp4",
        ExpertFormat::Bf16 => "bf16",
        ExpertFormat::Mxfp8 => "mxfp8",
        ExpertFormat::Mxfp4 => package_geom.mxfp4_spark_package().recipe_format(),
        ExpertFormat::Fp8Block128 => "fp8",
    };
    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(&format!("{package_family}:{format_name}"),
        shape.intermediate, ranks)?;
    let width = view.rank_width(ranks, rank, recipe.slicing)?.try_into()?;
    Ok(Some((format, view.activation(layer), width)))
}

fn native_catalog_groups(catalog: &cuteafd_loader_placement::OfficialV41Catalog, family: &str,
    working: &SparkWorkingSet, rank: usize) -> anyhow::Result<Option<(cuteafd_core::ExpertGeometry, Vec<(ExpertFormat, u32)>)>> {
    if !working.selected_ranks().contains(&rank) { return Ok(None); }
    let Some(tensors) = catalog.fp8() else { return Ok(None); };
    let geometry = tensors.shape().geometry()?;
    let mut groups = Vec::new();
    for &layer in &working.spark_layers {
        if let Some(key) = native_catalog_group(tensors, family, layer, working.spark_ranks, rank)? {
            if !groups.contains(&key) { groups.push(key); }
        }
    }
    anyhow::ensure!(!groups.is_empty(), "native Spark owner has no selected expert groups");
    Ok(Some((geometry, groups.into_iter().map(|(format, _, width)| (format, width)).collect())))
}

/// The same first-occurrence group inventory for every contiguous remote
/// suffix. This avoids repeating metadata walks for each candidate and
/// each prefill/decode extent, while retaining mixed-format activation keys.
pub struct NativeSuffixGroups {
    geometry: cuteafd_core::ExpertGeometry,
    suffixes: Vec<Vec<(ExpertFormat, u32)>>,
}

impl NativeSuffixGroups {
    pub fn owner_bytes(&self, family: &str, count: usize, extent: cuteafd_core::OwnerExtent)
        -> anyhow::Result<cuteafd_core::OwnerBytes> {
        let formats = self.suffixes.get(count).context("native Spark suffix outside inventory")?;
        anyhow::ensure!(!formats.is_empty(), "native Spark owner has no selected expert groups");
        fp8_owner_bytes(family, self.geometry, formats, extent)
    }
}

pub fn suffix_groups(keys: &[Option<NativeGroup>]) -> Vec<Vec<(ExpertFormat, u32)>> {
    let mut suffixes = vec![Vec::new(); keys.len() + 1];
    let mut groups = Vec::new();
    for (count, key) in keys.iter().enumerate().rev() {
        if let Some(key) = key {
            // Retain the same ordering as a forward scan of this suffix:
            // its first layer becomes the group's first occurrence.
            groups.retain(|other| other != key);
            groups.insert(0, *key);
        }
        suffixes[count] = groups.iter().map(|&(format, _, width)| (format, width)).collect();
    }
    suffixes
}

pub fn native_catalog_suffix_groups(catalog: &cuteafd_loader_placement::OfficialV41Catalog, family: &str,
    working: &SparkWorkingSet, rank: usize) -> anyhow::Result<NativeSuffixGroups> {
    anyhow::ensure!(working.selected_ranks().contains(&rank), "native Spark suffix needs a selected rank");
    let tensors = catalog.fp8().context("native Spark suffix needs expert headers")?;
    let geometry = tensors.shape().geometry()?;
    // Resolve/validate the full retained inventory in the existing forward
    // order before building suffix group selections in reverse.
    let keys = working.spark_layers.iter().map(|&layer|
        native_catalog_group(tensors, family, layer, working.spark_ranks, rank))
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(NativeSuffixGroups { geometry, suffixes: suffix_groups(&keys) })
}

/// One FP8-family owner: groups share one stream and one scratch arena sized
/// for the largest group package, while each group keeps its own I/O planes.
/// A prefill owner whose packages have a row-addressed program also charges
/// its merged-wave tables and arena at the widest merged wave
/// (`segment_rows`) and its staged input slices for every buffered unit.
pub fn fp8_owner_bytes(family: &str, geometry: cuteafd_core::ExpertGeometry, formats: &[(ExpertFormat, u32)],
    extent: cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    use cuteafd_core::spark_executions::{segment_input_bytes, segment_scratch_bytes, SegmentArithmetic, SEGMENT_MAX_ROWS};
    let mut scratch = 0;
    let mut io = 0u64;
    let mut address_staging = 0;
    let hidden = u64::from(geometry.hidden);
    for &(format, width) in formats {
        scratch = scratch.max(group_scratch(family, format, width, extent.compiled)?);
        io += group_io_bytes(family, format, geometry, extent.capacity);
        // Inkling's NVFP4 is dynamic-amax, not the static NVFP4 row-addressed
        // recipe. Its wave staging stays parked until a served card exists.
        if family == "inkling2" && format == ExpertFormat::Nvfp4 { continue; }
        // Installed row-addressed recipes and their smallest member units.
        let (minimum, arithmetic) = match format {
            // Every installed form is retained; W8A16 is the largest stream arena.
            ExpertFormat::Fp8Block128 => (769, SegmentArithmetic::Stream { act_row_bytes: width * 2 }),
            ExpertFormat::Mxfp4 => {
                let mxfp4 = geometry.mxfp4_spark_package();
                let act_row_bytes = if mxfp4.uses_mxfp8_stream_activations() {
                    cuteafd_core::spark_executions::mxfp8_act_row_bytes(width)
                        .context("W4A8 MXFP4 segment width")?
                } else {
                    width * 2
                };
                (mxfp4.segment_min_rows(), SegmentArithmetic::Stream { act_row_bytes })
            }
            ExpertFormat::Nvfp4 => (1, SegmentArithmetic::Nvfp4A4 { slice: width }),
            // One W8A8 stream program serves every form and row count.
            ExpertFormat::Mxfp8 => (1, SegmentArithmetic::Mxfp8 { act_row_bytes:
                cuteafd_core::spark_executions::mxfp8_act_row_bytes(width).context("MXFP8 segment width")? }),
            ExpertFormat::Bf16 => continue,
        };
        let (Some(rows), Some(staged)) = (extent.segment_rows().filter(|_| extent.staging_rows >= minimum),
            extent.staged_rows()) else { continue };
        let bytes = segment_scratch_bytes(geometry.hidden, geometry.experts, geometry.topk, arithmetic, rows,
            SEGMENT_MAX_ROWS).context("segment scratch overflow")?;
        scratch = scratch.max(bytes);
        io += u64::from(rows) * (16 + u64::from(geometry.topk) * 8);
        let row = if format == ExpertFormat::Nvfp4 { 2 * hidden } else { hidden + hidden / 32 };
        let sibling = (format == ExpertFormat::Fp8Block128 && matches!(family, "mimo_v2" | "step5")).then_some(2 * hidden);
        let old_input = u64::from(extent.capacity) * sibling.unwrap_or(row);
        io += segment_input_bytes(extent.capacity, staged, row.try_into()?, sibling.map(u32::try_from).transpose()?)
            .context("segmented input extent overflow")? - old_input;
        address_staging += u64::from(extent.staging_rows) * 16;
    }
    Ok(cuteafd_core::OwnerBytes { scratch, io,
        pinned_staging: u64::from(extent.staging_rows) * u64::from(geometry.topk) * 8 * formats.len() as u64 + address_staging })
}

/// Catalog adapter for callers that already resolved immutable checkpoint
/// selection. Uses exactly the shared group census and physical owner sum.
pub fn native_catalog_owner_bytes(catalog: &cuteafd_loader_placement::OfficialV41Catalog, family: &str,
    working: &SparkWorkingSet, rank: usize, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<cuteafd_core::OwnerBytes> {
    let Some((geometry, formats)) = native_catalog_groups(catalog, family, working, rank)?
        else { return Ok(Default::default()) };
    fp8_owner_bytes(family, geometry, &formats, extent)
}

/// Same catalog-owner dispatch for the EXL3 families. Missing recorded scratch
/// is an explicit shared census error, never a family-local extrapolation.
pub fn catalog_owner_bytes(catalog: &cuteafd_loader_placement::OfficialV41Catalog, family: &str,
    working: &SparkWorkingSet, rank: usize, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<cuteafd_core::OwnerBytes> {
    catalog_owner_bytes_with(catalog, family, working, rank, extent,
        cuteafd_loader_placement::plan::fitq_prefill::Request::default(), None).map(|(bytes, _)| bytes)
}

/// A coordinator may ship only RTX layouts. Once any Spark layout exists
/// for this world, both the planner and admission require the whole bank.
pub fn v41_fitq2_spark_root(
    manifest: Option<&std::path::Path>, class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
    world: usize,
) -> anyhow::Result<Option<std::path::PathBuf>> {
    use crate::plan::fitq_bank;
    let Some(path) = manifest else { return Ok(None) };
    let name = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", class.menu());
    let root = fitq_bank::package_root_beside(path, &name)?;
    Ok((root.try_exists()? && fitq_bank::pkg_root_has_spark_layouts(&root, world)?).then_some(root))
}

/// Rank-local V4.1 FITQ owners for both planner and worker admission.
pub fn v41_slot_owner(catalog: &cuteafd_loader_placement::OfficialV41Catalog, working: &SparkWorkingSet,
    rank: usize, extent: cuteafd_core::OwnerExtent, programs: cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms,
    manifest: Option<&std::path::Path>) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    let geometry = catalog.routed_experts().geometry()?;
    let slots = catalog.fitq2().context("missing V4.1 FITQ slots")?;
    use crate::plan::fitq_bank;
    let world = working.spark_ranks;
    let routed = slots.routed_programs()?;
    let layout = fitq_bank::RoutedLayout {
        geometry, width: slots.rank_width(world, rank, true)?, experts: geometry.experts as usize,
        routed, spark: true,
    };
    let installed = v41_fitq2_spark_root(manifest, routed.class, world)?
        .map(|root| root.join(format!("tp{world}-rank{rank}")));
    fitq_bank::spark_owner_bytes(geometry, extent, programs, |caps| {
        let bank = if let Some(dir) = &installed {
            layout.input_major_manifests(dir, caps, programs).with_context(|| {
                format!("check V4.1 Spark rank {rank} programs, rebuild the package or select EXL3_DECODE=exact and EXL3_PREFILL=exact")
            })?
        } else {
            caps.iter().map(|&cap| fitq_bank::offline_capacity_manifest(geometry, true,
                layout.width, layout.experts, cap, programs.prefill.routed_a8(cap))).collect()
        };
        Ok(vec![bank])
    })
}

/// Shared catalog-owner dispatch with the launch's `EXL3_PREFILL` request and optional
/// `PROGRAMS.json` manifest path. The package decides what runs
/// ([`cuteafd_loader_placement::plan::fitq_prefill::Request::routed_for`]).
/// Returns that resolved mode beside the bytes priced at it; the coordinator seals it into the
/// workers' selection, so they run what was priced. When an installed `tp<world>-rank<rank>` EXL3
/// package exists beside `manifest`, reads and validates its capacity manifests via
/// [`cuteafd_loader_placement::placement::rtx_onboard::routed_capacity_manifest`]; otherwise reads and
/// validates the sealed SM121 census row matching `(family, codebook, width, compact)`.
pub fn catalog_owner_bytes_with(catalog: &cuteafd_loader_placement::OfficialV41Catalog, family: &str,
    working: &SparkWorkingSet, rank: usize, extent: cuteafd_core::OwnerExtent,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request, manifest: Option<&std::path::Path>)
    -> anyhow::Result<(cuteafd_core::OwnerBytes, cuteafd_loader_placement::plan::fitq_prefill::Policy)> {
    catalog_owner_bytes_for_decode(catalog, family, working, rank, extent, requested, manifest, Policy::Exact)
}

fn catalog_owner_bytes_for_decode(catalog: &cuteafd_loader_placement::OfficialV41Catalog, family: &str,
    working: &SparkWorkingSet, rank: usize, extent: cuteafd_core::OwnerExtent,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request, manifest: Option<&std::path::Path>, decode: Policy)
    -> anyhow::Result<(cuteafd_core::OwnerBytes, cuteafd_loader_placement::plan::fitq_prefill::Policy)> {
    if catalog.fp8().is_some() {
        return Ok((native_catalog_owner_bytes(catalog, family, working, rank, extent)?,
            catalog.routed_prefill(requested, false)?));
    }
    let geometry = catalog.routed_experts().geometry()?;
    anyhow::ensure!(catalog.fitq2().is_none(),
        "V4.1 FITQ Spark pricing requires v41_slot_owner with resolved prefill and decode programs");
    let rows = exl3_census();
    // Paired package calibration cannot price FITQ or native slot programs.
    let paired = catalog.exl3().is_none_or(|exl3| exl3.fitq2_abi.is_paired() && !exl3.codebook().is_fitq());
    if paired && calibrated_exl3_prefill(family).is_some()
        && !rows.iter().any(|row| row["family"] == family && row["format"] == "exl3"
            && row["width"].is_number() && row.get("world").is_none()) {
        let segment_width = working.selected_ranks().contains(&rank)
            .then(|| exl3_catalog_segment_width(catalog, geometry, working.spark_ranks))
            .flatten();
        let resolved = catalog.worker_prefill_by_codebook(requested)?;
        return Ok((exl3_owner_bytes(family, geometry, extent, segment_width)?, resolved));
    }
    anyhow::ensure!(!working.spark_layers.is_empty(), "EXL3 worker has no retained layers");
    let package_family = match family {
        "deepseek_v41" => "v41",
        "glm5" => "glm", "glm5_flash" => "glmf", "kimi_k3" | "kimi_k31" => "kimik3",
        "muse_spark" => "muse", "mistral_large4" => "ml4", "deepseek_v4" => "dsv4p",
        "hy4_flash" => "hy4f", "ernie55_flash" => "ernie55f", "qwen4_moe" => "qwen4moe",
        "nemochonk" => geometry.family().context("NemoChonk EXL3 geometry has no Spark package family")?,
        other => other,
    };
    let exl3 = catalog.exl3().context("EXL3 worker needs its catalog")?;
    let tiers = cuteafd_loader_io::formats::exl3_storage::tier_tag(exl3.decoder_tiers());
    // The ERNIE checkpoint uses K4 from its two-tier K4/K5 MUL1 package.
    let tiers = if family == "ernie55_flash" && tiers == "4" { "45" } else { &tiers };
    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
        &format!("{package_family}:exl3-k{tiers}{}", exl3.codebook().package_suffix()),
        geometry.intermediate as usize, working.spark_ranks)?;
    let width: u32 = (*recipe.stored_widths.get(rank).context("EXL3 worker rank outside recipe")?).try_into()?;
    let compact = recipe.rule == cuteafd_core::tp_units::UnitRule::Rotated;
    let codebook = exl3.codebook();
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    let requested = if family == "qwen4_moe" && codebook == cuteafd_loader_io::Exl3Codebook::Mul1
        && requested.routed() == Request::Auto {
        // Keep both census and installed Spark packages at A16 until MUL1 is qualified, as on RTX.
        Request::Exact
    } else if family == "deepseek_v41" && codebook == cuteafd_loader_io::Exl3Codebook::Mul1 {
        requested.for_v41_sparks(working.spark_ranks).with_context(|| catalog.model_name().to_string())?
    } else { requested };
    let decoder_tiers = exl3.decoder_tiers();
    let layout = recipe.required_layouts.get(rank).context("EXL3 worker rank outside recipe")?;
    if decode == Policy::Int8 {
        anyhow::ensure!(family == "deepseek_v41" && codebook == cuteafd_loader_io::Exl3Codebook::Mul1 && !compact,
            "native routed INT8 decode requires ordinary V4.1 MUL1 expert slices");
    }
    if let Some(root) = cuteafd_loader_placement::placement::rtx_onboard::exl3_layout_package(catalog, manifest, layout)? {
        let fitq_prefill = if family == "nemochonk" {
            requested.routed_for_spark_tiers(Some(codebook), decoder_tiers, false, false)?
        } else {
            catalog.routed_prefill(requested,
                cuteafd_loader_placement::placement::rtx_onboard::package_ships_a8(&root)?)?
        };
        log_spark_prefill(codebook, extent.capacity, requested, fitq_prefill, &root.display());
        let programs = RoutedPrograms { prefill: fitq_prefill, decode, c6_decode: false };
        let capacities = programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), extent.capacity as usize)?;
        anyhow::ensure!(capacities.last() == Some(&extent.compiled), "EXL3 retained exports differ from owner extent");
        let manifests = capacities.iter().map(|&cap|
            cuteafd_loader_placement::placement::rtx_onboard::routed_capacity_manifest(&root, codebook, cap, programs)
        ).collect::<anyhow::Result<Vec<_>>>()?;
        validate_exl3_owner_manifests(&manifests, geometry, width, compact, Some(codebook),
            Some(decoder_tiers), &capacities, programs)?;
        return Ok((exl3_owner_bytes_from_manifests(&manifests, geometry, width, working.spark_ranks, compact, extent)?, fitq_prefill));
    }
    anyhow::ensure!(exl3.fitq2_abi != cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::NativeSlots,
        "native EXL3 slots require installed {}/{layout} manifests", exl3.package_name(package_family));
    anyhow::ensure!(decode == Policy::Exact,
        "EXL3_DECODE=rtx:int8 requires installed {layout}/m*-a8-decode manifests, which the 16-bit census cannot price");
    recorded_exl3_owner(rows, family, geometry, width, working.spark_ranks, compact,
        Some(codebook), Some(decoder_tiers), requested, extent)
        .with_context(|| format!("{}: {}/{layout} is not installed, and its Spark slot census row (#776) does not serve",
            catalog.model_name(), exl3.package_name(package_family)))
}

/// The mode the plan prices and seals; the worker repeats it as "EXL3 Spark routed prefill".
fn log_spark_prefill(codebook: cuteafd_loader_io::Exl3Codebook, capacity: u32,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
    resolved: cuteafd_loader_placement::plan::fitq_prefill::Policy, package: &dyn std::fmt::Display) {
    if (codebook.is_fitq() || resolved.routed())
        && capacity > cuteafd_loader_placement::plan::fitq_prefill::ROUTED_DECODE_ROWS {
        tracing::info!(%requested, %resolved, %package, "EXL3 Spark routed prefill plan");
    }
}

pub fn exl3_census() -> &'static [serde_json::Value] {
    static RECORDED: std::sync::OnceLock<Vec<serde_json::Value>> = std::sync::OnceLock::new();
    RECORDED.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../cuteafd-loader/src/plan/layout/spark_slot_census.json"))
            .expect("bundled Spark owner census is valid JSON")
    })
}

fn census_has_tiers(row: &serde_json::Value, target: &serde_json::Value) -> bool {
    row["manifests"][0]["bits"] == *target
}

/// The census manifests a capacity set runs, and the prefill policy they run at: a row records the
/// standard package, so one without `a8_manifests` is a package that prefills A16.
pub fn select_recorded_exl3_manifests(
    rows: &[serde_json::Value],
    family: &str,
    geometry: cuteafd_core::ExpertGeometry,
    width: u32,
    compact: bool,
    codebook: Option<cuteafd_loader_io::Exl3Codebook>,
    tiers: Option<&[usize]>,
    capacities: &[u32],
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
) -> anyhow::Result<(Vec<serde_json::Value>, cuteafd_loader_placement::plan::fitq_prefill::Policy)> {
    let matches_shape = |row: &&serde_json::Value| {
        row["family"] == family
            && row["format"] == "exl3"
            && row["width"].as_u64() == Some(u64::from(width))
            && row["compact"].as_bool().unwrap_or(false) == compact
    };
    let keyed_by_codebook = rows.iter().filter(matches_shape).any(|row| row.get("codebook").is_some());
    let matching: Vec<&serde_json::Value> = if keyed_by_codebook {
        let cb = codebook.with_context(|| format!(
            "EXL3 owner census for {family} width{width} compact={compact} requires an explicit codebook"
        ))?;
        rows.iter().filter(|row| matches_shape(row) && row["codebook"] == cb.marker()).collect()
    } else {
        rows.iter().filter(matches_shape).collect()
    };
    let row = if matching.len() > 1 {
        let t = tiers.with_context(|| format!(
            "EXL3 owner census for {family} {} width{width} compact={compact} requires explicit tiers",
            codebook.map_or("default", cuteafd_loader_io::Exl3Codebook::marker)
        ))?;
        let target = serde_json::json!(t);
        let mut by_tiers = matching.into_iter().filter(|row| census_has_tiers(row, &target));
        let matched = by_tiers.next().with_context(|| format!(
            "no EXL3 owner census for {family} {} tiers={t:?} width{width} compact={compact}",
            codebook.map_or("default", cuteafd_loader_io::Exl3Codebook::marker)
        ))?;
        anyhow::ensure!(
            by_tiers.next().is_none(),
            "duplicate EXL3 owner census for {family} {} tiers={t:?} width{width} compact={compact}",
            codebook.map_or("default", cuteafd_loader_io::Exl3Codebook::marker)
        );
        matched
    } else {
        matching.into_iter().next().with_context(|| format!(
            "no EXL3 owner census for {family} {} width{width} compact={compact}",
            codebook.map_or("default", cuteafd_loader_io::Exl3Codebook::marker)
        ))?
    };
    let a16_pool = row["manifests"].as_array().context("EXL3 census manifests absent")?;
    let a8_pool = row.get("a8_manifests").and_then(serde_json::Value::as_array);
    let fitq_prefill = requested.routed_for(codebook, a8_pool.is_some())?;
    if let (Some(cb), Some(&capacity)) = (codebook, capacities.last()) {
        log_spark_prefill(cb, capacity, requested, fitq_prefill,
            &format_args!("{} (census)", row["package"].as_str().unwrap_or("unnamed")));
    }
    let manifests: Vec<serde_json::Value> = capacities.iter().map(|&capacity| {
        let a8 = fitq_prefill.routed_a8(capacity);
        let pool = a8_pool.filter(|_| a8).unwrap_or(a16_pool);
        pool.iter()
            .find(|manifest| manifest["capacity"].as_u64() == Some(u64::from(capacity)))
            .cloned()
            .with_context(|| format!(
                "EXL3 census lacks {family} width{width}/m{capacity}{}",
                if a8 { "-a8" } else { "" }
            ))
    }).collect::<anyhow::Result<_>>()?;
    Ok((manifests, fitq_prefill))
}

/// One capacity's manifest carries the activations the resolved prefill runs there, in a form the engine runs.
fn check_activations(family: &str, codebook: cuteafd_loader_io::Exl3Codebook, manifest: &serde_json::Value, width: u32,
    capacity: u32, prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy) -> anyhow::Result<()> {
    use cuteafd_loader_placement::plan::fitq_prefill;
    let label = |a8| if a8 { "a8" } else { "a16" };
    let (expected, recorded) = (prefill.routed_a8(capacity), fitq_prefill::manifest_a8(manifest)?);
    anyhow::ensure!(recorded == expected,
        "{family} SM121 EXL3 manifest {} width{width}/m{capacity} activations ({}) differ from expected {}",
        codebook.marker(), label(recorded), label(expected));
    fitq_prefill::check_a8_form(manifest)
}

#[allow(clippy::too_many_arguments)]
fn validate_exl3_owner_manifests(
    manifests: &[serde_json::Value],
    geometry: cuteafd_core::ExpertGeometry,
    width: u32,
    compact: bool,
    codebook: Option<cuteafd_loader_io::Exl3Codebook>,
    tiers: Option<&[usize]>,
    capacities: &[u32],
    programs: RoutedPrograms,
) -> anyhow::Result<()> {
    let fitq_prefill = programs.prefill;
    anyhow::ensure!(manifests.len() == capacities.len(), "EXL3 retained manifests differ from owner extent");
    anyhow::ensure!(
        manifests.iter().zip(capacities).all(|(m, &cap)| {
            m["capacity"].as_u64() == Some(u64::from(cap))
                && m["hidden"].as_u64() == Some(u64::from(geometry.hidden))
                && m["experts"].as_u64() == Some(u64::from(geometry.experts))
                && m["top_k"].as_u64() == Some(u64::from(geometry.topk))
        }),
        "EXL3 census/checkpoint geometry mismatch"
    );
    if let Some(book) = cuteafd_loader_placement::plan::fitq_decode::native_a16_for_tiers(manifests, tiers)? {
        anyhow::ensure!(!compact && !geometry.fp32_combined_reply() && !geometry.partial_replies()
            && codebook.is_none_or(|expected| expected == book),
            "native {} Spark slots require ordinary tiers and BF16 replies", book.marker());
        for (m, &cap) in manifests.iter().zip(capacities) {
            programs.check_export(cap, m)?;
            anyhow::ensure!(m["compute"] == serde_json::json!([12, 1]) && m["physical_sms"] == 48
                && m["sms"] == 48 && m["intermediate"] == width && m["output_dtype"] == "bf16"
                && m["activation"].as_str().unwrap_or("silu") == geometry.activation().exl3_manifest_name()
                && m["swiglu_limit"] == serde_json::json!(geometry.swiglu_limit()),
                "invalid native {} Spark slot geometry for width{width}/m{cap}", book.marker());
        }
    } else if geometry.fp32_combined_reply() {
        anyhow::ensure!(manifests.iter().all(|m| m["compute"] == serde_json::json!([12, 1])
            && m["physical_sms"] == 48 && m["sms"] == 48 && m["intermediate"] == width
            && m["activation"] == "situ" && m["output_dtype"] == "fp32" && m["codebook"] == "mul1"
            && m["bits"] == serde_json::json!([4, 5]) && m.get("input_format").is_none_or(|v| v == "bf16")
            && (m["descriptor_rows"] == 7) == compact), "invalid ERNIE SM121 census");
    } else if geometry.same_shape(&cuteafd_core::ExpertGeometry::DEEPSEEK_V41) {
        for (m, &cap) in manifests.iter().zip(capacities) {
            anyhow::ensure!(m["compute"] == serde_json::json!([12, 1]) && m["sms"] == 48 && m["intermediate"] == u64::from(width)
                && m["output_dtype"] == "bf16" && m.get("input_format").is_none_or(|v| v == "bf16")
                && (m["descriptor_rows"] == 7) == compact
                && tiers.is_none_or(|t| if programs.a8_decode(cap) {
                    !compact && m["swiglu_limit"] == 10.0 && t.iter().all(|code|
                        m["bits"].as_array().is_some_and(|menu| menu.iter().any(|value| value == *code as u64)))
                } else { m["bits"] == serde_json::json!(t) }),
                "invalid DeepSeek V4.1 SM121 EXL3 manifest for width{width}/m{cap}");
            if let Some(codebook) = codebook {
                codebook.check_aot_codebook(m)?;
                if programs.a8_decode(cap) {
                    programs.check_export(cap, m)?;
                } else {
                    check_activations("DeepSeek V4.1", codebook, m, width, cap, fitq_prefill)?;
                }
            }
        }
    } else if geometry.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE)
        || (geometry.same_shape(&cuteafd_core::ExpertGeometry::GLM5_FLASH)
            && codebook.is_some_and(|cb| cb.is_fitq())) {
        let family = if geometry.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE) { "Qwen4 MoE" } else { "GLM5 Flash" };
        for (m, &cap) in manifests.iter().zip(capacities) {
            anyhow::ensure!(
                m["compute"] == serde_json::json!([12, 1])
                    && m["physical_sms"] == 48
                    && m["sms"] == 48
                    && m["intermediate"] == u64::from(width)
                    && m["output_dtype"] == "bf16"
                    && m.get("input_format").is_none_or(|v| v == "bf16")
                    && m.get("activation").is_none_or(|v| v == "silu")
                    && m.get("descriptor_rows").is_none_or(|v| v == 3)
                    && !m["row_addresses"].as_bool().unwrap_or(false)
                    && tiers.is_none_or(|t| m["bits"] == serde_json::json!(t)),
                "invalid {family} SM121 EXL3 manifest for width{width}/m{cap}"
            );
            if let Some(cb) = codebook {
                cb.check_aot_codebook(m)?;
                check_activations(family, cb, m, width, cap, fitq_prefill)?;
            }
        }
    } else if geometry.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_NANO)
        || geometry.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_FLASH)
    {
        for (m, &cap) in manifests.iter().zip(capacities) {
            anyhow::ensure!(
                m["compute"] == serde_json::json!([12, 1])
                    && m["physical_sms"] == 48
                    && m["sms"] == 48
                    && m["intermediate"] == u64::from(width)
                    && m["output_dtype"] == "bf16"
                    && m.get("input_format").is_none_or(|v| v == "bf16")
                    && m["activation"] == "clamped_relu2"
                    && (m["descriptor_rows"] == 7) == compact
                    && !m["row_addresses"].as_bool().unwrap_or(false)
                    && tiers.is_none_or(|t| m["bits"] == serde_json::json!(t)),
                "invalid NemoChonk SM121 EXL3 manifest for width{width}/m{cap}"
            );
            if let Some(cb) = codebook {
                cb.check_aot_codebook(m)?;
                check_activations("NemoChonk", cb, m, width, cap, fitq_prefill)?;
            }
        }
    }
    Ok(())
}

/// Singleton (non-segmented) EXL3 Spark owner bytes: package-derived scratch slab,
/// one input plane (`BF16` when `geometry.exl3_bf16_input()`, else `FP8 K32`) plus routes at
/// `extent.capacity`, and per-unit pinned route staging (`extent.staging_rows`).
pub fn exl3_singleton_owner_bytes(
    scratch: u64,
    geometry: cuteafd_core::ExpertGeometry,
    extent: cuteafd_core::OwnerExtent,
) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    let hidden = u64::from(geometry.hidden);
    let input_row = if geometry.exl3_bf16_input() { hidden * 2 } else { hidden * 33 / 32 };
    let route_io = u64::from(extent.capacity)
        .checked_mul(u64::from(geometry.topk) * 8)
        .context("EXL3 owner route I/O overflow")?;
    let io = u64::from(extent.capacity)
        .checked_mul(input_row)
        .and_then(|v| v.checked_add(route_io))
        .context("EXL3 owner I/O overflow")?;
    let pinned_staging = u64::from(extent.staging_rows)
        .checked_mul(u64::from(geometry.topk) * 8)
        .context("EXL3 owner route staging overflow")?;
    Ok(cuteafd_core::OwnerBytes { scratch, io, pinned_staging })
}

/// Shared EXL3 owner bytes for manifest-backed Spark owners (`ml4`, `muse`,
/// and `catalog_owner_bytes_with` / `recorded_exl3_owner_bytes`).
///
/// When merged waves are active (`segment_width`, `segment_rows`, and
/// `staged_rows` are all present), singleton shared scratch (including
/// `shared.wire`) shares one backing slab with the segment arena's
/// non-`workspace` regions (`Exl3WorkspaceLayout::combined_with_segment`),
/// and `inputs[0]` shares the staged input plane (`staged.max(capacity)` rows).
fn exl3_manifest_owner_bytes(
    manifests: &[serde_json::Value],
    geometry: cuteafd_core::ExpertGeometry,
    epilogue: Exl3Epilogue,
    segment_width: Option<u32>,
    extent: cuteafd_core::OwnerExtent,
) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    let bf16_input = geometry.exl3_bf16_input();
    let layout = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
        manifests, !bf16_input, epilogue)?;
    let hidden = u64::from(geometry.hidden);
    let input_row = if bf16_input { hidden * 2 } else { hidden * 33 / 32 };
    let route_io = u64::from(extent.capacity)
        .checked_mul(u64::from(geometry.topk) * 8)
        .context("EXL3 owner route I/O overflow")?;
    let pinned_routes = u64::from(extent.staging_rows) * u64::from(geometry.topk) * 8;
    if let (Some(width), Some(rows), Some(staged)) = (segment_width, extent.segment_rows(), extent.staged_rows()) {
        let segment = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(
            geometry.hidden, width, geometry.topk, geometry.experts);
        let (seg_layout, seg_total) = segment.named_layout(rows).context("EXL3 merged-wave layout overflow")?;
        let scratch = layout.combined_with_segment(&seg_layout, seg_total)?
            .checked_add(cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES)
            .context("EXL3 combined workspace overflow")?;
        let staged_row = exl3_staged_row_bytes(geometry);
        anyhow::ensure!(staged_row == input_row, "EXL3 merged-wave ingress row mismatch");
        let input_io = u64::from(staged.max(extent.capacity))
            .checked_mul(input_row)
            .context("EXL3 staged input I/O overflow")?;
        let tables = u64::from(rows)
            .checked_mul(16 + 8 * u64::from(geometry.topk))
            .context("EXL3 merged-wave tables overflow")?;
        let io = input_io.checked_add(route_io)
            .and_then(|v| v.checked_add(tables))
            .context("EXL3 merged-wave I/O overflow")?;
        let pinned_staging = pinned_routes
            .checked_add(u64::from(extent.staging_rows) * 16)
            .context("EXL3 merged-wave descriptor overflow")?;
        return Ok(cuteafd_core::OwnerBytes { scratch, io, pinned_staging });
    }
    exl3_singleton_owner_bytes(layout.bytes()?, geometry, extent)
}

/// Merge a calibrated EXL3 prefill owner's waves into `bytes`: the segment
/// arena shares backing storage with singleton scratch (`max` plus conservative
/// capacity-private headroom), `inputs[0]` aliases the staged plane, and wave
/// tables and pinned descriptors add once.
pub fn exl3_merge_calibrated_waves(
    bytes: &mut cuteafd_core::OwnerBytes,
    geometry: cuteafd_core::ExpertGeometry,
    width: u32,
    extent: cuteafd_core::OwnerExtent,
) -> Option<()> {
    let (Some(rows), Some(staged)) = (extent.segment_rows(), extent.staged_rows()) else { return Some(()) };
    let segment = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(
        geometry.hidden, width, geometry.topk, geometry.experts);
    let seg_arena = segment.layout(rows)?.1;
    let private_head: u64 = 64 << 10;
    bytes.scratch = bytes.scratch
        .max(seg_arena.checked_add(private_head)?)
        .checked_add(cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES)?;
    let staged_row = exl3_staged_row_bytes(geometry);
    let extra_rows = u64::from(staged.saturating_sub(extent.capacity));
    let tables = u64::from(rows).checked_mul(16 + 8 * u64::from(geometry.topk))?;
    bytes.io = bytes.io
        .checked_add(extra_rows.checked_mul(staged_row)?)?
        .checked_add(tables)?;
    bytes.pinned_staging = bytes.pinned_staging.checked_add(u64::from(extent.staging_rows) * 16)?;
    Some(())
}

/// Shared EXL3 Spark owner bytes derived directly from a rank's retained SM121 package manifests.
pub fn exl3_package_owner_bytes_from_manifests(
    manifests: &[serde_json::Value],
    geometry: cuteafd_core::ExpertGeometry,
    width: u32,
    world: usize,
    compact: bool,
    extent: cuteafd_core::OwnerExtent,
) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    exl3_owner_bytes_from_manifests(manifests, geometry, width, world, compact, extent)
}

fn exl3_owner_bytes_from_manifests(
    manifests: &[serde_json::Value],
    geometry: cuteafd_core::ExpertGeometry,
    width: u32,
    world: usize,
    compact: bool,
    extent: cuteafd_core::OwnerExtent,
) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    // Native decode's bits are the entire supported menu. Only the paired prefill
    // tiers determine whether the package carries merged-wave segment kernels.
    let has_paired_prefill = manifests.iter().any(|m| m["exl3_slots"].is_null());
    let tiers = manifests.iter().filter(|m| m["exl3_slots"].is_null()).filter_map(|m| m["bits"].as_array()).flatten().filter_map(serde_json::Value::as_u64)
        .map(|bits| bits as usize).collect::<Vec<_>>();
    // Slot manifests advertise a class menu, while offline sizing can omit bits entirely.
    // Neither the menu nor the checkpoint's selected tiers determine segment support.
    let fitq = manifests.iter().any(|m| m["codebook"] == "fitq" || !m["fitq2_slots"].is_null());
    let segment_width = (has_paired_prefill && !fitq && exl3_tiers_have_segments(&tiers)
        && exl3_has_segments(geometry, width, compact.then_some(world), world))
        .then_some(width);
    exl3_manifest_owner_bytes(manifests, geometry, Exl3Epilogue::Sum, segment_width, extent)
}

pub fn recorded_exl3_owner_bytes(rows: &[serde_json::Value], family: &str,
    geometry: cuteafd_core::ExpertGeometry, width: u32, world: usize, compact: bool, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<cuteafd_core::OwnerBytes> {
    recorded_exl3_owner_bytes_for(rows, family, geometry, width, world, compact,
        None, None, cuteafd_loader_placement::plan::fitq_prefill::Request::Exact, extent)
}

pub fn recorded_exl3_owner_bytes_for(rows: &[serde_json::Value], family: &str,
    geometry: cuteafd_core::ExpertGeometry, width: u32, world: usize, compact: bool,
    codebook: Option<cuteafd_loader_io::Exl3Codebook>, tiers: Option<&[usize]>,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<cuteafd_core::OwnerBytes> {
    recorded_exl3_owner(rows, family, geometry, width, world, compact, codebook, tiers, requested, extent)
        .map(|(bytes, _)| bytes)
}

/// A recorded owner's bytes and the prefill policy they are priced at.
pub fn recorded_exl3_owner(rows: &[serde_json::Value], family: &str,
    geometry: cuteafd_core::ExpertGeometry, width: u32, world: usize, compact: bool,
    codebook: Option<cuteafd_loader_io::Exl3Codebook>, tiers: Option<&[usize]>,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<(cuteafd_core::OwnerBytes, cuteafd_loader_placement::plan::fitq_prefill::Policy)> {
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(extent.capacity as usize)?;
    anyhow::ensure!(capacities.last() == Some(&extent.compiled), "EXL3 retained exports differ from owner extent");
    let (manifests, fitq_prefill) = select_recorded_exl3_manifests(
        rows, family, geometry, width, compact, codebook, tiers, &capacities, requested,
    )?;
    // Recorded rows describe scratch. Installed kernels additionally pass the ABI
    // check in routed_capacity_manifest before owner validation.
    validate_exl3_owner_manifests(&manifests, geometry, width, compact,
        codebook, tiers, &capacities, fitq_prefill.into())?;
    Ok((exl3_owner_bytes_from_manifests(&manifests, geometry, width, world, compact, extent)?, fitq_prefill))
}

#[cfg(any(test, feature = "test-support"))]
pub fn recorded_exl3_manifests(
    family: &str,
    geometry: cuteafd_core::ExpertGeometry,
    width: u32,
    compact: bool,
    codebook: cuteafd_loader_io::Exl3Codebook,
    tiers: Option<&[usize]>,
    capacity: u32,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
) -> anyhow::Result<Vec<serde_json::Value>> {
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(capacity as usize)?;
    select_recorded_exl3_manifests(
        exl3_census(), family, geometry, width, compact, Some(codebook), tiers, &capacities, requested,
    ).map(|(manifests, _)| manifests)
}

/// One native NVFP4 owner on the shared FP8-family worker: the installed
/// package's measured scratch at the compiled export (census), BF16 ingress
/// I/O at the owner's capacity, and packed route staging per queued unit.
pub fn nvfp4_owner_bytes(family: &str, geometry: cuteafd_core::ExpertGeometry, width: u32,
    extent: cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    fp8_owner_bytes(family, geometry, &[(ExpertFormat::Nvfp4, width)], extent)
}

/// [`nvfp4_owner_bytes`] with the exact NVFP4 wire ingress: the same package
/// scratch (the NVFP4-wire sibling's regions equal the BF16-input ones), and
/// the device input plane, including every staged unit's slice of a merged
/// wave, holds wire rows instead of BF16 rows (the worker sizes both from the
/// package's `input_row_bytes`).
pub fn nvfp4_owner_bytes_for(family: &str, geometry: cuteafd_core::ExpertGeometry, width: u32,
    extent: cuteafd_core::OwnerExtent, nvfp4_wire: bool) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    let mut bytes = nvfp4_owner_bytes(family, geometry, width, extent)?;
    if nvfp4_wire {
        let hidden = geometry.hidden as usize;
        // Input rows the BF16 charge holds: the ordinary plane, or the staged
        // slices when the owner merges waves (they cover the plane).
        let rows = match (extent.segment_rows(), extent.staged_rows()) {
            (Some(_), Some(staged)) => staged.max(extent.capacity),
            _ => extent.capacity,
        };
        let saved = (2 * hidden - cuteafd_core::nvfp4_wire_row_bytes(hidden)) as u64 * u64::from(rows);
        bytes.io = bytes.io.checked_sub(saved).context("NVFP4 wire owner input below BF16")?;
    }
    Ok(bytes)
}

/// Calibrated bytes of one prefill-scale EXL3 owner at 4096 rows, wire and routes included. None for a family
/// whose owners are sized from its package's own manifests, installed or in the census.
fn calibrated_exl3_prefill(family: &str) -> Option<u64> {
    match family {
        "glm5_flash" => Some(611 * (1 << 20)),
        "deepseek_v4" => Some(815 * (1 << 20)),
        "deepseek_v41" | "nemochonk" => None,
        "kimi_k3" => Some(cuteafd_loader_placement::family_options::KIMI_SPARK_SLOT_BYTES),
        other => Some(spark_slot_bytes(other, 4096)).filter(|&bytes| bytes > 0),
    }
}

/// Whether `family`'s Spark owners are sized from its installed or recorded EXL3 package, not from a calibrated total.
pub fn sized_from_package(family: &str, backend: crate::plan::spark_executions::SparkBackend) -> bool {
    matches!(backend, crate::plan::spark_executions::SparkBackend::Exl3(_))
        && !matches!(family, "muse_spark" | "mistral_large4") && calibrated_exl3_prefill(family).is_none()
}

/// Whether `family`'s owners are known to hold everything the separate intake and wave rows stand for: checked
/// against the worker's allocations for V4.1 only. Any other family keeps both rows until it is checked too.
pub fn owners_hold_intake(family: &str, backend: crate::plan::spark_executions::SparkBackend) -> bool {
    family == "deepseek_v41" && sized_from_package(family, backend)
}

// A full package replaces both legacy rows. A bounded input proof only
// covers an intake that fits, never the independent wave residual.
enum ExecutionCoverage {
    Package,
    Intake(u64),
}

fn remove_covered_io(device: &mut DeviceLayout, covered: ExecutionCoverage) {
    device.items.retain(|item| match covered {
        ExecutionCoverage::Package => !matches!(item.group.as_str(), "expert waves" | "expert intake"),
        ExecutionCoverage::Intake(bytes) => item.group != "expert intake" || item.bytes > bytes,
    });
}

/// [`charge_owners`] for [`owners_hold_intake`]. They hold the request, decoded and route planes as well
/// as the scratch, so neither the separate intake nor the old wave allowance is charged beside them.
pub fn charge_package_owners(device: &mut DeviceLayout, executions: &cuteafd_core::SparkExecutions,
    bytes: impl Fn(cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes>) -> anyhow::Result<()> {
    remove_covered_io(device, ExecutionCoverage::Package);
    charge_owners(device, executions, bytes)
}

/// EXL3 owner bytes. Prefill-scale exports charge the calibrated retained
/// arena maxima plus private capacity state (#762 census totals, which include
/// 4096 rows of K32 wire/routes; those rows are re-charged as the owner's I/O
/// at its own capacity). Decode exports charge the retained decode set:
/// - `m1/m16/m80`: `DECODE_SET = 51 MiB` (largest fallback high-water: GLM tp1
///   `50,445,548 B` = `48.11 MiB`; census max `kimik3 w=3072` `49,562,464 B` = `47.27 MiB`).
/// - `m1/m16/m80/m128`: `DECODE_SET_128 = 76 MiB` (measured census high-water:
///   `kimik3 w=3072` `75,994,728 B` = `72.47 MiB` across all 12 EXL3 families at
///   pinned SparkInfer `45b88890`, preserving the ~3.5 MiB headroom margin).
/// Packed routes stage per queued unit.
pub fn exl3_owner_bytes(family: &str, geometry: cuteafd_core::ExpertGeometry, extent: cuteafd_core::OwnerExtent,
    segment_width: Option<u32>) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    const DECODE_SET: u64 = 51 * (1 << 20);
    const DECODE_SET_128: u64 = 76 * (1 << 20);
    let hidden = u64::from(geometry.hidden);
    let topk = u64::from(geometry.topk);
    let row = hidden + hidden / 32 + 8 * topk;
    let scratch = if extent.compiled <= 80 { DECODE_SET }
        else if extent.compiled <= 128 { DECODE_SET_128 }
        else {
        calibrated_exl3_prefill(family).with_context(|| format!(
            "no calibrated Spark EXL3 scratch for {family}; add the package census (#776)"))?.saturating_sub(4096 * row)
    };
    let mut bytes = cuteafd_core::OwnerBytes { scratch, io: u64::from(extent.capacity) * row,
        pinned_staging: u64::from(extent.staging_rows) * topk * 8 };
    if let Some(width) = segment_width {
        exl3_merge_calibrated_waves(&mut bytes, geometry, width, extent)
            .context("EXL3 merged-wave extent overflow")?;
    }
    Ok(bytes)
}

/// Mirror the packager for both recorded and derived owner sizes. A
/// compact world shares one stored pitch even when live expert widths vary.
/// FP32-reply (ERNIE) and partial-reply (Muse) layouts merge only where
/// qualified, keyed by the world: `world` is required for them and ignored
/// otherwise.
pub fn exl3_has_segments(geometry: cuteafd_core::ExpertGeometry, width: u32, compact_world: Option<usize>,
    world: usize) -> bool {
    use cuteafd_core::spark_executions::Exl3SegmentGeometry;
    if geometry.fp32_combined_reply() {
        // BF16 rows in, native FP32 token sums out through the reply-row
        // addresses, on qualified noncompact layouts only.
        return compact_world.is_none() && geometry.hidden % 512 == 0
            && Exl3SegmentGeometry::qualified_fp32(geometry, world, width as usize);
    }
    if geometry.partial_replies() {
        // Per-expert partial replies merge only on their qualified noncompact
        // layouts (`partial_segment_layouts`, Muse TP4): the row-addressed core,
        // then each member's own partial epilogue.
        return compact_world.is_none() && geometry.hidden % 512 == 0
            && Exl3SegmentGeometry::qualified_partial(geometry, world, width as usize);
    }
    if geometry.exl3_bf16_input() {
        // Non-FP32-reply BF16-ingress layouts (Qwen4 MoE) run ordinary scalar-row
        // exports without segment programs.
        return false;
    }
    geometry.hidden % 512 == 0
        && compact_world.is_none_or(|world| Exl3SegmentGeometry::qualified_compact(geometry, world, width as usize))
}

/// Check the tier encodings supported by row-addressed kernels. Callers
/// must separately exclude FITQ slot packages, even for plain 4/6-bit tiers.
pub fn exl3_tiers_have_segments(tiers: &[usize]) -> bool {
    use cuteafd_loader_io::formats::exl3_storage::{EXL3_K2P5, fitq_srow_header_bytes};
    tiers.iter().all(|&b| b != EXL3_K2P5 && fitq_srow_header_bytes(b) == 0)
}

/// [`exl3_segment_width`] of the package `catalog` runs.
pub fn exl3_catalog_segment_width(catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    geometry: cuteafd_core::ExpertGeometry, world: usize) -> Option<u32> {
    if catalog.exl3().is_some_and(|exl3| !exl3.fitq2_abi.is_paired() || exl3.codebook().is_fitq()
        || !exl3_tiers_have_segments(exl3.decoder_tiers())) { return None; }
    exl3_segment_width(geometry, world)
}

pub fn exl3_segment_width(geometry: cuteafd_core::ExpertGeometry, world: usize) -> Option<u32> {
    let ranks = u32::try_from(world).ok()?;
    let blocks = geometry.intermediate / 128;
    if ranks == 0 || ranks > blocks || geometry.intermediate % 128 != 0 {
        return None;
    }
    let width = blocks.div_ceil(ranks) * 128;
    exl3_has_segments(geometry, width, (blocks % ranks != 0).then_some(world), world).then_some(width)
}

/// Bytes of one staged ingress row a merged wave copies: the K32 wire, or
/// BF16 rows for FP32-reply families (their program reads BF16 as is).
pub fn exl3_staged_row_bytes(geometry: cuteafd_core::ExpertGeometry) -> u64 {
    let hidden = u64::from(geometry.hidden);
    if geometry.fp32_combined_reply() { 2 * hidden } else { hidden + hidden / 32 }
}

/// Unshared (additive) merged-wave baseline for a prefill owner on an EXL3
/// layout that ships a segments program: `(device bytes, pinned descriptor
/// bytes per queued unit)` — the segment arena + LUT at the widest merged
/// wave, every staged unit's ingress slice, and the address/route tables.
/// Actual planner and worker sizing (`exl3_manifest_owner_bytes`,
/// `exl3_merge_calibrated_waves`, `Exl3Worker::plan_for_extent`) shares one
/// backing slab between singleton scratch and the segment arena and aliases
/// `inputs[0]` onto the staged plane, so live reservations are strictly below
/// `singleton + exl3_wave_bytes`.
pub fn exl3_wave_bytes(geometry: cuteafd_core::ExpertGeometry, width: u32,
    extent: cuteafd_core::OwnerExtent) -> Option<(u64, u64)> {
    let (Some(rows), Some(staged)) = (extent.segment_rows(), extent.staged_rows()) else { return Some((0, 0)) };
    let segment = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(geometry.hidden, width,
        geometry.topk, geometry.experts);
    let arena = segment.layout(rows)?.1 + cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES;
    let tables = u64::from(rows) * (16 + 8 * u64::from(geometry.topk));
    Some((arena + u64::from(staged) * exl3_staged_row_bytes(geometry) + tables, u64::from(extent.staging_rows) * 16))
}

/// Muse retains the widest installed TP slice of this world, never a refused
/// world's wider package. Keep each capacity's allocation owners/aliases so
/// admission uses the same arena census as the EXL3 worker.
pub fn muse_owner_bytes(world: usize, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<cuteafd_core::OwnerBytes> {
    use std::sync::OnceLock;
    static CENSUS: OnceLock<Vec<serde_json::Value>> = OnceLock::new();
    let census = CENSUS.get_or_init(|| serde_json::from_str(include_str!("../../../../cuteafd-loader/src/plan/layout/spark_slot_census.json"))
        .expect("bundled Spark slot census is valid JSON"));
    let row = census.iter().find(|row| row["family"] == "muse_spark" && row["format"] == "exl3"
        && row["world"].as_u64() == Some(world as u64))
        .with_context(|| format!("no Muse Spark TP{world} EXL3 allocation census"))?;
    let capacities = cuteafd_core::Exl3RowPolicy::Nearest.capacities(extent.capacity as usize)?;
    anyhow::ensure!(capacities.last() == Some(&extent.compiled), "Muse owner export and retained capacities disagree");
    let installed = row["manifests"].as_array().context("Muse census has no capacity witnesses")?;
    let manifests = capacities.into_iter().map(|capacity| installed.iter()
        .find(|manifest| manifest["capacity"].as_u64() == Some(u64::from(capacity)))
        .cloned().with_context(|| format!("Muse Spark TP{world} census has no m{capacity}")))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let geometry = cuteafd_core::ExpertGeometry::MUSE_SPARK;
    // One device set of three u32 row maps per owner; the pinned maps are per
    // queued unit (each unit's upload reads its own until its fence).
    let maps = u64::from(extent.capacity) * 12;
    let mut bytes = exl3_manifest_owner_bytes(
        &manifests, geometry, Exl3Epilogue::PartialReplies, exl3_segment_width(geometry, world), extent)?;
    bytes.scratch += maps;
    bytes.pinned_staging += maps;
    Ok(bytes)
}

/// Retained allocation witnesses of the widest installed ML4 slice in this
/// world. Capacity-private state and low-row alias owners match the worker.
pub fn ml4_owner_bytes(world: usize, extent: cuteafd_core::OwnerExtent)
    -> anyhow::Result<cuteafd_core::OwnerBytes> {
    use std::sync::OnceLock;
    static CENSUS: OnceLock<Vec<serde_json::Value>> = OnceLock::new();
    let census = CENSUS.get_or_init(|| serde_json::from_str(include_str!("../../../../cuteafd-loader/src/plan/layout/spark_slot_census.json"))
        .expect("bundled Spark slot census is valid JSON"));
    let row = census.iter().find(|row| row["family"] == "mistral_large4" && row["format"] == "exl3"
        && row["world"].as_u64() == Some(world as u64))
        .with_context(|| format!("no Mistral Large 4 TP{world} EXL3 allocation census"))?;
    let geometry = cuteafd_core::ExpertGeometry::MISTRAL_LARGE4;
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(extent.capacity as usize)?;
    anyhow::ensure!(capacities.last() == Some(&extent.compiled), "ML4 owner export and retained capacities disagree");
    let installed = row["manifests"].as_array().context("ML4 census has no capacity witnesses")?;
    let manifests = capacities.into_iter().map(|capacity| installed.iter()
        .find(|manifest| manifest["capacity"].as_u64() == Some(u64::from(capacity)))
        .cloned().with_context(|| format!("Mistral Large 4 TP{world} census has no m{capacity}")))
        .collect::<anyhow::Result<Vec<_>>>()?;
    exl3_manifest_owner_bytes(
        &manifests, geometry, Exl3Epilogue::Sum, exl3_segment_width(geometry, world), extent)
}

// V4.1 MXFP4 retains the FP8 K32 request, routes and BF16 reply in each
// execution. Keep any wider intake and the independent wave residual.
fn credit_v41_intake(device: &mut DeviceLayout, executions: &cuteafd_core::SparkExecutions,
    family: &str, backend: crate::plan::spark_executions::SparkBackend) {
    if family == "deepseek_v41" && backend == crate::plan::spark_executions::SparkBackend::V41 {
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        let wire = u64::from(geometry.hidden) * 33 / 32;
        let covered = u64::from(executions.capacity()) * cuteafd_core::spark_worker_intake_row_bytes(geometry, wire, false);
        remove_covered_io(device, ExecutionCoverage::Intake(covered));
    }
}

/// Native width states coexist, while their stream and live I/O are shared.
pub fn mxfp4_owner_bytes(geometry: cuteafd_core::ExpertGeometry,
    artifacts: &[cuteafd_core::tp_units::NativeArtifact], coded: bool,
    extent: cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    anyhow::ensure!(!artifacts.is_empty() && artifacts.len() <= 2,
        "native owner needs one or two retained width states");
    let mut scratch = 0u64;
    for artifact in artifacts {
        let exports = cuteafd_core::mxfp4_layouts::native_export_capacities(
            geometry.family().context("unknown native expert family")?, &artifact.name);
        let grouped = exports.grouped_decode(extent.compiled).map_err(anyhow::Error::msg)?;
        let mut capacities = vec![extent.compiled];
        if extent.compiled > 1 { capacities.push(1); }
        if extent.compiled > grouped { capacities.push(grouped); }
        for &capacity in &capacities {
            let bytes = cuteafd_core::mxfp4_layouts::native_scratch_bytes(geometry.hidden as usize,
                geometry.experts as usize, geometry.topk as usize, artifact.logical,
                artifact.role, capacity, coded).context("invalid native owner scratch geometry")?;
            scratch = scratch.checked_add(bytes).context("native width scratch sum overflow")?;
        }
    }
    let waves = cuteafd_loader_placement::serving_capacity::spark_waves::staging(extent, geometry)?;
    Ok(cuteafd_core::OwnerBytes { scratch,
        io: u64::from(extent.capacity) * (u64::from(geometry.hidden) * 97 / 32
            + u64::from(geometry.topk) * 8) + waves.plane_bytes + waves.table_bytes,
        pinned_staging: u64::from(extent.staging_rows) * u64::from(geometry.topk) * 8 + waves.pinned_per_unit })
}

pub fn mxfp4_rank_artifacts(catalog: &cuteafd_loader_placement::OfficialV41Catalog, working: &SparkWorkingSet,
    rank: usize) -> anyhow::Result<Vec<cuteafd_core::tp_units::NativeArtifact>> {
    let shape = catalog.routed_experts();
    let artifacts = cuteafd_core::tp_units::native_spark_artifacts(shape.hidden,
        shape.intermediate, working.spark_ranks)?;
    let mut retained = Vec::new();
    for &layer in &working.spark_layers {
        if layer < shape.first_layer { continue; }
        let unit = cuteafd_core::mxfp4_layouts::ownership_unit(shape.intermediate, working.spark_ranks);
        let shard = cuteafd_core::tp_units::LayerShard::new(shape.intermediate, unit,
            layer, working.spark_ranks, rank)?;
        let artifact = artifacts.iter().find(|artifact| artifact.logical == shard.width)
            .context("native layer has no matching artifact")?;
        if !retained.contains(artifact) { retained.push(artifact.clone()); }
    }
    Ok(retained)
}

/// Legacy calibrated slot bound (stream, scratch, inputs and staging at
/// the compiled 4096-row export) for backends without a census.
fn legacy_owner_bytes(family: &str, geometry: cuteafd_core::ExpertGeometry,
    extent: cuteafd_core::OwnerExtent) -> cuteafd_core::OwnerBytes {
    let at_4096 = spark_slot_bytes(family, 4096);
    cuteafd_core::OwnerBytes { scratch: at_4096 * u64::from(extent.compiled.max(80)) / 4096, io: 0,
        pinned_staging: u64::from(extent.staging_rows) * u64::from(geometry.topk) * 8 }
}

/// One owner's bytes on this rank's installed backend.
pub fn owner_bytes<'a>(input: &'a super::super::PlanInput, working: &'a SparkWorkingSet, family: &str, rank: usize)
    -> anyhow::Result<impl Fn(cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes> + use<'a>> {
    owner_bytes_beside(input, working, family, rank, Default::default(), None)
}

/// [`owner_bytes`] under a launch's `EXL3_PREFILL`, with the packages installed beside the program manifest
/// `manifest`.
fn owner_bytes_beside<'a>(input: &'a super::super::PlanInput, working: &'a SparkWorkingSet, family: &str, rank: usize,
    prefill: cuteafd_loader_placement::plan::fitq_prefill::Request, manifest: Option<&'a std::path::Path>)
    -> anyhow::Result<impl Fn(cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes> + use<'a>> {
    use crate::plan::spark_executions::SparkBackend;
    let catalog = input.expert_catalog()?;
    let geometry = catalog.routed_experts().geometry()?;
    let backend = SparkBackend::for_catalog(catalog)?;
    let groups = native_groups(input, family, working, rank)?;
    let world = working.spark_ranks;
    let artifacts = if backend.is_native_census() && catalog.nvfp4().is_none() {
        Some(mxfp4_rank_artifacts(catalog, working, rank)?)
    } else { None };
    let coded = catalog.mxfp4_scale_codes();
    let segment_width = match backend {
        SparkBackend::Exl3(_) if working.selected_ranks().contains(&rank) =>
            exl3_catalog_segment_width(catalog, geometry, world),
        _ => None,
    };
    let family = family.to_owned();
    let slots = catalog.exl3().is_some_and(|m| !m.fitq2_abi.is_paired() || m.codebook().is_fitq());
    Ok(move |extent| {
        if let Some(artifacts) = &artifacts {
            return mxfp4_owner_bytes(geometry, artifacts, coded, extent);
        }
        match (&groups, backend) {
            (Some((geometry, formats)), SparkBackend::Fp8) => fp8_owner_bytes(&family, *geometry, formats, extent),
            (_, SparkBackend::Exl3(_)) if family == "muse_spark" && !slots => muse_owner_bytes(world, extent),
            (_, SparkBackend::Exl3(_)) if family == "mistral_large4" && !slots => ml4_owner_bytes(world, extent),
            _ if sized_from_package(&family, backend) || slots =>
                catalog_owner_bytes_with(catalog, &family, working, rank, extent,
                    prefill, manifest).map(|(bytes, _)| bytes),
            (_, SparkBackend::Exl3(_)) => exl3_owner_bytes(&family, geometry, extent, segment_width),
            (_, SparkBackend::Native | SparkBackend::V41 | SparkBackend::Fp8) =>
                Ok(legacy_owner_bytes(&family, geometry, extent)),
        }
    })
}

fn verified_exl3_shape(family: &str) -> Option<cuteafd_core::ExpertGeometry> {
    match family {
        "deepseek_v4" => Some(cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO),
        "mistral_large4" => Some(cuteafd_core::ExpertGeometry::MISTRAL_LARGE4),
        _ => None,
    }
}

// The worker packs one page-rounded region per routed layer into one
// weight arena. Reprice the selected suffix even when no layer was moved
// to RTX. Preliminary GLM-family solves may still include a dense prefix.
fn charge_exl3_arena(device: &mut DeviceLayout, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    working: &SparkWorkingSet) -> anyhow::Result<()> {
    let rank = device.index as usize;
    anyhow::ensure!(working.selected_ranks().contains(&rank), "inactive EXL3 Spark rank");
    anyhow::ensure!(working.spark_layers.windows(2).all(|pair| pair[0] < pair[1]),
        "Spark layers must be sorted and unique");
    let shape = catalog.routed_experts();
    let mut resident = 0u64;
    for &layer in &working.spark_layers {
        if layer < shape.first_layer { continue; }
        anyhow::ensure!(layer < shape.layers, "EXL3 Spark layer outside backbone");
        let arenas = catalog.exl3_spark_arena_bytes(layer, working.spark_ranks)?;
        resident = resident.checked_add(*arenas.get(rank).context("Spark arena rank")?)
            .context("Spark EXL3 arena overflow")?;
    }
    anyhow::ensure!(resident > 0, "Spark rank has no selected EXL3 layers");
    let mut weights = device.items.iter_mut().filter(|item| item.group == "routed_expert");
    let owner = weights.next().context("missing Spark expert arena owner")?;
    anyhow::ensure!(weights.next().is_none(), "duplicate Spark expert arena owner");
    owner.bytes = resident;
    owner.basis = Basis::Exact;
    Ok(())
}

fn charge_exl3_mount(device: &mut DeviceLayout, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    working: &SparkWorkingSet, group: &'static str) -> anyhow::Result<()> {
    let rank = device.index as usize;
    let mut mount = [0u64; 3];
    for &layer in &working.spark_layers {
        if layer < catalog.routed_experts().first_layer { continue; }
        for (peak, bytes) in mount.iter_mut().zip(catalog.exl3_spark_mount_bytes(layer, working.spark_ranks, rank)?) {
            *peak = (*peak).max(bytes);
        }
    }
    // load_exl3 checks the mount fallback even for push. The arena and
    // runtime are common to both phases, so compare only disjoint owners.
    let load = mount.into_iter().try_fold(0u64, u64::checked_add).context("EXL3 mount staging overflow")?;
    let serve = device.items.iter().filter(|i| matches!(i.group.as_str(),
        "expert waves" | "expert intake" | "execution owners" | "execution staging" | "host expert exchange" | "expert row indices"
        | "endpoint response prefixes" | "rdma rings"))
        .try_fold(0u64, |n, i| n.checked_add(i.bytes)).context("EXL3 serve owners overflow")?;
    if load > serve {
        let [packing, pinned, read] = mount;
        device.items.push(Item::new(Category::Reserved, group,
            format!("load only: {packing} packing + {pinned} pinned + {read} read scratch; {serve} reused at serve"),
            load - serve, Basis::Formula).with_lifetime(cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve));
    }
    Ok(())
}

/// Charge one selected Spark rank's typed execution owners: one prefill
/// scratch, every decode owner's scratch, and per-unit pinned staging times
/// the buffered units, through the same owner sum the worker uses.
pub fn charge_executions(device: &mut DeviceLayout, input: &super::super::PlanInput,
    working: &SparkWorkingSet, family: &str, executions: &cuteafd_core::SparkExecutions) -> anyhow::Result<()> {
    charge_executions_beside(device, input, working, family, executions, Default::default(), None)
}

fn charge_executions_beside(device: &mut DeviceLayout, input: &super::super::PlanInput, working: &SparkWorkingSet,
    family: &str, executions: &cuteafd_core::SparkExecutions,
    prefill: cuteafd_loader_placement::plan::fitq_prefill::Request, manifest: Option<&std::path::Path>) -> anyhow::Result<()> {
    device.items.retain(|item| !matches!(item.group.as_str(), "execution owners" | "execution staging"
        | "GLM mount staging above serve" | "EXL3 mount staging above serve"));
    if !working.selected_ranks().contains(&(device.index as usize)) { return Ok(()); }
    if family == "kimi_k3" {
        return kimi_charge(device, working.spark_ranks, executions);
    }
    let rank = device.index as usize;
    if matches!(family, "glm5" | "glm5_flash") && input.expert_catalog()?.exl3().is_some() {
        let catalog = input.expert_catalog()?;
        charge_exl3_arena(device, catalog, working)?;
        // The EXL3 execution plan already retains wire, route and output
        // planes. Only the independent exchange and endpoint owners remain.
        remove_covered_io(device, ExecutionCoverage::Package);
        charge_owners(device, executions, owner_bytes_beside(input, working, family, rank, prefill, manifest)?)?;
        return charge_exl3_mount(device, catalog, working, "GLM mount staging above serve");
    }
    // Only width-keyed package censuses verified against the worker's
    // allocations qualify. Legacy backends can report scratch with no I/O.
    let verified = match family {
        "glm5" => Some((cuteafd_core::ExpertGeometry::GLM5, ExpertFormat::Fp8Block128)),
        "glm5_flash" => Some((cuteafd_core::ExpertGeometry::GLM5_FLASH, ExpertFormat::Fp8Block128)),
        "qwen4" => Some((cuteafd_core::ExpertGeometry::QWEN4, ExpertFormat::Nvfp4)),
        _ => None,
    };
    if let Some((shape, format)) = verified {
        use crate::plan::spark_executions::SparkBackend;
        if SparkBackend::for_catalog(input.expert_catalog()?)? == SparkBackend::Fp8 {
            let (geometry, groups) = native_groups(input, family, working, rank)?
                .context("selected native Spark rank has no expert groups")?;
            charge_owners(device, executions, |extent| fp8_owner_bytes(family, geometry, &groups, extent))?;
            // One group on the widest execution must cover the whole link,
            // even if decode is wider than prefill. Preserve larger ingress
            // and the independent legacy wave residual.
            if geometry.same_shape(&shape) && groups.iter().all(|&(kind, _)| kind == format) {
                let covered = group_io_bytes(family, format, geometry, executions.capacity());
                remove_covered_io(device, ExecutionCoverage::Intake(covered));
            }
            return Ok(());
        }
    }
    let catalog = input.expert_catalog()?;
    let backend = crate::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
    let bytes = owner_bytes_beside(input, working, family, rank, prefill, manifest)?;
    if owners_hold_intake(family, backend) {
        return charge_package_owners(device, executions, bytes);
    }
    charge_owners(device, executions, bytes)?;
    if catalog.nvfp4().is_none() {
        credit_v41_intake(device, executions, family, backend);
    }
    // V4 Pro and Mistral Large 4 EXL3 workers allocate wire input, route and
    // Sum-epilogue BF16 output planes inside their execution owners. Preserve
    // larger ingress and the independent legacy wave residual (#897).
    if let Some(shape) = verified_exl3_shape(family) {
        if matches!(backend, crate::plan::spark_executions::SparkBackend::Exl3(_))
            && !input.checkpoint().spark_input_is_bf16()
            && Exl3Epilogue::for_catalog(catalog) == Exl3Epilogue::Sum
        {
            let geometry = catalog.routed_experts().geometry()?;
            if geometry.same_shape(&shape) {
                let input_row = u64::from(geometry.hidden) + u64::from(geometry.hidden) / 32;
                let covered = u64::from(executions.capacity())
                    .checked_mul(cuteafd_core::spark_worker_intake_row_bytes(geometry, input_row, false))
                    .context("EXL3 intake coverage overflow")?;
                remove_covered_io(device, ExecutionCoverage::Intake(covered));
            }
        }
    }
    Ok(())
}

/// Installed wave programs are part of the same owner, not an extra arena charge.
pub fn charge_installed_executions(device: &mut DeviceLayout, input: &super::super::PlanInput,
    working: &SparkWorkingSet, family: &str, executions: &cuteafd_core::SparkExecutions,
    options: &LayoutOptions) -> anyhow::Result<()> {
    // Kimi placement validates both role manifests once before solving the layout.
    let catalog = input.expert_catalog()?;
    if family == "kimi_k3" && catalog.exl3().is_none_or(|m| m.fitq2_abi.is_paired()) {
        return charge_executions(device, input, working, family, executions);
    }
    let backend = crate::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
    let geometry = catalog.routed_experts().geometry()?;
    let installed_exl3 = catalog.exl3().is_some() && matches!(backend, crate::plan::spark_executions::SparkBackend::Exl3(_))
        && verified_exl3_shape(family).is_some_and(|shape| geometry.same_shape(&shape))
        && working.selected_ranks().contains(&(device.index as usize));
    if installed_exl3 {
        charge_exl3_arena(device, catalog, working)?;
    }
    let native = backend.is_native_census() && catalog.nvfp4().is_none();
    if family == "deepseek_v41" && catalog.fitq2().is_some() {
        device.items.retain(|item| !matches!(item.group.as_str(), "execution owners" | "execution staging"));
        let programs = cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
            prefill: options.fitq_prefill.v41_fitq2_routed(), decode: options.fitq_decode.v41_fitq2().routed, c6_decode: false,
        };
        programs.check_spark_executions(executions)?;
        let rank = device.index as usize;
        return charge_package_owners(device, executions, |extent|
            v41_slot_owner(catalog, working, rank, extent, programs, options.workspace_manifest.as_deref()));
    }
    if !native {
        let prefill = options.fitq_prefill.for_decode_rows(options.decode_rows)?;
        let manifest = options.workspace_manifest.as_deref();
        let decode = options.fitq_decode.opt_in().routed;
        if family == "deepseek_v41" && decode == Policy::Int8 {
            let rank = device.index as usize;
            if !working.selected_ranks().contains(&rank) { return Ok(()); }
            charge_package_owners(device, executions, |extent| {
                catalog_owner_bytes_for_decode(catalog, family, working, rank, extent, prefill, manifest, decode)
                    .map(|(bytes, _)| bytes)
            })?;
        } else {
            charge_executions_beside(device, input, working, family, executions, prefill, manifest)?;
        }
        if installed_exl3 {
            charge_exl3_mount(device, catalog, working, "EXL3 mount staging above serve")?;
        }
        return Ok(());
    }
    let path = options.workspace_manifest.as_deref().unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let programs = input.manifest(path)?;
    let rank = device.index as usize;
    let widths = if native { mxfp4_rank_artifacts(catalog, working, rank)?.into_iter().map(|a| a.logical).collect::<Vec<_>>() }
        else { Vec::new() };
    let bytes = owner_bytes(input, working, family, rank)?;
    charge_owners(device, executions, |extent| {
        let mut owner = bytes(extent)?;
        let scratch = cuteafd_loader_placement::serving_capacity::spark_waves::native_scratch(&programs, extent, geometry, widths.iter().copied())?;
        owner.scratch = owner.scratch.checked_add(scratch).context("installed wave scratch overflow")?;
        Ok(owner)
    })?;
    credit_v41_intake(device, executions, family, backend);
    Ok(())
}

/// Recorded Kimi TP6 Spark owner bytes (`m1..m1024`, sized through the exact
/// manifest packer [`exl3_manifest_owner_bytes`] in byte lockstep with
/// `Exl3Worker::plan_for_extent`); other worlds and wider exports retain the
/// conservative calibrated package bound.
pub fn kimi_owner_bytes(world: usize, extent: cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes> {
    let geometry = cuteafd_core::ExpertGeometry::KIMI_K3;
    if world != 6 || extent.compiled > 1024 {
        let segment_width = exl3_segment_width(geometry, world);
        return exl3_owner_bytes("kimi_k3", geometry, extent, segment_width);
    }
    let row = exl3_census().iter().find(|row| row["family"] == "kimi_k3" && row["format"] == "exl3"
        && row["world"].as_u64() == Some(6))
        .context("no Kimi K3 TP6 EXL3 allocation census")?;
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(extent.capacity as usize)?;
    anyhow::ensure!(capacities.last() == Some(&extent.compiled), "Kimi TP6 owner export and retained capacities disagree");
    let installed = row["manifests"].as_array().context("Kimi TP6 census has no capacity witnesses")?;
    let manifests = capacities.into_iter().map(|capacity| installed.iter()
        .find(|manifest| manifest["capacity"].as_u64() == Some(u64::from(capacity)))
        .cloned().with_context(|| format!("Kimi TP6 census has no m{capacity}")))
        .collect::<anyhow::Result<Vec<_>>>()?;
    exl3_manifest_owner_bytes(
        &manifests, geometry, Exl3Epilogue::Sum, exl3_segment_width(geometry, world), extent)
}

pub fn kimi_charge(device: &mut DeviceLayout, world: usize, executions: &cuteafd_core::SparkExecutions) -> anyhow::Result<()> {
    let calibrated = cuteafd_core::memory_layout::calibrated_kimi_spark(Some((
        cuteafd_core::ExpertGeometry::KIMI_K3, world, executions.compiled_capacity(),
    )));
    device.items.retain(|item| item.group != "Kimi synchronous upload staging");
    cuteafd_core::memory_layout::charge_spark_runtime(device).context("Spark arena charge overflow")?;
    if calibrated {
        device.items.push(Item::new(Category::Staging, "Kimi synchronous upload staging", "pinned",
            4096, Basis::Calibrated));
    }
    let geometry = cuteafd_core::ExpertGeometry::KIMI_K3;
    charge_owners(device, executions, |extent| {
        if calibrated {
            kimi_owner_bytes(world, extent)
        } else {
            let segment_width = exl3_segment_width(geometry, world);
            exl3_owner_bytes("kimi_k3", geometry, extent, segment_width)
        }
    })
}

/// Record the owner sum, crediting only bytes the legacy first-slot residual
/// already reserves on this device (at most the one prefill owner it modelled).
pub fn charge_owners(device: &mut DeviceLayout, executions: &cuteafd_core::SparkExecutions,
    bytes: impl Fn(cuteafd_core::OwnerExtent) -> anyhow::Result<cuteafd_core::OwnerBytes>) -> anyhow::Result<()> {
    device.items.retain(|item| item.group != "execution owners" && item.group != "execution staging");
    let total = executions.workspace_bytes(&bytes)?
        .ok_or_else(|| anyhow::anyhow!("Spark execution owner workspace overflow"))?;
    let prefill = executions.owners().last().map(&bytes).transpose()?.unwrap_or_default();
    let residual = device.items.iter().filter(|item| item.group == "expert waves")
        .map(|item| item.bytes).sum::<u64>();
    let credit = residual.min(prefill.scratch + prefill.io);
    let shape = executions.prefill;
    device.items.push(Item::new(Category::Workspace, "execution owners",
        format!("{} decode + 1 prefill (m{} scratch once; {} x {}-row units); {credit} bytes already reserved",
            executions.decode.len(), shape.compiled_capacity, shape.buffered_units, shape.unit_rows),
        total.device_bytes - credit, Basis::Calibrated));
    if total.pinned_bytes > 0 {
        device.items.push(Item::new(Category::Workspace, "execution staging",
            format!("pinned route staging, {} units", shape.buffered_units), total.pinned_bytes, Basis::Formula));
    }
    Ok(())
}

#[test]
fn fitq_slots_use_singleton_scratch_even_with_buffered_units() -> anyhow::Result<()> {
    use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
    use crate::plan::fitq_bank::offline_capacity_manifest;
    let geometry = ExpertGeometry::GLM5_FLASH;
    let waves = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: 1024, compiled: 1024,
        staging_rows: 1024, buffered_units: 3 };
    let single = OwnerExtent { buffered_units: 1, ..waves };
    let mut manifests = [1, 16, 80, 128, 256, 1024].map(|capacity|
        offline_capacity_manifest(geometry, true, 1024, geometry.experts as usize, capacity, false));
    assert_eq!(exl3_segment_width(geometry, 2), Some(1024));
    let price = |rows: &[serde_json::Value], extent|
        exl3_package_owner_bytes_from_manifests(rows, geometry, 1024, 2, false, extent);
    let expected = price(&manifests, single)?;
    assert_eq!(price(&manifests, waves)?, expected);
    // A nonempty fq4/fq6 menu passes the ordinary EXL3 tier check too.
    assert!(exl3_tiers_have_segments(&[4, 6]));
    for manifest in &mut manifests {
        manifest.as_object_mut().unwrap().remove("fitq2_slots");
        manifest["bits"] = serde_json::json!([4, 6]);
        manifest["codebook"] = "fitq".into();
    }
    assert_eq!(price(&manifests, waves)?, price(&manifests, single)?);
    for manifest in &mut manifests {
        manifest["codebook"] = "mul1".into();
    }
    let merged = price(&manifests, waves)?;
    let singleton = price(&manifests, single)?;
    assert!(merged.scratch + merged.io > singleton.scratch + singleton.io);
    // Older non-FITQ census rows omit bits but retain segment kernels.
    for manifest in &mut manifests {
        manifest.as_object_mut().unwrap().remove("bits");
    }
    assert_eq!(price(&manifests, waves)?, merged);
    Ok(())
}
