//! Ergo facts, transport endpoints, workspace sizing, and cost tables for the
//! shared contract planner.
//!
//! Both offline `cuteafd plan --layout` and live startup submit the same facts
//! into `solve.rs`, covering native packed MXFP4 (`Amazon-FMR/Ergo`) and
//! EXL3-K4-MC (`original`, `k8-compact`, `k6-compact`, `fp8-compact`).
use crate::families::ergo::ErgoConfig;
use crate::placement::*;
use crate::serving_capacity::{prefill_waves::PrefillPlan, Exl3Epilogue};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category};

pub mod admission;
pub use admission::*;

pub const PAGE_ROWS: u64 = 64;
/// Prefill transport endpoints: one persistent shared link.
pub const LANES: u64 = 1;
pub const MAX_COMBINE_RANKS: usize = 8;
/// Largest RC RDMA message size on the NIC (1 GiB).
pub const NIC_MAX_MESSAGE_BYTES: usize = 1 << 30;

const HEAD_SPLIT: &[LayerMode] = &[LayerMode::HeadSplit];
const WHOLE: &[LayerMode] = &[LayerMode::Whole {
    gpu: 0,
    ffn: FfnMode::Owner,
}];

/// Every layer head-split on an RTX pair (`32Q/4KV`), or whole on one RTX (`64Q/8KV`).
pub const ERGO: ExecutorModes = ExecutorModes {
    family: "ergo",
    modes: &[
        LayerMode::HeadSplit,
        LayerMode::Whole {
            gpu: 0,
            ffn: FfnMode::Owner,
        },
    ],
    hops: false,
    attention: AttentionPlacement::Heads,
};

pub fn program_families() -> &'static [&'static str] {
    &["ergo"]
}

/// Retain only the selected immutable KV format programs and matching head count.
pub fn program_set(
    manifest: &serde_json::Value,
    gpus: usize,
    format: cuteafd_core::GqaRowKvLayout,
) -> ProgramSet {
    program_set_with_formats(manifest, gpus, format.into(), format.into())
}

pub fn program_set_with_formats(
    manifest: &serde_json::Value,
    gpus: usize,
    full: cuteafd_core::GqaRowServingLayout,
    sliding: cuteafd_core::GqaRowServingLayout,
) -> ProgramSet {
    let mut set = ProgramSet::from_manifest(manifest, program_families());
    let keep = |name: &str| ergo_program_matches(name, gpus, full, sliding);
    set.names.retain(|name| keep(name));
    set.scratch.retain(|(name, _)| keep(name));
    set
}

fn kv_layout_label(layout: cuteafd_core::GqaRowServingLayout) -> Option<&'static str> {
    match layout {
        cuteafd_core::GqaRowServingLayout::Bf16 => Some("bf16"),
        cuteafd_core::GqaRowServingLayout::Fp8 => Some("fp8"),
        cuteafd_core::GqaRowServingLayout::I8 => Some("i8"),
        cuteafd_core::GqaRowServingLayout::I4 | cuteafd_core::GqaRowServingLayout::I8I4 => None,
    }
}

fn ergo_program_matches(
    name: &str,
    gpus: usize,
    full: cuteafd_core::GqaRowServingLayout,
    sliding: cuteafd_core::GqaRowServingLayout,
) -> bool {
    let Some(rest) = name.strip_prefix("ergo_attention_") else {
        return true;
    };
    let head_tag = if gpus == 2 { "h32_" } else { "h64_" };
    if matches!(rest, "norm_pre" | "norm_post" | "residual_gate") {
        return true;
    }
    let Some(kv_full) = kv_layout_label(full) else {
        return false;
    };
    let Some(kv_swa) = kv_layout_label(sliding) else {
        return false;
    };
    if let Some(tail) = rest
        .strip_prefix("qkv_post_")
        .or_else(|| rest.strip_prefix("gqa_"))
    {
        return tail == format!("{head_tag}full_{kv_full}")
            || tail == format!("{head_tag}swa_{kv_swa}");
    }
    if let Some(tail) = rest.strip_prefix("swa_commit_") {
        return tail == format!("{head_tag}{kv_swa}");
    }
    true
}

pub fn code_demand(rank: usize, pending: u64) -> Result<Demand> {
    Ok(Demand::new(
        u8::try_from(rank)?,
        Category::Workspace,
        "Ergo future loaded code",
        pending,
        Basis::Formula,
    ))
}

pub fn executor(gpus: usize) -> Result<(ExecutorModes, &'static [LayerMode])> {
    match gpus {
        1 => Ok((ERGO, WHOLE)),
        2 => Ok((ERGO, HEAD_SPLIT)),
        other => anyhow::bail!("Ergo runs on one RTX or a head-split RTX pair, not {other}"),
    }
}

pub fn ring_rows(cfg: &ErgoConfig) -> Result<u64> {
    Ok(crate::families::ergo::cache::swa_ring(cfg)
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .rows)
}

pub fn mark_bytes(cfg: &ErgoConfig, ranks: usize) -> u64 {
    mark_bytes_with_sliding(cfg, ranks, crate::families::ergo::cache::DEFAULT_KV)
}

pub fn mark_bytes_with_format(
    cfg: &ErgoConfig,
    ranks: usize,
    format: cuteafd_core::GqaRowKvLayout,
) -> u64 {
    mark_bytes_with_sliding(cfg, ranks, format.into())
}

pub fn mark_bytes_with_sliding(
    cfg: &ErgoConfig,
    ranks: usize,
    format: cuteafd_core::GqaRowServingLayout,
) -> u64 {
    (cfg.sliding_layers() * cfg.window * format.record_bytes(cfg.kv_heads / ranks, cfg.head_dim))
        as u64
}

pub fn total_mark_bytes(
    cfg: &ErgoConfig,
    ranks: usize,
    format: cuteafd_core::GqaRowServingLayout,
) -> u64 {
    mark_bytes_with_sliding(cfg, ranks, format) * ranks as u64
}

pub fn step_tables(
    unit_rows: usize,
    slots: usize,
    context: u64,
    waves: usize,
) -> Result<crate::families::ergo::lane::StepTables> {
    let decode = (slots * crate::families::ergo::cache::SWA_RING_STEP as usize).min(unit_rows);
    crate::families::ergo::lane::StepTables::new(unit_rows, decode, context, waves)
}

pub fn rope_tables(cfg: &ErgoConfig, context: u64) -> Result<crate::plan::rope::Tables> {
    crate::plan::rope::Tables::new(
        usize::try_from(context)?,
        [crate::plan::rope::Recipe::new(
            cfg.head_dim,
            cfg.rope_theta,
            None,
        )?],
    )
}

pub fn tp2_exchange_bytes(cfg: &ErgoConfig, unit_rows: usize) -> Result<usize> {
    use crate::families::ergo::tp2::{receive_slots, slot_bytes, Channel};
    Channel::ALL
        .iter()
        .filter(|&&c| c != Channel::Partials)
        .try_fold(0usize, |sum, &channel| {
            let bytes = slot_bytes(channel, cfg.hidden, cfg.topk, unit_rows)?
                * receive_slots(channel);
            sum.checked_add(bytes).context("Ergo TP2 exchange overflow")
        })
}

pub fn tp2_partial_bytes(cfg: &ErgoConfig, unit_rows: usize) -> usize {
    2 * unit_rows
        * cfg.topk
        * crate::families::ergo::replies::PartialFormat::Bf16.row_bytes(cfg.hidden)
}

pub fn combine_tables_bytes(capacity: usize) -> usize {
    3 * MAX_COMBINE_RANKS * 8 + 3 * capacity * 4
}

/// Coordinator local expert execution package status (EXL3 or MXFP4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalPackage {
    Installed(u64),
    Missing(String),
    Invalid(String),
    /// Offline planning without `PROGRAMS.json`: carries a conservative
    /// workspace upper bound so onboarded layers never charge zero workspace.
    Unknown(u64),
}

impl LocalPackage {
    pub fn workspace(&self) -> u64 {
        match self {
            Self::Installed(bytes) | Self::Unknown(bytes) => *bytes,
            Self::Missing(_) | Self::Invalid(_) => 0,
        }
    }

    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown(_))
    }

    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::Missing(_) | Self::Invalid(_))
    }

    fn refusal(package: &str) -> String {
        format!("image lacks {package}; rebuild with the Ergo coordinator scope")
    }

    pub fn refusal_message(&self) -> Option<String> {
        match self {
            Self::Missing(package) => Some(Self::refusal(package)),
            Self::Invalid(reason) => Some(format!(
                "installed coordinator expert package invalid: {reason}"
            )),
            Self::Installed(_) | Self::Unknown(_) => None,
        }
    }

    pub fn check(&self, placed: &Placement) -> Result<()> {
        if let Some(reason) = self.refusal_message() {
            ensure!(
                placed.onboard_layers == 0,
                "{reason} (the placement onboards {} RTX expert layers)",
                placed.onboard_layers
            );
        }
        Ok(())
    }
}

/// Conservative upper-bound workspace estimate for offline planning when
/// `PROGRAMS.json` is absent. Keeps onboarded RTX placements sound until
/// installed package manifests measure exact allocations.
pub fn conservative_local_workspace(
    catalog: &crate::OfficialV41Catalog,
    gpus: usize,
    rows: u64,
) -> Result<u64> {
    ensure!(
        [1, 2].contains(&gpus) && (1..=4096).contains(&rows),
        "invalid Ergo local package geometry"
    );
    let shape = catalog.routed_experts();
    let hidden = u64::try_from(shape.hidden)?;
    let width = u64::try_from(shape.intermediate / gpus)?;
    let topk = u64::try_from(shape.topk)?;
    let compiled = cuteafd_core::EXL3_CAPACITIES
        .into_iter()
        .map(u64::from)
        .find(|&c| c >= rows)
        .context("Ergo onboarded rows beyond EXL3 capacities")?;
    let common_tables = 3 * rows * 4 + combine_tables_bytes(usize::try_from(rows)?) as u64;
    if catalog.exl3().is_some() {
        let rotation = compiled * topk * hidden * 2;
        let fc1_act = compiled * topk * width * 4;
        let wire_and_scratch = compiled * (hidden * 2 + 16384);
        let partial_output = compiled * hidden * 4;
        Ok(rotation + fc1_act + wire_and_scratch + partial_output + common_tables)
    } else {
        let mxfp4_scratch = compiled * topk * (hidden * 2 + width * 2) + 32 * 1024 * 1024;
        Ok(mxfp4_scratch + common_tables)
    }
}

#[derive(Debug, thiserror::Error)]
#[error("coordinator expert package {0} is not installed beside the program manifest")]
pub struct MissingLocalPackage(pub String);

pub fn local_package(
    catalog: &crate::OfficialV41Catalog,
    manifest: &std::path::Path,
    gpus: usize,
    rows: u64,
) -> Result<(std::path::PathBuf, u64)> {
    ensure!([1, 2].contains(&gpus) && (1..=4096).contains(&rows), "invalid Ergo local package geometry");
    let parent = manifest
        .parent()
        .context("Ergo program manifest parent")?;
    let lib_dir = inventory::image_lib(Some(manifest));
    let shape = catalog.routed_experts();

    if let Some(fp8) = catalog.fp8() {
        ensure!(
            shape.intermediate % gpus == 0,
            "Ergo intermediate {} does not divide across {gpus} coordinator GPUs",
            shape.intermediate
        );
        let name = fp8.format().package_name("ergo");
        let layout = format!("tp{gpus}");
        let root = [parent.join("fp8"), lib_dir.join("fp8")]
            .into_iter()
            .map(|r| r.join(&name))
            .find(|p| {
                p.join("manifest.json").is_file()
                    && p.join(&layout)
                        .join(cuteafd_ffi::fp8_moe::FP8_MOE_LIBRARY)
                        .is_file()
            })
            .ok_or_else(|| anyhow::Error::new(MissingLocalPackage(format!("{name}/{layout}"))))?;
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let expected_weights = match fp8.format() {
            crate::formats::fp8_experts::ExpertFormat::Mxfp4 => "mxfp4",
            crate::formats::fp8_experts::ExpertFormat::Fp8Block128 => "fp8",
            crate::formats::fp8_experts::ExpertFormat::Mxfp8 => "mxfp8",
            crate::formats::fp8_experts::ExpertFormat::Nvfp4 => "nvfp4",
            crate::formats::fp8_experts::ExpertFormat::Bf16 => "bf16",
        };
        let scratch = inventory::fp8moe_scratch_bytes(&value, &layout, rows)?
            .with_context(|| format!("missing {name} {layout} scratch for {rows} rows"))?;
        let info = &value["layouts"][&layout];
        let expected_slice = shape.intermediate / gpus;
        ensure!(
            info["tp"].as_u64() == Some(gpus as u64)
                && info["hidden"].as_u64() == Some(shape.hidden as u64)
                && info["intermediate"].as_u64() == Some(shape.intermediate as u64)
                && info["slice"].as_u64() == Some(expected_slice as u64)
                && info["experts"].as_u64() == Some(shape.experts as u64)
                && info["top_k"].as_u64() == Some(shape.topk as u64),
            "{name} {layout}: geometry mismatch (expected tp={gpus}, hidden={}, intermediate={}, slice={expected_slice}, experts={}, top_k={}, found tp={:?}, hidden={:?}, intermediate={:?}, slice={:?}, experts={:?}, top_k={:?})",
            shape.hidden,
            shape.intermediate,
            shape.experts,
            shape.topk,
            info["tp"].as_u64(),
            info["hidden"].as_u64(),
            info["intermediate"].as_u64(),
            info["slice"].as_u64(),
            info["experts"].as_u64(),
            info["top_k"].as_u64(),
        );
        ensure!(
            shape.activation == cuteafd_core::ExpertActivation::Relu2
                && info["activation"].as_str() == Some("relu2"),
            "{name} {layout}: expected ReLU^2 activation for Ergo, found {:?}",
            info["activation"].as_str()
        );
        ensure!(
            info["weights"].as_str() == Some(expected_weights),
            "{name} {layout}: checkpoint uses {expected_weights} weights, manifest declares {:?}",
            info["weights"].as_str()
        );
        let workspace = scratch
            + 3 * rows * 4
            + combine_tables_bytes(usize::try_from(rows)?) as u64;
        return Ok((root, workspace));
    }

    let exl3 = catalog
        .exl3()
        .context("Ergo onboarding needs EXL3 or MXFP4 expert headers")?;
    let stem = exl3.package_name("ergo");
    let layout = if gpus == 2 { "rtx-tp2" } else { "rtx-tp1" };
    let exl3_roots = [parent.join("exl3"), lib_dir.join("exl3")];
    let package = exl3_roots
        .iter()
        .map(|r| r.join(&stem).join(layout))
        .find(|p| p.is_dir())
        .ok_or_else(|| {
            anyhow::Error::new(MissingLocalPackage(
                exl3.codebook().missing_package_detail(
                    "ergo",
                    exl3.decoder_tiers(),
                    layout,
                    &exl3_roots,
                ),
            ))
        })?;
    let capacities = cuteafd_core::EXL3_CAPACITIES.map(u64::from);
    let compiled = capacities
        .into_iter()
        .find(|&c| c >= rows)
        .context("Ergo onboarded rows beyond EXL3 capacities")?;
    let manifests = capacities
        .into_iter()
        .filter(|&c| c <= compiled)
        .map(|capacity| {
            let directory = package.join(format!("m{capacity}"));
            let manifest_file = directory.join("v41_exl3.json");
            let bytes = std::fs::read(&manifest_file)
                .with_context(|| format!("reading {}", manifest_file.display()))?;
            let value: serde_json::Value = serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing {}", manifest_file.display()))?;
            exl3.codebook().check_aot_manifest(&value)?;
            ensure!(
                value["hidden"].as_u64() == Some(shape.hidden as u64)
                    && value["intermediate"].as_u64() == Some(shape.intermediate as u64 / gpus as u64)
                    && value["experts"].as_u64() == Some(shape.experts as u64)
                    && value["top_k"].as_u64() == Some(shape.topk as u64)
                    && value["capacity"].as_u64() == Some(capacity)
                    && value["output_dtype"].as_str() == Some("fp32")
                    && value["bits"] == serde_json::json!(exl3.decoder_tiers()),
                "Ergo {layout} EXL3 capacity/geometry/tiers/output mismatch in {}",
                directory.display()
            );
            ensure!(
                shape.activation == cuteafd_core::ExpertActivation::Relu2
                    && value["activation"].as_str() == Some("relu2"),
                "Ergo {layout} EXL3 package expected ReLU^2 (\"relu2\") activation, found {:?} in {}",
                value["activation"].as_str(),
                directory.display()
            );
            let core_object = directory.join("libcuteafd_exl3.so");
            ensure!(
                core_object.is_file(),
                "Ergo {layout} EXL3 package missing {}",
                core_object.display()
            );
            let lut_file = value["trellis_lut"]["file"]
                .as_str()
                .with_context(|| format!("Ergo {layout} m{capacity} missing trellis LUT file name"))?;
            let lut_path = directory.join(lut_file);
            ensure!(
                lut_path.is_file(),
                "Ergo {layout} EXL3 package missing {}",
                lut_path.display()
            );
            if value["direct"].as_bool() != Some(true) {
                let route_manifest = value["route_preparation"]["manifest"]
                    .as_str()
                    .with_context(|| {
                        format!(
                            "Ergo {layout} EXL3 package missing packed route export manifest in {}",
                            directory.display()
                        )
                    })?;
                let route_manifest_path = directory.join(route_manifest);
                ensure!(
                    route_manifest_path.is_file(),
                    "Ergo {layout} EXL3 package missing {}",
                    route_manifest_path.display()
                );
                let routes_object = route_manifest_path
                    .parent()
                    .unwrap_or(&directory)
                    .join("libv41_exl3_routes.so");
                ensure!(
                    routes_object.is_file(),
                    "Ergo {layout} EXL3 package missing {}",
                    routes_object.display()
                );
            }
            Ok(value)
        })
        .collect::<Result<Vec<_>>>()?;
    let workspace = crate::serving_capacity::exl3_workspace_bytes(
        &manifests,
        true,
        Exl3Epilogue::PartialReplies,
    )
    .map_err(|error| anyhow::anyhow!("{error}"))?
        + compiled * shape.hidden as u64 * 4
        + 3 * rows * 4
        + combine_tables_bytes(usize::try_from(rows)?) as u64;
    Ok((package, workspace))
}

pub fn local_workspace(
    catalog: &crate::OfficialV41Catalog,
    manifest: Option<&std::path::Path>,
    gpus: usize,
    unit_rows: u64,
) -> Result<LocalPackage> {
    let Some(manifest) = manifest else {
        return Ok(LocalPackage::Unknown(conservative_local_workspace(
            catalog, gpus, unit_rows,
        )?));
    };
    match local_package(catalog, manifest, gpus, unit_rows) {
        Ok((_, workspace)) => Ok(LocalPackage::Installed(workspace)),
        Err(error) => match error.downcast::<MissingLocalPackage>() {
            Ok(MissingLocalPackage(package)) => Ok(LocalPackage::Missing(package)),
            Err(error) => Ok(LocalPackage::Invalid(format!("{error:#}"))),
        },
    }
}

pub fn intake(
    cfg: &ErgoConfig,
    prefill: PrefillPlan,
    policy: crate::families::ergo::replies::ErgoPartialPolicy,
    decode_rows: usize,
    spark_ranks: usize,
) -> Result<(usize, u64)> {
    let unit = usize::try_from(prefill.unit_rows)?;
    let row = policy.intake_row_bytes(unit, decode_rows, cfg.topk, cfg.hidden);
    ensure!(row % 2 == 0, "Ergo intake rows are whole BF16 elements");
    Ok((
        row,
        crate::serving_capacity::prefill_return_bytes(
            prefill.waves,
            prefill.unit_rows,
            spark_ranks as u64,
            row as u64 / 2,
        ),
    ))
}

pub fn spark_endpoint(
    cfg: &ErgoConfig,
    prefill: PrefillPlan,
    policy: crate::families::ergo::replies::ErgoPartialPolicy,
    decode_rows: usize,
) -> Result<(cuteafd_core::SparkEndpoint, cuteafd_core::SparkRings)> {
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let unit = usize::try_from(prefill.unit_rows)?;
    let reply = policy.max_rank_bytes(unit, decode_rows, cfg.topk, cfg.hidden);
    let depth = usize::try_from(prefill.waves)?
        .checked_add(1)
        .context("Ergo ring depth")?;
    let base = crate::plan::layout::spark_ring_geometry(LANES as usize);
    let endpoint = cuteafd_core::SparkEndpoint {
        ring_depth: Some(depth),
        capacity: u32::try_from(unit)?,
        ingress: cuteafd_core::SparkIngress::Fp8K32,
        partial_reply_bytes: Some(u64::try_from(reply)?),
    };
    let mut rings = cuteafd_core::SparkRings {
        max_frame_bytes: base.max_frame_bytes,
        depth: base.depth,
        slot_bytes: base.slot_bytes,
        alignment: base.alignment,
    };
    let compact_wire_bound = geometry
        .compact_wire_bytes_for(
            endpoint.capacity,
            endpoint.ingress.request_row_bytes(geometry.hidden as usize),
        )
        .map(|(req, resp)| req.max(resp))
        .context("Ergo Spark compact wire frame")?;
    let required_frame = endpoint
        .frame_bytes(geometry, rings)
        .context("Ergo Spark endpoint frame")?
        .max(compact_wire_bound);
    ensure!(
        required_frame <= NIC_MAX_MESSAGE_BYTES,
        "Ergo Spark partial reply frame of {required_frame} bytes exceeds NIC {NIC_MAX_MESSAGE_BYTES}-byte RC message limit"
    );
    rings.max_frame_bytes = rings.max_frame_bytes.max(required_frame);
    Ok((endpoint, rings))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostTransport {
    pub rings: u64,
    pub egress: u64,
    pub intake: u64,
}

pub fn host_transport(
    cfg: &ErgoConfig,
    prefill: PrefillPlan,
    policy: crate::families::ergo::replies::ErgoPartialPolicy,
    decode_rows: usize,
    spark_ranks: usize,
) -> Result<HostTransport> {
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let (endpoint, rings) = spark_endpoint(cfg, prefill, policy, decode_rows)?;
    let per_rank = endpoint
        .ring_bytes(geometry, rings)
        .context("Ergo host ring geometry")?;
    let unit = u32::try_from(prefill.unit_rows)?;
    let egress = geometry
        .compact_wire_bytes(unit, false)
        .context("Ergo egress geometry")?
        .0 as u64;
    let (_, intake) = intake(cfg, prefill, policy, decode_rows, spark_ranks)?;
    Ok(HostTransport {
        rings: (per_rank as u64)
            .checked_mul(spark_ranks as u64)
            .context("Ergo host rings overflow")?,
        egress: egress
            .checked_mul(prefill.waves)
            .context("Ergo host egress overflow")?,
        intake,
    })
}

pub fn spark_executions_for_rows(
    exl3: bool,
    waves: u64,
    unit_rows: u64,
    decode_rows: u32,
) -> Result<cuteafd_core::SparkExecutions> {
    let exports = if exl3 {
        crate::plan::spark_executions::SparkBackend::Exl3(
            cuteafd_core::Exl3RowPolicy::Nearest,
        )
        .exports()
    } else {
        crate::plan::spark_executions::SparkBackend::Fp8.exports()
    };
    crate::plan::spark_executions::admit_family(
        "ergo",
        &exports,
        Some(decode_rows),
        unit_rows,
        waves,
    )
}

pub fn spark_reserve_bytes_for_rows(
    exl3: bool,
    world: usize,
    waves: u64,
    unit_rows: u64,
    decode_rows: u32,
) -> Result<u64> {
    let owners = spark_executions_for_rows(exl3, waves, unit_rows, decode_rows)?
        .workspace_bytes(|extent| owner_bytes(exl3, world, extent))?
        .and_then(|bytes| bytes.total())
        .context("Ergo Spark owner reserve overflow")?;
    cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
        .and_then(|bytes| bytes.checked_add(owners))
        .context("Ergo Spark reserve overflow")
}

pub fn owner_bytes(
    exl3: bool,
    world: usize,
    extent: cuteafd_core::OwnerExtent,
) -> Result<cuteafd_core::OwnerBytes> {
    ensure!((1..=8).contains(&world), "Ergo Spark world {world} outside 1..=8");
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let hidden = u64::from(geometry.hidden);
    let topk = u64::from(geometry.topk);
    let compiled = usize::try_from(extent.compiled)?;
    let capacity = u64::from(extent.capacity);

    let (scratch, extra_io) = if exl3 {
        let widest = (geometry.intermediate as usize / 128).div_ceil(world) * 128;
        let rank_scratch =
            cuteafd_ffi::ergo::exl3_rank_scratch_extents_for_width(widest, compiled)?
                .into_iter()
                .try_fold(0usize, usize::checked_add)
                .context("Ergo EXL3 rank scratch sum overflow")? as u64;
        // Gather BF16 [capacity, H], F32 rank output [capacity, H], plus route maps.
        let io_planes = capacity * (hidden * 2 + hidden * 4 + 24);
        (rank_scratch, io_planes)
    } else {
        let widest = (geometry.intermediate as usize / 32).div_ceil(world) * 32;
        let scratch = cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(widest, compiled)? as u64;
        // Per-rank region row map.
        (scratch, capacity * 4)
    };
    let wire_routes = hidden * 33 / 32 + topk * 8;
    Ok(cuteafd_core::OwnerBytes {
        scratch,
        io: capacity * wire_routes + extra_io,
        pinned_staging: u64::from(extent.staging_rows) * topk * 8,
    })
}
