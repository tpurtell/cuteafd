//! Ergo facts, transport endpoints, workspace sizing, and cost tables for the
//! shared contract planner.
//!
//! Both offline `cuteafd plan --layout` and live startup submit the same facts
//! into `solve.rs`, covering native packed MXFP4 (`Amazon-FMR/Ergo`) and
//! EXL3-K4-MC (`original`, `k8-compact`, `k6-compact`, `fp8-compact`).
use crate::families::ergo::ErgoConfig;
use cuteafd_loader_placement::placement::*;
use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category};

pub mod admission;
pub use admission::*;
pub mod draft;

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
pub use cuteafd_loader_placement::placement::executor_modes::ERGO;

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
    use cuteafd_loader_placement::family_options::ErgoKvFormats;
    let Some(kv_full) = ErgoKvFormats::native_label(full) else {
        return false;
    };
    let Some(kv_swa) = ErgoKvFormats::native_label(sliding) else {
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

/// Default `--decode-graphs` policy when the launch flag is omitted.
pub fn default_decode_graphs(_gpus: usize, _sparks: usize) -> bool {
    true
}

/// Provisional pre-admission validation: the full layout is not yet known.
/// The admitted rank policies, not a second lookup, are used by the runtime.
pub fn graph_policy(
    gpus: usize,
    rank: usize,
    enabled: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved> {
    Ok(crate::serving_capacity::ergo_graphs::reserve_policy(gpus, rank, enabled)?)
}

/// [`graph_policy`] scaled proportionally for `decode_rows > 64` while keeping
/// `<= 64` exact and honoring explicit `GPU_GRAPH_RESERVE*` overrides.
pub fn graph_policy_for_rows(
    gpus: usize,
    rank: usize,
    enabled: bool,
    decode_rows: usize,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved> {
    Ok(crate::serving_capacity::ergo_graphs::reserve_policy_for_rows(
        gpus,
        rank,
        enabled,
        decode_rows,
    )?)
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

pub fn step_tables(
    unit_rows: usize,
    decode_rows: usize,
    context: u64,
    waves: usize,
    cache: &crate::families::ergo::cache::ErgoCacheLayout,
) -> Result<crate::families::ergo::lane::StepTables> {
    let mut tables = crate::families::ergo::lane::StepTables::new(unit_rows, decode_rows, context, waves)?;
    tables.staging = cache.staging;
    Ok(tables)
}

/// The F32 cos/sin planes `ergo_qkv_post` reads, one row per context position.
pub fn rope_tables(cfg: &ErgoConfig, context: u64) -> Result<crate::families::ergo::rope::RopeTables> {
    crate::families::ergo::rope::RopeTables::new(cfg.head_dim, cfg.rope_theta, usize::try_from(context)?)
}

pub fn tp2_exchange_bytes(cfg: &ErgoConfig, unit_rows: usize) -> Result<usize> {
    use crate::{families::ergo::tp2::receive_slots, families::ergo::tp2::slot_bytes, families::ergo::tp2::Channel};
    let fixed = [Channel::Attention, Channel::Moe, Channel::RoutedOut];
    let slots: usize = fixed.iter().map(|&c| receive_slots(c)).sum();
    let bytes = fixed.iter().try_fold(0usize, |sum, &c| {
        sum.checked_add(slot_bytes(c, cfg.hidden, cfg.topk, unit_rows)? * receive_slots(c))
            .context("Ergo TP2 exchange overflow")
    })?;
    let storage = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
        slots,
        unit_rows * cfg.hidden * 4,
        cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
    )?;
    Ok(bytes + storage.control_bytes.max(256) + storage.progress_bytes + 256)
}

pub fn local_partial_bytes(cfg: &ErgoConfig, unit_rows: usize) -> usize {
    unit_rows * cfg.topk * crate::families::ergo::replies::PartialFormat::Bf16.row_bytes(cfg.hidden)
}

pub fn tp2_partial_bytes(cfg: &ErgoConfig, unit_rows: usize) -> usize {
    use crate::{families::ergo::tp2::receive_slots, families::ergo::tp2::Channel};
    let partial_slot = local_partial_bytes(cfg, unit_rows);
    let route_bytes = receive_slots(Channel::RouteIds)
        * unit_rows
        * Channel::RouteIds.row_bytes(cfg.hidden, cfg.topk);
    (1 + receive_slots(Channel::Partials)) * partial_slot + route_bytes
}

pub fn combine_tables_bytes(capacity: usize) -> usize {
    3 * MAX_COMBINE_RANKS * 8 + 3 * capacity * 4
}

/// Phase-static Ergo only uploads one rank-address list and one identity map
/// per wave. These are independent pinned H2D source owners, not GPU views.
pub fn combine_ordered_upload_bytes(capacity: usize) -> usize {
    MAX_COMBINE_RANKS * 8 + capacity * 4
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

/// Onboarded MXFP4 workspace for the process's `ERGO_EXPERT_ACTIVATIONS` selection.
pub fn local_mxfp4_workspace(width: usize, rows: usize) -> Result<usize> {
    let activations = cuteafd_ffi::ergo::expert_activations();
    Ok(cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width,rows,activations)? + (rows * 4).max(256))
}

/// Existing direct EXL3 mount uses two banks of 16 expert readers. Keep its
/// exact simultaneous staging extents separate from the persistent arena.
pub fn local_exl3_load_bytes(catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    plan: &cuteafd_loader_placement::V41Exl3Residency) -> Result<(usize, usize, usize)> {
    ensure!(plan.ergo_unit_major && plan.loads.len() == plan.experts * 6,
        "Ergo EXL3 native two-projection mount inventory differs");
    let pinned = plan.loads.chunks_exact(6)
        .map(|jobs| jobs.iter().map(|j| j.bytes).sum::<usize>()).max().unwrap_or(0)
        .max(plan.buffers.iter().map(|b| b.initial_words.len() * 4).max().unwrap_or(0));
    let host = plan.scratch_bytes(catalog)?.checked_mul(cuteafd_loader_io::EXL3_READ_SCRATCH_FACTOR)
        .context("Ergo EXL3 mount read scratch overflow")?.max(cuteafd_loader_io::EXPERT_READ_WINDOW_BYTES);
    let readers = cuteafd_loader_io::EXPERT_READ_LANES * cuteafd_loader_io::EXL3_READ_BANKS;
    Ok((plan.packing_scratch_bytes(),
        pinned.checked_mul(readers).context("Ergo EXL3 pinned mount overflow")?,
        host.checked_mul(readers).context("Ergo EXL3 host mount overflow")?))
}

/// Conservative upper-bound workspace estimate for offline planning when
/// `PROGRAMS.json` is absent. Keeps onboarded RTX placements sound until
/// installed package manifests measure exact allocations.
pub fn conservative_local_workspace(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    gpus: usize,
    rows: u64,
) -> Result<u64> {
    ensure!(
        [1, 2].contains(&gpus) && (1..=4096).contains(&rows),
        "invalid Ergo local package geometry"
    );
    let width = catalog.routed_experts().intermediate / gpus;
    if catalog.exl3().is_some() {
        Ok(cuteafd_ffi::ergo::exl3_grouped_workspace(width, rows as usize)?.1 as u64)
    } else {
        Ok(local_mxfp4_workspace(width,rows as usize)? as u64)
    }

}

#[derive(Debug, thiserror::Error)]
#[error("coordinator expert package {0} is not installed beside the program manifest")]
pub struct MissingLocalPackage(pub String);

pub fn local_package(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    manifest: &std::path::Path,
    gpus: usize,
    rows: u64,
) -> Result<(std::path::PathBuf, u64)> {
    ensure!([1, 2].contains(&gpus) && (1..=4096).contains(&rows), "invalid Ergo local package geometry");
    let shape = catalog.routed_experts();
    // Landed E1 rejects unsupported checkpoint geometry/activation before
    // local-package selection; typed native AOT uses exact fixed dimensions.
    ensure!(shape.hidden == 8192 && shape.intermediate == 4096 && shape.experts == 256
        && shape.topk == 8 && shape.intermediate % gpus == 0,
        "Ergo local native geometry mismatch");
    ensure!(shape.activation == cuteafd_core::ExpertActivation::Relu2,
        "Ergo local native path requires ReLU^2 activation");

    if let Some(fp8) = catalog.fp8() {
        use cuteafd_ffi::ergo::{Mxfp4InputFormat, Mxfp4Partials, PartialFormat};
        ensure!(fp8.format() == cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp4,
            "Ergo local native path requires MXFP4");
        let width = shape.intermediate / gpus;
        let activations = cuteafd_ffi::ergo::expert_activations();
        let name = activations.program_name(Mxfp4InputFormat::Bf16, width, PartialFormat::Bf16);
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
        let mut entries = value["programs"].as_array().context("Ergo PROGRAMS.json entries")?
            .iter().filter(|e|e["name"] == name);
        let entry = entries.next().ok_or_else(||anyhow::Error::new(MissingLocalPackage(name.clone())))?;
        ensure!(entries.next().is_none(), "duplicate Ergo local native program {name}");
        let spec = inventory::ProgramEntry::from_manifest(entry)?.spec;
        ensure!(rows <= u64::from(spec.capacity_rows), "Ergo local native rows exceed AOT capacity");
        Mxfp4Partials::validate_manifest(&spec,width,Mxfp4InputFormat::Bf16,PartialFormat::Bf16,activations,spec.capacity_rows as usize)?;
        return Ok((manifest.to_path_buf(), local_mxfp4_workspace(width,rows as usize)? as u64));
    }

    let exl3 = catalog.exl3().context("Ergo onboarding needs EXL3 or MXFP4 expert headers")?;
    ensure!(exl3.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1 && !exl3.projections.is_empty()
        && exl3.projections.values().all(|projection| projection.bits == 4),
        "Ergo EXL3 local needs actual K4 MUL1 projections");
    let width = shape.intermediate / gpus;
    let name = cuteafd_ffi::ergo::Exl3Grouped::program_name(width);
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
    let mut entries = value["programs"].as_array().context("Ergo PROGRAMS.json entries")?
        .iter().filter(|e|e["name"] == name);
    let entry = entries.next().ok_or_else(||anyhow::Error::new(MissingLocalPackage(name.clone())))?;
    ensure!(entries.next().is_none(), "duplicate Ergo local native program {name}");
    let spec = inventory::ProgramEntry::from_manifest(entry)?.spec;
    ensure!(rows <= u64::from(spec.capacity_rows), "Ergo local grouped rows exceed AOT capacity");
    cuteafd_ffi::ergo::Exl3Grouped::validate_manifest(&spec,width,spec.capacity_rows as usize)?;
    Ok((manifest.to_path_buf(), cuteafd_ffi::ergo::exl3_grouped_workspace(width,rows as usize)?.1 as u64))

}

pub fn local_workspace(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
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
    policy: crate::families::ergo::replies::ErgoPhases,
    decode_rows: usize,
    spark_ranks: usize,
) -> Result<(usize, u64)> {
    let unit = usize::try_from(prefill.unit_rows)?;
    let row = policy.intake_row_bytes(unit, decode_rows, cfg.topk, cfg.hidden);
    ensure!(row % 2 == 0, "Ergo intake rows are whole BF16 elements");
    Ok((
        row,
        cuteafd_loader_placement::serving_capacity::prefill_return_bytes(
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
    policy: crate::families::ergo::replies::ErgoPhases,
    decode_rows: usize,
) -> Result<(cuteafd_core::SparkEndpoint, cuteafd_core::SparkRings)> {
    spark_endpoint_for(cfg, prefill, policy, decode_rows, cuteafd_core::ergo_expert_input())
}

/// [`spark_endpoint`] for explicit request rows; callers check them against the checkpoint.
fn spark_endpoint_for(
    cfg: &ErgoConfig,
    prefill: PrefillPlan,
    policy: crate::families::ergo::replies::ErgoPhases,
    decode_rows: usize,
    input: cuteafd_core::ErgoExpertInput,
) -> Result<(cuteafd_core::SparkEndpoint, cuteafd_core::SparkRings)> {
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let unit = usize::try_from(prefill.unit_rows)?;
    let reply = policy.max_rank_bytes(unit, decode_rows, cfg.topk, cfg.hidden);
    let depth = usize::try_from(prefill.waves)?
        .checked_add(1)
        .context("Ergo ring depth")?;
    let base = cuteafd_loader_plan::plan::layout::spark_ring_geometry(LANES as usize);
    let endpoint = cuteafd_core::SparkEndpoint {
        ring_depth: Some(depth),
        capacity: u32::try_from(unit)?,
        ingress: input.ingress(),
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

/// Exact shared SparkLink owner envelope for a phase-static partial endpoint.
/// No separate private ring or staging accounting; the allocator consumes
/// this very geometry and checks the probed candidate before readiness.
/// Every intake rank plane lands on `gpu`, the Spark home whose combine reads
/// all of them in one launch (`execution.rs` land).
pub fn prepared_spark_link(
    cfg: &ErgoConfig, prefill: PrefillPlan,
    policy: crate::families::ergo::replies::ErgoPhases,
    decode_rows: usize, spark_ranks: usize, gpu: u8,
) -> Result<cuteafd_loader_placement::placement::PreparedSparkLink> {
    use cuteafd_loader_placement::{placement::PreparedSparkLink, placement::SparkEndpointOwners, placement::SparkIntakeCandidates, placement::SparkIntakeMode, placement::SparkIntakeOwners, placement::SparkLinkOwners, placement::SparkWaveOwners, placement::SparkWaveStaging};
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let (endpoint, rings) = spark_endpoint(cfg, prefill, policy, decode_rows)?;
    let rings = cuteafd_core::SparkRings { max_frame_bytes: endpoint.frame_bytes(geometry,rings)
        .context("Ergo coordinator endpoint frame bound")?, ..rings };

    let (row_bytes, _) = intake(cfg, prefill, policy, decode_rows, spark_ranks)?;
    let rows = prefill.unit_rows;
    let waves = usize::try_from(prefill.waves)?;
    // A link whose replies land in GPU memory sends FP8 prefill requests
    // from the lane's `expert_wire` planes (already admitted device memory,
    // registered once more per rank) and leaves the rows of these slots
    // unused. The slots keep their full size: a link that probes to a pinned
    // intake stages every request here.
    let staging = geometry.compact_wire_bytes_for(endpoint.capacity,
        endpoint.ingress.request_row_bytes(cfg.hidden))
        .context("Ergo registered egress geometry")?.0 as u64;
    Ok(PreparedSparkLink::new("ergo.spark-link", SparkLinkOwners {
        intake: SparkIntakeOwners {gpu,ranks:spark_ranks,rows,row_bytes:row_bytes as u64,
            waves,mode:SparkIntakeMode::Gpu},
        waves: SparkWaveOwners {ranks:spark_ranks,waves,pinned:0,
            staging:SparkWaveStaging::Registered {slot_bytes:staging}},
        endpoints: SparkEndpointOwners {ranks:spark_ranks,geometry,endpoint,rings},
        spark_reply_format: policy.prefill.format.into(),
        prefill:true, unused_egress_bytes:None,
    }, SparkIntakeCandidates::Probed, cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT)?)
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
    policy: crate::families::ergo::replies::ErgoPhases,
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
        .compact_wire_bytes_for(unit, endpoint.ingress.request_row_bytes(geometry.hidden as usize))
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
        cuteafd_loader_plan::plan::spark_executions::SparkBackend::Exl3(
            cuteafd_core::Exl3RowPolicy::Nearest,
        )
        .exports()
    } else {
        cuteafd_loader_plan::plan::spark_executions::SparkBackend::Fp8.exports()
    };
    cuteafd_loader_plan::plan::spark_executions::admit_family(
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
) -> Result<SparkWorkerReserve> {
    let executions = spark_executions_for_rows(exl3, waves, unit_rows, decode_rows)?;
    let workspace = executions
        .workspace_bytes(selected_owner_bytes(exl3, world)?)?
        .context("Ergo Spark owner reserve overflow")?;
    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
        .context("Ergo Spark reserve overflow")?;
    Ok(SparkWorkerReserve { workspace, runtime })
}

/// Admission and the rank ledger must use the same grouped or rank census.
pub fn selected_owner_bytes(
    exl3: bool,
    world: usize,
) -> Result<impl Fn(cuteafd_core::OwnerExtent) -> Result<cuteafd_core::OwnerBytes>> {
    let mode = cuteafd_core::resolve_ergo_spark_exl3_mode(exl3, world)?;
    cuteafd_core::ergo_expert_input().validate(exl3).map_err(anyhow::Error::msg)?;
    Ok(move |extent| {
        if exl3 && mode == cuteafd_core::ErgoSparkExl3Mode::Grouped {
            grouped_exl3_census_owner_bytes(world, extent)?.with_context(|| {
                format!(
                    "Ergo grouped EXL3 Spark TP{world} census missing capacity {} (compiled {})",
                    extent.capacity, extent.compiled
                )
            })
        } else {
            owner_bytes(exl3, world, extent)
        }
    })
}

/// The reply reference's owners (RFC #573 §6, contract C6). They exist only when a
/// resolved phase carries the reference ([`ErgoPhases::reference`]) and Spark ranks serve
/// routed layers: otherwise nothing is allocated or charged (contract C5).
///
/// [`ErgoPhases::reference`]: crate::families::ergo::replies::ErgoPhases::reference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyRefOwners {
    /// Spark expert ranks `R`.
    pub ranks: u64,
    /// Exchange wave slots, each with its own coordinator staging.
    pub waves: u64,
    pub hidden: u64,
    pub experts: u64,
    /// The widest Spark rank's intermediate slice (`owner_bytes`' EXL3 width): the sidecar
    /// mean slice `m_h[U_r]` each rank reads at load.
    pub max_rank_width: u64,
    /// The unsliced routed intermediate width of the sidecar's means.
    pub intermediate: u64,
}

impl ReplyRefOwners {
    /// Coordinator intake-home GPU: one BF16 direction per expert, rank and wave slot.
    pub const STAGING: &'static str = "reply-ref/staging";
    /// Coordinator host (pinned): every rank's directions of every Spark-served layer.
    pub const Q_HOST: &'static str = "reply-ref/q-host";
    /// Each Spark, steady: its own directions of every Spark-served layer.
    pub const Q: &'static str = "reply-ref/q";
    /// Each Spark, load only: the REMOTE_READ arena the coordinator gathers `q` from.
    pub const ARENA: &'static str = "remote-arena/reply-ref";
    /// Each Spark, load only: the sidecar mean slice the directions derive from.
    pub const MEAN_SLICE: &'static str = "reply-ref/mean-slice";
    /// The RemoteArena registration granularity.
    const ARENA_ALIGN: u64 = 2 << 20;

    pub fn new(cfg: &ErgoConfig, phases: crate::families::ergo::replies::ErgoPhases,
        spark_ranks: usize, waves: u64) -> Result<Option<Self>> {
        Self::of(cfg.moe_intermediate, cfg.hidden, cfg.experts, phases, spark_ranks, waves)
    }

    /// The same owners as a Spark worker of `world` ranks sizes them, for its live admission.
    pub fn worker(phases: crate::families::ergo::replies::ErgoPhases, world: usize) -> Result<Option<Self>> {
        let g = cuteafd_core::ExpertGeometry::ERGO;
        Self::of(g.intermediate as usize, g.hidden as usize, g.experts as usize, phases, world, 0)
    }

    fn of(intermediate: usize, hidden: usize, experts: usize, phases: crate::families::ergo::replies::ErgoPhases,
        spark_ranks: usize, waves: u64) -> Result<Option<Self>> {
        if !phases.reference() || spark_ranks == 0 {
            return Ok(None);
        }
        ensure!((1..=8).contains(&spark_ranks), "Ergo Spark world {spark_ranks} outside 1..=8");
        let width = (intermediate / 128).div_ceil(spark_ranks) * 128;
        Ok(Some(Self { ranks: spark_ranks as u64, waves, hidden: hidden as u64, experts: experts as u64,
            max_rank_width: width as u64, intermediate: intermediate as u64 }))
    }

    /// One BF16 direction per expert of `layers` layers on one rank.
    fn directions(&self, layers: u64) -> Result<u64> {
        layers.checked_mul(self.experts).and_then(|n| n.checked_mul(self.hidden))
            .and_then(|n| n.checked_mul(2)).context("Ergo reply-ref direction bytes overflow")
    }

    /// `waves x 256 x R x hidden x 2` B.
    pub fn staging(&self) -> Result<u64> {
        self.directions(self.waves)?.checked_mul(self.ranks).context("Ergo reply-ref staging overflow")
    }

    /// `R x Ls x 256 x hidden x 2` B for `layers = Ls` Spark-served routed layers.
    pub fn q_host(&self, layers: u64) -> Result<u64> {
        self.q(layers)?.checked_mul(self.ranks).context("Ergo reply-ref host table overflow")
    }

    /// `Ls x 256 x hidden x 2` B.
    pub fn q(&self, layers: u64) -> Result<u64> {
        self.directions(layers)
    }

    /// `q` rounded up to the 2 MiB arena granularity.
    pub fn arena(&self, layers: u64) -> Result<u64> {
        self.q(layers)?.checked_next_multiple_of(Self::ARENA_ALIGN).context("Ergo reply-ref arena overflow")
    }

    /// The pinned window of `bytes` of synchronous upload.
    fn upload_window(bytes: u64) -> u64 {
        bytes.min(cuteafd_ffi::SYNC_H2D_CHUNK_BYTES as u64)
    }

    /// `Ls x 256 x max_rank_width x 4` B of F32 means, and never less than what the startup step
    /// holds above `q` and the arena: the layer-at-a-time derivation's buffers (which do not
    /// shrink with `Ls`), and after they are freed the upload window of `q`.
    pub fn mean_slice(&self, layers: u64) -> Result<u64> {
        let slice = layers.checked_mul(self.experts).and_then(|n| n.checked_mul(self.max_rank_width))
            .and_then(|n| n.checked_mul(4)).context("Ergo reply-ref mean slice overflow")?;
        Ok(slice.max(self.derivation()?).max(Self::upload_window(self.q(layers)?)))
    }

    /// The derivation's live buffers for one layer: on the device the down inputs, outputs and
    /// one-row scratch; on the host the layer's means (read, split and converted), the inputs
    /// with their upload window, the outputs and the BF16 directions.
    fn derivation(&self) -> Result<u64> {
        let scratch = cuteafd_ffi::ergo::exl3_down_workspace(&[usize::try_from(self.max_rank_width)?], 1)?.1 as u64;
        let per_expert = 2 * 4 * self.max_rank_width + (2 * 4 + 2) * self.hidden + 3 * 4 * self.intermediate;
        let window = Self::upload_window(self.experts * self.max_rank_width * 4);
        self.experts.checked_mul(per_expert).and_then(|n| n.checked_add(scratch)).and_then(|n| n.checked_add(window))
            .context("Ergo reply-ref derivation overflow")
    }

    /// What one Spark holds above its resident weights while it derives its directions.
    pub fn spark_load(&self, layers: u64) -> Result<u64> {
        self.q(layers)?.checked_add(self.arena(layers)?).and_then(|n| n.checked_add(self.mean_slice(layers).ok()?))
            .context("Ergo reply-ref load peak overflow")
    }
}

pub fn owner_bytes(
    exl3: bool,
    world: usize,
    extent: cuteafd_core::OwnerExtent,
) -> Result<cuteafd_core::OwnerBytes> {
    owner_bytes_for(exl3, world, extent, cuteafd_core::ergo_expert_input())
}

/// [`owner_bytes`] for explicit request rows; MXFP4 programs read FP8 only.
pub fn owner_bytes_for(
    exl3: bool,
    world: usize,
    extent: cuteafd_core::OwnerExtent,
    input: cuteafd_core::ErgoExpertInput,
) -> Result<cuteafd_core::OwnerBytes> {
    input.validate(exl3).map_err(anyhow::Error::msg)?;
    ensure!((1..=8).contains(&world), "Ergo Spark world {world} outside 1..=8");
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let topk = u64::from(geometry.topk);
    let capacity = u64::from(extent.capacity);

    let (scratch, extra_io, extra_pinned) = if exl3 {
        let widest = (geometry.intermediate as usize / 128).div_ceil(world) * 128;
        let rank_scratch =
            cuteafd_ffi::ergo::exl3_rank_scratch_extents_for_width(widest, usize::try_from(capacity)?)?
                .into_iter()
                .try_fold(0usize, usize::checked_add)
                .context("Ergo EXL3 rank scratch sum overflow")? as u64;
        // Includes the complete restored-F32 scatter plane, separate
        // gather/result and wire reconstruction, plus packed slot tables.
        let io_planes = cuteafd_ffi::ergo::exl3_rank_io_bytes(usize::try_from(capacity)?,
            input == cuteafd_core::ErgoExpertInput::Fp8)? as u64;
        (rank_scratch, io_planes, 0)
    } else {
        let widest = (geometry.intermediate as usize / 32).div_ceil(world) * 32;
        let waves = mxfp4_waves(extent)?;
        let scratch = cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(
            widest, usize::try_from(waves.rows)?, cuteafd_ffi::ergo::expert_activations())? as u64;
        // FP8 input landing (for unaligned mapped payloads), IDs, and immutable identity map,
        // plus merged-wave staging, tables and identity extension for A8 prefill owners (#709).
        let request = cuteafd_core::SparkIngress::Fp8K32.request_row_bytes(geometry.hidden as usize) as u64;
        let base_io = capacity * cuteafd_core::spark_worker_intake_row_bytes(geometry, request, true);
        (scratch, base_io.checked_add(waves.io).context("Ergo MXFP4 owner I/O overflow")?, waves.pinned_per_unit)
    };
    Ok(cuteafd_core::OwnerBytes {
        scratch,
        io: extra_io,
        pinned_staging: u64::from(extent.staging_rows)
            * if exl3 { (2 * topk + 1) * 4 } else { topk * 4 }
            + extra_pinned,
    })
}

/// A prefill owner's merged MXFP4 A8 waves (#709): the shared wave staging
/// (every buffered unit's wire slice, the address/route tables, one
/// row-address descriptor per queued unit), scratch at the widest merged wave,
/// and the identity-map extension above per-unit capacity. Zero for decode,
/// single-unit prefill, or opt-in A4 owners.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mxfp4Waves {
    /// Rows of the scratch and identity map (`max(capacity, segment_rows)`).
    pub rows: u64,
    /// Extra device bytes beyond the singleton owner (`staged_plane + wave_tables + extra_identity`).
    pub io: u64,
    /// Pinned row-address descriptor bytes per buffered unit.
    pub pinned_per_unit: u64,
}

pub fn mxfp4_waves(extent: cuteafd_core::OwnerExtent) -> Result<Mxfp4Waves> {
    mxfp4_waves_for(extent, cuteafd_ffi::ergo::expert_activations())
}

pub fn mxfp4_waves_for(
    extent: cuteafd_core::OwnerExtent,
    activations: cuteafd_ffi::ergo::ExpertActivations,
) -> Result<Mxfp4Waves> {
    let capacity = u64::from(extent.capacity);
    if activations != cuteafd_ffi::ergo::ExpertActivations::A8 {
        return Ok(Mxfp4Waves { rows: capacity, ..Default::default() });
    }
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let wire = cuteafd_core::SparkIngress::Fp8K32.request_row_bytes(geometry.hidden as usize);
    let layout = cuteafd_core::spark_executions::wave_staging_layout(
        extent,
        u32::try_from(wire)?,
        geometry.topk,
        cuteafd_core::spark_executions::MAX_MERGED_UNITS,
    ).context("Ergo MXFP4 wave staging layout")?;
    if layout.rows == 0 {
        return Ok(Mxfp4Waves { rows: capacity, ..Default::default() });
    }
    let rows = u64::from(layout.rows).max(capacity);
    let extra_identity = (rows - capacity)
        .checked_mul(4)
        .context("Ergo MXFP4 wave identity overflow")?;
    let io = layout.plane_bytes
        .checked_add(layout.table_bytes)
        .and_then(|n| n.checked_add(extra_identity))
        .context("Ergo MXFP4 wave I/O overflow")?;
    Ok(Mxfp4Waves {
        rows,
        io,
        pinned_per_unit: layout.pinned_per_unit,
    })
}

fn validate_grouped_exl3_manifests(
    manifests: &[serde_json::Value],
    extent: cuteafd_core::OwnerExtent,
) -> Result<()> {
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let expected = cuteafd_core::Exl3RowPolicy::for_geometry(geometry)
        .capacities(extent.capacity as usize)?;
    ensure!(
        manifests.len() == expected.len(),
        "Ergo grouped EXL3 owner requires {} capacity manifests ({expected:?}), got {}",
        expected.len(),
        manifests.len()
    );
    let mut width = None;
    for (manifest, &cap) in manifests.iter().zip(&expected) {
        let intermediate = manifest["intermediate"]
            .as_u64()
            .context("Ergo grouped EXL3 manifest lacks intermediate")?;
        ensure!(
            manifest["schema"] == "cuteafd.v41-exl3-aot.v1"
                && manifest["output_dtype"] == "bf16"
                && manifest["hidden"] == u64::from(geometry.hidden)
                && manifest["experts"] == u64::from(geometry.experts)
                && manifest["top_k"] == u64::from(geometry.topk)
                && manifest["capacity"] == u64::from(cap)
                && manifest["activation"] == "relu2"
                && manifest["fc2_dtype"] == "bf16"
                && manifest["codebook"] == "mul1"
                && manifest["bits"] == serde_json::json!([4, 5])
                && manifest["direct"] == false
                && manifest.get("row_addresses").is_none_or(|v| v == false)
                && manifest.get("input_format").is_none_or(|v| v == "bf16")
                && manifest["descriptor_rows"] == 7
                && manifest["native_info_version"] == 3
                && intermediate > 0
                && intermediate <= u64::from(geometry.intermediate)
                && intermediate % 128 == 0
                && width.is_none_or(|w| w == intermediate),
            "Ergo grouped EXL3 manifest does not match packed ReLU^2 BF16-FC2 K45 MUL1 contract"
        );
        let expected_fc2 = u64::from(cap)
            .checked_mul(u64::from(geometry.topk))
            .and_then(|slots| slots.checked_mul(u64::from(geometry.hidden)))
            .and_then(|elems| elems.checked_mul(2))
            .context("Ergo grouped EXL3 fc2 size overflow")?;
        let fc2 = manifest["buffers"]
            .get("fc2")
            .context("Ergo grouped EXL3 manifest lacks fc2 buffer")?;
        let rot = manifest["buffers"]
            .get("rotation_gate")
            .context("Ergo grouped EXL3 manifest lacks rotation_gate owner")?;
        let fc2_bytes = fc2["bytes"]
            .as_u64()
            .context("Ergo grouped EXL3 manifest fc2 lacks bytes")?;
        let rot_bytes = rot["bytes"]
            .as_u64()
            .context("Ergo grouped EXL3 manifest rotation_gate lacks bytes")?;
        ensure!(
            fc2["dtype"] == "torch.bfloat16"
                && fc2["allocation"] == "rotation_gate"
                && fc2["zero_on_create"] == false
                && rot["dtype"] == "torch.float16"
                && rot["allocation"] == "rotation_gate"
                && rot["zero_on_create"] == false
                && fc2_bytes == expected_fc2
                && fc2_bytes <= rot_bytes,
            "Ergo grouped EXL3 manifest requires BF16 fc2 aliasing direct FP16 rotation_gate owner"
        );
        width = Some(intermediate);
    }
    Ok(())
}

/// Manifest-driven physical owner bytes for Ergo Spark grouped EXL3 (`ERGO_SPARK_EXL3=grouped`).
///
/// Charges `Exl3WorkspaceLayout::from_manifests(..., fp8_k32=true, PartialReplies)` once
/// (zero double-charge of BF16 `fc2` aliasing FP16 `rotation_gate`, omits unused `output`),
/// exact EXL3 device I/O (`hidden` request rows + `ids` + `weights`), exact checked rotated
/// partial epilogue device/pinned owners ([`cuteafd_loader_placement::serving_capacity::ErgoPartialOwners`]),
/// and exact per-queued-unit route staging — zero `other_bytes`, zero arbitrary margins.
pub fn grouped_exl3_owner_bytes(
    manifests: &[serde_json::Value],
    extent: cuteafd_core::OwnerExtent,
) -> Result<cuteafd_core::OwnerBytes> {
    grouped_exl3_owner_bytes_for(manifests, extent, cuteafd_core::ergo_expert_input())
}

/// [`grouped_exl3_owner_bytes`] for explicit request rows. BF16 rows need no
/// decoded plane but a wider landing plane, as `Exl3Worker::plan_for_input` charges.
pub fn grouped_exl3_owner_bytes_for(
    manifests: &[serde_json::Value],
    extent: cuteafd_core::OwnerExtent,
    input: cuteafd_core::ErgoExpertInput,
) -> Result<cuteafd_core::OwnerBytes> {
    validate_grouped_exl3_manifests(manifests, extent)?;
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let layout = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
        manifests,
        input == cuteafd_core::ErgoExpertInput::Fp8,
        cuteafd_loader_placement::serving_capacity::Exl3Epilogue::PartialReplies,
    )?;
    let scratch = layout.bytes()?;
    let partial = cuteafd_loader_placement::serving_capacity::ErgoPartialOwners::new(
        extent.capacity,
        extent.buffered_units,
    )?;
    let wire_row = input.ingress().request_row_bytes(geometry.hidden as usize) as u64;
    let route_row = u64::from(geometry.topk) * 8;
    let io_planes = u64::from(extent.capacity)
        .checked_mul(wire_row + route_row)
        .and_then(|bytes| bytes.checked_add(partial.device_bytes().ok()?))
        .context("Ergo grouped EXL3 owner I/O overflow")?;
    let pinned_staging = u64::from(extent.staging_rows)
        .checked_mul(route_row)
        .and_then(|bytes| bytes.checked_add(partial.pinned_bytes_per_unit().ok()?))
        .context("Ergo grouped EXL3 owner pinned staging overflow")?;
    Ok(cuteafd_core::OwnerBytes {
        scratch,
        io: io_planes,
        pinned_staging,
    })
}

/// Complete named physical allocations (and non-owning alias views) for one Ergo
/// Spark grouped EXL3 execution owner (decode lane or prefill owner).
pub fn grouped_exl3_allocations(
    prefix: &str,
    manifests: &[serde_json::Value],
    extent: cuteafd_core::OwnerExtent,
    device: cuteafd_loader_placement::placement::planner::Location,
    pinned: cuteafd_loader_placement::placement::planner::Location,
    lifetime: cuteafd_loader_placement::placement::planner::Lifetime,
) -> Result<Vec<cuteafd_loader_placement::placement::planner::Allocation>> {
    use cuteafd_loader_placement::placement::planner::Allocation;
    validate_grouped_exl3_manifests(manifests, extent)?;
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let input = cuteafd_core::ergo_expert_input();
    let layout = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
        manifests,
        input == cuteafd_core::ErgoExpertInput::Fp8,
        cuteafd_loader_placement::serving_capacity::Exl3Epilogue::PartialReplies,
    )?;
    let partial = cuteafd_loader_placement::serving_capacity::ErgoPartialOwners::new(
        extent.capacity,
        extent.buffered_units,
    )?;
    let wire_row = input.ingress().request_row_bytes(geometry.hidden as usize) as u64;
    let route_row = u64::from(geometry.topk) * 8;
    let mut allocations = layout.allocations(prefix, device, lifetime);
    allocations.extend(partial.allocations(prefix, device, pinned, lifetime)?);
    let own = |name: &str, location, bytes| {
        Allocation::buffer(
            format!("{prefix}.{name}"),
            location,
            bytes,
            lifetime,
            Category::Workspace,
            "Ergo grouped EXL3 Spark owner I/O",
        )
    };
    allocations.push(own("expert_hidden", device, u64::from(extent.capacity) * wire_row));
    allocations.push(own("expert_routes", device, u64::from(extent.capacity) * route_row));
    allocations.push(own(
        "expert_route_staging",
        pinned,
        u64::from(extent.staging_rows) * u64::from(extent.buffered_units) * route_row,
    ));
    Ok(allocations)
}

/// Manifest-driven Ergo Spark grouped owner bytes from a provided SM121
/// package census slice, if present for `world`.
pub fn grouped_exl3_census_owner_bytes_from(
    census: &[serde_json::Value],
    world: usize,
    extent: cuteafd_core::OwnerExtent,
) -> Result<Option<cuteafd_core::OwnerBytes>> {
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let expected = cuteafd_core::Exl3RowPolicy::for_geometry(geometry)
        .capacities(extent.capacity as usize)?;
    let Some(row) = census.iter().find(|row| {
        row["family"] == "ergo" && row["world"].as_u64() == Some(world as u64)
    }) else {
        return Ok(None);
    };
    let all = row["manifests"]
        .as_array()
        .context("Ergo EXL3 census row lacks manifests")?;
    let selected = expected
        .iter()
        .map(|&cap| {
            all.iter()
                .find(|m| m["capacity"].as_u64() == Some(u64::from(cap)))
                .cloned()
                .with_context(|| format!("Ergo EXL3 census lacks capacity m{cap}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(grouped_exl3_owner_bytes(&selected, extent)?))
}

/// Manifest-driven Ergo Spark grouped owner bytes from the committed SM121
/// package census, if present for `world` (`None` until the Batch #15 export
/// populates `spark_slot_census.json`).
pub fn grouped_exl3_census_owner_bytes(
    world: usize,
    extent: cuteafd_core::OwnerExtent,
) -> Result<Option<cuteafd_core::OwnerBytes>> {
    grouped_exl3_census_owner_bytes_from(
        cuteafd_loader_plan::plan::layout::spark_slots::exl3_census(),
        world,
        extent,
    )
}

#[cfg(test)]
mod runtime_geometry_tests {
    use super::*;
    use cuteafd_core::{SparkReplyFormat,spark_reply::{SparkReplyFormats,SparkReplyTransform}};
    use crate::families::ergo::replies::{ErgoPartialPolicy,ErgoPhases,PartialFormat,ReplyInputs};
    #[test]
    fn partial_link_frame_and_owner_envelope_cover_selected_phase() -> Result<()> {
        let cfg=ErgoConfig::from_hf(&crate::plan::testing::ergo_config())?;
        let formats=[SparkReplyFormat::Bf16,SparkReplyFormat::Nvfp4,SparkReplyFormat::Fp8,SparkReplyFormat::I8,
            SparkReplyFormat::I6];
        for prefill_format in formats {
            for decode_format in formats {
                // With mean, i8/i6 prefill carries the reference (and i8 its +16 B trailer).
                let transform=if matches!(prefill_format,SparkReplyFormat::I8|SparkReplyFormat::I6) {
                    SparkReplyTransform::Mean} else {SparkReplyTransform::Off};
                let policy=ErgoPartialPolicy::resolve(ReplyInputs{formats:SparkReplyFormats{
                    prefill:Some(prefill_format),decode:Some(decode_format)},transform:Some(transform),
                    experts:crate::families::ergo::NativeSparkFormat::Exl3,sidecar:crate::families::ergo::replies::SidecarState::Ready,spark_exl3:cuteafd_core::ErgoSparkExl3Mode::Rank})?;
                let prefill=PrefillPlan {unit_rows:2752,waves:3,span_rows:8256};
                let prepared=prepared_spark_link(&cfg,prefill,policy,64,4,0)?;
                let geometry=prepared.geometry();
                let ep=geometry.endpoints.endpoint;
                let (request,response)=ep.wire_bytes(geometry.endpoints.geometry).context("partial wire")?;
                assert!(geometry.endpoints.rings.max_frame_bytes>=request.max(response));
                let bytes=policy.max_rank_bytes(2752,64,cfg.topk,cfg.hidden);
                assert!(geometry.intake.row_bytes*geometry.intake.rows>=bytes as u64);
                let mut max=std::collections::BTreeMap::new();
                for candidate in prepared.candidates() {
                    let mut totals=std::collections::BTreeMap::new();
                    for owner in candidate.owners.iter().filter(|a|a.view.is_none()) {
                        *totals.entry(owner.location).or_insert(0u64)+=owner.bytes;
                    }
                    for (location,bytes) in totals {
                        let observed=max.entry(location).or_insert(0u64);
                        *observed=(*observed).max(bytes);
                    }
                }
                assert_eq!(&max,prepared.envelope());
            }
        }
        Ok(())
    }

    /// The coordinator checks each Spark report's measured workspace against the
    /// endpoint intake; an MXFP4 rank's owner I/O is exactly that intake.
    #[test]
    fn coordinator_intake_is_the_mxfp4_worker_owner_io() -> Result<()> {
        let cfg=ErgoConfig::from_hf(&crate::plan::testing::ergo_config())?;
        let prefill=PrefillPlan {unit_rows:2752,waves:3,span_rows:8256};
        let (endpoint,rings)=spark_endpoint(&cfg,prefill,
            ErgoPhases::plain(PartialFormat::I8,PartialFormat::Bf16),64)?;
        let working=cuteafd_loader_placement::placement::SparkWorkingSet {rtx_layers:(1..14).collect(),spark_layers:(14..64).collect(),
            spark_ranks:4,prefill_lanes:1};
        let io=working.rank_endpoints_io(0,cuteafd_core::ExpertGeometry::ERGO,&[endpoint],rings)?;
        let extent=cuteafd_core::OwnerExtent {owner:cuteafd_core::ExecutionOwner::Prefill,capacity:2752,
            compiled:2752,staging_rows:2752,buffered_units:1};
        assert_eq!(io.intake,owner_bytes(false,4,extent)?.io);
        assert_eq!(io.intake,2752*(8192*33/32+8*4+4));
        Ok(())
    }

    /// Merging MXFP4 A8 prefill owners (#709) add exact wave terms: scratch at
    /// the widest merged wave, staged wire slices, address/route tables, identity
    /// extension above capacity, and row-address descriptors per buffered unit.
    /// Decode, single-unit prefill, and A4 opt-in owners stay unchanged.
    #[test]
    fn merging_mxfp4_a8_prefill_owner_charges_exact_wave_terms() -> Result<()> {
        let prefill = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 2752,
            compiled: 4096,
            staging_rows: 2752,
            buffered_units: 3,
        };
        let single = cuteafd_core::OwnerExtent { buffered_units: 1, ..prefill };
        let (merging, alone) = (owner_bytes(false, 6, prefill)?, owner_bytes(false, 6, single)?);
        let rows = 2752 * 2;
        assert_eq!(mxfp4_waves(prefill)?.rows, rows);
        assert_eq!(
            merging.scratch,
            cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(
                704, rows as usize, cuteafd_ffi::ergo::ExpertActivations::A8
            )? as u64
        );
        assert_eq!(
            merging.io - alone.io,
            3 * 2752 * 8448 + rows * (16 + 8 * 8) + (rows - 2752) * 4
        );
        assert_eq!(merging.pinned_staging - alone.pinned_staging, 2752 * 16);
        let decode = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Decode(0),
            capacity: 64,
            compiled: 80,
            staging_rows: 64,
            buffered_units: 3,
        };
        assert_eq!(mxfp4_waves(decode)?, Mxfp4Waves { rows: 64, ..Default::default() });
        assert_eq!(mxfp4_waves(single)?, Mxfp4Waves { rows: 2752, ..Default::default() });
        assert_eq!(
            mxfp4_waves_for(prefill, cuteafd_ffi::ergo::ExpertActivations::A4)?,
            Mxfp4Waves { rows: 2752, ..Default::default() }
        );
        Ok(())
    }

    /// #819: BF16 requests widen the link and the worker's landing plane, and the
    /// worker no longer holds a decoded plane.
    #[test]
    fn bf16_requests_charge_wider_rows_and_no_decode_plane() -> Result<()> {
        use cuteafd_core::ErgoExpertInput;
        assert_eq!(cuteafd_core::ergo_expert_input(), ErgoExpertInput::Fp8);
        assert!(ErgoExpertInput::Bf16.validate(true).is_ok());
        assert!(ErgoExpertInput::Bf16.validate(false).is_err());
        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config())?;
        let prefill = PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 };
        let policy = crate::families::ergo::replies::ErgoPhases::plain(
            crate::families::ergo::replies::PartialFormat::I8, crate::families::ergo::replies::PartialFormat::Bf16);
        let geometry = cuteafd_core::ExpertGeometry::ERGO;
        let wire = |input| -> Result<(usize, usize, usize)> {
            let (endpoint, rings) = spark_endpoint_for(&cfg, prefill, policy, 64, input)?;
            let (request, _) = endpoint.wire_bytes(geometry).context("wire")?;
            Ok((request, endpoint.ring_bytes(geometry, rings).context("rings")?, rings.max_frame_bytes))
        };
        let (fp8, fp8_ring, _) = wire(ErgoExpertInput::Fp8)?;
        let (bf16, bf16_ring, frame) = wire(ErgoExpertInput::Bf16)?;
        assert_eq!(bf16 - fp8, 2752 * (16_384 - 8_448));
        assert!(bf16_ring >= fp8_ring && bf16 <= frame);

        // The worker's own plan charges the same difference (`Exl3Worker::plan_for_input`).
        let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 2752, compiled: 2752, staging_rows: 2752, buffered_units: 3 };
        let census = cuteafd_loader_plan::plan::layout::spark_slots::exl3_census();
        let row = census.iter().find(|row| row["family"] == "ergo" && row["world"] == 6).context("census")?;
        let caps = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(2752)?;
        let manifests = caps.iter().map(|&cap| row["manifests"].as_array().unwrap().iter()
            .find(|m| m["capacity"] == u64::from(cap)).cloned().context("capacity")).collect::<Result<Vec<_>>>()?;
        let fp8 = grouped_exl3_owner_bytes_for(&manifests, extent, ErgoExpertInput::Fp8)?;
        let bf16 = grouped_exl3_owner_bytes_for(&manifests, extent, ErgoExpertInput::Bf16)?;
        assert_eq!(bf16.io - fp8.io, 2752 * (16_384 - 8_448));
        assert!(fp8.scratch - bf16.scratch >= 2752 * 16_384);
        assert_eq!(bf16.pinned_staging, fp8.pinned_staging);

        // The rank worker lands BF16 rows where it would hold the decoded ones.
        for world in [1, 2, 4, 6, 7, 8] {
            let fp8 = owner_bytes_for(true, world, extent, ErgoExpertInput::Fp8)?;
            let bf16 = owner_bytes_for(true, world, extent, ErgoExpertInput::Bf16)?;
            assert_eq!(fp8.io - bf16.io, 2752 * 8_448);
            assert_eq!((bf16.scratch, bf16.pinned_staging), (fp8.scratch, fp8.pinned_staging));
        }
        assert!(owner_bytes_for(false, 6, extent, ErgoExpertInput::Bf16).is_err());
        Ok(())
    }

    #[test]
    fn grouped_exl3_owner_bytes_and_allocations_match_single_owner_contract() -> Result<()> {
        let make_manifest = |cap: u32| {
            let rot = u64::from(cap) * 8 * 8192 * 2;
            serde_json::json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "output_dtype": "bf16",
                "sparkinfer_revision": "test",
                "hidden": 8192,
                "intermediate": 768,
                "experts": 256,
                "capacity": cap,
                "top_k": 8,
                "bits": [4, 5],
                "codebook": "mul1",
                "activation": "relu2",
                "fc2_dtype": "bf16",
                "direct": false,
                "sms": 48,
                "blocks_per_sm": 2,
                "descriptor_rows": 7,
                "native_info_version": 3,
                "trellis_lut": {"bytes": 16},
                "buffers": {
                    "rotation_gate": {"bytes": rot, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "fc2": {"bytes": rot, "allocation": "rotation_gate", "dtype": "torch.bfloat16", "zero_on_create": false},
                    "output": {"bytes": u64::from(cap) * 8192 * 2, "allocation": "output", "dtype": "torch.bfloat16", "zero_on_create": false}
                }
            })
        };
        let decode_extent = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Decode(0),
            capacity: 64,
            compiled: 80,
            staging_rows: 64,
            buffered_units: 1,
        };
        let decode_manifests = [1, 16, 80].map(make_manifest);
        let decode_bytes = grouped_exl3_owner_bytes(&decode_manifests, decode_extent)?;
        let dev_loc = cuteafd_loader_placement::placement::planner::Location {
            device: cuteafd_loader_placement::placement::planner::Device::Spark(0),
            domain: cuteafd_loader_placement::placement::planner::Domain::Managed,
        };
        let pin_loc = cuteafd_loader_placement::placement::planner::Location::PINNED;
        let decode_allocs = grouped_exl3_allocations(
            "spark0.decode", &decode_manifests, decode_extent, dev_loc, pin_loc,
            cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
        )?;
        let owned_dev: u64 = decode_allocs.iter().filter(|a| a.view.is_none() && a.location == dev_loc).map(|a| a.bytes).sum();
        let owned_pin: u64 = decode_allocs.iter().filter(|a| a.view.is_none() && a.location == pin_loc).map(|a| a.bytes).sum();
        assert_eq!(owned_dev, decode_bytes.scratch + decode_bytes.io);
        assert_eq!(owned_pin, decode_bytes.pinned_staging * u64::from(decode_extent.buffered_units));
        // fc2 is a non-owning view of shared.rotation_gate, never double-charged; output omitted.
        assert!(decode_allocs.iter().any(|a| a.id.ends_with(".view.fc2") && a.view.as_ref().is_some_and(|v| v.backing == "spark0.decode.shared.rotation_gate")));
        assert!(decode_allocs.iter().all(|a| !a.id.contains("output")));

        // Prefill phase (3 buffered units) has independent per-slot status/staging.
        let prefill_extent = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 2752,
            compiled: 2752,
            staging_rows: 2752,
            buffered_units: 3,
        };
        let prefill_manifests = [1, 16, 80, 128, 256, 1024, 2048, 2752].map(make_manifest);
        let prefill_bytes = grouped_exl3_owner_bytes(&prefill_manifests, prefill_extent)?;
        let prefill_allocs = grouped_exl3_allocations(
            "spark0.prefill", &prefill_manifests, prefill_extent, dev_loc, pin_loc,
            cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
        )?;
        let prefill_dev: u64 = prefill_allocs.iter().filter(|a| a.view.is_none() && a.location == dev_loc).map(|a| a.bytes).sum();
        let prefill_pin: u64 = prefill_allocs.iter().filter(|a| a.view.is_none() && a.location == pin_loc).map(|a| a.bytes).sum();
        assert_eq!(prefill_dev, prefill_bytes.scratch + prefill_bytes.io);
        assert_eq!(prefill_pin, prefill_bytes.pinned_staging * u64::from(prefill_extent.buffered_units));

        // Missing fc2_dtype or empty buffers refused.
        let mut bad = decode_manifests.clone();
        bad[0].as_object_mut().unwrap().remove("fc2_dtype");
        assert!(grouped_exl3_owner_bytes(&bad, decode_extent).is_err());
        let mut empty_bufs = decode_manifests.clone();
        empty_bufs[0]["buffers"] = serde_json::json!({});
        assert!(grouped_exl3_owner_bytes(&empty_bufs, decode_extent).is_err());

        // Default spark_reserve_bytes_for_rows uses grouped census bytes on EXL3 TP6
        // and rank/mxfp4 bytes on EXL3 non-TP6 and MXFP4.
        let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).unwrap();
        let tp6_exl3 = spark_reserve_bytes_for_rows(true, 6, 3, 2752, 64)?.total()?;
        let execs_tp6 = spark_executions_for_rows(true, 3, 2752, 64)?;
        let grouped_total = execs_tp6
            .workspace_bytes(|extent| Ok::<_, anyhow::Error>(grouped_exl3_census_owner_bytes(6, extent)?.unwrap()))?
            .unwrap()
            .total()
            .unwrap();
        assert_eq!(tp6_exl3, runtime + grouped_total);
        let tp4_exl3 = spark_reserve_bytes_for_rows(true, 4, 3, 2752, 64)?.total()?;
        let rank_tp4_total = execs_tp6
            .workspace_bytes(|extent| owner_bytes(true, 4, extent))?
            .unwrap()
            .total()
            .unwrap();
        assert_eq!(tp4_exl3, runtime + rank_tp4_total);
        let tp6_mxfp4 = spark_reserve_bytes_for_rows(false, 6, 3, 2752, 64)?.total()?;
        assert!(tp6_mxfp4 > runtime);
        Ok(())
    }
}
