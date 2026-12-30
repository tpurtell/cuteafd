//! Qwen automatic KV admission after weights/PLE and exact expert ownership are established.
use super::EngineArgs;
use anyhow::{Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_qwen4::families::qwen4::Qwen4Config;
use cuteafd_loader_qwen4::serving_capacity::qwen_cache_geometry;

use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QwenAdmissionInputs;
use cuteafd_loader_placement::{placement::Baseline, placement::ResidentWeights, placement::RuntimeSample};
use cuteafd_loader_qwen4::placement::families::qwen4;

pub(super) fn single_weights(args: &EngineArgs, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    cfg: &Qwen4Config, layers: usize, mtp: bool) -> Result<ResidentWeights> {
    use cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation;
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut weights = qwen4::single_owner_weights(checkpoint, cfg, layers, mtp,
        Qwen4Representation { fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head },
        args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Host)?;
    if let Some(encoder) = &args.serving_encoder {
        if matches!(encoder.kind, EncoderKind::Rtx { gpu: 0 }) {
            weights = weights.checked_add(ResidentWeights(encoder.weights))?;
        }
    } else if let Some((gpu, media)) = args.planner_media_weights {
        if gpu == args.device { weights = weights.checked_add(media)?; }
        else { media.check(0, crate::shared::memory::budget::resident_weight_limit())?; }
    }
    weights.check(0, crate::shared::memory::budget::resident_weight_limit())?;
    Ok(weights)
}

pub(super) fn loaded_media_weights(devices: &[i32], media: Option<(i32, ResidentWeights)>)
    -> Result<Option<cuteafd_loader_placement::placement::Demand>> {
    let Some((gpu, weights)) = media else { return Ok(None) };
    let Some(rank) = devices.iter().position(|&device| device == gpu) else {
        weights.check(0, crate::shared::memory::budget::resident_weight_limit())?;
        return Ok(None);
    };
    Ok(Some(cuteafd_loader_placement::placement::Demand::new(u8::try_from(rank)?,
        cuteafd_core::memory_layout::Category::Weights, "loaded vision weights", 0,
        cuteafd_core::memory_layout::Basis::Exact).with_resident_weights(weights)))
}

pub(super) fn spark_model(backend: cuteafd_loader_plan::plan::spark_executions::SparkBackend,
    rows: usize, waves: u64, decode_rows: usize, bf16: bool) -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    family_spark_model("qwen4", &backend.exports(), rows, waves, decode_rows, bf16)
}

/// Qwen4 MoE Spark ranks: BF16 rows in (the rank reply is the BF16 combined sum), owners
/// over the descriptor's linked program capacities. There is no catalog backend.
pub(super) fn moe_spark_model(rows: usize, waves: u64, decode_rows: usize)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    use cuteafd_loader_plan::plan::family::Family;
    let capacities = cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE.prefill_limits().capacities;
    family_spark_model("qwen4_moe", capacities, rows, waves, decode_rows, true)
}

/// Qwen4 MoE MC EXL3 Spark ranks (#614): BF16 rows in, owners over the EXL3 backend's
/// `exports` at the coordinator's bound capacity `rows`.
pub(super) fn moe_exl3_spark_model(exports: &[u32], rows: usize, waves: u64, decode_rows: usize)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    family_spark_model("qwen4_moe", exports, rows, waves, decode_rows, true)
}

fn family_spark_model(family: &str, exports: &[u32], rows: usize, waves: u64, decode_rows: usize, bf16: bool)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    let capacity = u32::try_from(rows)?;
    let ingress = if bf16 { cuteafd_core::SparkIngress::Bf16 }
        else { cuteafd_core::SparkIngress::Fp8K32 };
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(family, exports,
        Some(u32::try_from(decode_rows)?), rows as u64, waves)?;
    cuteafd_transport::worker_selection::ModelAdmission::new(
        vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity, ingress, partial_reply_bytes: None }],
        crate::shared::placement::spark_rings(64 << 20)?, executions)
}

/// The shared admission inputs (`serving_capacity::qwen_graphs::qwen_admission`) at serve's arguments.
#[allow(clippy::too_many_arguments)]
pub(super) fn inputs<'a>(args: &EngineArgs, cfg: &'a Qwen4Config, layers: usize, mtp: bool, heads: bool,
    manifest: Option<&'a serde_json::Value>, ple: Option<(u64, bool)>, future_expert_bytes: u64) -> Result<QwenAdmissionInputs<'a>> {
    let decode_rows = args.resolved_decode_rows(args.slots.max(1) as u64)?;
    // One mark over every owner: whole layers' halves add up to one whole mark; the head split's also repeat the index tails.
    let [_, stride] = cuteafd_loader_qwen4::serving_capacity::qwen_prefix_strides(cfg, layers, mtp, args.kv_format, decode_rows, heads)?;
    let shape = args.resolved_prefill()?;
    let marks = stride.checked_mul(args.planned_mark_slots(stride)?).context("Qwen prefix mark arena extent overflow")?;
    Ok(QwenAdmissionInputs { prefill_shape: args.prefill_shape()?, cfg, layers, mtp, kv_format: args.kv_format, manifest, prefill_rows: shape.span_rows,
        slots: args.slots as u64, mark_bytes: marks, ple, future_expert_bytes,
        headroom: cuteafd_loader_placement::placement::reserve::gpu("qwen4"), decode_rows })
}

pub(super) use cuteafd_loader_qwen4::families::qwen4::StepTableBytes;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct HostWorkspaceBytes {
    pub staging: u64,
    pub uploads: cuteafd_loader_io::shared::token_table::UploadShape,
    pub logits: u64,
}

impl HostWorkspaceBytes {
    #[allow(clippy::too_many_arguments)]
    pub fn new(cfg: &Qwen4Config, rows: usize, decode: bool, pages: usize, pool_pages: usize,
        units: usize, spark: bool, mtp: bool, ple_ids: bool, logits: usize, packed_decode_tables: bool) -> Result<Self> {
        use anyhow::Context;
        let uploads = cuteafd_loader_qwen4::families::qwen4::upload_shape(rows, decode, pages, pool_pages,
            cfg.ple_rows(), cfg.layers, units, spark, mtp, ple_ids, packed_decode_tables)?;
        Ok(Self { staging: uploads.capacity_bytes()? as u64, uploads,
            logits: logits.checked_mul(cfg.vocab_size).and_then(|n| n.checked_mul(4))
                .context("Qwen pinned logits overflow")? as u64 })
    }
    pub fn mtp(cfg: &Qwen4Config, rows: usize, pages: usize, pools: usize, calls: usize) -> Result<Self> {
        use anyhow::Context;
        let uploads = cuteafd_loader_qwen4::families::qwen4::mtp_upload_shape(rows, pages, pools, calls)?;
        Ok(Self { staging: uploads.capacity_bytes()? as u64, uploads,
            logits: cfg.vocab_size.checked_mul(4).context("Qwen MTP pinned logits overflow")? as u64 })
    }

}

/// Exact resident prefix, independently retired MTP and physical placement.
pub(super) struct ExpertAdmission {
    pub placement: cuteafd_loader_placement::placement::Placement,
    pub candidate: Option<qwen4::ExpertCandidate>,
    /// Contiguous onboarded target layer prefix for Qwen4 MoE (which has no dense `ExpertCandidate`).
    pub moe_layers: Option<Vec<usize>>,
    /// Solved coordinator routed-expert budgets (target and optional Whole rank-0 MTP)
    /// extracted directly from `QwenMoe::execution(&solved)` for fail-closed verification.
    pub moe_experts: Option<cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::AdmittedMoeExperts>,
    /// Priced Spark-side EXL3 owners extracted fail-closed from `QwenMoe::execution(&solved)`
    /// for 1-to-1 reconciliation against `SparkAdmission` and live `ModelAdmissionResponse` (#691).
    pub exl3_spark: Option<Vec<cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::AdmittedSparkExl3>>,
    /// Probed Spark worker session IDs (`0..sparks`) bound into `WorkerSelection`
    /// so a restarted or swapped Spark worker between pre-weight probe and weight load fails closed.
    pub spark_sessions: Option<Vec<u64>>,
    pub draft_budget: usize,
    pub host_headroom: u64,
}
impl ExpertAdmission {
    pub fn admitted_layers(&self) -> &[usize] {
        if let Some(layers) = &self.moe_layers {
            layers.as_slice()
        } else {
            self.candidate.as_ref().map_or(&[][..], |candidate| candidate.layers.as_slice())
        }
    }

    pub fn validate_layers(&self, actual: &[usize]) -> Result<()> {
        anyhow::ensure!(self.admitted_layers() == actual,
            "Qwen runtime expert IDs differ from pre-upload admission");
        Ok(())
    }
}

/// Solve from the pre-weight inventory. Header/package queries below must not
/// allocate target, table, expert or KV storage.
#[allow(clippy::too_many_arguments)]
pub(super) fn preallocate(library: &NativeLibrary, args: &EngineArgs,
    local_fallback_args: Option<EngineArgs>,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint, cfg: &Qwen4Config,
    catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>, layers: usize, mtp: bool,
    manifest: Option<&serde_json::Value>, context: cuteafd_loader_placement::placement::planner::Context,
    inventory: &crate::shared::inventory::RuntimeInventory,
    mut plan_spark_kv: impl FnMut(&EngineArgs, &cuteafd_loader_placement::placement::Placement)
        -> Result<(Option<cuteafd_core::remote_arena::SparkKvTierPlan>, u64)>)
    -> Result<(EngineArgs, usize, qwen4::QwenHost, ExpertAdmission, Option<cuteafd_core::remote_arena::SparkKvTierPlan>, u64)> {
    use anyhow::{ensure, Context};
    use cuteafd_core::memory_layout::{Basis, Category};
    use cuteafd_loader_qwen4::{families::qwen4::resident::Qwen4Representation, families::qwen4::weight_layout};
    use cuteafd_loader_placement::placement::Demand;
    ensure!(args.shared_only || args.expert_window.is_none(),
        "Qwen placement requires resident experts; diagnostic expert paging is not admitted");
    let selected = Qwen4Representation { fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head };
    let embedding = if args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu {
        weight_layout::embedding_table_bytes(checkpoint)? } else { 0 };
    let arenas = weight_layout::coordinator_arenas(checkpoint, cfg, &vec![0; layers], 1,
        mtp, selected, embedding)?.into_iter().map(|(_, layout)| layout).collect::<Vec<_>>();
    let resident = cuteafd_loader_qwen4::families::qwen4::resident::checkpoint_resident_bytes(
        checkpoint, cfg, layers, mtp, selected)?;
    let ple = checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
        .map(|t| (resident.ple_row_bytes, t.meta.dtype == cuteafd_core::DType::F8E4M3));
    let host_embedding = if embedding == 0 { weight_layout::embedding_table_bytes(checkpoint)? as u64 } else { 0 };
    let sample = inventory.gpus.first().context("Qwen pre-weight sample")?;
    let code = if catalog.is_some_and(|catalog| catalog.exl3().is_some()) { "exl3" }
        else if catalog.is_some() { "fp8" } else { "none" };
    let pending = crate::shared::inventory::pending_code(library, args.device, 0, false, "qwen4", code,
        &manifest.map(|m| cuteafd_loader_placement::placement::ProgramSet::from_manifest(m, &["qwen4"]))
            .unwrap_or_else(|| cuteafd_loader_placement::placement::ProgramSet::from_names(&["qwen4"], [])))?;
    let peer_list: Vec<String> = args.peers.as_deref().unwrap_or("").split(',')
        .filter(|p| !p.is_empty()).map(str::to_owned).collect();
    let spark_caps = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_physical_bytes(
        &peer_list, peer_list.len())?;

    struct Candidate {
        sparks: usize,
        placement: cuteafd_loader_placement::placement::Placement,
        solved: cuteafd_loader_placement::placement::planner::ResolvedPlan,
        host: qwen4::QwenHost,
        expert_arenas: Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
        selected: Option<qwen4::ExpertCandidate>,
        draft_budget: usize,
    }
    let solve_candidate = |cand: &EngineArgs, spark_kv_units: Option<u64>| -> Result<Candidate> {
        let decode_rows = cand.resolved_decode_rows(cand.slots.max(1) as u64)?;
        let rows = cand.prefill_wave_rows().max(decode_rows);
        let sparks = cand.peers.as_ref().map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
        let mut experts = if cand.shared_only || catalog.is_none() { None }
            else { Some(qwen4::QwenExperts::read(catalog.unwrap(), &cand.native_lib, layers, 1, cuteafd_loader_placement::placement::AttentionPlacement::Layers, rows as u64)?) };
        let mut future = Vec::new();
        if cand.fp8_decode {
            future.push(Demand::new(0, Category::Staging, "FP8 projection load staging",
                cuteafd_loader_placement::shared::dense_read::STEP_BYTES as u64, Basis::Exact));
        }
        let draft = if mtp && !cand.shared_only {
            qwen4::dual_draft_demands(catalog.context("Qwen MTP expert catalog")?, &cand.native_lib, rows as u64)?
        } else { Vec::new() };
        let draft_budget = usize::try_from(draft.iter().map(|demand| demand.bytes).sum::<u64>())?;
        let mut draft_arenas = Vec::new();
        if mtp && catalog.is_some_and(|catalog| catalog.exl3().is_some()) && experts.is_some() {
            let (arena, shared) = experts.as_mut().unwrap().serial_draft(catalog.unwrap(), cand.device)?;
            draft_arenas.push(arena);
            future.extend(shared);
        } else { future.extend(draft); }
        if let Some(experts) = &mut experts { experts.remap_devices(&[cand.device])?; }
        let cand_spark_caps = &spark_caps[..sparks.min(spark_caps.len())];
        let host = host_owners(cand, cfg, layers, mtp, 1, false, sparks,
            checkpoint.spark_input_is_bf16(), ple.map(|p| p.0), host_embedding,
            cand_spark_caps, spark_kv_units)?;
        let admission = inputs(cand, cfg, layers, mtp, false, manifest, ple, 0)?;
        let mut placed_inputs = placement_inputs(cand, admission, sparks, (sample.free_bytes, sample.total_bytes), pending, context, host);
        placed_inputs.experts = experts;
        placed_inputs.onboard = cand.onboard.map(|setting| setting.resolve(layers)).unwrap_or_default();
        placed_inputs.arenas = arenas.clone();
        placed_inputs.expert_arenas = draft_arenas;
        placed_inputs.preallocation = true;
        placed_inputs.future = future;
        // Two-phase local RTX vision: when `serving_encoder` names a coordinator GPU,
        // price its exact weights, scratch, BLAS handle, and host media cache once
        // through `QwenEncoders` before `ReadyVision::load` allocates CUDA memory.
        if let Some(encoder) = cand.serving_encoder.as_ref()
            .filter(|enc| matches!(enc.kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { .. }))
        {
            placed_inputs.encoders = cuteafd_loader_qwen4::placement::families::qwen4::encoder::QwenEncoders {
                candidates: vec![encoder.clone()],
                media_cache: cand.planner_media_cache_bytes,
                spark_budgets: Vec::new(),
            };
            placed_inputs.loaded_weights = ResidentWeights::default();
        } else {
            placed_inputs.loaded_weights = cand.planner_media_weights.filter(|(gpu, _)| *gpu == cand.device)
                .map_or(ResidentWeights::default(), |(_, bytes)| bytes);
        }
        let (placement, solved) = qwen4::admitted_with_dmabuf(&placed_inputs, cand.kv_tier_mode().uses_spark())?;
        let selected = placed_inputs.experts.as_ref()
            .map(|experts| experts.selected(&solved.decisions.onboard_layers[0]).cloned())
            .transpose()?;
        Ok(Candidate {
            sparks,
            placement,
            solved,
            host: placed_inputs.host,
            expert_arenas: placed_inputs.expert_arenas,
            selected,
            draft_budget,
        })
    };
    let (chosen_args, mut chosen) = super::admit_qwen_with_local_fallback(
        args.clone(),
        local_fallback_args,
        &spark_caps,
        |cand| solve_candidate(cand, None),
        |cand| &cand.solved,
    )?;
    let (mut spark_kv_plan, mut spark_kv_deduct) = plan_spark_kv(&chosen_args, &chosen.placement)?;
    if chosen_args.kv_tier_mode().uses_spark() {
        let chosen_spark_caps = &spark_caps[..chosen.sparks.min(spark_caps.len())];
        let mut converged = false;
        for pass in 0..=3 {
            let units = spark_kv_plan
                .as_ref()
                .context("Qwen4 Spark KV-tier admission missing Spark vault plan")?
                .runtime_capacity_units()?;
            let refined_host = host_owners(
                &chosen_args,
                cfg,
                layers,
                mtp,
                1,
                false,
                chosen.sparks,
                checkpoint.spark_input_is_bf16(),
                ple.map(|p| p.0),
                host_embedding,
                chosen_spark_caps,
                Some(units),
            )?;
            if refined_host.kv_tier_host == chosen.host.kv_tier_host {
                converged = true;
                break;
            }
            if pass == 3 {
                break;
            }
            chosen = solve_candidate(&chosen_args, Some(units))?;
            let (next_plan, next_deduct) = plan_spark_kv(&chosen_args, &chosen.placement)?;
            spark_kv_plan = next_plan;
            spark_kv_deduct = next_deduct;
        }
        ensure!(
            converged,
            "Qwen4 KV_TIER={} host vault admission failed to converge within 3 refinement passes",
            chosen_args.kv_tier_mode().label()
        );
    }

    let (placement, solved, sparks) = (chosen.placement, chosen.solved, chosen.sparks);
    cuteafd_loader_placement::placement::reserve::log_plan(&solved, "qwen4");
    if mtp {
        use cuteafd_loader_qwen4::serving_capacity::qwen_cache_geometry;
        let full = qwen_cache_geometry(cfg, layers, true, chosen_args.kv_format)?.ranks[0];
        let target = qwen_cache_geometry(cfg, layers, false, chosen_args.kv_format)?.ranks[0];
        let pending = (full.active_state_per_sequence_bytes - target.active_state_per_sequence_bytes)
            .checked_mul(chosen_args.slots as u64).context("Qwen MTP pending charge overflow")?;
        let mut report = mtp_report(&[chosen_args.device], &solved, &chosen.expert_arenas)?;
        report.arena_bytes[0] = report.arena_bytes[0].checked_add(pending).context("Qwen MTP report overflow")?;
        crate::shared::draft::report::publish(report);
    }
    publish_reconciliation(&chosen_args, &inventory.gpus, &solved, sparks)?;
    cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();
    tracing::info!(pool_tokens = placement.pool_tokens,
        ledger = %serde_json::to_string(&cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&solved))?,
        "Qwen shared solver admission before allocation");
    let pool = usize::try_from(placement.pool_tokens)?;
    let host_headroom = super::engram::host_headroom_from_solved(&solved);
    Ok((chosen_args, pool, chosen.host,
        ExpertAdmission { placement, candidate: chosen.selected, moe_layers: None, moe_experts: None, exl3_spark: None, spark_sessions: None, draft_budget: chosen.draft_budget, host_headroom },
        spark_kv_plan, spark_kv_deduct))
}

/// MTP owns a whole draft on the entry GPU even when the target is split.
/// returns before sampling without `memory_reconciliation_provenance`, so
/// `/v1/stats` would report no `delta_vs_measured` or `graph_reserve_slack`
/// for the family. Identity only: hashes of the native library and program
/// manifest, the served layout, and one inventory sample per physical GPU in
/// rank order (the capture indexes `devices` by the `rtxN` owner row).
pub(super) fn mtp_report(devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    expert_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout]) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    report::from_plan(Kind::Mtp, Placement::Whole, 0, devices, plan, |owner|
        matches!(owner.id.as_str(), "qwen.records.mtp" | "qwen.owner0.mtp.records" | "qwen.owner0.mtp.pending")
            || owner.group.starts_with("MTP ") || owner.group == "prefill MTP step"
            || expert_arenas.iter().any(|arena| arena.id() == owner.id))
}

/// Qwen4 MoE native MTP drafter projection over `QwenMoe` solved owners:
/// always `Placement::Whole` on lead rank 0 (both 1-RTX and 2-RTX, matching
/// `MtpExperts::Whole` on rank 0 in `hybrid.rs`), failing closed if any
/// non-zero coordinator rank or Spark rank carries an MTP allocation.
pub(super) fn moe_mtp_report(
    devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    use cuteafd_loader_placement::{placement::planner::Device as PlanDevice, placement::planner::Location};
    let is_mtp = |owner: &cuteafd_loader_placement::placement::planner::Allocation| {
        owner.id == "qwen4/mtp/rank0"
            || (owner.id.starts_with("qwen4moe.rtx") && owner.id.contains(".mtp."))
            || ((owner.id.starts_with("qwen4moe:fp8.") || owner.id.starts_with("qwen4moe:exl3."))
                && (owner.id.contains(".mtp.") || owner.id.ends_with(".mtp")))
            || (owner.id.starts_with("experts.exl3.") && owner.category == cuteafd_core::memory_layout::Category::Drafter)
            || owner.group.starts_with("MTP ")
    };
    for owner in plan.facts.allocations.iter().filter(|owner| owner.view.is_none() && is_mtp(owner)) {
        anyhow::ensure!(
            !matches!(owner.location, Location { device: PlanDevice::Coordinator(rank), .. } if rank != 0)
                && !matches!(owner.location.device, PlanDevice::Spark(_)),
            "Qwen4 MoE native MTP owner {} must stay Whole on rank 0, found {:?}",
            owner.id,
            owner.location
        );
    }
    report::from_plan(Kind::Mtp, Placement::Whole, 0, devices, plan, is_mtp)
}

/// Qwen4 MoE external DFlash2 drafter projection over `QwenMoe` solved owners:
/// always `Placement::Whole` on lead rank 0 (both 1-RTX and 2-RTX, beside the
/// target embedding and head).
pub(super) fn moe_dflash_report(
    devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    report::admitted(Kind::Dflash2, Placement::Whole, 0, devices, plan)
}

/// Project the admitted Qwen4 MoE drafter (`MTP` or external `DFlash2`) for publication.
pub(super) fn moe_drafter_report(
    mtp: bool,
    dflash: bool,
    devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<Option<crate::shared::draft::report::DrafterLayout>> {
    if mtp {
        Ok(Some(moe_mtp_report(devices, plan)?))
    } else if dflash {
        Ok(Some(moe_dflash_report(devices, plan)?))
    } else {
        Ok(None)
    }
}

/// Both FITQ drafters live whole on the entry rank. Native MTP has named owners
/// across weights, workspace, KV and runtime, including its own backing tails.
/// DFlash2 uses the Drafter category and needs its share of the pooled tails.
pub(super) fn fitq2_drafter_report(
    devices: &[i32],
    memory_layout: &cuteafd_core::memory_layout::MemoryLayout,
    draft: cuteafd_loader_qwen4::families::qwen4::fitq2::Fitq2DraftAdmission<'_>,
    core_charges: &cuteafd_loader_qwen4::families::qwen4::core_admission::CoreCharges,
) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{DrafterLayout, Kind, Placement, Rank};
    use anyhow::ensure;
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    use cuteafd_loader_placement::placement::planner::{
        independent_backing_slack, CoordinatorDevices,
    };
    use cuteafd_loader_qwen4::families::qwen4::fitq2::Fitq2DraftAdmission;

    let physical = CoordinatorDevices::new(devices)?;
    let lead_rank = Rank::CudaRank(physical.physical_device(0)?);
    let mut rank0_bytes = None;
    for dev in &memory_layout.devices {
        let drafter_sum = dev
            .items
            .iter()
            .filter(|item| match draft {
                Fitq2DraftAdmission::NativeMtp(_) => item.group.starts_with("MTP "),
                Fitq2DraftAdmission::ExternalDflash(_) => item.category == Category::Drafter,
            })
            .try_fold(0u64, |sum, item| {
                sum.checked_add(item.bytes)
                    .context("FITQ 2.0 drafter layout item bytes overflow")
            })?;
        if dev.kind == DeviceKind::Rtx && dev.index == 0 {
            rank0_bytes = Some(drafter_sum);
        } else {
            ensure!(
                drafter_sum == 0,
                "Qwen4 MoE FITQ 2.0 drafter must stay Whole on RTX rank 0, found {} bytes on {}",
                drafter_sum,
                dev.name()
            );
        }
    }
    let admitted_bytes = rank0_bytes
        .context("Qwen4 MoE FITQ 2.0 solved memory layout missing RTX rank 0")?;
    let (kind, total) = match draft {
        Fitq2DraftAdmission::NativeMtp(_) => {
            ensure!(admitted_bytes > 0, "FITQ 2.0 layout missing native MTP owners");
            (Kind::Mtp, admitted_bytes)
        }
        Fitq2DraftAdmission::ExternalDflash(drafter) => {
            let mut requests: Vec<u64> = core_charges.draft_requests()?.into_iter()
                .map(|(_, bytes)| bytes).collect();
            for (_, _, owner_reqs) in drafter.owners() {
                requests.extend(owner_reqs);
            }
            let expected_bytes = requests.iter().try_fold(0u64, |sum, &b| {
                sum.checked_add(b).context("FITQ 2.0 DFlash2 expected bytes overflow")
            })?;
            ensure!(
                admitted_bytes == expected_bytes,
                "Qwen4 MoE FITQ 2.0 rank 0 DFlash2 items ({admitted_bytes} B) differ from admitted \
                 MoeDrafter + draft_head total ({expected_bytes} B)"
            );
            let total = admitted_bytes.checked_add(independent_backing_slack(requests)?)
                .context("FITQ 2.0 DFlash2 report bytes overflow")?;
            (Kind::Dflash2, total)
        }
    };
    Ok(DrafterLayout {
        kind,
        placement: Some(Placement::Whole),
        ranks: vec![lead_rank],
        lead: Some(lead_rank),
        arena_bytes: vec![total],
        gpu_uuids: Default::default(),
    })
}

/// Publish the admission identity the shared Ready and first-request memory
/// reconciliation reads (`shared::memory_report::reconcile`).
pub(super) fn publish_reconciliation(args: &EngineArgs, devices: &[RuntimeSample],
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan, spark_world: usize) -> Result<()> {
    publish_reconciliation_for_family("qwen4", args, devices, solved, spark_world)
}

pub(super) fn publish_reconciliation_for_family(family: &str, args: &EngineArgs, devices: &[RuntimeSample],
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan, spark_world: usize) -> Result<()> {
    publish_reconciliation_inner(
        family,
        args,
        devices,
        solved,
        spark_world,
        (spark_world == 0).then_some(&[][..]),
        (spark_world == 0).then_some(&[][..]),
        args.serving_encoder.as_ref(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn publish_reconciliation_for_family_with_witness(
    family: &str,
    args: &EngineArgs,
    devices: &[RuntimeSample],
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    spark_world: usize,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: &[crate::shared::placement::preweight::PreweightRankWitness],
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<()> {
    publish_reconciliation_inner(
        family,
        args,
        devices,
        solved,
        spark_world,
        bound_spark_sessions,
        Some(spark_preweight),
        serving_encoder,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_reconciliation_provenance_for_shape(
    family: &str,
    args: &EngineArgs,
    devices: &[RuntimeSample],
    prefill: cuteafd_loader_placement::placement::planner::PrefillShape,
    onboard_layers: &[Vec<usize>],
    spark_world: usize,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: Option<&[crate::shared::placement::preweight::PreweightRankWitness]>,
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    let hash = |path: &std::path::Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    let layout = format!("snapshot/{}; context/{}; slots/{}; kv/{:?}; prefill/{}x{} rows",
        args.snapshot.display(), args.max_context, args.slots, args.kv_format,
        prefill.rows, prefill.waves);
    Ok(reconciliation_provenance_for_family(
        family, cuteafd_core::build_identity().commit(), cuteafd_core::build_identity().dirty(), crate::shared::BUILD_TOOLCHAIN,
        &hash(&args.native_lib)?, &hash(&args.manifest)?, &layout, devices, spark_world,
        onboard_layers, prefill,
        bound_spark_sessions, spark_preweight, serving_encoder,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_reconciliation_provenance(
    family: &str,
    args: &EngineArgs,
    devices: &[RuntimeSample],
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    spark_world: usize,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: Option<&[crate::shared::placement::preweight::PreweightRankWitness]>,
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<serde_json::Value> {
    build_reconciliation_provenance_for_shape(
        family,
        args,
        devices,
        solved.decisions.prefill,
        &solved.decisions.onboard_layers,
        spark_world,
        bound_spark_sessions,
        spark_preweight,
        serving_encoder,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_allocating_reconciliation_inputs(
    family: &str,
    args: &EngineArgs,
    devices: &[RuntimeSample],
    memory_layout: &cuteafd_core::memory_layout::MemoryLayout,
    policy: &cuteafd_core::memory_policy::MemoryPolicy,
    context_tokens: usize,
    prefill: cuteafd_loader_placement::placement::planner::PrefillShape,
    onboard_layers: &[Vec<usize>],
    spark_world: usize,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: &[crate::shared::placement::preweight::PreweightRankWitness],
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<serde_json::Value> {
    use anyhow::ensure;
    use cuteafd_core::memory_layout::DeviceKind as LayoutDeviceKind;

    let rtx_count = memory_layout
        .devices
        .iter()
        .filter(|d| d.kind == LayoutDeviceKind::Rtx)
        .count();
    let spark_count = memory_layout
        .devices
        .iter()
        .filter(|d| d.kind == LayoutDeviceKind::Spark)
        .count();
    ensure!(
        rtx_count == devices.len(),
        "{family} allocating reconciliation RTX layout count ({rtx_count}) differs from preweight samples ({})",
        devices.len()
    );
    ensure!(
        spark_count == spark_world && spark_preweight.len() == spark_world,
        "{family} allocating reconciliation Spark count ({spark_count}) / witness count ({}) differs from spark_world ({spark_world})",
        spark_preweight.len()
    );
    ensure!(
        if spark_world > 0 {
            bound_spark_sessions.is_some_and(|sessions| sessions.len() == spark_world)
        } else {
            bound_spark_sessions.is_none_or(|sessions| sessions.is_empty())
        },
        "{family} allocating reconciliation bound_spark_sessions disagrees with spark_world ({spark_world})"
    );

    let provenance = build_reconciliation_provenance_for_shape(
        family,
        args,
        devices,
        prefill,
        onboard_layers,
        spark_world,
        bound_spark_sessions,
        Some(spark_preweight),
        serving_encoder,
    )?;
    let mut inputs = crate::shared::memory_report::allocating_layout_inputs(
        &memory_layout.devices,
        provenance,
        policy,
    );
    for device in &memory_layout.devices {
        let key = format!("device.{}", device.name());
        let other = &inputs[&key]["other_bytes"];
        ensure!(
            other.as_u64() == Some(0),
            "{family} {} requires other_bytes == 0, got {other}",
            device.name()
        );
    }
    let pool_tokens = memory_layout.pool_tokens;
    let page_rows = super::engine::PAGE_ROWS as u64;
    inputs["family"] = serde_json::json!(family);
    inputs["context_tokens"] = serde_json::json!(context_tokens);
    inputs["pool_tokens"] = serde_json::json!(pool_tokens);
    inputs["kv_geometry"] = serde_json::json!({
        "pages": pool_tokens.checked_div(page_rows),
        "tokens_per_page": page_rows,
        "capacity_tokens": pool_tokens,
        "status": "admitted allocating fit geometry; live occupancy not captured",
    });
    inputs["graph_node_padding"] = serde_json::json!({
        "value": policy.graph_node_padding,
        "source": "GRAPH_NODE_PADDING percentage/bytes per node; independent of GPU_RESERVE",
    });
    inputs["memory_padding"] = serde_json::json!({
        "bytes_per_gpu": policy.release_padding(),
        "source": if policy.gpu_reserve.is_some() {
            "GPU_RESERVE override"
        } else if policy.memory_padding.is_some() {
            "MEMORY_PADDING / --memory-padding"
        } else {
            "cuteafd-core::memory_policy::DEFAULT_MEMORY_PADDING"
        },
    });
    inputs["prefill_rows"] = serde_json::json!(prefill.rows);
    inputs["prefill_waves"] = serde_json::json!(prefill.waves);
    inputs["prefill_span_rows"] = serde_json::json!(prefill.rows.saturating_mul(prefill.waves));
    inputs["onboard_layers"] = serde_json::json!(onboard_layers);
    Ok(inputs)
}

/// Publish the allocating-layout admission owners, dashboard plan, KV geometry, and
/// `memory_reconciliation_provenance` (including Spark pre-weight witnesses and bound
/// sessions when present) for routes whose allocating [`MemoryLayout`] already owns
/// every charged device item (such as Qwen4 MoE native FITQ 2.0).
#[allow(clippy::too_many_arguments)]
pub(super) fn publish_allocating_reconciliation_for_family_with_witness(
    family: &str,
    args: &EngineArgs,
    devices: &[RuntimeSample],
    memory_layout: &cuteafd_core::memory_layout::MemoryLayout,
    policy: &cuteafd_core::memory_policy::MemoryPolicy,
    context_tokens: usize,
    prefill: cuteafd_loader_placement::placement::planner::PrefillShape,
    onboard_layers: &[Vec<usize>],
    spark_world: usize,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: &[crate::shared::placement::preweight::PreweightRankWitness],
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<()> {
    let inputs = build_allocating_reconciliation_inputs(
        family,
        args,
        devices,
        memory_layout,
        policy,
        context_tokens,
        prefill,
        onboard_layers,
        spark_world,
        bound_spark_sessions,
        spark_preweight,
        serving_encoder,
    )?;
    if let Ok(kv) = policy.kv(context_tokens as u64) {
        let pool = cuteafd_core::memory_policy::PoolBreakdown {
            kv,
            pool_tokens: memory_layout.pool_tokens,
        };
        for device in &memory_layout.devices {
            let key = format!("device.{}", device.name());
            if let Ok(breakdown) = serde_json::from_value::<cuteafd_core::memory_policy::DeviceBreakdown>(
                inputs[&key].clone(),
            ) {
                let line = cuteafd_core::memory_policy::render_line(&breakdown, &pool);
                tracing::info!(
                    target: "cuteafd::memory_policy",
                    "{line}; GRAPH_NODE_PADDING {} (included in graph owner)",
                    policy.graph_node_padding
                );
            }
        }
    }
    cuteafd_ffi::memory_ledger::fault::set_inputs(inputs);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn publish_reconciliation_inner(
    family: &str,
    args: &EngineArgs,
    devices: &[RuntimeSample],
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    spark_world: usize,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: Option<&[crate::shared::placement::preweight::PreweightRankWitness]>,
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<()> {
    let provenance = build_reconciliation_provenance(
        family, args, devices, solved, spark_world,
        bound_spark_sessions, spark_preweight, serving_encoder,
    )?;
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": provenance
    }));
    Ok(())
}

/// Split out so a CPU test checks the fields the shared capture reads.
#[cfg(test)]
fn reconciliation_provenance(source_commit: &str, source_dirty: &str, toolchain: &str,
    native_sha256: &str, programs_sha256: &str, layout: &str, devices: &[RuntimeSample],
    spark_world: usize, onboard_layers: &[Vec<usize>],
    prefill: cuteafd_loader_placement::placement::planner::PrefillShape) -> serde_json::Value {
    reconciliation_provenance_for_family("qwen4", source_commit, source_dirty, toolchain,
        native_sha256, programs_sha256, layout, devices, spark_world, onboard_layers, prefill,
        (spark_world == 0).then_some(&[][..]), (spark_world == 0).then_some(&[][..]), None)
}

#[allow(clippy::too_many_arguments)]
fn reconciliation_provenance_for_family(family: &str, source_commit: &str, source_dirty: &str, toolchain: &str,
    native_sha256: &str, programs_sha256: &str, layout: &str, devices: &[RuntimeSample],
    spark_world: usize, onboard_layers: &[Vec<usize>],
    prefill: cuteafd_loader_placement::placement::planner::PrefillShape,
    bound_spark_sessions: Option<&[u64]>,
    spark_preweight: Option<&[crate::shared::placement::preweight::PreweightRankWitness]>,
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "family": family, "source_commit": source_commit,
        "source_dirty": source_dirty, "toolchain": toolchain,
        "native_sha256": native_sha256, "programs_sha256": programs_sha256,
        "layout": layout, "devices": devices, "spark_world": spark_world,
        "onboard_layers": onboard_layers, "prefill": prefill,
        "bound_spark_sessions": bound_spark_sessions,
        "spark_preweight": spark_preweight,
        "serving_encoder": serving_encoder.map(|enc| serde_json::json!({
            "kind": &enc.kind,
            "spark_ranks": enc.spark_ranks(),
            "weights": enc.weights,
            "scratch": enc.scratch,
        })),
        "graph_basis": "per-device bounded cache; Basis::Bytes from each shape's traced capture bytes (#1627)"
    })
}

fn placement_inputs<'a>(args: &EngineArgs, admission: QwenAdmissionInputs<'a>, sparks: usize,
    (available, total): (u64, u64), pending: u64, context: cuteafd_loader_placement::placement::planner::Context,
    host: qwen4::QwenHost) -> qwen4::QwenInputs<'a> {
    qwen4::QwenInputs { decode_graphs: args.decode_graphs, target_pool: None,
        experts: None, onboard: cuteafd_loader_placement::placement::Onboard::Auto,        arenas: vec![], expert_arenas: vec![], preallocation: false, future: vec![],
        blas_head: crate::shared::target_head::TargetHead::configured().blas_head(!args.mtp_fp8_head),
        loaded_weights: Default::default(),
        resident_weight_limit: Some(crate::shared::memory::budget::resident_weight_limit()), spark_reply_format: cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false), context, admission, capacity_bytes: total,
        baseline: Baseline::Measured { free_bytes: available }, pending_code_bytes: pending,
        max_context: args.max_context as u64, requested_pool: (args.pool_tokens > 0).then_some(args.pool_tokens as u64),
        spark_ranks: sparks,
        host,
        // The launcher placed the tower; it loaded before this solve and its
        // device bytes are in the measured baseline.
        encoders: Default::default() }
}

/// Live coordinator host owners for one route, from the engine arguments and
/// the same formulas the offline plan uses, against one host sample that
/// credits this process's own anonymous memory (every host owner it already
/// holds is charged once by the recipe).
/// `heads`: Flash Next's head split (`ATTENTION_PLACEMENT=heads`), whose prefix snapshots hold both GPUs' halves.
#[allow(clippy::too_many_arguments)]
pub(super) fn host_owners(args: &EngineArgs, cfg: &Qwen4Config, layers: usize, mtp: bool, owners: usize, heads: bool,
    spark_ranks: usize, spark_bf16: bool, ple_row_bytes: Option<u64>, host_embedding: u64,
    spark_caps: &[u64], spark_kv_units: Option<u64>)
    -> Result<qwen4::QwenHost> {
    host_owners_with_memory(args, cfg, layers, mtp, owners, heads, spark_ranks, spark_bf16, ple_row_bytes,
        host_embedding, cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?,
        spark_caps, spark_kv_units)
}

#[allow(clippy::too_many_arguments)]
fn host_owners_with_memory(args: &EngineArgs, cfg: &Qwen4Config, layers: usize, mtp: bool, owners: usize, heads: bool,
    spark_ranks: usize, spark_bf16: bool, ple_row_bytes: Option<u64>, host_embedding: u64, memory: (u64, u64),
    spark_caps: &[u64], spark_kv_units: Option<u64>)
    -> Result<qwen4::QwenHost> {
    use qwen4::host::{HostMemory, PleHost, QwenHost, UploadInputs, mtp_pinned_logits_bytes, pinned_logits_bytes_rows, scoring_logits_bytes_rows};
    let decode_rows = args.resolved_decode_rows(args.slots.max(1) as u64)?;
    let (total, available) = memory;
    let shape = args.resolved_prefill()?;
    let unit_rows = shape.unit_rows.max(decode_rows as u64);
    let waves = shape.waves.max(1);
    let mapped = cfg.ple_layers.first().is_some_and(|&layer| layer < layers);
    let ple = match (mapped, ple_row_bytes) {
        (true, Some(row_bytes)) => Some(PleHost::new_with_decode_rows(cfg, unit_rows, waves, row_bytes, decode_rows)?),
        (true, None) => anyhow::bail!("Qwen mapped PLE layer without table headers"),
        (false, _) => None,
    };
    // Explicit --prefill-units enables per-layer uploads even for one local wave.
    // Match the engine's workspace selection for both staging and pinned logits.
    let unit_prefill = args.prefill_shape()?.is_some();
    let (bounds, mtp_upload) = UploadInputs { prefill_rows: usize::try_from(unit_rows)?,
        waves: usize::try_from(waves)?, spark: spark_ranks > 0, mtp: mtp && cfg.mtp_layers > 0, ple_ids: !mapped,
        packed_decode_tables: cuteafd_loader_qwen4::families::qwen4::packs_prefill(cfg.architecture, owners, spark_ranks > 0, mtp && cfg.mtp_layers > 0) }
        .bounds_for_unit_prefill(cfg, decode_rows, unit_prefill)?;
    let (prefix_quota, prefix_chunk, prefix_geometry) = match &args.planner_host_prefix {
        Some((prefix, concurrency)) if prefix.prefix_cache_entries != 0 && prefix.host_cache_bytes.enabled() => {
            let geom = if heads {
                qwen4::host::prefix_geometry_heads(cfg, layers, mtp, args.kv_format, decode_rows)?
            } else {
                qwen4::host::prefix_geometry(cfg, layers, mtp, args.kv_format)?
            };
            let (q, c) = qwen4::host::prefix_quota(
                geom,
                match prefix.host_cache_bytes {
                    crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
                    crate::shared::prefix::HostBudget::Auto => None,
                },
                args.max_context as u64,
                *concurrency as u64,
                total,
            )?;
            (q, c, Some(geom))
        }
        _ => (0, 0, None),
    };
    let kv_tier_host = if args.kv_tier_mode().is_enabled() && prefix_quota > 0 {
        if let (Some((prefix, concurrency)), Some(geom)) = (&args.planner_host_prefix, prefix_geometry) {
            let explicit_host_budget = matches!(
                prefix.host_cache_bytes,
                crate::shared::prefix::HostBudget::Bytes(_)
            );
            let entries = prefix.mark_rule_with_host(*concurrency, true).entries as u64;
            let plan_mode = args.kv_tier_mode().into_plan_mode();
            let planned = if let Some(units) = spark_kv_units {
                cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    plan_mode,
                    prefix_quota,
                    explicit_host_budget,
                    units,
                    geom,
                    entries,
                    Some(prefix.prefix_cache_min_tokens as u64),
                )?
            } else if !plan_mode.uses_spark() {
                cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    plan_mode,
                    prefix_quota,
                    explicit_host_budget,
                    0,
                    geom,
                    entries,
                    Some(prefix.prefix_cache_min_tokens as u64),
                )?
            } else {
                cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                    plan_mode,
                    prefix_quota,
                    explicit_host_budget,
                    spark_caps,
                    None,
                    geom,
                    entries,
                    Some(prefix.prefix_cache_min_tokens as u64),
                )?
            };
            Some(planned)
        } else {
            None
        }
    } else {
        None
    };
    let spark = if spark_ranks > 0 {
        let intake_rows = unit_rows.checked_mul(waves).context("Qwen Spark intake rows overflow")?;
        let geometry = cuteafd_core::ExpertGeometry { hidden: u32::try_from(cfg.hidden)?,
            experts: u32::try_from(cfg.experts)?, topk: u32::try_from(cfg.topk)?,
            intermediate: u32::try_from(cfg.moe_intermediate)?, layers: u32::try_from(cfg.layers)?,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped };
        cuteafd_loader_placement::serving_capacity::spark_host_transport(geometry,
            cuteafd_loader_plan::plan::layout::spark_endpoints("qwen4", 1), spark_ranks, false, spark_bf16,
            spark_bf16, unit_rows, intake_rows, waves, None)?
    } else { [0; 3] };
    Ok(QwenHost {
        memory: HostMemory { total, available },
        ple, uploads: vec![bounds; owners], mtp_upload,
        pinned_logits: pinned_logits_bytes_rows(owners, cfg.vocab_size as u64, decode_rows)?,
        mtp_pinned_logits: mtp_pinned_logits_bytes(unit_prefill, mtp && cfg.mtp_layers > 0, cfg.vocab_size as u64)?,
        scoring_logits: scoring_logits_bytes_rows(shape.span_rows, cfg.vocab_size as u64, decode_rows)?,
        prefix_quota, prefix_chunk, kv_tier_host,
        // When `QwenEncoders` prices a planned local RTX encoder, it owns `media_cache`
        // (`qwen.encoder.*.media`) directly so host media cache is never double-charged.
        loaded_media_cache: if args.serving_encoder.as_ref()
            .is_some_and(|enc| matches!(enc.kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { .. }))
        {
            0
        } else {
            args.planner_media_cache_bytes
        },
        host_embedding,
        table_reactor: cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(usize::from(mapped)) as u64,
        preloaded_tables: 0, spark,
    })
}

/// Static rank packages, selected before either device allocates experts. The
/// loader manifest plan and backend DSO ABI must agree on widths and bytes.
pub(super) struct DualExpertPlan {
    pub packages: [std::path::PathBuf; 2],
    pub costs: Vec<Option<cuteafd_loader_placement::placement::ExpertCost>>,
    pub workspace: [u64; 2],
    pub transport: Vec<cuteafd_loader_placement::placement::Demand>,
    pub wire: bool,
}

pub(super) fn dual_experts(args: &EngineArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    layers: usize) -> Result<DualExpertPlan> {
    use anyhow::{ensure, Context};
    use crate::shared::experts::rtx::{exl3::Exl3Tp2, fp8moe::Fp8MoeTp2};
    use cuteafd_loader_placement::formats::fp8_experts::Slicing;
    let decode_rows = args.resolved_decode_rows(args.slots.max(1) as u64)?;
    let rows = args.prefill_wave_rows().max(decode_rows);
    let costs = qwen4::dual_expert_costs(catalog, layers, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
    let wire = catalog.exl3().is_some();
    let (packages, backend_workspace) = if let Some(exl3) = catalog.exl3() {
        let name = exl3.package_name("qwen4");
        let root = args.native_lib.parent().unwrap_or(std::path::Path::new(".")).join("exl3").join(name);
        let packages = [0, 1].map(|rank| root.join(format!("rtx-tp2-rank{rank}")));
        let workspace = [Exl3Tp2::workspace_bytes_for(&packages[0], catalog.routed_experts().hidden, rows,
            crate::shared::experts::exl3::execution::Exl3Prefill::A16)?,
            Exl3Tp2::workspace_bytes_for(&packages[1], catalog.routed_experts().hidden, rows,
            crate::shared::experts::exl3::execution::Exl3Prefill::A16)?];
        (packages, workspace)
    } else {
        let tensors = catalog.fp8().context("Qwen dual experts need EXL3/FP8/NVFP4")?;
        let directory = args.fp8_package.clone().unwrap_or_else(||
            crate::shared::experts::fp8::package_directory(&args.native_lib, 2, tensors.format()));
        let plans = [Fp8MoeTp2::plan(tensors, &directory, &[tensors.shape().first_layer], 0, rows)?,
            Fp8MoeTp2::plan(tensors, &directory, &[tensors.shape().first_layer], 1, rows)?];
        for rank in 0..2 {
            ensure!(plans[rank].slicing == Slicing::Blocks(128),
                "Qwen dual experts require complete-H128 exact rank packages; padded TP2 is unsupported");
            for cost in costs.iter().flatten() {
                ensure!(cost.half[rank].resident == plans[rank].resident_layer_bytes as u64
                    && cost.half[rank].staging == plans[rank].staging_bytes as u64,
                    "Qwen TP2 header residency disagrees with backend rank {rank}");
            }
        }
        let workspace = plans.each_ref().map(|plan| plan.workspace_bytes);
        (plans.map(|plan| plan.directory), workspace)
    };
    let workspace = qwen4::dual_expert_workspace(catalog,
        packages.each_ref().map(|p| p.as_path()), rows as u64)?;
    for rank in 0..2 {
        ensure!(workspace[rank] == backend_workspace[rank] as u64,
            "Qwen TP2 manifest workspace disagrees with backend rank {rank}");
    }
    let shape = catalog.routed_experts();
    let transport = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(shape.hidden as u64, shape.topk as u64, rows as u64, wire)?.demands()?;
    Ok(DualExpertPlan { packages, costs, workspace, transport, wire })
}

/// Checkpoint-native whole-layer storage plus entry-owner operands, planned
/// before allocations. PLE follows its layer; draft experts remain separate.
pub(super) struct DualWeightPlan {
    pub resident: cuteafd_loader_qwen4::families::qwen4::resident::Qwen4CheckpointResident,
    /// The arenas `Qwen4Loader::with_arenas` allocates at this cut, from the
    /// same headers, owners and representation: charged once each by the solver.
    pub arenas: Vec<(usize, cuteafd_loader_placement::serving_capacity::WeightArenaLayout)>,
    pub fixed: Vec<cuteafd_loader_placement::placement::Demand>,
    pub layer_extra: Vec<Vec<cuteafd_loader_placement::placement::LayerExtraDemand>>,
}

pub(super) fn dual_weights(args: &EngineArgs, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    cfg: &Qwen4Config, layers: usize, mtp: bool, attention: cuteafd_loader_placement::placement::AttentionPlacement) -> Result<DualWeightPlan> {
    use cuteafd_loader_qwen4::{families::qwen4::resident::checkpoint_resident_bytes, families::qwen4::resident::Qwen4Representation, families::qwen4::weight_layout::dual_arenas, families::qwen4::weight_layout::embedding_table_bytes, families::qwen4::weight_layout::head_split_arenas};
    let selected = Qwen4Representation { fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head };
    let resident = checkpoint_resident_bytes(checkpoint, cfg, layers, mtp, selected)?;
    let embedding = if args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu {
        embedding_table_bytes(checkpoint)? } else { 0 };
    let arenas = if attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads {
        head_split_arenas(checkpoint, cfg, layers, mtp, selected, embedding)?
    } else { dual_arenas(checkpoint, cfg, &qwen4::dual_owners(layers), mtp, selected, embedding)? };
    let fixed = qwen4::dual_projection_load_staging(selected);
    let layer_extra = qwen4::dual_ple_demands(cfg, layers, &resident)?;
    Ok(DualWeightPlan { resident, arenas, fixed, layer_extra })
}

/// Header-only pinned staging of each dual owner's coordinator records: the
/// staged source rectangles the loader records on that GPU (FP8 projection
/// quantization in 128-row windows, the FP8 head and MTP on owner 0, BF16 to
/// FP32 widening), split by the same window rules, bounded by the same
/// `HostStaging::for_steps` the receiving rank applies, plus its job table.
/// The test compares this independent construction with the recorded ranks.
#[cfg(test)]
pub(super) fn dual_dense_staging(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, cfg: &Qwen4Config,
    owners: &[usize], mtp: bool, fp8_decode: bool, fp8_head: bool,
    media: &crate::shared::experts::rtx::dense::Records, devices: [i32; 2]) -> Result<[u64; 2]> {
    use anyhow::{ensure, Context};
    use cuteafd_core::DType;
    use crate::shared::experts::rtx::dense::{windows, windows_with_tail, HostStaging, Rect};
    use cuteafd_loader_qwen4::families::qwen4::Qwen4Attention;
    use super::weights::PREFIX;
    let tensor = |name: &str| checkpoint.tensors.iter().find(|t| t.meta.name == name)
        .with_context(|| format!("Qwen checkpoint lacks {name}"));
    let rect = |name: &str| -> Result<Rect> {
        let t = tensor(name)?;
        let total = if t.meta.shape.len() >= 2 { t.meta.shape[0] } else { 1 };
        let row_bytes = usize::try_from(t.meta.byte_length)? / total;
        Ok(Rect { name: name.into(), path: checkpoint.snapshot.join(&t.shard), base: t.meta.byte_offset,
            row_bytes, rows: 0..total, cols: 0..row_bytes })
    };
    let mut steps: [Vec<Vec<Rect>>; 2] = [Vec::new(), Vec::new()];
    let mut tables = [0usize; 2];
    let widen = |name: &str, out: &mut Vec<Vec<Rect>>| -> Result<()> {
        if tensor(name)?.meta.dtype == DType::Bf16 {
            for (parts, _) in windows(&[rect(name)?], 1)? { out.push(parts); }
        }
        Ok(())
    };
    let layer = |p: &str, attention: Qwen4Attention, ple: bool, out: &mut Vec<Vec<Rect>>| -> Result<()> {
        let projections: Vec<Vec<String>> = match attention {
            Qwen4Attention::Gdn => {
                let a = |n: &str| format!("{p}.linear_attn.{n}");
                for name in [a("conv1d.weight"), a("A_log"), a("dt_bias")] { widen(&name, out)?; }
                vec![["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(|n| a(&format!("{n}.weight"))).to_vec(),
                    vec![a("out_proj.weight")]]
            }
            Qwen4Attention::Full => {
                let a = |n: &str| format!("{p}.self_attn.{n}");
                vec![vec![a("q_proj.weight"), a("k_proj.weight"), a("v_proj.weight"), a("indexer.index_qk_proj.weight")],
                    vec![a("o_proj.weight")]]
            }
        };
        if fp8_decode {
            for names in projections {
                let rects = names.iter().map(|name| rect(name)).collect::<Result<Vec<_>>>()?;
                for (parts, _) in windows_with_tail(&rects, 128)? { out.push(parts); }
            }
        }
        if ple {
            widen(&format!("{p}.ple.conv1d.weight"), out)?;
            if cuteafd_loader_qwen4::families::qwen4::weight_layout::ple_scale_dtype(checkpoint, p)?.is_some() {
                widen(&format!("{p}.ple.ple_embedding.ngram_embedding.weight_scale"), out)?;
            }
        }
        Ok(())
    };
    for (index, &owner) in owners.iter().enumerate() {
        ensure!(owner < 2, "Qwen dual owner outside two GPUs");
        layer(&format!("{PREFIX}layers.{index}"), cfg.attention[index], cfg.ple_layers.contains(&index), &mut steps[owner])?;
    }
    // The head and MTP load under owner 0 (model_placed enters ranks[0]).
    if fp8_head {
        for (parts, window) in windows(&[rect("lm_head.weight")?], 1)? {
            tables[0] = tables[0].max(crate::shared::fp8_load_quant::quant_table_bytes(window.len(),
                crate::shared::fp8_quant::Layout::Row128)?);
            steps[0].push(parts);
        }
    }
    if mtp { layer("mtp.layers.0", Qwen4Attention::Full, false, &mut steps[0])?; }
    // A coordinator tower's own recorded (header-derived) widen steps join its GPU.
    ensure!(media.finishes.is_empty() && media.peer_copies.is_empty(), "Qwen media records only operands and steps");
    for step in &media.steps {
        let rank = devices.iter().position(|&device| device == step.device)
            .context("Qwen media step outside the dual group")?;
        steps[rank].push(step.rects.clone());
    }
    let mut out = [0u64; 2];
    for rank in 0..2 {
        out[rank] = u64::try_from(HostStaging::for_steps(steps[rank].iter().map(Vec::as_slice), tables[rank])?.bytes()?)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::*;

    #[test]
    fn local_media_weight_owner_follows_sparse_and_reversed_cuda_ordinals() -> anyhow::Result<()> {
        use cuteafd_loader_placement::placement::ResidentWeights;
        for devices in [[7, 2], [2, 7]] {
            for rank in 0..2 {
                let demand = super::loaded_media_weights(&devices, Some((devices[rank], ResidentWeights(123))))?.unwrap();
                assert_eq!(demand.gpu as usize, rank);
                assert_eq!(demand.bytes, 0, "already-loaded tower storage remains in the baseline");
                assert_eq!(demand.resident_weights, ResidentWeights(123));
            }
            assert!(super::loaded_media_weights(&devices, None)?.is_none());
            assert!(super::loaded_media_weights(&devices, Some((9, ResidentWeights(123))))?.is_none());
            assert!(super::loaded_media_weights(&devices, Some((9, ResidentWeights(u64::MAX)))).is_err());
        }
        Ok(())
    }

    /// The shared Ready/first-request capture returns before sampling when
    /// admission never registered `memory_reconciliation_provenance`, so the
    /// family's `/v1/stats` would have no `delta_vs_measured` or
    /// `graph_reserve_slack`. Register exactly what admission publishes and
    /// read the reconciled device back.
    #[test]
    fn reconciliation_registers_the_identity_the_shared_capture_reads() -> anyhow::Result<()> {
        let sample = |device: i32| cuteafd_loader_placement::placement::RuntimeSample { device,
            total_bytes: 96 << 30, free_bytes: 80 << 30, context_bytes: 1 << 20, module_bytes: 0,
            sms: 188, arch: "sm_120".into(), driver: "580.65".into() };
        let provenance = super::reconciliation_provenance("commit", "false", "toolchain", "native",
            "programs", "layout", &[sample(0), sample(1)], 2, &[vec![0], vec![1]],
            cuteafd_loader_placement::placement::planner::PrefillShape { rows: 2048, waves: 1 });
        assert_eq!(provenance["family"], "qwen4");
        let devices = provenance["devices"].as_array().expect("devices array");
        assert_eq!(devices.len(), 2, "one inventory sample per physical GPU, in rank order");
        assert_eq!(devices[1]["device"].as_i64(), Some(1));
        assert_eq!(provenance["spark_world"], 2);
        assert_eq!(provenance["prefill"]["rows"], 2048);
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "rtx0".into(),
            cap_bytes: 96 << 30, weights_bytes: 64 << 30, workspace_bytes: 8 << 30, kv_bytes: 8 << 30,
            other_bytes: 0, reserve_overridden: false,
            reserve: vec![cuteafd_core::memory_policy::ReserveComponent {
                name: "graph reserve".into(), bytes: 212 << 20 }] };
        use crate::shared::memory_report::reconcile;
        let _publications = reconcile::test_remote_arena_lock();
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": provenance, "device.rtx0": owners }));
        reconcile::capture("ready");
        let snapshot = reconcile::snapshot();
        let row = snapshot["ready"]["devices"].as_array().expect("reconciled rows").iter()
            .find(|row| row["device"].as_str() == Some("rtx0")).expect("admitted rtx0 row");
        assert_eq!(row["graph_reserve_bytes"].as_u64(), Some(212 << 20));
        assert!(row["graph_reserve_bytes"].as_u64().is_some_and(|bytes| bytes > 0),
            "the canonical graph reserve row must be charged");
        assert_eq!(row["provenance"]["family"], "qwen4");
        assert!(row.get("delta_vs_measured").is_some());
        assert!(row.get("graph_reserve_slack").is_some());
        Ok(())
    }

    #[test]
    fn reconciliation_provenance_serializes_serving_encoder_kind_as_stable_serde_json() {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        let sample = cuteafd_loader_placement::placement::RuntimeSample {
            device: 0, total_bytes: 96 << 30, free_bytes: 80 << 30, context_bytes: 1 << 20,
            module_bytes: 0, sms: 188, arch: "sm_120".into(), driver: "580.65".into(),
        };
        let spark_enc = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 2 },
            weights: 893_960_264,
            scratch: 438_340_864,
            replicas: vec![],
            reason: "spark-first".into(),
            shortfall: 0,
        };
        let spark_prov = super::reconciliation_provenance_for_family(
            "qwen4_moe", "commit", "false", "toolchain", "native", "programs", "layout",
            &[sample.clone()], 3, &[vec![0]],
            cuteafd_loader_placement::placement::planner::PrefillShape { rows: 2048, waves: 1 },
            Some(&[0x11, 0x22, 0x33]), Some(&[]), Some(&spark_enc),
        );
        assert_eq!(spark_prov["bound_spark_sessions"], serde_json::json!([0x11, 0x22, 0x33]));
        assert_eq!(spark_prov["serving_encoder"]["kind"], serde_json::json!({"kind": "spark", "rank": 2}));
        assert_eq!(spark_prov["serving_encoder"]["spark_ranks"], serde_json::json!([2]));
        assert_eq!(spark_prov["serving_encoder"]["weights"], 893_960_264);
        assert_eq!(spark_prov["serving_encoder"]["scratch"], 438_340_864);

        let rtx_enc = EncoderPlacement {
            kind: EncoderKind::Rtx { gpu: 0 },
            weights: 893_960_264,
            scratch: 438_340_864,
            replicas: vec![],
            reason: "rtx-fallback".into(),
            shortfall: 0,
        };
        let rtx_prov = super::reconciliation_provenance_for_family(
            "qwen4_moe", "commit", "false", "toolchain", "native", "programs", "layout",
            &[sample], 0, &[vec![0]],
            cuteafd_loader_placement::placement::planner::PrefillShape { rows: 2048, waves: 1 },
            None, Some(&[]), Some(&rtx_enc),
        );
        assert!(rtx_prov["bound_spark_sessions"].is_null());
        assert_eq!(rtx_prov["serving_encoder"]["kind"], serde_json::json!({"kind": "rtx", "gpu": 0}));
        assert_eq!(rtx_prov["serving_encoder"]["spark_ranks"], serde_json::json!([]));
    }

    #[test]
    fn publish_reconciliation_with_witness_and_capture_populates_qualification_end_to_end() -> anyhow::Result<()> {
        use clap::Parser;
        use crate::shared::memory_report::reconcile::{self, QualificationReport};
        use crate::shared::placement::preweight::PreweightRankWitness;
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder;
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use std::collections::BTreeMap;

        #[derive(Parser)]
        struct Cli { #[command(flatten)] engine: super::super::EngineArgs }

        let dir = tempfile::tempdir()?;
        let native_lib = dir.path().join("libnative.so");
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&native_lib, b"synthetic-native-lib")?;
        std::fs::write(&manifest, b"{}")?;
        let args = Cli::parse_from([
            "test",
            "--snapshot", dir.path().to_str().unwrap(),
            "--native-lib", native_lib.to_str().unwrap(),
            "--manifest", manifest.to_str().unwrap(),
        ]).engine;

        let solved = crate::shared::draft::report::tests::plan(vec![]);
        let gpu0 = cuteafd_loader_placement::placement::RuntimeSample {
            device: 0, total_bytes: 96 << 30, free_bytes: 80 << 30, context_bytes: 1 << 20,
            module_bytes: 0, sms: 188, arch: "sm_120".into(), driver: "580.65".into(),
        };
        let gb10 = 130_594_156_544u64;
        let weights = encoder::qwen_vision_weight_bytes(encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 1 },
            weights,
            scratch,
            replicas: vec![],
            reason: "spark-first".into(),
            shortfall: 0,
        };
        let planned = encoder::spark_planned_vision(&placement, 1)?;
        let native = planned.native_ledger_bytes();
        let blas = planned.blas_bytes;
        let dpt = planned.driver_page_tables_bytes;
        let m_plan = planned.total_resident_bytes();
        let pre0 = 120u64 << 30;
        let pre1 = 121u64 << 30;
        let post1 = pre1 - native;
        let admitted1 = pre1.min(post1.saturating_add(m_plan));
        let bound_sessions = [0x3001u64, 0x3002u64];
        let witnesses = vec![
            PreweightRankWitness {
                rank: 0, session_id: bound_sessions[0], arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "pre_media_preweight".into(),
                admitted_free_bytes: pre0, sampled_free_bytes: pre0,
                pre_media_free_bytes: None, media_reserved_bytes: 0,
                planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                planned_vision_driver_page_tables_bytes: None,
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark0".into(),
            },
            PreweightRankWitness {
                rank: 1, session_id: bound_sessions[1], arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "post_media_preweight".into(),
                admitted_free_bytes: admitted1, sampled_free_bytes: post1,
                pre_media_free_bytes: Some(pre1), media_reserved_bytes: native,
                planned_vision_bytes: Some(m_plan), planned_native_ledger_bytes: Some(native),
                planned_blas_bytes: Some(blas),
                planned_vision_driver_page_tables_bytes: Some(dpt),
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark1".into(),
            },
        ];

        let rtx_owners = DeviceBreakdown {
            device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
            workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![
                ReserveComponent { name: "graph reserve".into(), bytes: 140 << 20 },
                ReserveComponent { name: "release padding".into(), bytes: 512 << 20 },
            ],
        };
        let spark_owner = |rank: usize| DeviceBreakdown {
            device: format!("spark{rank}"), cap_bytes: gb10, weights_bytes: 10 << 30,
            workspace_bytes: 1 << 30, kv_bytes: 0, other_bytes: 0,
            reserve_overridden: false, reserve: vec![],
        };

        // Build test-local inputs directly via `build_reconciliation_provenance` (the exact
        // production payload builder called by `publish_reconciliation_for_family_with_witness`)
        // so parallel `cargo test` runs never race on process-global `fault::inputs()`.
        let local_inputs = |sessions: Option<&[u64]>,
                            w: &[PreweightRankWitness],
                            enc: Option<&EncoderPlacement>| -> anyhow::Result<serde_json::Value> {
            let provenance = super::build_reconciliation_provenance(
                "qwen4_moe",
                &args,
                &[gpu0.clone()],
                &solved,
                2,
                sessions,
                Some(w),
                enc,
            )?;
            Ok(serde_json::json!({
                "memory_reconciliation_provenance": provenance,
                "device.rtx0": rtx_owners,
                "device.spark0": spark_owner(0),
                "device.spark1": spark_owner(1),
            }))
        };
        let published_inputs = local_inputs(Some(&bound_sessions), &witnesses, Some(&placement))?;

        let build_workers = |live_sessions: [Option<u64>; 2]| {
            let mut worker_samples = BTreeMap::new();
            for (rank, base, expert_residual) in [(0u32, pre0, 0i128), (1u32, post1, 128i128 << 20)] {
                let owners = spark_owner(rank as usize);
                let expert_used = (11i128 << 30) + expert_residual;
                let ready_free = (i128::from(base) - expert_used) as u64;
                let mut phys = serde_json::json!({
                    "cuda_used_bytes": gb10 - ready_free,
                    "baseline_allocatable_free_bytes": base,
                    "after_expert_modules_allocatable_free_bytes": base,
                    "endpoint_rings_allocated": true,
                });
                if let Some(sid) = live_sessions[rank as usize] {
                    phys["worker_session_id"] = serde_json::json!(sid);
                }
                worker_samples.insert(rank, serde_json::json!({
                    "owners": owners,
                    "owner_ledger": {"mapped_ring_bytes": 0},
                    "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                    "physical_sample": phys,
                }));
            }
            worker_samples
        };
        let worker_samples = build_workers([Some(bound_sessions[0]), Some(bound_sessions[1])]);

        let rtx_used = (22u64 << 30) + (100 << 20);
        let rtx_free = ((96u64 << 30) - rtx_used) as usize;
        let mut snap = serde_json::json!({
            "schema_version": 1, "ready": null, "first_request": null, "qualification": null
        });

        // 1. Full runtime schema check over the exact provenance payload with realistic RTX + Spark
        //    samples (including an unresolved #1568 launch-relative Spark residual > 50 MiB with
        //    `drift_flag_eligible: false`): PASSES cleanly at `ready` and `first_request`.
        let ready_report = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &published_inputs,
            &worker_samples,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("ready qualification report");
        assert!(ready_report.passed, "expected ready pass, got violations: {:?}", ready_report.violations);
        assert!(!ready_report.require_first_request);
        assert_eq!(ready_report.spark_bound_bytes, reconcile::DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES);
        assert_eq!(ready_report.spark_ranks.len(), 2);
        assert!(ready_report.spark_ranks[1].post_media);
        assert_eq!(ready_report.spark_ranks[1].interval1_media_consumed_bytes, Some(i128::from(native)));
        assert_eq!(ready_report.spark_ranks[1].interval1_planned_vision_bytes, Some(m_plan));
        assert_eq!(ready_report.spark_ranks[1].interval2_expert_delta_bytes, 128i128 << 20);
        assert!(!ready_report.spark_ranks[1].interval2_expert_delta_enforced);
        let decoded: QualificationReport = serde_json::from_value(snap["qualification"].clone())?;
        assert_eq!(decoded, ready_report);

        let first_report = reconcile::capture_and_qualify_with(
            &mut snap,
            "first_request",
            &published_inputs,
            &worker_samples,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("first_request qualification report");
        assert!(first_report.passed && first_report.require_first_request);
        assert_eq!(first_report.rtx_first_request_deltas, vec![("rtx0".into(), 0)]);

        // 2. Regression check: accidentally dropping Spark witnesses while `spark_world == 2`
        //    MUST fail closed in `snapshot["qualification"]`.
        let broken_inputs = local_inputs(Some(&bound_sessions), &[], Some(&placement))?;
        let failed = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &broken_inputs,
            &worker_samples,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("failed qualification report");
        assert!(!failed.passed);
        assert!(
            failed.violations.iter().any(|v| v.contains("spark_preweight witness count")),
            "expected witness-count violation, got {:?}",
            failed.violations
        );

        // 3. Cross-source check: stale pre-weight witness session_id differing from independent
        //    `bound_spark_sessions` MUST fail closed on the live provenance path.
        let mut stale_witnesses = witnesses.clone();
        stale_witnesses[1].session_id = 0x9999;
        let stale_inputs = local_inputs(Some(&bound_sessions), &stale_witnesses, Some(&placement))?;
        let stale_report = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &stale_inputs,
            &worker_samples,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("stale witness qualification report");
        assert!(!stale_report.passed);
        assert!(
            stale_report.violations.iter().any(|v| v.contains("witness session") && v.contains("differs from expected")),
            "expected witness/bound session mismatch violation, got {:?}",
            stale_report.violations
        );

        // 4. Cross-source check: Spark worker restarted between pre-weight probe and ready
        //    (`worker_session_id` differs from bound/pre-weight session) MUST fail closed.
        let restarted_workers = build_workers([Some(bound_sessions[0]), Some(0x4444)]);
        let restarted_report = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &published_inputs,
            &restarted_workers,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("restarted worker qualification report");
        assert!(!restarted_report.passed);
        assert!(
            restarted_report.violations.iter().any(|v| v.contains("worker_session_id")),
            "expected live worker_session_id mismatch violation, got {:?}",
            restarted_report.violations
        );

        // 5. Cross-source check: `serving_encoder.spark_ranks` disagreeing with `spark_preweight`
        //    `post_media_preweight` ranks MUST fail closed.
        let wrong_rank_placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 0 },
            ..placement.clone()
        };
        let wrong_enc_inputs = local_inputs(Some(&bound_sessions), &witnesses, Some(&wrong_rank_placement))?;
        let wrong_enc_report = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &wrong_enc_inputs,
            &worker_samples,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("mismatched serving_encoder qualification report");
        assert!(!wrong_enc_report.passed);
        assert!(
            wrong_enc_report.violations.iter().any(|v| v.contains("serving_encoder spark_ranks")),
            "expected serving_encoder vs post_media_preweight mismatch violation, got {:?}",
            wrong_enc_report.violations
        );
        Ok(())
    }

    #[test]
    fn host_tables_match_full_destination_extents() -> anyhow::Result<()> {
        for rows in [1usize, 2, 3, 4, 64, 512, 2048, 2752, 4096] {
            for decode in [false, true] {
                let tables = super::StepTableBytes::new(rows, decode, 32768, 8192, 9)?;
                assert_eq!(tables.positions, rows * 8);
                assert_eq!(tables.cache_lengths, if decode { (rows * 4).max(size_of::<cuteafd_ffi::DecodeStepHeader>()) } else { rows * 4 });
                assert_eq!(tables.rope_positions, rows * 12);
                assert_eq!(tables.page_table, if decode { rows } else { 1 } * 32768 * 4);
                assert_eq!(tables.pool_table, if decode { rows } else { 1 } * 8192 * 4);
                assert_eq!(tables.ple_ids, rows * 9 * 8);
            }
        }
        assert!(super::StepTableBytes::new(usize::MAX, false, 1, 1, 1).is_err());
        Ok(())
    }

    #[test]
    fn public_planner_retained_tables_equal_runtime_at_forced_32gib() -> anyhow::Result<()> {
        use cuteafd_loader::{plan::plan, plan::testing};
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions};
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::qwen_pool_pages, serving_capacity::qwen_graphs::QWEN_UNIT_PAGES};
        for mapped_ple in [false, true] {
            let dir = tempfile::tempdir()?;
            let mut config = testing::qwen4_config(4);
            if mapped_ple {
                config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
                config["text_config"]["ple_embed_dim"] = 2560.into();
                config["text_config"]["ngram_size"] = 3.into();
                config["text_config"]["heads_per_ngram"] = 8.into();
            }
            let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&config)?;
            let mut tensors = testing::qwen4_coordinator(&config, false);
            tensors.extend(testing::qwen4_exl3(4, 4).0);
            if mapped_ple {
                tensors.push(testing::t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    "F8_E4M3", &[100, 160]));
                tensors.push(testing::t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", "BF16", &[1]));
            }
            testing::write_snapshot(dir.path(), &config, &tensors, None);
            // Exercise explicit serial and pipelined metadata owners.
            for (rows, waves) in [(4096, 1), (2048, 2), (4096, 2)] {
                let report = plan(dir.path(), &PlanOptions {
                    placement: ExpertPlacement::Sparks { ranks: 4 },
                    layout: Some(LayoutOptions { rtx_bytes: vec![32 << 30], prefill_rows: rows,
                        prefill_waves: waves, prefill_lanes: waves, context_tokens: 32768, prefix_slots: Some(0),
                        host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                        ..Default::default() }), ..Default::default()
                })?;
                assert!(report.solver_placement.is_some(), "{}", cuteafd_loader_plan::plan::render(&report));
                assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                    (Some(rows), Some(waves), Some(rows * waves)));
                let pool = usize::try_from(report.memory_layout.as_ref().unwrap().pool_tokens)?;
                let pages = qwen_pool_pages(pool).unwrap().max(QWEN_UNIT_PAGES);
                let runtime = super::HostWorkspaceBytes::new(&cfg, rows as usize, false, pages, pages / QWEN_UNIT_PAGES,
                    if waves > 1 { waves as usize } else { 0 }, true, false, !mapped_ple, 1, false)?;
                let expected = cuteafd_loader_qwen4::families::qwen4::upload_shape(rows as usize, false,
                    pages, pages / QWEN_UNIT_PAGES, cfg.ple_rows(), cfg.layers,
                    if waves > 1 { waves as usize } else { 0 }, true, false, !mapped_ple, false)?;
                assert_eq!(runtime.staging as usize, expected.capacity_bytes()?);
                let decode = super::HostWorkspaceBytes::new(&cfg, super::super::engine::DECODE_ROWS, true,
                    pages, pages / QWEN_UNIT_PAGES, 0, true, false, !mapped_ple, 64, true)?;
                let planned = report.host_ledger.as_ref().expect("host admission ledger").items.iter()
                    .filter(|item| item.group == "staging/tables-and-sync").map(|item| item.bytes).sum::<u64>();
                // The recipe admits a conservative page-linear bound: it covers
                // the runtime's exact arenas at this pool, within the bound's
                // fixed term plus 1% (estimate, then exact).
                let exact = runtime.staging + decode.staging;
                let bounds = cuteafd_loader_qwen4::placement::families::qwen4::host::UploadInputs {
                    prefill_rows: rows as usize, waves: waves as usize, spark: true, mtp: false, ple_ids: !mapped_ple, packed_decode_tables: true }
                    .bounds(&cfg)?.0;
                assert!(planned >= exact, "host source ledger must cover the lazy runtime owners: {planned} < {exact}");
                assert!(planned - exact <= bounds[0].at_first + bounds[1].at_first + exact / 100,
                    "upload bound too loose: planned {planned}, exact {exact}");
                let shape = (waves > 1).then_some(cuteafd_loader_placement::serving_capacity::PrefillShape {
                    unit_rows: rows, waves,
                });
                let runtime = qwen_admission(&QwenAdmissionInputs {
                    cfg: &cfg, layers: 4, mtp: false,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8,
                    manifest: None, prefill_rows: rows * waves, prefill_shape: shape,
                    slots: 8, mark_bytes: 0,
                    ple: mapped_ple.then_some((160, true)), future_expert_bytes: 0, headroom: 0, decode_rows: 64,
                })?;
                for (_, name, bytes) in runtime.items.iter().filter(|item| item.1.ends_with("step")) {
                    let planned = report.memory_layout.as_ref().unwrap().devices[0].items.iter()
                        .filter(|item| item.group == *name).map(|item| item.bytes).sum::<u64>();
                    assert_eq!(planned, *bytes, "{rows}x{waves}, {name}, mapped PLE {mapped_ple}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn host_workspace_charges_all_lazy_consumers_for_serial_and_spark_owners() -> anyhow::Result<()> {
        use super::HostWorkspaceBytes;
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(
            &cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let (pages, pools) = (32768usize, 8192usize);
        for rows in [64usize, 512, 4096] {
            for decode in [false, true] {
                for spark in [false, true] {
                    let host = HostWorkspaceBytes::new(&cfg, rows, decode, pages, pools,
                        if !decode && spark { 3 } else { 0 }, spark, true, false, if decode { 64 } else { 1 }, false)?;
                    let expected = cuteafd_loader_qwen4::families::qwen4::upload_shape(rows, decode, pages, pools,
                        cfg.ple_rows(), cfg.layers, if !decode && spark { 3 } else { 0 }, spark, true, false, false)?;
                    assert_eq!(host.staging as usize, expected.capacity_bytes()?);
                    assert_eq!(host.uploads, expected);
                    assert_eq!(host.logits as usize, (if decode { 64 } else { 1 }) * cfg.vocab_size * 4);
                }
            }
        }
        let full = HostWorkspaceBytes::new(&cfg, 4096, false, pages, pools, 3, true, true, false, 8192, false)?;
        assert_eq!(full.logits, 8192 * cfg.vocab_size as u64 * 4);
        assert!(HostWorkspaceBytes::new(&cfg, usize::MAX, false, pages, pools,
            3, true, true, false, 1, false).is_err());
        Ok(())
    }


    fn planned(family: &str, backend: cuteafd_loader_plan::plan::spark_executions::SparkBackend, decode: Option<u32>,
        unit: u64, waves: u64) -> cuteafd_core::SparkExecutions {
        let options = cuteafd_loader_plan::plan::layout::LayoutOptions { prefill_unit_rows: Some(unit),
            prefill_waves: waves, ..Default::default() };
        cuteafd_loader_plan::plan::layout::planned_spark_executions(family, backend, decode, &options).unwrap()
    }

    #[test]
    fn flashnext_coordinator_transport_matches_the_plan_and_wire() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions};
        #[derive(Parser)]
        struct Cli { #[command(flatten)] engine: super::super::EngineArgs }
        let (mut tensors, manifest) = testing::qwen4_exl3(1, 4);
        let mut config = testing::qwen4_config(1);
        config["quantization_config"] = testing::exl3_compact(4);
        tensors.extend(testing::qwen4_coordinator(&config, false));
        let dir = tempfile::tempdir()?;
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        testing::write_quantize_config(dir.path(), &manifest);
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&config)?;
        let memory = testing::SimulatedHost::raptor().host_ram;
        for (unit, decode, waves) in [(2752u64, 64u32, 1u64), (4096, 64, 1), (64, 96, 3), (64, 128, 3)] {
            let mut args = Cli::parse_from(["test", "--snapshot", ".", "--native-lib", "native.so",
                "--slots", "32", "--decode-rows", &decode.to_string()]).engine;
            args.prefill_rows = unit as usize;
            args.prefill_waves = waves as u8;
            args.local_experts = false;
            args.peers = Some("host0:9000".into());
            let live = super::host_owners_with_memory(&args, &cfg, 1, false, 1, false, 1, false, None, 0, memory, &[128u64 << 30], None)?;
            let report = testing::plan(dir.path(), &PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(1), decode_rows: Some(decode),
                inventory_host_memory: Some(memory), mapped_scale_host_budget_bytes: Some(64 << 30),
                layout: Some(LayoutOptions {
                    onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                    rtx_bytes: vec![32 << 30], pool_tokens: Some(262_144), context_tokens: 262_144,
                    concurrency: 32, prefill_rows: unit, prefill_waves: waves, prefill_lanes: waves,
                    host_cache_bytes: Some(0), host_memory: Some(memory), ..Default::default()
                }), ..Default::default()
            })?;
            assert!(report.executable(), "{:?}", report.hints);
            let ledger = report.host_ledger.unwrap();
            let planned = ["transport/rdma-rings", "transport/egress", "spark-intake"].map(|name|
                ledger.items.iter().filter(|i| i.group == name).map(|i| i.bytes).sum::<u64>());
            assert_eq!(live.spark, planned, "unit={unit}, decode={decode}, waves={waves}");
            let rows = unit.max(if decode > 64 { 128 } else { 64 });
            let (request, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(
                cuteafd_core::ExpertGeometry::QWEN4, rows as u32, false)?;
            let rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
            let bytes = cuteafd_transport::verbs_host_persistent_ring_bytes(rings.max_frame_bytes,
                request, reply, rings.slot_bytes, rings.alignment, rings.depth)?;
            assert_eq!(planned, [bytes as u64, request as u64 * waves, 2 * cfg.hidden as u64 * rows * waves]);
        }
        Ok(())
    }

    #[test]
    fn planner_and_serve_admit_identical_spark_owners() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
        for backend in [SparkBackend::Fp8, SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest)] {
            for (waves, unit) in [(1u64, 64usize), (2, 64), (1, 4096), (2, 2048), (2, 4096)] {
                for decode in [64usize, 96, 128] {
                    let width = cuteafd_loader_qwen4::families::qwen4::decode_capacity(decode);
                    assert_eq!(super::spark_model(backend, unit.max(width), waves, width, false)?.executions,
                        planned("qwen4", backend, (decode != 64).then_some(decode as u32), unit as u64, waves));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn moe_spark_contract_takes_bf16_rows_at_the_linked_role_capacities() -> anyhow::Result<()> {
        for (rows, waves, compiled) in [
            (64, 1, 64),
            (128, 1, 128),
            (2048, 4, 2048),
            (2752, 3, 2752),
            (4096, 1, 4096),
            (4096, 2, 4096),
        ] {
            let model = super::moe_spark_model(rows, waves, 64)?;
            model.validate(cuteafd_core::ExpertGeometry::QWEN4_MOE)?;
            assert!(model.endpoints.iter().all(|endpoint| endpoint.ingress == cuteafd_core::SparkIngress::Bf16));
            assert_eq!((model.capacity(), model.compiled_capacity()), (rows.max(64) as u32, compiled));
            assert_eq!(model.executions, cuteafd_loader_plan::plan::spark_executions::admit_family("qwen4_moe",
                &[64, 128, 2048, 2752, 4096], Some(64), rows as u64, waves)?);
        }
        Ok(())
    }

    #[test]
    fn spark_contract_matches_single_link_capacity_and_checkpoint_ingress() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
        for (rows, waves) in [(64, 1), (2048, 2), (4096, 2)] {
            for bf16 in [false, true] {
                let model = super::spark_model(SparkBackend::Fp8, rows, waves, 64, bf16)?;
                model.validate(cuteafd_core::ExpertGeometry::QWEN4)?;
                let compiled = cuteafd_core::covering_export(&SparkBackend::Fp8.exports(), rows as u32).unwrap();
                assert_eq!((model.capacity(), model.compiled_capacity()), (rows.max(64) as u32, compiled));
                assert_eq!((model.executions.prefill.unit_rows, model.executions.prefill.buffered_units),
                    (rows as u32, waves as u8));
                assert_eq!(model.endpoints.len(), 1);
                assert_eq!(model.endpoints[0].capacity, rows as u32);
                assert_eq!(model.endpoints[0].ingress, if bf16 { cuteafd_core::SparkIngress::Bf16 }
                    else { cuteafd_core::SparkIngress::Fp8K32 });
            }
        }
        Ok(())
    }

    #[test]
    fn dual_exl3_packages_match_shared_manifest_plan_before_cuda() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_loader::plan::testing;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            engine: super::super::EngineArgs,
        }
        let dir = tempfile::tempdir()?;
        let (tensors, metadata) = testing::qwen4_exl3(1, 4);
        testing::write_snapshot(dir.path(), &testing::qwen4_config(1), &tensors, None);
        testing::write_quantize_config(dir.path(), &metadata);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_qwen4::FAMILIES)?;
        let mut args = Cli::try_parse_from(["serve", "--snapshot", dir.path().to_str().unwrap(),
            "--native-lib", "/absent/native.so", "--prefill-rows", "16"])?.engine;
        args.native_lib = dir.path().join("libcuteafd_native.so");
        // Qwen admits at least the 64-row decode shape, hence m80 as well.
        let package = catalog.exl3().unwrap().package_name("qwen4");
        for (rank, width) in [384, 256].into_iter().enumerate() {
            for capacity in [1, 16, 80] {
                let path = dir.path().join("exl3").join(&package)
                    .join(format!("rtx-tp2-rank{rank}/m{capacity}"));
                std::fs::create_dir_all(&path)?;
                let manifest = serde_json::json!({"hidden": 2560, "intermediate": width, "experts": 512,
                    "top_k": 10, "capacity": capacity, "decode_capacity": true, "output_dtype": "fp32",
                    "tile": [64, 128, 64, 128], "trellis_lut": {"bytes": 32},
                    "buffers": {"scratch": {"allocation": "scratch", "bytes": capacity * width,
                        "dtype": "f16", "zero_on_create": false},
                        "state": {"allocation": "state", "bytes": 16, "zero_on_create": true}}});
                std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&manifest)?)?;
            }
        }
        let plan = super::dual_experts(&args, &catalog, 1)?;
        assert!(plan.wire);
        assert_eq!(plan.costs.len(), 1);
        assert!(plan.costs[0].unwrap().half[0].resident > plan.costs[0].unwrap().half[1].resident);
        assert_eq!(plan.workspace, [80 * 384 + 3 * (32 + 16) + 80 * 2560 * 2 + 64 * 2560 * 4,
            80 * 256 + 3 * (32 + 16) + 80 * 2560 * 2 + 64 * 2560 * 4]);
        std::fs::remove_file(plan.packages[1].join("m80/v41_exl3.json"))?;
        assert!(super::dual_experts(&args, &catalog, 1).is_err());
        Ok(())
    }

    #[test]
    fn large_ple_default_stays_mapped_and_charges_only_rows_and_scale() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_qwen4::{families::qwen4::resident::Qwen4CheckpointResident, families::qwen4::Qwen4Config};
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_placement::{placement::Baseline, placement::GpuBudget, placement::Onboard};
        use cuteafd_loader_qwen4::placement::families::qwen4;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            engine: super::super::EngineArgs,
        }
        let argv = ["serve", "--snapshot", "/absent/checkpoint", "--native-lib", "/absent/native.so"];
        Cli::try_parse_from(argv)?;
        let mut config = cuteafd_loader_placement::plan::testing::qwen4_config(48);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([24]);
        config["text_config"]["ple_embed_dim"] = serde_json::json!(2560);
        config["text_config"]["ngram_size"] = serde_json::json!(3);
        config["text_config"]["heads_per_ngram"] = serde_json::json!(8);
        let cfg = Qwen4Config::from_hf(&config)?;
        // The BF16 table is about 95.4 GiB; headers alone must not promote it.
        let resident = Qwen4CheckpointResident {
            ple_table_bytes: (954 * (1u64 << 30)).div_ceil(10), ple_row_bytes: 160 * 2,
            ..Default::default()
        };
        let extra = qwen4::dual_ple_demands(&cfg, 48, &resident)?;
        // The loader's own arenas from a header-only fixture at the fixed cut.
        let dir = tempfile::tempdir()?;
        let mut tensors = cuteafd_loader_qwen4::plan::testing::qwen4_coordinator(&config, false);
        tensors.push(cuteafd_loader_placement::plan::testing::t(
            "model.language_model.layers.23.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", &[100, 160]));
        cuteafd_loader_placement::plan::testing::write_snapshot(dir.path(), &config, &tensors, None);
        let arenas = cuteafd_loader_qwen4::families::qwen4::weight_layout::dual_arenas(
            &cuteafd_loader_placement::plan::Checkpoint::open(dir.path())?, &cfg, &qwen4::dual_owners(48), false,
            Default::default(), 0)?;
        let experts = vec![None; 48];
        // Even enough capacity for the full table must retain mapped residency.
        for capacity in [96u64 << 30, 192u64 << 30] {
            let onboard = Onboard::Auto;
            {
                let mut inputs = qwen4::QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None,
        experts: None,        blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
        resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
                    owner_manifests: [None; 2],
                    admission: QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: 48, mtp: false,
                        kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096,
                        slots: 16, mark_bytes: 0,
                        ple: Some((resident.ple_row_bytes, false)), future_expert_bytes: 0, headroom: 3 << 30, decode_rows: 64 },
                    gpus: [GpuBudget { capacity_bytes: capacity, reserve_bytes: 3 << 30,
                        baseline: Baseline::Planned { context_bytes: 0, loaded_bytes: 0 } }; 2],
                    arenas: &arenas, layer_experts: &experts, layer_extra: &extra,
                    fixed: Vec::new(), tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: 18,
                    max_context: 131072, requested_pool: Some(2 << 20), spark_ranks: 0, onboard,
                    host: qwen4::QwenHost::ample(&cfg, 2, 4096)?, encoders: Default::default(),
                };
                let mapped = qwen4::dual_placement(&inputs)?;
                assert!(mapped.movables.is_empty());
                inputs.admission.ple = None;
                let direct = qwen4::dual_placement(&inputs)?;
                for (group, rows) in [("decode step", 64), ("prefill step", 4096)] {
                    for gpu in 0..2 {
                        let bytes = |p: &cuteafd_loader_placement::placement::Placement| p.items[gpu].iter()
                            .find(|item| item.group == group).unwrap().bytes;
                        let expected = if gpu == 0 {
                            rows * cfg.ple_rows() as u64 * (8 + resident.ple_row_bytes)
                        } else {
                            0
                        };
                        assert_eq!(bytes(&mapped) - bytes(&direct), expected,
                            "gpu {gpu} {group} PLE workspace delta");
                    }
                }
                assert_eq!(mapped.pool_tokens, 2 << 20);
                assert_eq!(mapped.items.iter().flatten().filter(|i| i.category == Category::Tables)
                    .map(|i| (i.group.as_str(), i.bytes)).collect::<Vec<_>>(), Vec::<(&str, u64)>::new());
                assert!(!mapped.items.iter().flatten().any(|i| i.bytes == resident.ple_table_bytes));
            }
        }
        for (option, value) in [("--table-placement", "mapped"), ("--ple", "mapped"), ("--table-cache-mib", "0"),
            ("--table-threads", "16"), ("--table-prefetch", "true")] {
            assert!(Cli::try_parse_from(argv.into_iter().chain([option, value])).is_err());
        }
        Ok(())
    }

    #[test]
    fn dual_weight_headers_match_selected_operands_before_cuda() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_loader::plan::testing;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            engine: super::super::EngineArgs,
        }
        let dir = tempfile::tempdir()?;
        let mut config = testing::qwen4_config(2);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
        config["text_config"]["ple_embed_dim"] = serde_json::json!(2560);
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&config)?;
        // The loader's real coordinator source tensors, plus the mapped PLE table shard.
        let mut tensors = testing::qwen4_coordinator(&config, false);
        tensors.push(testing::t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "F8_E4M3", &[100, 160]));
        tensors.push(testing::t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", "BF16", &[1]));
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path())?;
        let mut args = Cli::try_parse_from(["serve", "--snapshot", dir.path().to_str().unwrap(),
            "--native-lib", "/absent/native.so"])?.engine;
        for projections in [false, true] {
            for host in [false, true] {
                args.fp8_decode = projections;
                args.token_io.embed_placement = if host { crate::shared::token_io::EmbedPlacement::Host }
                    else { crate::shared::token_io::EmbedPlacement::Gpu };
                let plan = super::dual_weights(&args, &checkpoint, &cfg, 2, false,
                    cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
                assert_eq!(plan.resident.layer_bytes.len(), 2);
                assert_eq!(plan.resident.target_bytes, plan.resident.entry_bytes
                    + plan.resident.layer_bytes.iter().sum::<u64>());
                let staging = if projections { cuteafd_loader_placement::shared::dense_read::STEP_BYTES as u64 } else { 0 };
                // Owner0's head, mixer and embedding are arena views now: only staging stays fixed.
                assert_eq!(plan.fixed.iter().map(|d| d.bytes).sum::<u64>(), 2 * staging);
                // The arenas hold exactly the selected payload plus their own padding.
                let payload = plan.resident.target_bytes + plan.resident.head_bytes
                    + if host { 0 } else { plan.resident.embedding_bytes };
                assert_eq!(plan.arenas.iter().map(|(_, l)| l.payload_bytes() as u64).sum::<u64>(), payload);
                assert_eq!(plan.arenas.iter().map(|(_, l)| l.bytes() as u64).sum::<u64>(),
                    payload + plan.arenas.iter().map(|(_, l)| l.padding_bytes() as u64).sum::<u64>());
                assert_eq!(plan.arenas.iter().map(|(r, l)| (*r, l.id().to_string())).collect::<Vec<_>>(),
                    vec![(0, "qwen4/target/rank0".into()), (1, "qwen4/target/rank1".into())]);
                let load = plan.fixed.iter().filter(|d| d.category == cuteafd_core::memory_layout::Category::Staging)
                    .collect::<Vec<_>>();
                assert_eq!(load.len(), if projections { 2 } else { 0 });
                for (gpu, demand) in load.iter().enumerate() {
                    assert_eq!((demand.gpu, demand.bytes), (gpu as u8, staging));
                    assert_eq!(demand.group, "FP8 projection load staging");
                }
                assert!(plan.fixed.iter().filter(|d| d.category != cuteafd_core::memory_layout::Category::Staging)
                    .all(|d| d.gpu == 0));
                let plan = super::dual_weights(&args, &checkpoint, &cfg, 2, false,
                    cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
                assert_eq!(plan.layer_extra.len(), 2);
                assert!(plan.layer_extra.iter().all(Vec::is_empty));
                let scales = plan.arenas.iter().flat_map(|(owner, arena)| arena.views().iter()
                    .filter(|(name, _)| name.ends_with(".ple.scale"))
                    .map(move |(name, view)| (*owner, arena.id(), name.as_str(), view.bytes(), view.offset())))
                    .collect::<Vec<_>>();
                assert_eq!(scales.len(), 1);
                let (owner, arena, name, bytes, offset) = scales[0];
                assert_eq!((owner, arena, name, bytes), (1, "qwen4/target/rank1",
                    "model.language_model.layers.1.ple.scale", 256));
                assert_eq!(offset % 256, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn public_dual_planner_equals_runtime_before_allocation() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_loader::{plan::plan, plan::testing};
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions};
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_loader_placement::{placement::Baseline, placement::GpuBudget, placement::Onboard};
        use cuteafd_loader_qwen4::placement::families::qwen4;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)] engine: super::super::EngineArgs,
            #[command(flatten)] prefix: crate::shared::prefix::PrefixArgs,
        }
        for mtp in [false, true] {
        let dir = tempfile::tempdir()?;
        let (mut tensors, mut metadata) = testing::qwen4_exl3(4, 4);
        let mut config = testing::qwen4_config(4);
        if mtp { config["text_config"]["mtp_num_hidden_layers"] = 1.into(); }
        // The loader's real coordinator source tensors (and, with MTP, the
        // draft layer's coordinator set); routed experts stay EXL3 below.
        tensors.extend(testing::qwen4_coordinator(&config, mtp));
        if mtp {
            let (draft_tensors, draft_metadata) = testing::qwen4_exl3(1, 4);
            for (name, dtype, shape) in draft_tensors {
                tensors.push((name.replace("model.language_model.layers.0", "mtp.layers.0"), dtype, shape));
            }
            for (name, storage) in draft_metadata["tensor_storage"].as_object().unwrap() {
                let name = name.replace("model.language_model.layers.0", "mtp.layers.0");
                let mut storage = storage.clone();
                let stored = storage["stored_tensors"].as_object().unwrap().iter().map(|(key, value)|
                    (key.replace("model.language_model.layers.0", "mtp.layers.0"), value.clone())).collect();
                storage["stored_tensors"] = serde_json::Value::Object(stored);
                metadata["tensor_storage"][name] = storage;
            }
        }
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        testing::write_quantize_config(dir.path(), &metadata);
        let plan_input = testing::BudgetedPlanInput::open(dir.path())?;
        let share = dir.path().join("share");
        std::fs::create_dir_all(&share)?;
        let manifest_path = share.join("PROGRAMS.json");
        let manifest = serde_json::json!({"programs": [{"name": "qwen4_sparse_gqa_kv_fp8_m64",
            "scratch_bytes_at_capacity": {"scratch": 8192}, "geometry": {
                "attention_plan_capacity_rows": 64, "attention_plan_scratch": [
                    {"rows_cap": 1, "scratch": 4096}, {"rows_cap": 8, "scratch": 2048},
                    {"rows_cap": 64, "scratch": 1024}]}}]});
        let mut manifest = manifest;
        let recipe = manifest["programs"][0].clone();
        manifest["programs"][0]["card_plans"] = serde_json::json!([
            {"sm_count": 170, "scratch_bytes_at_capacity": {"scratch": 16384},
                "geometry": {"attention_plan_capacity_rows": 64, "attention_plan_scratch": [
                    {"rows_cap": 1, "scratch": 8192}, {"rows_cap": 8, "scratch": 4096},
                    {"rows_cap": 64, "scratch": 2048}]}},
            {"sm_count": 188, "scratch_bytes_at_capacity": recipe["scratch_bytes_at_capacity"],
                "geometry": recipe["geometry"]}]);
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let lib = dir.path().join("lib/libcuteafd_native.so");
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_qwen4::FAMILIES)?;
        let packages = qwen4::dual_packages(&catalog, &lib)?;
        for (rank, width) in [384, 256].into_iter().enumerate() {
            for capacity in [1, 16, 80] {
                let path = packages[rank].join(format!("m{capacity}"));
                std::fs::create_dir_all(&path)?;
                let m = serde_json::json!({"hidden": 2560, "intermediate": width, "experts": 512,
                    "top_k": 10, "capacity": capacity, "decode_capacity": true, "output_dtype": "fp32",
                    "tile": [64, 128, 64, 128], "trellis_lut": {"bytes": 32},
                    "buffers": {"scratch": {"allocation": "scratch", "bytes": capacity * width,
                        "dtype": "f16", "zero_on_create": false}}});
                std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&m)?)?;
            }
        }
        if mtp {
            let draft_package = packages[0].parent().unwrap().join("rtx-tp1");
            for capacity in [1, 16, 80] {
                let path = draft_package.join(format!("m{capacity}"));
                std::fs::create_dir_all(&path)?;
                let m = serde_json::json!({"hidden": 2560, "intermediate": 640, "experts": 512,
                    "top_k": 10, "capacity": capacity, "decode_capacity": true, "tile": [64, 128, 64, 128],
                    "trellis_lut": {"bytes": 32},
                    "buffers": {"scratch": {"allocation": "scratch", "bytes": capacity * 640,
                        "dtype": "f16", "zero_on_create": false}}});
                std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&m)?)?;
            }
        }
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path())?;
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::read(dir.path())?;
        let cli = Cli::try_parse_from(["serve", "--snapshot", dir.path().to_str().unwrap(),
            "--native-lib", lib.to_str().unwrap(), "--local-experts", "--split-device", "1",
            "--prefill-rows", "64", "--max-context-tokens", "131072", "--pool-tokens", "0",
            "--host-cache-bytes", "auto"])?;
        let mut args = cli.engine;
        let mut prefix = cli.prefix;
        prefix.resolve_entries(8);
        args.planner_host_prefix = Some((prefix, 8));
        args.mtp = if mtp { 3 } else { 0 };
        args.planner_mark_rule = Some(crate::shared::prefix::MarkRule { lanes: 1, entries: 0, budget_bytes: 0, host: false });
        for (host, fp8_projections, fp8_head, attention_rows, capacities) in [
            (false, false, true, None, [101_973_491_712; 2]),
            (true, false, true, None, [32 << 30, 101_973_491_712]),
            (false, true, true, None, [101_973_491_712, 32 << 30]),
            (false, false, false, None, [101_973_491_712; 2]),
            (false, false, true, Some(64), [101_973_491_712; 2]),
        ] {
            args.attention_plan_rows = attention_rows;
            let reduction = super::super::attention_plan(&args, mtp)?;
            let manifests = qwen4::dual_program_manifests(&manifest,
                capacities.map(|bytes| cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", bytes).sms), reduction, args.kv_format, args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On)?;
            args.fp8_decode = fp8_projections;
            args.mtp_fp8_head = fp8_head;
            args.token_io.embed_placement = if host { crate::shared::token_io::EmbedPlacement::Host }
                else { crate::shared::token_io::EmbedPlacement::Gpu };
            let report = plan_input.plan(&PlanOptions { placement: ExpertPlacement::Local,
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: capacities.to_vec(),
                    context_tokens: 131072, prefill_rows: 64, concurrency: 8, state_slots: Some(8),
                    prefix_slots: Some(0), native_mtp_layers: args.mtp, host_embedding: host,
                    qwen_attention_plan_rows: attention_rows,
                    qwen_representation: cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation { fp8_projections, fp8_head },
                    workspace_manifest: Some(manifest_path.clone()), ..Default::default() }), ..Default::default() })?;
            assert!(report.placement_supported, "{:?}", report.hints);
            assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
            let layout = report.memory_layout.unwrap();
            let weights = super::dual_weights(&args, &checkpoint, &cfg, 4, mtp,
                cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
            let experts = super::dual_experts(&args, &catalog, 4)?;
            let mut fixed = weights.fixed;
            if mtp { fixed.extend(qwen4::dual_draft_demands(&catalog, &lib, args.prefill_rows as u64)?); }
            let admission = super::inputs(&args, &cfg, 4, mtp, false, Some(&manifests[0]), None, 0)?;
            let host_embedding = if host {
                u64::try_from(cuteafd_loader_qwen4::families::qwen4::weight_layout::embedding_table_bytes(&checkpoint)?)?
            } else { 0 };
            let (runtime, solved) = qwen4::dual_admitted(&qwen4::QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None,
        experts: Some(qwen4::QwenExperts::read(&catalog, &lib, 4, 2, cuteafd_loader_placement::placement::AttentionPlacement::Layers, args.prefill_rows.max(64) as u64)?), blas_head: crate::shared::target_head::TargetHead::configured().blas_head(!args.mtp_fp8_head),
        resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072), owner_manifests: manifests.each_ref().map(Some), admission,
                gpus: [0, 1].map(|rank| GpuBudget { capacity_bytes: capacities[rank],
                    reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("qwen4"), baseline: Baseline::Measured { free_bytes: capacities[rank]
                        - layout.devices[rank].items.iter().filter(|item| item.group == "context+modules")
                            .map(|item| item.bytes).sum::<u64>() } }),
                arenas: &weights.arenas, layer_experts: &experts.costs,
                layer_extra: &weights.layer_extra, fixed, tp2_workspace: [0; 2],
                pending_code_bytes: [0; 2], mark_slots: 0, max_context: 131072, requested_pool: None,
                spark_ranks: 0, onboard: Onboard::Auto,
                host: super::host_owners_with_memory(&args, &cfg, 4, mtp, 2, false, 0, false, None,
                    host_embedding, cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, &[], None)?, encoders: Default::default() })?;
            assert_eq!(solved.pool_policy, report.phase_ledger.as_ref().unwrap().pool_policy);
            // The layout target is uniform; an automatic pool then grows into memory.
            assert_eq!(solved.pool_policy.as_ref().unwrap().target(), 2 << 20);
            assert_eq!(runtime.pool_tokens, layout.pool_tokens);
            assert_eq!(runtime.tp2.unwrap().layers, 4);
            assert!(layout.notes.contains(&format!("placement: {}", runtime.summary())));
            for rank in 0..2 {
                // TP2 samples free memory after the resident upload: the plan's
                // `context+modules` bytes are what the runtime sees already
                // occupied, and it charges them as one named owner at exactly
                // those bytes. Every other runtime item is a plan item.
                let sampled = layout.devices[rank].items.iter().filter(|item| item.group == "context+modules")
                    .map(|item| item.bytes).sum::<u64>();
                let planned = layout.devices[rank].items.iter().filter(|item| item.group != "context+modules")
                    .cloned().collect::<Vec<_>>();
                let mut actual = runtime.items[rank].clone();
                let index = actual.iter().position(|item| item.group.starts_with("sampled baseline: Qwen context and selected modules"))
                    .unwrap_or_else(|| panic!("rank {rank}: no measured-occupancy owner in {actual:?}"));
                let owner = actual.remove(index);
                assert_eq!(owner.bytes, sampled,
                    "rank {rank}: the owner charges the sampled bytes, not a second estimate");
                assert_eq!(actual, planned, "rank {rank}, MTP={mtp}, attention={attention_rows:?}");
            }
        }
        std::fs::remove_file(packages[1].join("m80/v41_exl3.json"))?;
        assert!(super::dual_experts(&args, &catalog, 4).is_err());
        }
        Ok(())
    }

    #[test]
    fn planner_equals_runtime_qwen4() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_loader::{plan::plan, plan::testing};
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions};
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_placement::{placement::Baseline, placement::ResidentWeights};
        use cuteafd_loader_qwen4::placement::families::qwen4;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            engine: super::super::EngineArgs,
        }
        let snapshot = tempfile::tempdir()?;
        // One full GDN/GQA cycle, with the same native target and expert owners
        // the live single-GPU executor retains before pool admission.
        let config = testing::qwen4_config(4);
        let (mut tensors, metadata) = testing::qwen4_exl3(4, 4);
        tensors.extend(testing::qwen4_coordinator(&config, false));
        testing::write_snapshot(snapshot.path(), &config, &tensors, None);
        testing::write_quantize_config(snapshot.path(), &metadata);
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::read(snapshot.path())?;
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(snapshot.path())?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(snapshot.path(), cuteafd_loader_qwen4::FAMILIES)?;
        let input = testing::BudgetedPlanInput::open(snapshot.path())?;
        for (capacity, kv_format) in [32_u64 << 30, 101_973_491_712].into_iter().flat_map(|capacity|
            [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8].map(|format| (capacity, format))) {
            for (pool, concurrency) in [None, Some(32768)].into_iter()
                .flat_map(|pool| [16, 17, 64].map(|c| (pool, c))) {
                let context = pool.unwrap_or(131072);
                let report = input.plan(&PlanOptions {
                    placement: ExpertPlacement::Local,
                    layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![capacity], context_tokens: context,
                        pool_tokens: pool, qwen_kv: kv_format, concurrency, state_slots: Some(concurrency), prefix_slots: Some(0),
                        // A device-only parity fixture: no host prefix tier, so the
                        // runtime's no-prefix engine args declare the same owners.
                        host_cache_bytes: Some(0),
                        ..Default::default() }), ..Default::default()
                })?;
                assert!(report.placement_supported, "{}", cuteafd_loader_plan::plan::render(&report));
                let layout = report.memory_layout.unwrap();
                let device = &layout.devices[0];
                assert!(device.items.iter().any(|i| i.group == "weight arena" && i.bytes > 0));
                let baseline = device.items.iter().filter(|item| item.group == "context+modules")
                    .map(|item| item.bytes).sum::<u64>();
                // The fixture has no manifest, so the planner's prefill rows are
                // its default; hand the runtime exactly the plan's shape so both
                // price the same workspaces.
                let prefill_rows = report.prefill_span_rows.unwrap_or(4096).to_string();
                let mut args = Cli::try_parse_from(["serve", "--snapshot", snapshot.path().to_str().unwrap(),
                    "--native-lib", "/nonexistent/lib.so", "--max-context-tokens", &context.to_string(),
                    "--slots", &concurrency.to_string(), "--prefill-rows", &prefill_rows,
                    "--prefill-waves", "1",
                    "--pool-tokens", &pool.unwrap_or(0).to_string(), "--gqa-kv-cache", &kv_format.to_string()])?.engine;
                args.planner_mark_rule = Some(crate::shared::prefix::MarkRule { lanes: 1, entries: 0, budget_bytes: 0, host: false });
                let inputs = super::inputs(&args, &cfg, cfg.layers, false, false, None, None, 0)?;
                let arenas = cuteafd_loader_qwen4::families::qwen4::weight_layout::coordinator_arenas(&checkpoint,
                    &cfg, &vec![0; cfg.layers], 1, false, Default::default(),
                    cuteafd_loader_qwen4::families::qwen4::weight_layout::embedding_table_bytes(&checkpoint)?)?
                    .into_iter().map(|(_, arena)| arena).collect();
                let planned = qwen4::QwenInputs { decode_graphs: true, target_pool: None,
                    experts: Some(qwen4::QwenExperts::headers(&catalog, cfg.layers, 1, cuteafd_loader_placement::placement::AttentionPlacement::Layers, inputs.prefill_rows)?),
                    onboard: Default::default(), arenas, expert_arenas: vec![], preallocation: true, future: vec![],
                    blas_head: crate::shared::target_head::TargetHead::configured().blas_head(!args.mtp_fp8_head),
                    loaded_weights: ResidentWeights(0), resident_weight_limit: Some(ResidentWeights::DEFAULT_LIMIT),
                    spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16,
                    context: cuteafd_loader_placement::placement::planner::Context::pinned(context), admission: inputs,
                    capacity_bytes: capacity, baseline: Baseline::Measured { free_bytes: capacity - baseline },
                    pending_code_bytes: 0, max_context: context, requested_pool: pool, spark_ranks: 0,
                    // The production host builder plus the planner's mapped-table
                    // placement, so both contracts charge the same pinned upload
                    // owners and their mapped-buffer page tables.
                    host: {
                        let mut host = super::host_owners_with_memory(&args, &cfg, cfg.layers, false, 1, false, 0,
                            false, None, 0,
                            cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, &[], None)?;
                        host.table_reactor = cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(
                            report.mapped_placement.mapped) as u64;
                        host.preloaded_tables = report.mapped_placement.preloaded_bytes;
                        host
                    },
                    encoders: Default::default() };
                // The graph reserve is one owner at the resolved capture shape,
                // charged once before KV sizing.
                let (placement, solved) = qwen4::admitted(&planned)?;
                assert_eq!(solved.pool_policy, report.phase_ledger.as_ref().unwrap().pool_policy);
                assert_eq!(placement.pool_tokens, layout.pool_tokens);
                assert!(device.items.iter().any(|item| item.group == "graph reserve: qwen4.graphs.0"),
                    "the plan charges the graph reserve");
                assert!(!device.items.iter().any(|item| item.group == "startup graphs"),
                    "the declared startup-graph owner is gone");
                // The single-flavor sample is taken after the resident upload,
                // so the whole measured occupancy is one named owner at the
                // bytes the plan names for them; host embeddings are not mapped
                // in this fixture (`QwenHost::ample` sets none). Every other
                // runtime item is the plan's own item.
                let mut measured = Vec::new();
                for item in &placement.items[0] {
                    if item.group.starts_with("sampled baseline: Qwen context and selected modules") {
                        measured.push(item);
                    } else {
                        assert!(device.items.contains(item), "runtime item absent in plan: {item:?}");
                    }
                }
                assert_eq!(measured.len(), 1, "the sampled occupancy is one named owner");
                assert_eq!(measured[0].bytes, baseline,
                    "the owner charges the sampled bytes, not a second estimate");
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_single_wave_admits_unit_uploads_without_sparks() -> anyhow::Result<()> {
        use clap::Parser;
        use super::super::engine::{validate_admitted_host, HostUploadFlags, PAGE_ROWS, UNIT_PAGES};
        use super::HostWorkspaceBytes;
        #[derive(Parser)]
        struct Cli { #[command(flatten)] engine: super::super::EngineArgs }
        let mut cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(
            &cuteafd_loader_placement::plan::testing::qwen4_config(4))?;
        cfg.mtp_layers = 1;
        let mut args = Cli::parse_from(["test", "--snapshot", ".", "--native-lib", "native.so",
            "--local-experts", "--prefill-rows", "4096", "--prefill-waves", "1"]).engine;
        let pages = args.prefill_rows / PAGE_ROWS;
        let pools = pages / UNIT_PAGES;
        for explicit in [false, true] {
            args.prefill_units = explicit.then_some(4096);
            let units = args.prefill_shape()?.map_or(0, |shape| shape.waves as usize);
            assert_eq!(units, usize::from(explicit));
            for mtp in [false, true] {
                let host = super::host_owners_with_memory(&args, &cfg, 4, mtp,
                    1, false, 0, false, None, 0, (1 << 40, 1 << 40), &[], None)?;
                let flags = HostUploadFlags::new(cfg.architecture, 1, false, mtp, true);
                let prefill = flags.workspace(&cfg, 4096, false, pages, pools, units, 1)?;
                let mut tables = vec![("qwen4/owner-0/prefill/staging".into(), prefill.staging)];
                if explicit && mtp {
                    let draft = HostWorkspaceBytes::mtp(&cfg, 4096, pages, pools, units)?;
                    tables.push(("qwen4/owner-0/mtp-prefill/staging".into(), draft.staging));
                    tables.push(("qwen4/owner-0/mtp-prefill/pinned-logits".into(), draft.logits));
                } else {
                    assert!(host.mtp_upload.is_none());
                    assert_eq!(host.mtp_pinned_logits, 0);
                }
                validate_admitted_host(&host, &tables, 0, pools as u64)?;
            }
        }
        Ok(())
    }

    #[test]
    fn spark_layouts_admit_the_separate_mtp_logits_landing() -> anyhow::Result<()> {
        use clap::Parser;
        use super::super::engine::validate_admitted_host;
        use super::HostWorkspaceBytes;
        #[derive(Parser)]
        struct Cli { #[command(flatten)] engine: super::super::EngineArgs }
        let mut cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(
            &cuteafd_loader_placement::plan::testing::qwen4_config(4))?;
        cfg.mtp_layers = 1;
        // Two requested RTX cards with Sparks still use one attention owner.
        for requested_gpus in [1, 2] {
            for sparks in [0, 1, 4] {
                for mtp in [false, true] {
                    let mut args = Cli::parse_from(["test", "--snapshot", ".", "--native-lib", "native.so"]).engine;
                    args.prefill_rows = if sparks > 0 { 2752 } else { 4096 };
                    args.prefill_waves = if sparks > 0 { 3 } else { 1 };
                    args.local_experts = sparks == 0;
                    args.peers = (sparks > 0).then(|| (0..sparks).map(|rank| format!("host{rank}:9000")).collect::<Vec<_>>().join(","));
                    let owners = if sparks == 0 { requested_gpus } else { 1 };
                    let spark_caps = vec![128u64 << 30; sparks];
                    let host = super::host_owners_with_memory(&args, &cfg, 4, mtp,
                        owners, false, sparks, false, None, 0, (1 << 40, 1 << 40), &spark_caps, None)?;
                    let expected = if sparks > 0 && mtp { cfg.vocab_size as u64 * 4 } else { 0 };
                    assert_eq!(host.mtp_pinned_logits, expected);
                    assert_eq!(host.pinned_logits, owners as u64 * 65 * cfg.vocab_size as u64 * 4);
                    if expected > 0 {
                        let exact = HostWorkspaceBytes::mtp(&cfg, 2752, 16, 1, 3)?;
                        let tables = [("qwen4/owner-0/mtp-prefill/pinned-logits".into(), exact.logits)];
                        validate_admitted_host(&host, &tables, 0, 1)?;
                        let over = [(tables[0].0.clone(), exact.logits + 1)];
                        assert!(validate_admitted_host(&host, &over, 0, 1).is_err());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn live_host_owners_must_fit_what_the_recipe_admitted() -> anyhow::Result<()> {
        use super::super::engine::validate_admitted_host;
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(4))?;
        let mut host = cuteafd_loader_qwen4::placement::families::qwen4::QwenHost::ample(&cfg, 1, 4096)?;
        host.pinned_logits = 1000;
        host.prefix_quota = 1 << 30;
        let units = 2048;
        let [prefill, decode] = host.uploads[0];
        let exact = [("qwen4/owner-0/prefill/staging".to_string(), prefill.at(units).unwrap()),
            ("qwen4/owner-0/decode/staging".to_string(), decode.at(units).unwrap()),
            ("qwen4/owner-0/decode/pinned-logits".to_string(), 600),
            ("qwen4/owner-0/prefill/pinned-logits".to_string(), 400)];
        validate_admitted_host(&host, &exact, 1 << 30, units)?;
        let mut over = exact.to_vec();
        over[0].1 += 1;
        assert!(validate_admitted_host(&host, &over, 0, units).unwrap_err().to_string().contains("prefill/staging"));
        let mut logits = exact.to_vec();
        logits[2].1 += 1;
        assert!(validate_admitted_host(&host, &logits, 0, units).unwrap_err().to_string().contains("pinned logits"));
        assert!(validate_admitted_host(&host, &exact, (1 << 30) + 1, units).unwrap_err().to_string().contains("host prefix"));
        // A second owner or an unadmitted PLE owner refuses rather than passing silently.
        let peer = [("qwen4/owner-1/decode/staging".to_string(), 1)];
        assert!(validate_admitted_host(&host, &peer, 0, units).is_err());
        let ple = [("mapped-table/row-cache".to_string(), 1)];
        assert!(validate_admitted_host(&host, &ple, 0, units).is_err());
        Ok(())
    }

    #[test]
    fn moe_mtp_report_projects_whole_rank0_and_refuses_rank1_or_spark_owners() -> anyhow::Result<()> {
        use crate::shared::draft::report::{self, Kind, Placement, Rank};
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::Device as PlanDevice, placement::planner::Domain, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase};
        let draft_life = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        let alloc = |id: &str, rank: u8, bytes: u64, cat: Category| {
            Allocation::buffer(id, Location::coordinator(rank), bytes, draft_life, cat, "qwen4_moe mtp")
        };
        let target_alloc = Allocation::buffer(
            "qwen4moe:fp8.rtx.rank0.serial.scratch",
            Location::coordinator(0),
            999 << 20,
            Lifetime::RESIDENT,
            Category::Workspace,
            "target slot",
        );
        let rank0_only = report::tests::plan(vec![
            target_alloc.clone(),
            alloc("qwen4/mtp/rank0", 0, 100 << 20, Category::Weights),
            alloc("qwen4moe.rtx0.mtp.qsa-kv-and-index", 0, 16 << 20, Category::Kv),
            alloc("qwen4moe.rtx0.mtp.sequence-state", 0, 2 << 20, Category::Kv),
            alloc("qwen4moe.rtx0.mtp.prefill-step-workspace", 0, 8 << 20, Category::Workspace),
            alloc("qwen4moe.rtx0.mtp.drafts", 0, 16 << 10, Category::Drafter),
            alloc("qwen4moe:fp8.mtp.rtx.tp1.rank0", 0, 800 << 20, Category::Drafter),
            alloc("qwen4moe:fp8.rtx.rank0.mtp.serial.scratch", 0, 12 << 20, Category::Workspace),
        ]);
        let expected_bytes = ((100 + 16 + 2 + 8 + 800 + 12) << 20) + (16 << 10);
        for devices in [&[0i32][..], &[0, 1][..]] {
            let whole = super::moe_mtp_report(devices, &rank0_only)?;
            assert_eq!(whole.kind, Kind::Mtp);
            assert_eq!(whole.placement, Some(Placement::Whole), "devices={devices:?}");
            assert_eq!(whole.ranks, vec![Rank::CudaRank(0)], "devices={devices:?}");
            assert_eq!(whole.arena_bytes, vec![expected_bytes], "devices={devices:?}");
        }

        let mc = report::tests::plan(vec![
            alloc("experts.exl3.gpu.0.target", 0, 500 << 20, Category::Experts),
            alloc("experts.exl3.gpu.0.draft", 0, 400 << 20, Category::Drafter),
            alloc("qwen4moe:exl3.rtx0.mtp.scratch", 0, 12 << 20, Category::Drafter),
        ]);
        assert_eq!(super::moe_mtp_report(&[0, 1], &mc)?.arena_bytes, vec![412 << 20]);

        // Fail closed if any non-zero RTX rank or Spark rank carries an MTP allocation.
        for misplaced in [
            alloc("qwen4moe:exl3.rtx1.mtp.scratch", 1, 12 << 20, Category::Workspace),
            alloc("qwen4moe:exl3.rtx1.mtp", 1, 12 << 20, Category::Workspace),
            alloc("experts.exl3.gpu.1.draft", 1, 400 << 20, Category::Drafter),
            Allocation::buffer("experts.exl3.spark.0.draft",
                Location { device: PlanDevice::Spark(0), domain: Domain::Managed },
                400 << 20, draft_life, Category::Drafter, "weight arena"),
        ] {
            let bad = report::tests::plan(vec![
                alloc("experts.exl3.gpu.0.draft", 0, 400 << 20, Category::Drafter),
                misplaced,
            ]);
            let err = super::moe_mtp_report(&[0, 1], &bad).unwrap_err();
            assert!(err.to_string().contains("must stay Whole on rank 0"), "{err}");
        }
        let bad_rank1 = report::tests::plan(vec![
            target_alloc.clone(),
            alloc("qwen4/mtp/rank0", 0, 100 << 20, Category::Weights),
            alloc("qwen4moe:fp8.rtx.rank1.mtp.serial.scratch", 1, 12 << 20, Category::Workspace),
        ]);
        assert!(super::moe_mtp_report(&[0, 1], &bad_rank1).is_err());

        let bad_spark = report::tests::plan(vec![
            target_alloc,
            alloc("qwen4/mtp/rank0", 0, 100 << 20, Category::Weights),
            Allocation::buffer(
                "qwen4moe:fp8.mtp.spark.tp2.rank0",
                Location { device: PlanDevice::Spark(0), domain: Domain::Managed },
                400 << 20,
                draft_life,
                Category::Drafter,
                "disallowed spark mtp",
            ),
        ]);
        assert!(super::moe_mtp_report(&[0], &bad_spark).is_err());
        Ok(())
    }

    #[test]
    fn moe_dflash_report_projects_whole_rank0_with_tails_and_is_wired_into_startup() -> anyhow::Result<()> {
        use crate::shared::draft::report::{self, Kind, Placement, Rank};
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::{placement::planner as p, placement::planner::Allocation, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase};
        let draft_life = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        let alloc = |id: &str, rank: u8, bytes: u64, cat: Category| {
            Allocation::buffer(id, Location::coordinator(rank), bytes, draft_life, cat, "qwen4_moe dflash2")
        };
        let target_alloc = Allocation::buffer(
            "qwen4moe:fp8.rtx.rank0.serial.scratch",
            Location::coordinator(0),
            999 << 20,
            Lifetime::RESIDENT,
            Category::Workspace,
            "target slot",
        );
        let weights = alloc("qwen4moe.rtx0.dflash2.weights", 0, (2 << 20) + 1, Category::Drafter);
        let state = alloc("qwen4moe.rtx0.dflash2.state", 0, 256 << 20, Category::Drafter);
        let scratch = alloc("qwen4moe.rtx0.dflash2.scratch", 0, 64 << 20, Category::Drafter);
        let compact_head = alloc("qwen4moe.rtx0.compact-core.draft_head", 0, 16 << 20, Category::Drafter);
        let mut rank0_only = report::tests::plan(vec![
            target_alloc,
            weights.clone(),
            state,
            scratch,
            compact_head,
        ]);
        rank0_only.facts.allocation_granularity.push(p::AllocationGranularity {
            id: "qwen4moe.rtx0.dflash2.weights.tail".into(),
            location: weights.location,
            lifetime: weights.lifetime,
            evidence: p::GranularityEvidence::Forecast,
            backings: vec![p::GranularityBacking { backing: weights.id, requests: vec![weights.bytes] }],
        });
        let expected_bytes = (4 + 256 + 64 + 16) << 20;
        for devices in [&[0i32][..], &[0, 1][..], &[5, 2][..]] {
            let whole = super::moe_drafter_report(false, true, devices, &rank0_only)?
                .expect("DFlash2 must emit a DrafterLayout");
            assert_eq!(whole.kind, Kind::Dflash2);
            assert_eq!(whole.placement, Some(Placement::Whole), "devices={devices:?}");
            assert_eq!(whole.ranks, vec![Rank::CudaRank(devices[0])], "devices={devices:?}");
            assert_eq!(whole.lead, Some(Rank::CudaRank(devices[0])), "devices={devices:?}");
            assert_eq!(whole.arena_bytes, vec![expected_bytes], "devices={devices:?}");
        }
        assert_eq!(super::moe_drafter_report(false, false, &[0], &rank0_only)?, None);

        // Verify Qwen4 MoE startup publishes the projected layout for both MTP and DFlash2.
        let body = include_str!("mod.rs")
            .split_once("\n    fn with_moe_engine_media_for<T>(")
            .unwrap()
            .1
            .split_once("\n    fn load_moe_owners<'a>(")
            .unwrap()
            .0;
        let compact: String = body.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            compact.contains("ifletSome(layout)=admission::moe_drafter_report(plan.mtp,draft_config.is_some(),&plan.devices,&solved)?{crate::shared::draft::report::publish(layout);}"),
            "Qwen4 MoE startup must publish moe_drafter_report for both MTP and DFlash2"
        );
        Ok(())
    }

}

#[cfg(test)]
mod dual_push_tests {
    use super::*;
    use anyhow::Context;

    /// The header-only dual staging charge equals each GPU's recorded
    /// `HostStaging` (the bound the receiving rank enforces) on the installed
    /// checkpoint, for every projection/head representation: a loader change
    /// that adds, moves or reshapes a staged source fails here, not at serving.
    #[test]
    #[ignore = "requires CUTEAFD_PUSH_QWEN4 (installed Qwen checkpoint) and an NVMe fixture directory"]
    fn installed_dual_staging_charge_equals_recorded_ranks() -> anyhow::Result<()> {
        use crate::shared::{experts::rtx::dense::{DenseLoad, RankLayout}, memory::device::Device};
        let Some(snapshot) = std::env::var_os("CUTEAFD_PUSH_QWEN4").map(std::path::PathBuf::from) else { return Ok(()) };
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        fixture.quiet_events(&library, true)?;
        for device in 0..2 { fixture.configure_memory(&library, device, 96usize << 30)?; }
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_qwen4::FAMILIES, &snapshot, true, true)?;
        let cfg = Qwen4Config::read(&snapshot)?;
        let owners = qwen4::dual_owners(cfg.layers);
        // The bundled tower's contribution (header-only, on GPU1 as the smoke places it).
        let spec = crate::shared::vision::TowerSpec::qwen(&snapshot, cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS)?;
        let tower = crate::shared::vision::push::tests::vision_records(1, &spec)?;
        anyhow::ensure!(!tower.steps.is_empty(), "the Qwen tower widens BF16 vectors");
        let mut arms = 0;
        for (fp8_decode, fp8_head) in [(false, false), (true, false), (false, true), (true, true)] {
            let load = std::rc::Rc::new(DenseLoad::push(&library));
            let loader = super::super::weights::Qwen4Loader { library: &library, checkpoint: &checkpoint, fp8_decode,
                fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax, stream: std::ptr::null_mut(), dense: load.clone(), arenas: None, half: None };
            let ranks: Vec<_> = (0..2).map(|id| (Device { library: &library, id }, std::ptr::null_mut())).collect();
            let model = loader.model_placed(&cfg, &owners, &ranks, true, fp8_head)?;
            let mut records = load.sink.as_ref().context("push sink")?.take_all();
            records.extend(tower.clone());
            let charged = dual_dense_staging(&checkpoint, &cfg, &owners, true, fp8_decode, fp8_head,
                &tower, [0, 1])?;
            for rank in 0..2 {
                let layout = RankLayout::new(records.operands.clone(), records.steps.clone(), rank as i32)?;
                let actual = layout.host_staging.bytes()? as u64;
                eprintln!("fp8_decode={fp8_decode} fp8_head={fp8_head} GPU{rank}: {} operands, {} steps, \
                    recorded staging {actual} B, charged {} B", layout.operands.len(), layout.steps.len(), charged[rank]);
                anyhow::ensure!(actual == charged[rank],
                    "GPU{rank} recorded staging {actual} B differs from the header charge {} B", charged[rank]);
            }
            drop(model);
            arms += 1;
        }
        anyhow::ensure!(arms == 4, "every representation arm ran");
        Ok(())
    }

    #[test]
    fn multiwave_shared_admission_matches_planner_on_auto_and_refuses_all_onboard() -> anyhow::Result<()> {
        use cuteafd_loader_placement::placement::{Baseline, Onboard, ResidentWeights};
        use cuteafd_loader_placement::plan::testing;
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        use cuteafd_loader_qwen4::placement::families::qwen4 as q4;
        use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QwenAdmissionInputs;

        let dir = tempfile::tempdir()?;
        let config = testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config)?;
        let mut tensors = cuteafd_loader_qwen4::plan::testing::qwen4_coordinator(&config, false);
        tensors.extend(testing::qwen4_exl3(4, 4).0);
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path())?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_qwen4::FAMILIES)?;

        // Single-GPU shared admission with 2 Sparks and 3 prefill waves (matching engine `preallocate`).
        let shape = PrefillShape { unit_rows: 2752, waves: 3 }.validate()?;
        let embedding = cuteafd_loader_qwen4::families::qwen4::weight_layout::embedding_table_bytes(&checkpoint)?;
        let rep = cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation::default();
        let arenas: Vec<_> = cuteafd_loader_qwen4::families::qwen4::weight_layout::coordinator_arenas(
            &checkpoint, &cfg, &vec![0; cfg.layers], 1, false, rep, embedding,
        )?.into_iter().map(|(_, a)| a).collect();
        let make_single = |onboard: Onboard, spark_ranks: usize| -> anyhow::Result<_> {
            let experts = q4::QwenExperts::headers(&catalog, cfg.layers, 1, cuteafd_loader_placement::placement::AttentionPlacement::Layers, shape.unit_rows)?;
            let inputs = q4::QwenInputs {
                decode_graphs: true, target_pool: None, experts: Some(experts), onboard,
                arenas: arenas.clone(), expert_arenas: vec![], preallocation: true, future: vec![],
                blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                loaded_weights: ResidentWeights::default(), resident_weight_limit: None,
                spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16,
                context: cuteafd_loader_placement::placement::planner::Context::pinned(32_768),
                admission: QwenAdmissionInputs {
                    prefill_shape: Some(shape), cfg: &cfg, layers: cfg.layers, mtp: false,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8, manifest: None,
                    prefill_rows: shape.slot_rows(), slots: 8, mark_bytes: 0, ple: None,
                    future_expert_bytes: 0, headroom: cuteafd_loader_placement::placement::reserve::gpu("qwen4"),
                    decode_rows: 64,
                },
                capacity_bytes: cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                baseline: Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                pending_code_bytes: 0, max_context: 32_768, requested_pool: Some(32_768),
                spark_ranks, host: q4::QwenHost::ample(&cfg, 1, 2752)?, encoders: Default::default(),
            };
            q4::admitted(&inputs)
        };

        // Engine Auto + 3 waves + 2 Sparks excludes all-onboarded (`count == 4`), solving 3 on RTX + 1 on Sparks.
        let (placed, _) = make_single(Onboard::Auto, 2)?;
        assert_eq!(placed.onboard_layers, cfg.layers - 1);
        assert!(placed.layers.iter().any(|l| l.experts == cuteafd_loader_placement::placement::ExpertHome::Spark));

        // Explicit all-onboarded or zero Sparks with 3 waves refuses with cause and remedy.
        let err_all = make_single(Onboard::Layers(cfg.layers), 2).unwrap_err().to_string();
        assert!(err_all.contains("unsupported prefill shape: 3 waves")
            && err_all.contains("all 4 routed layers are onboarded")
            && err_all.contains("RTX_EXPERT_LAYERS"), "{err_all}");
        let err_zero = make_single(Onboard::Auto, 0).unwrap_err().to_string();
        assert!(err_zero.contains("unsupported prefill shape: 3 waves")
            && err_zero.contains("add Spark expert ranks or set PREFILL_WAVES=1")
            && !err_zero.contains("lower RTX_EXPERT_LAYERS"), "{err_zero}");

        // Dual-GPU shared admission (`dual_admitted`, matching `dual.rs`) enforces the exact same rule.
        let dual_arenas = cuteafd_loader_qwen4::families::qwen4::weight_layout::dual_arenas(
            &checkpoint, &cfg, &q4::dual_owners(cfg.layers), false, rep, embedding,
        )?;
        let costs = q4::dual_expert_costs(&catalog, cfg.layers, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
        let resident = cuteafd_loader_qwen4::families::qwen4::resident::checkpoint_resident_bytes(&checkpoint, &cfg, cfg.layers, false, rep)?;
        let extra = q4::dual_ple_demands(&cfg, cfg.layers, &resident)?;
        let make_dual = |onboard: Onboard, spark_ranks: usize| -> anyhow::Result<_> {
            let experts = q4::QwenExperts::headers(&catalog, cfg.layers, 2, cuteafd_loader_placement::placement::AttentionPlacement::Layers, shape.unit_rows)?;
            let headroom = cuteafd_loader_placement::placement::reserve::gpu("qwen4");
            let inputs = q4::QwenDualInputs {
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
                decode_graphs: true, target_pool: None, experts: Some(experts),
                blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                resident_weight_limit: None,
                context: cuteafd_loader_placement::placement::planner::Context::pinned(32_768),
                owner_manifests: [None, None],
                admission: QwenAdmissionInputs {
                    prefill_shape: Some(shape), cfg: &cfg, layers: cfg.layers, mtp: false,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8, manifest: None,
                    prefill_rows: shape.slot_rows(), slots: 8, mark_bytes: 0, ple: None,
                    future_expert_bytes: 0, headroom, decode_rows: 64,
                },
                gpus: [0, 1].map(|_| cuteafd_loader_placement::placement::GpuBudget {
                    capacity_bytes: cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                    reserve_bytes: headroom,
                    baseline: Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                }),
                arenas: &dual_arenas, layer_experts: &costs, layer_extra: &extra, fixed: vec![],
                tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: 0, max_context: 32_768,
                requested_pool: Some(32_768), spark_ranks, onboard,
                host: q4::QwenHost::ample(&cfg, 2, 2752)?, encoders: Default::default(),
            };
            q4::dual_admitted(&inputs)
        };
        let (dual_placed, _) = make_dual(Onboard::Auto, 2)?;
        assert_eq!(dual_placed.onboard_layers, cfg.layers - 1);
        assert!(dual_placed.layers.iter().any(|l| l.experts == cuteafd_loader_placement::placement::ExpertHome::Spark));
        let dual_err = make_dual(Onboard::Layers(cfg.layers), 2).unwrap_err().to_string();
        assert!(dual_err.contains("unsupported prefill shape: 3 waves")
            && dual_err.contains("all 4 routed layers are onboarded"), "{dual_err}");

        // Review #3070 [IMPORTANT]: When remote Spark admission fails under Auto + peers + unset
        // waves (with valid Spark memory policy), `admit_qwen_with_local_fallback` recovers cleanly
        // to local 1 x 4096 (all layers onboarded); invalid SPARK_RESERVE fails closed; both failing
        // preserves both reasons.
        use clap::Parser;
        #[derive(Parser)]
        struct Parse {
            #[command(flatten)]
            engine: super::EngineArgs,
        }
        let remote_args = Parse::try_parse_from([
            "test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--peers", "127.0.0.1:19441,127.0.0.1:19442",
        ]).unwrap().engine;
        let mut local_args = remote_args.clone();
        local_args.peers = None;
        local_args.local_experts = true;
        let local_shape = PrefillShape { unit_rows: 4096, waves: 1 }.validate()?;
        let make_single_local = || -> anyhow::Result<_> {
            let experts = q4::QwenExperts::headers(&catalog, cfg.layers, 1, cuteafd_loader_placement::placement::AttentionPlacement::Layers, local_shape.unit_rows)?;
            let inputs = q4::QwenInputs {
                decode_graphs: true, target_pool: None, experts: Some(experts), onboard: Onboard::Auto,
                arenas: arenas.clone(), expert_arenas: vec![], preallocation: true, future: vec![],
                blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                loaded_weights: ResidentWeights::default(), resident_weight_limit: None,
                spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16,
                context: cuteafd_loader_placement::placement::planner::Context::pinned(32_768),
                admission: QwenAdmissionInputs {
                    prefill_shape: Some(local_shape), cfg: &cfg, layers: cfg.layers, mtp: false,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8, manifest: None,
                    prefill_rows: local_shape.slot_rows(), slots: 8, mark_bytes: 0, ple: None,
                    future_expert_bytes: 0, headroom: cuteafd_loader_placement::placement::reserve::gpu("qwen4"),
                    decode_rows: 64,
                },
                capacity_bytes: cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                baseline: Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                pending_code_bytes: 0, max_context: 32_768, requested_pool: Some(32_768),
                spark_ranks: 0, host: q4::QwenHost::ample(&cfg, 1, 4096)?, encoders: Default::default(),
            };
            q4::admitted(&inputs)
        };
        let spark_caps = [128u64 << 30; 2];
        let tight = cuteafd_core::memory_policy::MemoryPolicy { spark_cap: Some(512 << 20), ..Default::default() };
        tight.scoped(|| -> Result<()> {
            let (chosen_args, (placed, _)) = super::super::admit_qwen_with_local_fallback(
                remote_args.clone(), Some(local_args.clone()), &spark_caps,
                |cand| {
                    if cand.peers.is_some() {
                        anyhow::bail!("spark0 capacity exceeded under tight SPARK_MEMORY_CAP")
                    }
                    make_single_local()
                },
                |(_, solved)| solved,
            )?;
            assert!(chosen_args.peers.is_none() && chosen_args.local_experts);
            assert_eq!(placed.onboard_layers, cfg.layers);
            let combined = super::super::admit_qwen_with_local_fallback::<(cuteafd_loader_placement::placement::Placement, cuteafd_loader_placement::placement::planner::ResolvedPlan), anyhow::Error>(
                remote_args.clone(), Some(local_args.clone()), &spark_caps,
                |cand| {
                    if cand.peers.is_some() { anyhow::bail!("spark0 capacity exceeded") }
                    else { anyhow::bail!("rtx0 capacity exceeded") }
                },
                |(_, solved)| solved,
            ).unwrap_err().to_string();
            assert!(combined.contains("spark0 capacity exceeded")
                && combined.contains("local 1-wave fallback also failed: rtx0 capacity exceeded"), "{combined}");
            Ok(())
        })?;
        // Invalid SPARK_RESERVE (200 GiB > 128 GiB) fails closed without falling back to local.
        let invalid = cuteafd_core::memory_policy::MemoryPolicy { spark_reserve: Some(200 << 30), ..Default::default() };
        invalid.scoped(|| {
            let err = super::super::admit_qwen_with_local_fallback(
                remote_args.clone(), Some(local_args.clone()), &spark_caps,
                |cand| {
                    if cand.peers.is_some() { anyhow::bail!("spark0 reserve exceeds capacity") }
                    else { make_single_local() }
                },
                |(_, solved)| solved,
            ).unwrap_err().to_string();
            assert!(err.contains("spark0 reserve exceeds capacity")
                && !err.contains("local 1-wave fallback"), "{err}");
        });
        Ok(())
    }

    /// Review #3070 [IMPORTANT] engine parity for Qwen4 MoE: a kit lacking the SM121 Spark role
    /// fails `open_kit(true)`, and `resolve_moe_kit_with_local_fallback` recovers cleanly to
    /// local 1 x 4096 when Auto + `--peers` + unset `--prefill-waves` (while explicit 3w refuses).
    #[test]
    fn qwen4_moe_engine_missing_spark_role_falls_back_local() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;
        #[derive(Parser)]
        struct Parse {
            #[command(flatten)]
            engine: super::EngineArgs,
        }
        let hf: serde_json::Value = serde_json::from_str(
            include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"),
        )?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let make_args = |extra: &[&str]| -> super::EngineArgs {
            let mut argv = vec![
                "test", "--snapshot", "/unused", "--native-lib", "/unused",
                "--peers", "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444",
            ];
            argv.extend_from_slice(extra);
            Parse::try_parse_from(argv).unwrap().engine
        };

        // Auto + peers + unset waves: missing SM121 Spark role falls back to local 1 x 4096.
        let raw_auto = make_args(&[]);
        let mut saw_calls = Vec::new();
        let (chosen_args, chosen_plan, ()) = super::super::resolve_moe_kit_with_local_fallback(
            &raw_auto, &cfg, MountMode::DirectMount, super::super::MoeStartupMode::Public,
            true, true,
            |require_spark| {
                saw_calls.push(require_spark);
                if require_spark { anyhow::bail!("missing SM121 Spark role table") } else { Ok(()) }
            },
        )?;
        assert_eq!(saw_calls, vec![true, false]);
        assert!(chosen_args.peers.is_none() && chosen_args.local_experts);
        assert_eq!((chosen_plan.shape.sparks, chosen_plan.shape.prefill_waves, chosen_plan.shape.prefill_rows),
            (0, 1, 4096));

        // Explicit --prefill-waves 3 disables local fallback and refuses cleanly.
        let raw_3w = make_args(&["--prefill-waves", "3"]);
        let err = super::super::resolve_moe_kit_with_local_fallback(
            &raw_3w, &cfg, MountMode::DirectMount, super::super::MoeStartupMode::Public,
            true, false,
            |require_spark| {
                if require_spark { anyhow::bail!("missing SM121 Spark role table") } else { Ok(()) }
            },
        ).unwrap_err().to_string();
        assert!(err.contains("missing SM121 Spark role table"), "{err}");
        Ok(())
    }

}

#[cfg(test)]
mod head_split_host_prefix_tests {
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_engine::prefix::{FamilyLayout, MarkStore, ReuseRule};
    use cuteafd_loader_qwen4::{families::qwen4::Qwen4Config, placement::families::qwen4::host};

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)] prefix: crate::shared::prefix::PrefixArgs,
        #[command(flatten)] engine: super::super::EngineArgs,
    }

    /// Review #3387: the head split's snapshots hold both GPUs' halves, each with its own index keys and tails.
    /// Admission must charge the host tier at those strides, or the runtime's automatic quota (whenever it
    /// stays below the 32 GiB cap) exceeds the admitted one and `validate_admitted_host` refuses the launch.
    #[test]
    fn head_split_host_prefix_admits_what_the_runtime_resolves() -> anyhow::Result<()> {
        use clap::Parser;
        let mut config = cuteafd_loader_placement::plan::testing::qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        let cfg = Qwen4Config::from_hf(&config)?;
        anyhow::ensure!(cfg.mtp_layers == 1, "the test model has its MTP layer");
        let memory = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram;
        let mut below_cap = 0;
        for kv in [GqaRowServingLayout::Fp8, GqaRowServingLayout::Bf16] {
            for (concurrency, context) in [(1usize, 32_768usize), (1, 131_072), (4, 131_072), (16, 131_072)] {
                let cli = Cli::try_parse_from(["serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
                    "--slots", &concurrency.to_string(), "--max-context-tokens", &context.to_string(),
                    "--gqa-kv-cache", &kv.to_string(), "--host-cache-bytes", "auto"])?;
                let (mut args, mut prefix) = (cli.engine, cli.prefix);
                prefix.resolve_entries(concurrency);
                args.planner_host_prefix = Some((prefix.clone(), concurrency));
                let decode_rows = args.resolved_decode_rows(args.slots.max(1) as u64)?;
                // What the runtime resolves over the head split's own layout (Qwen4Prefix::geometry, pinned to
                // prefix_geometry_heads by the engine_heads fixture test).
                let geometry = host::prefix_geometry_heads(&cfg, cfg.layers, true, kv, decode_rows)
                    .map_err(|refusal| anyhow::anyhow!("{refusal}"))?;
                let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(false, true),
                    page_rows: usize::try_from(geometry.unit_rows)?, pages: 1, page_bytes: usize::try_from(geometry.page_bytes)?,
                    mark_bytes: usize::try_from(geometry.mark_bytes)?, draft_bytes: 0, rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena, page_owners: Default::default(), draft_page_bytes: 0 };
                let runtime = prefix.resolve_host_config_with(layout, context, concurrency,
                    || Ok(crate::shared::prefix::budget::HostMemory { total: memory.0, available: memory.1 }))?
                    .expect("an automatic host tier").bytes;
                let quota = |heads| super::host_owners_with_memory(&args, &cfg, cfg.layers, true, 2, heads, 0, false, None, 0, memory, &[], None)
                    .map(|host| host.prefix_quota);
                let (split, whole) = (quota(true)?, quota(false)?);
                assert!(runtime <= split, "{kv} C{concurrency}/{context}: runtime {runtime} above admitted {split}");
                assert_eq!(split, runtime, "{kv} C{concurrency}/{context}");
                if runtime < cuteafd_core::prefix::default_host_cache_bytes(memory.0) {
                    // Below the cap the whole-layer price was too small: the old admission refused at startup.
                    assert!(whole < runtime, "{kv} C{concurrency}/{context}: whole {whole}, runtime {runtime}");
                    below_cap += 1;
                }
                // Marks: one stride over both GPUs, as Qwen4Prefix stores it.
                let slots = args.planned_mark_slots(geometry.mark_bytes)?;
                assert_eq!(super::inputs(&args, &cfg, cfg.layers, true, true, None, None, 0)?.mark_bytes, slots * geometry.mark_bytes);
            }
        }
        assert!(below_cap >= 6, "the cases below the 32 GiB cap: {below_cap}");
        Ok(())
    }

    /// `#1623` R2 Finding 2: verifies Qwen4 `host_owners_with_memory` finalizes `kv_tier_host` and
    /// `QwenHost::components()` (`host.prefix.*` allocations) using actual solved `spark_kv_units`
    /// (small remaining Spark capacity vs hardcoded 128 GiB presolve) and CLI `--prefix-cache-min-tokens 8192`
    /// on both 1-GPU (`Layers`) and 2-GPU (`Heads`).
    #[test]
    fn qwen4_host_owners_finalizes_small_spark_capacity_and_cli_min_tokens_8192() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_core::prefix::KvTierPlanMode;
        use cuteafd_loader_placement::placement::planner::{ComponentKind, Location};

        let mut config = cuteafd_loader_placement::plan::testing::qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        let cfg = Qwen4Config::from_hf(&config)?;
        let memory = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram;

        let prefix_chunks = |host: &cuteafd_loader_qwen4::placement::families::qwen4::QwenHost| -> anyhow::Result<Vec<u64>> {
            let mut chunks: Vec<u64> = host
                .components(64)?
                .into_iter()
                .filter_map(|c| match c.kind {
                    ComponentKind::Allocation { template, .. }
                        if template.location == Location::PINNED
                            && template.id.starts_with("qwen.host.prefix.") =>
                    {
                        c.bytes.at(64).ok()
                    }
                    _ => None,
                })
                .collect();
            chunks.sort_unstable();
            Ok(chunks)
        };

        for (owners, heads) in [(1usize, false), (2, true)] {
            // 1. Small finalized Spark capacity (16 units) vs presolve 128 GiB/rank:
            let cli = Cli::try_parse_from([
                "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
                "--slots", "4", "--max-context-tokens", "131072",
                "--kv-tier", "spark", "--host-cache-bytes", "auto",
                "--prefix-cache-entries", "64", "--prefix-cache-min-tokens", "64",
            ])?;
            let (mut args, mut prefix) = (cli.engine, cli.prefix);
            prefix.resolve_entries(4);
            args.planner_host_prefix = Some((prefix.clone(), 4));
            let decode_rows = args.resolved_decode_rows(4)?;
            let geom = if heads {
                host::prefix_geometry_heads(&cfg, cfg.layers, true, args.kv_format, decode_rows)?
            } else {
                host::prefix_geometry(&cfg, cfg.layers, true, args.kv_format)?
            };
            let presolve = super::host_owners_with_memory(
                &args, &cfg, cfg.layers, true, owners, heads, 4, false, None, 0, memory,
                &[128u64 << 30; 4], None,
            )?;
            let finalized = super::host_owners_with_memory(
                &args, &cfg, cfg.layers, true, owners, heads, 4, false, None, 0, memory,
                &[128u64 << 30; 4], Some(16),
            )?;
            let presolve_plan = presolve.kv_tier_host.expect("presolve kv_tier_host");
            let final_plan = finalized.kv_tier_host.expect("finalized kv_tier_host");
            let expected = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                KvTierPlanMode::Spark,
                finalized.prefix_quota,
                false,
                16,
                geom,
                64,
                Some(64),
            )?;
            assert_eq!(final_plan, expected);
            assert!(
                final_plan.total_pinned_bytes < presolve_plan.total_pinned_bytes,
                "owners={owners} heads={heads}: small Spark units (16) must shrink admitted mark vault ({} vs presolve {})",
                final_plan.total_pinned_bytes,
                presolve_plan.total_pinned_bytes
            );
            let mut expected_chunks = final_plan.pinned_chunk_sizes();
            expected_chunks.sort_unstable();
            assert_eq!(prefix_chunks(&finalized)?, expected_chunks);

            // 2. Non-default CLI `--prefix-cache-min-tokens 8192` under both host-ddr5 and spark
            //    (plus `--prefix-cache-min-tokens 65536` on HostDdr5, where Qwen4's 3:1 GDN-to-GQA
            //    mark ratio hits the 25% HostDdr5 mark-share cap around ~25k tokens/mark):
            for (tier_str, mode, spark_ranks, spark_units, high_min_str, high_min) in [
                ("host-ddr5", KvTierPlanMode::HostDdr5, 0usize, Some(0u64), "65536", 65536u64),
                ("spark", KvTierPlanMode::Spark, 4, Some(256), "8192", 8192u64),
            ] {
                let make_host = |min_str: &str| -> anyhow::Result<cuteafd_loader_qwen4::placement::families::qwen4::QwenHost> {
                    let cli = Cli::try_parse_from([
                        "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
                        "--slots", "4", "--max-context-tokens", "131072",
                        "--kv-tier", tier_str, "--host-cache-bytes", "8GiB",
                        "--prefix-cache-entries", "64", "--prefix-cache-min-tokens", min_str,
                    ])?;
                    let (mut a, mut p) = (cli.engine, cli.prefix);
                    p.resolve_entries(4);
                    a.planner_host_prefix = Some((p, 4));
                    super::host_owners_with_memory(
                        &a, &cfg, cfg.layers, true, owners, heads, spark_ranks, false, None, 0, memory,
                        &vec![128u64 << 30; spark_ranks], spark_units,
                    )
                };

                let h_64 = make_host("64")?;
                let h_8192 = make_host("8192")?;
                let h_high = make_host(high_min_str)?;
                let plan_64 = h_64.kv_tier_host.expect("64 plan");
                let plan_8192 = h_8192.kv_tier_host.expect("8192 plan");
                let plan_high = h_high.kv_tier_host.expect("high min_tokens plan");
                assert_eq!(
                    plan_8192,
                    cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                        mode, h_8192.prefix_quota, true, spark_units.unwrap_or(0), geom, 64, Some(8192),
                    )?
                );
                assert_eq!(
                    plan_high,
                    cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                        mode, h_high.prefix_quota, true, spark_units.unwrap_or(0), geom, 64, Some(high_min),
                    )?
                );
                assert!(
                    plan_high.effective_tokens_per_mark > plan_64.effective_tokens_per_mark,
                    "owners={owners} heads={heads} mode={mode:?}: min_tokens={high_min} must raise effective_tokens_per_mark ({} vs {})",
                    plan_high.effective_tokens_per_mark,
                    plan_64.effective_tokens_per_mark
                );
                assert!(
                    plan_high.mark_slots() < plan_64.mark_slots(),
                    "owners={owners} heads={heads} mode={mode:?}: min_tokens={high_min} must shrink mark slots ({} vs {})",
                    plan_high.mark_slots(),
                    plan_64.mark_slots()
                );
                let mut expected_8192 = plan_8192.pinned_chunk_sizes();
                expected_8192.sort_unstable();
                assert_eq!(prefix_chunks(&h_8192)?, expected_8192);
                let mut expected_high = plan_high.pinned_chunk_sizes();
                expected_high.sort_unstable();
                assert_eq!(prefix_chunks(&h_high)?, expected_high);
            }
        }
        Ok(())
    }
}
