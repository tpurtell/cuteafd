//! ERNIE 5.5 Flash `cuteafd plan --layout` over the family's CPU solver
//! (`families::ernie55_flash::fit`).
use super::Model;
use crate::families::ernie55_flash::{fit, KvFormats};
use crate::placement::AttentionPlacement;
use crate::plan::{ExpertPlacement, PlanReport};
use cuteafd_core::memory_layout::MemoryLayout;

fn refused(report: &mut PlanReport, what: String, how: &str) -> MemoryLayout {
    report.refuse_placement(what.clone(), how);
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![what] }
}

pub(super) fn layout(model: &Model, input: &crate::plan::PlanInput, report: &mut PlanReport,
    opts: &mut crate::plan::layout::LayoutOptions, requested: ExpertPlacement) -> MemoryLayout {
    let ranks = requested.spark_ranks();
    report.bytes_by_owner.clear();
    if opts.host_embedding {
        return refused(report, "ERNIE 5.5 Flash keeps embed_tokens on the coordinator GPU; --embedding-placement host is unsupported".into(),
            "Use --embedding-placement gpu.");
    }
    // MLA-DSA layers are owned per layer; HCA stays replicated (no context or heads executor).
    match report.requested_attention {
        None | Some(AttentionPlacement::Layers) => report.attention_placement = AttentionPlacement::Layers,
        Some(other) => return refused(report,
            format!("ERNIE 5.5 Flash attention placement {other} is not planned: MLA-DSA layers are owned per layer \
                and HCA pages stay replicated"), "Use ATTENTION_PLACEMENT=auto or layers."),
    }
    // Target MLA uses the shared launch selector. E4's bundled ring is FP8 only.
    let formats = KvFormats { mla: opts.mla_kv, ..KvFormats::DEFAULT };
    let drafter = opts.native_mtp_layers > 0;
    let limits = fit::serving_prefill_limits(drafter, ranks);
    let prefill = match crate::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return crate::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let request = match fit::eager_request_from_layout(&model.cfg, input.checkpoint().core_view(), opts, ranks, report.decode_rows, prefill, formats) {
        Ok(request) => request,
        Err(error) => return refused(report, format!("ERNIE eager serving admission: {error}"),
            "Use exact prefix. Graphs and retained host are mutually exclusive. Unmeasured graphs require explicit per-rank GPU_GRAPH_RESERVE, fixed >=2M pool and explicit RTX expert layers; retained host requires those fixed placement settings and sufficient host quota."),
    };
    let mut solved = match fit::solve(&model.cfg, input, &model.experts, &request, opts.workspace_manifest.as_deref()) {
        Ok(solved) => solved,
        Err(error) => return refused(report, format!("ERNIE 5.5 Flash placement refused: {error}"),
            "Supported serving layouts are 2 RTX with 0 Sparks or 1 RTX with 2 Sparks. A compact core view frees GPU memory."),
    };
    // Retain the useful CPU projection; explicitly refuse deployment on
    // any topology without an executor, even if its projected bytes fit.
    if !fit::serving_topology(opts.rtx_bytes.len(), ranks) {
        let message = format!("ERNIE {} RTX + {ranks} Sparks is projection-only (no serving executor)", opts.rtx_bytes.len());
        report.refuse_placement(message.clone(), "Use 1 RTX + 2 Sparks or 2 RTX + 0 Sparks.");
        solved.notes.push(message);
    }
    report.bytes_by_owner.insert("routed expert weights".into(), model.experts.target_bytes());
    report.bytes_by_owner.insert("dSpark expert weights".into(), model.experts.draft_bytes());
    let widest = solved.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
        .map(|d| d.items.iter().filter(|item| item.category == cuteafd_core::memory_layout::Category::Experts)
            .map(|item| item.bytes).sum::<u64>()).max().unwrap_or(0);
    report.spark_rank_share = if model.experts.target_bytes() == 0 { 0.0 } else { widest as f64 / model.experts.target_bytes() as f64 };
    for (rank, &bytes) in solved.target_pinned.iter().enumerate() {
        report.bytes_by_owner.insert(format!("ernie55_flash.host.rank.{rank}.ordered_h2d"), bytes);
    }
    for (rank, draft) in solved.draft_ranks.iter().enumerate() {
        report.bytes_by_owner.insert(format!("ernie55_flash.host.rank.{rank}.draft.write_descriptors"), draft.write_descriptor_pinned as u64);
        report.bytes_by_owner.insert(format!("ernie55_flash.host.rank.{rank}.draft.hca_accept"), fit::VERIFY_META_BYTES as u64);
        report.bytes_by_owner.insert(format!("ernie55_flash.host.rank.{rank}.draft.proposal_wave"), draft.wave_pinned as u64);
    }
    for owner in solved.selector.iter().filter(|owner|
        owner.location == crate::placement::planner::Location::PINNED) {
        report.bytes_by_owner.insert(format!("ernie55_flash.host.{}", owner.id), owner.bytes);
    }
    for owner in &solved.spark_pinned {
        report.bytes_by_owner.insert(owner.id.clone(), owner.bytes);
    }
    report.onboard_layers = Some(solved.onboarded);
    report.solved_spark_expert_layers = Some(solved.spark.as_ref().map_or_else(Vec::new, |spark|
        spark.working.spark_layers.iter().map(|&layer| u32::try_from(layer).expect("ERNIE layer fits u32")).collect()));
    MemoryLayout { devices: solved.devices, pool_tokens: solved.pool_tokens, waste: Vec::new(), notes: solved.notes }
}
