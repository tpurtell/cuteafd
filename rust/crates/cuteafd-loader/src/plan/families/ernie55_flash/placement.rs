//! ERNIE 5.5 Flash `cuteafd plan --layout` over the family's CPU solver
//! (`families::ernie55_flash::fit`).
use super::Model;
use crate::families::ernie55_flash::{fit, KvFormats};
use crate::placement::{AttentionPlacement, Onboard};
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
    // The launch's logical KV choices. This build has no ERNIE KV launch key, so
    // the set is empty and each cache takes its family default (MLA fp8, dSpark
    // rings fp8); the shared MLA_KV_CACHE / DRAFT_KV_CACHE keys fill this set.
    let formats = match KvFormats::resolve(&cuteafd_core::KvFormatSet::default()) {
        Ok(formats) => formats,
        Err(error) => return refused(report, format!("ERNIE 5.5 Flash KV cache refused: {error}"),
            "MLA records are bf16 or fp8; dSpark rings are fp8 only."),
    };
    let limits = crate::plan::Family::prefill_limits(&super::ERNIE55_FLASH);
    let prefill = match crate::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return crate::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let maximum = model.cfg.max_position;
    let context = if opts.context_tokens > 0 { opts.context_tokens.min(maximum) } else { maximum };
    let mut kv = match cuteafd_core::memory_policy::MemoryPolicy::current().kv(context) {
        Ok(kv) => kv,
        Err(error) => return refused(report, format!("ERNIE 5.5 Flash KV bounds refused: {error}"), "Fix KV_TARGET/KV_MIN/KV_MAX."),
    };
    if let Some(target) = opts.target_pool_tokens.filter(|&t| t > 0) { kv.target = target.max(kv.min); }
    let routed = model.cfg.routed_layers().len();
    let request = fit::FitRequest {
        gpu_bytes: opts.rtx_bytes.clone(),
        spark_bytes: (0..ranks).map(|rank| opts.spark_capacity(rank)).collect(),
        drafter: opts.native_mtp_layers > 0,
        formats,
        kv,
        pool_tokens: opts.pool_tokens,
        onboard: opts.resolve_onboard(routed).unwrap_or(Onboard::Auto),
        decode_rows: report.decode_rows,
        prefill_rows: prefill.unit_rows * prefill.waves,
        reserve: crate::placement::reserve::gpu_item("ernie55_flash"),
    };
    let solved = match fit::solve(&model.cfg, input.checkpoint(), &model.experts, &request) {
        Ok(solved) => solved,
        Err(error) => return refused(report, format!("ERNIE 5.5 Flash placement refused: {error}"),
            "Use 2 RTX with 0 Sparks, or 1 RTX with 2..8 Sparks; a compact core view frees GPU memory."),
    };
    report.bytes_by_owner.insert("routed expert weights".into(), model.experts.target_bytes());
    report.bytes_by_owner.insert("dSpark expert weights".into(), model.experts.draft_bytes());
    let widest = solved.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
        .map(|d| d.used_bytes()).max().unwrap_or(0);
    report.spark_rank_share = if model.experts.target_bytes() == 0 { 0.0 } else { widest as f64 / model.experts.target_bytes() as f64 };
    report.onboard_layers = Some(solved.onboarded);
    MemoryLayout { devices: solved.devices, pool_tokens: solved.pool_tokens, waste: Vec::new(), notes: solved.notes }
}
