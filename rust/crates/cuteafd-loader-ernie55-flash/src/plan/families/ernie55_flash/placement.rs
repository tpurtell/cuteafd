//! Project the shared planner's admitted ERNIE execution owners into the layout report.
use super::Model;
use crate::{families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanReport};
use cuteafd_core::memory_layout::MemoryLayout;

fn refused(report: &mut PlanReport, what: String, how: &str) -> MemoryLayout {
    report.refuse_placement(what.clone(), how);
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![what] }
}

pub(super) fn layout(model: &Model, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut PlanReport,
    opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: ExpertPlacement) -> MemoryLayout {
    let ranks = requested.spark_ranks();
    report.bytes_by_owner.clear();
    if opts.host_embedding {
        return refused(report, "ERNIE 5.5 Flash keeps embed_tokens on the coordinator GPU; --embedding-placement host is unsupported".into(),
            "Use --embedding-placement gpu.");
    }
    report.attention_placement = match fit::resolve_attention(report.requested_attention, opts.rtx_bytes.len()) {
        Ok(attention) => attention,
        Err(error) => return refused(report, error.to_string(),
            "Use layers on one or two RTX GPUs, or context on two RTX GPUs."),
    };
    // Target MLA uses the shared launch selector. E4's bundled ring is FP8 only.
    let formats = KvFormats { mla: opts.ernie_mla_kv, draft: opts.ernie_draft_kv };
    let drafter = opts.native_mtp_layers > 0;
    report.tp2_dflash = Some(drafter && opts.rtx_bytes.len() == 2 && opts.tp2_dflash);
    let limits = fit::serving_prefill_limits(drafter, ranks);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let measured = match opts.measured_cards("ernie55_flash") {
        Ok(measured) => measured,
        Err(error) => return refused(report, error.to_string(),
            "Pass a valid PreWeight ERNIE 5.5 Flash card memory sample matching --rtx."),
    };
    let mut request = match fit::eager_request_from_layout(&model.cfg, input.checkpoint().core_view(), opts, ranks, report.decode_rows, prefill, formats, report.attention_placement) {
        Ok(request) => request,
        Err(error) => return refused(report, format!("ERNIE eager serving admission: {error}"),
            "Use exact prefix. Retained host needs a quota that holds one exact conversation."),
    };
    let mut pending_codes = Vec::with_capacity(opts.rtx_bytes.len());
    if let Some(cards) = &measured {
        let preweights = cards.iter().map(|sample| {
            let pending = sample.pending_or_zero();
            pending_codes.push(pending);
            let effective_free = sample.free_bytes.saturating_sub(pending);
            let effective_occupied = sample.physical_bytes.saturating_sub(effective_free);
            fit::Preweight {
                total: sample.physical_bytes,
                free: effective_free,
                modules: sample.module_bytes.min(effective_occupied),
            }
        }).collect();
        request = match request.record_preweight(preweights) {
            Ok(request) => request,
            Err(error) => return refused(report, format!("ERNIE card memory sample refused: {error}"),
                "Verify the PreWeight sample matches the configured GPU memory ceiling."),
        };
        opts.record_measured_card_memory(report, cards, &pending_codes);
    }
    let mut solved = match fit::solve(&model.cfg, input, &model.experts, &request, opts.workspace_manifest.as_deref()) {
        Ok(solved) => solved,
        Err(error) => return refused(report, format!("ERNIE 5.5 Flash placement refused: {error}"),
            "Supported serving layouts are 2 RTX with 0–8 Sparks or 1 RTX with 1–8 Sparks. A compact core view frees GPU memory."),
    };
    if measured.is_none() {
        let planned = solved.devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
            .map(|d| {
                let context = d.items.iter().filter(|i| i.group == "CUDA context").map(|i| i.bytes).sum();
                let modules = d.items.iter().filter(|i| i.group == "selected program modules").map(|i| i.bytes).sum();
                (context, modules)
            })
            .collect::<Vec<_>>();
        opts.record_planned_card_memory(report, planned);
    }
    // Retain the useful CPU projection; explicitly refuse deployment on
    // any topology without an executor, even if its projected bytes fit.
    if !fit::serving_topology(opts.rtx_bytes.len(), ranks) {
        let message = format!("ERNIE {} RTX + {ranks} Sparks is projection-only (no serving executor)", opts.rtx_bytes.len());
        report.refuse_placement(message.clone(), "Use 1 RTX + 1–8 Sparks or 2 RTX + 0–8 Sparks.");
        solved.notes.push(message);
    }
    report.bytes_by_owner.insert("routed expert weights".into(), model.experts.target_bytes());
    report.bytes_by_owner.insert("dSpark expert weights".into(), model.experts.draft_bytes());
    let widest = solved.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
        .map(|d| d.items.iter().filter(|item| item.category == cuteafd_core::memory_layout::Category::Experts)
            .map(|item| item.bytes).sum::<u64>()).max().unwrap_or(0);
    report.spark_rank_share = if model.experts.target_bytes() == 0 { 0.0 } else { widest as f64 / model.experts.target_bytes() as f64 };
    report.bytes_by_owner.extend(solved.pinned_owners());
    report.onboard_layers = Some(solved.onboarded);
    report.solved_spark_expert_layers = Some(solved.spark.as_ref().map_or_else(Vec::new, |spark|
        spark.working.spark_layers.iter().map(|&layer| u32::try_from(layer).expect("ERNIE layer fits u32")).collect()));
    MemoryLayout { devices: solved.devices, pool_tokens: solved.pool_tokens, waste: Vec::new(), notes: solved.notes }
}
