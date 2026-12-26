//! Inkling 2 `cuteafd plan --layout` over the shared contract planner.
//! Facts come from the one gatherer serving startup also calls
//! ([`crate::families::inkling2::admission::gather_with_weights`]); the planned edge
//! differs only in its coordinator baseline. This module renders the solve.
use super::{ExpertStorage, Model};
use crate::{families::inkling2::admission::gather_with_weights, families::inkling2::admission::select_weights, families::inkling2::admission::Coordinator, families::inkling2::admission::FactsRequest};
use crate::placement::families::inkling2::LocalPackage;
use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard, placement::ResidentWeights};
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanReport};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};

const GIB: f64 = (1u64 << 30) as f64;

fn empty(notes: Vec<String>) -> MemoryLayout {
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes }
}

pub(super) fn layout(model: &Model, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut PlanReport,
    opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: ExpertPlacement) -> MemoryLayout {
    let cfg = &model.cfg;
    let gpus = opts.rtx_bytes.len();
    let ranks = requested.spark_ranks();
    report.bytes_by_owner.clear();
    let mut notes = vec![
        "Inkling 2 shared contract: one solve over named physical owners".to_string(),
    ];
    if !matches!(gpus, 1 | 2) {
        report.refuse_placement(format!("Inkling 2 needs one or two coordinator GPUs, not {gpus}"), "Use --rtx 1 or --rtx 2.");
        return empty(notes);
    }
    if report.requested_attention.is_some_and(|mode| mode != AttentionPlacement::Heads) {
        report.refuse_placement("Inkling 2 only implements heads attention".into(), "Use ATTENTION_PLACEMENT=auto or heads.");
        return empty(notes);
    }
    if opts.host_embedding {
        report.refuse_placement("Inkling 2 does not support --embedding-placement host yet".into(),
            "Use --embedding-placement gpu; the shared host TokenEmbedding lands with the serving stage.");
        return empty(notes);
    }
    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::INKLING2);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = PrefillShape { rows: prefill.unit_rows, waves: prefill.waves };
    // The shared mechanism resolves `auto` (heads on a pair: KV, rings and
    // lag rows partition by head with nothing replicated) and refuses modes
    // this executor does not list.
    let attention = match crate::placement::families::inkling2::INKLING2.check_attention(report.requested_attention, gpus, gpus == 2) {
        Ok(attention) => attention,
        Err(error) => {
            report.refuse_placement(format!("Inkling 2 attention placement refused: {error}"),
                "Use ATTENTION_PLACEMENT=auto or heads.");
            return empty(notes);
        }
    };
    report.attention_placement = attention;
    // Header-only planning may use the shared loaded-code estimate; an
    // installed manifest supplies exact program workspace requirements.
    let manifest_path = opts.workspace_manifest.clone().or_else(|| {
        let path = std::path::PathBuf::from("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path) });
    let manifest = match manifest_path.as_deref().map(|path| input.manifest(path)).transpose() {
        Ok(manifest) => manifest,
        Err(error) => {
            report.refuse_placement(format!("Inkling 2 program manifest refused: {error:#}"), "Supply a readable PROGRAMS.json.");
            return empty(notes);
        }
    };
    let host = match cuteafd_loader_plan::plan::layout::planner_host_memory(opts.host_memory, cuteafd_loader_plan::plan::layout::HostMemorySample::Raw) {
        Ok(memory) => memory,
        Err(error) => {
            report.refuse_placement(format!("Inkling 2 host inventory refused: {error:#}"), "Provide a host memory sample.");
            return empty(notes);
        }
    };
    let cards = opts.rtx_bytes.iter().map(|&bytes| cuteafd_loader_placement::placement::CoordinatorCard::planned(bytes, opts.physical_sms))
        .collect::<Vec<_>>();
    let spark_bytes = opts.spark_capacities(ranks).into_iter().max().unwrap_or(0);
    let sequences = opts.resolved_concurrency("inkling2");
    let catalog = match input.expert_catalog() {
        Ok(catalog) => catalog,
        Err(error) => {
            report.refuse_placement(format!("Inkling 2 shared expert catalog refused: {error:#}"),
                "Provide complete expert headers for the selected checkpoint view.");
            return empty(notes);
        }
    };
    let drafter = opts.inkling_dspark.then_some(crate::families::inkling2::draft::Selection {
        kv_cache: opts.draft_kv_cache,
        sms: opts.physical_sms.unwrap_or(cuteafd_loader_placement::placement::ArchContext::for_device("sm_120",
            cards.last().map_or(96 << 30, |card| card.physical_bytes)).sms) as usize,
    });
    let weights = match select_weights(input.checkpoint(), cfg, gpus, attention, drafter.is_some()) {
        Ok(weights) => weights,
        Err(refused) => { report.refuse_placement(refused.what, refused.how); return empty(notes); }
    };
    let decode_graph_buckets = crate::families::inkling2::buckets_resolved(false, opts.decode_graph_buckets,
        opts.decode_graphs, opts.decode_rows, opts.inkling_kv, opts.inkling_swa_kv,
        || crate::families::inkling2::live_twins::proof(manifest.as_deref(), opts.inkling_kv, opts.inkling_swa_kv,
            opts.decode_rows as usize, &weights.targets));
    let measured = match opts.measured_cards("inkling2") {
        Ok(measured) => measured,
        Err(error) => {
            report.refuse_placement(error.to_string(), "Pass a valid PreWeight Inkling 2 card memory sample matching --rtx.");
            return empty(notes);
        }
    };
    let coordinator = match &measured {
        Some(resolved) => Coordinator::Measured {
            samples: resolved.iter().map(|c| (c.physical_bytes, c.limit_bytes, c.free_bytes)).collect(),
            loaded_code: resolved.iter().map(|c| c.pending_or_zero()).collect(),
        },
        None => Coordinator::Planned { cards: cards.clone() },
    };
    let request = FactsRequest { target_pool_tokens: opts.target_pool_tokens, vision: report.vision, vision_replicas: opts.vision_replicas,
        media_cache_bytes: opts.media_cache_bytes, checkpoint: input.checkpoint(), catalog, cfg, kv_format: opts.inkling_kv, swa_format: opts.inkling_swa_kv, drafter, manifest_path: manifest_path.as_deref(),
        manifest, coordinator, attention, spark_ranks: ranks,
        spark_bytes, prefill: shape, decode_graphs: opts.decode_graphs, decode_graph_buckets, decode_rows: opts.decode_rows, context_tokens: opts.context_tokens, pool_tokens: opts.pool_tokens, sequences,
        host, host_cache_bytes: opts.host_cache_bytes, prefix_entries: opts.prefix_entries("inkling2"),
        prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        replies: opts.spark_reply_formats, head: opts.bf16_target_head, expert_usage: opts.expert_usage,
        resident_weight_limit: ResidentWeights(opts.weight_budget_bytes) };
    let mut inputs = match gather_with_weights(&request, weights) {
        Ok(inputs) => inputs,
        Err(refused) => { report.refuse_placement(refused.what, refused.how); return empty(notes); }
    };
    match &measured {
        Some(resolved) => opts.record_measured_card_memory(report, resolved, &inputs.code),
        None => opts.record_planned_card_memory(
            report,
            (0..gpus).map(|gpu| {
                let arch = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", cards[gpu].physical_bytes);
                (arch.context_bytes, inputs.code[gpu])
            }),
        ),
    }
    opts.apply_spark_capacities(&mut inputs.budgets);
    if let LocalPackage::Missing(reason) = &inputs.local {
        notes.push(format!("Inkling 2 RTX onboarding unavailable: {reason}"));
    }
    notes.push(if drafter.is_some() {
        "Inkling bundled recurrent dSpark charges rank-local weight arenas, pool-coupled KV, workspaces and exact prefix marks"
    } else {
        "Inkling bundled recurrent dSpark is disabled; no drafter owners are charged"
    }.into());
    notes.push("Inkling bundled PE uses the shared packed Spark-first encoder owner".into());
    let routed = inputs.routed.len();
    let onboard = opts.resolve_onboard(routed).unwrap_or(Onboard::Auto);
    let solve_request = crate::placement::families::inkling2::request(inputs.context, opts.pool_tokens, onboard,
        shape, Operation::Serving,
        inputs.resident_weight_limit, opts.spark_reply_formats);
    let admitted = match inputs.admit(solve_request) {
        Ok(admitted) => admitted,
        Err(error) => {
            report.refuse_placement(format!("Inkling 2 joint admission refused: {error}"),
                "Use more Spark ranks or a larger --spark-memory-cap; RTX expert onboarding joins with its packages (stage 3).");
            return empty(notes);
        }
    };
    report.encoder = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = inputs.host_prefix.quota_bytes;
    let placed = admitted.placement;
    let onboarded = placed.onboard_layers;
    report.bytes_by_owner.insert("coordinator target arenas".into(),
        inputs.targets.iter().map(|target| target.arena.bytes() as u64).sum());
    report.bytes_by_owner.insert("routed expert weights".into(), model.routed_bytes);
    let storages = inputs.experts.iter().filter_map(|layer| layer.storage).collect::<std::collections::BTreeSet<_>>();
    let storage_note = storages.iter().map(|storage| match storage {
        ExpertStorage::Mxfp8 => "MXFP8 W8A8".to_string(),
        ExpertStorage::Nvfp4 => "native NVFP4 W4A4".to_string(),
        ExpertStorage::Exl3 { bits } => format!("EXL3 K{bits}"),
    }).collect::<Vec<_>>().join(" + ");
    let mode_note = match (gpus, attention) {
        (1, _) => "every layer on rtx0",
        (_, AttentionPlacement::Heads) => "24 Q / 4 KV heads per GPU on every layer; KV pages, window rings and K/V FIR split by head; lead owns the residual",
        (_, AttentionPlacement::Context) => "global layers page-parity KV with the shared context exchange, window layers head-split",
        (_, AttentionPlacement::Layers) => "contiguous whole-layer owners (24/24, one boundary hop)",
    };
    notes.push(format!("Inkling 2 attention {}: {mode_note}; routed experts {}; pool {} tokens (global layers only; {} \
        sliding-window layers keep per-sequence rings); {onboarded} of {routed} routed layers onboarded; experts {storage_note}; \
        unit {} x {} waves; C{sequences}", placed.attention_summary(), if gpus == 2 { "TP2 halves" } else { "whole layers" },
        placed.pool_tokens, cfg.local_layers(), shape.rows, shape.waves));
    let mut devices = Vec::new();
    for gpu in 0..gpus {
        let mut device = DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32,
            capacity_bytes: cards[gpu].physical_bytes.min(cards[gpu].logical_bytes), worker_budget_bytes: 0,
            items: placed.items[gpu].clone(), kv_tokens: placed.pool_tokens };
        device.items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("inkling2"));
        notes.push(format!("rtx{gpu}: target arena {} B ({} views); attention layers {}",
            inputs.targets[gpu].arena.bytes(), inputs.targets[gpu].arena.views().len(),
            if inputs.targets[gpu].layers.len() == cfg.layers { "all (split)".to_string() } else { format!("{:?}", inputs.targets[gpu].layers) }));
        devices.push(device);
    }
    let mut widest = 0u64;
    for rank in 0..ranks {
        let charge = inputs.spark[onboarded][rank];
        widest = widest.max(charge.experts);
        let location = cuteafd_loader_placement::placement::planner::Location { device: cuteafd_loader_placement::placement::planner::Device::Spark(rank as u8),
            domain: cuteafd_loader_placement::placement::planner::Domain::Managed };
        let items = match admitted.solved.items(location) {
            Ok(items) => items,
            Err(error) => { report.refuse_placement(format!("Inkling Spark ledger refused: {error}"),
                "Provide complete admission owner facts."); return empty(notes); }
        };
        devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank), kv_tokens: 0, items });
    }
    report.spark_rank_share = if model.routed_bytes == 0 { 0.0 } else { widest as f64 / model.routed_bytes as f64 };
    if ranks > 0 {
        notes.push(format!("Spark: TP{ranks} slices of routed layers {}..={}; widest rank {:.1} GiB",
            inputs.routed.get(onboarded).copied().unwrap_or(cfg.layers), cfg.layers - 1, widest as f64 / GIB));
    }
    report.solver_placement = Some(placed);
    MemoryLayout { devices, pool_tokens: report.solver_placement.as_ref().map_or(0, |p| p.pool_tokens),
        waste: Vec::new(), notes }
}
