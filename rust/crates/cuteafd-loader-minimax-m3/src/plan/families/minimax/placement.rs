//! MiniMax M3 `cuteafd plan --layout` over the shared contract planner (#1856
//! H1). Facts come from the one gatherer serving startup also calls
//! ([`crate::families::minimax_m3::admission::gather`]); the planned edge
//! differs only in its coordinator baseline. This module renders the solve.
use super::Model;
use crate::{families::minimax_m3::admission::gather, families::minimax_m3::admission::Coordinator, families::minimax_m3::admission::FactsRequest};
use crate::placement::families::minimax_m3::LocalPackage;
use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard, placement::ResidentWeights};
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanReport};
use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
use cuteafd_loader_placement::{placement::planner::Device, placement::planner::Domain, placement::planner::Location};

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
        "MiniMax shared contract (#1856 H1): one solve over named physical owners".to_string(),
    ];
    if opts.host_embedding {
        report.refuse_placement("MiniMax does not support --embedding-placement host yet (#1856 M7)".into(),
            "Use --embedding-placement gpu; the shared host TokenEmbedding lands with stream B.");
        return empty(notes);
    }
    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::MINIMAX_M3);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = PrefillShape { rows: prefill.unit_rows, waves: prefill.waves };
    let attention = report.requested_attention.unwrap_or(AttentionPlacement::Heads);
    report.attention_placement = attention;
    if attention == AttentionPlacement::Context || (gpus == 1 && attention != AttentionPlacement::Heads) {
        report.refuse_placement(format!("MiniMax {attention} attention is not implemented on {gpus} RTX"),
            "Use heads on one RTX; layers or explicit heads on two RTX.");
        return empty(notes);
    }
    let Some(manifest_path) = opts.workspace_manifest.clone().or_else(|| {
        let path = std::path::PathBuf::from("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path) }) else {
        report.refuse_placement("MiniMax admission needs the installed PROGRAMS.json (native MSA, producer and \
            MXFP8 program capacities are exact owners)".into(),
            "Pass --workspace-manifest PROGRAMS.json from a MiniMax build.");
        return empty(notes);
    };
    let manifest = match input.manifest(&manifest_path) {
        Ok(manifest) => manifest,
        Err(error) => {
            report.refuse_placement(format!("MiniMax program manifest refused: {error:#}"), "Supply a readable PROGRAMS.json.");
            return empty(notes);
        }
    };
    let catalog = match input.expert_catalog() {
        Ok(catalog) => catalog,
        Err(error) => {
            report.refuse_placement(format!("MiniMax expert inventory refused: {error:#}"), "Provide complete NVFP4 expert headers.");
            return empty(notes);
        }
    };
    let host = match cuteafd_loader_plan::plan::layout::planner_host_memory(opts.host_memory, cuteafd_loader_plan::plan::layout::HostMemorySample::Raw) {
        Ok(memory) => memory,
        Err(error) => {
            report.refuse_placement(format!("MiniMax host inventory refused: {error:#}"), "Provide a host memory sample.");
            return empty(notes);
        }
    };
    let sampled = match opts.measured_cards("minimax_m3") {
        Ok(sampled) => sampled,
        Err(error) => { report.refuse_placement(format!("MiniMax card memory sample refused: {error}"), "Pass a valid PreWeight MiniMax server log."); return empty(notes); }
    };
    let cards = match &sampled {
        Some(sampled) => sampled.iter().map(|c| cuteafd_loader_placement::placement::CoordinatorCard {
            physical_bytes: c.physical_bytes, logical_bytes: c.logical_bytes,
        }).collect::<Vec<_>>(),
        None => opts.rtx_bytes.iter().map(|&bytes| cuteafd_loader_placement::placement::CoordinatorCard::planned(bytes, opts.physical_sms))
            .collect::<Vec<_>>(),
    };
    let spark_bytes = opts.spark_capacities(ranks).into_iter().max().unwrap_or(0);
    let sequences = opts.resolved_concurrency("minimax_m3");
    let physical_devices = (0..gpus as i32).collect::<Vec<_>>();
    let host_active = crate::families::minimax_m3::admission::host_tier_active(
        cfg, opts.minimax_kv, attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads,
        gpus, opts.host_cache_bytes, opts.prefix_entries("minimax_m3"), host.0,
    );
    let drafter=if opts.minimax_dspark {
        match cuteafd_loader_plan::formats::block_dspark::NativeDsparkLayout::new_with_decode_rows(&input.checkpoint().snapshot.join("dspark"),
            sequences as usize,shape.rows as usize,shape.waves as usize,
            opts.physical_sms.unwrap_or(cuteafd_loader_placement::placement::ArchContext::for_device("sm_120",
                cards.last().map_or(96 << 30,|card| card.physical_bytes)).sms) as usize,
            opts.prefix_entries("minimax_m3") as usize,opts.mimo_prefix_mark_bytes,
            host_active, opts.decode_rows as usize, opts.minimax_draft_kv) {
            Ok(layout) => Some(layout),
            Err(error) => { report.refuse_placement(format!("MiniMax bundled DSpark inventory refused: {error:#}"),
                "Supply the bundled dspark/config.json and native safetensors headers.");return empty(notes); }
        }
    } else { None };
    let kv_tier = opts.kv_tier;
    if kv_tier.is_enabled() {
        if opts.minimax_kv.bms().is_some() {
            report.refuse_placement(
                format!(
                    "KV_TIER={} is not supported for MiniMax BMS open-page launches; family mark-vault KV-tier wiring is not yet implemented for minimax_m3 BMS (#1521)",
                    kv_tier.label()
                ),
                "Use non-BMS GQA_KV_CACHE (fp8/bf16/i8) or set KV_TIER=off.",
            );
            return empty(notes);
        }
        if opts.minimax_dspark {
            report.refuse_placement(
                format!(
                    "KV_TIER={} on MiniMax requires SPECULATOR=off (dSpark carries positional window marks; #1521)",
                    kv_tier.label()
                ),
                "Set SPECULATOR=off or KV_TIER=off.",
            );
            return empty(notes);
        }
        if kv_tier.uses_spark() && ranks == 0 {
            report.refuse_placement(
                format!(
                    "KV_TIER={} requires at least one Spark rank for #1519 Spark KV vaults (got 0 Sparks; #1521)",
                    kv_tier.label()
                ),
                "Attach Spark ranks or use KV_TIER=host-ddr5 / off.",
            );
            return empty(notes);
        }
    }
    let effective_host_cache_bytes = if kv_tier == cuteafd_core::prefix::KvTierPlanMode::Spark {
        Some(0)
    } else {
        opts.host_cache_bytes
    };
    let request = FactsRequest { kv_layout: opts.minimax_kv, target_pool_tokens: opts.target_pool_tokens, vision: report.vision, vision_replicas: opts.vision_replicas, media_cache_bytes: opts.media_cache_bytes, spark_rank_bytes: Vec::new(), checkpoint: input.checkpoint(), cfg, catalog, manifest_path: &manifest_path,
        manifest: manifest.clone(), attention: Some(attention), split_wire: opts.minimax_split_wire, physical_devices: &physical_devices,
        coordinator: match &sampled {
            Some(sampled) => Coordinator::Measured {
                samples: sampled.iter().map(|c| (c.physical_bytes, c.logical_bytes, c.free_bytes)).collect(),
                loaded_code: sampled.iter().map(|c| c.pending_code()).collect(),
            },
            None => Coordinator::Planned { cards: cards.clone() },
        }, spark_ranks: ranks,
        spark_bytes, prefill: shape, decode_rows: opts.decode_rows, context_tokens: opts.context_tokens, pool_tokens: opts.pool_tokens, sequences,
        host, host_cache_bytes: effective_host_cache_bytes, prefix_entries: opts.prefix_entries("minimax_m3"),
        prefix_mark_budget: opts.mimo_prefix_mark_bytes, drafter,
        replies: opts.spark_reply_formats, head: opts.bf16_target_head, decode_graphs: opts.decode_graphs, expert_usage: opts.expert_usage,
        resident_weight_limit: ResidentWeights(opts.weight_budget_bytes) };
    let mut inputs = match gather(&request) {
        Ok(inputs) => inputs,
        Err(refused) => { report.refuse_placement(refused.what, refused.how); return empty(notes); }
    };
    // A drafter's mark ends with the open BMS page, which is small beside its window; its own count decides.
    let mark_bytes = inputs.drafter.as_ref().map_or_else(|| crate::families::minimax_m3::admission::bms_mark_segments(cfg,
        opts.minimax_kv, attention == AttentionPlacement::Heads, gpus).iter().map(|segment| segment.bytes() as u64).sum(),
        |drafter| drafter.native.mark_bytes as u64);
    opts.record_marks(sequences, opts.prefix_entries("minimax_m3"), mark_bytes,
        inputs.drafter.as_ref().map_or(inputs.bms_marks, |drafter| drafter.native.marks) as u64,
        inputs.host_prefix.quota_bytes > 0);
    if kv_tier.uses_host_ddr5() && inputs.host_prefix.quota_bytes == 0 {
        report.refuse_placement(
            format!(
                "KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota (resolved to 0 B; #1521)",
                kv_tier.label()
            ),
            "Set HOST_CACHE_BYTES to a positive quota (or use KV_TIER=spark / off).",
        );
        return empty(notes);
    }
    if kv_tier.uses_spark() {
        inputs.dmabuf_kv = true;
    }
    opts.apply_spark_capacities(&mut inputs.budgets);
    if let LocalPackage::Missing(reason) = &inputs.local {
        notes.push(format!("MiniMax RTX onboarding unavailable: {reason}"));
    }
    notes.push("MiniMax bundled vision uses an independent packed arena, Spark-first with RTX fallback; \
        native production execution remains qualification-gated (#1779)".into());
    let routed = inputs.routed.len();
    let onboard = opts.resolve_onboard(routed).unwrap_or(Onboard::Auto);
    if matches!(onboard, Onboard::Layers(count) if count > 0) {
        if let LocalPackage::Missing(reason) = &inputs.local {
            report.refuse_placement(format!("MiniMax RTX expert onboarding refused: {reason}"),
                "Install the native fp8-minimax-nvfp4a4 tp1/tp2 exports beside PROGRAMS.json, or use automatic onboarding.");
            return empty(notes);
        }
    }
    let solve_request = crate::placement::families::minimax_m3::request(inputs.context, opts.pool_tokens, onboard,
        shape, Operation::Serving,
        inputs.resident_weight_limit, opts.spark_reply_formats);
    let admitted = match inputs.admit(solve_request) {
        Ok(admitted) => admitted,
        Err(error) => {
            report.refuse_placement(format!("MiniMax joint admission refused: {error}"),
                "Use more Spark ranks, automatic RTX expert onboarding, or a larger --spark-memory-cap.");
            return empty(notes);
        }
    };
    // Native Heads uses FP32 partials; Layers retains its separately qualified wire.
    report.native_serving_admitted = inputs.heads() || gpus == 1
        || (inputs.split() && inputs.split_wire == Some(crate::families::minimax_m3::execution::WirePrecision::F32));
    if report.native_serving_admitted {
        report.runtime = Some(cuteafd_loader_plan::plan::RuntimeStatus::Serving);
        for component in &mut report.components {
            if component.status == cuteafd_loader_plan::plan::Status::Planned && component.rejected == 0
                && !matches!(component.component, cuteafd_loader_plan::plan::spec::Component::Audio | cuteafd_loader_plan::plan::spec::Component::Speculator) {
                component.status = cuteafd_loader_plan::plan::Status::Ready;
            }
        }
    }
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    report.encoder = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
    report.host_budget_bytes = inputs.host_prefix.quota_bytes;
    let placed = admitted.placement;
    let onboarded = placed.onboard_layers;
    report.bytes_by_owner.insert("coordinator target arenas".into(),
        inputs.targets.iter().map(|target| target.arena.bytes() as u64).sum());
    report.bytes_by_owner.insert("routed expert weights".into(), model.routed_bytes);
    notes.push(format!("MiniMax attention {}: {}; pool {} tokens; {onboarded} of {routed} routed layers onboarded \
        ({}); unit {} x {} waves; C{sequences}", placed.attention_summary(),
        if inputs.heads() { "TP2 paired query/KV/index groups, replicated index keys, split FFN neurons" }
        else if gpus == 2 { "contiguous whole attention, split FFN neurons and replicated residuals; routed experts TP2 halves" }
        else { "every layer on rtx0" }, placed.pool_tokens, if gpus == 2 { "TP2 halves" } else { "whole layers" },
        shape.rows, shape.waves));
    let mut devices = Vec::new();
    for gpu in 0..gpus {
        let mut device = DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32,
            capacity_bytes: cards[gpu].physical_bytes.min(cards[gpu].logical_bytes), worker_budget_bytes: 0,
            items: placed.items[gpu].clone(), kv_tokens: placed.pool_tokens };
        device.items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("minimax_m3"));
        notes.push(format!("rtx{gpu}: target arena {} B ({} views); attention layers {:?}",
            inputs.targets[gpu].arena.bytes(), inputs.targets[gpu].arena.views().len(), inputs.targets[gpu].layers));
        devices.push(device);
    }
    let mut widest = 0u64;
    for rank in 0..ranks {
        let charge = inputs.spark[onboarded][rank];
        widest = widest.max(charge.experts);
        let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
        let items = match admitted.solved.items(location) {
            Ok(items) => items,
            Err(error) => {
                report.refuse_placement(format!("MiniMax Spark ledger refused: {error}"),
                    "Supply complete MiniMax admission owner facts.");
                return empty(notes);
            }
        };
        devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank), kv_tokens: 0, items });
    }
    if kv_tier.uses_spark() {
        let components = match inputs.spark_kv_components() {
            Ok(c) => c,
            Err(error) => {
                report.refuse_placement(
                    format!("MiniMax Spark KV-tier component layout refused: {error}"),
                    "Check MiniMax GQA KV format and GPU layout.",
                );
                return empty(notes);
            }
        };
        let spark_kv_plan = match cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            ranks,
            crate::placement::families::minimax_m3::PAGE_ROWS as u16,
            &components,
            opts.target_pool_tokens,
        ) {
            Ok(plan) => plan,
            Err(error) => {
                report.refuse_placement(
                    format!("MiniMax KV_TIER={} Spark vault admission refused: {error:#}", kv_tier.label()),
                    "Increase Spark memory headroom, add Spark ranks, or use KV_TIER=host-ddr5 / off.",
                );
                return empty(notes);
            }
        };
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, &spark_kv_plan);
        notes.push(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, other_bytes=0)",
            kv_tier.label(),
            spark_kv_plan.per_rank_arena_bytes as f64 / GIB,
            spark_kv_plan.cluster_arena_bytes as f64 / GIB,
            spark_kv_plan.complete_vault_tokens,
            spark_kv_plan.complete_native_units,
            spark_kv_plan.per_rank_registration_bytes,
        ));
    }
    report.spark_rank_share = if model.routed_bytes == 0 { 0.0 } else { widest as f64 / model.routed_bytes as f64 };
    if ranks > 0 {
        notes.push(format!("Spark: TP{ranks} native NVFP4 slices of routed layers {}..={}; widest rank {:.1} GiB",
            inputs.routed.get(onboarded).copied().unwrap_or(cfg.layers), cfg.layers - 1, widest as f64 / GIB));
    }
    report.solver_placement = Some(placed);
    MemoryLayout { devices, pool_tokens: report.solver_placement.as_ref().map_or(0, |p| p.pool_tokens),
        waste: Vec::new(), notes }
}
