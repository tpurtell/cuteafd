//! Hy4 (`hy_v4_vl`) `cuteafd plan --layout` over the shared contract planner (`Hy4Inputs`).
//!
//! Calls the same `families::hy4::admission::gather` + `Hy4Inputs::admit` path
//! that `serve-hy4` runs at startup so plan and serve produce the exact same
//! KV pool, onboarding count, and owner bytes.
use super::Model;
use crate::{families::hy4::admission, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest};
use crate::{placement::families::hy4, placement::families::hy4::LocalPackage, placement::families::hy4::HY4};
use cuteafd_loader_placement::{placement::planner::Device, placement::planner::Domain, placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::Onboard, placement::ResidentWeights};
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanReport};
use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};

const GIB: f64 = (1u64 << 30) as f64;

fn empty(notes: Vec<String>) -> MemoryLayout {
    MemoryLayout {
        devices: Vec::new(),
        pool_tokens: 0,
        waste: Vec::new(),
        notes,
    }
}

pub(super) fn layout(
    model: &Model,
    input: &cuteafd_loader_plan::plan::PlanInput,
    report: &mut PlanReport,
    opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
    requested: ExpertPlacement,
) -> MemoryLayout {
    let cfg = &model.cfg;
    let gpus = opts.rtx_bytes.len();
    let ranks = requested.spark_ranks();
    report.bytes_by_owner.clear();

    let mut notes = vec![
        "Hy4 shared contract: header-exact packed arenas over named physical owners (#2550)".to_string(),
    ];
    if !matches!(gpus, 1 | 2) {
        report.refuse_placement(
            format!("Hy4 needs one or two coordinator GPUs, not {gpus}"),
            "Use --rtx 1 or --rtx 2.",
        );
        return empty(notes);
    }
    if opts.host_embedding {
        report.refuse_placement(
            "Hy4 keeps embed_tokens on coordinator GPU; --embedding-placement host is unsupported".into(),
            "Use --embedding-placement gpu.",
        );
        return empty(notes);
    }

    let catalog = match input.expert_catalog() {
        Ok(catalog) => catalog,
        Err(error) => {
            report.refuse_placement(
                format!("Hy4 expert catalog refused: {error:#}"),
                "Use an EXL3 K4 MUL1 Hy4 MC checkpoint (wrldsuksgo2mars/Hy4-EXL3-K4-MC); BF16 fused source experts have no Spark/RTX serving package.",
            );
            return empty(notes);
        }
    };

    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::HY4);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = PrefillShape {
        rows: prefill.unit_rows,
        waves: prefill.waves,
    };

    let attention = match HY4.check_attention(report.requested_attention, gpus, gpus == 2 && opts.head_split) {
        Ok(mode) => mode,
        Err(error) => {
            report.refuse_placement(
                format!("Hy4 attention placement refused: {error}"),
                "Use ATTENTION_PLACEMENT=auto.",
            );
            return empty(notes);
        }
    };
    report.attention_placement = attention;

    let kv_format = opts.mla_kv;
    let sequences = opts.resolved_concurrency("hy4");
    let manifest_path = opts.workspace_manifest.clone().or_else(|| {
        let path = std::path::PathBuf::from("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path)
    });
    let host = match cuteafd_loader_plan::plan::layout::planner_host_memory(
        opts.host_memory,
        cuteafd_loader_plan::plan::layout::HostMemorySample::Raw,
    ) {
        Ok(host) => host,
        Err(error) => {
            report.refuse_placement(
                format!("Hy4 host inventory refused: {error:#}"),
                "Provide a host memory sample.",
            );
            return empty(notes);
        }
    };
    let spark_bytes: Vec<u64> = (0..ranks).map(|rank| opts.spark_capacity(rank)).collect();

    let tp2_dflash = opts.hy4_dfly2 && gpus == 2 && opts.tp2_dflash;
    if opts.tp2_dflash && (!opts.hy4_dfly2 || gpus != 2) {
        report.refuse_placement(
            "Hy4 TP2_DFLASH requires two coordinator GPUs and SPECULATOR=dfly2".into(),
            "Use --rtx 2 with --speculator dfly2, or set TP2_DFLASH=off.",
        );
        return empty(notes);
    }
    report.tp2_dflash = Some(tp2_dflash);

    let kv_tier = opts.kv_tier;
    if kv_tier.is_enabled() && kv_format.is_bms() {
        report.refuse_placement(
            format!(
                "KV_TIER={} is not supported for Hy4 BMS open-page launches (MLA_KV_CACHE={kv_format}); family mark-vault KV-tier wiring is not yet implemented for hy4 BMS (#1521)",
                kv_tier.label()
            ),
            "Use MLA_KV_CACHE=fp8/bf16/i8/i4 (non-BMS), or set KV_TIER=off.",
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
    let effective_host_cache_bytes = if kv_tier == cuteafd_core::prefix::KvTierPlanMode::Spark {
        Some(0)
    } else {
        opts.host_cache_bytes
    };

    let facts_req = FactsRequest {
        checkpoint: input.checkpoint(),
        catalog,
        cfg,
        model_core: &model.core,
        kv_format,
        dfly2: opts.hy4_dfly2,
        tp2_dflash,
        manifest_path: manifest_path.as_deref(),
        coordinator: Coordinator::Planned {
            rtx_bytes: opts.rtx_bytes.clone(),
        },
        attention,
        spark_ranks: ranks,
        spark_bytes,
        prefill: shape,
        decode_rows: report.decode_rows,
        context_tokens: opts.context_tokens,
        pool_tokens: opts.pool_tokens,
        target_pool_tokens: opts.target_pool_tokens,
        sequences,
        host,
        host_cache_bytes: effective_host_cache_bytes,
        prefix_entries: opts.prefix_entries("hy4"),
        prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        prefix_slots: opts.prefix_slots,
        replies: opts.spark_reply_formats,
        decode_graphs: opts.decode_graphs, decode_graph_buckets: opts.decode_graph_buckets,
        expert_usage: opts.expert_usage,
        resident_weight_limit: Some(ResidentWeights(opts.weight_budget_bytes)),
        vision: report.vision,
        vision_replicas: opts.vision_replicas,
        media_cache_bytes: opts.media_cache_bytes,
    };
    let mut inputs = match admission::gather(&facts_req) {
        Ok(inputs) => inputs,
        Err(refused) => {
            report.refuse_placement(refused.what, refused.how);
            return empty(notes);
        }
    };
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
    if let LocalPackage::Missing(reason) = &inputs.local {
        notes.push(format!("Hy4 RTX expert onboarding unavailable: {reason}"));
    }

    let routed = model.routed();
    let onboard = opts.resolve_onboard(routed.len()).unwrap_or(Onboard::Auto);
    let solve_req = hy4::request(
        inputs.context,
        opts.pool_tokens,
        onboard,
        shape,
        Operation::Serving,
        inputs.resident_weight_limit,
        opts.spark_reply_formats,
    );
    let admitted = match inputs.admit(solve_req) {
        Ok(admitted) => admitted,
        Err(error) => {
            let detail = match &inputs.local {
                LocalPackage::Missing(reason) if ranks == 0 => {
                    format!("Hy4 0-Spark placement requires installed RTX expert package: {reason} ({error})")
                }
                _ => format!("Hy4 joint admission refused: {error}"),
            };
            report.refuse_placement(
                detail,
                "Install exl3-hy4-k45-mul1 beside PROGRAMS.json, use a compact core view (k8/k6) or FP8 KV, or add Spark ranks (TP4/TP6).",
            );
            return empty(notes);
        }
    };

    report.encoder = inputs
        .vision
        .as_ref()
        .and_then(|vision| vision.admitted(&admitted.solved));
    if let Some(vision) = &inputs.vision {
        notes.push(format!(
            "Hy4 bundled ViT: packed arena {:.2} GiB + scratch {:.2} GiB ({} merged rows), owner {:?}",
            vision.inventory.arena.bytes() as f64 / GIB,
            vision.inventory.scratch as f64 / GIB,
            vision.inventory.max_output_rows,
            report.encoder.as_ref().map(|e| &e.kind)
        ));
    }
    let host_quota = inputs.host_prefix.quota_bytes;
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = host_quota;
    report.host_ledger = match admitted.host_ledger(host_quota) {
        Ok(ledger) => Some(ledger),
        Err(error) => {
            report.refuse_placement(
                format!("Hy4 host ledger refused: {error}"),
                "Check host RAM budget.",
            );
            return empty(notes);
        }
    };
    let placed = admitted.placement;
    let onboarded = placed.onboard_layers;
    report.bytes_by_owner.insert(
        "coordinator target arenas".into(),
        inputs.targets.iter().map(|t| t.arena.bytes() as u64).sum(),
    );
    report.bytes_by_owner.insert("routed expert weights".into(), model.routed_bytes);

    notes.push(format!(
        "Hy4 attention {}: pool {} tokens (78 DSA MLA layers + {} full IndexCache layers paged, pages-only prefix cache); \
         {} of {} routed layers onboarded ({}); unit {} x {} waves; C{}",
        placed.attention_summary(),
        placed.pool_tokens,
        cfg.index_cache.full_count(),
        onboarded,
        routed.len(),
        if gpus == 2 { "TP2 1024+1024" } else { "whole 2048" },
        shape.rows,
        shape.waves,
        sequences
    ));

    let mut devices = Vec::new();
    for gpu in 0..gpus {
        let mut device = DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: opts.rtx_bytes[gpu],
            worker_budget_bytes: 0,
            items: placed.items[gpu].clone(),
            kv_tokens: placed.pool_tokens,
        };
        device.items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("hy4"));
        notes.push(format!(
            "rtx{gpu}: target arena {:.2} GiB ({} views)",
            inputs.targets[gpu].arena.bytes() as f64 / GIB,
            inputs.targets[gpu].arena.views().len()
        ));
        devices.push(device);
    }
    let mut widest = 0u64;
    for rank in 0..ranks {
        let charge = inputs.spark[onboarded][rank];
        widest = widest.max(charge.experts);
        let location = Location {
            device: Device::Spark(rank as u8),
            domain: Domain::Managed,
        };
        let items = match admitted.solved.items(location) {
            Ok(items) => items,
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4 Spark ledger refused: {error}"),
                    "Check Spark budgets.",
                );
                return empty(notes);
            }
        };
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0,
            items,
        });
    }
    if kv_tier.uses_spark() {
        let components = match inputs.spark_kv_components() {
            Ok(c) => c,
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4 Spark KV-tier component layout refused: {error}"),
                    "Check Hy4 MLA KV format and GPU layout.",
                );
                return empty(notes);
            }
        };
        let spark_kv_plan = match cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            ranks,
            crate::families::hy4_common::PAGE_ROWS as u16,
            &components,
            opts.target_pool_tokens,
        ) {
            Ok(plan) => plan,
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4 KV_TIER={} Spark vault admission refused: {error:#}", kv_tier.label()),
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
    report.spark_rank_share = if model.routed_bytes == 0 {
        0.0
    } else {
        widest as f64 / model.routed_bytes as f64
    };
    if ranks > 0 && onboarded < routed.len() {
        notes.push(format!(
            "Spark: TP{ranks} slices of routed layers {}..={}; widest rank {:.2} GiB",
            routed[onboarded],
            cfg.layers - 1,
            widest as f64 / GIB
        ));
    }
    report.solver_placement = Some(placed);
    MemoryLayout {
        devices,
        pool_tokens: report.solver_placement.as_ref().map_or(0, |p| p.pool_tokens),
        waste: Vec::new(),
        notes,
    }
}
