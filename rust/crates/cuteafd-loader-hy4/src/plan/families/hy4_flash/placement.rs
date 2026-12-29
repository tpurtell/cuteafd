//! Hy4-flash `cuteafd plan --layout` over the shared contract planner (`Hy4Inputs`),
//! including `ENGRAM_PLACEMENT` (`auto|local|spark`) and `ENGRAM_WARM` (`off|on`)
//! across both hybrid and table-only Spark topologies (Item #954 PR 3).
//!
//! Calls the same `families::hy4_flash::admission::gather` + `Hy4Inputs::admit`
//! path that `serve-hy4f` runs at startup so plan and serve produce the exact
//! same KV pool, onboarding count, and owner bytes.
use anyhow::{Context as _, Result, ensure};
use cuteafd_core::memory_layout::{
    Basis, Category, DRIVER_PAGE_TABLES_GROUP, DeviceKind, DeviceLayout, Item, MemoryLayout,
    SPARK_WORKER_PROCESS_RESIDENT_BYTES, SPARK_WORKER_PROCESS_RESIDENT_GROUP,
    spark_arena_driver_overhead_bytes,
};
use cuteafd_core::remote_arena::{
    ENGRAM_HY4_FLASH_FP8_ROW_BYTES, EngramPlacementDecision, EngramPlacementMode,
    OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION,
    RemoteArenaDecision, ResolvedEngramPlacement, SparkEngramPlan, SparkRemoteArenaPlan,
};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_loader_placement::placement::{
    Onboard, ResidentWeights, plan_and_resolve_engram_placement, resolve_engram_placement,
};
use cuteafd_loader_placement::placement::planner::{Device, Domain, Location, Operation, PrefillShape};
use cuteafd_loader_plan::plan::layout::LayoutOptions;
use cuteafd_loader_plan::plan::{ExpertPlacement, PlanReport, PlannedEngramPlacement};

use super::{fitq2_experts, Model};
use crate::families::hy4_flash::admission::{self, Coordinator, Experts, FactsRequest};
use crate::families::hy4_flash::fitq2::{dense::DenseRows, launch::{Launch, LaunchRequest}, routed::SPARK_WORLDS};
use crate::families::hy4_flash::engram_remote::{
    engram_unqualified_warning, hy4_flash_column_map_for_plan,
};
use crate::placement::families::hy4_flash::{self, LocalPackage, HY4_FLASH};

const GIB: f64 = (1u64 << 30) as f64;

fn empty(notes: Vec<String>) -> MemoryLayout {
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes }
}

#[derive(Debug, Clone)]
struct PlannedHy4Engram {
    decision: EngramPlacementDecision,
    spark_plan: Option<SparkRemoteArenaPlan>,
    spark_leftovers: Vec<u64>,
    warning: Option<UnqualifiedWorkWarning>,
}

impl PlannedHy4Engram {
    fn is_spark(&self) -> bool {
        self.decision.resolved == ResolvedEngramPlacement::Spark
    }

    fn demote_auto_to_local(&mut self, reason: String) {
        debug_assert_eq!(self.decision.requested, EngramPlacementMode::Auto);
        self.decision.resolved = ResolvedEngramPlacement::Local;
        self.decision.reason = reason;
        self.spark_plan = None;
        self.warning = None;
    }
}

fn validate_engram_request(options: &LayoutOptions, available_spark_ranks: usize) -> Result<()> {
    if options.engram_placement == EngramPlacementMode::Spark {
        ensure!(
            !options.engram_warm,
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(
            available_spark_ranks > 0,
            "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
        );
    }
    Ok(())
}

fn effective_spark_capacity(options: &LayoutOptions, rank: usize) -> (u64, u64) {
    let (avail, carveout) = options.spark_capacity_part(rank);
    match cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap {
        Some(cap) => (cap.min(avail), 0),
        None => (avail, carveout),
    }
}

/// Computes per-rank Spark leftover RAM available for `remote-arena/engram` across
/// `0..engram_ranks` after deducting routed experts (credited against display carveout),
/// driver page tables, worker process baseline, expert/vision workspaces, and Spark reserve.
fn hy4_spark_leftover_bytes(
    options: &LayoutOptions,
    sparks: &[DeviceLayout],
    engram_ranks: usize,
) -> Vec<u64> {
    if engram_ranks == 0 {
        return Vec::new();
    }
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
    let process_baseline = if policy.spark_reserve.is_some() {
        0
    } else {
        SPARK_WORKER_PROCESS_RESIDENT_BYTES
    };
    let mut leftovers = Vec::with_capacity(engram_ranks);
    for rank in 0..engram_ranks {
        let (avail, carveout) = effective_spark_capacity(options, rank);
        let used = if let Some(dev) = sparks
            .iter()
            .find(|d| d.kind == DeviceKind::Spark && d.index as usize == rank)
        {
            let resident_experts: u64 = dev
                .items
                .iter()
                .filter(|item| {
                    item.category == Category::Experts
                        && item.group != OWNER_REMOTE_ARENA_EXPERT_EXPORT
                })
                .map(|item| item.bytes)
                .sum();
            let typed_driver: u64 = dev
                .items
                .iter()
                .filter(|item| item.group == DRIVER_PAGE_TABLES_GROUP && !item.format.is_empty())
                .map(|item| item.bytes)
                .sum();
            let other_items: u64 = dev
                .items
                .iter()
                .filter(|item| {
                    (item.category != Category::Experts
                        || item.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT)
                        && item.group != DRIVER_PAGE_TABLES_GROUP
                        && item.group != SPARK_WORKER_PROCESS_RESIDENT_GROUP
                        && item.group != "SPARK_RESERVE"
                        && item.group != "Spark runtime residual"
                        && item.group != OWNER_REMOTE_ARENA_ENGRAM
                        && !(item.group == OWNER_REMOTE_ARENA_REGISTRATION
                            && item.basis == Basis::Formula)
                })
                .map(|item| item.bytes)
                .sum();
            let carveout_credit = resident_experts.min(carveout);
            let resident_from_avail = resident_experts - carveout_credit;
            let driver_bytes = if typed_driver > 0 {
                typed_driver
            } else if resident_experts > 0 {
                spark_arena_driver_overhead_bytes(resident_experts)
            } else {
                0
            };
            resident_from_avail
                .saturating_add(driver_bytes)
                .saturating_add(process_baseline)
                .saturating_add(other_items)
                .saturating_add(spark_reserve)
        } else {
            process_baseline.saturating_add(spark_reserve)
        };
        leftovers.push(avail.saturating_sub(used));
    }
    leftovers
}

fn evaluate_hy4_engram_plan(
    checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint,
    cfg: &crate::families::hy4_flash::Hy4FlashConfig,
    options: &LayoutOptions,
    rtx_gpus: usize,
    engram_ranks: usize,
    expert_ranks_active: bool,
    spark_leftovers: Vec<u64>,
) -> Result<PlannedHy4Engram> {
    validate_engram_request(options, engram_ranks)?;
    if options.engram_placement == EngramPlacementMode::Local
        || engram_ranks == 0
        || (options.engram_placement == EngramPlacementMode::Auto && options.engram_warm)
    {
        let decision = resolve_engram_placement(
            options.engram_placement,
            options.engram_warm,
            false,
            engram_ranks,
            None,
            None,
        )?;
        return Ok(PlannedHy4Engram {
            decision,
            spark_plan: None,
            spark_leftovers,
            warning: None,
        });
    }

    let column_map = match hy4_flash_column_map_for_plan(checkpoint, cfg, engram_ranks) {
        Ok(map) => map,
        Err(error) => {
            let reason = format!("{error:#}");
            let decision = resolve_engram_placement(
                options.engram_placement,
                options.engram_warm,
                false,
                engram_ranks,
                None,
                Some(&reason),
            )?;
            return Ok(PlannedHy4Engram {
                decision,
                spark_plan: None,
                spark_leftovers,
                warning: None,
            });
        }
    };

    let commit = RemoteArenaDecision::Commit;
    let (spark_plan, decision) = plan_and_resolve_engram_placement(
        options.engram_placement,
        options.engram_warm,
        false,
        &spark_leftovers,
        0,
        &column_map,
        4096,
        Some(&commit),
        None,
    )?;
    let warning = if options.engram_placement == EngramPlacementMode::Auto
        && decision.resolved == ResolvedEngramPlacement::Spark
    {
        Some(engram_unqualified_warning(
            rtx_gpus,
            engram_ranks,
            !expert_ranks_active,
        ))
    } else {
        None
    };
    Ok(PlannedHy4Engram {
        decision,
        spark_plan,
        spark_leftovers,
        warning,
    })
}

fn attach_spark_engram_items(
    devices: &mut Vec<DeviceLayout>,
    options: &LayoutOptions,
    plan: &PlannedHy4Engram,
) {
    if !plan.is_spark() {
        return;
    }
    let Some(spark_plan) = plan.spark_plan.as_ref() else {
        return;
    };
    let SparkEngramPlan::Granted {
        per_rank_accounting,
        ..
    } = &spark_plan.engram
    else {
        return;
    };
    let ranks = spark_plan.per_rank_remaining_bytes.len();
    for rank in 0..ranks {
        let dev = if let Some(existing) = devices
            .iter_mut()
            .find(|d| d.kind == DeviceKind::Spark && d.index as usize == rank)
        {
            existing
        } else {
            let (cap, _) = effective_spark_capacity(options, rank);
            devices.push(DeviceLayout {
                kind: DeviceKind::Spark,
                index: rank as u32,
                capacity_bytes: cap,
                worker_budget_bytes: cap,
                items: Vec::new(),
                kv_tokens: 0,
            });
            devices.last_mut().expect("just pushed table-only Spark layout")
        };
        dev.items.retain(|item| {
            item.group != OWNER_REMOTE_ARENA_ENGRAM
                && !(item.group == OWNER_REMOTE_ARENA_REGISTRATION && item.basis == Basis::Formula)
        });
        dev.items.push(Item::new(
            Category::Tables,
            OWNER_REMOTE_ARENA_ENGRAM,
            format!("{ENGRAM_HY4_FLASH_FP8_ROW_BYTES}B FP8 Engram"),
            per_rank_accounting.engram_bytes,
            Basis::Exact,
        ));
        if per_rank_accounting.registration_bytes > 0 {
            dev.items.push(Item::new(
                Category::Transport,
                OWNER_REMOTE_ARENA_REGISTRATION,
                "",
                per_rank_accounting.registration_bytes,
                Basis::Formula,
            ));
        }
    }
}

fn publish_hy4_engram_report(
    report: &mut PlanReport,
    notes: &mut Vec<String>,
    plan: &PlannedHy4Engram,
) {
    let planned = PlannedEngramPlacement::from_decision(&plan.decision);
    notes.push(format!(
        "engram placement: {} (requested {}; {})",
        planned.status, planned.requested, planned.reason
    ));
    if let Some(warning) = &plan.warning {
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning.clone());
    }
    report.engram_placement = Some(planned);
    report.spark_remote_arena_plan = plan.spark_plan.clone();
    report.spark_leftover_bytes = (!plan.spark_leftovers.is_empty()).then_some(plan.spark_leftovers.clone());
}

pub(super) fn layout(
    model: &Model,
    input: &cuteafd_loader_plan::plan::PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> MemoryLayout {
    let available_spark_ranks = requested.spark_ranks().max(report.spark_ranks);
    if let Err(error) = validate_engram_request(opts, available_spark_ranks) {
        let what = format!("{error:#}");
        report.refuse_placement(
            what.clone(),
            "Use ENGRAM_PLACEMENT=auto or local, disable ENGRAM_WARM, or supply Spark ranks.",
        );
        return empty(vec![what]);
    }
    let routed_count = model.routed().len();
    let onboard_setting = opts.resolve_onboard(routed_count);
    let all_onboarded = routed_count > 0 && onboard_setting == Some(Onboard::Layers(routed_count));
    let auto_onboard = matches!(onboard_setting, None | Some(Onboard::Auto));
    let remote_world = if all_onboarded { 0 } else { requested.spark_ranks() };
    if opts.kv_tier.uses_spark() && remote_world == 0 {
        let what = format!(
            "Hy4-flash KV_TIER={} requires at least one Spark rank (got 0{}; #1521)",
            opts.kv_tier.label(),
            if all_onboarded { "; RTX_EXPERT_LAYERS=all disables Spark peers" } else { "" }
        );
        report.refuse_placement(
            what.clone(),
            "Supply Spark ranks (SPARK_COUNT > 0 with RTX_EXPERT_LAYERS=auto), or use KV_TIER=host-ddr5 or KV_TIER=off.",
        );
        return empty(vec![what]);
    }
    // Also in a refused plan: the launcher names the numbers of Sparks from it.
    if let Some(catalog) = &model.fitq2 { report.experts = catalog.routed.map(fitq2_experts); }
    if opts.expert_swap_boundary.is_enabled() {
        let mode = opts.expert_swap_boundary;
        if model.fitq2.is_none() {
            let what = format!(
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} requires a FITQ 2.0 checkpoint (EXL3 / non-FITQ2 checkpoints are unsupported)"
            );
            report.refuse_placement(what.clone(), "Set EXPERT_SWAP_BOUNDARY=off or use a FITQ 2.0 Hy4-flash checkpoint.");
            return empty(vec![what]);
        }
        if opts.rtx_bytes.len() != 1 {
            let what = format!(
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} requires 1 coordinator GPU (got {})",
                opts.rtx_bytes.len()
            );
            report.refuse_placement(what.clone(), "Use --rtx 1 or set EXPERT_SWAP_BOUNDARY=off.");
            return empty(vec![what]);
        }
        if all_onboarded {
            let what = format!(
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (RTX_EXPERT_LAYERS pins all {routed_count} routed layers)"
            );
            report.refuse_placement(what.clone(), "Lower RTX_EXPERT_LAYERS or set RTX_EXPERT_LAYERS=auto.");
            return empty(vec![what]);
        }
        if remote_world == 0 || !SPARK_WORLDS.contains(&remote_world) {
            let what = format!(
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} requires active Sparks ({SPARK_WORLDS:?}), got {remote_world}"
            );
            report.refuse_placement(what.clone(), "Use 1, 2, or 4 Sparks with --rtx 1, or set EXPERT_SWAP_BOUNDARY=off.");
            return empty(vec![what]);
        }
        if mode.is_online() && opts.hy4_dfly2 {
            let what = "Hy4-flash EXPERT_SWAP_BOUNDARY=on refuses speculative drafting (DFly2) until \
                 Step 4 residency-independent combine preserves strict bitwise spec == decode invariance"
                .to_string();
            report.refuse_placement(
                what.clone(),
                "Disable DFly2 (--speculator off / SPECULATOR=off) or use EXPERT_SWAP_BOUNDARY=static.",
            );
            return empty(vec![what]);
        }
    }
    // Without this, the plan below would quietly leave the Sparks out.
    if model.fitq2.is_some() && remote_world > 0 && !SPARK_WORLDS.contains(&remote_world) {
        let what = format!("a FITQ 2.0 package of Hy4-flash runs its experts on 1, 2 or 4 Sparks, not on {remote_world}");
        report.refuse_placement(what.clone(), "Use 1, 2 or 4 Sparks (SPARK_COUNT), or none.");
        return empty(vec![what]);
    }
    let explicit_waves = cuteafd_loader_plan::plan::layout::requested_prefill_waves(opts);

    if remote_world == 0 || !auto_onboard || opts.expert_swap_boundary.is_enabled() || opts.kv_tier.uses_spark() {
        return layout_for_experts(model, input, report, opts, remote_world, available_spark_ranks, &mut false);
    }

    let original_report = report.clone();
    let original_options = opts.clone();
    let mut cards_only = false;
    let remote_memory = layout_for_experts(model, input, report, opts, remote_world, available_spark_ranks, &mut cards_only);
    // Keep a requested multi-wave layout. If the Spark bank is unusable, try the same waves locally.
    if !cards_only && explicit_waves.is_some_and(|w| w > 1) {
        return remote_memory;
    }
    let remote_fits = cuteafd_loader_plan::plan::layout::layout_pass_fits(report, &remote_memory);
    if !remote_fits
        && (cuteafd_loader_plan::plan::layout::has_invalid_spark_policy(&original_options, remote_world)
            || cuteafd_loader_plan::plan::layout::configured_spark_rings().is_err())
    {
        return remote_memory;
    }
    // A refused pass ends with the hint that says why.
    let refused = (!report.placement_supported).then(|| report.hints.last().map(|hint| hint.what.clone())).flatten();
    let mut local_report = original_report;
    let mut local_options = original_options;
    let mut local_memory = layout_for_experts(model, input, &mut local_report, &mut local_options, 0, available_spark_ranks, &mut false);
    let local_fits = cuteafd_loader_plan::plan::layout::layout_pass_fits(&local_report, &local_memory);
    if cards_only || (!remote_fits && local_fits)
        || (remote_fits
            && local_fits
            && cuteafd_loader_plan::plan::layout::prefer_local_over_remote(&local_report, report, true))
    {
        if let Some(why) = refused {
            if local_fits {
                local_memory.notes.push(format!("all experts are on the cards, because the layout with Sparks is refused: {why}"));
            } else {
                // Retain the actual local solver failure alongside the missing program, including for pinned waves.
                local_report.refuse_placement(why, "Use a build with the Spark programs, or provide enough GPU memory for all layers.");
            }
        }
        *report = local_report;
        *opts = local_options;
        return local_memory;
    }
    if !remote_fits && !local_fits {
        cuteafd_loader_plan::plan::layout::append_fallback_refusal_hints(report, &local_report);
    }
    remote_memory
}

fn layout_for_experts(
    model: &Model,
    input: &cuteafd_loader_plan::plan::PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    ranks: usize,
    available_spark_ranks: usize,
    cards_only: &mut bool,
) -> MemoryLayout {
    let cfg = &model.cfg;
    let gpus = opts.rtx_bytes.len();
    report.bytes_by_owner.clear();

    let mut notes = vec![
        "Hy4-flash shared contract: header-exact packed arenas over named physical owners (#2478)".to_string(),
    ];
    if !matches!(gpus, 1 | 2) {
        report.refuse_placement(
            format!("Hy4-flash needs one or two coordinator GPUs, not {gpus}"),
            "Use --rtx 1 or --rtx 2.",
        );
        return empty(notes);
    }
    if opts.host_embedding {
        report.refuse_placement(
            "Hy4-flash keeps embed_tokens on coordinator GPU; --embedding-placement host is unsupported".into(),
            "Use --embedding-placement gpu.",
        );
        return empty(notes);
    }

    let exl3 = match model.fitq2.is_none().then(|| input.expert_catalog()).transpose() {
        Ok(catalog) => catalog,
        Err(error) => {
            report.refuse_placement(
                format!("Hy4-flash expert catalog refused: {error:#}"),
                "Use an EXL3 K4 MUL1 Hy4-flash checkpoint.",
            );
            return empty(notes);
        }
    };

    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::HY4_FLASH);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = PrefillShape { rows: prefill.unit_rows, waves: prefill.waves };

    let attention = match HY4_FLASH.check_attention(report.requested_attention, gpus, gpus == 2 && opts.head_split) {
        Ok(mode) => mode,
        Err(error) => {
            report.refuse_placement(
                format!("Hy4-flash attention placement refused: {error}"),
                "Use ATTENTION_PLACEMENT=auto, context, layers, or heads.",
            );
            return empty(notes);
        }
    };
    report.attention_placement = attention;

    let kv_format = opts.hy4_flash_kv.dsa;
    let sequences = opts.resolved_concurrency("hy4_flash");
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
                format!("Hy4-flash host inventory refused: {error:#}"),
                "Provide a host memory sample.",
            );
            return empty(notes);
        }
    };
    let spark_bytes: Vec<u64> = (0..ranks).map(|rank| opts.spark_capacity(rank)).collect();

    let tp2_dflash = opts.hy4_dfly2 && gpus == 2 && opts.tp2_dflash;
    if opts.tp2_dflash && (!opts.hy4_dfly2 || gpus != 2) {
        report.refuse_placement(
            "Hy4-flash TP2_DFLASH requires two coordinator GPUs and SPECULATOR=dfly2".into(),
            "Use --rtx 2 with --speculator dfly2, or set TP2_DFLASH=off.",
        );
        return empty(notes);
    }
    report.tp2_dflash = Some(tp2_dflash);

    let launch = match &model.fitq2 {
        None => None,
        Some(catalog) => {
            let opened = manifest_path.as_deref().context("a FITQ 2.0 package needs the PROGRAMS.json of the build that runs it")
                .and_then(|programs| Launch::open(input.checkpoint(), catalog.clone(), &LaunchRequest {
                    programs, gpus, attention, sparks: ranks,
                    rows: DenseRows { prefill: shape.rows as usize, decode: report.decode_rows as usize },
                    prefill: opts.fitq_prefill, decode: opts.fitq_decode, buckets: opts.decode_graph_buckets, prefill_reply: opts.spark_reply_formats.prefill(false),
                }));
            match opened {
                Ok(launch) => {
                    // Reject just the remote pass. The existing local pass re-resolves prefill and keeps Engram peers.
                    let routed = model.routed().len();
                    let onboard = opts.resolve_onboard(routed).unwrap_or(Onboard::Auto);
                    let refusal = launch.bank.cards_only_reason(onboard, routed)
                        .unwrap_or_else(|error| Some(format!("{error:#}")));
                    if let Some(why) = refusal {
                        *cards_only = true;
                        report.refuse_placement(format!("Hy4-flash FITQ 2.0 package refused: {why}"),
                            "Use a build with these programs (--manifest), or keep all experts on the cards.");
                        return empty(notes);
                    }
                    report.exl3_decode = Some(launch.decode.clone());
                    report.experts = Some(fitq2_experts(launch.bank.routed));
                    Some(launch)
                }
                Err(error) => {
                    report.refuse_placement(
                        format!("Hy4-flash FITQ 2.0 package refused: {error:#}"),
                        "Use a build with these programs (--manifest), another layout, or EXL3_PREFILL=exact or EXL3_DECODE=exact if only the INT8 programs of that phase are missing.",
                    );
                    return empty(notes);
                }
            }
        }
    };
    let experts = match (&launch, exl3) {
        (Some(launch), _) => Experts::Fitq2(launch),
        (None, Some(catalog)) => Experts::Exl3(catalog),
        (None, None) => unreachable!("a checkpoint is a FITQ 2.0 package or has an expert catalog"),
    };
    let facts_req = FactsRequest {
        bf16_target_head: opts.bf16_target_head,
        checkpoint: input.checkpoint(),
        experts,
        cfg,
        model_core: &model.core,
        dfly2: opts.hy4_dfly2,
        tp2_dflash,
        kv_format,
        swa_format: opts.hy4_flash_kv.swa,
        manifest_path: manifest_path.as_deref(),
        coordinator: Coordinator::Planned { rtx_bytes: opts.rtx_bytes.clone() },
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
        host_cache_bytes: opts.host_cache_bytes,
        prefix_entries: opts.prefix_entries("hy4_flash"),
        prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        prefix_slots: opts.prefix_slots,
        replies: opts.spark_reply_formats,
        decode_graphs: opts.decode_graphs, decode_graph_buckets: opts.decode_graph_buckets,
        expert_usage: opts.expert_usage,
        resident_weight_limit: Some(ResidentWeights(opts.weight_budget_bytes)),
        vision: report.vision,
        vision_replicas: opts.vision_replicas,
        media_cache_bytes: opts.media_cache_bytes,
        kv_tier: opts.kv_tier,
    };
    let inputs = match admission::gather(&facts_req) {
        Ok(inputs) => inputs,
        Err(refused) => {
            report.refuse_placement(refused.what, refused.how);
            return empty(notes);
        }
    };
    if let LocalPackage::Missing(reason) = &inputs.local {
        notes.push(format!("Hy4-flash RTX expert onboarding unavailable: {reason}"));
    }
    if let Some(why) = inputs.unloadable() { notes.push(why); }

    let routed = model.routed();
    let onboard = opts.resolve_onboard(routed.len()).unwrap_or(Onboard::Auto);
    let solve_req = hy4_flash::request(
        inputs.context,
        opts.pool_tokens,
        onboard,
        shape,
        Operation::Serving,
        inputs.resident_weight_limit,
        opts.spark_reply_formats,
    );
    let swap = admission::ExpertSwapOptions {
        boundary: opts.expert_swap_boundary,
        ..Default::default()
    };
    let missing_local = match &inputs.local {
        LocalPackage::Missing(reason) if ranks == 0 => Some(reason.clone()),
        _ => None,
    };
    let (mut inputs, mut admitted) = match admission::admit_with_boundary(
        experts,
        inputs,
        onboard,
        opts.pool_tokens,
        opts.spark_reply_formats,
        &swap,
    ) {
        Ok(solved) => solved,
        Err(error) => {
            let detail = match missing_local {
                Some(reason) => {
                    format!("Hy4-flash 0-Spark placement requires installed RTX expert package: {reason} ({error:#})")
                }
                None => format!("Hy4-flash joint admission refused: {error:#}"),
            };
            report.refuse_placement(
                detail,
                if opts.expert_swap_boundary.is_enabled() {
                    "Use 1×RTX + 1/2/4 Sparks on a FITQ 2.0 checkpoint (without DFly2 for EXPERT_SWAP_BOUNDARY=on), or set EXPERT_SWAP_BOUNDARY=off."
                } else if launch.is_some() {
                    "Add Spark ranks or a card, or lower POOL_TOKENS, PREFILL_ROWS or DECODE_ROWS."
                } else {
                    "Install exl3-hy4f-k45-mul1 beside PROGRAMS.json, use a compact core view, or add Spark ranks."
                },
            );
            return empty(notes);
        }
    };

    // KV-first Spark admission (`SPARK_ADMISSION_ORDER`): reserve `#1519` Spark KV-tier vaults
    // before evaluating Spark Remote Engram so both owners never double-allocate Spark leftovers.
    let mut spark_kv_plan = if opts.kv_tier.uses_spark() {
        let components = match inputs.spark_kv_components() {
            Ok(components) => components,
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4-flash Spark KV-tier component layout refused: {error}"),
                    "Use a supported Hy4-flash KV format/layout or set KV_TIER=off.",
                );
                return empty(notes);
            }
        };
        match cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            ranks,
            crate::families::hy4_flash::execution::PAGE_ROWS as u16,
            &components,
            opts.target_pool_tokens,
        ) {
            Ok(plan) => Some(plan),
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4-flash KV_TIER={} Spark vault admission refused: {error:#}", opts.kv_tier.label()),
                    "Add Spark memory headroom or use KV_TIER=host-ddr5 or KV_TIER=off.",
                );
                return empty(notes);
            }
        }
    } else {
        None
    };

    // Build baseline Spark DeviceLayouts to compute exact per-rank Spark leftovers across all
    // configured Spark ranks (`available_spark_ranks`, including table-only ranks when `ranks == 0`).
    let mut baseline_sparks = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
        let items = match admitted.solved.items(location) {
            Ok(items) => items,
            Err(error) => {
                report.refuse_placement(format!("Hy4-flash Spark ledger refused: {error}"), "Check Spark budgets.");
                return empty(notes);
            }
        };
        baseline_sparks.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0,
            items,
        });
    }
    let mut spark_leftovers = hy4_spark_leftover_bytes(opts, &baseline_sparks, available_spark_ranks);
    if let Some(kv_plan) = &spark_kv_plan {
        let kv_deduct = kv_plan
            .per_rank_arena_bytes
            .saturating_add(kv_plan.per_rank_registration_bytes)
            .saturating_add(cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
        for leftover in &mut spark_leftovers {
            *leftover = leftover.saturating_sub(kv_deduct);
        }
    }
    let mut planned_engram = match evaluate_hy4_engram_plan(
        input.checkpoint(),
        cfg,
        opts,
        gpus,
        available_spark_ranks,
        ranks > 0,
        spark_leftovers,
    ) {
        Ok(plan) => plan,
        Err(error) => {
            let what = format!("{error:#}");
            report.refuse_placement(
                what.clone(),
                "Use ENGRAM_PLACEMENT=auto or local, disable ENGRAM_WARM, or add Spark headroom.",
            );
            return empty(notes);
        }
    };

    // Upgrade coordinator host admission to 4 independently 2 MiB THP-rounded RowCaches + 4
    // RegisteredScratchPools ("remote-arena/engram-scratch") whenever Engram resolves to Spark.
    if planned_engram.is_spark() {
        match admission::re_admit_with_spark_engram(&inputs, &admitted, solve_req) {
            Ok((spark_inputs, spark_admitted)) => {
                inputs = spark_inputs;
                admitted = spark_admitted;
                if opts.kv_tier.uses_spark() {
                    let components = match inputs.spark_kv_components() {
                        Ok(components) => components,
                        Err(error) => {
                            report.refuse_placement(
                                format!("Hy4-flash Spark KV-tier component layout refused: {error}"),
                                "Use a supported Hy4-flash KV format/layout or set KV_TIER=off.",
                            );
                            return empty(notes);
                        }
                    };
                    spark_kv_plan = match cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                        &admitted.solved,
                        ranks,
                        crate::families::hy4_flash::execution::PAGE_ROWS as u16,
                        &components,
                        opts.target_pool_tokens,
                    ) {
                        Ok(plan) => Some(plan),
                        Err(error) => {
                            report.refuse_placement(
                                format!("Hy4-flash KV_TIER={} Spark vault admission refused: {error:#}", opts.kv_tier.label()),
                                "Add Spark memory headroom or use KV_TIER=host-ddr5 or KV_TIER=off.",
                            );
                            return empty(notes);
                        }
                    };
                }
            }
            Err(error) => match opts.engram_placement {
                EngramPlacementMode::Auto => {
                    planned_engram.demote_auto_to_local(format!(
                        "coordinator host headroom cannot fit 4-layer Spark Remote Engram THP RowCaches + registered scratch pools ({error})"
                    ));
                }
                EngramPlacementMode::Spark => {
                    report.refuse_placement(
                        format!("ENGRAM_PLACEMENT=spark refused by coordinator host admission: {error}"),
                        "Free coordinator host RAM or use ENGRAM_PLACEMENT=local.",
                    );
                    return empty(notes);
                }
                EngramPlacementMode::Local => {}
            },
        }
    }

    if opts.expert_swap_boundary.is_enabled() {
        let warning = crate::families::hy4_flash::fitq2::routed::expert_swap_unqualified_warning(
            opts.expert_swap_boundary,
            ranks,
        );
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning);
    }

    if let Some(Ok((_, Some(reason)))) = input.checkpoint().view.as_ref()
        .map(|view| crate::families::hy4_flash::second_source::vision_mode(view, report.vision)) {
        notes.push(format!("VISION=auto serves text only: {reason}"));
    }
    report.encoder = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
    if let Some(vision) = &inputs.vision {
        notes.push(format!("Hy4-flash bundled ViT: packed arena {:.2} GiB + scratch {:.2} GiB ({} merged rows), owner {:?}",
            vision.inventory.arena.bytes() as f64 / GIB, vision.inventory.scratch as f64 / GIB,
            vision.inventory.max_output_rows, report.encoder.as_ref().map(|e| &e.kind)));
    }
    if let Some(kv_plan) = &spark_kv_plan {
        let spark_units = match kv_plan.runtime_capacity_units() {
            Ok(units) => units,
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4-flash KV_TIER={} Spark capacity units refused: {error}", opts.kv_tier.label()),
                    "Add Spark memory headroom or use KV_TIER=off.",
                );
                return empty(notes);
            }
        };
        let exact_host_plan = match cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
            opts.kv_tier,
            inputs.raw_host_quota_bytes,
            opts.host_cache_bytes.is_some(),
            spark_units,
            inputs.host_geometry,
            inputs.prefix_entries,
            None,
        ) {
            Ok(plan) => plan,
            Err(error) => {
                report.refuse_placement(
                    format!("Hy4-flash KV_TIER={} host vault sizing refused: {error:#}", opts.kv_tier.label()),
                    "Raise HOST_CACHE_BYTES or use KV_TIER=off.",
                );
                return empty(notes);
            }
        };
        if inputs.kv_tier_host != Some(exact_host_plan) {
            inputs.kv_tier_host = Some(exact_host_plan);
            inputs.host_prefix.quota_bytes = exact_host_plan.total_pinned_bytes;
            match admission::admit_with_boundary(
                experts,
                inputs.clone(),
                onboard,
                opts.pool_tokens,
                opts.spark_reply_formats,
                &swap,
            ) {
                Ok((refined_inputs, refined_admitted)) => {
                    inputs = refined_inputs;
                    admitted = refined_admitted;
                    if let Ok(comps) = inputs.spark_kv_components() {
                        if let Ok(refined_kv) = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                            &admitted.solved,
                            ranks,
                            crate::families::hy4_flash::execution::PAGE_ROWS as u16,
                            &comps,
                            opts.target_pool_tokens,
                        ) {
                            if let Ok(refined_units) = refined_kv.runtime_capacity_units() {
                                if let Ok(final_host) = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                                    opts.kv_tier,
                                    inputs.raw_host_quota_bytes,
                                    opts.host_cache_bytes.is_some(),
                                    refined_units,
                                    inputs.host_geometry,
                                    inputs.prefix_entries,
                                    None,
                                ) {
                                    inputs.kv_tier_host = Some(final_host);
                                    inputs.host_prefix.quota_bytes = final_host.total_pinned_bytes;
                                }
                            }
                            spark_kv_plan = Some(refined_kv);
                        }
                    }
                }
                Err(error) => {
                    report.refuse_placement(
                        format!("Hy4-flash KV_TIER={} refined host admission refused: {error:#}", opts.kv_tier.label()),
                        "Free coordinator host RAM or use KV_TIER=off.",
                    );
                    return empty(notes);
                }
            }
        }
    }

    let host_quota = inputs.kv_tier_host.map_or(inputs.host_prefix.quota_bytes, |p| p.total_pinned_bytes);
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = host_quota;
    report.host_ledger = match admitted.host_ledger(host_quota) {
        Ok(ledger) => Some(ledger),
        Err(error) => {
            report.refuse_placement(format!("Hy4-flash host ledger refused: {error}"), "Check host RAM budget.");
            return empty(notes);
        }
    };
    let placed = admitted.placement;
    let onboarded = placed.onboard_layers;
    if let (Some(launch), Some(inventory)) = (&launch, &mut report.fitq2) {
        let accounting = if let Some(cache) = &admitted.partial_expert_cache {
            launch.accounting_for(&inputs.targets[0], &cache.rtx_layers)
        } else {
            launch.accounting(&inputs.targets[0], onboarded)
        };
        match accounting {
            Ok(accounting) => {
                inventory.expert_tile_order = Some(launch.bank.tile_order);
                inventory.resident_accounting = Some(accounting);
            }
            Err(error) => {
                report.refuse_placement(format!("Hy4-flash FITQ 2.0 weights refused: {error:#}"), "Check the package.");
                return empty(notes);
            }
        }
    }
    report.bytes_by_owner.insert(
        "coordinator target arenas".into(),
        inputs.targets.iter().map(|t| t.arena.bytes() as u64).sum(),
    );
    let routed_total = if let Some(cache) = &admitted.partial_expert_cache {
        let spark_total: u64 = inputs.spark[onboarded].iter().map(|r| r.experts).sum();
        cache.arena_layout.bytes() as u64 + spark_total
    } else {
        model.routed_bytes
    };
    report.bytes_by_owner.insert("routed expert weights".into(), routed_total);

    notes.push(format!(
        "Hy4-flash attention {}: pool {} tokens (12 DSA layers paged, 30 SWA-512 fixed per-sequence rings); \
         {} of {} routed layers onboarded ({}); {} ({:.2} GiB); unit {} x {} waves; C{}",
        placed.attention_summary(),
        placed.pool_tokens,
        onboarded,
        routed.len(),
        if gpus == 2 { "TP2 768+768" } else { "whole 1536" },
        inputs.engram_mapped.reason,
        inputs.engram_mapped.table_bytes as f64 / (1u64 << 30) as f64,
        shape.rows,
        shape.waves,
        sequences
    ));
    if let Some(cache) = &admitted.partial_expert_cache {
        let pull_note = cache.online.as_ref().map_or_else(String::new, |o| {
            format!(
                ", pull_area_bytes={}, k_stage={}",
                o.sizing.pull_area_raw_bytes, o.sizing.k_stage
            )
        });
        notes.push(format!(
            "EXPERT_SWAP_BOUNDARY={}: pinned_layers={}, partial_layers={}, cached_experts={}, arena_bytes={}{pull_note}",
            cache.plan.boundary,
            onboarded,
            cache.partial_layer_ids.len(),
            cache.plan.cached_expert_count,
            cache.arena_layout.bytes(),
        ));
    } else if opts.expert_swap_boundary.is_enabled() {
        let mode = opts.expert_swap_boundary;
        let note = match &admitted.partial_cache_fallback {
            Some(hy4_flash::PartialCacheFallback::SparkCapacityShortfall { detail }) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: Spark capacity could not fit online expert export allocations ({detail}); kept whole-layer placement (use EXPERT_SWAP_BOUNDARY=static or add Spark headroom)"
            ),
            Some(hy4_flash::PartialCacheFallback::CardVramShortfall { detail }) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: insufficient card VRAM above the {} token KV pool ({detail}; off onboard_layers={onboarded}); kept whole-layer placement (set POOL_TOKENS below {} to budget card VRAM for partial experts)",
                placed.pool_tokens, placed.pool_tokens,
            ),
            Some(hy4_flash::PartialCacheFallback::HostOrOtherShortfall { detail }) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: host/staging capacity could not fit partial cache staging ({detail}); kept whole-layer placement"
            ),
            Some(hy4_flash::PartialCacheFallback::AllLayersOnCards) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: all {onboarded} routed layers already live on cards; kept whole-layer placement"
            ),
            None => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: fell back to whole-layer placement (off onboard_layers={onboarded})"
            ),
        };
        notes.push(note);
    }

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
        device.items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("hy4_flash"));
        notes.push(format!(
            "rtx{gpu}: target arena {:.2} GiB ({} views)",
            inputs.targets[gpu].arena.bytes() as f64 / GIB,
            inputs.targets[gpu].arena.views().len()
        ));
        devices.push(device);
    }
    let mut widest = 0u64;
    for rank in 0..ranks {
        let charge = &inputs.spark[onboarded][rank];
        widest = widest.max(charge.experts);
        let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
        let items = match admitted.solved.items(location) {
            Ok(items) => items,
            Err(error) => {
                report.refuse_placement(format!("Hy4-flash Spark ledger refused: {error}"), "Check Spark budgets.");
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
    attach_spark_engram_items(&mut devices, opts, &planned_engram);
    if let Some(kv_plan) = &spark_kv_plan {
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, kv_plan);
        let host_note = inputs
            .kv_tier_host
            .as_ref()
            .map(cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary)
            .unwrap_or_default();
        notes.push(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, {host_note})",
            opts.kv_tier.label(),
            kv_plan.per_rank_arena_bytes as f64 / GIB,
            kv_plan.cluster_arena_bytes as f64 / GIB,
            kv_plan.complete_vault_tokens,
            kv_plan.complete_native_units,
            kv_plan.per_rank_registration_bytes,
        ));
    } else if let Some(host_plan) = &inputs.kv_tier_host {
        notes.push(format!(
            "KV_TIER={}: {}",
            opts.kv_tier.label(),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
        ));
    }
    publish_hy4_engram_report(report, &mut notes, &planned_engram);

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

#[cfg(test)]
mod engram_demotion_tests {
    use super::*;
    use cuteafd_core::remote_arena::{
        EngramColumnMap, ENGRAM_HY4_FLASH_FP8_ROW_BYTES, plan_spark_remote_arenas,
    };

    #[test]
    fn demote_auto_to_local_clears_spark_remote_arena_plan_and_warning() {
        let cols = [16u64; 16];
        let layer_cols: [&[u64]; 4] = [&cols, &cols, &cols, &cols];
        let map = EngramColumnMap::from_layer_columns(
            &layer_cols,
            ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
            2,
        )
        .expect("column map");
        let leftovers = vec![8 << 30, 8 << 30];
        let spark_plan = plan_spark_remote_arenas(&leftovers, 0, &map, 4096)
            .expect("spark remote arena plan");
        assert!(spark_plan.engram_granted());

        let mut planned = PlannedHy4Engram {
            decision: EngramPlacementDecision {
                requested: EngramPlacementMode::Auto,
                resolved: ResolvedEngramPlacement::Spark,
                reason: "fits on 2 Sparks".into(),
            },
            spark_plan: Some(spark_plan),
            spark_leftovers: leftovers.clone(),
            warning: Some(engram_unqualified_warning(1, 2, false)),
        };

        let mut devices_before = Vec::new();
        let opts = LayoutOptions::default();
        attach_spark_engram_items(&mut devices_before, &opts, &planned);
        assert_eq!(devices_before.len(), 2);

        planned.demote_auto_to_local("coordinator host admission declined".into());
        assert!(!planned.is_spark());
        assert_eq!(planned.decision.resolved, ResolvedEngramPlacement::Local);
        assert!(
            planned.spark_plan.is_none(),
            "demoted auto plan must clear spark_plan so PlanReport never advertises unused Spark arenas"
        );
        assert!(planned.warning.is_none());
        assert_eq!(planned.spark_leftovers, leftovers);

        let mut devices_after = Vec::new();
        attach_spark_engram_items(&mut devices_after, &opts, &planned);
        assert!(devices_after.is_empty());
    }
}
