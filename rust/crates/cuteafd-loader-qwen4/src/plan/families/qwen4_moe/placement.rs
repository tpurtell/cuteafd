//! Qwen4 MoE `cuteafd plan --layout` over the shared `QwenMoe` recipe: the same
//! contract and solve serving admits, over forecast budgets in place of the live
//! pre-weight samples.
use crate::families::qwen4::Qwen4Config;
use crate::families::qwen4::moe_fp8::Publication;
use crate::{placement::families::qwen4::moe_plan::CompactCore, placement::families::qwen4::moe_plan::CorePrograms, placement::families::qwen4::moe_plan::Exl3Experts, placement::families::qwen4::moe_plan::ExpertPrograms, placement::families::qwen4::moe_plan::Model, placement::families::qwen4::moe_plan::MountMode, placement::families::qwen4::moe_plan::ProgramKit, placement::families::qwen4::moe_plan::QwenMoe, placement::families::qwen4::moe_plan::Shape, placement::families::qwen4::moe_plan::DECODE_ROWS};
use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Budget, placement::planner::Device, placement::planner::Domain, placement::planner::Location};
use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard};
use crate::plan::layout::qwen as qwen_layout;
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanReport};
use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
use anyhow::Context as _;
use std::path::{Path, PathBuf};

const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

fn refused(report: &mut PlanReport, what: String, how: &str) -> MemoryLayout {
    report.refuse_placement(what.clone(), how);
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![what] }
}

/// The sealed program kit beside the selected (or installed) PROGRAMS.json.
pub(super) fn program_kit(manifest: Option<&Path>) -> Result<ProgramKit, PathBuf> {
    let manifest = manifest.map_or_else(|| PathBuf::from(INSTALLED_MANIFEST), Path::to_path_buf);
    ProgramKit::beside(&manifest).ok_or_else(|| manifest.with_file_name(ProgramKit::DIRECTORY))
}

fn spark(rank: usize) -> Location {
    Location { device: Device::Spark(rank as u8), domain: Domain::Managed }
}

/// Plan budgets are forecasts of the samples serving takes before weights load.
fn budget(id: String, locations: Vec<Location>, physical: u64, occupied: u64, source: &str) -> Budget {
    Budget {
        id,
        locations,
        physical_bytes: physical,
        logical_bytes: physical,
        headroom: 0,
        baseline: Baseline::Forecast { occupied, source: source.into(), assumed: true },
    }
}

/// Derive Spark encoder candidate budgets from the validated per-rank Spark budgets,
/// propagating any invalid baseline/headroom refusal instead of substituting 0 headroom.
pub(super) fn spark_encoder_layouts(
    spark_budgets: &[Budget],
) -> Result<Vec<DeviceLayout>, cuteafd_loader_placement::placement::planner::Refusal> {
    spark_budgets
        .iter()
        .enumerate()
        .map(|(rank, budget)| {
            let free = budget.available()?;
            Ok(DeviceLayout {
                kind: DeviceKind::Spark,
                index: rank as u32,
                capacity_bytes: free,
                worker_budget_bytes: free,
                items: Vec::new(),
                kv_tokens: 0,
            })
        })
        .collect()
}

/// Offline `--layout` planner budgets: physical capacities and occupancy forecasts.
/// `layout` applies the same caps and reserves the daemon's live budgets carry.
pub(super) fn forecast_budgets(
    opts: &cuteafd_loader_plan::plan::layout::LayoutOptions,
    ranks: usize,
    total_host: u64,
    available_host: u64,
) -> Vec<Budget> {
    let mut budgets = vec![budget(
        "host".into(),
        vec![Location::HOST, Location::PINNED],
        total_host,
        total_host.saturating_sub(available_host),
        "plan host sample",
    )];
    for (gpu, &bytes) in opts.rtx_bytes.iter().enumerate() {
        budgets.push(budget(
            format!("rtx{gpu}"),
            vec![Location::coordinator(gpu as u8)],
            bytes,
            0,
            "plan coordinator budget",
        ));
    }
    for rank in 0..ranks {
        budgets.push(budget(
            format!("spark{rank}"),
            vec![spark(rank)],
            opts.spark_capacity(rank),
            0,
            "plan Spark budget",
        ));
    }
    budgets
}

/// Construct the exact `moe_plan::Shape` (including selected `kv_format` and `decode_rows`)
/// for an offline `--layout` request.
pub(super) fn build_shape(
    cfg: &Qwen4Config,
    opts: &cuteafd_loader_plan::plan::layout::LayoutOptions,
    ranks: usize,
    prefill_rows: usize,
    prefill_waves: usize,
    attention: AttentionPlacement,
) -> Shape {
    Shape {
        embedding_home: crate::placement::families::qwen4::moe_plan::embedding_home(opts.host_embedding),
        attention,
        rtx: opts.rtx_bytes.len(),
        sparks: ranks,
        onboard: match opts.resolve_onboard(cfg.layers) {
            None | Some(Onboard::Auto) => None,
            Some(Onboard::Layers(count)) => Some(count),
        },
        mtp: opts.native_mtp_layers > 0,
        mtp_on_sparks: false,
        graphs: opts.decode_graphs,
        live_core: opts.decode_graph_buckets == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On,
        prefill_rows,
        prefill_waves,
        decode_rows: crate::families::qwen4::decode_capacity(opts.decode_rows as usize),
        separate_prefill_slot: true,
        context_pin: (opts.context_tokens > 0).then_some(opts.context_tokens),
        sequences: u32::try_from(opts.resolved_state_slots(cfg.family_id())).unwrap_or(u32::MAX),
        retained_marks: u32::try_from(opts.prefix_entries(cfg.family_id())).unwrap_or(u32::MAX),
        mark_ring_bytes: 0,
        pool_pin: opts.pool_tokens.filter(|&tokens| tokens > 0),
        resident_weight_limit: (opts.weight_budget_bytes > 0).then_some(opts.weight_budget_bytes),
        host_cache_bytes: opts.host_cache_bytes,
        mount_mode: MountMode::DirectMount,
        kv_format: opts.qwen_kv,
        decode_reserve_chunk: opts.kv_decode_reserve_chunk,
    }
}

/// One coordinator rank's offline code set, as the daemon's pending code loads it: the selected
/// core and routed programs, rank 0's external drafter projections, and on every rank a split
/// view's projection programs under that view's family (trellis or native FP8).
pub(super) fn rank_programs(
    model: &Model,
    shape: &Shape,
    expert: &ExpertPrograms,
    core: &CorePrograms,
    rank: usize,
    drafter: Option<&crate::families::qwen4::draft_prefix::ParsedDrafter>,
    compact: Option<&CompactCore>,
) -> anyhow::Result<cuteafd_loader_placement::placement::ProgramSet> {
    use crate::placement::families::qwen4::moe_plan::MoeDrafter;
    let selected = model.selected_programs(shape, expert, core, rank)?;
    let selected = match drafter {
        Some(config) if rank == 0 => {
            let names = MoeDrafter::program_names(config);
            selected.with_names(&[MoeDrafter::PROGRAM_FAMILY], names.iter().map(String::as_str))
        }
        _ => selected,
    };
    // After the selected set, so a kit without the stage programs refuses by their name first.
    Ok(match compact {
        Some(compact) => {
            let names = compact.programs(model.geometry(), shape)?;
            selected.with_names(&[compact.program_family()], names.iter().map(String::as_str))
        }
        None => selected,
    })
}

pub(super) fn layout(cfg: &Qwen4Config, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut PlanReport,
    opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: ExpertPlacement) -> MemoryLayout {
    let available_spark_ranks = requested.spark_ranks();
    if let Err(error) = crate::plan::layout::engram::validate_engram_request(opts, available_spark_ranks) {
        return refused(
            report,
            format!("{error:#}"),
            "Use ENGRAM_PLACEMENT=auto or local, disable ENGRAM_WARM, or supply Spark ranks.",
        );
    }
    let onboard_setting = opts.resolve_onboard(cfg.layers);
    let all_onboarded = cfg.layers > 0
        && onboard_setting == Some(cuteafd_loader_placement::placement::Onboard::Layers(cfg.layers));
    let auto_onboard = matches!(onboard_setting, None | Some(cuteafd_loader_placement::placement::Onboard::Auto));
    let remote_world = if all_onboarded { 0 } else { requested.spark_ranks() };
    if opts.kv_tier.uses_spark() && remote_world == 0 {
        return refused(
            report,
            format!(
                "Qwen4 MoE KV_TIER={} requires at least one Spark rank (got 0{}; #1521)",
                opts.kv_tier.label(),
                if all_onboarded { "; RTX_EXPERT_LAYERS=all disables Spark peers" } else { "" }
            ),
            "Supply Spark ranks (SPARK_COUNT > 0 with RTX_EXPERT_LAYERS=auto), or use KV_TIER=host-ddr5 or KV_TIER=off.",
        );
    }
    let explicit_waves = cuteafd_loader_plan::plan::layout::requested_prefill_waves(opts);

    if remote_world == 0 || !auto_onboard || explicit_waves.is_some_and(|w| w > 1) || opts.kv_tier.uses_spark() {
        return layout_for_experts(cfg, input, report, opts, remote_world, all_onboarded, available_spark_ranks);
    }

    let original_report = report.clone();
    let original_options = opts.clone();
    let remote_memory = layout_for_experts(cfg, input, report, opts, remote_world, false, available_spark_ranks);
    let remote_fits = cuteafd_loader_plan::plan::layout::layout_pass_fits(report, &remote_memory);
    if !remote_fits && (cuteafd_loader_plan::plan::layout::has_invalid_spark_policy(&original_options, remote_world)
        || cuteafd_loader_plan::plan::layout::configured_spark_rings().is_err()) {
        return remote_memory;
    }
    let mut local_report = original_report;
    let mut local_options = original_options;
    let local_memory = layout_for_experts(cfg, input, &mut local_report, &mut local_options, 0, false, available_spark_ranks);
    let local_fits = cuteafd_loader_plan::plan::layout::layout_pass_fits(&local_report, &local_memory);
    // Qwen4 MoE has no vision-only Spark workers, so require encoder parity when both passes fit.
    if (!remote_fits && local_fits)
        || (remote_fits && local_fits && cuteafd_loader_plan::plan::layout::prefer_local_over_remote(&local_report, report, true))
    {
        *report = local_report;
        *opts = local_options;
        return local_memory;
    }
    if !remote_fits && !local_fits {
        cuteafd_loader_plan::plan::layout::append_fallback_refusal_hints(report, &local_report);
    }
    remote_memory
}

fn layout_for_experts(cfg: &Qwen4Config, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut PlanReport,
    opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, ranks: usize, all_onboarded: bool,
    available_spark_ranks: usize) -> MemoryLayout {
    let gpus = opts.rtx_bytes.len();
    report.bytes_by_owner.clear();
    if let Err(error) = crate::placement::families::qwen4::moe_plan::require_qualified_embedding(
        crate::placement::families::qwen4::moe_plan::embedding_home(opts.host_embedding)) {
        return refused(report, error.to_string(), "Use --embedding-placement gpu.");
    }
    let attention = match report.requested_attention {
        None | Some(AttentionPlacement::Layers) => AttentionPlacement::Layers,
        Some(AttentionPlacement::Heads) => {
            let launch = crate::families::qwen4::head_split::MoeLaunch {
                cfg,
                gpus,
                kv_format: opts.qwen_kv,
                decode_rows: usize::try_from(opts.decode_rows).unwrap_or(DECODE_ROWS),
                original_core: input.checkpoint().core_view()
                    == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
                fitq2: false,
            };
            if let Err(error) = launch.check() {
                return refused(
                    report,
                    error.to_string(),
                    "Use ATTENTION_PLACEMENT=auto or layers, or 2 RTX with CORE_VIEW=original, GQA_KV_CACHE=fp8 or bf16, and DECODE_ROWS <= 64.",
                );
            }
            AttentionPlacement::Heads
        }
        Some(other) => return refused(report, format!("Qwen4 MoE attention placement {other} is not planned: supported modes are layers (default) or heads on 2 RTX"), "Use ATTENTION_PLACEMENT=auto, layers, or heads."),
    };
    report.attention_placement = attention;
    let limits = super::prefill_limits(ranks == 0);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill_for_onboard(report, error, all_onboarded, cfg.layers),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    if !super::CAPACITIES.contains(&(prefill.unit_rows as u32))
        || (ranks == 0 && prefill.waves != 1)
    {
        return refused(report, format!("Qwen4 MoE prefill {} x {} rows has no admitted slot", prefill.waves,
            prefill.unit_rows), "Use 1 to 4 Spark prefill waves (1 local) with 64, 128, 2048, 2752 or 4096 rows.");
    }
    let kit = match program_kit(opts.workspace_manifest.as_deref()) {
        Ok(kit) => kit,
        Err(path) => return refused(report, format!("Qwen4 MoE admission needs the sealed qwen4moe program kit \
            at {}", path.display()), "Install the qwen4moe kit beside PROGRAMS.json or pass --workspace-manifest."),
    };
    let model = match Model::open_view(&input.checkpoint().snapshot, input.checkpoint().core_view()) {
        Ok(model) => model,
        Err(error) => return refused(report, format!("Qwen4 MoE checkpoint inventory refused: {error:#}"),
            "Serve the complete official Qwen4-35B-A3B-FP8 publication, or an MC EXL3 quant at CORE_VIEW=original, \
             k8-compact, k6-compact or fp8-compact."),
    };
    // The kit's SM121 role holds the unit-major FP8 Spark programs; MC EXL3 Spark ranks run
    // their own exl3-qwen4moe package instead (#614).
    let (expert, core) = match kit.open(ranks > 0 && model.publication() == Publication::Fp8) {
        Ok(programs) => programs,
        Err(error) => return refused(report, format!("Qwen4 MoE program kit refused: {error:#}"),
            "Install the role tables and receipts sealed together for this build."),
    };
    let (total, available) = match cuteafd_loader_plan::plan::layout::planner_host_memory(opts.host_memory,
        cuteafd_loader_plan::plan::layout::HostMemorySample::Raw) {
        Ok(memory) => memory,
        Err(error) => return refused(report, format!("Qwen4 MoE host inventory refused: {error:#}"),
            "Provide a host memory sample."),
    };
    let mut budgets = forecast_budgets(opts, ranks, total, available);
    let mut shape = build_shape(
        cfg,
        opts,
        ranks,
        prefill.unit_rows as usize,
        prefill.waves as usize,
        attention,
    );
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    budgets[0].headroom = cuteafd_loader_placement::placement::reserve::host(total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR);
    let mut arches = Vec::with_capacity(gpus);
    for budget in &mut budgets[1..=gpus] {
        let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(budget.physical_bytes, None);
        budget.logical_bytes = policy.gpu_cap_bytes(budget.physical_bytes);
        budget.headroom = cuteafd_loader_placement::placement::reserve::gpu(cfg.family_id());
        budget.baseline = Baseline::Forecast { occupied: arch.context_bytes,
            source: "SM120 context forecast".into(), assumed: true };
        arches.push(arch);
    }
    // The MUL1 prefill routes of each coordinator GPU depend on its SM count.
    let rank_sms = (0..arches.len()).map(|rank| opts.coordinator_sms(rank) as usize).collect::<Vec<_>>();
    for budget in &mut budgets[1 + gpus..] {
        if let Some(cap) = policy.spark_cap {
            if cap == 0 || cap > budget.physical_bytes {
                return refused(report, format!("Qwen4 MoE placement refused: SPARK_MEMORY_CAP ({cap}) exceeds {} physical capacity ({})",
                    budget.id, budget.physical_bytes), "Set SPARK_MEMORY_CAP within physical Spark memory.");
            }
            budget.logical_bytes = cap;
        }
        budget.headroom = cuteafd_loader_placement::placement::reserve::spark();
    }
    // Build shared Qwen encoder candidates (Spark -> RTX -> Off for Auto) using the
    // exact Spark pre-expert headroom derived from the budgets above; `QwenMoe` owns
    // every physical Spark budget once, so `encoders.spark_budgets` is unused here.
    let spark_layouts = match spark_encoder_layouts(&budgets[1 + gpus..]) {
        Ok(layouts) => layouts,
        Err(error) => {
            return refused(
                report,
                format!("Qwen4 MoE placement refused: {error}"),
                "Check Spark memory capacity, SPARK_MEMORY_CAP, and SPARK_RESERVE.",
            );
        }
    };
    let encoders = match qwen_layout::qwen_encoders(report, opts, &spark_layouts, gpus) {
        Ok(encoders) => encoders,
        Err(error) => {
            let reason = format!("{error:#}");
            if report.encoder.is_none() {
                report.encoder = Some(cuteafd_loader_plan::plan::encoder::EncoderPlacement {
                    kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Off,
                    weights: 0,
                    scratch: 0,
                    replicas: Vec::new(),
                    reason: reason.clone(),
                    shortfall: 0,
                });
            }
            return refused(report, format!("Qwen4 MoE vision: {reason}"),
                "Use the bundled tower or --vision=off.");
        }
    };
    let mut host_for_refusal = None;
    let context_for_refusal = shape.context_pin.unwrap_or_else(|| model.max_context());
    let prepared = (|| -> anyhow::Result<_> {
        model.resolve_live_core(&mut shape, opts.decode_graph_buckets, opts.qwen_exact_packing,
            report.vision == cuteafd_loader_plan::plan::MediaMode::Off, opts.qwen4_moe_drafter_snapshot.is_some(),
            &expert, &core)?;
        use crate::families::qwen4::draft_prefix::ParsedDrafter;
        // One validated descriptor serves program selection and owner geometry.
        let drafter_config = opts.qwen4_moe_drafter_snapshot.as_deref().map(ParsedDrafter::read).transpose()?;
        shape.mark_ring_bytes = drafter_config.as_ref().filter(|_| opts.keeps_draft(cfg.family_id()))
            .map_or(0, |drafter| drafter.config().ring_bytes(opts.draft_kv_cache));
        let (mark, host_geom) = if shape.attention == AttentionPlacement::Heads {
            let cache_geom = crate::serving_capacity::qwen_cache_geometry_heads_rows(
                cfg, cfg.layers, shape.mtp, shape.kv_format, shape.decode_rows,
            )?;
            let mark = cache_geom.ranks[0].retained_mark_bytes.checked_add(shape.mark_ring_bytes)
                .context("Qwen4 MoE prefix mark overflow")?;
            let mut host_geom = crate::placement::families::qwen4::host::prefix_geometry_heads(
                cfg, cfg.layers, shape.mtp, shape.kv_format, shape.decode_rows,
            )?;
            host_geom.mark_bytes = host_geom.mark_bytes.checked_add(shape.mark_ring_bytes)
                .context("Qwen4 MoE host prefix mark overflow")?;
            (mark, host_geom)
        } else {
            let cache_geom = crate::serving_capacity::qwen_cache_geometry_rows_for_moe_rht128(
                cfg, cfg.layers, shape.mtp, shape.kv_format, shape.decode_rows, shape.rtx, shape.sparks,
            )?;
            let mark = cache_geom.ranks[0].retained_mark_bytes.checked_add(shape.mark_ring_bytes)
                .context("Qwen4 MoE prefix mark overflow")?;
            let host_geom = cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: cache_geom.logical_unit_rows,
                page_bytes: cache_geom.ranks[0].persistent_unit_bytes,
                mark_bytes: mark,
                draft_bytes: 0,
                draft_page_bytes: 0,
            };
            (mark, host_geom)
        };
        let entries = opts.prefix_entries(cfg.family_id());
        let host_active = entries > 0
            && host_geom.host_tier_active(opts.host_cache_bytes, total, host_geom.chunk_bytes());
        if opts.kv_tier.is_enabled() {
            anyhow::ensure!(
                !shape.mtp,
                "Qwen4 MoE KV_TIER={} does not support native MTP (--native-mtp-layers > 0; MTP drafter KV arena & lagging frontier are not yet vaulted; set SPECULATOR=dflash2 or off; #1521)",
                opts.kv_tier.label()
            );
            anyhow::ensure!(
                shape.mark_ring_bytes == 0,
                "Qwen4 MoE KV_TIER={} does not support warm DFlash2 prefix rings (PREFIX_DRAFT=on; use PREFIX_DRAFT=off/auto or KV_TIER=off; #1521)",
                opts.kv_tier.label()
            );
            anyhow::ensure!(
                entries > 0,
                "Qwen4 MoE KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
                opts.kv_tier.label()
            );
            anyhow::ensure!(
                host_active,
                "Qwen4 MoE KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled; #1521)",
                opts.kv_tier.label()
            );
        }
        let host_stages_marks = host_active && !opts.kv_tier.is_enabled();
        let marks = opts.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(
            opts.resolved_concurrency(cfg.family_id()), entries, mark, opts.mimo_prefix_mark_bytes, host_stages_marks));
        if opts.kv_tier.is_enabled() {
            anyhow::ensure!(
                marks > 0,
                "Qwen4 MoE KV_TIER={} requires at least 1 device mark slot (got 0; check --prefix-entries / --prefix-slots; #1521)",
                opts.kv_tier.label()
            );
        }
        shape.retained_marks = u32::try_from(marks)?;
        if entries == 0 { shape.host_cache_bytes = Some(0); }
        let kv_tier_host_presolve = if opts.kv_tier.is_enabled() {
            let raw_quota = if entries == 0 || shape.host_cache_bytes == Some(0) {
                0
            } else {
                crate::placement::families::qwen4::host::prefix_quota(
                    host_geom,
                    shape.host_cache_bytes,
                    context_for_refusal,
                    shape.sequences.into(),
                    total,
                )?
                .0
            };
            let spark_caps: Vec<u64> = (0..ranks).map(|r| opts.spark_capacity(r)).collect();
            Some(cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                opts.kv_tier,
                raw_quota,
                opts.host_cache_bytes.is_some(),
                &spark_caps,
                opts.target_pool_tokens,
                host_geom,
                entries,
                opts.prefix_min_tokens,
            )?)
        } else {
            None
        };
        let table = model.mapped_placement();
        if let Ok(avail) = budgets[0].available() {
            let mem = crate::placement::families::qwen4::host::HostMemory { total, available: avail };
            host_for_refusal = crate::placement::families::qwen4::moe_plan::host_owners(
                cfg, &shape, &table, model.embedding_bytes(shape.embedding_home)?, mem, context_for_refusal, ranks > 0,
            ).ok().map(|mut h| {
                h.kv_tier_host = kv_tier_host_presolve;
                h
            });
        }
        // Split views (compact, fp8-compact): the core's scratch, stage planes and head beside the
        // step workspaces; every rank also loads the view's projection programs (the daemon's
        // pending code adds the same names under the same family).
        let draft_rows = drafter_config.as_ref().map(|config|
            crate::placement::families::qwen4::moe_plan::draft_head_rows(config.config().block, shape.sequences))
            .transpose()?;
        let compact = CompactCore::read(&model, &kit.manifest()?, opts.fitq_prefill.core_prefill(), rank_sms.clone(), draft_rows, shape.mtp)?;
        let code = arches.iter().enumerate().map(|(rank, arch)| {
            let selected = rank_programs(&model, &shape, &expert, &core, rank, drafter_config.as_ref(),
                compact.as_ref())?;
            Ok(cuteafd_loader_placement::placement::inventory::loaded_code_allowance("qwen4moe", "fp8", gpus == 2, rank as u8, arch,
                Some(&selected)).bytes)
        }).collect::<anyhow::Result<Vec<_>>>()?;
        Ok((drafter_config, draft_rows, code, host_geom, entries, kv_tier_host_presolve))
    })();
    let (drafter_config, draft_rows, code, host_geom, kv_tier_entries, mut kv_tier_host) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            if let Some(host) = &host_for_refusal {
                qwen_layout::refused_host(report, opts, host, &encoders, context_for_refusal);
            }
            qwen_layout::refused_encoder(report, &encoders);
            return refused(report, format!("Qwen4 MoE placement refused: {error:#}"),
                "Supported shapes are 1-2 RTX with 0-8 Sparks.");
        }
    };
    let solve_recipe = |spark_engram: bool, kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>| -> anyhow::Result<_> {
        use crate::placement::families::qwen4::moe_plan::MoeDrafter;
        let compact = CompactCore::read(&model, &kit.manifest()?, opts.fitq_prefill.core_prefill(), rank_sms.clone(), draft_rows, shape.mtp)?;
        let blas_head = if model.split_core().is_some() {
            cuteafd_loader_placement::placement::planner::serving::BlasHead::Native
        } else {
            opts.bf16_target_head
        };
        let recipe = QwenMoe::new(&model, &shape, budgets.clone(), &expert, &core, code.clone(), blas_head)?
            .with_encoders(encoders.clone())
            .with_spark_engram(spark_engram)
            .with_dmabuf_kv(opts.kv_tier.uses_spark())
            .with_kv_tier_host(kv_tier_host);
        // MC quants: the routed experts are the shared EXL3 executor's owners from the
        // exl3-qwen4moe package installed beside the selected PROGRAMS.json (#610).
        let recipe = match model.publication() {
            Publication::Fp8 if ranks > 0 => recipe.with_fp8_spark_rings(cuteafd_loader_plan::plan::layout::configured_spark_rings()?),
            Publication::Fp8 => recipe,
            Publication::Exl3 => {
                let catalog = input.expert_catalog()?;
                let experts = Exl3Experts::read(
                    catalog,
                    opts.workspace_manifest.as_deref(),
                    cfg.layers,
                    gpus,
                    shape.prefill_rows.max(shape.decode_rows),
                    opts.fitq_prefill,
                )?
                .with_mtp(catalog, opts.workspace_manifest.as_deref(), shape.mtp)?
                .with_sparks(
                    catalog,
                    opts.workspace_manifest.as_deref(),
                    shape.sparks,
                    shape.prefill_rows,
                    shape.prefill_waves,
                    shape.decode_rows,
                    shape.mount_mode,
                    opts.fitq_prefill,
                )?;
                recipe.with_exl3_experts(experts)?
            }
            Publication::Fitq2 => {
                anyhow::bail!(
                    "Qwen4 MoE native FITQ 2.0 checkpoints use Qwen4Fitq2Catalog and Qwen4Fitq2MemoryTable \
                     (no MC EXL3 fallback); wire #1061 top-level admission to launch"
                );
            }
        };
        let recipe = match compact {
            Some(compact) => recipe.with_compact_core(compact)?,
            None => recipe,
        };
        let recipe = match &drafter_config {
            Some(config) => {
                let sequences = usize::try_from(shape.sequences)?;
                let sms = opts.physical_sms.unwrap_or(arches[0].sms);
                recipe.with_drafter(MoeDrafter::new(cfg, config, sequences, sequences, u64::from(sms),
                    opts.draft_kv_cache)?)?
            }
            None => recipe,
        };
        let known = recipe.forecast()?;
        let exec = recipe.execution(&known)?;
        Ok((known, exec))
    };
    let (mut known, mut exec) = match solve_recipe(false, kv_tier_host) {
        Ok(solved) => solved,
        Err(error) => {
            if let Some(host) = &host_for_refusal {
                qwen_layout::refused_host(report, opts, host, &encoders, context_for_refusal);
            }
            qwen_layout::refused_encoder(report, &encoders);
            return refused(report, format!("Qwen4 MoE placement refused: {error:#}"),
                "Supported shapes are 1-2 RTX with 0-8 Sparks.");
        }
    };
    let build_devices = |known: &cuteafd_loader_placement::placement::planner::ResolvedPlan|
        -> Result<Vec<DeviceLayout>, String>
    {
        let mut devices = Vec::new();
        for (kind, count, location) in [(DeviceKind::Rtx, gpus, Location::coordinator as fn(u8) -> Location),
            (DeviceKind::Spark, ranks, |rank| spark(rank as usize))] {
            for index in 0..count {
                let items = known.items(location(index as u8)).map_err(|error| error.to_string())?;
                let capacity = if kind == DeviceKind::Rtx { opts.rtx_bytes[index] } else { opts.spark_capacity(index) };
                devices.push(DeviceLayout { kind, index: index as u32, capacity_bytes: capacity,
                    worker_budget_bytes: if kind == DeviceKind::Spark { capacity } else { 0 }, items,
                    kv_tokens: if kind == DeviceKind::Rtx { known.pool_tokens } else { 0 } });
            }
        }
        Ok(devices)
    };
    let mut devices = match build_devices(&known) {
        Ok(devices) => devices,
        Err(error) => return refused(report, format!("Qwen4 MoE ledger refused: {error}"),
            "Supply complete Qwen4 MoE owner facts."),
    };
    // KV-first Spark admission (`SPARK_ADMISSION_ORDER`): finalize `#1519` Spark KV-tier vaults
    // AND coordinator host vault admission before evaluating Spark Remote Engram so both never
    // double-allocate Spark or host RAM.
    let mut spark_kv_plan = None;
    if opts.kv_tier.uses_spark() {
        let mut converged = None;
        for pass in 0..=3 {
            let components = match crate::placement::families::qwen4::qwen4_spark_kv_components(
                cfg,
                &exec.owners,
                shape.attention == AttentionPlacement::Heads,
                opts.qwen_kv,
            ) {
                Ok(components) => components,
                Err(error) => {
                    return refused(
                        report,
                        format!("Qwen4 MoE Spark KV-tier component layout refused: {error:#}"),
                        "Use a supported Qwen4 MoE KV format/layout or set KV_TIER=off.",
                    );
                }
            };
            let kv_plan = match cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                &known,
                ranks,
                crate::serving_capacity::QWEN_UNIT_ROWS as u16,
                &components,
                opts.target_pool_tokens,
            ) {
                Ok(plan) => plan,
                Err(error) => {
                    return refused(
                        report,
                        format!("Qwen4 MoE KV_TIER={} Spark vault admission refused: {error:#}", opts.kv_tier.label()),
                        "Add Spark memory headroom or use KV_TIER=host-ddr5 or KV_TIER=off.",
                    );
                }
            };
            let spark_units = match kv_plan.runtime_capacity_units() {
                Ok(units) => units,
                Err(error) => {
                    return refused(
                        report,
                        format!("Qwen4 MoE KV_TIER={} Spark capacity units refused: {error}", opts.kv_tier.label()),
                        "Add Spark memory headroom or use KV_TIER=off.",
                    );
                }
            };
            let exact_kv_tier_host = match cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                opts.kv_tier,
                exec.host.prefix_quota,
                opts.host_cache_bytes.is_some(),
                spark_units,
                host_geom,
                kv_tier_entries,
                opts.prefix_min_tokens,
            ) {
                Ok(plan) => Some(plan),
                Err(error) => {
                    return refused(
                        report,
                        format!("Qwen4 MoE KV_TIER={} exact host vault sizing refused: {error:#}", opts.kv_tier.label()),
                        "Raise HOST_CACHE_BYTES or use KV_TIER=off.",
                    );
                }
            };
            if exact_kv_tier_host == kv_tier_host {
                converged = Some(kv_plan);
                break;
            }
            if pass == 3 {
                break;
            }
            kv_tier_host = exact_kv_tier_host;
            match solve_recipe(false, kv_tier_host) {
                Ok((known2, exec2)) => {
                    match build_devices(&known2) {
                        Ok(devices2) => {
                            known = known2;
                            exec = exec2;
                            devices = devices2;
                        }
                        Err(error) => return refused(report, format!("Qwen4 MoE ledger refused: {error}"),
                            "Supply complete Qwen4 MoE owner facts."),
                    }
                }
                Err(error) => return refused(report, format!("Qwen4 MoE placement refused: {error:#}"),
                    "Supported shapes are 1-2 RTX with 0-8 Sparks."),
            }
        }
        spark_kv_plan = match converged {
            Some(plan) => Some(plan),
            None => {
                return refused(
                    report,
                    format!("Qwen4 MoE KV_TIER={} host vault admission failed to converge within 3 refinement passes", opts.kv_tier.label()),
                    "Add Spark/host headroom or use KV_TIER=off.",
                );
            }
        };
    }
    let engram_ranks = if ranks > 0 { ranks } else { available_spark_ranks };
    let expert_ranks_active = ranks > 0 && exec.onboard_layers.len() < cfg.layers;
    let mut spark_leftovers = crate::plan::layout::engram::qwen_spark_leftover_bytes(opts, &devices, engram_ranks);
    if let Some(kv_plan) = &spark_kv_plan {
        let kv_deduct = kv_plan
            .per_rank_arena_bytes
            .saturating_add(kv_plan.per_rank_registration_bytes)
            .saturating_add(cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
        for (rank, leftover) in spark_leftovers.iter_mut().enumerate() {
            let solved_remaining = kv_plan
                .spark_plan
                .per_rank_remaining_bytes
                .get(rank)
                .copied()
                .unwrap_or(0);
            *leftover = leftover.saturating_sub(kv_deduct).min(solved_remaining);
        }
    }
    let mut engram_plan = match crate::plan::layout::engram::evaluate_qwen_engram_plan(
        "qwen4_moe",
        input.checkpoint(),
        cfg,
        opts,
        gpus,
        engram_ranks,
        expert_ranks_active,
        spark_leftovers,
    ) {
        Ok(plan) => plan,
        Err(error) => {
            return refused(
                report,
                format!("{error:#}"),
                "Use ENGRAM_PLACEMENT=auto or local, or provide Sparks with sufficient memory headroom.",
            );
        }
    };
    if engram_plan.is_spark() {
        match solve_recipe(true, kv_tier_host) {
            Ok((mut known2, mut exec2)) => {
                let mut post_engram_kv_plan = spark_kv_plan.clone();
                let mut post_engram_host = kv_tier_host;
                if opts.kv_tier.uses_spark() {
                    let mut converged = false;
                    for pass in 0..=3 {
                        let components = match crate::placement::families::qwen4::qwen4_spark_kv_components(
                            cfg,
                            &exec2.owners,
                            shape.attention == AttentionPlacement::Heads,
                            opts.qwen_kv,
                        ) {
                            Ok(components) => components,
                            Err(error) => {
                                return refused(
                                    report,
                                    format!("Qwen4 MoE Spark KV-tier component layout refused: {error:#}"),
                                    "Use a supported Qwen4 MoE KV format/layout or set KV_TIER=off.",
                                );
                            }
                        };
                        let next_kv = match cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                            &known2,
                            ranks,
                            crate::serving_capacity::QWEN_UNIT_ROWS as u16,
                            &components,
                            opts.target_pool_tokens,
                        ) {
                            Ok(plan) => plan,
                            Err(error) => {
                                return refused(
                                    report,
                                    format!("Qwen4 MoE KV_TIER={} Spark vault admission refused: {error:#}", opts.kv_tier.label()),
                                    "Add Spark memory headroom or use KV_TIER=host-ddr5 or KV_TIER=off.",
                                );
                            }
                        };
                        let refined_host = if exec2.host.prefix_quota > 0 {
                            let units = match next_kv.runtime_capacity_units() {
                                Ok(units) => units,
                                Err(error) => {
                                    return refused(
                                        report,
                                        format!("Qwen4 MoE KV_TIER Spark capacity units refused: {error:#}"),
                                        "Check Spark vault layout or set KV_TIER=off.",
                                    );
                                }
                            };
                            match cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                                opts.kv_tier,
                                exec2.host.prefix_quota,
                                opts.host_cache_bytes.is_some(),
                                units,
                                host_geom,
                                kv_tier_entries,
                                opts.prefix_min_tokens,
                            ) {
                                Ok(plan) => Some(plan),
                                Err(error) => {
                                    return refused(
                                        report,
                                        format!("Qwen4 MoE KV_TIER post-Engram host vault refinement refused: {error:#}"),
                                        "Raise HOST_CACHE_BYTES or set KV_TIER=off.",
                                    );
                                }
                            }
                        } else {
                            None
                        };
                        post_engram_kv_plan = Some(next_kv);
                        if refined_host == post_engram_host {
                            converged = true;
                            break;
                        }
                        if pass == 3 {
                            break;
                        }
                        post_engram_host = refined_host;
                        match solve_recipe(true, post_engram_host) {
                            Ok((k3, e3)) => {
                                known2 = k3;
                                exec2 = e3;
                            }
                            Err(error) => {
                                return refused(
                                    report,
                                    format!("Qwen4 MoE KV_TIER post-Engram refined host admission refused: {error:#}"),
                                    "Free coordinator host RAM or use ENGRAM_PLACEMENT=local.",
                                );
                            }
                        }
                    }
                    if !converged {
                        return refused(
                            report,
                            format!("Qwen4 MoE KV_TIER={} post-Engram host vault admission failed to converge within 3 passes", opts.kv_tier.label()),
                            "Raise HOST_CACHE_BYTES or set KV_TIER=off.",
                        );
                    }
                }
                match build_devices(&known2) {
                    Ok(mut devices2) => {
                        spark_kv_plan = post_engram_kv_plan;
                        crate::plan::layout::engram::attach_spark_engram_items(&mut devices2, opts, &engram_plan);
                        known = known2;
                        exec = exec2;
                        devices = devices2;
                    }
                    Err(error) => return refused(report, format!("Qwen4 MoE ledger refused: {error}"),
                        "Supply complete Qwen4 MoE owner facts."),
                }
            }
            Err(error) => {
                if opts.engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Auto {
                    engram_plan.demote_auto_to_local(format!(
                        "coordinator host RAM cannot fit Spark Remote Engram THP row cache and scratch ({error:#}); staying local"
                    ));
                } else {
                    return refused(
                        report,
                        format!("ENGRAM_PLACEMENT=spark coordinator host admission refused: {error:#}"),
                        "Free coordinator host RAM or use ENGRAM_PLACEMENT=local.",
                    );
                }
            }
        }
    }
    report.mapped_placement = exec.mapped_placement.clone();
    let onboarded = exec.onboard_layers.len();
    report.onboard_layers = Some(onboarded);
    let mut notes = vec![format!("Qwen4 MoE QwenMoe recipe over {}: pool {} tokens; {onboarded} of {} routed layers \
        on RTX; prefill {} x {} rows; kv {}", kit.root().display(), known.pool_tokens, cfg.layers, prefill.waves, prefill.unit_rows, opts.qwen_kv)];
    if let Some(kv_plan) = &spark_kv_plan {
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, kv_plan);
        let host_summary = exec.host.kv_tier_host.as_ref().map_or_else(
            || format!("HOST_CACHE_BYTES={:.2} GiB", exec.host.effective_prefix_bytes() as f64 / (1u64 << 30) as f64),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary,
        );
        notes.push(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, vaulted positional marks: {host_summary}, other_bytes=0)",
            opts.kv_tier.label(),
            kv_plan.per_rank_arena_bytes as f64 / (1u64 << 30) as f64,
            kv_plan.cluster_arena_bytes as f64 / (1u64 << 30) as f64,
            kv_plan.complete_vault_tokens,
            kv_plan.complete_native_units,
            kv_plan.per_rank_registration_bytes,
        ));
    } else if let Some(host_plan) = exec.host.kv_tier_host.as_ref() {
        notes.push(format!(
            "KV_TIER={}: {}, other_bytes=0",
            opts.kv_tier.label(),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
        ));
    }
    crate::plan::layout::engram::publish_qwen_engram_report(report, &mut notes, &engram_plan);
    if let Err(error) = qwen_layout::publish_host(report, opts, &exec.host, &known) {
        return refused(report, format!("Qwen4 MoE host ledger refused: {error:#}"),
            "Report the host owner geometry.");
    }
    // `devices` above already owns every rank's solved items (including any admitted Spark
    // tower/scratch/BLAS), so pass `&mut []` to avoid re-appending duplicate Spark items.
    if let Err(error) = qwen_layout::adopt_encoder(report, &encoders, &known, &mut [], &mut notes) {
        return refused(report, format!("Qwen4 MoE encoder ledger refused: {error:#}"),
            "Report the solved encoder owners.");
    }
    report.solver_placement = Some(exec.placement);
    if opts.inventory {
        report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&known));
    }
    if !opts.inventory {
        report.native_serving_admitted = true;
        let checkpoint = input.checkpoint();
        let cell = super::measured::ServingCell {
            config: &checkpoint.config,
            core: checkpoint.core_view(),
            rtx: gpus,
            sparks: ranks,
            speculator: if opts.qwen4_moe_drafter_snapshot.is_some() { "dflash2" }
                else if shape.mtp { "mtp" } else { "off" },
            kv: opts.qwen_kv,
            fitq_prefill: opts.fitq_prefill.fitq_core(),
            fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT,
            vision: report.encoder.as_ref().is_some_and(|encoder| encoder.vision_on()),
        };
        for warning in cell.unmeasured() {
            // The note reaches a plan's output; `plan` logs the warning only with RUST_LOG set.
            notes.push(warning.format());
            report.unqualified_work_warnings.push(warning);
        }
        for warning in &exec.graph_reserve_warnings {
            notes.push(warning.format());
            if !report.unqualified_work_warnings.contains(warning) {
                report.unqualified_work_warnings.push(warning.clone());
            }
        }
    }
    MemoryLayout { devices, pool_tokens: known.pool_tokens, waste: Vec::new(), notes }
}
