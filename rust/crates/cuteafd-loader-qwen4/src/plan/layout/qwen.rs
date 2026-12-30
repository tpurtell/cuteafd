//! Header-only inventory for the same pre-allocation Qwen dual request as runtime.
use cuteafd_loader_plan::plan::layout::*;
use cuteafd_loader_plan::plan::{Component, ExpertPlacement, Owner, PlanReport, Status};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout, Waste};
use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
use anyhow::{Context, Result};
use cuteafd_loader_placement::{placement::Baseline, placement::GpuBudget, placement::Onboard, placement::Placement};
use crate::{families::qwen4::head_split, placement::families::qwen4};
use cuteafd_loader_placement::placement::AttentionPlacement;
use crate::{families::qwen4::resident::checkpoint_resident_bytes, families::qwen4::Qwen4Config};
use crate::serving_capacity::qwen_graphs::QwenAdmissionInputs;

/// Spark ranks at 4096 capacity rows: the observed host footprint and the
/// non-I/O wave residual (P11 replaces both with the worker's measurement).

/// Qwen plan adapter: a dual 0-Spark layout runs whole-layer TP2 owners
/// (`dual_layout`); every other layout serves on rtx0 (`single_layout`).
pub fn layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions,
    requested: ExpertPlacement) -> MemoryLayout {
    let available_spark_ranks = requested.spark_ranks().max(report.spark_ranks);
    if let Err(error) = super::engram::validate_engram_request(options, available_spark_ranks) {
        let what = format!("{error:#}");
        report.refuse_placement(what.clone(), "Use ENGRAM_PLACEMENT=auto or local, disable ENGRAM_WARM, or supply Spark ranks.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    let stages = cuteafd_loader_plan::plan::qwen_mtp_layers(&input.checkpoint().config);
    if options.native_mtp_layers > 0 && stages > 1 {
        report.refuse_placement(format!("Qwen native MTP executor requires one checkpoint layer; config declares {stages}"),
            "Use SPECULATOR=off; executing multiple native MTP layers requires a new executor.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![] };
    }
    if !options.decode_graphs
        && options.decode_graph_buckets == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On {
        let what = "Qwen4 live decode requires DECODE_GRAPHS=on".to_string();
        report.refuse_placement(what.clone(), "Enable DECODE_GRAPHS or set DECODE_GRAPH_BUCKETS=auto or off.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    if options.qwen_kv.bms_layout().is_some()
        && options.decode_graph_buckets == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On {
        let what = "Qwen4 BMS live decode is unqualified".to_string();
        report.refuse_placement(what.clone(), "Set DECODE_GRAPH_BUCKETS=auto or off for BMS KV.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    if options.qwen_kv.bms_layout().is_some() && options.native_mtp_layers > 0 {
        let what = "Qwen4 BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off".to_string();
        report.refuse_placement(what.clone(), "Set SPECULATOR=off when using GQA_KV_CACHE=i4m or i8:i4m.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    if options.kv_tier.is_enabled() && options.native_mtp_layers > 0 {
        let what = format!(
            "Qwen4 KV_TIER={} does not support native MTP (--native-mtp-layers > 0; MTP drafter KV arena & lagging frontier are not yet vaulted; set SPECULATOR=off; #1521)",
            options.kv_tier.label()
        );
        report.refuse_placement(what.clone(), "Use SPECULATOR=off or set KV_TIER=off.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    let routed = model.spec().moe_layers();
    let onboard_setting = options.resolve_onboard(routed);
    let all_onboarded = routed > 0 && onboard_setting == Some(Onboard::Layers(routed));
    let auto_onboard = matches!(onboard_setting, None | Some(Onboard::Auto));
    let remote_world = if report.placement == ExpertPlacement::Local || all_onboarded { 0 } else { report.spark_ranks };
    if options.kv_tier.uses_spark() && remote_world == 0 {
        let what = format!(
            "Qwen4 KV_TIER={} requires at least one Spark rank (got 0{}; #1521)",
            options.kv_tier.label(),
            if all_onboarded { "; RTX_EXPERT_LAYERS=all disables Spark peers" } else { "" }
        );
        report.refuse_placement(what.clone(), "Supply Spark ranks (SPARK_COUNT > 0 with RTX_EXPERT_LAYERS=auto), or use KV_TIER=host-ddr5 or KV_TIER=off.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    let explicit_waves = requested_prefill_waves(options);

    if remote_world == 0 || !auto_onboard || explicit_waves.is_some_and(|w| w > 1) || options.kv_tier.uses_spark() {
        return layout_for_experts(report, model, input, options, remote_world, all_onboarded, routed, available_spark_ranks);
    }

    let original_report = report.clone();
    let original_options = options.clone();
    let remote_memory = layout_for_experts(report, model, input, options, remote_world, false, routed, available_spark_ranks);
    let remote_fits = layout_pass_fits(report, &remote_memory);
    if !remote_fits && (has_invalid_spark_policy(&original_options, remote_world) || configured_spark_rings().is_err()) {
        return remote_memory;
    }
    let mut local_report = original_report;
    let mut local_options = original_options;
    let local_memory = layout_for_experts(&mut local_report, model, input, &mut local_options, 0, false, routed, available_spark_ranks);
    let local_fits = layout_pass_fits(&local_report, &local_memory);
    if (!remote_fits && local_fits)
        || (remote_fits && local_fits && prefer_local_over_remote(&local_report, report, false))
    {
        *report = local_report;
        *options = local_options;
        return local_memory;
    }
    if !remote_fits && !local_fits {
        append_fallback_refusal_hints(report, &local_report);
    }
    remote_memory
}

#[allow(clippy::too_many_arguments)]
fn layout_for_experts(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions, expert_world: usize,
    all_onboarded: bool, routed: usize, available_spark_ranks: usize) -> MemoryLayout {
    let local = expert_world == 0;
    if expert_world > 0 {
        // EngineArgs::resolved_decode_rows_for binds the covering program,
        // while the public report retains the requested verify limit.
        options.decode_rows = crate::families::qwen4::decode_capacity(options.decode_rows as usize) as u32;
    }
    let prefill = match resolve_prefill(input, report, options, expert_world,
        crate::families::qwen4::prefill_limits(local)) {
        Ok(shape) => shape,
        Err(error) => return unsupported_prefill_for_onboard(report, error, all_onboarded, routed),
    };
    let shape = Shape::resolve(input, report, model, options, ShapePolicy::manifest_bounded());
    if let Err(error) = shape.validate_unique_program_names() {
        return unsupported_prefill(report, error);
    }
    if let Err(error) = crate::families::qwen4::validate_integer_target_records(
        shape.manifest.as_deref(), options.qwen_kv, shape.decode_rows) {
        report.refuse_placement(error.to_string(), "Install matching Qwen sparse integer KV exports.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![error.to_string()] };
    }
    report.prefill_span_rows = Some(prefill.span_rows);
    if options.rtx_bytes.len() == 2 && options.head_split {
        return dual_layout(report, model, input, options, shape.prefill_rows, shape.concurrency,
            shape.context_tokens, shape.native_layers > 0, shape.manifest.as_deref(), expert_world, available_spark_ranks);
    }
    single_layout(report, model, input, options, shape, expert_world, available_spark_ranks)
}

/// Exact resident weights on rtx0 (`checkpoint_resident_bytes`).
fn resident(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, mtp: bool,
    representation: crate::families::qwen4::resident::Qwen4Representation) -> Option<Vec<Vec<(String, String, u64)>>> {
    let cfg = Qwen4Config::from_hf(&checkpoint.config).ok()?;
    let mtp = mtp && cfg.mtp_layers > 0;
    let bytes = checkpoint_resident_bytes(checkpoint, &cfg, cfg.layers, mtp, representation).ok()?;
    // The loader allocates its arenas from these same headers; a checkpoint
    // missing any tensor they name cannot serve, so it does not describe the
    // resident layout (refused below, never charged as a partial payload).
    crate::families::qwen4::weight_layout::single_arena_bytes(checkpoint, &cfg, cfg.layers, mtp,
        representation, 0).ok()?;
    Some(vec![vec![
        ("target incl PLE projections".into(), if representation.fp8_projections { "fp8+bf16+f32" } else { "bf16+f32" }.into(), bytes.target_bytes),
        ("embedding".into(), "bf16".into(), bytes.embedding_bytes),
        ("lm_head".into(), if representation.fp8_head { "fp8-row128" } else { "bf16" }.into(), bytes.head_bytes),
        ("speculator".into(), if representation.fp8_projections { "fp8+bf16+f32" } else { "bf16+f32" }.into(), bytes.mtp_bytes),
    ]])
}

fn single_layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions, mut shape: Shape,
    expert_world: usize, available_spark_ranks: usize) -> MemoryLayout {
    let checkpoint = input.checkpoint();
    let gpus = options.rtx_bytes.len().clamp(1, 2);
    let mut devices: Vec<DeviceLayout> = options.rtx_bytes.iter().take(gpus).enumerate()
        .map(|(index, &bytes)| DeviceLayout { kind: DeviceKind::Rtx, index: index as u32,
            capacity_bytes: bytes.saturating_sub(cuteafd_loader_placement::placement::reserve::gpu("qwen4")), worker_budget_bytes: 0, items: Vec::new(), kv_tokens: 0 })
        .collect();
    let mut waste = Vec::new();
    let mut notes = vec![format!("resolved context {} tokens (checkpoint {})", shape.context_tokens, shape.checkpoint_context),
        format!("attention placement {}", report.attention_placement)];
    shape.select_card_plans(report, options, &mut notes);
    if let Some(manifest) = &mut shape.manifest {
        let decode = crate::families::qwen4::FlashDecodeShape {
            local_exl3: gpus == 1 && report.placement == ExpertPlacement::Local
                && report.experts.as_ref().is_some_and(|e| e.package == "qwen4:exl3-k45")
                && crate::families::qwen4::FlashDecodeShape::has_qualified_ple(checkpoint),
            kv: options.qwen_kv, decode_rows: u64::from(report.decode_rows), prefill_rows: shape.prefill_rows,
            prefill_waves: options.prefill_waves, slots: shape.concurrency, mtp_depth: options.native_mtp_layers,
            fp8_projections: options.qwen_representation.fp8_projections, fp8_head: options.qwen_representation.fp8_head,
        };
        let live = decode.live(options.decode_graph_buckets, options.decode_graphs, options.qwen_exact_packing,
            |name| manifest["programs"].as_array().is_some_and(|rows| rows.iter().any(|row| row["name"].as_str() == Some(name))));
        crate::families::qwen4::select_record_manifest(std::sync::Arc::make_mut(manifest), options.qwen_kv, live);
    }
    let mtp = shape.native_layers > 0;
    let local = expert_world == 0;
    let exl3 = report.experts.as_ref().is_some_and(|e| e.package.contains("exl3"));
    let package = report.experts.as_ref().map(|e| e.package.as_str());
    let reference = gpus == 1 && (94 * GIB..=96 * GIB).contains(&options.rtx_bytes[0])
        && mtp && options.onboard.is_none_or(|mode| mode == cuteafd_loader_placement::placement::OnboardSetting::Auto) && report.placement == ExpertPlacement::Local && package == Some("qwen4:exl3-k45")
        && model.spec().hidden == 2560 && model.spec().layers.len() == 48
        && shape.prefill_rows == 4096 && shape.concurrency == 8 && matches!(options.prefix_slots, None | Some(18))
        && matches!(shape.context_tokens, 0 | 32768);
    let basis = if reference { Basis::Calibrated } else { Basis::Estimated };
    if reference {
        notes.push("Runtime allowances calibrated at the natural-minimum reference layout after an 8K prefill and C4 decode; other layouts remain estimates".into());
    } else {
        // Retain estimated-allowance warnings pending census proof coverage: https://github.com/tpurtell/cuteafd/issues/388.
        notes.push("qwen4: workspace/runtime/Spark allowances are unqualified; validate against the allocation ledger before using this layout for admission".into());
    }
    if gpus == 2 {
        notes.push("Qwen serves on rtx0; rtx1 is idle and contributes no KV capacity".into());
    }
    mapped_table_note(report, &mut notes);
    match resident(checkpoint, mtp, options.qwen_representation) {
        Some(ranks) => {
            push_resident(&mut devices, &ranks, |group| match group {
                "embedding" => Category::Embedding,
                // The native MTP layer loads with the target (ledger scope `weights`).
                _ => Category::Weights,
            });
        }
        None => {
            let what = "Qwen resident weights: checkpoint headers do not describe the serve-qwen4 resident layout".to_string();
            report.refuse_placement(what.clone(), "Supply the checkpoint's complete coordinator tensor headers.");
            notes.push(what);
        }
    }
    if options.host_embedding {
        place_host_embedding(report, checkpoint, &mut devices, &mut waste, &mut notes);
    }
    let pkg = if exl3 { "exl3" } else { "fp8" };
    devices[0].items.push(runtime_item(shape.manifest.as_deref(), &program_families("qwen4", false),
        pkg, false, 0, options.rtx_bytes[0]));
    let spark_ranks = expert_world;
    let mut working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers: Vec::new(),
        spark_layers: if spark_ranks > 0 { (0..model.spec().layers.len()).collect() } else { Vec::new() },
        spark_ranks, prefill_lanes: 1 };
    let charges = SparkCharges { wave_bytes: crate::placement::families::qwen4::SPARK_WORKSPACE_BYTES, basis };
    let endpoints = spark_endpoints("qwen4", 1);
    let mut sparks = if local {
        let mut devices = Vec::new();
        for rank in 0..report.placement.spark_ranks() {
            ensure_tower_spark(&mut devices, rank, options);
        }
        devices
    } else {
        spark_devices(report, model, input, options, charges, &working, endpoints, &mut waste, &mut notes)
    };
    // The vision tower is one choice of the shared solve (no pre-solve pass).
    let encoders = match qwen_encoders(report, options, &sparks, 1) {
        Ok(encoders) => encoders,
        Err(error) => {
            report.refuse_placement(format!("Qwen vision: {error:#}"), "Use the bundled tower or --vision=off.");
            qwen4::QwenEncoders::default()
        }
    };
    // Host owners are stated before the device solve, so a refusal still
    // reports its host demand, as the shared host pass did.
    let cfg = Qwen4Config::from_hf(&checkpoint.config).map_err(anyhow::Error::from);
    let span = cfg.as_ref().map_err(|e| anyhow::anyhow!("{e:#}")).and_then(|_| {
        if options.prefill_waves > 1 {
            Ok(cuteafd_loader_placement::serving_capacity::PrefillShape {
                unit_rows: if options.prefill_rows > 0 { options.prefill_rows } else { 4096 },
                waves: options.prefill_waves,
            }.validate()?.slot_rows())
        } else {
            Ok(shape.prefill_rows)
        }
    });
    let host = cfg.as_ref().map_err(|e| anyhow::anyhow!("{e:#}")).and_then(|cfg| {
        let span = span.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))?;
        host_owners(report, options, input, cfg, 1, *span, mtp, expert_world, false, None)
    });
    let base_report_before_solve = report.clone();
    let base_dev0_before_solve = devices[0].clone();
    let base_sparks_before_solve = sparks.clone();
    let mut pool_tokens = 0;
    match host.as_ref().map_err(|error| anyhow::anyhow!("Qwen host owners: {error:#}")).and_then(|host|
        placement(input, report, options, &mut devices[0], shape.manifest.as_deref(),
            PlanShape { prefill_rows: shape.prefill_rows, concurrency: shape.concurrency, context_tokens: shape.context_tokens, mtp },
            host.clone(), encoders.clone(), &mut sparks, &mut notes, expert_world)) {
        Ok(tokens) => pool_tokens = tokens,
        Err(error) => {
            let reason = format!("Qwen admission: {error:#}");
            report.refuse_placement(reason.clone(),
                "Supply complete native checkpoint owners within the device and resident-weight budgets.");
            notes.push(reason);
            if let Ok(host) = &host {
                refused_host(report, options, host, &encoders, shape.context_tokens);
            }
        }
    }
    refused_encoder(report, &encoders);
    if pool_tokens < shape.context_tokens {
        notes.push(format!("full-context admission shortfall: context {} tokens, pool {pool_tokens} tokens, shortfall {} tokens",
            shape.context_tokens, shape.context_tokens - pool_tokens));
    }
    if let Some(placement) = &report.solver_placement {
        working.rtx_layers = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect();
        working.spark_layers = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect();
        report.onboard_layers = Some(placement.onboard_layers);
    }
    charge_spark_devices(report, model, input, options, charges, &working, endpoints, &mut sparks,
        &mut notes, |device| format!("{} I/O admission", device.name()));
    if local {
        let media_ranks: std::collections::BTreeSet<usize> = report.encoder.as_ref()
            .map_or_else(Vec::new, cuteafd_loader_plan::plan::encoder::EncoderPlacement::spark_ranks).into_iter().collect();
        sparks.retain(|device| media_ranks.contains(&(device.index as usize)));
    }
    if report.fits && report.placement_supported && report.solver_placement.is_some() {
        if let (Ok(cfg), Ok(span)) = (&cfg, &span) {
            let engram_ranks = if expert_world > 0 { expert_world } else { available_spark_ranks };
            let expert_ranks_active = expert_world > 0 && !working.spark_layers.is_empty();
            let mut spark_leftovers = super::engram::qwen_spark_leftover_bytes(options, &sparks, engram_ranks);
            // KV-first Spark admission (`SPARK_ADMISSION_ORDER`): reserve `#1519` Spark KV vaults
            // before evaluating Spark Remote Engram.
            let spark_kv_plan = if options.kv_tier.uses_spark() {
                let owners = vec![0usize; cfg.layers];
                let kv_leftovers: Vec<u64> = spark_leftovers
                    .iter()
                    .take(expert_world)
                    .map(|l| l.saturating_sub(SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES))
                    .collect();
                let effective_target_tokens = options
                    .target_pool_tokens
                    .filter(|&t| t > 0)
                    .or_else(|| cuteafd_core::memory_policy::MemoryPolicy::current().kv_target.filter(|&t| t > 0));
                let target_units = effective_target_tokens
                    .map(|t| t.div_ceil(crate::serving_capacity::QWEN_UNIT_ROWS as u64));
                match qwen4::qwen4_spark_kv_components(cfg, &owners, false, options.qwen_kv).and_then(|comps| {
                    cuteafd_core::remote_arena::plan_spark_kv_tier_vaults(
                        &kv_leftovers,
                        target_units,
                        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
                        crate::serving_capacity::QWEN_UNIT_ROWS as u16,
                        &comps,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))
                }) {
                    Ok(kv_plan) => {
                        let kv_deduct = kv_plan
                            .per_rank_arena_bytes
                            .saturating_add(kv_plan.per_rank_registration_bytes)
                            .saturating_add(SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
                        for leftover in &mut spark_leftovers {
                            *leftover = leftover.saturating_sub(kv_deduct);
                        }
                        Some(kv_plan)
                    }
                    Err(error) => {
                        let what = format!("Qwen4 KV_TIER={} Spark vault admission refused: {error:#}", options.kv_tier.label());
                        report.refuse_placement(what.clone(), "Add Spark memory headroom or use KV_TIER=host-ddr5 or KV_TIER=off.");
                        notes.push(what);
                        None
                    }
                }
            } else {
                None
            };
            match super::engram::evaluate_qwen_engram_plan(
                "qwen4", checkpoint, cfg, options, gpus, engram_ranks, expert_ranks_active, spark_leftovers,
            ) {
                Ok(mut plan) => {
                    let exact_spark_units = spark_kv_plan
                        .as_ref()
                        .and_then(|kv| kv.runtime_capacity_units().ok());
                    let initial_kv_tier_host = host.as_ref().ok().and_then(|h| h.kv_tier_host);
                    let refined_host_needed = if let Some(units) = exact_spark_units {
                        let mut probe_report = base_report_before_solve.clone();
                        host_owners(
                            &mut probe_report, options, input, cfg, 1, *span, mtp, expert_world, false, Some(units),
                        )
                        .ok()
                        .is_some_and(|h| h.kv_tier_host != initial_kv_tier_host)
                    } else {
                        false
                    };
                    if plan.is_spark() || refined_host_needed {
                        let mut retry_report = base_report_before_solve;
                        let mut retry_dev0 = base_dev0_before_solve;
                        let mut retry_sparks = base_sparks_before_solve;
                        let mut retry_notes = Vec::new();
                        let retry_result = host_owners(
                            &mut retry_report, options, input, cfg, 1, *span, mtp, expert_world, plan.is_spark(), exact_spark_units,
                        )
                            .and_then(|host_spark| placement(
                                input, &mut retry_report, options, &mut retry_dev0, shape.manifest.as_deref(),
                                PlanShape { prefill_rows: shape.prefill_rows, concurrency: shape.concurrency, context_tokens: shape.context_tokens, mtp },
                                host_spark, encoders.clone(), &mut retry_sparks, &mut retry_notes, expert_world,
                            ));
                        match retry_result {
                            Ok(tokens2) => {
                                *report = retry_report;
                                devices[0] = retry_dev0;
                                sparks = retry_sparks;
                                pool_tokens = tokens2;
                                notes.extend(retry_notes);
                                if let Some(placement) = &report.solver_placement {
                                    working.rtx_layers = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
                                        (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect();
                                    working.spark_layers = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
                                        (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect();
                                    report.onboard_layers = Some(placement.onboard_layers);
                                }
                                charge_spark_devices(report, model, input, options, charges, &working, endpoints, &mut sparks,
                                    &mut notes, |device| format!("{} I/O admission", device.name()));
                                if local {
                                    let media_ranks: std::collections::BTreeSet<usize> = report.encoder.as_ref()
                                        .map_or_else(Vec::new, cuteafd_loader_plan::plan::encoder::EncoderPlacement::spark_ranks).into_iter().collect();
                                    sparks.retain(|device| media_ranks.contains(&(device.index as usize)));
                                }
                                if plan.is_spark() {
                                    super::engram::attach_spark_engram_items(&mut sparks, options, &plan);
                                }
                            }
                            Err(error) => {
                                if plan.is_spark() && options.engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Auto {
                                    plan.demote_auto_to_local(format!(
                                        "coordinator host RAM cannot fit Spark Remote Engram THP row cache and scratch ({error:#}); staying local"
                                    ));
                                } else {
                                    let what = format!("Qwen4 refined host admission refused: {error:#}");
                                    report.refuse_placement(what.clone(), "Free coordinator host RAM or use ENGRAM_PLACEMENT=local.");
                                    notes.push(what);
                                }
                            }
                        }
                    }
                    if let Some(kv_plan) = &spark_kv_plan {
                        attach_spark_kv_tier_items(&mut sparks, kv_plan);
                        let host_summary = exact_spark_units
                            .and_then(|units| {
                                let mut probe = report.clone();
                                host_owners(&mut probe, options, input, cfg, 1, *span, mtp, expert_world, plan.is_spark(), Some(units))
                                    .ok()
                                    .and_then(|h| h.kv_tier_host)
                            })
                            .or(initial_kv_tier_host)
                            .as_ref()
                            .map_or_else(
                                || format!("HOST_CACHE_BYTES={:.2} GiB", report.host_budget_bytes as f64 / GIB as f64),
                                cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary,
                            );
                        notes.push(format!(
                            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, vaulted positional marks: {host_summary}, other_bytes=0)",
                            options.kv_tier.label(),
                            kv_plan.per_rank_arena_bytes as f64 / GIB as f64,
                            kv_plan.cluster_arena_bytes as f64 / GIB as f64,
                            kv_plan.complete_vault_tokens,
                            kv_plan.complete_native_units,
                            kv_plan.per_rank_registration_bytes,
                        ));
                    } else if let Some(host_plan) = initial_kv_tier_host.as_ref() {
                        notes.push(format!(
                            "KV_TIER={}: {}, other_bytes=0",
                            options.kv_tier.label(),
                            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
                        ));
                    }
                    super::engram::publish_qwen_engram_report(report, &mut notes, &plan);
                }
                Err(error) => {
                    let what = format!("{error:#}");
                    report.refuse_placement(what.clone(), "Use ENGRAM_PLACEMENT=auto or local, or provide Sparks with sufficient memory headroom.");
                    notes.push(what);
                }
            }
        }
    }
    devices.extend(sparks);
    MemoryLayout { devices, pool_tokens, waste, notes }
}

/// The planner's Qwen shape inputs, beside `LayoutOptions`.
struct PlanShape {
    prefill_rows: u64,
    concurrency: u64,
    context_tokens: u64,
    mtp: bool,
}

/// serve-qwen4's admission on the planned GPU: the shared fixed items
/// (`qwen_admission`), its startup graph set and the largest pool both fit
/// beside, over what the planner already laid out (context, weights, embedding,
/// head, drafter, resident experts and their package scratch, encoder).
#[allow(clippy::too_many_arguments)]
fn placement(input: &cuteafd_loader_plan::plan::PlanInput, report: &mut PlanReport, options: &LayoutOptions,
    device: &mut DeviceLayout, manifest: Option<&serde_json::Value>, shape: PlanShape,
    host: qwen4::QwenHost, encoders: qwen4::QwenEncoders, sparks: &mut [DeviceLayout], notes: &mut Vec<String>,
    expert_world: usize) -> anyhow::Result<u64> {
    use crate::serving_capacity::qwen_graphs::*;
    let checkpoint = input.checkpoint();
    let cfg = crate::families::qwen4::Qwen4Config::from_hf(&checkpoint.config)?;
    let mtp = shape.mtp && cfg.mtp_layers > 0;
    let decode_rows = options.decode_rows as usize;
    let geometry = crate::serving_capacity::qwen_cache_geometry_rows(&cfg, cfg.layers, mtp, options.qwen_kv, decode_rows)?;
    let mark = geometry.ranks[0].retained_mark_bytes;
    let entries = options.prefix_entries("qwen4");
    if options.kv_tier.is_enabled() {
        anyhow::ensure!(
            !mtp,
            "Qwen4 KV_TIER={} does not support native MTP (set SPECULATOR=off; #1521)",
            options.kv_tier.label()
        );
        anyhow::ensure!(
            entries > 0,
            "Qwen4 KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
            options.kv_tier.label()
        );
        anyhow::ensure!(
            host.prefix_quota > 0,
            "Qwen4 KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled; #1521)",
            options.kv_tier.label()
        );
    }
    let host_stages_marks = host.prefix_quota > 0 && !options.kv_tier.is_enabled();
    let mark_slots = options.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(shape.concurrency,
        entries, mark, options.mimo_prefix_mark_bytes, host_stages_marks));
    if options.kv_tier.is_enabled() {
        anyhow::ensure!(
            mark_slots > 0,
            "Qwen4 KV_TIER={} requires at least 1 device mark slot (got 0; #1521)",
            options.kv_tier.label()
        );
    }
    let marks = mark_slots * mark;
    let prefill_shape = if options.prefill_waves > 1 {
        anyhow::ensure!(expert_world > 0,
            "Qwen prefill waves require single-owner Spark experts");
        let unit = if options.prefill_rows > 0 { options.prefill_rows } else { 4096 };
        let units = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: unit, waves: options.prefill_waves }.validate()?;
        Some(units)
    } else { None };
    let span = prefill_shape.map_or(shape.prefill_rows, |s| s.slot_rows());
    // The PLE n-gram table is mapped (each step's rows uploaded): row width ple_dim / ple_rows, one byte
    // per value in E4M3, two in BF16 (`ple::PleTable::load`).
    let ple = checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
        .map(|t| ((cfg.ple_dim / cfg.ple_rows().max(1)) as u64
            * if t.meta.dtype == cuteafd_core::DType::F8E4M3 { 1 } else { 2 }, t.meta.dtype == cuteafd_core::DType::F8E4M3));
    let host_embedding = options.host_embedding && checkpoint.tensors.iter()
        .filter(|tensor| tensor.meta.name.ends_with("embed_tokens.weight")).count() == 1
        && checkpoint.require_untied_embedding("model.language_model.embed_tokens.weight").is_ok();
    let spark_ranks = expert_world;
    let catalog = input.expert_catalog()?;
    let lib = qwen4::metadata_library(catalog, options.workspace_manifest.as_deref());
    let mut experts = if manifest.is_some() {
        qwen4::QwenExperts::read(catalog, &lib, cfg.layers, 1, AttentionPlacement::Layers, shape.prefill_rows.max(64))?
    } else { qwen4::QwenExperts::headers(catalog, cfg.layers, 1, AttentionPlacement::Layers, shape.prefill_rows.max(64))? };
    let embedding = if host_embedding { 0 } else { crate::families::qwen4::weight_layout::embedding_table_bytes(checkpoint)? };
    let arenas = crate::families::qwen4::weight_layout::coordinator_arenas(checkpoint, &cfg,
        &vec![0; cfg.layers], 1, mtp, options.qwen_representation, embedding)?
        .into_iter().map(|(_, arena)| arena).collect();
    let mut future = qwen4::dual_projection_load_staging(options.qwen_representation);
    future.retain(|demand| demand.gpu == 0);
    let mut expert_arenas = Vec::new();
    if mtp && catalog.exl3().is_some() {
        let (arena, shared) = experts.serial_draft(catalog, 0)?;
        expert_arenas.push(arena);
        future.extend(shared);
    } else if mtp && manifest.is_some() {
        future.extend(qwen4::dual_draft_demands(catalog, &lib, shape.prefill_rows.max(64))?);
    }
    let loaded_bytes = device.items.iter().filter(|item| item.category == Category::Runtime)
        .map(|item| item.bytes).sum::<u64>();
    let inputs = qwen4::QwenInputs { decode_graphs: options.decode_graphs, target_pool: options.target_pool_tokens,
        experts: Some(experts), onboard: options.resolve_onboard(cfg.layers).unwrap_or_default(),
        arenas, expert_arenas, preallocation: true, future,
        blas_head: if options.qwen_representation.fp8_head { cuteafd_loader_placement::placement::planner::serving::BlasHead::Native } else { options.bf16_target_head },
        loaded_weights: cuteafd_loader_placement::placement::ResidentWeights(options.drafter_bytes),
        resident_weight_limit: Some(cuteafd_loader_placement::placement::ResidentWeights(options.weight_budget_bytes)),
        spark_reply_format: options.resolved_spark_reply_format(false),
        context: cuteafd_loader_placement::placement::planner::Context::resolve(shape.context_tokens, (options.context_tokens > 0).then_some(options.context_tokens)),
        admission: QwenAdmissionInputs { prefill_shape, cfg: &cfg, layers: cfg.layers, mtp, kv_format: options.qwen_kv, manifest,
            prefill_rows: span, slots: options.resolved_state_slots("qwen4"), mark_bytes: marks,
            ple, future_expert_bytes: 0, headroom: cuteafd_loader_placement::placement::reserve::gpu("qwen4"), decode_rows },
        capacity_bytes: options.rtx_bytes[0], baseline: Baseline::Planned { context_bytes: 0, loaded_bytes },
        pending_code_bytes: 0, max_context: shape.context_tokens,
        requested_pool: options.pool_tokens.filter(|&n| n > 0), spark_ranks, host, encoders,
    };
    let (placement, solved) = qwen4::admitted_with_dmabuf(&inputs, options.kv_tier.uses_spark())?;
    device.items.retain(|item| item.category == Category::Runtime);
    publish_host(report, options, &inputs.host, &solved)?;
    adopt_encoder(report, &inputs.encoders, &solved, sparks, notes)?;
    report.prefill_span_rows = Some(span);
    device.items.extend(placement.items[0].iter().cloned());
    device.kv_tokens = placement.pool_tokens;
    let pool_tokens = placement.pool_tokens;
    report.solver_placement = Some(placement);
    Ok(pool_tokens)
}

/// The coordinator host sample before this process allocates (the shared
/// recipe convention); an inventory admits no host owners, so it solves
/// device placement against an unconstrained host.
fn host_sample(options: &LayoutOptions) -> Result<(u64, u64)> {
    if options.inventory && options.host_memory.is_none() { return Ok((u64::MAX >> 2, u64::MAX >> 2)); }
    cuteafd_loader_plan::plan::layout::recipe_host_memory(options)
}

/// Coordinator host owners of one Qwen route, from the plan options and the
/// same formulas the runtime allocates with. `owners` names the attention
/// owners that each hold a prefill and a decode upload arena.
#[allow(clippy::too_many_arguments)]
fn host_owners(report: &mut PlanReport, options: &LayoutOptions, input: &cuteafd_loader_plan::plan::PlanInput,
    cfg: &Qwen4Config, owners: usize, span_rows: u64, mtp: bool, expert_world: usize,
    spark_engram: bool, spark_vault_units: Option<u64>) -> Result<qwen4::QwenHost> {
    use crate::{placement::families::qwen4::host::HostMemory, placement::families::qwen4::host::PleHost, placement::families::qwen4::host::QwenHost, placement::families::qwen4::host::UploadInputs, placement::families::qwen4::host::QWEN4_ENGRAM_DECODE_LANES, placement::families::qwen4::host::mtp_pinned_logits_bytes, placement::families::qwen4::host::pinned_logits_bytes_rows, placement::families::qwen4::host::scoring_logits_bytes_rows};
    let decode_rows = options.decode_rows as usize;
    let checkpoint = input.checkpoint();
    let (total, available) = host_sample(options)?;
    let ranks = expert_world;
    let unit_rows = options.prefill_unit_rows.unwrap_or(span_rows);
    // FlashNext shares each Spark request and return slot with decode.
    let unit_rows = if ranks > 0 { unit_rows.max(u64::from(options.decode_rows)) } else { unit_rows };
    let waves = options.prefill_waves.max(1);
    let mapped = cfg.ple_layers.first().is_some_and(|&layer| layer < cfg.layers);
    let ple = if mapped {
        let tensor = checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
            .context("Qwen mapped PLE layer without table headers")?;
        anyhow::ensure!(tensor.meta.shape.len() == 2 && tensor.meta.shape[0] > 0, "Qwen PLE table is not a nonempty matrix");
        Some(PleHost::new_for_placement(
            cfg,
            unit_rows,
            waves,
            tensor.meta.byte_length / tensor.meta.shape[0] as u64,
            decode_rows,
            QWEN4_ENGRAM_DECODE_LANES,
            spark_engram,
        )?)
    } else { None };
    let uploads = UploadInputs { prefill_rows: usize::try_from(unit_rows)?, waves: usize::try_from(waves)?,
        spark: ranks > 0, mtp: mtp && cfg.mtp_layers > 0 && options.native_mtp_layers > 0, ple_ids: !mapped,
        packed_decode_tables: crate::families::qwen4::packs_prefill(cfg.architecture, owners, ranks > 0,
            mtp && cfg.mtp_layers > 0 && options.native_mtp_layers > 0) };
    let (bounds, mtp_upload) = uploads.bounds_with_decode_rows(cfg, decode_rows)?;
    let spark = if ranks > 0 {
        let intake_rows = unit_rows.checked_mul(waves).context("Qwen Spark intake rows overflow")?;
        cuteafd_loader_plan::plan::layout::spark_host_transport(report, options, input, false, unit_rows, intake_rows, 1)?
    } else { [0; 3] };
    let host_embedding = if options.host_embedding || report.memory_layout.as_ref().is_some_and(|m|
        m.notes.iter().any(|n| n.starts_with("embedding placement: host"))) {
        report.components.iter().filter(|c| c.component == Component::Embedding)
            .try_fold(0u64, |n, c| n.checked_add(c.bytes)).context("host embedding overflow")?
    } else { 0 };
    // As `charge_host` did: an unsupported host prefix geometry refuses with
    // its own hint, without erasing the device placement.
    let (prefix_quota, prefix_chunk, prefix_geometry) = match if options.inventory { Ok((0, 0, None)) } else { host_prefix(report, options, input, total) } {
        Ok(quota) => quota,
        Err(error) => {
            report.fits = false;
            report.placement_supported = false;
            let (what, how) = match error.chain().find_map(|cause| cause.downcast_ref::<cuteafd_core::prefix::HostCacheQuotaError>()) {
                Some(cuteafd_core::prefix::HostCacheQuotaError::TooSmall { min_bytes, .. }) => (
                    format!("qwen4 host prefix cache refused: {error:#}"),
                    format!("Set HOST_CACHE_BYTES to at least {}, or to 0 to turn it off.",
                        cuteafd_core::prefix::format_host_cache_bytes(*min_bytes)),
                ),
                _ => (
                    format!("qwen4 host prefix cache unsupported (requested {}): {error:#}",
                        options.host_cache_bytes.map_or_else(|| "auto bytes".into(), |n| format!("{n} bytes"))),
                    "Add exact retained page and mark geometry and a host restore implementation for this family/shape, or disable the host tier with --host-cache-bytes 0.".into(),
                ),
            };
            report.hints.push(cuteafd_loader_plan::plan::Hint { what, how });
            (options.host_cache_bytes.unwrap_or(0), options.host_cache_bytes.unwrap_or(0), None)
        }
    };
    let kv_tier_host = if !options.inventory && options.kv_tier.is_enabled() && prefix_quota > 0 {
        if let Some(geometry) = prefix_geometry {
            let entries = options.prefix_entries("qwen4");
            match spark_vault_units {
                Some(units) => Some(
                    cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                        options.kv_tier,
                        prefix_quota,
                        options.host_cache_bytes.is_some(),
                        units,
                        geometry,
                        entries,
                        options.prefix_min_tokens,
                    )
                    .context("qwen4 KV_TIER exact host vault sizing")?,
                ),
                None => {
                    let spark_caps: Vec<u64> = (0..expert_world).map(|r| options.spark_capacity(r)).collect();
                    Some(
                        cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                            options.kv_tier,
                            prefix_quota,
                            options.host_cache_bytes.is_some(),
                            &spark_caps,
                            options.target_pool_tokens,
                            geometry,
                            entries,
                            options.prefix_min_tokens,
                        )
                        .context("qwen4 KV_TIER presolve host vault sizing")?,
                    )
                }
            }
        } else {
            None
        }
    } else {
        None
    };
    Ok(QwenHost {
        memory: HostMemory { total, available },
        ple, uploads: vec![bounds; owners], mtp_upload,
        pinned_logits: pinned_logits_bytes_rows(owners, cfg.vocab_size as u64, decode_rows)?,
        mtp_pinned_logits: mtp_pinned_logits_bytes(waves > 1, uploads.mtp, cfg.vocab_size as u64)?,
        scoring_logits: scoring_logits_bytes_rows(span_rows, cfg.vocab_size as u64, decode_rows)?,
        prefix_quota, prefix_chunk, kv_tier_host, loaded_media_cache: 0,
        host_embedding,
        table_reactor: cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(report.mapped_placement.mapped) as u64,
        preloaded_tables: report.mapped_placement.preloaded_bytes,
        spark,
    })
}

/// The host prefix quota and chunk, from the single-owner cache geometry (the
/// dual executor's snapshot concatenates owners into the same aggregate).
fn host_prefix(report: &mut PlanReport, options: &LayoutOptions, input: &cuteafd_loader_plan::plan::PlanInput, total: u64)
    -> Result<(u64, u64, Option<cuteafd_core::prefix::HostCacheGeometry>)> {
    if options.prefix_entries("qwen4") == 0 || options.host_cache_bytes == Some(0) { return Ok((0, 0, None)); }
    let model = input.family_model().map_err(anyhow::Error::from)?;
    let (geometry, context, concurrency) = cuteafd_loader_plan::plan::layout::selected_host_geometry(report, options, input.checkpoint(), model, input)?;
    let chunk = geometry.chunk_bytes();
    let bytes = geometry.resolve(options.host_cache_bytes, context, concurrency, total, chunk)
        .map_err(|error| match error {
            cuteafd_core::prefix::HostCacheQuotaError::InvalidGeometry => anyhow::anyhow!(
                "invalid host snapshot geometry {geometry:?}, context {context}, concurrency {concurrency}: {error}"
            ),
            other => anyhow::Error::new(other),
        })?;
    if bytes == 0 {
        return Ok((0, 0, Some(geometry)));
    }
    Ok((bytes, chunk.min(bytes), Some(geometry)))
}

/// Vision tower candidates in preference order (Spark, then RTX, then Off for
/// Auto), for the recipe's encoder choice. `gpus` coordinators may hold an
/// RTX tower; Spark candidates need a Spark worker with tower headroom.
pub fn qwen_encoders(report: &mut PlanReport, options: &LayoutOptions, sparks: &[DeviceLayout], gpus: usize)
    -> Result<qwen4::QwenEncoders> {
    use cuteafd_loader_plan::plan::encoder::{candidates, encoder_placement, EncoderGpuBudget, EncoderHardware,
        EncoderKind, EncoderPlacement, EncoderRequest, EncoderSparkBudget};
    use cuteafd_loader_plan::plan::MediaMode;
    let towers = qwen_towers(report);
    let (weights, scratch) = match towers.vision {
        Ok(bytes) => bytes,
        Err(_) if report.vision == MediaMode::Off => (0, 0),
        Err(error) => anyhow::bail!("Qwen vision tower unavailable: {error}"),
    };
    // Every candidate is priced by the solve; the hardware view only filters
    // Spark workers and names devices, never a KV target.
    let hardware = EncoderHardware { v41: false,
        gpus: (0..gpus).map(|gpu| EncoderGpuBudget { free_bytes: options.rtx_bytes[gpu], kv_target_bytes: 0 }).collect(),
        sparks: sparks.iter().map(|device| EncoderSparkBudget { rank: device.index as usize,
            host: format!("spark{}", device.index), idle: false,
            expert_bytes: device.items.iter().filter(|item| item.category == Category::Experts).map(|item| item.bytes).sum(),
            free_bytes: cuteafd_loader_plan::plan::layout::spark_encoder_headroom(device, options.spark_allocation_budget_bytes) }).collect() };
    let request = EncoderRequest { mode: report.vision, weights, scratch, copies: options.vision_replicas };
    let mut encoders = candidates(&request, &hardware);
    if report.vision == MediaMode::Auto && weights > 0 {
        if !encoders.iter().any(|encoder| matches!(encoder.kind, EncoderKind::Rtx { .. })) {
            encoders.extend(candidates(&EncoderRequest { mode: MediaMode::Rtx(None), weights, scratch,
                copies: options.vision_replicas }, &hardware));
        }
        encoders.push(encoder_placement(MediaMode::Off, &hardware, 0, 0, 1));
    }
    if encoders.is_empty() && matches!(report.vision, MediaMode::Spark(_)) && sparks.is_empty() {
        anyhow::bail!("vision-only Spark workers are not supported; set VISION=rtx or RTX_EXPERT_LAYERS");
    }
    anyhow::ensure!(!encoders.is_empty() || report.vision == MediaMode::Off,
        "requested Qwen vision placement has no executable device");
    use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Budget, placement::planner::Device, placement::planner::Domain, placement::planner::Location};
    // The media solve owns only candidate workers; full layouts check all ranks separately.
    let media_ranks: std::collections::BTreeSet<usize> = encoders.iter()
        .flat_map(EncoderPlacement::spark_ranks).collect();
    let spark_budgets = sparks.iter().filter(|device| media_ranks.contains(&(device.index as usize))).map(|device| Budget {
        id: format!("spark{}", device.index),
        locations: vec![Location { device: Device::Spark(device.index as u8), domain: Domain::Managed }],
        physical_bytes: device.capacity_bytes,
        logical_bytes: device.used_bytes().saturating_add(
            cuteafd_loader_plan::plan::layout::spark_encoder_headroom(device, options.spark_allocation_budget_bytes)),
        baseline: Baseline::Forecast { occupied: device.used_bytes(),
            source: "Qwen Spark worker before vision tower and BLAS".into(), assumed: false },
        headroom: 0,
    }).collect();
    Ok(qwen4::QwenEncoders { candidates: encoders, media_cache: options.media_cache_bytes.unwrap_or_else(||
        (8u64 << 30).min(host_sample(options).map_or(0, |(total, _)| total) / 20)), spark_budgets })
}

/// Adopt the solve's encoder: the chosen candidate, its device items, and the
/// component bookkeeping `resolve_encoder` kept for an Off tower.
pub fn adopt_encoder(report: &mut PlanReport, encoders: &qwen4::QwenEncoders,
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan, sparks: &mut [DeviceLayout], notes: &mut Vec<String>) -> Result<()> {
    use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
    let encoder = encoders.admitted(solved).unwrap_or_else(|| EncoderPlacement { kind: EncoderKind::Off,
        weights: 0, scratch: 0, replicas: Vec::new(), reason: "disabled or no checkpoint tower".into(), shortfall: 0 });
    if encoder.kind == EncoderKind::Off {
        if let Some(c) = report.components.iter_mut().find(|c| c.component == Component::Vision)
            .filter(|c| c.status != Status::Unused) {
            report.disabled_media_bytes += c.bytes;
            c.bytes = 0;
            c.status = Status::Disabled;
        }
        if matches!(report.vision, cuteafd_loader_plan::plan::MediaMode::Rtx(_) | cuteafd_loader_plan::plan::MediaMode::Spark(_)) {
            report.placement_supported = false;
            report.hints.push(cuteafd_loader_plan::plan::Hint { what: format!("requested vision placement unavailable: {}", encoder.reason),
                how: format!("Select an available encoder device with tower/scratch headroom (shortfall {} bytes), or explicitly use --vision=off.", encoder.shortfall) });
        }
    }
    notes.push(format!("vision {:?}: {}; {} bytes admitted; shortfall {} bytes", encoder.kind, encoder.reason,
        encoder.admitted_bytes(), encoder.shortfall));
    report.encoder = Some(encoder);
    for device in sparks {
        device.items.extend(solved.items(cuteafd_loader_placement::placement::planner::Location {
            device: cuteafd_loader_placement::placement::planner::Device::Spark(device.index as u8),
            domain: cuteafd_loader_placement::placement::planner::Domain::Managed })?);
    }
    Ok(())
}

/// A refused solve still names its vision decision: the requested tower
/// (its first candidate), or Off when vision was not requested.
pub fn refused_encoder(report: &mut PlanReport, encoders: &qwen4::QwenEncoders) {
    use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
    if report.encoder.is_some() { return; }
    let requested = encoders.candidates.first().filter(|candidate| candidate.kind != EncoderKind::Off)
        .filter(|_| report.vision != cuteafd_loader_plan::plan::MediaMode::Auto);
    report.encoder = Some(match requested {
        Some(candidate) => EncoderPlacement { reason: format!("requested; admission refused: {}", candidate.reason),
            ..candidate.clone() },
        None => EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0, replicas: Vec::new(),
            reason: "admission refused before an encoder was chosen".into(), shortfall: 0 },
    });
}

/// A refused device solve still publishes its host owners (uploads at the
/// context extent) and prefix quota, plus a requested tower's media cache.
pub fn refused_host(report: &mut PlanReport, options: &LayoutOptions, host: &qwen4::QwenHost,
    encoders: &qwen4::QwenEncoders, context_tokens: u64) {
    if options.inventory { return; }
    let requested = report.vision != cuteafd_loader_plan::plan::MediaMode::Auto && encoders.candidates.first()
        .is_some_and(|candidate| candidate.kind != cuteafd_loader_plan::plan::encoder::EncoderKind::Off);
    let media = if requested { encoders.media_cache } else { 0 };
    let pages = crate::placement::families::qwen4::host::units_of(context_tokens);
    match crate::placement::families::qwen4::host::unsolved_ledger(host, media, pages) {
        Ok(ledger) => {
            report.host_ledger = Some(ledger);
            report.host_budget_bytes = host.effective_prefix_bytes();
        }
        Err(error) => report.hints.push(cuteafd_loader_plan::plan::Hint { what: format!("Qwen host ledger: {error}"),
            how: "Report the host owner geometry.".into() }),
    }
}

/// Publish the admitted host owners and phase ledger on the report.
pub fn publish_host(report: &mut PlanReport, options: &LayoutOptions, host: &qwen4::QwenHost,
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Result<()> {
    if options.inventory { return Ok(()); }
    report.host_ledger = Some(crate::placement::families::qwen4::host::ledger(host, solved)?);
    report.host_budget_bytes = host.effective_prefix_bytes();
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(solved));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dual_layout(report: &mut PlanReport, _model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions, rows: u64, concurrency: u64,
    context: u64, mtp: bool, manifest: Option<&serde_json::Value>,
    expert_world: usize, available_spark_ranks: usize) -> MemoryLayout {
    let pkg = if report.experts.as_ref().is_some_and(|e| e.package.contains("exl3")) { "exl3" } else { "fp8" };
    let attention = report.requested_attention.unwrap_or(AttentionPlacement::Layers);
    // The head split loads its half programs next to the whole ones (MTP, HC, indexer, PLE, head).
    let halves = head_split::programs(options.qwen_kv);
    let families: &[&str] = if attention == AttentionPlacement::Heads { &["qwen4", "qwen42"] } else { &["qwen4"] };
    let mut devices = options.rtx_bytes.iter().enumerate().map(|(rank, &capacity)| {
        let arch = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", capacity);
        let programs = manifest.map(|m| cuteafd_loader_placement::placement::ProgramSet::from_manifest_filtered(m, families, |name|
                !name.starts_with("qwen42_") || halves.iter().any(|half| half == name)))
            .unwrap_or_else(|| cuteafd_loader_placement::placement::ProgramSet::from_names(families, []));
        let allowance = cuteafd_loader_placement::placement::inventory::loaded_code_allowance("qwen4", pkg,
            true, rank as u8, arch, Some(&programs));
        DeviceLayout { kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: capacity, worker_budget_bytes: 0,
            items: vec![Item::new(Category::Runtime, "context+modules", "SM120",
                arch.context_bytes + allowance.bytes, allowance.basis)], kv_tokens: 0 }
    }).collect::<Vec<_>>();
    let mut notes = vec![format!("resolved context {context} tokens"), match attention {
        AttentionPlacement::Heads => "Qwen attention, GDN and shared expert split by heads; all routed experts native TP2; PLE, head and MTP on rtx0",
        _ => "Qwen whole-layer attention ranges; all routed experts native TP2; head and MTP on rtx0",
    }.into()];
    if attention == AttentionPlacement::Context {
        let reason = "Qwen dual supports whole-layer or head-split attention, not context shards".to_string();
        report.refuse_placement(reason.clone(), "Use ATTENTION_PLACEMENT=layers.");
        notes.push(reason);
        return MemoryLayout { devices, pool_tokens: 0, waste: Vec::new(), notes };
    }
    report.attention_placement = attention;
    let cfg = match Qwen4Config::from_hf(&input.checkpoint().config) {
        Ok(cfg) => cfg,
        Err(error) => {
            report.refuse_placement(format!("Qwen dual config: {error:#}"), "Supply a valid Qwen config.json.");
            return MemoryLayout { devices, pool_tokens: 0, waste: Vec::new(), notes };
        }
    };
    if attention == AttentionPlacement::Heads {
        let checked = head_split::Launch { cfg: &cfg, gpus: devices.len(), kv_format: options.qwen_kv, decode_rows: options.decode_rows as usize,
            graph_buckets: options.decode_graph_buckets == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On,
            exl3_on_rtx: expert_world == 0 && pkg == "exl3", representation: options.qwen_representation,
            original_core: input.checkpoint().core_view() == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            dflash: options.drafter_bytes > 0 }.check()
            .and_then(|()| manifest.map_or(Ok(()), |manifest| head_split::check_programs(options.qwen_kv, |name|
                manifest["programs"].as_array().is_some_and(|rows| rows.iter().any(|row| row["name"].as_str() == Some(name))))));
        if let Err(error) = checked {
            report.refuse_placement(error.to_string(), "Change the named setting, or use ATTENTION_PLACEMENT=layers.");
            notes.push(error.to_string());
            return MemoryLayout { devices, pool_tokens: 0, waste: Vec::new(), notes };
        }
    }
    let mut sparks = Vec::new();
    for rank in 0..report.placement.spark_ranks() {
        ensure_tower_spark(&mut sparks, rank, options);
    }
    let encoders = match qwen_encoders(report, options, &sparks, 2) {
        Ok(encoders) => encoders,
        Err(error) => {
            report.refuse_placement(format!("Qwen vision: {error:#}"), "Use the bundled tower or --vision=off.");
            qwen4::QwenEncoders::default()
        }
    };
    let host = match host_owners(report, options, input, &cfg, 2, rows, mtp, expert_world, false, None) {
        Ok(host) => host,
        Err(error) => { report.refuse_placement(format!("Qwen host owners: {error:#}"),
            "Supply complete PLE headers and a valid host prefix geometry.");
            return MemoryLayout { devices, pool_tokens: 0, waste: Vec::new(), notes } }
    };
    let initial_kv_tier_host = host.kv_tier_host;
    let base_report_before_solve = report.clone();
    let base_devices_before_solve = devices.clone();
    let base_sparks_before_solve = sparks.clone();
    let (refused, encoders_refused) = (host.clone(), encoders.clone());
    let mut pool_tokens = match apply(input, options, &mut devices, attention, rows, concurrency, context, mtp, manifest, host, expert_world, encoders.clone()) {
        Ok((placement, solved, host, encoders)) => {
            if let Err(error) = publish_host(report, options, &host, &solved) {
                report.refuse_placement(format!("Qwen host ledger: {error:#}"), "Report the host owner geometry.");
            }
            if let Err(error) = adopt_encoder(report, &encoders, &solved, &mut sparks, &mut notes) {
                report.refuse_placement(format!("Qwen Spark encoder ledger: {error:#}"), "Report the solved encoder owners.");
            }
            report.solver_placement = Some(placement.clone()); notes.push(format!("placement: {}", placement.summary())); placement.pool_tokens },
        Err(error) => {
            report.refuse_placement(format!("Qwen dual admission: {error:#}"),
                "Supply complete checkpoint headers and exact unequal TP2 plus MTP package manifests.");
            notes.push(format!("Qwen dual admission: {error:#}"));
            refused_host(report, options, &refused, &encoders_refused, context);
            0
        }
    };
    refused_encoder(report, &encoders_refused);
    let mut expert_ranks_active = false;
    let media_ranks: std::collections::BTreeSet<usize> = report.encoder.as_ref()
        .map_or_else(Vec::new, cuteafd_loader_plan::plan::encoder::EncoderPlacement::spark_ranks).into_iter().collect();
    if let Some(placement) = &report.solver_placement {
        let rtx_layers = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        let spark_layers = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        report.onboard_layers = Some(placement.onboard_layers);
        if !spark_layers.is_empty() {
            expert_ranks_active = expert_world > 0;
            let working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers, spark_layers,
                spark_ranks: expert_world, prefill_lanes: 1 };
            let charges = SparkCharges { wave_bytes: qwen4::SPARK_WORKSPACE_BYTES, basis: Basis::Formula };
            sparks = spark_devices(report, _model, input, options, charges, &working,
                spark_endpoints("qwen4", 1), &mut Vec::new(), &mut notes);
            charge_spark_devices(report, _model, input, options, charges, &working,
                spark_endpoints("qwen4", 1), &mut sparks, &mut notes, |device| format!("{} I/O admission", device.name()));
        } else { sparks.retain(|device| media_ranks.contains(&(device.index as usize))); }
    }
    if report.fits && report.placement_supported && report.solver_placement.is_some() {
        let engram_ranks = if expert_world > 0 { expert_world } else { available_spark_ranks };
        let mut spark_leftovers = super::engram::qwen_spark_leftover_bytes(options, &sparks, engram_ranks);
        let spark_kv_plan = if options.kv_tier.uses_spark() {
            let owners = qwen4::dual_owners(cfg.layers);
            let kv_leftovers: Vec<u64> = spark_leftovers
                .iter()
                .take(expert_world)
                .map(|l| l.saturating_sub(SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES))
                .collect();
            let effective_target_tokens = options
                .target_pool_tokens
                .filter(|&t| t > 0)
                .or_else(|| cuteafd_core::memory_policy::MemoryPolicy::current().kv_target.filter(|&t| t > 0));
            let target_units = effective_target_tokens
                .map(|t| t.div_ceil(crate::serving_capacity::QWEN_UNIT_ROWS as u64));
            match qwen4::qwen4_spark_kv_components(&cfg, &owners, attention == AttentionPlacement::Heads, options.qwen_kv).and_then(|comps| {
                cuteafd_core::remote_arena::plan_spark_kv_tier_vaults(
                    &kv_leftovers,
                    target_units,
                    cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
                    crate::serving_capacity::QWEN_UNIT_ROWS as u16,
                    &comps,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))
            }) {
                Ok(kv_plan) => {
                    let kv_deduct = kv_plan
                        .per_rank_arena_bytes
                        .saturating_add(kv_plan.per_rank_registration_bytes)
                        .saturating_add(SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
                    for leftover in &mut spark_leftovers {
                        *leftover = leftover.saturating_sub(kv_deduct);
                    }
                    Some(kv_plan)
                }
                Err(error) => {
                    let what = format!("Qwen4 dual KV_TIER={} Spark vault admission refused: {error:#}", options.kv_tier.label());
                    report.refuse_placement(what.clone(), "Add Spark memory headroom or use KV_TIER=host-ddr5 or KV_TIER=off.");
                    notes.push(what);
                    None
                }
            }
        } else {
            None
        };
        match super::engram::evaluate_qwen_engram_plan(
            "qwen4", input.checkpoint(), &cfg, options, 2, engram_ranks, expert_ranks_active, spark_leftovers,
        ) {
            Ok(mut plan) => {
                let exact_spark_units = spark_kv_plan
                    .as_ref()
                    .and_then(|kv| kv.runtime_capacity_units().ok());
                let refined_host_needed = if let Some(units) = exact_spark_units {
                    let mut probe_report = base_report_before_solve.clone();
                    host_owners(
                        &mut probe_report, options, input, &cfg, 2, rows, mtp, expert_world, false, Some(units),
                    )
                    .ok()
                    .is_some_and(|h| h.kv_tier_host != initial_kv_tier_host)
                } else {
                    false
                };
                if plan.is_spark() || refined_host_needed {
                    let mut retry_report = base_report_before_solve;
                    let mut retry_devices = base_devices_before_solve;
                    let mut retry_sparks = base_sparks_before_solve;
                    let mut retry_notes = Vec::new();
                    let retry_result = host_owners(
                        &mut retry_report, options, input, &cfg, 2, rows, mtp, expert_world, plan.is_spark(), exact_spark_units,
                    )
                        .and_then(|host_spark| apply(
                            input, options, &mut retry_devices, attention, rows, concurrency, context, mtp, manifest,
                            host_spark, expert_world, encoders,
                        ));
                    match retry_result {
                        Ok((placement2, solved2, host2, encoders2)) => {
                            if let Err(error) = publish_host(&mut retry_report, options, &host2, &solved2) {
                                retry_report.refuse_placement(format!("Qwen host ledger: {error:#}"), "Report the host owner geometry.");
                            }
                            if let Err(error) = adopt_encoder(&mut retry_report, &encoders2, &solved2, &mut retry_sparks, &mut retry_notes) {
                                retry_report.refuse_placement(format!("Qwen Spark encoder ledger: {error:#}"), "Report the solved encoder owners.");
                            }
                            retry_report.solver_placement = Some(placement2.clone());
                            let rtx_layers = placement2.layers.iter().enumerate().filter_map(|(layer, assignment)|
                                (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
                            let spark_layers = placement2.layers.iter().enumerate().filter_map(|(layer, assignment)|
                                (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
                            retry_report.onboard_layers = Some(placement2.onboard_layers);
                            if !spark_layers.is_empty() {
                                let working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers, spark_layers,
                                    spark_ranks: expert_world, prefill_lanes: 1 };
                                let charges = SparkCharges { wave_bytes: qwen4::SPARK_WORKSPACE_BYTES, basis: Basis::Formula };
                                retry_sparks = spark_devices(&mut retry_report, _model, input, options, charges, &working,
                                    spark_endpoints("qwen4", 1), &mut Vec::new(), &mut retry_notes);
                                charge_spark_devices(&mut retry_report, _model, input, options, charges, &working,
                                    spark_endpoints("qwen4", 1), &mut retry_sparks, &mut retry_notes, |device| format!("{} I/O admission", device.name()));
                            } else {
                                let media: std::collections::BTreeSet<usize> = retry_report.encoder.as_ref()
                                    .map_or_else(Vec::new, cuteafd_loader_plan::plan::encoder::EncoderPlacement::spark_ranks).into_iter().collect();
                                retry_sparks.retain(|device| media.contains(&(device.index as usize)));
                            }
                            if plan.is_spark() {
                                super::engram::attach_spark_engram_items(&mut retry_sparks, options, &plan);
                            }
                            *report = retry_report;
                            devices = retry_devices;
                            sparks = retry_sparks;
                            pool_tokens = placement2.pool_tokens;
                            notes.extend(retry_notes);
                        }
                        Err(error) => {
                            if plan.is_spark() && options.engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Auto {
                                plan.demote_auto_to_local(format!(
                                    "coordinator host RAM cannot fit Spark Remote Engram THP row cache and scratch ({error:#}); staying local"
                                ));
                            } else {
                                let what = format!("Qwen4 dual refined host admission refused: {error:#}");
                                report.refuse_placement(what.clone(), "Free coordinator host RAM or use ENGRAM_PLACEMENT=local.");
                                notes.push(what);
                            }
                        }
                    }
                }
                if let Some(kv_plan) = &spark_kv_plan {
                    attach_spark_kv_tier_items(&mut sparks, kv_plan);
                    let host_summary = exact_spark_units
                        .and_then(|units| {
                            let mut probe = report.clone();
                            host_owners(&mut probe, options, input, &cfg, 2, rows, mtp, expert_world, plan.is_spark(), Some(units))
                                .ok()
                                .and_then(|h| h.kv_tier_host)
                        })
                        .or(initial_kv_tier_host)
                        .as_ref()
                        .map_or_else(
                            || format!("HOST_CACHE_BYTES={:.2} GiB", report.host_budget_bytes as f64 / GIB as f64),
                            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary,
                        );
                    notes.push(format!(
                        "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, vaulted positional marks: {host_summary}, other_bytes=0)",
                        options.kv_tier.label(),
                        kv_plan.per_rank_arena_bytes as f64 / GIB as f64,
                        kv_plan.cluster_arena_bytes as f64 / GIB as f64,
                        kv_plan.complete_vault_tokens,
                        kv_plan.complete_native_units,
                        kv_plan.per_rank_registration_bytes,
                    ));
                } else if let Some(host_plan) = initial_kv_tier_host.as_ref() {
                    notes.push(format!(
                        "KV_TIER={}: {}, other_bytes=0",
                        options.kv_tier.label(),
                        cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
                    ));
                }
                super::engram::publish_qwen_engram_report(report, &mut notes, &plan);
            }
            Err(error) => {
                let what = format!("{error:#}");
                report.refuse_placement(what.clone(), "Use ENGRAM_PLACEMENT=auto or local, or provide Sparks with sufficient memory headroom.");
                notes.push(what);
            }
        }
    }
    devices.extend(sparks);
    MemoryLayout { devices, pool_tokens, waste: Vec::new(), notes }
}

#[allow(clippy::too_many_arguments)]
fn apply(input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions, devices: &mut [DeviceLayout], attention: AttentionPlacement,
    rows: u64, concurrency: u64, context: u64, mtp: bool, manifest: Option<&serde_json::Value>, host_owners: qwen4::QwenHost, spark_ranks: usize,
    encoders: qwen4::QwenEncoders)
    -> Result<(Placement, cuteafd_loader_placement::placement::planner::ResolvedPlan, qwen4::QwenHost, qwen4::QwenEncoders)> {
    let checkpoint = input.checkpoint();
    let cfg = Qwen4Config::from_hf(&checkpoint.config)?;
    let mtp = mtp && cfg.mtp_layers > 0;
    let selected = options.qwen_representation;
    let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64,
        mtp.then_some(options.native_mtp_layers), options.qwen_attention_plan_rows)?;
    let sms = [0, 1].map(|rank| options.physical_sms.unwrap_or_else(||
        cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", options.rtx_bytes[rank]).sms));
    let selected_manifests = manifest.map(|m| qwen4::dual_program_manifests(m, sms, plan, options.qwen_kv, options.decode_graph_buckets == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On)).transpose()?;
    let owner_manifests = [0, 1].map(|rank| selected_manifests.as_ref().map(|m| &m[rank]));
    let manifest = owner_manifests[0];
    let resident = checkpoint_resident_bytes(checkpoint, &cfg, cfg.layers, mtp, selected)?;
    let catalog = input.expert_catalog()?;
    let costs = qwen4::dual_expert_costs(&catalog, cfg.layers, attention)?;
    let lib = qwen4::metadata_library(&catalog, options.workspace_manifest.as_deref());
    let unit_rows = options.prefill_unit_rows.unwrap_or(rows);
    let prefill_shape = (options.prefill_waves > 1).then_some(cuteafd_loader_placement::serving_capacity::PrefillShape {
        unit_rows, waves: options.prefill_waves }).map(|shape| shape.validate()).transpose()?;
    let experts = if manifest.is_some() {
        qwen4::QwenExperts::read(&catalog, &lib, cfg.layers, 2, attention, unit_rows.max(64))?
    } else { qwen4::QwenExperts::headers(&catalog, cfg.layers, 2, attention, unit_rows.max(64))? };
    let host = options.host_embedding;
    // The loader's own arenas at the fixed cut; the head, entry mixer, MTP and
    // a device embedding are views in them, not separate owner0 demands.
    let embedding = if host { 0 } else { crate::families::qwen4::weight_layout::embedding_table_bytes(checkpoint)? };
    let arenas = match attention {
        AttentionPlacement::Heads => crate::families::qwen4::weight_layout::head_split_arenas(checkpoint, &cfg, cfg.layers, mtp, selected, embedding)?,
        _ => crate::families::qwen4::weight_layout::dual_arenas(checkpoint, &cfg, &qwen4::dual_owners(cfg.layers), mtp, selected, embedding)?,
    };
    let mut fixed = Vec::new();
    if options.drafter_bytes > 0 {
        fixed.push(cuteafd_loader_placement::placement::Demand::new(0, Category::Drafter, "drafter", options.drafter_bytes, Basis::Exact)
            .with_resident_weights(cuteafd_loader_placement::placement::ResidentWeights(options.drafter_bytes)));
    }
    fixed.extend(qwen4::dual_projection_load_staging(selected));
    if mtp { fixed.extend(qwen4::dual_draft_demands(&catalog, &lib, unit_rows.max(64))?); }
    let extra = qwen4::dual_ple_demands(&cfg, cfg.layers, &resident)?;
    let decode_rows = options.decode_rows as usize;
    // One mark's bytes over both GPUs: whole layers' halves of every layer's state add up to one whole mark;
    // the head split's also repeat the index tails on each GPU.
    let [_, mark_bytes] = crate::serving_capacity::qwen_prefix_strides(&cfg, cfg.layers, mtp, options.qwen_kv, decode_rows,
        attention == AttentionPlacement::Heads)?;
    let entries = options.prefix_entries("qwen4");
    if options.kv_tier.is_enabled() {
        anyhow::ensure!(
            !mtp,
            "Qwen4 KV_TIER={} does not support native MTP (set SPECULATOR=off; #1521)",
            options.kv_tier.label()
        );
        anyhow::ensure!(
            entries > 0,
            "Qwen4 KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
            options.kv_tier.label()
        );
        anyhow::ensure!(
            host_owners.prefix_quota > 0,
            "Qwen4 KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled; #1521)",
            options.kv_tier.label()
        );
    }
    let host_stages_marks = host_owners.prefix_quota > 0 && !options.kv_tier.is_enabled();
    let marks = options.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(concurrency,
        entries, mark_bytes, options.mimo_prefix_mark_bytes, host_stages_marks));
    if options.kv_tier.is_enabled() {
        anyhow::ensure!(
            marks > 0,
            "Qwen4 KV_TIER={} requires at least 1 device mark slot (got 0; #1521)",
            options.kv_tier.label()
        );
    }
    let ple = checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
        .map(|t| (resident.ple_row_bytes, t.meta.dtype == cuteafd_core::DType::F8E4M3));
    let headroom = cuteafd_loader_placement::placement::reserve::gpu("qwen4");
    let inputs = qwen4::QwenDualInputs { attention, decode_graphs: options.decode_graphs, target_pool: options.target_pool_tokens,
        experts: Some(experts), blas_head: if options.qwen_representation.fp8_head { cuteafd_loader_placement::placement::planner::serving::BlasHead::Native } else { options.bf16_target_head },
        resident_weight_limit: Some(cuteafd_loader_placement::placement::ResidentWeights(options.weight_budget_bytes)), context: cuteafd_loader_placement::placement::planner::Context::resolve(context, (options.context_tokens > 0).then_some(options.context_tokens)),
        owner_manifests,
        admission: QwenAdmissionInputs { prefill_shape, cfg: &cfg, layers: cfg.layers, mtp, kv_format: options.qwen_kv,
            manifest, prefill_rows: rows, slots: options.resolved_state_slots("qwen4"),
            mark_bytes: marks * mark_bytes,
            ple, future_expert_bytes: 0, headroom, decode_rows },
        gpus: [0, 1].map(|rank| GpuBudget { capacity_bytes: options.rtx_bytes[rank], reserve_bytes: headroom,
            baseline: Baseline::Planned { context_bytes: 0, loaded_bytes: devices[rank].used_bytes() } }),
        arenas: &arenas, layer_experts: &costs, layer_extra: &extra, fixed,
        tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: marks, max_context: context,
        requested_pool: options.pool_tokens.filter(|&n| n > 0), spark_ranks,
        onboard: options.resolve_onboard(catalog.routed_experts().routed_layers()).unwrap_or(Onboard::Auto),
        host: host_owners, encoders,
    };
    let (placement, solved) = qwen4::dual_admitted_with_dmabuf(&inputs, options.kv_tier.uses_spark()).context("solving Qwen owner ranges")?;
    for (rank, device) in devices.iter_mut().enumerate() {
        device.items.extend(placement.items[rank].iter().cloned());
        device.kv_tokens = placement.pool_tokens;
    }
    Ok((placement, solved, inputs.host, inputs.encoders))
}
