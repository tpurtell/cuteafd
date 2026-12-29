//! `cuteafd plan --layout` for GLM-5.4. It opens the same launch and gathers the same facts as the server.
use super::ID;
use crate::families::glm54::{
    admission::{admit_with_boundary, gather, plan_transfer, ExpertSwapOptions, FactsRequest, TooSmall},
    draft::{self, DraftHome, DraftRequest},
    launch::{self, Launch, LaunchRequest},
    placement::Glm54Inputs,
    routed, Catalog, Purpose,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::MemoryLayout;
use cuteafd_loader_plan::plan::fitq2::layout as fitq_layout;
use cuteafd_loader_placement::{placement::{executor_modes::GLM54, Onboard, ResidentWeights}, plan::fitq_decode::Decision};
use cuteafd_loader_plan::plan::layout::{
    planner_host_memory, requested_prefill_waves, resolve_prefill, unsupported_prefill, HostMemorySample, LayoutOptions,
};
use cuteafd_loader_plan::plan::{ExpertPlacement, PlanInput, PlanReport, SolvedPhaseLedger};
use std::path::PathBuf;
use std::sync::Arc;

const GIB: f64 = (1u64 << 30) as f64;

fn empty(note: String) -> MemoryLayout {
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![note] }
}

pub(super) fn layout(catalog: &Catalog, input: &PlanInput, report: &mut PlanReport, options: &mut LayoutOptions,
    requested: ExpertPlacement) -> MemoryLayout {
    let experts = (0..catalog.cfg.layers).filter(|&layer| catalog.cfg.is_moe(layer)).count();
    let onboard = options.resolve_onboard(experts).unwrap_or(Onboard::Auto);
    let sparks = if onboard == Onboard::Layers(experts) { 0 } else { requested.spark_ranks() };
    match with_sparks(catalog, input, report, options, sparks, onboard) {
        Ok(memory) => memory,
        Err(error) => {
            let what = format!("GLM-5.4 with {} card(s) and {sparks} Spark(s): {error:#}", options.rtx_bytes.len());
            let how = error.downcast_ref::<TooSmall>().map_or("GLM-5.4 runs on 1 or 2 cards with 2 or 4 Sparks.", |error| &error.remedy).to_owned();
            report.refuse_placement(what.clone(), how);
            empty(what)
        }
    }
}

fn drafter(options: &LayoutOptions) -> Result<Option<PathBuf>> {
    if options.glm5_drafter_disabled { return Ok(None); }
    Ok(Some(match &options.glm5_drafter_snapshot {
        Some(snapshot) => snapshot.clone(),
        None => cuteafd_loader_io::installed_drafter_snapshot(draft::MODEL,
            "GLM-5.4 reads its drafter's headers to plan it: name its snapshot or switch speculation off")?,
    }))
}

fn with_sparks(catalog: &Catalog, input: &PlanInput, report: &mut PlanReport, options: &mut LayoutOptions, sparks: usize,
    onboard: Onboard) -> Result<MemoryLayout> {
    let gpus = options.rtx_bytes.len();
    report.bytes_by_owner.clear();
    ensure!(matches!(gpus, 1 | 2), "GLM-5.4 runs on 1 or 2 cards, not on {gpus}");
    ensure!(!options.host_embedding, "GLM-5.4 keeps its embedding on the first card; use --embedding-placement gpu");
    ensure!(!options.tp2_dflash, "GLM-5.4's drafter runs on one card; set TP2_DFLASH=off");
    if options.expert_swap_boundary.is_enabled() {
        let mode = options.expert_swap_boundary;
        ensure!(gpus == 1, "GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} requires 1 coordinator GPU (got {gpus})");
        let routed_count = (0..catalog.cfg.layers).filter(|&layer| catalog.cfg.is_moe(layer)).count();
        if let Onboard::Layers(p) = onboard {
            ensure!(
                p < routed_count,
                "GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (RTX_EXPERT_LAYERS={p} pins all {routed_count})"
            );
        }
        ensure!(sparks > 0, "GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} requires active Sparks (2 or 4 Sparks)");
    }
    launch::check_decode_graphs(options.mla_kv, options.decode_graphs)?;
    let limits = launch::prefill_limits(options.mla_kv, requested_prefill_waves(options))?;
    let prefill = match resolve_prefill(input, report, options, sparks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return Ok(unsupported_prefill(report, error)),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    report.attention_placement = GLM54.check_attention(report.requested_attention, gpus, gpus == 2 && options.head_split)?;
    ensure!(gpus == 1 || report.attention_placement == GLM54.attention, "GLM-5.4 on two cards splits the context \
        (ATTENTION_PLACEMENT=context); it has no programs for {}", report.attention_placement);

    let programs = options.workspace_manifest.clone().unwrap_or_else(|| "/opt/cuteafd/share/PROGRAMS.json".into());
    let checkpoint = input.checkpoint();
    let view = checkpoint.view.as_ref().context("GLM-5.4 needs a checkpoint view")?;
    let explicit_context = options.context_tokens > 0;
    let context = launch::context(catalog.cfg.max_position_embeddings, options.context_tokens.try_into()?)?;
    let sequences = usize::try_from(options.resolved_concurrency(ID))?;
    let sms = (0..gpus).map(|rank| options.coordinator_sms(rank)).collect::<Vec<_>>();
    let catalog = Arc::new(Catalog { cfg: catalog.cfg.clone().with_kv_cache(options.mla_kv), tensors: catalog.tensors.clone() });
    let launch = Launch::open(view, catalog, &LaunchRequest { purpose: Purpose::Plan, programs: &programs, sms: &sms, sparks,
        decode_rows: report.decode_rows as usize, prefill_rows: prefill.unit_rows as usize, waves: prefill.waves as usize, context,
        sequences, prefill: options.fitq_prefill, decode: options.fitq_decode })?;
    let snapshot = drafter(options)?;
    ensure!(
        !options.expert_swap_boundary.is_online() || snapshot.is_none(),
        "GLM-5.4 EXPERT_SWAP_BOUNDARY=on refuses speculative drafting until Step 4 \
         residency-independent combine preserves strict bitwise spec == decode invariance; \
         disable the drafter (--no-speculator / --speculator off) or use EXPERT_SWAP_BOUNDARY=static"
    );
    // Card 0 already has the embedding, the head and the exchange with the Sparks.
    let home = if gpus == 2 { DraftHome::Gpu1 } else { DraftHome::Gpu0 };
    let draft_sequences = usize::try_from(options.glm_draft_sequences())?;
    let draft = snapshot.as_deref().map(|snapshot| Ok::<_, anyhow::Error>(DraftRequest { snapshot, home,
        context_slots: cuteafd_loader_plan::draft_representation::serving_draft_context_slots(draft_sequences, sequences,
            options.draft_context_slots.map(usize::try_from).transpose()?),
        sequences: draft_sequences, fp8: options.glm5_draft_bf16.then_some(false), kv_cache: options.windowed_draft_format(),
        sms: *sms.last().context("a card")? as usize })).transpose()?;
    let cards = fitq_layout::cards(options, ID)?;
    let inputs = gather(&FactsRequest {
        checkpoint,
        launch: &launch,
        cards,
        sparks: (0..sparks).map(|rank| options.spark_capacity(rank)).collect(),
        explicit_context,
        pool_tokens: options.pool_tokens,
        target_pool_tokens: options.target_pool_tokens,
        draft,
        vision: report.vision,
        vision_replicas: options.vision_replicas,
        media_cache_bytes: options.media_cache_bytes,
        host: planner_host_memory(options.host_memory, HostMemorySample::Raw)?,
        host_cache_bytes: options.host_cache_bytes,
        prefix_entries: options.prefix_entries(ID),
        prefix_mark_budget: options.mimo_prefix_mark_bytes,
        prefix_slots: options.prefix_slots,
        replies: options.spark_reply_formats,
        decode_graphs: options.decode_graphs,
        expert_usage: options.expert_usage,
        resident_weight_limit: Some(ResidentWeights(options.weight_budget_bytes)),
        kv_tier: options.kv_tier,
    })?;
    if let Some(draft) = &inputs.draft {
        let drafter = &draft.drafter;
        let shapes = drafter.config.bf16_projection_shapes(drafter.representation);
        if !shapes.is_empty() {
            let manifest = input.manifest(&programs)?;
            cuteafd_loader_plan::draft_physical::validate_projection_programs(&manifest, &shapes,
                drafter.capacity, launch.shape.decode_rows)?;
        }
    }
    fill(&launch, inputs, report, options, onboard)
}

/// Solves the launch and writes what it decided into the report.
fn fill(launch: &Launch, inputs: Glm54Inputs, report: &mut PlanReport, options: &LayoutOptions, onboard: Onboard) -> Result<MemoryLayout> {
    let swap = ExpertSwapOptions {
        boundary: options.expert_swap_boundary,
        ..Default::default()
    };
    let (mut inputs, admitted) = admit_with_boundary(launch, inputs, onboard, options.spark_reply_formats, &swap)?;
    let mut admitted = plan_transfer(launch, &inputs, admitted)?;
    let mut spark_kv_plan = if options.kv_tier.uses_spark() {
        let components = inputs.spark_kv_components()?;
        let initial_spark = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            inputs.sparks,
            crate::families::glm54::window::PAGE_ROWS as u16,
            &components,
            options.target_pool_tokens,
        )
        .with_context(|| {
            format!(
                "GLM-5.4 KV_TIER={} Spark vault admission refused",
                options.kv_tier.label()
            )
        })?;
        let exact_host_plan = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
            options.kv_tier,
            inputs.raw_host_quota_bytes,
            options.host_cache_bytes.is_some(),
            initial_spark.runtime_capacity_units()?,
            inputs.host_geometry,
            inputs.prefix_entries,
            None,
        )?;
        if inputs.kv_tier_host != Some(exact_host_plan) {
            inputs.kv_tier_host = Some(exact_host_plan);
            inputs.host_prefix.quota_bytes = exact_host_plan.total_pinned_bytes;
            let (refined_inputs, refined_admitted) =
                admit_with_boundary(launch, inputs, onboard, options.spark_reply_formats, &swap)?;
            inputs = refined_inputs;
            admitted = plan_transfer(launch, &inputs, refined_admitted)?;
            let refined_spark = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                &admitted.solved,
                inputs.sparks,
                crate::families::glm54::window::PAGE_ROWS as u16,
                &components,
                options.target_pool_tokens,
            )
            .with_context(|| {
                format!(
                    "GLM-5.4 KV_TIER={} Spark vault admission refused",
                    options.kv_tier.label()
                )
            })?;
            let final_host_plan = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                options.kv_tier,
                inputs.raw_host_quota_bytes,
                options.host_cache_bytes.is_some(),
                refined_spark.runtime_capacity_units()?,
                inputs.host_geometry,
                inputs.prefix_entries,
                None,
            )?;
            inputs.kv_tier_host = Some(final_host_plan);
            inputs.host_prefix.quota_bytes = final_host_plan.total_pinned_bytes;
            Some(refined_spark)
        } else {
            Some(initial_spark)
        }
    } else {
        None
    };
    if options.expert_swap_boundary.is_enabled() {
        report
            .unqualified_work_warnings
            .push(routed::expert_swap_unqualified_warning(
                options.expert_swap_boundary,
                inputs.sparks,
            ));
    }
    let placed = admitted.placement;
    let held = placed.onboard_layers;
    report.encoder = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
    let [(_, prefill), (_, decode)] = launch.activations();
    report.exl3_decode = Some(Decision { decode, why_exact: None });
    report.phase_ledger = Some(SolvedPhaseLedger::from(&admitted.solved));
    let effective_host_budget = inputs.effective_host_budget_bytes();
    report.host_budget_bytes = effective_host_budget;
    report.host_ledger = Some(crate::families::glm54::placement::host_ledger(&admitted.solved, effective_host_budget)?);
    if let Some(inventory) = &mut report.fitq2 {
        inventory.expert_tile_order = Some(launch.bank.tile_order);
        inventory.resident_accounting = Some(if let Some(cache) = &admitted.partial_expert_cache {
            launch.accounting_for(&cache.rtx_layers)?
        } else {
            launch.accounting(held)?
        });
    }
    let dense: u64 = inputs.dense.cards.iter().map(|card| card.arena.bytes() as u64).sum();
    let experts = fitq_layout::expert_bytes(held, &inputs.card_experts.arenas, &inputs.spark_experts)?;
    let routed_total = if let Some(cache) = &admitted.partial_expert_cache {
        let spark_total: u64 = inputs.spark_experts[held].iter().map(|r| r.experts).sum();
        cache.arena_layout.bytes() as u64 + spark_total
    } else {
        experts.total
    };
    report.bytes_by_owner.insert("dense weights on the cards".into(), dense);
    report.bytes_by_owner.insert("routed expert weights".into(), routed_total);
    report.spark_rank_share = experts.spark_rank_share();

    let mut on_cards = inputs.routed[..held].to_vec();
    on_cards.sort_unstable();
    let mut notes = vec![format!("GLM-5.4: attention {}, {} tokens of KV as {}, {} sequences with a window of {} positions in 28 \
        layers, {} of {} expert layers on the cards {on_cards:?}, prefill {} rows x {} units", placed.attention_summary(),
        placed.pool_tokens, inputs.cfg.kv_cache, inputs.shape.sequences, inputs.cfg.loops.window, held, inputs.routed.len(),
        inputs.shape.prefill_rows, inputs.shape.waves),
        format!("GLM-5.4: activations in prefill {prefill}, in decode {decode}"),
        "GLM-5.4: the memory of decode graphs is not measured yet; it is scaled from GLM-5.3".into()];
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
            held,
            cache.partial_layer_ids.len(),
            cache.plan.cached_expert_count,
            cache.arena_layout.bytes(),
        ));
    } else if options.expert_swap_boundary.is_enabled() {
        notes.push(
            cuteafd_loader_placement::placement::expert_cache::format_partial_cache_fallback_note(
                options.expert_swap_boundary,
                admitted.partial_cache_fallback.as_ref(),
                placed.pool_tokens,
                held,
            ),
        );
    }
    let mut devices = fitq_layout::devices(
        ID,
        &placed,
        &admitted.solved,
        &inputs.budgets,
        (0..inputs.sparks).map(|rank| options.spark_capacity(rank)),
        |gpu| inputs.dense.cards[gpu].arena.bytes(),
        &mut notes,
    )?;
    if let Some(spark_kv_plan) = spark_kv_plan.take() {
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, &spark_kv_plan);
        let host_note = inputs
            .kv_tier_host
            .as_ref()
            .map(cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary)
            .unwrap_or_default();
        notes.push(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, {host_note})",
            options.kv_tier.label(),
            spark_kv_plan.per_rank_arena_bytes as f64 / GIB,
            spark_kv_plan.cluster_arena_bytes as f64 / GIB,
            spark_kv_plan.complete_vault_tokens,
            spark_kv_plan.complete_native_units,
            spark_kv_plan.per_rank_registration_bytes,
        ));
    } else if let Some(host_plan) = &inputs.kv_tier_host {
        notes.push(format!(
            "KV_TIER={}: {}",
            options.kv_tier.label(),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
        ));
    }
    if inputs.sparks > 0 {
        notes.push(format!("Sparks: {} of {} expert layers in {} slices, the largest {:.2} GiB; worlds {:?}",
            inputs.routed.len() - held, inputs.routed.len(), inputs.sparks, experts.widest as f64 / GIB, routed::SPARK_WORLDS));
    }
    let pool_tokens = placed.pool_tokens;
    report.solver_placement = Some(placed);
    Ok(MemoryLayout { devices, pool_tokens, waste: Vec::new(), notes })
}
