//! `cuteafd plan --layout` for Ling-3.3-flash. Opens the exact same [`Launch`] and gathers the exact
//! same facts as the serving engine.
use super::ID;
use crate::families::ling33::{
    admission::{admit, gather, plan_transfer, DraftFacts, FactsRequest, TooSmall},
    cache::KdaState,
    catalog::Catalog,
    launch::{self, Launch, LaunchRequest},
    placement::Ling33Inputs,
    programs::Purpose,
    routed,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::MemoryLayout;
use cuteafd_loader_plan::plan::fitq2::layout as fitq_layout;
use cuteafd_loader_placement::placement::{executor_modes::LING33, Onboard, ResidentWeights};
use cuteafd_loader_plan::plan::layout::{
    planner_host_memory, requested_prefill_waves, resolve_prefill, unsupported_prefill,
    HostMemorySample, LayoutOptions,
};
use cuteafd_loader_plan::plan::{ExpertPlacement, PlanInput, PlanReport, SolvedPhaseLedger};
use std::sync::Arc;

const GIB: f64 = (1u64 << 30) as f64;

fn empty(note: String) -> MemoryLayout {
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![note] }
}

pub(super) fn layout(
    catalog: &Catalog,
    input: &PlanInput,
    report: &mut PlanReport,
    options: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> MemoryLayout {
    let experts = catalog.cfg.routed_layers().len();
    let onboard = options.resolve_onboard(experts).unwrap_or(Onboard::Auto);
    let sparks = if onboard == Onboard::Layers(experts) {
        0
    } else {
        requested.spark_ranks()
    };
    if options.kv_tier.uses_spark() && sparks == 0 {
        let what = format!(
            "Ling-3.3-flash KV_TIER={} requires at least one Spark rank (got 0{}; #1521)",
            options.kv_tier.label(),
            if onboard == Onboard::Layers(experts) { "; RTX_EXPERT_LAYERS=all disables Spark peers" } else { "" }
        );
        report.refuse_placement(
            what.clone(),
            "Supply Spark ranks (1, 2, or 4 with RTX_EXPERT_LAYERS=auto), or use KV_TIER=host-ddr5 or KV_TIER=off.",
        );
        return empty(what);
    }
    match with_sparks(catalog, input, report, options, sparks, onboard) {
        Ok(memory) => memory,
        Err(error) => {
            let what = format!(
                "Ling-3.3-flash with {} card(s) and {sparks} Spark(s): {error:#}",
                options.rtx_bytes.len()
            );
            let how = error
                .downcast_ref::<TooSmall>()
                .map_or(
                    "Ling-3.3-flash FITQ 2.0 runs on 1 or 2 RTX cards with 0 (2bpw on 2x RTX), 1, 2, or 4 Sparks.",
                    |err| &err.remedy,
                )
                .to_owned();
            report.refuse_placement(what.clone(), how);
            empty(what)
        }
    }
}

fn with_sparks(
    catalog: &Catalog,
    input: &PlanInput,
    report: &mut PlanReport,
    options: &mut LayoutOptions,
    sparks: usize,
    onboard: Onboard,
) -> Result<MemoryLayout> {
    let gpus = options.rtx_bytes.len();
    report.bytes_by_owner.clear();
    ensure!(matches!(gpus, 1 | 2), "Ling-3.3-flash runs on 1 or 2 cards, not on {gpus}");
    ensure!(
        !options.host_embedding,
        "Ling-3.3-flash keeps its embedding on card 0; use --embedding-placement gpu"
    );
    routed::check_sparks(sparks)?;
    launch::check_decode_graphs(options.mla_kv, options.decode_graphs)?;
    let limits = launch::prefill_limits(options.mla_kv, requested_prefill_waves(options))?;
    let prefill = match resolve_prefill(input, report, options, sparks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return Ok(unsupported_prefill(report, error)),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    report.attention_placement =
        LING33.check_attention(report.requested_attention, gpus, gpus == 2 && options.head_split)?;
    ensure!(
        gpus == 1 || report.attention_placement == LING33.attention,
        "Ling-3.3-flash on two cards keeps every MLA layer whole on one card (ATTENTION_PLACEMENT=layers); \
         it has no programs for {}",
        report.attention_placement
    );

    let kda_state = KdaState::from_storage(options.kda_state).map_err(anyhow::Error::msg)?;
    let programs = options
        .workspace_manifest
        .clone()
        .unwrap_or_else(|| "/opt/cuteafd/share/PROGRAMS.json".into());
    let checkpoint = input.checkpoint();
    let view = checkpoint.view.as_ref().context("Ling-3.3-flash needs a checkpoint view")?;
    let explicit_context = options.context_tokens > 0;
    let context = launch::context(catalog.cfg.max_position, options.context_tokens.try_into()?)?;
    let sequences = usize::try_from(options.resolved_concurrency(ID))?;
    let sms = (0..gpus).map(|rank| options.coordinator_sms(rank)).collect::<Vec<_>>();
    let catalog = Arc::new(catalog.clone());
    let launch = Launch::open(
        view,
        catalog,
        &LaunchRequest {
            purpose: Purpose::Plan,
            programs: &programs,
            sms: &sms,
            sparks,
            drafts: options.ling33_drafter_snapshot.is_some(),
            decode_rows: report.decode_rows as usize,
            prefill_rows: prefill.unit_rows as usize,
            waves: prefill.waves as usize,
            context,
            sequences,
            kv_cache: options.mla_kv,
            kda_state,
            prefill: options.fitq_prefill,
            decode: options.fitq_decode,
        },
    )?;

    let cards = fitq_layout::cards(options, ID)?;
    let inputs = gather(&FactsRequest {
        checkpoint,
        launch: &launch,
        cards,
        sparks: (0..sparks).map(|rank| options.spark_capacity(rank)).collect(),
        explicit_context,
        pool_tokens: options.pool_tokens,
        target_pool_tokens: options.target_pool_tokens,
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
        draft: options.ling33_drafter_snapshot.as_deref().map(|snapshot| DraftFacts { snapshot, kv_cache: options.ling33_draft_kv, sms: &sms, programs: &programs }),
        kv_tier: options.kv_tier,
    })?;
    fill(&launch, &inputs, report, options, onboard)
}

fn fill(
    launch: &Launch,
    inputs: &Ling33Inputs,
    report: &mut PlanReport,
    options: &LayoutOptions,
    onboard: Onboard,
) -> Result<MemoryLayout> {
    let admitted = admit(launch, inputs, onboard, options.spark_reply_formats)?;
    let admitted = plan_transfer(launch, inputs, admitted)?;
    let placed = admitted.placement;
    let held = placed.onboard_layers;
    report.encoder = inputs.vision.as_ref().and_then(|v| v.admitted(&admitted.solved));
    let [(_, prefill), (_, decode)] = launch.activations();
    report.exl3_decode = Some(launch.decode_decision.clone());
    report.phase_ledger = Some(SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = inputs.host_prefix.quota_bytes;
    report.host_ledger = Some(crate::families::ling33::placement::host_ledger(
        &admitted.solved,
        inputs.host_prefix.quota_bytes,
    )?);
    if let Some(inventory) = &mut report.fitq2 {
        inventory.expert_tile_order = Some(launch.bank.tile_order);
        inventory.resident_accounting = Some(launch.accounting(held)?);
    }

    let dense: u64 = inputs.dense.cards.iter().map(|c| c.arena.bytes() as u64).sum();
    let experts = fitq_layout::expert_bytes(held, &inputs.card_experts.arenas, &inputs.spark_experts)?;
    report.bytes_by_owner.insert("dense weights on the cards".into(), dense);
    report.bytes_by_owner.insert("routed expert weights".into(), experts.total);
    report.spark_rank_share = experts.spark_rank_share();

    let mut on_cards = inputs.routed[..held].to_vec();
    on_cards.sort_unstable();
    let mut notes = vec![
        format!(
            "Ling-3.3-flash: attention {}, {} tokens of KV as {} (CSA 8448 B/page, 1680 B/slot tail), \
             KDA state {}, {} sequences, {} of {} expert layers on the cards, prefill {} rows x {} units",
            placed.attention_summary(),
            placed.pool_tokens,
            inputs.kv_cache,
            inputs.kda_state.label(),
            inputs.shape.sequences,
            held,
            inputs.routed.len(),
            inputs.shape.prefill_rows,
            inputs.shape.waves
        ),
        format!("Ling-3.3-flash: activations in prefill {prefill}, in decode {decode}"),
    ];
    if options.decode_graphs {
        notes.push("Ling-3.3-flash: the memory of decode graphs and what the driver takes with them are not measured yet; the reserve is \
            Ling-3.2's, the driver's 20 MiB a card GLM-5.4's".into());
    }
    for card in &inputs.dense.cards {
        for note in &card.unstacked_pairs {
            notes.push(format!("Ling-3.3-flash dense stack fallback: {note}"));
        }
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
    if options.kv_tier.uses_spark() {
        let components = inputs.spark_kv_components()?;
        let unit_rows = (crate::families::ling33::cache::PAGE_ROWS
            * crate::families::ling33::cache::INDEX_RATIO) as u16;
        let spark_kv_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            inputs.sparks,
            unit_rows,
            &components,
            options.target_pool_tokens,
        )
        .with_context(|| {
            format!(
                "Ling-3.3-flash KV_TIER={} Spark vault admission refused",
                options.kv_tier.label()
            )
        })?;
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, &spark_kv_plan);
        notes.push(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, vaulted positional marks in HOST_CACHE_BYTES={:.2} GiB, other_bytes=0)",
            options.kv_tier.label(),
            spark_kv_plan.per_rank_arena_bytes as f64 / GIB,
            spark_kv_plan.cluster_arena_bytes as f64 / GIB,
            spark_kv_plan.complete_vault_tokens,
            spark_kv_plan.complete_native_units,
            spark_kv_plan.per_rank_registration_bytes,
            inputs.host_prefix.quota_bytes as f64 / GIB,
        ));
    }
    if inputs.sparks > 0 {
        let (ep, tp) = routed::ep_tp(inputs.sparks)?;
        notes.push(format!(
            "Sparks: {} of {} expert layers on {} ranks (EP{ep}xTP{tp}), widest {:.2} GiB; worlds {:?}",
            inputs.routed.len() - held,
            inputs.routed.len(),
            inputs.sparks,
            experts.widest as f64 / GIB,
            routed::SPARK_WORLDS
        ));
    }
    let pool_tokens = placed.pool_tokens;
    report.solver_placement = Some(placed);
    Ok(MemoryLayout { devices, pool_tokens, waste: Vec::new(), notes })
}
