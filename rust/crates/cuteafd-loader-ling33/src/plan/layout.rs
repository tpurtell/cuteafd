//! `cuteafd plan --layout` for Ling-3.3-flash. Opens the exact same [`Launch`] and gathers the exact
//! same facts as the serving engine.
use super::ID;
use crate::families::ling33::{
    admission::{admit_by_route, gather, Cards, DraftFacts, FactsRequest, MeasuredCard, TooSmall},
    cache::KdaState,
    catalog::{Catalog, Format},
    launch::{self, Bank, Launch, LaunchRequest},
    placement::{spark_location, Ling33Inputs},
    programs::Purpose,
    routed, routed_fp8,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
use cuteafd_loader_placement::placement::{executor_modes::LING33, Onboard, ResidentWeights};
use cuteafd_loader_plan::plan::layout::{
    planner_host_memory, requested_prefill_waves, resolve_prefill, unsupported_prefill,
    HostMemorySample, LayoutOptions,
};
use cuteafd_loader_plan::plan::{encoder::{EncoderKind, EncoderPlacement}, ExpertPlacement, PlanInput, PlanReport, SolvedPhaseLedger};
use std::sync::Arc;

const GIB: f64 = (1u64 << 30) as f64;

fn empty(note: String) -> MemoryLayout {
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![note] }
}

/// The official checkpoint has run in one layout, 2 RTX + 4 Sparks with `fp8` records: with 17, 19 and 20 expert layers on the cards, up
/// to 16 sequences, with and without the drafter, and with the image tower on a Spark (28 December 2026, docs/models/ling33.md). What lies
/// between those runs counts as run, and everything else is untested.
fn untested(format: Format, inputs: &Ling33Inputs, held: usize, encoder: Option<&EncoderPlacement>, graphs: bool) -> Option<String> {
    let fp8 = cuteafd_core::MlaKvLayout::Fp8;
    let ran = (inputs.shape.gpus, inputs.sparks) == (2, 4) && (17..=20).contains(&held) && inputs.shape.sequences <= 16
        && (inputs.kv_cache, inputs.kda_state) == (fp8, KdaState::F32) && inputs.draft.as_ref().is_none_or(|draft| draft.drafter.kv_cache == fp8)
        && !encoder.is_some_and(|tower| matches!(tower.kind, EncoderKind::Rtx { .. })) && !graphs;
    (format == Format::Fp8 && !ran).then(|| {
        format!("Ling-3.3-flash: the official FP8 checkpoint is untested on {} RTX and {} Spark(s) with these settings", inputs.shape.gpus, inputs.sparks)
    })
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
                    match catalog.format {
                        Format::Fitq2 => "Ling-3.3-flash FITQ 2.0 runs on 1 or 2 RTX cards with 0 (2bpw on 2x RTX), 1, 2, or 4 Sparks.",
                        Format::Fp8 => "The official Ling-3.3-flash checkpoint runs on 1 or 2 RTX cards with up to 8 Sparks.",
                    },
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
    Bank::check_sparks(catalog.format, sparks)?;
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

    let cards = match options.measured_cards(ID)? {
        Some(sampled) => Cards::Measured(
            sampled
                .iter()
                .map(|card| MeasuredCard {
                    physical: card.physical_bytes,
                    limit: card.logical_bytes,
                    free: card.free_bytes,
                    pending_code: card.pending_code(),
                })
                .collect(),
        ),
        None => Cards::Planned(options.rtx_bytes.clone()),
    };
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
    let admitted = admit_by_route(launch, inputs, onboard, options.spark_reply_formats)?;
    let placed = admitted.placement;
    let held = placed.onboard_layers;
    report.encoder = inputs.vision.as_ref().and_then(|v| v.admitted(&admitted.solved));
    report.exl3_decode = launch.decode_decision.clone();
    report.phase_ledger = Some(SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = inputs.host_prefix.quota_bytes;
    report.host_ledger = Some(crate::families::ling33::placement::host_ledger(
        &admitted.solved,
        inputs.host_prefix.quota_bytes,
    )?);
    if let (Some(inventory), Some(bank)) = (&mut report.fitq2, launch.bank.fitq()) {
        inventory.expert_tile_order = Some(bank.tile_order);
        inventory.resident_accounting = Some(launch.accounting(held)?);
    }

    let dense: u64 = inputs.dense.cards.iter().map(|c| c.arena.bytes() as u64).sum();
    let widest = inputs.spark_experts[held]
        .iter()
        .map(|c| c.experts)
        .max()
        .unwrap_or(0);
    let experts = if held > 0 {
        inputs
            .card_experts
            .arenas
            .iter()
            .map(|arenas| arenas[held - 1].bytes() as u64)
            .sum::<u64>()
    } else {
        0
    } + inputs.spark_experts[held].iter().map(|c| c.experts).sum::<u64>();
    report.bytes_by_owner.insert("dense weights on the cards".into(), dense);
    report.bytes_by_owner.insert("routed expert weights".into(), experts);
    report.spark_rank_share = if experts > 0 { widest as f64 / experts as f64 } else { 0.0 };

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
        match launch.activations() {
            Some([(_, prefill), (_, decode)]) => {
                format!("Ling-3.3-flash: activations in prefill {prefill}, in decode {decode}")
            }
            None => "Ling-3.3-flash: official FP8 weights as stored, with 16-bit inputs".into(),
        },
    ];
    if let Some(note) = untested(launch.catalog.format, inputs, held, report.encoder.as_ref(), options.decode_graphs) {
        notes.push(note);
    }
    if options.decode_graphs {
        notes.push("Ling-3.3-flash: the memory of decode graphs and what the driver takes with them are not measured yet; the reserve is \
            Ling-3.2's, the driver's 20 MiB a card GLM-5.4's".into());
    }
    for card in &inputs.dense.cards {
        for note in &card.unstacked_pairs {
            notes.push(format!("Ling-3.3-flash dense stack fallback: {note}"));
        }
    }
    let mut devices = Vec::new();
    for (gpu, items) in placed.items.iter().enumerate() {
        let mut items = items.clone();
        items.extend(cuteafd_loader_placement::placement::reserve::gpu_item(ID));
        notes.push(format!(
            "rtx{gpu}: dense weights {:.2} GiB",
            inputs.dense.cards[gpu].arena.bytes() as f64 / GIB
        ));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: inputs.budgets[gpu].physical_bytes.min(inputs.budgets[gpu].logical_bytes),
            worker_budget_bytes: 0,
            items,
            kv_tokens: placed.pool_tokens,
        });
    }
    for rank in 0..inputs.sparks {
        let capacity = options.spark_capacity(rank);
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: capacity,
            worker_budget_bytes: capacity,
            items: admitted.solved.items(spark_location(rank))?,
            kv_tokens: 0,
        });
    }
    if inputs.sparks > 0 {
        let (split, worlds) = match launch.catalog.format {
            Format::Fitq2 => {
                let (ep, tp) = routed::ep_tp(inputs.sparks)?;
                (format!("EP{ep}xTP{tp}"), routed::SPARK_WORLDS.to_vec())
            }
            Format::Fp8 => (format!("TP{}", inputs.sparks), (1..=routed_fp8::MAX_SPARKS).collect()),
        };
        notes.push(format!(
            "Sparks: {} of {} expert layers on {} ranks ({split}), widest {:.2} GiB; worlds {worlds:?}",
            inputs.routed.len() - held,
            inputs.routed.len(),
            inputs.sparks,
            widest as f64 / GIB,
        ));
    }
    let pool_tokens = placed.pool_tokens;
    report.solver_placement = Some(placed);
    Ok(MemoryLayout { devices, pool_tokens, waste: Vec::new(), notes })
}
