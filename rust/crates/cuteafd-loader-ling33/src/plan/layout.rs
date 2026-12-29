//! `cuteafd plan --layout` for Ling-3.3-flash. Opens the exact same [`Launch`] and gathers the exact
//! same facts as the serving engine.
use super::ID;
use crate::families::ling33::{
    admission::{admit_by_route, admit_with_boundary, gather, name_the_way_out, plan_transfer, DraftFacts, ExpertSwapOptions, FactsRequest, TooSmall},
    cache::KdaState,
    catalog::{Catalog, Format},
    launch::{self, Bank, Launch, LaunchRequest},
    placement::Ling33Inputs,
    programs::Purpose,
    routed, routed_fp8,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::MemoryLayout;
use cuteafd_loader_plan::plan::fitq2::layout as fitq_layout;
use cuteafd_loader_placement::placement::{executor_modes::LING33, fitq2_admission::SparkCharge, Onboard, ResidentWeights};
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
    let without_drafter = options.ling33_drafter_snapshot.is_some()
        .then(|| (report.clone(), LayoutOptions { ling33_drafter_snapshot: None, ..options.clone() }));
    let planned = with_sparks(catalog, input, report, options, sparks, onboard).map_err(|error| name_the_way_out(error, ||
        without_drafter.is_some_and(|(mut report, mut options)| with_sparks(catalog, input, &mut report, &mut options, sparks, onboard).is_ok())));
    match planned {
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
    if options.expert_swap_boundary.is_enabled() {
        let mode = options.expert_swap_boundary;
        ensure!(
            catalog.format == Format::Fitq2,
            "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={mode} requires a FITQ 2.0 checkpoint"
        );
        ensure!(
            gpus == 1,
            "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={mode} requires 1 coordinator GPU (got {gpus})"
        );
        let routed_count = catalog.cfg.routed_layers().len();
        if let Onboard::Layers(p) = onboard {
            ensure!(
                p < routed_count,
                "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (RTX_EXPERT_LAYERS={p} pins all {routed_count})"
            );
        }
        ensure!(
            sparks > 0,
            "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={mode} requires active Sparks (1, 2, or 4 Sparks)"
        );
        ensure!(
            !mode.is_online() || options.ling33_drafter_snapshot.is_none(),
            "Ling-3.3-flash EXPERT_SWAP_BOUNDARY=on refuses speculative drafting until Step 4 \
             residency-independent combine preserves strict bitwise spec == decode invariance; \
             disable the drafter (--no-speculator / --speculator off) or use EXPERT_SWAP_BOUNDARY=static"
        );
    }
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
    fill(&launch, inputs, report, options, onboard)
}

fn fill(
    launch: &Launch,
    inputs: Ling33Inputs,
    report: &mut PlanReport,
    options: &LayoutOptions,
    onboard: Onboard,
) -> Result<MemoryLayout> {
    let run_admit = |inputs: Ling33Inputs| -> Result<(Ling33Inputs, crate::families::ling33::placement::Admitted)> {
        if options.expert_swap_boundary.is_enabled() {
            let swap = ExpertSwapOptions {
                boundary: options.expert_swap_boundary,
                ..Default::default()
            };
            let (inputs, admitted) =
                admit_with_boundary(launch, inputs, onboard, options.spark_reply_formats, &swap)?;
            let admitted = plan_transfer(launch, &inputs, admitted)?;
            Ok((inputs, admitted))
        } else {
            let admitted = admit_by_route(launch, &inputs, onboard, options.spark_reply_formats)?;
            Ok((inputs, admitted))
        }
    };
    let (mut inputs, mut admitted) = run_admit(inputs)?;
    let mut spark_kv_plan = if options.kv_tier.uses_spark() {
        let components = inputs.spark_kv_components()?;
        let unit_rows = (crate::families::ling33::cache::PAGE_ROWS
            * crate::families::ling33::cache::INDEX_RATIO) as u16;
        let initial_spark = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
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
            let (refined_inputs, refined_admitted) = run_admit(inputs)?;
            inputs = refined_inputs;
            admitted = refined_admitted;
            let refined_spark = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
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
    report.encoder = inputs.vision.as_ref().and_then(|v| v.admitted(&admitted.solved));
    report.exl3_decode = launch.decode_decision.clone();
    report.phase_ledger = Some(SolvedPhaseLedger::from(&admitted.solved));
    let effective_host_budget = inputs.effective_host_budget_bytes();
    report.host_budget_bytes = effective_host_budget;
    report.host_ledger = Some(crate::families::ling33::placement::host_ledger(
        &admitted.solved,
        effective_host_budget,
    )?);
    if let (Some(inventory), Some(bank)) = (&mut report.fitq2, launch.bank.fitq()) {
        inventory.expert_tile_order = Some(bank.tile_order);
        inventory.resident_accounting = Some(if let Some(cache) = &admitted.partial_expert_cache {
            launch.accounting_for(&cache.rtx_layers)?
        } else {
            launch.accounting(held)?
        });
    }

    let dense: u64 = inputs.dense.cards.iter().map(|c| c.arena.bytes() as u64).sum();
    let sparks = inputs.spark_experts.iter().map(|ranks| ranks.iter()
        .map(|rank| SparkCharge { experts: rank.experts, owners: rank.owners, runtime: rank.runtime, load: Ok(rank.load) }).collect()).collect::<Vec<_>>();
    let experts = routed_expert_bytes(
        fitq_layout::expert_bytes(held, &inputs.card_experts.arenas, &sparks)?,
        admitted
            .partial_expert_cache
            .as_ref()
            .map(|cache| cache.arena_layout.bytes() as u64),
        &inputs.spark_experts[held],
    )?;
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
        match launch.activations() {
            Some([(_, prefill), (_, decode)]) => {
                format!("Ling-3.3-flash: activations in prefill {prefill}, in decode {decode}")
            }
            None => "Ling-3.3-flash: official FP8 weights as stored, with 16-bit inputs".into(),
        },
    ];
    if let Some(note) = untested(launch.catalog.format, &inputs, held, report.encoder.as_ref(), options.decode_graphs) {
        notes.push(note);
    }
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
            experts.widest as f64 / GIB,
        ));
    }
    let pool_tokens = placed.pool_tokens;
    report.solver_placement = Some(placed);
    Ok(MemoryLayout { devices, pool_tokens, waste: Vec::new(), notes })
}

fn routed_expert_bytes(
    mut whole: fitq_layout::ExpertBytes,
    partial_arena_bytes: Option<u64>,
    spark_ranks: &[crate::families::ling33::launch::SparkCharge],
) -> Result<fitq_layout::ExpertBytes> {
    if let Some(arena_bytes) = partial_arena_bytes {
        let spark_total = spark_ranks
            .iter()
            .try_fold(0u64, |acc, rank| acc.checked_add(rank.experts))
            .context("routed expert byte total overflow")?;
        whole.total = arena_bytes
            .checked_add(spark_total)
            .context("routed expert byte total overflow")?;
    }
    Ok(whole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ling33::launch::SparkCharge;

    #[test]
    fn routed_expert_bytes_uses_unified_cache_total_for_spark_rank_share_and_guards_zero() -> Result<()> {
        let rank = |experts| SparkCharge { experts, ..Default::default() };
        let sparks = [rank(1000), rank(1000), rank(1000), rank(1000)];
        let whole = fitq_layout::ExpertBytes { total: 4000, widest: 1000 };

        // Whole-layer placement keeps the original total and share.
        let off = routed_expert_bytes(
            fitq_layout::ExpertBytes { total: whole.total, widest: whole.widest },
            None,
            &sparks,
        )?;
        assert_eq!(off.total, 4000);
        assert_eq!(off.spark_rank_share(), 1000.0 / 4000.0);

        // Paging adds unified RTX cache arena bytes to total and lowers spark_rank_share accordingly.
        let paged = routed_expert_bytes(
            fitq_layout::ExpertBytes { total: whole.total, widest: whole.widest },
            Some(1000),
            &sparks,
        )?;
        assert_eq!(paged.total, 5000);
        assert_eq!(paged.spark_rank_share(), 1000.0 / 5000.0);
        assert!(paged.spark_rank_share() < off.spark_rank_share());

        // Zero-total guard is preserved when both arena and Spark bytes are zero.
        let empty = routed_expert_bytes(
            fitq_layout::ExpertBytes { total: 0, widest: 0 },
            Some(0),
            &[],
        )?;
        assert_eq!(empty.total, 0);
        assert_eq!(empty.spark_rank_share(), 0.0);

        // Addition overflow fails closed.
        assert!(routed_expert_bytes(
            fitq_layout::ExpertBytes { total: 0, widest: 1 },
            Some(u64::MAX),
            &[rank(1)],
        )
        .is_err());
        Ok(())
    }
}
