//! DeepSeek-V4.1-Flash (`deepseek_v41`) thin FITQ 2.0 expert-paging adapter (`#1579`):
//! default-off `EXPERT_SWAP_BOUNDARY=off|static|on` wired verbatim onto the shared
//! `cuteafd-core::expert_cache` and `cuteafd-loader-placement::placement::expert_cache`
//! infrastructure with exact `other_bytes == 0` admission and fail-closed guards.

use super::{
    admission::{self, AdmittedV41, HostFacts},
    dense_precision, fitq2_workspace, owner_workspace, owners,
};
use crate::serving_capacity::v41_routes::Step;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::{
        ExpertPrefillOnCard, ExpertSwapBoundary, SparkPoolMode,
        StartupFillBudget, StartupFillPlan, StartupLayerSpec, PRIORITY_TIER_STANDARD,
        V1_MAX_LOCAL_SLOTS_PER_LAYER,
    },
    remote_arena::{
        SparkEngramPlan, OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV,
        REMOTE_ARENA_STRIPE_BYTES,
    },
    unqualified_work::UnqualifiedWorkWarning,
    RouteStagingSize,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        plan_fitq2_static_startup_fill, rank_arena_layout, ExpertTileOrder, RoutedLayerStaging,
    },
    placement::{
        saved_use::StartOrder,
        expert_cache::{
            classify_partial_cache_shortfall, extract_online_expert_codes,
            fitq2_startup_layer_specs, is_capacity_shortfall, spark_expert_export_bytes,
            ExpertSwapOptions, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission,
            Fitq2PartialCacheCard, Fitq2SplitWorkSizing, OnlinePullPlanSizing, OnlinePullTopology,
            PartialCacheFallback,
        },
        fitq2_admission::rising,
        planner::{Phase, Refusal},
        Onboard, ResidentWeights,
    },
    plan::{
        checkpoint::CheckpointView,
        fitq_decode::RoutedPrograms,
        fitq_prefill::{self, Policy},
    },
    serving_capacity::WeightArenaLayout,
    OfficialV41Catalog,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub const V41_ROUTED_LAYERS: usize = 40;
pub const V41_EXPERTS: usize = 384;
pub const V41_TOPK: usize = 6;
pub const V41_HIDDEN: usize = 5120;
pub const V41_INTERMEDIATE: usize = 2304;
/// FP8 E4M3 UE8M0 K32 ingress row width for V4.1 FITQ 2.0 Spark requests (`5120 + 5120 / 32`).
pub const V41_FP8_K32_ROW_BYTES: u64 = (V41_HIDDEN + V41_HIDDEN / 32) as u64;

/// [`v41_expert_swap_unqualified_warning_for_gpus`] for one RTX.
pub fn v41_expert_swap_unqualified_warning(
    boundary: ExpertSwapBoundary,
    spark_ranks: usize,
    drafting: bool,
) -> Option<UnqualifiedWorkWarning> {
    v41_expert_swap_unqualified_warning_for_gpus(boundary, 1, spark_ranks, drafting)
}

/// Structured `[UNQUALIFIED_WORK]` warning for `EXPERT_SWAP_BOUNDARY != off` on DeepSeek-V4.1-Flash in a combination
/// that has not run.
///
/// `1×RTX + 3×Sparks` ran `static` and `on` with `dSpark` in `#1580` (2.60 bpw package): every kept row of a verify step had
/// the bits of serial decode on the expert map of that step. No start ran without a drafter, and none with two RTX.
pub fn v41_expert_swap_unqualified_warning_for_gpus(
    boundary: ExpertSwapBoundary,
    gpus: usize,
    spark_ranks: usize,
    drafting: bool,
) -> Option<UnqualifiedWorkWarning> {
    if !boundary.is_enabled() || (gpus == 1 && spark_ranks == 3 && drafting) {
        return None;
    }
    let suffix = if drafting { "+dspark" } else { "" };
    let detail = if gpus == 2 {
        if boundary.is_online() && drafting {
            "DeepSeek-V4.1-Flash 2x RTX EXPERT_SWAP_BOUNDARY=on + dSpark paired TP2 live step-boundary expert swapping is CPU/admission verified (#1750) and awaits live 2x RTX GPU fixed-snapshot R_t verify-vs-serial-decode qualification (#1756)"
        } else if boundary.is_online() {
            "DeepSeek-V4.1-Flash 2x RTX EXPERT_SWAP_BOUNDARY=on paired TP2 live step-boundary expert swapping is CPU/admission verified (#1750) and awaits live 2x RTX GPU qualification (#1756)"
        } else {
            "DeepSeek-V4.1-Flash 2x RTX EXPERT_SWAP_BOUNDARY=static paired TP2 expert paging is CPU/admission verified (#1750) and awaits live 2x RTX GPU qualification (#1756)"
        }
    } else {
        "DeepSeek-V4.1-Flash EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+3xSpark with dSpark only (#1580); this combination is unmeasured"
    };
    Some(UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        "deepseek_v41",
        format!("boundary={boundary}/{gpus}xRTX+{spark_ranks}xSpark{suffix}"),
        detail,
    ))
}

/// Fail-closed validation of `EXPERT_SWAP_BOUNDARY` for a DeepSeek-V4.1-Flash launch.
pub fn validate_v41_expert_swap(
    catalog: &OfficialV41Catalog,
    gpus: usize,
    decode_lanes: u8,
    spark_ranks: usize,
    onboard: Onboard,
    swap: &ExpertSwapOptions,
) -> Result<()> {
    let boundary = swap.boundary;
    if !boundary.is_enabled() {
        ensure!(
            swap.budget_bytes.is_none() && swap.ranking.is_none(),
            "expert static diagnostic overrides require EXPERT_SWAP_BOUNDARY=static or on"
        );
        ensure!(
            swap.prefill_on_card == ExpertPrefillOnCard::None,
            "deepseek_v41: EXPERT_PREFILL_ON_CARD={} requires EXPERT_SWAP_BOUNDARY=static or on",
            swap.prefill_on_card
        );
        return Ok(());
    }

    ensure!(
        swap.prefill_on_card == ExpertPrefillOnCard::None,
        "deepseek_v41: EXPERT_PREFILL_ON_CARD={} is not supported on DeepSeek-V4.1-Flash (leave EXPERT_PREFILL_ON_CARD=none)",
        swap.prefill_on_card
    );
    ensure!(
        catalog.fitq2().is_some(),
        "deepseek_v41: EXPERT_SWAP_BOUNDARY={boundary} requires a native FITQ 2.0 slot-ABI checkpoint (FP8, NVFP4, and MC EXL3 checkpoints are not supported)"
    );
    ensure!(
        matches!(gpus, 1 | 2),
        "deepseek_v41: EXPERT_SWAP_BOUNDARY={boundary} requires 1 or 2 coordinator GPUs (got {gpus})"
    );
    // Nested online steps are unreachable for V4.1 because `DECODE_LANES` is fixed to `1`
    // whenever `EXPERT_SWAP_BOUNDARY` is enabled (the nested-step guard in `driver.rs`
    // requires a prefill share, which V4.1 does not enable).
    ensure!(
        decode_lanes == 1,
        "deepseek_v41: EXPERT_SWAP_BOUNDARY={boundary} requires 1 decode lane (got decode_lanes={decode_lanes}); set DECODE_LANES=1 or leave DECODE_LANES unset/auto"
    );
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_ranks),
        "deepseek_v41: EXPERT_SWAP_BOUNDARY={boundary} requires 1..={} Spark peers (got {spark_ranks})",
        cuteafd_core::MAX_SPARK_WORLD
    );
    if let Onboard::Layers(count) = onboard {
        let total_layers = catalog.routed_experts().layers;
        ensure!(
            count < total_layers,
            "deepseek_v41: EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer (onboard_layers={count} pins all {total_layers} routed layers)"
        );
    }
    Ok(())
}

/// Canonical V4.1 FITQ 2.0 routed layer record prefixes (`layers.{l}.ffn` for `0..40`).
pub fn v41_routed_layer_prefixes() -> BTreeMap<usize, String> {
    (0..V41_ROUTED_LAYERS)
        .map(|layer| (layer, format!("layers.{layer}.ffn")))
        .collect()
}

/// Extra coordinator pinned host staging bytes required on GPU 0's single decode link when
/// masked Spark decode routes (`RouteStaging::with_masks`, `#1520` §5.4) are enabled.
pub fn v41_masked_spark_route_staging_delta(decode_rows: usize) -> Result<u64> {
    ensure!(decode_rows > 0, "masked Spark staging requires positive decode_rows");
    let rows = u64::try_from(decode_rows)?;
    let unmasked =
        RouteStagingSize::compute(rows, V41_TOPK as u64, V41_FP8_K32_ROW_BYTES, false)?;
    let masked =
        RouteStagingSize::compute(rows, V41_TOPK as u64, V41_FP8_K32_ROW_BYTES, true)?;
    masked
        .bytes
        .checked_sub(unmasked.bytes)
        .context("masked Spark staging smaller than unmasked")
}

/// Exact GPU 0 FITQ 2.0 local expert workspace requests for `pinned_layers` under partial
/// expert caching (`1` coordinator GPU, `1` decode lane):
/// - When `pinned_layers == 0`: ONLY the decode lane allocates `LocalExpertWave` at `decode_rows`
///   (prefill stays 100% on Sparks, so 0 prefill slots allocate local expert workspaces).
/// - When `pinned_layers > 0`: `slots` prefill slots at `prefill_rows` + `1` decode lane at
///   `decode_rows` (matching `LocalExpertWave` installed on every prefill slot and decode lane 0).
///
/// Returns `(card_workspace_summary [scratch, output], per_allocation_requests, rtx_a8)`.
#[allow(clippy::too_many_arguments)]
pub fn v41_fitq2_partial_workspace_requests(
    catalog: &OfficialV41Catalog,
    manifest: &Path,
    prefill_rows: u64,
    slots: usize,
    decode_rows: u64,
    pinned_layers: usize,
    prefill_policy: Policy,
    decode_plan: &owners::FitqDecode,
) -> Result<([u64; 2], Vec<u64>, bool)> {
    let slot_catalog = catalog
        .fitq2()
        .context("V4.1 partial workspace requires a FITQ 2.0 catalog")?;
    let routed_programs = RoutedPrograms {
        prefill: prefill_policy,
        decode: decode_plan.modes.routed,
        c6_decode: false,
    };
    let lane_requests = |rows: u64| -> Result<(u64, u64, Vec<u64>)> {
        let owners = fitq2_workspace(slot_catalog, manifest, rows, 1, routed_programs)?;
        let mut reqs: Vec<u64> = owners.into_iter().map(|(_, bytes)| bytes).collect();
        let bf16_output = rows
            .checked_mul(V41_HIDDEN as u64)
            .and_then(|v| v.checked_mul(2))
            .context("V4.1 FITQ local expert BF16 output overflow")?;
        let scratch = reqs
            .iter()
            .try_fold(0u64, |sum, &b| sum.checked_add(b))
            .context("V4.1 FITQ local expert scratch overflow")?;
        reqs.push(bf16_output);
        Ok((scratch, bf16_output, reqs))
    };
    let (decode_scratch, decode_out, decode_reqs) = lane_requests(decode_rows)?;
    let (mut total_scratch, mut total_out, mut all_reqs) = (decode_scratch, decode_out, Vec::new());
    if pinned_layers > 0 {
        ensure!(
            (1..=4).contains(&slots),
            "V4.1 partial cache expects 1..=4 prefill slots (got {slots})"
        );
        let (slot_scratch, slot_out, slot_reqs) = lane_requests(prefill_rows)?;
        for _ in 0..slots {
            total_scratch = total_scratch
                .checked_add(slot_scratch)
                .context("V4.1 FITQ slot scratch overflow")?;
            total_out = total_out
                .checked_add(slot_out)
                .context("V4.1 FITQ slot output overflow")?;
            all_reqs.extend_from_slice(&slot_reqs);
        }
    }
    all_reqs.extend_from_slice(&decode_reqs);
    let rtx_a8 = routed_programs.staging_policy() == Policy::Int8;
    Ok(([total_scratch, total_out], all_reqs, rtx_a8))
}

/// Exact per-GPU FITQ 2.0 local/TP2 expert workspace requests for `pinned_layers` under partial
/// expert caching across `gpus in {1, 2}` coordinator GPUs:
/// - `gpus == 1`: delegates verbatim to [`v41_fitq2_partial_workspace_requests`].
/// - `gpus == 2`:
///   - Prefill shared TP2 arena (`reserve_rows`, `prefill_rows`, `Step::Prefill`):
///     - When `pinned_layers == 0`: shared TP2 half + peer input/output planes ONLY (omits
///       prefill `OwnerPair` routed scratch since `EXPERT_PREFILL_ON_CARD=none`!).
///     - When `pinned_layers > 0`: full prefill TP2 arena (`OwnerPair` + shared + peer planes).
///   - Decode TP2 arena (`decode_lanes` = 1, `decode_rows`, `Step::Decode`):
///     - Full decode TP2 arena (`OwnerPair` + shared + peer planes) for both whole-pinned and
///       masked partial decode layers.
///
/// Returns `(card_workspace_summary [scratch, output], per_allocation_requests, rtx_a8)`.
#[allow(clippy::too_many_arguments)]
pub fn v41_fitq2_partial_workspace_requests_for_gpus(
    catalog: &OfficialV41Catalog,
    manifest: &Path,
    prefill_rows: u64,
    reserve_rows: u64,
    slots: usize,
    decode_rows: u64,
    decode_lanes: u8,
    pinned_layers: usize,
    gpus: usize,
    sms: u32,
    prefill: fitq_prefill::Request,
    decode_plan: &owners::FitqDecode,
) -> Result<([u64; 2], Vec<u64>, bool)> {
    ensure!(
        matches!(gpus, 1 | 2),
        "V4.1 partial workspace requires 1 or 2 coordinator GPUs (got {gpus})"
    );
    ensure!(
        decode_lanes == 1,
        "V4.1 partial workspace expects 1 decode lane (got {decode_lanes})"
    );
    if gpus == 1 {
        return v41_fitq2_partial_workspace_requests(
            catalog,
            manifest,
            prefill_rows,
            slots,
            decode_rows,
            pinned_layers,
            prefill.v41_fitq2_routed(),
            decode_plan,
        );
    }
    let slot_catalog = catalog
        .fitq2()
        .context("V4.1 TP2 partial workspace requires a FITQ 2.0 catalog")?;
    ensure!(
        prefill_rows > 0 && prefill_rows <= reserve_rows,
        "V4.1 TP2 partial workspace requires 0 < prefill_rows ({prefill_rows}) <= reserve_rows ({reserve_rows})"
    );
    let routed_programs = RoutedPrograms {
        prefill: prefill.v41_fitq2_routed(),
        decode: decode_plan.modes.routed,
        c6_decode: false,
    };
    let parent = manifest
        .parent()
        .context("program manifest has no parent")?;
    let fp8: serde_json::Value =
        serde_json::from_slice(&std::fs::read(parent.join("V41_FP8_AOT.json"))?)?;
    let programs = owners::NativePrograms::new(&fp8, sms)?
        .with_core(catalog.exl3_core(), false, decode_rows)?
        .with_prefill_precision(dense_precision(prefill))
        .with_fitq_decode(decode_plan.clone());

    let tp2_arena_requests = |rows: u64, reserve: u64, step: Step, include_routed: bool| -> Result<(u64, u64, Vec<u64>)> {
        let mut reqs = Vec::new();
        if include_routed {
            let owners = fitq2_workspace(slot_catalog, manifest, rows, 2, routed_programs)?;
            reqs.extend(owners.into_iter().map(|(_, bytes)| bytes));
            reqs.extend(owner_workspace(rows, V41_HIDDEN as u64, 1)?);
        }
        reqs.extend(programs.shared_half_workspace(reserve, rows, step)?);
        reqs.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(
                reserve
                    .checked_mul(10240)
                    .context("V4.1 TP2 peer values overflow")?,
            )?,
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(
                reserve
                    .checked_mul(5280)
                    .context("V4.1 TP2 peer wire overflow")?,
            )?,
            reserve
                .checked_mul(24)
                .context("V4.1 TP2 peer ids overflow")?,
            reserve
                .checked_mul(24)
                .context("V4.1 TP2 peer routing overflow")?,
        ]);
        let output = reserve
            .checked_mul(10240)
            .context("V4.1 TP2 output overflow")?;
        let scratch = reqs
            .iter()
            .try_fold(0u64, |sum, &b| sum.checked_add(b))
            .context("V4.1 TP2 scratch overflow")?;
        reqs.push(output);
        Ok((scratch, output, reqs))
    };

    let (prefill_scratch, prefill_out, prefill_reqs) =
        tp2_arena_requests(prefill_rows, reserve_rows, Step::Prefill, pinned_layers > 0)?;
    let (decode_scratch, decode_out, decode_reqs) =
        tp2_arena_requests(decode_rows, decode_rows, Step::Decode, true)?;
    let total_scratch = prefill_scratch
        .checked_add(decode_scratch)
        .context("V4.1 TP2 total scratch overflow")?;
    let total_out = prefill_out
        .checked_add(decode_out)
        .context("V4.1 TP2 total output overflow")?;
    let mut all_reqs = prefill_reqs;
    all_reqs.extend(decode_reqs);
    let rtx_a8 = routed_programs.staging_policy() == Policy::Int8;
    Ok(([total_scratch, total_out], all_reqs, rtx_a8))
}

/// Balanced `#1520` / `#1579` startup fill across DeepSeek-V4.1-Flash's non-pinned routed layers
/// on GPU 0 using uniform `PRIORITY_TIER_STANDARD` across all 40 layers (one rule across all
/// families) and reusing the shared `fitq2_startup_layer_specs`,
/// `plan_balanced_static_startup_fill`, and `plan_fitq2_static_startup_fill` infrastructure verbatim.
pub fn v41_plan_balanced_partial_fill(
    view: &CheckpointView,
    pinned_whole: &BTreeSet<usize>,
    budget: &StartupFillBudget,
    rtx_a8: bool,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
) -> Result<(
    StartupFillPlan,
    Vec<(usize, RoutedLayerStaging)>,
    Vec<StartupLayerSpec>,
)> {
    let (plan, mut staged_by_card, specs) = v41_plan_balanced_partial_fill_for_cards(
        view,
        pinned_whole,
        budget,
        rtx_a8,
        expert_order,
        1,
    )?;
    Ok((plan, staged_by_card.remove(0), specs))
}

/// Multi-card (`rtx_world in {1, 2}`) balanced startup fill across DeepSeek-V4.1-Flash's
/// non-pinned routed layers using one shared [`StartupFillPlan`] and paired per-card TP2 halves
/// with identical `(resident_bitset, descriptor_map)` on every card.
///
/// Explicitly supports arbitrary elastic KV-first / sidecar / `heads` budgets from `1` cached
/// layer (or sub-layer slice) up to all `40` layers. Admission also supplies the saved use.
pub fn v41_plan_balanced_partial_fill_for_cards(
    view: &CheckpointView,
    pinned_whole: &BTreeSet<usize>,
    budget: &StartupFillBudget,
    rtx_a8: bool,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
    rtx_world: usize,
) -> Result<(
    StartupFillPlan,
    Vec<Vec<(usize, RoutedLayerStaging)>>,
    Vec<StartupLayerSpec>,
)> {
    plan_partial_fill(view, pinned_whole, budget, rtx_a8, &StartOrder::from_ranking(expert_order), rtx_world)
}

fn plan_partial_fill(
    view: &CheckpointView,
    pinned_whole: &BTreeSet<usize>,
    budget: &StartupFillBudget,
    rtx_a8: bool,
    start: &StartOrder,
    rtx_world: usize,
) -> Result<(
    StartupFillPlan,
    Vec<Vec<(usize, RoutedLayerStaging)>>,
    Vec<StartupLayerSpec>,
)> {
    ensure!(
        matches!(rtx_world, 1 | 2),
        "V4.1 partial fill requires rtx_world 1 or 2 (got {rtx_world})"
    );
    let prefixes = v41_routed_layer_prefixes();
    let layer_entries: Vec<(usize, String, u8, bool)> = (0..V41_ROUTED_LAYERS)
        .map(|layer| {
            (
                layer,
                prefixes[&layer].clone(),
                PRIORITY_TIER_STANDARD,
                pinned_whole.contains(&layer),
            )
        })
        .collect();
    let specs = fitq2_startup_layer_specs(view, &layer_entries, rtx_world, 0)?;
    let fill_plan = start.plan_for_cards(&specs, budget, rtx_world)?;
    let mut staged_by_card = Vec::with_capacity(rtx_world);
    for rank in 0..rtx_world {
        let staged = plan_fitq2_static_startup_fill(
            view,
            &fill_plan,
            &prefixes,
            rtx_world,
            rank,
            rtx_a8,
            ExpertTileOrder::InputMajor,
        )?;
        staged_by_card.push(staged);
    }
    if rtx_world == 2 {
        ensure!(
            staged_by_card[0].len() == staged_by_card[1].len(),
            "V4.1 TP2 partial fill staged layer count mismatch ({} vs {})",
            staged_by_card[0].len(),
            staged_by_card[1].len()
        );
        for ((l0, s0), (l1, s1)) in staged_by_card[0].iter().zip(&staged_by_card[1]) {
            ensure!(
                l0 == l1
                    && s0.resident_bitset() == s1.resident_bitset()
                    && s0.descriptor_map == s1.descriptor_map
                    && s0.world == 2
                    && s1.world == 2
                    && s0.rank == 0
                    && s1.rank == 1,
                "V4.1 TP2 partial fill card 1 layer {l1} disagrees with card 0 layer {l0}"
            );
        }
    }
    Ok((fill_plan, staged_by_card, specs))
}

/// Unified `#1579` / `#1750` partial/online expert cache contract attached to [`admission::V41Recipe`]
/// (`None` in default `off` mode).
#[derive(Debug, Clone)]
pub struct V41PartialCacheContract {
    /// Whole-pinned leading routed layer prefix (`0..pinned_layers`, `< 40`).
    pub pinned_layers: usize,
    /// Per-card unified weight arena covering whole-pinned `0..pinned_layers` plus partial-cached
    /// remote layers (`len == gpus`; entries are `None` during a `P == 0` Pass 1b dry-run).
    pub arena_layouts: Vec<Option<WeightArenaLayout>>,
    /// Exact per-allocation per-GPU expert workspace requests (identical per card in TP2).
    pub workspace: Vec<u64>,
    /// Exact per-card split/bitset buffers (`OWNER_LANE_META`, `OWNER_SPLIT_WORK`).
    pub split: Fitq2SplitWorkSizing,
    /// Coordinator GPU owning the Spark decode link and `hot_plus_shared` accumulator
    /// (`0` on 1×RTX, `1` on 2×RTX).
    pub landing_gpu: u8,
    /// Step 3 online pull/export buffers (`None` in `static` mode or all-complete starts).
    pub online: Option<OnlinePullPlanSizing>,
    /// Extra pinned host staging bytes for masked decode Spark routes (`RouteStaging::with_masks`).
    pub masked_staging_delta: u64,
}

impl V41PartialCacheContract {
    pub fn arena_layout(&self, rank: usize) -> Option<&WeightArenaLayout> {
        self.arena_layouts.get(rank).and_then(Option::as_ref)
    }

    pub fn rtx_world(&self) -> usize {
        self.arena_layouts.len()
    }

    /// Total additional pinned coordinator host bytes introduced by this contract beyond Pass 1
    /// (`masked_staging_delta + lane_meta_stage + pull_words`).
    pub fn extra_pinned_host_bytes(&self) -> u64 {
        let online_host = self.online.as_ref().map_or(0, |o| {
            o.lane_meta_stage_bytes.saturating_add(o.pull_words_bytes)
        });
        self.masked_staging_delta.saturating_add(online_host)
    }

    /// Total Spark-side online export + registration bytes per rank (`0` in `static` mode or when
    /// online export was stripped by an all-complete start).
    pub fn spark_export_per_rank_bytes(&self) -> u64 {
        self.online.as_ref().map_or(0, |o| {
            o.spark_export_arena_bytes
                .saturating_add(o.spark_export_reg_bytes)
        })
    }
}

/// Final outcome of 2-pass V4.1 FITQ 2.0 expert-swap admission, shared verbatim between offline
/// `cuteafd plan` (`plan/layout/v41.rs`) and live startup (`v41_native_serve/admission.rs`).
pub struct V41ExpertSwapOutcome {
    pub admitted: AdmittedV41,
    pub host: HostFacts,
    pub spark_leftovers: Vec<u64>,
    pub partial_expert_cache: Option<Fitq2PartialCacheAdmission>,
    pub partial_cache_fallback: Option<PartialCacheFallback>,
}

/// Inputs for the shared 2-pass V4.1 FITQ 2.0 expert-swap admission driver (`1..=2` coordinator GPUs).
pub struct V41ExpertSwapContext<'a> {
    pub catalog: &'a OfficialV41Catalog,
    pub view: &'a CheckpointView,
    /// Number of coordinator RTX GPUs (`1` or `2`).
    pub gpus: usize,
    pub spark_ranks: usize,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    pub onboard: Onboard,
    pub onboard_minimum: usize,
    pub resident_weight_limit: u64,
    pub swap: &'a ExpertSwapOptions,
    /// Exact per-GPU workspace summary `[scratch, output]`, per-allocation requests, and `rtx_a8` for `P = 0`.
    pub zero_pinned_workspace: ([u64; 2], Vec<u64>, bool),
    /// Exact per-GPU workspace summary `[scratch, output]`, per-allocation requests, and `rtx_a8` for `P > 0`.
    pub positive_pinned_workspace: ([u64; 2], Vec<u64>, bool),
    /// Pre-computed Spark `(available, carveout)` capacity parts (may be empty if unavailable).
    pub spark_capacity_parts: &'a [(u64, u64)],
    pub prefill_waves: u64,
    pub spark_io_for_onboard: &'a dyn Fn(usize) -> Result<u64>,
    pub spark_vision_per_rank: &'a [u64],
}

/// Compute the exact smallest non-empty 2× RTX partial expert cache contract at `pinned_layers = 0`
/// (`zero_pinned_workspace + split(40) + masked_staging_delta + online pull/export when `on` +
/// smallest 1-expert balanced arena across both cards`) together with its exact
/// `StartupFillBudget.cache_bytes` floor (`min_fill_bytes`).
///
/// Charged ONLY on the `count == 0` option during Pass 1 so an automatic KV pool (`pool_tokens: None`)
/// never grows into the zero-layer workspace, split buffers, online pull areas / pre-pool repack
/// streams, or minimum partial cache before Pass 2 runs (preserving `other_bytes == 0` with exact
/// SM120 tail/page-table accounting).
///
/// Returns `Ok(None)` when an explicit diagnostic `swap.budget_bytes` cap is smaller than even one
/// expert on one layer.
pub fn v41_tp2_zero_partial_floor_contract(
    view: &CheckpointView,
    decode_rows: usize,
    spark_ranks: usize,
    zero_pinned_workspace: &[u64],
    rtx_a8: bool,
    swap: &ExpertSwapOptions,
) -> Result<Option<(V41PartialCacheContract, u64)>> {
    let prefixes = v41_routed_layer_prefixes();
    let layer_entries: Vec<(usize, String, u8, bool)> = (0..V41_ROUTED_LAYERS)
        .map(|layer| (layer, prefixes[&layer].clone(), PRIORITY_TIER_STANDARD, false))
        .collect();
    let specs = fitq2_startup_layer_specs(view, &layer_entries, 2, 0)?;
    let mut min_fill_bytes = u64::MAX;
    for layer in &specs {
        let lane_meta = cuteafd_core::expert_cache::lane_meta_table_bytes(layer.experts.len())
            .context("V4.1 TP2 zero-layer partial floor lane_meta overflow")?;
        for expert in &layer.experts {
            let slot_bytes = expert.projections.iter().try_fold(0u64, |acc, p| {
                acc.checked_add(p.slot_bytes)
                    .context("V4.1 TP2 zero-layer partial floor slot_bytes overflow")
            })?;
            let aligned_arena = layer
                .per_layer_fixed_bytes
                .checked_add(slot_bytes)
                .and_then(|v| v.checked_next_multiple_of(256))
                .context("V4.1 TP2 zero-layer partial floor arena overflow")?;
            let cost = aligned_arena
                .checked_add(layer.rotation_bytes)
                .and_then(|v| v.checked_add(lane_meta))
                .context("V4.1 TP2 zero-layer partial floor total overflow")?;
            min_fill_bytes = min_fill_bytes.min(cost);
        }
    }
    ensure!(
        min_fill_bytes < u64::MAX,
        "V4.1 FITQ 2.0 checkpoint has no routed experts for partial cache floor"
    );
    if swap.budget_bytes.is_some_and(|cap| cap < min_fill_bytes) {
        return Ok(None);
    }
    let min_budget = StartupFillBudget {
        boundary: swap.boundary,
        cache_bytes: min_fill_bytes,
        per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
        arena_alignment_bytes: 256,
        exec_workspace_bytes: 0,
        decode_lanes: 1,
        split_work_bytes: 0,
    };
    let (_, staged_by_card, _) = v41_plan_balanced_partial_fill_for_cards(
        view,
        &BTreeSet::new(),
        &min_budget,
        rtx_a8,
        swap.ranking.as_ref(),
        2,
    )?;
    ensure!(
        !staged_by_card[0].is_empty() && staged_by_card[0].len() == staged_by_card[1].len(),
        "V4.1 TP2 zero-layer partial floor failed to stage a non-empty expert slice at {min_fill_bytes} B"
    );
    let arena0 = rank_arena_layout(0, "fitq2", &rising(&staged_by_card[0]))?;
    let arena1 = rank_arena_layout(1, "fitq2", &rising(&staged_by_card[1]))?;
    let split = Fitq2SplitWorkSizing::compute(
        decode_rows,
        V41_HIDDEN,
        V41_TOPK,
        V41_EXPERTS,
        V41_ROUTED_LAYERS,
    )?;
    let masked_staging_delta = v41_masked_spark_route_staging_delta(decode_rows)?;
    let online = if swap.boundary.is_online() {
        Some(OnlinePullPlanSizing::compute_with_tp_for_cards(
            view,
            V41_HIDDEN,
            V41_INTERMEDIATE,
            V41_EXPERTS,
            true,
            OnlinePullTopology {
                rtx_world: 2,
                spark_world: spark_ranks,
                routed_tp: spark_ranks,
            },
            V41_ROUTED_LAYERS,
        )?)
    } else {
        None
    };
    Ok(Some((
        V41PartialCacheContract {
            pinned_layers: 0,
            arena_layouts: vec![Some(arena0), Some(arena1)],
            workspace: zero_pinned_workspace.to_vec(),
            split,
            landing_gpu: 1,
            online,
            masked_staging_delta,
        },
        min_fill_bytes,
    )))
}

/// Shared post-admission guard ensuring 2× RTX FITQ 2.0 retains either at least one whole-pinned
/// local layer or an admitted paired partial expert cache, emitting an accurate hint for both
/// `RTX_EXPERT_LAYERS=auto` and explicit `RTX_EXPERT_LAYERS=0`.
pub fn require_v41_tp2_local_or_partial(
    fitq2_core: bool,
    ranks: usize,
    onboard: Onboard,
    onboard_layers: usize,
    has_partial: bool,
    boundary: ExpertSwapBoundary,
    fallback: Option<&PartialCacheFallback>,
) -> Result<()> {
    if !fitq2_core || ranks != 2 || onboard_layers > 0 || has_partial {
        return Ok(());
    }
    if !boundary.is_enabled() {
        anyhow::bail!(
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::TP2_REQUIRES_LOCAL
        );
    }
    let detail = fallback.map_or_else(
        || "no partial expert cache was admitted".to_string(),
        |fb| match fb {
            PartialCacheFallback::AllLayersOnCards => "all routed layers already on cards".into(),
            PartialCacheFallback::CardVramShortfall { detail }
            | PartialCacheFallback::SparkCapacityShortfall { detail }
            | PartialCacheFallback::HostOrOtherShortfall { detail } => detail.clone(),
        },
    );
    match onboard {
        Onboard::Layers(0) => anyhow::bail!(
            "V4.1 FITQ TP2 FFN execution with RTX_EXPERT_LAYERS=0 and EXPERT_SWAP_BOUNDARY={boundary} \
             requires an admitted partial expert cache ({detail}). Set RTX_EXPERT_LAYERS=auto or >= 1, \
             free card/Spark memory, or use RTX_GPUS=1"
        ),
        _ => anyhow::bail!(
            "V4.1 FITQ TP2 FFN execution with EXPERT_SWAP_BOUNDARY={boundary} requires at least one \
             local routed layer or an admitted partial expert cache ({detail}). Free card/Spark memory, \
             set RTX_EXPERT_LAYERS=1 with EXPERT_SWAP_BOUNDARY=off, or use RTX_GPUS=1"
        ),
    }
}

/// Shared 2-pass V4.1 FITQ 2.0 expert-swap admission driver used verbatim by both `plan/layout/v41.rs`
/// and `v41_native_serve/admission.rs`.
///
/// Convenience wrapper without an explicit `off` (min 1 whole layer) fallback re-solver (for 1× RTX
/// or fixed-pool tests where Pass 1 never falls back to an unusable 0-layer 2× RTX state).
#[allow(clippy::too_many_arguments)]
pub fn admit_v41_with_expert_swap(
    ctx: &V41ExpertSwapContext<'_>,
    pass1_admitted: AdmittedV41,
    pass1_host: HostFacts,
    pass1_leftovers: Vec<u64>,
    prepare_host_for: impl FnMut(usize, &[u64], u64) -> Result<HostFacts>,
    solve_once: impl FnMut(
        &HostFacts,
        u64,
        usize,
        &V41PartialCacheContract,
    ) -> Result<AdmittedV41>,
) -> Result<V41ExpertSwapOutcome> {
    admit_v41_with_expert_swap_with_off_fallback(
        ctx,
        pass1_admitted,
        pass1_host,
        pass1_leftovers,
        prepare_host_for,
        solve_once,
        || {
            anyhow::bail!(
                "V4.1 2x RTX Onboard::Auto fallback landed at 0 local layers without an off min-1 re-solver"
            )
        },
    )
}

/// Full shared 2-pass V4.1 FITQ 2.0 expert-swap admission driver used verbatim by both
/// `plan/layout/v41.rs` and `v41_native_serve/admission.rs`.
///
/// - Pass 1 (`off`, plus the exact 2× RTX zero-layer partial floor on `count == 0`) is supplied by
///   the caller so `target_pool_tokens`, `ref_off_onboard_layers`, and `ref_off_arena_bytes` are
///   locked before Pass 2 begins.
/// - Pass 1b runs an exact zero-partial dry-run at `(pinned_p, target_pool_tokens)` (retrying
///   without online pull/export owners on shortfall solely to detect all-complete starts where
///   `253152d6ee` strips online owners anyway).
/// - Pass 2 converges balanced partial fill (uniform `PRIORITY_TIER_STANDARD` across all 40
///   routed layers) into a single unified per-card `WeightArenaLayout`, deducting exact
///   `spark_expert_export_bytes()` from Spark leftovers before `HostFacts` carves
///   `remote-arena/kv` and `remote-arena/engram`.
/// - On 2× RTX with `pinned_p == 0`, if the 0.5% slack shave drops `cache_budget` just below the
///   exact 1-expert floor that Pass 1 already proved fits, Pass 2 tries that exact floor once so
///   tight automatic-pool starts always admit cleanly with `other_bytes == 0`.
/// - Under `Onboard::Auto`, if fallback would still land at `0` whole layers with no partial cache
///   on 2× RTX, `solve_off_min1` re-solves cleanly in `off` mode with min `1` whole layer so
///   enabling paging never refuses an `Auto` configuration that `off` can start.
#[allow(clippy::too_many_arguments)]
pub fn admit_v41_with_expert_swap_with_off_fallback(
    ctx: &V41ExpertSwapContext<'_>,
    pass1_admitted: AdmittedV41,
    pass1_host: HostFacts,
    pass1_leftovers: Vec<u64>,
    mut prepare_host_for: impl FnMut(usize, &[u64], u64) -> Result<HostFacts>,
    mut solve_once: impl FnMut(
        &HostFacts,
        u64,
        usize,
        &V41PartialCacheContract,
    ) -> Result<AdmittedV41>,
    mut solve_off_min1: impl FnMut() -> Result<(AdmittedV41, HostFacts, Vec<u64>)>,
) -> Result<V41ExpertSwapOutcome> {
    let boundary = ctx.swap.boundary;
    if !boundary.is_enabled() {
        return Ok(V41ExpertSwapOutcome {
            admitted: pass1_admitted,
            host: pass1_host,
            spark_leftovers: pass1_leftovers,
            partial_expert_cache: None,
            partial_cache_fallback: None,
        });
    }

    ensure!(
        matches!(ctx.gpus, 1 | 2),
        "V4.1 expert swap admission requires 1 or 2 coordinator GPUs (got {})",
        ctx.gpus
    );
    let landing_gpu = u8::from(ctx.gpus == 2);
    let target_pool_tokens = pass1_admitted.placement.pool_tokens;
    let ref_off_onboard_layers = pass1_admitted.placement.onboard_layers;
    let ref_off_arena_bytes = if ctx.gpus == 2 {
        pass1_admitted
            .placement
            .tp2
            .as_ref()
            .map_or(0, |t| t.peak_bytes[0].saturating_add(t.peak_bytes[1]))
    } else {
        pass1_admitted
            .placement
            .expert_ranges
            .first()
            .map_or(0, |r| r.peak_bytes)
    };

    let mut fallback = |admitted: AdmittedV41,
                        host: HostFacts,
                        leftovers: Vec<u64>,
                        fb: PartialCacheFallback|
     -> Result<V41ExpertSwapOutcome> {
        if ctx.gpus == 2 && ctx.onboard == Onboard::Auto && admitted.placement.onboard_layers == 0 {
            let (off_admitted, off_host, off_leftovers) = solve_off_min1()?;
            return Ok(V41ExpertSwapOutcome {
                admitted: off_admitted,
                host: off_host,
                spark_leftovers: off_leftovers,
                partial_expert_cache: None,
                partial_cache_fallback: Some(fb),
            });
        }
        Ok(V41ExpertSwapOutcome {
            admitted,
            host,
            spark_leftovers: leftovers,
            partial_expert_cache: None,
            partial_cache_fallback: Some(fb),
        })
    };

    if ref_off_onboard_layers >= V41_ROUTED_LAYERS {
        return fallback(
            pass1_admitted,
            pass1_host,
            pass1_leftovers,
            PartialCacheFallback::AllLayersOnCards,
        );
    }

    let online_mode = boundary.is_online();
    let (export_arena, export_reg) = spark_expert_export_bytes()?;
    let full_export_per_rank = if online_mode {
        export_arena.saturating_add(export_reg)
    } else {
        0
    };

    let compute_checked_leftovers = |pinned_p: usize, export_per_rank: u64| -> Result<Vec<u64>> {
        if ctx.spark_capacity_parts.is_empty() {
            return Ok(Vec::new());
        }
        let spark_layers: Vec<usize> = admission::spark_expert_layers(ctx.catalog, pinned_p).collect();
        let spark_io_bytes = if spark_layers.is_empty() {
            0
        } else {
            (ctx.spark_io_for_onboard)(pinned_p)?
        };
        admission::v41_spark_leftover_bytes_checked_with_export(
            ctx.catalog,
            ctx.spark_capacity_parts,
            &spark_layers,
            ctx.prefill_waves,
            spark_io_bytes,
            ctx.spark_vision_per_rank,
            export_per_rank,
        )
    };

    let masked_staging_delta = v41_masked_spark_route_staging_delta(ctx.decode_rows)?;
    let off_spark_engram = pass1_host.spark_engram_active;
    let off_spark_host_cache = pass1_host.spark_host_cache_active;
    let off_spark_kv_granted = pass1_host
        .spark_remote_arena_plan
        .as_ref()
        .map_or(0, |plan| plan.kv.granted_cluster_bytes);

    let probe_extra_host_bytes = |pinned_p: usize, include_online: bool| -> Result<u64> {
        let remote_count = V41_ROUTED_LAYERS - pinned_p;
        if !include_online {
            return Ok(masked_staging_delta);
        }
        let online = OnlinePullPlanSizing::compute_with_tp_for_cards(
            ctx.view,
            V41_HIDDEN,
            V41_INTERMEDIATE,
            V41_EXPERTS,
            true,
            OnlinePullTopology {
                rtx_world: ctx.gpus,
                spark_world: ctx.spark_ranks,
                routed_tp: ctx.spark_ranks,
            },
            remote_count,
        )?;
        Ok(masked_staging_delta
            .saturating_add(online.lane_meta_stage_bytes)
            .saturating_add(online.pull_words_bytes))
    };

    // Prepare host facts and verify that everything `off` had placed on the Sparks (Engram under
    // `spark` or `auto`, and HostCache KV arena under `spark` or `auto` at its full `off` grant)
    // still fits on the Sparks. Any shortfall returns a typed Spark `Refusal::Capacity` so
    // `Onboard::Auto` raises `pinned_p` or admission falls back cleanly to Pass 1 (`off`) instead
    // of silently moving Engram/KV off Sparks or refusing a start that `off` accepted.
    let mut prepare_host_checked = |pinned_p: usize,
                                    leftovers: &[u64],
                                    extra_host_delta: u64|
     -> Result<HostFacts> {
        let host = prepare_host_for(pinned_p, leftovers, extra_host_delta)?;
        if off_spark_engram && !host.spark_engram_active {
            let (rank, required, available) = match host
                .spark_remote_arena_plan
                .as_ref()
                .map(|plan| &plan.engram)
            {
                Some(SparkEngramPlan::Insufficient {
                    rank,
                    required_bytes,
                    remaining_after_kv_bytes,
                }) => (*rank, *required_bytes, *remaining_after_kv_bytes),
                _ => {
                    let (rank, avail) = leftovers
                        .iter()
                        .copied()
                        .enumerate()
                        .min_by_key(|&(_, avail)| avail)
                        .unwrap_or((0, 0));
                    (rank, avail.saturating_add(1), avail)
                }
            };
            return Err(anyhow::Error::new(Refusal::Capacity {
                budget: format!("spark{rank}"),
                phase: Phase::Ready,
                required,
                available,
                owners: vec![OWNER_REMOTE_ARENA_ENGRAM.into()],
            })
            .context(format!(
                "prefix {pinned_p} leaves insufficient Spark RAM to preserve remote-arena/engram placed on Sparks in off mode ({})",
                host.engram_decision.reason
            )));
        }
        if off_spark_host_cache {
            let candidate_kv_granted = host
                .spark_remote_arena_plan
                .as_ref()
                .map_or(0, |plan| plan.kv.granted_cluster_bytes);
            if !host.spark_host_cache_active || candidate_kv_granted < off_spark_kv_granted {
                let (rank, available) = leftovers
                    .iter()
                    .copied()
                    .enumerate()
                    .min_by_key(|&(_, avail)| avail)
                    .unwrap_or((0, 0));
                let required = off_spark_kv_granted
                    .div_ceil(ctx.spark_ranks.max(1) as u64)
                    .max(REMOTE_ARENA_STRIPE_BYTES as u64)
                    .max(available.saturating_add(1));
                return Err(anyhow::Error::new(Refusal::Capacity {
                    budget: format!("spark{rank}"),
                    phase: Phase::Ready,
                    required,
                    available,
                    owners: vec![OWNER_REMOTE_ARENA_KV.into()],
                })
                .context(format!(
                    "prefix {pinned_p} leaves insufficient Spark RAM to preserve remote-arena/kv placed on Sparks in off mode (off granted {off_spark_kv_granted} B, candidate granted {candidate_kv_granted} B; {})",
                    host.host_cache_decision.reason
                )));
            }
        }
        Ok(host)
    };

    // Choose minimal whole-pinned prefix `pinned_p`: explicit `Onboard::Layers(p)` keeps `p`,
    // whereas `Onboard::Auto` selects the smallest `p >= onboard_minimum` whose remote suffix
    // `p..40` fits every Spark rank (including `export_per_rank` when `online_mode`) AND preserves
    // everything `off` placed on the Sparks (Engram + Spark KV arena), maximizing the card VRAM
    // available for balanced hot-expert caching across all remote layers.
    let pinned_p = match ctx.onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => {
            let mut chosen = None;
            let mut last_spark_err: Option<anyhow::Error> = None;
            let limit = ref_off_onboard_layers.min(V41_ROUTED_LAYERS - 1);
            for candidate in ctx.onboard_minimum..=limit {
                let fit = compute_checked_leftovers(candidate, full_export_per_rank).and_then(
                    |leftovers| {
                        let extra_delta = probe_extra_host_bytes(candidate, online_mode)?;
                        prepare_host_checked(candidate, &leftovers, extra_delta)
                    },
                );
                match fit {
                    Ok(_) => {
                        chosen = Some(candidate);
                        break;
                    }
                    Err(err) if is_capacity_shortfall(&err) => {
                        last_spark_err = Some(err);
                    }
                    Err(err) => return Err(err),
                }
            }
            match chosen {
                Some(p) => p,
                None => {
                    // Check if Sparks fit without online export (so all-complete starts can still succeed).
                    let mut chosen_no_export = None;
                    if online_mode {
                        for candidate in ctx.onboard_minimum..=limit {
                            let fit = compute_checked_leftovers(candidate, 0).and_then(
                                |leftovers| {
                                    let extra_delta = probe_extra_host_bytes(candidate, false)?;
                                    prepare_host_checked(candidate, &leftovers, extra_delta)
                                },
                            );
                            match fit {
                                Ok(_) => {
                                    chosen_no_export = Some(candidate);
                                    break;
                                }
                                Err(err) if is_capacity_shortfall(&err) => {}
                                Err(err) => return Err(err),
                            }
                        }
                    }
                    match chosen_no_export {
                        Some(p) => p,
                        None => {
                            let fb = last_spark_err
                                .as_ref()
                                .map(classify_partial_cache_shortfall)
                                .unwrap_or_else(|| PartialCacheFallback::SparkCapacityShortfall {
                                    detail: format!(
                                        "Sparks cannot fit remote layers {limit}..{V41_ROUTED_LAYERS}"
                                    ),
                                });
                            return fallback(pass1_admitted, pass1_host, pass1_leftovers, fb);
                        }
                    }
                }
            }
        }
    };

    let remote_count = V41_ROUTED_LAYERS - pinned_p;
    let (card_workspace, card_workspace_reqs, rtx_a8) = if pinned_p == 0 {
        ctx.zero_pinned_workspace.clone()
    } else {
        ctx.positive_pinned_workspace.clone()
    };
    let workspace_rows = if pinned_p == 0 {
        ctx.decode_rows
    } else {
        ctx.prefill_rows.max(ctx.decode_rows)
    };
    let split = Fitq2SplitWorkSizing::compute(
        ctx.decode_rows,
        V41_HIDDEN,
        V41_TOPK,
        V41_EXPERTS,
        remote_count,
    )?;

    // Stage whole-pinned leading layers `0..pinned_p` once per card (empty when `pinned_p == 0`).
    let mut whole_staged_by_card: Vec<Vec<(usize, RoutedLayerStaging)>> =
        Vec::with_capacity(ctx.gpus);
    let mut dry_arenas: Vec<Option<WeightArenaLayout>> = Vec::with_capacity(ctx.gpus);
    for rank in 0..ctx.gpus {
        let mut whole_staged = Vec::with_capacity(pinned_p);
        for layer in 0..pinned_p {
            let staged = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
                ctx.view,
                &format!("layers.{layer}.ffn"),
                ctx.gpus,
                rank,
                false,
                rtx_a8,
                ExpertTileOrder::InputMajor,
            )?;
            whole_staged.push((layer, staged));
        }
        let dry_arena = if whole_staged.is_empty() {
            None
        } else {
            Some(rank_arena_layout(
                i32::try_from(rank)?,
                "fitq2",
                &rising(&whole_staged),
            )?)
        };
        whole_staged_by_card.push(whole_staged);
        dry_arenas.push(dry_arena);
    }

    // Pass 1b: exact zero-partial dry-run at `(pinned_p, target_pool_tokens)` to measure true
    // per-card slack above the locked KV pool across `rtx0..rtx{gpus}`.
    let mut run_dry = |include_online: bool| -> Result<(
        Option<(AdmittedV41, Option<OnlinePullPlanSizing>)>,
        Option<PartialCacheFallback>,
    )> {
        let online_sizing = if include_online {
            Some(OnlinePullPlanSizing::compute_with_tp_for_cards(
                ctx.view,
                V41_HIDDEN,
                V41_INTERMEDIATE,
                V41_EXPERTS,
                true,
                OnlinePullTopology {
                    rtx_world: ctx.gpus,
                    spark_world: ctx.spark_ranks,
                    routed_tp: ctx.spark_ranks,
                },
                remote_count,
            )?)
        } else {
            None
        };
        let contract = V41PartialCacheContract {
            pinned_layers: pinned_p,
            arena_layouts: dry_arenas.clone(),
            workspace: card_workspace_reqs.clone(),
            split,
            landing_gpu,
            online: online_sizing,
            masked_staging_delta,
        };
        let leftovers = match compute_checked_leftovers(pinned_p, contract.spark_export_per_rank_bytes()) {
            Ok(leftovers) => leftovers,
            Err(err) if is_capacity_shortfall(&err) => {
                return Ok((None, Some(classify_partial_cache_shortfall(&err))));
            }
            Err(err) => return Err(err),
        };
        let dry_host =
            match prepare_host_checked(pinned_p, &leftovers, contract.extra_pinned_host_bytes()) {
                Ok(host) => host,
                Err(err) if is_capacity_shortfall(&err) => {
                    return Ok((None, Some(classify_partial_cache_shortfall(&err))));
                }
                Err(err) => return Err(err),
            };
        match solve_once(&dry_host, target_pool_tokens, pinned_p, &contract) {
            Ok(dry_admitted) => {
                if dry_admitted.placement.pool_tokens == target_pool_tokens {
                    Ok((Some((dry_admitted, online_sizing)), None))
                } else {
                    Ok((
                        None,
                        Some(PartialCacheFallback::CardVramShortfall {
                            detail: format!(
                                "partial cache dry-run pool {} < locked target pool {target_pool_tokens}",
                                dry_admitted.placement.pool_tokens
                            ),
                        }),
                    ))
                }
            }
            Err(err) if is_capacity_shortfall(&err) => {
                Ok((None, Some(classify_partial_cache_shortfall(&err))))
            }
            Err(err) => Err(err),
        }
    };

    let (mut selected_dry, primary_fallback) = run_dry(online_mode)?;
    let mut dry_omitted_online = false;
    if selected_dry.is_none() && online_mode {
        let (owner_free_dry, _) = run_dry(false)?;
        if owner_free_dry.is_some() {
            selected_dry = owner_free_dry;
            dry_omitted_online = true;
        }
    }

    let Some((dry_admitted, dry_online_sizing)) = selected_dry else {
        let reason = primary_fallback.unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
            detail: "partial expert cache dry-run did not fit".into(),
        });
        return fallback(pass1_admitted, pass1_host, pass1_leftovers, reason);
    };

    let rw_limit = (ctx.resident_weight_limit > 0 && ctx.resident_weight_limit < u64::MAX)
        .then_some(ResidentWeights(ctx.resident_weight_limit));
    let mut cache_budget =
        ctx.swap
            .partial_cache_budget_for_cards(&dry_admitted.solved, ctx.gpus, rw_limit);
    let pinned_set: BTreeSet<usize> = (0..pinned_p).collect();
    let min_floor_fill_bytes = if ctx.gpus == 2 && pinned_p == 0 {
        v41_tp2_zero_partial_floor_contract(
            ctx.view,
            ctx.decode_rows,
            ctx.spark_ranks,
            &card_workspace_reqs,
            rtx_a8,
            ctx.swap,
        )?
        .map(|(_, min_bytes)| min_bytes)
    } else {
        None
    };

    let routed: Vec<usize> = (0..V41_ROUTED_LAYERS).collect();
    let start = StartOrder::new(
        ctx.swap.ranking.as_ref(), ctx.swap.saved_use.as_ref(), ctx.view, &routed, V41_EXPERTS,
    );

    // Pass 2: converge balanced partial startup fill + exact unified per-card arena admission (`other_bytes == 0`).
    let mut last_shortfall: Option<PartialCacheFallback> = None;
    let mut tried_min_floor = false;
    let attempt_budget = |budget_bytes: u64,
                              last_shortfall: &mut Option<PartialCacheFallback>,
                              prepare_host_checked: &mut dyn FnMut(usize, &[u64], u64) -> Result<HostFacts>,
                              solve_once: &mut dyn FnMut(
                                  &HostFacts,
                                  u64,
                                  usize,
                                  &V41PartialCacheContract,
                              ) -> Result<AdmittedV41>|
     -> Result<Option<V41ExpertSwapOutcome>> {
        if budget_bytes == 0 {
            return Ok(None);
        }
        let fill_budget = StartupFillBudget {
            boundary,
            cache_bytes: budget_bytes,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let (plan, partial_staged_by_card, layer_specs) = plan_partial_fill(
            ctx.view,
            &pinned_set,
            &fill_budget,
            rtx_a8,
            &start,
            ctx.gpus,
        )?;
        if partial_staged_by_card[0].is_empty() {
            return Ok(None);
        }
        let partial_layer_ids: Vec<usize> =
            partial_staged_by_card[0].iter().map(|(id, _)| *id).collect();
        // Complete (`resident_experts.is_none()`) layers stay fixed on `skip_spark = true` and are
        // excluded from online swap tables; only genuinely partial-residency layers (`is_some()`)
        // enter online swapping (`253152d6ee`). All-complete starts strip online pull/export owners!
        let swappable_layer_ids: Vec<usize> = partial_staged_by_card[0]
            .iter()
            .filter_map(|(id, st)| st.resident_experts.is_some().then_some(*id))
            .collect();
        if dry_omitted_online && !swappable_layer_ids.is_empty() {
            *last_shortfall = Some(primary_fallback.clone().unwrap_or_else(|| {
                PartialCacheFallback::CardVramShortfall {
                    detail: "online expert cache pull/export owners did not fit".into(),
                }
            }));
            return Ok(None);
        }

        let active_online_sizing = if online_mode && !swappable_layer_ids.is_empty() {
            Some(OnlinePullPlanSizing::compute_with_tp_for_cards(
                ctx.view,
                V41_HIDDEN,
                V41_INTERMEDIATE,
                V41_EXPERTS,
                true,
                OnlinePullTopology {
                    rtx_world: ctx.gpus,
                    spark_world: ctx.spark_ranks,
                    routed_tp: ctx.spark_ranks,
                },
                swappable_layer_ids.len(),
            )?)
        } else {
            None
        };
        let _ = dry_online_sizing;

        let active_split = Fitq2SplitWorkSizing::compute(
            ctx.decode_rows,
            V41_HIDDEN,
            V41_TOPK,
            V41_EXPERTS,
            partial_layer_ids.len(),
        )?;

        let mut all_rtx_layers_by_card = Vec::with_capacity(ctx.gpus);
        let mut arena_layouts = Vec::with_capacity(ctx.gpus);
        for (rank, partial_staged) in partial_staged_by_card.into_iter().enumerate() {
            let mut rtx_layers = whole_staged_by_card[rank].clone();
            rtx_layers.extend(partial_staged);
            rtx_layers.sort_by_key(|(id, _)| *id);
            let arena_layout =
                rank_arena_layout(i32::try_from(rank)?, "fitq2", &rising(&rtx_layers))?;
            all_rtx_layers_by_card.push(rtx_layers);
            arena_layouts.push(arena_layout);
        }

        let contract = V41PartialCacheContract {
            pinned_layers: pinned_p,
            arena_layouts: arena_layouts.iter().cloned().map(Some).collect(),
            workspace: card_workspace_reqs.clone(),
            split: active_split,
            landing_gpu,
            online: active_online_sizing,
            masked_staging_delta,
        };
        let leftovers = match compute_checked_leftovers(pinned_p, contract.spark_export_per_rank_bytes()) {
            Ok(leftovers) => leftovers,
            Err(err) if is_capacity_shortfall(&err) => {
                *last_shortfall = Some(classify_partial_cache_shortfall(&err));
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let host =
            match prepare_host_checked(pinned_p, &leftovers, contract.extra_pinned_host_bytes()) {
                Ok(host) => host,
                Err(err) if is_capacity_shortfall(&err) => {
                    *last_shortfall = Some(classify_partial_cache_shortfall(&err));
                    return Ok(None);
                }
                Err(err) => return Err(err),
            };
        match solve_once(&host, target_pool_tokens, pinned_p, &contract) {
            Ok(admitted) if admitted.placement.pool_tokens == target_pool_tokens => {
                let online = active_online_sizing.map(|sizing| Fitq2OnlineCacheAdmission {
                    sizing,
                    expert_codes: extract_online_expert_codes(&layer_specs, &swappable_layer_ids),
                    start: start.clone(),
                });
                let mut layers_iter = all_rtx_layers_by_card.into_iter();
                let mut arenas_iter = arena_layouts.into_iter();
                let rtx_layers = layers_iter.next().expect("card 0 rtx_layers");
                let arena_layout = arenas_iter.next().expect("card 0 arena_layout");
                let card1 = layers_iter
                    .next()
                    .zip(arenas_iter.next())
                    .map(|(rtx_layers, arena_layout)| Fitq2PartialCacheCard {
                        rtx_layers,
                        arena_layout,
                    });
                let cache = Fitq2PartialCacheAdmission {
                    plan,
                    rtx_layers,
                    partial_layer_ids,
                    arena_layout,
                    card1,
                    spark_pool_mode: SparkPoolMode::Complete,
                    workspace_rows,
                    card_workspace,
                    card_scratch: card_workspace_reqs.clone(),
                    split: active_split,
                    online,
                    saved_use: start.saved().cloned(),
                    reference_off_onboard_layers: ref_off_onboard_layers,
                    reference_off_arena_bytes: ref_off_arena_bytes,
                };
                ensure!(
                    cache.rtx_world() == ctx.gpus,
                    "V4.1 partial expert cache rtx_world ({}) != admitted coordinator GPUs ({})",
                    cache.rtx_world(),
                    ctx.gpus
                );
                Ok(Some(V41ExpertSwapOutcome {
                    admitted,
                    host,
                    spark_leftovers: leftovers,
                    partial_expert_cache: Some(cache),
                    partial_cache_fallback: None,
                }))
            }
            Ok(admitted) => {
                *last_shortfall = Some(PartialCacheFallback::CardVramShortfall {
                    detail: format!(
                        "partial cache pool {} < locked target pool {target_pool_tokens}",
                        admitted.placement.pool_tokens
                    ),
                });
                Ok(None)
            }
            Err(err) if is_capacity_shortfall(&err) => {
                *last_shortfall = Some(classify_partial_cache_shortfall(&err));
                Ok(None)
            }
            Err(err) => Err(err),
        }
    };

    for _attempt in 0..6 {
        if cache_budget == 0 {
            break;
        }
        if min_floor_fill_bytes.is_some_and(|min_b| cache_budget == min_b) {
            tried_min_floor = true;
        }
        if let Some(admitted_outcome) = attempt_budget(
            cache_budget,
            &mut last_shortfall,
            &mut prepare_host_checked,
            &mut solve_once,
        )? {
            return Ok(admitted_outcome);
        }
        if dry_omitted_online && last_shortfall.is_some() {
            break;
        }
        if last_shortfall.is_none() {
            // `cache_budget` could not stage even 1 expert; no point shrinking further.
            break;
        }
        cache_budget = cache_budget.saturating_mul(96) / 100;
    }

    // On tight 2× RTX automatic-pool starts (`pinned_p == 0`), the 0.5% slack shave or a 4% retry
    // step can dip just below the exact 1-expert floor that Pass 1 already proved fits at
    // `target_pool_tokens`. Try that exact floor once through `solve_once` before falling back.
    if !tried_min_floor {
        if let Some(min_bytes) = min_floor_fill_bytes {
            if let Some(admitted_outcome) = attempt_budget(
                min_bytes,
                &mut last_shortfall,
                &mut prepare_host_checked,
                &mut solve_once,
            )? {
                return Ok(admitted_outcome);
            }
        }
    }

    let fb = last_shortfall.unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
        detail: "insufficient card VRAM for any partial expert cache slice".into(),
    });
    fallback(pass1_admitted, pass1_host, pass1_leftovers, fb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::families::deepseek_v41::admission::{
        self, HostFacts, Owner, ProductionInput, V41SparkLinks,
    };
    use cuteafd_core::{
        expert_cache::{
            OWNER_LANE_META, OWNER_LANE_META_STAGE, OWNER_PULL_AREA, OWNER_PULL_WORDS,
            OWNER_SPLIT_WORK,
        },
        memory_layout::Category,
        remote_arena::{
            EngramPlacementMode, HostCachePlacementMode, OWNER_REMOTE_ARENA_EXPERT_EXPORT,
            OWNER_REMOTE_ARENA_REGISTRATION,
        },
    };
    use cuteafd_loader_placement::placement::{
        expert_cache::{
            is_spark_capacity_shortfall, load_expert_static_ranking, partial_cache_note,
        },
        planner::{Device, Domain, Location, Operation, PrefillShape, Refusal},
        Bytes2, ExpertCost, PoolFacts, prepare_pool,
    };
    use std::sync::OnceLock;

    struct SyntheticV41Fitq2 {
        _dir: tempfile::TempDir,
        config: serde_json::Value,
        catalog: OfficialV41Catalog,
    }

    fn synthetic_v41_fitq2() -> &'static SyntheticV41Fitq2 {
        static FIXTURE: OnceLock<SyntheticV41Fitq2> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            use cuteafd_loader_io::formats::fitq2::fixture::{
                generate_sparse_checkpoint, FixtureLinearSpec,
            };
            use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::{
                open_routed_catalog, routed_view,
            };

            let dir = tempfile::tempdir().expect("tempdir");
            let mut signs = Vec::<(String, usize, i64, usize)>::with_capacity(
                V41_ROUTED_LAYERS * (1 + V41_EXPERTS),
            );
            let mut linears =
                Vec::<FixtureLinearSpec>::with_capacity(V41_ROUTED_LAYERS * V41_EXPERTS * 2);
            for layer in 0..V41_ROUTED_LAYERS {
                let in_sign = format!("L{layer}.in.ffn");
                signs.push((in_sign.clone(), V41_HIDDEN, layer as i64, 0));
                for expert in 0..V41_EXPERTS {
                    let down_sign = format!("L{layer}.in.e{expert}.down");
                    signs.push((down_sign.clone(), V41_INTERMEDIATE, layer as i64, 0));
                    // Mix fq2 and fq2p5 (both in SlotClass::M) to exercise heterogeneous per-expert
                    // byte sizes under balanced fill and online swap tables.
                    let code = if (layer + expert) % 2 == 0 {
                        "fq2"
                    } else {
                        "fq2p5"
                    };
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.ffn.experts.{expert}.gate_up"),
                        layer: layer as i64,
                        role: "expert".into(),
                        shape: [V41_INTERMEDIATE * 2, V41_HIDDEN],
                        code: code.into(),
                        sign_in: in_sign.clone(),
                        shard: 0,
                    });
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.ffn.experts.{expert}.down"),
                        layer: layer as i64,
                        role: "expert".into(),
                        shape: [V41_HIDDEN, V41_INTERMEDIATE],
                        code: code.into(),
                        sign_in: down_sign,
                        shard: 0,
                    });
                }
            }
            let sign_refs: Vec<(&str, usize, i64, usize)> = signs
                .iter()
                .map(|(name, n, layer, shard)| (name.as_str(), *n, *layer, *shard))
                .collect();
            generate_sparse_checkpoint(
                dir.path(),
                1,
                V41_ROUTED_LAYERS,
                Some(Some(128)),
                &sign_refs,
                &linears,
                &[],
            );

            let mut config: serde_json::Value = serde_json::from_str(include_str!(
                "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
            ))
            .expect("official v41 config");
            config["quantization_config"] = serde_json::json!({
                "quant_method": "fitq",
                "format_version": 2,
                "version": "2.0.3",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            });
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_vec(&config).expect("serialize v41 fitq2 config"),
            )
            .expect("write v41 fitq2 config");

            let view = routed_view(dir.path()).expect("open synthetic V4.1 FITQ 2.0 routed_view");
            let catalog = open_routed_catalog(view).expect("open synthetic V4.1 FITQ 2.0 catalog");
            assert!(catalog.fitq2().is_some());
            SyntheticV41Fitq2 {
                _dir: dir,
                config,
                catalog,
            }
        })
    }

    #[test]
    fn expert_paging_warns_except_on_three_sparks_with_a_drafter() {
        for sparks in 1..=8 {
            for drafting in [false, true] {
                assert!(v41_expert_swap_unqualified_warning(ExpertSwapBoundary::Off, sparks, drafting).is_none());
                for (boundary, name) in [(ExpertSwapBoundary::Static, "static"), (ExpertSwapBoundary::On, "on")] {
                    let warning = v41_expert_swap_unqualified_warning(boundary, sparks, drafting);
                    assert_eq!(warning.is_none(), (sparks, drafting) == (3, true), "{name}, {sparks} Sparks, drafting: {drafting}");
                    let Some(warning) = warning else { continue };
                    assert_eq!((warning.area, warning.family), ("expert_swap_boundary", "deepseek_v41"));
                    assert_eq!(warning.cell, format!("boundary={name}/1xRTX+{sparks}xSpark{}", if drafting { "+dspark" } else { "" }));
                }
            }
        }
    }

    #[test]
    fn validate_v41_expert_swap_fail_closed_matrix() -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let fp8_dir = tempfile::tempdir()?;
        crate::plan::testing::write_v41_snapshot(fp8_dir.path());
        let fp8_catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(
            fp8_dir.path(),
            crate::FAMILIES,
        )?;
        assert!(fp8_catalog.fitq2().is_none());

        // Off succeeds on both FITQ2 and non-FITQ2 with no overrides.
        let off = ExpertSwapOptions::default();
        validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Auto, &off)?;
        validate_v41_expert_swap(&fp8_catalog, 2, 2, 4, Onboard::Layers(40), &off)?;

        // Off + diagnostic overrides or prefill_on_card fails closed.
        let off_budget = ExpertSwapOptions {
            budget_bytes: Some(1 << 30),
            ..Default::default()
        };
        assert!(validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Auto, &off_budget).is_err());
        let off_ranking = ExpertSwapOptions {
            ranking: Some(BTreeMap::from([(0, vec![0, 1])])),
            ..Default::default()
        };
        assert!(validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Auto, &off_ranking).is_err());
        let off_prefill = ExpertSwapOptions {
            prefill_on_card: ExpertPrefillOnCard::All,
            ..Default::default()
        };
        assert!(validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Auto, &off_prefill).is_err());

        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let swap = ExpertSwapOptions {
                boundary,
                ..Default::default()
            };
            // Valid single-RTX + 1..=8 Sparks + 1 decode lane + non-all-pinned cells pass.
            validate_v41_expert_swap(&fitq.catalog, 1, 1, 1, Onboard::Auto, &swap)?;
            validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Layers(0), &swap)?;
            validate_v41_expert_swap(&fitq.catalog, 1, 1, 8, Onboard::Layers(39), &swap)?;

            // Non-FITQ2 checkpoint refuses.
            let err = validate_v41_expert_swap(&fp8_catalog, 1, 1, 4, Onboard::Auto, &swap)
                .unwrap_err()
                .to_string();
            assert!(err.contains("FITQ 2.0"), "{err}");

            // TP2 (gpus == 2): both `static` and `on` are admitted.
            validate_v41_expert_swap(&fitq.catalog, 2, 1, 4, Onboard::Auto, &swap)?;
            validate_v41_expert_swap(&fitq.catalog, 2, 1, 6, Onboard::Layers(0), &swap)?;
            validate_v41_expert_swap(&fitq.catalog, 2, 1, 4, Onboard::Layers(20), &swap)?;
            assert!(validate_v41_expert_swap(&fitq.catalog, 2, 1, 4, Onboard::Layers(40), &swap).is_err());
            assert!(validate_v41_expert_swap(&fitq.catalog, 2, 2, 4, Onboard::Auto, &swap).is_err());
            assert!(validate_v41_expert_swap(&fp8_catalog, 2, 1, 4, Onboard::Auto, &swap).is_err());
            // gpus == 0 or > 2 refuses.
            for bad_gpus in [0usize, 3] {
                let err = validate_v41_expert_swap(&fitq.catalog, bad_gpus, 1, 4, Onboard::Auto, &swap)
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("coordinator GPU"), "{err}");
            }

            // decode_lanes != 1 refuses.
            let err = validate_v41_expert_swap(&fitq.catalog, 1, 2, 4, Onboard::Auto, &swap)
                .unwrap_err()
                .to_string();
            assert!(err.contains("1 decode lane"), "{err}");

            // 0 Sparks or > 8 Sparks refuses.
            for bad_sparks in [0usize, 9] {
                let err = validate_v41_expert_swap(
                    &fitq.catalog,
                    1,
                    1,
                    bad_sparks,
                    Onboard::Auto,
                    &swap,
                )
                .unwrap_err()
                .to_string();
                assert!(err.contains("Spark peers"), "{err}");
            }

            // All-pinned (onboard_layers == 40) refuses.
            let err = validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Layers(40), &swap)
                .unwrap_err()
                .to_string();
            assert!(err.contains("onboard_layers=40"), "{err}");

            // EXPERT_PREFILL_ON_CARD=all refuses on V4.1.
            let bad_prefill = ExpertSwapOptions {
                boundary,
                prefill_on_card: ExpertPrefillOnCard::All,
                ..Default::default()
            };
            let err = validate_v41_expert_swap(&fitq.catalog, 1, 1, 4, Onboard::Auto, &bad_prefill)
                .unwrap_err()
                .to_string();
            assert!(err.contains("EXPERT_PREFILL_ON_CARD"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn v41_masked_spark_route_staging_delta_matches_fp8_k32_and_rejects_zero() -> Result<()> {
        assert!(v41_masked_spark_route_staging_delta(0).is_err());
        assert_eq!(V41_FP8_K32_ROW_BYTES, 5280);
        for decode_rows in [1usize, 64, 128] {
            let delta = v41_masked_spark_route_staging_delta(decode_rows)?;
            let unmasked =
                RouteStagingSize::compute(decode_rows as u64, V41_TOPK as u64, 5280, false)?;
            let masked =
                RouteStagingSize::compute(decode_rows as u64, V41_TOPK as u64, 5280, true)?;
            assert_eq!(delta, masked.bytes - unmasked.bytes);
            assert!(delta > 0);
        }
        Ok(())
    }

    #[test]
    fn v41_load_expert_static_ranking_rejects_duplicate_and_alias_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let write_and_load = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, body).expect("write json");
            load_expert_static_ranking(&path)
        };
        // Exact duplicate key fails closed.
        assert!(write_and_load("dup.json", r#"{"0":[1,2],"0":[3,4]}"#).is_err());
        // Numeric alias key ("1" and "01") fails closed.
        assert!(write_and_load("alias.json", r#"{"1":[1,2],"01":[3,4]}"#).is_err());
        // Non-numeric key fails closed.
        assert!(write_and_load("badkey.json", r#"{"layer0":[1,2]}"#).is_err());
        // Valid ranking loads cleanly.
        let ok = write_and_load("ok.json", r#"{"0":[10,5,0],"20":[3,2,1]}"#)?;
        assert_eq!(ok[&0], vec![10, 5, 0]);
        assert_eq!(ok[&20], vec![3, 2, 1]);
        Ok(())
    }

    #[test]
    fn v41_spark_leftover_deducts_online_export_from_available_only_and_carves_remote_arena_cleanly(
    ) -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let all_layers: Vec<usize> = (0..V41_ROUTED_LAYERS).collect();
        let (export_arena, export_reg) = spark_expert_export_bytes()?;
        let export_per_rank = export_arena + export_reg;
        assert!(export_per_rank > 0);

        let avail = 120u64 << 30;
        let carveout = 2_143_289_344u64;
        let io = 512u64 << 20;
        let parts = [(avail, carveout); 4];

        let baseline =
            admission::v41_spark_leftover_bytes(&fitq.catalog, &parts, &all_layers, 3, io, &[])?;
        let with_export = admission::v41_spark_leftover_bytes_with_export(
            &fitq.catalog,
            &parts,
            &all_layers,
            3,
            io,
            &[],
            export_per_rank,
        )?;
        let checked = admission::v41_spark_leftover_bytes_checked_with_export(
            &fitq.catalog,
            &parts,
            &all_layers,
            3,
            io,
            &[],
            export_per_rank,
        )?;
        assert_eq!(with_export, checked);
        for rank in 0..4 {
            // Deducted strictly from available_bytes, never touching carveout credit.
            assert_eq!(baseline[rank] - with_export[rank], export_per_rank);
        }

        // Exact Spark shortfall boundary: baseline fits with `export_per_rank - 1 MiB` left over,
        // so adding `export_per_rank` trips a typed Spark Capacity refusal (`is_spark_capacity_shortfall`).
        let tight_avail = avail - baseline[0] + export_per_rank - (1 << 20);
        let tight_parts = [(tight_avail, carveout); 4];
        let baseline_tight = admission::v41_spark_leftover_bytes_checked_with_export(
            &fitq.catalog,
            &tight_parts,
            &all_layers,
            3,
            io,
            &[],
            0,
        )?;
        assert_eq!(baseline_tight[0], export_per_rank - (1 << 20));
        let err = admission::v41_spark_leftover_bytes_checked_with_export(
            &fitq.catalog,
            &tight_parts,
            &all_layers,
            3,
            io,
            &[],
            export_per_rank,
        )
        .unwrap_err();
        assert!(is_capacity_shortfall(&err), "{err:#}");
        assert!(is_spark_capacity_shortfall(&err), "{err:#}");

        // Verify deducted leftovers feed cleanly into V4.1 Engram + HostCache RemoteArena carving
        // without exceeding remaining Spark RAM.
        let r0 = cuteafd_core::ENGRAM_ROWS[0];
        let r1 = cuteafd_core::ENGRAM_ROWS[1];
        let headers = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r0 as usize, 256],
                byte_offset: 0,
                byte_length: r0 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r0 as usize],
                byte_offset: 0,
                byte_length: r0 * 2,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r1 as usize, 256],
                byte_offset: 0,
                byte_length: r1 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r1 as usize],
                byte_offset: 0,
                byte_length: r1 * 2,
            },
        ];
        let header_refs: Vec<_> = headers.iter().collect();
        let row_bytes = admission::engram_row_bytes_from_headers(&header_refs)?;
        let (commit, reason) =
            admission::evaluate_spark_engram_candidate(EngramPlacementMode::Auto, row_bytes, false, 4);
        let host_facts = HostFacts::prepare_with_spark_plan(
            &fitq.config,
            &header_refs,
            None,
            PrefillShape { rows: 2752, waves: 3 },
            V41SparkLinks {
                active: true,
                decode_lanes: 1,
                decode_rows: 64,
                bf16: false,
            },
            1,
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            4,
            131_072,
            16,
            false,
            None,
            true,
            256 << 20,
            (180u64 << 30, 140u64 << 30),
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
            None,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&with_export),
            commit.as_ref(),
            reason.as_deref(),
        )?;
        let plan = host_facts
            .spark_remote_arena_plan
            .as_ref()
            .expect("Spark RemoteArena plan");
        assert!(plan.engram_granted(), "Engram should still fit in remaining Spark RAM");
        let total_per_rank_granted: u64 = plan
            .two_phase_grants()
            .iter()
            .map(|g| g.bytes as u64)
            .sum();
        assert!(
            total_per_rank_granted <= with_export[0],
            "RemoteArena KV + Engram ({total_per_rank_granted}) exceeded post-export leftover ({})",
            with_export[0]
        );
        assert!(
            plan.per_rank_remaining_bytes[0] <= with_export[0],
            "remaining bytes ({}) must not exceed post-export leftover ({})",
            plan.per_rank_remaining_bytes[0],
            with_export[0]
        );
        Ok(())
    }

    #[test]
    fn v41_balanced_partial_fill_uses_uniform_standard_priority_across_all_40_layers() -> Result<()>
    {
        let fitq = synthetic_v41_fitq2();
        let view = fitq.catalog.selected_view().expect("selected_view");
        let prefixes = v41_routed_layer_prefixes();
        assert_eq!(prefixes.len(), V41_ROUTED_LAYERS);
        assert_eq!(prefixes[&0], "layers.0.ffn");
        assert_eq!(prefixes[&39], "layers.39.ffn");

        // Uniform `PRIORITY_TIER_STANDARD` across all 40 layers: balanced round-robin fill
        // distributes resident experts evenly across all unpinned layers (no encoder bias).
        let tight = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 2u64 << 30,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let (plan, staged, specs) =
            v41_plan_balanced_partial_fill(view, &BTreeSet::new(), &tight, false, None)?;
        assert_eq!(specs.len(), V41_ROUTED_LAYERS);
        assert!(specs
            .iter()
            .all(|s| s.priority_tier == PRIORITY_TIER_STANDARD));
        assert!(!staged.is_empty());
        let counts: Vec<usize> = plan.layers.iter().map(|l| l.resident_count).collect();
        let min_c = *counts.iter().min().unwrap_or(&0);
        let max_c = *counts.iter().max().unwrap_or(&0);
        assert!(
            min_c > 0 && max_c - min_c <= 1,
            "uniform PRIORITY_TIER_STANDARD fill must stay balanced across all 40 layers: min={min_c} max={max_c}"
        );
        // Every partially resident layer has `resident_experts.is_some()`.
        assert!(staged.iter().any(|(_, st)| st.resident_experts.is_some()));
        Ok(())
    }

    #[test]
    fn v41_admit_with_expert_swap_off_static_on_all_complete_and_fallbacks_preserve_zero_other_bytes(
    ) -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let view = fitq.catalog.selected_view().expect("selected_view");
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let decode_rows = 64usize;
        let prefill_rows = 2048usize;
        let target_pool = 512 * 128u64; // 65,536 tokens (~small fixed pool so VRAM slack is easy to control)
        let spark_ranks = 4usize;

        // Build exact per-layer FITQ 2.0 expert costs from the synthetic catalog.
        let mut expert_costs = Vec::with_capacity(V41_ROUTED_LAYERS);
        for layer in 0..V41_ROUTED_LAYERS {
            let staged = fitq.catalog.fitq2_routed_layer(layer, 1, 0, false)?;
            expert_costs.push(ExpertCost {
                whole: Bytes2 {
                    resident: staged.arena_bytes,
                    staging: 0,
                },
                half: [Bytes2 { resident: 0, staging: 0 }; 2],
                tp2: false,
                whole_supported: true,
                spark_ok: true,
            });
        }

        let zero_ws_reqs = vec![8 * mib, (decode_rows * V41_HIDDEN * 2) as u64];
        let zero_ws = ([8 * mib, (decode_rows * V41_HIDDEN * 2) as u64], zero_ws_reqs.clone(), false);
        let pos_ws_reqs = vec![
            32 * mib,
            (prefill_rows * V41_HIDDEN * 2) as u64,
            8 * mib,
            (decode_rows * V41_HIDDEN * 2) as u64,
        ];
        let pos_ws = (
            [40 * mib, ((prefill_rows + decode_rows) * V41_HIDDEN * 2) as u64],
            pos_ws_reqs.clone(),
            false,
        );

        let r0 = cuteafd_core::ENGRAM_ROWS[0];
        let r1 = cuteafd_core::ENGRAM_ROWS[1];
        let engram_headers = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r0 as usize, 256],
                byte_offset: 0,
                byte_length: r0 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r0 as usize],
                byte_offset: 0,
                byte_length: r0 * 2,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r1 as usize, 256],
                byte_offset: 0,
                byte_length: r1 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r1 as usize],
                byte_offset: 0,
                byte_length: r1 * 2,
            },
        ];
        let engram_header_refs: Vec<_> = engram_headers.iter().collect();
        let dummy_host = || -> HostFacts {
            HostFacts::prepare_onboarding_probe(
                &fitq.config,
                &engram_header_refs,
                None,
                PrefillShape { rows: prefill_rows as u64, waves: 1 },
                V41SparkLinks {
                    active: true,
                    decode_lanes: 1,
                    decode_rows: decode_rows as u32,
                    bf16: false,
                },
                1,
                spark_ranks,
                32_768,
                16,
                false,
                Some(0),
                false,
                256 << 20,
                (180 * gib, 140 * gib),
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                None,
                0,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Local,
            )
            .expect("dummy host facts")
        };

        let solve_v41 = |card_bytes: u64,
                         spark_budget: u64,
                         onboard: Onboard,
                         pool_tokens: u64,
                         partial: Option<&V41PartialCacheContract>|
         -> Result<AdmittedV41> {
            let cards = vec![(card_bytes, card_bytes)];
            let budgets = admission::production_budgets(
                &cards,
                0,
                Some((180 * gib, 140 * gib)),
                0,
                &vec![spark_budget; spark_ranks],
            )?;
            let pool = prepare_pool(PoolFacts::new(32_768, Some(pool_tokens), 512))?;
            let counts = match onboard {
                Onboard::Layers(p) => Some(vec![p]),
                Onboard::Auto => None,
            };
            let mut prepared = ProductionInput {
                blas: Vec::new(),
                expert_usage: false,
                config: &fitq.config,
                gpus: 1,
                context: 32_768,
                pool,
                prefill: PrefillShape { rows: prefill_rows as u64, waves: 1 },
                concurrency: 16,
                retained_turns: 0,
                replicated: false,
                spark_ranks,
                onboard_minimum: 0,
                onboard_counts: counts,
                experts: expert_costs.clone(),
                workspace: pos_ws_reqs.clone(),
                owners: vec![Owner::weights(0, Category::Weights, "backbone", 8 * gib)],
                weight_arenas: Vec::new(),
                startup: Vec::new(),
                allowances: Vec::new(),
                streams: None,
                draft: None,
                encoders: Vec::new(),
                media_cache_bytes: 0,
                resident_weight_limit: u64::MAX,
                spark_reply_formats: Default::default(),
                operation: Operation::Serving,
                budgets,
            }
            .prepare()?;
            if let Some(contract) = partial {
                prepared = prepared.with_partial_expert_cache(contract.clone());
            }
            let req = admission::production_request(
                32_768,
                Some(pool_tokens),
                onboard,
                PrefillShape { rows: prefill_rows as u64, waves: 1 },
                Operation::Serving,
                u64::MAX,
                Default::default(),
            );
            Ok(prepared.admit(req)?)
        };

        let assert_zero_other = |admitted: &AdmittedV41, label: &str| {
            let items = &admitted.placement.items[0];
            assert!(
                items.iter().all(|i| i.group != "other"),
                "{label}: found 'other' owner in GPU 0 items: {items:?}"
            );
        };

        let spark_parts = vec![(120 * gib, 0u64); spark_ranks];
        let spark_io = |_: usize| -> Result<u64> { Ok(128 * mib) };
        let spark_vision = vec![0u64; spark_ranks];
        let all_layers: Vec<usize> = (0..V41_ROUTED_LAYERS).collect();
        let pass1_leftovers = admission::v41_spark_leftover_bytes(
            &fitq.catalog,
            &spark_parts,
            &all_layers,
            1,
            128 * mib,
            &spark_vision,
        )?;

        // 1) `off` mode: leaves Pass 1 untouched with zero `other_bytes`.
        let card_32g = 32 * gib;
        let make_pass1_off = || solve_v41(card_32g, 120 * gib, Onboard::Auto, target_pool, None);
        let pass1_off = make_pass1_off()?;
        assert_zero_other(&pass1_off, "off");
        assert!(pass1_off.placement.onboard_layers < V41_ROUTED_LAYERS);
        let off_swap = ExpertSwapOptions::default();
        macro_rules! build_ctx {
            ($onboard:expr, $swap:expr, $parts:expr) => {
                V41ExpertSwapContext {
                    catalog: &fitq.catalog,
                    view,
                    gpus: 1,
                    spark_ranks,
                    decode_rows,
                    prefill_rows,
                    onboard: $onboard,
                    onboard_minimum: 0,
                    resident_weight_limit: u64::MAX,
                    swap: $swap,
                    zero_pinned_workspace: zero_ws.clone(),
                    positive_pinned_workspace: pos_ws.clone(),
                    spark_capacity_parts: $parts,
                    prefill_waves: 1,
                    spark_io_for_onboard: &spark_io,
                    spark_vision_per_rank: &spark_vision,
                }
            };
        }
        let ctx_off = build_ctx!(Onboard::Auto, &off_swap, &spark_parts);
        let out_off = admit_v41_with_expert_swap(
            &ctx_off,
            pass1_off,
            dummy_host(),
            pass1_leftovers.clone(),
            |_, _, _| Ok(dummy_host()),
            |_, _, _, _| unreachable!("off mode must not re-solve"),
        )?;
        assert!(out_off.partial_expert_cache.is_none());
        assert!(out_off.partial_cache_fallback.is_none());

        // 2) `static` mode: locks exact Pass 1 KV pool, picks P_min=0, charges unified partial arena
        //    + bitsets/split + masked staging with online=None and zero `other_bytes`.
        let static_swap = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            budget_bytes: Some(4 * gib),
            ..Default::default()
        };
        let ctx_static = build_ctx!(Onboard::Auto, &static_swap, &spark_parts);
        let out_static = admit_v41_with_expert_swap(
            &ctx_static,
            make_pass1_off()?,
            dummy_host(),
            pass1_leftovers.clone(),
            |_, _, _| Ok(dummy_host()),
            |_, locked_pool, pinned_p, contract| {
                solve_v41(
                    card_32g,
                    120 * gib,
                    Onboard::Layers(pinned_p),
                    locked_pool,
                    Some(contract),
                )
            },
        )?;
        assert_zero_other(&out_static.admitted, "static");
        assert!(out_static.partial_cache_fallback.is_none());
        assert_eq!(out_static.admitted.placement.pool_tokens, target_pool);
        assert_eq!(out_static.admitted.placement.onboard_layers, 0);
        let static_cache = out_static
            .partial_expert_cache
            .as_ref()
            .expect("static cache admitted");
        assert!(static_cache.online.is_none());
        assert!(!static_cache.partial_layer_ids.is_empty());
        assert_eq!(out_static.spark_leftovers, pass1_leftovers);
        assert_eq!(
            out_static.admitted.placement.expert_ranges[0].peak_bytes,
            static_cache.arena_layout.bytes() as u64 + zero_ws_reqs.iter().sum::<u64>()
        );
        let gpu0_static = &out_static.admitted.placement.items[0];
        assert!(gpu0_static.iter().any(|i| i.group == OWNER_LANE_META));
        assert!(gpu0_static.iter().any(|i| i.group == OWNER_SPLIT_WORK));
        assert!(gpu0_static.iter().all(|i| i.group != OWNER_PULL_AREA));

        // 2b) The use a server saved fills the partial layers, in `static` and `on` (#1744).
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            use cuteafd_loader_placement::placement::saved_use::testing::{self, check_family};
            let dir = tempfile::tempdir()?;
            let routed: Vec<usize> = (0..V41_ROUTED_LAYERS).collect();
            check_family(dir.path(), view, &routed, V41_EXPERTS, |saved_use, ranking| {
                let swap = ExpertSwapOptions { boundary, budget_bytes: Some(4 * gib), ranking, saved_use, ..Default::default() };
                let ctx = build_ctx!(Onboard::Auto, &swap, &spark_parts);
                let out = admit_v41_with_expert_swap(&ctx, make_pass1_off().unwrap(), dummy_host(), pass1_leftovers.clone(),
                    |_, _, _| Ok(dummy_host()),
                    |_, pool, pinned, contract| solve_v41(card_32g, 120 * gib, Onboard::Layers(pinned), pool, Some(contract))).unwrap();
                testing::admitted(out.partial_expert_cache.as_ref().unwrap())
            });
        }

        // 3) `on` mode: locks exact Pass 1 KV pool, adds online pull + host staging + Spark export
        //    components, deducts exact export bytes from Spark leftovers, and keeps `other_bytes == 0`.
        let on_swap = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: Some(4 * gib),
            ..Default::default()
        };
        let ctx_on = build_ctx!(Onboard::Auto, &on_swap, &spark_parts);
        let out_on = admit_v41_with_expert_swap(
            &ctx_on,
            make_pass1_off()?,
            dummy_host(),
            pass1_leftovers.clone(),
            |_, _, _| Ok(dummy_host()),
            |_, locked_pool, pinned_p, contract| {
                solve_v41(
                    card_32g,
                    120 * gib,
                    Onboard::Layers(pinned_p),
                    locked_pool,
                    Some(contract),
                )
            },
        )?;
        assert_zero_other(&out_on.admitted, "on");
        assert!(out_on.partial_cache_fallback.is_none());
        assert_eq!(out_on.admitted.placement.pool_tokens, target_pool);
        let on_cache = out_on
            .partial_expert_cache
            .as_ref()
            .expect("on cache admitted");
        let online = on_cache.online.as_ref().expect("online sizing active");
        let export_per_rank = online.sizing.spark_export_arena_bytes + online.sizing.spark_export_reg_bytes;
        assert!(export_per_rank > 0);
        for rank in 0..spark_ranks {
            assert_eq!(
                pass1_leftovers[rank] - out_on.spark_leftovers[rank],
                export_per_rank
            );
        }
        let gpu0_on = &out_on.admitted.placement.items[0];
        assert!(gpu0_on.iter().any(|i| i.group == OWNER_PULL_AREA));
        let host_items = out_on.admitted.solved.items(Location::PINNED)?;
        assert!(host_items.iter().any(|i| i.group == OWNER_LANE_META_STAGE));
        assert!(host_items.iter().any(|i| i.group == OWNER_PULL_WORDS));
        let spark0_items = out_on.admitted.solved.items(Location {
            device: Device::Spark(0),
            domain: Domain::Managed,
        })?;
        assert!(spark0_items
            .iter()
            .any(|i| i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT));
        assert!(spark0_items
            .iter()
            .any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION));

        // 4) All-complete start under `on` (`253152d6ee`): when every remote layer fits completely
        //    (explicit `Onboard::Layers(39)` leaving 1 remote layer with plenty of card VRAM),
        //    `swappable_layer_ids` is empty and online pull/export owners are stripped cleanly.
        let card_256g = 256 * gib;
        let pass1_p39 = solve_v41(card_256g, 120 * gib, Onboard::Layers(39), target_pool, None)?;
        let p39_layers: Vec<usize> = vec![39];
        let p39_leftovers = admission::v41_spark_leftover_bytes(
            &fitq.catalog,
            &spark_parts,
            &p39_layers,
            1,
            128 * mib,
            &spark_vision,
        )?;
        let on_unbounded = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            ..Default::default()
        };
        let ctx_complete = build_ctx!(Onboard::Layers(39), &on_unbounded, &spark_parts);
        let out_complete = admit_v41_with_expert_swap(
            &ctx_complete,
            pass1_p39,
            dummy_host(),
            p39_leftovers.clone(),
            |_, _, _| Ok(dummy_host()),
            |_, locked_pool, pinned_p, contract| {
                solve_v41(
                    card_256g,
                    120 * gib,
                    Onboard::Layers(pinned_p),
                    locked_pool,
                    Some(contract),
                )
            },
        )?;
        assert_zero_other(&out_complete.admitted, "all-complete");
        let complete_cache = out_complete
            .partial_expert_cache
            .as_ref()
            .expect("all-complete cache admitted");
        assert!(
            complete_cache.online.is_none(),
            "all-complete start must strip online pull/export owners"
        );
        assert_eq!(out_complete.spark_leftovers, p39_leftovers);
        assert!(out_complete.admitted.placement.items[0]
            .iter()
            .all(|i| i.group != OWNER_PULL_AREA));

        // 5) Spark capacity shortfall under `on` falls back cleanly to Pass 1 with typed
        //    `SparkCapacityShortfall` and note does NOT blame card VRAM / POOL_TOKENS.
        let tight_spark_avail = (120 * gib) - pass1_leftovers[0] + (2 * mib);
        let tight_spark_parts = vec![(tight_spark_avail, 0u64); spark_ranks];
        let tight_leftovers = admission::v41_spark_leftover_bytes(
            &fitq.catalog,
            &tight_spark_parts,
            &all_layers,
            1,
            128 * mib,
            &spark_vision,
        )?;
        let ctx_spark_tight = build_ctx!(Onboard::Layers(0), &on_swap, &tight_spark_parts);
        let out_spark_fb = admit_v41_with_expert_swap(
            &ctx_spark_tight,
            make_pass1_off()?,
            dummy_host(),
            tight_leftovers,
            |_, _, _| Ok(dummy_host()),
            |_, locked_pool, pinned_p, contract| {
                solve_v41(
                    card_32g,
                    tight_spark_avail,
                    Onboard::Layers(pinned_p),
                    locked_pool,
                    Some(contract),
                )
            },
        )?;
        assert!(out_spark_fb.partial_expert_cache.is_none());
        assert!(matches!(
            out_spark_fb.partial_cache_fallback,
            Some(PartialCacheFallback::SparkCapacityShortfall { .. })
        ));
        let fb_note = partial_cache_note(
            None,
            ExpertSwapBoundary::On,
            out_spark_fb.partial_cache_fallback.as_ref(),
            target_pool,
            out_spark_fb.admitted.placement.onboard_layers,
        )
        .expect("fallback note");
        assert!(!fb_note.contains("POOL_TOKENS"), "{fb_note}");

        // 6) Card VRAM shortfall under `static` falls back cleanly to Pass 1 without shrinking KV.
        let zero_budget_swap = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            budget_bytes: Some(0),
            ..Default::default()
        };
        let ctx_vram_fb = build_ctx!(Onboard::Auto, &zero_budget_swap, &spark_parts);
        let out_vram_fb = admit_v41_with_expert_swap(
            &ctx_vram_fb,
            make_pass1_off()?,
            dummy_host(),
            pass1_leftovers.clone(),
            |_, _, _| Ok(dummy_host()),
            |_, locked_pool, pinned_p, contract| {
                solve_v41(
                    card_32g,
                    120 * gib,
                    Onboard::Layers(pinned_p),
                    locked_pool,
                    Some(contract),
                )
            },
        )?;
        assert!(out_vram_fb.partial_expert_cache.is_none());
        assert!(matches!(
            out_vram_fb.partial_cache_fallback,
            Some(PartialCacheFallback::CardVramShortfall { .. })
        ));
        assert_eq!(out_vram_fb.admitted.placement.pool_tokens, target_pool);

        // 7) Pass 1 all-pinned (`onboard_layers == 40`) returns `AllLayersOnCards`.
        let mut pass1_all_pinned = make_pass1_off()?;
        pass1_all_pinned.placement.onboard_layers = V41_ROUTED_LAYERS;
        let out_all = admit_v41_with_expert_swap(
            &ctx_static,
            pass1_all_pinned,
            dummy_host(),
            pass1_leftovers.clone(),
            |_, _, _| Ok(dummy_host()),
            |_, _, _, _| unreachable!("all-pinned must return AllLayersOnCards immediately"),
        )?;
        assert!(matches!(
            out_all.partial_cache_fallback,
            Some(PartialCacheFallback::AllLayersOnCards)
        ));

        // 8) Non-capacity errors inside `solve_once` MUST propagate `Err` (never silently fall back).
        let err = admit_v41_with_expert_swap(
            &ctx_static,
            make_pass1_off()?,
            dummy_host(),
            pass1_leftovers,
            |_, _, _| Ok(dummy_host()),
            |_, _, _, _| {
                Err(anyhow::Error::new(Refusal::InvalidFact(
                    "injected non-capacity contract error".into(),
                )))
            },
        )
        .err()
        .expect("non-capacity error must propagate");
        assert!(err.to_string().contains("injected non-capacity"), "{err:#}");
        Ok(())
    }

    /// Real `HostFacts::prepare_with_spark_plan_and_preflight` closure tests for Review #5895
    /// `[IMPORTANT 1]`:
    /// - `ENGRAM_PLACEMENT=spark`: `Onboard::Auto` raises `pinned_p` to keep Spark Engram room;
    ///   when impossible (explicit `Onboard::Layers(0)` or `on` online export overflow), typed
    ///   `Refusal::Capacity` turns cleanly into `SparkCapacityShortfall` fallback instead of
    ///   refusing a start that `off` accepted.
    /// - `ENGRAM_PLACEMENT=auto`: `Onboard::Auto` raises `pinned_p` so Engram stays on Sparks
    ///   instead of silently evicting to coordinator; when impossible, falls back cleanly while
    ///   preserving `off`'s Spark Engram placement.
    /// - `HOST_CACHE_PLACEMENT=spark` & `HOST_CACHE_PLACEMENT=auto -> spark`: preserves full
    ///   `off` `remote-arena/kv` grant by raising `pinned_p`, and falls back cleanly on typed
    ///   `Refusal::Capacity` when impossible (both 0-stripe shortfall and shrunk KV grant).
    /// - Non-capacity errors from `prepare_host_for` (e.g. RDMA preflight failure) propagate `Err`
    ///   and are NEVER swallowed into fallback.
    #[test]
    fn v41_expert_swap_preserves_spark_engram_and_host_cache_and_falls_back_on_typed_refusal(
    ) -> Result<()> {
        use cuteafd_core::remote_arena::{
            EngramColumnMap, REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_STRIPE_BYTES,
        };
        let fitq = synthetic_v41_fitq2();
        let view = fitq.catalog.selected_view().expect("selected_view");
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let decode_rows = 64usize;
        let prefill_rows = 2048usize;
        let target_pool = 512 * 128u64;
        let spark_ranks = 3usize; // Matches Claude's 1xRTX + 3xSpark example!
        let card_96g = 96 * gib;

        let mut expert_costs = Vec::with_capacity(V41_ROUTED_LAYERS);
        for layer in 0..V41_ROUTED_LAYERS {
            let staged = fitq.catalog.fitq2_routed_layer(layer, 1, 0, false)?;
            expert_costs.push(ExpertCost {
                whole: Bytes2 {
                    resident: staged.arena_bytes,
                    staging: 0,
                },
                half: [Bytes2 { resident: 0, staging: 0 }; 2],
                tp2: false,
                whole_supported: true,
                spark_ok: true,
            });
        }
        let zero_ws_reqs = vec![8 * mib, (decode_rows * V41_HIDDEN * 2) as u64];
        let zero_ws = (
            [8 * mib, (decode_rows * V41_HIDDEN * 2) as u64],
            zero_ws_reqs.clone(),
            false,
        );
        let pos_ws_reqs = vec![
            32 * mib,
            (prefill_rows * V41_HIDDEN * 2) as u64,
            8 * mib,
            (decode_rows * V41_HIDDEN * 2) as u64,
        ];
        let pos_ws = (
            [40 * mib, ((prefill_rows + decode_rows) * V41_HIDDEN * 2) as u64],
            pos_ws_reqs.clone(),
            false,
        );

        let r0 = cuteafd_core::ENGRAM_ROWS[0];
        let r1 = cuteafd_core::ENGRAM_ROWS[1];
        let engram_headers = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r0 as usize, 256],
                byte_offset: 0,
                byte_length: r0 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r0 as usize],
                byte_offset: 0,
                byte_length: r0 * 2,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r1 as usize, 256],
                byte_offset: 0,
                byte_length: r1 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r1 as usize],
                byte_offset: 0,
                byte_length: r1 * 2,
            },
        ];
        let engram_header_refs: Vec<_> = engram_headers.iter().collect();
        let row_bytes = admission::engram_row_bytes_from_headers(&engram_header_refs)?;
        let engram_map = EngramColumnMap::for_v41(row_bytes, spark_ranks)?;
        let engram_per_rank = engram_map
            .per_rank_accounting(REMOTE_ARENA_DMABUF_ALIGN as u64)?
            .total_bytes();
        let (export_arena, export_reg) = spark_expert_export_bytes()?;
        let export_per_rank = export_arena + export_reg;
        let spark_io = |_: usize| -> Result<u64> { Ok(128 * mib) };
        let spark_vision = vec![0u64; spark_ranks];

        // Measure exact Spark usage at prefix 0 vs prefix 10 vs prefix 14 so we can craft exact
        // boundary Spark budgets where:
        // - at p = 14 (`off` onboarded count): Engram fits with plenty of room,
        // - at p = 0: experts alone fit, but leftover < engram_per_rank,
        // - at some intermediate p_req in 1..14: experts + Engram (and optionally KV) fit!
        let probe_avail = 200 * gib;
        let used_at = |pinned_p: usize| -> Result<u64> {
            let layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, pinned_p).collect();
            let left = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &vec![(probe_avail, 0); spark_ranks],
                &layers,
                1,
                128 * mib,
                &spark_vision,
            )?;
            Ok(probe_avail - left[0])
        };
        let used_p0 = used_at(0)?;
        let used_p6 = used_at(6)?;
        let used_p14 = used_at(14)?;
        assert!(used_p0 > used_p6 && used_p6 > used_p14);

        let make_real_host = |pinned_p: usize,
                              leftovers: &[u64],
                              extra_delta: u64,
                              host_mem: (u64, u64),
                              hc_mode: HostCachePlacementMode,
                              hc_quota: Option<u64>,
                              engram_mode: EngramPlacementMode,
                              preflight: &dyn Fn() -> std::result::Result<(), String>|
         -> Result<HostFacts> {
            let (commit, reason) = admission::evaluate_spark_engram_candidate(
                engram_mode,
                row_bytes,
                false,
                spark_ranks,
            );
            HostFacts::prepare_with_spark_plan_and_preflight(
                &fitq.config,
                &engram_header_refs,
                None,
                PrefillShape {
                    rows: prefill_rows as u64,
                    waves: 1,
                },
                V41SparkLinks {
                    active: pinned_p < V41_ROUTED_LAYERS,
                    decode_lanes: 1,
                    decode_rows: decode_rows as u32,
                    bf16: false,
                },
                1,
                card_96g,
                spark_ranks,
                32_768,
                16,
                false,
                hc_quota,
                hc_quota != Some(0),
                256 * mib,
                host_mem,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                None,
                extra_delta,
                hc_mode,
                engram_mode,
                false,
                (!leftovers.is_empty()).then_some(leftovers),
                commit.as_ref(),
                reason.as_deref(),
                preflight,
            )
        };

        let solve_v41 = |card_bytes: u64,
                         spark_avail: u64,
                         host_mem: (u64, u64),
                         host: &HostFacts,
                         onboard: Onboard,
                         pool_tokens: u64,
                         partial: Option<&V41PartialCacheContract>|
         -> Result<AdmittedV41> {
            let cards = vec![(card_bytes, card_bytes)];
            let budgets = admission::production_budgets(
                &cards,
                0,
                Some(host_mem),
                0,
                &vec![spark_avail; spark_ranks],
            )?;
            let pool = prepare_pool(PoolFacts::new(32_768, Some(pool_tokens), 512))?;
            let counts = match onboard {
                Onboard::Layers(p) => Some(vec![p]),
                Onboard::Auto => None,
            };
            let mut owners = vec![Owner::weights(0, Category::Weights, "backbone", 8 * gib)];
            owners.extend(host.owners.clone());
            let mut prepared = ProductionInput {
                blas: Vec::new(),
                expert_usage: false,
                config: &fitq.config,
                gpus: 1,
                context: 32_768,
                pool,
                prefill: PrefillShape {
                    rows: prefill_rows as u64,
                    waves: 1,
                },
                concurrency: 16,
                retained_turns: 0,
                replicated: false,
                spark_ranks,
                onboard_minimum: 0,
                onboard_counts: counts,
                experts: expert_costs.clone(),
                workspace: pos_ws_reqs.clone(),
                owners,
                weight_arenas: Vec::new(),
                startup: Vec::new(),
                allowances: host.estimates.clone(),
                streams: None,
                draft: None,
                encoders: Vec::new(),
                media_cache_bytes: 0,
                resident_weight_limit: u64::MAX,
                spark_reply_formats: Default::default(),
                operation: Operation::Serving,
                budgets,
            }
            .prepare()?;
            if let Some(contract) = partial {
                prepared = prepared.with_partial_expert_cache(contract.clone());
            }
            let req = admission::production_request(
                32_768,
                Some(pool_tokens),
                onboard,
                PrefillShape {
                    rows: prefill_rows as u64,
                    waves: 1,
                },
                Operation::Serving,
                u64::MAX,
                Default::default(),
            );
            Ok(prepared.admit(req)?)
        };

        let host_180g = (180 * gib, 140 * gib);

        // ------------------------------------------------------------------
        // Case 1 & 2: `ENGRAM_PLACEMENT=spark` AND `ENGRAM_PLACEMENT=auto`.
        // Spark budget fits all 40 layers of experts alone (used_p0), AND fits experts + Engram
        // starting strictly at prefix `p == 6` (`used_p6 + engram_per_rank + export_per_rank + 128 MiB`),
        // NOT at `p == 0..=5`. Pass 1 (`off`) sits at `p == 14` (plenty of card VRAM on 96 GiB).
        // ------------------------------------------------------------------
        let spark_avail_engram_p6 = used_p6 + engram_per_rank + export_per_rank + 128 * mib;
        assert!(
            spark_avail_engram_p6 > used_p0,
            "all 40 expert layers alone must fit so experts-only prefix search would have picked 0"
        );
        assert!(
            spark_avail_engram_p6 - used_at(5)? < engram_per_rank,
            "prefix 5 must NOT fit Engram"
        );
        let spark_parts_engram_p6 = vec![(spark_avail_engram_p6, 0u64); spark_ranks];

        for engram_mode in [EngramPlacementMode::Spark, EngramPlacementMode::Auto] {
            for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
                let pass1_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, 14).collect();
                let pass1_left = admission::v41_spark_leftover_bytes(
                    &fitq.catalog,
                    &spark_parts_engram_p6,
                    &pass1_layers,
                    1,
                    128 * mib,
                    &spark_vision,
                )?;
                let pass1_host = make_real_host(
                    14,
                    &pass1_left,
                    0,
                    host_180g,
                    HostCachePlacementMode::Local,
                    Some(0),
                    engram_mode,
                    &|| Ok(()),
                )?;
                assert!(
                    pass1_host.spark_engram_active,
                    "{engram_mode:?} {boundary}: Pass 1 must place Engram on Sparks"
                );
                // Force Pass 1 `off` onboard_layers == 14 so `Auto` searches 0..=14.
                let mut pass1_adm = solve_v41(
                    card_96g,
                    spark_avail_engram_p6,
                    host_180g,
                    &pass1_host,
                    Onboard::Layers(14),
                    target_pool,
                    None,
                )?;
                pass1_adm.placement.onboard_layers = 14;

                let swap = ExpertSwapOptions {
                    boundary,
                    budget_bytes: Some(4 * gib),
                    ..Default::default()
                };
                let ctx = V41ExpertSwapContext {
                    catalog: &fitq.catalog,
                    view,
                    gpus: 1,
                    spark_ranks,
                    decode_rows,
                    prefill_rows,
                    onboard: Onboard::Auto,
                    onboard_minimum: 0,
                    resident_weight_limit: u64::MAX,
                    swap: &swap,
                    zero_pinned_workspace: zero_ws.clone(),
                    positive_pinned_workspace: pos_ws.clone(),
                    spark_capacity_parts: &spark_parts_engram_p6,
                    prefill_waves: 1,
                    spark_io_for_onboard: &spark_io,
                    spark_vision_per_rank: &spark_vision,
                };
                let out = admit_v41_with_expert_swap(
                    &ctx,
                    pass1_adm,
                    pass1_host,
                    pass1_left,
                    |p, left, extra| {
                        make_real_host(
                            p,
                            left,
                            extra,
                            host_180g,
                            HostCachePlacementMode::Local,
                            Some(0),
                            engram_mode,
                            &|| Ok(()),
                        )
                    },
                    |h, locked_pool, p, contract| {
                        solve_v41(
                            card_96g,
                            spark_avail_engram_p6,
                            host_180g,
                            h,
                            Onboard::Layers(p),
                            locked_pool,
                            Some(contract),
                        )
                    },
                )?;
                assert!(
                    out.partial_cache_fallback.is_none(),
                    "{engram_mode:?} {boundary}: expected admitted paging at raised prefix, got {:?}",
                    out.partial_cache_fallback
                );
                assert!(out.partial_expert_cache.is_some());
                assert!(
                    out.host.spark_engram_active,
                    "{engram_mode:?} {boundary}: Engram MUST remain on Sparks (never silently evicted!)"
                );
                assert_eq!(
                    out.admitted.placement.onboard_layers, 6,
                    "{engram_mode:?} {boundary}: Onboard::Auto must raise prefix from 0 to 6 to preserve Spark Engram"
                );
            }

            // Now test fallback when Engram CANNOT fit:
            // (a) explicit `Onboard::Layers(0)` with `static` (where p=0 lacks Spark Engram room)
            // (b) `Onboard::Auto` with `on` where `off` at p=14 barely fits Engram (+64 MiB), so
            //     adding `export_per_rank` pushes Spark Engram over capacity even at p=14!
            let tight_headroom = (export_per_rank / 2).max(1);
            let tight_engram_avail = used_p14 + engram_per_rank + tight_headroom;
            assert!(export_per_rank > tight_headroom);
            let tight_parts = vec![(tight_engram_avail, 0u64); spark_ranks];
            let tight_p14_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, 14).collect();
            let tight_p14_left = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &tight_parts,
                &tight_p14_layers,
                1,
                128 * mib,
                &spark_vision,
            )?;
            let tight_p14_host = make_real_host(
                14,
                &tight_p14_left,
                0,
                host_180g,
                HostCachePlacementMode::Local,
                Some(0),
                engram_mode,
                &|| Ok(()),
            )?;
            assert!(tight_p14_host.spark_engram_active);

            for (case_label, onboard_mode, boundary, avail, parts) in [
                (
                    "explicit-p0-static",
                    Onboard::Layers(0),
                    ExpertSwapBoundary::Static,
                    spark_avail_engram_p6,
                    &spark_parts_engram_p6,
                ),
                (
                    "auto-on-export-overflow",
                    Onboard::Auto,
                    ExpertSwapBoundary::On,
                    tight_engram_avail,
                    &tight_parts,
                ),
            ] {
                let p1_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, 14).collect();
                let p1_left = admission::v41_spark_leftover_bytes(
                    &fitq.catalog,
                    parts,
                    &p1_layers,
                    1,
                    128 * mib,
                    &spark_vision,
                )?;
                let p1_host = make_real_host(
                    14,
                    &p1_left,
                    0,
                    host_180g,
                    HostCachePlacementMode::Local,
                    Some(0),
                    engram_mode,
                    &|| Ok(()),
                )?;
                let mut p1_adm = solve_v41(
                    card_96g,
                    avail,
                    host_180g,
                    &p1_host,
                    Onboard::Layers(14),
                    target_pool,
                    None,
                )?;
                p1_adm.placement.onboard_layers = 14;
                let swap = ExpertSwapOptions {
                    boundary,
                    budget_bytes: Some(4 * gib),
                    ..Default::default()
                };
                let ctx = V41ExpertSwapContext {
                    catalog: &fitq.catalog,
                    view,
                    gpus: 1,
                    spark_ranks,
                    decode_rows,
                    prefill_rows,
                    onboard: onboard_mode,
                    onboard_minimum: 0,
                    resident_weight_limit: u64::MAX,
                    swap: &swap,
                    zero_pinned_workspace: zero_ws.clone(),
                    positive_pinned_workspace: pos_ws.clone(),
                    spark_capacity_parts: parts,
                    prefill_waves: 1,
                    spark_io_for_onboard: &spark_io,
                    spark_vision_per_rank: &spark_vision,
                };
                let out = admit_v41_with_expert_swap(
                    &ctx,
                    p1_adm,
                    p1_host,
                    p1_left.clone(),
                    |p, left, extra| {
                        make_real_host(
                            p,
                            left,
                            extra,
                            host_180g,
                            HostCachePlacementMode::Local,
                            Some(0),
                            engram_mode,
                            &|| Ok(()),
                        )
                    },
                    |h, locked_pool, p, contract| {
                        solve_v41(
                            card_96g,
                            avail,
                            host_180g,
                            h,
                            Onboard::Layers(p),
                            locked_pool,
                            Some(contract),
                        )
                    },
                )?;
                assert!(
                    out.partial_expert_cache.is_none(),
                    "{engram_mode:?} {case_label}: must fall back cleanly"
                );
                assert!(
                    matches!(
                        out.partial_cache_fallback,
                        Some(PartialCacheFallback::SparkCapacityShortfall { .. })
                    ),
                    "{engram_mode:?} {case_label}: expected SparkCapacityShortfall, got {:?}",
                    out.partial_cache_fallback
                );
                assert!(
                    out.host.spark_engram_active,
                    "{engram_mode:?} {case_label}: fallback must preserve off's Spark Engram"
                );
                assert_eq!(out.admitted.placement.onboard_layers, 14);
                assert_eq!(out.spark_leftovers, p1_left);
            }
        }

        // ------------------------------------------------------------------
        // Case 3: `HOST_CACHE_PLACEMENT=spark` AND `HOST_CACHE_PLACEMENT=auto -> spark` KV arena!
        // Cluster KV quota = 6 GiB (2 GiB/rank across 3 Sparks + THP registration).
        // Craft Spark capacity so:
        // - at p == 0: leftover < 1 stripe (0 KV stripes -> typed `Refusal::Capacity` from
        //   `HOST_CACHE_PLACEMENT=spark`, and demotion to local under `auto`)
        // - at p == 3: leftover fits only ~1 GiB/rank (shrinks `HOST_CACHE_PLACEMENT=spark` grant!)
        // - at p == 6: leftover fits full 2 GiB/rank + registration + export!
        // ------------------------------------------------------------------
        let kv_cluster_quota = 6 * gib;
        let kv_plan_probe = admission::plan_spark_remote_arenas(
            &vec![10 * gib; spark_ranks],
            kv_cluster_quota,
            &engram_map,
            REMOTE_ARENA_DMABUF_ALIGN as u64,
        )?;
        let kv_per_rank_cost = kv_plan_probe.kv.per_rank_accounting.total_bytes();
        assert_eq!(kv_plan_probe.kv.granted_cluster_bytes, kv_cluster_quota);

        // Pick Spark budget so p=0 has < 1 stripe (< 2 MiB) left, while p=6 has >= kv_per_rank_cost + export!
        // Note: `used_p0 - used_p6` on our 2.25 bpw synthetic fixture is ~2.2 GiB/rank, so ensure
        // `spark_avail_kv` exceeds `used_p0 + 1 MiB` (experts fit at p=0, 0 KV stripes fit!) while
        // `spark_avail_kv >= used_p6 + kv_per_rank_cost + export_per_rank + 64 MiB`.
        let spark_avail_kv_zero_at_p0 = used_p0 + (REMOTE_ARENA_STRIPE_BYTES as u64 / 2);
        // Find the smallest prefix `expected_kv_p` where full `kv_per_rank_cost` fits in `spark_avail_kv_zero_at_p0`.
        let mut expected_kv_p = None;
        for cand in 1..=20 {
            if spark_avail_kv_zero_at_p0.saturating_sub(used_at(cand)?) >= kv_per_rank_cost {
                expected_kv_p = Some(cand);
                break;
            }
        }
        let expected_kv_p = expected_kv_p.expect("some prefix <= 20 must fit 2 GiB/rank KV");
        let off_kv_p = (expected_kv_p + 4).min(V41_ROUTED_LAYERS - 1);
        let spark_parts_kv = vec![(spark_avail_kv_zero_at_p0, 0u64); spark_ranks];

        // Tight coordinator host memory so `HOST_CACHE_PLACEMENT=auto` overflows local RAM and
        // promotes KV to Sparks in Pass 1 (`off`), while coordinator fixed owners still fit!
        let probe_local_host = make_real_host(
            off_kv_p,
            &vec![10 * gib; spark_ranks],
            0,
            host_180g,
            HostCachePlacementMode::Local,
            Some(0),
            EngramPlacementMode::Local,
            &|| Ok(()),
        )?;
        let fixed_host = probe_local_host.host_budget.fixed_owners;
        let tight_host_for_auto_kv = (fixed_host + 4 * gib, fixed_host + 2 * gib);
        assert!(
            kv_cluster_quota > 2 * gib,
            "quota must exceed local headroom so HOST_CACHE_PLACEMENT=auto promotes to Sparks"
        );

        for (hc_mode, host_mem) in [
            (HostCachePlacementMode::Spark, host_180g),
            (HostCachePlacementMode::Auto, tight_host_for_auto_kv),
        ] {
            let p1_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, off_kv_p).collect();
            let p1_left = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &spark_parts_kv,
                &p1_layers,
                1,
                128 * mib,
                &spark_vision,
            )?;
            let p1_host = make_real_host(
                off_kv_p,
                &p1_left,
                0,
                host_mem,
                hc_mode,
                Some(kv_cluster_quota),
                EngramPlacementMode::Local,
                &|| Ok(()),
            )?;
            assert!(
                p1_host.spark_host_cache_active,
                "{hc_mode:?}: Pass 1 must place KV arena on Sparks"
            );
            assert_eq!(
                p1_host
                    .spark_remote_arena_plan
                    .as_ref()
                    .unwrap()
                    .kv
                    .granted_cluster_bytes,
                kv_cluster_quota
            );

            // (a) `Onboard::Auto`: raises `pinned_p` from 0 to `expected_kv_p` so full 6 GiB KV
            //     grant stays intact on Sparks!
            let mut p1_adm = solve_v41(
                card_96g,
                spark_avail_kv_zero_at_p0,
                host_mem,
                &p1_host,
                Onboard::Layers(off_kv_p),
                target_pool,
                None,
            )?;
            p1_adm.placement.onboard_layers = off_kv_p;
            let static_swap = ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Static,
                budget_bytes: Some(2 * gib),
                ..Default::default()
            };
            let ctx_auto = V41ExpertSwapContext {
                catalog: &fitq.catalog,
                view,
                gpus: 1,
                spark_ranks,
                decode_rows,
                prefill_rows,
                onboard: Onboard::Auto,
                onboard_minimum: 0,
                resident_weight_limit: u64::MAX,
                swap: &static_swap,
                zero_pinned_workspace: zero_ws.clone(),
                positive_pinned_workspace: pos_ws.clone(),
                spark_capacity_parts: &spark_parts_kv,
                prefill_waves: 1,
                spark_io_for_onboard: &spark_io,
                spark_vision_per_rank: &spark_vision,
            };
            let out_auto = admit_v41_with_expert_swap(
                &ctx_auto,
                p1_adm,
                p1_host.clone(),
                p1_left.clone(),
                |p, left, extra| {
                    make_real_host(
                        p,
                        left,
                        extra,
                        host_mem,
                        hc_mode,
                        Some(kv_cluster_quota),
                        EngramPlacementMode::Local,
                        &|| Ok(()),
                    )
                },
                |h, locked_pool, p, contract| {
                    solve_v41(
                        card_96g,
                        spark_avail_kv_zero_at_p0,
                        host_mem,
                        h,
                        Onboard::Layers(p),
                        locked_pool,
                        Some(contract),
                    )
                },
            )?;
            assert!(
                out_auto.partial_cache_fallback.is_none(),
                "{hc_mode:?}: expected paging admitted at raised prefix {expected_kv_p}, got {:?}",
                out_auto.partial_cache_fallback
            );
            assert_eq!(out_auto.admitted.placement.onboard_layers, expected_kv_p);
            assert!(out_auto.host.spark_host_cache_active);
            assert_eq!(
                out_auto
                    .host
                    .spark_remote_arena_plan
                    .as_ref()
                    .unwrap()
                    .kv
                    .granted_cluster_bytes,
                kv_cluster_quota,
                "{hc_mode:?}: full Spark KV grant must be preserved without shrinking"
            );

            // (b) Explicit `Onboard::Layers(0)` (0 stripes fit -> typed `Refusal::Capacity` under
            //     `Spark`, demotion under `Auto`) AND explicit intermediate `expected_kv_p - 1`
            //     (shrunk KV grant) BOTH fall back cleanly to Pass 1 (`SparkCapacityShortfall`)!
            for bad_p in [0usize, expected_kv_p - 1] {
                let mut p1_adm_fb = solve_v41(
                    card_96g,
                    spark_avail_kv_zero_at_p0,
                    host_mem,
                    &p1_host,
                    Onboard::Layers(off_kv_p),
                    target_pool,
                    None,
                )?;
                p1_adm_fb.placement.onboard_layers = off_kv_p;
                let ctx_fb = V41ExpertSwapContext {
                    catalog: &fitq.catalog,
                    view,
                    gpus: 1,
                    spark_ranks,
                    decode_rows,
                    prefill_rows,
                    onboard: Onboard::Layers(bad_p),
                    onboard_minimum: 0,
                    resident_weight_limit: u64::MAX,
                    swap: &static_swap,
                    zero_pinned_workspace: zero_ws.clone(),
                    positive_pinned_workspace: pos_ws.clone(),
                    spark_capacity_parts: &spark_parts_kv,
                    prefill_waves: 1,
                    spark_io_for_onboard: &spark_io,
                    spark_vision_per_rank: &spark_vision,
                };
                let out_fb = admit_v41_with_expert_swap(
                    &ctx_fb,
                    p1_adm_fb,
                    p1_host.clone(),
                    p1_left.clone(),
                    |p, left, extra| {
                        make_real_host(
                            p,
                            left,
                            extra,
                            host_mem,
                            hc_mode,
                            Some(kv_cluster_quota),
                            EngramPlacementMode::Local,
                            &|| Ok(()),
                        )
                    },
                    |h, locked_pool, p, contract| {
                        solve_v41(
                            card_96g,
                            spark_avail_kv_zero_at_p0,
                            host_mem,
                            h,
                            Onboard::Layers(p),
                            locked_pool,
                            Some(contract),
                        )
                    },
                )?;
                assert!(
                    out_fb.partial_expert_cache.is_none(),
                    "{hc_mode:?} bad_p={bad_p}: must fall back cleanly"
                );
                assert!(
                    matches!(
                        out_fb.partial_cache_fallback,
                        Some(PartialCacheFallback::SparkCapacityShortfall { .. })
                    ),
                    "{hc_mode:?} bad_p={bad_p}: expected SparkCapacityShortfall, got {:?}",
                    out_fb.partial_cache_fallback
                );
                assert!(out_fb.host.spark_host_cache_active);
                assert_eq!(
                    out_fb
                        .host
                        .spark_remote_arena_plan
                        .as_ref()
                        .unwrap()
                        .kv
                        .granted_cluster_bytes,
                    kv_cluster_quota
                );
            }
        }

        // ------------------------------------------------------------------
        // Case 4: Non-capacity error from `prepare_host_for` (e.g. RDMA preflight error under
        // `HOST_CACHE_PLACEMENT=spark`) MUST propagate `Err` and NEVER fall back!
        // ------------------------------------------------------------------
        let p1_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, off_kv_p).collect();
        let p1_left = admission::v41_spark_leftover_bytes(
            &fitq.catalog,
            &spark_parts_kv,
            &p1_layers,
            1,
            128 * mib,
            &spark_vision,
        )?;
        let p1_host = make_real_host(
            off_kv_p,
            &p1_left,
            0,
            host_180g,
            HostCachePlacementMode::Spark,
            Some(kv_cluster_quota),
            EngramPlacementMode::Local,
            &|| Ok(()),
        )?;
        let mut p1_adm = solve_v41(
            card_96g,
            spark_avail_kv_zero_at_p0,
            host_180g,
            &p1_host,
            Onboard::Layers(off_kv_p),
            target_pool,
            None,
        )?;
        p1_adm.placement.onboard_layers = off_kv_p;
        let static_swap = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            budget_bytes: Some(2 * gib),
            ..Default::default()
        };
        let ctx_err = V41ExpertSwapContext {
            catalog: &fitq.catalog,
            view,
            gpus: 1,
            spark_ranks,
            decode_rows,
            prefill_rows,
            onboard: Onboard::Auto,
            onboard_minimum: 0,
            resident_weight_limit: u64::MAX,
            swap: &static_swap,
            zero_pinned_workspace: zero_ws,
            positive_pinned_workspace: pos_ws,
            spark_capacity_parts: &spark_parts_kv,
            prefill_waves: 1,
            spark_io_for_onboard: &spark_io,
            spark_vision_per_rank: &spark_vision,
        };
        let rdma_err = admit_v41_with_expert_swap(
            &ctx_err,
            p1_adm,
            p1_host,
            p1_left,
            |p, left, extra| {
                make_real_host(
                    p,
                    left,
                    extra,
                    host_180g,
                    HostCachePlacementMode::Spark,
                    Some(kv_cluster_quota),
                    EngramPlacementMode::Local,
                    &|| Err("simulated RDMA GpuLandingProbe failure".into()),
                )
            },
            |_, _, _, _| unreachable!("non-capacity host error must abort before solve_once"),
        )
        .err()
        .expect("non-capacity RDMA preflight error must propagate");
        assert!(
            rdma_err
                .to_string()
                .contains("simulated RDMA GpuLandingProbe failure"),
            "{rdma_err:#}"
        );
        assert!(!is_capacity_shortfall(&rdma_err));
        Ok(())
    }

    #[test]
    fn v41_dual_rtx_validation_accepts_static_and_online_and_warns_unqualified() -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let static_opts = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            ..Default::default()
        };
        let online_opts = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            ..Default::default()
        };

        // 2x RTX static & on are accepted for 4 or 6 Sparks with decode_lanes=1 and Auto/0/10 pinned layers.
        for (boundary, opts) in [
            (ExpertSwapBoundary::Static, &static_opts),
            (ExpertSwapBoundary::On, &online_opts),
        ] {
            for sparks in [4usize, 6] {
                for onboard in [Onboard::Auto, Onboard::Layers(0), Onboard::Layers(10)] {
                    validate_v41_expert_swap(&fitq.catalog, 2, 1, sparks, onboard, opts)?;
                }
                // 2x RTX always emits the `[UNQUALIFIED_WORK]` warning until #1755/#1756 qualify.
                for dspark in [false, true] {
                    let warn = v41_expert_swap_unqualified_warning_for_gpus(
                        boundary,
                        2,
                        sparks,
                        dspark,
                    )
                    .expect("2x RTX static/on must emit UNQUALIFIED_WORK warning");
                    assert!(warn.cell.contains("2xRTX"), "expected 2xRTX cell, got {}", warn.cell);
                    assert!(
                        warn.cell.contains(&format!("boundary={boundary}")),
                        "expected boundary={boundary} in {}",
                        warn.cell
                    );
                    if boundary.is_online() {
                        assert!(
                            warn.detail.contains("EXPERT_SWAP_BOUNDARY=on")
                                && warn.detail.contains("#1750"),
                            "expected 2x RTX online detail, got {}",
                            warn.detail
                        );
                        if dspark {
                            assert!(warn.detail.contains("dSpark"), "{}", warn.detail);
                        }
                    }
                    assert!(warn.format().contains("[UNQUALIFIED_WORK]"));
                }
            }
            // decode_lanes=2, spark_ranks=0, onboard=40, and EXPERT_PREFILL_ON_CARD=all remain refused.
            assert!(validate_v41_expert_swap(&fitq.catalog, 2, 2, 4, Onboard::Auto, opts).is_err());
            assert!(validate_v41_expert_swap(&fitq.catalog, 2, 1, 0, Onboard::Auto, opts).is_err());
            assert!(validate_v41_expert_swap(&fitq.catalog, 2, 1, 4, Onboard::Layers(40), opts).is_err());
            let bad_prefill = ExpertSwapOptions {
                boundary,
                prefill_on_card: ExpertPrefillOnCard::All,
                ..Default::default()
            };
            assert!(
                validate_v41_expert_swap(&fitq.catalog, 2, 1, 4, Onboard::Auto, &bad_prefill).is_err()
            );
        }
        // `off` mode never warns; `static` distinguishes `1xRTX` vs `2xRTX` cell labels.
        assert!(v41_expert_swap_unqualified_warning_for_gpus(
            ExpertSwapBoundary::Off,
            2,
            4,
            true
        )
        .is_none());
        let single_warn = v41_expert_swap_unqualified_warning_for_gpus(
            ExpertSwapBoundary::Static,
            1,
            4,
            true,
        )
        .expect("1xRTX+4xSpark static warns until qualified");
        assert!(single_warn.cell.contains("1xRTX"), "got {}", single_warn.cell);
        Ok(())
    }

    #[test]
    fn v41_dual_rtx_static_admission_elastic_partial_layer_budgets_and_zero_other() -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let view = fitq.catalog.selected_view().expect("selected_view");
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let prefill_rows = 2048usize;

        // Exact TP2 half costs for all 40 layers from the synthetic FITQ 2.0 catalog.
        let mut expert_costs = Vec::with_capacity(V41_ROUTED_LAYERS);
        let mut single_layer_half_bytes = 0u64;
        for layer in 0..V41_ROUTED_LAYERS {
            let h0 = fitq.catalog.fitq2_routed_layer(layer, 2, 0, false)?;
            let h1 = fitq.catalog.fitq2_routed_layer(layer, 2, 1, false)?;
            assert_eq!(h0.arena_bytes, h1.arena_bytes, "V4.1 TP2 halves must match in size");
            if layer == 0 {
                single_layer_half_bytes = h0.arena_bytes;
            }
            expert_costs.push(ExpertCost {
                whole: Bytes2::default(),
                half: [
                    Bytes2 { resident: h0.arena_bytes, staging: 0 },
                    Bytes2 { resident: h1.arena_bytes, staging: 0 },
                ],
                tp2: true,
                whole_supported: false,
                spark_ok: true,
            });
        }

        // Also test a 3.25 bpw (`fq3` / `fq4`, SlotClass::X) 40-layer synthetic checkpoint so both
        // M (~2.60 bpw) and X (~3.25 bpw) bitrates are exercised on 2x RTX!
        let dir_x = tempfile::tempdir()?;
        let snap_x = dir_x.path().join("snap_x");
        {
            use cuteafd_loader_io::formats::fitq2::fixture::{
                generate_sparse_checkpoint, FixtureLinearSpec,
            };
            std::fs::create_dir_all(&snap_x)?;
            let mut signs = Vec::with_capacity(V41_ROUTED_LAYERS * (1 + V41_EXPERTS));
            let mut linears = Vec::with_capacity(V41_ROUTED_LAYERS * V41_EXPERTS * 2);
            for layer in 0..V41_ROUTED_LAYERS {
                let in_sign = format!("L{layer}.in.ffn");
                signs.push((in_sign.clone(), V41_HIDDEN, layer as i64, 0usize));
                for expert in 0..V41_EXPERTS {
                    let down_sign = format!("L{layer}.in.e{expert}.down");
                    signs.push((down_sign.clone(), V41_INTERMEDIATE, layer as i64, 0usize));
                    let code = if (layer + expert) % 4 == 0 { "fq4" } else { "fq3" };
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.ffn.experts.{expert}.gate_up"),
                        layer: layer as i64,
                        role: "expert".into(),
                        shape: [V41_INTERMEDIATE * 2, V41_HIDDEN],
                        code: code.into(),
                        sign_in: in_sign.clone(),
                        shard: 0,
                    });
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.ffn.experts.{expert}.down"),
                        layer: layer as i64,
                        role: "expert".into(),
                        shape: [V41_HIDDEN, V41_INTERMEDIATE],
                        code: code.into(),
                        sign_in: down_sign,
                        shard: 0,
                    });
                }
            }
            let sign_refs: Vec<(&str, usize, i64, usize)> =
                signs.iter().map(|(n, k, l, s)| (n.as_str(), *k, *l, *s)).collect();
            generate_sparse_checkpoint(
                &snap_x,
                1,
                V41_ROUTED_LAYERS,
                Some(Some(128)),
                &sign_refs,
                &linears,
                &[],
            );
            std::fs::write(snap_x.join("config.json"), serde_json::to_vec(&fitq.config)?)?;
        }
        let view_x = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::routed_view(&snap_x)?;
        let catalog_x = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::open_routed_catalog(view_x)?;
        let view_x_ref = catalog_x.selected_view().expect("view_x");
        let layer0_x_half = catalog_x.fitq2_routed_layer(0, 2, 0, false)?.arena_bytes;
        assert!(
            layer0_x_half > single_layer_half_bytes,
            "3.25bpw X-class half ({layer0_x_half}) must exceed 2.60bpw M-class half ({single_layer_half_bytes})"
        );
        let x_expert_costs: Vec<ExpertCost> = (0..V41_ROUTED_LAYERS)
            .map(|layer| -> Result<ExpertCost> {
                let h0 = catalog_x.fitq2_routed_layer(layer, 2, 0, false)?;
                let h1 = catalog_x.fitq2_routed_layer(layer, 2, 1, false)?;
                Ok(ExpertCost {
                    whole: Bytes2::default(),
                    half: [
                        Bytes2 { resident: h0.arena_bytes, staging: 0 },
                        Bytes2 { resident: h1.arena_bytes, staging: 0 },
                    ],
                    tp2: true,
                    whole_supported: false,
                    spark_ok: true,
                })
            })
            .collect::<Result<_>>()?;

        let r0 = cuteafd_core::ENGRAM_ROWS[0];
        let r1 = cuteafd_core::ENGRAM_ROWS[1];
        let engram_headers = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r0 as usize, 256],
                byte_offset: 0,
                byte_length: r0 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r0 as usize],
                byte_offset: 0,
                byte_length: r0 * 2,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r1 as usize, 256],
                byte_offset: 0,
                byte_length: r1 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r1 as usize],
                byte_offset: 0,
                byte_length: r1 * 2,
            },
        ];
        let engram_header_refs: Vec<_> = engram_headers.iter().collect();

        // Check `streams::allowances_with_partial_per_gpu`: 2x RTX P == 0 subtracts 2 streams/card.
        let srv_streams = super::super::streams::ServingStreams {
            gpus: 2,
            decode_lanes: 1,
            prefill_slots: 1,
            sparks: true,
            draft_lanes: 1,
            draft_pair: true,
            dual_attention: false,
            projections: Default::default(),
            vision: None,
            host_cache: false,
            expert_usage: false,
        };
        let solved_p0 = super::super::streams::Solved::new(0, 40, None);
        let base_s = srv_streams.allowances(solved_p0)?;
        let partial_p0_s = srv_streams.allowances_with_partial_per_gpu(solved_p0, &[-2, -2], &[0, 0])?;
        let sum_bytes = |v: &[admission::Opaque]| v.iter().map(|o| o.bytes).sum::<u64>();
        assert!(
            sum_bytes(&partial_p0_s) < sum_bytes(&base_s),
            "2x RTX P=0 partial stream allowance ({}) must save stream slab bytes vs baseline ({})",
            sum_bytes(&partial_p0_s),
            sum_bytes(&base_s)
        );

        // Matrix covering:
        // - elastic partial-layer budgets: 1, 10, 15, 20, 29 layers' worth of experts
        // - 2x4 & 2x6 Sparks
        // - 2.60 bpw (M) & 3.25 bpw (X)
        // - DECODE_ROWS = 64 & 128
        // - asymmetric rtx0 < rtx1 slack (paired min)
        // - Onboard::Auto (P=0), Onboard::Layers(0), and Onboard::Layers(10)
        // - HOST_CACHE_PLACEMENT=spark on 4 Sparks with all 40 remote layers
        #[allow(clippy::type_complexity)]
        let cases: &[(&str, bool, usize, usize, usize, Onboard, u64, bool)] = &[
            // (label, use_x_325bpw, spark_ranks, decode_rows, target_equiv_layers, onboard, rtx1_extra_gib, spark_hc)
            ("M_2x4_r64_1layer_auto", false, 4, 64, 1, Onboard::Auto, 4, false),
            ("M_2x4_r64_10layers_auto", false, 4, 64, 10, Onboard::Auto, 6, false),
            ("M_2x4_r128_15layers_p0", false, 4, 128, 15, Onboard::Layers(0), 5, false),
            ("M_2x6_r64_20layers_auto", false, 6, 64, 20, Onboard::Auto, 8, false),
            ("M_2x6_r128_29layers_p10", false, 6, 128, 29, Onboard::Layers(10), 4, false),
            ("X_2x4_r64_10layers_auto", true, 4, 64, 10, Onboard::Auto, 6, false),
            ("X_2x6_r128_20layers_auto", true, 6, 128, 20, Onboard::Auto, 4, false),
            ("M_2x4_r64_15layers_spark_hc", false, 4, 64, 15, Onboard::Auto, 4, true),
        ];

        for &(label, use_x, spark_ranks, decode_rows, equiv_layers, onboard, rtx1_extra_gib, spark_hc) in cases {
            let (cat_ref, view_ref, costs_ref, layer_half_b) = if use_x {
                (&catalog_x, view_x_ref, &x_expert_costs, layer0_x_half)
            } else {
                (&fitq.catalog, view, &expert_costs, single_layer_half_bytes)
            };
            let target_pool = 512 * 128u64;
            let zero_ws_reqs = vec![12 * mib, (decode_rows * V41_HIDDEN * 2) as u64];
            let zero_ws = (
                [12 * mib, (decode_rows * V41_HIDDEN * 2) as u64],
                zero_ws_reqs.clone(),
                false,
            );
            let pos_ws_reqs = vec![
                36 * mib,
                (prefill_rows * V41_HIDDEN * 2) as u64,
                12 * mib,
                (decode_rows * V41_HIDDEN * 2) as u64,
            ];
            let pos_ws = (
                [48 * mib, ((prefill_rows + decode_rows) * V41_HIDDEN * 2) as u64],
                pos_ws_reqs.clone(),
                false,
            );
            assert!(
                zero_ws.1.iter().sum::<u64>() < pos_ws.1.iter().sum::<u64>(),
                "{label}: P=0 prefill shared-only workspace must save routed scratch"
            );

            // Size GPU 0 so after fixed owners (12 GiB) + KV pool + workspace, GPU 0 holds
            // `equiv_layers` half-layers (+ 512 MiB split/slack cushion), while GPU 1 has
            // `rtx1_extra_gib` MORE VRAM (testing that paired admission sizes to `min(rtx0, rtx1)`).
            let fixed_base = 12 * gib;
            let kv_est = 6 * gib;
            let rtx0_bytes = fixed_base + kv_est + (equiv_layers as u64) * layer_half_b + 512 * mib;
            let rtx1_bytes = rtx0_bytes + rtx1_extra_gib * gib;
            let spark_cap = 120 * gib;
            let spark_parts = vec![(spark_cap, 0u64); spark_ranks];
            let spark_io = |_: usize| -> Result<u64> { Ok(128 * mib) };
            let spark_vision = vec![0u64; spark_ranks];
            let hc_mode = if spark_hc {
                HostCachePlacementMode::Spark
            } else {
                HostCachePlacementMode::Local
            };
            let prefix_quota = if spark_hc { Some(16 * gib) } else { Some(0) };

            let make_host = |_p: usize, left: &[u64], extra_host: u64| -> Result<HostFacts> {
                HostFacts::prepare_with_spark_plan_and_preflight(
                    &fitq.config,
                    &engram_header_refs,
                    None,
                    PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    V41SparkLinks {
                        active: true,
                        decode_lanes: 1,
                        decode_rows: decode_rows as u32,
                        bf16: false,
                    },
                    2,
                    rtx0_bytes,
                    spark_ranks,
                    32_768,
                    16,
                    false,
                    prefix_quota,
                    spark_hc,
                    256 << 20,
                    (180 * gib, 140 * gib),
                    cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                    None,
                    extra_host,
                    hc_mode,
                    EngramPlacementMode::Local,
                    false,
                    (!left.is_empty()).then_some(left),
                    None,
                    None,
                    &|| Ok(()),
                )
            };

            let solve_dual = |host: &HostFacts,
                              onb: Onboard,
                              pool_tokens: u64,
                              partial: Option<&V41PartialCacheContract>|
             -> Result<AdmittedV41> {
                let cards = vec![(rtx0_bytes, rtx0_bytes), (rtx1_bytes, rtx1_bytes)];
                let budgets = admission::production_budgets(
                    &cards,
                    0,
                    Some((180 * gib, 140 * gib)),
                    0,
                    &vec![spark_cap; spark_ranks],
                )?;
                let pool = prepare_pool(PoolFacts::new(32_768, Some(pool_tokens), 512))?;
                let counts = match onb {
                    Onboard::Layers(p) => Some(vec![p]),
                    Onboard::Auto => None,
                };
                let mut owners = vec![
                    Owner::weights(0, Category::Weights, "backbone0", fixed_base),
                    Owner::weights(1, Category::Weights, "backbone1", fixed_base),
                ];
                owners.extend(host.owners.clone());
                let mut prepared = ProductionInput {
                    blas: Vec::new(),
                    expert_usage: false,
                    config: &fitq.config,
                    gpus: 2,
                    context: 32_768,
                    pool,
                    prefill: PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    concurrency: 16,
                    retained_turns: 0,
                    replicated: false,
                    spark_ranks,
                    onboard_minimum: 0,
                    onboard_counts: counts,
                    experts: costs_ref.clone(),
                    workspace: pos_ws_reqs.clone(),
                    owners,
                    weight_arenas: Vec::new(),
                    startup: Vec::new(),
                    allowances: host.estimates.clone(),
                    streams: None,
                    draft: None,
                    encoders: Vec::new(),
                    media_cache_bytes: 0,
                    resident_weight_limit: u64::MAX,
                    spark_reply_formats: Default::default(),
                    operation: Operation::Serving,
                    budgets,
                }
                .prepare()?;
                if let Some(contract) = partial {
                    prepared = prepared.with_partial_expert_cache(contract.clone());
                }
                let req = admission::production_request(
                    32_768,
                    Some(pool_tokens),
                    onb,
                    PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    Operation::Serving,
                    u64::MAX,
                    Default::default(),
                );
                Ok(prepared.admit(req)?)
            };

            // Pass 1 (`off`)
            let p1_init_p = match onboard {
                Onboard::Layers(p) => p,
                Onboard::Auto => equiv_layers.min(39),
            };
            let p1_layers: Vec<usize> = admission::spark_expert_layers(cat_ref, p1_init_p).collect();
            let p1_left = admission::v41_spark_leftover_bytes(
                cat_ref,
                &spark_parts,
                &p1_layers,
                1,
                128 * mib,
                &spark_vision,
            )?;
            let p1_host = make_host(p1_init_p, &p1_left, 0)?;
            let p1_admitted = solve_dual(&p1_host, onboard, target_pool, None)?;
            assert_eq!(p1_admitted.placement.pool_tokens, target_pool, "{label}");

            // Warm one of the small paired starts from a file that strongly prefers
            // the last layer. Reopen it for admission as a new server would.
            let usage = tempfile::tempdir()?;
            let warm = label == "M_2x4_r64_1layer_auto";
            let saved_use = if warm {
                use cuteafd_loader_placement::placement::saved_use::SavedUseDir;
                let routed: Vec<_> = (0..V41_ROUTED_LAYERS).collect();
                let dir = SavedUseDir::new(usage.path());
                let initial = StartOrder::new(None, Some(&dir), view_ref, &routed, V41_EXPERTS);
                let mut saved = initial.saved().unwrap().as_ref().clone();
                for &layer in &routed {
                    let mut hits = vec![1; V41_EXPERTS];
                    if layer == V41_ROUTED_LAYERS - 1 {
                        hits[V41_EXPERTS / 2..].fill(10);
                    }
                    saved.add(layer, 10, &hits);
                }
                saved.write()?;
                Some(SavedUseDir::new(usage.path()))
            } else { None };
            let static_swap = ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Static,
                saved_use,
                ..Default::default()
            };
            let ctx = V41ExpertSwapContext {
                catalog: cat_ref,
                view: view_ref,
                gpus: 2,
                spark_ranks,
                decode_rows,
                prefill_rows,
                onboard,
                onboard_minimum: 0,
                resident_weight_limit: u64::MAX,
                swap: &static_swap,
                zero_pinned_workspace: zero_ws,
                positive_pinned_workspace: pos_ws,
                spark_capacity_parts: &spark_parts,
                prefill_waves: 1,
                spark_io_for_onboard: &spark_io,
                spark_vision_per_rank: &spark_vision,
            };
            let out = admit_v41_with_expert_swap(
                &ctx,
                p1_admitted,
                p1_host,
                p1_left,
                |p, left, extra| make_host(p, left, extra),
                |h, locked_pool, p, contract| {
                    solve_dual(h, Onboard::Layers(p), locked_pool, Some(contract))
                },
            )?;

            let cache = out
                .partial_expert_cache
                .as_ref()
                .with_context(|| format!("{label}: expected admitted 2x RTX partial cache, got fallback {:?}", out.partial_cache_fallback))?;
            assert!(out.partial_cache_fallback.is_none(), "{label}");
            assert_eq!(cache.rtx_world(), 2, "{label}");
            assert!(cache.card1.is_some(), "{label}");
            if warm {
                assert!(cache.saved_use.is_some());
                let hottest = cache.plan.layer(V41_ROUTED_LAYERS - 1).unwrap();
                assert!(hottest.resident_count > cache.plan.layer(0).unwrap().resident_count);
                assert!(hottest.resident_experts.contains(&(V41_EXPERTS - 1)));
                assert_eq!(cache.plan.ledger.other_bytes, 0);
            }
            assert!(cache.online.is_none(), "{label}: static mode must have online=None");
            assert_eq!(out.admitted.placement.pool_tokens, target_pool, "{label}: KV pool locked");

            // Identical layers, descriptor maps, and resident bitsets on card 0 and card 1!
            let l0 = cache.card_rtx_layers(0)?;
            let l1 = cache.card_rtx_layers(1)?;
            assert_eq!(l0.len(), l1.len(), "{label}");
            for ((id0, st0), (id1, st1)) in l0.iter().zip(l1.iter()) {
                assert_eq!(id0, id1, "{label}");
                assert_eq!(st0.descriptor_map, st1.descriptor_map, "{label} layer {id0}");
                assert_eq!(st0.resident_bitset(), st1.resident_bitset(), "{label} layer {id0}");
                assert_eq!(st0.local_intermediate, V41_INTERMEDIATE / 2, "{label} layer {id0}");
                assert_eq!(st1.local_intermediate, V41_INTERMEDIATE / 2, "{label} layer {id0}");
            }

            // Expected pinned prefix and elastic partial layer count.
            match onboard {
                Onboard::Auto | Onboard::Layers(0) => {
                    assert_eq!(out.admitted.placement.onboard_layers, 0, "{label}");
                    assert_eq!(cache.partial_layer_ids.len(), 40, "{label}: all 40 layers partially cached");
                }
                Onboard::Layers(p) => {
                    assert_eq!(out.admitted.placement.onboard_layers, p, "{label}");
                    assert_eq!(cache.partial_layer_ids.len(), 40 - p, "{label}");
                }
            }
            assert!(cache.plan.cached_expert_count > 0, "{label}");
            assert!(out.admitted.placement.tp2.is_some(), "{label}: TP2 range must be populated");

            // Zero `other` bytes on BOTH GPUs, `split_hot_shared` charged ONLY on GPU 1!
            for gpu in 0..2 {
                let items = &out.admitted.placement.items[gpu];
                assert!(
                    items.iter().all(|i| i.group != "other"),
                    "{label}: GPU {gpu} had 'other' owner: {items:?}"
                );
            }
            let alloc_ids: BTreeSet<&str> = out
                .admitted
                .solved
                .facts
                .allocations
                .iter()
                .map(|a| a.id.as_str())
                .collect();
            assert!(
                !alloc_ids.contains("v41.expert_cache.0.split_hot_shared"),
                "{label}: GPU 0 must NOT own split_hot_shared"
            );
            assert!(
                alloc_ids.contains("v41.expert_cache.1.split_hot_shared"),
                "{label}: GPU 1 MUST own split_hot_shared"
            );
            assert!(alloc_ids.contains("v41.experts.partial.0"), "{label}");
            assert!(alloc_ids.contains("v41.experts.partial.1"), "{label}");

            // When Spark HostCache was requested, verify Spark HostCache stayed active cleanly!
            if spark_hc {
                assert!(out.host.spark_host_cache_active, "{label}: Spark HostCache must stay active");
            }
        }
        Ok(())
    }

    /// Review #6165 IMPORTANT #1 (extended for BOTH `static` and `on` in `#1750` PR 2): on a tight
    /// 2x RTX pair with `pool_tokens: None` (automatic pool), charging the exact zero-layer partial
    /// floor (including `OnlinePullPlanSizing` and `[-1, -1]` pre-pool stream slabs when `on`) on
    /// `count == 0` in Pass 1 prevents the automatic pool from eating the zero-layer workspace,
    /// split buffers, online pull areas, or minimum partial cache before Pass 2 runs:
    /// 1. `Onboard::Auto` succeeds monotonically (`pool_tokens >= off_pool_tokens`, `other_bytes == 0`,
    ///    zero `LATE_STREAM_SLABS`, and `OWNER_PULL_AREA` on both GPUs for `on`).
    /// 2. `Onboard::Layers(0)` succeeds cleanly (`onboard_layers == 0`, partial cache admitted,
    ///    `other_bytes == 0`, zero `LATE_STREAM_SLABS`).
    /// 3. Under `Onboard::Auto` when Sparks cannot hold all 40 layers (or 40 layers + `#1518` Spark
    ///    export for `on`), `solve_off_min1` cleanly recovers the `off` (>= 1 whole layer) start
    ///    instead of refusing an `Auto` config that `off` can start.
    /// 4. `require_v41_tp2_local_or_partial` produces accurate refusal hints for both `Auto` and
    ///    explicit `Layers(0)`.
    #[test]
    fn v41_dual_rtx_auto_pool_tight_zero_layers_monotonic_and_off_fallback() -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let view = fitq.catalog.selected_view().expect("selected_view");
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let prefill_rows = 2048usize;
        let decode_rows = 64usize;
        let spark_ranks = 4usize;

        let expert_costs: Vec<ExpertCost> = (0..V41_ROUTED_LAYERS)
            .map(|layer| {
                let h0 = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
                    view,
                    &format!("layers.{layer}.ffn"),
                    2,
                    0,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                )?;
                let h1 = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
                    view,
                    &format!("layers.{layer}.ffn"),
                    2,
                    1,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                )?;
                Ok(ExpertCost {
                    whole: Bytes2::default(),
                    half: [
                        Bytes2 { resident: h0.arena_bytes, staging: 0 },
                        Bytes2 { resident: h1.arena_bytes, staging: 0 },
                    ],
                    tp2: true,
                    whole_supported: false,
                    spark_ok: true,
                })
            })
            .collect::<Result<_>>()?;

        let r0 = cuteafd_core::ENGRAM_ROWS[0];
        let r1 = cuteafd_core::ENGRAM_ROWS[1];
        let engram_headers = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r0 as usize, 256],
                byte_offset: 0,
                byte_length: r0 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r0 as usize],
                byte_offset: 0,
                byte_length: r0 * 2,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r1 as usize, 256],
                byte_offset: 0,
                byte_length: r1 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r1 as usize],
                byte_offset: 0,
                byte_length: r1 * 2,
            },
        ];
        let engram_header_refs: Vec<_> = engram_headers.iter().collect();

        let zero_ws_reqs = vec![12 * mib, (decode_rows * V41_HIDDEN * 2) as u64];
        let zero_ws = (
            [12 * mib, (decode_rows * V41_HIDDEN * 2) as u64],
            zero_ws_reqs.clone(),
            false,
        );
        let pos_ws_reqs = vec![
            36 * mib,
            (prefill_rows * V41_HIDDEN * 2) as u64,
            12 * mib,
            (decode_rows * V41_HIDDEN * 2) as u64,
        ];
        let pos_ws = (
            [48 * mib, ((prefill_rows + decode_rows) * V41_HIDDEN * 2) as u64],
            pos_ws_reqs.clone(),
            false,
        );

        let srv_streams = super::super::streams::ServingStreams {
            gpus: 2,
            decode_lanes: 1,
            prefill_slots: 1,
            sparks: true,
            draft_lanes: 0,
            draft_pair: false,
            dual_attention: false,
            projections: Default::default(),
            vision: None,
            host_cache: false,
            expert_usage: false,
        };

        let rtx_bytes = 16 * gib;
        let spark_cap_roomy = 120 * gib;
        let spark_parts_roomy = vec![(spark_cap_roomy, 0u64); spark_ranks];
        let spark_io = |_: usize| -> Result<u64> { Ok(128 * mib) };
        let spark_vision = vec![0u64; spark_ranks];
        let geometry = crate::serving_capacity::deepseek_v41_cache_geometry(&fitq.config, 2)?;
        // Tight 2x RTX pair: leave room for 1 whole layer + ~1M KV tokens (well above the 32K
        // context floor, strictly below the 2M KV target) so `off` starts with 1 whole layer while
        // Pass 1 under `Auto` + `static`/`on` picks 0 whole layers and grows KV right up to `zero_floor`.
        let layer0_card = expert_costs[0].half[0].resident.max(expert_costs[0].half[1].resident);
        let kv_unit_card = geometry
            .ranks
            .iter()
            .map(|r| r.persistent_unit_bytes)
            .max()
            .unwrap_or(0);
        let one_m_kv_bytes = ((1u64 << 20) / 512) * kv_unit_card;
        let fixed_base = rtx_bytes.saturating_sub(layer0_card + one_m_kv_bytes + 128 * mib);

        let make_host = |left: &[u64], extra_host: u64| -> Result<HostFacts> {
            HostFacts::prepare_with_spark_plan_and_preflight(
                &fitq.config,
                &engram_header_refs,
                None,
                PrefillShape { rows: prefill_rows as u64, waves: 1 },
                V41SparkLinks {
                    active: true,
                    decode_lanes: 1,
                    decode_rows: decode_rows as u32,
                    bf16: false,
                },
                2,
                rtx_bytes,
                spark_ranks,
                32_768,
                16,
                false,
                Some(0),
                false,
                256 << 20,
                (180 * gib, 140 * gib),
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                None,
                extra_host,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Local,
                false,
                (!left.is_empty()).then_some(left),
                None,
                None,
                &|| Ok(()),
            )
        };

        let solve_dual = |host: &HostFacts,
                          onb: Onboard,
                          onb_min: usize,
                          pool_req: Option<u64>,
                          partial: Option<&V41PartialCacheContract>,
                          floor: Option<&V41PartialCacheContract>,
                          spark_cap: u64|
         -> Result<AdmittedV41> {
            let cards = vec![(rtx_bytes, rtx_bytes); 2];
            let budgets = admission::production_budgets(
                &cards,
                0,
                Some((180 * gib, 140 * gib)),
                0,
                &vec![spark_cap; spark_ranks],
            )?;
            let mut facts = PoolFacts::new(32_768, pool_req, 512);
            facts.memory = geometry
                .ranks
                .iter()
                .map(|rank| cuteafd_loader_placement::placement::PoolMemory {
                    available_bytes: rtx_bytes,
                    bytes_per_unit: rank.persistent_unit_bytes,
                })
                .collect();
            facts.target = pool_req;
            facts.encoding_limit = Some((131_072u64 - 16) * 512);
            let pool = prepare_pool(facts)?;
            let counts = match onb {
                Onboard::Layers(p) => Some(vec![p]),
                Onboard::Auto => Some((onb_min..=V41_ROUTED_LAYERS).collect()),
            };
            let mut owners = vec![
                Owner::weights(0, Category::Weights, "backbone0", fixed_base),
                Owner::weights(1, Category::Weights, "backbone1", fixed_base),
            ];
            owners.extend(host.owners.clone());
            let mut prepared = ProductionInput {
                blas: Vec::new(),
                expert_usage: false,
                config: &fitq.config,
                gpus: 2,
                context: 32_768,
                pool,
                prefill: PrefillShape { rows: prefill_rows as u64, waves: 1 },
                concurrency: 16,
                retained_turns: 0,
                replicated: false,
                spark_ranks,
                onboard_minimum: onb_min,
                onboard_counts: counts,
                experts: expert_costs.clone(),
                workspace: pos_ws_reqs.clone(),
                owners,
                weight_arenas: Vec::new(),
                startup: Vec::new(),
                allowances: host.estimates.clone(),
                streams: Some(srv_streams),
                draft: None,
                encoders: Vec::new(),
                media_cache_bytes: 0,
                resident_weight_limit: u64::MAX,
                spark_reply_formats: Default::default(),
                operation: Operation::Serving,
                budgets,
            }
            .prepare()?;
            if let Some(contract) = partial {
                prepared = prepared.with_partial_expert_cache(contract.clone());
            } else if let Some(floor_contract) = floor {
                prepared = prepared.with_zero_partial_floor(Some(floor_contract.clone()));
            }
            let req = admission::production_request(
                32_768,
                pool_req,
                onb,
                PrefillShape { rows: prefill_rows as u64, waves: 1 },
                Operation::Serving,
                u64::MAX,
                Default::default(),
            );
            Ok(prepared.admit(req)?)
        };

        // Baseline `off` (min 1 whole layer, `pool_tokens: None`): succeeds with 1 whole layer.
        let off_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, 1).collect();
        let off_left = admission::v41_spark_leftover_bytes(
            &fitq.catalog,
            &spark_parts_roomy,
            &off_layers,
            1,
            128 * mib,
            &spark_vision,
        )?;
        let off_host = make_host(&off_left, 0)?;
        let off_admitted = solve_dual(
            &off_host,
            Onboard::Auto,
            1,
            None,
            None,
            None,
            spark_cap_roomy,
        )?;
        assert!(off_admitted.placement.onboard_layers >= 1);

        // 1 & 2. Both `Onboard::Auto` and `Onboard::Layers(0)` with `pool_tokens: None` succeed
        //        monotonically for BOTH `ExpertSwapBoundary::Static` AND `ExpertSwapBoundary::On`!
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let swap = ExpertSwapOptions {
                boundary,
                ..Default::default()
            };
            let (zero_floor, min_fill_bytes) = v41_tp2_zero_partial_floor_contract(
                view,
                decode_rows,
                spark_ranks,
                &zero_ws_reqs,
                false,
                &swap,
            )?
            .context("expected nonempty 2x RTX zero-layer partial floor")?;
            assert!(min_fill_bytes > 0, "{boundary}");
            assert_eq!(zero_floor.pinned_layers, 0, "{boundary}");
            assert_eq!(zero_floor.landing_gpu, 1, "{boundary}");
            assert!(
                zero_floor.arena_layout(0).is_some() && zero_floor.arena_layout(1).is_some(),
                "{boundary}"
            );
            assert_eq!(
                zero_floor.online.is_some(),
                boundary.is_online(),
                "{boundary}: zero_partial_floor must charge OnlinePullPlanSizing iff boundary == on"
            );

            for onboard in [Onboard::Auto, Onboard::Layers(0)] {
                let p1_layers: Vec<usize> = admission::spark_expert_layers(&fitq.catalog, 0).collect();
                let p1_left = admission::v41_spark_leftover_bytes(
                    &fitq.catalog,
                    &spark_parts_roomy,
                    &p1_layers,
                    1,
                    128 * mib,
                    &spark_vision,
                )?;
                let p1_host = make_host(&p1_left, 0)?;
                let p1_admitted = solve_dual(
                    &p1_host,
                    onboard,
                    0,
                    None,
                    None,
                    Some(&zero_floor),
                    spark_cap_roomy,
                )?;
                assert_eq!(
                    p1_admitted.placement.onboard_layers, 0,
                    "{boundary}/{onboard:?}: tight automatic pool should land on 0 whole layers in Pass 1"
                );
                for gpu in 0..2 {
                    assert!(
                        p1_admitted.placement.items[gpu]
                            .iter()
                            .all(|i| i.group != super::super::streams::LATE_STREAM_SLABS),
                        "{boundary}/{onboard:?}: Pass 1 zero_floor GPU {gpu} must charge pre-pool stream slabs (zero LATE_STREAM_SLABS)"
                    );
                }

                let ctx = V41ExpertSwapContext {
                    catalog: &fitq.catalog,
                    view,
                    gpus: 2,
                    spark_ranks,
                    decode_rows,
                    prefill_rows,
                    onboard,
                    onboard_minimum: 0,
                    resident_weight_limit: u64::MAX,
                    swap: &swap,
                    zero_pinned_workspace: zero_ws.clone(),
                    positive_pinned_workspace: pos_ws.clone(),
                    spark_capacity_parts: &spark_parts_roomy,
                    prefill_waves: 1,
                    spark_io_for_onboard: &spark_io,
                    spark_vision_per_rank: &spark_vision,
                };
                let out = admit_v41_with_expert_swap_with_off_fallback(
                    &ctx,
                    p1_admitted,
                    p1_host,
                    p1_left,
                    |_p, left, extra| make_host(left, extra),
                    |h, locked_pool, p, contract| {
                        solve_dual(
                            h,
                            Onboard::Layers(p),
                            0,
                            Some(locked_pool),
                            Some(contract),
                            None,
                            spark_cap_roomy,
                        )
                    },
                    || {
                        let h = make_host(&off_left, 0)?;
                        let a = solve_dual(&h, Onboard::Auto, 1, None, None, None, spark_cap_roomy)?;
                        Ok((a, h, off_left.clone()))
                    },
                )?;
                let cache = out
                    .partial_expert_cache
                    .as_ref()
                    .with_context(|| {
                        format!(
                            "{boundary}/{onboard:?}: expected admitted partial cache, got {:?}",
                            out.partial_cache_fallback
                        )
                    })?;
                assert!(out.partial_cache_fallback.is_none(), "{boundary}/{onboard:?}");
                assert_eq!(out.admitted.placement.onboard_layers, 0, "{boundary}/{onboard:?}");
                assert!(cache.plan.cached_expert_count >= 1, "{boundary}/{onboard:?}");
                assert_eq!(cache.online.is_some(), boundary.is_online(), "{boundary}/{onboard:?}");
                assert!(
                    out.admitted.placement.pool_tokens >= off_admitted.placement.pool_tokens,
                    "{boundary}/{onboard:?}: automatic pool ({}) must be monotonic vs off ({})",
                    out.admitted.placement.pool_tokens,
                    off_admitted.placement.pool_tokens
                );
                for gpu in 0..2 {
                    assert!(
                        out.admitted.placement.items[gpu].iter().all(|i| i.group != "other"),
                        "{boundary}/{onboard:?}: GPU {gpu} had 'other' owner"
                    );
                    assert!(
                        out.admitted.placement.items[gpu]
                            .iter()
                            .all(|i| i.group != super::super::streams::LATE_STREAM_SLABS),
                        "{boundary}/{onboard:?}: GPU {gpu} must not charge LATE_STREAM_SLABS"
                    );
                    if boundary.is_online() {
                        assert!(
                            out.admitted.placement.items[gpu]
                                .iter()
                                .any(|i| i.group == OWNER_PULL_AREA),
                            "{boundary}/{onboard:?}: GPU {gpu} missing OWNER_PULL_AREA"
                        );
                    }
                }
                require_v41_tp2_local_or_partial(
                    true,
                    2,
                    onboard,
                    out.admitted.placement.onboard_layers,
                    out.partial_expert_cache.is_some(),
                    boundary,
                    out.partial_cache_fallback.as_ref(),
                )?;
            }
        }

        // 3. Spark capacity shortfall for 40 remote layers (39 fit, 40 do not) AND `on`-only
        //    Spark export shortfall (40 layers fit without export, overflow with `#1518` export):
        //    `Onboard::Auto` MUST fall back cleanly to `off` (min 1 whole layer), never refusing!
        let all40: Vec<usize> = (0..V41_ROUTED_LAYERS).collect();
        let tail39: Vec<usize> = (1..V41_ROUTED_LAYERS).collect();
        let used_all40 = {
            let left = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &[(spark_cap_roomy, 0u64); 4],
                &all40,
                1,
                128 * mib,
                &spark_vision,
            )?;
            spark_cap_roomy - left[0]
        };
        let used_tail39 = {
            let left = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &[(spark_cap_roomy, 0u64); 4],
                &tail39,
                1,
                128 * mib,
                &spark_vision,
            )?;
            spark_cap_roomy - left[0]
        };
        assert!(used_tail39 < used_all40);
        let tight_spark_cases = [
            (ExpertSwapBoundary::Static, used_tail39 + 64 * mib),
            (ExpertSwapBoundary::On, used_tail39 + 64 * mib),
            (ExpertSwapBoundary::On, used_all40 + (64 << 10)),
        ];
        for (boundary, tight_spark_cap) in tight_spark_cases {
            let swap = ExpertSwapOptions {
                boundary,
                ..Default::default()
            };
            let (zero_floor, _) = v41_tp2_zero_partial_floor_contract(
                view,
                decode_rows,
                spark_ranks,
                &zero_ws_reqs,
                false,
                &swap,
            )?
            .context("expected zero floor")?;
            let spark_parts_tight = vec![(tight_spark_cap, 0u64); spark_ranks];
            let p1_tight_left = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &spark_parts_tight,
                &all40,
                1,
                128 * mib,
                &spark_vision,
            )?;
            let p1_tight_host = make_host(&p1_tight_left, 0)?;
            let p1_tight_admitted = solve_dual(
                &p1_tight_host,
                Onboard::Auto,
                0,
                None,
                None,
                Some(&zero_floor),
                tight_spark_cap,
            )?;
            assert_eq!(p1_tight_admitted.placement.onboard_layers, 0, "{boundary}");

            let ctx_tight_spark = V41ExpertSwapContext {
                catalog: &fitq.catalog,
                view,
                gpus: 2,
                spark_ranks,
                decode_rows,
                prefill_rows,
                onboard: Onboard::Auto,
                onboard_minimum: 0,
                resident_weight_limit: u64::MAX,
                swap: &swap,
                zero_pinned_workspace: zero_ws.clone(),
                positive_pinned_workspace: pos_ws.clone(),
                spark_capacity_parts: &spark_parts_tight,
                prefill_waves: 1,
                spark_io_for_onboard: &spark_io,
                spark_vision_per_rank: &spark_vision,
            };
            let recovered = admit_v41_with_expert_swap_with_off_fallback(
                &ctx_tight_spark,
                p1_tight_admitted,
                p1_tight_host,
                p1_tight_left,
                |_p, left, extra| make_host(left, extra),
                |h, locked_pool, p, contract| {
                    solve_dual(
                        h,
                        Onboard::Layers(p),
                        0,
                        Some(locked_pool),
                        Some(contract),
                        None,
                        tight_spark_cap,
                    )
                },
                || {
                    let left = admission::v41_spark_leftover_bytes(
                        &fitq.catalog,
                        &spark_parts_tight,
                        &tail39,
                        1,
                        128 * mib,
                        &spark_vision,
                    )?;
                    let h = make_host(&left, 0)?;
                    let a = solve_dual(&h, Onboard::Auto, 1, None, None, None, tight_spark_cap)?;
                    Ok((a, h, left))
                },
            )?;
            assert!(recovered.partial_expert_cache.is_none(), "{boundary}");
            assert!(
                matches!(
                    recovered.partial_cache_fallback,
                    Some(PartialCacheFallback::SparkCapacityShortfall { .. })
                ),
                "{boundary}: got {:?}",
                recovered.partial_cache_fallback
            );
            assert!(
                recovered.admitted.placement.onboard_layers >= 1,
                "{boundary}: Auto fallback must recover >= 1 whole layer via off min-1"
            );
            require_v41_tp2_local_or_partial(
                true,
                2,
                Onboard::Auto,
                recovered.admitted.placement.onboard_layers,
                false,
                boundary,
                recovered.partial_cache_fallback.as_ref(),
            )?;
        }

        // 4. Refusal hints for `require_v41_tp2_local_or_partial` stay accurate for both Auto and 0.
        let fb = PartialCacheFallback::SparkCapacityShortfall {
            detail: "spark0 short".into(),
        };
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let err_zero = require_v41_tp2_local_or_partial(
                true,
                2,
                Onboard::Layers(0),
                0,
                false,
                boundary,
                Some(&fb),
            )
            .unwrap_err()
            .to_string();
            assert!(
                err_zero.contains("RTX_EXPERT_LAYERS=0") && err_zero.contains("spark0 short"),
                "{boundary}: {err_zero}"
            );
            let err_auto = require_v41_tp2_local_or_partial(
                true,
                2,
                Onboard::Auto,
                0,
                false,
                boundary,
                Some(&fb),
            )
            .unwrap_err()
            .to_string();
            assert!(
                !err_auto.contains("Set RTX_EXPERT_LAYERS=auto") && err_auto.contains("spark0 short"),
                "{boundary}: {err_auto}"
            );
        }
        Ok(())
    }

    /// `#1750` PR 2: 2× RTX `EXPERT_SWAP_BOUNDARY=on` admission matrix across `P=0` & `P>0`,
    /// `2×4` (asymmetric straddling Spark 1 pull areas) & `2×6` (symmetric pull areas) Sparks,
    /// `2.60` (M) & `3.25` (X) bpw, `DECODE_ROWS=64` & `128`, asymmetric card slacks in BOTH
    /// directions (`rtx0 < rtx1` and `rtx1 < rtx0`), `HOST_CACHE_PLACEMENT=spark`, exact
    /// pre-pool stream-slab accounting (zero `late_extra` double-charge), `other_bytes == 0`
    /// on both GPUs, and clean fallback when Spark `#1518` export cannot fit.
    #[test]
    fn v41_dual_rtx_online_admission_matrix_zero_other_asymmetric_streams_and_fallback() -> Result<()> {
        let fitq = synthetic_v41_fitq2();
        let view = fitq.catalog.selected_view().expect("selected_view");
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let prefill_rows = 2048usize;

        // 2.60 bpw (M) TP2 half costs.
        let mut expert_costs = Vec::with_capacity(V41_ROUTED_LAYERS);
        let mut single_layer_half_bytes = 0u64;
        for layer in 0..V41_ROUTED_LAYERS {
            let h0 = fitq.catalog.fitq2_routed_layer(layer, 2, 0, false)?;
            let h1 = fitq.catalog.fitq2_routed_layer(layer, 2, 1, false)?;
            if layer == 0 {
                single_layer_half_bytes = h0.arena_bytes;
            }
            expert_costs.push(ExpertCost {
                whole: Bytes2::default(),
                half: [
                    Bytes2 { resident: h0.arena_bytes, staging: 0 },
                    Bytes2 { resident: h1.arena_bytes, staging: 0 },
                ],
                tp2: true,
                spark_ok: true,
                whole_supported: false,
            });
        }

        // 3.25 bpw (`fq3` / `fq4`, SlotClass::X) 40-layer synthetic V4.1 FITQ 2.0 catalog.
        let x_dir = tempfile::tempdir()?;
        let x_snap = x_dir.path().join("v41-x");
        {
            use cuteafd_loader_io::formats::fitq2::fixture::{
                generate_sparse_checkpoint, FixtureLinearSpec,
            };
            std::fs::create_dir_all(&x_snap)?;
            let mut signs = Vec::with_capacity(V41_ROUTED_LAYERS * (1 + V41_EXPERTS));
            let mut linears = Vec::with_capacity(V41_ROUTED_LAYERS * V41_EXPERTS * 2);
            for layer in 0..V41_ROUTED_LAYERS {
                let in_sign = format!("L{layer}.in.ffn");
                signs.push((in_sign.clone(), V41_HIDDEN, layer as i64, 0usize));
                for expert in 0..V41_EXPERTS {
                    let down_sign = format!("L{layer}.in.e{expert}.down");
                    signs.push((down_sign.clone(), V41_INTERMEDIATE, layer as i64, 0usize));
                    let code = if (layer + expert) % 4 == 0 { "fq4" } else { "fq3" };
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.ffn.experts.{expert}.gate_up"),
                        layer: layer as i64,
                        role: "expert".into(),
                        shape: [V41_INTERMEDIATE * 2, V41_HIDDEN],
                        code: code.into(),
                        sign_in: in_sign.clone(),
                        shard: 0,
                    });
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.ffn.experts.{expert}.down"),
                        layer: layer as i64,
                        role: "expert".into(),
                        shape: [V41_HIDDEN, V41_INTERMEDIATE],
                        code: code.into(),
                        sign_in: down_sign,
                        shard: 0,
                    });
                }
            }
            let sign_refs: Vec<(&str, usize, i64, usize)> =
                signs.iter().map(|(n, k, l, s)| (n.as_str(), *k, *l, *s)).collect();
            generate_sparse_checkpoint(
                &x_snap,
                1,
                V41_ROUTED_LAYERS,
                Some(Some(128)),
                &sign_refs,
                &linears,
                &[],
            );
            std::fs::write(x_snap.join("config.json"), serde_json::to_vec(&fitq.config)?)?;
        }
        let view_x = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::routed_view(&x_snap)?;
        let catalog_x = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::open_routed_catalog(view_x)?;
        let view_x_ref = catalog_x.selected_view().expect("3.25bpw selected_view");
        let layer0_x_half = catalog_x.fitq2_routed_layer(0, 2, 0, false)?.arena_bytes;
        let x_expert_costs: Vec<ExpertCost> = (0..V41_ROUTED_LAYERS)
            .map(|layer| -> Result<ExpertCost> {
                let h0 = catalog_x.fitq2_routed_layer(layer, 2, 0, false)?;
                let h1 = catalog_x.fitq2_routed_layer(layer, 2, 1, false)?;
                Ok(ExpertCost {
                    whole: Bytes2::default(),
                    half: [
                        Bytes2 { resident: h0.arena_bytes, staging: 0 },
                        Bytes2 { resident: h1.arena_bytes, staging: 0 },
                    ],
                    tp2: true,
                    spark_ok: true,
                    whole_supported: false,
                })
            })
            .collect::<Result<_>>()?;

        let (r0, r1) = (1024u64, 1024u64);
        let engram_headers = [
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r0 as usize, 256],
                byte_offset: 0,
                byte_length: r0 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r0 as usize],
                byte_offset: 0,
                byte_length: r0 * 2,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.q".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![r1 as usize, 256],
                byte_offset: 0,
                byte_length: r1 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight.scales".into(),
                dtype: cuteafd_core::DType::F16,
                shape: vec![r1 as usize],
                byte_offset: 0,
                byte_length: r1 * 2,
            },
        ];
        let engram_header_refs: Vec<_> = engram_headers.iter().collect();

        // Check `V41Recipe::stream_slabs` on 2× RTX `on`: repack stream goes into `before_delta`
        // (`[-1, -1]` for P == 0, `[+1, +1]` for P > 0) and `late_extra == [0, 0]` so
        // `adopt_measured_pool` never double-charges 2 MiB/card!
        let srv_streams = super::super::streams::ServingStreams {
            gpus: 2,
            decode_lanes: 1,
            prefill_slots: 1,
            sparks: true,
            draft_lanes: 1,
            draft_pair: true,
            dual_attention: false,
            projections: Default::default(),
            vision: None,
            host_cache: false,
            expert_usage: false,
        };
        let solved_p0 = super::super::streams::Solved::new(0, 40, None);
        let on_p0 = srv_streams.allowances_with_partial_per_gpu(solved_p0, &[-1, -1], &[0, 0])?;
        assert!(
            on_p0.iter().all(|o| o.source != super::super::streams::LATE_STREAM_SLABS),
            "2x RTX on must charge repack streams pre-pool (zero LATE_STREAM_SLABS)"
        );
        let solved_p10 = super::super::streams::Solved::new(10, 40, None);
        let on_p10 = srv_streams.allowances_with_partial_per_gpu(solved_p10, &[1, 1], &[0, 0])?;
        assert!(
            on_p10.iter().all(|o| o.source != super::super::streams::LATE_STREAM_SLABS),
            "2x RTX on P>0 must charge repack streams pre-pool (zero LATE_STREAM_SLABS)"
        );

        #[allow(clippy::type_complexity)]
        let cases: &[(&str, bool, usize, usize, usize, Onboard, i64, bool)] = &[
            // (label, use_x_325bpw, spark_ranks, decode_rows, target_equiv_layers, onboard, rtx1_minus_rtx0_gib, spark_hc)
            ("on_M_2x4_r64_10l_auto_rtx0_tight", false, 4, 64, 10, Onboard::Auto, 6, false),
            ("on_M_2x4_r128_15l_p0_rtx1_tight", false, 4, 128, 15, Onboard::Layers(0), -6, false),
            ("on_M_2x6_r64_18l_auto", false, 6, 64, 18, Onboard::Auto, 4, false),
            ("on_M_2x6_r128_24l_p10", false, 6, 128, 24, Onboard::Layers(10), 4, false),
            ("on_X_2x4_r64_10l_auto", true, 4, 64, 10, Onboard::Auto, 5, false),
            ("on_X_2x6_r128_18l_p6", true, 6, 128, 18, Onboard::Layers(6), -4, false),
            ("on_M_2x4_r64_15l_spark_hc", false, 4, 64, 15, Onboard::Auto, 4, true),
        ];

        for &(label, use_x, spark_ranks, decode_rows, equiv_layers, onboard, rtx1_delta_gib, spark_hc) in cases {
            let (cat_ref, view_ref, costs_ref, layer_half_b) = if use_x {
                (&catalog_x, view_x_ref, &x_expert_costs, layer0_x_half)
            } else {
                (&fitq.catalog, view, &expert_costs, single_layer_half_bytes)
            };
            let target_pool = 512 * 128u64;
            let zero_ws_reqs = vec![12 * mib, (decode_rows * V41_HIDDEN * 2) as u64];
            let zero_ws = (
                [12 * mib, (decode_rows * V41_HIDDEN * 2) as u64],
                zero_ws_reqs.clone(),
                false,
            );
            let pos_ws_reqs = vec![
                36 * mib,
                (prefill_rows * V41_HIDDEN * 2) as u64,
                12 * mib,
                (decode_rows * V41_HIDDEN * 2) as u64,
            ];
            let pos_ws = (
                [48 * mib, ((prefill_rows + decode_rows) * V41_HIDDEN * 2) as u64],
                pos_ws_reqs.clone(),
                false,
            );

            let fixed_base = 12 * gib;
            let kv_est = 6 * gib;
            let tight_card = fixed_base + kv_est + (equiv_layers as u64) * layer_half_b + 768 * mib;
            let extra = rtx1_delta_gib.unsigned_abs() * gib;
            let (rtx0_bytes, rtx1_bytes) = if rtx1_delta_gib >= 0 {
                (tight_card, tight_card + extra)
            } else {
                (tight_card + extra, tight_card)
            };
            let spark_cap = 120 * gib;
            let spark_parts = vec![(spark_cap, 0u64); spark_ranks];
            let spark_io = |_: usize| -> Result<u64> { Ok(128 * mib) };
            let spark_vision = vec![0u64; spark_ranks];
            let hc_mode = if spark_hc {
                HostCachePlacementMode::Spark
            } else {
                HostCachePlacementMode::Local
            };
            let prefix_quota = if spark_hc { Some(16 * gib) } else { Some(0) };

            let make_host = |_p: usize, left: &[u64], extra_host: u64| -> Result<HostFacts> {
                HostFacts::prepare_with_spark_plan_and_preflight(
                    &fitq.config,
                    &engram_header_refs,
                    None,
                    PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    V41SparkLinks {
                        active: true,
                        decode_lanes: 1,
                        decode_rows: decode_rows as u32,
                        bf16: false,
                    },
                    2,
                    rtx0_bytes.min(rtx1_bytes),
                    spark_ranks,
                    32_768,
                    16,
                    false,
                    prefix_quota,
                    spark_hc,
                    256 << 20,
                    (180 * gib, 140 * gib),
                    cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                    None,
                    extra_host,
                    hc_mode,
                    EngramPlacementMode::Local,
                    false,
                    (!left.is_empty()).then_some(left),
                    None,
                    None,
                    &|| Ok(()),
                )
            };

            let solve_dual = |host: &HostFacts,
                              onb: Onboard,
                              pool_tokens: u64,
                              partial: Option<&V41PartialCacheContract>|
             -> Result<AdmittedV41> {
                let cards = vec![(rtx0_bytes, rtx0_bytes), (rtx1_bytes, rtx1_bytes)];
                let budgets = admission::production_budgets(
                    &cards,
                    0,
                    Some((180 * gib, 140 * gib)),
                    0,
                    &vec![spark_cap; spark_ranks],
                )?;
                let pool = prepare_pool(PoolFacts::new(32_768, Some(pool_tokens), 512))?;
                let counts = match onb {
                    Onboard::Layers(p) => Some(vec![p]),
                    Onboard::Auto => None,
                };
                let mut owners = vec![
                    Owner::weights(0, Category::Weights, "backbone0", fixed_base),
                    Owner::weights(1, Category::Weights, "backbone1", fixed_base),
                ];
                owners.extend(host.owners.clone());
                let mut prepared = ProductionInput {
                    blas: Vec::new(),
                    expert_usage: false,
                    config: &fitq.config,
                    gpus: 2,
                    context: 32_768,
                    pool,
                    prefill: PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    concurrency: 16,
                    retained_turns: 0,
                    replicated: false,
                    spark_ranks,
                    onboard_minimum: 0,
                    onboard_counts: counts,
                    experts: costs_ref.clone(),
                    workspace: pos_ws_reqs.clone(),
                    owners,
                    weight_arenas: Vec::new(),
                    startup: Vec::new(),
                    allowances: host.estimates.clone(),
                    streams: Some(srv_streams),
                    draft: None,
                    encoders: Vec::new(),
                    media_cache_bytes: 0,
                    resident_weight_limit: u64::MAX,
                    spark_reply_formats: Default::default(),
                    operation: Operation::Serving,
                    budgets,
                }
                .prepare()?;
                if let Some(contract) = partial {
                    prepared = prepared.with_partial_expert_cache(contract.clone());
                }
                let req = admission::production_request(
                    32_768,
                    Some(pool_tokens),
                    onb,
                    PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    Operation::Serving,
                    u64::MAX,
                    Default::default(),
                );
                Ok(prepared.admit(req)?)
            };

            let p1_init_p = match onboard {
                Onboard::Layers(p) => p,
                Onboard::Auto => equiv_layers.min(39),
            };
            let p1_layers: Vec<usize> = admission::spark_expert_layers(cat_ref, p1_init_p).collect();
            let p1_left = admission::v41_spark_leftover_bytes(
                cat_ref,
                &spark_parts,
                &p1_layers,
                1,
                128 * mib,
                &spark_vision,
            )?;
            let p1_host = make_host(p1_init_p, &p1_left, 0)?;
            let p1_admitted = solve_dual(&p1_host, onboard, target_pool, None)?;
            assert_eq!(p1_admitted.placement.pool_tokens, target_pool, "{label}");

            let on_swap = ExpertSwapOptions {
                boundary: ExpertSwapBoundary::On,
                ..Default::default()
            };
            let ctx = V41ExpertSwapContext {
                catalog: cat_ref,
                view: view_ref,
                gpus: 2,
                spark_ranks,
                decode_rows,
                prefill_rows,
                onboard,
                onboard_minimum: 0,
                resident_weight_limit: u64::MAX,
                swap: &on_swap,
                zero_pinned_workspace: zero_ws,
                positive_pinned_workspace: pos_ws,
                spark_capacity_parts: &spark_parts,
                prefill_waves: 1,
                spark_io_for_onboard: &spark_io,
                spark_vision_per_rank: &spark_vision,
            };
            let out = admit_v41_with_expert_swap(
                &ctx,
                p1_admitted,
                p1_host,
                p1_left,
                |p, left, extra| make_host(p, left, extra),
                |h, locked_pool, p, contract| {
                    solve_dual(h, Onboard::Layers(p), locked_pool, Some(contract))
                },
            )?;

            let cache = out
                .partial_expert_cache
                .as_ref()
                .with_context(|| format!("{label}: expected admitted 2x RTX on cache, got fallback {:?}", out.partial_cache_fallback))?;
            assert!(out.partial_cache_fallback.is_none(), "{label}");
            assert_eq!(cache.rtx_world(), 2, "{label}");
            assert!(cache.card1.is_some(), "{label}");
            assert_eq!(out.admitted.placement.pool_tokens, target_pool, "{label}");

            let online = cache
                .online
                .as_ref()
                .with_context(|| format!("{label}: EXPERT_SWAP_BOUNDARY=on must admit online sizing"))?;
            assert_eq!(online.sizing.rtx_world(), 2, "{label}");
            assert_eq!(online.sizing.spark_world, spark_ranks, "{label}");
            let pull0 = online.sizing.card_pull(0)?.pull_area_logical_bytes;
            let pull1 = online.sizing.card_pull(1)?.pull_area_logical_bytes;
            if spark_ranks == 4 {
                // On 4 Sparks ([640, 640, 512, 512]), GPU 1 overlaps Sparks {1, 2, 3} (1664 cols)
                // while GPU 0 overlaps Sparks {0, 1} (1280 cols) -> GPU 1 pull area > GPU 0!
                assert!(
                    pull1 > pull0,
                    "{label}: 4-Spark GPU 1 straddling pull area ({pull1}) must exceed GPU 0 ({pull0})"
                );
            } else {
                // On 6 Sparks ([384; 6]), GPU 0 overlaps {0,1,2} and GPU 1 overlaps {3,4,5} (1152 cols each).
                assert_eq!(
                    pull0, pull1,
                    "{label}: 6-Spark GPU 0 and GPU 1 pull areas must match"
                );
            }

            // Identical descriptor maps and bitsets on both cards, `other_bytes == 0`,
            // `OWNER_PULL_AREA` on BOTH GPUs, `split_hot_shared` ONLY on GPU 1, zero `LATE_STREAM_SLABS`!
            let l0 = cache.card_rtx_layers(0)?;
            let l1 = cache.card_rtx_layers(1)?;
            assert_eq!(l0.len(), l1.len(), "{label}");
            for ((id0, st0), (id1, st1)) in l0.iter().zip(l1.iter()) {
                assert_eq!(id0, id1, "{label}");
                assert_eq!(st0.descriptor_map, st1.descriptor_map, "{label} layer {id0}");
                assert_eq!(st0.resident_bitset(), st1.resident_bitset(), "{label} layer {id0}");
            }
            for gpu in 0..2 {
                let items = &out.admitted.placement.items[gpu];
                assert!(
                    items.iter().all(|i| i.group != "other"),
                    "{label}: GPU {gpu} had 'other' owner: {items:?}"
                );
                assert!(
                    items.iter().any(|i| i.group == cuteafd_core::expert_cache::OWNER_PULL_AREA),
                    "{label}: GPU {gpu} missing OWNER_PULL_AREA"
                );
                assert!(
                    items.iter().all(|i| i.group != super::super::streams::LATE_STREAM_SLABS),
                    "{label}: 2x RTX GPU {gpu} must not charge LATE_STREAM_SLABS for pre-pool repack stream"
                );
            }
            let alloc_ids: BTreeSet<&str> = out
                .admitted
                .solved
                .facts
                .allocations
                .iter()
                .map(|a| a.id.as_str())
                .collect();
            assert!(!alloc_ids.contains("v41.expert_cache.0.split_hot_shared"), "{label}");
            assert!(alloc_ids.contains("v41.expert_cache.1.split_hot_shared"), "{label}");
            assert!(alloc_ids.contains("v41.expert_cache.0.pull_area"), "{label}");
            assert!(alloc_ids.contains("v41.expert_cache.1.pull_area"), "{label}");
            if spark_hc {
                assert!(out.host.spark_host_cache_active, "{label}");
            }
        }

        // Fallback test on 2× RTX `on`: tight Spark capacity where the 40-layer baseline fits
        // WITHOUT `#1518` Spark export, but adding Spark export overflows -> clean fallback!
        {
            let spark_ranks = 4usize;
            let all_40: Vec<usize> = (0..40).collect();
            let base_spark_need = admission::v41_spark_leftover_bytes(
                &fitq.catalog,
                &vec![(120 * gib, 0u64); spark_ranks],
                &all_40,
                1,
                128 * mib,
                &vec![0u64; spark_ranks],
            )?;
            // Give each Spark ONLY 64 KiB above the 40-layer `off` baseline (strictly below `#1518`
            // Spark export arena/registration bytes so `on` falls back cleanly while `off` fits!).
            let tight_cap = (120 * gib) - base_spark_need[0] + (64 << 10);
            let tight_parts = vec![(tight_cap, 0u64); spark_ranks];
            let spark_io = |_: usize| -> Result<u64> { Ok(128 * mib) };
            let spark_vision = vec![0u64; spark_ranks];
            let target_pool = 512 * 128u64;
            let fixed_base = 12 * gib;
            let rtx_b = 56 * gib;
            let zero_ws = ([12 * mib, (64 * V41_HIDDEN * 2) as u64], vec![12 * mib, (64 * V41_HIDDEN * 2) as u64], false);
            let pos_ws = ([48 * mib, ((prefill_rows + 64) * V41_HIDDEN * 2) as u64], vec![36 * mib, (prefill_rows * V41_HIDDEN * 2) as u64, 12 * mib, (64 * V41_HIDDEN * 2) as u64], false);
            let make_host = |_p: usize, left: &[u64], extra_host: u64| -> Result<HostFacts> {
                HostFacts::prepare_with_spark_plan_and_preflight(
                    &fitq.config, &engram_header_refs, None,
                    PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    V41SparkLinks { active: true, decode_lanes: 1, decode_rows: 64, bf16: false },
                    2, rtx_b, spark_ranks, 32_768, 16, false, Some(0), false, 256 << 20,
                    (180 * gib, 140 * gib),
                    cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                    None, extra_host, HostCachePlacementMode::Local, EngramPlacementMode::Local,
                    false, (!left.is_empty()).then_some(left), None, None, &|| Ok(()),
                )
            };
            let solve_dual = |host: &HostFacts, onb: Onboard, pool_tokens: u64, partial: Option<&V41PartialCacheContract>| -> Result<AdmittedV41> {
                let cards = vec![(rtx_b, rtx_b); 2];
                let budgets = admission::production_budgets(&cards, 0, Some((180 * gib, 140 * gib)), 0, &vec![tight_cap; spark_ranks])?;
                let pool = prepare_pool(PoolFacts::new(32_768, Some(pool_tokens), 512))?;
                let counts = match onb { Onboard::Layers(p) => Some(vec![p]), Onboard::Auto => None };
                let mut owners = vec![
                    Owner::weights(0, Category::Weights, "backbone0", fixed_base),
                    Owner::weights(1, Category::Weights, "backbone1", fixed_base),
                ];
                owners.extend(host.owners.clone());
                let mut prepared = ProductionInput {
                    blas: Vec::new(), expert_usage: false, config: &fitq.config, gpus: 2, context: 32_768,
                    pool, prefill: PrefillShape { rows: prefill_rows as u64, waves: 1 }, concurrency: 16,
                    retained_turns: 0, replicated: false, spark_ranks, onboard_minimum: 0, onboard_counts: counts,
                    experts: expert_costs.clone(), workspace: pos_ws.1.clone(), owners, weight_arenas: Vec::new(),
                    startup: Vec::new(), allowances: host.estimates.clone(), streams: Some(srv_streams),
                    draft: None, encoders: Vec::new(), media_cache_bytes: 0, resident_weight_limit: u64::MAX,
                    spark_reply_formats: Default::default(), operation: Operation::Serving, budgets,
                }.prepare()?;
                if let Some(contract) = partial {
                    prepared = prepared.with_partial_expert_cache(contract.clone());
                }
                Ok(prepared.admit(admission::production_request(
                    32_768, Some(pool_tokens), onb, PrefillShape { rows: prefill_rows as u64, waves: 1 },
                    Operation::Serving, u64::MAX, Default::default(),
                ))?)
            };
            let p1_left = admission::v41_spark_leftover_bytes(&fitq.catalog, &tight_parts, &all_40, 1, 128 * mib, &spark_vision)?;
            let p1_host = make_host(0, &p1_left, 0)?;
            let p1_admitted = solve_dual(&p1_host, Onboard::Layers(0), target_pool, None)?;
            let on_swap = ExpertSwapOptions { boundary: ExpertSwapBoundary::On, ..Default::default() };
            let ctx = V41ExpertSwapContext {
                catalog: &fitq.catalog, view, gpus: 2, spark_ranks, decode_rows: 64, prefill_rows,
                onboard: Onboard::Layers(0), onboard_minimum: 0, resident_weight_limit: u64::MAX,
                swap: &on_swap, zero_pinned_workspace: zero_ws, positive_pinned_workspace: pos_ws.clone(),
                spark_capacity_parts: &tight_parts, prefill_waves: 1,
                spark_io_for_onboard: &spark_io, spark_vision_per_rank: &spark_vision,
            };
            let fb_out = admit_v41_with_expert_swap(
                &ctx, p1_admitted, p1_host, p1_left,
                |p, left, extra| make_host(p, left, extra),
                |h, locked_pool, p, contract| solve_dual(h, Onboard::Layers(p), locked_pool, Some(contract)),
            )?;
            assert!(fb_out.partial_expert_cache.is_none(), "tight Spark export must fall back cleanly");
            assert!(
                matches!(fb_out.partial_cache_fallback, Some(PartialCacheFallback::SparkCapacityShortfall { .. })),
                "expected SparkCapacityShortfall fallback, got {:?}",
                fb_out.partial_cache_fallback
            );
        }
        Ok(())
    }
}
