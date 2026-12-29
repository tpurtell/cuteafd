//! Qwen4 MoE (`qwen4_moe`) thin FITQ 2.0 expert-paging adapter (`#1576`):
//! default-off `EXPERT_SWAP_BOUNDARY=off|static|on` wired verbatim onto the shared
//! `cuteafd-core::expert_cache` and `cuteafd-loader-placement::placement::expert_cache`
//! infrastructure with exact `other_bytes == 0` admission and fail-closed guards.

use super::{
    offline_capacity_manifest, solve_fitq2_memory_layout_inner, Fitq2DraftAdmission,
    Fitq2LiveSamples, ProgramBankVerification, Qwen4Fitq2Catalog, Qwen4Fitq2MemoryTable,
    Qwen4Fitq2StagingPlan, Qwen4Fitq2Topology,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{
    expert_cache::{
        plan_balanced_static_startup_fill, ExpertSwapBoundary, StartupFillBudget, StartupFillPlan,
        StartupLayerSpec, PRIORITY_TIER_STANDARD, V1_MAX_LOCAL_SLOTS_PER_LAYER,
    },
    memory_layout::MemoryLayout,
    unqualified_work::UnqualifiedWorkWarning,
    Exl3RowPolicy, ExpertGeometry, RouteStagingSize,
};
use cuteafd_loader_io::formats::{
    exl3_contract::{mtp, routed},
    fitq2::Kind,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        plan_fitq2_static_startup_fill, rank_arena_layout, resident_accounting, ExpertTileOrder,
        Fitq2RoutedAbi, ResidentAccounting, RoutedLayerStaging,
    },
    placement::{
        expert_cache::{
            extract_online_expert_codes, fitq2_startup_layer_specs, Fitq2OnlineCacheAdmission,
            Fitq2PartialCacheAdmission, Fitq2SplitWorkSizing, OnlinePullPlanSizing,
        },
        fitq2_admission::{lacks_memory, rising},
        planner::Refusal,
    },
    plan::{
        checkpoint::CheckpointView,
        fitq_decode::RoutedPrograms,
        fitq_prefill::Policy,
    },
    serving_capacity::{
        exl3_rtx_output_bytes, Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout,
        WeightArenaLayout,
    },
};
use cuteafd_loader_plan::plan::{
    encoder::EncoderPlacement,
    family::Hint,
    fitq_bank::{load_installed_manifests, package_root_beside, OfflineRecipe},
    layout::LayoutOptions,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Opt-in `#1576` `EXPERT_SWAP_BOUNDARY=static|on` configuration for Qwen4 MoE FITQ 2.0 admission.
#[derive(Debug, Clone, Default)]
pub struct Qwen4ExpertSwapOptions {
    pub boundary: ExpertSwapBoundary,
    /// Optional diagnostic byte cap on the partial expert cache arena.
    pub budget_bytes: Option<u64>,
    /// Optional diagnostic per-layer expert preference permutation.
    pub ranking: Option<BTreeMap<usize, Vec<usize>>>,
}

/// Load a diagnostic `--expert-static-ranking-json` map (`{"<layer_id>": [<expert_id>, ...]}`),
/// rejecting duplicate parsed numeric layer IDs (such as `"1"` and `"01"`).
pub fn load_expert_static_ranking(path: &Path) -> Result<BTreeMap<usize, Vec<usize>>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading --expert-static-ranking-json {}", path.display()))?;
    let parsed: BTreeMap<String, Vec<usize>> = serde_json::from_str(&raw)
        .with_context(|| format!("parsing --expert-static-ranking-json {}", path.display()))?;
    let mut out = BTreeMap::new();
    for (k, v) in parsed {
        let layer_id: usize = k
            .parse()
            .with_context(|| format!("invalid layer key {k:?} in {}", path.display()))?;
        if out.insert(layer_id, v).is_some() {
            bail!(
                "duplicate numeric layer id {layer_id} (key {k:?}) in --expert-static-ranking-json {}",
                path.display()
            );
        }
    }
    Ok(out)
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted whenever `EXPERT_SWAP_BOUNDARY != off` on
/// Qwen4 MoE until `#1577` live GPU qualification clears it.
pub fn expert_swap_unqualified_warning(
    boundary: ExpertSwapBoundary,
    sparks: usize,
) -> UnqualifiedWorkWarning {
    UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        "qwen4_moe",
        format!("boundary={boundary}/1xRTX+{sparks}xSpark"),
        "Qwen4 MoE EXPERT_SWAP_BOUNDARY is implemented under #1576 and pending live GPU qualification (#1577)",
    )
}

/// Why an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off` placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4PartialCacheFallback {
    /// All routed layers already live on cards (`onboard_layers >= total_layers`).
    AllLayersOnCards,
    /// GPU 0 had insufficient VRAM above the locked KV pool for split/pull buffers or partial experts.
    CardVramShortfall { detail: String },
    /// One or more Sparks lacked capacity for the remote expert layers plus online export buffers.
    SparkCapacityShortfall { detail: String },
    /// Another non-GPU / non-Spark budget (e.g. pinned host memory) lacked headroom.
    HostOrOtherShortfall { detail: String },
}

/// Returns `true` iff any cause in `err` is a memory-capacity planner [`Refusal`].
pub fn is_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.downcast_ref::<Refusal>().is_some_and(lacks_memory))
}

/// Returns `true` iff `refusal` (recursing into `Refusal::FullContextShortfall { limiting, .. }`)
/// attributes the memory limit to a Spark budget.
pub fn refusal_is_spark_capacity(refusal: &Refusal) -> bool {
    match refusal {
        Refusal::Capacity { budget, .. } => budget.starts_with("spark"),
        Refusal::FullContextShortfall { limiting, .. } => refusal_is_spark_capacity(limiting),
        _ => false,
    }
}

/// Returns `true` iff any cause in `err` attributes a capacity shortfall to a Spark budget.
pub fn is_spark_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.downcast_ref::<Refusal>().is_some_and(refusal_is_spark_capacity))
}

/// Classify a planner [`Refusal`] into a structured [`Qwen4PartialCacheFallback`], recursing into
/// `Refusal::FullContextShortfall { limiting, .. }` so Spark shortfalls never falsely blame card VRAM.
pub fn classify_refusal(refusal: &Refusal, detail: String) -> Qwen4PartialCacheFallback {
    match refusal {
        Refusal::Capacity { budget, .. } if budget.starts_with("spark") => {
            Qwen4PartialCacheFallback::SparkCapacityShortfall { detail }
        }
        Refusal::Capacity { budget, .. } if budget.starts_with("rtx") => {
            Qwen4PartialCacheFallback::CardVramShortfall { detail }
        }
        Refusal::FullContextShortfall { limiting, .. } => classify_refusal(limiting, detail),
        Refusal::PoolExceedsMemoryBound { .. } | Refusal::ResidentWeightLimit { .. } => {
            Qwen4PartialCacheFallback::CardVramShortfall { detail }
        }
        _ => Qwen4PartialCacheFallback::HostOrOtherShortfall { detail },
    }
}

/// Classify an `anyhow::Error` from a partial-cache dry run into a structured
/// [`Qwen4PartialCacheFallback`].
pub fn classify_shortfall(err: &anyhow::Error) -> Qwen4PartialCacheFallback {
    let detail = format!("{err:#}");
    for cause in err.chain() {
        if let Some(refusal) = cause.downcast_ref::<Refusal>() {
            return classify_refusal(refusal, detail);
        }
    }
    Qwen4PartialCacheFallback::CardVramShortfall { detail }
}

/// Render a human-readable `cuteafd plan --layout` note explaining why `EXPERT_SWAP_BOUNDARY`
/// fell back to whole-layer placement.
pub fn format_partial_cache_fallback_note(
    mode: ExpertSwapBoundary,
    fallback: Option<&Qwen4PartialCacheFallback>,
    pool_tokens: u64,
    held: usize,
) -> String {
    match fallback {
        Some(Qwen4PartialCacheFallback::SparkCapacityShortfall { detail }) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: Spark capacity could not fit online expert export allocations ({detail}); kept whole-layer placement (use EXPERT_SWAP_BOUNDARY=static or add Spark headroom)"
        ),
        Some(Qwen4PartialCacheFallback::CardVramShortfall { detail }) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: insufficient card VRAM above the {pool_tokens} token KV pool ({detail}; off onboard_layers={held}); kept whole-layer placement (set POOL_TOKENS below {pool_tokens} to budget card VRAM for partial experts)"
        ),
        Some(Qwen4PartialCacheFallback::HostOrOtherShortfall { detail }) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: host/staging capacity could not fit partial cache staging ({detail}); kept whole-layer placement"
        ),
        Some(Qwen4PartialCacheFallback::AllLayersOnCards) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: all {held} routed layers already live on cards; kept whole-layer placement"
        ),
        None => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: fell back to whole-layer placement (off onboard_layers={held})"
        ),
    }
}

/// Unified `#1576` partial/online expert cache contract passed into
/// `solve_fitq2_memory_layout_inner` (`None` in default `off` mode).
#[derive(Debug, Clone)]
pub struct Fitq2PartialCacheContract {
    pub pinned_layers: usize,
    /// Unified single-card weight arena covering whole-pinned `0..pinned_layers` plus
    /// partial-cached remote layers (`None` during `P == 0` zero-partial dry-run).
    pub arena_layout: Option<WeightArenaLayout>,
    /// Exact row capacity bound on GPU 0 RTX expert workspace (`decode_rows` when `P == 0`,
    /// `bound_rows` when `P > 0`).
    pub workspace_rows: usize,
    pub card_workspace: [u64; 2],
    pub card_scratch: Vec<u64>,
    pub rtx_routed_policy: RoutedPrograms,
    pub split: Fitq2SplitWorkSizing,
    pub online: Option<OnlinePullPlanSizing>,
}

/// Result of Qwen4 MoE FITQ 2.0 admission honoring `EXPERT_SWAP_BOUNDARY=off|static|on`.
#[derive(Debug, Clone)]
pub struct AdmittedQwen4Fitq2Layout {
    pub memory_layout: MemoryLayout,
    pub fits: bool,
    pub hints: Vec<Hint>,
    pub partial_expert_cache: Option<Fitq2PartialCacheAdmission>,
    pub partial_cache_fallback: Option<Qwen4PartialCacheFallback>,
}

/// Extra coordinator pinned host staging bytes required when masked Spark decode routes
/// (`RouteStaging::with_masks`, `#1520` §5.4) are enabled across `waves` wave slots.
pub fn masked_spark_route_staging_delta(
    bound_rows: usize,
    topk: usize,
    hidden: usize,
    waves: usize,
) -> Result<u64> {
    let row_bytes = u64::try_from(hidden)?
        .checked_mul(2)
        .context("masked Spark row_bytes overflow")?;
    let rows = u64::try_from(bound_rows)?;
    let topk = u64::try_from(topk)?;
    let unmasked = RouteStagingSize::compute(rows, topk, row_bytes, false)?;
    let masked = RouteStagingSize::compute(rows, topk, row_bytes, true)?;
    let delta = masked
        .bytes
        .checked_sub(unmasked.bytes)
        .context("masked Spark staging smaller than unmasked")?;
    delta
        .checked_mul(u64::try_from(waves.max(1))?)
        .context("masked Spark staging wave delta overflow")
}

/// Fail-closed validation of `EXPERT_SWAP_BOUNDARY` for a Qwen4 MoE native FITQ 2.0 launch.
pub fn validate_qwen4_expert_swap(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    tile_order: Option<ExpertTileOrder>,
    has_draft: bool,
    swap: &Qwen4ExpertSwapOptions,
) -> Result<()> {
    let boundary = swap.boundary;
    if !boundary.is_enabled() {
        ensure!(
            swap.budget_bytes.is_none() && swap.ranking.is_none(),
            "expert static diagnostic overrides require EXPERT_SWAP_BOUNDARY=static or on"
        );
        return Ok(());
    }

    ensure!(
        topology.rtx_ranks == 1,
        "Qwen4 MoE EXPERT_SWAP_BOUNDARY={boundary} requires 1 coordinator GPU (TP2 is not supported in v1)"
    );
    ensure!(
        topology.spark_ranks > 0,
        "Qwen4 MoE EXPERT_SWAP_BOUNDARY={boundary} requires active Sparks (1, 2, 4, or 8 Sparks for static; 1, 2, or 4 pure-TP Sparks for on)"
    );
    ensure!(
        topology.onboard_layers < topology.total_layers,
        "Qwen4 MoE EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer \
         (onboard_layers={} pins all {} routed layers)",
        topology.onboard_layers,
        topology.total_layers
    );
    ensure!(
        catalog.routed.abi() == Fitq2RoutedAbi::Slots,
        "Qwen4 MoE EXPERT_SWAP_BOUNDARY={boundary} requires a FITQ 2.0 slot-ABI checkpoint \
         (paired ABI is not supported)"
    );
    if let Some(order) = tile_order {
        ensure!(
            order == ExpertTileOrder::InputMajor,
            "Qwen4 MoE EXPERT_SWAP_BOUNDARY={boundary} requires InputMajor tile order, got {order:?}"
        );
    }
    if boundary.is_online() {
        let part0 = topology.spark_partition(&catalog.geometry, 0)?;
        ensure!(
            part0.ep_world == 1,
            "Qwen4 MoE EXPERT_SWAP_BOUNDARY=on requires pure-TP Spark topology (1, 2, or 4 Sparks; \
             {}-Spark EP{}xTP{} online pull is not supported yet; use EXPERT_SWAP_BOUNDARY=static or 1/2/4 Sparks)",
            topology.spark_ranks,
            part0.ep_world,
            part0.tp_world
        );
        ensure!(
            !has_draft,
            "Qwen4 MoE EXPERT_SWAP_BOUNDARY=on refuses speculative drafting (DFlash2 / native MTP) \
             until Step 4 residency-independent combine preserves strict bitwise spec == decode \
             invariance; disable the drafter or use EXPERT_SWAP_BOUNDARY=static"
        );
    }
    Ok(())
}

/// Discover exact routed layer record prefixes (`model.language_model.layers.{l}.mlp` or
/// `model.layers.{l}.mlp`) from a native FITQ 2.0 manifest.
pub fn routed_layer_prefixes(
    view: &CheckpointView,
    num_layers: usize,
) -> Result<BTreeMap<usize, String>> {
    let manifest = view
        .fitq2()
        .context("Qwen4 MoE FITQ 2.0 routed_layer_prefixes requires fitq_manifest.json")?;
    let mut prefixes = BTreeMap::new();
    for (name, rec) in &manifest.records {
        if !matches!(rec.kind, Kind::Linear { .. }) || mtp(name, num_layers) || !routed(name) {
            continue;
        }
        let Some((layer_prefix, _)) = name.split_once(".experts.") else {
            bail!("{name}: routed FITQ 2.0 record missing .experts. separator");
        };
        let layer_token = layer_prefix
            .strip_prefix("model.language_model.layers.")
            .or_else(|| layer_prefix.strip_prefix("model.layers."))
            .and_then(|s| s.split('.').next())
            .with_context(|| format!("{name}: cannot extract Qwen4 MoE layer index"))?;
        let layer: usize = layer_token
            .parse()
            .with_context(|| format!("{name}: invalid Qwen4 MoE layer index {layer_token}"))?;
        ensure!(
            layer < num_layers,
            "{name}: layer {layer} out of range (num_layers={num_layers})"
        );
        if let Some(prev) = prefixes.get(&layer) {
            ensure!(
                prev == layer_prefix,
                "layer {layer}: conflicting routed prefixes ({prev} vs {layer_prefix})"
            );
        } else {
            prefixes.insert(layer, layer_prefix.to_owned());
        }
    }
    for layer in 0..num_layers {
        ensure!(
            prefixes.contains_key(&layer),
            "Qwen4 MoE FITQ 2.0 manifest missing routed layer {layer} prefix"
        );
    }
    Ok(prefixes)
}

/// Compute exact single-card RTX expert workspace `[scratch, output]` and per-request scratch list
/// for `workspace_rows` (`decode_rows` when `P == 0`, `bound_rows` when `P > 0`).
pub fn rtx_partial_workspace_for_rows(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    workspace_rows: usize,
    rtx_prefill: Policy,
) -> Result<([u64; 2], Vec<u64>, RoutedPrograms)> {
    ensure!(
        topology.rtx_ranks == 1,
        "rtx_partial_workspace_for_rows requires 1 coordinator RTX rank"
    );
    ensure!(
        (1..=topology.bound_rows()).contains(&workspace_rows),
        "rtx_partial_workspace_for_rows workspace_rows {workspace_rows} outside 1..={}",
        topology.bound_rows()
    );
    let geometry = ExpertGeometry::QWEN4_MOE;
    let part = topology.rtx_partition(&catalog.geometry, 0)?;
    let programs = topology.routed_programs(catalog.routed, rtx_prefill);
    let caps = programs.capacities(Exl3RowPolicy::for_geometry(geometry), workspace_rows)?;
    let pkg_root = package_root_beside(manifest_path, &catalog.package_name())?;
    let rtx_dir = pkg_root.join(&part.layout_name);
    let manifests = if rtx_dir.is_dir() {
        load_installed_manifests(&rtx_dir, &caps, programs)?
    } else {
        caps.iter()
            .map(|&cap| {
                offline_capacity_manifest(
                    OfflineRecipe::Slots { spark: false },
                    part.width,
                    part.expert_count,
                    cap,
                    programs.a8_decode(cap) || rtx_prefill.routed_a8(cap),
                )
            })
            .collect()
    };
    let ws_layout = Exl3WorkspaceLayout::from_manifests_with_align(
        &manifests,
        false,
        Exl3Epilogue::Sum,
        Exl3WorkspaceAlign::for_rtx_geometry(geometry),
    )
    .map_err(|e| anyhow::anyhow!("Qwen4 MoE partial RTX workspace layout: {e}"))?;
    let scratch = ws_layout
        .bytes()
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE partial RTX workspace layout: {e}"))?;
    let requests: Vec<u64> = ws_layout.owners.iter().map(|o| o.bytes).collect();
    let output = exl3_rtx_output_bytes(workspace_rows as u64, catalog.geometry.hidden as u64)?;
    Ok(([scratch, output], requests, programs))
}

/// Balanced `#1520` / `#1576` startup fill across Qwen4 MoE's non-pinned routed layers on GPU 0,
/// reusing the shared `fitq2_startup_layer_specs`, `plan_balanced_static_startup_fill`, and
/// `plan_fitq2_static_startup_fill` infrastructure verbatim.
#[allow(clippy::too_many_arguments)]
pub fn plan_qwen4_balanced_partial_fill(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    pinned_whole: &BTreeSet<usize>,
    budget: &StartupFillBudget,
    rtx_a8: bool,
    tile_order: ExpertTileOrder,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
) -> Result<(
    StartupFillPlan,
    Vec<(usize, RoutedLayerStaging)>,
    Vec<StartupLayerSpec>,
)> {
    let prefixes = routed_layer_prefixes(view, catalog.geometry.layers)?;
    let layer_entries: Vec<(usize, String, u8, bool)> = (0..catalog.geometry.layers)
        .map(|layer| {
            let prefix = prefixes[&layer].clone();
            (layer, prefix, PRIORITY_TIER_STANDARD, pinned_whole.contains(&layer))
        })
        .collect();
    let specs = fitq2_startup_layer_specs(view, &layer_entries, 1, 0)?;
    let fill_plan = plan_balanced_static_startup_fill(&specs, budget, expert_order)?;
    let staged = plan_fitq2_static_startup_fill(
        view,
        &fill_plan,
        &prefixes,
        1,
        0,
        rtx_a8,
        tile_order,
    )?;
    Ok((fill_plan, staged, specs))
}

/// Recompute exact `#1061` cluster [`ResidentAccounting`] (`other_bytes == 0`) replacing GPU 0's
/// whole-only routed layers with the admitted unified partial+pinned `cache.rtx_layers`.
pub fn partial_cache_resident_accounting(
    staging: &Qwen4Fitq2StagingPlan,
    catalog: &Qwen4Fitq2Catalog,
    cache: &Fitq2PartialCacheAdmission,
) -> Result<ResidentAccounting> {
    ensure!(
        staging.topology.rtx_ranks == 1,
        "partial_cache_resident_accounting requires 1 RTX rank"
    );
    let owners = staging.topology.layer_owners(staging.split_cut)?;
    let (exact_arenas, _) = catalog.exact_coordinator_arenas(&owners, 1, true)?;
    let all_routed_refs: Vec<&RoutedLayerStaging> = cache
        .rtx_layers
        .iter()
        .map(|(_, l)| l)
        .chain(
            staging
                .spark_routed
                .iter()
                .flat_map(|layers| layers.iter().map(|(_, l)| l)),
        )
        .collect();
    let mut acc = resident_accounting(&staging.rtx_exact[0], &staging.rtx_dense[0], &all_routed_refs)?;
    acc.set_resident_exact_bytes(exact_arenas[0].bytes() as u64)?;
    acc.validate()?;
    Ok(acc)
}

/// Solve Qwen4 MoE native FITQ 2.0 memory admission honoring `swap.boundary`:
/// - `Off`: 100% identical to [`super::solve_fitq2_memory_layout_with_draft`] (`partial_expert_cache = None`).
/// - `Static` / `On`: runs exact 2-pass discovery -> zero-partial dry-run at locked `pool_tokens*` ->
///   balanced startup fill convergence (`other_bytes == 0`), failing closed on unsupported
///   topologies/formats/speculation and filtering complete layers (`resident_experts.is_none()`)
///   out of online swapping (`253152d6ee`).
#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout_with_swap(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &Path,
    spark_budget_fallback: Option<u64>,
    live: Fitq2LiveSamples<'_>,
    draft: Option<Fitq2DraftAdmission<'_>>,
    encoder: Option<&EncoderPlacement>,
    swap: &Qwen4ExpertSwapOptions,
) -> Result<AdmittedQwen4Fitq2Layout> {
    let boundary = swap.boundary;
    if !boundary.is_enabled() {
        validate_qwen4_expert_swap(catalog, topology, Some(bank.tile_order), draft.is_some(), swap)?;
        let (memory_layout, fits, hints, _) = solve_fitq2_memory_layout_inner(
            catalog,
            topology,
            bank,
            table,
            staging,
            layout,
            manifest_path,
            spark_budget_fallback,
            live,
            draft,
            encoder,
            None,
        )?;
        return Ok(AdmittedQwen4Fitq2Layout {
            memory_layout,
            fits,
            hints,
            partial_expert_cache: None,
            partial_cache_fallback: None,
        });
    }

    validate_qwen4_expert_swap(catalog, topology, Some(bank.tile_order), draft.is_some(), swap)?;
    let online_mode = boundary.is_online();
    let cfg = &catalog.geometry;

    // Pass 1: exact `Off` discovery to lock target KV pool (`pool_tokens*`) and audit baseline.
    let (mut pass1_layout, pass1_fits, pass1_hints, _) = solve_fitq2_memory_layout_inner(
        catalog,
        topology,
        bank,
        table,
        staging,
        layout,
        manifest_path,
        spark_budget_fallback,
        live,
        draft,
        encoder,
        None,
    )?;
    if !pass1_fits {
        return Ok(AdmittedQwen4Fitq2Layout {
            memory_layout: pass1_layout,
            fits: false,
            hints: pass1_hints,
            partial_expert_cache: None,
            partial_cache_fallback: None,
        });
    }
    let target_pool_tokens = pass1_layout.pool_tokens;
    let ref_off_onboard_layers = topology.onboard_layers;
    let ref_off_arena_bytes = table.rtx_ranks[0]
        .routed_arena
        .as_ref()
        .map_or(0, |a| a.bytes() as u64);
    if ref_off_onboard_layers >= topology.total_layers {
        let fb = Qwen4PartialCacheFallback::AllLayersOnCards;
        pass1_layout.notes.push(format_partial_cache_fallback_note(
            boundary,
            Some(&fb),
            target_pool_tokens,
            ref_off_onboard_layers,
        ));
        return Ok(AdmittedQwen4Fitq2Layout {
            memory_layout: pass1_layout,
            fits: true,
            hints: pass1_hints,
            partial_expert_cache: None,
            partial_cache_fallback: Some(fb),
        });
    }

    let pinned_p = topology.onboard_layers;
    let remote_count = topology.total_layers - pinned_p;
    let workspace_rows = if pinned_p == 0 {
        topology.decode_rows
    } else {
        topology.bound_rows()
    };
    let rtx_prefill = if pinned_p == 0 {
        Policy::Exact
    } else {
        bank.resolved_prefill.rtx_routed
    };
    let (card_workspace, card_scratch, rtx_routed_policy) =
        rtx_partial_workspace_for_rows(catalog, topology, manifest_path, workspace_rows, rtx_prefill)?;
    let rtx_a8 = rtx_routed_policy.staging_policy() == Policy::Int8;
    let split = Fitq2SplitWorkSizing::compute(
        topology.decode_rows,
        cfg.hidden,
        cfg.topk,
        cfg.experts,
        remote_count,
    )?;
    let whole_staged = staging.rtx_routed[0].clone();
    let dry_arena = if whole_staged.is_empty() {
        None
    } else {
        Some(rank_arena_layout(0, "fitq2", &rising(&whole_staged))?)
    };

    let mut locked_layout = layout.clone();
    locked_layout.pool_tokens = Some(target_pool_tokens);

    let fallback_to_off = |mut pass1: MemoryLayout, fb: Qwen4PartialCacheFallback| {
        pass1.notes.push(format_partial_cache_fallback_note(
            boundary,
            Some(&fb),
            target_pool_tokens,
            ref_off_onboard_layers,
        ));
        AdmittedQwen4Fitq2Layout {
            memory_layout: pass1,
            fits: true,
            hints: pass1_hints.clone(),
            partial_expert_cache: None,
            partial_cache_fallback: Some(fb),
        }
    };

    // Pass 1b: exact zero-partial dry-run at `(pinned_p, target_pool_tokens)` to measure true
    // GPU 0 slack. If `online_mode` fails capacity shortfall with online pull/export owners
    // included, retry an owner-free dry-run (`dry_omitted_online = true`) and accept it in Pass 2
    // ONLY if every cached remote layer fills 100% completely (`swappable_layer_ids.is_empty()`),
    // so Pass 2 strips online owners anyway (`253152d6ee`).
    let run_dry = |include_online: bool| -> Result<(
        Option<(MemoryLayout, Option<OnlinePullPlanSizing>)>,
        Option<Qwen4PartialCacheFallback>,
    )> {
        let online_sizing = if include_online {
            Some(OnlinePullPlanSizing::compute(
                view,
                cfg.hidden,
                cfg.moe_intermediate,
                cfg.experts,
                true,
                topology.spark_ranks,
                remote_count,
            )?)
        } else {
            None
        };
        let contract = Fitq2PartialCacheContract {
            pinned_layers: pinned_p,
            arena_layout: dry_arena.clone(),
            workspace_rows,
            card_workspace,
            card_scratch: card_scratch.clone(),
            rtx_routed_policy,
            split,
            online: online_sizing,
        };
        let (dry_layout, dry_fits, dry_hints, dry_shortfall) = solve_fitq2_memory_layout_inner(
            catalog,
            topology,
            bank,
            table,
            staging,
            &locked_layout,
            manifest_path,
            spark_budget_fallback,
            live,
            draft,
            encoder,
            Some(&contract),
        )?;
        if dry_fits && dry_layout.pool_tokens == target_pool_tokens {
            Ok((Some((dry_layout, online_sizing)), None))
        } else {
            let fb = dry_shortfall.unwrap_or_else(|| {
                let detail = dry_hints
                    .iter()
                    .map(|h| h.what.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                Qwen4PartialCacheFallback::CardVramShortfall { detail }
            });
            Ok((None, Some(fb)))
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

    let Some((dry_layout, online_sizing)) = selected_dry else {
        let reason = primary_fallback.unwrap_or_else(|| {
            Qwen4PartialCacheFallback::CardVramShortfall {
                detail: "partial expert cache dry-run did not fit".into(),
            }
        });
        return Ok(fallback_to_off(pass1_layout, reason));
    };

    let rtx0_dev = dry_layout
        .devices
        .first()
        .context("Qwen4 MoE FITQ 2.0 dry-run layout missing GPU 0")?;
    let mut slack = rtx0_dev
        .capacity_bytes
        .saturating_sub(rtx0_dev.used_bytes());
    if layout.weight_budget_bytes > 0 {
        let current_weights: u64 = rtx0_dev
            .items
            .iter()
            .filter(|i| {
                matches!(
                    i.category,
                    cuteafd_core::memory_layout::Category::Weights
                        | cuteafd_core::memory_layout::Category::Experts
                )
            })
            .map(|i| i.bytes)
            .sum();
        slack = slack.min(layout.weight_budget_bytes.saturating_sub(current_weights));
    }
    // Account for ~0.5% SM120 arena granularity + alignment overhead on the unified arena.
    let mut cache_budget = slack.saturating_mul(995) / 1000;
    if let Some(cap_bytes) = swap.budget_bytes {
        cache_budget = cache_budget.min(cap_bytes);
    }

    let pinned_set: BTreeSet<usize> = (0..pinned_p).collect();

    // Pass 2: converge balanced partial startup fill + exact unified arena admission (`other_bytes == 0`).
    let mut last_shortfall: Option<Qwen4PartialCacheFallback> = None;
    for _attempt in 0..6 {
        if cache_budget == 0 {
            break;
        }
        let fill_budget = StartupFillBudget {
            boundary,
            cache_bytes: cache_budget,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let (plan, partial_staged, layer_specs) = plan_qwen4_balanced_partial_fill(
            view,
            catalog,
            &pinned_set,
            &fill_budget,
            rtx_a8,
            bank.tile_order,
            swap.ranking.as_ref(),
        )?;
        if partial_staged.is_empty() {
            break;
        }
        let partial_layer_ids: Vec<usize> = partial_staged.iter().map(|(id, _)| *id).collect();
        // Complete (`resident_experts.is_none()`) layers stay fixed on `skip_spark = true` and are
        // excluded from online swap tables; only genuinely partial-residency layers (`is_some()`)
        // enter online swapping (`253152d6ee`). All-complete starts strip online pull/export owners!
        let swappable_layer_ids: Vec<usize> = partial_staged
            .iter()
            .filter_map(|(id, st)| st.resident_experts.is_some().then_some(*id))
            .collect();
        if dry_omitted_online && !swappable_layer_ids.is_empty() {
            let reason = primary_fallback.unwrap_or_else(|| {
                Qwen4PartialCacheFallback::CardVramShortfall {
                    detail: "online pull/export allocations did not fit and cached layers did not fill completely".into(),
                }
            });
            return Ok(fallback_to_off(pass1_layout, reason));
        }
        let attempt_online_sizing = if online_mode && !swappable_layer_ids.is_empty() {
            online_sizing
        } else {
            None
        };

        let mut all_rtx_layers = whole_staged.clone();
        all_rtx_layers.extend(partial_staged);
        all_rtx_layers.sort_by_key(|(id, _)| *id);
        let arena_layout = rank_arena_layout(0, "fitq2", &rising(&all_rtx_layers))?;

        let pass2_contract = Fitq2PartialCacheContract {
            pinned_layers: pinned_p,
            arena_layout: Some(arena_layout.clone()),
            workspace_rows,
            card_workspace,
            card_scratch: card_scratch.clone(),
            rtx_routed_policy,
            split,
            online: attempt_online_sizing,
        };
        let (mut solved_layout, solved_fits, solved_hints, solved_shortfall) =
            solve_fitq2_memory_layout_inner(
                catalog,
                topology,
                bank,
                table,
                staging,
                &locked_layout,
                manifest_path,
                spark_budget_fallback,
                live,
                draft,
                encoder,
                Some(&pass2_contract),
            )?;
        if solved_fits && solved_layout.pool_tokens == target_pool_tokens {
            let online = attempt_online_sizing.map(|sizing| Fitq2OnlineCacheAdmission {
                sizing,
                expert_codes: extract_online_expert_codes(&layer_specs, &swappable_layer_ids),
            });
            let pull_note = online.as_ref().map_or_else(String::new, |o| {
                format!(
                    ", pull_area_bytes={}, k_stage={}",
                    o.sizing.pull_area_raw_bytes, o.sizing.k_stage
                )
            });
            solved_layout.notes.push(format!(
                "EXPERT_SWAP_BOUNDARY={}: pinned_layers={}, partial_layers={}, cached_experts={}, arena_bytes={}{pull_note}",
                plan.boundary,
                pinned_p,
                partial_layer_ids.len(),
                plan.cached_expert_count,
                arena_layout.bytes(),
            ));
            return Ok(AdmittedQwen4Fitq2Layout {
                memory_layout: solved_layout,
                fits: true,
                hints: solved_hints,
                partial_expert_cache: Some(Fitq2PartialCacheAdmission {
                    plan,
                    rtx_layers: all_rtx_layers,
                    partial_layer_ids,
                    arena_layout,
                    workspace_rows,
                    card_workspace,
                    card_scratch,
                    split,
                    online,
                    reference_off_onboard_layers: ref_off_onboard_layers,
                    reference_off_arena_bytes: ref_off_arena_bytes,
                }),
                partial_cache_fallback: None,
            });
        }
        last_shortfall = solved_shortfall;
        cache_budget = cache_budget.saturating_mul(96) / 100;
    }

    let reason = if dry_omitted_online {
        primary_fallback.unwrap_or_else(|| Qwen4PartialCacheFallback::CardVramShortfall {
            detail: "no partial experts fit in leftover card VRAM".into(),
        })
    } else {
        last_shortfall.unwrap_or_else(|| Qwen4PartialCacheFallback::CardVramShortfall {
            detail: "no partial experts fit in leftover card VRAM".into(),
        })
    };
    Ok(fallback_to_off(pass1_layout, reason))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::placement::planner::{ContextRequirement, Phase};

    fn full_context_shortfall(budget: &str) -> anyhow::Error {
        let limiting = Refusal::Capacity {
            budget: budget.into(),
            phase: Phase::Ready,
            required: 120 << 30,
            available: 115 << 30,
            owners: Vec::new(),
        };
        anyhow::Error::new(Refusal::FullContextShortfall {
            context: 131_072,
            requirement: ContextRequirement::Pinned,
            tokens: 0,
            limiting: Box::new(limiting),
        })
    }

    #[test]
    fn classify_shortfall_recurses_into_full_context_shortfall_limiting_cause() {
        let spark_err = full_context_shortfall("spark0");
        assert!(is_capacity_shortfall(&spark_err));
        assert!(is_spark_capacity_shortfall(&spark_err));
        match classify_shortfall(&spark_err) {
            Qwen4PartialCacheFallback::SparkCapacityShortfall { detail } => {
                assert!(detail.contains("spark0"), "outer detail lost: {detail}");
            }
            other => panic!("expected SparkCapacityShortfall, got {other:?}"),
        }

        let rtx_err = full_context_shortfall("rtx0");
        assert!(is_capacity_shortfall(&rtx_err));
        assert!(!is_spark_capacity_shortfall(&rtx_err));
        match classify_shortfall(&rtx_err) {
            Qwen4PartialCacheFallback::CardVramShortfall { detail } => {
                assert!(detail.contains("rtx0"), "outer detail lost: {detail}");
            }
            other => panic!("expected CardVramShortfall, got {other:?}"),
        }

        let host_err = full_context_shortfall("host");
        assert!(is_capacity_shortfall(&host_err));
        assert!(!is_spark_capacity_shortfall(&host_err));
        match classify_shortfall(&host_err) {
            Qwen4PartialCacheFallback::HostOrOtherShortfall { detail } => {
                assert!(detail.contains("host"), "outer detail lost: {detail}");
            }
            other => panic!("expected HostOrOtherShortfall, got {other:?}"),
        }
    }

    #[test]
    fn load_expert_static_ranking_rejects_duplicate_numeric_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let valid = dir.path().join("valid.json");
        std::fs::write(&valid, r#"{"0": [3, 2, 1, 0], "12": [7, 5]}"#)?;
        let parsed = load_expert_static_ranking(&valid)?;
        assert_eq!(parsed.get(&0), Some(&vec![3, 2, 1, 0]));
        assert_eq!(parsed.get(&12), Some(&vec![7, 5]));

        let dup = dir.path().join("dup.json");
        std::fs::write(&dup, r#"{"1": [0, 1], "01": [1, 0]}"#)?;
        let err = load_expert_static_ranking(&dup).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate numeric layer id 1"),
            "unexpected error: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn unqualified_work_warning_cites_1577_and_qwen4_moe() {
        let w = expert_swap_unqualified_warning(ExpertSwapBoundary::Static, 2);
        assert_eq!(w.area, "expert_swap_boundary");
        assert_eq!(w.family, "qwen4_moe");
        assert!(w.cell.contains("static") && w.cell.contains("2xSpark"));
        assert!(w.detail.contains("#1576") && w.detail.contains("#1577"));
        let formatted = w.format();
        assert!(formatted.contains("[UNQUALIFIED_WORK]"));
        assert!(formatted.contains("family=qwen4_moe"));
        assert!(formatted.contains("#1577"));
    }

    #[test]
    fn plan_qwen4_fitq2_expert_swap_boundary_off_static_on_warnings_and_refusals() -> Result<()> {
        use crate::families::qwen4::fitq2::{
            test_fixture::{
                install_fitq2_program_bank, install_fitq2_slot_program_bank,
                write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
            },
            QWEN4_FITQ2_3BPW_PAIR,
        };
        use cuteafd_core::{
            expert_cache::{
                OWNER_CACHE_ARENA, OWNER_LANE_META, OWNER_PULL_AREA, OWNER_SPLIT_WORK,
            },
            memory_layout::DeviceKind,
            remote_arena::{
                OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION,
            },
        };
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2},
            fitq2::slots::SlotClass,
        };
        use cuteafd_loader_placement::{
            placement::OnboardSetting,
            plan::{fitq_decode, fitq_prefill::Request},
        };
        use cuteafd_loader_plan::plan::{
            testing::SimulatedHost, ExpertPlacement, PlanInput, PlanOptions, PlanReport,
        };

        let snap = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        spec.down_code_shift = 1;
        write_qwen4_fitq2_snapshot(snap.path(), &spec)?;

        let kit = tempfile::tempdir()?;
        let manifest =
            install_fitq2_slot_program_bank(kit.path(), SlotClass::L, ExpertTileOrder::InputMajor)?;
        let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;

        let run_plan = |rtx: usize,
                        sparks: usize,
                        customize: &dyn Fn(&mut LayoutOptions)|
         -> Result<PlanReport> {
            let mut layout = SimulatedHost::raptor().layout();
            layout.rtx_bytes = vec![96u64 << 30; rtx];
            layout.spark_bytes = 120u64 << 30;
            layout.spark_rank_bytes = vec![120u64 << 30; 8];
            layout.workspace_manifest = Some(manifest.clone());
            layout.fitq_prefill = Request::Exact;
            layout.fitq_decode = fitq_decode::Request::EXACT;
            layout.native_mtp_layers = 0;
            layout.pool_tokens = Some(131_072);
            layout.context_tokens = 131_072;
            layout.concurrency = 8;
            layout.state_slots = Some(8);
            layout.mimo_prefix_entries = 0;
            layout.host_cache_bytes = Some(0);
            layout.decode_graphs = false;
            customize(&mut layout);
            let options = PlanOptions {
                placement: if sparks == 0 {
                    ExpertPlacement::Local
                } else {
                    ExpertPlacement::Sparks { ranks: sparks }
                },
                layout: Some(layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };
            let report = input.plan_spark_count(&options, sparks, Some(sparks))?;
            Ok(report)
        };

        // 1) Default `off`: unchanged, zero `expert_swap_boundary` [UNQUALIFIED_WORK] warning.
        let off = run_plan(1, 2, &|_| {})?;
        assert!(off.fits, "off must fit: {:?}", off.hints);
        assert!(
            off.unqualified_work_warnings
                .iter()
                .all(|w| w.area != "expert_swap_boundary"),
            "off must emit zero expert_swap_boundary warnings"
        );
        let off_mem = off.memory_layout.as_ref().context("off memory_layout")?;
        assert!(
            off_mem
                .devices
                .iter()
                .all(|d| d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other"))),
            "off must have zero 'other' bytes"
        );

        // 2) `static` on 1xRTX + 2 Sparks (and 8 Sparks EP2xTP4): preserves `off` KV pool,
        //    emits `[UNQUALIFIED_WORK]` citing #1577, charges exact `other_bytes == 0` owners.
        for sparks in [2usize, 4, 8] {
            let stat = run_plan(1, sparks, &|l| {
                l.expert_swap_boundary = ExpertSwapBoundary::Static;
            })?;
            assert!(stat.fits, "static ({sparks} Sparks) must fit: {:?}", stat.hints);
            let stat_mem = stat.memory_layout.as_ref().context("static memory_layout")?;
            assert_eq!(stat_mem.pool_tokens, off_mem.pool_tokens);
            assert!(
                stat.unqualified_work_warnings.iter().any(|w| {
                    w.area == "expert_swap_boundary"
                        && w.family == "qwen4_moe"
                        && w.detail.contains("#1577")
                }),
                "static ({sparks} Sparks) must emit [UNQUALIFIED_WORK] citing #1577"
            );
            assert!(
                stat_mem
                    .notes
                    .iter()
                    .any(|n| n.contains("EXPERT_SWAP_BOUNDARY=static: pinned_layers=")),
                "expected static note, got: {:?}",
                stat_mem.notes
            );
            for dev in &stat_mem.devices {
                assert!(
                    dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")),
                    "static ({sparks} Sparks) device {:?} emitted 'other'",
                    dev.kind
                );
            }
            let rtx0 = &stat_mem.devices[0];
            assert!(rtx0.items.iter().any(|i| i.group == OWNER_CACHE_ARENA));
            assert!(rtx0.items.iter().any(|i| i.group == OWNER_LANE_META));
            assert!(rtx0.items.iter().any(|i| i.group == OWNER_SPLIT_WORK));
            assert!(
                !rtx0.items.iter().any(|i| i.group == OWNER_PULL_AREA),
                "static must not charge online pull area"
            );
            assert_eq!(
                stat.fitq2
                    .as_ref()
                    .and_then(|f| f.resident_accounting.as_ref())
                    .map(|a| a.other_bytes),
                Some(0)
            );
        }

        // 3) `on` on 1xRTX + 2 Sparks with bounded GPU VRAM (~4 GiB slack above `off`, leaving
        //    remote layers genuinely partial): emits `[UNQUALIFIED_WORK]` citing #1577, charges
        //    `OWNER_PULL_AREA` on RTX 0 and `OWNER_REMOTE_ARENA_EXPERT_EXPORT` +
        //    `OWNER_REMOTE_ARENA_REGISTRATION` on Sparks.
        let partial_rtx_bytes = off_mem.devices[0].used_bytes() + (4u64 << 30);
        let on_partial = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
            l.rtx_bytes = vec![partial_rtx_bytes];
        })?;
        assert!(on_partial.fits, "on_partial must fit: {:?}", on_partial.hints);
        assert!(
            on_partial.unqualified_work_warnings.iter().any(|w| {
                w.area == "expert_swap_boundary"
                    && w.family == "qwen4_moe"
                    && w.detail.contains("#1577")
            }),
            "on_partial must emit [UNQUALIFIED_WORK] citing #1577"
        );
        let on_mem = on_partial.memory_layout.as_ref().context("on memory_layout")?;
        for dev in &on_mem.devices {
            assert!(
                dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")),
                "on_partial device {:?} emitted 'other'",
                dev.kind
            );
        }
        assert!(
            on_mem.devices[0].items.iter().any(|i| i.group == OWNER_PULL_AREA),
            "on_partial must charge {OWNER_PULL_AREA} on RTX 0 (notes: {:?})",
            on_mem.notes
        );
        for spark in on_mem.devices.iter().filter(|d| d.kind == DeviceKind::Spark) {
            assert!(
                spark
                    .items
                    .iter()
                    .any(|i| i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT),
                "on_partial must charge {OWNER_REMOTE_ARENA_EXPERT_EXPORT} on Spark {}",
                spark.index
            );
            assert!(
                spark
                    .items
                    .iter()
                    .any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION),
                "on_partial must charge {OWNER_REMOTE_ARENA_REGISTRATION} on Spark {}",
                spark.index
            );
        }

        // 4) `253152d6ee` all-complete `on`: when GPU 0 has enough slack to cache ALL 256 experts
        //    in every remote layer (96 GiB card + 35B model), `on` fills completely and strips
        //    online pull/export owners cleanly!
        let on_complete = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
        })?;
        assert!(on_complete.fits, "on_complete must fit: {:?}", on_complete.hints);
        let complete_mem = on_complete.memory_layout.as_ref().unwrap();
        assert!(
            !complete_mem.devices[0]
                .items
                .iter()
                .any(|i| i.group == OWNER_PULL_AREA),
            "all-complete on start must strip {OWNER_PULL_AREA} (253152d6ee)"
        );
        for spark in complete_mem.devices.iter().filter(|d| d.kind == DeviceKind::Spark) {
            assert!(
                !spark
                    .items
                    .iter()
                    .any(|i| i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT),
                "all-complete on start must strip {OWNER_REMOTE_ARENA_EXPERT_EXPORT}"
            );
        }

        // 5) Spark export capacity shortfall under `on` (tight Spark budget + partial card):
        //    falls back cleanly to `off` with Spark fallback note (NEVER suggesting lowering POOL_TOKENS!).
        let on_spark0 = on_mem
            .devices
            .iter()
            .find(|d| d.kind == DeviceKind::Spark)
            .unwrap();
        let online_spark_extra: u64 = on_spark0
            .items
            .iter()
            .filter(|i| {
                i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT
                    || i.group == OWNER_REMOTE_ARENA_REGISTRATION
            })
            .map(|i| i.bytes)
            .sum();
        assert!(online_spark_extra > 0, "expected positive online Spark export bytes");
        // Set Spark capacity to 1 byte below `on`'s Spark serving total (which still leaves
        // `online_spark_extra - 1` bytes of headroom for `off`!) so `off` fits while `on`'s
        // online Spark export fails closed to the Spark capacity fallback note.
        let tight_spark_cap = on_spark0.used_bytes() - 1;
        let tight_off = run_plan(1, 2, &|l| {
            l.rtx_bytes = vec![partial_rtx_bytes];
            l.spark_bytes = tight_spark_cap;
            l.spark_rank_bytes = vec![tight_spark_cap; 8];
        })?;
        assert!(tight_off.fits, "tight_off must fit: {:?}", tight_off.hints);
        let on_spark_short = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
            l.rtx_bytes = vec![partial_rtx_bytes];
            l.spark_bytes = tight_spark_cap;
            l.spark_rank_bytes = vec![tight_spark_cap; 8];
        })?;
        assert!(on_spark_short.fits, "{:?}", on_spark_short.hints);
        let short_notes = &on_spark_short.memory_layout.as_ref().unwrap().notes;
        assert!(
            short_notes.iter().any(|n| n.contains(
                "EXPERT_SWAP_BOUNDARY=on: Spark capacity could not fit online expert export allocations"
            )),
            "expected Spark capacity fallback note, got: {short_notes:?}"
        );
        assert!(
            short_notes.iter().all(|n| !n.contains("set POOL_TOKENS below")),
            "Spark shortfall note must NEVER suggest lowering POOL_TOKENS: {short_notes:?}"
        );

        // 6) Fail-closed refusals:
        // 6a) TP2 (2 RTX)
        let tp2 = run_plan(2, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::Static;
        })?;
        assert!(!tp2.fits && !tp2.placement_supported);
        assert!(tp2.hints.iter().any(|h| h.what.contains("requires 1 coordinator GPU")));

        // 6b) 0 Sparks
        let no_sparks = run_plan(1, 0, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::Static;
        })?;
        assert!(!no_sparks.fits && !no_sparks.placement_supported);
        assert!(no_sparks.hints.iter().any(|h| h.what.contains("requires active Sparks")));

        // 6c) All layers pinned (`rtx_expert_layers = all`)
        let all_pinned = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::Static;
            l.onboard = Some(OnboardSetting::All);
        })?;
        assert!(!all_pinned.fits && !all_pinned.placement_supported);
        assert!(all_pinned
            .hints
            .iter()
            .any(|h| h.what.contains("requires at least one Spark-backed remote layer")));

        // 6d) `on` + 8 Sparks (EP2xTP4)
        let ep2_on = run_plan(1, 8, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
        })?;
        assert!(!ep2_on.fits && !ep2_on.placement_supported);
        assert!(ep2_on.hints.iter().any(|h| h.what.contains("pure-TP Spark topology")));

        // 6e) `on` + native MTP
        let mtp_on = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
            l.native_mtp_layers = 2;
        })?;
        assert!(!mtp_on.fits && !mtp_on.placement_supported);
        assert!(mtp_on.hints.iter().any(|h| h.what.contains("refuses speculative drafting")));

        // 6f) Paired-ABI checkpoint fails closed
        let paired_snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            paired_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let paired_kit = tempfile::tempdir()?;
        let paired_manifest = install_fitq2_program_bank(
            paired_kit.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            true,
            1,
            true,
        )?;
        let paired_input = PlanInput::open_with_families(paired_snap.path(), crate::FAMILIES)?;
        let mut paired_layout = SimulatedHost::raptor().layout();
        paired_layout.rtx_bytes = vec![96u64 << 30];
        paired_layout.spark_bytes = 120u64 << 30;
        paired_layout.spark_rank_bytes = vec![120u64 << 30; 8];
        paired_layout.workspace_manifest = Some(paired_manifest);
        paired_layout.native_mtp_layers = 0;
        paired_layout.expert_swap_boundary = ExpertSwapBoundary::Static;
        let paired_report = paired_input.plan_spark_count(
            &PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 2 },
                layout: Some(paired_layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            },
            2,
            Some(2),
        )?;
        assert!(!paired_report.fits && !paired_report.placement_supported);
        assert!(paired_report
            .hints
            .iter()
            .any(|h| h.what.contains("requires a FITQ 2.0 slot-ABI checkpoint")));

        // 6g) N64Major tile order fails closed
        let n64_kit = tempfile::tempdir()?;
        let n64_manifest =
            install_fitq2_slot_program_bank(n64_kit.path(), SlotClass::L, ExpertTileOrder::N64Major)?;
        let n64_report = run_plan(1, 2, &|l| {
            l.workspace_manifest = Some(n64_manifest.clone());
            l.expert_swap_boundary = ExpertSwapBoundary::Static;
        })?;
        assert!(!n64_report.fits && !n64_report.placement_supported);
        assert!(n64_report
            .hints
            .iter()
            .any(|h| h.what.contains("requires InputMajor tile order")));

        // 7) DirectMount vs PushGroup parity + Pattern-1 tiny budget fallback (never errors!).
        let view = CheckpointView::select(snap.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let mut solved_arenas = Vec::new();
        for mount_mode in [
            crate::placement::families::qwen4::moe_plan::MountMode::DirectMount,
            crate::placement::families::qwen4::moe_plan::MountMode::PushGroup,
        ] {
            let topo = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, mount_mode)?;
            let bank = crate::families::qwen4::fitq2::verify_program_bank_with_draft_and_swap(
                &catalog,
                &topo,
                &manifest,
                Request::Exact,
                cuteafd_core::SparkReplyFormat::Bf16,
                &[188],
                None,
                true,
            )?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Exact,
                Some(&manifest),
                cuteafd_core::SparkReplyFormat::Bf16,
            )?;
            let staging = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo,
                None,
                bank.resolved_prefill,
                bank.tile_order,
            )?;
            let mut layout_opts = SimulatedHost::raptor().layout();
            layout_opts.rtx_bytes = vec![96u64 << 30];
            layout_opts.spark_bytes = 120u64 << 30;
            layout_opts.spark_rank_bytes = vec![120u64 << 30; 8];
            layout_opts.workspace_manifest = Some(manifest.clone());
            layout_opts.fitq_prefill = Request::Exact;
            layout_opts.fitq_decode = fitq_decode::Request::EXACT;
            layout_opts.native_mtp_layers = 0;
            layout_opts.pool_tokens = Some(131_072);
            layout_opts.context_tokens = 131_072;
            layout_opts.decode_graphs = false;
            layout_opts.mimo_prefix_entries = 0;
            layout_opts.host_cache_bytes = Some(0);
            layout_opts.expert_swap_boundary = ExpertSwapBoundary::On;

            // Bounded budget forces partial residency on both DirectMount and PushGroup.
            let swap = Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::On,
                budget_bytes: Some(2u64 << 30),
                ranking: None,
            };
            let admitted = solve_fitq2_memory_layout_with_swap(
                &view,
                &catalog,
                &topo,
                &bank,
                &table,
                &staging,
                &layout_opts,
                &manifest,
                None,
                Fitq2LiveSamples::default(),
                None,
                None,
                &swap,
            )?;
            assert!(admitted.fits, "{mount_mode:?} must fit: {:?}", admitted.hints);
            let cache = admitted
                .partial_expert_cache
                .as_ref()
                .context("expected partial_expert_cache")?;
            assert!(cache.online.is_some(), "{mount_mode:?} bounded partial must enable online");
            solved_arenas.push((cache.arena_layout.bytes(), cache.plan.cached_expert_count));

            // Pattern 1: tiny 1-byte budget stages 0 experts and falls back cleanly to `off`
            // without returning an error!
            let tiny_swap = Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Static,
                budget_bytes: Some(1),
                ranking: None,
            };
            let fallback = solve_fitq2_memory_layout_with_swap(
                &view,
                &catalog,
                &topo,
                &bank,
                &table,
                &staging,
                &layout_opts,
                &manifest,
                None,
                Fitq2LiveSamples::default(),
                None,
                None,
                &tiny_swap,
            )?;
            assert!(fallback.fits, "tiny budget must fall back cleanly to off");
            assert!(fallback.partial_expert_cache.is_none());
            assert!(fallback.partial_cache_fallback.is_some());
        }
        assert_eq!(
            solved_arenas[0], solved_arenas[1],
            "DirectMount and PushGroup must admit identical partial expert arena sizing"
        );

        Ok(())
    }
}
