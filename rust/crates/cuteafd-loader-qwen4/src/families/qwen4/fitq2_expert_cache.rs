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
        StartupLayerSpec, PRIORITY_TIER_STANDARD,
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
        ResidentAccounting, RoutedLayerStaging,
    },
    placement::{
        expert_cache::{
            extract_online_expert_codes, fitq2_startup_layer_specs, solve_workspace, workspace_note, Attempt,
            CacheWorkspace, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission, Fitq2SplitWorkSizing,
            OnlinePullPlanSizing,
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
    fitq_bank::{load_installed_manifests, package_root_beside},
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
    /// Where a server saves its decode use; its file ranks the experts unless `ranking` does.
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
}

/// Load a diagnostic `--expert-static-ranking-json` map (`{"<layer_id>": [<expert_id>, ...]}`),
/// validating numeric layer IDs as each JSON object entry is read so both identical JSON keys
/// (e.g. `"1"` twice) and numeric aliases (e.g. `"1"` and `"01"`) fail closed.
pub fn load_expert_static_ranking(path: &Path) -> Result<BTreeMap<usize, Vec<usize>>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading --expert-static-ranking-json {}", path.display()))?;
    parse_expert_static_ranking(&raw, path)
}

fn parse_expert_static_ranking(raw: &str, path: &Path) -> Result<BTreeMap<usize, Vec<usize>>> {
    struct RankingVisitor<'a>(&'a Path);

    impl<'de> serde::de::Visitor<'de> for RankingVisitor<'_> {
        type Value = BTreeMap<usize, Vec<usize>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object mapping numeric layer IDs to expert ID arrays")
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut out = BTreeMap::new();
            while let Some((k, v)) = map.next_entry::<String, Vec<usize>>()? {
                let layer_id: usize = k.parse().map_err(|err| {
                    serde::de::Error::custom(format!(
                        "invalid layer key {k:?} in {}: {err}",
                        self.0.display()
                    ))
                })?;
                if out.insert(layer_id, v).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate numeric layer id {layer_id} (key {k:?}) in --expert-static-ranking-json {}",
                        self.0.display()
                    )));
                }
            }
            Ok(out)
        }
    }

    let mut deserializer = serde_json::Deserializer::from_str(raw);
    let out = serde::Deserializer::deserialize_map(&mut deserializer, RankingVisitor(path))
        .with_context(|| format!("parsing --expert-static-ranking-json {}", path.display()))?;
    deserializer
        .end()
        .with_context(|| format!("parsing --expert-static-ranking-json {}", path.display()))?;
    Ok(out)
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted whenever `EXPERT_SWAP_BOUNDARY != off` on
/// Qwen4 MoE for unmeasured cells.
///
/// `1×RTX + 2×Sparks` (`sparks == 2`) passed all live GPU qualification gates in `#1577` for
/// `static` (with or without drafting) and `on` (without drafting), returning `None`. Untested
/// Spark counts (`sparks != 2`) and `on + draft` (`DFlash2` / `MTP`) continue emitting
/// `[UNQUALIFIED_WORK]` until `#1520` Step 4 live GPU fixed-snapshot `R_t` verify-vs-serial-decode
/// qualification clears them.
pub fn expert_swap_unqualified_warning(
    boundary: ExpertSwapBoundary,
    sparks: usize,
    drafting: bool,
) -> Option<UnqualifiedWorkWarning> {
    if !boundary.is_enabled() {
        return None;
    }
    if sparks == 2 && !(boundary.is_online() && drafting) {
        return None;
    }
    let suffix = if drafting { "+draft" } else { "" };
    let detail = if boundary.is_online() && drafting {
        if sparks == 2 {
            "Qwen4 MoE EXPERT_SWAP_BOUNDARY=on + drafting (DFlash2/MTP) is implemented under #1520 Step 4 (Option C3) and pending live GPU fixed-snapshot R_t verify-vs-serial-decode qualification (#1577 qualified static with/without drafting and on without drafting on 1xRTX+2xSpark)"
        } else {
            "Qwen4 MoE EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark without on+draft (#1577); this Spark topology and on+draft combination await live GPU fixed-snapshot R_t qualification (#1520 Step 4)"
        }
    } else {
        "Qwen4 MoE EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark (#1577); this Spark topology is unmeasured"
    };
    Some(UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        "qwen4_moe",
        format!("boundary={boundary}/1xRTX+{sparks}xSpark{suffix}"),
        detail,
    ))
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
    /// Peak transient host load-staging bytes across the partial+pinned RTX layers during
    /// `Phase::Load` (`0` during Pass 1b dry-run before partial layers are selected).
    pub partial_transient_peak_bytes: u64,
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
    _has_draft: bool,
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
    // Qwen4 MoE FITQ 2.0 `catalog.routed` is unconditionally `SlotPrograms` (slot-ABI).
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
/// for `workspace_rows` ([`CacheWorkspace::rows`]).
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
                    false,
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

    let pinned_set: BTreeSet<usize> = (0..pinned_p).collect();
    let routed: Vec<usize> = (0..catalog.geometry.layers).collect();
    let start = cuteafd_loader_placement::placement::saved_use::StartOrder::new(
        swap.ranking.as_ref(), swap.saved_use.as_ref(), view, &routed, catalog.geometry.experts,
    );

    let admit_cache = |workspace: CacheWorkspace| -> Result<Attempt<AdmittedQwen4Fitq2Layout, Qwen4PartialCacheFallback>> {
        if workspace == CacheWorkspace::Prefill && bank.card_prefill.is_none() {
            return Ok(Attempt::Idle);
        }
        let workspace_rows = workspace.rows(pinned_p > 0, topology.decode_rows, topology.bound_rows());
        let rtx_prefill = bank.card_prefill_for(pinned_p > 0 || workspace == CacheWorkspace::Prefill)?;
        let (card_workspace, card_scratch, rtx_routed_policy) =
            rtx_partial_workspace_for_rows(catalog, topology, manifest_path, workspace_rows, rtx_prefill)?;
        let rtx_a8 = rtx_routed_policy.staging_policy() == Policy::Int8;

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
                partial_transient_peak_bytes: 0,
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
            return Ok(Attempt::Refused(reason));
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

        // Pass 2: converge balanced partial startup fill + exact unified arena admission (`other_bytes == 0`).
        let mut last_shortfall: Option<Qwen4PartialCacheFallback> = None;
        for _attempt in 0..6 {
            if cache_budget == 0 {
                break;
            }
            let fill_budget = StartupFillBudget {
                boundary,
                cache_bytes: cache_budget,
                per_layer_local_cap: workspace.layer_cap(cfg.experts),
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
                start.fill(),
            )?;
            if partial_staged.is_empty() {
                break;
            }
            if workspace.idles(pinned_p > 0, &plan) {
                return Ok(Attempt::Idle);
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
                return Ok(Attempt::Refused(reason));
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
            let partial_transient_peak_bytes = all_rtx_layers
                .iter()
                .map(|(_, layer)| layer.transient_expert_staging_bytes)
                .max()
                .unwrap_or(0);

            let pass2_contract = Fitq2PartialCacheContract {
                pinned_layers: pinned_p,
                arena_layout: Some(arena_layout.clone()),
                workspace_rows,
                card_workspace,
                card_scratch: card_scratch.clone(),
                rtx_routed_policy,
                split,
                online: attempt_online_sizing,
                partial_transient_peak_bytes,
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
                    start: start.clone(),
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
                let mut admitted = AdmittedQwen4Fitq2Layout {
                    memory_layout: solved_layout,
                    fits: true,
                    hints: solved_hints,
                    partial_expert_cache: Some(Fitq2PartialCacheAdmission {
                        plan,
                        rtx_layers: all_rtx_layers,
                        partial_layer_ids,
                        arena_layout,
                        card1: None,
                        spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
                        workspace_rows,
                        card_workspace,
                        card_scratch,
                        split,
                        online,
                        saved_use: start.saved().cloned(),
                        reference_off_onboard_layers: ref_off_onboard_layers,
                        reference_off_arena_bytes: ref_off_arena_bytes,
                    }),
                    partial_cache_fallback: None,
                };
                admitted.memory_layout.notes.extend(admitted.partial_expert_cache.as_ref().map(workspace_note));
                return Ok(Attempt::Admitted(admitted));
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
        Ok(Attempt::Refused(reason))
    };
    Ok(solve_workspace(admit_cache)?.unwrap_or_else(|fallback| {
        pass1_layout.notes.push(format_partial_cache_fallback_note(
            boundary,
            Some(&fallback),
            target_pool_tokens,
            ref_off_onboard_layers,
        ));
        AdmittedQwen4Fitq2Layout {
            memory_layout: pass1_layout,
            fits: true,
            hints: pass1_hints,
            partial_expert_cache: None,
            partial_cache_fallback: Some(fallback),
        }
    }))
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

        // Identical JSON keys (`"1"` repeated verbatim) must be caught while streaming entries,
        // before any map insert could silently overwrite the earlier entry.
        let identical = dir.path().join("identical.json");
        std::fs::write(&identical, r#"{"1": [0, 1], "1": [1, 0]}"#)?;
        let err = load_expert_static_ranking(&identical).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("duplicate numeric layer id 1") && msg.contains(r#"key "1""#),
            "unexpected error for identical keys: {msg}"
        );

        // Distinct JSON strings that parse to the same numeric layer ID (`"1"` vs `"01"`).
        let alias = dir.path().join("alias.json");
        std::fs::write(&alias, r#"{"1": [0, 1], "01": [1, 0]}"#)?;
        let err = load_expert_static_ranking(&alias).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("duplicate numeric layer id 1") && msg.contains(r#"key "01""#),
            "unexpected error for alias keys: {msg}"
        );

        // Non-numeric key, non-object root, and trailing garbage fail closed.
        let bad_key = dir.path().join("bad_key.json");
        std::fs::write(&bad_key, r#"{"layer1": [0, 1]}"#)?;
        assert!(format!("{:#}", load_expert_static_ranking(&bad_key).unwrap_err())
            .contains("invalid layer key"));

        let bad_root = dir.path().join("bad_root.json");
        std::fs::write(&bad_root, r#"[0, 1]"#)?;
        assert!(load_expert_static_ranking(&bad_root).is_err());

        let trailing = dir.path().join("trailing.json");
        std::fs::write(&trailing, r#"{"0": [0, 1]} trailing"#)?;
        assert!(load_expert_static_ranking(&trailing).is_err());
        Ok(())
    }

    #[test]
    fn unqualified_work_warning_drops_qualified_1x2_and_keeps_unmeasured_cells() {
        // `#1577`: 1xRTX + 2xSpark is qualified for `static` (with/without drafting) and `on`
        // without drafting; `off` is always silent.
        for (mode, sparks, drafting) in [
            (ExpertSwapBoundary::Off, 2, false),
            (ExpertSwapBoundary::Off, 2, true),
            (ExpertSwapBoundary::Off, 4, true),
            (ExpertSwapBoundary::Static, 2, false),
            (ExpertSwapBoundary::Static, 2, true),
            (ExpertSwapBoundary::On, 2, false),
        ] {
            assert!(
                expert_swap_unqualified_warning(mode, sparks, drafting).is_none(),
                "qualified/off cell ({mode}, sparks={sparks}, drafting={drafting}) must emit no [UNQUALIFIED_WORK] warning"
            );
        }

        // `on + draft` on 1xRTX+2xSpark emits `[UNQUALIFIED_WORK]` citing `#1520` Step 4 fixed-snapshot
        // `R_t` live GPU qualification AND `#1577`.
        let on_draft = expert_swap_unqualified_warning(ExpertSwapBoundary::On, 2, true)
            .expect("on + draft on 1xRTX+2xSpark must retain [UNQUALIFIED_WORK] until live-qualified");
        assert_eq!(on_draft.area, "expert_swap_boundary");
        assert_eq!(on_draft.family, "qwen4_moe");
        assert_eq!(on_draft.cell, "boundary=on/1xRTX+2xSpark+draft");
        assert!(on_draft.detail.contains("#1520") && on_draft.detail.contains("R_t"), "{}", on_draft.detail);
        assert!(on_draft.detail.contains("#1577"), "{}", on_draft.detail);

        // Still-unmeasured Spark topologies (1x1, 1x4, 1x8, with or without drafting) emit `[UNQUALIFIED_WORK]`.
        for (mode, sparks, drafting) in [
            (ExpertSwapBoundary::Static, 1, false),
            (ExpertSwapBoundary::Static, 4, false),
            (ExpertSwapBoundary::Static, 8, true),
            (ExpertSwapBoundary::On, 1, false),
            (ExpertSwapBoundary::On, 4, false),
            (ExpertSwapBoundary::On, 4, true),
        ] {
            let w = expert_swap_unqualified_warning(mode, sparks, drafting)
                .expect("unmeasured Spark topology must emit [UNQUALIFIED_WORK]");
            assert_eq!(w.area, "expert_swap_boundary");
            assert_eq!(w.family, "qwen4_moe");
            assert!(w.cell.contains(&format!("{sparks}xSpark")));
            assert_eq!(w.cell.contains("+draft"), drafting);
            assert!(w.detail.contains("#1577"));
            if mode.is_online() && drafting {
                assert!(w.detail.contains("#1520") && w.detail.contains("R_t"), "{}", w.detail);
            }
            let formatted = w.format();
            assert!(formatted.contains("[UNQUALIFIED_WORK]"));
            assert!(formatted.contains("family=qwen4_moe"));
        }
    }

    #[test]
    fn plan_qwen4_fitq2_expert_swap_boundary_off_static_on_warnings_and_refusals() -> Result<()> {
        use crate::families::qwen4::fitq2::{
            test_fixture::{
                install_fitq2_slot_program_bank,
                write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
            },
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
            install_fitq2_slot_program_bank(kit.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;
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

        // 2) `static` on 1xRTX + 2 Sparks (qualified `#1577`, zero `expert_swap_boundary` warning)
        //    and 4/8 Sparks (still emits `[UNQUALIFIED_WORK]`): preserves `off` KV pool and charges
        //    exact `other_bytes == 0` owners.
        for sparks in [2usize, 4, 8] {
            let stat = run_plan(1, sparks, &|l| {
                l.expert_swap_boundary = ExpertSwapBoundary::Static;
            })?;
            assert!(stat.fits, "static ({sparks} Sparks) must fit: {:?}", stat.hints);
            let stat_mem = stat.memory_layout.as_ref().context("static memory_layout")?;
            assert_eq!(stat_mem.pool_tokens, off_mem.pool_tokens);
            let has_warning = stat.unqualified_work_warnings.iter().any(|w| {
                w.area == "expert_swap_boundary"
                    && w.family == "qwen4_moe"
                    && w.detail.contains("#1577")
            });
            assert_eq!(
                has_warning,
                sparks != 2,
                "static ({sparks} Sparks): expected warning={}, got {:?}",
                sparks != 2,
                stat.unqualified_work_warnings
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
        //    remote layers genuinely partial): qualified by `#1577` (zero `expert_swap_boundary`
        //    warning!), charges `OWNER_PULL_AREA` on RTX 0 and `OWNER_REMOTE_ARENA_EXPERT_EXPORT` +
        //    `OWNER_REMOTE_ARENA_REGISTRATION` on Sparks.
        let partial_rtx_bytes = off_mem.devices[0].used_bytes() + (4u64 << 30);
        let on_partial = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
            l.rtx_bytes = vec![partial_rtx_bytes];
        })?;
        assert!(on_partial.fits, "on_partial must fit: {:?}", on_partial.hints);
        assert!(
            on_partial
                .unqualified_work_warnings
                .iter()
                .all(|w| w.area != "expert_swap_boundary"),
            "qualified 1xRTX+2xSpark on_partial must emit ZERO expert_swap_boundary warnings: {:?}",
            on_partial.unqualified_work_warnings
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

        // 6e) Option C3 (`#1520` Step 4, Decision #455): `on` + native MTP no longer fails on
        //     online-paging speculative refusal (only fails on missing MTP fixture tensors/programs).
        let mtp_on = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
            l.native_mtp_layers = 2;
        })?;
        assert!(
            mtp_on.hints.iter().all(|h| !h.what.contains("refuses speculative drafting")),
            "on + native MTP must not hit online-paging speculative refusal: {:?}",
            mtp_on.hints
        );

        // 6f) `1xRTX + 2xSpark` + external DFlash2: `static + DFlash2` is qualified (`#1577`, ZERO
        //     `expert_swap_boundary` warning), while `on + DFlash2` retains `[UNQUALIFIED_WORK]`
        //     until `#1520` Step 4 live GPU fixed-snapshot `R_t` qualification passes.
        let draft_dir = tempfile::tempdir()?;
        std::fs::write(
            draft_dir.path().join("config.json"),
            include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
        )?;
        let static_dflash = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::Static;
            l.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
        })?;
        assert!(
            static_dflash.fits && static_dflash.placement_supported,
            "static + DFlash2 must fit cleanly: {:?}",
            static_dflash.hints
        );
        assert!(
            static_dflash
                .unqualified_work_warnings
                .iter()
                .all(|w| w.area != "expert_swap_boundary"),
            "qualified 1xRTX+2xSpark static + DFlash2 (#1577) must emit ZERO expert_swap_boundary warning: {:?}",
            static_dflash.unqualified_work_warnings
        );
        let on_dflash = run_plan(1, 2, &|l| {
            l.expert_swap_boundary = ExpertSwapBoundary::On;
            l.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
        })?;
        assert!(
            on_dflash.fits && on_dflash.placement_supported,
            "on + DFlash2 must fit cleanly: {:?}",
            on_dflash.hints
        );
        let on_dflash_warn = on_dflash
            .unqualified_work_warnings
            .iter()
            .find(|w| w.area == "expert_swap_boundary")
            .context("1xRTX+2xSpark on + DFlash2 must emit [UNQUALIFIED_WORK]")?;
        assert_eq!(on_dflash_warn.family, "qwen4_moe");
        assert!(on_dflash_warn.cell.contains("+draft"), "{}", on_dflash_warn.cell);
        assert!(
            on_dflash_warn.detail.contains("#1520")
                && on_dflash_warn.detail.contains("R_t")
                && on_dflash_warn.detail.contains("#1577"),
            "{}",
            on_dflash_warn.detail
        );

        // 6g) N64Major tile order fails closed
        let n64_kit = tempfile::tempdir()?;
        let n64_manifest =
            install_fitq2_slot_program_bank(n64_kit.path(), SlotClass::M, ExpertTileOrder::N64Major)?;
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
                saved_use: None,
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

            // The use a server saved fills the partial layers, in `static` and `on` (#1744).
            for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
                use cuteafd_loader_placement::placement::saved_use::testing::{self, check_family};
                let dir = tempfile::tempdir()?;
                let routed: Vec<usize> = (0..catalog.geometry.layers).collect();
                check_family(dir.path(), &view, &routed, catalog.geometry.experts, |saved_use, ranking| {
                    let swap = Qwen4ExpertSwapOptions { boundary, budget_bytes: Some(2u64 << 30), ranking, saved_use };
                    let admitted = solve_fitq2_memory_layout_with_swap(&view, &catalog, &topo, &bank, &table, &staging, &layout_opts,
                        &manifest, None, Fitq2LiveSamples::default(), None, None, &swap).unwrap();
                    testing::admitted(admitted.partial_expert_cache.as_ref().unwrap())
                });
            }

            // Pattern 1: tiny 1-byte budget stages 0 experts and falls back cleanly to `off`
            // without returning an error!
            let tiny_swap = Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Static,
                budget_bytes: Some(1),
                ranking: None,
                saved_use: None,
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

    /// Without a layer pinned whole, the card has workspace for prefill only if the cache completes a layer (#1775). Otherwise it
    /// is that for decode, and every layer leaves an expert to the Sparks, even where the last one would fit beside it.
    #[test]
    fn complete_layers_bring_the_workspace_for_prefill() -> Result<()> {
        use crate::families::qwen4::fitq2::{test_fixture::{install_fitq2_slot_program_bank, write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec},
            verify_program_bank_with_draft_and_swap};
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2}, fitq2::slots::SlotClass};
        use cuteafd_loader_placement::{placement::expert_cache::complete_layers, plan::{checkpoint::CoreView, fitq_decode, fitq_prefill::Request}};
        use cuteafd_loader_plan::plan::testing::SimulatedHost;

        let (snap, kit) = (tempfile::tempdir()?, tempfile::tempdir()?);
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        (spec.routed_codes, spec.down_code_shift) = (vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2], 1);
        write_qwen4_fitq2_snapshot(snap.path(), &spec)?;
        let manifest = install_fitq2_slot_program_bank(kit.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let (layers, experts) = (catalog.geometry.layers, catalog.geometry.experts);
        let reply = cuteafd_core::SparkReplyFormat::Bf16;
        let topology = |pinned| Qwen4Fitq2Topology::new(1, 2, pinned, layers, 2752, 3, 64, crate::placement::families::qwen4::moe_plan::MountMode::DirectMount);
        let admit = |pinned: usize, boundary, card: u64, budget_bytes: Option<u64>, request| -> Result<(ProgramBankVerification, AdmittedQwen4Fitq2Layout)> {
            let topology = topology(pinned)?;
            let bank = verify_program_bank_with_draft_and_swap(&catalog, &topology, &manifest, request, reply, &[188], None, true)?;
            let table = Qwen4Fitq2MemoryTable::build(&catalog, &topology, None, request, Some(&manifest), reply)?;
            let staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill, bank.tile_order)?;
            let mut layout = SimulatedHost::raptor().layout();
            (layout.rtx_bytes, layout.spark_bytes, layout.spark_rank_bytes) = (vec![card], 120 << 30, vec![120 << 30; 8]);
            (layout.workspace_manifest, layout.fitq_prefill, layout.fitq_decode) = (Some(manifest.clone()), request, fitq_decode::Request::EXACT);
            (layout.native_mtp_layers, layout.pool_tokens, layout.context_tokens) = (0, Some(131_072), 131_072);
            (layout.decode_graphs, layout.mimo_prefix_entries, layout.host_cache_bytes) = (false, 0, Some(0));
            (layout.concurrency, layout.state_slots) = (8, Some(8));
            layout.expert_swap_boundary = boundary;
            let swap = Qwen4ExpertSwapOptions { boundary, budget_bytes, ranking: None, saved_use: None };
            let admitted = solve_fitq2_memory_layout_with_swap(&view, &catalog, &topology, &bank, &table, &staging, &layout, &manifest, None,
                Fitq2LiveSamples::default(), None, None, &swap)?;
            ensure!(admitted.fits, "{:?}", admitted.hints);
            Ok((bank, admitted))
        };
        let workspace = |rows, prefill| anyhow::Ok(rtx_partial_workspace_for_rows(&catalog, &topology(0)?, &manifest, rows, prefill)?.0);
        let note = |admitted: &AdmittedQwen4Fitq2Layout| admitted.memory_layout.notes.iter().filter(|note| note.contains("expert workspace on each card"))
            .cloned().collect::<Vec<_>>();
        let free = |admitted: &AdmittedQwen4Fitq2Layout| {
            let card = &admitted.memory_layout.devices[0];
            card.capacity_bytes - card.used_bytes()
        };
        let most_rows = topology(0)?.bound_rows();
        let all_layers = (0..layers).collect::<Vec<_>>();
        let card = 1024 << 30;

        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            // Room for every expert: the card prefills every layer, in INT8 by default, as if they were pinned.
            let (bank, all) = admit(0, boundary, card, None, Request::Auto)?;
            assert_eq!((bank.resolved_prefill.rtx_routed, bank.card_prefill), (Policy::Exact, Some(Policy::Int8)));
            assert_eq!(bank.card_prefill, admit(1, boundary, card, None, Request::Auto)?.0.card_prefill, "{boundary}: one pinned");
            let cache = all.partial_expert_cache.as_ref().unwrap();
            assert_eq!(complete_layers(&cache.plan).collect::<Vec<_>>(), all_layers, "{boundary}");
            assert_eq!((cache.workspace_rows, cache.card_workspace), (most_rows, workspace(most_rows, Policy::Int8)?), "{boundary}");
            assert!(cache.online.is_none() && cache.rtx_layers.iter().all(|(_, plan)| !plan.is_partial_residency() && plan.runs_ws_a8_prefill()));
            assert_eq!(note(&all), [format!("expert workspace on each card for prefill: {most_rows} rows, {} bytes; {layers} layers of the cache are \
                complete {all_layers:?}", cache.card_workspace.iter().sum::<u64>())], "{boundary}");

            // Room for some layers and a part of the others.
            let full = cache.arena_layout.bytes() as u64;
            let expert = full / (layers * experts) as u64;
            let (_, some) = admit(0, boundary, card, Some(full - layers as u64 / 2 * expert), Request::Auto)?;
            let partly = some.partial_expert_cache.as_ref().unwrap();
            let complete = complete_layers(&partly.plan).collect::<Vec<_>>();
            assert!((1..layers).contains(&complete.len()), "{boundary}: {complete:?}");
            assert_eq!((partly.workspace_rows, partly.card_workspace), (most_rows, cache.card_workspace), "{boundary}");
            for (layer, plan) in &partly.rtx_layers {
                assert_eq!(plan.is_partial_residency(), !complete.contains(layer), "{boundary}: layer {layer}");
            }
            assert_eq!(partly.online.as_ref().map(|online| online.expert_codes.keys().any(|layer| complete.contains(layer))),
                boundary.is_online().then_some(false));

            // A card too small for the last expert of every layer. Half of what the workspace for prefill takes more is missing
            // beside it, so the smaller one has room for some of those experts.
            let small = workspace(64, Policy::Exact)?;
            let extra = cache.card_workspace.iter().sum::<u64>() - small.iter().sum::<u64>();
            let usable = all.memory_layout.devices[0].used_bytes() - layers as u64 * expert - extra / 2;
            // What a card keeps free grows with its size.
            let (mut size, mut none) = (usable, None);
            for _ in 0..4 {
                let (_, admitted) = admit(0, boundary, size, None, Request::Auto)?;
                size = size + usable - admitted.memory_layout.devices[0].capacity_bytes;
                none = Some(admitted);
            }
            let none = none.unwrap();
            assert_eq!(none.memory_layout.devices[0].capacity_bytes, usable, "{boundary}");
            let (_, half) = admit(0, boundary, card, Some(full / 2), Request::Auto)?;
            for admitted in [&none, &half] {
                let cache = admitted.partial_expert_cache.as_ref().unwrap();
                assert_eq!(complete_layers(&cache.plan).count(), 0, "{boundary}");
                assert!(cache.plan.layers.iter().all(|layer| layer.resident_count < experts), "{boundary}");
                assert_eq!((CacheWorkspace::of(cache), cache.workspace_rows, cache.card_workspace), (CacheWorkspace::Decode, 64, small), "{boundary}");
                assert!(cache.rtx_layers.iter().all(|(_, plan)| plan.is_partial_residency() && !plan.runs_ws_a8_prefill()), "{boundary}");
                assert!(note(admitted)[0].contains("for decode: 64 rows"), "{:?}", note(admitted));
            }
            assert!(free(&none) >= expert, "{boundary}: {} bytes are free, so this card shows nothing", free(&none));
        }

        // `EXL3_PREFILL=exact` prefills those layers in 16 bits.
        let (bank, exact) = admit(0, ExpertSwapBoundary::Static, card, None, Request::Exact)?;
        let cache = exact.partial_expert_cache.unwrap();
        assert_eq!((bank.card_prefill, cache.workspace_rows, cache.card_workspace), (Some(Policy::Exact), most_rows, workspace(most_rows, Policy::Exact)?));

        // A program for prefill on the card that is there and damaged refuses the launch, and so does a package with only some of them.
        let package = package_root_beside(&manifest, &catalog.package_name())?.join(topology(0)?.rtx_partition(&catalog.geometry, 0)?.layout_name);
        let refusal = |request| admit(0, ExpertSwapBoundary::Static, card, None, request).map(|_| ()).map_err(|why| format!("{why:#}"));
        let name = format!("m{}-a8", topology(0)?.bound_capacities()?.last().context("no capacity")?);
        let (export, aside) = (package.join(&name), kit.path().join("aside"));
        let good = std::fs::read(export.join("v41_exl3.json"))?;
        let mut other: serde_json::Value = serde_json::from_slice(&good)?;
        other["hidden"] = 1.into();
        for damaged in [good[..good.len() / 2].to_vec(), serde_json::to_vec(&other)?] {
            std::fs::write(export.join("v41_exl3.json"), damaged)?;
            for request in [Request::Auto, Request::Int8] { assert!(refusal(request).unwrap_err().contains(&name), "{:?}", refusal(request)); }
            refusal(Request::Exact).unwrap();
        }
        std::fs::write(export.join("v41_exl3.json"), good)?;
        std::fs::rename(&export, &aside)?;
        for request in [Request::Auto, Request::Int8] { assert!(refusal(request).unwrap_err().contains("only some"), "{:?}", refusal(request)); }
        std::fs::rename(&aside, &export)?;

        // Without the INT8 programs for prefill units, a launch that names INT8 completes no layer. That refuses nothing.
        for entry in std::fs::read_dir(package)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().ends_with("-a8") { std::fs::remove_dir_all(entry.path())?; }
        }
        let (bank, _) = admit(0, ExpertSwapBoundary::Static, card, None, Request::Auto)?;
        assert_eq!(bank.card_prefill, Some(Policy::Exact), "auto takes what the package has");
        assert!(admit(1, ExpertSwapBoundary::Static, card, None, Request::Int8).is_err(), "a pinned layer needs them");
        let (bank, decodes) = admit(0, ExpertSwapBoundary::Static, card, None, Request::Int8)?;
        let cache = decodes.partial_expert_cache.unwrap();
        assert_eq!((bank.card_prefill, CacheWorkspace::of(&cache), cache.workspace_rows), (None, CacheWorkspace::Decode, 64));
        assert!(cache.plan.layers.iter().all(|layer| layer.resident_count == experts - 1));
        Ok(())
    }

    /// Review #5416 Finding 4: tight coordinator host memory where whole-layer `off` (`pass1`)
    /// fits, but the extra pinned buffers (`spark/masked-route-staging`, `experts/lane-meta-stage`,
    /// `experts/pull-words`) or partial-layer transient load staging exceed the host budget, must
    /// fall back cleanly to the admitted whole-layer `pass1` layout (`other_bytes == 0`) instead of
    /// selecting paging and aborting later at startup.
    #[test]
    fn tight_host_memory_falls_back_cleanly_to_whole_layer_off_in_static_and_on() -> Result<()> {
        use crate::families::qwen4::fitq2::{
            build_fitq2_qwen_host,
            test_fixture::{
                install_fitq2_slot_program_bank, write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
            },
        };
        use crate::placement::families::qwen4::{host::HostMemory, moe_plan::MountMode};
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2},
            fitq2::slots::SlotClass,
        };
        use cuteafd_loader_placement::{
            placement::{
                planner::{assess, Allocation, ComponentKind, Facts, Lifetime, Location, Phase, PhaseOrder},
                reserve,
            },
            plan::{fitq_decode, fitq_prefill::Request},
        };
        use cuteafd_loader_plan::plan::testing::SimulatedHost;

        let snap = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        spec.down_code_shift = 1;
        write_qwen4_fitq2_snapshot(snap.path(), &spec)?;

        let kit = tempfile::tempdir()?;
        let manifest =
            install_fitq2_slot_program_bank(kit.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;
        let view = CheckpointView::select(
            snap.path(),
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
        )?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topo = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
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

        let total_host = 256u64 << 30;
        let host_reserve = reserve::host(total_host, reserve::DEFAULT_HOST_FLOOR);
        let pool_tokens = 131_072u64;
        let pool_units =
            (pool_tokens / crate::serving_capacity::QWEN_UNIT_ROWS as u64).max(1);

        let measure_host_peak = |extra_pinned: u64, extra_load_staging: u64| -> Result<u64> {
            let mem = HostMemory {
                total: total_host,
                available: total_host - host_reserve,
            };
            let qwen_host = build_fitq2_qwen_host(
                &catalog.geometry,
                &topo,
                mem,
                (catalog.ple_row_bytes > 0).then_some(catalog.ple_row_bytes),
                cuteafd_core::GqaRowServingLayout::Fp8,
                Some(0),
                0,
                pool_tokens,
                8,
                false,
                0,
            )?;
            let mut facts = Facts {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                resident_weights: Vec::new(),
                allocations: Vec::new(),
                deferred: Vec::new(),
                sequential: Vec::new(),
                reservations: Vec::new(),
                allowances: Vec::new(),
                driver_page_tables: Vec::new(),
                allocation_granularity: Vec::new(),
            };
            for component in qwen_host.components(pool_units)? {
                let bytes = component.bytes.at(pool_units)?;
                match component.kind {
                    ComponentKind::Allocation {
                        mut template,
                        deferred,
                        ..
                    } => {
                        template.bytes = bytes;
                        if deferred {
                            facts.deferred.push(template);
                        } else {
                            facts.allocations.push(template);
                        }
                    }
                    ComponentKind::Allowance(mut a) | ComponentKind::PhysicalAllowance(mut a) => {
                        a.bytes = bytes;
                        facts.allowances.push(a);
                    }
                    ComponentKind::Reservation(mut r) => {
                        r.bytes = bytes;
                        facts.reservations.push(r);
                    }
                    other => bail!("unexpected component kind {other:?}"),
                }
            }
            let load_peak = staging
                .rtx_accounting
                .iter()
                .map(|a| a.peak_transient_staging_bytes)
                .max()
                .unwrap_or(0)
                .max(extra_load_staging);
            if load_peak > 0 {
                facts.allocations.push(Allocation::buffer(
                    "qwen.host.fitq2.load_staging",
                    Location::HOST,
                    load_peak,
                    Lifetime {
                        first: Phase::Load,
                        last: Phase::Load,
                    },
                    Category::Staging,
                    "staging/fitq2-load",
                ));
            }
            if extra_pinned > 0 {
                facts.allocations.push(Allocation::buffer(
                    "qwen.host.fitq2.extra_pinned",
                    Location::PINNED,
                    extra_pinned,
                    Lifetime {
                        first: Phase::Load,
                        last: Phase::Growth,
                    },
                    Category::Transport,
                    "spark/masked-route-staging",
                ));
            }
            let budget = qwen_host.budget("qwen4_moe")?;
            let assessment = assess(&facts, &[budget])?;
            ensure!(assessment.over_budget.is_empty());
            Ok(assessment
                .rows
                .iter()
                .map(|r| r.owned.saturating_add(r.opaque))
                .max()
                .unwrap_or(0))
        };

        let make_layout = |avail_host: u64, boundary: ExpertSwapBoundary| {
            let mut l = SimulatedHost::raptor().layout();
            l.rtx_bytes = vec![96u64 << 30];
            l.spark_bytes = 120u64 << 30;
            l.spark_rank_bytes = vec![120u64 << 30; 8];
            l.workspace_manifest = Some(manifest.clone());
            l.fitq_prefill = Request::Exact;
            l.fitq_decode = fitq_decode::Request::EXACT;
            l.native_mtp_layers = 0;
            l.pool_tokens = Some(pool_tokens);
            l.context_tokens = pool_tokens;
            l.concurrency = 8;
            l.state_slots = Some(8);
            l.decode_graphs = false;
            l.mimo_prefix_entries = 0;
            l.host_cache_bytes = Some(0);
            l.host_memory = Some((total_host, avail_host));
            l.expert_swap_boundary = boundary;
            l
        };

        // First confirm ample host RAM admits both `static` and bounded `on` partial caches.
        let ample_on = solve_fitq2_memory_layout_with_swap(
            &view,
            &catalog,
            &topo,
            &bank,
            &table,
            &staging,
            &make_layout(200u64 << 30, ExpertSwapBoundary::On),
            &manifest,
            None,
            Fitq2LiveSamples::default(),
            None,
            None,
            &Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::On,
                budget_bytes: Some(2u64 << 30),
                ranking: None,
                saved_use: None,
            },
        )?;
        assert!(ample_on.fits);
        let ample_cache = ample_on
            .partial_expert_cache
            .as_ref()
            .context("ample host RAM must admit partial cache")?;
        let online_sizing = ample_cache
            .online
            .as_ref()
            .context("bounded budget must enable online")?
            .sizing;
        let masked_delta = masked_spark_route_staging_delta(
            topo.bound_rows(),
            catalog.geometry.topk,
            catalog.geometry.hidden,
            topo.prefill_waves.max(1),
        )?;
        let partial_transient = ample_cache
            .rtx_layers
            .iter()
            .map(|(_, layer)| layer.transient_expert_staging_bytes)
            .max()
            .unwrap_or(0);
        let off_host_peak = measure_host_peak(0, 0)?;
        let static_host_peak = measure_host_peak(masked_delta, partial_transient)?;
        let on_host_peak = measure_host_peak(
            masked_delta + online_sizing.lane_meta_stage_bytes + online_sizing.pull_words_bytes,
            partial_transient,
        )?;
        assert!(
            static_host_peak > off_host_peak && on_host_peak > static_host_peak,
            "expected off ({off_host_peak}) < static ({static_host_peak}) < on ({on_host_peak})"
        );

        // Case 1: tight host RAM fits whole-layer `off` (`pass1`), cannot fit `static`'s
        // `spark/masked-route-staging` + partial transient load staging -> falls back cleanly
        // to whole-layer `pass1` with `HostOrOtherShortfall` and `other_bytes == 0`.
        let tight_for_static = host_reserve + off_host_peak;
        let static_fb = solve_fitq2_memory_layout_with_swap(
            &view,
            &catalog,
            &topo,
            &bank,
            &table,
            &staging,
            &make_layout(tight_for_static, ExpertSwapBoundary::Static),
            &manifest,
            None,
            Fitq2LiveSamples::default(),
            None,
            None,
            &Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Static,
                budget_bytes: Some(2u64 << 30),
                ranking: None,
                saved_use: None,
            },
        )?;
        assert!(static_fb.fits, "tight static host RAM must fall back to whole-layer pass1");
        assert!(static_fb.partial_expert_cache.is_none());
        assert_eq!(static_fb.memory_layout.pool_tokens, pool_tokens);
        assert!(
            matches!(
                static_fb.partial_cache_fallback,
                Some(Qwen4PartialCacheFallback::HostOrOtherShortfall { .. })
            ),
            "expected HostOrOtherShortfall, got {:?}",
            static_fb.partial_cache_fallback
        );
        assert!(
            static_fb
                .memory_layout
                .notes
                .iter()
                .any(|n| n.contains("host/staging capacity could not fit partial cache staging")),
            "expected host fallback note, got {:?}",
            static_fb.memory_layout.notes
        );
        assert!(static_fb
            .memory_layout
            .devices
            .iter()
            .all(|d| d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other"))));

        // Case 2: host RAM fits `static`, cannot fit `on`'s extra pinned online buffers
        // (`experts/lane-meta-stage` + `experts/pull-words`) -> `on` falls back cleanly to
        // whole-layer `pass1` with `HostOrOtherShortfall` (while `static` at the exact same
        // host RAM still admits the partial cache!).
        let tight_for_on = host_reserve + static_host_peak;
        assert!(tight_for_on < host_reserve + on_host_peak);
        let static_fits_same_ram = solve_fitq2_memory_layout_with_swap(
            &view,
            &catalog,
            &topo,
            &bank,
            &table,
            &staging,
            &make_layout(tight_for_on, ExpertSwapBoundary::Static),
            &manifest,
            None,
            Fitq2LiveSamples::default(),
            None,
            None,
            &Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Static,
                budget_bytes: Some(2u64 << 30),
                ranking: None,
                saved_use: None,
            },
        )?;
        assert!(
            static_fits_same_ram.fits && static_fits_same_ram.partial_expert_cache.is_some(),
            "static must still fit at exact static_host_peak"
        );
        let on_fb = solve_fitq2_memory_layout_with_swap(
            &view,
            &catalog,
            &topo,
            &bank,
            &table,
            &staging,
            &make_layout(tight_for_on, ExpertSwapBoundary::On),
            &manifest,
            None,
            Fitq2LiveSamples::default(),
            None,
            None,
            &Qwen4ExpertSwapOptions {
                boundary: ExpertSwapBoundary::On,
                budget_bytes: Some(2u64 << 30),
                ranking: None,
                saved_use: None,
            },
        )?;
        assert!(on_fb.fits, "tight on host RAM must fall back to whole-layer pass1");
        assert!(on_fb.partial_expert_cache.is_none());
        assert_eq!(on_fb.memory_layout.pool_tokens, pool_tokens);
        assert!(
            matches!(
                on_fb.partial_cache_fallback,
                Some(Qwen4PartialCacheFallback::HostOrOtherShortfall { .. })
            ),
            "expected HostOrOtherShortfall for tight on host RAM, got {:?}",
            on_fb.partial_cache_fallback
        );
        assert!(on_fb
            .memory_layout
            .devices
            .iter()
            .all(|d| d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other"))));

        Ok(())
    }
}
