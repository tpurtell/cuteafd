//! Gathers the facts of one launch for the solver. `cuteafd plan --layout` and the server both call [`gather`]; they
//! differ only in [`Cards`]: planned sizes, or one measurement of each card before any weight is loaded.
use super::{
    catalog::VISION,
    draft::{DraftRequest, LoopDrafter},
    launch::Launch,
    placement::{spark_links, spark_links_with_masks, spark_location, Admitted, Draft, Glm54Inputs, PartialCacheContract, PartialCacheFallback, Shortfall},
    MarkLayout,
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_loader_placement::placement::{
    graph_reserve::{self, WorkingSet},
    fitq2_admission::{budgets_and_code, lacks_memory},
    planner::{serving::HostPrefixOwners, Context, Refusal},
    Onboard, PoolFacts, PoolMemory, PoolPolicy, PreparedSparkLink, ResidentWeights,
};
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_loader_placement::shared::dense_read::MountLoad;
use cuteafd_loader_plan::{plan::MediaMode, placement::still_encoder::StillEncoder};

pub use cuteafd_loader_placement::placement::fitq2_admission::{Cards, MeasuredCard};

/// Everything about a launch that its programs don't fix.
pub struct FactsRequest<'a> {
    pub checkpoint: &'a Checkpoint,
    pub launch: &'a Launch,
    pub cards: Cards,
    /// Bytes of each Spark.
    pub sparks: Vec<u64>,
    /// Whether the user asked for this context length.
    pub explicit_context: bool,
    pub pool_tokens: Option<u64>,
    pub target_pool_tokens: Option<u64>,
    pub draft: Option<DraftRequest<'a>>,
    pub vision: MediaMode,
    pub vision_replicas: usize,
    pub media_cache_bytes: Option<u64>,
    /// Total and available bytes of the host.
    pub host: (u64, u64),
    pub host_cache_bytes: Option<u64>,
    pub prefix_entries: u64,
    pub prefix_mark_budget: u64,
    pub prefix_slots: Option<u64>,
    /// Minimum prefix snapshot length in tokens (`--prefix-cache-min-tokens`; `None` uses
    /// `DEFAULT_KV_TIER_MIN_TOKENS = 64` for offline `cuteafd plan`).
    pub prefix_min_tokens: Option<u64>,
    pub replies: SparkReplyFormats,
    pub decode_graphs: bool,
    pub expert_usage: bool,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Opt-in `#1521` exclusive whole-page KV tiering mode (`Off` by default: 0 delta).
    pub kv_tier: cuteafd_core::prefix::KvTierPlanMode,
}

// SM120, FP8 KV, 64 rows. Use each rank's largest settled plateau across the
// measured GLM-5.4 layouts. K3 1+2 (#38146, #38425) warmed long strides only
// at one row, so its smaller plateau does not justify a lower reserve.
// Growth is the largest settled step observed by the margin controller.
// Per-key capture_bytes are apportioned shares and cannot reproduce it.
pub(super) fn graph_working_set(gpus: usize, gpu: usize, rows: usize) -> WorkingSet {
    let (w1, growth) = match (gpus, gpu) {
        (1, 0) => (242, 34), // K4 1+4, none onboard (#38996)
        (2, 0) => (418, 56), // K4 2+4, layers 26..37 (#40796)
        (2, 1) => (416, 56),
        _ => unreachable!("GLM-5.4 has one or two coordinator cards"),
    };
    graph_reserve::scale_working_set_for_rows(WorkingSet {
        w1: w1 << 20, step_growth: growth << 20, capture_growth: growth << 20,
    }, rows as u32)
}

pub fn gather(request: &FactsRequest<'_>) -> Result<Glm54Inputs> { gather_with(request, None) }

/// Private native launch. Account for the extra paged banks before sizing either cache.
pub fn gather_mtp(request: &FactsRequest<'_>, depth: usize) -> Result<Glm54Inputs> {
    ensure!(request.draft.is_none(), "native MTP and DFlash2 cannot share a launch");
    ensure!(!request.kv_tier.uses_spark(), "native MTP banks cannot be exported through Spark KV tiering");
    ensure!(depth > 0 && depth < request.launch.shape.decode_rows, "invalid native MTP depth {depth}");
    gather_with(request, Some(depth))
}

fn gather_with(request: &FactsRequest<'_>, mtp: Option<usize>) -> Result<Glm54Inputs> {
    let launch = request.launch;
    let (cfg, shape, gpus) = (&launch.catalog.cfg, launch.shape, launch.shape.gpus);
    let capacities = request.cards.capacities();
    ensure!(capacities.len() == gpus && request.sparks.len() == launch.bank.sparks && launch.bank.cards == gpus,
        "the programs were opened for {gpus} cards and {} Sparks, and the plan has {} and {}", launch.bank.sparks,
        capacities.len(), request.sparks.len());
    super::routed::check_replies(launch.bank.sparks, request.replies)?;
    ensure!(shape.context <= cfg.max_position_embeddings, "GLM-5.4 has {} positions, not {}", cfg.max_position_embeddings, shape.context);

    let context = shape.context as u64;
    let context = Context::resolve(context, request.explicit_context.then_some(context));
    let cache = super::CacheLayout::new(cfg, gpus, 1, shape.sequences, shape.most_rows())?;
    let (extra_page, pending) = if mtp.is_some() { (cache.page_bytes + cache.index_page_bytes, cfg.hidden * 2) } else { (0, 0) };
    let open = if mtp.is_some() && cfg.kv_cache.is_bms() {
        cuteafd_core::BmsMarkSegment { layers: 1, channels: cuteafd_core::KV_BMS_MLA_CHANNELS }.bytes()
    } else { 0 };
    let draft_mark = (pending + open) as u64;
    let page = (cache.page_stride() + cache.index_page_stride() + extra_page) as u64;
    let page_rows = (super::window::PAGE_ROWS * gpus) as u64;
    let mut pool_facts = PoolFacts::new(context, request.pool_tokens.filter(|&tokens| tokens > 0), page_rows);
    pool_facts.target = request.target_pool_tokens;
    pool_facts.memory = capacities.iter().map(|&available_bytes| PoolMemory { available_bytes, bytes_per_unit: page }).collect();
    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts.clone()).context("the KV pool of GLM-5.4")?;

    let mark = MarkLayout::new(cfg, gpus).bytes()? as u64;
    if request.kv_tier.is_enabled() {
        ensure!(
            request.prefix_entries > 0,
            "GLM-5.4 KV_TIER={} requires --prefix-cache-entries > 0 (#1521)",
            request.kv_tier.label()
        );
        if request.kv_tier.uses_spark() {
            ensure!(
                launch.bank.sparks > 0 && !request.sparks.is_empty(),
                "GLM-5.4 KV_TIER={} requires connected Spark ranks (got {} Sparks; #1521)",
                request.kv_tier.label(),
                request.sparks.len()
            );
        }
    }
    let host_cache = request.host_cache_bytes != Some(0) && request.prefix_entries > 0;
    // Logical page geometry matches runtime `Prefix::layout()` (`PageOwners::Parity` on 2 GPUs:
    // each 64-token page lives on one card, while each positional mark spans all cards).
    let geometry = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: super::window::PAGE_ROWS as u64,
        page_bytes: page,
        mark_bytes: mark * gpus as u64 + draft_mark,
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let host_total = request.host.0;
    let raw_quota = if !host_cache { 0 } else {
        geometry.resolve(request.host_cache_bytes, context.maximum, shape.sequences as u64, host_total, geometry.chunk_bytes())
            .context("the host prefix cache of GLM-5.4 does not fit its quota")?
    };
    if request.kv_tier.is_enabled() {
        ensure!(
            raw_quota > 0,
            "GLM-5.4 KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled); pass --host-cache-bytes auto|<size> (#1521)",
            request.kv_tier.label()
        );
    }
    let kv_tier_host = if request.kv_tier.is_enabled() {
        Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                request.kv_tier,
                raw_quota,
                request.host_cache_bytes.is_some(),
                &request.sparks,
                request.target_pool_tokens,
                geometry,
                request.prefix_entries,
                request.prefix_min_tokens,
            )
            .context("GLM-5.4 KV_TIER host vault sizing")?,
        )
    } else {
        None
    };
    let quota = kv_tier_host.map_or(raw_quota, |p| p.total_pinned_bytes);
    // Under KV_TIER != off, v10 HostStore is disabled and GPU snapshots hold live device marks until
    // KvTierRuntime evicts them to Spark/DDR5; keep full device MarkArena slots instead of shrinking
    // to 2 HostStore staging slots.
    let host_stages_marks = raw_quota > 0 && !request.kv_tier.is_enabled();
    let mark_bytes = mark + draft_mark;
    let mark_slots = match request.prefix_entries {
        0 => 0,
        entries => request.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(shape.sequences as u64,
            entries, mark_bytes, request.prefix_mark_budget, host_stages_marks)),
    };
    if request.kv_tier.is_enabled() {
        ensure!(
            mark_slots > 0,
            "GLM-5.4 KV_TIER={} requires at least 1 device mark slot (got 0; check --prefix-entries / --prefix-slots; #1521)",
            request.kv_tier.label()
        );
    }

    let (budgets, code) = budgets_and_code("glm54", "GLM-5.4", &request.cards,
        &request.sparks, request.host, &vec![if mtp.is_some() { launch.program_set_with_mtp()? } else { launch.program_set() }; gpus]);

    let graph_reserve = (0..gpus).map(|gpu| if !request.decode_graphs { Ok(graph_reserve::disabled(gpu)) } else {
        graph_reserve::current_working_set(gpu, graph_working_set(gpus, gpu, shape.decode_rows))
    }).collect::<Result<Vec<_>, _>>()?;
    let vision = StillEncoder::planned(request.checkpoint, request.vision, request.vision_replicas, &budgets,
        request.media_cache_bytes.unwrap_or((8 << 30).min(host_total / 20))).context("the vision tower of GLM-5.4")?;
    let draft = request.draft.as_ref().map(|draft| {
        super::draft::check_context_slots(draft.context_slots, shape.sequences)?;
        Draft::new(LoopDrafter::open(cfg, &launch.plan, draft)?)
    }).transpose()
        .context("the drafter of GLM-5.4")?;
    let routed = launch.order();
    let built_in = format!("{}{}.", super::catalog::LAYERS, cfg.layers);
    let mut inputs = Glm54Inputs {
        cfg: cfg.clone(),
        plan: launch.plan.clone(),
        shape,
        context,
        pool,
        pool_facts,
        dense: launch.dense.clone(),
        program_scratch: launch.steps.scratch as u64,
        steps: (0..gpus).map(|gpu| launch.step_layout(gpu)).collect::<Result<_>>()?,
        contexts: (0..gpus).filter_map(|gpu| launch.context_layout(gpu).transpose()).collect::<Result<_>>()?,
        mark_slots: mark_slots.try_into()?,
        mark_bytes,
        // The experts, the tower and the drafter have loaders of their own.
        weight_load: MountLoad { fitq2_lanes: launch.card_staging_bytes()?, ..MountLoad::from_headers(request.checkpoint.tensors.iter().map(|tensor| &tensor.meta).filter(|header|
            !header.name.contains(".mlp.experts.") && !header.name.starts_with(VISION) && !header.name.starts_with(&built_in)), gpus)? }.allocations("glm54.mount"),
        draft,
        mtp: None,
        vision,
        expert_usage: request.expert_usage.then(|| cuteafd_core::expert_usage::Geometry { layers: cfg.layers, experts: cfg.experts,
            topk: cfg.topk, routed_layers: (0..cfg.layers).filter(|&layer| cfg.is_moe(layer)).collect() }),
        routed,
        card_experts: launch.card_experts()?,
        sparks: launch.bank.sparks,
        spark_experts: launch.spark_charges()?,
        links: spark_links(launch.bank.sparks, &shape, request.replies)?,
        code,
        graph_reserve,
        host_prefix: HostPrefixOwners { quota_bytes: quota, chunk_bytes: geometry.chunk_bytes().min(quota.max(1)) },
        raw_host_quota_bytes: raw_quota,
        host_geometry: geometry,
        prefix_entries: request.prefix_entries,
        prefix_min_tokens: request.prefix_min_tokens,
        kv_tier_host,
        budgets,
        resident_weight_limit: request.resident_weight_limit,
        static_expert_cache: None,
        partial_expert_cache: None,
        dmabuf_kv: request.kv_tier.uses_spark(),
        record_scratch: None,
    };
    if let Some(depth) = mtp { inputs.plan_mtp(launch, depth)?; }
    Ok(inputs)
}

/// Converges `inputs.kv_tier_host`, `inputs.host_prefix.quota_bytes`, `admitted.solved`, and
/// the solved `#1519` `SparkKvTierPlan` using the final post-admission Spark capacity units and
/// `inputs.prefix_min_tokens` BEFORE publishing or allocating any runtime state.
pub fn finalize_kv_tier_host_with_readmit(
    mut inputs: Glm54Inputs,
    mut admitted: Admitted,
    kv_tier: cuteafd_core::prefix::KvTierPlanMode,
    explicit_host_budget: bool,
    target_pool_tokens: Option<u64>,
    mut readmit: impl FnMut(Glm54Inputs) -> Result<(Glm54Inputs, Admitted)>,
) -> Result<(
    Glm54Inputs,
    Admitted,
    Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
)> {
    if !kv_tier.uses_spark() {
        return Ok((inputs, admitted, None));
    }
    for pass in 0..=3 {
        let components = inputs.spark_kv_components()?;
        let spark_kv_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            inputs.sparks,
            super::window::PAGE_ROWS as u16,
            &components,
            target_pool_tokens,
        )
        .with_context(|| {
            format!(
                "GLM-5.4 KV_TIER={} Spark vault admission refused",
                kv_tier.label()
            )
        })?;
        let exact_host = inputs.exact_kv_tier_host_plan(
            kv_tier,
            explicit_host_budget,
            spark_kv_plan.runtime_capacity_units()?,
        )?;
        if inputs.kv_tier_host == exact_host {
            return Ok((inputs, admitted, Some(spark_kv_plan)));
        }
        if pass == 3 {
            break;
        }
        inputs.kv_tier_host = exact_host;
        if let Some(plan) = exact_host {
            inputs.host_prefix.quota_bytes = plan.total_pinned_bytes;
        }
        let (refined_inputs, refined_admitted) = readmit(inputs)?;
        inputs = refined_inputs;
        admitted = refined_admitted;
    }
    anyhow::bail!(
        "GLM-5.4 KV_TIER={} host vault admission failed to converge within 3 refinement passes",
        kv_tier.label()
    )
}

/// The experts of the smaller package.
const SMALL_PACKAGE_BITS: f64 = 3.0;

/// A refusal for lack of memory, with what each device lacks and what helps.
#[derive(Debug)]
pub struct TooSmall {
    pub shortfall: Shortfall,
    pub refusal: Refusal,
    pub remedy: String,
}

impl std::fmt::Display for TooSmall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{} ({})", self.shortfall, self.refusal) }
}

impl std::error::Error for TooSmall {}

fn remedy(gpus: usize, sparks: usize, onboard: Onboard, expert_bits: f64) -> String {
    let layout = match (gpus, sparks) {
        (_, 0) => "The cards alone can't hold GLM-5.4's experts: add 4 Sparks, or 2 with a second RTX card or the package with 3-bit experts.",
        (1, 2) if expert_bits > SMALL_PACKAGE_BITS => "Use the GLM-5.4 package with 3-bit experts, 4 Sparks or a second RTX card.",
        (1, 2) => "Use 4 Sparks or a second RTX card, or lower MAX_CONTEXT, POOL_TOKENS or concurrency.",
        _ => "Lower MAX_CONTEXT, POOL_TOKENS, PREFILL_ROWS or concurrency.",
    };
    match onboard {
        Onboard::Auto => layout.into(),
        // All of them on the cards means a launch without Sparks, whatever number the user gives.
        Onboard::Layers(_) if sparks == 0 => format!("RTX_EXPERT_LAYERS keeps the experts on the cards and Sparks out of the launch: set it to auto. {layout}"),
        Onboard::Layers(held) => format!("RTX_EXPERT_LAYERS keeps {held} expert layers on the cards: set it to auto. {layout}"),
    }
}

/// Solves the launch, for the plan and for the server. A refusal for lack of memory is a [`TooSmall`].
pub fn admit(launch: &Launch, inputs: &Glm54Inputs, onboard: Onboard, replies: SparkReplyFormats) -> Result<Admitted> {
    let request = inputs.request(onboard, replies);
    let refusal = match inputs.admit(request.clone()) {
        Ok(admitted) => return Ok(admitted),
        Err(refusal) => refusal,
    };
    // Preserve the failing shard in diagnostics even when the solver reports an impossible split.
    let fixed = match onboard {
        Onboard::Layers(held) => Some(held),
        Onboard::Auto => inputs.static_expert_cache.as_ref().filter(|cache| cache.plan.has_cached_experts())
            .map(|cache| cache.plan.pinned_layer_count),
    };
    let candidates = inputs.spark_experts.iter().enumerate().rev()
        .filter(|(held, _)| fixed.is_none_or(|count| count == *held));
    if let Some(why) = candidates.flat_map(|(_, ranks)| ranks).find_map(|rank| rank.load.as_ref().err()) {
        anyhow::bail!("GLM-5.4 Sparks cannot load {why}: {refusal}");
    }
    if !lacks_memory(&refusal) { return Err(refusal.into()); }
    Err(match inputs.shortfall(request) {
        Ok(Some(shortfall)) => {
            let remedy = remedy(inputs.shape.gpus, inputs.sparks, onboard, launch.expert_bits()?);
            TooSmall { shortfall, refusal, remedy }.into()
        }
        // What each device lacks is only an explanation: without it the refusal stands as it is.
        _ => refusal.into(),
    })
}

/// Opt-in `#1567` `EXPERT_SWAP_BOUNDARY=static|on` configuration passed into [`admit_with_boundary`].
pub use cuteafd_loader_placement::placement::expert_cache::ExpertSwapOptions;

use cuteafd_loader_placement::placement::expert_cache::{
    classify_partial_cache_shortfall as classify_shortfall, is_capacity_shortfall,
    is_spark_capacity_shortfall, unfilled_cache_fallback, Attempt, CacheWorkspace,
};

fn fallback_off(mut pass1: Admitted, reason: PartialCacheFallback) -> Admitted {
    pass1.partial_cache_fallback = Some(reason);
    pass1
}

/// Solves GLM-5.4 admission honoring `swap.boundary`:
/// - `Off`: 100% identical to [`admit`] (`partial_expert_cache = None`).
/// - `Static` / `On`: runs exact 2-pass discovery -> `P_min` -> zero-partial dry-run -> balanced
///   looped-priority startup fill convergence (`other_bytes == 0`), failing closed on unsupported
///   topologies/formats/speculation and filtering complete layers (`resident_experts.is_none()`)
///   out of online swapping (`253152d6ee`).
pub fn admit_with_boundary(
    launch: &Launch,
    inputs: Glm54Inputs,
    onboard: Onboard,
    replies: SparkReplyFormats,
    swap: &ExpertSwapOptions,
) -> Result<(Glm54Inputs, Admitted)> {
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        placement::{expert_cache::solve_workspace, planner::Location},
    };

    let boundary = swap.boundary;
    if !boundary.is_enabled() {
        ensure!(
            swap.budget_bytes.is_none() && swap.ranking.is_none(),
            "expert static diagnostic overrides require EXPERT_SWAP_BOUNDARY=static or on"
        );
        let admitted = admit(launch, &inputs, onboard, replies)?;
        return Ok((inputs, admitted));
    }

    let online_mode = boundary.is_online();
    ensure!(
        inputs.shape.gpus == 1,
        "GLM-5.4 EXPERT_SWAP_BOUNDARY={boundary} requires 1 coordinator GPU (TP2 is not supported in v1)"
    );
    ensure!(
        inputs.sparks > 0,
        "GLM-5.4 EXPERT_SWAP_BOUNDARY={boundary} requires active Sparks ({} to {} Sparks)",
        super::routed::SPARK_WORLDS[0],
        super::routed::SPARK_WORLDS[super::routed::SPARK_WORLDS.len() - 1]
    );
    // GLM-5.4 `bank.routed` is unconditionally `SlotPrograms` (slot-ABI).
    if online_mode {
        super::routed::check_online_swap_sparks(inputs.sparks)?;
        ensure!(
            launch.bank.tile_order == ExpertTileOrder::InputMajor,
            "GLM-5.4 EXPERT_SWAP_BOUNDARY=on requires InputMajor tile order, got {:?}",
            launch.bank.tile_order
        );
    }
    if let Onboard::Layers(p) = onboard {
        ensure!(
            p < inputs.routed.len(),
            "GLM-5.4 EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer \
             (RTX_EXPERT_LAYERS={p} pins all {} routed layers)",
            inputs.routed.len()
        );
    }

    // Pass 1: exact `Off` discovery to lock target KV pool (`pool_tokens*`) and audit baseline.
    let pass1 = admit(launch, &inputs, onboard, replies)?;
    let target_pool_tokens = pass1.placement.pool_tokens;
    let ref_off_onboard_layers = pass1.placement.onboard_layers;
    let ref_off_arena_bytes: u64 = pass1
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| {
            a.location == Location::coordinator(0)
                && a.category == Category::Experts
                && a.view.is_none()
        })
        .map(|a| a.bytes)
        .sum();
    if ref_off_onboard_layers >= inputs.routed.len() {
        return Ok((inputs, fallback_off(pass1, PartialCacheFallback::AllLayersOnCards)));
    }

    let cfg = &launch.catalog.cfg;
    let online_spark_extra = if online_mode {
        let (arena, reg) = cuteafd_loader_placement::placement::expert_cache::spark_expert_export_bytes()?;
        arena.saturating_add(reg)
    } else {
        0
    };

    // Account for any non-expert Spark allocations (e.g. still vision tower on Spark 0) when picking initial P_min.
    let spark_non_expert_bytes: Vec<u64> = (0..inputs.sparks)
        .map(|rank| {
            let loc = spark_location(rank);
            let expert_prefix = format!("glm54.spark.{rank}.");
            pass1
                .solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.location == loc && !a.id.starts_with(&expert_prefix))
                .map(|a| a.bytes)
                .sum::<u64>()
        })
        .collect();

    let initial_pinned_p = match onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => {
            let spark_fits = |p: usize| -> bool {
                inputs.spark_experts.get(p).is_some_and(|ranks| {
                    ranks.len() == inputs.sparks
                        && ranks.iter().enumerate().all(|(rank, charge)| {
                            let Some(budget) = inputs.budgets.iter().find(|b| b.id == format!("spark{rank}")) else {
                                return false;
                            };
                            let Ok(avail) = budget.available() else {
                                return false;
                            };
                            let pt = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(charge.experts);
                            let need = charge
                                .experts
                                .saturating_add(pt)
                                .saturating_add(charge.owners)
                                .saturating_add(charge.runtime)
                                .saturating_add(spark_non_expert_bytes[rank])
                                .saturating_add(online_spark_extra);
                            need <= avail
                        })
                })
            };
            (0..inputs.routed.len())
                .find(|&p| spark_fits(p))
                .unwrap_or(ref_off_onboard_layers)
        }
    };
    ensure!(
        initial_pinned_p < inputs.routed.len(),
        "GLM-5.4 EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer"
    );

    let masked_links = spark_links_with_masks(inputs.sparks, &launch.shape, replies, true)?;
    let max_pinned_p = match onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => ref_off_onboard_layers.max(initial_pinned_p).min(inputs.routed.len() - 1),
    };
    // Pin `pool` to `off`'s exact `target_pool_tokens` (`sampled_baseline::solve_prepared` derives
    // `request.pool` from `self.pool`, so pinning `self.pool` prevents the zero-partial dry-run
    // from swallowing freed VRAM into an expanded KV pool!).
    let mut locked_pool = inputs.pool;
    locked_pool.pin_selected(target_pool_tokens);

    let given = CacheStart { launch, inputs: &inputs, onboard, replies, swap, pinned: initial_pinned_p..=max_pinned_p, masked_links,
        locked_pool, target_pool_tokens, ref_off_onboard_layers, ref_off_arena_bytes };
    Ok(match solve_workspace(|workspace| admit_cache(&given, workspace))? {
        Ok(solved) => solved,
        Err(reason) => (inputs, fallback_off(pass1, reason)),
    })
}

/// What [`admit_with_boundary`] knows before it chooses the card's expert workspace.
struct CacheStart<'a> {
    launch: &'a Launch,
    inputs: &'a Glm54Inputs,
    onboard: Onboard,
    replies: SparkReplyFormats,
    swap: &'a ExpertSwapOptions,
    pinned: std::ops::RangeInclusive<usize>,
    masked_links: Vec<PreparedSparkLink>,
    locked_pool: PoolPolicy,
    target_pool_tokens: u64,
    ref_off_onboard_layers: usize,
    ref_off_arena_bytes: u64,
}

/// Passes 1b and 2 with one size of the card's expert workspace, which the dry run has to leave room for.
fn admit_cache(given: &CacheStart<'_>, workspace: CacheWorkspace) -> Result<Attempt<(Glm54Inputs, Admitted)>> {
    use cuteafd_core::expert_cache::StartupFillBudget;
    use cuteafd_loader_placement::{
        formats::fitq2::{rank_arena_layout, RoutedLayerStaging},
        placement::{
            expert_cache::{
                extract_online_expert_codes, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission,
                Fitq2SplitWorkSizing, OnlinePullPlanSizing,
            },
            fitq2_admission::rising,
            planner::{Pin, Request},
        },
    };
    use std::collections::BTreeSet;

    let &CacheStart { launch, inputs, onboard, replies, swap, ref pinned, ref masked_links, locked_pool, target_pool_tokens,
        ref_off_onboard_layers, ref_off_arena_bytes } = given;
    let (boundary, online_mode, cfg) = (swap.boundary, swap.boundary.is_online(), &launch.catalog.cfg);

    // Pass 1b: exact zero-partial dry-run at `(pinned_p, target_pool_tokens)` to measure true GPU 0 slack
    // across all phases (auto-stepping `pinned_p` upward only on Spark shortfall under `Onboard::Auto`).
    // If `online_mode` fails capacity shortfall with online pull/export owners included, retry an
    // owner-free dry run (`dry_omitted_online = true`) and accept it in Pass 2 ONLY if every cached
    // remote layer fills 100% completely (`swappable_layer_ids.is_empty()`), so Pass 2 strips online
    // owners anyway (`253152d6ee`).
    struct DryCandidate {
        pinned_p: usize,
        workspace_rows: usize,
        card_workspace: [u64; 2],
        card_scratch: Vec<u64>,
        split: Fitq2SplitWorkSizing,
        online_sizing: Option<OnlinePullPlanSizing>,
        whole_staged: Vec<(usize, RoutedLayerStaging)>,
        dry_admitted: Admitted,
        dry_omitted_online: bool,
    }

    let run_dry_pass = |include_online: bool| -> Result<(Option<DryCandidate>, Option<PartialCacheFallback>)> {
        let mut last_fallback: Option<PartialCacheFallback> = None;
        for pinned_p in pinned.clone() {
            let remote_count = inputs.routed.len() - pinned_p;
            let mut split = Fitq2SplitWorkSizing::compute(
                launch.shape.decode_rows,
                cfg.hidden,
                cfg.topk,
                cfg.experts,
                remote_count,
            )?;
            if swap.splits_prefill() {
                split = split.with_prefill(launch.shape.prefill_rows, launch.shape.waves, cfg.hidden, cfg.topk, remote_count)?;
            }
            // With a prefill split the partial layers run the prefill programs too, so the card needs their scratch.
            let split_prefill = split.prefill.is_some();
            let workspace_rows = workspace.rows(pinned_p > 0 || split_prefill, launch.shape.decode_rows, launch.shape.most_rows());
            let [ws_scratch, ws_output] = launch.bank.card_workspace_for_rows(workspace_rows)?;
            let card_workspace = [ws_scratch as u64, ws_output as u64];
            let card_scratch = launch.bank.card_scratch_for_rows(workspace_rows)?;
            let online_sizing = if include_online {
                let sizing = OnlinePullPlanSizing::compute(
                    &launch.view,
                    cfg.hidden,
                    cfg.moe_intermediate,
                    cfg.experts,
                    true,
                    inputs.sparks,
                    remote_count,
                )?;
                Some(if split_prefill { sizing.with_prefill_bitsets(cfg.experts, remote_count)? } else { sizing })
            } else {
                None
            };
            let whole_staged: Vec<(usize, RoutedLayerStaging)> = if pinned_p > 0 {
                let mut whole_ids = inputs.routed[..pinned_p].to_vec();
                whole_ids.sort_unstable();
                launch.bank.card_layers(&launch.view, 0, &whole_ids)?
            } else {
                Vec::new()
            };
            let dry_arena = if whole_staged.is_empty() {
                None
            } else {
                Some(rank_arena_layout(0, "fitq2", &rising(&whole_staged))?)
            };

            let mut dry_inputs = inputs.clone();
            dry_inputs.pool = locked_pool;
            dry_inputs.links = masked_links.clone();
            dry_inputs.partial_expert_cache = Some(PartialCacheContract {
                pinned_layers: pinned_p,
                arena_layout: dry_arena,
                workspace_rows,
                card_workspace,
                card_scratch: card_scratch.clone(),
                split,
                online: online_sizing,
            });
            let dry_req = Request {
                pool: Pin::Exact(target_pool_tokens),
                onboard: Pin::Exact(pinned_p as u64),
                ..inputs.request(onboard, replies)
            };
            match dry_inputs.admit(dry_req) {
                Ok(dry_admitted) => {
                    return Ok((
                        Some(DryCandidate {
                            pinned_p,
                            workspace_rows,
                            card_workspace,
                            card_scratch,
                            split,
                            online_sizing,
                            whole_staged,
                            dry_admitted,
                            dry_omitted_online: online_mode && !include_online,
                        }),
                        None,
                    ));
                }
                Err(err) => {
                    let err = anyhow::Error::new(err);
                    if onboard == Onboard::Auto
                        && pinned_p < *pinned.end()
                        && is_spark_capacity_shortfall(&err)
                    {
                        last_fallback = Some(classify_shortfall(&err));
                        continue;
                    }
                    if is_capacity_shortfall(&err) {
                        return Ok((None, Some(classify_shortfall(&err))));
                    }
                    return Err(err).context("GLM-5.4 EXPERT_SWAP_BOUNDARY dry-run admission failed");
                }
            }
        }
        Ok((None, last_fallback))
    };

    let (mut selected_dry, primary_fallback) = run_dry_pass(online_mode)?;
    if selected_dry.is_none() && online_mode {
        // Retry without online pull/export owners; Pass 2 accepts this candidate ONLY if every
        // cached remote layer fills completely (`swappable_layer_ids.is_empty()`).
        let (owner_free_dry, _) = run_dry_pass(false)?;
        selected_dry = owner_free_dry;
    }

    let Some(DryCandidate {
        pinned_p,
        workspace_rows,
        card_workspace,
        card_scratch,
        split,
        online_sizing,
        whole_staged,
        dry_admitted,
        dry_omitted_online,
    }) = selected_dry
    else {
        let reason = primary_fallback.unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
            detail: "no feasible P_min found for partial expert cache".into(),
        });
        return Ok(Attempt::Refused(reason));
    };

    let target_pool_tokens = dry_admitted.placement.pool_tokens;
    let mut cache_budget = swap.partial_cache_budget(&dry_admitted.solved, inputs.resident_weight_limit);

    let pinned_set: BTreeSet<usize> = inputs.routed[..pinned_p].iter().copied().collect();

    let start = cuteafd_loader_placement::placement::saved_use::StartOrder::new(
        swap.ranking.as_ref(), swap.saved_use.as_ref(), &launch.view, &inputs.routed, cfg.experts,
    );

    // Pass 2: converge balanced partial startup fill (prioritizing GLM-5.4 looped layers L26..=53)
    // + exact unified arena admission (`other_bytes == 0`).
    let mut last_error: Option<anyhow::Error> = None;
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
        let (plan, partial_staged, layer_specs) = launch.bank.plan_balanced_partial_fill(
            &launch.view,
            &launch.catalog,
            &launch.plan,
            &pinned_set,
            &fill_budget,
            start.fill(),
        )?;
        if partial_staged.is_empty() {
            break;
        }
        if workspace.idles(pinned_p > 0 || split.prefill.is_some(), &plan) {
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
            // The owner-free candidate is admissible ONLY when all cached layers fill completely
            // (so online pull/export owners are unneeded). Because partial layers remain, online
            // owners would be required — fall back to `Off` with the original online shortfall!
            let reason = primary_fallback.unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
                detail: "online pull/export allocations did not fit and cached layers did not fill completely".into(),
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
        for facts in all_rtx_layers.iter_mut().filter_map(|(_, staging)| staging.layer_wide.as_mut()) {
            facts.split_prefill = split.prefill.is_some();
        }
        all_rtx_layers.sort_by_key(|(id, _)| *id);
        let arena_layout = rank_arena_layout(0, "fitq2", &rising(&all_rtx_layers))?;

        let mut pass2_inputs = inputs.clone();
        pass2_inputs.pool = locked_pool;
        pass2_inputs.links = masked_links.clone();
        pass2_inputs.partial_expert_cache = Some(PartialCacheContract {
            pinned_layers: pinned_p,
            arena_layout: Some(arena_layout.clone()),
            workspace_rows,
            card_workspace,
            card_scratch: card_scratch.clone(),
            split,
            online: attempt_online_sizing,
        });
        let pass2_req = Request {
            pool: Pin::Exact(target_pool_tokens),
            onboard: Pin::Exact(pinned_p as u64),
            ..inputs.request(onboard, replies)
        };
        match pass2_inputs.admit(pass2_req) {
            Ok(mut admitted) if admitted.placement.pool_tokens == target_pool_tokens => {
                let online = attempt_online_sizing.map(|sizing| Fitq2OnlineCacheAdmission {
                    sizing,
                    expert_codes: extract_online_expert_codes(&layer_specs, &swappable_layer_ids),
                    start: start.clone(),
                });
                admitted.partial_expert_cache = Some(Fitq2PartialCacheAdmission {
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
                });
                admitted.partial_cache_fallback = None;
                return Ok(Attempt::Admitted((pass2_inputs, admitted)));
            }
            Ok(admitted) => {
                last_error = Some(anyhow::anyhow!(
                    "GLM-5.4 partial expert cache pass2 pool_tokens {} < target {}",
                    admitted.placement.pool_tokens,
                    target_pool_tokens
                ));
                cache_budget = cache_budget.saturating_mul(97) / 100;
            }
            Err(err) => {
                let err = anyhow::Error::new(err);
                if is_capacity_shortfall(&err) {
                    last_error = Some(err);
                    cache_budget = cache_budget.saturating_mul(96) / 100;
                } else {
                    return Err(err).context("GLM-5.4 EXPERT_SWAP_BOUNDARY pass-2 admission failed");
                }
            }
        }
    }

    let reason = unfilled_cache_fallback(last_error.as_ref(), dry_omitted_online.then_some(primary_fallback).flatten());
    Ok(Attempt::Refused(reason))
}

// The FITQ receiver lives in the serving crate, which depends on this loader.
// Install its metadata-only pricer at daemon startup. A loader-only caller
// cannot safely substitute mount staging for a required push.
type PushPlanner = fn(&Launch, &Glm54Inputs, &Admitted) -> Result<Admitted>;
static PUSH_PLANNER: std::sync::OnceLock<PushPlanner> = std::sync::OnceLock::new();

pub fn register_push_planner(planner: PushPlanner) {
    PUSH_PLANNER.set(planner).expect("GLM-5.4 push planner already registered");
}

pub fn plan_transfer(launch: &Launch, inputs: &Glm54Inputs, prior: Admitted) -> Result<Admitted> {
    use cuteafd_loader_placement::push_load::{namespace, required_namespace};
    let snapshot = launch.view.snapshot();
    if required_namespace(snapshot, namespace(snapshot))?.is_none() {
        return Ok(prior);
    }
    ensure!(matches!(launch.shape.gpus, 1 | 2) && inputs.sparks > 0 && prior.placement.onboard_layers < inputs.routed.len(),
        "GLM-5.4 SparkNest push requires one or two RTX devices and routed layers on Sparks");
    let planner = PUSH_PLANNER.get().context("GLM-5.4 SparkNest push requires the daemon FITQ planner")?;
    planner(launch, inputs, &prior)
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
        assert!(is_spark_capacity_shortfall(&spark_err));
        match classify_shortfall(&spark_err) {
            PartialCacheFallback::SparkCapacityShortfall { detail } => {
                assert!(detail.contains("spark0"), "outer detail lost: {detail}");
            }
            other => panic!("expected SparkCapacityShortfall, got {other:?}"),
        }

        let rtx_err = full_context_shortfall("rtx0");
        assert!(!is_spark_capacity_shortfall(&rtx_err));
        match classify_shortfall(&rtx_err) {
            PartialCacheFallback::CardVramShortfall { detail } => {
                assert!(detail.contains("rtx0"), "outer detail lost: {detail}");
            }
            other => panic!("expected CardVramShortfall, got {other:?}"),
        }

        let host_err = full_context_shortfall("host");
        assert!(!is_spark_capacity_shortfall(&host_err));
        match classify_shortfall(&host_err) {
            PartialCacheFallback::HostOrOtherShortfall { detail } => {
                assert!(detail.contains("host"), "outer detail lost: {detail}");
            }
            other => panic!("expected HostOrOtherShortfall, got {other:?}"),
        }
    }
}
