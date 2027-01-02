//! Gathers the facts of one Ling-3.3-flash launch for the shared placement solver.
//! Both `cuteafd plan --layout` and `serve-ling33` call [`gather`], differing only in [`Cards`].
use super::{
    cache::{host_cache_geometry, CacheLayout, INDEX_RATIO, PAGE_ROWS},
    catalog::Format,
    launch::Launch,
    draft::{DraftHome, DraftRequest, Ling33Drafter},
    placement::{
        spark_links, spark_links_with_masks, spark_location, Admitted, Draft, Ling33Inputs,
        Ling33Vision, PartialCacheContract, PartialCacheFallback, Shortfall,
    },
    routed::{self, CardClass, RoutedBank},
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_loader_placement::placement::{
    graph_reserve::{self, WorkingSet},
    fitq2_admission::{budgets_and_code, lacks_memory},
    planner::{serving::HostPrefixOwners, Allocation, Context, Lifetime, Location, Phase, Refusal},
    expert_cache::{Attempt, CacheWorkspace},
    Onboard, PoolFacts, PoolMemory, PoolPolicy, PreparedSparkLink, ResidentWeights,
};
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_loader_plan::plan::MediaMode;

pub use cuteafd_loader_placement::placement::fitq2_admission::{Cards, MeasuredCard};

/// The drafter a launch was given.
#[derive(Debug, Clone, Copy)]
pub struct DraftFacts<'a> {
    /// Snapshot of `inclusionAI/Ling-3.3-flash-dspark`.
    pub snapshot: &'a std::path::Path,
    /// `DRAFT_KV_CACHE`.
    pub kv_cache: cuteafd_core::MlaKvLayout,
    /// SMs of each card, as the launch has them.
    pub sms: &'a [u32],
    /// The installed `PROGRAMS.json`: it has to list the programs of these rings.
    pub programs: &'a std::path::Path,
}

pub struct FactsRequest<'a> {
    pub checkpoint: &'a Checkpoint,
    pub launch: &'a Launch,
    pub cards: Cards,
    /// Managed memory bytes of each Spark (`sparks.len() == launch.bank.sparks`).
    pub sparks: Vec<u64>,
    pub explicit_context: bool,
    pub pool_tokens: Option<u64>,
    pub target_pool_tokens: Option<u64>,
    pub vision: MediaMode,
    pub vision_replicas: usize,
    pub media_cache_bytes: Option<u64>,
    /// `(total_bytes, available_bytes)` of host RAM.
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
    /// None: the launch does not draft.
    pub draft: Option<DraftFacts<'a>>,
    /// Exclusive whole-page KV tiering mode (`--kv-tier`, default `Off`; `#1521`).
    pub kv_tier: cuteafd_core::prefix::KvTierPlanMode,
}

/// W1 remains the provisional Ling-3.2 estimate. Single-capture growth is independent
/// of the number of buckets and uses the largest observed jump on either rank.
pub fn graph_working_set(gpus: usize, decode_rows: usize) -> WorkingSet {
    const MIB: u64 = 1 << 20;
    let base_mib = if gpus == 1 { 402u64 } else { 440u64 };
    let scaled = |mib: u64| {
        (mib * MIB * decode_rows.max(64) as u64)
            .div_ceil(64)
            .next_multiple_of(2 * MIB)
    };
    // Two RTXs reached 22 MiB each (#41049) and 26 MiB each with speculation
    // (#41610). Keep the one-card estimate until measured on that layout.
    let capture_growth = if gpus == 2 { 26 } else { 20 } * MIB;
    WorkingSet { w1: scaled(base_mib), step_growth: 0, capture_growth }
}

#[test]
fn graph_reserve_covers_capture_growth_without_moving_the_soft_cap() {
    const MIB: u64 = 1 << 20;
    for (gpus, soft, growth) in [(1, 498, 20), (2, 536, 26)] {
        for rank in 0..gpus {
            let set = graph_working_set(gpus, 64);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, set).unwrap();
            assert_eq!(policy.base_bytes, soft * MIB);
            assert_eq!(policy.growth_headroom, Some(2 * growth * MIB));
            assert_eq!(policy.bytes, (soft + 2 * growth) * MIB);
        }
    }
}

pub fn gather(request: &FactsRequest<'_>) -> Result<Ling33Inputs> {
    let launch = request.launch;
    let (cfg, shape, gpus) = (&launch.catalog.cfg, launch.shape, launch.shape.gpus);
    let capacities = request.cards.capacities();
    ensure!(
        capacities.len() == gpus && request.sparks.len() == launch.bank.sparks() && launch.bank.cards() == gpus,
        "Ling-3.3-flash programs were opened for {gpus} card(s) and {} Spark(s), and the plan has {} and {}",
        launch.bank.sparks(),
        capacities.len(),
        request.sparks.len()
    );
    if let Some(bank) = launch.bank.fitq() {
        let prefill_req = if bank.programs.prefill == cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8 {
            cuteafd_loader_placement::plan::fitq_prefill::Request::Int8
        } else {
            cuteafd_loader_placement::plan::fitq_prefill::Request::Exact
        };
        routed::check_replies(bank.sparks, prefill_req, request.replies)?;
    }
    ensure!(
        shape.context <= cfg.max_position,
        "Ling-3.3-flash has {} positions, not {}",
        cfg.max_position,
        shape.context
    );
    if request.kv_tier.is_enabled() {
        ensure!(
            request.prefix_entries > 0,
            "Ling-3.3-flash KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
            request.kv_tier.label()
        );
        if request.kv_tier.uses_spark() {
            ensure!(
                launch.bank.sparks() > 0,
                "Ling-3.3-flash KV_TIER={} requires at least one Spark rank (got 0; #1521)",
                request.kv_tier.label()
            );
        }
    }

    let context = shape.context as u64;
    let context = Context::resolve(context, request.explicit_context.then_some(context));
    let page_rows = PAGE_ROWS as u64;
    let mut pool_facts = PoolFacts::new(context, request.pool_tokens.filter(|&t| t > 0), page_rows);
    pool_facts.target = request.target_pool_tokens;
    for gpu in 0..gpus {
        let cache = CacheLayout::new(cfg, gpus, shape.owners, gpu, launch.kv_cache, INDEX_RATIO, shape.sequences)?;
        let per_page = (cache.unit_bytes()? / INDEX_RATIO) as u64;
        pool_facts.memory.push(PoolMemory { available_bytes: capacities[gpu], bytes_per_unit: per_page });
    }
    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts.clone())
        .context("the KV pool of Ling-3.3-flash")?;

    // Whole on one card: the first of one, the second of two. Every request keeps a ring.
    let draft = request.draft.map(|facts| {
        // Here, and not when the drafter is loaded: by then the whole target is on the cards.
        let list = std::fs::read(facts.programs).with_context(|| format!("reading {}", facts.programs.display()))?;
        cuteafd_ffi::ling33_draft::validate_list(&serde_json::from_slice(&list)?, facts.kv_cache)
            .with_context(|| format!("{} lacks a program for {} rings", facts.programs.display(), facts.kv_cache.program_tag()))?;
        let home = DraftHome::of(gpus);
        let sms = *facts.sms.get(home.gpu() as usize).context("the drafter's card has no SM count")? as usize;
        let drafter = Ling33Drafter::open(cfg, &DraftRequest { snapshot: facts.snapshot, home, context_slots: shape.sequences,
            sequences: shape.sequences, kv_cache: facts.kv_cache, context: shape.context, sms })?;
        let push = draft_push(&drafter, gpus)?;
        Draft::new(drafter, push)
    }).transpose().context("the drafter of Ling-3.3-flash")?;

    // Host prefix cache is planned in 256-token units (4 MLA KV record pages + 1 CSA index page)
    // and mark slots follow the shared sum-over-cards rule (`total_mark_bytes`, #45909).
    let host_cache = request.host_cache_bytes != Some(0) && request.prefix_entries > 0;
    // A mark has the drafter's rings too, so fewer marks fit a budget.
    let draft_mark = draft.as_ref().map_or(Ok(0), |draft| draft.drafter.mark_bytes())?;
    let geometry = host_cache_geometry(cfg, gpus, launch.kv_cache, launch.kda_state, draft_mark)?;
    let host_total = request.host.0;
    let raw_quota = if !host_cache {
        0
    } else {
        geometry
            .resolve(
                request.host_cache_bytes,
                context.maximum,
                shape.sequences as u64,
                host_total,
                geometry.chunk_bytes(),
            )
            .context("the host prefix cache of Ling-3.3-flash does not fit its quota")?
    };
    if request.kv_tier.is_enabled() {
        ensure!(
            raw_quota > 0,
            "Ling-3.3-flash KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled); pass --host-cache-bytes auto|<size> (#1521)",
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
            .context("Ling-3.3-flash KV_TIER host vault sizing")?,
        )
    } else {
        None
    };
    let quota = kv_tier_host.map_or(raw_quota, |p| p.total_pinned_bytes);
    // Under KV_TIER != off, v10 HostStore is disabled and GPU snapshots hold live device marks until
    // KvTierRuntime evicts them to Spark/DDR5; keep full device MarkArena slots instead of shrinking
    // to 2 HostStore staging slots.
    let host_stages_marks = raw_quota > 0 && !request.kv_tier.is_enabled();
    let mark_slots = match request.prefix_entries {
        0 => 0,
        entries => request.prefix_slots.unwrap_or_else(|| {
            cuteafd_core::prefix::mark_slots_with_host(
                shape.sequences as u64,
                entries,
                geometry.mark_bytes,
                request.prefix_mark_budget,
                host_stages_marks,
            )
        }),
    };
    if request.kv_tier.is_enabled() {
        ensure!(
            mark_slots > 0,
            "Ling-3.3-flash KV_TIER={} requires at least 1 device mark slot (got 0; check --prefix-entries / --prefix-slots; #1521)",
            request.kv_tier.label()
        );
    }

    let programs = (0..gpus).map(|gpu| launch.program_set_on(gpu, request.draft.map(|facts| facts.kv_cache))).collect::<Result<Vec<_>>>()?;
    let (budgets, code) = budgets_and_code("ling33", "Ling-3.3-flash", &request.cards,
        &request.sparks, request.host, &programs);

    let graph_reserve = (0..gpus)
        .map(|gpu| {
            Ok(if !request.decode_graphs {
                graph_reserve::disabled(gpu)
            } else {
                graph_reserve::current_working_set(gpu, graph_working_set(gpus, shape.decode_rows))?
            })
        })
        .collect::<Result<_>>()?;

    let vision_decoded_host = launch
        .catalog
        .decoded_host_bytes(&launch.view, launch.catalog.vision().map(|(name, _)| name))? as u64;
    let vision = Ling33Vision::planned_for_view(
        Some(&launch.view),
        request.vision,
        request.vision_replicas,
        &budgets,
        request.media_cache_bytes.unwrap_or((8 << 30).min(host_total / 20)),
        vision_decoded_host,
    )
    .context("the vision tower of Ling-3.3-flash")?;

    let mark_slots_usize: usize = mark_slots.try_into()?;
    let states = (0..gpus)
        .map(|gpu| launch.state_layout(gpu, shape.sequences, mark_slots_usize))
        .collect::<Result<Vec<_>>>()?;

    // Mounted load host staging (T7 §1.5): all stored tensors stream through `fitq2_lanes`,
    // and decoded matrices decode sequentially (`max(fitq2_lanes, decoded_host_bytes)`).
    let (card_experts, mount_bytes) = launch.card_experts_and_staging()?;
    let (id, group) = match launch.catalog.format {
        Format::Fitq2 => ("ling33.mount.fitq2_lanes", "mounted FITQ 2.0 staging and Bf16Rows decode"),
        Format::Fp8 => ("ling33.mount.fp8", "host memory that reads the mounted FP8 checkpoint"),
    };
    let weight_load = if mount_bytes > 0 {
        vec![Allocation::buffer(
            id,
            Location::HOST,
            mount_bytes,
            Lifetime { first: Phase::Load, last: Phase::Load },
            Category::Staging,
            group,
        )]
    } else {
        Vec::new()
    };

    let _ = request.checkpoint;
    Ok(Ling33Inputs {
        cfg: cfg.clone(),
        kv_cache: launch.kv_cache,
        kda_state: launch.kda_state,
        shape,
        context,
        pool,
        pool_facts,
        dense: launch.dense.clone(),
        program_scratch: launch.steps.scratch as u64,
        steps: (0..gpus).map(|gpu| launch.step_layout(gpu)).collect::<Result<_>>()?,
        states,
        mark_slots: mark_slots_usize,
        mark_bytes: geometry.mark_bytes,
        weight_load,
        push: None,
        vision,
        draft,
        expert_usage: request.expert_usage.then(|| cuteafd_core::expert_usage::Geometry {
            layers: cfg.layers,
            experts: cfg.experts,
            topk: cfg.topk,
            routed_layers: cfg.routed_layers(),
        }),
        routed: launch.order(),
        card_experts,
        sparks: launch.bank.sparks(),
        spark_experts: launch.spark_charges()?,
        links: spark_links(launch.bank.sparks(), &shape, request.replies)?,
        code,
        graph_reserve,
        host_prefix: HostPrefixOwners {
            quota_bytes: quota,
            chunk_bytes: geometry.chunk_bytes().min(quota.max(1)),
        },
        raw_host_quota_bytes: raw_quota,
        host_geometry: geometry,
        prefix_entries: request.prefix_entries,
        prefix_min_tokens: request.prefix_min_tokens,
        kv_tier_host,
        budgets,
        resident_weight_limit: request.resident_weight_limit,
        partial_expert_cache: None,
        dmabuf_kv: request.kv_tier.uses_spark(),
    })
}

/// Converges `inputs.kv_tier_host`, `inputs.host_prefix.quota_bytes`, `admitted.solved`, and
/// the solved `#1519` `SparkKvTierPlan` using the final post-admission Spark capacity units and
/// `inputs.prefix_min_tokens` BEFORE publishing or allocating any runtime state.
pub fn finalize_kv_tier_host_with_readmit<T>(
    mut inputs: Ling33Inputs,
    mut admitted: Admitted,
    mut extra: T,
    kv_tier: cuteafd_core::prefix::KvTierPlanMode,
    explicit_host_budget: bool,
    target_pool_tokens: Option<u64>,
    mut readmit: impl FnMut(Ling33Inputs) -> Result<(Ling33Inputs, Admitted, T)>,
) -> Result<(
    Ling33Inputs,
    Admitted,
    T,
    Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
)> {
    if !kv_tier.uses_spark() {
        return Ok((inputs, admitted, extra, None));
    }
    let unit_rows = (PAGE_ROWS * INDEX_RATIO) as u16;
    for pass in 0..=3 {
        let components = inputs.spark_kv_components()?;
        let spark_kv_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            inputs.sparks,
            unit_rows,
            &components,
            target_pool_tokens,
        )
        .with_context(|| {
            format!(
                "Ling-3.3-flash KV_TIER={} Spark vault admission refused",
                kv_tier.label()
            )
        })?;
        let exact_host = inputs.exact_kv_tier_host_plan(
            kv_tier,
            explicit_host_budget,
            spark_kv_plan.runtime_capacity_units()?,
        )?;
        if inputs.kv_tier_host == exact_host {
            return Ok((inputs, admitted, extra, Some(spark_kv_plan)));
        }
        if pass == 3 {
            break;
        }
        inputs.kv_tier_host = exact_host;
        if let Some(plan) = exact_host {
            inputs.host_prefix.quota_bytes = plan.total_pinned_bytes;
        }
        let (refined_inputs, refined_admitted, refined_extra) = readmit(inputs)?;
        inputs = refined_inputs;
        admitted = refined_admitted;
        extra = refined_extra;
    }
    anyhow::bail!(
        "Ling-3.3-flash KV_TIER={} host vault admission failed to converge within 3 refinement passes",
        kv_tier.label()
    )
}

const SMALL_PACKAGE_BITS: f64 = 2.6;

#[derive(Debug)]
pub struct TooSmall {
    pub shortfall: Shortfall,
    pub refusal: Refusal,
    pub remedy: String,
}

impl std::fmt::Display for TooSmall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.shortfall, self.refusal)
    }
}

impl std::error::Error for TooSmall {}

fn remedy(gpus: usize, sparks: usize, onboard: Onboard, expert_bits: f64) -> String {
    let layout = match (gpus, sparks) {
        (1, 0) => "One RTX card alone cannot hold Ling-3.3-flash's routed experts: use 2x RTX (for 2bpw) or add Sparks (up to 8; 4bpw needs at least 2).",
        (_, 0) if expert_bits > SMALL_PACKAGE_BITS => "This 4bpw package does not fit on RTX cards alone: add up to 8 Sparks, or use the 2bpw package on 2x RTX.",
        (_, 0) => "Lower MAX_CONTEXT, POOL_TOKENS, CONCURRENCY or add Sparks (up to 8).",
        (1, 2) if expert_bits > SMALL_PACKAGE_BITS => "Use more Sparks (up to 8), a second RTX card, or the 2bpw package.",
        (_, 8..) => "Lower MAX_CONTEXT, POOL_TOKENS, PREFILL_ROWS or concurrency.",
        _ => "Lower MAX_CONTEXT, POOL_TOKENS, PREFILL_ROWS or concurrency, or add Sparks (up to 8).",
    };
    match onboard {
        Onboard::Auto => layout.into(),
        Onboard::Layers(_) if sparks == 0 => {
            format!("RTX_EXPERT_LAYERS keeps every routed layer on the cards: set it to auto. {layout}")
        }
        Onboard::Layers(held) => {
            format!("RTX_EXPERT_LAYERS pins {held} routed layers on the cards: set it to auto. {layout}")
        }
    }
}

fn fp8_remedy(onboard: Onboard) -> String {
    let layout = "The official FP8 checkpoint has 510 GiB of routed experts: add Sparks (up to 8) or a second RTX card, lower MAX_CONTEXT, \
                  POOL_TOKENS, PREFILL_ROWS or CONCURRENCY, or use a FITQ 2.0 package.";
    match onboard {
        Onboard::Auto => layout.into(),
        Onboard::Layers(held) => format!("RTX_EXPERT_LAYERS pins {held} routed layers on the cards: set it to auto. {layout}"),
    }
}

pub fn admit(
    launch: &Launch,
    inputs: &Ling33Inputs,
    onboard: Onboard,
    replies: SparkReplyFormats,
) -> Result<Admitted> {
    let request = inputs.request(onboard, replies);
    let refusal = match inputs.admit(request.clone()) {
        Ok(admitted) => return Ok(admitted),
        Err(refusal) => refusal,
    };
    if !lacks_memory(&refusal) {
        return Err(refusal.into());
    }
    Err(match inputs.shortfall(request) {
        Ok(Some(shortfall)) => {
            let remedy = match launch.catalog.format {
                Format::Fitq2 => remedy(inputs.shape.gpus, inputs.sparks, onboard, launch.expert_bits()?),
                Format::Fp8 => fp8_remedy(onboard),
            };
            TooSmall { shortfall, refusal, remedy }.into()
        }
        _ => refusal.into(),
    })
}

/// Opt-in `#1570` `EXPERT_SWAP_BOUNDARY=static|on` configuration passed into [`admit_with_boundary`].
pub use cuteafd_loader_placement::placement::expert_cache::ExpertSwapOptions;

fn fallback_off(mut pass1: Admitted, reason: PartialCacheFallback) -> Admitted {
    pass1.partial_cache_fallback = Some(reason);
    pass1
}

/// Solves Ling-3.3-flash admission honoring `swap.boundary`:
/// - `Off`: 100% identical to [`admit`] (`partial_expert_cache = None`).
/// - `Static` / `On`: runs exact 2-pass discovery -> `P_min` -> pool-locked zero-partial dry-run
///   -> balanced startup fill convergence (`other_bytes == 0`, honoring both `Unclamped` and
///   `Clamp10` activation classes and `EP × TP` Spark topology), failing closed on unsupported
///   topologies/formats/speculation and stripping online owners on all-complete starts (`253152d6ee`).
pub fn admit_with_boundary(
    launch: &Launch,
    inputs: Ling33Inputs,
    onboard: Onboard,
    replies: SparkReplyFormats,
    swap: &ExpertSwapOptions,
) -> Result<(Ling33Inputs, Admitted)> {
    use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, placement::expert_cache::solve_workspace};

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
    let bank = launch.bank.fitq().context("Ling-3.3-flash EXPERT_SWAP_BOUNDARY requires a FITQ 2.0 checkpoint")?;
    ensure!(
        inputs.shape.gpus == 1,
        "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={boundary} requires 1 coordinator GPU (TP2 is not supported in v1)"
    );
    ensure!(
        inputs.sparks > 0,
        "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={boundary} requires active Sparks (1 to 8 Sparks)"
    );
    // Ling-3.3-flash `bank.routed` is unconditionally `SlotPrograms` (slot-ABI).
    ensure!(
        bank.tile_order == ExpertTileOrder::InputMajor,
        "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={boundary} requires InputMajor tile order, got {:?}",
        bank.tile_order
    );
    if let Onboard::Layers(p) = onboard {
        ensure!(
            p < inputs.routed.len(),
            "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer \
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

    let online_spark_extra = if online_mode {
        let (arena, reg) =
            cuteafd_loader_placement::placement::expert_cache::spark_expert_export_bytes()?;
        arena.saturating_add(reg)
    } else {
        0
    };

    // Account for any non-expert Spark allocations (e.g. Ling-3.3 vision tower on Spark 0) when picking initial P_min.
    let spark_non_expert_bytes: Vec<u64> = (0..inputs.sparks)
        .map(|rank| {
            let loc = spark_location(rank);
            let expert_prefix = format!("ling33.spark.{rank}.");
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
                            let Some(budget) =
                                inputs.budgets.iter().find(|b| b.id == format!("spark{rank}"))
                            else {
                                return false;
                            };
                            let Ok(avail) = budget.available() else {
                                return false;
                            };
                            let pt = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(
                                charge.experts,
                            );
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
        "Ling-3.3-flash EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer"
    );

    let masked_links = spark_links_with_masks(inputs.sparks, &launch.shape, replies, true)?;
    let max_pinned_p = match onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => ref_off_onboard_layers
            .max(initial_pinned_p)
            .min(inputs.routed.len() - 1),
    };
    // Pin `pool` to `off`'s exact `target_pool_tokens` so the zero-partial dry-run cannot swallow
    // freed VRAM into an expanded KV pool.
    let mut locked_pool = inputs.pool;
    locked_pool.pin_selected(target_pool_tokens);

    let given = CacheStart { launch, bank, inputs: &inputs, onboard, replies, swap, pinned: initial_pinned_p..=max_pinned_p, masked_links,
        locked_pool, target_pool_tokens, ref_off_onboard_layers, ref_off_arena_bytes };
    Ok(match solve_workspace(|workspace| {
        #[cfg(test)]
        TRIED.with_borrow_mut(|tried| tried.push(workspace));
        admit_cache(&given, workspace)
    })? {
        Ok(solved) => solved,
        Err(reason) => (inputs, fallback_off(pass1, reason)),
    })
}

#[cfg(test)]
thread_local! {
    /// The workspaces that the launches of this thread were solved with.
    pub(super) static TRIED: std::cell::RefCell<Vec<CacheWorkspace>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// What [`admit_with_boundary`] knows before it chooses the card's expert workspace.
struct CacheStart<'a> {
    launch: &'a Launch,
    bank: &'a RoutedBank,
    inputs: &'a Ling33Inputs,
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
fn admit_cache(given: &CacheStart<'_>, workspace: CacheWorkspace) -> Result<Attempt<(Ling33Inputs, Admitted)>> {
    use cuteafd_core::expert_cache::StartupFillBudget;
    use cuteafd_loader_placement::{
        formats::fitq2::{rank_arena_layout, RoutedLayerStaging},
        placement::{
            expert_cache::{
                classify_partial_cache_shortfall, extract_online_expert_codes,
                is_capacity_shortfall, is_spark_capacity_shortfall, unfilled_cache_fallback,
                Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission, Fitq2SplitWorkSizing, OnlinePullPlanSizing,
            },
            fitq2_admission::rising,
            planner::{Pin, Request},
        },
    };
    use std::collections::BTreeSet;

    let &CacheStart { launch, bank, inputs, onboard, replies, swap, ref pinned, ref masked_links, locked_pool, target_pool_tokens,
        ref_off_onboard_layers, ref_off_arena_bytes } = given;
    let (boundary, online_mode, cfg) = (swap.boundary, swap.boundary.is_online(), &launch.catalog.cfg);
    let (_, routed_tp) = routed::ep_tp(inputs.sparks)?;

    struct DryCandidate {
        pinned_p: usize,
        workspace_rows: usize,
        split: Fitq2SplitWorkSizing,
        online_sizing: Option<OnlinePullPlanSizing>,
        whole_staged: Vec<(usize, RoutedLayerStaging)>,
        dry_classes: Vec<CardClass>,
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
            // As the `split_prefill` fact that Pass 2 counts by: then the partial layers prefill on the card too.
            let split_prefill = split.prefill.is_some();
            let workspace_rows = workspace.rows(pinned_p > 0 || split_prefill, launch.shape.decode_rows, launch.shape.most_rows());
            // Upper bound on the programs bound on GPU 0 (Pass 2 recounts them for `all_rtx_layers`): the cache may hold
            // every class. The pinned layers prefill, all layers do if prefill splits, and with the workspace for prefill the
            // fill may complete a layer of any class.
            let dry_classes = bank.card_classes(cfg, inputs.routed.iter().enumerate()
                .map(|(index, &layer)| (layer, index < pinned_p || split_prefill || workspace == CacheWorkspace::Prefill)));
            let [ws_scratch, ws_output] =
                bank.card_workspace_for_rows(&dry_classes, workspace_rows)?;
            let card_workspace = [ws_scratch as u64, ws_output as u64];
            let card_scratch = bank.card_scratch_for_rows(&dry_classes, workspace_rows)?;
            let further_code = bank.further_code_bytes(&dry_classes, workspace_rows)?;
            let online_sizing = if include_online {
                let sizing = OnlinePullPlanSizing::compute_with_tp(
                    &launch.view,
                    cfg.hidden,
                    cfg.moe_intermediate,
                    cfg.experts,
                    true,
                    inputs.sparks,
                    routed_tp,
                    remote_count,
                )?;
                Some(if split_prefill { sizing.with_prefill_bitsets(cfg.experts, remote_count)? } else { sizing })
            } else {
                None
            };
            let whole_staged: Vec<(usize, RoutedLayerStaging)> = if pinned_p > 0 {
                let mut whole_ids = inputs.routed[..pinned_p].to_vec();
                whole_ids.sort_unstable();
                bank.card_layers(&launch.view, 0, &whole_ids)?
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
                card_scratch,
                further_code,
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
                            split,
                            online_sizing,
                            whole_staged,
                            dry_classes,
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
                        last_fallback = Some(classify_partial_cache_shortfall(&err));
                        continue;
                    }
                    if is_capacity_shortfall(&err) {
                        return Ok((None, Some(classify_partial_cache_shortfall(&err))));
                    }
                    return Err(err).context("Ling-3.3-flash EXPERT_SWAP_BOUNDARY dry-run admission failed");
                }
            }
        }
        Ok((None, last_fallback))
    };

    let (mut selected_dry, primary_fallback) = run_dry_pass(online_mode)?;
    if selected_dry.is_none() && online_mode {
        // Retry without online pull/export owners; Pass 2 accepts this candidate ONLY if every
        // cached remote layer fills 100% completely (`swappable_layer_ids.is_empty()`).
        let (owner_free_dry, _) = run_dry_pass(false)?;
        selected_dry = owner_free_dry;
    }

    let Some(DryCandidate {
        pinned_p,
        workspace_rows,
        split,
        online_sizing,
        whole_staged,
        dry_classes,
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

    // Pass 2: converge balanced partial startup fill + exact unified arena & exact activation-class
    // workspace admission (`other_bytes == 0`).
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
        let (plan, partial_staged, layer_specs) = bank.plan_balanced_partial_fill(
            &launch.view,
            &launch.catalog,
            &pinned_set,
            &fill_budget,
            start.fill(),
        )?;
        if partial_staged.is_empty() {
            break;
        }
        // Layers that are pinned whole prefill with the programs of their class. The cache paid for those of both, which
        // only a layer that it completes can need, or split layers, and those need them with either workspace.
        if workspace.idles(split.prefill.is_some(), &plan) {
            return Ok(Attempt::Idle);
        }
        let partial_layer_ids: Vec<usize> = partial_staged.iter().map(|(id, _)| *id).collect();
        // Complete (`resident_experts.is_none()`) layers stay fixed on `skip_spark = true` and are
        // excluded from online swap tables; only genuinely partial-residency layers (`is_some()`)
        // enter online swapping (`253152d6ee`). All-complete starts strip online pull/export owners.
        let swappable_layer_ids: Vec<usize> = partial_staged
            .iter()
            .filter_map(|(id, st)| st.resident_experts.is_some().then_some(*id))
            .collect();
        if dry_omitted_online && !swappable_layer_ids.is_empty() {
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
        let actual_classes = bank.card_classes(cfg,
            all_rtx_layers.iter().map(|(id, plan)| (*id, plan.runs_ws_a8_prefill())));
        debug_assert!(
            actual_classes.iter().all(|held| dry_classes.iter().any(|dry| dry.class == held.class && dry.decode_only <= held.decode_only)),
            "the expert cache binds {actual_classes:?}, but its budget was measured with {dry_classes:?}"
        );
        let [ws_scratch, ws_output] =
            bank.card_workspace_for_rows(&actual_classes, workspace_rows)?;
        let card_workspace = [ws_scratch as u64, ws_output as u64];
        let card_scratch = bank.card_scratch_for_rows(&actual_classes, workspace_rows)?;
        let further_code = bank.further_code_bytes(&actual_classes, workspace_rows)?;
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
            further_code,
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
                    "Ling-3.3-flash partial expert cache pass2 pool_tokens {} < target {}",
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
                    return Err(err).context("Ling-3.3-flash EXPERT_SWAP_BOUNDARY pass-2 admission failed");
                }
            }
        }
    }

    let reason = unfilled_cache_fallback(last_error.as_ref(), dry_omitted_online.then_some(primary_fallback).flatten());
    Ok(Attempt::Refused(reason))
}

/// The drafter is the default, so a launch that only lacks its memory says how to start (#1396). `fits_without_it` plans the
/// launch again from its options, as `SPECULATOR=off` does: more than the drafter's own memory depends on it, such as the
/// cards of the MLA layers.
pub fn name_the_way_out(error: anyhow::Error, fits_without_it: impl FnOnce() -> bool) -> anyhow::Error {
    match error.downcast::<TooSmall>() {
        Ok(mut small) => {
            if fits_without_it() {
                small.remedy = format!("It fits without the drafter: SPECULATOR=off serves without it. {}", small.remedy);
            }
            small.into()
        }
        Err(error) => error,
    }
}

// Installed by the serving crate (`cuteafd-family-ling33`) at daemon startup so push transfer
// staging replaces mounted host staging during `cuteafd plan --layout`.
type PushPlanner = fn(&Launch, &Ling33Inputs, &Admitted) -> Result<Admitted>;
static PUSH_PLANNER: std::sync::OnceLock<PushPlanner> = std::sync::OnceLock::new();

pub fn register_push_planner(planner: PushPlanner) {
    PUSH_PLANNER
        .set(planner)
        .expect("Ling-3.3-flash push planner already registered");
}

// Installed with the push planner: what a push of the drafter's own snapshot takes in main memory on `cards` cards.
type DraftPush = fn(&Ling33Drafter, usize) -> Result<u64>;
static DRAFT_PUSH: std::sync::OnceLock<DraftPush> = std::sync::OnceLock::new();

pub fn register_draft_push(price: DraftPush) {
    DRAFT_PUSH.set(price).expect("the price of a pushed Ling-3.3 drafter is already registered");
}

/// Main memory of the drafter's push. None: its snapshot is mounted. The drafter is a snapshot of its own, so it can
/// be pushed beside a mounted package, and mounted beside a pushed one.
fn draft_push(drafter: &Ling33Drafter, cards: usize) -> Result<Option<u64>> {
    use cuteafd_loader_placement::push_load::{namespace, required_namespace};
    if required_namespace(&drafter.snapshot, namespace(&drafter.snapshot))?.is_none() { return Ok(None); }
    let price = DRAFT_PUSH.get().context("a pushed drafter of Ling-3.3-flash is priced by the daemon")?;
    price(drafter, cards).map(Some)
}

/// Re-solve `prior` through the daemon push planner when the snapshot requires SparkNest push.
pub fn plan_transfer(launch: &Launch, inputs: &Ling33Inputs, prior: Admitted) -> Result<Admitted> {
    use cuteafd_loader_placement::push_load::{namespace, required_namespace};
    let snapshot = launch.view.snapshot();
    if required_namespace(snapshot, namespace(snapshot))?.is_none() {
        return Ok(prior);
    }
    ensure!(
        matches!(launch.shape.gpus, 1 | 2)
            && (inputs.sparks == 0 || prior.placement.onboard_layers < inputs.routed.len()),
        "Ling-3.3-flash SparkNest push requires 1 or 2 RTX devices (and offboarded layers when Sparks are present)"
    );
    let planner = PUSH_PLANNER
        .get()
        .context("Ling-3.3-flash SparkNest push requires the daemon FITQ planner")?;
    planner(launch, inputs, &prior)
}

/// [`admit`] by the route of the snapshot's weights. One that SparkNest pushes never has to fit as a mounted one.
/// Unlike GLM-5.4, 0-Spark launches (e.g. 2bpw on 2x RTX) are pushed too (`T7` §1.5).
pub fn admit_by_route(launch: &Launch, inputs: &Ling33Inputs, onboard: Onboard, replies: SparkReplyFormats) -> Result<Admitted> {
    use cuteafd_loader_placement::push_load::{namespace, required_namespace};
    let snapshot = launch.view.snapshot();
    if required_namespace(snapshot, namespace(snapshot))?.is_none() {
        return admit(launch, inputs, onboard, replies);
    }
    let inputs = &inputs.without_reader();
    let prior = admit(launch, inputs, onboard, replies)?;
    ensure!(
        matches!(launch.shape.gpus, 1 | 2)
            && (inputs.sparks == 0 || prior.placement.onboard_layers < inputs.routed.len()),
        "Ling-3.3-flash SparkNest push requires 1 or 2 RTX devices (and offboarded layers when Sparks are present)"
    );
    let planner = PUSH_PLANNER
        .get()
        .context("Ling-3.3-flash SparkNest push requires the daemon FITQ planner")?;
    planner(launch, inputs, &prior)
}
