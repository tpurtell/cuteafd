//! Gathers the facts of one Ling-3.3-flash launch for the shared placement solver.
//! Both `cuteafd plan --layout` and `serve-ling33` call [`gather`], differing only in [`Cards`].
use super::{
    cache::{host_cache_geometry, CacheLayout, INDEX_RATIO, PAGE_ROWS},
    launch::Launch,
    draft::{DraftHome, DraftRequest, Ling33Drafter},
    placement::{spark_links, spark_location, Admitted, Draft, Ling33Inputs, Ling33Vision, Shortfall},
    routed,
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_loader_placement::placement::{
    graph_reserve::{self, WorkingSet},
    inventory::loaded_code_allowance,
    planner::{serving::HostPrefixOwners, Allocation, Baseline, Budget, Context, Lifetime, Location, Phase, Refusal},
    reserve, ArchContext, Onboard, PoolFacts, PoolMemory, ResidentWeights,
};
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_loader_plan::plan::MediaMode;

#[derive(Debug, Clone)]
pub enum Cards {
    /// Total VRAM bytes of each planned coordinator card.
    Planned(Vec<u64>),
    /// Measured free/limit VRAM of each card before loading weights.
    Measured(Vec<MeasuredCard>),
}

#[derive(Debug, Clone, Copy)]
pub struct MeasuredCard {
    pub physical: u64,
    pub limit: u64,
    pub free: u64,
    /// Program code not loaded yet.
    pub pending_code: u64,
}

impl Cards {
    fn capacities(&self) -> Vec<u64> {
        match self {
            Self::Planned(cards) => cards.clone(),
            Self::Measured(cards) => cards.iter().map(|c| c.physical.min(c.limit)).collect(),
        }
    }
}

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
    pub replies: SparkReplyFormats,
    pub decode_graphs: bool,
    pub expert_usage: bool,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// None: the launch does not draft.
    pub draft: Option<DraftFacts<'a>>,
}

/// Provisional decode-graph working set for Ling-3.3-flash (scaled from Ling-3.2's measured SM120
/// W1 working set of 402 MiB @ 64 rows until Ling-3.3's W1 graph census lands in T10b).
///
/// It is the same with a drafter, and nothing has shown that it is enough then (#1396). A launch that drafts makes a
/// second graph for every section with a launch that is told of rows that may be rejected: for one bucket 68 more
/// beside 77 on one card, with 994 launches beside 1,093, and 68 beside 145 on the first of two cards
/// (`the_graphs_of_the_official_launch_are_counted` in the family's start tests). What they take only a card
/// measures. Until one has, the start logs each bucket the reserve has no room for and runs its other sections as
/// single launches, at the same results.
pub fn graph_working_set(gpus: usize, decode_rows: usize) -> WorkingSet {
    const MIB: u64 = 1 << 20;
    let base_mib = if gpus == 1 { 402u64 } else { 440u64 };
    let scaled = |mib: u64| {
        (mib * MIB * decode_rows.max(64) as u64)
            .div_ceil(64)
            .next_multiple_of(2 * MIB)
    };
    WorkingSet { w1: scaled(base_mib), step_growth: 0, capture_growth: 20 * MIB }
}

fn budget(
    id: String,
    locations: Vec<Location>,
    physical: u64,
    limit: u64,
    headroom: u64,
    baseline: Baseline,
) -> Budget {
    Budget { id, locations, physical_bytes: physical, logical_bytes: limit, headroom, baseline }
}

fn forecast(occupied: u64, source: &str, assumed: bool) -> Baseline {
    Baseline::Forecast { occupied, source: source.into(), assumed }
}

pub fn gather(request: &FactsRequest<'_>) -> Result<Ling33Inputs> {
    let launch = request.launch;
    let (cfg, shape, gpus) = (&launch.catalog.cfg, launch.shape, launch.shape.gpus);
    let capacities = request.cards.capacities();
    ensure!(
        capacities.len() == gpus && request.sparks.len() == launch.bank.sparks && launch.bank.cards == gpus,
        "Ling-3.3-flash programs were opened for {gpus} card(s) and {} Spark(s), and the plan has {} and {}",
        launch.bank.sparks,
        capacities.len(),
        request.sparks.len()
    );
    let prefill_req = if launch.bank.programs.prefill == cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8 {
        cuteafd_loader_placement::plan::fitq_prefill::Request::Int8
    } else {
        cuteafd_loader_placement::plan::fitq_prefill::Request::Exact
    };
    routed::check_replies(launch.bank.sparks, prefill_req, request.replies)?;
    ensure!(
        shape.context <= cfg.max_position,
        "Ling-3.3-flash has {} positions, not {}",
        cfg.max_position,
        shape.context
    );

    let context = shape.context as u64;
    let context = Context::resolve(context, request.explicit_context.then_some(context));
    let page_rows = PAGE_ROWS as u64;
    let mut pool_facts = PoolFacts::new(context, request.pool_tokens.filter(|&t| t > 0), page_rows);
    pool_facts.target = request.target_pool_tokens;
    for gpu in 0..gpus {
        let cache = CacheLayout::new(cfg, gpus, gpu, launch.kv_cache, INDEX_RATIO, shape.sequences)?;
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
    let (host_total, host_available) = request.host;
    let quota = if !host_cache {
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
    let mark_slots = match request.prefix_entries {
        0 => 0,
        entries => request.prefix_slots.unwrap_or_else(|| {
            cuteafd_core::prefix::mark_slots_with_host(
                shape.sequences as u64,
                entries,
                geometry.mark_bytes,
                request.prefix_mark_budget,
                quota > 0,
            )
        }),
    };

    let (mut budgets, mut code) = (Vec::new(), Vec::new());
    for gpu in 0..gpus {
        let programs = launch.program_set_on(gpu, request.draft.map(|facts| facts.kv_cache))?;
        let location = vec![Location::coordinator(gpu as u8)];
        let headroom = reserve::gpu("ling33");
        match &request.cards {
            Cards::Planned(cards) => {
                let arch = ArchContext::for_device("sm_120", cards[gpu]);
                code.push(loaded_code_allowance("ling33", "fitq2", gpus == 2, gpu as u8, arch, Some(&programs)).bytes);
                budgets.push(budget(
                    format!("rtx{gpu}"),
                    location,
                    cards[gpu],
                    cards[gpu],
                    headroom,
                    forecast(arch.context_bytes, "CUDA context of the card", true),
                ));
            }
            Cards::Measured(cards) => {
                let card = cards[gpu];
                code.push(card.pending_code);
                budgets.push(budget(
                    format!("rtx{gpu}"),
                    location,
                    card.physical,
                    card.limit,
                    headroom,
                    Baseline::Sampled {
                        free: card.free,
                        phase: Phase::Load,
                        source: "Ling-3.3-flash sample before weights".into(),
                    },
                ));
            }
        }
    }
    budgets.extend(request.sparks.iter().enumerate().map(|(rank, &bytes)| {
        budget(
            format!("spark{rank}"),
            vec![spark_location(rank)],
            bytes,
            bytes,
            reserve::spark(),
            forecast(0, "Spark worker owned by the serving process", false),
        )
    }));
    budgets.push(budget(
        "host".into(),
        vec![Location::HOST, Location::PINNED],
        host_total,
        host_total,
        reserve::host(host_total, reserve::DEFAULT_HOST_FLOOR),
        forecast(host_total.saturating_sub(host_available), "host memory in use outside CuteAFD", false),
    ));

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
    let vision = Ling33Vision::planned(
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
    let weight_load = if mount_bytes > 0 {
        vec![Allocation::buffer(
            "ling33.mount.fitq2_lanes",
            Location::HOST,
            mount_bytes,
            Lifetime { first: Phase::Load, last: Phase::Load },
            Category::Staging,
            "mounted FITQ 2.0 staging and Bf16Rows decode",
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
        weight_load,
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
        sparks: launch.bank.sparks,
        spark_experts: launch.spark_charges()?,
        links: spark_links(launch.bank.sparks, &shape, request.replies)?,
        code,
        graph_reserve,
        host_prefix: HostPrefixOwners {
            quota_bytes: quota,
            chunk_bytes: geometry.chunk_bytes().min(quota.max(1)),
        },
        budgets,
        resident_weight_limit: request.resident_weight_limit,
    })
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

fn lacks_memory(refusal: &Refusal) -> bool {
    matches!(
        refusal,
        Refusal::Capacity { .. }
            | Refusal::PoolExceedsMemoryBound { .. }
            | Refusal::FullContextShortfall { .. }
            | Refusal::ResidentWeightLimit { .. }
    )
}

fn remedy(gpus: usize, sparks: usize, onboard: Onboard, expert_bits: f64) -> String {
    let layout = match (gpus, sparks) {
        (1, 0) => "One RTX card alone cannot hold Ling-3.3-flash's routed experts: use 2x RTX (for 2bpw) or add 2 or 4 Sparks.",
        (_, 0) if expert_bits > SMALL_PACKAGE_BITS => "This 4bpw package does not fit on RTX cards alone: add 2 or 4 Sparks, or use the 2bpw package on 2x RTX.",
        (_, 0) => "Lower MAX_CONTEXT, POOL_TOKENS, CONCURRENCY or add 2 Sparks.",
        (1, 2) if expert_bits > SMALL_PACKAGE_BITS => "Use 4 Sparks (EP2xTP2), a second RTX card, or the 2bpw package.",
        _ => "Lower MAX_CONTEXT, POOL_TOKENS, PREFILL_ROWS or concurrency, or add Sparks (2 or 4).",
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
            let remedy = remedy(inputs.shape.gpus, inputs.sparks, onboard, launch.expert_bits()?);
            TooSmall { shortfall, refusal, remedy }.into()
        }
        _ => refusal.into(),
    })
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

/// Plan SparkNest push transfer if the snapshot requires push.
/// Unlike GLM-5.4, 0-Spark launches (e.g. 2bpw on 2x RTX) are pushed too (`T7` §1.5).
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
