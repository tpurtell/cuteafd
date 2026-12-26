//! Gathers the facts of one launch for the solver. `cuteafd plan --layout` and the server both call [`gather`]; they
//! differ only in [`Cards`]: planned sizes, or one measurement of each card before any weight is loaded.
use super::{
    catalog::VISION,
    draft::{DraftRequest, LoopDrafter},
    launch::Launch,
    placement::{spark_links, spark_location, Admitted, Draft, Glm54Inputs, Shortfall},
    LayerPlan, MarkLayout,
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_loader_placement::placement::{
    graph_reserve::{self, WorkingSet},
    inventory::loaded_code_allowance,
    planner::{serving::HostPrefixOwners, Baseline, Budget, Context, Location, Phase, Refusal},
    reserve, ArchContext, Onboard, PoolFacts, PoolMemory, ResidentWeights,
};
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_loader_placement::shared::dense_read::MountLoad;
use cuteafd_loader_plan::{plan::MediaMode, placement::still_encoder::StillEncoder};

#[derive(Debug, Clone)]
pub enum Cards {
    /// Bytes of each planned card.
    Planned(Vec<u64>),
    Measured(Vec<MeasuredCard>),
}

/// One card before any weight is on it.
#[derive(Debug, Clone, Copy)]
pub struct MeasuredCard {
    pub physical: u64,
    pub limit: u64,
    pub free: u64,
    /// Program code that is not loaded yet.
    pub pending_code: u64,
}

impl Cards {
    fn capacities(&self) -> Vec<u64> {
        match self {
            Self::Planned(cards) => cards.clone(),
            Self::Measured(cards) => cards.iter().map(|card| card.physical.min(card.limit)).collect(),
        }
    }
}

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
    pub replies: SparkReplyFormats,
    pub decode_graphs: bool,
    pub expert_usage: bool,
    pub resident_weight_limit: Option<ResidentWeights>,
}

/// The decode graphs of one card. **Not measured on GLM-5.4:** GLM-5.3's measured graphs of exact rows, scaled from its
/// 78 layers to the layers of a step and, above 64 decode rows, by the rows.
pub fn graph_working_set(plan: &LayerPlan, gpus: usize, gpu: usize, decode_rows: usize) -> WorkingSet {
    const MIB: u64 = 1 << 20;
    const GLM5_LAYERS: u64 = 78;
    let (first, step) = if gpus == 1 { (174, 24) } else { [(350, 38), (354, 40)][gpu] };
    let scaled = |mib: u64| (mib * MIB * plan.layers.len() as u64 * decode_rows.max(64) as u64)
        .div_ceil(GLM5_LAYERS * 64).next_multiple_of(2 * MIB);
    WorkingSet { w1: scaled(first), step_growth: scaled(step), capture_growth: 4 * MIB }
}

fn budget(id: String, locations: Vec<Location>, physical: u64, limit: u64, headroom: u64, baseline: Baseline) -> Budget {
    Budget { id, locations, physical_bytes: physical, logical_bytes: limit, headroom, baseline }
}

fn forecast(occupied: u64, source: &str, assumed: bool) -> Baseline {
    Baseline::Forecast { occupied, source: source.into(), assumed }
}

pub fn gather(request: &FactsRequest<'_>) -> Result<Glm54Inputs> {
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
    let page = (cache.page_stride() + cache.index_page_stride()) as u64;
    let page_rows = (super::window::PAGE_ROWS * gpus) as u64;
    let mut pool_facts = PoolFacts::new(context, request.pool_tokens.filter(|&tokens| tokens > 0), page_rows);
    pool_facts.target = request.target_pool_tokens;
    pool_facts.memory = capacities.iter().map(|&available_bytes| PoolMemory { available_bytes, bytes_per_unit: page }).collect();
    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts.clone()).context("the KV pool of GLM-5.4")?;

    let mark = MarkLayout::new(cfg, gpus).bytes()? as u64;
    let host_cache = request.host_cache_bytes != Some(0) && request.prefix_entries > 0;
    // The host keeps the pages and snapshots of both cards.
    let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: page_rows, page_bytes: page * gpus as u64,
        mark_bytes: mark * gpus as u64, draft_bytes: 0, draft_page_bytes: 0 };
    let (host_total, host_available) = request.host;
    let quota = if !host_cache { 0 } else {
        geometry.resolve(request.host_cache_bytes, context.maximum, shape.sequences as u64, host_total, geometry.chunk_bytes())
            .context("the host prefix cache of GLM-5.4 does not fit its quota")?
    };
    let mark_slots = match request.prefix_entries {
        0 => 0,
        entries => request.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(shape.sequences as u64,
            entries, mark, request.prefix_mark_budget, quota > 0)),
    };

    let programs = launch.program_set();
    let (mut budgets, mut code) = (Vec::new(), Vec::new());
    for gpu in 0..gpus {
        let location = vec![Location::coordinator(gpu as u8)];
        let headroom = reserve::gpu("glm54");
        match &request.cards {
            Cards::Planned(cards) => {
                let arch = ArchContext::for_device("sm_120", cards[gpu]);
                code.push(loaded_code_allowance("glm54", "fitq2", gpus == 2, gpu as u8, arch, Some(&programs)).bytes);
                budgets.push(budget(format!("rtx{gpu}"), location, cards[gpu], cards[gpu], headroom,
                    forecast(arch.context_bytes, "CUDA context of the card", true)));
            }
            Cards::Measured(cards) => {
                let card = cards[gpu];
                code.push(card.pending_code);
                budgets.push(budget(format!("rtx{gpu}"), location, card.physical, card.limit, headroom,
                    Baseline::Sampled { free: card.free, phase: Phase::Load, source: "GLM-5.4 sample before weights".into() }));
            }
        }
    }
    budgets.extend(request.sparks.iter().enumerate().map(|(rank, &bytes)| budget(format!("spark{rank}"), vec![spark_location(rank)],
        bytes, bytes, reserve::spark(), forecast(0, "Spark worker owned by the serving process", false))));
    budgets.push(budget("host".into(), vec![Location::HOST, Location::PINNED], host_total, host_total,
        reserve::host(host_total, reserve::DEFAULT_HOST_FLOOR),
        forecast(host_total.saturating_sub(host_available), "host memory in use outside CuteAFD", false)));

    let graph_reserve = (0..gpus).map(|gpu| Ok(if !request.decode_graphs { graph_reserve::disabled(gpu) } else {
        graph_reserve::current_working_set(gpu, graph_working_set(&launch.plan, gpus, gpu, shape.decode_rows))?
    })).collect::<Result<_>>()?;
    let vision = StillEncoder::planned(request.checkpoint, request.vision, request.vision_replicas, &budgets,
        request.media_cache_bytes.unwrap_or((8 << 30).min(host_total / 20))).context("the vision tower of GLM-5.4")?;
    let draft = request.draft.as_ref().map(|draft| Draft::new(LoopDrafter::open(cfg, &launch.plan, draft)?)).transpose()
        .context("the drafter of GLM-5.4")?;
    let routed = launch.order();
    let built_in = format!("{}{}.", super::catalog::LAYERS, cfg.layers);
    Ok(Glm54Inputs {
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
        // The experts, the tower and the drafter have loaders of their own.
        weight_load: MountLoad { fitq2_lanes: launch.card_staging_bytes()?, ..MountLoad::from_headers(request.checkpoint.tensors.iter().map(|tensor| &tensor.meta).filter(|header|
            !header.name.contains(".mlp.experts.") && !header.name.starts_with(VISION) && !header.name.starts_with(&built_in)), gpus)? }.allocations("glm54.mount"),
        draft,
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
        budgets,
        resident_weight_limit: request.resident_weight_limit,
    })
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

/// Whether more memory could change the answer.
fn lacks_memory(refusal: &Refusal) -> bool {
    matches!(refusal, Refusal::Capacity { .. } | Refusal::PoolExceedsMemoryBound { .. } | Refusal::FullContextShortfall { .. }
        | Refusal::ResidentWeightLimit { .. })
}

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
