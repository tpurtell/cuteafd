//! Every byte a GLM-5.4 launch allocates, as named owners for the shared contract planner.
//!
//! No size is computed here that the engine computes too: buffers come from [`CacheLayout`], [`MarkLayout`],
//! [`StepLayout`] and [`ContextLayout`], weights and scratch from [`Launch`], the drafter's from [`LoopDrafter`].
//! The names of the owners are those the engine reports its allocations under.
use super::{
    cache::bms_banks,
    dense::DenseCore,
    draft::{DraftHome, LoopDrafter},
    launch::{CardExperts, SparkCharge},
    routed::GEOMETRY,
    step::pinned_tables,
    window::PAGE_ROWS,
    CacheLayout, ContextLayout, GlmLoopConfig, LayerPlan, MarkLayout, StepLayout, StepShape,
};
use anyhow::Context as _;
use cuteafd_core::memory_layout::{Category, HostLayout, MemoryKind};
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_loader_placement::placement::executor_modes::GLM54;
use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::placement::{
    bms::BmsCharges, graph_reserve, plan_hops, residual_homes, AttentionClass, AttentionPlacement, ExpertHome, ExpertRange,
    FfnMode, HopSpec, HopStorage, LayerAssignment, LayerMode, Onboard, Placement, PoolFacts, PoolLimits, PoolPolicy,
    PreparedSparkLink, ResidentWeights, SparkEndpointOwners, SparkIntakeCandidates, TerminalHome, Tp2Range,
};
use cuteafd_loader_placement::serving_capacity::{peer_wait_diagnostics, PackedRoutes, PeerStorageLayout, WeightArenaLayout};
use cuteafd_loader_plan::{placement::{draft::{BRIDGE_SLOTS, BRIDGE_SLOT_BYTES}, still_encoder::StillEncoder}, plan::encoder::EncoderKind};

/// GLM-5.4 decodes on one lane.
pub const LANES: u64 = 1;

/// The drafter and what loading it takes.
#[derive(Debug, Clone)]
pub struct Draft {
    pub drafter: LoopDrafter,
    pub arena: WeightArenaLayout,
    load: DraftLoad,
}

#[derive(Debug, Clone, Copy)]
enum DraftLoad {
    Mount { file_bytes: u64, upload: usize },
    Push { staging: usize, upload: usize },
}

impl DraftLoad {
    fn new(drafter: &LoopDrafter) -> anyhow::Result<Self> {
        use cuteafd_loader_placement::push_load::{namespace, required_namespace};
        use cuteafd_loader_plan::draft_physical::GqaLoad;
        // Startup calls load_alone on the drafter, independently of the target's transfer.
        let snapshot = &drafter.snapshot;
        let push = required_namespace(snapshot, namespace(snapshot))?.is_some();
        let load = GqaLoad::new(snapshot, &drafter.config, drafter.representation, 0, 1, push)?;
        Ok(if push {
            Self::Push { staging: load.push_staging_bytes, upload: load.sync_upload_bytes }
        } else {
            let file_bytes = std::fs::metadata(snapshot.join("model.safetensors"))?.len();
            Self::Mount { file_bytes, upload: load.sync_upload_bytes }
        })
    }
}

impl Draft {
    pub fn new(drafter: LoopDrafter) -> anyhow::Result<Self> {
        let home = usize::from(drafter.home == DraftHome::Gpu1);
        let arena = WeightArenaLayout::new(format!("glm54/draft/{home}"), drafter.weights.iter().cloned())?;
        let load = DraftLoad::new(&drafter)
            .with_context(|| format!("loading the drafter in {}", drafter.snapshot.display()))?;
        let draft = Self { drafter, arena, load };
        let removed: u64 = draft.drafter.layout.owners().iter().filter(|owner| draft.in_arena(&owner.id)).map(|owner| owner.bytes).sum();
        anyhow::ensure!(removed == draft.arena.payload_bytes() as u64,
            "the drafter's weights take {removed} bytes, and its arena has {}", draft.arena.payload_bytes());
        Ok(draft)
    }

    fn location(&self) -> Location { Location::coordinator(u8::from(self.drafter.home == DraftHome::Gpu1)) }

    /// Whether an owner of the drafter's layout lies in its one weight arena.
    fn in_arena(&self, id: &str) -> bool {
        id == "markov_norms" || self.drafter.layout.weight_owners().any(|owner| owner.id == id)
    }

    fn components(&self, gpus: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = self.location();
        let mut out = weight_arena_components(&self.arena, location, Lifetime::RESIDENT, maximum, MemoryKind::DrafterWeights)?;
        for owner in self.drafter.layout.allocations("", location) {
            let id = owner.id.trim_start_matches('.').to_owned();
            if self.in_arena(&id) { continue; }
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            out.push(Component::allocation(Allocation { id: format!("glm54.draft.{id}"), ..owner }, bytes, false, maximum));
        }
        // The target is loaded before Drafter::start. Both routes retire their staging before readiness.
        let load = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
        let upload = match self.load {
            DraftLoad::Mount { file_bytes, upload } => {
                out.extend(allowance(Location::HOST, file_bytes, load, "the drafter's weight file".into(), false, maximum));
                // Each joined BF16 source retires once its conversion has drained.
                let members = self.drafter.layout.weight_owners().filter_map(|owner| {
                    let matrix = owner.id.strip_suffix(".values")?;
                    Some(Allocation::buffer(format!("glm54.draft.load.{matrix}"), location, (2 * owner.bytes).max(256), load,
                        Category::Staging, "BF16 source of an FP8 drafter matrix"))
                }).collect::<Vec<_>>();
                if !members.is_empty() {
                    let group = Sequential { id: "glm54.draft.load".into(), members };
                    out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(group.peak(), maximum),
                        kind: ComponentKind::Sequential(group) });
                }
                upload
            }
            DraftLoad::Push { staging, upload } => {
                use cuteafd_ffi::push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
                use cuteafd_loader_placement::shared::dense_read::{DEVICE_STAGING_OWNER, STEP_BYTES};
                let ring = RegisteredRing::registered_bytes(DEFAULT_SLOTS, DEFAULT_SLOT_BYTES).map_err(refusal)?;
                for rank in 0..gpus {
                    out.extend(buffer(format!("glm54.draft.load.ring.{rank}"), Location::PINNED, ring as u64,
                        load, Category::Staging, "drafter push receive ring", maximum));
                }
                if staging > 0 {
                    out.extend(buffer("glm54.draft.load.steps", Location::PINNED, staging as u64, load,
                        Category::Staging, "drafter push transform pool", maximum));
                    out.extend(buffer("glm54.draft.load.scratch", location, STEP_BYTES as u64, load,
                        Category::Staging, DEVICE_STAGING_OWNER, maximum));
                }
                upload
            }
        };
        out.extend(buffer("glm54.draft.load.sync_h2d", Location::PINNED, upload as u64, load,
            Category::Staging, "synchronous drafter uploads", maximum));
        for demand in &self.drafter.bridge {
            let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
            if demand.group == "DFlash bridge exchange" {
                let diagnostics = peer_wait_diagnostics();
                let peer = PeerStorageLayout::new(BRIDGE_SLOTS as usize, BRIDGE_SLOT_BYTES, diagnostics).map_err(refusal)?;
                let names = (0..BRIDGE_SLOTS as usize).map(|slot| (format!("recv.{slot}"), peer.receive_bytes))
                    .chain([("control".into(), peer.control_bytes), ("progress".into(), peer.progress_bytes), ("abort".into(), 256)])
                    .collect::<Vec<_>>();
                let total: u64 = names.iter().map(|(_, bytes)| *bytes as u64).sum();
                if !diagnostics && total != demand.bytes {
                    return Err(invalid(format!("remote draft bridge exchange totals {total} B, expected {}", demand.bytes)));
                }
                for (name, bytes) in names {
                    out.extend(buffer(format!("glm54.draft.bridge.exchange.{}.{name}", demand.gpu), Location::coordinator(demand.gpu),
                        bytes as u64, lifetime, demand.category, &demand.group, maximum));
                }
                continue;
            }
            let leaf = match demand.group.as_str() {
                "DFlash bridge taps" => "taps",
                "DFlash bridge input ids" => "ids",
                "DFlash bridge gathered input" => "input",
                "DFlash bridge normalized hidden" => "hidden",
                "DFlash bridge logits" => "logits",
                "DFlash bridge head scratch" => "head_workspace",
                other => return Err(invalid(format!("unknown remote draft bridge demand {other}"))),
            };
            out.extend(buffer(format!("glm54.draft.bridge.{leaf}"), Location::coordinator(demand.gpu),
                demand.bytes, lifetime, demand.category, &demand.group, maximum));
        }
        Ok(out)
    }
}

/// Everything the solver needs of one launch.
#[derive(Debug, Clone)]
pub struct Glm54Inputs {
    /// With the KV format of the launch.
    pub cfg: GlmLoopConfig,
    pub plan: LayerPlan,
    pub shape: StepShape,
    pub context: Context,
    pub pool: PoolPolicy,
    /// What [`Self::pool`] was made from.
    pub pool_facts: PoolFacts,
    pub dense: DenseCore,
    /// The most scratch one attention, indexer or loop program takes.
    pub program_scratch: u64,
    pub steps: Vec<StepLayout>,
    /// By card; two cards only.
    pub contexts: Vec<ContextLayout>,
    /// Snapshots of the window that a card keeps.
    pub mark_slots: usize,
    pub weight_load: Vec<Allocation>,
    pub draft: Option<Draft>,
    pub vision: Option<StillEncoder>,
    /// The physical layers with experts, in the order they go to the cards.
    pub routed: Vec<usize>,
    pub card_experts: CardExperts,
    pub sparks: usize,
    pub spark_experts: Vec<Vec<SparkCharge>>,
    pub links: Vec<PreparedSparkLink>,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub code: Vec<u64>,
    pub graph_reserve: Vec<graph_reserve::Resolved>,
    pub host_prefix: serving::HostPrefixOwners,
    pub budgets: Vec<Budget>,
    pub resident_weight_limit: Option<ResidentWeights>,
}

#[derive(Debug, Clone)]
pub struct Admitted {
    pub placement: Placement,
    pub solved: ResolvedPlan,
}

/// What a launch lacks that does not fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortfall {
    /// The smallest pool that the launch may have.
    pub pool_tokens: u64,
    /// The expert layers on the cards: as many as they have room for, so that the Sparks hold the fewest.
    pub held: usize,
    /// By budget: the bytes that are missing.
    pub missing: Vec<(String, u64)>,
}

impl std::fmt::Display for Shortfall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let missing = self.missing.iter().map(|(budget, bytes)| match *bytes as f64 / (1u64 << 20) as f64 {
            mib if mib < 1024.0 => format!("{budget} lacks {mib:.1} MiB"),
            mib => format!("{budget} lacks {:.1} GiB", mib / 1024.0),
        });
        write!(f, "with {} tokens of KV and {} expert layers on the cards, {}", self.pool_tokens, self.held,
            missing.collect::<Vec<_>>().join(" and "))
    }
}

fn invalid(detail: impl std::fmt::Display) -> Refusal {
    Refusal::InvalidFact(format!("GLM-5.4 memory: {detail}"))
}

fn refusal(error: anyhow::Error) -> Refusal { invalid(format!("{error:#}")) }

fn buffer(id: impl Into<String>, location: Location, bytes: u64, lifetime: Lifetime, category: Category, group: &str,
    maximum: u64) -> Option<Component> {
    (bytes > 0).then(|| Component::allocation(Allocation::buffer(id, location, bytes, lifetime, category, group),
        ByteCurve::fixed(bytes, maximum), false, maximum))
}

/// What remains of CUDA's use once everything is loaded, after subtracting the sample before the weights, the tracked
/// bytes and their rounding, the mapping of pinned memory, the stream slabs and, with the tower, its 64 MiB cuBLAS
/// buffer. The slabs are not in this figure; they have their own charge below. It appears while the expert programs load.
/// Measured on RTX PRO 6000 cards on 2026-12-26 and 27 with real weights and 4 MiB subtracted for the slabs
/// (`cuda_stream_slab_bytes`):
/// - One card: 10 MiB in five starts without the tower; 8, 10, 12 and 12 MiB in four with it.
/// - Two cards, each: 12 MiB with 3-bit and 16 MiB with 4-bit experts (#1212); 14 to 18 MiB with decode graphs on, after
///   subtracting the graphs' memory (#1266, #1388). A run under nsys had 32 MiB; that is not charged.
fn late_driver_bytes(gpus: usize) -> u64 { if gpus == 1 { 12 << 20 } else { 20 << 20 } }

fn arena(layout: &WeightArenaLayout, location: Location, category: Category, group: &str, maximum: u64) -> Option<Component> {
    buffer(layout.id(), location, layout.bytes() as u64, Lifetime::TARGET, category, group, maximum)
}

fn pinned(uploads: &WeightArenaLayout, group: &'static str, maximum: u64) -> Vec<Component> {
    pinned_tables(uploads).into_iter().filter_map(|(id, _, part)|
        buffer(id, Location::PINNED, part.len() as u64, Lifetime::TARGET, Category::Staging, group, maximum)).collect()
}

fn allowance(location: Location, bytes: u64, lifetime: Lifetime, source: String, assumed: bool, maximum: u64) -> Option<Component> {
    (bytes > 0).then(|| Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::Allowance(Allowance { location, bytes, lifetime, source, assumed }) })
}

fn physical_allowance(location: Location, bytes: u64, source: String, assumed: bool, maximum: u64) -> Option<Component> {
    (bytes > 0).then(|| Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::PhysicalAllowance(Allowance { location, bytes, lifetime: Lifetime::RESIDENT, source, assumed }) })
}

fn when(components: impl IntoIterator<Item = Component>, activation: &Activation) -> impl Iterator<Item = Component> {
    let activation = activation.clone();
    components.into_iter().map(move |component| Component { activation: activation.clone(), ..component })
}

/// The routes that `gpu` keeps for the check of one call of a layer's experts.
pub fn route_check(gpu: usize, slot: usize, layer: usize, call: usize) -> String {
    serving::RouteCheckOwners::id("glm54", gpu, slot, layer, call)
}

pub fn spark_location(rank: usize) -> Location { Location { device: Device::Spark(rank as u8), domain: Domain::Managed } }

/// What the Sparks and card 0 exchange.
pub fn spark_links(sparks: usize, shape: &StepShape, replies: SparkReplyFormats) -> Result<Vec<PreparedSparkLink>, Refusal> {
    if sparks == 0 { return Ok(Vec::new()); }
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks).map_err(invalid)?;
    let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: shape.most_rows() as u32,
        ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None };
    Ok(vec![PreparedSparkLink::endpoint("glm54.spark", 0,
        SparkEndpointOwners { ranks: sparks, geometry: GEOMETRY, endpoint, rings }, shape.waves, true, true,
        SparkIntakeCandidates::Probed, replies.prefill(false), Lifetime::TARGET)?])
}

impl Glm54Inputs {
    fn gpus(&self) -> usize { self.shape.gpus }

    fn mode(&self) -> LayerMode {
        if self.gpus() == 2 { LayerMode::ContextSplit } else { LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner } }
    }

    /// Tokens of one page of the pool. Two cards hold one of each pair of pages.
    pub fn page_rows(&self) -> u64 { (PAGE_ROWS * self.gpus()) as u64 }

    pub fn prefill(&self) -> PrefillShape {
        PrefillShape { rows: self.shape.prefill_rows as u64, waves: self.shape.waves as u64 }
    }

    fn maximum_pages(&self) -> u64 { self.pool.maximum_tokens().div_ceil(self.page_rows()) }

    /// The cache of each card for a pool of `pages`.
    pub fn cache(&self, pages: usize) -> anyhow::Result<CacheLayout> {
        CacheLayout::new(&self.cfg, self.gpus(), pages, self.shape.sequences, self.shape.most_rows())
    }

    fn hop_spec(&self) -> HopSpec {
        HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (self.cfg.hidden * 2) as u64,
            rows: self.shape.most_rows() as u64, lanes: LANES, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Head }
    }

    pub fn request(&self, onboard: Onboard, replies: SparkReplyFormats) -> Request {
        Request {
            context: self.context,
            pool: self.pool.requested().map_or(Pin::Auto, Pin::Exact),
            onboard: match onboard { Onboard::Auto => Pin::Auto, Onboard::Layers(count) => Pin::Exact(count as u64) },
            prefill: Pin::Exact(self.prefill()),
            operation: Operation::Serving,
            resident_weight_limit: self.resident_weight_limit,
            spark_reply_formats: replies,
        }
    }

    pub fn admit(&self, request: Request) -> Result<Admitted, Refusal> {
        let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(request, self.budgets.clone(), self,
            &self.pool, "GLM-5.4")?;
        Ok(Admitted { placement: self.execution(&solved)?, solved })
    }

    /// What the devices lack for `request`, or nothing if memory is not what it fails for.
    pub fn shortfall(&self, request: Request) -> Result<Option<Shortfall>, Refusal> {
        const ROOM: u64 = 1 << 44;
        let mut wide = self.clone();
        for budget in &mut wide.budgets {
            budget.physical_bytes += ROOM;
            budget.logical_bytes += ROOM;
            // A measured device has as much more free; what was in use on it stays the same.
            if let Baseline::Sampled { free, .. } = &mut budget.baseline { *free += ROOM; }
        }
        // Left to itself, the launch would go without the tower.
        wide.vision = wide.vision.filter(|vision| vision.candidates.iter().all(|home| home.kind != EncoderKind::Off));
        let mut smallest = PoolFacts { requested: Some(self.pool.floor()), ..self.pool_facts.clone() };
        for card in &mut smallest.memory { card.available_bytes += ROOM; }
        wide.pool = cuteafd_loader_placement::placement::prepare_pool(smallest).map_err(invalid)?;
        let missing = |held: usize| {
            // The limit on a card's weights is a wish of the user, not memory that is missing.
            let solved = wide.admit(Request { onboard: Pin::Exact(held as u64), resident_weight_limit: None, ..request.clone() })?.solved;
            let mut missing = Vec::new();
            // The solved budgets, because the solver moves what was in use on a card from its budget to the plan's owners.
            for budget in &solved.budgets {
                let needed = solved.phases.iter().filter(|phase| phase.budget == budget.id).map(|phase| phase.owned + phase.opaque).max();
                let bytes = (needed.unwrap_or(0) + ROOM).saturating_sub(budget.available()?);
                if bytes > 0 { missing.push((budget.id.clone(), bytes)); }
            }
            Ok::<_, Refusal>(missing)
        };
        let all = self.routed.len();
        let held = match request.onboard {
            Pin::Exact(held) => held as usize,
            _ if self.sparks == 0 => all,
            _ => {
                // Each layer more takes room on the cards: find the last one that they have it for.
                let (mut fits, mut full) = (0, all);
                while full - fits > 1 {
                    let middle = (fits + full) / 2;
                    if missing(middle)?.iter().any(|(budget, _)| budget.starts_with("rtx")) { full = middle } else { fits = middle }
                }
                fits
            }
        };
        let missing = missing(held)?;
        Ok((!missing.is_empty()).then(|| Shortfall { pool_tokens: self.pool.floor(), held, missing }))
    }

    fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let modes = vec![self.mode(); self.cfg.layers];
        if solved.decisions.attention != modes || solved.decisions.prefill != self.prefill() || solved.decisions.lanes != LANES {
            return Err(invalid("the solved launch is not the prepared one"));
        }
        let local = solved.decisions.onboard_layers.iter().flatten().copied().collect::<std::collections::BTreeSet<_>>();
        let count = local.len();
        if local != self.routed[..count].iter().copied().collect() {
            return Err(invalid("the layers on the cards are not the first ones of the order"));
        }
        let pair = self.gpus() == 2;
        let peak = |gpu: usize| match count {
            0 => 0,
            _ => self.card_experts.arenas[gpu][count - 1].bytes() as u64 + self.card_experts.workspace.iter().sum::<u64>(),
        };
        let first = local.first().copied().unwrap_or(0);
        let spec = self.hop_spec();
        let attention = if pair { AttentionPlacement::Context } else { AttentionPlacement::Heads };
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            attention_by_kind: vec![(AttentionClass::Mla, attention)],
            peer_row_bytes: 0,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers: modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode, experts: match () {
                _ if !self.cfg.is_moe(layer) => ExpertHome::Dense,
                _ if !local.contains(&layer) => ExpertHome::Spark,
                _ if pair => ExpertHome::RtxTp2,
                _ => ExpertHome::RtxWhole { gpu: 0 },
            } }).collect(),
            movables: Vec::new(),
            expert_ranges: (0..self.gpus()).map(|gpu| if pair { ExpertRange { first: 0, layers: 0, peak_bytes: 0 } }
                else { ExpertRange { first, layers: count, peak_bytes: peak(gpu) } }).collect(),
            residual: residual_homes(&modes, &spec).map_err(invalid)?,
            hops: plan_hops(&modes, &spec).map_err(invalid)?,
            tp2: (pair && count > 0).then(|| Tp2Range { first, layers: count, peak_bytes: [peak(0), peak(1)] }),
            draft_experts: None,
            items: (0..self.gpus()).map(|gpu| solved.items(Location::coordinator(gpu as u8))).collect::<Result<_, _>>()?,
        };
        GLM54.check(&placement).map_err(invalid)?;
        Ok(placement)
    }

    /// What card `gpu` allocates whatever the solver decides, and its pinned host memory.
    fn card(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let rows = self.shape.most_rows();
        let mut out = Vec::new();
        let mut add = |id: String, location: Location, bytes: usize, category: Category, group: &str|
            out.extend(buffer(id, location, bytes as u64, Lifetime::TARGET, category, group, maximum));

        // Dense weights are resident and added below; here is what running them takes.
        let card = &self.dense.cards[gpu];
        if let Some(scratch) = &card.scratch {
            add(format!("glm54.dense.{gpu}.scratch"), location, scratch.packed_bytes().map_err(refusal)?, Category::Workspace,
                "scratch of the encoded dense matrices");
        }
        if let Some(scratch) = &card.head_scratch {
            for (name, bytes) in scratch.storage().map_err(refusal)?.owners {
                add(format!("glm54.head.{gpu}.scratch.{}", name.replace(' ', "_")), location, bytes, Category::Workspace, "scratch of the encoded LM head");
            }
        }
        add(format!("glm54.dense.{gpu}.joined"), location, card.joined_bytes, Category::Workspace, "gate and up of one INT8 launch");
        add(format!("glm54.scratch.{gpu}"), location, self.program_scratch as usize, Category::Workspace,
            "scratch of the attention, indexer and loop programs");

        // Snapshots of the window.
        let mark = MarkLayout::new(&self.cfg, self.gpus()).bytes().map_err(refusal)?;
        add(format!("glm54.cache.{gpu}.marks"), location, mark.checked_mul(self.mark_slots).ok_or(Refusal::Overflow("GLM-5.4 marks"))?,
            Category::Prefix, "snapshots of the second cycle's window");
        if self.cfg.kv_cache.is_bms() {
            let units = (self.shape.prefill_rows * self.shape.waves) as u64;
            let charges = BmsCharges::new(bms_banks(&self.cfg) as u64, self.shape.sequences as u64,
                self.shape.decode_rows as u64, units).map_err(invalid)?;
            // Both slot tables are one buffer of the card, with a pinned copy each.
            for (table, rows) in ["decode", "prefill"].into_iter().zip(charges.slot_rows) {
                add(format!("glm54.bms.{gpu}.slots.{table}.upload"), Location::PINNED, rows * 4, Category::Staging,
                    cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER);
            }
            for (group, bytes) in charges.owners().map_err(invalid)? {
                if group == cuteafd_core::KV_BMS_SEAL_LIST_OWNER {
                    // History and window pages have ids of their own.
                    for list in ["history", "window"] {
                        add(format!("glm54.bms.{gpu}.seal.{list}"), location, bytes as usize, Category::Kv, group);
                        add(format!("glm54.bms.{gpu}.seal.{list}.upload"), Location::PINNED, bytes as usize, Category::Staging, group);
                    }
                    continue;
                }
                add(format!("glm54.bms.{gpu}.{}", group.replace(' ', "_")), location, bytes as usize, Category::Kv, group);
            }
        }
        if self.gpus() == 2 {
            // What a card receives of the other, in BF16: its half of `o_proj`, or of a dense MLP, or its shared and routed
            // experts together. The two buffers take turns.
            let peer = PeerStorageLayout::new(2, rows * self.cfg.hidden * 2, peer_wait_diagnostics()).map_err(refusal)?;
            for (name, bytes) in [("recv.0", peer.receive_bytes), ("recv.1", peer.receive_bytes), ("control", peer.control_bytes),
                ("progress", peer.progress_bytes), ("abort", 256)] {
                add(format!("glm54.peer.{gpu}.{name}"), location, bytes, Category::Transport, "exchange of the two cards' halves");
            }
            let context = &self.contexts[gpu];
            add(format!("glm54.context_exchange.{gpu}"), location, context.exchange_bytes, Category::Transport,
                "queries, candidates and partials of the two cards");
            out.extend(arena(&context.staging, location, Category::Workspace, "a unit's history gathered from two cards", maximum));
            out.extend(arena(&context.workspace, location, Category::Workspace, "partials and copy tables of the two cards", maximum));
            out.extend(pinned(&context.uploads, "uploaded copy tables", maximum));
        }

        let steps = &self.steps[gpu];
        out.extend(arena(&steps.step, location, Category::Workspace, "buffers of one layer", maximum));
        for (_, wave) in &steps.waves { out.extend(arena(wave, location, Category::Workspace, "buffers of a step or unit in flight", maximum)); }
        for (_, wave) in &steps.uploads { out.extend(pinned(wave, "uploaded step tables", maximum)); }
        out.extend(weight_arena_components(&card.arena, location, Lifetime::RESIDENT, maximum, MemoryKind::Weights)?);
        out.extend(self.pool_owners(gpu, maximum)?);

        out.extend(allowance(location, self.graph_reserve[gpu].bytes, Lifetime { first: Phase::Warmup, last: Phase::Growth },
            graph_reserve::source(&format!("glm54.graphs.{gpu}")), true, maximum));
        out.extend(physical_allowance(location, self.code[gpu], "GLM-5.4 program code".into(), true, maximum));
        out.extend(physical_allowance(location, late_driver_bytes(self.gpus()), format!("glm54/driver-after-sample/gpu{gpu}"), true, maximum));
        let streams = 2 + cuteafd_loader_placement::push_load::COPY_STREAMS as u64;
        out.extend(physical_allowance(location, cuda_stream_slab_bytes(streams)?,
            format!("glm54/driver-stream-slabs/gpu{gpu} ({streams} streams)"), false, maximum));
        Ok(out)
    }

    /// The two allocations that grow with the pool: the latent banks, each looped one with its window, and the index.
    fn pool_owners(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let one = self.cache(1).map_err(refusal)?;
        let bytes = |bytes: anyhow::Result<usize>| bytes.map(|bytes| bytes as u64).map_err(refusal);
        Ok([("kv", bytes(one.bytes())?, one.page_stride(), "latent records: 78 histories and 28 windows"),
            ("index", bytes(one.index_bytes())?, one.index_page_stride(), "indexer keys: 21 histories")]
            .into_iter().map(|(name, first, page, group)| Component::allocation(
                Allocation::buffer(format!("glm54.cache.{gpu}.{name}"), Location::coordinator(gpu as u8), first, Lifetime::TARGET,
                    Category::Kv, group),
                ByteCurve::linear_rounded(first, page as u64, maximum, SM120_ALLOCATION_GRANULARITY_BYTES), false, maximum))
            .collect())
    }

    /// What the cards allocate when they hold the first `held` layers of the order.
    fn held_on_cards(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for (gpu, arenas) in self.card_experts.arenas.iter().enumerate() {
            let location = Location::coordinator(gpu as u8);
            out.extend(weight_arena_components(&arenas[held - 1], location, Lifetime::RESIDENT, maximum, MemoryKind::Experts)?);
            for (name, bytes) in ["scratch", "output"].into_iter().zip(self.card_experts.workspace) {
                out.extend(buffer(format!("glm54.experts.{gpu}.{name}.{held}"), location, bytes, Lifetime::RESIDENT,
                    Category::Workspace, "expert programs on the card", maximum));
            }
            out.extend(request_list_tail(&format!("glm54.experts.{gpu}.scratch.{held}"), location, Lifetime::RESIDENT,
                self.card_experts.scratch.clone(), maximum)?);
        }
        if self.gpus() == 2 {
            // Card 0 routes and sends its choice. Units take the two slots of a wave in turn.
            let (rows, waves) = (self.shape.most_rows(), self.shape.waves);
            let routes = PackedRoutes::new(rows, self.cfg.topk);
            let peer = PeerStorageLayout::new(2 * waves, routes.bytes, peer_wait_diagnostics()).map_err(refusal)?;
            for gpu in 0..2 {
                let names = (0..2 * waves).map(|slot| (format!("recv.{slot}"), peer.receive_bytes))
                    .chain([("control".into(), peer.control_bytes), ("progress".into(), peer.progress_bytes), ("abort".into(), 256)]);
                for (name, bytes) in names {
                    out.extend(buffer(format!("glm54.routes.{gpu}.{name}.{held}"), Location::coordinator(gpu), bytes as u64,
                        Lifetime::TARGET, Category::Transport, "routes sent to the second card", maximum));
                }
            }
        }
        Ok(out)
    }

    fn held_on_sparks(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for (rank, charge) in self.spark_experts[held].iter().enumerate() {
            let location = spark_location(rank);
            for (name, group, bytes, category) in [
                ("experts", "routed experts", charge.experts, Category::Experts),
                ("owners", "Spark rank I/O and execution owners", charge.owners, Category::Workspace),
                ("startup", cuteafd_core::memory_layout::spark_runtime_reserve_group(), charge.runtime, Category::Runtime),
            ] {
                out.extend(buffer(format!("glm54.spark.{rank}.{name}.{held}"), location, bytes, Lifetime::RESIDENT, category, group, maximum));
            }
            out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(charge.experts, maximum),
                kind: ComponentKind::DriverPageTables { model: DriverPageTableModel::Sm121Arena, location,
                    lifetime: Lifetime::RESIDENT, backing: format!("glm54.spark.{rank}.experts.{held}") } });
        }
        for link in &self.links { out.extend(link.components(maximum)?); }
        Ok(out)
    }

    fn check(&self, request: &Request) -> Result<(), Refusal> {
        let (gpus, counts) = (self.gpus(), self.routed.len() + 1);
        let by_card = [self.dense.cards.len(), self.steps.len(), self.code.len(), self.graph_reserve.len(), self.card_experts.arenas.len()];
        if !matches!(gpus, 1 | 2) || by_card.iter().any(|&len| len != gpus) || self.contexts.len() != if gpus == 2 { 2 } else { 0 }
            || self.card_experts.arenas.iter().any(|arenas| arenas.len() + 1 != counts)
            || self.spark_experts.len() != counts || self.spark_experts.iter().any(|ranks| ranks.len() != self.sparks)
            || self.links.is_empty() != (self.sparks == 0)
            || request.context.maximum != self.context.maximum || self.context.maximum != self.shape.context as u64
            || !(1..=self.shape.decode_rows).contains(&self.shape.sequences) || self.maximum_pages() == 0 {
            return Err(invalid("the facts of the launch do not belong together"));
        }
        if self.draft.as_ref().is_some_and(|draft| draft.drafter.home == DraftHome::Gpu1) && gpus == 1 {
            return Err(invalid("the drafter is on a second card, and there is one"));
        }
        Ok(())
    }
}

impl Recipe for Glm54Inputs {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        self.check(request)?;
        let maximum = self.maximum_pages();
        let mut components = Vec::new();
        for gpu in 0..self.gpus() { components.extend(self.card(gpu, maximum)?); }
        if let Some(draft) = &self.draft { components.extend(draft.components(self.gpus(), maximum)?); }
        if let Some(geometry) = &self.expert_usage {
            components.extend(cuteafd_loader_placement::placement::expert_usage::components(geometry, &[0], maximum)?);
        }
        components.extend(self.weight_load.iter().cloned().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            Component::allocation(owner, bytes, false, maximum)
        }));
        components.extend(serving::ServingOwners {
            selector: serving::SelectorOwners { location: Location::coordinator(0), capacity: self.shape.decode_rows,
                vocab: self.cfg.vocab_size, device_sampling: true },
            prefix: self.host_prefix,
        }.components(maximum)?);

        let mode = self.mode();
        let modes = vec![mode; self.cfg.layers];
        let spec = self.hop_spec();
        let hops = plan_hops(&modes, &spec).map_err(invalid)?;
        let hops = cuteafd_loader_placement::placement::hop_buffer_bytes(&hops, &spec, self.gpus())
            .ok_or(Refusal::Overflow("GLM-5.4 residual hops"))?;
        for (gpu, &bytes) in hops.iter().enumerate() {
            components.extend(buffer(format!("glm54.hops.{gpu}"), Location::coordinator(gpu as u8), bytes, Lifetime::TARGET,
                Category::Transport, "the residual stream sent to the other card", maximum));
        }

        let mut variables: Vec<_> = (0..self.cfg.layers).map(|layer| Variable::Attention { layer, values: vec![mode] }).collect();
        variables.extend([Variable::Prefill(vec![self.prefill()]), Variable::Lanes(vec![LANES])]);
        let onboard = variables.len();
        variables.push(Variable::Onboard { layers: self.routed.clone(), destination: (0..self.gpus() as u8).collect(),
            counts: (0..=self.routed.len()).collect() });
        if self.sparks > 0 {
            variables.push(Variable::ExpertHome { layers: self.routed.clone(), rank_sets: vec![(0..self.sparks as u8).collect()] });
        }
        let mut requires = Vec::new();
        for held in 0..=self.routed.len() {
            // Sparks hold what the cards don't. With every layer on the cards there must be no Sparks in the launch.
            if (held == self.routed.len()) != (self.sparks == 0) {
                requires.push(Requires { when: Choice { variable: onboard, option: held }, any_of: vec![] });
                continue;
            }
            let activation = Activation::choice(onboard, held);
            if held > 0 { components.extend(when(self.held_on_cards(held, maximum)?, &activation)); }
            if self.sparks > 0 { components.extend(when(self.held_on_sparks(held, maximum)?, &activation)); }
        }
        if self.gpus() == 2 {
            // A looped layer has two calls.
            components.extend(serving::RouteCheckOwners { family: "glm54", rows: self.shape.most_rows(), topk: self.cfg.topk, waves: self.shape.waves }
                .components(&self.routed, |layer| super::routed::calls(&self.plan, layer), onboard, maximum));
        }
        if let Some(vision) = &self.vision {
            vision.extend(&mut variables, &mut components, maximum)?;
            vision.require_spark_worker(&variables, &mut requires);
        }
        fixed_request_tails(&mut components, maximum, &[])?;
        components.extend(pooled_small_request_selections(&components, &variables, PhaseOrder::TARGET_THEN_DRAFT, maximum)?);
        let mut contract = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (self.sparks > 0).then(|| SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(false)),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            resident_weight_limit: request.resident_weight_limit,
            page_rows: self.page_rows(),
            pool_page_multiple: 1,
            maximum_pages: maximum,
            gpus: self.gpus(),
            variables,
            requires,
            components,
        };
        contract.add_driver_page_tables();
        Ok(contract)
    }
}

/// The share of the host's memory, with `quota` for the prefix cache.
pub fn host_ledger(solved: &ResolvedPlan, quota: u64) -> Result<HostLayout, Refusal> {
    use cuteafd_core::memory_layout::{Basis, Item, ItemLifetime};
    let budget = solved.budgets.iter().find(|budget| budget.locations.contains(&Location::HOST))
        .ok_or_else(|| invalid("no host budget"))?;
    let available = budget.available()?;
    let peak = solved.phases.iter().filter(|phase| phase.budget == budget.id)
        .map(|phase| phase.owned + phase.opaque).max().unwrap_or(0);
    let mut items = solved.items(Location::HOST)?;
    items.extend(solved.items(Location::PINNED)?);
    items.retain(|item| item.group != "host prefix cache");
    let ready = items.iter().map(|item| item.bytes).sum::<u64>() + quota;
    if peak > ready {
        items.push(Item::new(Category::Staging, "load phase above retained host owners", "", peak - ready, Basis::Exact)
            .with_lifetime(ItemLifetime::ReadyResident));
    }
    Ok(HostLayout { total_bytes: budget.physical_bytes, available_bytes: available, reserve_bytes: budget.headroom,
        host_budget_bytes: quota, resident_bytes: peak.saturating_sub(quota), deferred_bytes: 0,
        headroom_bytes: available.saturating_sub(peak), shortfall_bytes: peak.saturating_sub(available), items })
}

#[cfg(test)]
pub(crate) mod tests;
