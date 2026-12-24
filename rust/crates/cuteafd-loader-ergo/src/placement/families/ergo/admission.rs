//! Ergo physical owners for the shared contract planner (`solve.rs`).
//!
//! Models both native MXFP4 (`Amazon-FMR/Ergo`) and EXL3-K4-MC (`original`,
//! `k8-compact`, `k6-compact`, `fp8-compact`) via one shared recipe.
use super::{
    combine_tables_bytes, executor, local_partial_bytes, ring_rows, rope_tables,
    spark_endpoint, spark_reserve_bytes_for_rows, step_tables, tp2_exchange_bytes,
    tp2_partial_bytes, LocalPackage, ReplyRefOwners, ERGO, LANES, PAGE_ROWS,
};
use crate::families::ergo::{
    cache::ErgoCacheLayout,
    core::CoreInventory,
    replies::ErgoPhases,
    weight_layout::{GlobalLayout, LayerLayout},
    ErgoAttention, ErgoConfig,
};
use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::placement::{
    plan_hops, residual_homes, AttentionClass, AttentionPlacement, Demand, ExpertHome, ExpertRange,
    HopSpec, HopStorage, LayerAssignment, LayerMode, Onboard, Placement, PoolLimits, PoolPolicy,
    ResidentWeights, SparkBudgetInventory, SparkWorkingSet, TerminalHome, Tp2Range,
};
use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;
use anyhow::Context as _;
use cuteafd_core::memory_layout::Category;
use cuteafd_core::spark_reply::SparkReplyFormats;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    Onboard(usize),
    Embedding(EmbeddingHome),
    /// The Spark home: the rank whose intake planes the Spark replies land in
    /// and whose one combine launch reads every rank plane (`execution.rs` land).
    IntakeHome(u8),
}

impl When {
    fn variable(self) -> usize {
        match self {
            Self::Embedding(_) => 0,
            Self::Onboard(_) => 1,
            Self::IntakeHome(_) => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Case<T> {
    pub when: Vec<When>,
    pub value: T,
}

fn invalid(detail: &str) -> Refusal {
    Refusal::InvalidFact(format!("Ergo component contract: {detail}"))
}

fn anyhow_refusal(error: anyhow::Error) -> Refusal {
    invalid(&format!("{error:#}"))
}

pub fn planned_budget(
    gpu: u8,
    physical_bytes: u64,
    capacity_bytes: u64,
    headroom_bytes: u64,
    context_bytes: u64,
) -> Budget {
    Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes,
        logical_bytes: capacity_bytes,
        headroom: headroom_bytes,
        baseline: Baseline::Forecast {
            occupied: context_bytes,
            source: "CUDA context and modules on the coordinator GPU".into(),
            assumed: false,
        },
    }
}

pub fn measured_budget(
    gpu: u8,
    physical_bytes: u64,
    capacity_bytes: u64,
    headroom_bytes: u64,
    free_bytes: u64,
) -> Budget {
    Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes,
        logical_bytes: capacity_bytes,
        headroom: headroom_bytes,
        baseline: Baseline::Sampled {
            free: free_bytes,
            phase: Phase::Load,
            source: "coordinator free memory at admission".into(),
        },
    }
}

pub fn spark_budget(rank: u8, bytes: u64) -> Budget {
    Budget {
        id: format!("spark{rank}"),
        locations: vec![Location {
            device: Device::Spark(rank),
            domain: Domain::Managed,
        }],
        physical_bytes: bytes,
        logical_bytes: bytes,
        headroom: 0,
        baseline: Baseline::Forecast {
            occupied: 0,
            source: "Spark worker arena owned by the serving process".into(),
            assumed: false,
        },
    }
}

/// Embedding homes Ergo's coordinator can load. Its dense weights load by
/// mount and it has no coordinator push group, while a host-pinned table in a
/// SparkNest namespace loads only through one (`dense::host_operand`). Planner
/// and serve-ergo share this domain so neither admits a home the loader refuses.
pub fn embedding_homes(requested: Option<EmbeddingHome>, sparknest: bool)
    -> Result<Vec<EmbeddingHome>, &'static str> {
    match (requested, sparknest) {
        (Some(EmbeddingHome::HostPinned), true) => Err("Ergo host embedding from a SparkNest snapshot needs a \
            coordinator push group, which the Ergo loader does not have; use --embedding-placement gpu"),
        (Some(home), _) => Ok(vec![home]),
        (None, true) => Ok(vec![EmbeddingHome::Device(0)]),
        (None, false) => Ok(vec![EmbeddingHome::Device(0), EmbeddingHome::HostPinned]),
    }
}

/// The served context extent for a `--max-context-tokens` request: automatic
/// (`auto`, parsed as `0`, or absent) serves the checkpoint's position limit,
/// an explicit request serves itself and must fit that limit. Planner and
/// serve-ergo share this so the launcher's `auto` resolves identically in both.
pub fn requested_context(max_position: u64, requested: Option<u64>) -> Result<u64, String> {
    match requested.filter(|&tokens| tokens > 0) {
        None => Ok(max_position),
        Some(tokens) if tokens <= max_position => Ok(tokens),
        Some(tokens) => Err(format!("Ergo context {tokens} exceeds the checkpoint's {max_position}")),
    }
}

/// The admitted context domain for a served `--max-context-tokens` request:
/// its maximum is the served context (the recipe's `context`), not the
/// checkpoint's position limit. Planner and serve-ergo share this so a
/// requested context below `max_position` admits identically in both.
pub fn serving_context(max_position: u64, requested: Option<u64>) -> cuteafd_loader_placement::placement::planner::Context {
    let requested = requested.filter(|&tokens| tokens > 0);
    cuteafd_loader_placement::placement::planner::Context::resolve(requested.unwrap_or(max_position), requested)
}

pub fn production_request(
    context: impl Into<cuteafd_loader_placement::placement::planner::Context>,
    pool: Option<u64>,
    onboard: Onboard,
    prefill: PrefillShape,
    operation: Operation,
    resident_weight_limit: Option<ResidentWeights>,
    spark_reply_formats: SparkReplyFormats,
) -> Request {
    Request {
        context: context.into(),
        pool: PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard {
            Onboard::Auto => Pin::Auto,
            Onboard::Layers(n) => Pin::Exact(n as u64),
        },
        prefill: Pin::Exact(prefill),
        operation,
        resident_weight_limit,
        spark_reply_formats,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HostInput {
    pub total: u64,
    pub available: u64,
    pub reserve: u64,
    pub prefix_bytes: Option<u64>,
    pub prefix_entries: u64,
    pub device_sampling: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct HostAdmission {
    pub prefix_bytes: u64,
    pub prefix_chunk: u64,
}

/// Conservative host ordinary runtime estimate before hardware calibration.
pub const HOST_RUNTIME: cuteafd_loader_placement::placement::inventory::MemoryFigure =
    cuteafd_loader_placement::placement::inventory::MemoryFigure {
        bytes: 1536 << 20,
        attribution: cuteafd_loader_placement::placement::inventory::FigureAttribution::Estimated {
            derivation: "1.5 GiB ordinary coordinator RSS budget before runtime measurement",
        },
        evidence: "Estimated coordinator ordinary RSS bound prior to Ergo runtime probe",
        producing_commit: "unmeasured",
        identity: cuteafd_loader_placement::placement::inventory::FigureIdentity {
            declared_graphs: "Ergo serving",
            programs_sha256: "unmeasured",
            native_sha256: "unmeasured",
            toolchain: "unmeasured",
            gpu_class: "sm120",
            driver: "unmeasured",
            layout: "Ergo host ordinary residual",
        },
    };

pub fn startup_peak_live_streams() -> u64 {
    1 + cuteafd_loader_placement::push_load::COPY_STREAMS as u64 + 1
}

impl HostInput {
    pub fn budget(self) -> Budget {
        Budget {
            id: "host".into(),
            locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: self.total,
            logical_bytes: self.total,
            headroom: cuteafd_loader_placement::placement::reserve::host(self.total, self.reserve),
            baseline: Baseline::Sampled {
                free: self.available,
                phase: Phase::Load,
                source: "coordinator MemAvailable/cgroup working set before admission".into(),
            },
        }
    }

    pub fn quotas_for_layout(
        self,
        cfg: &ErgoConfig,
        context: u64,
        slots: u64,
        cache: &crate::families::ergo::cache::ErgoCacheLayout,
        draft_page_bytes: u64,
    ) -> Result<HostAdmission, Refusal> {
        let state = crate::families::ergo::cache::ErgoStateLayout::new(cfg, cache, slots)
            .map_err(state_geometry_refusal)?;
        let mark_bytes = state
            .mark_bytes()
            .and_then(|bytes| {
                bytes
                    .checked_mul(cache.ranks as u64)
                    .ok_or(cuteafd_loader_placement::serving_capacity::CacheGeometryError::Overflow(
                        "Ergo host marks",
                    ))
            })
            .map_err(state_geometry_refusal)?;
        let geometry = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: PAGE_ROWS,
            page_bytes: cache
                .geometry
                .ranks
                .iter()
                .map(|rank| rank.persistent_unit_bytes)
                .sum(),
            mark_bytes,
            draft_bytes: 0,
            draft_page_bytes,
        };
        let prefix_bytes = if self.prefix_entries == 0 {
            0
        } else {
            geometry
                .resolve(
                    self.prefix_bytes,
                    context,
                    slots,
                    self.total,
                    geometry.chunk_bytes(),
                )
                .map_err(|error| invalid(&error.to_string()))?
        };
        Ok(HostAdmission {
            prefix_bytes,
            prefix_chunk: geometry.chunk_bytes().min(prefix_bytes),
        })
    }
}

pub struct ProductionInput<'a> {
    pub full_format: cuteafd_core::GqaRowServingLayout,
    pub sliding_format: cuteafd_core::GqaRowServingLayout,
    pub cfg: &'a ErgoConfig,
    pub core: &'a CoreInventory,
    pub projections: Vec<crate::families::ergo::weight_layout::RankProjections>,
    pub catalog: &'a cuteafd_loader_placement::OfficialV41Catalog,
    pub budgets: Vec<Budget>,
    pub host: HostInput,
    pub prefill: PrefillPlan,
    pub embedding_homes: Vec<EmbeddingHome>,
    pub slots: u64,
    pub decode_rows: u32,
    pub mark_slots: u64,
    pub context: u64,
    pub pool: PoolPolicy,
    /// The resolved per-phase reply wires (`ErgoPartialPolicy::resolve`).
    pub partial_replies: ErgoPhases,
    pub local: LocalPackage,
    pub fixed: Vec<Demand>,
    pub decode_graphs: bool,
    /// [`crate::families::ergo::weight_layout::target_mount_load`] for these RTX ranks.
    pub target_mount: cuteafd_loader_placement::shared::dense_read::MountLoad,
    /// The served dSpark drafter's owners (`SPECULATOR=dspark`); `None` charges none.
    pub draft: Option<super::draft::DraftOwners>,
}

pub struct PreparedErgo<'a> {
    pub pool: PoolPolicy,
    pub cache: crate::families::ergo::cache::ErgoCacheLayout,
    pub recipe: ErgoRecipe<'a>,
    graph_policies: Vec<Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>>,
    budgets: Vec<Budget>,
    local: LocalPackage,
    /// Layer layouts per intake home, in `recipe.intake_homes` order.
    layouts: Vec<Vec<Vec<LayerLayout>>>,
    global: GlobalLayout,
    projections: Vec<crate::families::ergo::weight_layout::RankProjections>,
    spark_budget: SparkBudgetInventory,
    host: HostAdmission,
}

pub struct AdmittedErgo {
    pub cache: crate::families::ergo::cache::ErgoCacheLayout,
    pub placement: Placement,
    pub graph_policies: Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>,
    pub spark: SparkWorkingSet,
    pub solved: ResolvedPlan,
    pub local: LocalPackage,
    pub embedding: EmbeddingHome,
    /// The rank the Spark link lands on and whose combine reads its planes.
    pub intake_home: u8,
    pub layouts: Vec<Vec<LayerLayout>>,
    pub global: GlobalLayout,
    pub projections: Vec<crate::families::ergo::weight_layout::RankProjections>,
    pub spark_budget: SparkBudgetInventory,
    pub solve_us: u64,
    pub host: HostAdmission,
}

impl AdmittedErgo {
    pub fn layer_bytes(&self, gpu: usize) -> anyhow::Result<u64> {
        self.layouts.iter().try_fold(0u64, |sum, ranks| {
            let bytes = ranks.get(gpu).context("Ergo layout rank")?.bytes()? as u64;
            sum.checked_add(bytes).context("Ergo layer bytes overflow")
        })
    }
}

pub struct ErgoRecipe<'a> {
    pub cfg: &'a ErgoConfig,
    pub first_routed: usize,
    pub routed_count: usize,
    pub context: u64,
    pub gpus: usize,
    pub maximum_pages: u64,
    pub prefill: PrefillShape,
    pub attention: Vec<LayerMode>,
    pub spark_ranks: usize,
    /// Attached but unexecutable remote world; permit all-local only.
    pub unavailable_spark_world: Option<String>,
    pub embedding_homes: Vec<EmbeddingHome>,
    /// Spark homes the contract offers: both RTX of a TP2 pair with Sparks, else GPU 0.
    pub intake_homes: Vec<u8>,
    pub partial_replies: ErgoPhases,
    pub cases: Vec<Case<Vec<Component>>>,
    pub peaks: Vec<[u64; 2]>,
    pub local: LocalPackage,
}

fn state_geometry_refusal(error: cuteafd_loader_placement::serving_capacity::CacheGeometryError) -> Refusal {
    match error {
        cuteafd_loader_placement::serving_capacity::CacheGeometryError::Overflow(what) => Refusal::Overflow(what),
        other => invalid(&other.to_string()),
    }
}

fn buffer(
    id: String,
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    category: Category,
    group: &str,
    maximum: u64,
) -> Option<Component> {
    (bytes > 0).then(|| {
        Component::allocation(
            Allocation::buffer(id, location, bytes, lifetime, category, group),
            ByteCurve::fixed(bytes, maximum),
            false,
            maximum,
        )
    })
}

/// A device owner the engine allocates as exactly one request of its bytes,
/// with its SM120 backing tail.
fn device_buffer(
    id: String,
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    category: Category,
    group: &str,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    let tail = request_list_tail(&id, location, lifetime, vec![bytes], maximum)?;
    Ok(buffer(id, location, bytes, lifetime, category, group, maximum).into_iter().chain(tail).collect())
}

/// Tails for shared owner groups (selector, Spark intake) whose every
/// non-view coordinator device allocation is exactly one runtime request.
/// Applied to those sources only, never to Ergo's multi-request owners.
fn single_request_tails(components: &[Component], maximum: u64) -> Result<Vec<Component>, Refusal> {
    let mut tails = Vec::new();
    for component in components {
        let ComponentKind::Allocation { template, offset: None, deferred: false, .. } = &component.kind
            else { continue };
        if template.view.is_some()
            || !matches!(template.location, Location { device: Device::Coordinator(_), domain: Domain::Device }) {
            continue;
        }
        let [piece] = &component.bytes.0[..] else {
            return Err(invalid(&format!("{} is not one fixed request", template.id)));
        };
        if piece.bytes_per_page != 0 {
            return Err(invalid(&format!("{} is not one fixed request", template.id)));
        }
        if let Some(tail) = request_list_tail(&template.id, template.location, template.lifetime,
            vec![piece.bytes_at_first], maximum)? {
            tails.push(Component { activation: component.activation.clone(), ..tail });
        }
    }
    Ok(tails)
}

/// Each Ergo selection (one embedding home, one onboard count and, with a
/// choice of Spark home, one intake home) is every case whose conditions it
/// meets. Its sub-MiB requests share driver blocks, so the shared rounding is
/// priced over the whole selection, never per case (`pooled_small_request_tails`).
fn pooled_small_request_cases(cases: &[Case<Vec<Component>>], maximum: u64)
    -> Result<Vec<Case<Vec<Component>>>, Refusal> {
    let mut domains: [Vec<When>; 3] = Default::default();
    for &when in cases.iter().flat_map(|case| &case.when) {
        let domain = &mut domains[when.variable()];
        if !domain.contains(&when) {
            domain.push(when);
        }
    }
    let axis = |domain: &[When]| if domain.is_empty() { vec![None] } else { domain.iter().copied().map(Some).collect() };
    let mut pooled = Vec::new();
    for embedding in axis(&domains[0]) {
        for count in axis(&domains[1]) {
            for intake in axis(&domains[2]) {
                let when = [embedding, count, intake].into_iter().flatten().collect::<Vec<_>>();
                let selection = cases.iter().filter(|case| case.when.iter().all(|w| when.contains(w)))
                    .flat_map(|case| &case.value).collect::<Vec<_>>();
                let value = pooled_small_request_tails(&selection, PhaseOrder::TARGET_THEN_DRAFT, maximum)?;
                if !value.is_empty() {
                    pooled.push(Case { when, value });
                }
            }
        }
    }
    Ok(pooled)
}

/// The packed full-layer KV pool: one request of `stride` bytes per page.
/// Exact below the driver's shared-block boundary, rounded to whole SM120
/// blocks above it (the same pool form GLM uses for its paged KV).
fn kv_pool_curve(stride: u64, maximum: u64) -> Result<ByteCurve, Refusal> {
    let first = first_independent_pages(stride, 0)?;
    let request = |pages: u64| pages.checked_mul(stride).ok_or(Refusal::Overflow("Ergo KV pool"));
    let mut pieces = Vec::new();
    let exact_last = (first - 1).min(maximum);
    if exact_last > 0 {
        pieces.push(BytePiece {
            first: 1,
            last: exact_last,
            bytes_at_first: request(1)?,
            bytes_per_page: stride,
            granularity: 1,
            backings: 1,
        });
    }
    if first <= maximum {
        pieces.push(BytePiece {
            first,
            last: maximum,
            bytes_at_first: request(first)?,
            bytes_per_page: stride,
            granularity: SM120_ALLOCATION_GRANULARITY_BYTES,
            backings: 1,
        });
    }
    Ok(ByteCurve(pieces))
}

/// Runtime TP2 peer-exchange requests per rank, in the order the engine
/// allocates them (`execution.rs` sizes, then control, progress and the
/// abort word). Their sum is `tp2_exchange_bytes`.
fn tp2_exchange_requests(cfg: &ErgoConfig, unit_rows: usize) -> Result<Vec<u64>, Refusal> {
    use crate::{families::ergo::tp2::receive_slots, families::ergo::tp2::slot_bytes, families::ergo::tp2::Channel};
    let fixed = [Channel::Attention, Channel::Moe, Channel::RoutedOut];
    let mut requests = Vec::new();
    for channel in fixed {
        let bytes = slot_bytes(channel, cfg.hidden, cfg.topk, unit_rows).map_err(anyhow_refusal)? as u64;
        requests.extend(std::iter::repeat_n(bytes, receive_slots(channel)));
    }
    let slots = fixed.iter().map(|&c| receive_slots(c)).sum();
    let storage = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
        slots,
        unit_rows * cfg.hidden * 4,
        cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
    )
    .map_err(anyhow_refusal)?;
    requests.push(storage.control_bytes.max(256) as u64);
    if storage.progress_bytes > 0 {
        requests.push(storage.progress_bytes as u64);
    }
    requests.push(256);
    Ok(requests)
}

fn weights(
    id: String,
    location: Location,
    bytes: u64,
    resident: u64,
    category: Category,
    group: &str,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    if resident > bytes {
        return Err(invalid("resident weights exceed their backing allocation"));
    }
    let mut out = buffer(
        id.clone(),
        location,
        bytes,
        Lifetime::RESIDENT,
        category,
        group,
        maximum,
    )
    .into_iter()
    .collect::<Vec<_>>();
    if resident > 0 {
        out.push(Component::resident_weight(
            ResidentWeight {
                id,
                location,
                weights: ResidentWeights(resident),
            },
            ByteCurve::fixed(resident, maximum),
        ));
    }
    Ok(out)
}

/// The dSpark drafter's owners (`draft.rs`), each charged once on its rank:
/// weights, workspace, page tables and tap owners on the head rank; the draft
/// K/V planes as per-page curves joining the target pool; the input gather on
/// the embedding rank (GPU 0); and its load-stage transients in draft loading
/// only, after the target has mounted, sequential sources as their largest one.
fn draft_components(draft: &super::draft::DraftOwners, maximum: u64) -> Result<Vec<Component>, Refusal> {
    let home = Location::coordinator(draft.home);
    let mut out = device_buffer("ergo.draft.weights".into(), home, draft.weights, Lifetime::RESIDENT,
        Category::Drafter, "Ergo dSpark weight arena", maximum)?;
    for (index, &plane) in draft.kv_planes.iter().enumerate() {
        let id = format!("ergo.draft.kv.{}.{}", index / 2, if index % 2 == 0 { "k" } else { "v" });
        let curve = kv_pool_curve(plane, maximum)?;
        let mut component = Component::allocation(
            Allocation::buffer(id, home, plane, Lifetime::TARGET, Category::Kv,
                "Ergo dSpark paged draft K/V plane (per 64-row target page)"),
            curve.clone(), false, maximum);
        component.byte_extent(curve)?;
        out.push(component);
    }
    out.extend(device_buffer("ergo.draft.page_tables".into(), home, draft.page_tables, Lifetime::RESIDENT,
        Category::Drafter, "Ergo dSpark rebased page tables", maximum)?);
    for (name, bytes) in &draft.workspace {
        out.extend(device_buffer(format!("ergo.draft.workspace.{name}"), home, *bytes, Lifetime::RESIDENT,
            Category::Drafter, "Ergo dSpark workspace", maximum)?);
    }
    out.extend(buffer("ergo.draft.workspace.landing".into(), Location::PINNED, draft.landing,
        Lifetime::RESIDENT, Category::Staging, "Ergo dSpark host landing", maximum));
    for (name, bytes) in &draft.staging {
        out.extend(buffer(format!("ergo.draft.workspace.staging.{name}"), Location::PINNED, *bytes,
            Lifetime::RESIDENT, Category::Staging, "Ergo dSpark ordered upload staging", maximum));
    }
    for (wave, &bytes) in draft.taps_prefill.iter().enumerate() {
        out.extend(device_buffer(format!("ergo.draft.taps.prefill.{wave}"), home, bytes, Lifetime::RESIDENT,
            Category::Drafter, "Ergo dSpark prefill wave taps", maximum)?);
    }
    out.extend(device_buffer("ergo.draft.taps.decode".into(), home, draft.taps_decode, Lifetime::RESIDENT,
        Category::Drafter, "Ergo dSpark decode/verify taps", maximum)?);
    for (name, bytes) in &draft.input {
        out.extend(device_buffer(format!("ergo.draft.input.{name}"), Location::coordinator(0), *bytes,
            Lifetime::RESIDENT, Category::Drafter, "Ergo dSpark input gather", maximum)?);
    }
    out.extend(buffer("ergo.draft.input.upload".into(), Location::PINNED, draft.input_upload,
        Lifetime::RESIDENT, Category::Staging, "Ergo dSpark ordered input IDs", maximum));
    let load = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
    match &draft.load {
        super::draft::DraftLoad::Mount { prefetch, sources, upload } => {
            out.extend(buffer("ergo.draft.load.prefetch".into(), Location::HOST, *prefetch, load, Category::Staging,
                "Ergo dSpark prefetched drafter tensors", maximum));
            if !sources.is_empty() {
                let group = Sequential { id: "ergo.draft.load.sources".into(), members: sources.iter()
                    .map(|(matrix, bytes)| Allocation::buffer(format!("ergo.draft.load.source.{matrix}"), home, *bytes,
                        load, Category::Staging, "Ergo dSpark FP8 conversion source")).collect() };
                out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(group.peak(), maximum),
                    kind: ComponentKind::Sequential(group) });
            }
            out.extend(buffer("ergo.draft.load.upload".into(), Location::PINNED, *upload, load, Category::Staging,
                "Ergo dSpark bounded shared sync upload", maximum));
        }
        super::draft::DraftLoad::Push { ring, scratch, upload } => {
            out.extend(buffer("ergo.draft.load.push.ring".into(), Location::PINNED, *ring, load, Category::Staging,
                "Ergo dSpark push receive ring", maximum));
            out.extend(buffer("ergo.draft.load.push.scratch".into(), home, *scratch, load, Category::Staging,
                "Ergo dSpark push FP8 pack step", maximum));
            out.extend(buffer("ergo.draft.load.upload".into(), Location::PINNED, *upload, load, Category::Staging,
                "Ergo dSpark bounded shared sync upload", maximum));
        }
    }
    Ok(out)
}

fn scale_alias(
    id: String,
    backing: String,
    location: Location,
    lifetime: Lifetime,
    payload: u64,
    record: u64,
    heads: usize,
    bytes: ByteCurve,
    rows: ByteCurve,
    maximum: u64,
) -> Component {
    let mut owner = Allocation::buffer(
        id,
        location,
        bytes.at(1).expect("validated scale extent"),
        lifetime,
        Category::Kv,
        format!("Ergo KV FP32 scale plane (record stride {record} B)"),
    );
    owner.view = Some(View {
        backing,
        offset: payload,
    });
    owner.dtype = "f32".into();
    owner.alignment = 16;
    owner.shape = vec![1, 2, heads as u64];
    let mut component = Component::allocation(owner, bytes, false, maximum);
    if let ComponentKind::Allocation { shape, .. } = &mut component.kind {
        *shape = vec![
            rows,
            ByteCurve::fixed(2, maximum),
            ByteCurve::fixed(heads as u64, maximum),
        ];
    }
    component
}

fn coordinator_expert_cost(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    layer: usize,
    tp: usize,
    rank: usize,
) -> Result<u64, Refusal> {
    if let Some(exl3) = catalog.exl3() {
        let residency = exl3
            .residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), tp, rank)
            .map_err(anyhow_refusal)?;
        let (_, bytes) = residency
            .device_arena_layout()
            .map_err(|error| invalid(&format!("Ergo EXL3 expert arena: {error}")))?;
        return Ok(bytes as u64 + cuteafd_ffi::ergo::EXL3_GROUPED_ADDRESS_BYTES as u64);
    }
    if let Some(fp8) = catalog.fp8() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let shape = catalog.routed_experts();
        let coordinator = fp8.for_coordinator();
        let view = coordinator
            .for_layer_metadata(layer)
            .map_err(anyhow_refusal)?;
        let resident = view
            .projections()
            .iter()
            .try_fold(0u64, |sum, &proj| {
                let (w, _) = view
                    .slice_bytes_with(proj, tp, rank, Slicing::Blocks(128))
                    .map_err(anyhow_refusal)?;
                let scales = view
                    .scale_region_bytes_with(proj, tp, rank, Slicing::Blocks(128))
                    .map_err(anyhow_refusal)?;
                Ok::<u64, Refusal>(
                    sum + (shape.experts * w).max(256) as u64 + scales.max(256) as u64,
                )
            })?;
        return Ok(resident);
    }
    Err(invalid(
        "Ergo routed experts need MXFP4 or EXL3 MUL1 headers",
    ))
}

/// RankCache allocates one live staging bank in addition to the rings.
/// Launch rows reuse the lane's normed plane. Seal lists and slot IDs
/// already belong to step_layout and its ordered upload.
fn prefix_state_components(
    state: &crate::families::ergo::cache::ErgoStateLayout, gpu: u8, mark_slots: u64, maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    let location = Location::coordinator(gpu);
    let mut components = Vec::new();
    let label = if let Some(bank) = state.staging {
        let owner = bank.owner().map_err(|error| invalid(&error.to_string()))?;
        components.extend(device_buffer(
            format!("ergo.bms.open_pages.{gpu}"), location, owner.bytes, Lifetime::RESIDENT,
            Category::Kv, &owner.name, maximum,
        )?);
        "sliding and open-page"
    } else {
        "sliding"
    };
    if mark_slots > 0 {
        let total_marks = state.mark_bytes().map_err(state_geometry_refusal)?
            .checked_mul(mark_slots).ok_or(Refusal::Overflow("Ergo prefix marks"))?;
        components.extend(device_buffer(
            format!("ergo.marks.{gpu}"), location, total_marks, Lifetime::RESIDENT,
            Category::Prefix, &format!("Ergo exact {label} marks, {mark_slots} slots"), maximum,
        )?);
    }
    Ok(components)
}

/// Reconstruct the same physical pool bound and mark count used by the golden
/// runtime. A token stride omitting headers or a mark omitting the open page
/// must not silently change the capacity seen by the solver.
fn check_bms_capacity(
    cache: &ErgoCacheLayout, card_bytes: u64, pool: PoolPolicy, context: u64,
    host: HostInput, mark_slots: u64, mark_budget_bytes: u64,
) -> Result<(), Refusal> {
    use cuteafd_loader_placement::placement::{prepare_pool, PoolFacts, PoolMemory};
    let bank = cache.staging.ok_or_else(|| invalid("Ergo BMS staging absent"))?;
    let mut facts = PoolFacts::new(pool.context(), pool.raw_requested(), PAGE_ROWS);
    // The planner can override the ambient KV target independently of a
    // strict pool request. Replay its resolved target, still deriving the
    // physical ceiling from the writer's page stride and the card budget.
    facts.target = Some(pool.target());
    facts.memory.push(PoolMemory {
        available_bytes: card_bytes,
        bytes_per_unit: cache.geometry.ranks[0].persistent_unit_bytes,
    });
    if pool.context().maximum != context
        || prepare_pool(facts).map_err(|e| invalid(&e.to_string()))? != pool
    {
        return Err(invalid("Ergo BMS pool differs from physical writer pages"));
    }
    let host_geometry = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: PAGE_ROWS,
        page_bytes: cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum(),
        mark_bytes: cache.total_mark_bytes,
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let host_active = host.prefix_entries > 0
        && host_geometry.host_tier_active(host.prefix_bytes, host.total, host_geometry.chunk_bytes());
    let expected = cuteafd_core::prefix::mark_slots_with_host(
        bank.slots as u64, host.prefix_entries, cache.total_mark_bytes,
        mark_budget_bytes, host_active,
    );
    if mark_slots != expected {
        return Err(invalid("Ergo BMS mark count differs from the prefix budget"));
    }
    Ok(())
}

/// Manifest attachment checks the native table, typed operands and page
/// geometry. Require the selected exact exports together, including SWA:
/// the standalone BMS diagnostic export cannot form a golden package.
fn check_bms_programs(
    programs: &cuteafd_ffi::programs::Programs<'_>, cache: &ErgoCacheLayout,
    unit_rows: u64, decode_rows: u32, context: u64,
) -> anyhow::Result<()> {
    use cuteafd_ffi::ergo::{AttentionKind, AttentionSwa, Norm, NormKind, QkvPost, SwaCommit};
    let layout = cache.full_format.bms_layout().context("Ergo BMS format absent")?;
    let caps = programs.capacities();
    caps.require_context("ergo", usize::try_from(context)?)?;
    anyhow::ensure!(caps.prefill_rows.context("missing prefill capacity")? >= usize::try_from(unit_rows)?
        && caps.decode_rows.context("missing decode capacity")? >= decode_rows as usize,
        "Ergo BMS golden exceeds installed program capacities");
    let tag = layout.program_tag();
    let [staged, packed] = cuteafd_core::bms_seal_names("ergo", layout.program_suffix());
    let swa = cache.sliding_format;
    for name in [
        format!("ergo_attention_qkv_post_h64_full_{tag}"),
        format!("ergo_attention_gqa_h64_full_{tag}"),
        staged, packed,
        QkvPost::program_name(64, AttentionKind::Swa, swa),
        AttentionSwa::program_name(64, swa),
        SwaCommit::program_name(64, swa),
        Norm::program_name(NormKind::Pre),
        Norm::program_name(NormKind::Post),
        "ergo_attention_residual_gate".to_owned(),
    ] {
        let spec = programs.spec(&name)?;
        anyhow::ensure!(spec.name == name && u64::from(spec.capacity_rows) >= unit_rows,
            "{name}: missing exact Ergo golden capacity");
    }
    Ok(())
}

impl<'a> ProductionInput<'a> {
    pub fn prepare(self) -> Result<PreparedErgo<'a>, Refusal> {
        self.prepare_inner(None)
    }

    /// Private TP1 golden only. Supply the rank's attached coordinator programs
    /// and the same byte budget used by the runtime prefix mark rule.
    pub fn prepare_bms_golden(
        self, programs: &cuteafd_ffi::programs::Programs<'_>, mark_budget_bytes: u64,
    ) -> Result<PreparedErgo<'a>, Refusal> {
        self.prepare_inner(Some((programs, mark_budget_bytes)))
    }

    fn prepare_inner(
        self, golden: Option<(&cuteafd_ffi::programs::Programs<'_>, u64)>,
    ) -> Result<PreparedErgo<'a>, Refusal> {
        let ProductionInput {
            full_format,
            sliding_format,
            cfg,
            core,
            projections,
            catalog,
            mut budgets,
            host,
            prefill,
            embedding_homes,
            slots,
            decode_rows,
            mark_slots,
            context,
            pool,
            partial_replies,
            local,
            fixed,
            decode_graphs,
            target_mount,
            draft,
        } = self;
        let coordinator = budgets
            .iter()
            .filter(|budget| {
                budget
                    .locations
                    .iter()
                    .any(|location| matches!(location.device, Device::Coordinator(_)))
            })
            .count();
        let spark_ranks = budgets
            .iter()
            .filter(|budget| {
                budget
                    .locations
                    .iter()
                    .any(|location| matches!(location.device, Device::Spark(_)))
            })
            .count();
        if !(1..=2).contains(&coordinator) || spark_ranks > 8 {
            return Err(invalid(
                "Ergo runs on one or two RTX with at most eight Spark ranks",
            ));
        }
        let native = crate::families::ergo::NativeSparkFormat::from_exl3(catalog.exl3().is_some());
        // The resolver refuses both on MXFP4 experts; a caller resolving for other experts must not slip through.
        let i6 = crate::families::ergo::replies::PartialFormat::I6;
        if native == crate::families::ergo::NativeSparkFormat::Mxfp4
            && (partial_replies.reference() || partial_replies.prefill.format == i6 || partial_replies.decode.format == i6) {
            return Err(invalid("Ergo MXFP4 experts have no i6 or referenced partial replies"));
        }
        let unavailable_spark_world = (spark_ranks > 0 && !native.supports(spark_ranks))
            .then(|| native.refusal(spark_ranks));
        // No transport or remote weights may be priced for a world with no
        // executable rank programs. All-local remains a legal candidate.
        let spark_ranks = if unavailable_spark_world.is_some() { 0 } else { spark_ranks };
        let maximum_pool_tokens = pool.maximum_tokens();
        if slots == 0 || context == 0 || context > cfg.max_position as u64 {
            return Err(invalid(&format!(
                "slots {slots} / context {context} outside 1..={}",
                cfg.max_position
            )));
        }
        if !catalog.per_expert_output_norm() {
            return Err(invalid(
                "Ergo Spark experts must carry their per-expert output norm scale",
            ));
        }
        if embedding_homes.is_empty()
            || embedding_homes.iter().any(|home| {
                !matches!(home, EmbeddingHome::Device(0) | EmbeddingHome::HostPinned)
            })
        {
            return Err(invalid(
                "Ergo embedding domain allows only coordinator GPU 0 or HostPinned",
            ));
        }
        let first_routed = cfg
            .dense
            .iter()
            .position(|dense| !dense)
            .ok_or_else(|| invalid("Ergo has no routed MoE layers"))?;
        if cfg.dense[first_routed..].iter().any(|dense| *dense) {
            return Err(invalid("Ergo routed layers must follow the dense prefix"));
        }
        let routed_count = cfg.layers - first_routed;
        let gpus = coordinator;
        let cache = if let Some((programs, mark_budget)) = golden {
            if gpus != 1 || decode_graphs || draft.is_some() || slots > u64::from(decode_rows)
                || !(PAGE_ROWS..=4096).contains(&prefill.unit_rows) || prefill.unit_rows % PAGE_ROWS != 0
                || !(1..=3).contains(&prefill.waves)
            {
                return Err(invalid("Ergo BMS golden requires eager TP1 without a drafter and page-aligned units"));
            }
            let cache = ErgoCacheLayout::for_bms_writer(
                cfg, full_format, sliding_format,
                usize::try_from(slots).map_err(|_| Refusal::Overflow("Ergo slots"))?, decode_rows as usize,
            ).map_err(state_geometry_refusal)?;
            let card = budgets.iter().find(|b| b.locations.contains(&Location::coordinator(0)))
                .ok_or_else(|| invalid("missing Ergo TP1 coordinator budget"))?;
            check_bms_capacity(&cache, card.logical_bytes, pool, context, host, mark_slots, mark_budget)?;
            check_bms_programs(programs, &cache, prefill.unit_rows, decode_rows, context)
                .map_err(anyhow_refusal)?;
            cache
        } else {
            ErgoCacheLayout::with_formats(cfg, gpus, full_format, sliding_format)
                .map_err(|error| invalid(&error.to_string()))?
        };
        let state = crate::families::ergo::cache::ErgoStateLayout::new(cfg, &cache, slots)
            .map_err(state_geometry_refusal)?;
        let host_quotas = host.quotas_for_layout(cfg, context, slots, &cache,
            draft.as_ref().map(super::draft::DraftOwners::page_bytes).transpose().map_err(anyhow_refusal)?.unwrap_or(0))?;
        budgets.push(host.budget());

        let pair = gpus == 2;
        let (_, modes) = executor(gpus).map_err(anyhow_refusal)?;
        let attention = vec![modes[0]; cfg.layers];
        // The Spark combine reads every intake plane in one launch, so all
        // planes land on one Spark home; a TP2 pair offers either RTX and the
        // solver picks the one that balances Ready slack (`Variable::IntakeHome`).
        let intake_homes: Vec<u8> = if pair && spark_ranks > 0 { vec![0, 1] } else { vec![0] };
        let intake_when = |home: u8| if intake_homes.len() > 1 { vec![When::IntakeHome(home)] } else { vec![] };
        let layouts_by_home = intake_homes
            .iter()
            .map(|&home| (0..cfg.layers)
                .map(|layer| LayerLayout::ranks_with_spark_home(cfg, layer, gpus, core, usize::from(home)))
                .collect::<anyhow::Result<Vec<_>>>())
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(anyhow_refusal)?;
        // Matrices and native owners do not depend on the Spark home.
        let layouts = &layouts_by_home[0];
        let global = GlobalLayout::new(cfg, core).map_err(anyhow_refusal)?;
        let maximum_pages = maximum_pool_tokens.div_ceil(PAGE_ROWS);
        let unit_rows =
            usize::try_from(prefill.unit_rows).map_err(|_| Refusal::Overflow("Ergo prefill rows"))?;
        let waves =
            usize::try_from(prefill.waves).map_err(|_| Refusal::Overflow("Ergo prefill waves"))?;
        let decode_rows_usize =
            usize::try_from(decode_rows).map_err(|_| Refusal::Overflow("Ergo decode rows"))?;

        let rings = state.active_bytes().map_err(state_geometry_refusal)?;
        let lane = crate::families::ergo::lane::LanePlanes::with_sliding_format(
            cfg,
            gpus,
            unit_rows,
            waves,
            sliding_format,
        )
        .and_then(|planes| planes.bytes())
        .map_err(anyhow_refusal)? as u64;
        let step_layout = step_tables(unit_rows, decode_rows_usize, context, waves, &cache)
            .map_err(anyhow_refusal)?;
        let tables = step_layout.bytes() as u64;
        let step_upload_bytes = step_layout.ordered_upload_bytes() as u64;
        let combine_upload_bytes = super::combine_ordered_upload_bytes(unit_rows) as u64 * waves as u64;
        if projections.len() != gpus {
            return Err(invalid("projection rank count differs from budgets"));
        }
        for (gpu, admitted) in projections.iter().enumerate() {
            let actual = layouts
                .iter()
                .flat_map(|ranks| {
                    ranks[gpu]
                        .native
                        .values()
                        .cloned()
                        .map(crate::families::ergo::weight_layout::NativeRequest::new)
                })
                .collect::<Vec<_>>();
            admitted.validate_native_owners(&actual, unit_rows)?;
            if let Some(owner) = admitted.prefill() {
                if gpus != 1 || owner.capacity != unit_rows || admitted.head_rows != decode_rows_usize {
                    return Err(invalid("Ergo MUL1 prefill differs from TP1 unit or decode capacity"));
                }
            }
        }
        let exchange = if pair {
            Some(tp2_exchange_bytes(cfg, unit_rows).map_err(anyhow_refusal)? as u64)
        } else {
            None
        };
        let combine = combine_tables_bytes(unit_rows) as u64 * prefill.waves;
        let rope = rope_tables(cfg, context).map_err(anyhow_refusal)?;
        let attention_scratch =
            crate::families::ergo::lane::ATTENTION_SCRATCH_BYTES as u64;
        let (stored, trimmed) = crate::families::ergo::lane::head_planes_for_rows(
            decode_rows_usize,
            global.stored_head_outputs(cfg.vocab_size),
            cfg.vocab_size,
        )
        .map_err(anyhow_refusal)?;

        // RFC #573 §6 charges, only when a phase carries the reference (C5, C6).
        let reply_ref = ReplyRefOwners::new(cfg, partial_replies, spark_ranks, prefill.waves).map_err(anyhow_refusal)?;
        let transports = if spark_ranks > 0 {
            intake_homes.iter().map(|&home| super::prepared_spark_link(cfg, prefill, partial_replies,
                decode_rows_usize, spark_ranks, home).map(|link| (home, link)))
                .collect::<anyhow::Result<Vec<_>>>().map_err(anyhow_refusal)?
        } else { Vec::new() };
        let head_gpu = u8::try_from(gpus - 1).map_err(|_| Refusal::Overflow("Ergo GPUs"))?;

        let mut components = cuteafd_loader_placement::placement::planner::serving::ServingOwners {
            selector: cuteafd_loader_placement::placement::planner::serving::SelectorOwners {
                location: Location::coordinator(head_gpu),
                capacity: decode_rows_usize,
                vocab: cfg.vocab_size,
                device_sampling: host.device_sampling,
            },
            prefix: cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
                quota_bytes: host_quotas.prefix_bytes,
                chunk_bytes: host_quotas.prefix_chunk,
            },
        }
        .components(maximum_pages)?;
        // Selector output and each device sampler plane are one request apiece.
        let selector_tails = single_request_tails(&components, maximum_pages)?;
        components.extend(selector_tails);

        components.push(Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(HOST_RUNTIME.bytes, maximum_pages),
            kind: ComponentKind::Allowance(Allowance {
                location: Location::HOST,
                bytes: HOST_RUNTIME.bytes,
                lifetime: Lifetime::RESIDENT,
                source: HOST_RUNTIME.evidence.into(),
                assumed: true,
            }),
        });

        for gpu in 0..gpus {
            let location = Location::coordinator(gpu as u8);
            let peak = startup_peak_live_streams();
            let slab = cuda_stream_slab_bytes(peak)?;
            components.push(Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(slab, maximum_pages),
                kind: ComponentKind::PhysicalAllowance(Allowance {
                    location,
                    bytes: slab,
                    lifetime: Lifetime::RESIDENT,
                    assumed: false,
                    source: format!(
                        "ergo/driver-stream-slabs/gpu{gpu} ({peak} peak live streams)"
                    ),
                }),
            });

            let rank_layers = layouts.iter().map(|ranks| &ranks[gpu]).collect::<Vec<_>>();
            if (gpu + 1 == gpus && global.head.is_some())
                || rank_layers.iter().any(|layer| !layer.core.is_empty())
            {
                components.push(cuteafd_loader_placement::shared::dense_read::trellis_device_staging(
                    gpu as u8,
                    maximum_pages,
                ));
            }
            let mount = crate::families::ergo::weight_layout::rank_mount_load(
                layouts
                    .iter()
                    .flat_map(|ranks| ranks[gpu].native.values())
                    .chain((gpu + 1 == gpus).then_some(global.head_native.as_ref()).flatten()),
                target_mount,
            )
            .map_err(anyhow_refusal)?;
            for owner in mount.allocations(&format!("ergo.native.load.{gpu}")) {
                let bytes = ByteCurve::fixed(owner.bytes, maximum_pages);
                components.push(Component::allocation(owner, bytes, false, maximum_pages));
            }

            // One ring backing per rank (`prefix.rs` RankCache::allocate).
            components.extend(device_buffer(
                format!("ergo.rings.{gpu}"),
                location,
                rings,
                Lifetime::RESIDENT,
                Category::Kv,
                &format!(
                    "sliding rings, {slots} sequences x {} layers",
                    cfg.sliding_layers()
                ),
                maximum_pages,
            )?);
            if let cuteafd_core::GqaRowServingLayout::Fp8 = sliding_format {
                let payload = cuteafd_core::GqaRowKvLayout::Fp8
                    .payload_bytes(cfg.kv_heads / gpus, cfg.head_dim) as u64;
                let rank_record = cache.sliding_record_bytes;
                let rows = (cfg.sliding_layers() as u64)
                    .checked_mul(ring_rows(cfg).map_err(anyhow_refusal)?)
                    .and_then(|layers_rows| layers_rows.checked_mul(slots))
                    .ok_or(Refusal::Overflow("Ergo sliding ring rows"))?;
                let total_bytes = rows
                    .checked_mul(rank_record)
                    .and_then(|bytes| bytes.checked_sub(payload))
                    .ok_or(Refusal::Overflow("Ergo sliding ring scale plane"))?;
                components.push(scale_alias(
                    format!("ergo.rings.{gpu}.scales"),
                    format!("ergo.rings.{gpu}"),
                    location,
                    Lifetime::RESIDENT,
                    payload,
                    rank_record,
                    cfg.kv_heads / gpus,
                    ByteCurve::fixed(total_bytes, maximum_pages),
                    ByteCurve::fixed(rows, maximum_pages),
                    maximum_pages,
                ));
            }
            components.extend(prefix_state_components(&state, gpu as u8, mark_slots, maximum_pages)?);
            components.extend(device_buffer(
                format!("ergo.lane_planes.{gpu}"),
                location,
                lane,
                Lifetime::RESIDENT,
                Category::Workspace,
                "Ergo lane planes",
                maximum_pages,
            )?);
            components.extend(buffer(
                format!("ergo.attention_scratch.{gpu}"),
                location,
                attention_scratch,
                Lifetime::RESIDENT,
                Category::Workspace,
                "Ergo attention scratch",
                maximum_pages,
            ));
            components.extend(device_buffer(
                format!("ergo.step_tables.{gpu}"),
                location,
                tables,
                Lifetime::RESIDENT,
                Category::Workspace,
                "Ergo step metadata",
                maximum_pages,
            )?);
            components.extend(buffer(
                format!("ergo.host.step_upload.{gpu}"),
                Location::PINNED,
                step_upload_bytes,
                Lifetime::RESIDENT,
                Category::Staging,
                "Ergo ordered step metadata staging",
                maximum_pages,
            ));
            if gpu == 0 {
                components.extend(buffer(
                    "ergo.host.token_upload.0".into(), Location::PINNED,
                    (unit_rows * 4) as u64, Lifetime::RESIDENT, Category::Staging,
                    "Ergo ordered token IDs upload", maximum_pages,
                ));
            }
            if let Some(scratch) = &projections[gpu].scratch {
                let bytes = scratch.bytes().map_err(anyhow_refusal)? as u64;
                components.extend(buffer(
                    format!("ergo.projections.{gpu}"),
                    location,
                    bytes,
                    Lifetime::RESIDENT,
                    Category::Workspace,
                    "Ergo EXL3 core projection scratch",
                    maximum_pages,
                ));
                // One request per storage owner (`dense_trellis.rs` allocate).
                let requests = scratch.storage().map_err(anyhow_refusal)?
                    .owners.values().map(|&b| b as u64).collect();
                components.extend(request_list_tail(&format!("ergo.projections.{gpu}"), location,
                    Lifetime::RESIDENT, requests, maximum_pages)?);
            }
            if let Some(owner) = projections[gpu].prefill() {
                for (name, bytes) in owner.slot(None).map_err(anyhow_refusal)?.owners {
                    components.extend(device_buffer(
                        format!("ergo.projections.{gpu}.{name}"), location, bytes as u64,
                        Lifetime::RESIDENT, Category::Workspace, "Ergo MUL1 target prefill", maximum_pages,
                    )?);
                }
            }
            let native = &projections[gpu].native_programs;
            if native.fp8_scratch_bytes > 0 {
                let group = if native.resolution
                    == cuteafd_loader_placement::placement::planner::native_attention::NativeResolution::Assumed
                {
                    "Ergo native FP8 projection scratch (assumed; program manifest absent)"
                } else {
                    "Ergo native FP8 projection scratch"
                };
                let owner = Allocation::buffer(
                    format!("ergo.native.scratch.{gpu}"),
                    location,
                    native.fp8_scratch_bytes,
                    Lifetime::RESIDENT,
                    Category::Workspace,
                    group,
                );
                components.push(Component::allocation(
                    owner,
                    ByteCurve::fixed(native.fp8_scratch_bytes, maximum_pages),
                    false,
                    maximum_pages,
                ));
                components.extend(request_list_tail(&format!("ergo.native.scratch.{gpu}"), location,
                    Lifetime::RESIDENT, vec![native.fp8_scratch_bytes], maximum_pages)?);
            }
            if let Some(exchange) = exchange {
                components.extend(buffer(
                    format!("ergo.tp2_exchange.{gpu}"),
                    location,
                    exchange,
                    Lifetime::RESIDENT,
                    Category::Transport,
                    "Ergo TP2 exchange slots",
                    maximum_pages,
                ));
                components.extend(request_list_tail(&format!("ergo.tp2_exchange.{gpu}"), location,
                    Lifetime::RESIDENT, tp2_exchange_requests(cfg, unit_rows)?, maximum_pages)?);
            }
            components.extend(buffer(
                format!("ergo.rope.{gpu}"),
                location,
                rope.allocation_bytes().map_err(anyhow_refusal)?,
                Lifetime::RESIDENT,
                Category::Workspace,
                "Ergo RoPE tables",
                maximum_pages,
            ));
            // Separate F32 cos and sin planes (`families/ergo/serve.rs` RoPE upload).
            let plane = rope.plane_bytes().map_err(anyhow_refusal)?;
            let rope_requests = vec![plane, plane];
            components.extend(request_list_tail(&format!("ergo.rope.{gpu}"), location,
                Lifetime::RESIDENT, rope_requests, maximum_pages)?);
            // One packed record pool per rank holds every full layer
            // (`prefix.rs` RankCache::allocate): one request per page count.
            let stride = cache.geometry.ranks[gpu].persistent_unit_bytes;
            let full_layers = cfg.attention.iter().filter(|kind| **kind == ErgoAttention::Full).count() as u64;
            if full_layers > 0 {
                // Check physical pages. Token counts alone omit BMS block headers.
                if full_layers.checked_mul(cache.page_bytes as u64) != Some(stride) {
                    return Err(invalid("packed full-layer KV page differs from the cache layout"));
                }
                let id = format!("ergo.kv.{gpu}");
                let curve = kv_pool_curve(stride, maximum_pages)?;
                let mut pool = Component::allocation(
                    Allocation::buffer(
                        id.clone(),
                        location,
                        stride,
                        Lifetime::TARGET,
                        Category::Kv,
                        format!("packed full-layer KV pool ({full_layers} layers, paged K+V records)"),
                    ),
                    curve.clone(),
                    false,
                    maximum_pages,
                );
                pool.byte_extent(curve)?;
                components.push(pool);
                if let cuteafd_core::GqaRowServingLayout::Fp8 = full_format {
                    let records = full_layers.checked_mul(PAGE_ROWS)
                        .ok_or(Refusal::Overflow("Ergo full-layer KV"))?;
                    let payload = cuteafd_core::GqaRowKvLayout::Fp8
                        .payload_bytes(cfg.kv_heads / gpus, cfg.head_dim) as u64;
                    // Records are contiguous at one stride across the layer-major
                    // pool, so one strided scale plane covers every full layer.
                    components.push(scale_alias(
                        format!("ergo.kv.{gpu}.scales"),
                        id,
                        location,
                        Lifetime::TARGET,
                        payload,
                        cache.record_bytes,
                        cfg.kv_heads / gpus,
                        ByteCurve::linear(stride - payload, stride, maximum_pages),
                        ByteCurve::linear(records, records, maximum_pages),
                        maximum_pages,
                    ));
                }
            }
        }
        components.extend(device_buffer(
            "ergo.head_logits".into(),
            Location::coordinator(head_gpu),
            (stored + trimmed) as u64,
            Lifetime::RESIDENT,
            Category::Workspace,
            "Ergo head logits",
            maximum_pages,
        )?);
        if let Some(draft) = &draft {
            if draft.home != head_gpu {
                return Err(invalid("Ergo drafter must live on the head rank"));
            }
            components.extend(draft_components(draft, maximum_pages)?);
        }
        for (index, demand) in fixed.iter().enumerate() {
            if demand.bytes == 0 {
                continue;
            }
            components.extend(weights(
                format!("ergo.fixed.{index}"),
                Location::coordinator(demand.gpu),
                demand.bytes,
                demand.resident_weights.0,
                demand.category,
                &demand.group,
                maximum_pages,
            )?);
        }

        let mut cases = vec![Case {
            when: vec![],
            value: components,
        }];
        // Combine tables live with the Spark home's exchange; GPU 0 keeps its
        // own for onboarded TP partials when the Spark home is GPU 1.
        for &home in &intake_homes {
            let mut value = Vec::new();
            for (gpu, id, upload) in std::iter::once((home, "ergo.combine", "ergo.host.combine_upload"))
                .chain((home != 0).then_some((0, "ergo.combine.local", "ergo.host.combine_upload.local")))
            {
                value.extend(device_buffer(
                    id.into(),
                    Location::coordinator(gpu),
                    combine,
                    Lifetime::RESIDENT,
                    Category::Workspace,
                    "Ergo Spark combine tables",
                    maximum_pages,
                )?);
                value.extend(buffer(
                    upload.into(),
                    Location::PINNED,
                    combine_upload_bytes,
                    Lifetime::RESIDENT,
                    Category::Staging,
                    "Ergo ordered combine table staging",
                    maximum_pages,
                ));
            }
            cases.push(Case { when: intake_when(home), value });
        }

        // Embedding home variants: GPU 0 resident vs F32 HostPinned (+ GPU 0 H2D lookup staging),
        // each with the expert output norms of its Spark home's layouts.
        for (&home, (&intake, layouts)) in embedding_homes.iter()
            .flat_map(|home| intake_homes.iter().zip(&layouts_by_home).map(move |intake| (home, intake)))
        {
            let mut value = Vec::new();
            for gpu in 0..gpus {
                let rank_layers = layouts.iter().map(|ranks| &ranks[gpu]).collect::<Vec<_>>();
                let arena = crate::families::ergo::weight_layout::coordinator_arena(
                    gpu,
                    gpus,
                    &global,
                    &rank_layers,
                    home,
                )
                .map_err(anyhow_refusal)?;
                value.extend(weight_arena_components(
                    &arena,
                    Location::coordinator(gpu as u8),
                    Lifetime::RESIDENT,
                    maximum_pages,
                    cuteafd_core::memory_layout::MemoryKind::Weights,
                )?);
            }
            if home == EmbeddingHome::HostPinned {
                value.extend(buffer(
                    "ergo.host.embedding".into(),
                    Location::PINNED,
                    global.embedding as u64,
                    Lifetime::RESIDENT,
                    Category::Embedding,
                    "Ergo F32 host-pinned token embedding",
                    maximum_pages,
                ));
                value.extend(buffer(
                    "ergo.embedding_staging.0".into(),
                    Location::coordinator(0),
                    (unit_rows * cfg.hidden * 4) as u64,
                    Lifetime::RESIDENT,
                    Category::Staging,
                    "Ergo F32 embedding H2D lookup staging",
                    maximum_pages,
                ));
            }
            cases.push(Case {
                when: [vec![When::Embedding(home)], intake_when(intake)].concat(),
                value,
            });
        }

        // Spark inventory + coordinator expert arena cases per onboard count `0..=routed_count`.
        let is_exl3 = catalog.exl3().is_some();
        let partial_base = if pair {
            [tp2_partial_bytes(cfg, unit_rows) as u64; 2]
        } else {
            [local_partial_bytes(cfg, unit_rows) as u64, 0]
        };
        let workspace_base = if pair {
            [local.workspace(); 2]
        } else {
            [local.workspace(), 0]
        };
        let workspace_assumed = local.is_unknown();
        let working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: (first_routed..cfg.layers).collect(),
            spark_ranks,
            prefill_lanes: LANES,
        };
        let (endpoint, spark_rings) =
            spark_endpoint(cfg, prefill, partial_replies, decode_rows_usize)
                .map_err(anyhow_refusal)?;
        let spark_bytes = budgets
            .iter()
            .find(|budget| {
                budget
                    .locations
                    .iter()
                    .any(|location| matches!(location.device, Device::Spark(0)))
            })
            .map_or(0, |budget| budget.physical_bytes);
        let spark_budget = if spark_ranks == 0 {
            SparkBudgetInventory {
                load_owners: Vec::new(), rank_budgets: Vec::new(),
                layers: working.spark_layers.clone(),
                resident: vec![],
                overhead: vec![],
                budget: 0,
            }
        } else {
            let reserve = spark_reserve_bytes_for_rows(
                is_exl3,
                spark_ranks,
                prefill.waves,
                prefill.unit_rows,
                decode_rows,
            )
            .map_err(anyhow_refusal)?;
            if is_exl3 {
                SparkBudgetInventory::exl3(
                    catalog,
                    &working,
                    &[endpoint],
                    spark_rings,
                    spark_bytes,
                    reserve,
                )
                .map_err(anyhow_refusal)?
            } else {
                SparkBudgetInventory::mxfp4(
                    catalog,
                    &working,
                    &[endpoint],
                    spark_rings,
                    spark_bytes,
                    reserve,
                )
                .map_err(anyhow_refusal)?
            }
        };

        let mut peaks = vec![[0u64; 2]; routed_count + 1];
        let mut graph_policies = Vec::new();
        let max_case_count = if local.is_unavailable() {
            0
        } else {
            routed_count
        };
        let mut sum = [0u64; 2];
        let mut mx_load_host = 0u64;
        let mut exl3_load_pinned = 0u64;
        let mut exl3_load_host = 0u64;
        let mut exl3_pack = [0u64; 2];
        for count in 0..=max_case_count {
            if count > 0 {
                let layer = first_routed + count - 1;
                for gpu in 0..gpus {
                    let bytes = coordinator_expert_cost(catalog, layer, gpus, gpu)?;
                    sum[gpu] = sum[gpu]
                        .checked_add(bytes)
                        .ok_or(Refusal::Overflow("Ergo expert arena"))?;
                    if let Some(fp8)=catalog.fp8() {
                        let tensors=fp8.for_coordinator();
                        let load=tensors.layer_load(layer,gpus,gpu,tensors.exact_slicing(gpus))
                            .map_err(anyhow_refusal)?;
                        mx_load_host=mx_load_host.max(load.host as u64);
                    } else if let Some(exl3)=catalog.exl3() {
                        let plan=exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer),gpus,gpu)
                            .map_err(anyhow_refusal)?;
                        let (device,pinned,host)=super::local_exl3_load_bytes(catalog,&plan)
                            .map_err(anyhow_refusal)?;
                        exl3_pack[gpu]=exl3_pack[gpu].max(device as u64);
                        exl3_load_pinned=exl3_load_pinned.max(pinned as u64);
                        exl3_load_host=exl3_load_host.max(host as u64);
                    }
                }
            }
            let policies = crate::serving_capacity::ergo_graphs::reserve_policies(gpus, decode_graphs, decode_rows as usize)
                .map_err(|error| anyhow_refusal(error.into()))?;
            let mut expert_components = Vec::new();
            for (gpu, &graph) in policies.iter().enumerate() {
                expert_components.push(Component {
                    activation: Activation::always(),
                    bytes: ByteCurve::fixed(graph.bytes, maximum_pages),
                    kind: ComponentKind::Allowance(Allowance {
                        location: Location::coordinator(gpu as u8),
                        bytes: graph.bytes,
                        lifetime: Lifetime::RESIDENT,
                        assumed: decode_graphs && graph.base_source != "user override" && graph.growth_headroom.is_none(),
                        source: cuteafd_loader_placement::placement::graph_reserve::source(&format!(
                            "ergo.graphs.{gpu}{}",if decode_graphs && graph.base_source!="user override" && graph.growth_headroom.is_none() {
                                " (provisional planning envelope)"}else{""}
                        )),
                    }),
                });
                let expert_arena = if count == 0 {
                    0
                } else {
                    sum[gpu]
                };
                let workspace_bytes = if count == 0 { 0 } else { workspace_base[gpu] };
                let partial = if count == 0 { 0 } else {
                    partial_base[gpu] + if pair {
                        let base = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                            6,
                            unit_rows * cfg.hidden * 4,
                            cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
                        )
                        .map_err(anyhow_refusal)?;
                        let full = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                            10,
                            unit_rows * cfg.hidden * cfg.topk * 2,
                            cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
                        )
                        .map_err(anyhow_refusal)?;
                        (full.control_bytes + full.progress_bytes - base.control_bytes - base.progress_bytes) as u64
                    } else {0}
                };
                peaks[count][gpu] = expert_arena.checked_add(workspace_bytes)
                    .and_then(|bytes|bytes.checked_add(partial))
                    .ok_or(Refusal::Overflow("Ergo expert arena and local partials"))?;
                expert_components.extend(buffer(format!("ergo.local_partials.{gpu}.{count}"),Location::coordinator(gpu as u8),
                    partial, Lifetime::RESIDENT, Category::Transport,"Ergo local routed partial storage",maximum_pages));
                if partial > 0 {
                    // `local.rs` partials plus, under TP2, the two partial and
                    // two route-ID peer slots (`execution.rs` sizes); the rest is
                    // the shared peer control growth, below one MiB.
                    let slot = local_partial_bytes(cfg, unit_rows) as u64;
                    let mut requests = vec![slot];
                    if pair {
                        use crate::families::ergo::tp2::Channel;
                        let route = (unit_rows * Channel::RouteIds.row_bytes(cfg.hidden, cfg.topk)) as u64;
                        requests.extend([slot, slot, route, route]);
                    }
                    let listed = requests.iter().sum::<u64>();
                    let extra = partial.checked_sub(listed)
                        .ok_or_else(|| invalid("local partial requests exceed their owner"))?;
                    if extra > 0 {
                        requests.push(extra);
                    }
                    expert_components.extend(request_list_tail(&format!("ergo.local_partials.{gpu}.{count}"),
                        Location::coordinator(gpu as u8), Lifetime::RESIDENT, requests, maximum_pages)?);
                }
                let end = first_routed + count;
                let group = if pair {
                    format!("TP2 expert layer halves {first_routed}..{end}")
                } else {
                    format!("resident routed layers {first_routed}..{end}")
                };
                expert_components.extend(weights(
                    format!("ergo.experts.{gpu}.{count}"),
                    Location::coordinator(gpu as u8),
                    expert_arena,
                    sum[gpu],
                    Category::Experts,
                    &group,
                    maximum_pages,
                )?);
                // One local expert arena per rank (`local.rs` weight_layout::arena).
                expert_components.extend(request_list_tail(&format!("ergo.experts.{gpu}.{count}"),
                    Location::coordinator(gpu as u8), Lifetime::RESIDENT, vec![expert_arena], maximum_pages)?);
                if count>0 && exl3_pack[gpu]>0 {
                    let load = Lifetime {first:Phase::Load,last:Phase::Load};
                    // One transient load allocation (`shared/experts/exl3.rs`).
                    expert_components.extend(device_buffer(format!("ergo.local_mount.pack.{gpu}.{count}"),
                        Location::coordinator(gpu as u8),exl3_pack[gpu],load,Category::Staging,
                        "Ergo native packed-unit permutation scratch",maximum_pages)?);
                }
                if workspace_bytes > 0 {
                    let owner = Allocation::buffer(
                        format!("ergo.experts.workspace.{gpu}.{count}"),
                        Location::coordinator(gpu as u8),
                        workspace_bytes,
                        Lifetime::RESIDENT,
                        Category::Workspace,
                        if workspace_assumed {
                            "Ergo coordinator expert workspace (conservative estimate; PROGRAMS.json absent)"
                        } else {
                            "Ergo coordinator expert workspace"
                        },
                    );
                    expert_components.push(Component::allocation(
                        owner,
                        ByteCurve::fixed(workspace_bytes, maximum_pages),
                        false,
                        maximum_pages,
                    ));
                    // MXFP4 allocates a row identity map and its kernel scratch
                    // (`local.rs`); grouped EXL3 allocates one workspace.
                    let identity = ((unit_rows * 4).max(256)) as u64;
                    let requests = if is_exl3 || workspace_bytes <= identity {
                        vec![workspace_bytes]
                    } else {
                        vec![identity, workspace_bytes - identity]
                    };
                    expert_components.extend(request_list_tail(&format!("ergo.experts.workspace.{gpu}.{count}"),
                        Location::coordinator(gpu as u8), Lifetime::RESIDENT, requests, maximum_pages)?);
                }
            }
            // Ranks and layer projections mount one at a time via the shared
            // Fp8Layer loader. Reader staging + whole packed projection have
            // one simultaneous maximum; the native library has one bounded
            // synchronous upload window, sealed before readiness.
            if count>0 && (mx_load_host>0 || exl3_load_host>0) {
                let load = Lifetime {first:Phase::Load,last:Phase::Load};
                expert_components.extend(buffer(format!("ergo.local_mount.host.{count}"),Location::HOST,
                    mx_load_host.max(exl3_load_host),load,Category::Staging,"Ergo sequential local packed projection mount",maximum_pages));
                if exl3_load_pinned>0 {
                    expert_components.extend(buffer(format!("ergo.local_mount.pinned.{count}"), Location::PINNED,
                        exl3_load_pinned,load,Category::Staging,"Ergo double-bank EXL3 mount readers",maximum_pages));
                }
                expert_components.extend(buffer(format!("ergo.local_mount.upload.{count}"),Location::PINNED,
                    cuteafd_ffi::SYNC_H2D_CHUNK_BYTES as u64,load,Category::Staging,"Ergo bounded shared sync upload",maximum_pages));
            }
            for (home, transport) in transports.iter().filter(|_| count < routed_count) {
                // Each Spark intake rank plane is one coordinator request.
                let link = transport.components(maximum_pages)?;
                let tails = single_request_tails(&link, maximum_pages)?;
                let mut value: Vec<Component> = link.into_iter().chain(tails).collect();
                // The gathered directions land beside the intake planes the ref-combine reads.
                if let Some(owners) = &reply_ref {
                    value.extend(device_buffer(format!("ergo.reply_ref.staging.{home}.{count}"),
                        Location::coordinator(*home), owners.staging().map_err(anyhow_refusal)?, Lifetime::RESIDENT,
                        Category::Staging, ReplyRefOwners::STAGING, maximum_pages)?);
                }
                cases.push(Case {
                    when: [vec![When::Onboard(count)], intake_when(*home)].concat(),
                    value,
                });
            }
            let spark_layers = (routed_count - count) as u64;
            if let Some(owners) = reply_ref.as_ref().filter(|_| count < routed_count) {
                expert_components.extend(buffer(format!("ergo.reply_ref.q_host.{count}"), Location::PINNED,
                    owners.q_host(spark_layers).map_err(anyhow_refusal)?, Lifetime::RESIDENT, Category::Staging,
                    ReplyRefOwners::Q_HOST, maximum_pages));
            }
            for rank in 0..spark_ranks {
                let location = Location {
                    device: Device::Spark(rank as u8),
                    domain: Domain::Managed,
                };
                if let Some(costs) = spark_budget
                    .resident
                    .get(rank)
                    .and_then(|costs| costs.get(count..))
                {
                    expert_components.extend(buffer(
                        format!("ergo.spark.experts.{rank}.{count}"),
                        location,
                        costs.iter().sum::<u64>(),
                        Lifetime::RESIDENT,
                        Category::Experts,
                        "routed experts (intermediate slices)",
                        maximum_pages,
                    ));
                }
                if count < routed_count {
                    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
                        .ok_or(Refusal::Overflow("Ergo Spark reserve"))?;
                    let owners = spark_budget
                        .overhead
                        .get(rank)
                        .copied()
                        .unwrap_or(0)
                        .checked_sub(runtime)
                        .ok_or(Refusal::Overflow("Ergo Spark owner decomposition"))?;
                    expert_components.extend(buffer(
                        format!("ergo.spark.io.{rank}.{count}"),
                        location,
                        owners,
                        Lifetime::RESIDENT,
                        Category::Workspace,
                        "Spark I/O and execution owners",
                        maximum_pages,
                    ));
                    expert_components.extend(buffer(
                        format!("ergo.spark.startup.{rank}.{count}"),
                        location,
                        runtime,
                        Lifetime::RESIDENT,
                        Category::Runtime,
                        cuteafd_core::memory_layout::spark_runtime_reserve_group(),
                        maximum_pages,
                    ));
                    if let Some(owners) = &reply_ref {
                        let load = Lifetime { first: Phase::Load, last: Phase::Load };
                        for (owner, bytes, lifetime, category) in [
                            (ReplyRefOwners::Q, owners.q(spark_layers), Lifetime::RESIDENT, Category::Workspace),
                            (ReplyRefOwners::ARENA, owners.arena(spark_layers), load, Category::Transport),
                            (ReplyRefOwners::MEAN_SLICE, owners.mean_slice(spark_layers), load, Category::Staging),
                        ] {
                            let name = owner.replace(['/', '-'], "_");
                            expert_components.extend(buffer(format!("ergo.spark.{name}.{rank}.{count}"), location,
                                bytes.map_err(anyhow_refusal)?, lifetime, category, owner, maximum_pages));
                        }
                    }
                    let resident = spark_budget.resident[rank][count..].iter().sum();
                    if resident != 0 {
                        expert_components.push(Component {
                            activation: Activation::always(),
                            bytes: ByteCurve::fixed(resident, maximum_pages),
                            kind: ComponentKind::DriverPageTables {
                                model: DriverPageTableModel::Sm121Arena,
                                location,
                                lifetime: Lifetime::RESIDENT,
                                backing: format!("ergo.spark.experts.{rank}.{count}"),
                            },
                        });
                    }
                }
            }
            cases.push(Case {
                when: vec![When::Onboard(count)],
                value: expert_components,
            });
            graph_policies.push(policies);
        }

        cases.extend(pooled_small_request_cases(&cases, maximum_pages)?);

        let recipe = ErgoRecipe {
            cfg,
            first_routed,
            routed_count,
            context,
            gpus,
            maximum_pages,
            prefill: PrefillShape {
                rows: prefill.unit_rows,
                waves: prefill.waves,
            },
            attention,
            spark_ranks,
            unavailable_spark_world,
            embedding_homes,
            intake_homes,
            partial_replies,
            cases,
            peaks,
            local: local.clone(),
        };
        Ok(PreparedErgo {
            pool,
            cache,
            recipe,
            graph_policies,
            budgets,
            local,
            layouts: layouts_by_home,
            global,
            projections,
            spark_budget,
            host: host_quotas,
        })
    }
}

struct Domains<'a> {
    onboard_counts: &'a [usize],
    embedding_homes: &'a [EmbeddingHome],
    /// The intake home variable and its domain, when the contract offers a choice.
    intake: Option<(usize, &'a [u8])>,
}

impl Domains<'_> {
    fn activation(
        &self,
        when: &[When],
        onboard: usize,
        embedding: usize,
    ) -> Result<Activation, Refusal> {
        let mut domains =
            std::collections::BTreeMap::<usize, std::collections::BTreeSet<usize>>::new();
        for condition in when {
            let (variable, options): (usize, Vec<usize>) = match condition {
                When::Onboard(count) => {
                    let option = self
                        .onboard_counts
                        .iter()
                        .position(|c| c == count)
                        .ok_or_else(|| invalid("onboarding condition outside the routed domain"))?;
                    (onboard, vec![option])
                }
                When::Embedding(home) => {
                    let option = self
                        .embedding_homes
                        .iter()
                        .position(|h| h == home)
                        .ok_or_else(|| invalid("embedding condition outside domain"))?;
                    (embedding, vec![option])
                }
                When::IntakeHome(home) => {
                    let (variable, homes) = self
                        .intake
                        .ok_or_else(|| invalid("intake home condition without a home domain"))?;
                    let option = homes
                        .iter()
                        .position(|h| h == home)
                        .ok_or_else(|| invalid("intake home condition outside domain"))?;
                    (variable, vec![option])
                }
            };
            match domains.get_mut(&variable) {
                Some(existing) => {
                    existing.retain(|option| options.contains(option));
                    if existing.is_empty() {
                        return Err(invalid("contradictory component conditions"));
                    }
                }
                None => {
                    domains.insert(variable, options.into_iter().collect());
                }
            }
        }
        let mut clauses = vec![vec![]];
        for (variable, options) in domains {
            clauses = clauses
                .into_iter()
                .flat_map(|clause| {
                    options.iter().map(move |&option| {
                        let mut clause = clause.clone();
                        clause.push(Choice { variable, option });
                        clause
                    })
                })
                .collect();
        }
        Ok(Activation { clauses })
    }
}

impl ErgoRecipe<'_> {
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<(Placement, SparkWorkingSet), Refusal> {
        if solved.decisions.attention != self.attention {
            return Err(invalid("resolved layer modes differ from the contract"));
        }
        let local: Vec<usize> = solved
            .decisions
            .onboard_layers
            .iter()
            .flatten()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let count = local.len();
        if count > self.routed_count
            || local
                .iter()
                .copied()
                .ne(self.first_routed..self.first_routed + count)
        {
            return Err(invalid(
                "resolved onboarding is not the declared ordered routed prefix",
            ));
        }
        let peak = *self
            .peaks
            .get(count)
            .ok_or_else(|| invalid("resolved count outside the peaks"))?;
        let pair = self.gpus == 2;
        let assignments = (0..self.cfg.layers)
            .map(|layer| {
                let experts = if layer < self.first_routed {
                    ExpertHome::Dense
                } else if layer >= self.first_routed + count {
                    ExpertHome::Spark
                } else if pair {
                    ExpertHome::RtxTp2
                } else {
                    ExpertHome::RtxWhole { gpu: 0 }
                };
                LayerAssignment {
                    mode: self.attention[layer],
                    experts,
                }
            })
            .collect();
        let tp2 = (!local.is_empty() && pair).then(|| Tp2Range {
            first: local[0],
            layers: count,
            peak_bytes: peak,
        });
        let ranges = (0..self.gpus)
            .map(|gpu| {
                if tp2.is_some() || local.is_empty() {
                    ExpertRange {
                        first: 0,
                        layers: 0,
                        peak_bytes: 0,
                    }
                } else {
                    ExpertRange {
                        first: local[0],
                        layers: count,
                        peak_bytes: peak[gpu],
                    }
                }
            })
            .collect();
        let hop_spec = HopSpec {
            storage: HopStorage::ReceiveSlots,
            row_bytes: (self.cfg.hidden as u64)
                .checked_mul(4)
                .ok_or(Refusal::Overflow("Ergo hop rows"))?,
            rows: 0,
            lanes: 0,
            entry_gpu: 0,
            head_gpu: u8::try_from(self.gpus - 1).map_err(|_| Refusal::Overflow("Ergo GPUs"))?,
            terminal: if pair {
                TerminalHome::Replicated
            } else {
                TerminalHome::AttentionOwner
            },
        };
        let residual =
            residual_homes(&self.attention, &hop_spec).map_err(|error| invalid(&error.to_string()))?;
        let hops =
            plan_hops(&self.attention, &hop_spec).map_err(|error| invalid(&error.to_string()))?;
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Heads,
            attention_by_kind: vec![
                (AttentionClass::Gqa, AttentionPlacement::Heads),
                (AttentionClass::Swa, AttentionPlacement::Heads),
            ],
            peer_row_bytes: 0,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers: assignments,
            movables: Vec::new(),
            expert_ranges: ranges,
            residual,
            hops,
            tp2,
            draft_experts: None,
            items: (0..self.gpus)
                .map(|gpu| solved.items(Location::coordinator(gpu as u8)))
                .collect::<Result<_, _>>()?,
        };
        ERGO.check(&placement)
            .map_err(|error| invalid(&error.to_string()))?;
        self.local.check(&placement).map_err(anyhow_refusal)?;
        let working = SparkWorkingSet {
            rtx_layers: local,
            spark_layers: (self.first_routed + count..self.cfg.layers).collect(),
            spark_ranks: if count == self.routed_count {
                0
            } else {
                self.spark_ranks
            },
            prefill_lanes: LANES,
        };
        Ok((placement, working))
    }
}

impl ErgoRecipe<'_> {
    /// Directly refused executor pins are distinct from failed fallback fits.
    /// Keep this typed result separate from the later solver error instead of
    /// inspecting the human-readable diagnostic (which can change independently).
    fn check_executor_availability(&self, request: &Request) -> Result<(), Refusal> {
        let missing_package = self.local.is_unavailable();
        if let Some(reason) = &self.unavailable_spark_world {
            if missing_package || matches!(request.onboard, Pin::Exact(n) if n < self.routed_count as u64) {
                return Err(invalid(reason));
            }
        }
        if let Some(reason) = self.local.refusal_message() {
            if self.spark_ranks == 0 {
                return Err(invalid(&format!(
                    "{reason}; all-local placement requires a valid installed coordinator package"
                )));
            }
            if let Pin::Exact(n) = request.onboard {
                if n > 0 {
                    return Err(invalid(&format!(
                        "{reason}; an explicit {n} RTX expert layers was requested"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Called only after the executor availability gate.
    fn prepare_available(&self, request: &Request) -> Result<Contract, Refusal> {
        let missing_package = self.local.is_unavailable();
        if !(1..=2).contains(&self.gpus)
            || self.cfg.layers == 0
            || self.routed_count == 0
            || self.context == 0
            || request.context.maximum != self.context
            || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX
            || self.prefill.rows == 0
            || self.prefill.waves == 0
            || self.attention.len() != self.cfg.layers
            || self.spark_ranks > 8
            || self.embedding_homes.is_empty()
            || self.intake_homes.is_empty()
            || self.peaks.len() != self.routed_count + 1
        {
            return Err(invalid("invalid extent or empty domain"));
        }
        if self.attention.iter().any(|mode| match mode {
            LayerMode::HeadSplit => self.gpus != 2,
            LayerMode::Whole { gpu, .. } => usize::from(*gpu) >= self.gpus,
            _ => true,
        }) {
            return Err(invalid("layer mode outside the Ergo executor"));
        }
        let mut contract = Contract {
            resident_weight_limit: request.resident_weight_limit,
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: Some(self.partial_replies.formats()),
            page_rows: PAGE_ROWS,
            pool_page_multiple: 1,
            maximum_pages: self.maximum_pages,
            gpus: self.gpus,
            variables: self
                .attention
                .iter()
                .enumerate()
                .map(|(layer, &mode)| Variable::Attention {
                    layer,
                    values: vec![mode],
                })
                .collect(),
            requires: vec![],
            components: vec![],
        };
        contract
            .variables
            .push(Variable::Prefill(vec![self.prefill]));
        contract.variables.push(Variable::Lanes(vec![LANES]));
        let embedding = contract.variables.len();
        contract
            .variables
            .push(Variable::Embedding(self.embedding_homes.clone()));
        let onboard = contract.variables.len();
        let onboard_counts: Vec<usize> = if missing_package {
            vec![0]
        } else {
            (0..=self.routed_count).collect()
        };
        contract.variables.push(Variable::Onboard {
            layers: (self.first_routed..self.cfg.layers).collect(),
            destination: (0..self.gpus as u8).collect(),
            counts: onboard_counts.clone(),
        });
        if self.spark_ranks == 0 && !missing_package {
            for option in 0..self.routed_count {
                contract.requires.push(Requires {
                    when: Choice {
                        variable: onboard,
                        option,
                    },
                    any_of: vec![],
                });
            }
        }
        // Every Ergo head (BF16, FP8 or native E4M3) runs its native projection
        // program (`core_ops.rs` logits): no cuBLAS handle, BLAS workspace or
        // vocabulary-head workspace exists to charge.

        let intake = (self.intake_homes.len() > 1).then(|| {
            contract.variables.push(Variable::IntakeHome(self.intake_homes.clone()));
            (contract.variables.len() - 1, self.intake_homes.as_slice())
        });
        let domains = Domains {
            onboard_counts: &onboard_counts,
            embedding_homes: &self.embedding_homes,
            intake,
        };
        for case in &self.cases {
            let activation = domains.activation(&case.when, onboard, embedding)?;
            for mut component in case.value.iter().cloned() {
                if component.activation != Activation::always() {
                    return Err(invalid("subrecipe supplied a private activation"));
                }
                component.activation = activation.clone();
                contract.components.push(component);
            }
        }
        Ok(contract)
    }
}

impl Recipe for ErgoRecipe<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        self.check_executor_availability(request)?;
        self.prepare_available(request)
    }
}

fn solve_sampled(
    request: Request,
    mut budgets: Vec<Budget>,
    recipe: &ErgoRecipe<'_>,
    pool: &PoolPolicy,
) -> Result<ResolvedPlan, Refusal> {
    let mut contract = recipe.prepare_available(&request)?;
    cuteafd_loader_placement::placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "Ergo")?;
    struct Prepared(Contract);
    impl Recipe for Prepared {
        fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
            Ok(self.0.clone())
        }
    }
    solve_prepared(request, budgets, &Prepared(contract), pool)
}

impl PreparedErgo<'_> {
    pub fn admit(self, request: Request) -> Result<AdmittedErgo, Refusal> {
        let maximum_pool_tokens = self.pool.maximum_tokens();
        if maximum_pool_tokens < request.context.required() {
            return Err(Refusal::PoolBelowContext {
                tokens: maximum_pool_tokens,
                context: request.context.required(),
            });
        }
        let PreparedErgo {
            pool,
            cache,
            recipe,
            graph_policies,
            budgets,
            local,
            layouts,
            global,
            projections,
            spark_budget,
            host,
        } = self;
        let started = std::time::Instant::now();
        // Report an unsupported explicit selection directly. Any later error
        // belongs to the admitted topology's fallback attempt.
        recipe.check_executor_availability(&request)?;
        let solved = match solve_sampled(request, budgets, &recipe, &pool) {
            Ok(solved) => solved,
            Err(error) => {
                if let Some(reason) = &recipe.unavailable_spark_world {
                    return Err(invalid(&format!("{reason}; all-local fallback refused: {error}")));
                }
                if let Some(reason) = local.refusal_message() {
                    return Err(invalid(&format!(
                        "{reason}; all-Spark fallback refused: {error}"
                    )));
                }
                return Err(error);
            }
        };
        let solve_us = started.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
        let (placement, spark) = recipe.execution(&solved)?;
        let embedding = solved.decisions.embedding.unwrap_or(EmbeddingHome::Device(0));
        let intake_home = solved.decisions.intake_home.unwrap_or(0);
        let layouts = recipe.intake_homes.iter().position(|&home| home == intake_home)
            .and_then(|index| layouts.into_iter().nth(index))
            .ok_or_else(|| invalid("resolved intake home outside the contract"))?;
        let graph_policies = graph_policies.get(placement.onboard_layers).cloned()
            .ok_or_else(|| invalid("Ergo admitted graph policy outside the contract"))?;
        Ok(AdmittedErgo {
            cache,
            placement,
            graph_policies,
            spark,
            solved,
            local,
            embedding,
            intake_home,
            layouts,
            global,
            projections,
            spark_budget,
            solve_us,
            host,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::plan::PlanInput;
    use crate::plan::testing;

    /// The omitted selection on MXFP4 experts: i8 prefill, BF16 decode, no reference.
    const MXFP4_DEFAULT_REPLIES: ErgoPhases = ErgoPhases::plain(
        crate::families::ergo::replies::PartialFormat::I8, crate::families::ergo::replies::PartialFormat::Bf16);

    #[test]
    fn bms_golden_checks_physical_pool_and_open_page_marks() -> anyhow::Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(check_bms_golden_capacity)
    }

    fn check_bms_golden_capacity() -> anyhow::Result<()> {
        use crate::families::ergo::cache::ErgoStateLayout;
        use cuteafd_core::GqaRowServingLayout::{I4m, I8I4m, I8};
        use cuteafd_loader_placement::placement::{prepare_pool, PoolFacts, PoolMemory};
        let cfg = ErgoConfig::from_hf(&testing::ergo_config())?;
        let context = 262_144;
        let card = 96 << 30;
        let host = HostInput {
            total: 512 << 30, available: 512 << 30, reserve: 0,
            prefix_bytes: Some(0), prefix_entries: 4, device_sampling: true,
        };
        for format in [I4m, I8I4m] {
            let cache = ErgoCacheLayout::for_bms_writer(&cfg, format, I8, 2, 64)?;
            let state = ErgoStateLayout::new(&cfg, &cache, 2)?;
            let mark = state.mark_bytes()?;
            let policy = |stride, pin, target| {
                let mut facts = PoolFacts::new(serving_context(context, pin), None, PAGE_ROWS);
                facts.target = target;
                facts.memory.push(PoolMemory { available_bytes: card, bytes_per_unit: stride });
                prepare_pool(facts)
            };
            let check = |host, pool, marks| check_bms_capacity(&cache, card, pool, context, host, marks, 7 * mark);
            let stride = cache.geometry.ranks[0].persistent_unit_bytes;
            let rows_only = cfg.full_layers() as u64 * cache.record_bytes * PAGE_ROWS;
            for (pin, target) in [(Some(context), None), (Some(context), Some(3 << 20)), (None, Some(context / 2))] {
                let pool = policy(stride, pin, target)?;
                check(host, pool, 7)?;
                assert!(check(host, pool, 8).is_err());
                assert!(check(host, policy(rows_only, pin, target)?, 7).is_err());
            }
            let pool = policy(stride, Some(context), None)?;
            let auto = HostInput { prefix_bytes: None, ..host };
            check(auto, pool, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS)?;
            assert!(check(auto, pool, 7).is_err());
            // Auto on a 1 GiB host disables the host tier and retains full device-budgeted marks (7), not 2.
            let small_auto = HostInput { total: 1 << 30, available: 900 << 20, prefix_bytes: None, ..host };
            assert_eq!(small_auto.quotas_for_layout(&cfg, context, 2, &cache, 0)?.prefix_bytes, 0);
            check(small_auto, pool, 7)?;
            assert!(check(small_auto, pool, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS).is_err());
            for count in [0, 7] {
                let components = prefix_state_components(&state, 0, count, pool.ceiling_units())?;
                let allocations: Vec<_> = components.iter().filter_map(|c| match &c.kind {
                    ComponentKind::Allocation { template, .. } => Some((template.id.as_str(), template.bytes)),
                    _ => None,
                }).collect();
                let mut expected = vec![("ergo.bms.open_pages.0", 2 * (mark - state.sliding_mark_bytes()?))];
                if count > 0 {
                    expected.push(("ergo.marks.0", count * mark));
                }
                assert_eq!(allocations, expected);
            }
        }
        Ok(())
    }

    /// Planner owners mirror the engine's device allocations: ONE packed
    /// full-layer KV pool and ONE ring backing per rank, each Ergo device owner
    /// tailed once at its real request list, and the weight arenas (already
    /// tailed by `weight_arena_components`) never charged twice.
    #[test]
    fn device_owners_match_runtime_allocations_and_carry_sm120_backing_tails() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        testing::write_ergo_mxfp4_snapshot(dir.path());
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let cp = input.checkpoint();
        let cfg = ErgoConfig::from_hf(&cp.config).unwrap();
        let core = CoreInventory::from_checkpoint(&cfg, cp).unwrap();
        let catalog = input.expert_catalog().unwrap();
        let context = 262_144u64;
        // Decode rows 48 leave sampler planes (32,768 B per row) off a 2 MiB block.
        let prepare_with = |gpus: usize, unit_rows: u64| {
            let cache = crate::families::ergo::cache::ErgoCacheLayout::new(&cfg, gpus).unwrap();
            let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(
                Context::resolve(context, Some(context)), None, PAGE_ROWS);
            pool_facts.memory = cache.geometry.ranks.iter().map(|r| cuteafd_loader_placement::placement::PoolMemory {
                available_bytes: 512 * GIB,
                bytes_per_unit: r.persistent_unit_bytes,
            }).collect();
            let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts).unwrap();
            let mut budgets = (0..gpus as u8).map(|gpu| planned_budget(gpu, 512 * GIB, 512 * GIB,
                cuteafd_loader_placement::placement::reserve::gpu("ergo"),
                cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)
                    .context_bytes)).collect::<Vec<_>>();
            budgets.extend((0..4).map(|rank| spark_budget(rank, 115 * GIB)));
            let prepared = ProductionInput {
                full_format: cache.full_format,
                sliding_format: cache.sliding_format,
                cfg: &cfg,
                core: &core,
                projections: crate::families::ergo::weight_layout::projections_with_manifest(
                    &cfg, &core, gpus, unit_rows as usize, None).unwrap(),
                catalog,
                budgets,
                host: HostInput { total: 512 * GIB, available: 512 * GIB, reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
                    prefix_bytes: Some(0), prefix_entries: 0, device_sampling: true },
                prefill: PrefillPlan { unit_rows, waves: 1, span_rows: unit_rows },
                embedding_homes: vec![EmbeddingHome::Device(0)],
                slots: 16,
                decode_rows: 48,
                mark_slots: 2,
                context,
                pool,
                partial_replies: MXFP4_DEFAULT_REPLIES,
                local: LocalPackage::Installed(134_283_968),
                fixed: Vec::new(),
                decode_graphs: true,
                target_mount: crate::families::ergo::weight_layout::target_mount_load(cp, gpus).unwrap(),
                draft: None,
            }
            .prepare()
            .unwrap();
            (cache, prepared)
        };
        let admit = |prepared: PreparedErgo<'_>, unit_rows: u64| prepared.admit(production_request(
            serving_context(cfg.max_position as u64, Some(context)), None, Onboard::Layers(12),
            PrefillShape { rows: unit_rows, waves: 1 }, Operation::Serving,
            Some(ResidentWeights(512 * GIB)), SparkReplyFormats::default())).unwrap();
        let (cache, prepared) = prepare_with(2, 1024);
        let all = prepared.recipe.cases.iter().flat_map(|case| &case.value).collect::<Vec<_>>();
        let owner = |id: &str| all.iter().find_map(|c| match &c.kind {
            ComponentKind::Allocation { template, .. } if template.id == id => Some((*c, template.clone())),
            _ => None,
        });
        let tails = |backing: &str| all.iter().filter_map(|c| match &c.kind {
            ComponentKind::AllocationGranularity(g) => g.backings.iter()
                .find(|b| b.backing == backing).map(|b| b.requests.clone()),
            _ => None,
        }).collect::<Vec<_>>();
        // A backing is tailed exactly when its real requests leave SM120 slack;
        // block-aligned requests (e.g. 32 MiB TP2 slots) add no tail.
        let expect_tail = |id: &str, requests: Vec<u64>| {
            let slack = independent_backing_slack(requests.iter().copied()).unwrap();
            let listed = tails(id);
            // Zero-slack lists stay only to carry sub-MiB pieces to the pool.
            if slack == 0 && !(requests.len() > 1 && requests.iter().any(|&b| b <= 1 << 20)) {
                assert!(listed.is_empty(), "{id} tailed with zero slack");
            } else {
                assert_eq!(listed, vec![requests], "{id} backing tail");
            }
        };
        let full_layers = cfg.attention.iter().filter(|kind| **kind == ErgoAttention::Full).count() as u64;
        for gpu in 0..2 {
            // ONE packed KV pool, no per-layer KV owners.
            assert!(!all.iter().any(|c| matches!(&c.kind, ComponentKind::Allocation { template, .. }
                if template.id.strip_prefix(&format!("ergo.kv.{gpu}.")).is_some_and(|rest| rest.starts_with(|ch: char| ch.is_ascii_digit())))));
            let (kv, template) = owner(&format!("ergo.kv.{gpu}")).expect("packed KV pool");
            assert!(template.view.is_none());
            let stride = cache.geometry.ranks[gpu].persistent_unit_bytes;
            assert_eq!(stride, full_layers * cache.page_bytes as u64);
            assert_eq!(cache.page_bytes as u64, PAGE_ROWS * cache.record_bytes, "ordinary pages have no header plane");
            for pages in [1u64, 7, 4096] {
                let request = pages * stride;
                let rounded = if request > 1 << 20 { request.next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES) } else { request };
                assert_eq!(kv.bytes.at(pages).unwrap(), rounded, "KV pool at {pages} pages");
            }
            // ONE ring backing, tailed at its single request.
            let (_, rings) = owner(&format!("ergo.rings.{gpu}")).unwrap();
            for id in ["rings", "lane_planes", "step_tables", "marks"] {
                let (_, t) = owner(&format!("ergo.{id}.{gpu}")).unwrap();
                expect_tail(&t.id, vec![t.bytes]);
            }
            assert!(rings.bytes > 1 << 20);
            // Exact multi-request owners: rope cos+sin, TP2 exchange slots.
            let (_, rope) = owner(&format!("ergo.rope.{gpu}")).unwrap();
            for requests in tails(&rope.id) {
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0], requests[1]);
                assert_eq!(requests.iter().sum::<u64>(), rope.bytes);
            }
            let (_, exchange) = owner(&format!("ergo.tp2_exchange.{gpu}")).unwrap();
            let requests = tp2_exchange_requests(&cfg, 1024).unwrap();
            assert_eq!(requests.iter().sum::<u64>(), exchange.bytes, "TP2 exchange requests sum to the owner");
            assert_eq!(requests.iter().filter(|&&b| b > 1 << 20).count(), 6, "six channel receive slots");
            expect_tail(&exchange.id, requests);
        }
        // Every granularity backing is charged once per case: weight arenas keep
        // their own tail from `weight_arena_components`, never a second one here.
        for case in &prepared.recipe.cases {
            let mut seen = std::collections::BTreeSet::new();
            for c in &case.value {
                if let ComponentKind::AllocationGranularity(g) = &c.kind {
                    for b in &g.backings { assert!(seen.insert(b.backing.clone()), "{} charged twice", b.backing); }
                }
            }
        }
        for count in [1usize, 12] {
            for gpu in 0..2 {
                let arena = owner(&format!("ergo.experts.{gpu}.{count}")).unwrap().1;
                expect_tail(&arena.id, vec![arena.bytes]);
                let partial = owner(&format!("ergo.local_partials.{gpu}.{count}")).unwrap().1;
                let slot = local_partial_bytes(&cfg, 1024) as u64;
                // Listed even when the slots are block-aligned: the two sub-MiB
                // route-ID peer slots belong to the device's pooled rounding.
                assert_eq!(tails(&partial.id).len(), 1, "{} request list", partial.id);
                for requests in tails(&partial.id) {
                    assert_eq!(requests.iter().sum::<u64>(), partial.bytes);
                    assert_eq!(requests.iter().filter(|&&b| b == slot).count(), 3, "local + two TP2 partial slots");
                }
            }
        }
        // Shared single-request sources: each device sampler plane and each
        // Spark intake rank plane (about 67 MiB + 4 KiB of i8 records) carries its own tail.
        let samplers = all.iter().filter_map(|c| match &c.kind {
            ComponentKind::Allocation { template, .. } if template.id.contains(".sampler.")
                && template.location == Location::coordinator(1) => Some(template.clone()),
            _ => None,
        }).collect::<Vec<_>>();
        assert!(samplers.iter().any(|t| t.bytes == 32_768 * 48), "decode-row sampler planes at 48 rows");
        for sampler in &samplers {
            expect_tail(&sampler.id, vec![sampler.bytes]);
        }
        assert!(samplers.iter().any(|t| !tails(&t.id).is_empty()), "48-row sampler planes leave SM120 slack");
        let intake = all.iter().filter_map(|c| match &c.kind {
            ComponentKind::Allocation { template, .. } if template.id.contains("spark-link")
                && template.id.ends_with(".storage") && template.view.is_none() => Some(template.clone()),
            _ => None,
        }).collect::<Vec<_>>();
        // A TP2 pair offers both RTX as the Spark home: each rank plane is
        // planned on either GPU, never split across them within one home.
        let mut homes = std::collections::BTreeMap::<_, std::collections::BTreeSet<_>>::new();
        for plane in &intake {
            let Device::Coordinator(gpu) = plane.location.device else { panic!("{} off the RTX", plane.id) };
            homes.entry(plane.id.clone()).or_default().insert(gpu);
        }
        assert_eq!(homes.len(), 4, "one intake plane per Spark rank: {:?}", homes.keys());
        assert!(homes.values().all(|gpus| gpus.iter().eq([0, 1].iter())), "{homes:?}");
        for plane in &intake {
            // Present in every remote onboard case, once per case (checked below).
            let listed = tails(&plane.id);
            assert!(!listed.is_empty() && listed.iter().all(|requests| *requests == vec![plane.bytes]),
                "{} backing tail: {listed:?}", plane.id);
            // Default i8 prefill planes (1024 rows x 8 x 8,576 B + 4 KiB) leave
            // just under 1 MiB of 2 MiB granularity slack per rank.
            assert!(independent_backing_slack([plane.bytes]).unwrap() > 512 << 10, "~1 MiB per intake rank");
        }
        // Head owner parity: the native head program has no BLAS handle, BLAS
        // workspace or vocabulary-head workspace owner to plan.
        assert!(owner("ergo.head_workspace").is_none());
        assert!(owner("ergo.head_logits").is_some());
        assert!(!all.iter().any(|c| matches!(&c.kind, ComponentKind::Allocation { template, .. }
            if template.group.contains("Ergo target head"))));
        // A requested context below the checkpoint limit admits only through
        // the served-context domain (witness #6222 passed max_position here).
        assert!(cfg.max_position as u64 > context);
        assert_eq!(serving_context(cfg.max_position as u64, Some(context)), Context::resolve(context, Some(context)));
        assert_eq!(serving_context(cfg.max_position as u64, None), Context::automatic(cfg.max_position as u64));
        let (_, mismatched) = prepare_with(2, 1024);
        let refused = mismatched.admit(production_request(
            Context::resolve(cfg.max_position as u64, Some(context)), None, Onboard::Layers(12),
            PrefillShape { rows: 1024, waves: 1 }, Operation::Serving,
            Some(ResidentWeights(512 * GIB)), SparkReplyFormats::default())).err().expect("checkpoint-limit domain");
        assert_eq!(refused, invalid("invalid extent or empty domain"));
        // Witness r8: every sub-MiB request of one selection (embedding home x
        // onboard count x Spark home) shares SM120 driver blocks, so each
        // selection carries one pooled rounding per device and phase. From
        // Warmup the head GPU's pool also holds the selector and sampler planes
        // at or below one MiB.
        let recipe = &prepared.recipe;
        let pooled = recipe.cases.iter().filter(|c| matches!(c.when.as_slice(),
            [When::Embedding(_), When::Onboard(_), When::IntakeHome(_)])).collect::<Vec<_>>();
        assert_eq!(recipe.intake_homes, vec![0, 1]);
        assert_eq!(pooled.len(), recipe.embedding_homes.len() * (recipe.routed_count + 1) * 2);
        let head_small = all.iter().filter_map(|c| match &c.kind {
            ComponentKind::Allocation { template, .. } if template.id.starts_with("selector.")
                && template.location == Location::coordinator(1) && template.bytes <= 1 << 20 => Some(template.bytes),
            _ => None,
        }).sum::<u64>();
        assert!(head_small > 0);
        for case in &pooled {
            let pool = |gpu: u8, phase: Phase| case.value.iter().find_map(|c| match &c.kind {
                ComponentKind::PhysicalAllowance(a) if a.location == Location::coordinator(gpu) && a.lifetime.first == phase => {
                    let requested: u64 = a.source.split("requests, ").nth(1)?.split(" B;").next()?.parse().ok()?;
                    assert_eq!(a.bytes, requested.next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES) - requested);
                    Some(requested)
                }
                _ => None,
            }).unwrap_or_else(|| panic!("gpu{gpu} {phase:?} pooled rounding in {:?}", case.when));
            assert_eq!(pool(1, Phase::Ready) - pool(1, Phase::Load), head_small, "{:?}", case.when);
            assert_eq!(pool(0, Phase::Ready), pool(0, Phase::Load), "{:?}", case.when);
        }
        // The planned tails validate and admit.
        let admitted = admit(prepared, 1024);
        assert_eq!(admitted.graph_policies.len(), 2);
        for (rank, policy) in admitted.graph_policies.iter().enumerate() {
            let source = cuteafd_loader_placement::placement::graph_reserve::source(&format!("ergo.graphs.{rank}"));
            let charges = admitted.solved.facts.allowances.iter().filter(|allowance|
                allowance.source.starts_with(&source)
                    && allowance.location == Location::coordinator(rank as u8)).collect::<Vec<_>>();
            assert_eq!(charges.len(), 1, "one admitted graph owner per rank");
            assert_eq!(charges[0].bytes, policy.bytes);
        }
        assert_eq!(admitted.placement.onboard_layers, 12);
        assert!(admitted.solved.items(Location::coordinator(1)).unwrap().iter()
            .any(|item| item.group.starts_with(SUB_MIB_POOL_GROUP)), "Ready charges the head GPU's pooled rounding");
        // Pooled sub-MiB rounding and driver stream slabs are physical driver
        // costs: both persist verbatim under GPU_RESERVE=0 and GPU_RESERVE=N.
        let physical_rows = |plan: &ResolvedPlan| -> Vec<(Location, Lifetime, String, u64)> {
            plan.facts.allowances.iter()
                .filter(|a| a.source.starts_with(SUB_MIB_POOL_GROUP) || a.source.starts_with("ergo/driver-stream-slabs/"))
                .map(|a| (a.location, a.lifetime, a.source.clone(), a.bytes))
                .collect()
        };
        let expected_physical = physical_rows(&admitted.solved);
        assert!(expected_physical.iter().any(|(_, _, s, _)| s.starts_with(SUB_MIB_POOL_GROUP)));
        assert_eq!(expected_physical.iter().filter(|(_, _, s, _)| s.starts_with("ergo/driver-stream-slabs/")).count(), 2);
        for reserve in [0u64, 256 << 20] {
            let overridden = cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(reserve), ..Default::default() }
                .scoped(|| admit(prepare_with(2, 1024).1, 1024));
            for gpu in 0..2 {
                assert_eq!(overridden.solved.budgets[gpu].headroom, reserve);
            }
            assert_eq!(physical_rows(&overridden.solved), expected_physical, "reserve={reserve}");
        }
        for gpu in 0..2u8 {
            assert!(!admitted.solved.items(Location::coordinator(gpu)).unwrap().iter()
                .any(|item| item.group.contains("Ergo target head") || item.group.contains("ergo/blas")),
                "no BLAS owner may be charged for Ergo's native head");
        }

        // One RTX with non-16-row-aligned units: the local partial plane is a
        // single request with SM120 slack (no empty remainder request) and admits.
        let (_, single) = prepare_with(1, 1000);
        let slot = local_partial_bytes(&cfg, 1000) as u64;
        assert!(independent_backing_slack([slot]).unwrap() > 0);
        for count in [1usize, 12] {
            let id = format!("ergo.local_partials.0.{count}");
            let listed = single.recipe.cases.iter().flat_map(|case| &case.value).filter_map(|c| match &c.kind {
                ComponentKind::AllocationGranularity(g) => g.backings.iter().find(|b| b.backing == id).map(|b| b.requests.clone()),
                _ => None,
            }).collect::<Vec<_>>();
            assert_eq!(listed, vec![vec![slot]], "{id}");
        }
        assert_eq!(admit(single, 1000).placement.onboard_layers, 12);

        // Runtime identities (daemon): two cache backings per rank, one lane
        // backing, rope as separate cos/sin planes.
        let ergo_dir = cuteafd_core::paths::crate_manifest_dir("cuteafd-family-ergo").join("src/families/ergo");
        let prefix = std::fs::read_to_string(ergo_dir.join("prefix.rs")).unwrap();
        let allocate = prefix.split("    pub fn allocate(").nth(1).unwrap().split("\n    }").next().unwrap();
        assert_eq!(allocate.matches("Allocation::new(").count(), 2);
        assert!(allocate.contains("ergo/kv-records") && allocate.contains("ergo/kv-rings"));
        let storage = std::fs::read_to_string(ergo_dir.join("storage.rs")).unwrap();
        assert_eq!(storage.matches("Tag::workspace(\"ergo/lane\")").count(), 1);
        let serve = std::fs::read_to_string(ergo_dir.join("serve.rs")).unwrap();
        let upload = serve.split("fn upload_rope<").nth(1).unwrap().split("\n}").next().unwrap();
        assert_eq!(upload.matches("Allocation::new(").count(), 2);
        assert!(upload.contains("Tag::weights(\"ergo/rotary\")"));
    }

    /// The dSpark drafter's owners (#530) at TP1/TP2 x DECODE_ROWS {64,128} x
    /// CONCURRENCY {16,64}: each named owner is charged once, on the head rank
    /// (input gather on GPU 0), draft K/V joins the pool's per-page stride, and
    /// a drafter that does not fit refuses before any allocation. Budgets are
    /// fixed and injected, never read from the live host.
    #[test]
    fn drafter_owners_charge_once_on_the_head_rank_at_every_shape() {
        use super::super::draft::{draft_batch, pool_unit_bytes, DraftOwners};
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        testing::write_ergo_mxfp4_snapshot(dir.path());
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let cp = input.checkpoint();
        let cfg = ErgoConfig::from_hf(&cp.config).unwrap();
        let core = CoreInventory::from_checkpoint(&cfg, cp).unwrap();
        let catalog = input.expert_catalog().unwrap();
        let context = 262_144u64;
        let (unit_rows, waves) = (1024usize, 3usize);
        // Ergo-dspark geometry: 5 layers, 8 KV heads x 128, block 8, hidden 8192.
        let owners = |gpus: usize, slots: usize, decode_rows: usize, weights: u64| {
            let plane = 64 * cuteafd_core::GqaPlaneKvLayout::Fp8.plane_record_bytes(8, 128) as u64;
            let rows = (draft_batch(slots) * 8) as u64;
            let tap = |rows: usize| (rows * 5 * 8192 * 2) as u64;
            let mut input = vec![("ids".to_owned(), (rows * 4).max(256)), ("f32".to_owned(), rows * 8192 * 4)];
            if gpus == 2 {
                input.push(("bf16".to_owned(), rows * 8192 * 2));
            }
            DraftOwners {
                home: (gpus - 1) as u8,
                weights,
                kv_planes: vec![plane; 10],
                page_tables: (slots * 513 * 4) as u64,
                workspace: vec![("taps".to_owned(), 2048 * 5 * 8192 * 2), ("logits".to_owned(), rows * 262_144 * 4)],
                landing: rows * 8,
                staging: vec![("positions".to_owned(), 1024)],
                taps_prefill: vec![tap(unit_rows); waves],
                taps_decode: tap(decode_rows),
                input,
                input_upload: (rows * 4).max(256),
                load: super::super::draft::DraftLoad::Mount { prefetch: 6_480_000_000,
                    sources: vec![("layers.0.mlp.gate_proj.weight+layers.0.mlp.up_proj.weight".to_owned(), 512 << 20)],
                    upload: 32 << 20 },
            }
        };
        let prepare = |gpus: usize, slots: usize, decode_rows: usize, draft: &DraftOwners, card: u64| {
            let cache = crate::families::ergo::cache::ErgoCacheLayout::new(&cfg, gpus).unwrap();
            let unit_bytes = pool_unit_bytes(&cache, Some(draft)).unwrap();
            for (rank, bytes) in unit_bytes.iter().enumerate() {
                let target = cache.geometry.ranks[rank].persistent_unit_bytes;
                assert_eq!(*bytes, target + if rank == usize::from(draft.home) { draft.page_bytes().unwrap() } else { 0 },
                    "draft K/V joins only the head rank's page stride");
            }
            let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(
                Context::resolve(context, Some(context)), None, PAGE_ROWS);
            pool_facts.memory = unit_bytes.into_iter().map(|bytes_per_unit| cuteafd_loader_placement::placement::PoolMemory {
                available_bytes: card,
                bytes_per_unit,
            }).collect();
            let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts).unwrap();
            let mut budgets = (0..gpus as u8).map(|gpu| planned_budget(gpu, card, card,
                cuteafd_loader_placement::placement::reserve::gpu("ergo"),
                cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)
                    .context_bytes)).collect::<Vec<_>>();
            budgets.extend((0..4).map(|rank| spark_budget(rank, 115 * GIB)));
            ProductionInput {
                full_format: cache.full_format,
                sliding_format: cache.sliding_format,
                cfg: &cfg,
                core: &core,
                projections: crate::families::ergo::weight_layout::projections_with_manifest(
                    &cfg, &core, gpus, unit_rows, None).unwrap(),
                catalog,
                budgets,
                host: HostInput { total: 512 * GIB, available: 512 * GIB, reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
                    prefix_bytes: Some(0), prefix_entries: 0, device_sampling: true },
                prefill: PrefillPlan { unit_rows: unit_rows as u64, waves: waves as u64, span_rows: unit_rows as u64 },
                embedding_homes: vec![EmbeddingHome::Device(0)],
                slots: slots as u64,
                decode_rows: decode_rows as u32,
                mark_slots: 2,
                context,
                pool,
                partial_replies: MXFP4_DEFAULT_REPLIES,
                local: LocalPackage::Installed(134_283_968),
                fixed: Vec::new(),
                decode_graphs: false,
                target_mount: crate::families::ergo::weight_layout::target_mount_load(cp, gpus).unwrap(),
                draft: Some(draft.clone()),
            }
            .prepare()
        };
        let request = || production_request(serving_context(cfg.max_position as u64, Some(context)), None,
            Onboard::Layers(12), PrefillShape { rows: unit_rows as u64, waves: waves as u64 }, Operation::Serving,
            Some(ResidentWeights(512 * GIB)), SparkReplyFormats::default());
        for gpus in [1usize, 2] {
            for decode_rows in [64usize, 128] {
                for slots in [16usize, 64] {
                    let shape = format!("TP{gpus} DECODE_ROWS={decode_rows} CONCURRENCY={slots}");
                    let draft = owners(gpus, slots, decode_rows, 6_480_000_000);
                    let prepared = prepare(gpus, slots, decode_rows, &draft, 512 * GIB)
                        .unwrap_or_else(|error| panic!("{shape}: {error:?}"));
                    let all = prepared.recipe.cases.iter().flat_map(|case| &case.value).collect::<Vec<_>>();
                    let mut ids = std::collections::BTreeMap::<String, (Location, u64)>::new();
                    for case in &prepared.recipe.cases {
                        let mut seen = std::collections::BTreeSet::new();
                        for c in &case.value {
                            if let ComponentKind::Allocation { template, .. } = &c.kind {
                                if template.id.starts_with("ergo.draft.") {
                                    assert!(seen.insert(template.id.clone()), "{shape}: {} charged twice", template.id);
                                    ids.insert(template.id.clone(), (template.location, template.bytes));
                                }
                            }
                        }
                    }
                    assert!(!all.is_empty());
                    let home = Location::coordinator((gpus - 1) as u8);
                    let expected_home = ["ergo.draft.weights", "ergo.draft.page_tables", "ergo.draft.taps.decode",
                        "ergo.draft.taps.prefill.0", "ergo.draft.taps.prefill.2", "ergo.draft.kv.0.k", "ergo.draft.kv.4.v",
                        "ergo.draft.workspace.taps", "ergo.draft.workspace.logits"];
                    for id in expected_home {
                        assert_eq!(ids.get(id).map(|(location, _)| *location), Some(home), "{shape}: {id}");
                    }
                    assert_eq!(ids["ergo.draft.taps.decode"].1, (decode_rows * 5 * 8192 * 2) as u64);
                    assert_eq!(ids["ergo.draft.page_tables"].1, (slots * 513 * 4) as u64);
                    assert_eq!(ids["ergo.draft.input.ids"].0, Location::coordinator(0));
                    assert_eq!(ids.contains_key("ergo.draft.input.bf16"), gpus == 2, "{shape}: peer staging only on TP2");
                    for id in ["ergo.draft.workspace.landing", "ergo.draft.workspace.staging.positions", "ergo.draft.input.upload"] {
                        assert_eq!(ids.get(id).map(|(location, _)| *location), Some(Location::PINNED), "{shape}: {id}");
                    }
                    assert_eq!(ids.keys().filter(|id| id.starts_with("ergo.draft.kv.")).count(), 10);
                    let admitted = prepared.admit(request()).unwrap_or_else(|error| panic!("{shape}: {error:?}"));
                    let charged = |id: &str| admitted.solved.facts.allocations.iter()
                        .filter(|a| a.id == id).map(|a| a.location).collect::<Vec<_>>();
                    assert_eq!(charged("ergo.draft.weights"), [home], "{shape}");
                    assert_eq!(charged("ergo.draft.taps.decode"), [home], "{shape}");
                    let pages = admitted.placement.pool_tokens / PAGE_ROWS;
                    assert!(pages > 0);
                }
            }
        }
        // A drafter that cannot fit the head rank refuses before allocation.
        for gpus in [1usize, 2] {
            let draft = owners(gpus, 16, 64, 600 * GIB);
            let refused = prepare(gpus, 16, 64, &draft, 512 * GIB)
                .and_then(|prepared| prepared.admit(request()).map(|_| ()));
            assert!(refused.is_err(), "TP{gpus}: an oversized drafter must refuse");
        }
        // The drafter belongs to the vocabulary-head rank only.
        let mut misplaced = owners(2, 16, 64, 6_480_000_000);
        misplaced.home = 0;
        assert!(prepare(2, 16, 64, &misplaced, 512 * GIB).is_err());
    }

    /// Review #1482 I4: the drafter's load-stage transients join the joint inventory
    /// in draft loading only, after the target has mounted: the FP8 conversion sources
    /// on the head rank as their largest (sequential, never summed), the prefetched
    /// tensors and the upload window on the host. Every owner is named once, and fixed
    /// budgets one byte under each draft-loading peak refuse while the peak admits.
    /// Review #1489 (1): the drafter's share of the synchronous upload window lives
    /// in DraftLoad only; the daemon frees it right after the drafter loads
    /// (`drafter_upload_window_is_freed_when_its_draft_load_charge_ends`).
    #[test]
    fn draft_upload_window_is_charged_in_draft_load_only() {
        use super::super::draft::{DraftLoad, DraftOwners};
        let draft = DraftOwners { home: 0, weights: 0, kv_planes: Vec::new(), page_tables: 0, workspace: Vec::new(),
            landing: 0, staging: Vec::new(), taps_prefill: Vec::new(), taps_decode: 0, input: Vec::new(),
            input_upload: 0, load: DraftLoad::Mount { prefetch: 1, sources: Vec::new(), upload: 32 << 20 } };
        let upload = draft_components(&draft, 1).unwrap().into_iter().find_map(|component| match component.kind {
            ComponentKind::Allocation { template, .. } if template.id == "ergo.draft.load.upload" => Some(template),
            _ => None,
        }).expect("the upload window is charged");
        assert_eq!((upload.location, upload.bytes), (Location::PINNED, 32 << 20));
        assert_eq!(upload.lifetime, Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad });
    }

    #[test]
    fn drafter_load_peak_admits_at_the_peak_and_refuses_one_byte_under() {
        use super::super::draft::{DraftLoad, DraftOwners};
        struct Prepared(Contract);
        impl Recipe for Prepared {
            fn prepare(&self, _: &Request) -> Result<Contract, Refusal> { Ok(self.0.clone()) }
        }
        const MIB: u64 = 1 << 20;
        let (prefetch, upload) = (6_480_000_000u64, 32 * MIB);
        let sources = [("qkv", 160 * MIB), ("gate_up", 512 * MIB), ("down", 256 * MIB), ("o", 128 * MIB)];
        let draft = DraftOwners {
            home: 0,
            weights: 3 << 30,
            kv_planes: vec![64 * 2304; 10],
            page_tables: 16 * 513 * 4,
            workspace: vec![("taps".into(), 2048 * 5 * 8192 * 2), ("logits".into(), 128 * 262_144 * 4)],
            landing: 128 * 8,
            staging: vec![("positions".into(), 1024)],
            taps_prefill: vec![1024 * 5 * 8192 * 2; 3],
            taps_decode: 64 * 5 * 8192 * 2,
            input: vec![("ids".into(), 512), ("f32".into(), 128 * 8192 * 4)],
            input_upload: 512,
            load: DraftLoad::Mount { prefetch, upload,
                sources: sources.iter().map(|&(name, bytes)| (name.to_owned(), bytes)).collect() },
        };
        let maximum = 16;
        let mut components = draft_components(&draft, maximum).unwrap();
        // The target's owners, mounted before the drafter loads.
        let target = Allocation::buffer("ergo.target", Location::coordinator(0), 40 << 30, Lifetime::RESIDENT,
            Category::Weights, "Ergo target");
        components.push(Component::allocation(target, ByteCurve::fixed(40 << 30, maximum), false, maximum));
        let mut ids = std::collections::BTreeSet::new();
        for component in &components {
            match &component.kind {
                ComponentKind::Allocation { template, .. } =>
                    assert!(ids.insert(template.id.clone()), "{} charged twice", template.id),
                ComponentKind::Sequential(group) => for member in &group.members {
                    assert!(ids.insert(member.id.clone()), "{} charged twice", member.id);
                    assert_eq!((member.location, member.lifetime), (Location::coordinator(0),
                        Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad }));
                },
                _ => {}
            }
        }
        for id in ["ergo.draft.load.prefetch", "ergo.draft.load.upload", "ergo.draft.load.source.gate_up"] {
            assert!(ids.contains(id), "{id}");
        }
        let mut contract = Contract::fixed(PAGE_ROWS, maximum, 1, Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            allocations: vec![], deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![],
            resident_weights: vec![], allocation_granularity: vec![], driver_page_tables: vec![] });
        contract.components = components;
        contract.variables = vec![Variable::Prefill(vec![PrefillShape { rows: PAGE_ROWS, waves: 1 }]), Variable::Lanes(vec![1])];
        let request = Request { context: Context::resolve(PAGE_ROWS, Some(PAGE_ROWS)), pool: Pin::Exact(PAGE_ROWS),
            onboard: Pin::Auto, prefill: Pin::Auto, operation: Operation::Serving, resident_weight_limit: None,
            spark_reply_formats: SparkReplyFormats::default() };
        let budget = |id: &str, locations: Vec<Location>, bytes: u64| Budget { id: id.into(), locations,
            physical_bytes: bytes, logical_bytes: bytes, headroom: 0,
            baseline: Baseline::Forecast { occupied: 0, source: "fixed test budget".into(), assumed: false } };
        let budgets = |device: u64, host: u64| vec![budget("rtx0", vec![Location::coordinator(0)], device),
            budget("host", vec![Location::HOST, Location::PINNED], host)];
        let recipe = Prepared(contract);
        let roomy = solve(request.clone(), budgets(1 << 40, 1 << 40), &recipe).unwrap();
        let used = |budget: &str, phase: Phase| roomy.phases.iter()
            .find(|row| row.budget == budget && row.phase == phase).map(|row| row.owned + row.opaque).unwrap();
        // The upload shares the resident staging block. Only the largest
        // conversion source increases the device peak.
        let logical = |phase| roomy.facts.driver_page_tables.iter()
            .filter(|m| m.lifetime.contains(phase, roomy.facts.phase_order)).map(|m| m.bytes()).sum::<u64>();
        assert_eq!(logical(Phase::DraftLoad) - logical(Phase::PostTargetKv), driver_page_table_bytes(upload));
        assert_eq!(logical(Phase::DraftLoad).next_multiple_of(2 * MIB),
            logical(Phase::PostTargetKv).next_multiple_of(2 * MIB));
        assert_eq!(used("rtx0", Phase::DraftLoad) - used("rtx0", Phase::PostTargetKv), 512 * MIB);
        assert_eq!(used("rtx0", Phase::Ready), used("rtx0", Phase::PostTargetKv));
        assert_eq!(used("host", Phase::DraftLoad) - used("host", Phase::Ready), prefetch + upload);
        for budget_id in ["rtx0", "host"] {
            let peak = used(budget_id, Phase::DraftLoad);
            assert!(PhaseOrder::TARGET_THEN_DRAFT.phases().iter().all(|&phase| used(budget_id, phase) <= peak));
            let fixed = |bytes: u64| if budget_id == "rtx0" { budgets(bytes, 1 << 40) } else { budgets(1 << 40, bytes) };
            assert!(solve(request.clone(), fixed(peak), &recipe).is_ok(), "{budget_id} admits at its draft-loading peak");
            let refused = solve(request.clone(), fixed(peak - 1), &recipe).unwrap_err();
            assert!(matches!(&refused, Refusal::Capacity { budget, phase: Phase::DraftLoad, .. } if budget == budget_id),
                "{budget_id} one byte under: {refused:?}");
        }
    }

    #[test]
    fn all_local_placement_charges_zero_spark_transport_and_partial_planes() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        testing::write_ergo_mxfp4_snapshot(dir.path());
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let cp = input.checkpoint();
        let cfg = ErgoConfig::from_hf(&cp.config).unwrap();
        let core = CoreInventory::from_checkpoint(&cfg, cp).unwrap();
        let catalog = input.expert_catalog().unwrap();
        let cache = crate::families::ergo::cache::ErgoCacheLayout::new(&cfg, 2).unwrap();
        let context = 262_144u64;
        let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(
            Context::resolve(context, Some(context)),
            None,
            PAGE_ROWS,
        );
        pool_facts.memory = cache
            .geometry
            .ranks
            .iter()
            .map(|r| cuteafd_loader_placement::placement::PoolMemory {
                available_bytes: 512 * GIB,
                bytes_per_unit: r.persistent_unit_bytes,
            })
            .collect();
        let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts).unwrap();
        let host = HostInput {
            total: 512 * GIB,
            available: 512 * GIB,
            reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
            prefix_bytes: Some(0),
            prefix_entries: 0,
            device_sampling: true,
        };
        let make_budgets = |ranks: usize, gpu_caps: [u64; 2], spark_cap: u64| {
            let mut b = (0..2)
                .map(|gpu| {
                    planned_budget(
                        gpu,
                        gpu_caps[usize::from(gpu)],
                        gpu_caps[usize::from(gpu)],
                        cuteafd_loader_placement::placement::reserve::gpu("ergo"),
                        cuteafd_loader_placement::placement::ArchContext::for_device(
                            "sm_120",
                            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                        )
                        .context_bytes,
                    )
                })
                .collect::<Vec<_>>();
            b.extend((0..ranks).map(|rank| spark_budget(rank as u8, spark_cap)));
            b
        };
        let run_with = |unit_rows: u64, ranks: usize, onboard: Onboard,
                        gpu_caps: [u64; 2], spark_cap: u64, local: LocalPackage| {
            let prefill = PrefillPlan {
                unit_rows,
                waves: 1,
                span_rows: unit_rows,
            };
            let projections = crate::families::ergo::weight_layout::projections_with_manifest(
                &cfg,
                &core,
                2,
                prefill.unit_rows as usize,
                None,
            )
            .unwrap();
            let prepared = ProductionInput {
                full_format: cache.full_format,
                sliding_format: cache.sliding_format,
                cfg: &cfg,
                core: &core,
                projections,
                catalog,
                budgets: make_budgets(ranks, gpu_caps, spark_cap),
                host,
                prefill,
                embedding_homes: vec![EmbeddingHome::Device(0), EmbeddingHome::HostPinned],
                slots: 16,
                decode_rows: 64,
                mark_slots: 0,
                context,
                pool: pool.clone(),
                partial_replies: MXFP4_DEFAULT_REPLIES,
                local,
                fixed: Vec::new(),
                decode_graphs: true,
                target_mount: crate::families::ergo::weight_layout::target_mount_load(cp, 2).unwrap(),
                draft: None,
            }
            .prepare()
            .unwrap();
            prepared
                .admit(production_request(
                    Context::resolve(context, Some(context)),
                    None,
                    onboard,
                    PrefillShape {
                        rows: prefill.unit_rows,
                        waves: prefill.waves,
                    },
                    Operation::Serving,
                    Some(ResidentWeights(512 * GIB)),
                    SparkReplyFormats::default(),
                ))
        };

        let run_case = |unit_rows, ranks, onboard| run_with(unit_rows, ranks, onboard,
            [512 * GIB; 2], 115 * GIB, LocalPackage::Installed(134_283_968));

        // Even with 4 Sparks attached, onboarding all 63 routed layers leaves zero active Sparks
        // and charges zero Spark transport or partial-reply planes (including 4096-row >64 MiB frames).
        for unit_rows in [1024u64, 4096u64] {
            let local_only = run_case(unit_rows, 4, Onboard::Auto).unwrap();
            assert_eq!(local_only.placement.onboard_layers, 63);
            assert_eq!(local_only.spark.spark_ranks, 0);
            assert!(local_only.spark.spark_layers.is_empty());
            for loc in [Location::HOST, Location::PINNED] {
                let host_items = local_only.solved.items(loc).unwrap();
                assert!(!host_items.iter().any(|item| item.group.starts_with("ergo.spark-link:")),
                    "all-local placement at {unit_rows} rows must not charge the shared link envelope");
            }
            assert!(
                !local_only
                    .solved
                    .items(Location::coordinator(0))
                    .unwrap()
                    .iter()
                    .any(|item| item.group == "Spark intake"),
                "all-local placement at {unit_rows} rows must not charge Spark partial reply planes"
            );
        }

        // Unexported attached MXFP4 worlds have no remote case in the
        // authoritative recipe. Both automatic and pinned all-local remain valid.
        for ranks in [2,8] {
            for onboard in [Onboard::Auto, Onboard::Layers(63)] {
                let local = run_case(1024, ranks, onboard).unwrap();
                assert_eq!(local.placement.onboard_layers,63);
                assert_eq!(local.spark.spark_ranks,0);
                assert!(local.spark_budget.resident.is_empty());
                assert!(!local.solved.items(Location::PINNED).unwrap().iter()
                    .any(|item|item.group.starts_with("ergo.spark-link:")));
            }
            let refused = run_case(1024, ranks, Onboard::Layers(62)).err().expect("remote suffix must refuse");
            let reason = crate::families::ergo::NativeSparkFormat::Mxfp4.refusal(ranks);
            assert_eq!(refused, invalid(&reason), "a direct refusal must not be wrapped as fallback failure");
            let shortfall = run_with(1024, ranks, Onboard::Auto, [96 * GIB; 2], 115 * GIB,
                LocalPackage::Installed(134_283_968)).err().expect("all-local cannot fit");
            assert!(matches!(shortfall, Refusal::InvalidFact(detail)
                if detail.starts_with(&format!("Ergo component contract: {reason}; all-local fallback refused: "))));
        }

        let missing = LocalPackage::Missing("test-native-package".into());
        let reason = missing.refusal_message().unwrap();
        let direct = run_with(1024, 4, Onboard::Layers(1), [96 * GIB; 2], 115 * GIB, missing.clone())
            .err().expect("explicit local needs package");
        assert_eq!(direct, invalid(&format!("{reason}; an explicit 1 RTX expert layers was requested")));
        let shortfall = run_with(1024, 4, Onboard::Auto, [96 * GIB; 2], 64 * GIB, missing)
            .err().expect("all-Spark cannot fit");
        assert!(matches!(shortfall, Refusal::InvalidFact(detail)
            if detail.starts_with(&format!("Ergo component contract: {reason}; all-Spark fallback refused: "))));

        // Contrasting partial Spark placement (12 local, 51 on Sparks) charges transport + partials.
        let partial = run_case(1024, 4, Onboard::Layers(12)).unwrap();
        assert_eq!(partial.placement.onboard_layers, 12);
        assert_eq!(partial.spark.spark_ranks, 4);
        assert_eq!(partial.spark.spark_layers.len(), 51);
        let pinned_items = partial.solved.items(Location::PINNED).unwrap();
        assert!(pinned_items.iter().any(|item| item.group.starts_with("ergo.spark-link:") && item.bytes > 0),
            "partial Spark placement must charge the shared link envelope");
        assert!(
            partial
                .solved
                .items(Location::coordinator(0))
                .unwrap()
                .iter()
                .any(|item| item.group == "Spark intake" && item.bytes > 0),
            "partial Spark placement must charge Spark partial reply planes"
        );
        // Default i8 prefill replies (decision #214) land 8 expert partials of
        // one 8192-value i8 record per row: one rank plane each on the Spark
        // home, sized by that format. Equal budgets keep the first home, GPU 0.
        let device_bytes = |gpu: u8, group: &str| partial.solved.items(Location::coordinator(gpu)).unwrap()
            .iter().filter(|item| item.group == group).map(|item| item.bytes).sum::<u64>();
        let record = crate::families::ergo::replies::PartialFormat::I8.row_bytes(8192) as u64;
        let plane = cuteafd_core::serving_capacity::spark_intake_allocation_bytes(1024 * 8 * record).unwrap();
        assert_eq!(partial.intake_home, 0);
        assert_eq!((device_bytes(0, "Spark intake"), device_bytes(1, "Spark intake")), (4 * plane, 0));
        let norms = |admitted: &AdmittedErgo| admitted.layouts[admitted.placement.layers.iter()
            .position(|layer| layer.experts != ExpertHome::Dense).unwrap()..].iter()
            .map(|ranks| ranks.iter().map(|rank| rank.operands.contains_key("moe.expert_output_norm"))
                .collect::<Vec<_>>()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(norms(&partial), [vec![true, false]].into());
        // #391: less room on GPU 0 than GPU 1 resolves the Spark home to GPU 1.
        // Every intake plane and the Spark combine tables follow it; GPU 0
        // keeps its local combine tables, and both ranks hold the expert
        // output norms (GPU 0 for onboarded TP partials, GPU 1 for Spark replies).
        let remote = run_with(1024, 4, Onboard::Layers(12), [480 * GIB, 512 * GIB], 115 * GIB,
            LocalPackage::Installed(134_283_968)).unwrap();
        assert_eq!((remote.placement.onboard_layers, remote.spark.spark_ranks, remote.intake_home), (12, 4, 1));
        let remote_bytes = |gpu: u8, group: &str| remote.solved.items(Location::coordinator(gpu)).unwrap()
            .iter().filter(|item| item.group == group).map(|item| item.bytes).sum::<u64>();
        assert_eq!((remote_bytes(0, "Spark intake"), remote_bytes(1, "Spark intake")), (0, 4 * plane));
        let intake_planes = remote.solved.facts.allocations.iter()
            .filter(|a| a.id.starts_with("ergo.spark-link") && a.group == "Spark intake").collect::<Vec<_>>();
        assert!(!intake_planes.is_empty() && intake_planes.iter().all(|a| a.location == Location::coordinator(1)));
        let combine = combine_tables_bytes(1024) as u64;
        let owner = |id: &str| remote.solved.facts.allocations.iter().find(|a| a.id == id)
            .map(|a| (a.location, a.bytes));
        assert_eq!(owner("ergo.combine"), Some((Location::coordinator(1), combine)));
        assert_eq!(owner("ergo.combine.local"), Some((Location::coordinator(0), combine)));
        assert_eq!((remote_bytes(0, "Ergo Spark combine tables"), remote_bytes(1, "Ergo Spark combine tables")),
            (combine, combine));
        assert_eq!(norms(&remote), [vec![true, true]].into());
        // F32 cos and sin planes [262144, 64] on every rank.
        for gpu in 0..2 {
            assert_eq!(device_bytes(gpu, "Ergo RoPE tables"), 2 * 262_144 * 64 * 4);
        }
        // The link envelope's endpoint rings are cudaHostAlloc Portable|Mapped:
        // every coordinator context pays SM120 page tables for them, inside its
        // Ready bound. BF16 replies grew the r11 rings to 6.1 GB, whose ~12 MB
        // of uncharged page tables overran the measured Ready check on rtx0.
        let facts = &partial.solved.facts;
        let link = facts.allowances.iter().find(|allowance| allowance.location == Location::PINNED
            && allowance.source.starts_with("ergo.spark-link:")).expect("pinned Spark link envelope");
        for gpu in 0..2u8 {
            let mapping = facts.driver_page_tables.iter().find(|mapping|
                mapping.backing == link.source && mapping.location == Location::coordinator(gpu))
                .expect("Spark link envelope page tables on every coordinator GPU");
            assert_eq!(mapping.mapped_bytes, link.bytes);
            assert_eq!(mapping.bytes(), cuteafd_loader_placement::placement::planner::driver_page_table_bytes(link.bytes));
            assert!(mapping.bytes() >= link.bytes / 512 && mapping.bytes() > 0);
            assert!(mapping.lifetime.contains(Phase::Ready, facts.phase_order));
            let ready = partial.solved.phases.iter().find(|row|
                row.budget == format!("rtx{gpu}") && row.phase == Phase::Ready).unwrap();
            let rest = facts.allowances.iter().filter(|allowance| allowance.location == Location::coordinator(gpu)
                    && allowance.lifetime.contains(Phase::Ready, facts.phase_order)).map(|allowance| allowance.bytes)
                .chain(facts.allocation_granularity.iter().filter(|tail| tail.location == Location::coordinator(gpu)
                    && tail.lifetime.contains(Phase::Ready, facts.phase_order)).map(|tail| tail.bytes().unwrap()))
                .sum::<u64>();
            let tables = facts.driver_page_tables.iter().filter(|other| other.location == Location::coordinator(gpu)
                && other.lifetime.contains(Phase::Ready, facts.phase_order))
                .map(|other| other.bytes()).sum::<u64>().next_multiple_of(2 << 20);
            assert_eq!(ready.opaque, rest + tables, "rtx{gpu} Ready bound must include the link page tables");
        }
        // The same accepted plan feeds the runtime's shared dashboard adapter.
        // Check exact typed owner projection (not a second solve or live sample).
        cuteafd_loader_placement::placement::reserve::log_plan(&partial.solved, "ergo");
        let inputs = cuteafd_ffi::memory_ledger::fault::inputs();
        assert_eq!(inputs["pool_tokens"], partial.solved.pool_tokens);
        let domains = inputs["memory_dashboard_plan"]["domains"].as_array().unwrap();
        for budget in &partial.solved.budgets {
            let domain = domains.iter().find(|domain| domain["id"] == budget.id).unwrap();
            let expected = budget.locations.iter().flat_map(|location|
                partial.solved.reservation_items_at(*location, Phase::Growth).unwrap()
            ).collect::<Vec<_>>();
            assert_eq!(domain["items"], serde_json::to_value(expected).unwrap());
            if budget.id.starts_with("rtx") || budget.id.starts_with("spark") {
                let owners: cuteafd_core::memory_policy::DeviceBreakdown = serde_json::from_value(
                    inputs[format!("device.{}", budget.id)].clone()).unwrap();
                assert_eq!(owners.device, budget.id);
                assert!(owners.weights_bytes > 0, "resident owner ledger is absent");
            }
        }
    }

    /// RFC #573 C5/C6: with `mean` on EXL3 i8 prefill, every reply-reference owner is
    /// charged once on its named device and nowhere in `other_bytes`: the coordinator
    /// intake home's staging, the pinned host table, each Spark's steady directions and,
    /// at load only, its RemoteArena and sidecar mean slice. With the transform off (both
    /// phases plain) nothing is charged.
    #[test]
    fn reply_reference_owners_are_charged_only_for_a_referenced_phase() {
        use crate::families::ergo::replies::{ErgoPartialPolicy, PartialFormat, PhaseWire, ReplyInputs};
        use cuteafd_core::spark_reply::SparkReplyTransform;
        const GIB: u64 = 1 << 30;
        const RANKS: usize = 6;
        let dir = tempfile::tempdir().unwrap();
        testing::write_ergo_mc_snapshot(dir.path());
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(),
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let cp = input.checkpoint();
        let cfg = ErgoConfig::from_hf(&cp.config).unwrap();
        let core = CoreInventory::from_checkpoint(&cfg, cp).unwrap();
        let catalog = input.expert_catalog().unwrap();
        assert!(catalog.exl3().is_some());
        let cache = crate::families::ergo::cache::ErgoCacheLayout::new(&cfg, 2).unwrap();
        let context = 262_144u64;
        let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(Context::resolve(context, Some(context)), None, PAGE_ROWS);
        pool_facts.memory = cache.geometry.ranks.iter().map(|r| cuteafd_loader_placement::placement::PoolMemory {
            available_bytes: 512 * GIB, bytes_per_unit: r.persistent_unit_bytes }).collect();
        let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts).unwrap();
        let prefill = PrefillPlan { unit_rows: 1024, waves: 2, span_rows: 2048 };
        let i8 = SparkReplyFormats { prefill: Some(cuteafd_core::SparkReplyFormat::I8),
            decode: Some(cuteafd_core::SparkReplyFormat::I8) };
        let admit = |transform| {
            let phases = ErgoPartialPolicy::resolve(ReplyInputs { formats: i8, transform: Some(transform),
                experts: crate::families::ergo::NativeSparkFormat::Exl3, sidecar: crate::families::ergo::replies::SidecarState::Ready, spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank }).unwrap();
            let mut budgets = (0..2u8).map(|gpu| planned_budget(gpu, 512 * GIB, 512 * GIB,
                cuteafd_loader_placement::placement::reserve::gpu("ergo"),
                cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)
                    .context_bytes)).collect::<Vec<_>>();
            budgets.extend((0..RANKS).map(|rank| spark_budget(rank as u8, 115 * GIB)));
            let prepared = ProductionInput {
                full_format: cache.full_format, sliding_format: cache.sliding_format, cfg: &cfg, core: &core,
                projections: crate::families::ergo::weight_layout::projections_with_manifest(
                    &cfg, &core, 2, prefill.unit_rows as usize, None).unwrap(),
                catalog, budgets,
                host: HostInput { total: 512 * GIB, available: 512 * GIB,
                    reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR, prefix_bytes: Some(0), prefix_entries: 0,
                    device_sampling: true },
                prefill, embedding_homes: vec![EmbeddingHome::Device(0)], slots: 16, decode_rows: 64, mark_slots: 0,
                context, pool: pool.clone(), partial_replies: phases, local: LocalPackage::Installed(134_283_968),
                fixed: Vec::new(), decode_graphs: true,
                target_mount: crate::families::ergo::weight_layout::target_mount_load(cp, 2).unwrap(), draft: None,
            }.prepare().unwrap();
            let admitted = prepared.admit(production_request(Context::resolve(context, Some(context)), None,
                Onboard::Layers(12), PrefillShape { rows: prefill.unit_rows, waves: prefill.waves },
                Operation::Serving, Some(ResidentWeights(512 * GIB)), i8)).unwrap();
            (phases, admitted)
        };
        let named = |admitted: &AdmittedErgo| admitted.solved.facts.allocations.iter()
            .filter(|a| a.group.starts_with("reply-ref/") || a.group == ReplyRefOwners::ARENA)
            .map(|a| (a.group.clone(), a.location, a.bytes, a.lifetime)).collect::<Vec<_>>();
        // No owner lands in other_bytes, at load or at the serving peak.
        let census = |admitted: &AdmittedErgo| for budget in &admitted.solved.budgets {
            let (kind, location) = match budget.locations[0].device {
                Device::Coordinator(gpu) => (cuteafd_core::memory_policy::DeviceKind::Gpu, Location::coordinator(gpu)),
                Device::Spark(rank) => (cuteafd_core::memory_policy::DeviceKind::Spark,
                    Location { device: Device::Spark(rank), domain: Domain::Managed }),
                _ => continue,
            };
            for phase in [Phase::Load, Phase::Growth] {
                let items = admitted.solved.items_at(location, phase).unwrap();
                let breakdown = cuteafd_loader_placement::placement::reserve::breakdown(budget.id.clone(), kind,
                    budget.physical_bytes, budget.headroom, &items);
                assert_eq!(breakdown.other_bytes, 0, "{} at {phase:?}", budget.id);
            }
        };

        let (plain, off) = admit(SparkReplyTransform::Off);
        assert!(!plain.reference());
        assert_eq!((off.placement.onboard_layers, off.spark.spark_ranks), (12, RANKS));
        assert!(named(&off).is_empty(), "transform off charges no reply-ref owner: {:?}", named(&off));
        census(&off);

        let (phases, on) = admit(SparkReplyTransform::Mean);
        assert_eq!(phases.prefill, PhaseWire { format: PartialFormat::I8, reference: true });
        assert_eq!(phases.decode, PhaseWire::plain(PartialFormat::I8));
        assert_eq!((on.placement.onboard_layers, on.spark.spark_ranks), (12, RANKS));
        census(&on);
        // R = 6 ranks, Ls = 63 - 12 = 51 Spark layers, 2 waves, 256 experts x 8192 BF16,
        // the widest EXL3 rank slice 768 of 4096.
        let q: u64 = 51 * 256 * 8192 * 2;
        let load = Lifetime { first: Phase::Load, last: Phase::Load };
        let mut expected = vec![
            (ReplyRefOwners::STAGING.to_owned(), Location::coordinator(on.intake_home), 2 * 256 * 6 * 8192 * 2,
                Lifetime::RESIDENT),
            (ReplyRefOwners::Q_HOST.to_owned(), Location::PINNED, 6 * q, Lifetime::RESIDENT),
        ];
        for rank in 0..RANKS as u8 {
            let spark = Location { device: Device::Spark(rank), domain: Domain::Managed };
            expected.extend([
                (ReplyRefOwners::Q.to_owned(), spark, q, Lifetime::RESIDENT),
                (ReplyRefOwners::ARENA.to_owned(), spark, q.next_multiple_of(2 << 20), load),
                (ReplyRefOwners::MEAN_SLICE.to_owned(), spark, 51 * 256 * 768 * 4, load),
            ]);
        }
        let mut charged = named(&on);
        charged.sort_by_key(|owner| format!("{owner:?}"));
        expected.sort_by_key(|owner| format!("{owner:?}"));
        assert_eq!(charged, expected);
        // Each Spark's startup peak carries all three; its serving peak only the directions.
        // Its endpoint rings also grow by the referenced prefill records' 16-byte trailers (C4).
        for rank in 0..RANKS {
            let id = format!("spark{rank}");
            let rings = on.spark_budget.overhead[rank] - off.spark_budget.overhead[rank];
            assert_eq!(rings, 3 * 1024 * 8 * 16, "{id}: one referenced prefill unit per ring slot");
            let less = |phase| off.solved.remaining(&id, phase).unwrap() - on.solved.remaining(&id, phase).unwrap();
            assert_eq!(less(Phase::Load), q + q.next_multiple_of(2 << 20) + 51 * 256 * 768 * 4 + rings, "{id} load peak");
            assert_eq!(less(Phase::Ready), q + rings, "{id} serving");
        }
    }

    #[test]
    fn sparknest_snapshots_admit_only_loadable_embedding_homes() {
        let (gpu, host) = (EmbeddingHome::Device(0), EmbeddingHome::HostPinned);
        assert_eq!(embedding_homes(None, false), Ok(vec![gpu, host]));
        assert_eq!(embedding_homes(None, true), Ok(vec![gpu]));
        assert_eq!(embedding_homes(Some(gpu), true), Ok(vec![gpu]));
        assert_eq!(embedding_homes(Some(host), false), Ok(vec![host]));
        assert!(embedding_homes(Some(host), true).unwrap_err().contains("push group"));
    }
}
