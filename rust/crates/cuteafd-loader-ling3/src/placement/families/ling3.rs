//! Ling-3.2-flash physical owners for the shared contract planner (#502 L6).
//!
//! One recipe charges every owner rankwise and separately, by name:
//!
//! | Owner | Where | Sized by |
//! |---|---|---|
//! | `ling3.r{g}.weights` | each GPU | header-exact target arena (KDA heads, dense and shared FFN split on a pair; MLA whole-owned) |
//! | `ling3.r{g}.kda.state` / `.kda.conv` | each GPU | `CONCURRENCY` state slots |
//! | `ling3.r{g}.kda.marks` | each GPU | retained prefix marks (shared mark policy or `PREFIX_SLOTS`) |
//! | `ling3.r{g}.kda.replay` | each GPU | `DECODE_ROWS` verify replay records, with the MTP drafter on |
//! | `ling3.r{g}.kda.scratch`, `.decode`, `.unit.{w}` | each GPU | step planes (`workspace::RankStep::planes`) |
//! | `ling3.r{g}.mla.pages` | each GPU owning MLA layers | pool pages, one backing per owned layer |
//! | `ling3.r{g}.bms.*` | each GPU owning MLA layers | opt-in BMS records (`DECODE_ROWS` <= 64) |
//! | `ling3.r{g}.peer.*` | each GPU of a pair | TP2 reduce exchange |
//! | `ling3.head.logits`, `ling3.head.blas`, `selector.*` | head GPU | vocabulary at `DECODE_ROWS` |
//! | `ling3.mtp.*` | head GPU | NextN arena, its own MLA pages, scratch, its FP8 routed experts |
//! | `ling3.mtp.uploads.{plane}` | pinned host | NextN step uploads |
//! | `ling3.r{g}.experts.{n}` | onboarding GPUs | header-exact routed layers `[..n]` (whole, or TP2 halves) |
//! | `ling3.spark{r}.experts.{n}` | Spark ranks | header-exact LayerShard slices of layers `[n..]` |
//! | `ling3.spark{r}.experts.{n}.execution`, `.staging` | Spark ranks | K4 class banks and pinned routes |
//! | `ling3.spark{r}.io.*` | Spark ranks | worker exchange, indices, rings and response prefix |
//! | `ling3.spark{r}.runtime` | Spark ranks | shared worker residual |
//! | `ling3.r0.image_uploads` | pinned host | retained still feature rows and unit-local scatter indices |
//! | `ling3.vision.*` | selected rank (auto: Spark 0, else GPU 0) | planned tower + projector arena and scratch |
//! | graph envelope | each GPU | K4 C16 census or provisional envelope |
use cuteafd_loader_placement::{placement, placement::planner as p, placement::planner::Activation, placement::planner::Allocation, placement::planner::ByteCurve, placement::planner::Component, placement::planner::ComponentKind, placement::planner::Device, placement::planner::Domain, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::Refusal, placement::planner::Variable, placement::FfnMode, placement::LayerMode, serving_capacity::WeightArenaLayout};
use crate::{families::ling3::cache, families::ling3::cache::KdaLayout, families::ling3::cache::KdaState, families::ling3::cache::MlaPages, families::ling3::weights::head_rank, families::ling3::weights::RoutedLayer, families::ling3::workspace, families::ling3::workspace::RankStep, families::ling3::Ling3Config};
use cuteafd_core::memory_layout::{Category, DriverPageTableModel, MemoryKind};

pub const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };

/// One GPU owns every layer; a pair splits KDA heads and alternates whole MLA
/// owners with split dense/shared FFN neurons.
pub use cuteafd_loader_placement::placement::executor_modes::LING3 as EXECUTOR;

/// Provisional pre-census decode-graph envelopes (Ergo's conservative 2 MiB-aligned
/// planning values), assumed until the ling3 W1 graph census (#506).
pub const PROVISIONAL_GRAPHS: [u64; 2] = [1536 << 20, 1792 << 20];
const GRAPH_SOURCE: &str = "ling3 provisional pre-census decode graphs (#506)";
const SPARK_EXECUTION: &str = "ling3 provisional Spark execution owners (#505 census)";

/// Header-exact inventories the recipe places.
#[derive(Debug, Clone)]
pub struct Inventory {
    pub gpus: usize,
    pub sparks: usize,
    pub spark_k4: bool,
    /// Target arena per coordinator GPU.
    pub targets: Vec<WeightArenaLayout>,
    /// Routed layers in onboarding order (`layers[..n]` onboard).
    pub routed: Vec<RoutedLayer>,
    /// The NextN drafter's arena and its FP8 routed experts' arena, both on the head GPU.
    pub mtp: Option<(WeightArenaLayout, WeightArenaLayout)>,
    /// Sizing only. Both backings belong to the same still encoder.
    pub vision: Option<(Location, crate::families::ling3::vision::LingVisionPlan)>,
}

/// One admission request's settings.
#[derive(Debug, Clone)]
pub struct Settings {
    pub context: p::Context,
    pub pool: Option<u64>,
    pub target: Option<u64>,
    /// KDA state slots (`CONCURRENCY`).
    pub slots: u64,
    /// Device-resident retained marks.
    pub marks: u64,
    pub decode_rows: u64,
    pub device_sampling: bool,
    pub target_head: p::serving::BlasHead,
    pub prefill: p::PrefillShape,
    pub prefill_members: workspace::PrefillMembers,
    pub record: cuteafd_core::MlaKvLayout,
    pub state: KdaState,
    pub onboard: p::Pin<u64>,
    /// Resolved NextN depth determines the verify prewarm ladder. Zero disables drafting.
    pub mtp_depth: usize,
    pub vision: bool,
    pub graphs: bool,
    pub graph_buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    /// Host-tier prefix quota and chunk.
    pub host_prefix: Option<(u64, u64)>,
    pub replies: cuteafd_core::spark_reply::SparkReplyFormats,
    /// Wire ingress for Spark-hosted routed layers (`Bf16` for EXL3 K4, `Fp8K32` for official FP8).
    pub spark_ingress: cuteafd_core::SparkIngress,
    pub weight_limit: Option<placement::ResidentWeights>,
    pub peer_diagnostics: bool,
}

/// Keep placement and the daemon's Auto decision synchronized.
pub const BUCKETS_QUALIFIED: bool = false;

/// #767, SM120 K4 revision 42ac67f2. Decode only (#27431, #27433): 3,056 startup
/// captures held 402 MiB from Ready through short and 32K C1 and C4/C16.
/// No decode step added captures. The 40 MiB adaptive margin already
/// includes doubling the 20 MiB largest observed growth.
/// With three drafts (#33799, #33807), 560 steps installed 13,360 graphs.
/// The unclamped 44 MiB adaptive margin bounds twice the settlement growth,
/// so the 20% term wins (2,148 MiB soft, 2,192 MiB hard).
pub(crate) fn measured_graph_layout(cfg: &Ling3Config, gpus: usize, sparks: usize, k4: bool, s: &Settings)
    -> Option<placement::graph_reserve::WorkingSet> {
    use placement::graph_reserve::WorkingSet;
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    let exact = match s.graph_buckets {
        BucketsMode::On => false,
        BucketsMode::Auto => !BUCKETS_QUALIFIED,
        BucketsMode::Off => true,
    };
    // The head program is captured. Token selection follows the head, and retained
    // marks only size prefix storage. Neither enters execution::section_key.
    let matches = s.graphs && exact && s.target_head.lt() && gpus == 1 && sparks == 4 && k4
        && !s.vision && s.prefill.rows == 2752 && s.prefill.waves == 3
        && s.slots == 16 && s.decode_rows == 64 && s.context.maximum == 262_144
        && s.record == cuteafd_core::MlaKvLayout::Fp8 && s.state == KdaState::F32
        && s.spark_ingress == cuteafd_core::SparkIngress::Bf16 && !s.replies.can_compress()
        && cfg.dense_intermediate == 10240 && cfg.shared_intermediate == 1280 && cfg.moe_intermediate == 1280
        && cfg.layers == 72 && cfg.hidden == 4096
        && cfg.vocab == 157_184 && cfg.heads == 64 && cfg.experts == 512 && cfg.topk == 8
        && cfg.q_lora_rank == 1536 && cfg.kv_lora_rank == 512 && cfg.kda_head_dim == 128
        && cfg.first_dense == 4 && cfg.mla_layers().into_iter().eq((7..72).step_by(8));
    if !matches { return None; }
    match s.mtp_depth {
        0 => Some(WorkingSet { w1: 402 << 20, step_growth: 0, capture_growth: 20 << 20 }),
        3 => Some(WorkingSet { w1: 1790 << 20, step_growth: 22 << 20, capture_growth: 22 << 20 }),
        _ => None,
    }
}

pub fn graph_policy(cfg: &Ling3Config, inv: &Inventory, s: &Settings, gpu: usize, onboard: usize)
    -> Result<placement::graph_reserve::Resolved, placement::graph_reserve::Error> {
    use placement::graph_reserve::{current_envelope_bytes, current_working_set, disabled};

    if !s.graphs { return Ok(disabled(gpu)); }
    if onboard == 0 {
        if let Some(measured) = measured_graph_layout(cfg, inv.gpus, inv.sparks, inv.spark_k4, s) {
            return current_working_set(gpu, measured);
        }
    }
    current_envelope_bytes(gpu, PROVISIONAL_GRAPHS[inv.gpus - 1])
}

fn invalid(what: impl Into<String>) -> Refusal { Refusal::InvalidFact(what.into()) }

fn refusal(error: anyhow::Error) -> Refusal { invalid(format!("ling3: {error:#}")) }

fn fixed(id: impl Into<String>, location: Location, bytes: u64, lifetime: Lifetime, category: Category,
    group: &str, maximum: u64) -> Option<Component> {
    (bytes > 0).then(|| Component::allocation(Allocation::buffer(id, location, bytes, lifetime, category, group),
        ByteCurve::fixed(bytes, maximum), false, maximum))
}

fn when(mut components: Vec<Component>, activation: &Activation) -> Vec<Component> {
    for component in &mut components { component.activation = activation.clone(); }
    components
}

/// The ordered onboarding counts: every prefix of the routed layers.
pub fn counts(inv: &Inventory) -> Vec<usize> { (0..=inv.routed.len()).collect() }

/// MLA page curve over a rank's `page_bytes` (every owned layer's page): one
/// backing per owned layer, each rounding its own request.
pub fn mla_curve(page_bytes: u64, backings: u64, maximum: u64) -> ByteCurve {
    ByteCurve::paged(page_bytes, page_bytes, p::SM120_ALLOCATION_GRANULARITY_BYTES, backings, maximum)
}

/// Pool bytes per page on `gpu`: its target MLA layers plus the MTP layer on the head.
pub fn page_bytes(cfg: &Ling3Config, s: &Settings, gpu: usize, gpus: usize) -> u64 {
    let mla = MlaPages::new(cfg, gpu, gpus, s.record);
    let mtp = if s.mtp_depth > 0 && gpu == head_rank(gpus) { cache::mtp_page_bytes(cfg, s.record) } else { 0 };
    mla.page_bytes() + mtp
}

/// Peak live CUDA streams per coordinator GPU: compute lane, KDA zeroing,
/// PrefixCopies, plus PeerExchange abort publisher on a pair, Spark intake
/// on GPU 0 when Sparks serve, and HostCopyEngine store/restore on every GPU
/// when host prefix offload is active.
pub fn live_streams(gpus: usize, gpu: usize, sparks: usize, host_prefix: bool) -> u64 {
    3 + u64::from(gpus == 2) + u64::from(gpu == 0 && sparks > 0) + 2 * u64::from(host_prefix)
}

/// Coordinator and Spark components, variables and requirements of one request.
pub fn contract(cfg: &Ling3Config, inv: &Inventory, s: &Settings, maximum: u64) -> Result<p::Contract, Refusal> {
    let gpus = inv.gpus;
    if !matches!(gpus, 1 | 2) || inv.targets.len() != gpus || s.slots == 0 || maximum == 0 {
        return Err(invalid("ling3 runs on one or two coordinator GPUs with positive state slots and pool"));
    }
    cache::check_record(s.record, s.decode_rows).map_err(refusal)?;
    let members = s.prefill_members.count();
    if members > s.slots || (members > 1 && (s.mtp_depth > 0 || s.vision || s.record.is_bms())) {
        return Err(invalid("Ling packed prefill requires one slot per member and plain text without NextN or BMS"));
    }
    let head = head_rank(gpus);
    let page_rows = cache::PAGE_ROWS;
    let rows = s.prefill.rows;
    // All wave slots can be open before the first unit commits. BMS launch
    // rows and slot tables span the whole issue, as does the MTP hidden capture.
    // Open pages remain per request and resident MLA layer.
    let span = rows.checked_mul(s.prefill.waves).ok_or(Refusal::Overflow("Ling prefill span"))?;
    let mut components = Vec::new();
    let live = Lifetime::TARGET;
    for gpu in 0..gpus {
        let location = Location::coordinator(gpu as u8);
        let at = |name: &str| format!("ling3.r{gpu}.{name}");
        components.extend(p::weight_arena_components(&inv.targets[gpu], location, Lifetime::RESIDENT, maximum,
            MemoryKind::Weights)?);
        let kda = KdaLayout::new(cfg, gpus, s.state).map_err(refusal)?;
        let mla = MlaPages::new(cfg, gpu, gpus, s.record);
        let step = RankStep { cfg, kda, ranks: gpus as u64, mla: mla.layers > 0, context: s.context.maximum,
            drafter: s.mtp_depth > 0 };
        let slot = kda.slot_bytes().map_err(refusal)?;
        let mul = |a: u64, b: u64, what| a.checked_mul(b).ok_or(Refusal::Overflow(what));
        let mut owners = vec![
            (at("kda.state"), mul(s.slots, kda.recurrent_slot_bytes().map_err(refusal)?, "KDA state")?, Category::Kv,
                "KDA recurrent state (CONCURRENCY slots)"),
            (at("kda.conv"), mul(s.slots, kda.conv_slot_bytes().map_err(refusal)?, "KDA conv")?, Category::Kv,
                "KDA short-conv state (CONCURRENCY slots)"),
            (at("kda.marks"), mul(s.marks, slot, "KDA marks")?, Category::Prefix, "KDA retained prefix marks"),
            (at("mla.open_marks"), mul(s.marks, mla.mark_bytes(), "MLA open marks")?, Category::Prefix,
                "MLA retained open-page rows"),
            (at("kda.scratch"), kda.decode_scratch_bytes(s.decode_rows).map_err(refusal)?, Category::Workspace,
                "KDA decode core scratch"),
            (at("decode"), step.decode_bytes(s.decode_rows).map_err(refusal)?, Category::Workspace,
                "decode/verify step planes and program scratch"),
        ];
        if s.mtp_depth > 0 {
            owners.push((at("kda.replay"), kda.replay_bytes(s.decode_rows).map_err(refusal)?, Category::Kv,
                "KDA verify replay records (DECODE_ROWS)"));
        }
        for wave in 0..s.prefill.waves {
            owners.push((at(&format!("unit.{wave}")), step.total(s.prefill_members.phase(), rows).map_err(refusal)?, Category::Workspace,
                "prefill unit planes and program scratch"));
        }
        for (name, bytes) in placement::bms::BmsCharges::owners_for(s.record, mla.layers, s.slots, s.decode_rows, span)
            .map_err(|error| invalid(format!("ling3 BMS owners: {error}")))? {
            owners.push((at(&format!("bms.{name}")), bytes, Category::Kv, "BMS staging and seal owners"));
        }
        if gpus == 2 {
            // The pair exchange's receive slots: an attention and an FFN slot of F32 hidden rows
            // per lane (each prefill wave slot and the decode step), `workspace::peer_slots`.
            let receive = usize::try_from(rows.max(s.decode_rows) * cfg.hidden as u64 * 4)
                .map_err(|_| Refusal::Overflow("ling3 peer exchange"))?;
            let slots = usize::try_from(workspace::peer_slots(s.prefill.waves))
                .map_err(|_| Refusal::Overflow("ling3 peer exchange"))?;
            components.extend(p::serving::abortable_peer_components(&at("peer"), "TP2 peer exchange",
                location, live, &vec![receive; slots], s.peer_diagnostics, maximum)?);
        }
        if gpu == head {
            owners.push(("ling3.head.blas".into(), cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64,
                Category::Workspace, "target vocabulary head cuBLAS workspace"));
            owners.push(("ling3.head.logits".into(), s.decode_rows * cfg.vocab as u64 * 4, Category::Workspace,
                "target vocabulary logits"));
        }
        for (id, bytes, category, group) in owners {
            components.extend(fixed(id, location, bytes, live, category, group, maximum));
        }
        if mla.layers > 0 {
            let id = at("mla.pages");
            let bytes = mla.page_bytes();
            components.push(Component::allocation(Allocation::buffer(&id, location, bytes, live, Category::Kv,
                "MLA records"), mla_curve(bytes, mla.layers, maximum), false, maximum));
        }
        // Compute, KDA zeroing and PrefixCopies live even without retention.
        // PeerExchange adds one abort publisher stream per GPU on a pair;
        // Spark intake adds one on GPU 0 when Sparks serve; host prefix adds
        // its store/restore pair on every GPU.
        let streams = live_streams(gpus, gpu, inv.sparks, s.host_prefix.is_some());
        let slabs = p::cuda_stream_slab_bytes(streams)?;
        components.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(slabs, maximum),
            kind: ComponentKind::PhysicalAllowance(p::Allowance { location, bytes: slabs,
                lifetime: Lifetime::RESIDENT, assumed: false,
                source: format!("ling3/driver-stream-slabs/gpu{gpu} ({streams} live streams)") }) });
    }
    // TP2 residual hops reuse the PeerExchange slots charged above.
    components.extend(p::serving::SelectorOwners { location: Location::coordinator(head as u8),
        capacity: usize::try_from(s.decode_rows).map_err(|_| Refusal::Overflow("ling3 selector"))?,
        vocab: cfg.vocab, device_sampling: s.device_sampling }
        .allocations("selector", p::serving::ServingOwners::LIFETIME)?.into_iter()
        .map(|owner| { let bytes = owner.bytes; Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum) }));
    if let Some((quota, chunk)) = s.host_prefix {
        components.extend(p::serving::HostPrefixOwners { quota_bytes: quota, chunk_bytes: chunk }
            .allocations("ling3.host-prefix", p::serving::ServingOwners::LIFETIME)?.into_iter()
            .map(|owner| { let bytes = owner.bytes; Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum) }));
    }
    let mut variables = vec![
        Variable::AttentionProfiles { layers: (0..cfg.layers).collect(), values: vec![modes(cfg, gpus)] },
        Variable::Prefill(vec![s.prefill]),
        Variable::Lanes(vec![1]),
    ];
    let spark = |rank: usize| Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
    // Native NextN drafter: its own arena, MLA pages, scratch and 512 routed experts, whole on
    // the head GPU. They stay FP8 beside a K4 backbone, whose Spark banks do not decode them.
    if let Some((arena, experts)) = inv.mtp.as_ref().filter(|_| s.mtp_depth > 0) {
        variables.push(Variable::DraftHome(vec![head as u8]));
        let location = Location::coordinator(head as u8);
        let draft = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        components.extend(p::weight_arena_components(arena, location, draft, maximum, MemoryKind::DrafterWeights)?);
        let draft_page = cache::mtp_page_bytes(cfg, s.record);
        components.push(Component::allocation(Allocation::buffer("ling3.mtp.pages", location, draft_page, draft,
            Category::Drafter, "MTP MLA records and pending-hidden sidecars"), mla_curve(draft_page, 1, maximum), false,
            maximum));
        components.extend(fixed("ling3.mtp.scratch", location, workspace::mtp_bytes(cfg, s.decode_rows, span,
            s.context.maximum).map_err(refusal)?,
            draft, Category::Drafter, "MTP step workspace and prefill hidden capture", maximum));
        // Each destination plane has its own pinned buffer and driver mapping.
        for (plane, bytes) in workspace::mtp_uploads(cfg, s.decode_rows, s.context.maximum).map_err(refusal)? {
            components.extend(fixed(format!("ling3.mtp.uploads.{plane}"), Location::PINNED, bytes, draft,
                Category::Staging, "MTP ordered uploads", maximum));
        }
        // NextN stages its own pages. Catch-up consumes the hidden capture in
        // serial DECODE_ROWS steps, never as interleaved target waves.
        for (name, bytes) in placement::bms::BmsCharges::owners_for(s.record, 1, s.slots, s.decode_rows, s.decode_rows)
            .map_err(|error| invalid(format!("ling3 MTP BMS owners: {error}")))? {
            components.extend(fixed(format!("ling3.mtp.bms.{name}"), location, bytes, draft, Category::Drafter,
                "MTP BMS staging and seal owners", maximum));
        }
        components.extend(p::weight_arena_extent_components("ling3.mtp.experts", experts.bytes() as u64, location,
            draft, maximum, MemoryKind::DrafterWeights)?);
        let (scratch, output) = workspace::rtx_fp8_workspace(cfg);
        for (name, bytes) in [("scratch", scratch), ("output", output)] {
            components.extend(fixed(format!("ling3.mtp.experts.{name}"), location, bytes, draft, Category::Drafter,
                "MTP routed expert workspace", maximum));
        }
    }
    // NextN launches the target's own head on the same thread. Only the
    // media worker borrows a separate GEMM handle, on the selected device.
    let mut blas = vec![p::serving::BlasOwners {
        name: "Ling vocabulary".into(), process: "coordinator".into(), thread: "ling3/blas/serve".into(),
        location: Location::coordinator(head as u8), gemm: s.target_head.gemm(), lt: s.target_head.lt(),
        lifetime: live, activation: Activation::always(),
    }];
    if s.vision {
        let (location, tower) = inv.vision.as_ref().ok_or_else(|| invalid("missing Ling still tower inventory"))?;
        let local = matches!(location.device, Device::Coordinator(_));
        let media = p::serving::BlasOwners {
            name: "Ling still tower".into(), process: if local { "coordinator" } else { "worker" }.into(),
            thread: "ling3/blas/media".into(), location: *location, gemm: true, lt: false,
            lifetime: live, activation: Activation::always(),
        };
        if local {
            blas.push(media);
        } else {
            components.extend(p::serving::blas_components("sm_121", &[media], maximum, p::PhaseOrder::TARGET_THEN_DRAFT)?);
        }
        let uploads = workspace::image_uploads(cfg.hidden, rows, s.prefill.waves).map_err(refusal)?;
        components.extend(fixed(workspace::IMAGE_UPLOAD_OWNER, Location::PINNED,
            uploads.capacity_bytes().map_err(refusal)? as u64, live, Category::Staging,
            "Ling still image row uploads", maximum));
        let weights = &tower.weights;
        match *location {
            Location { device: Device::Spark(rank), domain: Domain::Managed } if usize::from(rank) < inv.sparks => {
                let bytes = weights.bytes() as u64;
                components.extend(fixed(weights.id(), *location, bytes, Lifetime::RESIDENT,
                    Category::Weights, "vision tower and projector", maximum));
                if bytes > 0 {
                    components.push(Component {
                        activation: Activation::always(),
                        bytes: ByteCurve::fixed(bytes, maximum),
                        kind: ComponentKind::DriverPageTables {
                            model: cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena,
                            location: *location,
                            lifetime: Lifetime::RESIDENT,
                            backing: weights.id().to_owned(),
                        },
                    });
                }
            }
            Location { device: Device::Coordinator(gpu), domain: Domain::Device } if usize::from(gpu) < gpus => {
                components.extend(p::weight_arena_components(weights, *location, Lifetime::RESIDENT, maximum,
                    MemoryKind::Weights)?);
            }
            _ => return Err(invalid("Ling vision owner outside selected topology")),
        }
        let scratch_bytes = tower.scratch.bytes() as u64;
        components.extend(fixed(tower.scratch.id(), *location, scratch_bytes, live,
            Category::Workspace, "Ling still tower and external projector scratch (provisional #510)", maximum));
        if matches!(location.device, Device::Spark(_)) && scratch_bytes > 0 {
            components.push(Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(scratch_bytes, maximum),
                kind: ComponentKind::DriverPageTables {
                    model: cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena,
                    location: *location,
                    lifetime: live,
                    backing: tower.scratch.id().to_owned(),
                },
            });
        }
    }

    components.extend(p::serving::blas_occupancy(p::serving::blas_components(
        "sm_120", &blas, maximum, p::PhaseOrder::TARGET_THEN_DRAFT)?));

    // Onboarding: one ordered prefix profile; the rest stay on the Spark ranks.
    let counts = counts(inv);
    let onboard = variables.len();
    variables.push(Variable::Onboard { layers: inv.routed.iter().map(|l| l.layer).collect(),
        destination: (0..gpus as u8).collect(), counts: counts.clone() });
    if s.graphs {
        for gpu in 0..gpus {
            // Auto may fall back to RTX onboarding. Only the zero-layer choice has a census.
            let policy = |count| graph_policy(cfg, inv, s, gpu, count)
                .map_err(|error| invalid(format!("ling3 graph reserve: {error}")));
            let mut charge = |graph: placement::graph_reserve::Resolved, activation| {
                let assumed = graph.growth_headroom.is_none() && !graph.is_user_total();
                let source = if assumed { GRAPH_SOURCE } else { graph.source };
                let allowance = p::Allowance { location: Location::coordinator(gpu as u8), bytes: graph.bytes,
                    lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth },
                    source: placement::graph_reserve::source(&format!("ling3.graphs.{gpu}; {source}")), assumed };
                components.push(Component { activation, bytes: ByteCurve::fixed(graph.bytes, maximum),
                    kind: ComponentKind::Allowance(allowance) });
            };
            match s.onboard {
                // Never resolve the working-set policy for a pinned nonzero count.
                p::Pin::Exact(n) => charge(policy(n as usize)?, Activation::always()),
                p::Pin::Auto if measured_graph_layout(cfg, gpus, inv.sparks, inv.spark_k4, s).is_some() => {
                    charge(policy(0)?, Activation::choice(onboard, 0));
                    let clauses = (1..counts.len()).map(|option| vec![p::Choice { variable: onboard, option }]).collect();
                    charge(policy(1)?, Activation { clauses });
                }
                p::Pin::Auto => charge(policy(0)?, Activation::always()),
            }
        }
    }
    if inv.sparks > 0 {
        variables.push(Variable::ExpertHome { layers: inv.routed.iter().map(|l| l.layer).collect(),
            rank_sets: vec![(0..inv.sparks as u8).collect()] });
    }
    let mut requires = Vec::new();
    let width = |layer: usize, rank: usize| cuteafd_core::tp_units::LayerShard::new(cfg.moe_intermediate,
        crate::families::ling3::weights::BLOCK, layer, inv.sparks, rank).map(|shard| shard.width as u64)
        .map_err(|error| invalid(format!("ling3 Spark slice: {error:?}")));
    // Decode stays on the fixed class brick (m80 EXL3 / m64 FP8). The family decides which
    // prefill capacities are admitted; unsupported geometries retain the sizing-only forecast.
    let release_shape = (cfg.hidden, cfg.experts, cfg.topk, cfg.moe_intermediate) == (4096, 512, 8, 1280);
    let spark_exec = if release_shape && inv.sparks > 0 {
        if inv.spark_k4 {
            let decode = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY as u64;
            let prefill = crate::plan::families::ling3::prefill_limits(inv.sparks).max_unit_rows;
            (s.decode_rows <= decode && rows <= decode.max(prefill)).then(|| {
                crate::plan::families::ling3::spark_executions(s.decode_rows as u32, rows, s.prefill.waves)
                    .map_err(refusal)
            }).transpose()?
        } else {
            let export = cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u64;
            (s.decode_rows <= export && rows <= export).then(|| {
                crate::plan::families::ling3::spark_executions_fp8(s.decode_rows as u32, rows, s.prefill.waves)
                    .map_err(refusal)
            }).transpose()?
        }
    } else { None };
    let layers = cfg.routed_layers();
    for (option, &count) in counts.iter().enumerate() {
        let activation = Activation::choice(onboard, option);
        let remote = count < inv.routed.len();
        // Every Spark rank serves at least one layer; without Sparks every layer onboards.
        if remote != (inv.sparks > 0) {
            requires.push(p::Requires { when: p::Choice { variable: onboard, option }, any_of: vec![] });
            continue;
        }
        if count > 0 {
            let mut classes = std::collections::BTreeSet::new();
            for &layer in &layers[..count] {
                classes.insert(crate::families::ling3::routed::layer_slice(cfg, layer, gpus, 0).map_err(refusal)?.class);
            }
            let bank_count = classes.len();
            let expert_width = (cfg.moe_intermediate / gpus) as u64;
            let rtx_workspace = if inv.spark_k4 {
                workspace::rtx_exl3_workspace(cfg, expert_width, bank_count)
            } else {
                let (scratch, output) = workspace::rtx_fp8_workspace_for(cfg, expert_width);
                scratch + output
            };
            for gpu in 0..gpus {
                let mut packed = crate::families::ling3::weights::Packed::default();
                for layer in &inv.routed[..count] { packed.extend(if gpus == 1 { layer.whole } else { layer.halves }); }
                let location = Location::coordinator(gpu as u8);
                components.extend(when(p::weight_arena_extent_components(&format!("ling3.r{gpu}.experts.{count}"),
                    packed.bytes(), location, Lifetime::RESIDENT, maximum, MemoryKind::Experts)?, &activation));
                components.extend(when(fixed(format!("ling3.r{gpu}.experts.{count}.workspace"), location,
                    rtx_workspace, live, Category::Workspace,
                    "onboarded RTX routed-expert workspace", maximum)
                    .into_iter().collect(), &activation));
            }
        }
        if remote {
            use crate::{families::ling3::routed::LingRoutedFormat, families::ling3::routed::LingRoutedRole};
            use crate::plan::experts::ling::{ling_bank_recipe, LingHome};
            if let Some(executions) = &spark_exec {
                let format = if inv.spark_k4 { LingRoutedFormat::Exl3K45Mul1 } else { LingRoutedFormat::Fp8 };
                let banks = ling_bank_recipe(cfg, format,
                    LingHome { world: if count == 0 { 0 } else { gpus }, layers: &layers[..count] },
                    LingHome { world: inv.sparks, layers: &layers[count..] }).map_err(refusal)?;
                for (rank, banks) in banks.ranks(LingRoutedRole::Spark).iter().enumerate() {
                    let workspace = if inv.spark_k4 {
                        workspace::spark_k4_workspace(banks, executions)
                    } else {
                        workspace::spark_fp8_workspace(cfg, banks, executions)
                    }.map_err(refusal)?;
                    for (name, bytes) in [("execution", workspace.device_bytes), ("staging", workspace.pinned_bytes)] {
                        components.extend(when(fixed(format!("ling3.spark{rank}.experts.{count}.{name}"), spark(rank), bytes,
                            live, Category::Workspace, "Ling class programs and route staging", maximum)
                            .into_iter().collect(), &activation));
                    }
                }
            }
            for rank in 0..inv.sparks {
                let mut packed = crate::families::ling3::weights::Packed::default();
                for layer in &inv.routed[count..] { packed.extend(layer.spark[rank]); }
                let bytes = WeightArenaLayout::spark_backing_bytes(packed.bytes()).map_err(refusal)?;
                let id = format!("ling3.spark{rank}.experts.{count}");
                components.extend(when(fixed(&id, spark(rank), bytes, Lifetime::RESIDENT, Category::Experts,
                    "routed experts (LayerShard intermediate slices)", maximum).into_iter().collect(), &activation));
                components.push(Component { activation: activation.clone(), bytes: ByteCurve::fixed(bytes, maximum),
                    kind: ComponentKind::DriverPageTables { model: DriverPageTableModel::Sm121Arena,
                        location: spark(rank), lifetime: Lifetime::RESIDENT, backing: id } });
            }
        }
    }
    if inv.sparks > 0 {
        let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
            .ok_or(Refusal::Overflow("Spark runtime residual"))?;
        for rank in 0..inv.sparks {
            if spark_exec.is_none() {
                let widest = inv.routed.iter().map(|layer| width(layer.layer, rank)).collect::<Result<Vec<_>, _>>()?
                    .into_iter().max().unwrap_or(0);
                components.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(0, maximum),
                    kind: ComponentKind::Allowance(p::Allowance { location: spark(rank),
                        bytes: workspace::spark_execution_bytes(cfg, rows, s.prefill.waves, s.decode_rows, widest),
                        lifetime: live, source: format!("{SPARK_EXECUTION}: ling3.spark{rank}.execution"), assumed: true }) });
            }
            components.extend(fixed(format!("ling3.spark{rank}.runtime"), spark(rank), runtime, Lifetime::RESIDENT,
                Category::Runtime, cuteafd_core::memory_layout::spark_runtime_reserve_group(), maximum));
        }
        // Prepared links charge coordinator buffers. Each selected worker also
        // owns rings and a shared intake/exchange across its connections.
        let links = spark_link(cfg, inv.sparks, s)?;
        let endpoints: Vec<_> = links.iter().map(|link| link.geometry().endpoints.endpoint).collect();
        let working = placement::SparkWorkingSet { rtx_layers: Vec::new(), spark_layers: layers,
            spark_ranks: inv.sparks, prefill_lanes: 1 };
        let rings = links.first().ok_or_else(|| invalid("missing Ling Spark endpoint"))?.geometry().endpoints.rings;
        for rank in working.selected_ranks() {
            for (name, bytes) in worker_transport(&working, rank, geometry(cfg), &endpoints, rings)? {
                components.extend(fixed(format!("ling3.spark{rank}.io.{name}"), spark(rank), bytes,
                    live, Category::Transport, name, maximum));
            }
        }
        for link in links {
            components.extend(link.components(maximum)?);
        }
    }
    // Allowance curves carry their own bytes.
    for component in &mut components {
        if let ComponentKind::Allowance(allowance) | ComponentKind::PhysicalAllowance(allowance) = &component.kind {
            component.bytes = ByteCurve::fixed(allowance.bytes, maximum);
        }
    }
    p::fixed_request_tails(&mut components, maximum, &["weight arena", "MLA records", "MTP MLA records"])?;
    // Large selector planes already have independent tails above. The remaining
    // planes share driver blocks with all other small requests in this selection.
    components.extend(p::pooled_small_request_selections(&components, &variables,
        p::PhaseOrder::TARGET_THEN_DRAFT, maximum)?);
    let mut contract = p::Contract {
        phase_order: p::PhaseOrder::TARGET_THEN_DRAFT,
        spark_reply_formats: (inv.sparks > 0).then(|| cuteafd_core::spark_reply::SparkReplyFormats {
            prefill: Some(s.replies.prefill(false)), decode: Some(s.replies.decode()) }),
        resident_weight_limit: s.weight_limit,
        page_rows,
        pool_page_multiple: 1,
        maximum_pages: maximum,
        gpus,
        variables,
        requires,
        components,
    };
    contract.add_driver_page_tables();
    Ok(contract)
}

/// Read the admitted onboarded RTX expert workspace on `gpu` for the selected onboarding count.
pub fn rtx_expert_workspace(plan: &p::ResolvedPlan, gpu: usize, onboard: usize) -> anyhow::Result<u64> {
    let id = format!("ling3.r{gpu}.experts.{onboard}.workspace");
    plan.facts.allocations.iter()
        .find(|a| a.id == id && a.location.device == Device::Coordinator(gpu as u8))
        .map(|a| a.bytes)
        .ok_or_else(|| anyhow::anyhow!("missing admitted Ling RTX expert workspace owner {id}"))
}

/// Read the two retained workspace owners from the selected onboarding profile.
/// A forecast alone cannot authorize a worker launch.
pub fn spark_execution_owners(plan: &p::ResolvedPlan, sparks: usize, onboard: usize)
    -> anyhow::Result<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>> {
    (0..sparks).map(|rank| {
        let bytes = |name: &str| {
            let id = format!("ling3.spark{rank}.experts.{onboard}.{name}");
            plan.facts.allocations.iter().find(|a| a.id == id && a.location.device == Device::Spark(rank as u8))
                .map(|a| a.bytes).ok_or_else(|| anyhow::anyhow!("missing admitted Ling owner {id}"))
        };
        Ok(cuteafd_core::expert_geometry::SparkWorkspaceBytes {
            device_bytes: bytes("execution")?, pinned_bytes: bytes("staging")? })
    }).collect()
}

/// Layer modes: everything on one GPU; on a pair KDA heads split and each MLA
/// layer is whole on its alternating owner with split FFN neurons.
pub fn modes(cfg: &Ling3Config, gpus: usize) -> Vec<LayerMode> {
    (0..cfg.layers).map(|layer| match (gpus, cfg.attention[layer]) {
        (1, _) => WHOLE,
        (_, crate::families::ling3::Ling3Attention::Kda) => LayerMode::HeadSplit,
        (_, crate::families::ling3::Ling3Attention::Mla) => LayerMode::Whole {
            gpu: cache::mla_owner(cfg, layer, gpus).unwrap_or(0) as u8, ffn: FfnMode::Split },
    }).collect()
}

/// The executable placement a solve resolved: layer modes, expert homes
/// (ordered onboarding prefix, whole on one GPU or TP2 halves on a pair),
/// residual homes and hops, and every charged item per GPU.
pub fn execution(cfg: &Ling3Config, inv: &Inventory, s: &Settings, solved: &p::ResolvedPlan)
    -> Result<placement::Placement, Refusal> {
    use placement::{AttentionClass, AttentionPlacement, ExpertHome, ExpertRange, LayerAssignment};
    let gpus = inv.gpus;
    let modes = modes(cfg, gpus);
    if solved.decisions.attention != modes || solved.decisions.prefill != s.prefill || solved.decisions.lanes != 1 {
        return Err(invalid("ling3 resolved execution differs from the prepared contract"));
    }
    let local: Vec<usize> = solved.decisions.onboard_layers.iter().flatten().copied()
        .collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let count = local.len();
    if local.iter().ne(inv.routed[..count].iter().map(|l| &l.layer)) {
        return Err(invalid("ling3 resolved onboarding is not the declared ordered prefix"));
    }
    let pair = gpus == 2;
    let mut packed = crate::families::ling3::weights::Packed::default();
    for layer in &inv.routed[..count] { packed.extend(if pair { layer.halves } else { layer.whole }); }
    let layers = modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode,
        experts: if !cfg.is_moe(layer) { ExpertHome::Dense }
            else if local.contains(&layer) { if pair { ExpertHome::RtxTp2 } else { ExpertHome::RtxWhole { gpu: 0 } } }
            else { ExpertHome::Spark } }).collect();
    // F32 residuals use the already charged peer receive slots.
    let spec = placement::HopSpec { storage: placement::HopStorage::ReceiveSlots, row_bytes: cfg.hidden as u64 * 4,
        rows: s.prefill.rows.max(s.decode_rows), lanes: s.prefill.waves, entry_gpu: 0, head_gpu: head_rank(gpus) as u8,
        terminal: if gpus == 1 { placement::TerminalHome::AttentionOwner } else { placement::TerminalHome::Head } };
    let attention = if pair { AttentionPlacement::Layers } else { AttentionPlacement::Heads };
    let placement = placement::Placement {
        pool_tokens: solved.pool_tokens,
        pool_limits: placement::PoolLimits(vec![]),
        attention_placement: attention,
        attention_by_kind: vec![(AttentionClass::Kda, if pair { AttentionPlacement::Heads } else { attention }),
            (AttentionClass::Mla, attention)],
        peer_row_bytes: 0,
        onboard_layers: count,
        max_pool_tokens_no_onboard: None,
        layers,
        movables: Vec::new(),
        expert_ranges: (0..gpus).map(|_| if pair || count == 0 { ExpertRange { first: 0, layers: 0, peak_bytes: 0 } }
            else { ExpertRange { first: local[0], layers: count, peak_bytes: packed.bytes() } }).collect(),
        residual: placement::residual_homes(&modes, &spec).map_err(|error| invalid(format!("ling3 hops: {error}")))?,
        hops: placement::plan_hops(&modes, &spec).map_err(|error| invalid(format!("ling3 hops: {error}")))?,
        tp2: (pair && count > 0).then(|| placement::Tp2Range { first: local[0], layers: count,
            peak_bytes: [packed.bytes(); 2] }),
        draft_experts: inv.mtp.as_ref().filter(|_| s.mtp_depth > 0).map(|(_, experts)| {
            let gpu = head_rank(gpus) as u8;
            placement::DraftExpertPlacement { mode: LayerMode::Whole { gpu, ffn: if pair { FfnMode::Split } else { FfnMode::Owner } },
                experts: ExpertHome::RtxWhole { gpu }, layers: vec![cfg.mtp_layer()], arena_bytes: experts.bytes() as u64,
                unit_map_fingerprints: vec![experts.id().to_owned()] }
        }),
        items: (0..gpus).map(|gpu| solved.items(Location::coordinator(gpu as u8))).collect::<Result<_, _>>()?,
    };
    EXECUTOR.check(&placement).map_err(|error| invalid(format!("ling3 executor: {error}")))?;
    Ok(placement)
}

/// Ling's wire and process expert geometry. The activation is the unclamped class's: layers 64-71
/// take their limit from the checkpoint's class banks, never from this value.
pub fn geometry(cfg: &Ling3Config) -> cuteafd_core::ExpertGeometry {
    cuteafd_core::ExpertGeometry { hidden: cfg.hidden as u32, experts: cfg.experts as u32,
        topk: cfg.topk as u32, intermediate: cfg.moe_intermediate as u32, layers: cfg.layers as u32,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped }
}

/// The EXL3 workspace already owns input, routes and output. Match the four
/// additional allocations in spark_admission_budget_for_geometry.
pub(crate) fn worker_transport(working: &placement::SparkWorkingSet, rank: usize,
    geometry: cuteafd_core::ExpertGeometry, endpoints: &[cuteafd_core::SparkEndpoint],
    rings: cuteafd_core::SparkRings) -> Result<[(&'static str, u64); 4], Refusal> {
    let io = working.rank_endpoints_io(rank, geometry, endpoints, rings)
        .map_err(|error| invalid(format!("Ling Spark worker transport: {error:?}")))?;
    Ok([("rdma-rings", io.mapped_rings), ("host-expert-exchange", io.host_exchange),
        ("expert-row-indices", io.row_indices), ("endpoint-response-prefixes", io.endpoint_staging)])
}

/// The Spark endpoint on GPU 0 at the admitted unit (`Bf16` for EXL3, `Fp8K32` for official FP8).
pub fn spark_link(cfg: &Ling3Config, ranks: usize, s: &Settings) -> Result<Vec<placement::PreparedSparkLink>, Refusal> {
    use placement::{PreparedSparkLink, SparkEndpointOwners, SparkIntakeCandidates};
    let geometry = geometry(cfg);
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(ranks)
        .map_err(|error| invalid(error.to_string()))?;
    Ok(vec![PreparedSparkLink::endpoint("ling3.spark", 0, SparkEndpointOwners { ranks, geometry,
        endpoint: cuteafd_core::SparkEndpoint { ring_depth: None,
            capacity: u32::try_from(s.prefill.rows).map_err(|_| Refusal::Overflow("ling3 transport rows"))?,
            ingress: s.spark_ingress, partial_reply_bytes: None },
        rings },
        usize::try_from(s.prefill.waves).map_err(|_| Refusal::Overflow("ling3 transport waves"))?,
        true, true, SparkIntakeCandidates::Probed, s.replies.prefill(false), Lifetime::TARGET)?])
}

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, Refusal> { Ok(self.0.clone()) }
}

/// One joint solve: memory-bounded pool, then the contract at that domain.
pub fn solve(cfg: &Ling3Config, inv: &Inventory, s: &Settings, mut budgets: Vec<p::Budget>)
    -> Result<p::ResolvedPlan, Refusal> {
    let mut facts = placement::PoolFacts::new(s.context, s.pool.filter(|&n| n > 0), cache::PAGE_ROWS);
    facts.encoding_limit = Some(u32::MAX as u64);
    facts.target = s.target;
    for gpu in 0..inv.gpus {
        let budget = budgets.iter().find(|b| b.locations == [Location::coordinator(gpu as u8)])
            .ok_or_else(|| invalid(format!("ling3 has no rtx{gpu} budget")))?;
        facts.memory.push(placement::PoolMemory { available_bytes: budget.available()?,
            bytes_per_unit: page_bytes(cfg, s, gpu, inv.gpus) });
    }
    let pool = placement::prepare_pool(facts).map_err(|error| invalid(format!("ling3 pool: {error}")))?;
    let maximum = (pool.maximum_tokens() / cache::PAGE_ROWS).max(1);
    let mut contract = contract(cfg, inv, s, maximum)?;
    placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "ling3")?;
    let request = p::Request {
        context: s.context,
        pool: s.pool.filter(|&n| n > 0).map_or(p::Pin::Auto, p::Pin::Exact),
        onboard: s.onboard,
        prefill: p::Pin::Exact(s.prefill),
        operation: p::Operation::Serving,
        resident_weight_limit: s.weight_limit,
        spark_reply_formats: if inv.sparks > 0 { s.replies } else { Default::default() },
    };
    let named = owner_names(&contract);
    let prepared = Prepared(contract);
    // Keep automatic onboarding at 0 whenever the Spark ranks already hold every routed layer
    // (preserving existing 1-RTX KV headroom and prefill path until onboarding is qualified, #768).
    // Fall back to automatic onboarding when zero onboarded layers cannot fit on the Sparks.
    if s.onboard == p::Pin::Auto && inv.sparks > 0 {
        let mut zero = request.clone();
        zero.onboard = p::Pin::Exact(0);
        if let Ok(plan) = p::solve_prepared(zero, budgets.clone(), &prepared, &pool) {
            return Ok(plan);
        }
    }
    p::solve_prepared(request, budgets.clone(), &prepared, &pool)
        .map_err(|refusal| with_owners(refusal, &budgets, &named))
}

/// Whether every routed layer fits on the Spark ranks (`onboard == 0`) for the given Spark budgets.
/// Runs purely from headers and Spark capacities (zero CUDA state) so startup knows whether
/// automatic onboarding needs to preload RTX expert code modules during pre-weight inventory.
pub fn sparks_fit_all_routed(
    cfg: &Ling3Config,
    inv: &Inventory,
    s: &Settings,
    spark_bytes: &[u64],
    host: (u64, u64),
    headroom: u64,
) -> bool {
    if inv.sparks == 0 || spark_bytes.len() != inv.sparks {
        return false;
    }
    let mut budgets: Vec<p::Budget> = (0..inv.gpus)
        .map(|gpu| planned_budget(gpu as u8, 1u64 << 40))
        .collect();
    budgets.extend(spark_bytes.iter().enumerate().map(|(rank, &bytes)| spark_budget(rank as u8, bytes)));
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![Location::HOST, Location::PINNED],
        physical_bytes: host.0,
        logical_bytes: host.0,
        headroom,
        baseline: p::Baseline::Forecast {
            occupied: host.0.saturating_sub(host.1),
            source: "host memory".into(),
            assumed: false,
        },
    });
    let mut zero = s.clone();
    zero.onboard = p::Pin::Exact(0);
    solve(cfg, inv, &zero, budgets).is_ok()
}

/// One contract owner a capacity witness may name.
struct Owner {
    location: Location,
    name: String,
    lifetime: Lifetime,
    /// Charged by every candidate (unconditional), not only by some choices.
    always: bool,
}

/// Every owner the contract charges: allocation ids, allowance sources and
/// page-table backings with their lifetimes, the onboarding count of a
/// count-indexed owner written as `{n}`.
struct Owners { order: p::PhaseOrder, owners: Vec<Owner> }

fn owner_names(contract: &p::Contract) -> Owners {
    let generic = |id: &str| match id.split_once(".experts.") {
        Some((head, tail)) if tail.split('.').next().is_some_and(|n| n.parse::<usize>().is_ok()) =>
            format!("{head}.experts.{{n}}{}", tail.split_once('.').map_or(String::new(), |(_, rest)| format!(".{rest}"))),
        _ => id.to_owned(),
    };
    let owners = contract.components.iter().filter_map(|component| {
        let (location, name, lifetime) = match &component.kind {
            ComponentKind::Allocation { template, .. } => (template.location, generic(&template.id), template.lifetime),
            ComponentKind::Allowance(a) | ComponentKind::PhysicalAllowance(a) => (a.location, a.source.clone(), a.lifetime),
            ComponentKind::DriverPageTables { location, backing, lifetime, .. } =>
                (*location, format!("{} page tables", generic(backing)), *lifetime),
            _ => return None,
        };
        Some(Owner { location, name, lifetime, always: component.activation.clauses.iter().any(Vec::is_empty) })
    }).collect();
    Owners { order: contract.phase_order, owners }
}

/// The shared search reports a capacity witness by budget and phase without
/// the failing candidate's choices. Name the Ling owners live on that budget
/// in that phase: unconditional owners as contributors, and choice-dependent
/// owners (onboarding prefixes, Spark homes) marked `(if selected)`, since
/// only some candidates charge them.
fn with_owners(refusal: Refusal, budgets: &[p::Budget], named: &Owners) -> Refusal {
    match refusal {
        Refusal::Capacity { budget, phase, required, available, owners } if owners.is_empty() => {
            let locations = budgets.iter().find(|b| b.id == budget).map(|b| b.locations.clone()).unwrap_or_default();
            let live: Vec<&Owner> = named.owners.iter()
                .filter(|o| locations.contains(&o.location) && o.lifetime.contains(phase, named.order)).collect();
            let contributors: std::collections::BTreeSet<&str> =
                live.iter().filter(|o| o.always).map(|o| o.name.as_str()).collect();
            let possible: std::collections::BTreeSet<&str> = live.iter()
                .filter(|o| !o.always && !contributors.contains(o.name.as_str())).map(|o| o.name.as_str()).collect();
            let owners = contributors.into_iter().map(str::to_owned)
                .chain(possible.into_iter().map(|name| format!("{name} (if selected)"))).collect();
            Refusal::Capacity { budget, phase, required, available, owners }
        }
        Refusal::FullContextShortfall { context, requirement, tokens, limiting } => Refusal::FullContextShortfall {
            context, requirement, tokens, limiting: Box::new(with_owners(*limiting, budgets, named)) },
        other => other,
    }
}

/// Coordinator budget with a forecast CUDA context (no ling3 modules exist yet).
pub fn planned_budget(gpu: u8, bytes: u64) -> p::Budget {
    let context = placement::ArchContext::coordinator(bytes, None).context_bytes;
    p::Budget { id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu)], physical_bytes: bytes,
        logical_bytes: bytes, headroom: placement::reserve::gpu("ling3"),
        baseline: p::Baseline::Forecast { occupied: context,
            source: "SM120 CUDA context forecast; ling3 native modules are not built yet (#503)".into(), assumed: true } }
}

pub fn spark_budget(rank: u8, bytes: u64) -> p::Budget {
    p::Budget { id: format!("spark{rank}"), locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
        physical_bytes: bytes, logical_bytes: bytes, headroom: placement::reserve::spark(),
        baseline: p::Baseline::Forecast { occupied: 0, source: "Spark worker arena owned by the serving process".into(),
            assumed: false } }
}
