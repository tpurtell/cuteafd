//! DeepSeek V4 coordinator: one sequence prefilled from position 0 through the
//! exported programs, routed experts on the Spark ranks.
//!
//! This is the correctness path the serving engine grows from: every layer
//! runs the prototype's op sequence (mHC pre, producer, compressor, index
//! top-k, sparse MLA, wo, mHC post_pre, router, experts + shared FFN, mHC
//! post) and each stage's buffers are sized for the prompt. Prefill fuses each
//! FFN mHC post with the next layer's mHC pre into one post_pre ([`Close::Chain`]).
use super::live_rows;
use super::metadata::{self, StepTables, INDEX_PAGE_BYTES, MAIN_PAGE_BYTES};
use super::pool::{Placement, PoolShape};
use std::cell::{Cell, RefCell};
use super::weights::{LayerWeights, ModelWeights};
use crate::shared::launch_grid::Fp8QuantizeGrid;
use crate::shared::memory::{DeviceAllocation, HostAllocation, Tag};
use crate::shared::token_io::{DeviceLogits, TokenEmbedding};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use cuteafd_ffi::NativeLibrary;
use cuteafd_core::coordinator_programs::AttentionReductionPlan;
use cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config;
use crate::shared::spark_intake::SparkLink;
use cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
use cuteafd_transport::{
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
    ExpertV2SourceKind,
};
use crate::shared::peer_split::{PeerExchange, RankDevice, DIRECT};
use std::ffi::c_void;
use std::time::Instant;

mod context;
mod dspark;
mod tp2;
mod prefill;
mod packing;
#[cfg(test)]
mod packed_check;
#[cfg(test)]
mod warm_exchange_tests;
#[cfg(test)]
mod chain_tests;
pub use tp2::ExchangePolicy;
use tp2::Tp2State;
pub use dspark::DraftRequest;

/// Per-step and per-launch scratch: lanes, attention planes, router, sampler and expert wire rows.
pub(super) const WORKSPACE: Tag = Tag::workspace("v4/workspace");
/// Per-step table metadata: positions, destination slots, compact page tables.
pub(super) const STEP_TABLES: Tag = Tag::workspace("v4/workspace/step");
/// dSpark drafter per-step scratch: taps, main projection, draft ids and markov state.
pub(super) const DRAFT_WORKSPACE: Tag = Tag::drafter_workspace("v4/draft/workspace");
/// Target KV pools: window rings, C4/C128 page pools and compressor state.
pub(super) const KV: Tag = Tag::kv("v4/kv");
/// Peer/TP2 reply and reduce landings.
pub(super) const REDUCE_LANDING: Tag = Tag::transport("v4/transport/reduce");

#[derive(Clone)]
pub struct Dev<'a> {
    pub buffer: cuteafd_ffi::CuteafdDeviceBuffer,
    _owner: std::rc::Rc<DeviceAllocation<'a>>,
}

impl<'a> From<DeviceAllocation<'a>> for Dev<'a> {
    fn from(allocation: DeviceAllocation<'a>) -> Self {
        Self { buffer: allocation.buffer, _owner: std::rc::Rc::new(allocation) }
    }
}

impl<'a> Dev<'a> {
    fn slice(&self, offset: usize, bytes: usize) -> Self {
        assert!(offset.checked_add(bytes).is_some_and(|end| end <= self.buffer.bytes));
        // SAFETY: bounded view inside `self.buffer`; the shared owner outlives every view.
        let ptr = unsafe { self.buffer.ptr.cast::<u8>().add(offset) }.cast();
        Self { buffer: cuteafd_ffi::CuteafdDeviceBuffer { ptr, bytes, ..self.buffer },
            _owner: std::rc::Rc::clone(&self._owner) }
    }

    fn rows(&self, slot: usize, bytes: usize) -> Self {
        self.slice(slot * bytes, bytes)
    }
}

struct KvArena<'a> {
    layout: cuteafd_loader_deepseek::serving_capacity::V4KvLayout,
    owner: std::rc::Rc<DeviceAllocation<'a>>,
    _registration: cuteafd_ffi::memory_ledger::fault::ArenaRegistration,
}

impl<'a> KvArena<'a> {
    fn new(library: &'a NativeLibrary, layout: cuteafd_loader_deepseek::serving_capacity::V4KvLayout) -> Result<Self> {
        let registration = cuteafd_ffi::memory_ledger::fault::register_arena(cuteafd_ffi::memory_ledger::fault::Arena {
            id: "v4/kv".into(), kind: KV.kind, device: library.cuda_get_device()?, bytes: layout.bytes(),
            padding_bytes: layout.bytes() - layout.views().values().map(|r| r.len()).sum::<usize>(), tail_bytes: None,
            views: layout.views().iter().map(|(name, r)| cuteafd_ffi::memory_ledger::fault::ArenaView {
                name: name.clone(), offset: r.start, bytes: r.len(),
            }).collect(),
        });
        let owner = std::rc::Rc::new(DeviceAllocation::new(library, layout.bytes(), KV)?);
        registration.bind(owner.buffer.ptr as usize);
        library.cuda_zero_bytes(owner.buffer, owner.buffer.bytes)?;
        Ok(Self { layout, owner, _registration: registration })
    }

    fn view(&self, name: &str) -> Result<Dev<'a>> {
        let range = self.layout.view(name)?;
        let address = (self.owner.buffer.ptr as usize).checked_add(range.start).context("V4 KV view overflow")?;
        ensure!(address % 64 == 0 && range.end <= self.owner.buffer.bytes, "invalid V4 KV view");
        Ok(Dev { buffer: cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: address as *mut c_void, bytes: range.len(), ..self.owner.buffer
        }, _owner: self.owner.clone() })
    }
}

pub struct Engine<'a> {
    pub library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub cfg: DeepseekV4Config,
    pub weights: ModelWeights<'a>,
    pub family: &'static str,
    pub decode_rows: usize,
    /// Maximum live decode/verify batch rows admitted by `--decode-rows` (`<= decode_rows`).
    pub verify_rows: usize,
    /// Maximum rows per Spark decode handoff (`80` for Native MXFP4, `decode_rows` for EXL3/FP8).
    pub spark_decode_rows: usize,
    pub prefill_rows: usize,
    /// Export row capacity used for program names, independent of live unit cuts.
    pub prefill_kernel_rows: usize,
    pub prefill_waves: usize,
    /// Frozen outer intake; independent of live slots and compiled kernel rows.
    pub prefill_span_rows: usize,
    pub c128_width: usize,
    /// Longest sequence the exported programs' cache extents cover.
    pub max_context: usize,
    pub stream: *mut c_void,
    stream_owner: std::rc::Rc<crate::shared::memory::device::Stream<'a>>,
    quantize_grid: Fp8QuantizeGrid,
    attention_reduction: AttentionReductionPlan,
    pub shape: PoolShape,
    pools: Vec<LayerCache<'a>>,
    rope_window: Dev<'a>,
    rope_compressed: Dev<'a>,
    kv_arena: KvArena<'a>,
    /// Prefill and decode workspaces, reused across steps.
    prefill_workspace: RefCell<Option<Workspace<'a>>>,
    packed_row_cap: Cell<Option<usize>>,
    packed_programs: crate::shared::prefill_packing::ProgramInventory,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    pub profile: RefCell<Profile>,
    /// Decode segments on this rank, owned by the device-wide bounded cache.
    graphs: RefCell<crate::shared::decode_graph::GraphBank<GraphKey, GraphExec<'a>>>,
    /// The checked-in prewarm set's pinned geometries for this layout.
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    graph_pinned: RefCell<Vec<(usize, usize)>>,
    /// Whether this serve attaches Sparks, which selects the prewarm list.
    graph_sparks: Cell<bool>,
    /// Expert layers resident on this GPU (they skip the Spark exchange).
    pub local: RefCell<Option<super::local::LocalExperts<'a>>>,
    /// The token embedding table (resident on this GPU or read from its shard).
    pub embedding: TokenEmbedding<'a>,
    /// Benchmarks and token gates only: MoE layers run the shared expert alone.
    pub skip_routed: bool,
    /// This engine's GPU (rank 0 of a head split).
    pub device: i32,
    /// Program family of one GPU's share under a head split (`dsv4f2`, `dsv4p2`).
    split_family: Option<&'static str>,
    /// The head split's second GPU and the exchange between the two.
    peer: Option<V4Peer<'a>>,
    exchange: Option<PeerExchange<'a>>,
    tp2: Option<Tp2State<'a>>,
    terminal: Cell<crate::shared::peer_split::TerminalState>,
    exchange_policy: ExchangePolicy,
    /// C4 token-split attention (#58): the build's programs, set at construction (each GPU's C4
    /// pools then hold half the units, plus per-layer scratch pages), and once the peer is
    /// attached, its buffers and exchange (dropped before the head split's exchange, whose abort
    /// words it borrows).
    context_mode: Option<cuteafd_loader_deepseek::placement::families::deepseek_v4::V4Context>,
    context: Option<context::V4ContextSplit<'a>>,
    /// Per lane and rank: this step's context tables (gather and commit counts).
    context_units: RefCell<Vec<[context::ContextUnit; 2]>>,
    capture_only: std::cell::Cell<bool>,
    /// The startup warm's eager pass: run each prewarmed step once with no
    /// capture, outside executable residency, and without the Spark exchange.
    graph_warming: std::cell::Cell<bool>,
    graph_captures: std::cell::Cell<usize>,
    expert_graph_captures: std::cell::Cell<usize>,
    /// Captures the reserve could not hold, so they ran eagerly.
    graph_eager: std::cell::Cell<usize>,
    pub(super) graph_coverage: crate::shared::decode_graph::census::LaunchCoverage,
    expert_usage: Option<cuteafd_ffi::expert_usage::ExpertUsage<'a>>,
    /// Zero-waste `*d_live_rows` bucketed decode segments, resolved once at startup
    /// ([`Self::configure_decode_buckets`]).
    decode_buckets: Cell<bool>,
    /// Per rank: the step header's `live_rows` while a bucketed segment body records
    /// ([`LiveScope`]); null otherwise, so every other launch keeps its exact program.
    live_rows: [Cell<*const u32>; 2],
}

/// The second GPU of a two-GPU head split (rank 1): its share of every
/// backbone layer (half the heads' `w_q` rows and sinks, half the output
/// groups, half the shared expert), its copy of the caches and compressor
/// state (the replicated mHC, latent projection, compressors and indexer
/// keep them identical), RoPE tables, workspaces and decode graphs.
pub struct V4Peer<'a> {
    pub device: i32,
    pub stream: *mut c_void,
    stream_owner: std::rc::Rc<crate::shared::memory::device::Stream<'a>>,
    pub layers: Vec<LayerWeights<'a>>,
    pools: Vec<LayerCache<'a>>,
    rope_window: Dev<'a>,
    rope_compressed: Dev<'a>,
    kv_arena: KvArena<'a>,
    prefill_workspace: RefCell<Option<Workspace<'a>>>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    graphs: RefCell<crate::shared::decode_graph::GraphBank<GraphKey, GraphExec<'a>>>,
}

/// Exchange slot of layer `layer`, lane `lane`: its attention partials (`ffn`
/// false) or its FFN exchange (rank 1's shared-expert half, rank 0's routed +
/// shared sum), by layer parity.
fn slot(layer: usize, ffn: bool, lane: usize) -> usize {
    4 * lane + 2 * (layer % 2) + usize::from(ffn)
}

/// `exchange` result for a layer whose experts ran on this GPU.
const LOCAL_EXPERTS: usize = usize::MAX;
/// `exchange` result for a layer whose routed experts were skipped.
const SKIPPED_EXPERTS: usize = usize::MAX - 1;
/// `exchange` result for a decode layer whose Spark request ran in `<= spark_decode_rows`
/// chunks and already reduced `shared + routed` into `w.delta` (and consumed the reply slot).
const CHUNKED_SPARK_EXPERTS: usize = usize::MAX - 2;

/// Execution phase of a V4 step, driving kernel recipe selection (`m64`/`m128` vs
/// `m4096`) and decode-vs-prefill expert dispatch independently of row capacity
/// (so `--decode-rows 128 --prefill-rows 128` stays unambiguous).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepPhase {
    Decode,
    Prefill,
}

impl StepPhase {
    pub(super) const fn from_decode(decode: bool) -> Self {
        if decode { Self::Decode } else { Self::Prefill }
    }

    pub(super) const fn is_decode(self) -> bool {
        matches!(self, Self::Decode)
    }
}

pub(super) const fn kernel_rows_for_phase(
    phase: StepPhase,
    decode_rows: usize,
    prefill_kernel_rows: usize,
) -> usize {
    match phase {
        StepPhase::Decode => decode_rows,
        StepPhase::Prefill => prefill_kernel_rows,
    }
}

pub(super) fn router_scores_program_for_phase(phase: StepPhase, decode_rows: usize) -> String {
    if phase.is_decode() && decode_rows > 64 {
        format!("router_scores_m{decode_rows}")
    } else {
        "router_scores".to_string()
    }
}

pub(super) const fn peer_front_runs_tp2_experts(phase: StepPhase, tp2_layer: bool) -> bool {
    tp2_layer && !phase.is_decode()
}

/// How a layer's FFN close leaves its lane, as GLM 5.3 Flash and ERNIE chain mHC: `Post`
/// writes the residual streams alone (mHC post); `Chain` is one fused mHC post_pre
/// (the `phase`'s kernel program) that also runs the next layer's attention mHC pre, leaving its
/// post, comb and normalized input (`attn_in`) in the lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Close {
    Post,
    Chain { phase: StepPhase },
}

/// Where a layer's attention mHC pre comes from: `Run` launches it over stream a; `Fused`
/// finds it already in the lane, written by the previous layer's [`Close::Chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pre {
    Run,
    Fused,
}

/// Prefill's mHC chaining over a unit's `layers`: every FFN close but the last fuses the next
/// layer's pre, and only the first attended layer runs its own. Decode and the drafter close
/// with [`Close::Post`] and run [`Pre::Run`].
fn chained_close(layer: usize, layers: &std::ops::Range<usize>, phase: StepPhase) -> Close {
    if layer + 1 < layers.end { Close::Chain { phase } } else { Close::Post }
}

fn chained_pre(layer: usize, layers: &std::ops::Range<usize>) -> Pre {
    if layer > layers.start { Pre::Fused } else { Pre::Run }
}

/// Vocabulary logits rows a workspace holds (every decode/verify row; a prefill
/// lands at most this many rows at once and downloads longer spans in chunks).
const LOGIT_ROWS: usize = 64;
/// Rows of a step whose target taps feed the drafter's main KV: every row of
/// a decode step, the last window of a prefill lane.
const TAP_ROWS: usize = metadata::WINDOW;

/// One lane's inputs for a step.
struct RowStep<'s> {
    tables: &'s StepTables,
    tokens: &'s [u32],
}

/// Everything a captured decode segment bakes in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    layer: usize,
    rows: usize,
    chunked: bool,
    attention: &'static str,
    table_width: usize,
    table_stride: usize,
    previous: usize,
    tp2_broadcast: bool,
    exchange_f32: bool,
}

impl GraphKey {
    fn coverage_segments(self, rank: usize, skip_routed: bool, tp2_layer: bool,
        draft_ready: bool, last_layer: usize, tap_layers: &[usize],
        mut record: impl FnMut(usize, &'static str)) {
        let lane = if self.attention == "local-experts" || self.attention.starts_with("tp2-") { self.previous } else { 0 };
        let tap = |layer, record: &mut dyn FnMut(usize, &'static str)| {
            if rank == 0 && draft_ready && tap_layers.contains(&layer) { record(lane, "tap"); }
        };
        match self.attention {
            "tail" => {
                if self.previous > 0 { record(lane, "post"); tap(last_layer, &mut record); }
                if draft_ready { record(lane, "draft-kv"); }
                record(lane, "head");
            }
            "local-experts" | "tp2-replicated" | "tp2-broadcast" => {
                if rank == 0 { record(lane, "shared"); }
                record(lane, "partial");
            }
            _ => {
                if (rank == 0 && self.previous > 0) || (rank == 1 && self.layer > 0) {
                    record(lane, "post");
                    if self.layer > 0 { tap(self.layer - 1, &mut record); }
                }
                record(lane, "front"); record(lane, "back");
                if !skip_routed && (rank == 0 || tp2_layer) { record(lane, "router"); }
                if rank == 1 { record(lane, "shared"); }
            }
        }
    }
}

/// The decode step's tail (last post, taps, drafter KV, head) as a graph key layer.
const TAIL_SEGMENT: usize = usize::MAX;

struct GraphExec<'a>(*mut c_void, &'a NativeLibrary);

impl Drop for GraphExec<'_> {
    fn drop(&mut self) {
        // SAFETY: the exec came from end_capture and is destroyed once.
        let _ = unsafe { self.1.cuda_graph_exec_destroy(self.0) };
    }
}

/// A bucketed segment body's `live_rows_ptr` binding on one rank.
struct LiveScope<'e> {
    cell: &'e Cell<*const u32>,
    previous: *const u32,
}

impl Drop for LiveScope<'_> {
    fn drop(&mut self) { self.cell.set(self.previous); }
}

/// Host-visible phases of a step, for profiling.
#[derive(Debug, Clone, Copy)]
pub enum Phase {
    /// Waiting for the GPU through the router and input quantizer.
    RouterSync,
    Routing,
    /// Dispatch, remote compute and partials landing in device planes.
    Experts,
    /// Waiting for the head and downloading logits.
    Head,
}

#[derive(Debug, Default)]
pub struct Profile {
    pub seconds: [f64; 4],
}

impl Profile {
    fn add(&mut self, phase: Phase, since: Instant) {
        self.seconds[phase as usize] += since.elapsed().as_secs_f64();
    }

    pub fn report(&self) -> String {
        let names = ["router_sync", "routing", "experts", "head"];
        names.iter().zip(self.seconds).map(|(n, s)| format!("{n} {:.1} ms", s * 1e3)).collect::<Vec<_>>().join(", ")
    }
}

/// What [`Engine::attach_peer`] sizes the second GPU's caches with.
#[derive(Debug, Clone, Copy)]
pub struct PeerParts {
    pub shape: PoolShape,
    pub tp2: bool,
}

/// Everything an [`Engine`] needs besides its pools and workspaces.
pub struct EngineParts<'a> {
    pub expert_usage: Option<(cuteafd_core::expert_usage::Geometry, cuteafd_core::expert_usage::Reader)>,
    pub library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub cfg: DeepseekV4Config,
    pub weights: ModelWeights<'a>,
    pub family: &'static str,
    pub decode_rows: usize,
    pub verify_rows: usize,
    pub spark_decode_rows: usize,
    pub prefill_rows: usize,
    /// Export row capacity used for program names, independent of live unit cuts.
    pub prefill_kernel_rows: usize,
    pub prefill_waves: usize,
    /// Frozen outer intake; independent of live slots and compiled kernel rows.
    pub prefill_span_rows: usize,
    pub c128_width: usize,
    pub max_context: usize,
    pub stream_owner: std::rc::Rc<crate::shared::memory::device::Stream<'a>>,
    pub sms: Option<usize>,
    pub shape: PoolShape,
    pub embedding: TokenEmbedding<'a>,
    pub skip_routed: bool,
    /// C4 token-split attention's programs (`Some` only when the placement chose `context`).
    pub context: Option<cuteafd_loader_deepseek::placement::families::deepseek_v4::V4Context>,
}

/// C4 pool pages one GPU allocates: every unit, or under `context` its half plus the scratch
/// pages non-owner compressor rows write (one 64-row page per 64 decode/verify rows).
#[allow(dead_code)]
fn c4_units(shape: PoolShape, context: bool, decode_rows: usize) -> usize {
    if context { shape.units / 2 + metadata::c4_scratch_units(decode_rows) } else { shape.units }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices viewed as bytes for host->device copies.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// Per-layer caches and compressor state for one sequence.
pub struct LayerCache<'a> {
    pub main: Dev<'a>,
    pub compressed: Option<Dev<'a>>,
    pub index: Option<Dev<'a>>,
    pub states: Vec<Dev<'a>>,
}

/// What one lane of rows carries from layer to layer: the residual streams,
/// the mHC post/comb of its current layer, its token ids and step tables.
struct UnitSlot<'a> {
    /// This lane's position in its workspace (context tables and commit lists are per lane).
    index: usize,
    stream_a: Dev<'a>,
    stream_b: Dev<'a>,
    post: Dev<'a>,
    comb: Dev<'a>,
    /// Token ids (hash-layer routing).
    tokens: Dev<'a>,
    /// Shared-expert output of the lane's current layer (its post reads it
    /// after the other lane's shared expert ran).
    shared: Dev<'a>,
    /// The lane's next attention input, BF16 [rows, dim]: mHC pre's normalized collapse,
    /// from a standalone pre or the previous layer's [`Close::Chain`]. Per lane, because
    /// other lanes' attention runs between a prefill unit's FFN close and its next layer.
    attn_in: Dev<'a>,
    /// FP8 K32 routed-expert input rows of this lane, `[rows, dim + dim / 32]`.
    /// On rank 0 prefill, each lane owns a distinct slice packed between `shared` and `attn_in`
    /// so in-flight waves never overwrite each other's rows and every host page stays inside
    /// the backing allocation.
    wire: Dev<'a>,
    /// Rank 0 prefill lane's `wire` as the Spark request plane ([`crate::shared::spark_waves::Waves::send_from`]).
    /// `None` for decode and rank 1 (decode stays staged; rank 1 never sends to Sparks).
    request: Option<crate::shared::spark_waves::RequestPlane>,
    /// Persistent TP2 payload: consumed before this lane advances to another layer.
    payload: Option<Dev<'a>>,
    tables: StepBuffers<'a>,
    /// dSpark target taps of the lane's last TAP_ROWS rows, BF16
    /// [admitted tap rows, taps * dim] (empty without a drafter).
    taps: Dev<'a>,
}

/// Step workspace sized for `rows` rows per lane; everything but the lanes is
/// consumed within one (layer, lane) unit and shared.
struct Workspace<'a> {
    slots: Vec<UnitSlot<'a>>,
    y: Dev<'a>,
    query: Dev<'a>,
    q_rank: Dev<'a>,
    attn_out: Dev<'a>,
    delta: Dev<'a>,
    index_query: Dev<'a>,
    index_weights: Dev<'a>,
    selected: Dev<'a>,
    topk_scratch: Dev<'a>,
    logits: Dev<'a>,
    /// Routes: expert ids (U32) and weights (FP32), [rows, topk].
    route_ids: Dev<'a>,
    route_weights: Dev<'a>,
    scratch: Dev<'a>,
    dummy: Dev<'a>,
    vocab_logits: Dev<'a>,
    /// dSpark: projected taps (BF16) and the projection's FP32 rows, first
    /// tokens and drafts (U32), Markov argmax partials.
    main_x: Dev<'a>,
    main_work: Dev<'a>,
    first_tokens: Dev<'a>,
    drafts: Dev<'a>,
    markov: Dev<'a>,
    /// dSpark: the draft block's token ids (token, then noise) for the gather.
    draft_ids: Dev<'a>,
    /// A head split's sums of the two GPUs' partials ([rows, dim] BF16).
    sum: Dev<'a>,
    /// The bucketed decode step's 16-byte `DecodeStepHeader`; its address is `live_rows_ptr`.
    step_header: Dev<'a>,
    // Drops before its workspace below (rank 0 only).
    head: Option<cuteafd_ffi::programs::VocabularyHead<'a>>,
    _head_workspace: Dev<'a>,
}

struct LaneWirePlanes<'a> {
    shared: Dev<'a>,
    attn_in: Dev<'a>,
    wires: Vec<Dev<'a>>,
    requests: Vec<Option<crate::shared::spark_waves::RequestPlane>>,
}

/// Allocates `shared`, `wire`, and `attn_in` lane planes for one rank's workspace.
///
/// On rank 0 prefill (`lead && prefill`), packs all `lanes` FP8 K32 `wire` slices between
/// `shared` and `attn_in` in one backing allocation and builds one [`RequestPlane`] per lane
/// so in-flight waves never overwrite each other's rows and every lane's host pages lie
/// inside the backing allocation. Decode and rank 1 keep a single shared `wire` allocation
/// and `None` request planes.
///
/// # Safety
/// For `lead && prefill`, callers must uphold [`crate::shared::spark_waves::RequestPlane::new`]:
/// every write of a lane's `wire` runs on rank 0's single engine stream before `Waves::send_from`,
/// no rewrite is queued until `Waves::land`, and the backing outlives every link's `terminal_release`.
unsafe fn allocate_lane_wire_planes<'a>(
    library: &'a NativeLibrary,
    hidden: usize,
    rows: usize,
    lanes: usize,
    lead: bool,
    prefill: bool,
) -> Result<LaneWirePlanes<'a>> {
    let alloc = |bytes: usize| -> Result<Dev<'a>> {
        let owner = std::rc::Rc::new(DeviceAllocation::new(library, bytes.max(256), WORKSPACE)?);
        Ok(Dev { buffer: owner.buffer, _owner: owner })
    };
    if lead && prefill {
        let layout = cuteafd_loader_deepseek::serving_capacity::V4PrefillWireArenaLayout::new(
            hidden as u64, rows as u64, lanes as u64)?;
        let backing = alloc(usize::try_from(layout.total_bytes)?)?;
        let shared = backing.slice(0, usize::try_from(layout.shared_bytes)?);
        let attn_in = backing.slice(usize::try_from(layout.attn_in_offset)?, usize::try_from(layout.attn_in_bytes)?);
        let mut wires = Vec::with_capacity(lanes);
        let mut requests = Vec::with_capacity(lanes);
        for index in 0..lanes {
            let (offset, bytes) = layout.wire_slice(index as u64)
                .context("V4 prefill wire lane outside packed arena")?;
            let wire = backing.slice(usize::try_from(offset)?, usize::try_from(bytes)?);
            // SAFETY: caller upholds `RequestPlane::new`'s stream-order and lifetime contracts.
            let request = unsafe { crate::shared::spark_waves::RequestPlane::new(wire.buffer, backing.buffer)? };
            wires.push(wire);
            requests.push(Some(request));
        }
        Ok(LaneWirePlanes { shared, attn_in, wires, requests })
    } else {
        let shared = alloc(lanes * rows * hidden * 2)?;
        let attn_in = alloc(lanes * rows * hidden * 2)?;
        let single_wire = alloc(rows * (hidden + hidden / 32))?;
        Ok(LaneWirePlanes {
            shared,
            attn_in,
            wires: vec![single_wire; lanes],
            requests: (0..lanes).map(|_| None).collect(),
        })
    }
}

/// Device copies of one step's tables.
#[derive(Clone)]
struct StepBuffers<'a> {
    /// Rows these buffers hold; tables are copied in per step.
    rows: usize,
    positions: Dev<'a>,
    main_slots: Dev<'a>,
    swa_indices: Dev<'a>,
    swa_lengths: Dev<'a>,
    c4: Vec<Dev<'a>>,
    c128: Vec<Dev<'a>>,
    c4_page_table: Dev<'a>,
    c4_visible: Dev<'a>,
    c4_indexed_lengths: Dev<'a>,
    c128_indices: Dev<'a>,
    c128_lengths: Dev<'a>,
}

impl<'a> Engine<'a> {
    fn alloc(&self, bytes: usize, tag: Tag) -> Result<Dev<'a>> {
        {
            let owner = std::rc::Rc::new(DeviceAllocation::new(self.library, bytes.max(256), tag)?);
            Ok(Dev { buffer: owner.buffer, _owner: owner })
        }
    }

    fn zeroed(&self, bytes: usize, tag: Tag) -> Result<Dev<'a>> {
        let allocation = self.alloc(bytes, tag)?;
        self.library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
        Ok(allocation)
    }

    pub(super) fn kernel_rows(&self, phase: StepPhase) -> usize {
        kernel_rows_for_phase(phase, self.decode_rows, self.prefill_kernel_rows)
    }

    fn program(&self, name: &str, pointers: &[&str]) -> Result<Program<'a>> {
        self.programs.program(&format!("{}_{name}", self.family), pointers)
    }

    fn run(&self, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        self.run_on(0, false, name, pointers, scalars)
    }

    /// Launches `name` on rank `rank`'s stream; `split` picks the head-split
    /// share's program (`{split_family}_{name}`).
    fn run_on(&self, rank: usize, split: bool, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar])
        -> Result<()> {
        let family = if split { self.split_family.context("no head-split programs")? } else { self.family };
        let mut names: Vec<&str> = pointers.iter().map(|(n, _)| *n).collect();
        let full_name = format!("{family}_{name}");
        self.packed_programs.check(&full_name)?;
        let mut raw: Vec<*mut c_void> = pointers.iter().map(|(_, p)| *p).collect();
        // Inside a bucketed segment every program runs its `*_live` twin (fail closed, no
        // silent exact-row fallback); everywhere else the exact program.
        let live = self.live_rows.get(rank).map_or(std::ptr::null(), Cell::get);
        let (resolved, use_live) = crate::shared::decode_graph::resolve_live_program(self.programs, &full_name, live)?;
        if use_live {
            names.push(cuteafd_ffi::LIVE_ROWS_POINTER);
            raw.push(live.cast_mut().cast());
        }
        let program = self.programs.program(&resolved, &names)?;
        // SAFETY: every pointer names a live allocation of rank `rank`'s GPU sized for
        // the rows in `scalars`; that rank's stream orders all its launches.
        self.on(rank, || unsafe { program.launch(&raw, scalars, self.stream_of(rank)) })
            .with_context(|| format!("{name} with scalars {scalars:?}"))
    }

    /// GPUs this engine runs on: 2 under a head split.
    pub fn ranks(&self) -> usize {
        1 + usize::from(self.peer.is_some())
    }

    /// The stream of rank `rank`.
    pub fn stream_of(&self, rank: usize) -> *mut c_void {
        match (rank, &self.peer) {
            (1, Some(peer)) => peer.stream,
            _ => self.stream,
        }
    }

    /// The `Stream` wrapper of rank `rank`.
    pub fn rank_stream(&self, rank: usize) -> &crate::shared::memory::device::Stream<'a> {
        match (rank, &self.peer) {
            (1, Some(peer)) => &peer.stream_owner,
            _ => &self.stream_owner,
        }
    }

    /// The CUDA device index of rank `rank`.
    pub fn device_of(&self, rank: usize) -> i32 {
        self.peer.as_ref().filter(|_| rank == 1).map_or(self.device, |peer| peer.device)
    }

    /// Runs `body` with rank `rank`'s device current, preserving the caller's device.
    pub fn on<T>(&self, rank: usize, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let device = self.peer.as_ref().filter(|_| rank == 1).map_or(self.device, |peer| peer.device);
        crate::shared::peer_split::on_device(self.library, device, body)
    }

    fn peer(&self) -> Result<&V4Peer<'a>> {
        self.peer.as_ref().context("no head-split peer")
    }

    fn exchange(&self) -> Result<&PeerExchange<'a>> {
        self.exchange.as_ref().context("no head-split exchange")
    }

    /// Startup: resolves `--decode-graph-buckets` once every rank, the head split, TP2
    /// experts and context attention are attached, before any graph is configured or
    /// captured. `on` fails closed; `auto` falls back to exact-row when anything is missing.
    pub fn configure_decode_buckets(&self, mode: crate::shared::decode_graph::DecodeGraphBuckets,
        decode_graphs: bool) -> Result<bool> {
        ensure!(self.graphs.borrow().len() == 0, "decode buckets resolve before any capture");
        let context_partials = match &self.context {
            Some(split) => split.partial.iter().flatten().map(|name| format!("{}_{name}", self.family)).collect(),
            None => Vec::new(),
        };
        let layout = live_rows::Layout { family: self.family, split_family: self.peer.as_ref().and(self.split_family),
            decode_rows: self.decode_rows, context_partials, tp2: self.tp2.is_some(),
            device_gather: self.embedding.device_gather(), live_gather: self.embedding.supports_live_gather() };
        let active = live_rows::resolve(mode, live_rows::qualified_for(self.decode_rows), decode_graphs, self.decode_rows,
            || live_rows::probe(&layout, |name| self.programs.spec_optional(name),
                |symbol| self.library.has_live_decode_symbol(symbol)))?;
        self.decode_buckets.set(active);
        Ok(active)
    }

    /// The rows a decode segment of `rows` live rows is captured, keyed, replayed and
    /// launched at: the single key function for capture and lookup alike.
    fn segment_rows(&self, rows: usize) -> usize {
        live_rows::segment_rows(self.decode_buckets.get(), rows, self.decode_rows)
    }

    /// The workspace's step header as `live_rows_ptr`, checked once for every live launch:
    /// a non-null, 16-byte aligned device word of the header's full size.
    fn live_rows_ptr(w: &Workspace<'_>) -> Result<*const u32> {
        let header = w.step_header.buffer;
        ensure!(!header.ptr.is_null() && header.ptr as usize % std::mem::align_of::<cuteafd_ffi::DecodeStepHeader>() == 0
            && header.bytes >= std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>(), "invalid V4 decode step header");
        Ok(header.ptr.cast_const().cast())
    }

    /// Uploads this step's header to rank `rank`'s workspace, ordered before its segments.
    fn upload_step_header(&self, rank: usize, w: &Workspace<'_>, live: usize, bucket: usize) -> Result<()> {
        let header = cuteafd_ffi::DecodeStepHeader::new(live, bucket, false)?;
        self.on(rank, || self.upload(w.step_header.buffer, header.as_bytes()))
    }

    /// Binds rank `rank`'s `live_rows_ptr` for a bucketed segment body (null when buckets
    /// are off), restoring the previous binding when the scope ends.
    fn live_scope(&self, rank: usize, w: &Workspace<'_>) -> Result<LiveScope<'_>> {
        let ptr = if self.decode_buckets.get() { Self::live_rows_ptr(w)? } else { std::ptr::null() };
        let cell = self.live_rows.get(rank).context("live rows rank")?;
        Ok(LiveScope { previous: cell.replace(ptr), cell })
    }

    /// Rank `rank`'s bound `live_rows_ptr` (null outside a bucketed segment).
    fn live_rows_of(&self, rank: usize) -> *const u32 {
        self.live_rows.get(rank).map_or(std::ptr::null(), Cell::get)
    }

    /// Attaches the head split's second GPU: `device` with `stream`, holding
    /// `layers` (every backbone layer's rank-1 share). Loads the programs there and
    /// allocates its caches, RoPE tables and the exchange (four slots per prefill lane).
    pub fn attach_peer(&mut self, device: i32, stream_owner: std::rc::Rc<crate::shared::memory::device::Stream<'a>>, layers: Vec<LayerWeights<'a>>, parts: PeerParts)
        -> Result<()> {
        let stream = stream_owner.raw;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("peer-split");
        ensure!(self.split_family.is_some() && layers.len() == self.cfg.n_layers && layers.iter().all(|l| l.attention_split && l.ffn_split),
            "attach_peer needs the head-split shares of every backbone layer");
        let slot_bytes = if parts.tp2 || self.exchange_policy == ExchangePolicy::F32 {
            self.exchange_policy.slot_bytes(self.prefill_rows, self.decode_rows, self.cfg.dim)
        } else { self.prefill_rows.max(self.decode_rows) * self.cfg.dim * 2 };
        let exchange = PeerExchange::new_abortable(self.library, [RankDevice { device: self.device, stream: self.stream },
            RankDevice { device, stream }], 4 * self.prefill_waves, slot_bytes,
            self.exchange_policy.decode_bytes(self.decode_rows, self.cfg.dim))?;
        let peer = exchange.on(1, || -> Result<V4Peer<'a>> {
            let wide_decode = self.decode_rows > 64;
            self.programs.load_matching(|name| {
                self.selected_programs().contains(name)
                    && (wide_decode || !super::is_wide_decode_program(name))
            })?;
            // The peer's caches and RoPE tables are KV, not exchange storage.
            let _memory_scope = cuteafd_ffi::memory_ledger::scope("kv");
            let kv_arena = Self::kv_arena(self.library, &self.cfg, parts.shape,
                self.context_mode.is_some(), 0, self.max_context, self.prefill_waves, self.decode_rows)?;
            let pools = (0..self.cfg.n_layers).map(|l| Self::pool_layer_for(&kv_arena, &self.cfg, l))
                .collect::<Result<Vec<_>>>()?;
            Ok(V4Peer { device, stream, stream_owner, layers, pools, rope_window: kv_arena.view("rope.window")?,
                rope_compressed: kv_arena.view("rope.compressed")?, kv_arena,
                prefill_workspace: RefCell::new(None), decode_workspace: RefCell::new(None),
                graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()) })
        })?;
        self.peer = Some(peer);
        self.exchange = Some(exchange);
        Ok(())
    }

    fn selected_programs(&self) -> cuteafd_core::coordinator_programs::CoordinatorPrograms<'_> {
        cuteafd_core::coordinator_programs::CoordinatorPrograms { family: self.family, split_family: self.split_family }
    }

    /// One arena per dispatch shape; launches within an arena are stream ordered.
    fn scratch_bytes(&self, prefill: bool) -> Result<usize> {
        let mut sizes = Vec::new();
        let rows = if prefill { self.prefill_kernel_rows } else { self.decode_rows };
        for name in self.programs.names().filter(|name| self.selected_programs().workspace_program(name, rows as u64, prefill)) {
            for value in self.programs.spec(name)?.scratch.values() {
                sizes.push((name, *value));
            }
        }
        Ok(usize::try_from(self.selected_programs().shared_scratch(sizes))?)
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_arena(library: &'a NativeLibrary, cfg: &DeepseekV4Config, shape: PoolShape,
        context: bool, stages: usize, positions: usize, waves: usize, decode_rows: usize) -> Result<KvArena<'a>> {
        let layout = cuteafd_loader_deepseek::serving_capacity::V4KvLayout::new(cfg, shape.sequences,
            shape.ring_pages, shape.units, context, stages, positions, waves, decode_rows)?;
        let arena = KvArena::new(library, layout)?;
        for compressed in [false, true] {
            let values = metadata::rope_table(cfg, compressed, positions.max(metadata::WINDOW));
            let table = arena.view(if compressed { "rope.compressed" } else { "rope.window" })?;
            library.copy_h2d(table.buffer, bytes_of(&values))?;
        }
        Ok(arena)
    }

    /// The pool generation owns one backing; layer handles only retain views.
    fn pool_layer_for(arena: &KvArena<'a>, cfg: &DeepseekV4Config, layer: usize) -> Result<LayerCache<'a>> {
        let view = |name: &str| arena.view(&format!("layer{layer}.{name}"));
        let ratio = cfg.compress_ratios.get(layer).copied().unwrap_or(0);
        let carry = match ratio { 4 => 4, 128 => 2, _ => 0 };
        Ok(LayerCache {
            main: view("main")?,
            compressed: (ratio != 0).then(|| view("compressed")).transpose()?,
            index: (ratio == 4).then(|| view("index")).transpose()?,
            states: (0..carry).map(|i| view(&format!("carry{i}"))).collect::<Result<_>>()?,
        })
    }

    /// Allocates the cache pools and RoPE tables for `parts.shape`.
    pub fn new(parts: EngineParts<'a>) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("kv");
        let quantize_grid = Fp8QuantizeGrid::new(parts.library.sm_count()?, parts.sms)?;
        ensure!(parts.embedding.hidden() == parts.cfg.dim, "embedding rows of {} for dim {}", parts.embedding.hidden(),
            parts.cfg.dim);
        // Layers past the backbone are the dSpark stages' window caches.
        let stages = parts.weights.dspark.as_ref().map_or(0, |d| d.stages.len());
        let attention_reduction = AttentionReductionPlan::new(parts.decode_rows.min(64),
            (stages > 0).then_some(parts.cfg.dspark_block_size), None)?;
        let kv_arena = Self::kv_arena(parts.library, &parts.cfg, parts.shape, parts.context.is_some(),
            stages, parts.max_context, parts.prefill_waves, parts.decode_rows)?;
        let pools = (0..parts.cfg.n_layers + stages).map(|l| Self::pool_layer_for(&kv_arena, &parts.cfg, l))
            .collect::<Result<Vec<_>>>()?;
        let split_family = match (parts.weights.layers.iter().any(|l| l.attention_split || l.ffn_split), parts.family) {
            (false, _) => None,
            (true, "dsv4f") => Some("dsv4f2"),
            (true, "dsv4p") => Some("dsv4p2"),
            (true, other) => anyhow::bail!("no head-split programs for {other}"),
        };
        ensure!(parts.context.is_none() || (split_family.is_some() && parts.shape.units % 2 == 0),
            "C4 context attention needs the head-split programs and an even unit pool, not {} units", parts.shape.units);
        let device = parts.library.cuda_get_device()?;
        let expert_usage = parts.expert_usage.map(|(geometry, reader)| cuteafd_ffi::expert_usage::ExpertUsage::new(
            parts.library, geometry, &[cuteafd_ffi::expert_usage::UsageDevice { logical: 0, cuda: device }], reader)).transpose()?;
        Ok(Self {
            expert_usage,
            device,
            split_family,
            peer: None,
            terminal: Cell::new(crate::shared::peer_split::TerminalState::Active),
            exchange: None,
            tp2: None,
            context_mode: parts.context,
            context: None,
            context_units: RefCell::new(Vec::new()),
            exchange_policy: ExchangePolicy::from_env()?,
            capture_only: std::cell::Cell::new(false),
            graph_warming: std::cell::Cell::new(false),
            graph_captures: std::cell::Cell::new(0),
            expert_graph_captures: std::cell::Cell::new(0),
            graph_eager: std::cell::Cell::new(0),
            graph_coverage: crate::shared::decode_graph::census::LaunchCoverage::new(),
            decode_buckets: Cell::new(false),
            live_rows: [Cell::new(std::ptr::null()), Cell::new(std::ptr::null())],
            rope_window: kv_arena.view("rope.window")?,
            rope_compressed: kv_arena.view("rope.compressed")?,
            kv_arena,
            pools,
            library: parts.library,
            programs: parts.programs,
            cfg: parts.cfg,
            weights: parts.weights,
            family: parts.family,
            decode_rows: parts.decode_rows,
            verify_rows: parts.verify_rows,
            spark_decode_rows: parts.spark_decode_rows,
            prefill_rows: parts.prefill_rows,
            prefill_kernel_rows: parts.prefill_kernel_rows,
            prefill_waves: parts.prefill_waves,
            prefill_span_rows: parts.prefill_span_rows,
            c128_width: parts.c128_width,
            max_context: parts.max_context,
            stream: parts.stream_owner.raw,
            stream_owner: parts.stream_owner,
            quantize_grid,
            attention_reduction,
            shape: parts.shape,
            prefill_workspace: RefCell::new(None),
            packed_row_cap: Cell::new(None),
            packed_programs: Default::default(),
            decode_workspace: RefCell::new(None),
            profile: RefCell::new(Profile::default()),
            graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()),
            graph_cycles: RefCell::new(None),
            graph_pinned: RefCell::new(Vec::new()),
            graph_sparks: Cell::new(false),
            local: RefCell::new(None),
            embedding: parts.embedding,
            skip_routed: parts.skip_routed,
        })
    }

    /// Reserve every upload source before any peer wait can be queued. Growing
    /// pinned storage later may implicitly synchronize the device and deadlock.
    fn reserve_upload(&self, buffer: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<()> {
        let stream = if self.library.cuda_get_device()? == self.device { self.stream }
            else { self.peer()?.stream };
        // SAFETY: startup selects the owning device; the persistent buffer uses only this stream.
        unsafe { self.library.reserve_h2d_ordered(buffer, stream) }
    }

    fn reserve_slot_uploads(&self, lane: &UnitSlot<'_>, lead: bool) -> Result<()> {
        let tables = &lane.tables;
        for buffer in [&lane.tokens, &tables.positions, &tables.main_slots,
            &tables.swa_indices, &tables.swa_lengths, &tables.c4_page_table,
            &tables.c4_visible, &tables.c4_indexed_lengths, &tables.c128_indices,
            &tables.c128_lengths].into_iter().chain(&tables.c4).chain(&tables.c128) {
            self.reserve_upload(buffer.buffer)?;
        }
        if lead && !self.embedding.device_gather() { self.reserve_upload(lane.stream_a.buffer)?; }
        Ok(())
    }

    /// Allocate both shapes on every rank before readiness, even with no local experts.
    pub fn prepare_workspaces(&self) -> Result<()> {
        if self.decode_workspace.borrow().is_none() {
            *self.decode_workspace.borrow_mut() = Some(self.workspace(self.decode_rows, 1, false)?);
        }
        if self.prefill_workspace.borrow().is_none() {
            *self.prefill_workspace.borrow_mut() = Some(self.workspace(self.prefill_rows, self.prefill_waves, true)?);
        }
        if let Some(peer) = &self.peer {
            if peer.decode_workspace.borrow().is_none() {
                *peer.decode_workspace.borrow_mut() = Some(self.workspace_on(1, self.decode_rows, 1, false)?);
            }
            if peer.prefill_workspace.borrow().is_none() {
                *peer.prefill_workspace.borrow_mut() = Some(self.workspace_on(1, self.prefill_rows, self.prefill_waves, true)?);
            }
        }
        Ok(())
    }

    pub fn drain_state(&self) -> Result<()> {
        for rank in 0..self.ranks() {
            self.on(rank, || {
                // SAFETY: all hooks completed and every peer wait has its publication queued.
                unsafe { self.library.cuda_stream_synchronize(self.stream_of(rank)) }
            })?;
        }
        Ok(())
    }

    fn workspace(&self, t: usize, lanes: usize, shared_page_list: bool) -> Result<Workspace<'a>> {
        self.workspace_on(0, t, lanes, shared_page_list)
    }

    /// Rank `rank`'s workspace (rank 1 has router replicas but no drafter or
    /// vocabulary head buffers), allocated on that rank's GPU.
    fn workspace_on(&self, rank: usize, t: usize, lanes: usize, shared_page_list: bool) -> Result<Workspace<'a>> {
        self.on(rank, || self.workspace_here(rank, t, lanes, shared_page_list))
    }

    fn workspace_here(&self, rank: usize, t: usize, lanes: usize, shared_page_list: bool) -> Result<Workspace<'a>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("workspace");
        let lead = rank == 0;
        let lead_only = |bytes: usize| if lead { bytes } else { 256 };
        let h = self.cfg.dim;
        let draft = lead && self.weights.dspark.is_some();
        let draft_bytes = |bytes| if draft { bytes } else { 0 };
        // Rank 1 runs only its head-split share; rank 0 keeps every head for
        // the unsplit dSpark stages.
        let heads = if rank == 1 { self.cfg.n_heads / 2 } else { self.cfg.n_heads };
        let (experts, topk) = (self.cfg.n_routed_experts, self.cfg.n_activated_experts);
        let head_workspace = self.alloc(lead_only(cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE), WORKSPACE)?;
        let route = if shared_page_list { format!("prefill_m{}", self.prefill_kernel_rows) }
            else { format!("decode_m{}", self.decode_rows) };
        let spec = self.programs.spec(&format!("{}_index_topk_{route}", self.family))?;
        let topk_scratch = usize::try_from(*spec.scratch.get("scratch").context("V4 top-k scratch geometry")?)?;
        let plane = |bytes: usize| self.alloc(lanes * bytes, WORKSPACE);
        let stream_a = plane(t * 4 * h * 2)?;
        let stream_b = plane(t * 4 * h * 2)?;
        let post = plane(t * 4 * 4)?;
        let comb = plane(t * 16 * 4)?;
        // SAFETY:
        // - For `lead && shared_page_list` (rank 0 prefill), every write of `lane.wire` runs in
        //   `attention_back` -> `quantize_input` on rank 0's single engine stream (`self.stream`),
        //   immediately before `UnitHooks::send_experts` calls `wave_send` -> `Waves::send_from`
        //   on that same stream (`shared_ffn` writes only `lane.shared`). The shared prefill
        //   pipeline schedules no write to `lane` between `send_experts` and `land_experts`; on
        //   wave failure or cancellation, `Waves` stops every link queue pair before releasing
        //   stream waits (or aborts the process if a queue pair cannot be stopped), and
        //   `pair::submit` runs `shutdown_submission` to drain streams and release links.
        // - The packed backing stays owned by `Workspace::slots` inside `Engine` until
        //   `with_engine` finishes `fatal_drain(engine.shutdown_submission(&mut transports))`
        //   (which drains rank streams, quiesces links, drains copy streams, and calls
        //   `terminal_release()`, or aborts) and drops `transports` before `engine`.
        let lane_planes = unsafe {
            allocate_lane_wire_planes(self.library, h, t, lanes, lead, shared_page_list)?
        };
        let payload = self.tp2.as_ref().map(|_| plane(t * h * 4)).transpose()?;
        let mut slots = Vec::with_capacity(lanes);
        for (index, (wire, request)) in lane_planes.wires.into_iter().zip(lane_planes.requests).enumerate() {
            let slot = UnitSlot {
                index,
                payload: payload.as_ref().map(|p| p.rows(index, t * h * 4)),
                stream_a: stream_a.rows(index, t * 4 * h * 2),
                stream_b: stream_b.rows(index, t * 4 * h * 2),
                post: post.rows(index, t * 4 * 4),
                comb: comb.rows(index, t * 16 * 4),
                tokens: self.alloc(t * 4, WORKSPACE)?,
                shared: lane_planes.shared.rows(index, t * h * 2),
                attn_in: lane_planes.attn_in.rows(index, t * h * 2),
                wire,
                request,
                tables: self.step_buffers(rank, index, shared_page_list, t, if shared_page_list { cuteafd_loader_deepseek::serving_capacity::V4_PACKED_MEMBERS } else { t },
                    if shared_page_list { cuteafd_loader_deepseek::serving_capacity::V4_PACKED_MEMBERS } else { 1 })?,
                taps: self.alloc(draft_bytes(cuteafd_loader_deepseek::serving_capacity::deepseek_v4_tap_rows(t, shared_page_list)
                    * self.cfg.dspark_target_layer_ids.len() * h * 2), DRAFT_WORKSPACE)?,
            };
            self.reserve_slot_uploads(&slot, lead)?;
            slots.push(slot);
        }
        Ok(Workspace {
            slots,
            y: self.alloc(t * h * 2, WORKSPACE)?,
            query: self.alloc(t * heads * 512 * 2, WORKSPACE)?,
            q_rank: self.alloc(t * self.cfg.q_lora_rank * 2, WORKSPACE)?,
            attn_out: self.alloc(t * heads * 512 * 2, WORKSPACE)?,
            delta: self.alloc(t * h * 2, WORKSPACE)?,
            index_query: self.alloc(t * self.cfg.index_n_heads * self.cfg.index_head_dim, WORKSPACE)?,
            index_weights: self.alloc(t * self.cfg.index_n_heads * 4, WORKSPACE)?,
            selected: self.alloc(t * self.cfg.index_topk * 4, WORKSPACE)?,
            topk_scratch: self.zeroed(topk_scratch, WORKSPACE)?,
            logits: self.alloc(t * experts * 4, WORKSPACE)?,
            route_ids: self.alloc(t * topk * 4, WORKSPACE)?,
            route_weights: self.alloc(t * topk * 4, WORKSPACE)?,
            scratch: self.alloc(self.scratch_bytes(shared_page_list)?, WORKSPACE)?,
            dummy: self.zeroed(4096, WORKSPACE)?,
            vocab_logits: self.alloc(lead_only(if shared_page_list { t.min(LOGIT_ROWS) } else { t } * self.cfg.vocab_size * 4), WORKSPACE)?,
            main_x: self.alloc(draft_bytes(t.min(TAP_ROWS) * h * 2), DRAFT_WORKSPACE)?,
            main_work: self.alloc(draft_bytes(t.min(TAP_ROWS) * h * 4), DRAFT_WORKSPACE)?,
            first_tokens: self.alloc(draft_bytes(t * 4), DRAFT_WORKSPACE)?,
            drafts: self.alloc(draft_bytes(t * 4), DRAFT_WORKSPACE)?,
            markov: self.alloc(if draft { self.library.dsv4_markov_workspace(t)? } else { 0 }, DRAFT_WORKSPACE)?,
            draft_ids: self.alloc(draft_bytes(t * 4), DRAFT_WORKSPACE)?,
            sum: self.alloc(if self.split_family.is_some() { t * h * 2 } else { 256 }, REDUCE_LANDING)?,
            step_header: {
                let header = self.zeroed(std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>(), STEP_TABLES)?;
                self.reserve_upload(header.buffer)?;
                header
            },
            // SAFETY: the workspace buffer lives in the same struct and drops
            // after the head (field order).
            head: if lead {
                Some(unsafe { self.library.vocabulary_head(head_workspace.buffer.ptr, h as u32, t as u32, crate::shared::target_head::TargetHead::configured().native_mode())? })
            } else {
                None
            },
            _head_workspace: head_workspace,
        })
    }

    /// Persistent table buffers for up to `rows` rows.
    fn step_buffers(&self, rank: usize, lane: usize, prefill: bool, rows: usize, page_lists: usize, members: usize) -> Result<StepBuffers<'a>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("workspace/step");
        let ints = |count: usize| self.alloc(count * 4, STEP_TABLES);
        // Each member's compressor headers and 16-byte pointer alignment are private.
        let extra = if members > 1 { cuteafd_loader_deepseek::serving_capacity::V4_PACKED_TABLE_EXTRA_ROWS } else { 0 };
        let storage_rows = rows + extra;
        let metadata = |_: usize| -> Result<Vec<Dev<'a>>> { (0..9).map(|_| ints(storage_rows + 2)).collect() };
        Ok(StepBuffers {
            rows,
            positions: self.alloc(storage_rows * 8, STEP_TABLES)?,
            main_slots: self.alloc(storage_rows * 8, STEP_TABLES)?,
            swa_indices: ints(storage_rows * metadata::WINDOW)?,
            swa_lengths: ints(storage_rows)?,
            c4: metadata(4)?,
            c128: metadata(128)?,
            c4_page_table: {
                let arena = if rank == 0 { &self.kv_arena } else { &self.peer()?.kv_arena };
                let name = if prefill { format!("tables.prefill{lane}") } else { "tables.decode".into() };
                let view = arena.view(&name)?;
                ensure!(view.buffer.bytes == (page_lists * (self.shape.units + if members > 1 { 3 } else { 0 }) * 4).max(256),
                    "V4 lane page table differs from admitted KV view");
                view
            },
            c4_visible: ints(storage_rows)?,
            c4_indexed_lengths: ints(storage_rows)?,
            c128_indices: ints(storage_rows * self.c128_width)?,
            c128_lengths: ints(storage_rows)?,
        })
    }

    /// Stream-ordered slot uploads retain their pinned source until the copy completes.
    fn upload(&self, buffer: cuteafd_ffi::CuteafdDeviceBuffer, bytes: &[u8]) -> Result<()> {
        // SAFETY: callers select the owning device; all workspace consumers use its engine stream.
        let stream = if self.library.cuda_get_device()? == self.device { self.stream }
            else { self.peer()?.stream };
        unsafe { self.library.copy_h2d_ordered(buffer, bytes, stream) }
    }

    fn fill(&self, m: &StepBuffers<'_>, tables: &StepTables) -> Result<()> {
        ensure!(tables.rows <= m.rows, "step of {} rows exceeds its buffers ({})", tables.rows, m.rows);
        let put = |buffer: &Dev<'_>, bytes: &[u8]| -> Result<()> {
            ensure!(bytes.len() <= buffer.buffer.bytes, "step table exceeds its buffer");
            if !bytes.is_empty() {
                self.upload(buffer.buffer, bytes)?;
            }
            Ok(())
        };
        put(&m.positions, bytes_of(&tables.positions))?;
        put(&m.main_slots, bytes_of(&tables.main_slots))?;
        put(&m.swa_indices, bytes_of(&tables.swa_indices))?;
        put(&m.swa_lengths, bytes_of(&tables.swa_lengths))?;
        for (buffers, entries) in [(&m.c4, &tables.c4_tables), (&m.c128, &tables.c128_tables)] {
            for (buffer, (_, values)) in buffers.iter().zip(entries) {
                put(buffer, bytes_of(values))?;
            }
        }
        put(&m.c4_page_table, bytes_of(&tables.c4_page_table))?;
        put(&m.c4_visible, bytes_of(&tables.c4_visible))?;
        put(&m.c4_indexed_lengths, bytes_of(&tables.c4_indexed_lengths))?;
        put(&m.c128_indices, bytes_of(&tables.c128_indices))?;
        put(&m.c128_lengths, bytes_of(&tables.c128_lengths))
    }

    fn sync(&self) -> Result<()> {
        // SAFETY: the engine owns this stream.
        unsafe { self.library.cuda_stream_synchronize(self.stream) }
    }

    fn download(&self, allocation: &Dev<'_>, bytes: usize) -> Result<Vec<u8>> {
        self.sync()?;
        let mut out = vec![0u8; bytes];
        self.stream_owner.copy_d2h(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..allocation.buffer })?;
        Ok(out)
    }

    /// Every layer's caches and compressor state (backbone layers, then the dSpark stages'
    /// window caches), for the prefix cache's copies.
    pub fn caches(&self) -> &[LayerCache<'a>] {
        &self.pools
    }

    /// [`Self::caches`] of rank `rank` (1: the head split's copy, backbone layers only).
    pub fn caches_on(&self, rank: usize) -> &[LayerCache<'a>] {
        match (rank, &self.peer) {
            (1, Some(peer)) => &peer.pools,
            _ => &self.pools,
        }
    }

    /// Longest chunk one [`Self::prefill`] call takes.
    pub fn prefill_capacity(&self) -> usize {
        self.prefill_span_rows
    }

    /// Prefills the next chunk of a sequence (rows continue at its length) and
    /// returns FP32 logits of its last `logit_rows` rows [logit_rows, vocab].
    /// `on_layer` receives each layer's stream.
    ///
    /// Consecutive units reuse their slots as they commit, without draining at chunk boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        placement: &mut Placement,
        tokens: &[u32],
        transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime,
        logit_rows: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
    ) -> Result<Vec<f32>> {
        match self.prefill_step(placement, tokens, transports, runtime, logit_rows, on_layer, true)? {
            Logits::Host(logits) => Ok(logits),
            Logits::Device(_) => unreachable!("a downloading prefill"),
        }
    }

    /// [`Self::prefill`] leaving the logits on the device (`None` without
    /// logit rows); the rows must lie in one workspace's worth.
    pub fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime, logit_rows: usize) -> Result<Option<DeviceLogits>> {
        match self.prefill_step(placement, tokens, transports, runtime, logit_rows, None, false)? {
            Logits::Device(logits) => Ok(logits),
            Logits::Host(_) => unreachable!("a device prefill"),
        }
    }

    /// Consume scoring rows through the ordinary serving unit schedule and head scratch.
    pub fn prefill_streamed_scoring(&self, placement: &mut Placement, tokens: &[u32],
        transports: &mut [SparkLink<'_>], scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<crate::shared::probe::ScoreLogits> {
        self.prefill_consumer(placement, tokens, transports, None, scoring)
    }

    pub fn prefill_consumer(&self, placement: &mut Placement, tokens: &[u32],
        transports: &mut [SparkLink<'_>], on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<crate::shared::probe::ScoreLogits> {
        let _coverage_step = self.graph_coverage.step("prefill", 1, tokens.len());
        let (start, t) = (placement.len, tokens.len());
        ensure!(t > 0 && t <= self.prefill_capacity() && start + t <= self.max_context,
            "prefill span of {t} tokens at {start} exceeds the span or context capacity");
        self.cache_cycle(crate::shared::decode_graph::device::Cycle::Prefill);
        self.prefill_units_with(placement, tokens, transports, 0, on_layer, false, Some(scoring))?;
        placement.len += t;
        Ok(crate::shared::probe::ScoreLogits::Recorded)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_step(
        &self,
        placement: &mut Placement,
        tokens: &[u32],
        transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime,
        logit_rows: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        download: bool,
    ) -> Result<Logits> {
        let _coverage_step = self.graph_coverage.step("prefill", 1, tokens.len());
        let start = placement.len;
        let t = tokens.len();
        ensure!(t > 0 && t <= self.prefill_capacity() && start + t <= self.max_context,
            "prefill span of {t} tokens at {start} exceeds the span or context capacity");
        let _ = runtime; // Prefill waves run on the link's transport worker.
        self.cache_cycle(crate::shared::decode_graph::device::Cycle::Prefill);
        let logits = self.prefill_units(placement, tokens, transports, logit_rows, on_layer, download)?;
        placement.len += t;
        Ok(logits)
    }

    /// One decode row per sequence: appends each token and returns the
    /// logits rows [rows, vocab] in order.
    pub fn decode(
        &self,
        rows: &mut [(&mut Placement, u32)],
        transport: Option<&mut SparkLink<'_>>,
        runtime: &tokio::runtime::Runtime,
    ) -> Result<Vec<f32>> {
        let logits = self.decode_device(rows, transport, runtime)?.to_host(self.library)?;
        crate::shared::spark_waves::healthy()?;
        Ok(logits)
    }

    /// [`Self::decode`] leaving the logits on the device.
    pub fn decode_device(
        &self,
        rows: &mut [(&mut Placement, u32)],
        transport: Option<&mut SparkLink<'_>>,
        runtime: &tokio::runtime::Runtime,
    ) -> Result<DeviceLogits> {
        let _coverage_step = self.graph_coverage.step("decode", rows.len(), rows.len());
        ensure!(!rows.is_empty() && rows.len() <= self.verify_rows, "decode batch of {} rows", rows.len());
        for (placement, _) in rows.iter() {
            ensure!(placement.len > 0 && placement.len < self.max_context, "decode at {} outside the context", placement.len);
        }
        let tokens: Vec<u32> = rows.iter().map(|(_, token)| *token).collect();
        let steps: Vec<(&Placement, usize)> = rows.iter().map(|(p, _)| (&**p, p.len)).collect();
        let mut tables = metadata::decode_step(&steps, &self.shape, self.cfg.index_topk, self.c128_width)?;
        tables.pad_c4_geometry(self.shape.units)?;
        let tables = &tables;
        let step = RowStep { tables, tokens: &tokens };
        let transports = match transport {
            Some(transport) => std::slice::from_mut(transport),
            None => &mut [],
        };
        self.cache_cycle(crate::shared::decode_graph::device::Cycle::Decode);
        let logits = self.step(&[step], transports, runtime, tokens.len(), None, false)?;
        for (placement, _) in rows.iter_mut() {
            placement.len += 1;
        }
        logits.device()
    }

    /// Appends each sequence's tokens (one or more) at its length in one
    /// decode-shaped step and returns the logits of every row in order. Each
    /// length advances by its token count; a caller that rejects a suffix
    /// sets the length back (compressor state is addressed by position, so
    /// the rejected rows' writes are simply overwritten later).
    pub fn verify(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime,
    ) -> Result<Vec<f32>> {
        let logits = self.verify_device(sequences, transports, runtime)?.to_host(self.library)?;
        crate::shared::spark_waves::healthy()?;
        Ok(logits)
    }

    /// [`Self::verify`] leaving every row's logits on the device.
    pub fn verify_device(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime,
    ) -> Result<DeviceLogits> {
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect();
        let _coverage_step = self.graph_coverage.step("verify", sequences.len(), tokens.len());
        ensure!(!tokens.is_empty() && tokens.len() <= self.verify_rows, "verify step of {} rows", tokens.len());
        for (placement, tokens) in sequences.iter() {
            ensure!(!tokens.is_empty() && placement.len > 0 && placement.len + tokens.len() <= self.max_context,
                "verify of {} rows at {} outside the context", tokens.len(), placement.len);
        }
        let spans: Vec<(&Placement, usize, usize)> = sequences.iter().map(|(p, t)| (&**p, p.len, t.len())).collect();
        let mut tables = metadata::verify_step(&spans, &self.shape, self.cfg.index_topk, self.c128_width)?;
        tables.pad_c4_geometry(self.shape.units)?;
        let tables = &tables;
        let step = RowStep { tables, tokens: &tokens };
        self.cache_cycle(crate::shared::decode_graph::device::Cycle::Verify);
        let logits = self.step(&[step], transports, runtime, tokens.len(), None, false)?;
        for (placement, tokens) in sequences.iter_mut() {
            placement.len += tokens.len();
        }
        logits.device()
    }

    /// Runs every layer for `lanes` (one decode lane, or prefill lanes of
    /// consecutive rows of one sequence) and returns the logits of the last
    /// `logit_rows` rows across the lanes.
    fn step(
        &self,
        lanes: &[RowStep<'_>],
        transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime,
        logit_rows: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        download: bool,
    ) -> Result<Logits> {
        let transports = RefCell::new(transports);
        // The boundary lives inside the guarded body: the submission guard
        // retires queued owners only on failure.
        crate::shared::experts::rtx::pair::submit(
            || self.require_live(), || self.shutdown_submission(&mut transports.borrow_mut()),
            || {
                self.begin_graph_cycle()?;
                let logits = self.step_inner(lanes, &mut transports.borrow_mut(), runtime, logit_rows, on_layer, download)?;
                self.graph_completed()?;
                Ok(logits)
            })
    }

    fn step_inner(
        &self,
        lanes: &[RowStep<'_>],
        transports: &mut [SparkLink<'_>],
        runtime: &tokio::runtime::Runtime,
        logit_rows: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        download: bool,
    ) -> Result<Logits> {
        // The startup warm runs a synthetic step: no route diagnostic and no
        // Spark request belongs to it, and its captures are the point.
        let mode = StepMode::of(self.graph_warming.get(), self.capture_only.get());
        let warming = mode != StepMode::Serve;
        if !warming {
            self.begin_route_step();
        }
        let h = self.cfg.dim;
        ensure!(lanes.len() == 1 && lanes[0].tables.decode
            && lanes[0].tokens.len() == lanes[0].tables.rows && logit_rows <= lanes[0].tables.rows,
            "single-step requires one decode batch");
        ensure!(on_layer.is_none() && !download, "decode returns device logits");
        if self.decode_workspace.borrow().is_none() {
            *self.decode_workspace.borrow_mut() = Some(self.workspace(self.decode_rows, 1, false)?);
        }
        let workspace = self.decode_workspace.borrow();
        let w = workspace.as_ref().context("decode workspace")?;
        let step = &lanes[0];
        let lane = &w.slots[0];
        let gather = self.embedding.device_gather();
        self.fill(&lane.tables, step.tables)?;
        self.embedding.check(step.tokens)?;
        self.upload(lane.tokens.buffer, bytes_of(step.tokens))?;
        if !gather {
            self.upload(lane.stream_a.buffer, &self.embedding.host_rows_repeated(step.tokens, 4)?)?;
        }
        if !warming {
            self.prepare_route_checks(&[step.tables.rows])?;
        }
        let phase = StepPhase::Decode;
        // Segments run at `bucket` rows (the live count when buckets are off); everything
        // outside them (Spark dispatch, expert graphs, the tail) at the live count.
        let bucket = self.segment_rows(step.tables.rows);
        let bucketed = self.decode_buckets.get();
        let rows_of = |_: usize| Scalar::I32(bucket as i32);
        let peer_workspace = match &self.peer {
            Some(peer) => {
                if peer.decode_workspace.borrow().is_none() {
                    *peer.decode_workspace.borrow_mut() = Some(self.workspace_on(1, self.decode_rows, 1, false)?);
                }
                Some(peer.decode_workspace.borrow())
            }
            None => None,
        };
        let w1 = peer_workspace.as_ref().and_then(|ws| ws.as_ref());
        if let Some(w1) = w1 {
            // Persistent slots are overwritten on their owning streams after
            // prior readers; metadata staging retains each upload's source.
            self.on(1, || {
                self.fill(&w1.slots[0].tables, step.tables)?;
                self.upload(w1.slots[0].tokens.buffer, bytes_of(step.tokens))
            })?;
            if bucketed { self.upload_step_header(1, w1, step.tables.rows, bucket)?; }
            if self.context.is_some() {
                *self.context_units.borrow_mut() = vec![[
                    self.put_context_tables(0, &lane.tables, step.tables, 0, false, &[])?,
                    self.put_context_tables(1, &w1.slots[0].tables, step.tables, 0, false, &[])?,
                ]];
            }
        }
        if bucketed { self.upload_step_header(0, w, step.tables.rows, bucket)?; }
        {
            let (tables, lane) = (lanes[0].tables, &w.slots[0]);
            let (t, rows) = (tables.rows, rows_of(0));
            // Decode waves go to the first transport's exchange; its one
            // return slot's planes are baked into the replayed graphs (they
            // never move). A landed wave is consumed after the replay whose
            // post reduced it.
            let mut decode_link = transports.first_mut().filter(|_| !self.skip_routed);
            let decode_reduction = match decode_link.as_deref_mut() {
                Some(link) => {
                    let exchange = link.exchange()?;
                    ensure!(exchange.waves() == 1, "V4 decode bakes one return slot's planes into its graphs");
                    Some(exchange.reduction(0)?)
                }
                None if self.skip_routed || self.local_layers() == self.weights.layers.len() =>
                    None,
                None => anyhow::bail!("no transport"),
            };
            let mut unread = false;
            let local_layers = self.local_layers();
            let mut ranks = 0usize;
            for (layer, weights) in self.weights.layers.iter().enumerate() {
                let previous = ranks;
                // One segment: the previous layer's FFN reduce + mHC post, then
                // this layer's attention, router and expert input quantization,
                // replayed as a CUDA graph keyed by everything it bakes in.
                let segment = || -> Result<()> {
                    let _live = self.live_scope(0, w)?;
                    if layer == 0 && gather {
                        self.gather_streams(lane, bucket)?;
                    }
                    if let (0, Some(w1)) = (layer, w1) {
                        self.record_peer(0, "entry", DIRECT, true, 0, 0);
                        self.exchange()?.push_to(0, DIRECT, lane.stream_a.buffer.ptr, w1.slots[0].stream_a.buffer.ptr,
                            bucket * 4 * h * 2)?;
                    }
                    if previous > 0 {
                        self.post_layer(w, lane, 0, previous, decode_reduction.clone(), rows, layer - 1, Close::Post)?;
                        // Taps stay outside bucketed graphs: they run after the replay at exact rows.
                        if !bucketed { self.tap(w, lane, layer - 1, t)?; }
                    }
                    if w1.is_some() {
                        self.attention_split(layer, weights, tables, lane, 0, w, rows, phase, Pre::Run)?;
                    } else {
                        self.attention(layer, weights, tables, lane, w, rows, phase, Pre::Run)?;
                    }
                    Ok(())
                };
                let key = GraphKey {
                    layer,
                    rows: bucket,
                    chunked: tables.chunked,
                    attention: self.attention_kind(weights.ratio, tables),
                    table_width: tables.c4_table_width,
                    table_stride: tables.c4_table_stride,
                    previous,
                    tp2_broadcast: false, exchange_f32: false,
                };
                if self.mixed_attention(weights.ratio, tables) {
                    self.coverage_legacy(0, key, crate::shared::decode_graph::census::Launch::Eager, "mixed-c128");
                    segment()?;
                } else { self.replay_on(0, key, segment)?; }
                if bucketed && previous > 0 && mode.segments_run() {
                    // Stream a still holds the previous layer's output: the segment's
                    // attention writes stream b. Exact rows, ordered after the replay.
                    self.tap(w, lane, layer - 1, t)?;
                }
                if std::mem::take(&mut unread) {
                    // The replay's post reduced the previous layer's planes.
                    decode_link.as_deref_mut().context("decode transport")?.exchange()?.consumed(0, self.stream)?;
                }
                if let Some(w1) = w1 {
                    // Rank 1's segments: layer 0 after rank 0's, then each next one before the
                    // host waits in this layer's exchange.
                    if layer == 0 {
                        self.peer_segment(0, tables, w1, bucket, phase)?;
                    }
                    self.peer_experts(layer, 0, w1, t, true)?;
                    if layer + 1 < self.weights.layers.len() {
                        self.peer_segment(layer + 1, tables, w1, bucket, phase)?;
                    }
                }
                let _ = runtime;
                ranks = self.decode_experts(layer, t, w, lane, phase, decode_link.as_deref_mut())?;
                unread = !warming && layer >= local_layers && !self.skip_routed && ranks != CHUNKED_SPARK_EXPERTS;
                crate::shared::console::layer_mark(layer);
            }
            // The tail: the last post, its taps and the drafter's KV, then the head.
            let last = self.weights.layers.len() - 1;
            let key = GraphKey { layer: TAIL_SEGMENT, rows: t, chunked: false, attention: "tail", table_width: 0,
                table_stride: 0, previous: ranks, tp2_broadcast: false, exchange_f32: false };
            // The tail is exact-row (shared tail policy): its own live count, exact programs.
            let tail_rows = Scalar::I32(t as i32);
            let tail = || -> Result<()> {
                if ranks > 0 {
                    self.post_layer(w, lane, 0, ranks, decode_reduction.clone(), tail_rows, last, Close::Post)?;
                    self.tap(w, lane, last, t)?;
                }
                self.write_draft_kv(w, lane, t, phase)?;
                self.head_launch(&lane.stream_a, t, t, 0, w)
            };
            // The tail is never part of the startup prewarm set, so the eager
            // pass runs it for first touch and leaves its capture to the first
            // request. A capture pass cannot: it records graph bodies and runs
            // none of them, so the tail's TP2 close would wait for the peer
            // push that only a segment body issues.
            if warming {
                if mode.tail_runs() { tail()?; }
            } else {
                self.replay(key, tail)?;
            }
            if unread {
                decode_link.as_deref_mut().context("decode transport")?.exchange()?.consumed(0, self.stream)?;
            }
            if !warming {
                self.finish_route_step()?;
            }
            Ok(Logits::Device(Some(self.device_logits(w, t))))
        }
    }

    /// The step's token embeddings, four copies per row, into the lane's streams.
    fn gather_streams(&self, lane: &UnitSlot<'_>, rows: usize) -> Result<()> {
        let producer = crate::shared::peer_split::RankDevice { device: self.device, stream: self.stream };
        let live = self.live_rows_of(0);
        if !live.is_null() {
            // SAFETY: as below; the step header stays live through every replay of this graph.
            return unsafe { self.embedding.gather_live(lane.tokens.buffer.ptr, std::ptr::null(), rows, 4,
                std::ptr::null(), lane.stream_a.buffer.ptr, live, producer) };
        }
        // SAFETY: the lane's token ids are copied in before the stream reaches
        // the gather; its streams hold [rows, 4, dim] BF16.
        unsafe { self.embedding.gather(lane.tokens.buffer.ptr, std::ptr::null(), rows, 4, std::ptr::null(),
            lane.stream_a.buffer.ptr, None, producer) }
    }

    /// The first `rows` rows of the workspace's vocabulary logits.
    fn device_logits(&self, w: &Workspace<'_>, rows: usize) -> DeviceLogits {
        let vocab = self.cfg.vocab_size;
        DeviceLogits { ptr: w.vocab_logits.buffer.ptr, rows, vocab, stride: vocab, stream: self.stream, greedy: None }
    }

    fn mixed_attention(&self, ratio: usize, tables: &StepTables) -> bool {
        tables.decode && ratio == 128 && self.attention_reduction.mixed_indexed_rows(&tables.c128_lengths)
    }

    /// Which sparse attention a layer runs this step.
    fn attention_kind(&self, ratio: usize, tables: &StepTables) -> &'static str {
        match ratio {
            4 if tables.c4_groups > 0 => "c4",
            128 if tables.c128_groups > 0 => "c128",
            _ => "win",
        }
    }

    fn coverage_launch(&self, segment: &'static str, rank: usize, lane: usize, rows: usize,
        launch: crate::shared::decode_graph::census::Launch, reason: &'static str) {
        if !self.graph_coverage.enabled() { return; }
        let mode = if self.context.is_some() { "context" }
            else if self.peer.is_some() { "heads" } else { "single" };
        self.graph_coverage.record(mode, segment, rank, lane, rows, launch, reason);
    }

    // Legacy graphs combine logical segments. Count their actual composition,
    // not only the containing graph.
    fn coverage_legacy(&self, rank: usize, key: GraphKey,
        launch: crate::shared::decode_graph::census::Launch, reason: &'static str) {
        if !self.graph_coverage.enabled() { return; }
        key.coverage_segments(rank, self.skip_routed, self.tp2_layer(key.layer),
            self.draft_ready(), self.cfg.n_layers - 1, &self.cfg.dspark_target_layer_ids,
            |lane, segment| self.coverage_launch(segment, rank, lane, key.rows, launch, reason));
    }

    /// Launches `segment` through a captured graph for `key`, capturing it the
    /// first time.
    fn replay(&self, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.replay_on(0, key, segment)
    }

    /// [`Self::replay`] on rank `rank`'s stream (its own graphs).
    fn replay_on(&self, rank: usize, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.require_live()?;
        let mut key = key;
        if let Some(tp2) = &self.tp2 {
            key.tp2_broadcast = tp2.broadcast();
            key.exchange_f32 = self.exchange_policy.is_f32(key.rows, self.decode_rows);
        }
        // The warm's eager pass: load modules and allocate graph-free
        // workspaces once before any capture, outside executable residency. It
        // never touches the cache, so it consumes no capture budget.
        if self.graph_warming.get() {
            return segment();
        }
        // Diagnostic copies must never become permanent graph nodes.
        if self.tp2.as_ref().is_some_and(|t| t.checking.get()) && !self.capture_only.get() {
            self.coverage_legacy(rank, key, crate::shared::decode_graph::census::Launch::Eager, "route-check");
            return segment();
        }
        let graphs = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.graphs,
            _ => &self.graphs,
        };
        let stream = self.stream_of(rank);
        let cached = graphs.borrow_mut().cached_launch(&key).map(|graph| graph.0);
        if let Some(raw) = cached {
            if self.capture_only.get() { return Ok(()); }
            self.coverage_legacy(rank, key, crate::shared::decode_graph::census::Launch::Replay, "hit");
            // SAFETY: the graph's pointers are persistent engine buffers of that rank.
            return self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, raw, stream, graphs.borrow().launch_tally()) });
        }
        let pinned = self.graph_pinned(&key);
        let mut ticket = match graphs.borrow_mut().cache_ticket(&key, pinned, None) {
            Some(ticket) => ticket,
            None => {
                self.graph_eager.set(self.graph_eager.get() + 1);
                // Warming captures only: running the body here would execute
                // uninitialized routes or wait for peer work nobody queued.
                if self.capture_only.get() { return Ok(()); }
                self.coverage_legacy(rank, key, crate::shared::decode_graph::census::Launch::Eager, "no-room");
                return segment();
            }
        };
        // No synchronization here: peer segments may not yet have been queued.
        // SAFETY: capture records launches on this rank's persistent stream.
        if let Err(error) = self.on(rank, || unsafe { crate::shared::decode_graph::begin_capture(&self.library, stream, &ticket) }) {
            if graphs.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "graph capture unavailable; running eagerly");
            }
            if self.capture_only.get() { return Ok(()); }
            return segment();
        }
        let captured = segment();
        let exec = self.on(rank, || unsafe { crate::shared::decode_graph::end_capture(&self.library, stream, &mut ticket) });
        if let Err(error) = captured {
            graphs.borrow_mut().cache_ticket_failed(ticket, exec.as_ref().err().unwrap_or(&error));
            if let Ok((raw, _, _, _, _)) = exec { drop(GraphExec(raw, self.library)); }
            return Err(error);
        }
        let (raw, nodes, width, spans_devices, inspection_error) = match exec {
            Ok(info) => info,
            Err(error) => {
                if graphs.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "graph instantiation unavailable; running eagerly");
                }
                if self.capture_only.get() { return Ok(()); }
                return segment();
            }
        };
        if let Some(error) = inspection_error {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(site = "deepseek_v4.decode", %error,
                "graph topology unknown; retaining executable without chain reuse"));
        }
        let graph = GraphExec(raw, self.library);
        crate::shared::decode_graph::census::capture_key("deepseek_v4", "decode",
            graphs.as_ptr() as usize, rank as i32, None, &key, graph.0);
        // Own the executable and ticket before launch: a launch error is drained
        // by the submission guard before either its pointers or owner can retire.
        graphs.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
        self.graph_captures.set(self.graph_captures.get() + 1);
        if key.attention.starts_with("tp2-") {
            self.expert_graph_captures.set(self.expert_graph_captures.get() + 1);
        }
        if self.capture_only.get() { return Ok(()); }
        self.coverage_legacy(rank, key, crate::shared::decode_graph::census::Launch::CaptureLaunch, "first-miss");
        let bank = graphs.borrow();
        let graph = bank.get(&key).context("inserted graph")?;
        self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, graph.0, stream, bank.launch_tally()) })
    }

    /// Rank 1's decode segment of `layer`: the previous layer's FFN close, then this
    /// layer's share (see [`Self::peer_front`]), replayed as its own graph.
    /// `t` is the segment's rows: the step's bucket ([`Self::segment_rows`]).
    fn peer_segment(&self, layer: usize, tables: &StepTables, w1: &Workspace<'_>, t: usize, phase: StepPhase) -> Result<()> {
        let rows = Scalar::I32(t as i32);
        let lane = &w1.slots[0];
        let segment = || -> Result<()> {
            let _live = self.live_scope(1, w1)?;
            if layer > 0 {
                self.peer_post(layer - 1, lane, 0, w1, rows, Close::Post)?;
            }
            self.peer_front(layer, tables, lane, 0, w1, rows, phase, Pre::Run)
        };
        let key = GraphKey { layer, rows: t, chunked: tables.chunked,
            attention: self.attention_kind(self.peer()?.layers[layer].ratio, tables),
            table_width: tables.c4_table_width, table_stride: tables.c4_table_stride, previous: usize::from(layer > 0), tp2_broadcast: false, exchange_f32: false };
        if self.mixed_attention(self.peer()?.layers[layer].ratio, tables) {
            self.coverage_legacy(1, key, crate::shared::decode_graph::census::Launch::Eager, "mixed-c128");
            segment()
        } else { self.replay_on(1, key, segment) }
    }

    /// The layer's routed partials + shared expert, reduced, then its `close`
    /// ([`Self::close_on`]) into stream a.
    fn post(&self, w: &Workspace<'_>, lane: &UnitSlot<'_>, ranks: usize, rows: Scalar,
        layer: usize, close: Close) -> Result<()> {
        let x = match ranks {
            SKIPPED_EXPERTS => lane.shared.buffer.ptr,
            LOCAL_EXPERTS => self.local_output(layer, 0)?,
            _ => w.delta.buffer.ptr,
        };
        self.close_on(0, w, lane, x, layer, rows, close)
    }

    /// A backbone layer's [`Self::post`] for lane `index`: [`Self::post_split`] under a head split.
    #[allow(clippy::too_many_arguments)]
    fn post_layer(&self, w: &Workspace<'_>, lane: &UnitSlot<'_>, index: usize, ranks: usize,
        reduction: Option<crate::shared::spark_waves::ReplyReduction<'_>>, rows: Scalar, layer: usize, close: Close)
        -> Result<()> {
        if let Some(reduction) = reduction.filter(|_| !matches!(ranks, LOCAL_EXPERTS | SKIPPED_EXPERTS | CHUNKED_SPARK_EXPERTS)) {
            let Scalar::I32(count) = rows else { unreachable!() };
            // SAFETY: the landed decode slot and workspace outlive this graph and every replay.
            unsafe { reduction.launch(self.library, lane.shared.buffer.ptr.cast(), w.delta.buffer.ptr.cast(),
                count as usize, self.stream).with_context(|| format!("layer {layer} expert reduction"))?; }
        }
        if self.peer.is_some() {
            self.post_split(w, lane, index, ranks, rows, layer, close)
        } else {
            self.post(w, lane, ranks, rows, layer, close)
        }
    }

    /// [`Self::post`] on rank 0 under a head split (lane `index`): the routed sum
    /// with this GPU's shared-expert half (or the local layer's output, or the
    /// half alone when routed experts are skipped), sent to rank 1 first (not after
    /// the last layer), plus rank 1's half, then its `close`.
    #[allow(clippy::too_many_arguments)]
    fn post_split(&self, w: &Workspace<'_>, lane: &UnitSlot<'_>, index: usize, ranks: usize, rows: Scalar, layer: usize,
        close: Close) -> Result<()> {
        let Scalar::I32(count) = rows else { unreachable!() };
        if self.tp2_layer(layer) && ranks == LOCAL_EXPERTS {
            return self.tp2_post(0, layer, index, w, lane, count as usize, close);
        }
        let base = match ranks {
            SKIPPED_EXPERTS => lane.shared.buffer.ptr,
            LOCAL_EXPERTS => self.local_output(layer, index)?,
            _ => w.delta.buffer.ptr,
        };
        let (exchange, ffn) = (self.exchange()?, slot(layer, true, index));
        if layer + 1 < self.cfg.n_layers {
            self.record_peer(0, "ffn", ffn, true, layer, index);
            exchange.push(0, ffn, base, count as usize * self.cfg.dim * 2)?;
        }
        self.record_peer(0, "ffn", ffn, false, layer, index);
        exchange.wait(0, ffn)?;
        self.add(0, base, exchange.recv(0, ffn)?, w.sum.buffer.ptr, count as usize)?;
        self.close_on(0, w, lane, w.sum.buffer.ptr, layer, rows, close)
    }

    /// Rank 1's share of `layer` for its lane `index` (`lane`, `w` its own):
    /// (layer 0: rank 0's residual streams in), its heads' attention and the
    /// attention all-reduce, mHC post_pre, then its shared-expert half out to rank 0.
    #[allow(clippy::too_many_arguments)]
    fn peer_front(&self, layer: usize, tables: &StepTables, lane: &UnitSlot<'_>, index: usize, w: &Workspace<'_>,
        rows: Scalar, phase: StepPhase, pre: Pre) -> Result<()> {
        ensure!(phase == StepPhase::from_decode(tables.decode),
            "V4 peer_front phase {phase:?} disagrees with tables.decode={}", tables.decode);
        let peer = self.peer()?;
        let weights = &peer.layers[layer];
        let exchange = self.exchange()?;
        if layer == 0 {
            let entry = if tables.decode { DIRECT } else { slot(0, false, index) };
            self.record_peer(1, "entry", entry, false, 0, index);
            exchange.wait(1, entry)?;
        }
        self.attention_front(1, layer, weights, tables, lane, w, rows, phase, pre)?;
        self.attention_sum(1, layer, index, w, rows)?;
        self.attention_back(1, layer, phase, weights, lane, w, rows, w.sum.buffer.ptr)?;
        self.run_on(1, weights.ffn_split, &format!("shared_ffn_m{}", self.kernel_rows(phase)), &[
            ("x", w.y.buffer.ptr), ("w13", weights.ptr("w13")?), ("w13_scale", weights.ptr("w13_scale")?),
            ("w2", weights.ptr("w2")?), ("w2_scale", weights.ptr("w2_scale")?), ("out", lane.shared.buffer.ptr),
            ("scratch", w.scratch.buffer.ptr),
        ], &[rows]).with_context(|| format!("layer {layer} shared expert (rank 1)"))?;
        let Scalar::I32(t) = rows else { unreachable!() };
        if self.tp2_layer(layer) {
            if peer_front_runs_tp2_experts(phase, true) {
                self.tp2_experts(1, layer, index, w, t as usize, false)?;
            }
            Ok(())
        } else {
            self.record_peer(1, "ffn", slot(layer, true, index), true, layer, index);
            exchange.push(1, slot(layer, true, index), lane.shared.buffer.ptr, t as usize * self.cfg.dim * 2)
        }
    }

    fn peer_experts(&self, layer: usize, index: usize, w: &Workspace<'_>, t: usize, decode: bool) -> Result<()> {
        if !self.tp2_layer(layer) { return Ok(()); }
        let run = || self.tp2_experts(1, layer, index, w, t, decode);
        if decode { self.replay_on(1, self.tp2_key(layer, t, index), run) } else { run() }
    }

    fn expert_key(layer: usize, rows: usize, index: usize) -> GraphKey {
        GraphKey { layer, rows, chunked: false, attention: "local-experts",
            table_width: 0, table_stride: 0, previous: index, tp2_broadcast: false, exchange_f32: false }
    }

    /// Rank 1's FFN close of `layer` (not after the last layer): rank 0's routed +
    /// shared sum in, plus its own shared half (the same operands as rank 0's sum),
    /// then its `close` into its stream a.
    fn peer_post(&self, layer: usize, lane: &UnitSlot<'_>, index: usize, w: &Workspace<'_>, rows: Scalar,
        close: Close) -> Result<()> {
        if layer + 1 >= self.cfg.n_layers {
            return Ok(());
        }
        let Scalar::I32(count) = rows else { unreachable!() };
        if self.tp2_layer(layer) && !self.skip_routed {
            return self.tp2_post(1, layer, index, w, lane, count as usize, close);
        }
        let (exchange, ffn) = (self.exchange()?, slot(layer, true, index));
        self.record_peer(1, "ffn", ffn, false, layer, index);
        exchange.wait(1, ffn)?;
        self.add(1, exchange.recv(1, ffn)?, lane.shared.buffer.ptr, w.sum.buffer.ptr, count as usize)?;
        self.close_on(1, w, lane, w.sum.buffer.ptr, layer, rows, close)
    }

    /// Rank `rank`'s FFN close of `layer` over the FFN output `x` (stream b -> stream a). Under
    /// [`Close::Chain`] the one mHC post_pre also runs `layer + 1`'s attention pre (rank `rank`'s
    /// copy of its weights): its post and comb into the lane, its input into `attn_in`.
    #[allow(clippy::too_many_arguments)]
    fn close_on(&self, rank: usize, w: &Workspace<'_>, lane: &UnitSlot<'_>, x: *mut c_void, layer: usize,
        rows: Scalar, close: Close) -> Result<()> {
        let (a, b) = (&lane.stream_a, &lane.stream_b);
        let Close::Chain { phase } = close else {
            return self.run_on(rank, false, "mhc_post", &[
                ("x", x), ("residual", b.buffer.ptr), ("prev_post", lane.post.buffer.ptr),
                ("prev_comb", lane.comb.buffer.ptr), ("out", a.buffer.ptr),
            ], &[rows]);
        };
        let layers = if rank == 0 { &self.weights.layers } else { &self.peer()?.layers };
        let next = layers.get(layer + 1).with_context(|| format!("layer {layer} chains into no next layer"))?;
        self.run_on(rank, false, &format!("mhc_post_pre_m{}", self.kernel_rows(phase)), &[
            ("x", x), ("residual", b.buffer.ptr), ("prev_post", lane.post.buffer.ptr),
            ("prev_comb", lane.comb.buffer.ptr), ("fn", next.ptr("attn.fn")?), ("scale", next.ptr("attn.scale")?),
            ("base", next.ptr("attn.base")?), ("norm", next.ptr("attn.norm")?), ("residual_out", a.buffer.ptr),
            ("post", lane.post.buffer.ptr), ("comb", lane.comb.buffer.ptr), ("y", lane.attn_in.buffer.ptr),
            ("scratch", w.scratch.buffer.ptr),
        ], &[rows])
    }

    /// mHC pre (`pre`), producer, compressor/indexer, sparse MLA, wo, mHC post_pre,
    /// router scores and expert input quantization (stream a -> stream b, y).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        layer: usize,
        weights: &LayerWeights<'_>,
        tables: &StepTables,
        lane: &UnitSlot<'_>,
        w: &Workspace<'_>,
        rows: Scalar,
        phase: StepPhase,
        pre: Pre,
    ) -> Result<()> {
        ensure!(phase == StepPhase::from_decode(tables.decode),
            "V4 attention phase {phase:?} disagrees with tables.decode={}", tables.decode);
        self.attention_front(0, layer, weights, tables, lane, w, rows, phase, pre)?;
        self.attention_back(0, layer, phase, weights, lane, w, rows, w.delta.buffer.ptr)
    }

    /// [`Self::attention`] on rank 0 under a head split: the front, the attention
    /// all-reduce with rank 1 (lane `index`'s slot), then the back on the sum.
    #[allow(clippy::too_many_arguments)]
    fn attention_split(&self, layer: usize, weights: &LayerWeights<'_>, tables: &StepTables, lane: &UnitSlot<'_>,
        index: usize, w: &Workspace<'_>, rows: Scalar, phase: StepPhase, pre: Pre) -> Result<()> {
        ensure!(phase == StepPhase::from_decode(tables.decode),
            "V4 attention_split phase {phase:?} disagrees with tables.decode={}", tables.decode);
        self.attention_front(0, layer, weights, tables, lane, w, rows, phase, pre)?;
        self.attention_sum(0, layer, index, w, rows)?;
        self.attention_back(0, layer, phase, weights, lane, w, rows, w.sum.buffer.ptr)
    }

    /// Rank `rank`'s attention partial into `delta` pushed to the other GPU, the
    /// other's waited for, and their sum (local first: the same operands on both
    /// GPUs, so the same bits) into `sum`.
    fn attention_sum(&self, rank: usize, layer: usize, lane: usize, w: &Workspace<'_>, rows: Scalar) -> Result<()> {
        let Scalar::I32(t) = rows else { unreachable!() };
        let (exchange, at) = (self.exchange()?, slot(layer, false, lane));
        let bytes = t as usize * self.cfg.dim * 2;
        self.record_peer(rank, "attention", at, true, layer, lane);
        exchange.push(rank, at, w.delta.buffer.ptr, bytes)?;
        self.record_peer(rank, "attention", at, false, layer, lane);
        exchange.wait(rank, at)?;
        self.add(rank, w.delta.buffer.ptr, exchange.recv(rank, at)?, w.sum.buffer.ptr, t as usize)
    }

    /// `out = bf16(a + b)` over `t` rows on rank `rank` (a sum of two partials: the
    /// same bits whichever GPU adds them).
    fn add(&self, rank: usize, a: *mut c_void, b: *mut c_void, out: *mut c_void, t: usize) -> Result<()> {
        let live = self.live_rows_of(rank);
        if !live.is_null() {
            return self.exchange()?.add_live(rank, a, b, out, t, self.cfg.dim, live);
        }
        self.exchange()?.add(rank, a, b, out, t * self.cfg.dim)
    }

    /// mHC pre (`pre`), producer, compressor/indexer, sparse MLA and wo into `delta` on
    /// rank `rank` (under a head split: its heads, a partial wo sum).
    #[allow(clippy::too_many_arguments)]
    fn attention_front(
        &self,
        rank: usize,
        layer: usize,
        weights: &LayerWeights<'_>,
        tables: &StepTables,
        lane: &UnitSlot<'_>,
        w: &Workspace<'_>,
        rows: Scalar,
        phase: StepPhase,
        pre: Pre,
    ) -> Result<()> {
        ensure!(phase == StepPhase::from_decode(tables.decode),
            "V4 attention_front phase {phase:?} disagrees with tables.decode={}", tables.decode);
        if self.context.as_ref().is_some_and(|c| c.ordinal(layer).is_some()) {
            if phase.is_decode() {
                return self.context_decode_front(rank, layer, weights, tables, lane, w, rows, phase, pre);
            }
            let unit = self.context_units.borrow().get(lane.index).map(|u| u[rank].clone())
                .context("context step tables")?;
            return self.context_prefill_front(rank, layer, weights, tables, lane, lane.index, w, rows, phase, &unit, pre);
        }
        self.attention_produce(rank, layer, weights, lane, w, rows, phase, pre)?;
        let cache = &self.caches_on(rank)[layer];
        let rope = self.attention_rope(rank, weights.ratio);
        let (attention, indexed_cache, indexed_indices, indexed_lengths) =
            self.compress(rank, layer, weights, cache, None, tables, lane, w, rope, rows, phase)?;
        debug_assert_eq!(attention, self.attention_kind(weights.ratio, tables));
        self.attention_sparse(rank, weights, tables, lane, w, rows, phase,
            cache.main.buffer.ptr, indexed_cache, indexed_indices, indexed_lengths)?;
        self.attention_project(rank, weights, lane, w, rows, phase)
    }

    fn attention_rope(&self, rank: usize, ratio: usize) -> &Dev<'a> {
        match (rank, &self.peer, ratio) {
            (1, Some(peer), 0) => &peer.rope_window,
            (1, Some(peer), _) => &peer.rope_compressed,
            (_, _, 0) => &self.rope_window,
            _ => &self.rope_compressed,
        }
    }

    /// The replicated mHC/latent producer, with only its query heads split. Under
    /// [`Pre::Fused`] the lane already holds the layer's mHC pre (post, comb and `attn_in`).
    #[allow(clippy::too_many_arguments)]
    fn attention_produce(&self, rank: usize, layer: usize, weights: &LayerWeights<'_>,
        lane: &UnitSlot<'_>, w: &Workspace<'_>, rows: Scalar, phase: StepPhase, pre: Pre) -> Result<()> {
        let m = &lane.tables;
        let (pools, rope_window, rope_compressed) = match (rank, &self.peer) {
            (1, Some(peer)) => (&peer.pools, &peer.rope_window, &peer.rope_compressed),
            _ => (&self.pools, &self.rope_window, &self.rope_compressed),
        };
        let cache = &pools[layer];
        let ratio = weights.ratio;
        let rope = if ratio == 0 { rope_window } else { rope_compressed };
        let split = weights.attention_split;
        let a = &lane.stream_a;
        if pre == Pre::Run {
            self.run_on(rank, false, "mhc_pre", &[
                ("residual", a.buffer.ptr), ("fn", weights.ptr("attn.fn")?), ("scale", weights.ptr("attn.scale")?),
                ("base", weights.ptr("attn.base")?), ("norm", weights.ptr("attn.norm")?), ("post", lane.post.buffer.ptr),
                ("comb", lane.comb.buffer.ptr), ("y", lane.attn_in.buffer.ptr), ("scratch", w.scratch.buffer.ptr),
            ], &[rows])?;
        }
        self.run_on(rank, split, &format!("producer_m{}", self.kernel_rows(phase)), &[
            ("hidden", lane.attn_in.buffer.ptr), ("positions", m.positions.buffer.ptr), ("main_slots", m.main_slots.buffer.ptr),
            ("cos_sin", rope.buffer.ptr), ("w_qkv", weights.ptr("w_qkv")?), ("w_qkv_scale", weights.ptr("w_qkv_scale")?),
            ("w_q", weights.ptr("w_q")?), ("w_q_scale", weights.ptr("w_q_scale")?), ("q_norm", weights.ptr("q_norm")?),
            ("kv_norm", weights.ptr("kv_norm")?), ("main_kv_cache", cache.main.buffer.ptr), ("query", w.query.buffer.ptr),
            ("q_rank", w.q_rank.buffer.ptr), ("scratch", w.scratch.buffer.ptr),
        ], &[rows])
    }

    /// Heads arithmetic over either the pool or a gathered context view.
    #[allow(clippy::too_many_arguments)]
    fn attention_sparse(&self, rank: usize, weights: &LayerWeights<'_>, tables: &StepTables,
        lane: &UnitSlot<'_>, w: &Workspace<'_>, rows: Scalar, phase: StepPhase, main: *mut c_void,
        indexed_cache: *mut c_void, indexed_indices: *mut c_void, indexed_lengths: *mut c_void) -> Result<()> {
        let m = &lane.tables;
        let mode = if phase.is_decode() { "decode" } else { "prefill" };
        let attention = self.attention_kind(weights.ratio, tables);
        if self.mixed_attention(weights.ratio, tables) {
            // These exports have different SWA chunk folds. Keep each row on its
            // serial route; common all-window/all-compressed graphs are unchanged.
            let heads = self.cfg.n_heads / if weights.attention_split { 2 } else { 1 };
            let at = |dev: &Dev<'_>, start: usize, count: usize, stride: usize| -> Result<*mut c_void> {
                let end = start.checked_add(count).and_then(|n| n.checked_mul(stride))
                    .context("attention row range overflow")?;
                ensure!(end <= dev.buffer.bytes, "attention row range exceeds its buffer");
                Ok(dev.buffer.ptr.cast::<u8>().wrapping_add(start * stride).cast())
            };
            for range in self.attention_reduction.indexed_ranges(&tables.c128_lengths) {
                let (start, count) = (range.start, range.rows);
                let attention = if range.compressed { "c128" } else { "win" };
                self.run_on(rank, weights.attention_split, &format!("sparse_mla_{mode}_{attention}_m{}", self.kernel_rows(phase)), &[
                    ("q", at(&w.query, start, count, heads * 512 * 2)?),
                    ("swa_cache", main),
                    ("swa_indices", at(&m.swa_indices, start, count, metadata::WINDOW * 4)?),
                    ("swa_lengths", at(&m.swa_lengths, start, count, 4)?),
                    ("indexed_cache", indexed_cache),
                    ("indexed_indices", at(&m.c128_indices, start, count, self.c128_width * 4)?),
                    ("indexed_lengths", at(&m.c128_lengths, start, count, 4)?),
                    ("attn_sink", weights.ptr("attn_sink")?),
                    ("out", at(&w.attn_out, start, count, heads * 512 * 2)?),
                    ("scratch", w.scratch.buffer.ptr),
                ], &[Scalar::I32(i32::try_from(count)?)])?;
            }
            return Ok(());
        }
        self.run_on(rank, weights.attention_split, &format!("sparse_mla_{mode}_{attention}_m{}", self.kernel_rows(phase)), &[
            ("q", w.query.buffer.ptr), ("swa_cache", main), ("swa_indices", m.swa_indices.buffer.ptr),
            ("swa_lengths", m.swa_lengths.buffer.ptr), ("indexed_cache", indexed_cache),
            ("indexed_indices", indexed_indices), ("indexed_lengths", indexed_lengths),
            ("attn_sink", weights.ptr("attn_sink")?), ("out", w.attn_out.buffer.ptr), ("scratch", w.scratch.buffer.ptr),
        ], &[rows])
    }

    fn attention_project(&self, rank: usize, weights: &LayerWeights<'_>, lane: &UnitSlot<'_>,
        w: &Workspace<'_>, rows: Scalar, phase: StepPhase) -> Result<()> {
        let m = &lane.tables;
        let rope = self.attention_rope(rank, weights.ratio);
        self.run_on(rank, weights.attention_split, &format!("wo_m{}", self.kernel_rows(phase)), &[
            ("o", w.attn_out.buffer.ptr), ("positions", m.positions.buffer.ptr), ("cos_sin", rope.buffer.ptr),
            ("wo_a", weights.ptr("wo_a")?), ("wo_a_scale", weights.ptr("wo_a_scale")?), ("wo_b", weights.ptr("wo_b")?),
            ("wo_b_scale", weights.ptr("wo_b_scale")?), ("out", w.delta.buffer.ptr), ("scratch", w.scratch.buffer.ptr),
        ], &[rows])
    }

    pub(super) fn router_scores_program(&self, phase: StepPhase) -> String {
        router_scores_program_for_phase(phase, self.decode_rows)
    }

    /// mHC post_pre over the attention output `x` (stream a -> stream b, y), then on
    /// rank 0 the router scores and expert input quantization.
    #[allow(clippy::too_many_arguments)]
    fn attention_back(&self, rank: usize, layer: usize, phase: StepPhase, weights: &LayerWeights<'_>, lane: &UnitSlot<'_>, w: &Workspace<'_>, rows: Scalar,
        x: *mut c_void) -> Result<()> {
        let (a, b) = (&lane.stream_a, &lane.stream_b);
        self.run_on(rank, false, &format!("mhc_post_pre_m{}", self.kernel_rows(phase)), &[
            ("x", x), ("residual", a.buffer.ptr), ("prev_post", lane.post.buffer.ptr),
            ("prev_comb", lane.comb.buffer.ptr), ("fn", weights.ptr("ffn.fn")?), ("scale", weights.ptr("ffn.scale")?),
            ("base", weights.ptr("ffn.base")?), ("norm", weights.ptr("ffn.norm")?), ("residual_out", b.buffer.ptr),
            ("post", lane.post.buffer.ptr), ("comb", lane.comb.buffer.ptr), ("y", w.y.buffer.ptr), ("scratch", w.scratch.buffer.ptr),
        ], &[rows])?;
        if rank != 0 && !self.tp2_layer_weights(weights) {
            return Ok(());
        }
        let Scalar::I32(t) = rows else { unreachable!() };
        let router = self.router_scores_program(phase);
        self.run_on(rank, false, &router, &[
            ("x", w.y.buffer.ptr), ("w", weights.ptr("gate")?), ("logits", w.logits.buffer.ptr),
        ], &[rows])?;
        let (bias, tid2eid) = if weights.hash {
            (std::ptr::null_mut(), weights.ptr("gate.tid2eid")?)
        } else {
            (weights.ptr("gate.bias")?, std::ptr::null_mut())
        };
        // SAFETY: logits, routing tables, tokens and route outputs are live
        // device buffers sized for this step's rows.
        // Inside a bucketed segment: padded rows route to UINT32_MAX with zero weight, and
        // the usage tally counts the live rows only.
        let live = self.live_rows_of(rank);
        self.on(rank, || unsafe {
            if live.is_null() {
                self.library.dsv4_router_select(w.logits.buffer.ptr, bias, tid2eid, lane.tokens.buffer.ptr,
                    w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t as usize, self.cfg.n_routed_experts,
                    self.cfg.n_activated_experts, self.cfg.route_scale as f32, self.stream_of(rank))?;
            } else {
                // `cuteafd_dsv4_router_select` is `cuteafd_router_select` with sqrtsoftplus scores.
                self.library.router_select_live(w.logits.buffer.ptr, bias, tid2eid, lane.tokens.buffer.ptr,
                    w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t as usize, self.cfg.n_routed_experts,
                    self.cfg.n_activated_experts, self.cfg.route_scale as f32, false, live, self.stream_of(rank))?;
            }
            if let Some(usage) = &self.expert_usage {
                let usage_phase = if phase.is_decode() { cuteafd_ffi::expert_usage::UsagePhase::Decode }
                    else { cuteafd_ffi::expert_usage::UsagePhase::Prefill };
                let real_rows = (!live.is_null()).then_some(live.cast::<i32>());
                usage.routes(self.device, layer, usage_phase)?.record(w.route_ids.buffer.ptr, t as usize, real_rows, u32::MAX,
                    rank == 0, self.stream_of(rank))?;
            }
            Ok(())
        })?;
        self.quantize_input(rank, w, lane, t as usize)
    }

    fn quantize_input(&self, rank: usize, w: &Workspace<'_>, lane: &UnitSlot<'_>, t: usize) -> Result<()> {
        self.quantize_to(rank, w, &lane.wire, t)
    }

    fn quantize_to(&self, rank: usize, w: &Workspace<'_>, wire: &Dev<'_>, t: usize) -> Result<()> {
        let h = self.cfg.dim;
        let grid = self.quantize_grid.blocks(t, h);
        self.run_on(rank, false, "expert_input_quant", &[
            ("source_ptr", w.y.buffer.ptr), ("values_ptr", wire.buffer.ptr),
            // SAFETY: scale rows follow the payload inside each wire row.
            ("scale_rows_ptr", unsafe { wire.buffer.ptr.cast::<u8>().add(h) }.cast()),
            ("scale_mma_ptr", w.dummy.buffer.ptr),
        ], &[Scalar::I32(t as i32), Scalar::I32(grid as i32)])
    }

    #[allow(clippy::too_many_arguments)]
    fn compress(
        &self,
        rank: usize,
        layer: usize,
        weights: &LayerWeights<'_>,
        cache: &LayerCache<'_>,
        staged: Option<(*mut c_void, *mut c_void)>,
        tables: &StepTables,
        lane: &UnitSlot<'_>,
        w: &Workspace<'_>,
        rope: &Dev<'_>,
        rows: Scalar,
        phase: StepPhase,
    ) -> Result<(&'static str, *mut c_void, *mut c_void, *mut c_void)> {
        let m = &lane.tables;
        let dummy = w.dummy.buffer.ptr;
        let window = ("win", dummy, dummy, dummy);
        let ratio = weights.ratio;
        if ratio == 0 {
            return Ok(window);
        }
        self.compress_records(rank, layer, weights, cache, staged, tables, lane, w, rope, rows)?;
        let groups = if ratio == 4 { tables.c4_groups } else { tables.c128_groups };
        let (compressed, index) = match staged {
            Some(views) => views,
            None => (cache.compressed.as_ref().context("compressed cache")?.buffer.ptr,
                cache.index.as_ref().map_or(std::ptr::null_mut(), |i| i.buffer.ptr)),
        };
        if groups == 0 {
            return Ok(window);
        }
        if ratio == 128 {
            return Ok(("c128", compressed, m.c128_indices.buffer.ptr, m.c128_lengths.buffer.ptr));
        }
        self.index_produce(rank, weights, lane, w, rope, rows, phase)?;
        let mode = if phase.is_decode() { "decode" } else { "prefill" };
        self.run_on(rank, false, &format!("index_topk_{mode}_m{}", self.kernel_rows(phase)), &[
            ("q_fp8", w.index_query.buffer.ptr), ("weights", w.index_weights.buffer.ptr),
            ("index_k_cache", index),
            ("page_table", m.c4_page_table.buffer.ptr), ("cache_lengths", m.c4_visible.buffer.ptr),
            ("output_indices", w.selected.buffer.ptr), ("scratch", w.topk_scratch.buffer.ptr),
        ], &[rows, Scalar::I32(tables.c4_table_width as i32), Scalar::I32(tables.c4_table_stride as i32)])?;
        Ok(("c4", compressed, w.selected.buffer.ptr, m.c4_indexed_lengths.buffer.ptr))
    }

    /// Updates replicated carry while the supplied slots choose record ownership. `staged`: a
    /// gathered context prefill's C4 record and index views (logical slots) instead of the pools.
    #[allow(clippy::too_many_arguments)]
    fn compress_records(&self, rank: usize, layer: usize, weights: &LayerWeights<'_>, cache: &LayerCache<'_>,
        staged: Option<(*mut c_void, *mut c_void)>, tables: &StepTables, lane: &UnitSlot<'_>, w: &Workspace<'_>,
        rope: &Dev<'_>, rows: Scalar) -> Result<()> {
        let m = &lane.tables;
        let ratio = weights.ratio;
        ensure!(matches!(ratio, 4 | 128), "compressor requires C4 or C128");
        ensure!(staged.is_none() || ratio == 4, "only C4 records are staged");
        let (metadata, names) = if ratio == 4 { (&m.c4, &tables.c4_tables) } else { (&m.c128, &tables.c128_tables) };
        let compressed = match staged { Some((records, _)) => records,
            None => cache.compressed.as_ref().context("compressed cache")?.buffer.ptr };
        let mut pointers: Vec<(&str, *mut c_void)> = vec![("hidden", lane.attn_in.buffer.ptr)];
        pointers.extend(names.iter().zip(metadata).map(|((name, _), buffer)| (*name, buffer.buffer.ptr)));
        pointers.extend([
            ("cos_sin", rope.buffer.ptr), ("joint_projection", weights.ptr("joint_projection")?),
            ("main_ape", weights.ptr("main_ape")?), ("main_norm", weights.ptr("main_norm")?),
            ("compressed_cache", compressed), ("main_kv_state", cache.states[0].buffer.ptr),
            ("main_score_state", cache.states[1].buffer.ptr),
        ]);
        if ratio == 4 {
            pointers.extend([
                ("index_ape", weights.ptr("index_ape")?), ("index_norm", weights.ptr("index_norm")?),
                ("index_cache", match staged { Some((_, keys)) => keys,
                    None => cache.index.as_ref().context("index cache")?.buffer.ptr }),
                ("index_kv_state", cache.states[2].buffer.ptr), ("index_score_state", cache.states[3].buffer.ptr),
            ]);
        }
        pointers.push(("scratch", w.scratch.buffer.ptr));
        let wide_suffix = if self.decode_rows > 64 { format!("_m{}", self.decode_rows) } else { String::new() };
        if tables.chunked {
            // Grid bounds: a row completes at most one group, and there are
            // at most as many sequences as rows.
            self.run_on(rank, false, &format!("compressor_continuation_c{ratio}{wide_suffix}"), &pointers, &[rows, rows, rows])
        } else if tables.decode {
            self.run_on(rank, false, &format!("compressor_decode_c{ratio}{wide_suffix}"), &pointers, &[rows])
        } else {
            let completed = names[0].1[0].max(1);
            let program = if tables.start == 0 { "prefill" } else { "continuation" };
            self.run_on(rank, false, &format!("compressor_{program}_c{ratio}"), &pointers,
                &[rows, Scalar::I32(completed), Scalar::I32(1)])
        }
        .with_context(|| format!("layer {layer} compressor"))
    }

    #[allow(clippy::too_many_arguments)]
    fn index_produce(&self, rank: usize, weights: &LayerWeights<'_>, lane: &UnitSlot<'_>, w: &Workspace<'_>,
        rope: &Dev<'_>, rows: Scalar, phase: StepPhase) -> Result<()> {
        let m = &lane.tables;
        self.run_on(rank, false, &format!("index_producer_m{}", self.kernel_rows(phase)), &[
            ("q_rank", w.q_rank.buffer.ptr), ("hidden", lane.attn_in.buffer.ptr), ("positions", m.positions.buffer.ptr),
            ("cos_sin", rope.buffer.ptr), ("w_q", weights.ptr("index_w_q")?), ("w_q_scale", weights.ptr("index_w_q_scale")?),
            ("w_proj", weights.ptr("index_w_proj")?), ("query", w.index_query.buffer.ptr),
            ("head_weights", w.index_weights.buffer.ptr), ("scratch", w.scratch.buffer.ptr),
        ], &[rows])
    }

    /// One Spark request for `rows` wire rows with `topk` routes each.
    fn expert_request(&self, layer: usize, rows: usize, routes: Vec<ExpertProtocolV2RouteEntry>,
        wire: bytes::Bytes, kind: ExpertV2SourceKind) -> Result<ExpertProtocolV2Request> {
        spark_request(self.cfg.dim, self.cfg.n_activated_experts, layer, rows, routes, wire, kind)
    }

    /// Widest session geometry; opening reply planes never runs an expert layer.
    pub fn session_shape(&self, rows: usize) -> Result<cuteafd_transport::SparkSessionShape> {
        let mut shape = cuteafd_transport::SparkSessionShape::new(u32::try_from(rows)?, self.cfg.dim as u32,
            self.cfg.n_activated_experts as u32, ExpertV2Dtype::Fp8E4m3Ue8m0K32)?;
        shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        Ok(shape)
    }

    pub fn local_layers(&self) -> usize {
        self.tp2.as_ref().map_or_else(|| self.local.borrow().as_ref().map_or(0, |l| l.layers().len()), |t| t.layers.last().map_or(0, |id| id + 1))
    }

    pub fn install_local(&mut self, local: Option<super::local::LocalExperts<'a>>) -> Result<()> {
        ensure!(local.as_ref().is_none_or(|local| local.layers().iter().copied().eq(0..local.layers().len())),
            "V4 local experts currently require a prefix starting at layer 0");
        *self.local.borrow_mut() = local;
        Ok(())
    }

    fn local_output(&self, _layer: usize, _index: usize) -> Result<*mut c_void> {
        Ok(self.local.borrow().as_ref().context("local experts")?.output.buffer.ptr)
    }

    /// The shared expert on the unit's FFN input `y` into the lane's `shared`.
    fn shared_ffn(&self, layer: usize, w: &Workspace<'_>, lane: &UnitSlot<'_>, rows: Scalar, phase: StepPhase,
        weights: &LayerWeights<'_>) -> Result<()> {
        // A head split's layers hold half the shared expert (its program family's share).
        self.run_on(0, weights.ffn_split, &format!("shared_ffn_m{}", self.kernel_rows(phase)), &[
            ("x", w.y.buffer.ptr), ("w13", weights.ptr("w13")?), ("w13_scale", weights.ptr("w13_scale")?),
            ("w2", weights.ptr("w2")?), ("w2_scale", weights.ptr("w2_scale")?), ("out", lane.shared.buffer.ptr),
            ("scratch", w.scratch.buffer.ptr),
        ], &[rows]).with_context(|| format!("layer {layer} shared expert"))
    }

    /// Shared and routed experts of a coordinator-resident layer: routes,
    /// wire rows and results stay on the device, the host only enqueues.
    fn local_experts(&self, layer: usize, t: usize, w: &Workspace<'_>, lane: &UnitSlot<'_>, phase: StepPhase, index: usize) -> Result<()> {
        let timer = Instant::now();
        self.count_route_fallback(layer);
        let decode = phase.is_decode();
        let run = || -> Result<()> {
            self.shared_ffn(layer, w, lane, Scalar::I32(t as i32), phase, &self.weights.layers[layer])?;
            if self.tp2_layer(layer) {
                self.tp2_experts(0, layer, index, w, t, decode)?;
            } else {
                ensure!(self.peer.is_none(), "TP1 routed backbone experts are forbidden under a head split");
                let mut local = self.local.borrow_mut();
                let local = local.as_mut().context("local experts")?;
                // SAFETY: wire, routes and shared rows are complete in stream order.
                if decode {
                    unsafe { local.run_decode(super::local::LocalLayer::Backbone(layer), t, lane.wire.buffer.ptr,
                        w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, lane.shared.buffer.ptr, self.stream)?; }
                } else {
                    unsafe { local.run(super::local::LocalLayer::Backbone(layer), t, lane.wire.buffer.ptr,
                        w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, lane.shared.buffer.ptr, self.stream)?; }
                }
            }
            Ok(())
        };
        if decode {
            let key = if self.tp2_layer(layer) { self.tp2_key(layer, t, index) } else { Self::expert_key(layer, t, index) };
            self.replay(key, run)?;
        } else { run()?; }
        self.profile.borrow_mut().add(Phase::Experts, timer);
        Ok(())
    }

    /// Decode graphs held per rank, and the captures served so far. Every C4 layer key takes a
    /// geometry class from `metadata::c4_width_classes`, so the inventory is bounded by the
    /// layer, row, lane and class counts rather than by the context length.
    pub fn graph_inventory(&self) -> (usize, usize, usize) {
        (self.graphs.borrow().len(),
            self.peer.as_ref().map_or(0, |peer| peer.graphs.borrow().len()),
            self.graph_captures.get())
    }

    /// Attaches each rank's decode-segment bank to the device-wide cache with
    /// the checked-in prewarm geometry, reserve and bootstrap. Runs once,
    /// before any capture; a capture the reserve cannot hold runs eagerly.
    pub fn configure_graph_cache(&self, reserves: &[u64], bootstraps: &[u64], sparks: bool) -> Result<()> {
        use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
        ensure!(reserves.len() == self.ranks() && bootstraps.len() == self.ranks(),
            "V4 graph cache needs one reserve and bootstrap per rank");
        self.graph_sparks.set(sparks);
        let layout = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_layout(self.ranks(), sparks)
            .map_err(anyhow::Error::msg)?;
        if !cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_traced_for_rows(self.ranks(), sparks, self.decode_rows)
            .map_err(anyhow::Error::msg)? {
            tracing::warn!(layout = layout.key(), decode_rows = self.decode_rows,
                "V4 graph cache shape has no trace card: prewarm and reserve are provisional");
        }
        *self.graph_pinned.borrow_mut() =
            cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_pinned(self.ranks(), sparks)
                .map_err(anyhow::Error::msg)?;
        // #1612 calibrated no V4 route: one byte basis for the whole device, so
        // a miss carries no node estimate and the site bootstrap seeds its class.
        tracing::warn!("V4 graph cache uses per-site byte estimates: no calibrated node rates for this family");
        for rank in 0..self.ranks() {
            let graphs = match (rank, &self.peer) {
                (1, Some(peer)) => &peer.graphs,
                _ => &self.graphs,
            };
            let device = self.on(rank, || self.library.cuda_get_device())?;
            graphs.borrow_mut().attach_device(self.library, device, reserves[rank], Site {
                name: "deepseek_v4.segment", cycle: Cycle::Decode, preference: Preference::Adaptive,
                bootstrap: bootstraps[rank], basis: Basis::Bytes,
                spans_devices: self.graph_spans(),
            })?;
            // Seed the growth observer before the first capture, so the startup
            // arena is measured as growth rather than absorbed into a baseline
            // that already contains it.
            crate::shared::decode_graph::device::observe_device(self.library, device)?;
        }
        Ok(())
    }

    /// Whether the layout's checked-in prewarm list pins this capture: only a
    /// shape the trace shows is always hot.
    fn graph_pinned(&self, key: &GraphKey) -> bool {
        let pinned = self.graph_pinned.borrow();
        // Expert graphs stay exact-row; a bucketed segment pins the rung its traced rows key.
        if !self.decode_buckets.get() || key.attention == "local-experts" || key.attention.starts_with("tp2-") {
            return pinned_geometry(&pinned, key);
        }
        let rungs: Vec<_> = pinned.iter().map(|&(rows, width)| (self.segment_rows(rows), width)).collect();
        pinned_geometry(&rungs, key)
    }

    /// Attribute work before it is queued: pinned hits flush on the boundary.
    fn cache_cycle(&self, cycle: crate::shared::decode_graph::device::Cycle) {
        self.graphs.borrow_mut().cache_cycle(cycle);
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_cycle(cycle); }
    }

    pub(super) fn enable_graph_cycles(&self, reserves: &[u64]) -> Result<()> {
        if reserves.iter().any(|&bytes| bytes > 0) {
            self.drain_state()?; // Startup capture-only uploads must finish before runtime event ownership.
            let streams = std::iter::once((self.device, self.stream)).chain(self.peer.iter().map(|p| (p.device, p.stream))).collect::<Vec<_>>();
            *self.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.library, &streams)?);
        }
        Ok(())
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        // SAFETY: rank graphs borrow persistent engine storage.
        unsafe { cycles.begin_persistent(|visit| {
            visit(self.device, "deepseek_v4.segment", self.graph_spans(), &mut *self.graphs.borrow_mut())?;
            if let Some(peer) = &self.peer { visit(peer.device, "deepseek_v4.segment", self.graph_spans(), &mut *peer.graphs.borrow_mut())?; }
            Ok(())
        }) }
    }

    /// Every rank's launches for the completed step are queued: observe each
    /// physical device once, tick its site and retire victims without draining
    /// a lane. V4 every graph owner pins `()` and captures only persistent
    /// engine buffers (weights, workspaces, KV pools, exchange planes), so
    /// destroying a victim executable never releases storage an in-flight
    /// launch reads.
    fn graph_completed(&self) -> Result<()> {
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
            self.graphs.borrow_mut().cache_tick();
            if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_tick(); }
            // SAFETY: all rank graph launches have been submitted.
            return unsafe { cycles.complete() };
        }
        // Startup only: capture-only passes still need their settled memory sample.
        let needs = self.graphs.borrow().cache_needs_boundary()
            || self.peer.as_ref().is_some_and(|peer| peer.graphs.borrow().cache_needs_boundary());
        if !needs {
            self.graphs.borrow_mut().cache_tick();
            if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_tick(); }
            return Ok(());
        }
        // A sample is only a completed-step boundary once every rank's queued
        // work landed; this runs only while a capture or retirement is due.
        let wait = std::time::Instant::now();
        self.drain_state()?;
        crate::shared::decode_graph::device::record_boundary_drain(std::iter::once(self.device).chain(self.peer.iter().map(|p| p.device)), wait.elapsed());
        let spans = self.ranks() > 1;
        // SAFETY: see above; every V4 owner pins `()` and only borrowed
        // persistent storage, never a per-capture allocation.
        unsafe {
            crate::shared::decode_graph::device::observe_completed(self.library, |visit| {
                visit(self.device, "deepseek_v4.segment", spans, &mut *self.graphs.borrow_mut())?;
                if let Some(peer) = &self.peer {
                    visit(peer.device, "deepseek_v4.segment", spans, &mut *peer.graphs.borrow_mut())?;
                }
                Ok(())
            })
        }
    }

    /// Captures the traced verify geometries at startup: every prewarm entry
    /// with a C4 width class, at that class's last position, on a synthetic
    /// placement. Only geometries this pool can express are warmed; the rest
    /// stay lazy. One eager pass first, so module, workspace and BLAS first
    /// touches land outside executable residency, then the capture pass. Runs
    /// after the route check: the exchange policy it settles is baked into keys.
    pub fn warm_verify_graphs(&self, transports: &mut [SparkLink<'_>], runtime: &tokio::runtime::Runtime) -> Result<()> {
        use crate::shared::decode_graph::device::{observe_device, Cycle};
        use cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_prewarm;
        // `GRAPH_PREWARM=off` skips an all-local layout; segments capture on first
        // use. A spanning layout always prewarms (#2303).
        let Some(_startup) = crate::shared::decode_graph::sites::startup(self.graph_spans()) else { return Ok(()) };
        let entries = v4_prewarm(self.ranks(), self.graph_sparks.get()).map_err(anyhow::Error::msg)?;
        let units = self.shape.units;
        let (mut skipped, mut steps) = (0usize, Vec::new());
        // Bucketed segments key a rung, not the traced width: capture each rung once.
        let active = self.decode_buckets.get();
        let mut queue = |steps: &mut Vec<(usize, usize, usize)>, rows: usize, width: usize, end: usize| {
            if !active { steps.push((rows, width, end)); return; }
            if let Some(key) = live_rows::startup_capture_rows(true, rows, self.decode_rows,
                |key| steps.contains(&(key, width, end))) {
                steps.push((key, width, end));
            }
        };
        for entry in entries.iter().filter(|entry| entry.table_width > 0) {
            let (rows, width) = (entry.rows, entry.table_width);
            // A geometry this pool cannot express, or one whose positions run
            // past the checkpoint's context, is not warmed and stays lazy.
            if rows > self.decode_rows || metadata::c4_width_class(width, units) != width
                || metadata::prewarm_last_position(width) >= self.max_context {
                skipped += 1;
                continue;
            }
            queue(&mut steps, rows, width, metadata::prewarm_last_position(width));
            // Class 1 also runs the window path: no C128 group completes, so a
            // compressed layer sees `win`. A trace showed both at that class.
            if width == 1 && rows <= metadata::WINDOW {
                queue(&mut steps, rows, width, metadata::prewarm_window_position());
            }
        }
        if steps.is_empty() { return Ok(()); }
        self.prepare_workspaces()?;
        // First touch lands in the eager pass; re-seed the growth baseline here
        // so the measured arena is the captures alone.
        for rank in 0..self.ranks() {
            let device = self.on(rank, || self.library.cuda_get_device())?;
            observe_device(self.library, device)?;
        }
        self.cache_cycle(Cycle::Other);
        let started = Instant::now();
        let runs_before = self.graph_captures.get();
        let eager_before = self.graph_eager.get();
        let mut run = |capture: bool| -> Result<()> {
            self.graph_warming.set(!capture);
            self.capture_only.set(capture);
            let result = (|| -> Result<()> {
                for &(rows, width, end) in &steps {
                    let tables = metadata::prewarm_step(&self.shape, rows, width, end,
                        self.cfg.index_topk, self.c128_width)?;
                    let tokens = vec![0u32; rows];
                    self.step(&[RowStep { tables: &tables, tokens: &tokens }], transports, runtime,
                        rows, None, false)?;
                }
                Ok(())
            })();
            self.graph_warming.set(false);
            self.capture_only.set(false);
            result
        };
        run(false)?;
        let before = self.graph_memory_samples()?;
        let captured = run(true);
        captured?;
        // The capture pass launched nothing, so this is already a completed
        // boundary: credit its pending captures to the arena before anything
        // samples Ready, or the growth is only observed at the first request
        // (the arena would read 935 MB at Ready and 1,005 MB at first request
        // while the CUDA sample is unchanged). `warm_local_graphs` does the same.
        self.graph_completed()?;
        let after = self.graph_memory_samples()?;
        let captured = self.graph_captures.get().saturating_sub(runs_before);
        let eager = self.graph_eager.get().saturating_sub(eager_before);
        if eager > 0 {
            tracing::warn!(eager, wanted = steps.len(),
                "V4 verify prewarm hit the graph reserve; those geometries stay lazy");
        }
        let (graphs0, graphs1, captures) = self.graph_inventory();
        // `captured` is the measured number of verify keys this pass added.
        tracing::info!(graphs0, graphs1, captures, captured, eager, skipped,
            prewarm_steps = steps.len(),
            arena = ?before.iter().zip(&after).map(|(b, a)| a.retained_since(*b)).collect::<Result<Vec<_>, _>>(),
            free = ?before.iter().zip(&after).map(|(b, a)| (b.free, a.free)).collect::<Vec<_>>(),
            elapsed_ms = started.elapsed().as_millis() as u64, "V4 verify graphs warmed");
        Ok(())
    }

    /// Both ranks' device memory at a completed boundary: physical free/total
    /// plus the ledger's tracked device, pinned and managed bytes, so a graph
    /// arena can be separated from everything admission already charged.
    fn graph_memory_samples(&self) -> Result<Vec<cuteafd_loader_placement::placement::inventory::GraphMemorySample>> {
        use cuteafd_loader_placement::placement::inventory::GraphMemorySample;
        // SAFETY: both ranks' streams are live; nothing else is queued.
        unsafe { self.library.cuda_stream_synchronize(self.stream)? };
        if self.peer.is_some() {
            let stream = self.stream_of(1);
            self.on(1, || unsafe { self.library.cuda_stream_synchronize(stream) })?;
        }
        let ledger = cuteafd_ffi::memory_ledger::snapshot();
        use cuteafd_ffi::memory_ledger::Space;
        (0..self.ranks()).map(|rank| self.on(rank, || {
            let device = self.library.cuda_get_device()?;
            let (free, total) = self.library.cuda_physical_memory_info()?;
            Ok(GraphMemorySample { free: free as u64, total: total as u64,
                tracked_device: ledger.total(Space::Device, device) as u64,
                tracked_pinned: ledger.rows.iter().filter(|row| row.key.space == Space::Pinned)
                    .map(|row| row.bytes as u64).sum(),
                tracked_managed: ledger.rows.iter().filter(|row| row.key.space == Space::Managed)
                    .map(|row| row.bytes as u64).sum() })
        })).collect()
    }

    /// The startup prewarm set's width-0 row classes: the local-expert and TP2
    /// router graphs every request replays. Best effort within the reserve.
    /// Every local-expert row shape is captured at startup, without executing
    /// uninitialized routes or unmatched peer waits. Pointer ownership is fixed.
    fn graph_spans(&self) -> bool { super::graph_sites::spans("deepseek_v4.segment", self.ranks() > 1) }

    pub fn warm_local_graphs(&self) -> Result<()> {
        self.prepare_workspaces()?;
        if self.local_layers() == 0 { return Ok(()); }
        self.warm_tp2_routers()?;
        // `GRAPH_PREWARM=off` skips an all-local layout; segments capture on first
        // use. A spanning layout always prewarms (#2303).
        let Some(_startup) = crate::shared::decode_graph::sites::startup(self.graph_spans()) else { return Ok(()) };
        // The checked-in list's width-0 rows are the local-expert startup set.
        let rows: Vec<usize> = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_prewarm(
                self.ranks(), self.graph_sparks.get())
            .map_err(anyhow::Error::msg)?
            .into_iter()
            .filter(|entry| entry.table_width == 0 && entry.rows <= self.decode_rows)
            .map(|entry| entry.rows)
            .collect();
        if rows.is_empty() { return Ok(()); }
        // First touch happens eagerly above (workspaces and both router
        // branches); re-seed the growth baseline here so the measured arena is
        // the captures alone, not kernel/driver first-use allocation.
        for rank in 0..self.ranks() {
            let device = self.on(rank, || self.library.cuda_get_device())?;
            crate::shared::decode_graph::device::observe_device(self.library, device)?;
        }
        let started = Instant::now();
        // Lead-rank expert graphs plus the peer half each TP2 layer also captures.
        let wanted = rows.len() * (self.local_layers()
            + (0..self.local_layers()).filter(|&layer| self.tp2_layer(layer)).count());
        let before_captures = self.graph_captures.get();
        let eager_before = self.graph_eager.get();
        self.cache_cycle(crate::shared::decode_graph::device::Cycle::Other);
        let before = self.graph_memory_samples()?;
        self.capture_only.set(true);
        let result = (|| -> Result<()> {
            let work = self.decode_workspace.borrow();
            let w = work.as_ref().context("decode workspace")?;
            for &t in &rows {
                for layer in 0..self.local_layers() {
                    self.local_experts(layer, t, w, &w.slots[0], StepPhase::Decode, 0)?;
                    if self.tp2_layer(layer) {
                        let work = self.peer()?.decode_workspace.borrow();
                        self.peer_experts(layer, 0, work.as_ref().context("peer decode workspace")?, t, true)?;
                    }
                }
            }
            Ok(())
        })();
        self.capture_only.set(false);
        result?;
        // The capture pass launched nothing, so this is already a completed
        // boundary: measure the prewarm arena before any request can grow it.
        self.graph_completed()?;
        let after = self.graph_memory_samples()?;
        let captured = self.graph_captures.get().saturating_sub(before_captures);
        // A second pass over an already-warm set legitimately captures nothing,
        // so only a reserve refusal is a truncation signal.
        let eager = self.graph_eager.get().saturating_sub(eager_before);
        if eager > 0 {
            tracing::warn!(eager, wanted,
                "V4 startup prewarm hit the graph reserve; those shapes capture lazily or run eagerly");
        }
        let (graphs0, graphs1, captures) = self.graph_inventory();
        tracing::info!(graphs0, graphs1, captures, wanted, captured, eager, elapsed_ms = started.elapsed().as_millis() as u64,
            arena = ?before.iter().zip(&after).map(|(b, a)| a.retained_since(*b)).collect::<Result<Vec<_>, _>>(),
            free = ?before.iter().zip(&after).map(|(b, a)| (b.free, a.free)).collect::<Vec<_>>(),
            "V4 local expert graphs warmed");
        Ok(())
    }

    /// A prefill unit's wave on the link's transport worker: routes copy into
    /// the wave slot's pinned staging on the stream, and FP8 wire rows go from
    /// `lane`'s device `RequestPlane` via [`Waves::send_from`] (in place when
    /// `>= 1 MiB` on a device-ingress link, staged otherwise). This thread does
    /// not wait for the GPU.
    #[allow(clippy::too_many_arguments)]
    fn wave_send(&self, layer: usize, t: usize, w: &Workspace<'_>, lane: &UnitSlot<'_>, first: u64,
        members: Vec<(usize, usize, usize, usize)>, transport: &mut crate::shared::spark_waves::Waves<'_>) -> Result<crate::shared::spark_waves::WaveTicket> {
        let (h, topk) = (self.cfg.dim, self.cfg.n_activated_experts);
        let combined_reply = if members.is_empty() { crate::shared::spark_waves::single_reply_eligible(t, ExpertV2SourceKind::Prefill) }
            else { crate::shared::spark_waves::combined_reply_eligible(members.iter().flat_map(|&(_, rows, _, state)|
                (0..rows).map(move |_| (state as u64 + 1, true)))) };
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk, h + h / 32)?;
        let plane = lane.request.as_ref().context("V4 prefill lane missing Spark request plane")?;
        let timer = Instant::now();
        // SAFETY: `w.route_ids` and `w.route_weights` hold this unit's `t` rows in stream order
        // and copy into staging before later stream work; `plane` is `lane.wire` written by
        // `attention_back` on `self.stream` immediately before `send_experts` (`shared_ffn` writes
        // only `lane.shared`), and the shared prefill pipeline schedules no rewrite of `lane`
        // until `wave_land` queues its wait (after a failure or cancellation, `Waves` stops every
        // link QP before releasing waits, or aborts the process).
        let ticket = unsafe {
            transport.send_from(t, transport.compact_payload(t), layout, [w.route_ids.buffer, w.route_weights.buffer], plane, self.stream, combined_reply,
                Box::new(move |routes, wire| {
                    let mut request = spark_request(h, topk, layer, t, routes, wire, ExpertV2SourceKind::Prefill)?;
                    for row in &mut request.rows { row.token_position += first; }
                    for &(first_row, rows, start, state) in &members {
                        for (offset, row) in request.rows[first_row..first_row + rows].iter_mut().enumerate() {
                            row.source_request_id = state as u64 + 1;
                            row.token_position = (start + offset) as u64;
                        }
                    }
                    Ok(request)
                }))?
        };
        self.profile.borrow_mut().add(Phase::Routing, timer);
        Ok(ticket)
    }

    /// The land half of [`Self::wave_send`]: the stream waits for the wave's
    /// planes; returns the rank count the post's reduce needs.
    fn wave_land(&self, transport: &mut crate::shared::spark_waves::Waves<'_>,
        ticket: crate::shared::spark_waves::WaveTicket) -> Result<usize> {
        let timer = Instant::now();
        transport.land(ticket, self.stream)?;
        self.profile.borrow_mut().add(Phase::Experts, timer);
        Ok(transport.ranks())
    }

    /// Bytes of the widest prefill wave's pinned staging (routes and wire rows).
    fn wave_staging_bytes(&self) -> Result<usize> {
        let h = self.cfg.dim;
        Ok(crate::shared::experts::staging::RouteStaging::new(self.prefill_rows, self.cfg.n_activated_experts,
            h + h / 32)?.bytes)
    }

    /// A decode unit's experts; returns the rank count its post needs
    /// ([`LOCAL_EXPERTS`] for a coordinator-resident layer). A Spark layer's
    /// routes and wire rows copy into the exchange's staging on the stream,
    /// the shared expert runs while the worker posts and the Sparks compute,
    /// and the stream then waits for the partials; the next segment's post
    /// reduces them. The host never waits.
    fn decode_experts(
        &self,
        layer: usize,
        t: usize,
        w: &Workspace<'_>,
        lane: &UnitSlot<'_>,
        phase: StepPhase,
        transport: Option<&mut SparkLink<'_>>,
    ) -> Result<usize> {
        // A warmed step owns no Spark request, so it posts none; every GPU-to-GPU
        // exchange still runs exactly as serving does, because the peer rank's
        // own segment matches each of its waits. The rank count is what serving
        // returns, since the segment keys and the tail body bake it in.
        if self.graph_warming.get() || self.capture_only.get() {
            if self.skip_routed {
                return Ok(SKIPPED_EXPERTS);
            }
            if layer < self.local_layers() {
                self.local_experts(layer, t, w, lane, phase, 0)?;
                return Ok(LOCAL_EXPERTS);
            }
            if t > self.spark_decode_rows {
                return Ok(CHUNKED_SPARK_EXPERTS);
            }
            // The shared expert is an eager launch outside every capture, and
            // `check_routes` already exercised it where one runs.
            return Ok(transport.context("no transport")?.exchange()?.ranks());
        }
        if self.skip_routed {
            self.coverage_launch("shared", 0, lane.index, t,
                crate::shared::decode_graph::census::Launch::Eager, "skip-routed");
            self.shared_ffn(layer, w, lane, Scalar::I32(t as i32), phase, &self.weights.layers[layer])?;
            return Ok(SKIPPED_EXPERTS);
        }
        if layer < self.local_layers() {
            self.local_experts(layer, t, w, lane, phase, 0)?;
            return Ok(LOCAL_EXPERTS);
        }
        let exchange = transport.context("no transport")?.exchange()?;
        let (h, topk) = (self.cfg.dim, self.cfg.n_activated_experts);
        if t > self.spark_decode_rows {
            // Native MXFP4 Spark decode caps at <=80 rows per handoff to keep canonical m80
            // reduction across 1..=128. Run shared_ffn once, then chunk Spark sends and reduce
            // each landed slice directly into `w.delta` before advancing the decode slot.
            self.coverage_launch("shared", 0, lane.index, t,
                crate::shared::decode_graph::census::Launch::Eager, "spark-host");
            self.shared_ffn(layer, w, lane, Scalar::I32(t as i32), phase, &self.weights.layers[layer])?;
            let wire_row_bytes = h + h / 32;
            let route_row_bytes = topk * 4;
            let bf16_row_bytes = h * 2;
            let reduction = exchange.reduction(0)?;
            let slice_buf = |dev: &Dev<'_>, byte_offset: usize, bytes: usize| -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
                ensure!(byte_offset + bytes <= dev.buffer.bytes, "chunked V4 Spark slice exceeds workspace");
                Ok(cuteafd_ffi::CuteafdDeviceBuffer {
                    // SAFETY: bounds checked above against the persistent workspace allocation.
                    ptr: unsafe { dev.buffer.ptr.cast::<u8>().add(byte_offset) }.cast(),
                    bytes,
                    ..dev.buffer
                })
            };
            let mut start = 0;
            while start < t {
                let chunk = (t - start).min(self.spark_decode_rows);
                let layout = crate::shared::experts::staging::RouteStaging::new(chunk, topk, wire_row_bytes)?;
                let ids = slice_buf(&w.route_ids, start * route_row_bytes, chunk * route_row_bytes)?;
                let weights = slice_buf(&w.route_weights, start * route_row_bytes, chunk * route_row_bytes)?;
                let wire = slice_buf(&lane.wire, start * wire_row_bytes, chunk * wire_row_bytes)?;
                let timer = Instant::now();
                // SAFETY: sliced route/wire rows hold this chunk's rows in stream order.
                let ticket = unsafe {
                    exchange.send(chunk, exchange.compact_payload(chunk), layout, [ids, weights, wire], self.stream, false,
                        Box::new(move |routes, wire| spark_request(h, topk, layer, chunk, routes, wire, ExpertV2SourceKind::Decode)))?
                };
                self.profile.borrow_mut().add(Phase::Routing, timer);
                exchange.land(ticket, self.stream)?;
                // SAFETY: landed chunk planes and sliced shared/delta views remain live on self.stream.
                unsafe {
                    reduction.launch(
                        self.library,
                        lane.shared.buffer.ptr.cast::<u8>().add(start * bf16_row_bytes).cast(),
                        w.delta.buffer.ptr.cast::<u8>().add(start * bf16_row_bytes).cast(),
                        chunk,
                        self.stream,
                    ).with_context(|| format!("layer {layer} chunked expert reduction at row {start}"))?;
                }
                exchange.consumed(0, self.stream)?;
                start += chunk;
            }
            return Ok(CHUNKED_SPARK_EXPERTS);
        }
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk, h + h / 32)?;
        let timer = Instant::now();
        // SAFETY: ids, weights and wire rows hold this unit's `t` rows in
        // stream order (the segment's router ran before); the copies read
        // them before later stream work rewrites them. Decode stays staged.
        let ticket = unsafe {
            exchange.send(t, exchange.compact_payload(t), layout, [w.route_ids.buffer, w.route_weights.buffer, lane.wire.buffer], self.stream, false,
                Box::new(move |routes, wire| spark_request(h, topk, layer, t, routes, wire, ExpertV2SourceKind::Decode)))?
        };
        self.profile.borrow_mut().add(Phase::Routing, timer);
        // The shared expert runs on the GPU while the Sparks compute.
        self.coverage_launch("shared", 0, lane.index, t,
            crate::shared::decode_graph::census::Launch::Eager, "spark-host");
        self.shared_ffn(layer, w, lane, Scalar::I32(t as i32), phase, &self.weights.layers[layer])?;
        exchange.land(ticket, self.stream)?;
        Ok(exchange.ranks())
    }

    /// Logits of the last `n` of `t` rows into vocabulary logits rows `at..at + n`.
    fn head_launch(&self, stream: &Dev<'_>, t: usize, n: usize, at: usize, w: &Workspace<'_>) -> Result<()> {
        let h = self.cfg.dim;
        let vocab = self.cfg.vocab_size;
        self.run("mhc_head", &[
            ("residual", stream.buffer.ptr), ("fn", self.weights.head_fn.buffer.ptr),
            ("scale", self.weights.head_scale.buffer.ptr), ("base", self.weights.head_base.buffer.ptr),
            ("norm", self.weights.norm.buffer.ptr), ("collapsed", w.delta.buffer.ptr), ("out", w.y.buffer.ptr),
        ], &[Scalar::I32(t as i32)])?;
        // SAFETY: input, weights and logits are live buffers of the head's
        // shape; the last `n` rows start `t - n` rows into `y`.
        unsafe {
            crate::shared::target_head::launch(crate::shared::target_head::TargetHead::configured(),
                w.head.as_ref().context("LM head")?, w.y.buffer.ptr.cast::<u8>().add((t - n) * h * 2).cast(),
                self.weights.head.buffer.ptr.cast_const(), w.vocab_logits.buffer.ptr.cast::<f32>().add(at * vocab), n,
                self.stream)
        }
    }
}

/// What a step executes. A serving step and a warm's first-touch eager pass
/// run every graph body; the warm's capture pass records bodies without
/// running any. Eager, unwrapped work that is coupled across ranks (the tail's
/// TP2 close) must therefore run exactly where the bodies do: its peer push or
/// wait is inside the other rank's segment body.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StepMode {
    Serve,
    EagerWarm,
    CaptureWarm,
}

impl StepMode {
    fn of(graph_warming: bool, capture_only: bool) -> Self {
        match (graph_warming, capture_only) {
            (false, false) => Self::Serve,
            (true, false) => Self::EagerWarm,
            (false, true) => Self::CaptureWarm,
            (true, true) => unreachable!("the eager pass and the capture pass are exclusive"),
        }
    }

    /// Graph-wrapped segment bodies run in this mode, and with them each
    /// rank's peer pushes and waits inside those bodies.
    fn segments_run(self) -> bool { self != Self::CaptureWarm }

    /// The eager tail runs only where segment bodies run. Its post is a peer
    /// push/wait, and the peer's match is inside a segment body this mode
    /// either runs everywhere or nowhere.
    fn tail_runs(self) -> bool { self.segments_run() }
}

/// One Spark request for `rows` wire rows (FP8, UE8M0 scales per 32) with
/// `topk` routes each; the response is compact BF16 partials.
fn spark_request(dim: usize, topk: usize, layer: usize, rows: usize, routes: Vec<ExpertProtocolV2RouteEntry>,
    wire: bytes::Bytes, kind: ExpertV2SourceKind) -> Result<ExpertProtocolV2Request> {
    let topk = topk as u32;
    let mut request = ExpertProtocolV2Request::new_bytes(
        layer as u64 + 1, 17, layer as u32, dim as u32, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        (0..rows as u32).map(|row| ExpertProtocolV2RowDescriptor {
            row_id: u64::from(row), source_kind: kind, source_request_id: 1,
            token_position: u64::from(row), route_offset: row * topk, route_count: topk,
        }).collect(),
        routes, wire,
    )?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

/// Whether a pinned prewarm geometry covers this capture. Width 0 is either
/// the local-expert startup set or a tail capture; only the startup set is
/// prewarmed and pinned, so tails stay ordinary ARC entries (#1638 keeps them
/// out of the prewarm list).
fn pinned_geometry(pinned: &[(usize, usize)], key: &GraphKey) -> bool {
    let eligible = key.table_width > 0 || key.attention == "local-experts";
    eligible && pinned.contains(&(key.rows, key.table_width))
}

/// A step's logits: downloaded, or left on the device.
enum Logits {
    Host(Vec<f32>),
    Device(Option<DeviceLogits>),
}

impl Logits {
    fn device(self) -> Result<DeviceLogits> {
        match self {
            Logits::Device(Some(logits)) => Ok(logits),
            _ => anyhow::bail!("the step left no device logits"),
        }
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::StepMode;

    #[test]
    fn a_capture_pass_runs_no_coupled_eager_work() {
        // Serving and the eager warm pass run every graph body, and with them
        // each rank's peer pushes and waits. The capture pass records bodies
        // and runs none. The eager tail is the step's only rank-coupled work
        // outside a body, so its TP2 close may run only where bodies do: on
        // both ranks or on neither. An asymmetric graph reserve across ranks
        // changes which rank captures or eagers (every outcome runs the body
        // once), never whether a rank's body runs, so it cannot desynchronize
        // the two ranks' peer sequences.
        for (graph_warming, capture_only, mode) in [
            (false, false, StepMode::Serve),
            (true, false, StepMode::EagerWarm),
            (false, true, StepMode::CaptureWarm),
        ] {
            assert_eq!(StepMode::of(graph_warming, capture_only), mode);
            assert_eq!(mode.tail_runs(), mode.segments_run(), "{mode:?} runs the tail iff bodies run");
        }
        assert!(StepMode::Serve.segments_run() && StepMode::Serve.tail_runs());
        assert!(StepMode::EagerWarm.segments_run() && StepMode::EagerWarm.tail_runs());
        assert!(!StepMode::CaptureWarm.segments_run() && !StepMode::CaptureWarm.tail_runs());
    }

    #[test]
    fn pinned_geometry_spares_tails_of_startup_rows() {
        let key = |attention, rows, table_width| super::GraphKey { layer: 3, rows, chunked: false,
            attention, table_width, table_stride: table_width, previous: 0, tp2_broadcast: false,
            exchange_f32: false };
        let pinned = [(1, 0), (16, 0), (16, 512)];
        assert!(super::pinned_geometry(&pinned, &key("local-experts", 16, 0)));
        assert!(!super::pinned_geometry(&pinned, &key("tail", 16, 0)));
        assert!(super::pinned_geometry(&pinned, &key("c4", 16, 512)));
        assert!(!super::pinned_geometry(&pinned, &key("c4", 4, 512)));
    }

    #[test]
    fn an_empty_pin_list_pins_no_startup_row() {
        // Only a trace-derived entry pins: an untraced layout's boot policy
        // supplies no geometry, so even a width-0 startup capture stays an
        // ordinary ARC entry.
        let key = |attention, rows, table_width| super::GraphKey { layer: 3, rows, chunked: false,
            attention, table_width, table_stride: table_width, previous: 0, tp2_broadcast: false,
            exchange_f32: false };
        for attention in ["local-experts", "tail", "c4"] {
            for table_width in [0, 128] {
                assert!(!super::pinned_geometry(&[], &key(attention, 16, table_width)));
            }
        }
    }

    #[test]
    fn legacy_coverage_matches_attention_expert_and_tail_composition() {
        let base = super::GraphKey { layer: 3, rows: 33, chunked: true, attention: "c4",
            table_width: 8, table_stride: 8, previous: 4, tp2_broadcast: false, exchange_f32: false };
        let segments = |key: super::GraphKey, rank, skip, tp2, draft| {
            let mut out = Vec::new();
            key.coverage_segments(rank, skip, tp2, draft, 7, &[2, 7],
                |lane, segment| out.push((lane, segment)));
            out
        };
        assert_eq!(segments(base, 0, false, true, true),
            vec![(0, "post"), (0, "tap"), (0, "front"), (0, "back"), (0, "router")]);
        assert_eq!(segments(base, 1, false, true, true),
            vec![(0, "post"), (0, "front"), (0, "back"), (0, "router"), (0, "shared")]);
        assert_eq!(segments(base, 1, true, false, true),
            vec![(0, "post"), (0, "front"), (0, "back"), (0, "shared")]);
        assert_eq!(segments(super::GraphKey { layer: 0, previous: 0, ..base }, 0, false, false, false),
            vec![(0, "front"), (0, "back"), (0, "router")]);
        for attention in ["local-experts", "tp2-replicated", "tp2-broadcast"] {
            let key = super::GraphKey { attention, previous: 1, ..base };
            assert_eq!(segments(key, 0, false, true, true), vec![(1, "shared"), (1, "partial")]);
            assert_eq!(segments(key, 1, false, true, true), vec![(1, "partial")]);
        }
        let tail = super::GraphKey { attention: "tail", ..base };
        assert_eq!(segments(tail, 0, false, true, true),
            vec![(0, "post"), (0, "tap"), (0, "draft-kv"), (0, "head")]);
        assert_eq!(segments(super::GraphKey { previous: 0, ..tail }, 0, true, false, false), vec![(0, "head")]);
    }

    #[test]
    fn decode_graphs_off_resolves_zero_reserve_and_selects_eager_segment_route() {
        use crate::shared::decode_graph::{
            device::{Basis, Cycle, Preference, Site},
            GraphBank,
        };
        use cuteafd_loader_placement::placement::graph_reserve;
        use cuteafd_loader_deepseek::{serving_capacity::v4_graphs::v4_reserve_policies, serving_capacity::v4_graphs::v4_reserves};
        for (gpus, sparks) in [(1, false), (1, true), (2, false), (2, true)] {
            let reserves = v4_reserves(gpus, sparks, false).unwrap();
            let policies = v4_reserve_policies(gpus, sparks, false).unwrap();
            assert_eq!(reserves, vec![0; gpus]);
            assert!(!reserves.iter().any(|&bytes| bytes > 0));
            for rank in 0..gpus {
                assert_eq!(policies[rank], graph_reserve::disabled(rank));
                let mut bank = GraphBank::<super::GraphKey, ()>::with_family("deepseek_v4");
                let device = -4100 - (gpus as i32) * 10 - (sparks as i32) * 2 - rank as i32;
                bank.attach_device_for_test(device, reserves[rank], Site {
                    name: "deepseek_v4.segment",
                    cycle: Cycle::Decode,
                    preference: Preference::Adaptive,
                    bootstrap: 2 << 20,
                    basis: Basis::Bytes,
                    spans_devices: gpus > 1,
                }).unwrap();
                for cycle in [Cycle::Decode, Cycle::Verify] {
                    bank.cache_cycle(cycle);
                    let key = super::GraphKey {
                        layer: 0, rows: 16, chunked: true, attention: "c4",
                        table_width: 8, table_stride: 8, previous: 0,
                        tp2_broadcast: false, exchange_f32: false,
                    };
                    assert!(bank.cache_ticket(&key, false, None).is_none());
                    assert!(bank.cached_launch(&key).is_none());
                    bank.cache_tick();
                    assert!(!bank.cache_needs_boundary());
                }
            }
        }
    }

}

#[cfg(test)]
mod session_capacity_tests {
    use super::*;

    #[test]
    fn session_covers_widest_real_decode_and_prefill_wave() -> Result<()> {
        for geometry in [cuteafd_core::ExpertGeometry::DEEPSEEK_V4_FLASH,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO] {
            for rows in [64, 640, 2048, 4096] {
                let mut session = cuteafd_transport::SparkSessionShape::new(rows, geometry.hidden,
                    geometry.topk, ExpertV2Dtype::Fp8E4m3Ue8m0K32)?;
                session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                for kind in [ExpertV2SourceKind::Decode, ExpertV2SourceKind::Prefill] {
                    let routes = (0..rows * geometry.topk).map(|i| ExpertProtocolV2RouteEntry {
                        row_index: i / geometry.topk, expert_id: i % geometry.experts, gate_weight: 0.0,
                    }).collect();
                    let real = spark_request(geometry.hidden as usize, geometry.topk as usize, 24,
                        rows as usize, routes, vec![0; rows as usize * (geometry.hidden as usize * 33 / 32)].into(), kind)?;
                    let actual = cuteafd_transport::SparkSessionShape::from_request(&real)?;
                    assert_eq!(actual.request_wire_bytes, session.request_wire_bytes);
                    assert!(actual.response_wire_bytes <= session.response_wire_bytes);
                }
            }
        }
        Ok(())
    }
}

/// Bucketed decode segments (#317): one key function, one capture/lookup path.
#[cfg(test)]
mod live_rows_tests {
    /// engine.rs without this test module (its assertions quote the code they look for).
    fn production() -> &'static str {
        let source = include_str!("engine.rs");
        &source[..source.find("#[cfg(test)]\nmod live_rows_tests").unwrap()]
    }

    fn body<'s>(source: &'s str, start: &str, end: &str) -> &'s str {
        let from = source.find(start).unwrap_or_else(|| panic!("{start}"));
        let to = from + source[from..].find(end).unwrap_or_else(|| panic!("{end}"));
        &source[from..to]
    }

    #[test]
    fn capture_and_lookup_use_the_same_segment_key() {
        let engine = production();
        // Every graph is looked up, ticketed and committed under the one `key` replay_on gets.
        let replay = body(engine, "    fn replay_on(", "    fn peer_segment(");
        assert_eq!(replay.matches("cached_launch(&key)").count(), 1);
        assert_eq!(replay.matches("cache_ticket(&key, ").count(), 1);
        assert_eq!(replay.matches("cache_commit(key, ").count(), 1);
        assert!(!replay.contains("key.rows ="), "replay_on must not rekey rows");
        // Rank 0's segments key the step's bucket; rank 1's take it from the caller.
        let step = body(engine, "    fn step_inner(", "    fn gather_streams(");
        assert!(step.contains("let bucket = self.segment_rows(step.tables.rows);"));
        assert!(step.contains("rows: bucket,\n                    chunked: tables.chunked,"));
        assert_eq!(step.matches("self.peer_segment(").count(), 2);
        assert_eq!(step.matches(", bucket, phase)?;").count(), 2);
        assert!(step.contains("let rows_of = |_: usize| Scalar::I32(bucket as i32);"));
        let peer = body(engine, "    fn peer_segment(", "    fn post(");
        assert!(peer.contains("let rows = Scalar::I32(t as i32);") && peer.contains("GraphKey { layer, rows: t,"));
        // The segment rows are the only key function; the expert graphs stay exact-row
        // through one constructor used by capture (warm_local_graphs) and lookup alike.
        assert_eq!(engine.matches("fn segment_rows(").count(), 1);
        assert!(engine.contains("let key = if self.tp2_layer(layer) { self.tp2_key(layer, t, index) } else { Self::expert_key(layer, t, index) };"));
    }

    #[test]
    fn tail_and_taps_stay_exact_row_outside_bucketed_segments() {
        let engine = production();
        let step = body(engine, "    fn step_inner(", "    fn gather_streams(");
        // The tail keys and runs at the live count with no live binding.
        assert!(step.contains("GraphKey { layer: TAIL_SEGMENT, rows: t,"));
        let tail = body(step, "let tail_rows = Scalar::I32(t as i32);", "if unread {");
        assert!(!tail.contains("live_scope") && tail.contains("tail_rows, last, Close::Post"));
        assert!(tail.contains("self.head_launch(&lane.stream_a, t, t, 0, w)"));
        // Mid-step taps leave the bucketed body and run after the replay at exact rows.
        assert!(step.contains("if !bucketed { self.tap(w, lane, layer - 1, t)?; }"));
        assert!(step.contains("if bucketed && previous > 0 && mode.segments_run() {"));
        // Only segment bodies bind live rows: one scope per rank's segment.
        assert_eq!(engine.matches("self.live_scope(0, w)?").count(), 1);
        assert_eq!(engine.matches("self.live_scope(1, w1)?").count(), 1);
        assert!(super::live_rows::TAIL_CAPTURE_POLICY == crate::shared::decode_graph::BucketedTailCapturePolicy::ExactRowOutsideGraph);
    }

    #[test]
    fn exact_row_mode_keeps_every_program_and_key() {
        // Buckets off (`off`, or `auto` without every twin): every key is the live count and no
        // launch binds a live pointer, so run_on resolves the exact program.
        for rows in 1..=64 {
            assert_eq!(super::live_rows::segment_rows(false, rows, 64), rows);
        }
        let engine = production();
        let run_on = body(engine, "    fn run_on(", "    /// GPUs this engine runs on");
        assert!(run_on.contains("resolve_live_program(self.programs, &full_name, live)?"));
        assert!(engine.contains("let ptr = if self.decode_buckets.get() { Self::live_rows_ptr(w)? } else { std::ptr::null() };"));
        // Startup resolves once, through the shared switch, before any graph exists.
        let module = include_str!("mod.rs");
        let configure = module.find("engine.configure_decode_buckets(args.decode_graph_buckets, args.decode_graphs)?;").unwrap();
        assert!(configure < module.find("engine.configure_graph_cache(").unwrap());
        assert!(configure < module.find("engine.warm_local_graphs()?;").unwrap());
    }
}

/// Phase-driven dispatch under equal decode/prefill capacities (`--decode-rows 128 --prefill-rows 128`).
#[cfg(test)]
mod phase_dispatch_tests {
    use super::{
        kernel_rows_for_phase, peer_front_runs_tp2_experts, router_scores_program_for_phase,
        StepPhase,
    };

    #[test]
    fn equal_decode_and_prefill_capacities_dispatch_strictly_by_phase() {
        // `--decode-rows 128 --prefill-rows 128` against an `m4096` prefill export:
        // decode must select the `m128` recipe + `router_scores_m128` and defer rank-1 TP2
        // experts to `peer_experts`; prefill must select `m4096` + `router_scores` and run
        // rank-1 TP2 experts inline in `peer_front`.
        let (decode_rows, prefill_kernel_rows) = (128usize, 4096usize);
        assert_eq!(StepPhase::from_decode(true), StepPhase::Decode);
        assert_eq!(StepPhase::from_decode(false), StepPhase::Prefill);
        assert!(StepPhase::Decode.is_decode());
        assert!(!StepPhase::Prefill.is_decode());

        assert_eq!(kernel_rows_for_phase(StepPhase::Decode, decode_rows, prefill_kernel_rows), 128);
        assert_eq!(kernel_rows_for_phase(StepPhase::Prefill, decode_rows, prefill_kernel_rows), 4096);
        assert_eq!(kernel_rows_for_phase(StepPhase::Decode, 64, prefill_kernel_rows), 64);
        assert_eq!(kernel_rows_for_phase(StepPhase::Prefill, 64, prefill_kernel_rows), 4096);

        assert_eq!(router_scores_program_for_phase(StepPhase::Decode, 128), "router_scores_m128");
        assert_eq!(router_scores_program_for_phase(StepPhase::Prefill, 128), "router_scores");
        assert_eq!(router_scores_program_for_phase(StepPhase::Decode, 64), "router_scores");
        assert_eq!(router_scores_program_for_phase(StepPhase::Prefill, 64), "router_scores");

        assert!(!peer_front_runs_tp2_experts(StepPhase::Decode, true));
        assert!(peer_front_runs_tp2_experts(StepPhase::Prefill, true));
        assert!(!peer_front_runs_tp2_experts(StepPhase::Decode, false));
        assert!(!peer_front_runs_tp2_experts(StepPhase::Prefill, false));
    }

    #[test]
    fn engine_never_infers_step_phase_from_capacity_equality() {
        let source = include_str!("engine.rs");
        let prod = &source[..source.find("#[cfg(test)]\nmod coverage_tests").unwrap()];
        for forbidden in [
            "== self.prefill_rows",
            "!= self.prefill_rows",
            "== self.decode_rows",
            "!= self.decode_rows",
        ] {
            assert!(
                !prod.contains(forbidden),
                "deepseek_v4/engine.rs must dispatch by StepPhase, not `{forbidden}`"
            );
        }
        assert!(prod.contains("if peer_front_runs_tp2_experts(phase, true)"));
        assert!(prod.contains("let decode = phase.is_decode();"));
        assert!(prod.contains("ensure!(phase == StepPhase::from_decode(tables.decode)"));
    }
}

/// GPU-memory prefill ingress (#839): per-lane `wire` RequestPlane containment,
/// staged decode separation, and link-before-arena retirement ordering.
#[cfg(test)]
mod request_plane_tests {
    use super::*;

    /// Every rank-0 prefill lane builds a real `RequestPlane` inside its packed
    /// `shared + wire + attn_in` allocation across Pro (2752x7392), Flash (2752x4224),
    /// 4096, and odd diagnostic row counts; decode and rank 1 produce no request plane.
    #[test]
    fn every_prefill_lanes_wire_request_plane_lies_inside_backing_host_pages() -> Result<()> {
        const PAGE: usize = 4096;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 40)?;
        for (hidden, row_bytes) in [(4096usize, 4224usize), (7168usize, 7392usize)] {
            for rows in [1usize, 3, 13, 64, 257, 2751, 2752, 4096] {
                for lanes in 1usize..=4 {
                    // SAFETY: fixture allocations are only bounds-checked by `RequestPlane::new`.
                    let prefill = unsafe {
                        allocate_lane_wire_planes(&library, hidden, rows, lanes, true, true)?
                    };
                    assert_eq!(prefill.wires.len(), lanes);
                    assert_eq!(prefill.requests.len(), lanes);
                    let mut seen_ptrs = std::collections::BTreeSet::new();
                    for lane in 0..lanes {
                        let wire = &prefill.wires[lane];
                        let plane = prefill.requests[lane].as_ref()
                            .expect("rank 0 prefill lane owns a RequestPlane");
                        let arena = wire._owner.buffer;
                        let start = wire.buffer.ptr as usize;
                        let base = arena.ptr as usize;
                        let end = start + wire.buffer.bytes;
                        let limit = base + arena.bytes;
                        assert_eq!(wire.buffer.bytes, rows * row_bytes);
                        assert_eq!(start % 256, 0);
                        assert_eq!(plane.buffer().ptr, wire.buffer.ptr);
                        assert_eq!(plane.buffer().bytes, wire.buffer.bytes);
                        assert!(seen_ptrs.insert(start), "lane {lane} aliases another lane's wire");
                        assert!(start / PAGE * PAGE >= base,
                            "hidden={hidden} rows={rows} lanes={lanes} lane={lane}");
                        assert!(end.next_multiple_of(PAGE) <= limit,
                            "hidden={hidden} rows={rows} lanes={lanes} lane={lane}");
                    }
                    // Decode and rank 1 keep staged sends (`request: None`).
                    for (lead, is_prefill) in [(true, false), (false, true), (false, false)] {
                        // SAFETY: `lead && is_prefill` is false, so no RequestPlane is created.
                        let staged = unsafe {
                            allocate_lane_wire_planes(&library, hidden, rows, lanes, lead, is_prefill)?
                        };
                        assert!(staged.requests.iter().all(Option::is_none),
                            "lead={lead} is_prefill={is_prefill} must not build a RequestPlane");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_sends_from_lane_request_plane_while_decode_stays_staged() {
        let engine = include_str!("engine.rs").split("\n#[cfg(test)]\nmod coverage_tests").next().unwrap();
        let body = |source: &'static str, start: &str, end: &str| {
            let from = source.find(start).unwrap_or_else(|| panic!("missing {start}"));
            let to = from + source[from..].find(end).unwrap_or_else(|| panic!("missing {end}"));
            &source[from..to]
        };
        let workspace = body(engine, "struct Workspace<'a> {", "struct LaneWirePlanes<'a>");
        assert!(!workspace.contains("wire: Dev<'a>"), "Workspace must not hold a shared wire buffer");
        let wave_send = body(engine, "    fn wave_send(", "    /// The land half of");
        assert!(wave_send.contains("lane.request.as_ref()"));
        assert!(wave_send.contains("transport.send_from("));
        assert!(!wave_send.contains("transport.send("), "prefill wave_send must route through send_from");

        let decode_experts = body(engine, "    fn decode_experts(", "    /// Logits of the last");
        assert_eq!(decode_experts.matches("exchange.send(").count(), 2,
            "both chunked and regular decode sends must stay staged");
        assert!(!decode_experts.contains("send_from("), "decode must never use in-place send_from");
        assert!(!decode_experts.contains(".request"), "decode must not touch RequestPlane");

        let prefill = include_str!("engine/prefill.rs");
        let send_experts = body(prefill, "    fn send_experts(", "    fn land_experts(");
        assert!(send_experts.contains("let lane = &self.w.slots[unit.slot];"));
        assert!(send_experts.contains("e.wave_send(layer, unit.rows.len(), self.w, lane,"));
        assert!(send_experts.contains("e.shared_ffn(layer, self.w, lane,"));
        let shared_ffn = body(engine, "    fn shared_ffn(", "    /// Shared and routed experts");
        assert!(shared_ffn.contains("(\"out\", lane.shared.buffer.ptr)"));
        assert!(!shared_ffn.contains("wire"), "shared_ffn must not touch lane.wire");
    }

    #[test]
    fn teardown_and_drop_order_retire_spark_links_before_unit_slot_arenas() {
        let module = include_str!("mod.rs");
        let with_engine = module.split("pub fn with_engine<T>(").nth(1).unwrap()
            .split("\nfn golden(").next().unwrap();
        let at_mod = |needle: &str| with_engine.find(needle).unwrap_or_else(|| panic!("with_engine lost {needle}"));
        // Panic-unwind order: `transports` is declared after `engine`, so it drops first.
        assert!(at_mod("let mut engine = engine::Engine::new(") < at_mod("let mut transports = Vec::new();"));
        // Normal/Err retirement order: shutdown drains and releases links, then drops links before engine.
        let shutdown = at_mod("fatal_drain(engine.shutdown_submission(&mut transports),");
        let drop_links = at_mod("drop(transports);");
        let drop_engine = at_mod("drop(engine);");
        assert!(shutdown < drop_links && drop_links < drop_engine,
            "with_engine must shutdown_submission, drop(transports), then drop(engine)");

        let tp2 = include_str!("engine/tp2.rs").split("\n#[cfg(test)]").next().unwrap();
        let teardown = tp2.split("pub fn shutdown_submission(").nth(1).unwrap()
            .split("\n    pub(super) fn tp2_layer(").next().unwrap();
        let at_td = |needle: &str| teardown.find(needle).unwrap_or_else(|| panic!("shutdown_submission lost {needle}"));
        assert!(teardown.contains("if self.terminal.get() == TerminalState::Drained && transports.is_empty()"),
            "shutdown_submission must still release links passed later after a partial decode/draft failure");
        assert!(at_td("ranks: ||") < at_td("links: ||"));
        assert!(at_td("links: ||") < at_td("copies: ||"));
        assert!(at_td("copies: ||") < at_td("graphs: ||"));
        assert!(at_td("link.terminal_drain_copies()") < at_td("link.terminal_release()"));
        assert!(at_td("link.terminal_release()") < at_td("fatal_drain(result, \"V4 submission shutdown\")"));
    }
}
