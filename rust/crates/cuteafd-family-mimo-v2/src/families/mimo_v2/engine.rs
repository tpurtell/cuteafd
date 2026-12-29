//! MiMo V2 (mimo_v2_flash, V2.6 Pro mimo_v2) coordinator over the exported
//! mimo_* (Flash) or mimop_* (V2.6 Pro) programs.
//!
//! One layer: input norm (fused with the previous layer's residual add),
//! the QKV producer (RoPE, KV record), GQA attention, o_proj, the
//! post-attention norm, then the dense MLP or the MoE: router scores (FP32
//! weight as BF16 hi + lo), the native sigmoid top-8 select, FP8 K32 wire
//! rows, then the routed experts in the checkpoint's own FP8 (the `fp8`
//! family): on the Sparks (one BF16 partial per TP rank, summed on the GPU,
//! as GLM) or, with local experts, on this GPU from the TP1 package.
//!
//! KV state: full layers keep one record per token (keys then values of the 4
//! KV heads) in a paged pool shared by sequences (64 rows per page); SWA layers
//! keep a 256-slot ring per sequence (8 KV heads). Full-attention records are
//! i8 by default (an FP32 scale `amax / 127` per 32 dims of each head's key and
//! value: 1440 bytes on V2 Flash) or BF16 (`GQA_KV_CACHE=bf16`: 2560 bytes); the
//! `full_*_kvint8` programs read and write the i8 layout, and i8 prefill widens
//! the sequence's records once into `kv_wide` (interim full-prefill route). SWA
//! (`SWA_KV_CACHE`) independently selects BF16, i8/group-32 or E4M3/group-64 records and reads
//! compact bytes directly without a global BF16 shadow. An SWA
//! step's records go to a step buffer first; the attention program reads
//! in-step keys from it, older keys from the ring, and commits the step to the
//! ring afterwards.
//!
//! Decode and verify steps launch eagerly, or (`--decode-graphs true`) replay one
//! captured graph per layer segment between the Spark exchanges
//! ([`MimoEngine::decode_layers`]), with exact-row or live-masked bucket keys.
mod tp2;
mod live;
pub use live::{decide, effective_mode, missing_live, required_programs, wide_live_ineligible, LiveFacts, LiveLayer};
use super::weights::{MimoLayer, MimoWeights};
use super::head::BorrowedHead;
use cuteafd_loader_mimo_v2::families::mimo_v2::workspace::MimoPrefillKvShadowPlan;
use cuteafd_loader_placement::placement::inventory::GraphMemorySample;
use crate::shared::experts::fp8::{Fp8Experts, Fp8Layer};
use crate::shared::experts::rtx::fp8moe::Fp8MoeTp2;
use crate::shared::experts::rtx::{ExpertInput as RtxInput, FusedCombine,
    ExchangeDtype, RouteCheck, RouteIdentity, RouteSource, Routes, RtxExpertLayer};
use cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors;
use crate::shared::launch_grid::Fp8QuantizeGrid;
use crate::shared::memory::{DeviceAllocation, HostAllocation, Tag};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::token_io::{DeviceLogits, TokenEmbedding};
use crate::shared::spark_intake::SparkLink;
use cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
use cuteafd_transport::{
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Programs, Scalar, VocabularyHead, VOCABULARY_HEAD_WORKSPACE};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_mimo_v2::{families::mimo_v2::MimoAttention, families::mimo_v2::MimoKvFormats, families::mimo_v2::MimoV2Config, families::mimo_v2::MimoAttentionWorkspace, families::mimo_v2::MimoPrefillOutput, families::mimo_v2::MimoWorkspaceLayout, families::mimo_v2::MimoWorkspaceOptions};
use crate::shared::peer_split::{PeerExchange, RankDevice, DIRECT};
use crate::shared::bms_kernels::PreparedScope;
use crate::shared::bms_seal::PrefillSealer;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::rc::Rc;

#[derive(Clone)]
struct Dev<'a> {
    buffer: cuteafd_ffi::CuteafdDeviceBuffer,
    _owner: Rc<DeviceAllocation<'a>>,
}
impl<'a> Dev<'a> {
    fn view(&self, offset: usize, bytes: usize) -> Result<Self> {
        ensure!(offset.checked_add(bytes).is_some_and(|end| end <= self.buffer.bytes),
            "MiMo unit view exceeds its allocation");
        Ok(Self { buffer: cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: self.buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..self.buffer },
            _owner: Rc::clone(&self._owner) })
    }
}

pub const PAGE_ROWS: usize = 64;
pub const RING_ROWS: usize = 256;

pub(super) use cuteafd_loader_mimo_v2::families::mimo_v2::bms::prefill_span_rows;
/// Rows of the default decode-route programs (`_m64`); a launch's own capacity is
/// [`MimoEngine::decode_rows`] ([`MimoDecodeCapacity`]).
pub const DECODE_ROWS: usize = cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MIMO_DECODE_ROWS;
pub use cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MimoDecodeCapacity;
/// Expert scratch and transport must fit every decode/verify row shape even
/// when prompts are deliberately processed through a narrower workspace.
pub(super) fn expert_capacity(prefill_rows: usize, decode: MimoDecodeCapacity) -> usize {
    decode.prefill_extent(prefill_rows)
}
/// Programs of one layer's attention: the qkv producer, attention, o_proj.
const ATTENTION_PARTS: usize = 3;

/// Most Spark ranks a step's partials come from (the compact reducer's limit).
const MAX_RANKS: usize = crate::shared::spark_intake::MAX_INTAKE_RANKS;

/// What the coordinator sends the Spark ranks as expert input rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ExpertInput {
    /// FP8 K32 wire rows (E4M3 + UE8M0 per 32; `H + H/32` bytes per row).
    Fp8,
    /// The BF16 rows themselves (`2H` bytes; the ranks need the `-bf16` package).
    Bf16,
    /// BF16 for decode-shaped steps, FP8 wire rows for prefill.
    Bf16Decode,
}

impl ExpertInput {
    pub fn bf16(self, decode: bool) -> bool {
        cuteafd_loader_mimo_v2::families::mimo_v2::MimoExpertInput::from(self).bf16(decode)
    }
}

impl From<ExpertInput> for cuteafd_loader_mimo_v2::families::mimo_v2::MimoExpertInput {
    fn from(input: ExpertInput) -> Self {
        match input {
            ExpertInput::Fp8 => Self::Fp8,
            ExpertInput::Bf16 => Self::Bf16,
            ExpertInput::Bf16Decode => Self::Bf16Decode,
        }
    }
}

/// Where the routed experts run.
pub enum Experts<'a> {
    /// The TP1 FP8 package on the coordinator GPU (resident MoE layers).
    Local(Fp8Experts<'a>),
    /// The TP1 package on the coordinator GPU with a window of resident MoE
    /// layers, loading each missing layer over the oldest (the model's experts
    /// do not fit: MiMo V2.6 Pro's are 495 GiB). For prefill checks; a decode
    /// step would reload every layer.
    Streamed { experts: RefCell<Fp8Experts<'a>>, tensors: &'a Fp8ExpertTensors, window: usize },
    /// No routed experts: MoE layers add zero (coordinator timing only; the
    /// outputs are not the model's).
    Skip,
    /// Spark ranks serving the `fp8` family over RoCE.
    Spark { decode: RefCell<SparkLink<'a>>, prefill: RefCell<SparkLink<'a>> },
}

pub use crate::shared::experts::rtx::pair::StepFailure;

/// Only attention geometry changes under a head split. Rank 1 runs split
/// target layers exclusively; rank 0 also runs unsplit MTP attention in its
/// decode workspace. Its prefill workspace never runs MTP, but may run an
/// unsplit target layer, so shrink it only when every target layer is split.
pub(super) fn attention_workspace_geometry(rank: usize, ranks: usize, decode: bool,
    all_target_layers_split: bool) -> MimoAttentionWorkspace {
    cuteafd_loader_mimo_v2::families::mimo_v2::admission::attention_workspace_geometry(
        rank, ranks, decode, all_target_layers_split)
}

/// Most rows a decode program reads the E4M3 qkv / o / dense FFN copies for (sparkinfer
/// `FP8_DECODE_ROWS`: one thin 16-row GEMV tile and a multi-tile GEMV over the same
/// `(warps, groups)` above it, so a row's K reduction never moves with the batch width).
/// It is the decode programs' whole row capacity (64 for `_m64`, 128 for `_m128`), fixed at
/// boot, so every verify step stays on the canonical FP8 route.
pub const fn fp8_decode_rows(decode: MimoDecodeCapacity) -> i32 {
    decode.rows() as i32
}

/// Most rows of one sequence an MTP drafting pass takes (older true rows
/// catch up in passes of their own first).
const MTP_STEP_ROWS: usize = 16;

/// KV splits of the full-attention decode program (its compiled maximum is 32).
const DECODE_SPLITS: i32 = 16;

/// Host tables of one step.
#[derive(Clone)]
struct StepTables {
    decode: bool,
    positions: Vec<i64>,
    /// Full layers: paged record slot per row.
    slots: Vec<i64>,
    /// SWA layers: ring slot per row (ring * 256 + position % 256).
    ring_slots: Vec<i64>,
    /// Index of the first step row of each row's sequence.
    seq_first: Vec<i32>,
    /// Prefill: the sequence's pages; decode: one padded row per step row.
    page_table: Vec<i32>,
    table_stride: usize,
    /// BMS pages: each row's open-page staging slot (-1: not staged); empty otherwise.
    bms_slots: Vec<i32>,
    /// BMS pages: the prefill launch's page seals around each full layer's attention.
    seals: PrefillSealer,
}

/// The previous layer's FFN output a decode segment starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Previous {
    /// Layer 0: the embedded rows.
    First,
    /// A dense MLP's output in `delta` (under a head split, plus the other GPU's partial).
    Dense,
    /// Both RTX routed halves, combined in fixed rank order.
    Tp2,
    /// The Spark ranks' partials in this many intake planes (the segment reduces them).
    Planes(usize),
    /// Routed experts run on this GPU (local, streamed or skipped): their sum in `delta`.
    Delta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GraphStage { Exact, Attention, FeedForward }

/// Everything a captured decode segment bakes in besides the engine's persistent buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    stage: GraphStage,
    layer: usize,
    rows: usize,
    /// Full attention bakes this scalar; sliding attention and the tail do not.
    table_stride: usize,
    previous: Previous,
    /// The last segment ends in the LM head and the greedy selection of every row.
    head: bool,
}

impl GraphKey {
    fn new(layer: usize, rows: usize, table_stride: usize, previous: Previous,
        attention: Option<MimoAttention>, head: bool) -> Self {
        Self { stage: GraphStage::Exact, layer, rows, table_stride: if attention == Some(MimoAttention::Full) { table_stride } else { 0 },
            previous, head }
    }
}

struct GraphExec<'a>(*mut c_void, &'a NativeLibrary);

impl Drop for GraphExec<'_> {
    fn drop(&mut self) {
        // SAFETY: the exec came from end_capture and is destroyed once.
        let _ = unsafe { self.1.cuda_graph_exec_destroy(self.0) };
    }
}

/// Match the shared observer's untracked residual, excluding separately owned
/// device allocations even when a lazy workspace grows during capture.
fn graph_capture_growth(before: GraphMemorySample, after: GraphMemorySample) -> u64 {
    let residual = |sample: GraphMemorySample| sample.total.saturating_sub(sample.free)
        .saturating_sub(sample.tracked_device);
    residual(after).saturating_sub(residual(before))
}

/// Native producers skip full-KV writes for negative slots; SWA commits skip
/// negative ring slots. Position zero never reads prior SWA history. These
/// tables reference no allocator or prefix-cache state.
fn graph_prewarm_tables(rows: usize, table_stride: usize) -> StepTables {
    StepTables { decode: true, positions: vec![0; rows], slots: vec![-1; rows],
        ring_slots: vec![-1; rows], seq_first: (0..rows as i32).collect(),
        page_table: vec![0; rows * table_stride], table_stride, bms_slots: vec![-1; rows], seals: PrefillSealer::default() }
}

/// A sequence's full-attention pages (from the refcounted pool: full pages may be
/// shared with retained prefix snapshots and other sequences, which never write them),
/// its SWA ring and its length.
#[derive(Debug, Clone)]
pub struct MimoPlacement {
    pub pages: Vec<u32>,
    pub ring: i32,
    /// The sequence's slot in the DFlash drafter's rings, if it drafts.
    pub context: Option<usize>,
    pub len: usize,
    pub media: Option<cuteafd_engine::media::RequestMedia>,
}

impl MimoPlacement {
    pub fn slot(&self, position: usize) -> Result<i64> {
        let page = *self.pages.get(position / PAGE_ROWS).context("position past the sequence's pages")?;
        Ok(i64::from(page) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64)
    }

    pub fn ring_slot(&self, position: usize) -> i64 {
        i64::from(self.ring) * RING_ROWS as i64 + (position % RING_ROWS) as i64
    }

    fn prefill_tables(&self, rows: usize, max_context: usize) -> Result<StepTables> {
        let end = self.len.checked_add(rows).context("unit prefill context overflow")?;
        ensure!(rows > 0 && end <= max_context && self.ring >= 0,
            "unit prefill exceeds context capacity or has no request ring");
        let pages = self.pages.get(..end.div_ceil(PAGE_ROWS))
            .context("unit prefill exceeds the request's admitted pages")?;
        Ok(StepTables {
            decode: false,
            positions: (self.len..end).map(|p| p as i64).collect(),
            slots: (self.len..end).map(|p| self.slot(p)).collect::<Result<_>>()?,
            ring_slots: (self.len..end).map(|p| self.ring_slot(p)).collect(),
            seq_first: vec![0; rows],
            page_table: pages.iter().map(|&page| page as i32).collect(),
            table_stride: 0,
            bms_slots: Vec::new(),
            seals: PrefillSealer::default(),
        })
    }
}

/// Pages of the full-attention pool (the refcounted pool the prefix cache shares) and
/// free SWA rings, for callers without a prefix cache (the golden command).
pub struct Allocator {
    pages: cuteafd_engine::prefix::RefPagePool,
    rings: Vec<i32>,
}

impl Allocator {
    pub fn new(pages: usize, rings: usize) -> Self {
        Self { pages: cuteafd_engine::prefix::RefPagePool::new(pages, PAGE_ROWS), rings: (0..rings as i32).rev().collect() }
    }

    /// Reserves every page a sequence of up to `capacity` tokens needs, and a ring.
    pub fn admit(&mut self, capacity: usize) -> Result<MimoPlacement> {
        let pages = self.pages.alloc(self.pages.pages_for(capacity))?;
        let Some(ring) = self.rings.pop() else {
            self.pages.release(&pages);
            anyhow::bail!("SWA rings exhausted");
        };
        Ok(MimoPlacement { pages, ring, context: None, len: 0, media: None })
    }

    /// A second sequence starting as `source`'s first `len` rows: full pages shared, the
    /// partial tail page copied into its own page by the caller (the returned copy).
    pub fn fork(&mut self, source: &MimoPlacement, len: usize, capacity: usize)
        -> Result<(MimoPlacement, Option<cuteafd_engine::prefix::TailCopy>)> {
        let fork = self.pages.fork(&source.pages, len, self.pages.pages_for(capacity))?;
        let Some(ring) = self.rings.pop() else {
            self.pages.release(&fork.pages);
            anyhow::bail!("SWA rings exhausted");
        };
        Ok((MimoPlacement { pages: fork.pages, ring, context: None, len: 0, media: None }, fork.copy))
    }

    /// Returns a finished sequence's pages and ring.
    pub fn release(&mut self, placement: MimoPlacement) {
        self.pages.release(&placement.pages);
        self.rings.push(placement.ring);
    }
}

struct Tp2<'a> {
    layers: Vec<usize>,
    ranks: [RefCell<Fp8MoeTp2<'a>>; 2],
    combine: FusedCombine<'a>,
    routes: PeerExchange<'a>,
    source: Cell<RouteSource>,
    checking: Cell<bool>,
    interval: usize,
    steps: Cell<usize>,
    checks: RefCell<HashMap<(usize, usize), PendingRouteCheck<'a>>>,
    identity: RefCell<RouteIdentity>,
}

struct PendingRouteCheck<'a> {
    rows: usize,
    ranks: [HostAllocation<'a>; 2],
}

#[derive(Clone)]
struct Workspace<'a> {
    rows: usize,
    slot_count: usize,
    decode: bool,
    logits_rows: usize,
    h: Dev<'a>,
    x: Dev<'a>,
    query: Dev<'a>,
    attn: Dev<'a>,
    delta: Dev<'a>,
    kv_step: Dev<'a>,
    /// 8-bit KV prefill: BF16 copy of one sequence's full-attention records (`max_context` rows).
    kv_wide: Rc<Dev<'a>>,
    step_inputs: Dev<'a>,
    step_host: RefCell<Vec<u8>>,
    slots: Dev<'a>,
    step_slots: Dev<'a>,
    ring_slots: Dev<'a>,
    seq_first: Dev<'a>,
    page_table: Dev<'a>,
    /// BMS pages: each row's open-page staging slot (`i32`); absent for other records.
    bms_slots: Option<Dev<'a>>,
    scratch: Dev<'a>,
    logits: Dev<'a>,
    router_logits: Dev<'a>,
    route_ids: Dev<'a>,
    route_weights: Dev<'a>,
    wire: Dev<'a>,
    /// Prefill slot's FP8 K32 `wire` as a Spark request plane
    /// (`None` for decode workspaces, peer ranks, or odd non-page-aligned diagnostic units;
    /// BF16 `x` requests remain host-staged).
    wire_request: Option<Rc<crate::shared::spark_waves::RequestPlane>>,
    slot_wire_planes: Rc<Vec<Option<Rc<crate::shared::spark_waves::RequestPlane>>>>,
    /// Spark exchange: rank partial planes, a zero shared-expert plane (MiMo
    /// has none), and pinned staging for routes, wire rows and partials.
    zero_plane: Dev<'a>,
    /// The step's token ids (U32), gathered from the device embedding table.
    ids: Dev<'a>,
    /// Greedy selection of logits rows (MTP drafts): U32 ids, then U32 statuses.
    select: Dev<'a>,
    /// The cuBLAS LM head (rank 0 only).
    head: Option<Rc<VocabularyHead<'a>>>,
    slot_heads: Rc<Vec<Rc<VocabularyHead<'a>>>>,
    _head_workspace: Dev<'a>,
}

/// The second GPU of a two-GPU head split (see `MimoV2Config::head_split`):
/// its share of every layer (half the query heads with the KV heads they read,
/// half the dense MLP), its KV records, RoPE tables and workspaces.
pub struct Peer<'a> {
    /// Drop graph owners before the buffers their nodes reference.
    graphs: RefCell<crate::shared::decode_graph::GraphBank<GraphKey, GraphExec<'a>>>,
    pub device: i32,
    pub stream: *mut c_void,
    pub layers: Vec<MimoLayer<'a>>,
    kv: Vec<Rc<Allocation<'a>>>,
    workspace: RefCell<Option<Workspace<'a>>>,
    prefill_kv_wide: RefCell<Option<Rc<Dev<'a>>>>,
    unit_done: Vec<crate::shared::memory::device::Event<'a>>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    /// The peer stream, declared last so it outlives everything launched on it.
    stream_owner: Rc<crate::shared::memory::device::Stream<'a>>,
}

/// Exchange slot of layer `index`'s attention partials (`ffn` false) or its
/// FFN partials / routed-expert sum: by layer parity, so a push for layer `l`
/// never lands on rows the other GPU may still read (it consumed layer `l - 2`'s
/// before it sent layer `l - 1`'s attention partial, which this GPU waited for).
fn slot(index: usize, ffn: bool, decode: bool) -> usize {
    if decode { 2 * (index % 2) + usize::from(ffn) } else { unit_slot(index, ffn, 0) }
}

/// Whether `step_inner` queues rank 1's next layer before rank 0's FFN of this one.
/// Teacher forcing rewrites rank 1's rows from the host mid-step, so never then. Nor
/// with BMS seals: a launch whose page seals change between the sides of attention
/// re-uploads the seal list, and that upload blocks the host on the rank's previous
/// copy ([`crate::shared::bms_kernels::ProgramSealer`] over the ordered H2D staging),
/// which on rank 1 sits behind a wait for rank 0's FFN push of the previous layer. Run
/// ahead, the host has not queued that push yet: the host waits on rank 1's stream, rank
/// 1 waits on the host, until the peer wait times out (#416).
fn peer_runs_ahead(forced: bool, tables: &StepTables) -> bool {
    !forced && tables.seals.is_empty()
}

/// Each unit slot retains its receive rows until that unit consumes them.
fn unit_slot(index: usize, ffn: bool, lane: usize) -> usize {
    4 + 4 * lane + 2 * (index % 2) + usize::from(ffn)
}

/// Step-local rows retain the original host FP32 arithmetic, not libdevice's
/// different cos/sin rounding. Positions remain absolute for attention.
struct RopeWindow {
    full: Vec<f32>,
    swa: Vec<f32>,
}

impl RopeWindow {
    fn new(dim: usize, full_theta: f64, swa_theta: f64) -> Self {
        let inv = |theta: f64| (0..dim / 2)
            .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / dim as f32)).collect();
        Self { full: inv(full_theta), swa: inv(swa_theta) }
    }

    fn fill(&self, positions: &[i64], rows: usize, max_context: usize, bytes: &mut [u8]) -> Result<()> {
        ensure!(positions.len() <= rows && positions.iter().all(|&p| p >= 0 && (p as usize) < max_context),
            "RoPE window positions exceed workspace or context");
        let dim = self.full.len() * 2;
        ensure!(bytes.len() == rows * (8 + 2 * dim * 4), "RoPE window extent mismatch");
        for (row, &position) in positions.iter().enumerate() {
            bytes[row * 8..row * 8 + 8].copy_from_slice(&position.to_ne_bytes());
            for (kind, inv) in [&self.full, &self.swa].into_iter().enumerate() {
                let base = rows * 8 + (kind * rows + row) * dim * 4;
                for (i, f) in inv.iter().enumerate() {
                    let angle = position as f32 * f;
                    bytes[base + i * 4..base + i * 4 + 4].copy_from_slice(&angle.cos().to_ne_bytes());
                    let at = base + (dim / 2 + i) * 4;
                    bytes[at..at + 4].copy_from_slice(&angle.sin().to_ne_bytes());
                }
            }
        }
        Ok(())
    }
}

/// The producer's positions operand is only a RoPE row index; attention's
/// positions operand still controls absolute masking and cache history.
struct StepInputBindings {
    producer_positions: *mut c_void,
    attention_positions: *mut c_void,
    kv_slots: *mut c_void,
    cos_sin: *mut c_void,
}

fn step_input_bindings(inputs: *mut c_void, identity: *mut c_void, slots: *mut c_void,
    rows: usize, dim: usize, attention: MimoAttention) -> StepInputBindings {
    let sliding = attention == MimoAttention::Sliding;
    let offset = rows * 8 + usize::from(sliding) * rows * dim * 4;
    StepInputBindings {
        producer_positions: identity,
        attention_positions: inputs,
        kv_slots: if sliding { identity } else { slots },
        cos_sin: inputs.cast::<u8>().wrapping_add(offset).cast(),
    }
}

fn ordered_table_upload(library: &NativeLibrary, destination: cuteafd_ffi::CuteafdDeviceBuffer,
    source: &[u8], stream: *mut c_void) -> Result<()> {
    // SAFETY: callers own the whole admitted destination and order all consumers on stream.
    unsafe { library.copy_h2d_ordered(destination, source, stream) }
}

impl Workspace<'_> {
    fn ordered_tables(&self) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        [self.step_inputs.buffer, self.slots.buffer, self.ring_slots.buffer,
            self.seq_first.buffer, self.page_table.buffer, self.ids.buffer].into_iter()
            .chain(self.bms_slots.as_ref().map(|plane| plane.buffer)).collect()
    }

    fn attention_bindings(&self, dim: usize, attention: MimoAttention) -> StepInputBindings {
        step_input_bindings(self.step_inputs.buffer.ptr, self.step_slots.buffer.ptr,
            self.slots.buffer.ptr, self.rows, dim, attention)
    }
}

impl<'a> Workspace<'a> {
    fn unit_view(&self, slot: usize, rows: usize, hidden: usize, rope: usize, topk: usize) -> Result<Self> {
        ensure!(rows == self.rows && slot < self.slot_count, "MiMo unit window outside admitted slot");
        let start = slot.checked_mul(rows).context("MiMo unit window overflow")?;
        let end = start.checked_add(rows).context("MiMo unit window overflow")?;
        let reserve = self.slot_count.checked_mul(rows).context("MiMo reserve overflow")?;
        let window = crate::shared::memory::row_window::RowWindow::within(start..end, reserve)?;
        let mut view = self.clone();
        view.head = self.slot_heads.get(slot).cloned();
        if self.logits_rows == 1 && self.head.is_some() {
            let bytes = self.logits.buffer.bytes / self.slot_count;
            view.logits = self.logits.view(slot * bytes, bytes)?;
        }
        for (plane, stride) in [(&mut view.h, hidden * 2), (&mut view.x, hidden * 2),
            (&mut view.delta, hidden * 2), (&mut view.step_inputs, 8 + 2 * rope * 4),
            (&mut view.slots, 8), (&mut view.step_slots, 8), (&mut view.ring_slots, 8),
            (&mut view.seq_first, 4), (&mut view.ids, 4),
            (&mut view.route_ids, topk * 4), (&mut view.route_weights, topk * 4)] {
            let slice = crate::shared::memory::row_window::RowPlane::new(plane.buffer, stride)?.window(&window)?;
            plane.buffer = slice;
        }
        if let Some(plane) = view.bms_slots.as_mut() {
            plane.buffer = crate::shared::memory::row_window::RowPlane::new(plane.buffer, 4)?.window(&window)?;
        }
        if view.wire.buffer.bytes > 256 {
            view.wire.buffer = crate::shared::memory::row_window::RowPlane::new(
                view.wire.buffer, hidden + hidden / 32)?.window(&window)?;
        }
        view.wire_request = self.slot_wire_planes.get(slot).and_then(Clone::clone);
        // Each packed RoPE window uses unit-relative planar offsets. Query,
        // attention and native scratch are consumed on their writer stream
        // within one hook, so stream order guards their shared storage.
        // One page table per slot; host staging is retained by ordered uploads.
        let bytes = self.page_table.buffer.bytes / self.slot_count;
        view.page_table = self.page_table.view(slot * bytes, bytes)?;
        view.step_host = RefCell::new(vec![0; rows * (8 + 2 * rope * 4)]);
        Ok(view)
    }
}

struct PackedMember<'a> {
    segment: crate::shared::prefill_packing::Segment,
    tables: StepTables,
    views: Vec<Workspace<'a>>,
    rope: Vec<u8>,
}

fn validate_packed_members(members: &[PackedMember<'_>], chunks: &[(usize, usize)]) -> Result<()> {
    ensure!(members.len() == chunks.len(), "packed member count differs");
    let mut first = 0;
    for (member, &(start, rows)) in members.iter().zip(chunks) {
        let s = member.segment;
        ensure!(s.first == first && s.start == start && s.rows == rows
            && member.tables.positions.len() == rows
            && member.tables.positions.iter().enumerate().all(|(i, &p)| p == (start + i) as i64)
            && member.tables.slots.len() == rows && member.tables.ring_slots.len() == rows
            && member.tables.seq_first == vec![0; rows], "packed attention member binding differs");
        first += rows;
    }
    Ok(())
}

impl<'a> Workspace<'a> {
    /// Only persistent row planes are offset. Attention metadata and scratch are
    /// rewritten and consumed serially per member, including planar RoPE inputs.
    fn member_view(&self, first: usize, rows: usize, hidden: usize, topk: usize) -> Result<Self> {
        ensure!(rows > 0 && first.checked_add(rows).is_some_and(|end| end <= self.rows),
            "MiMo packed member exceeds the unit");
        let mut view = self.clone();
        for (plane, stride) in [(&mut view.h, hidden * 2), (&mut view.x, hidden * 2),
            (&mut view.delta, hidden * 2), (&mut view.route_ids, topk * 4),
            (&mut view.route_weights, topk * 4)] {
            *plane = plane.view(first * stride, rows * stride)?;
        }
        if view.wire.buffer.bytes > 256 {
            let stride = hidden + hidden / 32;
            view.wire = view.wire.view(first * stride, rows * stride)?;
        }
        Ok(view)
    }
}

struct UnitHooks<'h, 's, 'a> {
    engine: &'h MimoEngine<'a>,
    tokens: &'h [u32],
    tables: &'h [StepTables],
    work: &'h [Workspace<'a>],
    peer_work: Option<&'h [Workspace<'a>]>,
    media: Option<&'h cuteafd_engine::media::RequestMedia>,
    all_logits: bool,
    scoring: Option<crate::shared::probe::ScoringRows<'h>>,
    output: &'h Workspace<'a>,
    last: usize,
    packed: Option<&'h [PackedMember<'a>]>,
    prepared: Option<&'h PreparedScope<'s, 'a>>,
}

impl UnitHooks<'_, '_, '_> {
    fn packed_attention(&self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit,
        members: &[PackedMember<'_>]) -> Result<()> {
        let e = self.engine;
        let w = &self.work[unit.index];
        let peer = self.peer_work.map(|work| &work[unit.index]);
        let rows = Scalar::I32(unit.rows.len() as i32);
        let bytes = unit.rows.len() * e.cfg.hidden * 2;
        if let Some(w1) = peer {
            if layer == 0 {
                e.wait(1, unit_slot(0, false, unit.slot))?;
                e.norm_on(1, w1, e.peer.as_ref().context("MiMo peer")?.layers[layer].ptr("input_norm")?,
                    0, rows, w1.delta.buffer.ptr)?;
            }
        }
        // Both ranks finish all members' partials before one packed exchange.
        for rank in 0..e.ranks() {
            for (member_index, member) in members.iter().enumerate() {
                let s = member.segment;
                let view = &member.views[rank];
                e.stage_member(rank, view, &member.tables, &member.rope)?;
                let (weight, kv) = if rank == 0 { (&e.weights.layers[layer], e.kv[layer].buffer.ptr) }
                    else { let p = e.peer.as_ref().context("MiMo peer")?; (&p.layers[layer], p.kv[layer].buffer.ptr) };
                e.attention_on(rank, view, kv, weight, Scalar::I32(s.rows as i32), "m4096", &member.tables,
                    self.prepared.map(|scope| (scope, member_index)))?;
            }
        }
        if let Some(w1) = peer {
            let slot = unit_slot(layer, false, unit.slot);
            e.push(1, slot, w1.delta.buffer.ptr, bytes)?;
            e.push(0, slot, w.delta.buffer.ptr, bytes)?;
            for (rank, base) in [(0, w), (1, w1)] {
                e.wait(rank, slot)?;
                let weight = if rank == 0 { &e.weights.layers[layer] }
                    else { &e.peer.as_ref().context("MiMo peer")?.layers[layer] };
                e.norm_on(rank, base, weight.ptr("post_norm")?, 2, rows, e.recv(rank, slot))?;
            }
            let weight = &e.peer.as_ref().context("MiMo peer")?.layers[layer];
            if weight.dense {
                e.dense_ffn(1, w1, weight, rows, "m4096", false)?;
                e.push(1, unit_slot(layer, true, unit.slot), w1.delta.buffer.ptr, bytes)?;
            } else if e.tp2_layer(layer) {
                self.member_routes(1, layer, w1, weight, unit.rows.len(), true)?;
                e.tp2_experts(1, layer, unit.slot, w1, unit.rows.len())?;
            }
            Ok(())
        } else { e.norm(w, e.weights.layers[layer].ptr("post_norm")?, 1, rows) }
    }

    fn member_routes(&self, rank: usize, index: usize, w: &Workspace<'_>, weight: &MimoLayer<'_>, rows: usize,
        bf16: bool) -> Result<()> {
        let e = self.engine;
        if let Some(members) = self.packed {
            for member in members {
                let s = member.segment;
                e.moe_front_on(rank, index, &member.views[rank], weight, s.rows, false, bf16)?;
            }
            Ok(())
        } else { e.moe_front_on(rank, index, w, weight, rows, false, bf16) }
    }

    fn after_ffn(&self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let e = self.engine;
        let w = &self.work[unit.index];
        let rows = Scalar::I32(unit.rows.len() as i32);
        if let Some(peer) = self.peer_work {
            e.peer_unit_post(layer, unit.slot, &peer[unit.index], rows)?;
        }
        if e.tp2_layer(layer) { e.tp2_post(0, layer, unit.slot, w, unit.rows.len())?; }
        let dense_split = self.peer_work.is_some() && e.weights.layers[layer].dense;
        let ffn = unit_slot(layer, true, unit.slot);
        if dense_split { e.wait(0, ffn)?; }
        let weight = e.weights.layers.get(layer + 1).map(|l| l.ptr("input_norm"))
            .transpose()?.unwrap_or(e.weights.norm.buffer.ptr);
        e.norm_on(0, w, weight, if dense_split { 2 } else { 1 }, rows,
            if dense_split { e.recv(0, ffn) } else { w.delta.buffer.ptr })?;
        if let Some(drafter) = &e.drafter {
            if let Some(members) = self.packed {
                for member in members {
                    let s = member.segment;
                    drafter.tap_at(layer, w.h.buffer.ptr, s.end_row() - s.tap_rows, s.tap_offset, s.tap_rows)?;
                }
                return Ok(());
            }
            let tail = self.tokens.len().saturating_sub(super::dflash::TAP_ROWS);
            let first = unit.rows.start.max(tail);
            if first < unit.rows.end {
                drafter.tap_at(layer, w.h.buffer.ptr, first - unit.rows.start,
                    first - tail, unit.rows.end - first)?;
            }
        }
        Ok(())
    }
}

impl crate::shared::prefill_pipeline::PrefillHooks for UnitHooks<'_, '_, '_> {
    type Ticket = crate::shared::spark_waves::WaveTicket;
    fn route(&self, layer: usize) -> crate::shared::prefill_pipeline::FfnRoute {
        use crate::shared::prefill_pipeline::FfnRoute;
        let e = self.engine;
        if e.weights.layers[layer].dense || e.tp2_layer(layer) || e.rtx_local_layer(layer)
            || !matches!(e.experts, Some(Experts::Spark { .. })) { FfnRoute::Local }
        else { FfnRoute::Spark }
    }
    fn begin_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let e = self.engine;
        let tables = &self.tables[unit.index];
        if self.peer_work.is_some() {
            // SAFETY: the slot's prior peer readers precede its recorded event;
            // the cross-device wait orders rank 0's entry copy after them.
            unsafe { e.library.cuda_stream_wait_event(e.stream, e.peer.as_ref().context("MiMo peer")?.unit_done[unit.slot].raw)?; }
        }
        for (rank, w) in std::iter::once(&self.work[unit.index])
            .chain(self.peer_work.map(|p| &p[unit.index])).enumerate() {
            e.on(rank, || {
                e.put_step_inputs(rank, w, &tables.positions)?;
                for (plane, bytes) in [(&w.slots, bytes_of(&tables.slots)),
                    (&w.ring_slots, bytes_of(&tables.ring_slots)), (&w.seq_first, bytes_of(&tables.seq_first)),
                    (&w.page_table, bytes_of(&tables.page_table))].into_iter().chain(bms_slots(w, tables)) {
                    ensure!(bytes.len() <= plane.buffer.bytes, "MiMo unit table exceeds storage");
                    // SAFETY: slot-owned tables are rewritten in their consumer stream's order.
                    ordered_table_upload(e.library, plane.buffer, bytes, e.stream_of(rank))?;
                }
                Ok(())
            })?;
        }
        let w = &self.work[unit.index];
        e.embedding.embed(&self.tokens[unit.rows.clone()], w.ids.buffer, 1, w.h.buffer, e.stream)?;
        e.inject_media(w, tables, self.media)?;
        if let Some(peer) = self.peer_work {
            e.exchange()?.push_to(0, unit_slot(0, false, unit.slot), w.h.buffer.ptr,
                peer[unit.index].h.buffer.ptr, unit.rows.len() * e.cfg.hidden * 2)?;
        }
        e.norm(w, e.weights.layers[0].ptr("input_norm")?, 0, Scalar::I32(unit.rows.len() as i32))
    }
    fn attention(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let e = self.engine;
        let w = &self.work[unit.index];
        e.unit_index.set(Some(unit.index));
        if let Some(members) = self.packed { return self.packed_attention(layer, unit, members); }
        let rows = Scalar::I32(unit.rows.len() as i32);
        let tables = &self.tables[unit.index];
        let bytes = unit.rows.len() * e.cfg.hidden * 2;
        if let Some(peer) = self.peer_work {
            e.peer_unit_attention(layer, unit.slot, &peer[unit.index], rows, tables, bytes,
                self.prepared.map(|scope| (scope, unit.index)))?;
        }
        e.attention_on(0, w, e.kv[layer].buffer.ptr, &e.weights.layers[layer], rows, "m4096", tables,
            self.prepared.map(|scope| (scope, unit.index)))?;
        if self.peer_work.is_some() {
            let slot = unit_slot(layer, false, unit.slot);
            e.push(0, slot, w.delta.buffer.ptr, bytes)?;
            e.wait(0, slot)?;
            e.norm_on(0, w, e.weights.layers[layer].ptr("post_norm")?, 2, rows, e.recv(0, slot))
        } else { e.norm(w, e.weights.layers[layer].ptr("post_norm")?, 1, rows) }
    }
    fn local_ffn(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let e = self.engine;
        let w = &self.work[unit.index];
        let t = unit.rows.len();
        let weight = &e.weights.layers[layer];
        if weight.dense {
            e.dense_ffn(0, w, weight, Scalar::I32(t as i32), "m4096", false)?;
            if self.peer_work.is_some() { e.push(0, unit_slot(layer, true, unit.slot), w.delta.buffer.ptr, t * e.cfg.hidden * 2)?; }
        } else {
            self.member_routes(0, layer, w, weight, t, e.expert_bf16_input(false))?;
            if e.tp2_layer(layer) { e.tp2_experts(0, layer, unit.slot, w, t)?; }
            else {
                e.moe_run(w, layer, t, false)?;
                if self.peer_work.is_some() && layer + 1 < e.weights.layers.len() {
                    e.push(0, unit_slot(layer, true, unit.slot), w.delta.buffer.ptr, t * e.cfg.hidden * 2)?;
                }
            }
        }
        self.after_ffn(layer, unit)
    }
    fn send_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<crate::shared::spark_waves::WaveTicket> {
        let e = self.engine;
        let w = &self.work[unit.index];
        let Some(Experts::Spark { prefill: transport, .. }) = &e.experts else { anyhow::bail!("MiMo Spark wave has no transport") };
        let bf16 = e.expert_input.bf16(false);
        self.member_routes(0, layer, w, &e.weights.layers[layer], unit.rows.len(), bf16)?;
        e.wave_send(w, layer, unit.rows.len(), ExpertV2SourceKind::Prefill, bf16, transport.borrow_mut().exchange()?, unit.reply_origins()?)
    }
    fn land_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit, ticket: crate::shared::spark_waves::WaveTicket) -> Result<()> {
        let e = self.engine;
        let Some(Experts::Spark { prefill: transport, .. }) = &e.experts else { anyhow::bail!("MiMo Spark wave has no transport") };
        let forward = (self.peer_work.is_some() && layer + 1 < e.weights.layers.len())
            .then_some(unit_slot(layer, true, unit.slot));
        e.wave_land(&self.work[unit.index], unit.rows.len(), transport.borrow_mut().exchange()?, ticket, forward)?;
        self.after_ffn(layer, unit)
    }
    fn end_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let e = self.engine;
        if e.weights.layers.len() != e.cfg.layers || self.packed.is_some() { return Ok(()); }
        let w = &self.work[unit.index];
        if let Some(scoring) = self.scoring {
            e.record_head(w, unit.rows.len(), unit.rows.start, scoring)?;
        } else if self.all_logits {
            let bytes = unit.rows.len() * e.cfg.vocab_size * 4;
            let output = self.output.logits.view(unit.rows.start * e.cfg.vocab_size * 4, bytes)?;
            e.head().launch(w.head.as_deref(), w.x.buffer, output.buffer, unit.rows.len(), e.stream)?;
        } else if unit.index == self.last {
            e.launch_head(w, unit.rows.len(), 1, false)?;
            if self.output.logits.buffer.ptr != w.logits.buffer.ptr {
                // SAFETY: slot output is complete before this same-stream aggregate copy.
                unsafe { e.library.copy_d2d_async(self.output.logits.buffer, w.logits.buffer,
                    e.cfg.vocab_size * 4, e.stream)?; }
            }
        }
        Ok(())
    }
    fn commit_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let e = self.engine;
        if let (Some(mtp), true) = (&e.mtp, e.weights.layers.len() == e.cfg.layers
            && unit.rows.end > self.tokens.len().saturating_sub(super::mtp::HIDDEN_ROWS)) {
            if let Some(members) = self.packed {
                for member in members {
                    e.mtp_tap(mtp, &member.views[0], &member.tables)?;
                }
            } else { e.mtp_tap(mtp, &self.work[unit.index], &self.tables[unit.index])?; }
        }
        if self.peer_work.is_some() {
            // SAFETY: the event and peer stream belong to this engine and all
            // slot readers are queued before the next slot owner's entry copy.
            e.on(1, || unsafe { e.library.cuda_event_record(e.peer.as_ref().context("MiMo peer")?.unit_done[unit.slot].raw, e.stream_of(1)) })?;
        }
        Ok(())
    }
}

pub struct MimoEngine<'a> {
    /// Drop captured nodes before expert, exchange and workspace storage.
    graphs: RefCell<crate::shared::decode_graph::GraphBank<GraphKey, GraphExec<'a>>>,
    terminal: Cell<crate::shared::peer_split::TerminalState>,
    /// Closing/draining is also normal retirement. Only a failed submission
    /// latches this bit, so a caller cannot swallow a terminal execution error.
    submission_failed: Cell<bool>,
    quantize_grid: Fp8QuantizeGrid,
    rope: RopeWindow,
    pub library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub cfg: MimoV2Config,
    pub weights: MimoWeights<'a>,
    pub stream: *mut c_void,
    pub max_context: usize,
    pub prefill_rows: usize,
    pub prefill_unit_waves: usize,
    prefill_span_rows: usize,
    unit_index: Cell<Option<usize>>,
    prefill_output: MimoPrefillOutput,
    pub pages: usize,
    pub max_pool_tokens_no_onboard: Option<u64>,
    pub rings: usize,
    /// Program family of the checkpoint's geometry (`mimo`, `mimop`).
    family: &'static str,
    /// This engine's GPU (rank 0 of a head split).
    pub device: i32,
    /// Program family of one GPU's share under a head split (`mimop2`): the
    /// layers' producer, attention, o_proj and dense MLP programs.
    split_family: Option<&'static str>,
    /// BMS full-attention pages: staging, launch rows and seals of every rank. Declared before
    /// the pools it seals so its sealers drop first (`RankSealer::new`'s contract).
    pub(super) bms: Option<super::bms::MimoBms<'a>>,
    /// The head split's second GPU and both ends of its exchange (rank 0's, the peer's).
    peer: Option<Peer<'a>>,
    exchange: Option<Rc<PeerExchange<'a>>>,
    /// Per layer: the paged record pool (full) or the rings (SWA).
    kv: Vec<Rc<Allocation<'a>>>,
    /// Drop Spark links before the workspaces that own `x` and `wire` are freed.
    experts: Option<Experts<'a>>,
    workspace: RefCell<Option<Workspace<'a>>>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    prefill_kv_wide: RefCell<Option<Rc<Dev<'a>>>>,
    pub(super) expert_usage: Option<cuteafd_ffi::expert_usage::ExpertUsage<'a>>,
    packed_row_cap: Cell<Option<usize>>,
    packed_programs: crate::shared::prefill_packing::ProgramInventory,
    tp2: Option<Tp2<'a>>,
    rtx_local: Option<Fp8Experts<'a>>,
    pub expert_input: ExpertInput,
    /// Host time per phase: GPU wait before the expert request, the Spark exchange.
    pub profile: RefCell<[f64; 2]>,
    /// The DFlash drafter (V2.6 Pro's dflash/): every step taps its target layers.
    pub drafter: Option<super::dflash::MimoDrafter<'a>>,
    /// L2 prefetch of the next layer's weights during decode exchanges.
    pub l2: Option<crate::shared::l2_prefetch::L2Prefetch>,
    /// The native MTP drafter: every step taps the last layer's rows.
    pub mtp: Option<super::mtp::MtpDrafter<'a>>,
    /// The token embedding table (resident on this GPU or read from its shard).
    pub embedding: TokenEmbedding<'a>,
    /// Pinned staging of queued MTP passes' tables (async uploads) and its fill level.
    mtp_staging: RefCell<(HostAllocation<'a>, usize)>,
    /// Prefill qkv and dense-FFN projections run W8A8 (E4M3 activations per
    /// row and 128-K block, the official FP8 release's served numerics); false:
    /// W8A16 (bitwise the former BF16 prefill over dequantized weights).
    pub prefill_w8a8: bool,
    /// Kernel/activation choice over the same immutable FP8 output weight.
    pub output_fp8_decode: bool,
    /// KV record format of every layer (and the MTP rings).
    kv_cache: MimoKvFormats,
    /// Boot decode/verify capacity: every decode-shaped workspace, program (`_m64`/`_m128`),
    /// FP8 row tiling and graph ladder follows it, never a step's live row count.
    pub(super) decode: MimoDecodeCapacity,
    /// The resolved `DECODE_ROWS` budget (rows one decode or verify step schedules, at
    /// most `decode.rows()`): scheduling follows it, dispatch and buffers follow `decode`.
    decode_budget: usize,
    /// Decode and verify steps replay one captured graph per layer segment
    /// between the Spark exchanges ([`Self::decode_layers`]); false: eager launches.
    pub decode_graphs: bool,
    /// Effective `--decode-graph-buckets` ([`Self::request_buckets`]).
    bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Bucketed `*d_live_rows` decode graphs (`engine/live.rs`); false keeps dev's exact-row path.
    bucketed: bool,
    /// The step header while a bucketed segment records; null outside, so every
    /// exact-row launch binds its exact program and operands.
    live_ptr: Cell<*const u32>,
    /// Provisional per-layout prewarm rows, pins, reserve and bootstrap.
    pub(super) graph_layout: Option<cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MimoGraphLayout>,
    /// Startup capture in progress: a miss captures without launching.
    graphs_warming: Cell<bool>,
    /// The startup prewarm completed; serving misses capture-or-run-eager.
    graphs_warmed: Cell<bool>,
    /// Physical and tracked bytes per rank before the first capture miss.
    graphs_first_touch: Cell<bool>,
    /// Serving graph-cycle completion proofs: one event per rank stream per
    /// cycle. Created after the startup prewarm's drained boundaries.
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    /// The engine stream: declared last, so it outlives every owner that launches or copies
    /// on it (the BMS sealers, the workspaces, the graphs).
    stream_owner: Rc<crate::shared::memory::device::Stream<'a>>,
}

/// The tables of one decode-shaped step appending `count` rows to each placement: a decode
/// or verify of any width runs the decode route (`tables.decode`: the `_decode_m64` attention
/// programs, never the prefill/extend ones), and over BMS pages stages every row in its
/// request's slot and seals nothing inside the step (seals follow the host commit).
fn verify_tables(sequences: &[(&MimoPlacement, usize)], stride: usize, max_context: usize, bms: bool) -> Result<StepTables> {
    let mut tables = StepTables { decode: true, positions: Vec::new(), slots: Vec::new(), ring_slots: Vec::new(),
        seq_first: Vec::new(), page_table: Vec::new(), table_stride: stride, bms_slots: Vec::new(),
        seals: PrefillSealer::default() };
    for &(placement, count) in sequences {
        let first = tables.positions.len() as i32;
        for position in placement.len..placement.len + count {
            ensure!(position < max_context, "decode at {position} past the context");
            tables.positions.push(position as i64);
            tables.slots.push(placement.slot(position)?);
            tables.ring_slots.push(placement.ring_slot(position));
            tables.seq_first.push(first);
            if bms { tables.bms_slots.push(placement.ring); }
            let mut pages: Vec<i32> = placement.pages.iter().map(|&page| page as i32).collect();
            pages.resize(stride, 0);
            tables.page_table.extend(pages);
        }
    }
    Ok(tables)
}

/// The attention program of a `kind` layer over records tagged `tag` for a step of `tables`'
/// route at row capacity `cap` (before the program family prefix).
fn attention_program(kind: &str, tag: &str, tables: &StepTables, cap: &str) -> String {
    format!("mimo_{kind}_attention{tag}_{}_{cap}", if tables.decode { "decode" } else { "prefill" })
}

/// One 64-row page of a full-attention pool over `geometry`'s KV heads.
fn page_bytes(geometry: &MimoV2Config, kv: MimoKvFormats) -> usize {
    kv.full.page_bytes(geometry.full_kv_heads, geometry.head_dim, geometry.v_head_dim, PAGE_ROWS)
}

/// The page pools of `layers`' full-attention layers, in order (the BMS layers).
fn full_pools(layers: &[MimoLayer<'_>], kv: &[Rc<Allocation<'_>>]) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
    layers.iter().zip(kv).filter(|(layer, _)| layer.attention == MimoAttention::Full).map(|(_, pool)| pool.buffer).collect()
}

/// The staging-slot plane and its rows when a step has BMS tables (other records upload none).
fn bms_slots<'w, 'b>(w: &'w Workspace<'b>, tables: &'w StepTables) -> Option<(&'w Dev<'b>, &'w [u8])> {
    w.bms_slots.as_ref().filter(|_| !tables.bms_slots.is_empty()).map(|plane| (plane, bytes_of(&tables.bms_slots)))
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices viewed as bytes for host->device copies.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// `[rows]`, plus the decode programs' `fp8_rows` ([`fp8_decode_rows`] when the layer has the FP8 copy, else 0).
fn fp8_scalars(rows: Scalar, decode: bool, fp8: bool, capacity: MimoDecodeCapacity) -> Vec<Scalar> {
    let mut scalars = vec![rows];
    if decode {
        scalars.push(Scalar::I32(if fp8 { fp8_decode_rows(capacity) } else { 0 }));
    }
    scalars
}

/// An FP8-only weight's scales: row major for decode programs, K-block major for prefill ones.
fn scale_operand(name: &str, decode: bool) -> Result<&'static str> {
    Ok(match (name, decode) {
        ("w_qkv", true) => "w_qkv_scale",
        ("w_qkv", false) => "w_qkv_kscale",
        ("w_gate_up", true) => "w_gate_up_scale",
        ("w_gate_up", false) => "w_gate_up_kscale",
        ("w_down", true) => "w_down_scale",
        ("w_down", false) => "w_down_kscale",
        ("w_o", true) => "w_o_scale",
        ("w_o", false) => "w_o_kscale",
        _ => anyhow::bail!("unknown MiMo FP8 weight {name}: no scale operand is registered"),
    })
}

fn scale(name: &str, decode: bool, layer: &MimoLayer<'_>) -> Result<(&'static str, *mut c_void)> {
    let operand = scale_operand(name, decode)?;
    Ok((operand, layer.ptr(operand)?))
}

fn kind(attention: MimoAttention) -> &'static str {
    match attention {
        MimoAttention::Full => "full",
        MimoAttention::Sliding => "swa",
    }
}

impl<'a> MimoEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: MimoV2Config,
        weights: MimoWeights<'a>, stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize, prefill_span: usize, pages: usize,
        rings: usize, embedding: TokenEmbedding<'a>, kv_cache: MimoKvFormats,
        prefill_output: MimoPrefillOutput, decode: MimoDecodeCapacity) -> Result<Self> {
        ensure!(kv_cache.sliding.allowed_in_sliding(), "MiMo SWA may not contain i4");
        let stream = stream_owner.raw;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("kv");
        let prefill_span_rows = prefill_span_rows(prefill_span, prefill_rows)?;
        let family = cfg.program_family()?;
        // Layers loaded as head-split shares carry half the heads (see `attach_peer`).
        let ranks = if weights.layers.iter().any(|l| l.split) { 2 } else { 1 };
        let share = cfg.head_split(ranks)?;
        let split_family = if ranks > 1 { Some(share.program_family()?) } else { None };
        let device = library.cuda_get_device()?;
        let quantize_grid = Fp8QuantizeGrid::new(library.sm_count()?, None)?;
        ensure!(embedding.hidden() == cfg.hidden, "embedding rows of {} for hidden {}", embedding.hidden(), cfg.hidden);
        ensure!(cfg.rope_dim == 64 && cfg.head_dim == 192 && cfg.v_head_dim == 128 && cfg.window <= RING_ROWS - decode.rows(),
            "the mimo programs are built for 192/128 heads, 64 RoPE dims and a window of at most {} \
             ({}-row SWA rings less the {}-row decode capacity)", RING_ROWS - decode.rows(), RING_ROWS, decode.rows());
        let zeroed = |bytes: usize| -> Result<Rc<Allocation<'a>>> {
            let _memory_scope = cuteafd_ffi::memory_ledger::scope("kv");
            let allocation = Rc::new(Allocation::new(Device { library, id: device }, bytes.max(256), Tag::kv("mimo/kv-records"))?);
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        let kv = weights.layers.iter().map(|layer| {
            let geometry = if layer.split { &share } else { &cfg };
            zeroed(match layer.attention {
                MimoAttention::Full => pages * page_bytes(geometry, kv_cache),
                MimoAttention::Sliding => rings * RING_ROWS * geometry.record_bytes(layer.attention, kv_cache),
            })
        }).collect::<Result<Vec<_>>>()?;
        // BMS pages: this rank's staging, launch rows and seal list, beside its pools.
        let bms = cuteafd_loader_mimo_v2::families::mimo_v2::bms::MimoBmsRank::new(&share, kv_cache, weights.layers.len())
            .map(|rank| -> Result<_> {
                let attention: Vec<_> = weights.layers.iter().map(|layer| layer.attention).collect();
                let mut bms = super::bms::MimoBms::plan(rank, &attention, rings, prefill_rows, prefill_span_rows, decode.rows())?;
                bms.allocate(Device { library, id: device }, &stream_owner, full_pools(&weights.layers, &kv))?;
                Ok(bms)
            }).transpose()?;
        let rope = RopeWindow::new(cfg.rope_dim, cfg.full_rope_theta, cfg.swa_rope_theta);
        Ok(Self { max_pool_tokens_no_onboard: None, terminal: Cell::new(crate::shared::peer_split::TerminalState::Active),
            submission_failed: Cell::new(false), quantize_grid, library, programs, cfg, weights, stream, stream_owner,
            max_context, prefill_rows, prefill_span_rows, prefill_unit_waves: 1, unit_index: Cell::new(None), prefill_output, pages, rings, family, device,
            split_family, peer: None, exchange: None, kv, rope, workspace: RefCell::new(None), decode_workspace: RefCell::new(None),
            prefill_kv_wide: RefCell::new(None), experts: None, expert_usage: None, packed_row_cap: Cell::new(None), packed_programs: Default::default(), tp2: None, rtx_local: None,
            expert_input: ExpertInput::Fp8,
            profile: RefCell::new([0.0; 2]),
            drafter: None, mtp: None, l2: None, embedding,
            mtp_staging: RefCell::new((HostAllocation::new(library, 1 << 20, Tag::staging("mimo/mtp-staging"))?, 0)), prefill_w8a8: true,
            output_fp8_decode: true, kv_cache, decode, decode_budget: decode.rows(), bms,
            decode_graphs: false, bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets::Off, bucketed: false, live_ptr: Cell::new(std::ptr::null()), graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()),
            graph_layout: None, graphs_warming: Cell::new(false), graphs_warmed: Cell::new(false),
            graphs_first_touch: Cell::new(false), graph_cycles: RefCell::new(None) })
    }

    /// Layer `layer`'s KV storage: the paged record pool (full attention; page `p` holds
    /// rows at `p * PAGE_ROWS * record`) or the SWA rings (ring `r` at `r * RING_ROWS *
    /// record`), with its record bytes.
    pub fn kv_layer(&self, layer: usize) -> (MimoAttention, cuteafd_ffi::CuteafdDeviceBuffer, usize) {
        self.kv_layer_on(0, layer)
    }

    /// [`Self::kv_layer`] of rank `rank`'s share (0: this GPU, 1: the head split's peer).
    pub fn kv_layer_on(&self, rank: usize, layer: usize) -> (MimoAttention, cuteafd_ffi::CuteafdDeviceBuffer, usize) {
        let (layers, kv) = match (rank, &self.peer) {
            (1, Some(peer)) => (&peer.layers, &peer.kv),
            _ => (&self.weights.layers, &self.kv),
        };
        let attention = layers[layer].attention;
        (attention, kv[layer].buffer, self.record_bytes(&layers[layer]))
    }

    /// Strong allocation ownership for host snapshot DMA, independent of this
    /// engine's lifetime. Sliding rings are captured into separate mark arenas.
    pub fn full_kv_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        let mut owners = Vec::new();
        for rank in 0..self.ranks() {
            let (layers, kv) = match (rank, &self.peer) {
                (1, Some(peer)) => (&peer.layers, &peer.kv),
                _ => (&self.weights.layers, &self.kv),
            };
            owners.extend(layers.iter().zip(kv).filter(|(layer, _)| layer.attention == MimoAttention::Full)
                .map(|(_, owner)| Rc::clone(owner)));
        }
        owners
    }

    /// The KV record format.
    pub fn kv_cache(&self) -> MimoKvFormats {
        self.kv_cache
    }

    /// Bytes of `layer`'s KV record on the GPU holding it (its KV heads only under a head split).
    fn record_bytes(&self, layer: &MimoLayer<'_>) -> usize {
        let heads = self.cfg.kv_heads(layer.attention) / if layer.split { 2 } else { 1 };
        self.kv_cache.record_layout(layer.attention).record_bytes(heads, self.cfg.head_dim, self.cfg.v_head_dim)
    }

    /// Bytes of one 64-row page of `layer`'s full-attention pool: its records, plus the block
    /// headers of a BMS page.
    fn page_bytes(&self, layer: &MimoLayer<'_>) -> usize {
        let heads = self.cfg.full_kv_heads / if layer.split { 2 } else { 1 };
        self.kv_cache.full.page_bytes(heads, self.cfg.head_dim, self.cfg.v_head_dim, PAGE_ROWS)
    }

    /// [`Self::page_bytes`] of rank `rank`'s share of `layer`.
    pub fn kv_page_bytes_on(&self, rank: usize, layer: usize) -> usize {
        let layers = match (rank, &self.peer) { (1, Some(peer)) => &peer.layers, _ => &self.weights.layers };
        self.page_bytes(&layers[layer])
    }

    /// Whether the full-attention records are BMS pages (the verify clamp applies).
    pub fn bms_pages(&self) -> bool { self.bms.is_some() }

    /// Bind every rank's BMS seal program once all ranks are attached (startup, before
    /// readiness). Nothing to bind for other records.
    pub fn bind_bms(&mut self) -> Result<()> {
        let streams: Vec<_> = (0..self.ranks()).map(|rank| self.stream_of(rank)).collect();
        let family = self.split_family.unwrap_or(self.family);
        let programs = self.programs;
        let Some(bms) = self.bms.as_mut() else { return Ok(()) };
        ensure!(bms.ranks() == streams.len(), "MiMo BMS storage on {} of {} ranks", bms.ranks(), streams.len());
        bms.bind(programs, &vec![family; streams.len()], &streams)
    }

    /// Seal, on every rank, each BMS page the host commits `(placement, length before)`
    /// completed (RFC #402 C4): after accept or rewind, before the next step, any prefix
    /// capture or fork and host offload. One launch; none when no page completed.
    pub fn seal_committed(&self, commits: &[(&MimoPlacement, usize)]) -> Result<()> {
        let Some(bms) = &self.bms else { return Ok(()) };
        let seals = super::bms::commit_list(commits.iter().copied())?;
        let plan = bms.plan_commit(&seals)?;
        self.submit(|| {
            let prepared = bms.issue(plan)?;
            prepared.seal_commit()?;
            prepared.finish()
        })
    }

    /// BMS pages: fill a prefill launch's staging slots and seals of `unit` (positions) of
    /// `placement`'s call ending at `end`; nothing for other records.
    fn bms_prefill_tables(&self, tables: &mut StepTables, placement: &MimoPlacement, unit: std::ops::Range<usize>,
        end: usize) -> Result<()> {
        if self.bms.is_none() { return Ok(()); }
        tables.bms_slots = super::bms::prefill_staging_slots(placement.ring, &unit, end);
        tables.seals = super::bms::launch_seals(placement, unit, end)?;
        Ok(())
    }

    /// GPUs this engine runs on: 2 under a head split.
    pub fn ranks(&self) -> usize {
        1 + usize::from(self.peer.is_some())
    }

    /// Attaches the head split's second GPU: `device` with `stream`, holding
    /// `layers` (every layer's rank-1 share, see `MimoLoader::model`). Enables
    /// peer access both ways, loads the programs there, and allocates its KV
    /// records, RoPE tables and both ends of the exchange.
    pub fn attach_peer(&mut self, device: i32, stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, layers: Vec<MimoLayer<'a>>, prefill_lanes: usize) -> Result<()> {
        let stream = stream_owner.raw;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("transport/peer-split");
        ensure!(self.split_family.is_some() && layers.len() == self.weights.layers.len()
            && layers.iter().all(|l| l.split), "attach_peer needs the head-split shares of every loaded layer");
        let library = self.library;
        let rows = self.decode.prefill_extent(self.prefill_rows);
        let exchange = {
            let _owner = cuteafd_ffi::memory_ledger::owner("mimo/transport/peer");
            let exchange = PeerExchange::new_abortable_sized(library, [RankDevice { device: self.device, stream: self.stream },
            RankDevice { device, stream }], &cuteafd_loader_mimo_v2::families::mimo_v2::admission::peer_slot_bytes(rows, prefill_lanes, self.cfg.hidden, self.decode)?,
            decode_peer_bytes(self.cfg.hidden, self.decode)?)?;
            let ledger = cuteafd_ffi::memory_ledger::snapshot();
            for (rank, gpu) in [self.device, device].into_iter().enumerate() {
                let planned = cuteafd_loader_mimo_v2::families::mimo_v2::admission::transport_reservations(
                    &self.cfg, 2, rank, rows, prefill_lanes, 0, cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false), self.decode)?.iter().map(|r| r.bytes).sum::<u64>();
                let actual = ledger.by_owner(cuteafd_ffi::memory_ledger::Space::Device, gpu)
                    .get("mimo/transport/peer").copied().unwrap_or(0) as u64;
                let diagnostics = if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                    ((cuteafd_loader_mimo_v2::families::mimo_v2::admission::peer_slots(prefill_lanes) + 1)
                        * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256) as u64
                } else { 0 };
                ensure!(actual == planned + diagnostics,
                    "MiMo peer owner GPU {gpu}: allocated {actual}, planned {planned} + diagnostics {diagnostics}");
            }
            exchange
        };
        let zeroed = |bytes: usize| -> Result<Rc<Allocation<'a>>> {
            let allocation = Rc::new(Allocation::new(Device { library, id: device }, bytes.max(256), Tag::kv("mimo/kv-records"))?);
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        let peer = exchange.on(1, || -> Result<Peer<'a>> {
            let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
                family: self.family, split_family: self.split_family,
            };
            self.programs.load_matching(|name| selected.contains(name) && self.kv_cache.preloads(name, self.bucketed))?;
            let _kv_scope = cuteafd_ffi::memory_ledger::scope("kv/peer");
            let kv = layers.iter().map(|layer| {
                zeroed(match layer.attention {
                    MimoAttention::Full => self.pages * self.page_bytes(layer),
                    MimoAttention::Sliding => self.rings * RING_ROWS * self.record_bytes(layer),
                })
            }).collect::<Result<Vec<_>>>()?;
            Ok(Peer { device, stream, stream_owner, kv, layers, workspace: RefCell::new(None),
                prefill_kv_wide: RefCell::new(None), unit_done: (0..self.prefill_waves()).map(|_|
                    crate::shared::memory::device::Event::new(Device { library, id: device })).collect::<Result<Vec<_>>>()?,
                decode_workspace: RefCell::new(None),
                graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()) })
        })?;
        if let Some(bms) = self.bms.as_mut() {
            let _kv_scope = cuteafd_ffi::memory_ledger::scope("kv/peer");
            bms.allocate(Device { library, id: device }, &peer.stream_owner, full_pools(&peer.layers, &peer.kv))?;
        }
        self.peer = Some(peer);
        self.exchange = Some(Rc::new(exchange));
        Ok(())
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

    /// Runs `body` with rank `rank`'s device current, preserving the caller's device.
    pub fn on<T>(&self, rank: usize, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let device = self.peer.as_ref().filter(|_| rank == 1).map_or(self.device, |peer| peer.device);
        crate::shared::memory::device::Device { library: self.library, id: device }.run(body)
    }

    pub fn is_terminal(&self) -> bool {
        self.terminal.get() != crate::shared::peer_split::TerminalState::Active
    }

    pub(super) fn submission_failed(&self) -> bool { self.submission_failed.get() }

    pub fn retain_queued_storage(&self) -> bool {
        self.terminal.get() == crate::shared::peer_split::TerminalState::Retained
    }

    /// A callback-owned copy queue failed after engine compute was drained.
    /// Escalate ownership only; never reset counters or make an engine reusable.
    pub(super) fn retain_serving_storage(&self) {
        self.terminal.set(crate::shared::peer_split::TerminalState::Retained);
        if let Some(exchange) = &self.exchange { exchange.finish_terminal(false); }
        if let Some(tp2) = &self.tp2 { tp2.routes.finish_terminal(false); }
    }

    pub fn require_live(&self) -> Result<()> {
        let state=self.terminal.get();
        if state!=crate::shared::peer_split::TerminalState::Active {
            return Err(crate::shared::peer_split::TerminalPeerError::Closed(state).into());
        }
        if let Some(exchange) = &self.exchange { exchange.require_live()?; }
        if let Some(tp2) = &self.tp2 { tp2.routes.require_live()?; }
        Ok(())
    }

    pub fn terminal_error(&self) -> anyhow::Error {
        let state = self.terminal.get();
        crate::shared::peer_split::TerminalPeerError::Closed(state).into()
    }

    /// Abort and drain before returning a submission error to a caller that may
    /// release its pages or tear down the engine. This protects engine-owned
    /// queues; serving also retains its sampler/prefix/host owners independently.
    /// A terminal engine can never execute another submission.
    pub(super) fn submit<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let result = crate::shared::experts::rtx::pair::submit(
            || self.require_live(), || self.terminal_shutdown(), body);
        if result.is_err() { self.submission_failed.set(true); }
        result
    }

    /// Close the complete engine before its buffers are released, including
    /// ordinary one-GPU errors. Never reset a wave before QPs quiesce; never
    /// release its pinned/landing owners until all compute and copy streams
    /// drain. Publication failure skips potentially blocked compute drains.
    pub fn terminal_shutdown(&self) -> Result<()> {
        use crate::shared::peer_split::{TerminalPeerError,TerminalState};
        match self.terminal.get() {
            TerminalState::Drained=>return Ok(()),
            TerminalState::Active=>self.terminal.set(TerminalState::Aborting),
            state=>return Err(TerminalPeerError::Closed(state).into()),
        }
        use crate::shared::experts::rtx::pair::{teardown, Teardown};
        teardown(&mut Teardown {
            abort: || {
                let mut failures = Vec::new();
                for exchange in self.exchange.iter().map(Rc::as_ref).chain(self.tp2.iter().map(|tp2| &tp2.routes)) {
                    if let Err(error) = exchange.publish_abort() { failures.push(format!("{error:#}")); }
                }
                ensure!(failures.is_empty(), "{}", failures.join("; ")); Ok(())
            },
            ranks: || {
                let mut failures = Vec::new();
                for rank in 0..self.ranks() {
                    // SAFETY: the engine retains every queued operand until teardown proves drainage.
                    if let Err(error) = self.on(rank, || unsafe { self.library.cuda_stream_synchronize(self.stream_of(rank)) }) {
                        failures.push(format!("rank {rank}: {error:#}"));
                    }
                }
                ensure!(failures.is_empty(), "{}", failures.join("; ")); Ok(())
            },
            links: || self.terminal_links(|link| link.terminal_quiesce()),
            copies: || self.terminal_links(|link| link.terminal_drain_copies()),
            graphs: || {
                self.terminal_links(|link| link.terminal_release())?;
                // The stream drain above is the proof no captured node still runs.
                self.graphs.borrow_mut().cache_clear_drained();
                if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_clear_drained(); }
                Ok(())
            },
            finish: |drained| {
                self.terminal.set(if drained { TerminalState::Drained } else { TerminalState::Retained });
                for exchange in self.exchange.iter().map(Rc::as_ref).chain(self.tp2.iter().map(|tp2| &tp2.routes)) {
                    exchange.finish_terminal(drained);
                }
            },
        }).map_err(|error| TerminalPeerError::Retain(format!("{error:#}")).into())
    }

    fn terminal_links(&self, mut action: impl FnMut(&mut SparkLink<'a>)->Result<()>) -> Result<()> {
        let mut failures=Vec::new();
        if let Some(Experts::Spark { decode, prefill, .. }) = &self.experts {
            for transport in [decode, prefill] {
                let result = transport.try_borrow_mut().map_err(anyhow::Error::from)
                    .and_then(|mut link| action(&mut link));
                if let Err(error) = result { failures.push(format!("{error:#}")); }
            }
        }
        ensure!(failures.is_empty(),"{}",failures.join("; "));
        Ok(())
    }

    /// Receive slot `slot` of rank `rank` (null without a head split).
    fn recv(&self, rank: usize, slot: usize) -> *mut c_void {
        self.exchange.as_ref().and_then(|e| e.recv(rank, slot).ok()).unwrap_or(std::ptr::null_mut())
    }

    fn exchange(&self) -> Result<&PeerExchange<'a>> {
        self.exchange.as_deref().context("no head-split exchange")
    }

    pub fn draft_exchange(&self) -> Result<Rc<PeerExchange<'a>>> {
        self.exchange.as_ref().map(Rc::clone).context("TP2 DFlash requires the target peer exchange")
    }

    /// Queues on `from`'s stream: push `bytes` of `source` into the other GPU's slot `slot`.
    fn push(&self, from: usize, slot: usize, source: *const c_void, bytes: usize) -> Result<()> {
        self.exchange()?.push(from, slot, source, bytes)
    }

    /// Queues on `at`'s stream: wait for the other GPU's next push into slot `slot`.
    fn wait(&self, at: usize, slot: usize) -> Result<()> {
        self.exchange()?.wait(at, slot)
    }


    /// Serves MoE layers from `experts` (without, the engine stops at the first MoE layer).
    pub fn set_experts(&mut self, experts: Experts<'a>) {
        self.experts = Some(experts);
    }

    pub fn set_rtx_local(&mut self, local: Fp8Experts<'a>) {
        self.rtx_local = Some(local);
    }

    fn rtx_local_layer(&self, index: usize) -> bool {
        self.rtx_local.as_ref().is_some_and(|local| local.index_of(index).is_ok())
    }

    pub fn has_experts(&self) -> bool {
        self.experts.is_some() || self.tp2.is_some() || self.rtx_local.is_some()
    }

    /// Borrows the immutable target head, including its exact native layout.
    /// Every queued head launch is drained while the engine still owns it.
    pub fn head(&self) -> BorrowedHead<'_, 'a> {
        BorrowedHead { weight: &self.weights.head, programs: self.programs, family: self.family,
            hidden: self.cfg.hidden, vocab: self.cfg.vocab_size }
    }

    fn alloc(&self, bytes: usize, tag: Tag) -> Result<Dev<'a>> {
        { let owner = Rc::new(DeviceAllocation::new(self.library, bytes.max(256), tag)?);
          Ok(Dev { buffer: owner.buffer, _owner: owner }) }
    }

    /// `mimo_*` program names of this checkpoint's program family (`mimo` for
    /// V2 Flash, `mimop` for V2.6 Pro).
    fn program_name(&self, name: &str, split: bool) -> String {
        let family = if split { self.split_family.unwrap_or(self.family) } else { self.family };
        match name.strip_prefix("mimo_") {
            Some(rest) => format!("{family}_{rest}"),
            None => name.to_string(),
        }
    }

    fn run(&self, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        self.run_on(0, false, name, pointers, scalars)
    }

    /// Launches `name` on rank `rank`'s stream; `split` picks the head-split share's program.
    fn run_on(&self, rank: usize, split: bool, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar])
        -> Result<()> {
        let name = &self.program_name(name, split);
        self.packed_programs.check(name)?;
        let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
            family: self.family, split_family: self.split_family,
        };
        ensure!(selected.contains(name), "MiMo program {name} is outside its preloaded family set");
        ensure!(self.kv_cache.program_enabled(name),
            "MiMo program {name} is dormant for the configured KV records {:?}", self.kv_cache);
        let names: Vec<&str> = pointers.iter().map(|(n, _)| *n).collect();
        if !self.live_ptr.get().is_null() {
            return self.run_live_on(rank, name, names, pointers, scalars);
        }
        let program = self.programs.program(name, &names)?;
        let raw: Vec<*mut c_void> = pointers.iter().map(|(_, p)| *p).collect();
        // SAFETY: every pointer names a live allocation of rank `rank`'s GPU sized for
        // the rows in `scalars`; that rank's stream orders all its launches.
        self.on(rank, || unsafe { program.launch(&raw, scalars, self.stream_of(rank)) })
            .with_context(|| format!("{name} with {scalars:?}"))
    }

    /// Rank `rank`'s workspace for steps of up to `t` rows (rank 1 holds the
    /// attention-side buffers only); allocated on that rank's GPU.
    fn workspace(&self, rank: usize, t: usize, decode: bool) -> Result<Workspace<'a>> {
        self.on(rank, || self.workspace_here(rank, t, decode, true))
    }

    /// All consumers use this rank's compute stream. A lane's next widen is
    /// ordered after the prior attention reads; no transport owns this arena.
    /// Every workspace retains an Rc, and published storage is never resized.
    fn shared_prefill_kv_wide(&self, rank: usize, bytes: usize) -> Result<Rc<Dev<'a>>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("workspace/kv-shadow");
        let cell = if rank == 0 { &self.prefill_kv_wide }
            else { &self.peer.as_ref().context("prefill KV shadow peer")?.prefill_kv_wide };
        let mut owned = cell.borrow_mut();
        if let Some(arena) = owned.as_ref() {
            MimoPrefillKvShadowPlan::require_same_extent(arena.buffer.bytes as u64, bytes as u64)?;
            return Ok(Rc::clone(arena));
        }
        let _owner = cuteafd_ffi::memory_ledger::owner(&format!("mimo/owner-{rank}/state.prefill_kv_wide"));
        let arena = Rc::new(self.alloc(bytes, Tag::workspace("mimo/prefill-kv-wide"))?);
        *owned = Some(Rc::clone(&arena));
        Ok(arena)
    }

    /// `head`: retain the LM head and logits on the lead rank.
    fn workspace_here(&self, rank: usize, t: usize, decode: bool, head: bool) -> Result<Workspace<'a>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("workspace");
        let h = self.cfg.hidden;
        let lead = rank == 0;
        let with_head = lead && head;
        let scratch = super::admission::workspace_native_scratch(&self.cfg, self.programs,
            if self.split_family.is_some() { 2 } else { 1 }, rank, decode, self.decode, self.kv_cache, self.weights.output_fp8)?;
        let spark = lead && matches!(self.experts, Some(Experts::Spark { .. }));
        let attention = attention_workspace_geometry(rank, self.ranks(), decode,
            self.weights.layers.iter().all(|layer| layer.split));
        let options = MimoWorkspaceOptions {
            rows: t as u64, waves: if decode { 1 } else { self.prefill_waves() as u64 }, decode, lead, with_head, spark, max_context: self.max_context as u64,
            expert_input: self.expert_input.into(),
            pool_pages: self.pages as u64, kv_cache: self.kv_cache,
            attention, prefill_output: self.prefill_output, native_scratch_bytes: scratch,
            head_workspace_bytes: VOCABULARY_HEAD_WORKSPACE as u64,
        };
        let layout = MimoWorkspaceLayout::new(&self.cfg, options)?;
        let size = |bytes| usize::try_from(bytes).context("MiMo workspace size does not fit this process");
        let shape = if decode { "decode" } else { "prefill" };
        let prefix = format!("mimo/owner-{rank}/{shape}");
        let alloc = |name: &str, bytes: u64| -> Result<Dev<'a>> {
            let _owner = cuteafd_ffi::memory_ledger::owner(&format!("{prefix}.{name}"));
            self.alloc(size(bytes)?, Tag::workspace("mimo/step-workspace"))
        };
        let head_workspace = alloc("head_workspace", layout.head_workspace)?;
        let identity: Vec<i64> = (0..if decode { 1 } else { self.prefill_waves() }).flat_map(|_| 0..t as i64).collect();
        let step_slots = alloc("step_slots", layout.step_slots)?;
        self.library.copy_h2d(step_slots.buffer, bytes_of(&identity))?;
        let slot_count = if decode { 1 } else { self.prefill_waves() };
        let head_stride = head_workspace.buffer.bytes / slot_count;
        let slot_heads = Rc::new(if with_head && matches!(self.weights.head, super::head::MimoHead::Bf16(_)) {
            (0..slot_count).map(|slot| {
                let buffer = head_workspace.view(slot * head_stride, head_stride)?;
                // SAFETY: each handle has disjoint admitted scratch, retained by this workspace.
                Ok(Rc::new(unsafe { self.library.vocabulary_head_rows(buffer.buffer.ptr,
                    h as u32, size(layout.logits_rows)? as u32, self.cfg.vocab_size as u32, crate::shared::target_head::TargetHead::configured().native_mode())? }))
            }).collect::<Result<Vec<_>>>()?
        } else { Vec::new() });
        let x = alloc("x", layout.x)?;
        let wire = alloc("wire", layout.wire)?;
        // SAFETY: for prefill rank 0, each slot owns a disjoint slice of `wire` (FP8 K32)
        // written on `self.stream` before `wave_send` and rewritten only after `wave_land`
        // queues `Landed` (on failure or cancellation, queue pairs quiesce before waits
        // release); `MimoEngine` declares `experts` before `workspace` so links release
        // registrations after streams drain and before `wire` is freed. BF16 `x` requests
        // stay host-staged.
        let slot_wire_planes = if !decode && rank == 0 && wire.buffer.bytes > 256 {
            Rc::new(unsafe { prefill_slot_request_planes(wire.buffer, slot_count, t * (h + h / 32), "wire") })
        } else {
            Rc::new(Vec::new())
        };
        let workspace = Workspace {
            rows: t,
            slot_count,
            decode,
            logits_rows: size(layout.logits_rows)?,
            h: alloc("h", layout.h)?,
            x,
            query: alloc("query", layout.query)?,
            attn: alloc("attn", layout.attn)?,
            delta: alloc("delta", layout.delta)?,
            kv_step: alloc("kv_step", layout.kv_step)?,
            kv_wide: if options.shares_prefill_kv_wide() {
                self.shared_prefill_kv_wide(rank, size(layout.kv_wide)?)?
            } else { Rc::new(alloc("kv_wide", layout.kv_wide)?) },
            step_inputs: alloc("step_inputs", layout.step_inputs)?,
            step_host: RefCell::new(vec![0; t * (8 + 2 * self.cfg.rope_dim * 4)]),
            slots: alloc("slots", layout.slots)?,
            step_slots,
            ring_slots: alloc("ring_slots", layout.ring_slots)?,
            seq_first: alloc("seq_first", layout.seq_first)?,
            page_table: alloc("page_table", layout.page_table)?,
            bms_slots: (layout.bms_slots > 0).then(|| alloc("bms_slots", layout.bms_slots)).transpose()?,
            scratch: alloc("scratch", layout.scratch)?,
            logits: alloc("logits", layout.logits)?,
            router_logits: alloc("router_logits", layout.router_logits)?,
            route_ids: alloc("route_ids", layout.route_ids)?,
            route_weights: alloc("route_weights", layout.route_weights)?,
            wire,
            wire_request: slot_wire_planes.first().and_then(Clone::clone),
            slot_wire_planes,
            zero_plane: {
                let zero = alloc("zero_plane", layout.zero_plane)?;
                self.library.cuda_zero_bytes(zero.buffer, zero.buffer.bytes)?;
                zero
            },
            ids: alloc("ids", layout.ids)?,
            select: alloc("select", layout.select)?,
            head: slot_heads.first().cloned(),
            slot_heads,
            _head_workspace: head_workspace,
        };
        // Allocate every ordered source before this workspace can queue peer waits.
        let table_owner = format!("{prefix}.ordered-tables");
        let table_guard = cuteafd_ffi::memory_ledger::owner(&table_owner);
        for destination in workspace.ordered_tables().into_iter().chain(
            (1..workspace.slot_count).map(|slot| workspace.unit_view(slot, t, h, self.cfg.rope_dim, self.cfg.topk))
                .collect::<Result<Vec<_>>>()?.iter().flat_map(Workspace::ordered_tables)) {
            // SAFETY: admitted workspace storage and its rank stream outlive every upload.
            unsafe { self.library.reserve_h2d_ordered(destination, self.stream_of(rank))?; }
        }
        drop(table_guard);
        let ledger = cuteafd_ffi::memory_ledger::snapshot();
        let pinned = ledger.by_owner(cuteafd_ffi::memory_ledger::Space::Pinned, -1)
            .get(table_owner.as_str()).copied().unwrap_or(0) as u64;
        let planned_pinned = layout.ordered_host_bytes(options.waves)?;
        ensure!(pinned == planned_pinned,
            "MiMo {table_owner}: allocated {pinned} pinned bytes != planned {planned_pinned}");
        let owners = ledger.by_owner(cuteafd_ffi::memory_ledger::Space::Device,
            self.library.cuda_get_device()?);
        for (name, planned) in layout.device_buffers() {
            let owner = if name == "kv_wide" && options.shares_prefill_kv_wide() {
                format!("mimo/owner-{rank}/state.prefill_kv_wide")
            } else { format!("{prefix}.{name}") };
            let actual = owners.get(owner.as_str()).copied().unwrap_or(0) as u64;
            ensure!(actual == planned,
                "MiMo {owner}: allocated {actual} B != planned {planned} B");
        }
        tracing::info!(rank, shape, bytes = layout.device_bytes()?, "MiMo workspace owners: plan == runtime");
        Ok(workspace)
    }

    /// Stage a member's immutable metadata into same-stream, hook-local scratch.
    fn stage_member(&self, rank: usize, w: &Workspace<'_>, tables: &StepTables, rope: &[u8]) -> Result<()> {
        self.on(rank, || {
            ordered_table_upload(self.library, w.step_inputs.buffer, rope, self.stream_of(rank))?;
            for (plane, bytes) in [(&w.slots, bytes_of(&tables.slots)),
                (&w.ring_slots, bytes_of(&tables.ring_slots)), (&w.seq_first, bytes_of(&tables.seq_first)),
                (&w.page_table, bytes_of(&tables.page_table))].into_iter().chain(bms_slots(w, tables)) {
                ensure!(bytes.len() <= plane.buffer.bytes, "MiMo member metadata exceeds storage");
                ordered_table_upload(self.library, plane.buffer, bytes, self.stream_of(rank))?;
            }
            Ok(())
        })
    }

    fn put_step_inputs(&self, rank: usize, w: &Workspace<'_>, positions: &[i64]) -> Result<()> {
        let mut bytes = w.step_host.borrow_mut();
        self.rope.fill(positions, w.rows, self.max_context, &mut bytes)?;
        // SAFETY: workspace and stream belong to this rank; all readers follow
        // this upload on that stream, outside capture. FFI retains pinned staging.
        ordered_table_upload(self.library, w.step_inputs.buffer, &bytes, self.stream_of(rank))
    }

    /// Uploads a step table in order on the stream of the rank that owns `dev`
    /// (callers run under [`Self::on`]), after that stream's earlier readers.
    fn put<T: Copy>(&self, dev: &Dev<'_>, values: &[T]) -> Result<()> {
        let bytes = bytes_of(values);
        ensure!(bytes.len() <= dev.buffer.bytes, "table exceeds its buffer");
        let rank = usize::from(self.peer.as_ref().is_some_and(|peer| peer.device == dev.buffer.device_id));
        // SAFETY: every reader of a rank's step tables (its kernels, graph replays and
        // the media injection) runs on that rank's stream, outside capture; the ordered
        // copy keeps its pinned source until the stream reaches it.
        unsafe { self.library.copy_h2d_ordered(dev.buffer, bytes, self.stream_of(rank)) }
    }

    fn download(&self, buffer: cuteafd_ffi::CuteafdDeviceBuffer, bytes: usize) -> Result<Vec<u8>> {
        // SAFETY: the engine owns this stream.
        unsafe { self.library.cuda_stream_synchronize(self.stream)? };
        let mut out = vec![0u8; bytes];
        self.stream_owner.copy_d2h(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..buffer })?;
        Ok(out)
    }

    fn inject_media(&self, w: &Workspace<'_>, tables: &StepTables,
        media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<()> {
        let Some(media) = media else { return Ok(()); };
        let start = tables.positions.first().copied().context("media prefill positions")? as usize;
        let mut chunk = cuteafd_engine::media::MediaChunk::default();
        media.write_chunk(start, start + tables.positions.len(), &mut chunk)?;
        if chunk.indices.is_empty() { return Ok(()); }
        // Reuse norm scratch and a table only before their consumers. The FFI adapter
        // drains the injection before restoring seq_first; no new device allocations.
        self.library.embedding_injection()?.inject_host(&chunk.features, &chunk.indices,
            w.x.buffer, w.seq_first.buffer, w.h.buffer, tables.positions.len(), self.cfg.hidden, 1, self.stream)?;
        self.put(&w.seq_first, &tables.seq_first)
    }

    /// Prefills a sequence from its length through every resident layer and
    /// returns the last row's logits when all layers are resident, with teacher forcing: after layer `l`, `forced(l)` (when it
    /// returns rows) replaces the residual before layer `l + 1`, so each
    /// layer's comparison measures that layer alone. `all_logits` returns
    /// every row's logits instead of the last row's.
    pub fn prefill_forced(&self, placement: &mut MimoPlacement, tokens: &[u32], all_logits: bool,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>) -> Result<Option<Vec<f32>>> {
        self.prefill_device(placement, tokens, all_logits, on_layer, forced)?
            .map(|logits| logits.to_host(self.library)).transpose()
    }

    /// [`Self::prefill_forced`] leaving the logits on the device.
    pub fn prefill_device(&self, placement: &mut MimoPlacement, tokens: &[u32], all_logits: bool,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>) -> Result<Option<DeviceLogits>> {
        self.prefill_media_device(placement, tokens, all_logits, on_layer, forced, None)
    }

    pub fn prefill_media_device(&self, placement: &mut MimoPlacement, tokens: &[u32], all_logits: bool,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, media: Option<&cuteafd_engine::media::RequestMedia>)
        -> Result<Option<DeviceLogits>> {
        ensure!(!all_logits || tokens.len() <= 64 && self.prefill_output == MimoPrefillOutput::AllRows,
            "multi-row MiMo prefill requires a row consumer beyond the bounded head");
        let (t, start) = (tokens.len(), placement.len);
        ensure!(t > 0 && t <= self.prefill_capacity() && start + t <= self.max_context,
            "prefill of {t} rows at {start}");
        let logits = if on_layer.is_some() || forced.is_some() {
            ensure!(t <= self.prefill_rows, "teacher-forced prefill is one unit");
            let mut tables = placement.prefill_tables(t, self.max_context)?;
            self.bms_prefill_tables(&mut tables, placement, start..start + t, start + t)?;
            self.step(&tables, tokens, if all_logits { t } else { 1 }, on_layer, forced, media, Some(placement.ring))?
        } else {
            self.step_units(placement, tokens, all_logits, media)?
        };
        placement.len += t;
        Ok(logits)
    }

    /// Score the ordinary serving span without retaining an all-call logits plane.
    pub fn prefill_streamed_scoring(&self, placement: &mut MimoPlacement, tokens: &[u32],
        media: &cuteafd_engine::media::RequestMedia, scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        let (t, start) = (tokens.len(), placement.len);
        ensure!(t > 0 && t <= self.prefill_capacity() && start + t <= self.max_context,
            "prefill of {t} rows at {start}");
        self.step_units_with(placement, tokens, false, Some(media), Some(scoring))?;
        placement.len += t;
        Ok((self.weights.layers.len() == self.cfg.layers).then_some(crate::shared::probe::ScoreLogits::Recorded))
    }

    /// Preserve hook-driven single-unit execution for golden and resume diagnostics.
    pub fn prefill_consumer(&self, placement: &mut MimoPlacement, tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        if on_layer.is_none() && forced.is_none() {
            let (t, start) = (tokens.len(), placement.len);
            ensure!(t > 0 && t <= self.prefill_capacity() && start + t <= self.max_context,
                "prefill of {t} rows at {start}");
            self.step_units_with(placement, tokens, false, None, Some(scoring))?;
            placement.len += t;
            return Ok((self.weights.layers.len() == self.cfg.layers)
                .then_some(crate::shared::probe::ScoreLogits::Recorded));
        }
        let (t, start) = (tokens.len(), placement.len);
        ensure!(t > 0 && t <= self.prefill_rows && start + t <= self.max_context,
            "teacher-forced prefill is one unit");
        let mut tables = placement.prefill_tables(t, self.max_context)?;
        self.bms_prefill_tables(&mut tables, placement, start..start + t, start + t)?;
        // step owns its submission guard: keep its pure preflight outside the
        // later diagnostic head's guard rather than nesting the submissions.
        let output = self.step(&tables, tokens, 1, on_layer, forced, None, Some(placement.ring))?;
        self.submit(|| {
            if output.is_some() {
                let workspace = self.workspace.borrow();
                self.record_head(workspace.as_ref().context("MiMo scoring workspace")?, t, 0, scoring)?;
            }
            placement.len += t;
            Ok(output.map(|_| crate::shared::probe::ScoreLogits::Recorded))
        })
    }

    /// A continuous span reuses unit slots without draining at a wave boundary.
    pub fn prefill_capacity(&self) -> usize { self.prefill_span_rows }

    /// The boot decode/verify row capacity (64 or 128, [`MimoDecodeCapacity`]): the scheduler's
    /// per-step row budget and every decode-shaped extent.
    pub fn decode_rows(&self) -> usize { self.decode.rows() }

    /// The logical per-step row budget the scheduler plans drafts and verify rows within.
    pub fn decode_budget(&self) -> usize { self.decode_budget }

    /// Records the resolved `DECODE_ROWS` budget; it never exceeds the boot capacity.
    pub fn set_decode_budget(&mut self, rows: usize) -> Result<()> {
        ensure!((1..=self.decode_rows()).contains(&rows),
            "MiMo DECODE_ROWS={rows} exceeds the {}-row decode capacity ({})", self.decode_rows(), self.decode.program_cap());
        self.decode_budget = rows;
        Ok(())
    }

    fn prefill_waves(&self) -> usize { self.prefill_unit_waves }

    /// Allocate the diagnostic head before requests can be admitted.
    pub fn prepare_scoring_prefill(&self) -> Result<()> {
        if self.workspace.borrow().is_none() {
            *self.workspace.borrow_mut() = Some(self.workspace(0, self.prefill_rows, false)?);
        }
        if let Some(peer) = &self.peer {
            if peer.workspace.borrow().is_none() {
                *peer.workspace.borrow_mut() = Some(self.workspace(1, self.prefill_rows, false)?);
            }
        }
        Ok(())
    }

    fn step_units(&self, placement: &MimoPlacement, tokens: &[u32], all_logits: bool,
        media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<Option<DeviceLogits>> {
        self.step_units_with(placement, tokens, all_logits, media, None)
    }

    fn step_units_with(&self, placement: &MimoPlacement, tokens: &[u32], all_logits: bool,
        media: Option<&cuteafd_engine::media::RequestMedia>, scoring: Option<crate::shared::probe::ScoringRows<'_>>)
        -> Result<Option<DeviceLogits>> {
        use crate::shared::prefill_pipeline::{sequence_units, run_prefill_units};
        let waves = self.prefill_waves();
        // BMS pages: units end on page boundaries and a mid-page resume first finishes its page.
        let units = match &self.bms {
            Some(_) => super::bms::call_units(placement.len, tokens.len(), self.prefill_rows, waves, self.weights.layers.len())?,
            None => sequence_units(tokens.len(), self.prefill_rows, waves, self.weights.layers.len())?,
        };
        let tables = units.iter().map(|unit| {
            let mut at = placement.clone();
            at.len += unit.rows.start;
            let mut tables = at.prefill_tables(unit.rows.len(), self.max_context)?;
            self.bms_prefill_tables(&mut tables, placement, at.len..at.len + unit.rows.len(), placement.len + tokens.len())?;
            Ok(tables)
        }).collect::<Result<Vec<_>>>()?;
        // All units' plans are known at the call boundary. Validate both ranks
        // before any rank issues work, not at a later wave's Begin or layer hook.
        let planned = self.bms.as_ref().map(|bms| {
            let lists = tables.iter().map(|table| &table.seals).collect::<Vec<_>>();
            Ok::<_, anyhow::Error>((bms, bms.plan_prefill(tokens.len(), &[placement.ring], &lists)?))
        }).transpose()?;
        // Planning refusal is request-local: only start the terminal guard
        // once every host table and rank plan has been accepted.
        self.submit(|| {
            self.graph_cycle_prefill();
            self.prepare_scoring_prefill()?;
            let owned = self.workspace.borrow();
            let base = owned.as_ref().context("prefill workspace")?;
            let peer_owned = self.peer.as_ref().map(|p| p.workspace.borrow());
            let peer_base = peer_owned.as_ref().and_then(|p| p.as_ref());
            let work = units.iter().map(|unit| base.unit_view(unit.slot, self.prefill_rows, self.cfg.hidden,
                self.cfg.rope_dim, self.cfg.topk)).collect::<Result<Vec<_>>>()?;
            let peer_work = peer_base.map(|base| units.iter().map(|unit| base.unit_view(unit.slot,
                self.prefill_rows, self.cfg.hidden, self.cfg.rope_dim, self.cfg.topk)).collect::<Result<Vec<_>>>()).transpose()?;
            let prepared = planned.map(|(bms, plan)| bms.issue(plan)).transpose()?;
            self.prepare_tp2_route_step(&units.iter().map(|u| u.rows.len()).collect::<Vec<_>>())?;
            let mut hooks = UnitHooks { engine: self, tokens, tables: &tables, work: &work,
                peer_work: peer_work.as_deref(), media, all_logits, scoring, output: base, last: units.len() - 1, packed: None, prepared: prepared.as_ref(),
            };
            let result = run_prefill_units(&mut hooks, &units, waves);
            self.unit_index.set(None);
            result?;
            self.finish_tp2_route_step()?;
            self.graph_prefill_end()?;
            drop(hooks);
            if let Some(prepared) = prepared { prepared.finish()?; }
            Ok((self.weights.layers.len() == self.cfg.layers).then(|| self.device_logits(base,
                if all_logits { tokens.len() } else { 1 }, false)))
        })
    }

    fn packed_program_inventory(&self) -> Vec<(String, crate::shared::prefill_packing::ProgramRows)> {
        use crate::shared::prefill_packing::ProgramRows::*;
        let mut inventory = Vec::new();
        let mut add = |name: String, split, role| {
            let item = (self.program_name(&name, split), role);
            if !inventory.contains(&item) { inventory.push(item); }
        };
        // Norms/router/wire quant always use full-width exports on both ranks.
        add("mimo_norm".into(), false, PackedRows);
        if self.peer.is_some() { add("mimo_norm_head_split".into(), false, PackedRows); }
        for layers in std::iter::once(&self.weights.layers)
            .chain(self.peer.as_ref().map(|p| &p.layers)) {
            for layer in layers {
                // Projection and KV writer run within packed_attention's member loop.
                let k = kind(layer.attention);
                let kv = self.kv_cache.record_layout(layer.attention).program_tag();
                add(format!("mimo_{k}_qkv_projection_m4096"), layer.split, SequenceLocal);
                add(format!("mimo_{k}_qkv_post{kv}"), layer.split, SequenceLocal);
                add(format!("mimo_{k}_attention{kv}_prefill_m4096"), layer.split, SequenceLocal);
                add(format!("mimo_o{}_m4096", if layer.has("w_o_fp8") { "_w8" } else { "" }), layer.split, SequenceLocal);
                if layer.dense { add("mimo_ffn_m4096".into(), layer.split, PackedRows); }
                else {
                    add("mimo_router_scores".into(), false, SequenceLocal);
                    if !self.expert_bf16_input(false) { add("mimo_expert_input_quant".into(), false, SequenceLocal); }
                }
            }
        }
        inventory
    }

    pub fn configure_packing(&self, mode: crate::shared::prefill_packing::PackingMode) -> Result<()> {
        use crate::shared::prefill_packing::{log_mode, PackingMode};
        if mode == PackingMode::Unrestricted { self.packed_row_cap.set(None); return Ok(()); }
        let inventory = self.packed_program_inventory();
        let mut cap = crate::shared::prefill_packing::coordinator_row_cap(self.programs,
            inventory.iter().map(|(name, role)| (name.as_str(), *role)), self.prefill_rows)?;
        if let Some(local) = &self.rtx_local { cap = cap.min(local.packed_row_cap(true, cap)?); }
        if let Some(tp2) = &self.tp2 {
            for rank in &tp2.ranks { cap = cap.min(rank.borrow().packed_row_cap(cap)?); }
        }
        let remote_layers = self.weights.layers.iter().enumerate().any(|(i, layer)|
            !layer.dense && !self.tp2_layer(i) && !self.rtx_local_layer(i));
        if remote_layers {
            match &self.experts {
                Some(Experts::Local(local)) => cap = cap.min(local.packed_row_cap(!local.wire_input(), cap)?),
                Some(Experts::Streamed { experts, .. }) => {
                    let local = experts.borrow();
                    cap = cap.min(local.packed_row_cap(!local.wire_input(), cap)?);
                },
                Some(Experts::Spark { prefill, .. }) => {
                    let reports = prefill.borrow().installed_grouping()?;
                    for (i, layer) in self.weights.layers.iter().enumerate() {
                        if layer.dense || self.tp2_layer(i) || self.rtx_local_layer(i) { continue; }
                        let mut found = false;
                        for report in &reports {
                            if report.layers().iter().any(|range| (range.first as usize..range.end as usize).contains(&i)) {
                                cap = cap.min(report.packed_row_cap(self.expert_input.bf16(false)));
                                found = true;
                            }
                        }
                        if !found { cap = 0; }
                    }
                }
                Some(Experts::Skip) => {},
                None => cap = 0,
            }
        }
        self.packed_row_cap.set(Some(cap));
        log_mode(mode, cap);
        Ok(())
    }

    pub fn packed_limits(&self) -> crate::shared::prefill_packing::Limits {
        crate::shared::prefill_packing::Limits { rows: self.packed_row_cap.get().unwrap_or(self.prefill_rows), chunk_rows: self.prefill_rows,
            max_context: self.max_context, taps: self.drafter.as_ref().map(|_| super::dflash::TAP_ROWS) }
    }

    /// One admitted packed unit on the ordinary executor, with sequence-local attention.
    /// Logits are consumed before the shared head scratch is reused for the next member.
    pub fn prefill_packed(&self, sequences: &mut [(&mut MimoPlacement, &[u32])],
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
        -> Result<(Vec<crate::shared::prefill_packing::Segment>, Vec<Result<()>>)> {
        use crate::shared::prefill_pipeline::{Unit, UnitSegment, run_prefill_units};
        ensure!(self.weights.layers.len() == self.cfg.layers, "packed prefill requires every layer");
        let _program_inventory = self.packed_programs.enter(|| self.packed_program_inventory())?;
        let chunks = sequences.iter().map(|(p, tokens)| (p.len, tokens.len())).collect::<Vec<_>>();
        // Over BMS pages each member is one unit of the launch: refuse an illegal one before the
        // submission, whose failure would latch the engine.
        ensure!(self.bms.is_none() || crate::shared::bms_seal::packable(&chunks),
            "MiMo packed BMS members {chunks:?} are not each one legal BMS unit");
        let segments = crate::shared::prefill_packing::plan(&chunks, &self.packed_limits())?;
        // The immutable CPU member plan (including RoPE and seal bounds) must
        // be accepted before entering the terminal submission guard. Device
        // workspace views are attached only once that guard begins.
        let mut members = sequences.iter().zip(&segments).map(|((p, tokens), &segment)| {
            // Each member is its own prefill call, launched on its own: one BMS unit.
            let mut tables = p.prefill_tables(tokens.len(), self.max_context)?;
            self.bms_prefill_tables(&mut tables, p, p.len..p.len + tokens.len(), p.len + tokens.len())?;
            let mut rope = vec![0; self.prefill_rows * (8 + 2 * self.cfg.rope_dim * 4)];
            self.rope.fill(&tables.positions, self.prefill_rows, self.max_context, &mut rope)?;
            Ok(PackedMember { segment, tables, views: Vec::new(), rope })
        }).collect::<Result<Vec<_>>>()?;
        validate_packed_members(&members, &chunks)?;
        let tokens = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect::<Vec<_>>();
        // Begin's upload is harmless; each attention segment replaces it on its consumer stream.
        let tables = [members[0].tables.clone()];
        let units = [Unit { index: 0, sequence: 0, rows: 0..tokens.len(), layers: 0..self.cfg.layers,
            slot: 0, barrier: false, segments: segments.iter().enumerate().map(|(sequence, s)| UnitSegment {
                sequence, rows: s.first..s.end_row(), tokens: s.start..s.start + s.rows,
                prompt_end: false, snapshot: false, head: true }).collect() }];
        let planned = self.bms.as_ref().map(|bms| {
            let lists = members.iter().map(|member| &member.tables.seals).collect::<Vec<_>>();
            let slots = sequences.iter().map(|(placement, _)| placement.ring).collect::<Vec<_>>();
            Ok::<_, anyhow::Error>((bms, bms.plan_prefill(tokens.len(), &slots, &lists)?))
        }).transpose()?;
        self.submit(|| {
            self.graph_cycle_prefill();
            self.prepare_scoring_prefill()?;
            let owned = self.workspace.borrow();
            let base = owned.as_ref().context("prefill workspace")?;
            let peer_owned = self.peer.as_ref().map(|p| p.workspace.borrow());
            let work = [base.unit_view(0, self.prefill_rows, self.cfg.hidden, self.cfg.rope_dim, self.cfg.topk)?];
            let peer_work = peer_owned.as_ref().and_then(|p| p.as_ref()).map(|base|
                base.unit_view(0, self.prefill_rows, self.cfg.hidden, self.cfg.rope_dim, self.cfg.topk).map(|w| [w])).transpose()?;
            for member in &mut members {
                let segment = member.segment;
                member.views = std::iter::once(&work[0]).chain(peer_work.as_ref().map(|w| &w[0]))
                    .map(|w| w.member_view(segment.first, segment.rows, self.cfg.hidden, self.cfg.topk))
                    .collect::<Result<Vec<_>>>()?;
            }
            let prepared = planned.map(|(bms, plan)| bms.issue(plan)).transpose()?;
            self.prepare_tp2_route_step(&[tokens.len()])?;
            let mut hooks = UnitHooks { engine: self, tokens: &tokens, tables: &tables, work: &work,
                peer_work: peer_work.as_ref().map(|w| &w[..]), media: None, all_logits: false,
                scoring: None, output: base, last: 0, packed: Some(&members), prepared: prepared.as_ref() };
            let result = run_prefill_units(&mut hooks, &units, self.prefill_waves());
            self.unit_index.set(None);
            result?;
            self.finish_tp2_route_step()?;
            self.graph_prefill_end()?;
            // Every rank's attention, FFN and route producer has been issued.
            // The following heads/callbacks consume result rows, not seal banks.
            drop(hooks);
            if let Some(prepared) = prepared { prepared.finish()?; }
            for (placement, tokens) in sequences.iter_mut() { placement.len += tokens.len(); }
            let outcomes = crate::shared::prefill_packing::finish_members(sequences.len(), |i| {
                self.launch_head(&work[0], segments[i].end_row(), 1, false)?;
                Ok(self.device_logits(&work[0], 1, false))
            }, on_logits)?;
            Ok((segments, outcomes))
        })
    }

    /// Appends each sequence's tokens (one for decode, several for a
    /// speculative verify) at its length in one decode-shaped step; returns
    /// every row's logits. A caller that rejects a suffix sets `len` back:
    /// the 256-slot rings keep every key a later step can still need.
    pub fn verify(&self, sequences: &mut [(&mut MimoPlacement, usize)], tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<Vec<f32>>> {
        self.verify_device(sequences, tokens, on_layer)?.map(|logits| logits.to_host(self.library)).transpose()
    }

    /// [`Self::verify`] leaving every row's logits on the device.
    pub fn verify_device(&self, sequences: &mut [(&mut MimoPlacement, usize)], tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<DeviceLogits>> {
        self.verify_media_device(sequences, tokens, on_layer, None)
    }

    /// A single-sequence diagnostic step may contain teacher-forced image rows.
    pub fn verify_media_device(&self, sequences: &mut [(&mut MimoPlacement, usize)], tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<Option<DeviceLogits>> {
        // Bucketed text scoring passes a media descriptor even for a text-only
        // prompt: score through the bucketed graphs, as serving does. Exact-row
        // keeps dev's path.
        let media = media.filter(|request| !self.bucketed || !request.spans().is_empty());
        ensure!(media.is_none() || sequences.len() == 1, "media verification requires one sequence");
        let rows: usize = sequences.iter().map(|(_, n)| n).sum();
        ensure!(rows > 0 && rows <= self.decode_rows() && tokens.len() == rows, "decode step of {rows} rows");
        // With graphs one stride for every step (they bake it in): the pages of a full context.
        let floor = if self.decode_graphs { self.decode_stride() } else { 1 };
        let stride = sequences.iter().map(|(p, _)| p.pages.len()).max().unwrap_or(1).max(floor);
        let members: Vec<_> = sequences.iter().map(|(placement, count)| (&**placement, *count)).collect();
        let tables = verify_tables(&members, stride, self.max_context, self.bms.is_some())?;
        let logits = self.step(&tables, tokens, rows, on_layer, None, media, None)?;
        for (placement, count) in sequences.iter_mut() {
            placement.len += *count;
        }
        Ok(logits)
    }

    fn step(&self, tables: &StepTables, tokens: &[u32], logit_rows: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, media: Option<&cuteafd_engine::media::RequestMedia>,
        prefill_slot: Option<i32>) -> Result<Option<DeviceLogits>> {
        let planned = if let (Some(bms), false) = (&self.bms, tables.decode) {
            let slot = prefill_slot.context("MiMo BMS prefill has no admitted member slot")?;
            Some((bms, bms.plan_prefill(tokens.len(), &[slot], &[&tables.seals])?))
        } else { None };
        self.graph_cycle(tables);
        self.submit(|| {
            let prepared = planned.map(|(bms, plan)| bms.issue(plan)).transpose()?;
            self.graph_begin()?;
            let result = (|| {
                self.prepare_tp2_route_step(&[tokens.len()])?;
                let result = self.step_inner(tables, tokens, logit_rows, on_layer, forced, media, prepared.as_ref())?;
                self.finish_tp2_route_step()?;
                Ok(result)
            })();
            match result {
                Ok(result) => {
                    // step_inner and finish_tp2_route_step completed host issue;
                    // graph bookkeeping no longer needs the prepared lists.
                    if let Some(prepared) = prepared { prepared.finish()?; }
                    self.graph_end_of_step()?;
                    Ok(result)
                }
                Err(error) => { self.graph_abandon(); Err(error) }
            }
        })
    }

    fn step_inner(&self, tables: &StepTables, tokens: &[u32], logit_rows: usize,
        mut on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, media: Option<&cuteafd_engine::media::RequestMedia>,
        prepared: Option<&PreparedScope<'_, '_>>) -> Result<Option<DeviceLogits>> {
        let (h, t) = (self.cfg.hidden, tables.positions.len());
        let (cell, capacity) = if tables.decode { (&self.decode_workspace, self.decode_rows()) } else { (&self.workspace, self.prefill_rows) };
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(self.workspace(0, capacity, tables.decode)?);
        }
        let workspace = cell.borrow();
        let w = workspace.as_ref().context("workspace")?;
        ensure!(t <= w.rows && logit_rows <= t && logit_rows <= w.logits_rows && tokens.len() == t,
            "step exceeds the admitted workspace or logits rows");
        // The head split's second GPU: its workspace of the same shape.
        let peer_workspace = match &self.peer {
            Some(peer) => {
                let cell = if tables.decode { &peer.decode_workspace } else { &peer.workspace };
                if cell.borrow().is_none() {
                    *cell.borrow_mut() = Some(self.workspace(1, capacity, tables.decode)?);
                }
                Some((peer, cell.borrow()))
            }
            None => None,
        };
        let split = match &peer_workspace {
            Some((peer, ws)) => Some((*peer, ws.as_ref().context("peer workspace")?)),
            None => None,
        };
        let graphed = tables.decode && self.decode_graphs && on_layer.is_none() && forced.is_none()
            && media.is_none() && self.graphable();
        let padded = (graphed && self.bucketed && t != self.graph_rows(t))
            .then(|| tables.pad_to(self.graph_rows(t))).transpose()?;
        let upload = padded.as_ref().unwrap_or(tables);
        // The tables and ids go up in order on each rank's stream, behind the
        // previous step's readers, so no host wait precedes the step.
        for (rank, w) in std::iter::once(w).chain(split.map(|(_, w1)| w1)).enumerate() {
            self.on(rank, || {
                self.put_step_inputs(rank, w, &upload.positions)?;
                self.put(&w.slots, &upload.slots)?;
                self.put(&w.ring_slots, &upload.ring_slots)?;
                self.put(&w.seq_first, &upload.seq_first)?;
                if let Some((plane, _)) = bms_slots(w, upload) { self.put(plane, &upload.bms_slots)?; }
                self.put(&w.page_table, &upload.page_table)?;
                if graphed && self.bucketed { self.put_step_ids(w, tokens, tables)?; }
                Ok(())
            })?;
        }
        if graphed {
            // The exact and bucketed paths both return live logits and selection status.
            let gather = self.embedding.device_gather();
            if gather {
                self.embedding.check(tokens)?;
                if !self.bucketed { self.put(&w.ids, tokens)?; }
            } else {
                self.embedding.embed(tokens, w.ids.buffer, 1, w.h.buffer, self.stream)?;
            }
            let head = logit_rows == t;
            self.decode_layers(w, split.map(|(_, w1)| w1), tables, t, gather, head)?;
            if let Some(mtp) = &self.mtp {
                self.mtp_tap(mtp, w, tables)?;
            }
            if !head {
                self.launch_head(w, t, logit_rows, true)?;
            }
            return Ok(Some(self.device_logits(w, logit_rows, head)));
        }
        self.embedding.embed(tokens, w.ids.buffer, 1, w.h.buffer, self.stream)?;
        self.inject_media(w, tables, media)?;
        let rows = Scalar::I32(t as i32);
        let cap = if tables.decode { self.decode.program_cap() } else { "m4096" };
        let layers = &self.weights.layers;
        let bytes = t * h * 2;
        // Rank 1 needs nothing from the host once queued (every input is a push from
        // rank 0), so without teacher forcing (which rewrites its rows from the host
        // mid-step) its next layer is queued before rank 0 blocks in the Spark exchange:
        // once rank 0 forwards the routed sum, rank 1 runs on without waiting for the
        // host to queue its work. Not with BMS seals ([`peer_runs_ahead`]).
        let ahead = peer_runs_ahead(forced.is_some(), tables);
        if let Some((_, w1)) = split {
            // The embedded rows to the second GPU's residual stream.
            self.exchange()?.push_to(0, DIRECT, w.h.buffer.ptr, w1.h.buffer.ptr, bytes)?;
            self.peer_layer(0, w1, rows, cap, tables, bytes, prepared.map(|scope| (scope, 0)))?;
        }
        self.norm(w, layers[0].ptr("input_norm")?, 0, rows)?;
        for (index, layer) in layers.iter().enumerate() {
            let last = index + 1 == layers.len();
            if let (Some((_, w1)), false, true) = (split, ahead, index > 0) {
                self.peer_layer(index, w1, rows, cap, tables, bytes, prepared.map(|scope| (scope, 0)))?;
            }
            // h += attention; x = post_attention_layernorm(h); under a head split both
            // GPUs add both partials in the same order (identical residual streams).
            self.attention_on(0, w, self.kv[index].buffer.ptr, layer, rows, cap, tables, prepared.map(|scope| (scope, 0)))?;
            let (attended, ffn) = (slot(index, false, tables.decode), slot(index, true, tables.decode));
            if split.is_some() {
                self.push(0, attended, w.delta.buffer.ptr, bytes)?;
                self.wait(0, attended)?;
                self.norm_on(0, w, layer.ptr("post_norm")?, 2, rows, self.recv(0, attended))?;
                if let (Some((_, w1)), true, false) = (split, ahead, last) {
                    self.peer_layer(index + 1, w1, rows, cap, tables, bytes, prepared.map(|scope| (scope, 0)))?;
                }
            } else {
                self.norm(w, layer.ptr("post_norm")?, 1, rows)?;
            }
            // How the next norm takes the FFN output: one delta, or this GPU's partial plus the other's.
            let mut deltas = 1;
            if layer.dense {
                self.dense_ffn(0, w, layer, rows, cap, tables.decode)?;
                if split.is_some() {
                    self.push(0, ffn, w.delta.buffer.ptr, bytes)?;
                    self.wait(0, ffn)?;
                    deltas = 2;
                }
            } else {
                // The routed experts' sum also goes to the second GPU (not after the last layer).
                let forward = (split.is_some() && !last).then_some(ffn);
                self.moe(w, index, layer, t, tables.decode, forward)?;
                if self.tp2_layer(index) { self.tp2_post(0, index, 0, w, t)?; }
            }
            // h += ffn; x = next input_layernorm(h) (or the final norm).
            let weight = match layers.get(index + 1) {
                Some(next) => next.ptr("input_norm")?,
                None => self.weights.norm.buffer.ptr,
            };
            let second = if deltas == 2 { self.recv(0, ffn) } else { w.delta.buffer.ptr };
            self.norm_on(0, w, weight, deltas, rows, second)?;
            if let Some(drafter) = &self.drafter {
                // The step's last TAP_ROWS rows (a prefill's tail holds every
                // context row later drafts can see).
                let n = t.min(super::dflash::TAP_ROWS);
                drafter.tap(index, w.h.buffer.ptr, t - n, n)?;
            }
            if let (Some(mtp), true) = (&self.mtp, index + 1 == self.cfg.layers) {
                self.mtp_tap(mtp, w, tables)?;
            }
            if let Some(on_layer) = on_layer.as_mut() {
                on_layer(index, &self.download(w.h.buffer, t * h * 2)?)?;
            }
            if let Some(rows_forced) = forced.and_then(|f| f(index)) {
                ensure!(rows_forced.len() == t * h * 2, "teacher-forced rows of the wrong size");
                self.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows_forced.len(), ..w.h.buffer },
                    &rows_forced)?;
                self.norm(w, weight, 0, rows)?;
                if let (Some((peer, w1)), false) = (split, last) {
                    // SAFETY: the engine owns the peer stream (queued only through this layer:
                    // `ahead` is off); drained before the synchronous copy.
                    unsafe { self.library.cuda_stream_synchronize(peer.stream)? };
                    self.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows_forced.len(), ..w1.h.buffer },
                        &rows_forced)?;
                    self.norm_on(1, w1, peer.layers[index + 1].ptr("input_norm")?, 0, rows, w1.delta.buffer.ptr)?;
                }
            }
            crate::shared::console::layer_mark(index);
        }
        if layers.len() < self.cfg.layers {
            // SAFETY: the engine owns this stream.
            unsafe { self.library.cuda_stream_synchronize(self.stream)? };
            return Ok(None);
        }
        self.launch_head(w, t, logit_rows, tables.decode)?;
        Ok(Some(self.device_logits(w, logit_rows, false)))
    }

    /// Logits of the last `n` of `t` final-norm rows, always through the
    /// immutable head representation. FP8 partitions rows into16-row launches.
    fn launch_head(&self, w: &Workspace<'_>, t: usize, n: usize, _decode: bool) -> Result<()> {
        ensure!(n <= t && n <= w.logits_rows, "head exceeds admitted logits rows");
        let x = Self::region(&w.x, (t - n) *self.cfg.hidden *2, n *self.cfg.hidden *2);
        self.head().launch(w.head.as_deref(), x, w.logits.buffer, n, self.stream)
    }

    fn record_head(&self, w: &Workspace<'_>, rows: usize, offset: usize,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<()> {
        // Prefill scoring keeps the bounded 64-row scoring owner at every decode capacity.
        for span in crate::shared::probe::head_spans(rows, w.logits_rows.min(DECODE_ROWS))? {
            self.launch_head(w, span.end, span.len(), false)?;
            scoring.record(self.library, offset + span.start, &self.device_logits(w, span.len(), false))?;
        }
        Ok(())
    }

    /// `bytes` at `offset` inside `dev`.
    fn region(dev: &Dev<'_>, offset: usize, bytes: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        debug_assert!(offset + bytes <= dev.buffer.bytes);
        cuteafd_ffi::CuteafdDeviceBuffer {
            // SAFETY: callers pass offsets inside the buffer.
            ptr: unsafe { dev.buffer.ptr.cast::<u8>().add(offset) }.cast(),
            bytes,
            ..dev.buffer
        }
    }

    /// Greedy tokens of the first `rows` logits rows into `select` (U32 ids, then U32 statuses).
    fn select_greedy(&self, w: &Workspace<'_>, rows: usize) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        // SAFETY: the logits rows and the select buffer are live buffers of these shapes.
        unsafe {
            self.library.cuda_logits_greedy_f32_async(w.logits.buffer.ptr, rows, vocab, vocab, w.select.buffer.ptr,
                std::ptr::null_mut(), Self::region(&w.select, rows * 4, rows * 4).ptr, self.stream)
        }
    }

    /// The first `rows` logits rows as device logits (`greedy`: with their selection
    /// from [`Self::select_greedy`]).
    fn device_logits(&self, w: &Workspace<'_>, rows: usize, greedy: bool) -> DeviceLogits {
        let vocab = self.cfg.vocab_size;
        DeviceLogits { ptr: w.logits.buffer.ptr, rows, vocab, stride: vocab, stream: self.stream,
            greedy: greedy.then(|| (w.select.buffer.ptr.cast_const(), Self::region(&w.select, rows * 4, rows * 4).ptr
                .cast_const()).into()) }
    }

    /// Pages of a full context: the page-table stride of every decode step (constant,
    /// so the captured segments serve every sequence length).
    fn decode_stride(&self) -> usize {
        self.max_context.div_ceil(PAGE_ROWS).min(self.pages).max(1)
    }

    /// Decode steps can replay captured segments: every layer resident, and routed
    /// experts for the MoE layers.
    fn graphable(&self) -> bool {
        self.weights.layers.len() == self.cfg.layers
            && self.weights.layers.iter().enumerate().all(|(index, layer)|
                layer.dense || self.tp2_layer(index) || self.rtx_local_layer(index) || self.experts.is_some())
    }

    /// What decode segment `index` (0..=layers) starts from: the embedded rows, or
    /// layer `index - 1`'s FFN output.
    fn previous(&self, index: usize) -> Previous {
        let Some(before) = index.checked_sub(1) else { return Previous::First };
        if self.weights.layers[before].dense { return Previous::Dense; }
        if self.tp2_layer(before) { return Previous::Tp2; }
        if self.rtx_local_layer(before) { return Previous::Delta; }
        match &self.experts {
            Some(Experts::Spark { decode: transport, .. }) => Previous::Planes(transport.borrow().world_size()),
            _ => Previous::Delta,
        }
    }

    /// Decode layers as captured graph segments, one per layer plus a tail: segment
    /// `i` holds layer `i - 1`'s FFN epilogue (the Spark partials' reduce, under a
    /// head split the FFN exchange) with layer `i`'s input norm, then layer `i`'s
    /// attention, post-attention norm, and its dense MLP or the MoE front (router,
    /// top-k, wire rows); the tail ends in the final norm, the LM head and the greedy
    /// selection. The routed experts run between segments: the host-driven Spark
    /// exchange (routes and rows down, the request out, partials into the intake
    /// planes), or this GPU's experts. A device-driven exchange that needs no host
    /// between segments can capture the same segments back to back as one graph.
    ///
    /// Under a head split each segment exchanges with rank 1's segment of the same
    /// layer (captured on rank 1's stream); rank 1's next segment is queued before
    /// the host waits in this layer's exchange.
    ///
    /// Startup prewarm uses the same launches and expert exchanges as serving.
    /// Every peer producer must be queued before the completed-step drain.
    #[allow(clippy::too_many_arguments)]
    fn decode_layers(&self, w: &Workspace<'_>, w1: Option<&Workspace<'_>>, tables: &StepTables, t: usize,
        gather: bool, head: bool) -> Result<()> {
        let layers = &self.weights.layers;
        // Classifying Spark epilogues reads the decode transport. Finish those
        // reads before the exchange holds its mutable borrow for this step.
        let previous_segments: Vec<_> = (0..=layers.len()).map(|index| self.previous(index)).collect();
        // The decode link has one return slot: every decode wave lands in its
        // planes, which the replayed segments bake in.
        let mut link = match &self.experts {
            Some(Experts::Spark { decode: transport, .. }) => Some(transport.borrow_mut()),
            _ => None,
        };
        let reduction = match link.as_mut() {
            Some(link) => {
                let exchange = link.exchange()?;
                ensure!(exchange.waves() == 1, "MiMo decode graphs bake one return slot's planes");
                Some(exchange.reduction(0)?)
            }
            None => None,
        };
        let bf16_input = self.expert_bf16_input(true);
        // The previous layer's wave: landed (a device wait) before the segment
        // that reduces its planes, consumed after it.
        let mut pending: Option<crate::shared::spark_waves::WaveTicket> = None;
        for (index, previous) in previous_segments.into_iter().enumerate() {
            let last = index == layers.len();
            let landed = match (pending.take(), link.as_mut()) {
                (Some(wave), Some(link)) => {
                    let slot = wave.slot();
                    link.exchange()?.land(wave, self.stream)?;
                    Some(slot)
                }
                (Some(_), None) => anyhow::bail!("MiMo decode wave without its Spark link"),
                (None, _) => None,
            };
            if self.bucketed {
                self.live_layer(index, previous, w, w1, tables, t, gather, head, reduction.as_ref(), bf16_input)?;
            } else {
                let key = GraphKey::new(index, t, tables.table_stride, previous,
                    layers.get(index).map(|layer| layer.attention), head && last);
                let segment = || self.decode_segment(index, previous, w, w1, tables, t, gather, key.head,
                    reduction.clone(), bf16_input);
                if last && !head {
                    // Keep the preceding FFN reduction, norm and draft tap ordered on this stream.
                    segment()?;
                } else {
                    self.graph(0, key, segment)?;
                }
            }
            if let (Some(slot), Some(link)) = (landed, link.as_mut()) {
                // The planes are free for the next wave once the stream passes this segment's reduce.
                link.exchange()?.consumed(slot, self.stream)?;
            }
            if let Some(w1) = w1 {
                // Queue the matching peer attention before any host-driven
                // Spark wait or routed package launch in this layer.
                if !self.bucketed && index < layers.len() { self.peer_segment(index, w1, tables, t)?; }
            }
            if last { continue; }
            if !layers[index].dense && !self.graphs_warming.get() {
                // SAFETY: the segment produced real routes; tally is outside
                // the graph so startup replay cannot enter user statistics.
                unsafe { record_mimo_routes(self.expert_usage.as_ref(), self.device, 0, index,
                    w.route_ids.buffer.ptr, t, true, self.stream)?; }
            }
            if layers[index].dense { continue; }
            if self.tp2_layer(index) {
                self.tp2_experts(0, index, 0, w, t)?;
                let peer = w1.context("MiMo TP2 decode workspace")?;
                self.tp2_experts(1, index, 0, peer, t)?;
                if index + 1 == layers.len() { self.tp2_post(1, index, 0, peer, t)?; }
                continue;
            }
            if self.rtx_local_layer(index) {
                self.moe_run(w, index, t, true)?;
                continue;
            }
            match (self.experts.as_ref(), link.as_mut()) {
                (Some(Experts::Spark { .. }), Some(link)) => {
                    // The wave: its copies, the L2 prefetch behind them, and the post on
                    // the exchange worker; the next segment's land orders the reduce.
                    pending = Some(self.wave_send(w, index, t, ExpertV2SourceKind::Decode, bf16_input,
                        link.exchange()?, None)?);
                    if let Some(l2) = &self.l2 { l2.issue(self.library, index, self.stream)?; }
                }
                (Some(_), _) => self.moe_run(w, index, t, true)?,
                (None, _) => anyhow::bail!("layer {index} is an MoE layer; pass Spark peers for its routed experts"),
            }
            if !self.graphs_warming.get() { crate::shared::console::layer_mark(index); }
        }
        Ok(())
    }

    /// Rank 0's decode segment `index` (see [`Self::decode_layers`]).
    #[allow(clippy::too_many_arguments)]
    fn decode_segment(&self, index: usize, previous: Previous, w: &Workspace<'_>, w1: Option<&Workspace<'_>>,
        tables: &StepTables, t: usize, gather: bool, head: bool, reduction: Option<crate::shared::spark_waves::ReplyReduction<'_>>, bf16_input: bool)
        -> Result<()> {
        let layers = &self.weights.layers;
        let rows = Scalar::I32(t as i32);
        let bytes = t * self.cfg.hidden * 2;
        if index == 0 {
            if gather {
                // SAFETY: the step's ids are in `ids` before the replay; `h` holds its rows.
                unsafe { self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, 1, std::ptr::null(),
                    w.h.buffer.ptr, None, crate::shared::peer_split::RankDevice { device: self.device, stream: self.stream })? };
            }
            if let Some(w1) = w1 {
                // The embedded rows to the second GPU's residual stream.
                self.exchange()?.push_to(0, DIRECT, w.h.buffer.ptr, w1.h.buffer.ptr, bytes)?;
            }
        }
        if let Previous::Planes(_) = previous {
            // SAFETY: the decode transport's intake planes, the zero plane and delta are live
            // [t, h] BF16 buffers; the planes hold the wave's partials once the stream gets here.
            unsafe {
                reduction.context("decode reply reduction")?.launch(self.library, w.zero_plane.buffer.ptr.cast(),
                    w.delta.buffer.ptr.cast(), t, self.stream)?;
            }
        }
        // h += the previous layer's FFN output; x = this layer's input norm (or the final norm).
        let weight = match layers.get(index) {
            Some(layer) => layer.ptr("input_norm")?,
            None => self.weights.norm.buffer.ptr,
        };
        match (previous, index.checked_sub(1), w1.is_some()) {
            (Previous::First, ..) => self.norm(w, weight, 0, rows)?,
            // This GPU's dense partial plus rank 1's.
            (Previous::Dense, Some(before), true) => {
                let ffn = slot(before, true, tables.decode);
                self.wait(0, ffn)?;
                self.norm_on(0, w, weight, 2, rows, self.recv(0, ffn))?;
            }
            (Previous::Tp2, Some(before), true) => {
                self.tp2_post(0, before, 0, w, t)?;
                self.norm(w, weight, 1, rows)?;
            }
            (Previous::Planes(_) | Previous::Delta, Some(before), true) => {
                // The routed experts' sum to rank 1 too (it has no layer after the last).
                if index < layers.len() {
                    self.push(0, slot(before, true, tables.decode), w.delta.buffer.ptr, bytes)?;
                }
                self.norm(w, weight, 1, rows)?;
            }
            _ => self.norm(w, weight, 1, rows)?,
        }
        if let (Some(drafter), Some(before)) = (&self.drafter, index.checked_sub(1)) {
            let n = t.min(super::dflash::TAP_ROWS);
            drafter.tap(before, w.h.buffer.ptr, t - n, n)?;
        }
        let Some(layer) = layers.get(index) else {
            if head {
                self.launch_head(w, t, t, true)?;
                self.select_greedy(w, t)?;
            }
            return Ok(());
        };
        self.attention_on(0, w, self.kv[index].buffer.ptr, layer, rows, self.decode.program_cap(), tables, None)?;
        if w1.is_some() {
            let attended = slot(index, false, tables.decode);
            self.push(0, attended, w.delta.buffer.ptr, bytes)?;
            self.wait(0, attended)?;
            self.norm_on(0, w, layer.ptr("post_norm")?, 2, rows, self.recv(0, attended))?;
        } else {
            self.norm(w, layer.ptr("post_norm")?, 1, rows)?;
        }
        if layer.dense {
            self.dense_ffn(0, w, layer, rows, self.decode.program_cap(), true)?;
            // Rank 1 takes this partial in its next segment (it has none after the last layer).
            if w1.is_some() && index + 1 < layers.len() {
                self.push(0, slot(index, true, tables.decode), w.delta.buffer.ptr, bytes)?;
            }
            Ok(())
        } else {
            let local = self.tp2_layer(index) || self.rtx_local_layer(index);
            self.moe_front_on_accounted(0, index, w, layer, t, tables.decode, local || bf16_input, false)
        }
    }

    /// Rank 1's decode segment of layer `index` (the head split's second GPU, see
    /// [`Self::decode_layers`]): the previous layer's FFN exchange (rank 0's dense
    /// partial or routed sum in) and this layer's input norm, its heads' attention and
    /// the attention all-reduce, then its dense partial out.
    fn peer_segment(&self, index: usize, w1: &Workspace<'_>, tables: &StepTables, t: usize)
        -> Result<()> {
        let peer = self.peer.as_ref().context("no head-split peer")?;
        let previous = match index.checked_sub(1) {
            None => Previous::First,
            Some(before) if peer.layers[before].dense => Previous::Dense,
            Some(before) if self.tp2_layer(before) => Previous::Tp2,
            Some(_) => Previous::Delta,
        };
        let key = GraphKey::new(index, t, tables.table_stride, previous,
            Some(peer.layers[index].attention), false);
        self.graph(1, key, || {
            let rows = Scalar::I32(t as i32);
            let bytes = t * self.cfg.hidden * 2;
            let share = &peer.layers[index];
            match index.checked_sub(1) {
                None => {
                    self.wait(1, DIRECT)?;
                    self.norm_on(1, w1, share.ptr("input_norm")?, 0, rows, w1.delta.buffer.ptr)?;
                }
                Some(before) => {
                    let ffn = slot(before, true, tables.decode);
                    if previous == Previous::Tp2 { self.tp2_post(1, before, 0, w1, t)?; }
                    else { self.wait(1, ffn)?; }
                    let (deltas, first) = if previous == Previous::Dense { (2, w1.delta.buffer.ptr) }
                        else if previous == Previous::Tp2 { (1, w1.delta.buffer.ptr) }
                        else { (1, self.recv(1, ffn)) };
                    self.norm_full(1, w1, share.ptr("input_norm")?, deltas, rows, first, self.recv(1, ffn))?;
                }
            }
            self.attention_on(1, w1, peer.kv[index].buffer.ptr, share, rows, self.decode.program_cap(), tables, None)?;
            let attended = slot(index, false, tables.decode);
            self.push(1, attended, w1.delta.buffer.ptr, bytes)?;
            self.wait(1, attended)?;
            self.norm_on(1, w1, share.ptr("post_norm")?, 2, rows, self.recv(1, attended))?;
            if share.dense {
                self.dense_ffn(1, w1, share, rows, self.decode.program_cap(), true)?;
                self.push(1, slot(index, true, tables.decode), w1.delta.buffer.ptr, bytes)?;
            } else if self.tp2_layer(index) {
                self.moe_front_on_accounted(1, index, w1, share, t, tables.decode, true, false)?;
            }
            Ok(())
        })
    }

    /// Classifies this step's graph hits under its kind: decode, verify, or a
    /// prefill unit (a wave boundary). MiMo does not graph prefill.
    fn graph_cycle(&self, tables: &StepTables) {
        use crate::shared::decode_graph::device::Cycle;
        let cycle = if !tables.decode { Cycle::Prefill }
            else if tables.positions.len() > 1 { Cycle::Verify } else { Cycle::Decode };
        self.graphs.borrow_mut().cache_cycle(cycle);
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_cycle(cycle); }
    }

    /// A prefill unit or wave is its own graph boundary. MiMo graphs no prefill
    /// chunk, so this only classifies the cycle and flushes any earlier step's
    /// pinned-hit counts.
    fn graph_cycle_prefill(&self) {
        use crate::shared::decode_graph::device::Cycle;
        self.graphs.borrow_mut().cache_cycle(Cycle::Prefill);
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_cycle(Cycle::Prefill); }
    }

    /// Attaches one bounded device cache per physical rank: the resolved
    /// layout's reserve and one byte basis for the whole device. MiMo has no
    /// #1612 node calibration, so every capture is priced from bytes.
    pub fn configure_graph_cache(&self, reserves: &[u64], bootstraps: &[u64],
        policies: &[cuteafd_loader_placement::placement::graph_reserve::Resolved]) -> Result<()> {
        use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
        ensure!(reserves.len() == self.ranks() && bootstraps.len() == self.ranks() && policies.len() == self.ranks(),
            "MiMo graph cache needs one reserve, bootstrap and policy per physical rank");
        tracing::warn!("MiMo graph cache uses per-site byte estimates: no calibrated node rates for this family");
        for rank in 0..self.ranks() {
            let graphs = match (rank, &self.peer) { (1, Some(peer)) => &peer.graphs, _ => &self.graphs };
            let device = self.on(rank, || self.library.cuda_get_device())?;
            graphs.borrow_mut().attach_device(self.library, device, reserves[rank], Site {
                name: "mimo_v2.segment", cycle: Cycle::Decode, preference: Preference::Adaptive,
                bootstrap: bootstraps[rank], basis: Basis::Bytes,
                spans_devices: super::graph_sites::spans("mimo_v2.segment", self.ranks() > 1 && !self.bucketed),
            })?;
            crate::shared::decode_graph::device::set_reserve_policy(device, policies[rank])?;
        }
        Ok(())
    }

    fn graph_cycle_other(&self) {
        use crate::shared::decode_graph::device::Cycle;
        self.graphs.borrow_mut().cache_cycle(Cycle::Other);
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_cycle(Cycle::Other); }
    }

    /// Sample without draining: a capture miss can occur inside a peer step
    /// whose consumers have not all been queued yet.
    fn graph_allocation_samples(&self) -> Result<Vec<GraphMemorySample>> {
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

    /// Physical free/total and ledger bytes after every rank has drained.
    fn graph_memory_samples(&self) -> Result<Vec<GraphMemorySample>> {
        for rank in 0..self.ranks() {
            let stream = self.stream_of(rank);
            // SAFETY: the engine owns both streams; callers queue on them only.
            self.on(rank, || unsafe { self.library.cuda_stream_synchronize(stream) })?;
        }
        self.graph_allocation_samples()
    }

    /// Successful captures are measured by their bank commits. This completed
    /// step only flushes hits, observes failed captures and retires ARC victims.
    fn graph_boundary(&self) -> Result<()> {
        for rank in 0..self.ranks() {
            let graphs = if rank == 0 { &self.graphs } else { &self.peer.as_ref().unwrap().graphs };
            graphs.borrow_mut().cache_tick();
            crate::shared::decode_graph::device::observe_device(&self.library, self.peer.as_ref().filter(|_| rank == 1).map_or(self.device, |peer| peer.device))?;
            self.on(rank, || graphs.borrow_mut().cache_drain(|| Ok(()), ||
                Ok(crate::shared::decode_graph::device::ReleaseMeasurement { released: 0 })))?;
        }
        Ok(())
    }

    /// Opens a serving graph cycle: poll earlier cycles' events, retire
    /// persistent owners the proofs show idle, then advance the clock. Before
    /// `graph_cycles` exists (startup) this is a no-op; startup boundaries drain.
    fn graph_begin(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        cycles.poll()?;
        for rank in 0..self.ranks() {
            let graphs = match (rank, &self.peer) { (1, Some(peer)) => &peer.graphs, _ => &self.graphs };
            self.on(rank, || {
                // SAFETY: MiMo executables capture only persistent engine weights,
                // workspaces, caches and exchange planes; the shared cache retires
                // owners only after their event proof.
                unsafe { graphs.borrow_mut().cache_evict_persistent(); }
                Ok(())
            })?;
        }
        cycles.begin();
        Ok(())
    }

    /// A failed submission credits nothing; its terminal shutdown drains.
    fn graph_abandon(&self) {
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.abandon(); }
    }

    /// Prefill units launch no decode graph: flush pinned-hit counts only.
    /// No serving cycle opens or completes here; startup keeps its drained boundary.
    fn graph_prefill_end(&self) -> Result<()> {
        if self.graph_cycles.borrow().is_some() {
            self.graphs.borrow_mut().cache_tick();
            if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_tick(); }
            return Ok(());
        }
        self.graph_end_of_step()
    }

    /// Serving: record this step's completion event on every rank stream (no
    /// host wait). Startup (no `graph_cycles` yet): the drained boundary flushes
    /// pinned hits and settles failed captures.
    fn graph_end_of_step(&self) -> Result<()> {
        if self.graph_cycles.borrow().is_none() && (self.graphs.borrow().cache_needs_boundary()
            || self.peer.as_ref().is_some_and(|peer| peer.graphs.borrow().cache_needs_boundary())) {
            self.graph_boundary()?;
        }
        self.graphs.borrow_mut().cache_tick();
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_tick(); }
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
            // SAFETY: every rank stream has queued all of this step's graph launches.
            unsafe { cycles.complete()?; }
        }
        Ok(())
    }

    /// Whether the resolved layout's trace-derived prewarm list pins `rows`.
    fn graph_pinned(&self, rows: usize) -> bool {
        !self.bucketed && self.graph_layout.as_ref().is_some_and(|layout| layout.pinned.contains(&rows))
    }

    /// Launches `segment` on rank `rank`'s stream through the graph cached for
    /// `key`, capturing it on a miss. A shape the bounded cache will not admit
    /// runs eagerly: a miss never refuses the request.
    fn graph(&self, rank: usize, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.require_live()?;
        if !self.decode_graphs || self.graphs_first_touch.get() { return segment(); }
        let graphs = match (rank, &self.peer) { (1, Some(peer)) => &peer.graphs, _ => &self.graphs };
        let stream = self.stream_of(rank);
        let cached = graphs.borrow_mut().cached_launch(&key).map(|graph| graph.0);
        if let Some(raw) = cached {
            // SAFETY: the graph's pointers are persistent engine buffers of that rank.
            return self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, raw, stream, graphs.borrow().launch_tally()) });
        }
        // Before the startup prewarm every segment runs eagerly: the prewarm
        // pass, and then serving misses, are the only capture paths.
        if !self.graphs_warmed.get() && !self.graphs_warming.get() { return segment(); }
        let pinned = self.graph_pinned(key.rows);
        let Some(mut ticket) =
            graphs.borrow_mut().cache_ticket(&key, pinned, None) else { return segment() };
        // No synchronization here: the other rank's segments may not be queued
        // yet. SAFETY: capture records launches on this rank's persistent stream.
        if let Err(error) = self.on(rank, || unsafe { crate::shared::decode_graph::begin_capture(&self.library, stream, &ticket) }) {
            if graphs.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "graph capture unavailable; running eagerly");
            }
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
                return segment();
            }
        };
        if let Some(error) = inspection_error {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(site = "mimo_v2.segment", %error,
                "graph topology unknown; retaining executable without chain reuse"));
        }
        let graph = GraphExec(raw, self.library);
        crate::shared::decode_graph::census::capture_key("mimo_v2", "decode",
            graphs.as_ptr() as usize, rank as i32, Some(0), &key, graph.0);
        // Own the executable and its ticket before launch: a launch error is
        // drained by the submission guard before either pointers or owner retire.
        graphs.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
        let bank = graphs.borrow();
        let graph = bank.get(&key).context("inserted graph")?;
        self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, graph.0, stream, bank.launch_tally()) })?;
        Ok(())
    }

    /// Captures the resolved layout's prewarm rows (1..=`max_rows`) at startup:
    /// one eager first touch, then a capture pass whose net growth is measured
    /// per completed row shape. The list is a provisional prewarm, not a sealed
    /// inventory: other shapes capture-or-run-eager in serving through the same
    /// bounded cache. Returns the graphs captured.
    pub fn capture_decode_graphs(&self, max_rows: usize) -> Result<usize> {
        let captured = self.capture_decode_graphs_startup(max_rows)?;
        self.enable_graph_cycles()?;
        Ok(captured)
    }

    /// After the startup prewarm and its drained boundaries: serving steps
    /// complete by one event per rank stream instead of host submission epochs.
    /// Layouts with no graph reserve (or graphs off) keep no proof pool.
    fn enable_graph_cycles(&self) -> Result<()> {
        let reserved = self.graph_layout.as_ref().is_some_and(|layout| layout.reserves.iter().any(|&bytes| bytes > 0));
        if !self.decode_graphs || !self.graphable() || !reserved || self.graph_cycles.borrow().is_some() { return Ok(()); }
        let streams = (0..self.ranks()).map(|rank| {
            let device = self.peer.as_ref().filter(|_| rank == 1).map_or(self.device, |peer| peer.device);
            (device, self.stream_of(rank))
        }).collect::<Vec<_>>();
        *self.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.library, &streams)?);
        Ok(())
    }

    fn capture_decode_graphs_startup(&self, max_rows: usize) -> Result<usize> {
        if !self.decode_graphs || !self.graphable() { return Ok(0); }
        let started = std::time::Instant::now();
        ensure!(!self.graphs_warmed.get() && self.graphs.borrow().len() == 0
            && self.peer.as_ref().is_none_or(|peer| peer.graphs.borrow().len() == 0),
            "MiMo startup graph inventory already captured");
        // `GRAPH_PREWARM=off` skips an all-local layout; segments capture on first
        // use. A spanning layout always prewarms (#2303).
        let Some(_startup) = crate::shared::decode_graph::sites::startup(
            super::graph_sites::spans("mimo_v2.segment", self.ranks() > 1 && !self.bucketed)) else {
            self.graphs_warmed.set(true);
            return Ok(0);
        };
        let layout = self.graph_layout.as_ref().context("MiMo decode graph layout was not admitted")?.clone();
        if layout.reserves.iter().all(|&bytes| bytes == 0) {
            tracing::info!("MiMo graph reserves are zero; decode segments run eagerly");
            return Ok(0);
        }
        // Startup captures are not request heat: attribute them to Other so the
        // trace never reads the provisional prewarm as decode demand.
        use crate::shared::decode_graph::device::Cycle;
        self.graphs.borrow_mut().cache_cycle(Cycle::Other);
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_cycle(Cycle::Other); }
        let max_rows = max_rows.clamp(1, self.decode_rows());
        let mut rows = layout.rows.iter().copied().filter(|&rows| rows <= max_rows)
            .map(|rows| self.graph_rows(rows)).collect::<Vec<_>>();
        if self.bucketed {
            let mut seen = std::collections::HashSet::new();
            rows.retain(|row| seen.insert(*row));
        }
        if rows.is_empty() {
            self.graphs_warmed.set(true);
            tracing::warn!(max_rows, "MiMo prewarm selected no rows; runtime misses capture or run eagerly");
            return Ok(0);
        }
        if self.decode_workspace.borrow().is_none() {
            *self.decode_workspace.borrow_mut() = Some(self.workspace(0, self.decode_rows(), true)?);
        }
        if let Some(peer) = &self.peer {
            if peer.decode_workspace.borrow().is_none() {
                *peer.decode_workspace.borrow_mut() = Some(self.workspace(1, self.decode_rows(), true)?);
            }
        }
        let workspace = self.decode_workspace.borrow();
        let w = workspace.as_ref().context("workspace")?;
        let peer_workspace = self.peer.as_ref().map(|peer| peer.decode_workspace.borrow());
        let w1 = match &peer_workspace {
            Some(ws) => Some(ws.as_ref().context("peer workspace")?),
            None => None,
        };
        let startup_step = |t, head| -> Result<()> {
            let tables = graph_prewarm_tables(t, self.decode_stride());
            // The no-write slots keep persistent full KV and SWA rings intact.
            // All ranks enqueue their producers before the guarded step drains.
            self.graph_cycle_other();
            self.submit(|| {
                self.prepare_tp2_route_step(&[t])?;
                for (rank, workspace) in std::iter::once(w).chain(w1).enumerate() {
                    self.on(rank, || {
                        self.put_step_inputs(rank, workspace, &tables.positions)?;
                        self.put(&workspace.slots, &tables.slots)?;
                        self.put(&workspace.ring_slots, &tables.ring_slots)?;
                        self.put(&workspace.seq_first, &tables.seq_first)?;
                        self.put(&workspace.page_table, &tables.page_table)?;
                        if self.bucketed { self.put_step_ids(workspace, &vec![0; t], &tables) }
                        else { self.put(&workspace.ids, &vec![0u32; t]) }
                    })?;
                }
                if !self.embedding.device_gather() {
                    self.embedding.embed(&vec![0u32; t], w.ids.buffer, 1, w.h.buffer, self.stream)?;
                }
                self.decode_layers(w, w1, &tables, t, self.embedding.device_gather(), head)?;
                self.finish_tp2_route_step()?;
                self.graph_end_of_step()?;
                self.graph_memory_samples()?;
                Ok(())
            })
        };
        // Every selected shape touches segment kernels, experts and the head
        // eagerly before any capture measurement. No module/first-use bytes are
        // attributed to the graph arena, and no peer waits on a skipped expert.
        self.graphs_warming.set(true);
        self.graphs_first_touch.set(true);
        let first_touch = (|| -> Result<()> {
            for &t in &rows {
                for head in cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MIMO_DECODE_TAIL_HEAD_VARIANTS {
                    startup_step(t, head)?;
                }
            }
            Ok(())
        })();
        self.graphs_first_touch.set(false);
        if let Err(error) = first_touch { self.graphs_warming.set(false); return Err(error); }
        let samples_before = match self.graph_memory_samples() {
            Ok(samples) => samples,
            Err(error) => { self.graphs_warming.set(false); return Err(error); }
        };
        let before = self.graphs.borrow().len() + self.peer.as_ref().map_or(0, |p| p.graphs.borrow().len());
        self.graphs_warming.set(true);
        let captured = (|| -> Result<()> {
            for &t in &rows {
                for head in cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MIMO_DECODE_TAIL_HEAD_VARIANTS {
                    startup_step(t, head)?;
                }
            }
            Ok(())
        })();
        self.graphs_warming.set(false);
        captured?;
        // Taps are staging, not draft context. Capture retains their kernels,
        // but no synthetic hidden rows survive into the first real request.
        if let Some(drafter) = &self.drafter {
            self.library.cuda_zero_bytes(drafter.taps.buffer, drafter.taps.buffer.bytes)?;
        }
        self.graphs_warmed.set(true);
        let samples_after = self.graph_memory_samples()?;
        let after = self.graphs.borrow().len() + self.peer.as_ref().map_or(0, |p| p.graphs.borrow().len());
        for rank in 0..self.ranks() {
            let graphs = match (rank, &self.peer) { (1, Some(peer)) => &peer.graphs, _ => &self.graphs };
            let actual = graphs.borrow().len();
            if !self.bucketed && actual != layout.executables_per_rank[rank] {
                tracing::warn!(rank, actual, expected = layout.executables_per_rank[rank],
                    "MiMo prewarm captured a different executable count; those shapes run eagerly");
            }
            tracing::info!(rank, executables = actual, reserve_bytes = layout.reserves[rank],
                source = layout.sources[rank], bootstrap_bytes = layout.bootstraps[rank],
                measured_bytes = graph_capture_growth(samples_before[rank], samples_after[rank]),
                physical_growth_bytes = samples_before[rank].free.saturating_sub(samples_after[rank].free),
                tracked_growth_bytes = samples_after[rank].tracked_device.saturating_sub(samples_before[rank].tracked_device),
                "MiMo decode graph reserve and measured prewarm arena");
        }
        tracing::info!(graphs = after - before, shapes = rows.len(),
            elapsed_ms = started.elapsed().as_millis() as u64, "MiMo decode graphs captured at startup");
        Ok(after - before)
    }
    /// Queues rank 1's share of layer `index` (the head split's second GPU),
    /// mirroring rank 0's pushes in `step` one for one: the embedded rows before
    /// layer 0 (its first wait), then per layer its attention partial out and rank
    /// 0's in, and the dense MLP's partials or the routed experts' sum in. Ends
    /// with the next layer's input norm (nothing after the last layer).
    #[allow(clippy::too_many_arguments)]
    fn peer_layer(&self, index: usize, w1: &Workspace<'_>, rows: Scalar, cap: &str, tables: &StepTables, bytes: usize,
        prepared: Option<(&PreparedScope<'_, '_>, usize)>)
        -> Result<()> {
        let peer = self.peer.as_ref().context("no head-split peer")?;
        let share = &peer.layers[index];
        if index == 0 {
            self.wait(1, DIRECT)?;
            self.norm_on(1, w1, share.ptr("input_norm")?, 0, rows, w1.delta.buffer.ptr)?;
        }
        self.attention_on(1, w1, peer.kv[index].buffer.ptr, share, rows, cap, tables, prepared)?;
        let (attended, ffn) = (slot(index, false, tables.decode), slot(index, true, tables.decode));
        self.push(1, attended, w1.delta.buffer.ptr, bytes)?;
        self.wait(1, attended)?;
        self.norm_on(1, w1, share.ptr("post_norm")?, 2, rows, self.recv(1, attended))?;
        let next = peer.layers.get(index + 1);
        if share.dense {
            self.dense_ffn(1, w1, share, rows, cap, tables.decode)?;
            self.push(1, ffn, w1.delta.buffer.ptr, bytes)?;
            self.wait(1, ffn)?;
        } else if self.tp2_layer(index) {
            self.moe_front_on(1, index, w1, share, tables.positions.len(), tables.decode, true)?;
            self.tp2_experts(1, index, 0, w1, tables.positions.len())?;
            self.tp2_post(1, index, 0, w1, tables.positions.len())?;
        } else if next.is_some() {
            self.wait(1, ffn)?;
        }
        let Some(next) = next else { return Ok(()) };
        let (deltas, first) = if share.dense { (2, w1.delta.buffer.ptr) }
            else if self.tp2_layer(index) { (1, w1.delta.buffer.ptr) } else { (1, self.recv(1, ffn)) };
        self.norm_full(1, w1, next.ptr("input_norm")?, deltas, rows, first, self.recv(1, ffn))
    }

    /// Rank 1's attention and dense-FFN producer for one prefill lane. The
    /// FFN wait is queued separately, only once rank 0 has queued its dense
    /// partial or landed the routed sum (see [`Self::peer_unit_post`]).
    fn peer_unit_attention(&self, index: usize, lane: usize, w: &Workspace<'_>, rows: Scalar,
        tables: &StepTables, bytes: usize, prepared: Option<(&PreparedScope<'_, '_>, usize)>) -> Result<()> {
        let peer = self.peer.as_ref().context("no head-split peer")?;
        let layer = &peer.layers[index];
        if index == 0 {
            self.wait(1, unit_slot(0, false, lane))?;
            self.norm_on(1, w, layer.ptr("input_norm")?, 0, rows, w.delta.buffer.ptr)?;
        }
        self.attention_on(1, w, peer.kv[index].buffer.ptr, layer, rows, "m4096", tables, prepared)?;
        let attended = unit_slot(index, false, lane);
        self.push(1, attended, w.delta.buffer.ptr, bytes)?;
        self.wait(1, attended)?;
        self.norm_on(1, w, layer.ptr("post_norm")?, 2, rows, self.recv(1, attended))?;
        if layer.dense {
            self.dense_ffn(1, w, layer, rows, "m4096", false)?;
            self.push(1, unit_slot(index, true, lane), w.delta.buffer.ptr, bytes)?;
        } else if self.tp2_layer(index) {
            self.moe_front_on(1, index, w, layer, tables.positions.len(), false, true)?;
            self.tp2_experts(1, index, lane, w, tables.positions.len())?;
        }
        Ok(())
    }

    /// Finish rank 1's FFN for a lane, keeping its residual stream identical
    /// to rank 0's, and prepare its next layer's normalized input.
    fn peer_unit_post(&self, index: usize, lane: usize, w: &Workspace<'_>, rows: Scalar) -> Result<()> {
        let peer = self.peer.as_ref().context("no head-split peer")?;
        let dense = peer.layers[index].dense;
        let next = peer.layers.get(index + 1);
        let ffn = unit_slot(index, true, lane);
        let tp2 = self.tp2_layer(index);
        if tp2 {
            let Scalar::I32(t) = rows else { anyhow::bail!("MiMo row scalar must be i32") };
            self.tp2_post(1, index, lane, w, t as usize)?;
        } else if dense || next.is_some() {
            self.wait(1, ffn)?;
        }
        let Some(next) = next else { return Ok(()) };
        let first = if dense || tp2 { w.delta.buffer.ptr } else { self.recv(1, ffn) };
        self.norm_full(1, w, next.ptr("input_norm")?, if dense { 2 } else { 1 }, rows, first, self.recv(1, ffn))
    }

    /// `residual (h) += delta` when `deltas` is 1, then `x = weight * RMSNorm(h)`.
    fn norm(&self, w: &Workspace<'_>, weight: *mut c_void, deltas: i32, rows: Scalar) -> Result<()> {
        self.norm_full(0, w, weight, deltas, rows, w.delta.buffer.ptr, w.delta.buffer.ptr)
    }

    /// On rank `rank`: `h = bf16(h + (delta + second))` when `deltas` is 2 (the local
    /// `delta` first, so both GPUs of a head split sum identically), `h += delta`
    /// when 1, then `x = weight * RMSNorm(h)`.
    #[allow(clippy::too_many_arguments)]
    fn norm_on(&self, rank: usize, w: &Workspace<'_>, weight: *mut c_void, deltas: i32, rows: Scalar,
        second: *mut c_void) -> Result<()> {
        self.norm_full(rank, w, weight, deltas, rows, w.delta.buffer.ptr, second)
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_full(&self, rank: usize, w: &Workspace<'_>, weight: *mut c_void, deltas: i32, rows: Scalar,
        first: *mut c_void, second: *mut c_void) -> Result<()> {
        let program = if deltas == 2 { "mimo_norm_head_split" } else { "mimo_norm" };
        self.run_on(rank, false, program, &[("residual", w.h.buffer.ptr), ("delta0", first), ("delta1", second),
            ("weight", weight), ("out", w.x.buffer.ptr)], &[rows, Scalar::I32(deltas)])
    }

    /// Copies this step's last-layer rows (pre-norm) into the MTP hidden ring
    /// at (ring, position % 256); a prefill's last 256 rows.
    fn mtp_tap(&self, mtp: &super::mtp::MtpDrafter<'_>, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        use super::mtp::HIDDEN_ROWS;
        let (h, t) = (self.cfg.hidden, tables.positions.len());
        let row = h * 2;
        let first = t.saturating_sub(HIDDEN_ROWS);
        let mut r = first;
        while r < t {
            // A run of rows whose ring slots advance by one (one sequence, no wrap).
            let slot = tables.ring_slots[r] as usize;
            let mut n = 1;
            while r + n < t && tables.ring_slots[r + n] as usize == slot + n && (slot + n) % HIDDEN_ROWS != 0 {
                n += 1;
            }
            let ring = slot / RING_ROWS;
            let dest = (ring * HIDDEN_ROWS + slot % RING_ROWS % HIDDEN_ROWS) * row;
            // SAFETY: rows r..r+n of `w.h` and ring rows dest.. lie inside their buffers; stream-ordered.
            unsafe {
                self.library.copy_d2d_async(
                    cuteafd_ffi::CuteafdDeviceBuffer { ptr: mtp.hidden.buffer.ptr.cast::<u8>().add(dest).cast(),
                        bytes: n * row, ..mtp.hidden.buffer },
                    cuteafd_ffi::CuteafdDeviceBuffer { ptr: w.h.buffer.ptr.cast::<u8>().add(r * row).cast(),
                        bytes: n * row, ..w.h.buffer },
                    n * row, self.stream)?;
            }
            r += n;
        }
        Ok(())
    }

    /// A new sequence in `ring` whose first `len` tokens are processed: MTP
    /// stages start their true rows within a window of the end.
    pub fn mtp_reset(&self, ring: usize, len: usize) {
        if let Some(mtp) = &self.mtp {
            let mut ext = mtp.ext.borrow_mut();
            let start = len.saturating_sub(self.cfg.window + mtp.stages.len() + 1);
            ext[ring] = vec![start; mtp.stages.len()];
        }
    }

    /// Up to `stages` MTP drafts after each sequence's next token (see
    /// `mtp`). Every pass embeds its tokens on the device (later stages read
    /// the earlier stages' drafts there), so the passes queue back to back
    /// and the drafts come back once, at the end.
    pub fn mtp_draft(&self, seqs: &[super::mtp::MtpSeq<'_>], stages: usize) -> Result<Vec<Vec<u32>>> {
        self.submit(|| self.mtp_draft_inner(seqs, stages))
    }

    fn mtp_draft_inner(&self, seqs: &[super::mtp::MtpSeq<'_>], stages: usize) -> Result<Vec<Vec<u32>>> {
        use super::mtp::Token;
        let mtp = self.mtp.as_ref().context("no MTP drafter")?;
        let stages = stages.min(mtp.stages.len());
        ensure!(seqs.len() <= self.decode_rows(), "MTP drafts of {} sequences", seqs.len());
        // The previous step is done with the staging.
        // SAFETY: the engine owns this stream.
        unsafe { self.library.cuda_stream_synchronize(self.stream)? };
        self.mtp_staging.borrow_mut().1 = 0;
        for k in 0..stages {
            // Catch-up passes over true rows while a sequence's rows exceed the step.
            loop {
                let mut groups = Vec::new();
                let mut rows = 0;
                for seq in seqs {
                    let ext = mtp.ext.borrow()[seq.ring][k];
                    ensure!(ext <= seq.len, "MTP ring {} is ahead of its sequence (reset it at admission)", seq.ring);
                    // True rows are those whose token t_{j+k+1} is known (j <= len - k - 1).
                    // Catch-up stops before row len - 1: the drafting pass needs that row (its
                    // argmax is the draft), so stage 0 must not consume it here.
                    let true_end = seq.len.saturating_sub(k.max(1));
                    if seq.len - ext > MTP_STEP_ROWS && ext < true_end && rows < self.decode_rows() {
                        let n = (true_end - ext).min(self.decode_rows() - rows);
                        groups.push((seq.ring, ext, (ext..ext + n).map(|j| Token::Known(seq.tokens[j + k + 1]))
                            .collect::<Vec<_>>()));
                        rows += n;
                    }
                }
                if groups.is_empty() {
                    break;
                }
                self.mtp_pass(mtp, k, &groups, None, seqs)?;
                let mut ext = mtp.ext.borrow_mut();
                for (ring, first, tokens) in &groups {
                    ext[*ring][k] = ext[*ring][k].max(first + tokens.len());
                }
            }
            // The drafting pass: rows ext..len of every sequence (in groups within the step).
            let mut index = 0;
            while index < seqs.len() {
                let mut groups = Vec::new();
                let mut members = Vec::new();
                let mut rows = 0;
                while index < seqs.len() {
                    let seq = &seqs[index];
                    let ext = mtp.ext.borrow()[seq.ring][k];
                    ensure!(seq.tokens.len() > seq.len, "MTP sequence needs its next token");
                    let n = seq.len - ext;
                    if rows + n > self.decode_rows() && !groups.is_empty() {
                        break;
                    }
                    ensure!(n <= self.decode_rows(), "MTP stage {k}: {n} pending rows");
                    let tokens: Vec<Token> = (ext..seq.len).map(|j| {
                        let at = j + k + 1;
                        if at <= seq.len { Token::Known(seq.tokens[at]) }
                        else { Token::Draft { stage: at - seq.len - 1, member: index } }
                    }).collect();
                    groups.push((seq.ring, ext, tokens));
                    members.push(index);
                    rows += n;
                    index += 1;
                }
                self.mtp_pass(mtp, k, &groups, Some(&members), seqs)?;
                let mut ext = mtp.ext.borrow_mut();
                for (&i, (ring, _, _)) in members.iter().zip(&groups) {
                    ext[*ring][k] = ext[*ring][k].max(seqs[i].len.saturating_sub(k));
                }
            }
        }
        if stages == 0 {
            return Ok(vec![Vec::new(); seqs.len()]);
        }
        let bytes = self.download(mtp.ids.buffer, (1 + stages) * self.decode_rows() * 4)?;
        let word = |at: usize| u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap());
        Ok((0..seqs.len()).map(|i| (0..stages).map(|k| word((1 + k) * self.decode_rows() + i)).collect()).collect())
    }

    /// Queues `bytes` into `dst` through the MTP staging (waits for the
    /// stream only when the staging is full).
    fn stage_async(&self, dst: cuteafd_ffi::CuteafdDeviceBuffer, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        ensure!(bytes.len() <= dst.bytes, "staged upload exceeds its buffer");
        let mut staging = self.mtp_staging.borrow_mut();
        if staging.1 + bytes.len() > staging.0.buffer.bytes {
            // SAFETY: the engine owns this stream; its queued copies read the staging.
            unsafe { self.library.cuda_stream_synchronize(self.stream)? };
            staging.1 = 0;
        }
        let at = staging.1;
        ensure!(at + bytes.len() <= staging.0.buffer.bytes, "MTP pass inputs exceed the staging buffer");
        staging.0.bytes_mut()[at..at + bytes.len()].copy_from_slice(bytes);
        let source = cuteafd_ffi::CuteafdHostBuffer {
            // SAFETY: `at` lies inside the pinned staging buffer.
            ptr: unsafe { staging.0.buffer.ptr.cast::<u8>().add(at) }.cast(),
            bytes: bytes.len(),
            ..staging.0.buffer
        };
        // SAFETY: the staged bytes stay untouched until the stream drains (see above).
        unsafe { self.library.copy_host_buffer_h2d_async(dst, source, bytes.len(), self.stream)? };
        staging.1 = (at + bytes.len()).div_ceil(16) * 16;
        Ok(())
    }

    /// One MTP stage over `groups` of (ring, first row, tokens t_{j+k+1});
    /// with `members`, each group's last row's draft becomes stage `k`'s draft
    /// of that member (on the device). Queued: no host wait.
    fn mtp_pass(&self, mtp: &super::mtp::MtpDrafter<'_>, k: usize,
        groups: &[(usize, usize, Vec<super::mtp::Token>)], members: Option<&[usize]>,
        seqs: &[super::mtp::MtpSeq<'_>]) -> Result<()> {
        use super::mtp::{Token, HIDDEN_ROWS};
        let stage = &mtp.stages[k];
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        let mut tables = StepTables { decode: true, positions: Vec::new(), slots: Vec::new(), ring_slots: Vec::new(),
            seq_first: Vec::new(), page_table: vec![0], table_stride: 1, bms_slots: Vec::new(),
            seals: PrefillSealer::default() };
        let (mut known, mut index) = (Vec::new(), Vec::new());
        for (ring, first, tokens) in groups {
            ensure!(*ring < self.rings, "MTP ring {ring} of {}", self.rings);
            let start = tables.positions.len() as i32;
            for (j, token) in (*first..first + tokens.len()).zip(tokens) {
                tables.positions.push(j as i64);
                tables.slots.push(-1);
                tables.ring_slots.push((ring * RING_ROWS + j % RING_ROWS) as i64);
                tables.seq_first.push(start);
                let r = known.len();
                match *token {
                    Token::Known(id) => {
                        known.push(id);
                        index.push(r as u32);
                    }
                    Token::Draft { stage, member } => {
                        ensure!(stage < k && member < self.decode_rows(), "MTP stage {k} reads draft {stage} of {member}");
                        known.push(0);
                        index.push(((1 + stage) * self.decode_rows() + member) as u32);
                    }
                }
            }
        }
        let t = tables.positions.len();
        ensure!(t > 0 && t <= self.decode_rows(), "MTP pass of {t} rows");
        if self.decode_workspace.borrow().is_none() {
            *self.decode_workspace.borrow_mut() = Some(self.workspace(0, self.decode_rows(), true)?);
        }
        let workspace = self.decode_workspace.borrow();
        let w = workspace.as_ref().context("workspace")?;
        {
            let mut bytes = w.step_host.borrow_mut();
            self.rope.fill(&tables.positions, w.rows, self.max_context, &mut bytes)?;
            self.stage_async(w.step_inputs.buffer, &bytes)?;
        }
        self.stage_async(w.ring_slots.buffer, bytes_of(&tables.ring_slots))?;
        self.stage_async(w.seq_first.buffer, bytes_of(&tables.seq_first))?;
        self.stage_async(w.page_table.buffer, bytes_of(&tables.page_table))?;
        self.embedding.check(&known)?;
        self.stage_async(mtp.ids.buffer, bytes_of(&known))?;
        self.stage_async(mtp.index.buffer, bytes_of(&index))?;
        let row = h * 2;
        // SAFETY: the ids (known tokens, earlier stages' drafts) and the indices are
        // ordered on this stream before the gather; `embed` holds `decode_rows()` rows.
        unsafe { self.embedding.embed_device_ids(mtp.ids.buffer, Some((mtp.index.buffer.ptr.cast_const(), &index)),
            t, 1, None, mtp.embed.buffer, self.stream)? };
        if seqs.iter().any(|s| s.media.is_some()) {
            let chunk = super::mtp::embedding_media(seqs, k, groups)?;
            if !chunk.indices.is_empty() {
                self.library.embedding_injection()?.inject_host(&chunk.features, &chunk.indices,
                    w.x.buffer, w.seq_first.buffer, mtp.embed.buffer, t, h, 1, self.stream)?;
                self.stage_async(w.seq_first.buffer, bytes_of(&tables.seq_first))?;
            }
        }
        // The target's hidden rows of the same positions.
        let mut at = 0;
        for (ring, first, tokens) in groups {
            for j in *first..first + tokens.len() {
                let src = (ring * HIDDEN_ROWS + j % HIDDEN_ROWS) * row;
                // SAFETY: one row inside each buffer; stream-ordered.
                unsafe {
                    self.library.copy_d2d_async(
                        cuteafd_ffi::CuteafdDeviceBuffer { ptr: mtp.rows_h.buffer.ptr.cast::<u8>().add(at * row).cast(),
                            bytes: row, ..mtp.rows_h.buffer },
                        cuteafd_ffi::CuteafdDeviceBuffer { ptr: mtp.hidden.buffer.ptr.cast::<u8>().add(src).cast(),
                            bytes: row, ..mtp.hidden.buffer }, row, self.stream)?;
                }
                at += 1;
            }
        }
        let rows = Scalar::I32(t as i32);
        for (source, weight, out) in [(&mtp.embed, &stage.enorm, &mtp.normed_e), (&mtp.rows_h, &stage.hnorm, &mtp.normed_h)] {
            self.run("mimo_norm", &[("residual", source.buffer.ptr), ("delta0", source.buffer.ptr),
                ("delta1", source.buffer.ptr), ("weight", weight.buffer.ptr), ("out", out.buffer.ptr)],
                &[rows, Scalar::I32(0)])?;
        }
        // SAFETY: [t, H] sources into [t, 2H] halves, then eh_proj into the residual stream.
        unsafe {
            self.library.glm_dflash_tap(mtp.normed_e.buffer.ptr, mtp.cat.buffer.ptr, t, h, 2 * h, 0, self.stream)?;
            self.library.glm_dflash_tap(mtp.normed_h.buffer.ptr, mtp.cat.buffer.ptr, t, h, 2 * h, h, self.stream)?;
            mtp.projection.launch(mtp.cat.buffer.ptr, stage.eh.buffer.ptr, w.h.buffer.ptr, t, 2 * h, h, self.stream)?;
        }
        let layer = &stage.layer;
        self.norm(w, layer.ptr("input_norm")?, 0, rows)?;
        self.attention(w, stage.ring.buffer.ptr, layer, rows, self.decode.program_cap(), &tables)?;
        self.norm(w, layer.ptr("post_norm")?, 1, rows)?;
        self.dense_ffn(0, w, layer, rows, self.decode.program_cap(), true)?;
        self.norm(w, stage.final_norm.buffer.ptr, 1, rows)?;
        let Some(members) = members else { return Ok(()) };
        ensure!(members.len() == groups.len(), "a member per drafting group");
        self.launch_head(w, t, t, true)?;
        let region = |buffer: cuteafd_ffi::CuteafdDeviceBuffer, offset: usize, bytes: usize| cuteafd_ffi::CuteafdDeviceBuffer {
            // SAFETY: callers pass offsets inside the allocation.
            ptr: unsafe { buffer.ptr.cast::<u8>().add(offset) }.cast(), bytes, ..buffer };
        // SAFETY: the logits rows, the select buffer (ids, then statuses) and the
        // drafts region are live buffers of these shapes; stream-ordered.
        unsafe {
            self.library.cuda_logits_greedy_f32_async(w.logits.buffer.ptr, t, vocab, vocab, w.select.buffer.ptr,
                std::ptr::null_mut(), region(w.select.buffer, t * 4, t * 4).ptr, self.stream)?;
            let mut end = 0;
            for ((_, _, tokens), &member) in groups.iter().zip(members) {
                end += tokens.len();
                self.library.copy_d2d_async(region(mtp.ids.buffer, ((1 + k) * self.decode_rows() + member) * 4, 4),
                    region(w.select.buffer, (end - 1) * 4, 4), 4, self.stream)?;
            }
        }
        Ok(())
    }

    /// `kv`: the layer's paged record pool (full) or its rings (SWA).
    fn attention(&self, w: &Workspace<'_>, kv: *mut c_void, layer: &MimoLayer<'_>, rows: Scalar, cap: &str,
        tables: &StepTables) -> Result<()> {
        self.attention_on(0, w, kv, layer, rows, cap, tables, None)
    }

    /// Attention of `layer` (rank `rank`'s share under a head split: its heads,
    /// a partial o_proj sum) into `delta`, on that rank's GPU.
    #[allow(clippy::too_many_arguments)]
    fn attention_on(&self, rank: usize, w: &Workspace<'_>, kv: *mut c_void, layer: &MimoLayer<'_>, rows: Scalar,
        cap: &str, tables: &StepTables, prepared: Option<(&PreparedScope<'_, '_>, usize)>) -> Result<()> {
        // BMS pages: each full-attention writer precedes the prepared before
        // seal; the after seal follows attention. No upload in the layer loop.
        let sealed = if tables.seals.is_empty() {
            None
        } else {
            ensure!(self.bms.is_some() && !tables.decode, "MiMo BMS seals require prepared prefill");
            let (scope, member) = prepared.context("MiMo BMS attention lacks prepared call")?;
            self.bms_layer(rank, kv, layer)?.map(|index| Ok::<_, anyhow::Error>(
                (scope.rank_member(rank, member)?, index))).transpose()?
        };
        for part in 0..ATTENTION_PARTS {
            if let (1, Some((sealer, index))) = (part, sealed.as_ref()) { tables.seals.before_attention(sealer, *index)?; }
            self.attention_part(rank, part, w, kv, layer, rows, cap, tables)?;
            if let (1, Some((sealer, index))) = (part, sealed.as_ref()) { tables.seals.after_attention(sealer, *index)?; }
        }
        Ok(())
    }

    /// Canonical RHT-128 prefix-identity digest across all ranks (`None` when unrotated).
    pub fn rht128_digest(&self) -> Result<Option<[u8; 32]>> {
        match (&self.bms, self.kv_cache.full.bms_layout()) {
            (Some(bms), _) => bms.rht128_digest(self.ranks()),
            (None, Some(layout)) if layout.rotated() => {
                anyhow::bail!("MiMo rotated BMS {} requires an initialized BMS sign-table arena", layout.label())
            }
            _ => Ok(None),
        }
    }

    /// The global backbone layer index and BMS layer index whose pool on rank `rank` is `kv`
    /// (`None`: a sliding layer, or no BMS pages).
    fn bms_layer_with_global(&self, rank: usize, kv: *mut c_void, layer: &MimoLayer<'_>) -> Result<Option<(usize, usize)>> {
        let Some(bms) = self.bms.as_ref().filter(|_| layer.attention == MimoAttention::Full) else { return Ok(None) };
        let pools = match (rank, &self.peer) { (1, Some(peer)) => &peer.kv, _ => &self.kv };
        let global = pools.iter().position(|pool| pool.buffer.ptr == kv).context("MiMo full attention outside its pools")?;
        Ok(bms.layer(global).map(|index| (global, index)))
    }

    /// The BMS layer whose pool on rank `rank` is `kv` (`None`: a sliding layer, or no BMS pages).
    fn bms_layer(&self, rank: usize, kv: *mut c_void, layer: &MimoLayer<'_>) -> Result<Option<usize>> {
        Ok(self.bms_layer_with_global(rank, kv, layer)?.map(|(_, index)| index))
    }

    /// Part `part` of [`Self::attention_on`]: 0 the qkv producer, 1 attention,
    /// 2 o_proj (a head split enqueues the two GPUs' parts alternately, so
    /// neither waits for the host to queue the other's whole layer).
    #[allow(clippy::too_many_arguments)]
    fn attention_part(&self, rank: usize, part: usize, w: &Workspace<'_>, kv: *mut c_void, layer: &MimoLayer<'_>,
        rows: Scalar, cap: &str, tables: &StepTables) -> Result<()> {
        let k = kind(layer.attention);
        let bindings = w.attention_bindings(self.cfg.rope_dim, layer.attention);
        let split = layer.split;
        let records = match layer.attention {
            MimoAttention::Full => kv,
            MimoAttention::Sliding => w.kv_step.buffer.ptr,
        };
        let decode = tables.decode;
        if part == 0 {
            let pointers = [("x", w.x.buffer.ptr), ("w_qkv_fp8", layer.ptr("w_qkv_fp8")?),
                scale("w_qkv", decode, layer)?, ("scratch", w.scratch.buffer.ptr)];
            self.run_on(rank, split, &format!("mimo_{k}_qkv_projection_{cap}"), &pointers, &self.w8_scalars(rows, decode))?;
            let tag = self.kv_cache.record_layout(layer.attention).program_tag();
            // The projected BF16 rows remain at the scratch base on this rank's stream.
            let mut pointers = vec![("qkv", w.scratch.buffer.ptr), ("positions", bindings.producer_positions),
                ("cos_sin", bindings.cos_sin), ("kv_slots", bindings.kv_slots),
                ("query", w.query.buffer.ptr), ("kv_cache", records)];
            // A BMS writer also stages the open page's rows and leaves the launch's rows for
            // prefill seals ([`crate::shared::bms_kernels::writer_pointers`]), then takes its
            // staging and launch-row strides after `rows` (no launch rows in decode).
            let mut scalars = vec![rows];
            if let (Some(bms), Some((global, index))) = (&self.bms, self.bms_layer_with_global(rank, kv, layer)?) {
                scalars.extend(crate::shared::bms_kernels::writer_scalars(bms.staging_layout(), !decode)?);
                let slots = w.bms_slots.as_ref().context("MiMo BMS workspace without staging slots")?.buffer.ptr;
                let names = crate::shared::bms_kernels::writer_pointers(&pointers.iter().map(|(name, _)| *name).collect::<Vec<_>>());
                let operands = pointers.iter().map(|(_, pointer)| *pointer).chain(bms.writer_operands(rank, index, slots)?);
                pointers = names.into_iter().zip(operands).collect();
                if let Some(v_signs) = bms.rht_v_ptr(rank, global)? {
                    pointers.push(("v_signs", v_signs));
                }
            }
            return self.run_on(rank, split, &format!("mimo_{k}_qkv_post{tag}"), &pointers, &scalars);
        }
        let name = attention_program(k, self.kv_cache.record_layout(layer.attention).program_tag(), tables, cap);
        match layer.attention {
            _ if part != 1 => {}
            MimoAttention::Full => {
                let mut scalars = vec![rows, Scalar::I32(tables.table_stride as i32)];
                let mut pointers = vec![("q", w.query.buffer.ptr), ("kv_cache", kv),
                    ("positions", bindings.attention_positions), ("page_table", w.page_table.buffer.ptr)];
                if tables.decode {
                    scalars.push(Scalar::I32(DECODE_SPLITS));
                } else if self.kv_cache.record_layout(MimoAttention::Full).full_prefill_wide() {
                    // 8-bit prefill: the sequence's keys are widened once into `kv_wide`.
                    let keys = tables.positions.last().map_or(0, |&p| p + 1);
                    ensure!(keys as usize <= self.max_context, "prefill past max_context ({keys} keys)");
                    pointers.push(("kv_wide", w.kv_wide.buffer.ptr));
                    scalars.push(Scalar::I32(keys as i32));
                }
                pointers.extend([("out", w.attn.buffer.ptr), ("scratch", w.scratch.buffer.ptr)]);
                if let (Some(bms), Some((global, _))) = (&self.bms, self.bms_layer_with_global(rank, kv, layer)?) {
                    if let Some(v_signs) = bms.rht_v_ptr(rank, global)? {
                        pointers.push(("v_signs", v_signs));
                    }
                }
                self.run_on(rank, split, &name, &pointers, &scalars)?;
            }
            MimoAttention::Sliding => {
                self.run_on(rank, split, &name, &[("q", w.query.buffer.ptr), ("kv_step", w.kv_step.buffer.ptr),
                    ("ring", kv), ("positions", bindings.attention_positions),
                    ("ring_slots", w.ring_slots.buffer.ptr), ("seq_first", w.seq_first.buffer.ptr),
                    ("sinks", layer.ptr("sinks")?), ("out", w.attn.buffer.ptr), ("scratch", w.scratch.buffer.ptr)],
                    &[rows])?;
            }
        }
        if part != 2 {
            return Ok(());
        }
        if layer.has("w_o_fp8") {
            let pointers = [("attn", w.attn.buffer.ptr), ("w_o_fp8", layer.ptr("w_o_fp8")?),
                scale("w_o", decode, layer)?, ("out", w.delta.buffer.ptr), ("scratch", w.scratch.buffer.ptr)];
            // Prefill retains BF16 activations. A8 output activations are a
            // separate arithmetic/quality gate, independent of QKV/FFN flags.
            let scalars = [rows, Scalar::I32(if decode && self.output_fp8_decode { fp8_decode_rows(self.decode) } else { 0 })];
            return self.run_on(rank, split, &format!("mimo_o_w8_{cap}"), &pointers, &scalars);
        }
        let mut pointers = vec![("attn", w.attn.buffer.ptr), ("w_o", layer.ptr("w_o")?)];
        if decode {
            pointers.extend([("w_o_fp8", layer.ptr_or("w_o_fp8", "w_o")?), ("w_o_scale", layer.ptr_or("w_o_scale", "w_o")?)]);
        }
        pointers.push(("out", w.delta.buffer.ptr));
        self.run_on(rank, split, &format!("mimo_o_{cap}"), &pointers, &fp8_scalars(rows, decode, layer.has("w_o_fp8"), self.decode))
    }

    /// The dense SwiGLU MLP (layer 0, MTP layers) over its FP8-only weights into `delta`.
    #[allow(clippy::too_many_arguments)]
    fn dense_ffn(&self, rank: usize, w: &Workspace<'_>, layer: &MimoLayer<'_>, rows: Scalar, cap: &str, decode: bool)
        -> Result<()> {
        let pointers = [("x", w.x.buffer.ptr), ("w_gate_up_fp8", layer.ptr("w_gate_up_fp8")?),
            scale("w_gate_up", decode, layer)?, ("w_down_fp8", layer.ptr("w_down_fp8")?), scale("w_down", decode, layer)?,
            ("out", w.delta.buffer.ptr), ("scratch", w.scratch.buffer.ptr)];
        self.run_on(rank, layer.split, &format!("mimo_ffn_{cap}"), &pointers, &self.w8_scalars(rows, decode))
    }

    /// `[rows, fp8_rows]` of the programs over FP8-only weights: decode rows up
    /// to [`fp8_decode_rows`] on the FP8 GEMVs (W8A16 GEMMs above); prefill 1
    /// (W8A8) or 0 (W8A16, `prefill_w8a8` off).
    fn w8_scalars(&self, rows: Scalar, decode: bool) -> [Scalar; 2] {
        [rows, Scalar::I32(if decode { fp8_decode_rows(self.decode) } else { i32::from(self.prefill_w8a8) })]
    }

    /// Per MoE layer, the weights a decode step reads after its routed
    /// experts are out, in read order: the next layer's attention (E4M3
    /// copies where the decode programs read them), norms, router and dense
    /// MLP; after the last layer the final norm and head.
    pub fn decode_read_order(&self) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        let layers = &self.weights.layers;
        (0..layers.len()).map(|i| match layers.get(i + 1) {
            Some(next) => crate::shared::l2_prefetch::operands(&["input_norm", "w_qkv", "sinks", "w_o", "post_norm",
                "w_router", "w_hilo", "gate.bias", "w_gate_up", "w_down"], |n| next.range(n)),
            None => {
                let head = self.weights.head.allocations();
                std::iter::once(&self.weights.norm).chain(head).map(|a| (a.buffer.ptr.cast_const(), a.buffer.bytes))
                    .collect()
            }
        }).collect()
    }

    /// In a decode step with no real exchange (local experts), under
    /// CUTEAFD_EMULATE_EXCHANGE_US (benchmarks): the L2 prefetch and a
    /// Spark-like wait before the experts run.
    fn emulated_exchange(&self, index: usize, decode: bool) -> Result<()> {
        if !decode {
            return Ok(());
        }
        let Some(mark) = crate::shared::l2_prefetch::exchange_mark(self.library, self.stream)? else { return Ok(()) };
        if let Some(l2) = &self.l2 {
            l2.issue(self.library, index, self.stream)?;
        }
        crate::shared::l2_prefetch::exchange_wait(self.library, Some(mark))
    }

    /// Router scores, the sigmoid top-k select and the FP8 wire rows, then the
    /// routed experts (local or Spark); leaves their sum in `delta` for the
    /// next norm's residual add.
    /// With `forward`, the sum is also pushed into that exchange slot of the head split's
    /// second GPU (from the Spark path right after the reduce, before the host wait).
    fn moe(&self, w: &Workspace<'_>, index: usize, layer: &MimoLayer<'_>, t: usize, decode: bool,
        forward: Option<usize>) -> Result<()> {
        let bytes = t * self.cfg.hidden * 2;
        if self.tp2_layer(index) {
            self.moe_front(w, index, layer, t, decode, true)?;
            return self.tp2_experts(0, index, 0, w, t);
        }
        if self.rtx_local_layer(index) {
            self.moe_front(w, index, layer, t, decode, true)?;
            self.moe_run(w, index, t, decode)?;
            return match forward { Some(slot) => self.push(0, slot, w.delta.buffer.ptr, bytes), None => Ok(()) };
        }
        let spark = matches!(self.experts, Some(Experts::Spark { .. }));
        self.moe_local(w, index, layer, t, decode, forward.filter(|_| spark))?;
        match forward {
            Some(slot) if !spark => self.push(0, slot, w.delta.buffer.ptr, bytes),
            _ => Ok(()),
        }
    }

    /// Router scores, the top-k selection and (unless the ranks take BF16
    /// rows) the FP8 wire rows, all on the stream.
    fn moe_front(&self, w: &Workspace<'_>, index: usize, layer: &MimoLayer<'_>, t: usize, decode: bool, bf16_input: bool) -> Result<()> {
        self.moe_front_on(0, index, w, layer, t, decode, bf16_input)
    }

    fn moe_front_on(&self, rank: usize, index: usize, w: &Workspace<'_>, layer: &MimoLayer<'_>, t: usize, decode: bool, bf16_input: bool) -> Result<()> {
        self.moe_front_on_accounted(rank, index, w, layer, t, decode, bf16_input, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_front_on_accounted(&self, rank: usize, index: usize, w: &Workspace<'_>, layer: &MimoLayer<'_>, t: usize,
        decode: bool, bf16_input: bool, account: bool) -> Result<()> {
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let rows = Scalar::I32(t as i32);
        self.run_on(rank, false, "mimo_router_scores", &[("x", w.x.buffer.ptr), layer.router_operand()?,
            ("logits", w.router_logits.buffer.ptr), ("scratch", w.scratch.buffer.ptr)], &[rows])?;
        // SAFETY: logits, bias and route outputs are live buffers of `t` rows.
        self.on(rank, || unsafe {
            if self.live_ptr.get().is_null() {
                self.library.router_select(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?, std::ptr::null(),
                std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t, self.cfg.experts, topk,
                self.cfg.routed_scale as f32, true, self.stream_of(rank))
            } else {
                self.library.router_select_live(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?, std::ptr::null(),
                std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t, self.cfg.experts, topk,
                self.cfg.routed_scale as f32, true, self.live_ptr.get(), self.stream_of(rank))
            }
        })?;
        // SAFETY: selection produced exactly t real rows on this stream; peer routers are replicas.
        if account {
            unsafe { record_mimo_routes(self.expert_usage.as_ref(), self.device, rank, index,
                w.route_ids.buffer.ptr, t, decode, self.stream_of(rank))?; }
        }
        let grid = self.quantize_grid.blocks(t, h);
        if !bf16_input {
            self.run("mimo_expert_input_quant", &[("source_ptr", w.x.buffer.ptr), ("values_ptr", w.wire.buffer.ptr),
                // SAFETY: the scale rows follow the payload inside each wire row.
                ("scale_rows_ptr", unsafe { w.wire.buffer.ptr.cast::<u8>().add(h) }.cast()),
                ("scale_mma_ptr", w.delta.buffer.ptr)], &[rows, Scalar::I32(grid as i32)])?;
        }
        Ok(())
    }

    fn expert_bf16_input(&self, decode: bool) -> bool {
        match self.experts.as_ref() {
            Some(Experts::Spark { .. }) => self.expert_input.bf16(decode),
            Some(Experts::Local(local)) => !local.wire_input(),
            Some(Experts::Streamed { experts, .. }) => !experts.borrow().wire_input(),
            Some(Experts::Skip) | None => true,
        }
    }

    fn moe_local(&self, w: &Workspace<'_>, index: usize, layer: &MimoLayer<'_>, t: usize, decode: bool,
        forward: Option<usize>) -> Result<()> {
        let experts = self.experts.as_ref().with_context(|| format!(
            "layer {index} is an MoE layer: pass Spark --peers serving the fp8 family, or --local-experts \
             (run --layers 1 for the dense layer alone)"))?;
        let bf16_input = self.expert_bf16_input(decode);
        self.moe_front(w, index, layer, t, decode, bf16_input)?;
        match experts {
            Experts::Spark { decode: decode_link, prefill } => {
                let transport = if decode { decode_link } else { prefill };
                let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
                let mut link = transport.borrow_mut();
                let exchange = link.exchange()?;
                let wave = self.wave_send(w, index, t, kind, bf16_input, exchange, None)?;
                if let Some(l2) = self.l2.as_ref().filter(|_| decode) { l2.issue(self.library, index, self.stream)?; }
                self.wave_land(w, t, exchange, wave, forward)
            }
            _ => self.moe_run(w, index, t, decode),
        }
    }

    /// The routed experts on this GPU (local, streamed or skipped) after [`Self::moe_front`],
    /// their sum into `delta`.
    fn moe_run(&self, w: &Workspace<'_>, index: usize, t: usize, decode: bool) -> Result<()> {
        let h = self.cfg.hidden;
        if let Some(local) = self.rtx_local.as_ref().filter(|local| local.index_of(index).is_ok()) {
            // SAFETY: admitted BF16 input, routes and output are live on the
            // rank stream; local package output is copied directly into delta.
            return unsafe { local.run(local.index_of(index)?, t, w.x.buffer.ptr,
                w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, w.delta.buffer.ptr, self.stream) };
        }
        let experts = self.experts.as_ref().context("no routed experts")?;
        self.emulated_exchange(index, decode)?;
        match experts {
            Experts::Local(local) => {
                let resident = local.index_of(index)?;
                // Coordinator packages take the BF16 rows themselves (exact, no wire).
                let input = if local.wire_input() { w.wire.buffer.ptr } else { w.x.buffer.ptr };
                // SAFETY: input rows, route ids (u32 = i32 for ids < 256), weights and
                // delta are live buffers of `t` rows on this engine's stream.
                unsafe {
                    local.run(resident, t, input, w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                        w.delta.buffer.ptr, self.stream)
                }
            }
            Experts::Streamed { experts, tensors, window } => {
                let mut local = experts.borrow_mut();
                if local.index_of(index).is_err() {
                    // SAFETY: the engine owns this stream; draining it retires every
                    // launch that read the layer about to be evicted.
                    unsafe { self.library.cuda_stream_synchronize(self.stream)? };
                    if local.layers.len() >= (*window).max(1) {
                        local.layers.remove(0);
                    }
                    let started = std::time::Instant::now();
                    local.layers.push(Fp8Layer::load(self.library, tensors, index, 1, 0)?);
                    self.profile.borrow_mut()[1] += started.elapsed().as_secs_f64();
                }
                let resident = local.index_of(index)?;
                let input = if local.wire_input() { w.wire.buffer.ptr } else { w.x.buffer.ptr };
                // SAFETY: as for `Local`; the layer stays resident until a later step evicts it
                // after draining the stream.
                unsafe {
                    local.run(resident, t, input, w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                        w.delta.buffer.ptr, self.stream)
                }
            }
            // SAFETY: `delta` holds `t` rows on this engine's stream.
            Experts::Skip => unsafe {
                self.library.cuda_zero_bytes_async(w.delta.buffer, t * h * 2, self.stream)
            },
            Experts::Spark { .. } => anyhow::bail!("Spark experts run through the exchange"),
        }
    }

    /// A wave on the link's exchange: routes copy into the wave slot's pinned
    /// staging on the stream; FP8 prefill wire rows go straight from the GPU
    /// `w.wire` request plane via `send_from` when a plane is present, while
    /// decode, BF16-wire, and odd diagnostic requests stage into pinned memory
    /// via `send`. The worker builds and posts the request once the copies
    /// complete without blocking this thread. Complete with [`Self::wave_land`].
    fn wave_send(&self, w: &Workspace<'_>, index: usize, t: usize, kind: ExpertV2SourceKind, bf16_input: bool,
        exchange: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>) -> Result<crate::shared::spark_waves::WaveTicket> {
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk,
            if bf16_input { h * 2 } else { h + h / 32 })?;
        let input = if bf16_input { &w.x } else { &w.wire };
        // Decode and BF16-wire requests stay staged, whatever their row count.
        let request_plane = if kind == ExpertV2SourceKind::Prefill && !bf16_input {
            w.wire_request.as_deref()
        } else {
            None
        };
        ensure!(exchange.ranks() <= MAX_RANKS, "{} Spark ranks exceed the reduction planes", exchange.ranks());
        let combined_reply = origins.as_ref().map_or_else(|| crate::shared::spark_waves::single_reply_eligible(t, kind),
            crate::shared::prefill_pipeline::ReplyOrigins::combined_reply_eligible);
        let build: crate::shared::spark_waves::BuildRequest = Box::new(move |routes, wire| {
            let mut request = mimo_request(routes, wire, index, t, h, topk, kind, bf16_input)?;
            if let Some(origins) = origins { origins.apply(&mut request)?; }
            Ok(request)
        });
        // SAFETY: ids, weights and input rows hold this wave's `t` rows in
        // stream order. For FP8 prefill waves sent via `send_from`, each in-flight
        // unit owns a disjoint slot slice of `w.wire._owner` and rewrites it only
        // on `self.stream` behind this wave's `Landed` wait in `wave_land` (on
        // failure or cancellation, queue pairs quiesce before waits release);
        // `MimoEngine` declares `experts` before `workspace` so `SparkLink`
        // destroys its QPs and dma-buf MRs before `workspace` frees `wire`, and
        // failed `terminal_shutdown` retains the engine (`Retained`).
        unsafe {
            match request_plane {
                Some(plane) => {
                    ensure!(plane.slice().ptr == input.buffer.ptr,
                        "MiMo request plane differs from its wave's input slice");
                    exchange.send_from(t, exchange.compact_payload(t), layout,
                        [w.route_ids.buffer, w.route_weights.buffer], plane, self.stream, combined_reply, build)
                }
                None => exchange.send(t, exchange.compact_payload(t), layout,
                    [w.route_ids.buffer, w.route_weights.buffer, input.buffer], self.stream, combined_reply, build),
            }
        }
    }

    /// The land half of [`Self::wave_send`]: orders the stream after the
    /// wave's planes and queues their sum into `delta` (forwarded to the head
    /// split's second GPU when `forward`).
    fn wave_land(&self, w: &Workspace<'_>, t: usize, exchange: &mut crate::shared::spark_waves::Waves<'_>,
        sent: crate::shared::spark_waves::WaveTicket, forward: Option<usize>) -> Result<()> {
        let slot = sent.slot();
        exchange.land(sent, self.stream)?;
        // SAFETY: the zero plane and delta are live [t, h] BF16 buffers; the
        // slot's planes are ordered after the wave by `land`.
        unsafe {
            exchange.reduce(slot, w.zero_plane.buffer.ptr.cast(), w.delta.buffer.ptr.cast(), t, self.stream)?;
        }
        if let Some(slot) = forward {
            self.push(0, slot, w.delta.buffer.ptr, t * self.cfg.hidden * 2)?;
        }
        Ok(())
    }

    /// Bytes of the widest prefill wave's pinned staging (routes and input rows).
    fn wave_staging_bytes(&self, bf16_input: bool) -> Result<usize> {
        let h = self.cfg.hidden;
        Ok(crate::shared::experts::staging::RouteStaging::new(self.prefill_rows, self.cfg.topk,
            if bf16_input { h * 2 } else { h + h / 32 })?.bytes)
    }
}

/// Records the real rows selected by a backbone router, never its workspace capacity.
///
/// # Safety
/// Canonical ids contain `rows * topk` live u32 entries on `device`/`stream` and
/// remain valid until the stream drains. Replica and disabled calls read nothing.
unsafe fn record_mimo_routes(usage: Option<&cuteafd_ffi::expert_usage::ExpertUsage<'_>>,
    device: i32, rank: usize, layer: usize, ids: *const c_void, rows: usize,
    decode: bool, stream: *mut c_void) -> Result<()> {
    let Some(usage) = usage.filter(|_| rank == 0) else { return Ok(()); };
    let phase = if decode { cuteafd_ffi::expert_usage::UsagePhase::Decode }
        else { cuteafd_ffi::expert_usage::UsagePhase::Prefill };
    // SAFETY: the caller retains the selected real rows on this stream.
    unsafe { usage.routes(device, layer, phase)?.record(ids, rows, None, u32::MAX, true, stream) }
}

/// Per-slot [`crate::shared::spark_waves::RequestPlane`]s over one whole
/// `allocation` (`w.wire`, FP8 K32).
///
/// # Safety
/// As [`crate::shared::spark_waves::RequestPlane::new_at`].
unsafe fn prefill_slot_request_planes(
    allocation: cuteafd_ffi::CuteafdDeviceBuffer,
    slots: usize,
    slot_bytes: usize,
    name: &str,
) -> Vec<Option<Rc<crate::shared::spark_waves::RequestPlane>>> {
    if slots == 0 || slot_bytes == 0 {
        return vec![None; slots];
    }
    let expected = slots.saturating_mul(slot_bytes);
    if allocation.bytes != expected {
        tracing::info!(plane = name, allocation_bytes = allocation.bytes, expected_bytes = expected,
            slots, slot_bytes, "MiMo prefill request plane size mismatch; fell back to staged");
        return vec![None; slots];
    }
    (0..slots).map(|slot| {
        // SAFETY: forwarded from caller; each slot owns a disjoint `slot_bytes` span.
        match unsafe {
            crate::shared::spark_waves::RequestPlane::new_at(
                allocation, slot * slot_bytes, slot_bytes, allocation,
            )
        } {
            Ok(plane) => Some(Rc::new(plane)),
            Err(error) => {
                if slot == 0 {
                    tracing::info!(plane = name, %error, "MiMo prefill request plane fell back to staged");
                }
                None
            }
        }
    }).collect()
}

/// A wave's request from its route entries and input rows (`wire` views the
/// wave slot's pinned staging).
#[allow(clippy::too_many_arguments)]
fn mimo_request(routes: Vec<ExpertProtocolV2RouteEntry>, wire: bytes::Bytes, index: usize, t: usize, h: usize,
    topk: usize, kind: ExpertV2SourceKind, bf16_input: bool) -> Result<ExpertProtocolV2Request> {
    let dtype = if bf16_input { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 };
    let mut request = ExpertProtocolV2Request::new_bytes(index as u64 + 1, 17, index as u32, h as u32, dtype,
        (0..t as u32).map(|row| ExpertProtocolV2RowDescriptor {
            row_id: u64::from(row), source_kind: kind, source_request_id: 1,
            token_position: u64::from(row), route_offset: row * topk as u32, route_count: topk as u32,
        }).collect(),
        routes, wire)?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

#[cfg(test)]
#[path = "terminal_fault_tests.rs"]
mod terminal_fault_tests;

#[cfg(test)]
mod tests {
    use super::{attention_workspace_geometry, expert_capacity, prefill_span_rows, scale_operand, MimoAttentionWorkspace, MimoDecodeCapacity, MimoPlacement, DECODE_ROWS, PAGE_ROWS};

    #[test]
    fn scoring_heads_cover_serving_units_before_the_slot_is_reused() -> anyhow::Result<()> {
        use crate::shared::{prefill_pipeline::sequence_units, probe::head_spans};
        for capacity in [1, 16, 64] {
            let units = sequence_units(4099, 2048, 2, 48)?;
            let positions = units.iter().map(|unit| {
                Ok(head_spans(unit.rows.len(), capacity)?.flat_map(|span|
                    span.map(|row| unit.rows.start + row)).collect::<Vec<_>>())
            }).collect::<anyhow::Result<Vec<_>>>()?.into_iter().flatten().collect::<Vec<_>>();
            assert_eq!(positions, (0..4099).collect::<Vec<_>>());
        }
        let source = include_str!("engine.rs");
        let entry = source.split_once("    pub fn prefill_streamed_scoring(").unwrap().1
            .split_once("\n    }").unwrap().0;
        assert!(entry.contains("self.step_units_with(") && !entry.contains("self.submit(||"));
        let units = source.split_once("    fn step_units_with(").unwrap().1
            .split_once("\n    }").unwrap().0;
        assert!(units.contains("sequence_units(tokens.len(), self.prefill_rows, waves,"));
        assert!(units.contains("run_prefill_units(&mut hooks, &units, waves)"));
        let end = source.split_once("    fn end_unit(").unwrap().1.split_once("\n    }").unwrap().0;
        assert!(end.contains("e.record_head(w, unit.rows.len(), unit.rows.start, scoring)?"));
        let head = source.split_once("    fn record_head(").unwrap().1.split_once("\n    }").unwrap().0;
        assert!(head.contains("head_spans(rows, w.logits_rows.min(DECODE_ROWS))"));
        assert!(head.find("self.launch_head(").unwrap() < head.find("scoring.record(").unwrap());
        Ok(())
    }

    #[test]
    fn bms_preflight_refusal_stays_outside_terminal_submission() -> anyhow::Result<()> {
        use super::*;
        use crate::shared::{experts::rtx::pair, prefill_packing};
        // A real packed plan fixture; malformed sequence positions are refused
        // before the terminal guard, so the same guard remains usable for the
        // corrected request. The test has no device or queue operands.
        let chunks = [(0, 64), (64, 64)];
        let placements = [MimoPlacement { pages: vec![8, 9], ring: 0, context: None, len: 0, media: None },
            MimoPlacement { pages: vec![10, 11], ring: 1, context: None, len: 64, media: None }];
        let segments = prefill_packing::plan(&chunks, &prefill_packing::Limits {
            rows: 128, chunk_rows: 128, max_context: 256, taps: None })?;
        let mut members = placements.iter().zip(segments).map(|(p, segment)| Ok(PackedMember {
            tables: p.prefill_tables(segment.rows, 256)?, segment, views: Vec::new(), rope: Vec::new(),
        })).collect::<Result<Vec<_>>>()?;
        let terminal = Cell::new(false);
        let submitted = Cell::new(0);
        let guarded = |members: &[PackedMember<'_>]| -> Result<()> {
            validate_packed_members(members, &chunks)?;
            pair::submit(|| { ensure!(!terminal.get(), "terminal"); Ok(()) },
                || { terminal.set(true); Ok(()) }, || { submitted.set(submitted.get() + 1); Ok(()) })
        };
        let first = members[0].tables.positions[0];
        members[0].tables.positions[0] = 1;
        assert!(guarded(&members).is_err());
        assert!(!terminal.get());
        assert_eq!(submitted.get(), 0);
        members[0].tables.positions[0] = first;
        guarded(&members)?;
        assert!(!terminal.get());
        assert_eq!(submitted.get(), 1);

        // Tie the fixture's boundary to all production paths: neither the
        // outer public entry nor the CPU plan itself starts a guarded body.
        let source = include_str!("engine.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let method = |name: &str| source.split_once(name).unwrap().1.split_once("\n    }\n").unwrap().0;
        for route in ["    fn step_units_with(", "    pub fn prefill_packed(", "    fn step(&self, tables: &StepTables"] {
            let m = method(route);
            let preflight = m.find("bms.plan_prefill(").unwrap();
            let guarded = m.find("self.submit(|| {").unwrap();
            let upload = m.find("bms.issue(plan)").unwrap();
            assert!(preflight < guarded && guarded < upload, "{route}");
            assert!(upload < m.find("self.prepare_tp2_route_step(").unwrap(), "{route}");
        }
        for route in ["    pub fn prefill_media_device(", "    pub fn prefill_streamed_scoring("] {
            assert!(!method(route).contains("self.submit(||"), "{route}");
        }
        let consumer = method("    pub fn prefill_consumer(");
        assert!(consumer.find("self.step_units_with(").unwrap() < consumer.find("self.submit(||").unwrap());
        assert!(consumer.find("self.step(&tables").unwrap() < consumer.find("self.submit(||").unwrap());
        let packed = method("    pub fn prefill_packed(");
        assert!(packed.find("validate_packed_members(").unwrap() < packed.find("self.submit(||").unwrap());
        assert!(packed.find("self.finish_tp2_route_step()").unwrap() < packed.find("prepared.finish()").unwrap());
        assert!(packed.find("prepared.finish()").unwrap() < packed.find("prefill_packing::finish_members(").unwrap());
        // Serving adapters must not reintroduce an encompassing terminal
        // guard around those engine entries. Their later device consumers
        // remain guarded, including separate drafter context updates.
        let adapter = include_str!("scheduler.rs");
        let packed = adapter.split_once("fn prefill_packed(").unwrap().1
            .split_once("\n    fn verify_device(").unwrap().0;
        assert!(packed.find("self.engine.prefill_packed(").unwrap() < packed.find("self.engine.submit(||").unwrap());
        let single = adapter.split_once("fn prefill_device(").unwrap().1
            .split_once("\n    fn streamed_prefill_scoring(").unwrap().0;
        assert!(!single.contains("self.engine.submit("));
        assert!(single.contains("self.engine.prefill_media_device("));
        let draft_pf = adapter.split_once("fn prefill_draft(").unwrap().1
            .split_once("\n    fn draft(").unwrap().0;
        assert!(draft_pf.contains("self.engine.submit(||"));
        Ok(())
    }

    #[test]
    fn graph_keys_only_full_attention_bakes_table_stride() {
        use super::{GraphKey, Previous, MimoAttention};
        for attention in [None, Some(MimoAttention::Sliding), Some(MimoAttention::Full)] {
            let key = |stride| GraphKey::new(3, 6, stride, Previous::Delta, attention, attention.is_none());
            assert_eq!(key(128) == key(256), attention != Some(MimoAttention::Full));
        }
    }

    #[test]
    fn empty_prewarm_with_nonzero_reserve_captures_on_first_runtime_miss() -> anyhow::Result<()> {
        use super::*;
        use crate::shared::memory::device::Stream;
        use crate::shared::token_io::{EmbedPlacement, EmbedSource};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // Isolate this CPU-only cache from other tests' logical device owners.
        fixture.configure_memory(&library, 7, 1 << 30)?;
        library.cuda_set_device(7)?;
        fixture.immediate_copies(&library)?;
        let programs = library.programs()?;
        let stream = Stream::new(Device { library: &library, id: 7 })?;
        let mut cfg = MimoV2Config::from_hf(&cuteafd_loader_placement::plan::testing::mimo_flash_config())?;
        let mut layout = cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::graph_layout(&cfg, 1, true, true)?;
        layout.rows.clear();
        layout.pinned.clear();
        layout.executables_per_rank.fill(0);
        // No model kernels execute: this fixture exercises startup and graph ownership only.
        cfg.layers = 0;
        cfg.attention.clear();
        cfg.dense.clear();
        cfg.vocab_size = 1;
        let path = fixture.directory().join("embedding.bin");
        std::fs::write(&path, vec![0u8; cfg.hidden * 2])?;
        let (embedding, ()) = TokenEmbedding::load(&library, EmbedSource {
            path, offset: 0, vocab: 1, hidden: cfg.hidden, snapshot: None,
            tensor_name: "test.empty-prewarm.embedding".into(),
        }, EmbedPlacement::Host, || Ok(()))?;
        let weights = MimoWeights { layers: vec![],
            norm: DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?,
            head: super::super::head::MimoHead::Bf16(DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?),
            output_fp8: false };
        let mut engine = MimoEngine::new(&library, &programs, cfg, weights, Rc::new(stream),
            64, 64, 16384, 1, 1, embedding, MimoKvFormats::default(), MimoPrefillOutput::AllRows, MimoDecodeCapacity::M64)?;
        engine.decode_graphs = true;
        engine.configure_graph_cache(&layout.reserves, &layout.bootstraps, &layout.policies)?;
        let caches = serde_json::to_value(crate::shared::decode_graph::device::snapshots())?;
        let cache = caches.as_array().unwrap().iter()
            .find(|cache| cache["device"] == 7).expect("MiMo physical graph cache is published");
        assert_eq!(cache["reserve_policy"], serde_json::to_value(&layout.policies[0])?);
        assert!(cache["reserve_policy"]["charged_bytes"].as_u64().unwrap() > 0);
        let reconciliation = crate::shared::memory_report::reconcile::snapshot();
        assert!(reconciliation.is_object());
        assert!(reconciliation.get("first_request").is_some());
        engine.graph_layout = Some(layout);
        assert_eq!(engine.capture_decode_graphs(DECODE_ROWS)?, 0);
        assert!(engine.graphs_warmed.get());
        assert_eq!(engine.graphs.borrow().len(), 0);
        let key = GraphKey { stage: super::GraphStage::Exact, layer: 0, rows: 1, table_stride: 1, previous: Previous::First, head: true };
        let calls = Cell::new(0);
        // Serving shape: begin a cycle, launch, record its completion event, and
        // let the next cycle's poll prove completion and settle the capture.
        assert!(engine.graph_cycles.borrow().is_some(), "a reserved graph layout completes by event after startup");
        engine.graph_begin()?;
        engine.graph(0, key, || { calls.set(calls.get() + 1); Ok(()) })?;
        engine.graph_end_of_step()?;
        engine.graph_begin()?;
        // A transient lane bank must not discard the engine's controller or
        // consume the capture's original allocation baseline on reattachment.
        for _ in 0..2 {
            let mut temporary = crate::shared::decode_graph::GraphBank::<GraphKey, ()>::new();
            temporary.attach_device(&library, 7, engine.graph_layout.as_ref().unwrap().reserves[0],
                crate::shared::decode_graph::device::Site {
                    name: "mimo_v2.segment", cycle: crate::shared::decode_graph::device::Cycle::Decode,
                    preference: crate::shared::decode_graph::device::Preference::Adaptive,
                    bootstrap: 1, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: false,
                })?;
            drop(temporary);
            let snapshots = crate::shared::decode_graph::device::snapshots();
            let cache = snapshots.iter().find(|cache| cache.device == 7).unwrap();
            assert_eq!(cache.reserve_policy, Some(engine.graph_layout.as_ref().unwrap().policies[0]));
            assert_eq!(cache.pending_capture, 0, "successful commit was already measured exactly once");
            assert!(cache.cycles.values().any(|cycle| cycle.captures > 0));
        }
        engine.graph_end_of_step()?;
        assert_eq!(calls.get(), 1);
        assert_eq!(engine.graphs.borrow().len(), 1, "first miss must capture, not remain eager");
        engine.graph_begin()?;
        engine.graph(0, key, || anyhow::bail!("captured key must replay"))?;
        engine.graph_end_of_step()?;
        assert_eq!(fixture.events()?.matches('G').count(), 1);
        assert_eq!(fixture.events()?.matches('L').count(), 2);
        Ok(())
    }

    #[test]
    fn graph_growth_excludes_separately_owned_device_allocations() {
        use cuteafd_loader_placement::placement::inventory::GraphMemorySample;
        let sample = |free, tracked_device| GraphMemorySample {
            total: 1024, free, tracked_device, tracked_pinned: 0, tracked_managed: 0,
        };
        let before = sample(800, 100);
        for (after, expected) in [
            (sample(700, 180), 20), // 80 workspace bytes, 20 graph bytes.
            (sample(720, 180), 0),  // Only the workspace grew.
            (sample(820, 60), 20),  // Tracked release must not hide graph growth.
            (sample(820, 100), 0),  // Untracked release is not negative growth.
            (before, 0),
        ] {
            assert_eq!(super::graph_capture_growth(before, after), expected);
        }
        // Physical ranks have independent ledgers and capture shares.
        let peers = [(sample(800, 100), sample(700, 180)),
            (sample(600, 200), sample(540, 210))];
        assert_eq!(peers.map(|(before, after)| super::graph_capture_growth(before, after)), [20, 50]);
    }

    #[test]
    fn serving_graph_cycles_complete_by_event_without_host_drain() {
        let source = include_str!("engine.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let enable = source.split_once("fn enable_graph_cycles(").unwrap().1
            .split_once("fn capture_decode_graphs_startup(").unwrap().0;
        assert!(enable.contains("EventCycles::new(self.library, &streams)"), "one proof pool over every rank stream");
        let capture = source.split_once("pub fn capture_decode_graphs(").unwrap().1
            .split_once("fn enable_graph_cycles(").unwrap().0;
        assert!(capture.find("capture_decode_graphs_startup(").unwrap() < capture.find("enable_graph_cycles()").unwrap(),
            "cycles start only after the drained startup prewarm");
        let begin = source.split_once("fn graph_begin(").unwrap().1.split_once("fn graph_abandon(").unwrap().0;
        assert!(begin.find("cycles.poll()").unwrap() < begin.find("cache_evict_persistent()").unwrap());
        assert!(begin.find("cache_evict_persistent()").unwrap() < begin.find("cycles.begin()").unwrap());
        let end = source.split_once("fn graph_end_of_step(").unwrap().1.split_once("fn graph_pinned(").unwrap().0;
        assert!(end.contains("self.graph_cycles.borrow().is_none() &&"), "the drained boundary is startup-only");
        assert!(end.contains("cycles.complete()"));
        assert!(!end.contains("synchronize") && !end.contains("observe_completed"));
        let step = source.split_once("    fn step(&self, tables: &StepTables").unwrap().1
            .split_once("    fn step_inner(").unwrap().0;
        assert!(step.find("self.graph_begin()?").unwrap() < step.find("self.step_inner(").unwrap());
        assert!(step.contains("Err(error) => { self.graph_abandon(); Err(error) }"));
        let prefill = source.split_once("fn graph_prefill_end(").unwrap().1.split_once("fn graph_end_of_step(").unwrap().0;
        assert!(!prefill.contains("complete()"), "prefill units open and complete no serving cycle");
        let units = source.split_once("    fn step_units_with(").unwrap().1.split_once("    fn ").unwrap().0;
        assert!(units.contains("self.graph_prefill_end()?") && !units.contains("graph_end_of_step"));
    }

    #[test]
    fn allocation_inventory_never_drains_and_graph_boundary_uses_shared_observer() {
        let source = include_str!("engine.rs");
        let sample = source.split_once("fn graph_allocation_samples(").unwrap().1
            .split_once("fn graph_memory_samples(").unwrap().0;
        assert!(sample.contains("memory_ledger::snapshot()"));
        assert!(!sample.contains("cuda_stream_synchronize"));
        let boundary = source.split_once("fn graph_boundary(").unwrap().1
            .split_once("fn graph_end_of_step(").unwrap().0;
        assert!(!boundary.contains("cuda_stream_synchronize"));
        assert!(boundary.contains("device::observe_device"));
        assert!(!boundary.contains("cache_measured"));
    }

    #[test]
    fn startup_tables_never_write_persistent_kv_or_allocate_prefix_pages() {
        for rows in [1, 2, 4, 8, 16, 64] {
            let tables = super::graph_prewarm_tables(rows, 32);
            assert_eq!(tables.positions, vec![0; rows]);
            assert_eq!(tables.slots, vec![-1; rows]);
            assert_eq!(tables.ring_slots, vec![-1; rows]);
            assert_eq!(tables.seq_first, (0..rows as i32).collect::<Vec<_>>());
            assert_eq!(tables.page_table.len(), rows * 32);
        }
        let source = include_str!("engine.rs");
        let helper = source.split_once("fn graph_prewarm_tables(").unwrap().1
            .split_once("/// A sequence's full-attention pages").unwrap().0;
        assert!(!helper.contains("Pool") && !helper.contains("prefix"));
        let native = include_str!("../../../../../../third_party/sparkinfer/b12x/integration/cuteafd/_mimo_kernels.py");
        assert!(native.contains("slot = Int64(slots[token])"));
        assert!(native.contains("if slot >= Int64(0):"));
        assert!(native.contains("& (slot >= Int64(0))"));
    }

    #[test]
    fn startup_runs_tp2_experts_and_eagerly_touches_before_measuring_capture() {
        let source = include_str!("engine.rs");
        let layers = source.split_once("fn decode_layers(").unwrap().1
            .split_once("/// Rank 0's decode segment").unwrap().0;
        assert!(!layers.contains("last || warming"));
        assert!(layers.contains("self.tp2_experts(0,"));
        assert!(layers.contains("self.tp2_experts(1,"));
        let startup = source.split_once("pub fn capture_decode_graphs(").unwrap().1
            .split_once("/// Queues rank 1's share").unwrap().0;
        assert!(startup.contains("self.submit(||"));
        let launch = startup.find("self.decode_layers(").unwrap();
        for upload in ["self.put_step_inputs(", "self.put(&workspace.slots,",
            "self.put(&workspace.ring_slots,", "self.put(&workspace.seq_first,",
            "self.put(&workspace.page_table,", "self.put(&workspace.ids,"] {
            assert!(startup.find(upload).unwrap() < launch, "{upload} must precede the first launch");
        }
        assert!(startup.find("for (rank, workspace)").unwrap() < launch);
        let eager = startup.find("self.graphs_first_touch.set(true)").unwrap();
        let measured = startup.find("let samples_before =").unwrap();
        assert!(eager < measured);
        assert!(startup.contains("self.graphs_first_touch.set(false)"));
        assert!(startup.contains("self.finish_tp2_route_step()?"));
        assert!(startup.contains("cuda_zero_bytes(drafter.taps.buffer"));
        assert!(!startup.contains("mtp_tap("));
        assert!(!startup.contains("prefix"));
    }

    #[test]
    fn decode_classifies_spark_epilogues_before_borrowing_the_exchange() {
        let source = include_str!("engine.rs");
        let layers = source.split_once("fn decode_layers(").unwrap().1
            .split_once("/// Rank 0's decode segment").unwrap().0;
        let borrowed = layers.find("transport.borrow_mut()").unwrap();
        assert!(layers.find("self.previous(index)").unwrap() < borrowed);
        assert!(!layers[borrowed..].contains("self.previous("));
        assert_eq!(layers.matches("transport.borrow").count(), 1);
        assert!(layers.contains("previous_segments.into_iter().enumerate()"));
        // Peer segments and both RTX expert halves run while that borrow is
        // held, but own separate RefCells and must not reborrow the transport.
        for (start, end) in [("fn decode_segment(", "/// Rank 1's decode segment"),
            ("fn peer_segment(", "/// Classifies this step's graph hits")] {
            let segment = source.split_once(start).unwrap().1.split_once(end).unwrap().0;
            assert!(!segment.contains("transport.borrow"));
            assert!(!segment.contains("self.previous("));
        }
        let tp2 = include_str!("engine/tp2.rs");
        assert!(!tp2.contains("transport.borrow"));
        assert!(!tp2.contains("self.experts"));
    }

    #[test]
    fn disabled_expert_usage_never_queries_cuda_or_captures() {
        let captures = cuteafd_ffi::graph_capture_sites();
        for decode in [false, true] {
            // SAFETY: disabled accounting must return without inspecting any operand.
            unsafe { super::record_mimo_routes(None, -1, 0, usize::MAX,
                std::ptr::null(), usize::MAX, decode, std::ptr::null_mut()).unwrap(); }
        }
        assert_eq!(cuteafd_ffi::graph_capture_sites(), captures);
    }

    #[test]
    #[ignore = "requires CUDA and the matching CUTEAFD_NATIVE_LIB"]
    fn mimo_expert_usage_known_router_packed_rows_verify_and_graph_replay() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_core::expert_usage::{Geometry, Reader};
        use cuteafd_ffi::expert_usage::{ExpertUsage, UsageDevice};
        use cuteafd_ffi::CuteafdDeviceBuffer;
        struct Fixture<'a> {
            library: &'a NativeLibrary, stream: *mut c_void,
            graph: *mut c_void, buffers: Vec<CuteafdDeviceBuffer>,
        }
        impl Fixture<'_> {
            fn upload(&mut self, words: &[u32]) -> Result<CuteafdDeviceBuffer> {
                let data = words.iter().flat_map(|n| n.to_ne_bytes()).collect::<Vec<_>>();
                let buffer = self.library.alloc_device_buffer(data.len(), crate::shared::memory::TEST)?;
                self.buffers.push(buffer);
                self.library.copy_h2d(buffer, &data)?;
                Ok(buffer)
            }
        }
        impl Drop for Fixture<'_> {
            fn drop(&mut self) {
                // SAFETY: retain every operand until this fixture's private stream drains.
                unsafe {
                    if self.library.cuda_stream_synchronize(self.stream).is_err() { std::process::abort(); }
                    if !self.graph.is_null() { let _ = self.library.cuda_graph_exec_destroy(self.graph); }
                    for buffer in &mut self.buffers { let _ = self.library.free_device_buffer(buffer); }
                    let _ = self.library.cuda_stream_destroy(self.stream);
                }
            }
        }
        // SAFETY: matching native module is retained through all fixture and counter teardown.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let reader = Reader::default();
        let usage = ExpertUsage::new(&library, Geometry { layers: 3, experts: 8, topk: 2,
            routed_layers: vec![1, 2] }, &[UsageDevice { logical: 0, cuda: 0 }], reader.clone())?;
        for suffix in ["counters", "snapshot", "pinned"] {
            let name = format!("expert-usage.gpu0.{suffix}");
            let owners = cuteafd_ffi::memory_ledger::allocations().into_iter()
                .filter(|owner| owner.key.owner == Some(name.as_str())).collect::<Vec<_>>();
            ensure!(owners.len() == 1 && owners[0].bytes == 3 * 8 * 16,
                "MiMo telemetry owner extent mismatch: {name}");
        }
        // Declared after usage so this stream drains before usage drops on errors too.
        let mut fixture = Fixture { library: &library, stream: library.cuda_stream_create()?,
            graph: std::ptr::null_mut(), buffers: vec![] };
        let logits = (0..4).flat_map(|row| (0..8).map(move |expert| {
            let selected = if row == 3 { expert >= 6 } else { expert == row || expert == row + 1 };
            if selected { 4.0f32.to_bits() } else { (-4.0f32).to_bits() }
        })).collect::<Vec<_>>();
        let logits = fixture.upload(&logits)?;
        let bias = fixture.upload(&[0; 8])?;
        let ids = fixture.upload(&[0; 8])?;
        let weights = fixture.upload(&[0; 8])?;
        let route = || {
            // SAFETY: four complete logits/output rows and the bias are fixture-owned on this stream.
            unsafe { library.router_select(logits.ptr, bias.ptr, std::ptr::null(), std::ptr::null(),
                ids.ptr, weights.ptr, 4, 8, 2, 1.0, true, fixture.stream) }
        };
        route()?;
        // SAFETY: a Spark-served backbone layer uses the same full canonical top-k.
        unsafe { record_mimo_routes(Some(&usage), 0, 0, 2, ids.ptr, 3, false, fixture.stream)?; }
        // SAFETY: two packed members cover three real rows; the fourth router row is padding.
        unsafe {
            record_mimo_routes(Some(&usage), 0, 0, 1, ids.ptr, 2, false, fixture.stream)?;
            record_mimo_routes(Some(&usage), 0, 0, 1, ids.ptr.cast::<u32>().add(4).cast(), 1, false, fixture.stream)?;
            // No rank-one counter set, CUDA device, ids, or layer lookup is needed for replicas.
            record_mimo_routes(Some(&usage), -1, 1, usize::MAX, std::ptr::null(), 64, false, fixture.stream)?;
            library.cuda_graph_begin_capture(fixture.stream)?;
        }
        route()?;
        // SAFETY: verify uses the actual three rows, including rejected candidates, not capacity four.
        unsafe {
            record_mimo_routes(Some(&usage), 0, 0, 2, ids.ptr, 3, true, fixture.stream)?;
            fixture.graph = library.cuda_graph_end_capture_for_test(fixture.stream)?;
        }
        let captures = cuteafd_ffi::graph_capture_sites();
        for _ in 0..3 {
            // SAFETY: replay retains all fixture operands and usage counters.
            unsafe { library.cuda_graph_launch(fixture.graph, fixture.stream)?; }
        }
        // SAFETY: fixture owns this stream and keeps all inputs live through its completion.
        unsafe { library.cuda_stream_synchronize(fixture.stream)?; }
        ensure!(cuteafd_ffi::graph_capture_sites() == captures, "steady replays captured again");
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let value = reader.snapshot();
        ensure!(value["error"].is_null(), "snapshot failed: {value}");
        let mut prefill = vec![0u64; 24];
        prefill[8..12].copy_from_slice(&[1, 2, 2, 1]);
        prefill[16..20].copy_from_slice(&[1, 2, 2, 1]);
        let mut decode = vec![0u64; 24];
        decode[16..20].copy_from_slice(&[3, 6, 6, 3]);
        ensure!(value["windows"]["total"]["prefill_routed_rows"] == serde_json::json!(prefill),
            "packed/padding/replica counts: {value}");
        ensure!(value["windows"]["total"]["decode_routed_rows"] == serde_json::json!(decode),
            "verify/replay counts: {value}");
        let total = &value["windows"]["total"];
        let selections = |phase: &str, layer: usize| -> u64 {
            total[phase].as_array().unwrap()[layer * 8..(layer + 1) * 8]
                .iter().map(|n| n.as_u64().unwrap()).sum()
        };
        // One TP2 logical selection (both GPU halves), one Spark layer; never twice for replicas.
        ensure!(selections("prefill_routed_rows", 1) == 3 * 2, "TP2 full top-k missing");
        ensure!(selections("prefill_routed_rows", 2) == 3 * 2, "Spark full top-k missing");
        ensure!(selections("decode_routed_rows", 2) == 3 * 3 * 2, "verify rows x replays x top-k");
        ensure!(total["prefill_routed_rows"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap()).sum::<u64>()
            == 2 * 3 * 2, "all-owner prefill rows x top-k");
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn mimo_ordered_tables_short_first_then_full_never_resize_pinned_sources() -> anyhow::Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        for rank in 0..2 {
            library.cuda_set_device(rank)?;
            let stream = (rank as usize + 1) as *mut std::ffi::c_void;
            for extent in [8192, 4096, 2048, 1024, 256] {
                let mut buffer = library.alloc_device_buffer(extent, crate::shared::memory::TEST)?;
                super::ordered_table_upload(&library, buffer, &[3; 16], stream)?;
                let first = fixture.events()?;
                super::ordered_table_upload(&library, buffer, &vec![7; extent], stream)?;
                let later = fixture.events()?;
                assert_eq!(later.matches('A').count(), first.matches('A').count());
                assert!(!later[first.len()..].contains('F'), "no pinned free under queued work");
                fixture.finish_ordered_uploads(&library)?;
                // SAFETY: the CPU fixture completed both copies into this live allocation.
                unsafe { assert_eq!(std::slice::from_raw_parts(buffer.ptr.cast::<u8>(), extent), vec![7; extent]); }
                library.free_device_buffer(&mut buffer)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn workspace_views_bind_every_reader_to_its_actual_slot() -> anyhow::Result<()> {
        use super::*;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        let (rows, hidden, rope, topk, slots) = (64, 4096, 64, 8, 3);
        let alloc = |bytes: usize| -> anyhow::Result<Dev<'_>> {
            let owner = Rc::new(DeviceAllocation::new(&library, bytes, crate::shared::memory::TEST)?);
            Ok(Dev { buffer: owner.buffer, _owner: owner })
        };
        let head_workspace = alloc(slots * VOCABULARY_HEAD_WORKSPACE)?;
        let heads = Rc::new((0..slots).map(|slot| {
            let scratch = head_workspace.view(slot * VOCABULARY_HEAD_WORKSPACE, VOCABULARY_HEAD_WORKSPACE)?;
            // SAFETY: the CPU fixture owns each scratch slice until all head handles drop.
            Ok(Rc::new(unsafe { library.vocabulary_head_rows(scratch.buffer.ptr, hidden as u32, 1, 64, crate::shared::target_head::TargetHead::configured().native_mode())? }))
        }).collect::<anyhow::Result<Vec<_>>>()?);
        let base = Workspace {
            rows, slot_count: slots, decode: false, logits_rows: 1,
            h: alloc(slots * rows * hidden * 2)?, x: alloc(slots * rows * hidden * 2)?,
            delta: alloc(slots * rows * hidden * 2)?,
            step_inputs: alloc(slots * rows * (8 + 2 * rope * 4))?,
            slots: alloc(slots * rows * 8)?, step_slots: alloc(slots * rows * 8)?,
            ring_slots: alloc(slots * rows * 8)?, seq_first: alloc(slots * rows * 4)?,
            ids: alloc(slots * rows * 4)?, route_ids: alloc(slots * rows * topk * 4)?,
            route_weights: alloc(slots * rows * topk * 4)?,
            wire: alloc(slots * rows * (hidden + hidden / 32))?,
            wire_request: None,
            slot_wire_planes: Rc::new(Vec::new()),
            page_table: alloc(slots * 256)?, bms_slots: None, query: alloc(256)?, attn: alloc(256)?,
            kv_step: alloc(256)?, kv_wide: Rc::new(alloc(256)?), scratch: alloc(256)?,
            logits: alloc(slots * 256)?, router_logits: alloc(256)?, zero_plane: alloc(256)?,
            select: alloc(256)?, _head_workspace: head_workspace,
            head: heads.first().cloned(), slot_heads: heads,
            step_host: RefCell::new(vec![0; rows * (8 + 2 * rope * 4)]),
        };
        for slot in 0..slots {
            let view = base.unit_view(slot, rows, hidden, rope, topk)?;
            macro_rules! reader {
                ($($field:ident),+) => { $(
                    let stride = base.$field.buffer.bytes / slots;
                    let expected = base.$field.buffer.ptr as usize + slot * stride;
                    assert_eq!(view.$field.buffer.ptr as usize, expected, stringify!($field));
                    assert_eq!(view.$field.buffer.bytes, stride, stringify!($field));
                    for wrong in 0..slots {
                        if wrong != slot {
                            assert_ne!(view.$field.buffer.ptr as usize,
                                base.$field.buffer.ptr as usize + wrong * stride,
                                "negative control: {} reads wrong slot", stringify!($field));
                        }
                    }
                )+ };
            }
            reader!(h, x, delta, step_inputs, slots, step_slots, ring_slots, seq_first,
                ids, route_ids, route_weights, wire, page_table, logits);
            let head = view.head.as_ref().context("missing slot head")?;
            assert!(Rc::ptr_eq(head, &base.slot_heads[slot]));
            for other in 0..slots {
                assert_eq!(Rc::ptr_eq(head, &base.slot_heads[other]), slot == other);
            }
            // SAFETY: fake DSO allocations are CPU-addressable and these extents are live.
            unsafe {
                *view.x.buffer.ptr.cast::<u16>() = (slot + 11) as u16;
                head.launch(view.x.buffer.ptr.cast(), std::ptr::null(), view.logits.buffer.ptr.cast(), 1, std::ptr::null_mut())?;
                assert_eq!(*view.logits.buffer.ptr.cast::<f32>(), (slot + 11) as f32);
                let scratch = base._head_workspace.buffer.ptr.cast::<u8>().add(slot * VOCABULARY_HEAD_WORKSPACE);
                assert_eq!(*scratch.cast::<u16>(), (slot + 11) as u16);
            }
            for attention in [MimoAttention::Full, MimoAttention::Sliding] {
                let binding = view.attention_bindings(rope, attention);
                assert_eq!(binding.attention_positions, view.step_inputs.buffer.ptr);
                assert_eq!(binding.producer_positions, view.step_slots.buffer.ptr);
                let sliding = attention == MimoAttention::Sliding;
                assert_eq!(binding.kv_slots, if sliding { view.step_slots.buffer.ptr } else { view.slots.buffer.ptr });
                assert_eq!(binding.cos_sin as usize, view.step_inputs.buffer.ptr as usize
                    + rows * 8 + usize::from(sliding) * rows * rope * 4);
            }
            for (first, count) in [(0, 1), (7, 19), (rows - 1, 1)] {
                let member = view.member_view(first, count, hidden, topk)?;
                for (actual, original, stride) in [(&member.h, &view.h, hidden * 2),
                    (&member.x, &view.x, hidden * 2), (&member.delta, &view.delta, hidden * 2),
                    (&member.route_ids, &view.route_ids, topk * 4),
                    (&member.route_weights, &view.route_weights, topk * 4),
                    (&member.wire, &view.wire, hidden + hidden / 32)] {
                    assert_eq!(actual.buffer.ptr as usize, original.buffer.ptr as usize + first * stride);
                    assert_eq!(actual.buffer.bytes, count * stride);
                }
                // Metadata is rewritten from member-local rows, never sliced through
                // the planar full/SWA RoPE layout or the single-sequence cache scratch.
                assert_eq!(member.rows, view.rows);
                for attention in [MimoAttention::Full, MimoAttention::Sliding] {
                    let a = member.attention_bindings(rope, attention);
                    let b = view.attention_bindings(rope, attention);
                    assert_eq!(a.cos_sin, b.cos_sin);
                    assert_eq!(a.producer_positions, b.producer_positions);
                    assert_eq!(a.attention_positions, b.attention_positions);
                }
                assert_eq!(member.page_table.buffer.ptr, view.page_table.buffer.ptr);
                assert_eq!(member.query.buffer.ptr, view.query.buffer.ptr);
                assert_eq!(member.kv_wide.buffer.ptr, view.kv_wide.buffer.ptr);
                assert_eq!(member.logits.buffer.ptr, view.logits.buffer.ptr);
            }
            assert!(view.member_view(rows, 1, hidden, topk).is_err());
            assert!(view.member_view(0, 0, hidden, topk).is_err());
            assert!(view.member_view(usize::MAX, 2, hidden, topk).is_err());
            assert_eq!(view.query.buffer.ptr, base.query.buffer.ptr);
            assert_eq!(view.attn.buffer.ptr, base.attn.buffer.ptr);
            assert_eq!(view.scratch.buffer.ptr, base.scratch.buffer.ptr);
            assert_eq!(view.kv_step.buffer.ptr, base.kv_step.buffer.ptr);
        }
        let mut all_rows = base.clone();
        all_rows.logits_rows = rows;
        for slot in 0..slots {
            let view = all_rows.unit_view(slot, rows, hidden, rope, topk)?;
            assert_eq!(view.logits.buffer.ptr, all_rows.logits.buffer.ptr, "all-row logits remain one aggregate");
        }
        assert!(base.unit_view(slots, rows, hidden, rope, topk).is_err());
        assert!(base.unit_view(0, rows + 1, hidden, rope, topk).is_err());
        Ok(())
    }

    #[test]
    fn packed_attention_rejects_a_swapped_member_start() -> anyhow::Result<()> {
        use super::*;
        let placements = [MimoPlacement { pages: vec![8, 9], ring: 2, context: None, len: 3, media: None },
            MimoPlacement { pages: vec![10, 11], ring: 4, context: None, len: 70, media: None }];
        let chunks = [(3, 7), (70, 13)];
        let layout = crate::shared::prefill_packing::plan(&chunks, &crate::shared::prefill_packing::Limits {
            rows: 64, chunk_rows: 64, max_context: 128, taps: None })?;
        let mut members = placements.iter().zip(layout).map(|(p, segment)| Ok(PackedMember {
            tables: p.prefill_tables(segment.rows, 128)?, segment, views: Vec::new(), rope: Vec::new(),
        })).collect::<Result<Vec<_>>>()?;
        validate_packed_members(&members, &chunks)?;
        let original = members[0].tables.positions.clone();
        members[0].tables.positions = (70..77).collect();
        assert!(validate_packed_members(&members, &chunks).is_err(), "wrong sequence position must fail before launch");
        members[0].tables.positions = original;
        members[0].segment.first = 7;
        assert!(validate_packed_members(&members, &chunks).is_err(), "wrong packed row window must fail before launch");
        Ok(())
    }

    #[test]
    fn every_windowed_reader_rejects_row_zero_and_adjacent_slot_aliases() -> anyhow::Result<()> {
        use crate::shared::memory::row_window::{RowPlane, RowWindow};
        let rows = 2752;
        for (name, stride) in [("residual", 8192), ("normalized", 8192), ("delta", 8192),
            ("position-and-rope", 520), ("full-kv-slot", 8), ("identity", 8),
            ("ring-slot", 8), ("sequence-start", 4), ("embedding-id", 4),
            ("route-id", 32), ("route-weight", 32), ("fp8-wire", 4224)] {
            let buffer = cuteafd_ffi::CuteafdDeviceBuffer { ptr: 0x100000usize as *mut _,
                bytes: 3 * rows * stride, ..Default::default() };
            let plane = RowPlane::new(buffer, stride)?;
            for slot in 0..3 {
                let window = RowWindow::within(slot * rows..(slot + 1) * rows, 3 * rows)?;
                let reader = plane.window(&window)?;
                assert_eq!(reader.ptr as usize, buffer.ptr as usize + slot * rows * stride, "{name}");
                assert_eq!(reader.bytes, rows * stride, "{name}");
                for wrong in 0..3 {
                    if wrong == slot { continue; }
                    let aliased = plane.window(&RowWindow::within(wrong * rows..(wrong + 1) * rows, 3 * rows)?)?;
                    assert_ne!(reader.ptr, aliased.ptr, "negative control: {name} slot {slot} aliased {wrong}");
                }
                assert!(plane.at(&window, rows + 1).is_err(), "{name} overrun");
            }
            assert!(plane.window(&RowWindow::rows(3 * rows..4 * rows)).is_err(), "{name} reserve overrun");
        }
        Ok(())
    }

    #[test]
    fn decode_peer_slots_never_alias_prefill_receive_planes() {
        for layer in 0..8 { for ffn in [false, true] {
            assert!(super::slot(layer, ffn, true) < 4);
            for unit in 0..3 {
                assert_eq!(super::unit_slot(layer, ffn, unit) / 4, unit + 1);
                assert_ne!(super::slot(layer, ffn, true), super::unit_slot(layer, ffn, unit));
            }
        } }
    }

    #[test]
    fn attention_bindings_keep_absolute_positions_and_independent_kv_slots() {
        use super::{step_input_bindings, MimoAttention};
        for rank in 0..2 {
            for rows in [4096, DECODE_ROWS] { // Prefill and decode/verify/MTP workspace extents.
                let inputs = (0x100000 + rank * 0x100000) as *mut std::ffi::c_void;
                let identity = 0x400000 as *mut std::ffi::c_void;
                let slots = 0x500000 as *mut std::ffi::c_void;
                for attention in [MimoAttention::Full, MimoAttention::Sliding] {
                    let bindings = step_input_bindings(inputs, identity, slots, rows, 64, attention);
                    assert_eq!(bindings.producer_positions, identity);
                    assert_eq!(bindings.attention_positions, inputs);
                    assert_eq!(bindings.kv_slots, if attention == MimoAttention::Full { slots } else { identity });
                    let kind = usize::from(attention == MimoAttention::Sliding);
                    assert_eq!(bindings.cos_sin as usize, inputs as usize + rows * 8 + kind * rows * 64 * 4);
                }
            }
        }
    }

    #[test]
    fn rope_window_reuse_long_short_long_keeps_each_lane_exact() {
        let window = super::RopeWindow::new(64, 1.0e7, 1.0e4);
        let rows = 7;
        let mut lanes = [vec![0; rows * 520], vec![0; rows * 520]];
        let long = [1048575, 999999, 524287, 1048501, 13, 1048107, 262143];
        let short = [1048511, 127];
        for positions in [&long[..], &short[..], &long[..]] {
            for (lane, packed) in lanes.iter_mut().enumerate() {
                let positions: Vec<i64> = positions.iter().map(|&p| p - lane as i64).collect();
                window.fill(&positions, rows, 1 << 20, packed).unwrap();
                for (kind, theta) in [1.0e7, 1.0e4].into_iter().enumerate() {
                    for (row, &p) in positions.iter().enumerate() {
                        assert_eq!(i64::from_ne_bytes(packed[row * 8..row * 8 + 8].try_into().unwrap()), p);
                        let base = rows * 8 + (kind * rows + row) * 64 * 4;
                        for i in 0..32 {
                            let inv = 1.0 / (theta as f32).powf((2 * i) as f32 / 64.0);
                            let angle = p as f32 * inv;
                            for (column, expected) in [(i, angle.cos()), (32 + i, angle.sin())] {
                                let at = base + column * 4;
                                assert_eq!(u32::from_ne_bytes(packed[at..at + 4].try_into().unwrap()), expected.to_bits());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rope_windows_match_original_full_tables_bitwise_at_large_positions() {
        let dim = 64;
        let max_context = 1 << 20;
        let positions = [0, 1, 63, 127, 128, 4095, 32768, 262143, 524287, 999999, 1048575, 128, 0];
        for theta in [1.0e7, 5.0e6] {
            let window = super::RopeWindow::new(dim, theta, 1.0e4);
            let rows = positions.len() + 3;
            let mut packed = vec![0; rows * (8 + 2 * dim * 4)];
            window.fill(&positions, rows, max_context, &mut packed).unwrap();
            for (kind, theta) in [theta, 1.0e4].into_iter().enumerate() {
                // Independent reference: the original full-table generator.
                let inv: Vec<f32> = (0..dim / 2).map(|i|
                    1.0 / (theta as f32).powf((2 * i) as f32 / dim as f32)).collect();
                for (row, &p) in positions.iter().enumerate() {
                    assert_eq!(i64::from_ne_bytes(packed[row * 8..row * 8 + 8].try_into().unwrap()), p);
                    let base = rows * 8 + (kind * rows + row) * dim * 4;
                    for i in 0..dim {
                        let actual = u32::from_ne_bytes(packed[base + i * 4..base + i * 4 + 4].try_into().unwrap());
                        let angle = p as f32 * inv[i % (dim / 2)];
                        let expected = if i < dim / 2 { angle.cos() } else { angle.sin() };
                        assert_eq!(actual, expected.to_bits(), "theta={theta} p={p} i={i}");
                    }
                }
            }
            assert!(window.fill(&[-1], rows, max_context, &mut packed).is_err());
            assert!(window.fill(&[max_context as i64], rows, max_context, &mut packed).is_err());
            assert!(window.fill(&vec![0; rows + 1], rows, max_context, &mut packed).is_err());
        }
    }

    #[test]
    fn fp8_output_scale_operands_match_both_exported_abis() {
        for (decode, expected) in [(true, "w_o_scale"), (false, "w_o_kscale")] {
            let operands = ["attn", "w_o_fp8", scale_operand("w_o", decode).unwrap(), "out", "scratch"];
            assert_eq!(operands, ["attn", "w_o_fp8", expected, "out", "scratch"]);
        }
        for (weight, row, kmajor) in [("w_qkv", "w_qkv_scale", "w_qkv_kscale"),
            ("w_gate_up", "w_gate_up_scale", "w_gate_up_kscale"), ("w_down", "w_down_scale", "w_down_kscale")] {
            assert_eq!(scale_operand(weight, true).unwrap(), row);
            assert_eq!(scale_operand(weight, false).unwrap(), kmajor);
        }
        for decode in [true, false] {
            assert!(scale_operand("w_unregistered", decode).unwrap_err().to_string().contains("no scale operand"));
        }
    }

    #[test]
    fn narrow_prefill_expert_storage_covers_every_decode_descriptor_and_native_program() {
        use cuteafd_ffi::fp8_moe::{Fp8MoeInfo, Fp8MoeWeights};
        let info = Fp8MoeInfo { hidden: 4096, slice: 2048, experts: 256, topk: 8,
            intermediate: 2048, tp: 1, wire_input: false, nvfp4_input: false, swiglu_limit: 0.0, swiglu_alpha: 1.0, swiglu_beta: 0.0,
            activation: cuteafd_ffi::fp8_moe::Fp8MoeActivation::SiluBf16Product,
            projection: cuteafd_ffi::fp8_moe::Fp8MoeProjection::Bf16,
            capacities: vec![16, 64, 4096], scale_convention: cuteafd_ffi::fp8_moe::Fp8MoeScaleConvention::Multiplier, weights: Fp8MoeWeights::Fp8 };
        for decode in [MimoDecodeCapacity::M64, MimoDecodeCapacity::M128] {
            for prefill in [1, 16, 32, 63, 64, 65, 96, 128, 4096] {
                // Local load/scratch, SparkLink negotiation/intake, and warmup
                // all consume this common extent; the native program must fit it.
                let capacity = expert_capacity(prefill, decode);
                let program = info.capacity_for(capacity).unwrap();
                let partial_plane = capacity * info.hidden * 2;
                for decode_rows in 1..=decode.rows() {
                    assert!(decode_rows <= capacity && decode_rows <= program);
                    assert!(decode_rows * info.hidden * 2 <= partial_plane);
                }
                assert!(prefill <= capacity);
                if prefill >= decode.rows() { assert_eq!(capacity, prefill); }
            }
            assert_eq!(expert_capacity(4096, decode), 4096);
        }
        // Narrow units still size the expert extent for every wide verify row.
        assert_eq!(expert_capacity(64, MimoDecodeCapacity::M128), 128);
        let narrow_only = Fp8MoeInfo { capacities: vec![16], ..info };
        assert_eq!(narrow_only.capacity_for(expert_capacity(1, MimoDecodeCapacity::M64)), None);
    }

    #[test]
    fn split_prefill_and_peer_workspaces_use_only_their_attention_heads() {
        let split = MimoAttentionWorkspace::PartitionedHeads { ranks: 2 };
        assert_eq!(attention_workspace_geometry(0, 2, false, true), split);
        assert_eq!(attention_workspace_geometry(1, 2, false, true), split);
        assert_eq!(attention_workspace_geometry(1, 2, true, true), split);
        // The attached peer always contains split shares, even if a future
        // target mix still requires global buffers on the leading GPU.
        assert_eq!(attention_workspace_geometry(1, 2, false, false), split);
    }

    #[test]
    fn lead_decode_and_unsplit_target_workspaces_preserve_global_attention() {
        let global = MimoAttentionWorkspace::Global;
        // MTP uses rank 0's decode workspace and whole-model programs.
        assert_eq!(attention_workspace_geometry(0, 2, true, true), global);
        assert_eq!(attention_workspace_geometry(0, 2, false, false), global);
        assert_eq!(attention_workspace_geometry(0, 1, false, true), global);
        assert_eq!(attention_workspace_geometry(0, 1, true, true), global);
    }

    #[test]
    fn continuous_span_supports_same_cuts_at_one_two_and_three_waves() {
        use crate::shared::prefill_pipeline::sequence_units;
        let span = prefill_span_rows(6144, 1024).unwrap();
        let cuts = sequence_units(span, 1024, 1, 70).unwrap().into_iter().map(|u| u.rows).collect::<Vec<_>>();
        for waves in [2, 3] {
            assert_eq!(sequence_units(span, 1024, waves, 70).unwrap().into_iter().map(|u| u.rows).collect::<Vec<_>>(), cuts);
        }
        assert_eq!(prefill_span_rows(16384, 4096).unwrap(), 16384);
        for invalid in [0, 512, 513, 819, 32768] {
            assert!(prefill_span_rows(invalid, 1024).is_err());
        }
    }

    #[test]
    fn independent_tables_preserve_different_cached_frontiers_and_private_write_pages() {
        // Both own a shared read-only prefix page but append to distinct tail
        // pages/rings at different cached positions; no packed attention rows.
        let a = MimoPlacement { pages: vec![3, 7], ring: 2, context: None, len: PAGE_ROWS, media: None };
        let b = MimoPlacement { pages: vec![3, 9], ring: 7, context: None, len: PAGE_ROWS + 2, media: None };
        let a_table = a.prefill_tables(3, 128).unwrap();
        let b_table = b.prefill_tables(1, 128).unwrap();
        assert_eq!(a_table.positions, [64, 65, 66]);
        assert_eq!(b_table.positions, [66]);
        assert_eq!(a_table.slots, [448, 449, 450]);
        assert_eq!(b_table.slots, [578]);
        assert_eq!(a_table.page_table, [3, 7]);
        assert_eq!(b_table.page_table, [3, 9]);
        assert_eq!(a_table.ring_slots, [576, 577, 578]);
        assert_eq!(b_table.ring_slots, [1858]);
        assert_eq!(a_table.seq_first, [0, 0, 0]);
        assert_eq!(b_table.seq_first, [0]);
        assert_eq!((a_table.table_stride, b_table.table_stride), (0, 0));
        assert_eq!((a.len, b.len), (64, 66));
        assert!(a.prefill_tables(65, 256).is_err(), "unadmitted pages cannot be queued");
        assert!(b.prefill_tables(1, 66).is_err(), "context overflow cannot be queued");
    }
}


#[cfg(test)]
mod decode_extent_tests {
    use super::*;

    #[test]
    fn declared_decode_extent_matches_native_decode_planes() -> Result<()> {
        use cuteafd_loader_mimo_v2::families::mimo_v2::admission::peer_slot_bytes;
        // Both boot capacities: the m64 shipping planes and the m128 (#438) wide ones.
        for decode in [MimoDecodeCapacity::M64, MimoDecodeCapacity::M128] {
            for hidden in [4096, 7168] {
                let actual = decode.rows() * hidden * 2;
                assert_eq!(decode_peer_bytes(hidden, decode)?, actual);
                assert_eq!(peer_slot_bytes(2048, 3, hidden, decode)?[..4], [actual; 4]);
                for topk in [6, 8] {
                    let routes = crate::shared::experts::rtx::pair::PackedRoutes::new(decode.rows(), topk);
                    assert_eq!((decode.rows() * topk * 4).next_multiple_of(16) * 2, routes.bytes);
                }
            }
        }
        Ok(())
    }
}

fn decode_peer_bytes(hidden: usize, decode: MimoDecodeCapacity) -> Result<usize> {
    Ok(cuteafd_loader_mimo_v2::families::mimo_v2::admission::peer_slot_bytes(1, 1, hidden, decode)?[0])
}

#[cfg(test)]
mod bms_route_tests {
    use super::{attention_program, verify_tables, MimoPlacement, PAGE_ROWS};
    use cuteafd_core::{GqaBmsKvLayout, MimoKvLayout, MimoServingKvLayout};
    use cuteafd_loader_mimo_v2::{families::mimo_v2::MimoAttention, families::mimo_v2::MimoKvFormats};

    /// Fields drop in declaration order: the BMS sealers drop before the pools they seal, and
    /// each stream after every owner that launches on it.
    #[test]
    fn sealers_drop_before_their_pools_and_streams_last() {
        let source = include_str!("engine.rs");
        let fields = |name: &str| {
            let body = source.split_once(&format!("struct {name}<'a> {{")).unwrap().1.split_once("\n}\n").unwrap().0;
            body.lines().filter_map(|line| line.trim().trim_start_matches("pub(super) ").trim_start_matches("pub ")
                .split_once(':').map(|(field, _)| field.to_owned())).filter(|field| !field.starts_with("//")).collect::<Vec<_>>()
        };
        let engine = fields("MimoEngine");
        let at = |field: &str| engine.iter().position(|f| f == field).unwrap_or_else(|| panic!("{field} in {engine:?}"));
        assert!(at("bms") < at("peer") && at("bms") < at("kv"));
        assert!(at("graphs") < at("experts") && at("experts") < at("workspace") && at("experts") < at("decode_workspace"),
            "Spark links (experts) must drop after graphs and before workspaces");
        assert_eq!(engine.last().map(String::as_str), Some("stream_owner"));
        assert_eq!(fields("Peer").last().map(String::as_str), Some("stream_owner"));
    }

    /// One launch-rows scratch serves every BMS layer: `attention_on` runs part 0 (the
    /// `qkv_post` writer) before part 1's launch-row seals and attention, layer by layer on the
    /// rank's stream, so a layer's seals precede the next layer's writer.
    #[test]
    fn bms_layer_seals_precede_the_next_layers_writer() -> anyhow::Result<()> {
        use crate::shared::bms_seal::{assert_layer_seal_order, BmsPageSealer, LoggingSealer, PrefillSealer};
        let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sealer = LoggingSealer(log.clone());
        let mut seals = PrefillSealer::default();
        seals.member(2, &[5, 9, 11], 64, 0..130, 130, 0)?;
        // `attention_on`'s part loop over three layers.
        for layer in 0..3 {
            for part in 0..super::ATTENTION_PARTS {
                if part == 1 { seals.before_attention(&sealer as &dyn BmsPageSealer, layer)?; }
                log.borrow_mut().push(if part == 0 { format!("write {layer}") } else { format!("part {part} {layer}") });
                if part == 1 { seals.after_attention(&sealer, layer)?; }
            }
        }
        assert_layer_seal_order(&log.borrow(), 3);
        let source = include_str!("engine.rs");
        let on = source.split_once("    fn attention_on(").unwrap().1.split_once("\n    }\n").unwrap().0;
        let before = on.find("tables.seals.before_attention(sealer, *index)?;").unwrap();
        let part = on.find("self.attention_part(rank, part, w, kv, layer, rows, cap, tables)?;").unwrap();
        let after = on.find("tables.seals.after_attention(sealer, *index)?;").unwrap();
        assert!(on.contains("for part in 0..ATTENTION_PARTS {") && before < part && part < after);
        let writer = source.split_once("    fn attention_part(").unwrap().1;
        assert!(writer.find("if part == 0 {").unwrap() < writer.find("mimo_{k}_qkv_post{tag}").unwrap(), "part 0 is the writer");
        Ok(())
    }

    /// #416: a BMS golden digest (hooked, not forced) of a call completing pages on both sides
    /// of attention hung, rank 1 queued ahead of rank 0's FFN push while its seal-list upload
    /// blocked the host. Hooked and forced BMS steps queue rank 1 behind rank 0's layer.
    #[test]
    fn bms_prefill_steps_queue_rank1_behind_rank0s_layer() -> anyhow::Result<()> {
        let at = |len| MimoPlacement { pages: (0..64).collect(), ring: 1, context: None, len, media: None };
        // 64..2816 (the hung step: seals before and after attention), 0..2752 (likewise), 0..64
        // (after only).
        for (len, rows) in [(64, 2752), (0, 2752), (0, 64)] {
            let placement = at(len);
            let mut tables = placement.prefill_tables(rows, 1 << 20)?;
            assert!(super::peer_runs_ahead(false, &tables), "records without seals run ahead");
            tables.seals = super::super::bms::launch_seals(&placement, len..len + rows, len + rows)?;
            assert!(!tables.seals.is_empty());
            assert!(!super::peer_runs_ahead(false, &tables) && !super::peer_runs_ahead(true, &tables), "{len}+{rows}");
        }
        assert!(!super::peer_runs_ahead(true, &at(0).prefill_tables(64, 1 << 20)?), "teacher forcing never runs ahead");
        let source = include_str!("engine.rs");
        let step = source.split_once("    fn step_inner(").unwrap().1.split_once("\n    }\n").unwrap().0;
        assert!(step.contains("let ahead = peer_runs_ahead(forced.is_some(), tables);"));
        Ok(())
    }

    #[test]
    fn bms_verify_of_every_width_runs_the_decode_route_and_stages_every_row() {
        let kv = MimoKvFormats { full: MimoServingKvLayout::Bms(GqaBmsKvLayout::I4m), sliding: MimoKvLayout::I8.into() };
        let tag = kv.record_layout(MimoAttention::Full).program_tag();
        for width in 1..=64 {
            // A verify anchored at 64 with `width - 1` drafts (the clamp allows up to 63).
            let placement = MimoPlacement { pages: vec![5, 9], ring: 2, context: None, len: 64, media: None };
            let tables = verify_tables(&[(&placement, width)], 2, 1 << 20, true).unwrap();
            assert!(tables.decode && tables.seals.is_empty(), "verify seals after the host commit, never inside");
            assert_eq!(attention_program("full", tag, &tables, "m64"), "mimo_full_attention_kv_i4m_decode_m64");
            assert_eq!(tables.bms_slots, vec![2; width]);
            assert_eq!(tables.slots, (0..width as i64).map(|row| 9 * PAGE_ROWS as i64 + row).collect::<Vec<_>>());
        }
        // Other records stage nothing, on the same route.
        let placement = MimoPlacement { pages: vec![5], ring: 2, context: None, len: 3, media: None };
        let tables = verify_tables(&[(&placement, 4)], 1, 1 << 20, false).unwrap();
        assert!(tables.bms_slots.is_empty());
        assert_eq!(attention_program("full", "_kvint8", &tables, "m64"), "mimo_full_attention_kvint8_decode_m64");
    }

    /// GPU-memory prefill ingress invariants for MiMo V2 (both V2 Flash and V2.6 Pro,
    /// FP8 K32 `wire` only; BF16 `x` stays host-staged):
    /// - Whole backing allocations cover host pages with unchanged `MimoWorkspaceLayout`
    ///   device byte counts;
    /// - Every prefill slot maps into ONE registered `RequestPlane` region at disjoint
    ///   byte offsets `slot * rows * stride`;
    /// - Odd non-page-aligned diagnostic row counts and size mismatches fall back cleanly
    ///   to `None` (staged);
    /// - `prefill_schedule` never touches a slot while its Spark wave is in flight;
    /// - `wave_send` routes FP8 prefill through `send_from` and keeps decode and BF16 on `send`.
    #[test]
    fn mimo_gpu_prefill_ingress_regions_drop_order_and_slot_safety() -> anyhow::Result<()> {
        use super::{prefill_slot_request_planes, ExpertInput};
        use crate::shared::memory::DeviceAllocation;
        use crate::shared::prefill_pipeline::{prefill_schedule, sequence_units, FfnRoute, Step};
        use cuteafd_loader_mimo_v2::families::mimo_v2::{MimoAttentionWorkspace, MimoExpertInput, MimoPrefillOutput,
            MimoV2Config, MimoWorkspaceLayout, MimoWorkspaceOptions};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 40)?;
        let make_cfg = |family: &str| -> anyhow::Result<MimoV2Config> {
            let v = match family {
                "mimo" => serde_json::json!({
                    "model_type": "mimo_v2_flash", "vocab_size": 152576, "hidden_size": 4096, "num_hidden_layers": 48,
                    "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 192, "v_head_dim": 128,
                    "swa_num_attention_heads": 64, "swa_num_key_value_heads": 8, "swa_head_dim": 192,
                    "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 5000000,
                    "swa_rope_theta": 10000, "sliding_window": 128, "sliding_window_size": 128,
                    "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false,
                    "intermediate_size": 16384, "n_routed_experts": 256, "num_experts_per_tok": 8,
                    "moe_intermediate_size": 2048, "layernorm_epsilon": 1e-5, "attention_value_scale": 0.707,
                }),
                "mimof" => serde_json::json!({
                    "model_type": "mimo_v2", "vocab_size": 152576, "hidden_size": 4096, "num_hidden_layers": 48,
                    "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 192, "v_head_dim": 128,
                    "swa_num_attention_heads": 64, "swa_num_key_value_heads": 8, "swa_head_dim": 192,
                    "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 10000000,
                    "swa_rope_theta": 10000, "sliding_window": 128, "sliding_window_size": 128,
                    "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false,
                    "intermediate_size": 16384, "n_routed_experts": 256, "num_experts_per_tok": 8,
                    "moe_intermediate_size": 2048, "layernorm_epsilon": 1e-6, "attention_value_scale": 0.707,
                    "moe_router_dtype": "bfloat16",
                }),
                "mimop" => serde_json::json!({
                    "model_type": "mimo_v2", "vocab_size": 152576, "hidden_size": 6144, "num_hidden_layers": 70,
                    "num_attention_heads": 128, "num_key_value_heads": 8, "head_dim": 192, "v_head_dim": 128,
                    "swa_num_attention_heads": 128, "swa_num_key_value_heads": 8, "swa_head_dim": 192,
                    "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 10000000,
                    "swa_rope_theta": 10000, "sliding_window": 128, "sliding_window_size": 128,
                    "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false,
                    "intermediate_size": 16384, "n_routed_experts": 384, "num_experts_per_tok": 8,
                    "moe_intermediate_size": 2048, "layernorm_epsilon": 1e-5, "attention_value_scale": 0.612,
                }),
                _ => unreachable!(),
            };
            let cfg = MimoV2Config::from_hf(&v)?;
            assert_eq!(cfg.program_family()?, family);
            Ok(cfg)
        };
        for family in ["mimo", "mimof", "mimop"] {
            let cfg = make_cfg(family)?;
            let hidden = cfg.hidden;
            for expert_input in [ExpertInput::Fp8, ExpertInput::Bf16Decode] {
                assert!(!expert_input.bf16(false));
                let stride = hidden + hidden / 32;
                for waves in 1..=4usize {
                    for rows in [64usize, 256, 2048, 2752, 4096] {
                        let layout = MimoWorkspaceLayout::new(&cfg, MimoWorkspaceOptions {
                            rows: rows as u64, waves: waves as u64, decode: false, lead: true,
                            with_head: true, spark: true, max_context: 131072,
                            expert_input: MimoExpertInput::from(expert_input),
                            pool_pages: 2048, kv_cache: MimoKvFormats::default(),
                            attention: MimoAttentionWorkspace::Global,
                            prefill_output: MimoPrefillOutput::LastRow,
                            native_scratch_bytes: 256, head_workspace_bytes: 256,
                        })?;
                        let plane_bytes = layout.wire as usize;
                        assert_eq!(plane_bytes, waves * rows * stride);
                        let owner = DeviceAllocation::new(&library, plane_bytes, crate::shared::memory::TEST)?;
                        // SAFETY: test-only fixture allocation; no RDMA transfer is posted.
                        let planes = unsafe { prefill_slot_request_planes(owner.buffer, waves, rows * stride, "wire") };
                        assert_eq!(planes.len(), waves);
                        for (slot, plane) in planes.iter().enumerate() {
                            let plane = plane.as_ref().unwrap_or_else(|| {
                                panic!("{family} hidden={hidden} {waves}x{rows} slot {slot} must be page-contained")
                            });
                            assert_eq!(plane.region().ptr, owner.buffer.ptr);
                            assert_eq!(plane.region().bytes, plane_bytes);
                            assert_eq!(plane.offset(), slot * rows * stride);
                            assert_eq!(plane.slice().bytes, rows * stride);
                        }
                    }
                }
            }
        }
        // Odd diagnostic row count and size mismatch fall back cleanly to staged (`None`).
        let odd_owner = DeviceAllocation::new(&library, 300 * 4224, crate::shared::memory::TEST)?;
        let odd_planes = unsafe { prefill_slot_request_planes(odd_owner.buffer, 1, 300 * 4224, "wire") };
        assert!(odd_planes[0].is_none());
        let mismatch_planes = unsafe { prefill_slot_request_planes(odd_owner.buffer, 2, 300 * 4224, "wire") };
        assert_eq!(mismatch_planes.len(), 2);
        assert!(mismatch_planes.iter().all(Option::is_none));

        // Write-before-reply-landed safety across MiMo V2's 48 layers (layer 0 dense + MoE).
        for waves in 1..=4usize {
            let units = sequence_units(waves * 2752 + 512, 2752, waves, 48)?;
            for onboarded in [0usize, 8, 24] {
                let routes: Vec<_> = (0..48).map(|l| if l == 0 || l <= onboarded {
                    FfnRoute::Local
                } else { FfnRoute::Spark }).collect();
                let mut inflight: Vec<Option<(usize, usize)>> = vec![None; waves];
                let mut fifo = std::collections::VecDeque::new();
                for step in prefill_schedule(&routes, &units, waves)? {
                    match step {
                        Step::Begin { unit } | Step::Attention { unit, .. } | Step::Local { unit, .. } => {
                            let slot = units[unit].slot;
                            assert!(inflight[slot].is_none(),
                                "step {step:?} rewrites slot {slot}'s x/wire while {:?} is in flight", inflight[slot]);
                        }
                        Step::Send { layer, unit } => {
                            let slot = units[unit].slot;
                            assert!(inflight[slot].is_none(),
                                "Send({layer}, {unit}) overwrites slot {slot} while {:?} is in flight", inflight[slot]);
                            inflight[slot] = Some((unit, layer));
                            fifo.push_back((unit, layer));
                        }
                        Step::Land { layer, unit } => {
                            assert_eq!(fifo.pop_front(), Some((unit, layer)));
                            assert_eq!(inflight[units[unit].slot].take(), Some((unit, layer)));
                        }
                        Step::End { unit } | Step::Commit { unit } => {
                            assert!(inflight[units[unit].slot].is_none());
                        }
                    }
                }
                assert!(fifo.is_empty() && inflight.iter().all(Option::is_none));
            }
        }

        let source = include_str!("engine.rs");
        let send = &source[source.find("    fn wave_send(").unwrap()..source.find("    fn wave_land(").unwrap()];
        assert!(send.contains("kind == ExpertV2SourceKind::Prefill && !bf16_input"));
        assert!(send.contains("exchange.send_from("));
        assert!(send.contains("exchange.send("), "decode, BF16, and odd diagnostic units must stay staged");
        Ok(())
    }
}
