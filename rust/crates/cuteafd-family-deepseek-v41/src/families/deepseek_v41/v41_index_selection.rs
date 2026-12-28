//! Bounded, captured index selection and snapshot-checked candidate sharing.
use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_compressor::{IndexBinding, IndexProposal, IndexScoreGeometry};
use crate::families::deepseek_v41::v41_index_query::{IndexQueryOutput, IndexQueryGeometry};
use crate::families::deepseek_v41::v41_core_matrix::Step;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, HostAllocation, LayerStaging, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary, V41CandidateBlocks, V41IndexScores, V41IndexTopK,
};
use crate::shared::memory::row_window::{RowWindow, ScratchGuard};

#[cfg(feature = "private-top512")]
mod fused;

#[cfg(test)]
thread_local! {
    pub(super) static SKIP_ACQUIRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
use std::{cell::Cell, ffi::c_void, marker::PhantomData, rc::Rc};
const WIDTH: usize = 16384;
const BLOCKS: usize = WIDTH / 8;
const DECODE_WIDTH_BUCKET: usize = 512;
const AUDIT_WIDTH: usize = 2048;
const AUDIT_SOURCE_BYTES: usize = 2048 * 68;

fn metadata_staging_bytes(rows: usize) -> usize { rows * 56 }

fn stage_metadata(staging: &mut [u8], metadata: &[[u64; 6]]) -> Result<()> {
    let rows = metadata.len();
    ensure!(staging.len() >= metadata_staging_bytes(rows), "index metadata staging too small");
    for (i, m) in metadata.iter().enumerate() {
        for (j, value) in m.iter().enumerate() {
            staging[i * 48 + j * 8..i * 48 + j * 8 + 8].copy_from_slice(&value.to_ne_bytes());
        }
        staging[rows * 48 + i * 8..rows * 48 + i * 8 + 8].copy_from_slice(&m[1].to_ne_bytes());
    }
    Ok(())
}

struct AsyncAuditRow<'a> {
    host: HostAllocation<'a>,
    pending: Option<(usize, usize, usize, String)>,
}
struct AsyncAudit<'a> {
    metadata: DeviceAllocation<'a>,
    scores: DeviceAllocation<'a>,
    layers: Vec<AsyncAuditRow<'a>>,
    score_bytes: usize,
}
impl<'a> AsyncAudit<'a> {
    fn new(library: &'a NativeLibrary, capacity: usize) -> Result<Option<Self>> {
        if !std::env::var_os("CUTEAFD_V41_INDEX_AUDIT").is_some_and(|v| v == "async") {
            return Ok(None);
        }
        let score_bytes = capacity * AUDIT_WIDTH * 4;
        Ok(Some(Self {
            metadata: DeviceAllocation::new(library, capacity * 48, Tag::workspace("v41/index-audit"))?,
            scores: DeviceAllocation::new(library, score_bytes, Tag::workspace("v41/index-audit"))?,
            layers: (0..8).map(|_| Ok(AsyncAuditRow {
                host: HostAllocation::new(library, score_bytes * 2 + capacity * 48
                    + AUDIT_SOURCE_BYTES * 2 + 32768, Tag::staging("v41/index-audit"))?, pending: None,
            })).collect::<Result<_>>()?,
            score_bytes,
        }))
    }
}

fn causal_only(width: usize, tiles: usize, use_candidates: bool, audit: bool) -> bool {
    width <= 512 && tiles == 1 && !use_candidates && !audit
}

// Decoder replay has separate source and follower banks. Each sees its first
// layer only once per request. Storage construction already initializes the
// AOT scorer and binds the optional fused selector before any recording.
fn first_replay_capture(step: Step, layer: usize, rows: usize, audit: bool) -> bool {
    step == Step::Prefill && layer >= 20
        && rows == cuteafd_core::coordinator_programs::V41_DECODER_REPLAY_ROWS as usize && !audit
}

fn tile_width(max_length: usize, bucket: usize) -> usize {
    max_length.max(1).div_ceil(bucket).saturating_mul(bucket).min(WIDTH)
}

#[derive(Debug, PartialEq, Eq)]
struct ScoreGroup {
    request: usize,
    offset: usize,
    rows: usize,
    binding: [usize; 10],
}

fn extend_score_groups(groups: &mut Vec<ScoreGroup>, request: usize, rows: usize, binding: [usize; 10]) {
    if let Some(last) = groups.last_mut() {
        if last.binding == binding { last.rows += rows; return; }
    }
    let offset = groups.last().map_or(0, |last| last.offset + last.rows);
    groups.push(ScoreGroup { request, offset, rows, binding });
}

fn selection_fingerprint(query: &IndexQueryGeometry, groups: &[ScoreGroup],
    shared: Option<CuteafdDeviceBuffer>, rows: usize, tiles: usize, width: usize,
    use_candidates: bool) -> Result<Vec<usize>> {
    let mut key = vec![query.layer, rows, query.packed.ptr as usize,
        query.scales.ptr as usize, query.head_weights.ptr as usize];
    for group in groups { key.push(group.rows); key.extend(group.binding); }
    if query.layer > 20 { key.push(shared.context("candidate blocks missing")?.ptr as usize); }
    key.extend([width, usize::from(use_candidates), if query.layer > 20 { 1 } else { tiles }]);
    Ok(key)
}

pub struct SelectionRequest<'a> {
    pub proposal: &'a IndexProposal<'a>,
    /// Increasing query token positions, in the query producer's row order.
    pub positions: &'a [u64],
}
pub struct IndexSelectionOutput<'a> {
    origin: Option<QueryBinding>,
    /// Logical compressed row IDs, sorted ascending, padded with -1. No window offset.
    pub selected: CuteafdDeviceBuffer,
    pub rows: usize,
    layer: usize,
    blocks: Option<CuteafdDeviceBuffer>,
    bindings: &'a [(IndexBinding, u64)],
    _sources: PhantomData<&'a ()>,
}
struct Ready {
    origin: Option<QueryBinding>,
    layer: usize,
    rows: usize,
    bindings: Vec<(IndexBinding, u64)>,
}
impl IndexSelectionOutput<'_> {
    /// Reuse logical row selections on a peer without changing their snapshot
    /// identity. Candidate blocks remain private to the original index producer.
    /// # Safety
    /// Selected contains an exact copy of this output on the consumer device.
    /// Order publication before consumption and retain its allocation until all
    /// consumers drain, including cold graph preparation and cancellation.
    pub unsafe fn peer_attention(&self, selected: CuteafdDeviceBuffer) -> Result<IndexSelectionOutput<'_>> {
        ensure!(selected.device_id >= 0 && selected.device_id != self.selected.device_id
            && !selected.ptr.is_null() && selected.flags == 0
            && self.rows.checked_mul(2048) == Some(selected.bytes),
            "peer selection storage differs");
        Ok(IndexSelectionOutput { origin: self.origin, selected, rows: self.rows,
            layer: self.layer, blocks: None, bindings: self.bindings, _sources: PhantomData })
    }
    #[cfg(test)]
    pub fn candidate_blocks(&self) -> Option<CuteafdDeviceBuffer> { self.blocks }
    pub fn validate_query(&self, query: QueryBinding) -> Result<()> {
        let origin = self.origin.context("selection has no query origin")?;
        ensure!(
            origin.layer() == self.layer && (query.layer() != self.layer || origin == query),
            "selection query snapshot differs"
        );
        Ok(())
    }

    /// Bind an attention row to the exact source execution and token used by
    /// selection. Intermediate layers reuse their nearest index producer.
    pub fn validate_attention(&self, layer: usize, bindings: &[(IndexBinding, u64)]) -> Result<()> {
        let producer = [2, 8, 14, 20, 24, 28, 32, 36]
            .into_iter()
            .rev()
            .find(|&n| n <= layer);
        ensure!(
            layer < 40
                && producer == Some(self.layer)
                && self.bindings == bindings
                && self.rows == bindings.len(),
            "attention selection layer, snapshot or row order differs"
        );
        Ok(())
    }
}
/// Shared selection storage (`row_window` contract).
/// Row planes: buffer 9 (selected IDs reused by attention until the next index
/// producer) in both source and follower, and buffer 12 in the source (candidate
/// blocks retained through later reindex hooks). Follower blocks are unused and
/// unit-sized. A scratch guard cannot protect readers in those future hooks.
/// Scratch: 0 metadata, 1 lengths, 2 tile offsets, 3 candidate IDs, 4 scores,
/// 5 block scores, 6 block IDs, 7 top-k state, 8 top-k workspace,
/// 10 block top-k state and 11 block workspace. All are written and fully
/// consumed within one selection hook on this shared stream. Source/reindex
/// also share that stream and guard: source/reindex order within a unit is the
/// stream's order; release once after the hook's last fork reader joins.
/// Per slot: LayerStaging pinned uploads, graph/phase/bindings and optional
/// diagnostic AsyncAudit (including its pinned per-layer snapshots).
pub struct IndexSelectionStorage<'a> {
    // Drop the binding after the storage drain but before its borrowed stream.
    #[cfg(feature = "private-top512")]
    fused: Option<Rc<cuteafd_ffi::v41_selection::Binding<'a>>>,
    guard: Rc<ScratchGuard<'a>>,
    retained_blocks: bool,
    step: Step,
    stream: Rc<LoadStream<'a>>,
    buffers: Vec<Rc<DeviceAllocation<'a>>>,
    score: V41IndexScores<'a>,
    top: V41IndexTopK<'a>,
    candidates: V41CandidateBlocks<'a>,
    rows: usize,
    unit: usize,
}
impl Drop for IndexSelectionStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: the shared stream and all its storage are still live.
        crate::shared::decode_graph::fatal_drain(unsafe {
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }.map_err(Into::into), "index selection storage");
    }
}
pub struct IndexSelectionWave<'a> {
    storage: Rc<IndexSelectionStorage<'a>>,
    window: RowWindow,
    shared_scratch_busy: Option<Rc<Cell<bool>>>,
    /// Per-layer pinned metadata and lengths (see `LayerStaging`).
    staging: LayerStaging<'a>,
    capacity: usize,
    graph: Option<(*mut c_void, Vec<usize>)>,
    graphs: crate::shared::decode_graph::GraphBank<Vec<usize>, crate::shared::decode_graph::GraphOwner<'a, ()>>,
    capture_ticket: Option<crate::shared::decode_graph::CaptureTicket>,
    ready: Option<Ready>,
    pending: Option<Ready>,
    in_flight: bool,
    /// A live eager enqueue initializes native modules/workspaces outside capture.
    /// Its result is consumed normally; the next invocation follows lane ordering.
    warmed: bool,
    audit: bool,
    async_audit: Option<AsyncAudit<'a>>,
    selection_dump: Option<std::sync::Arc<crate::shared::selection_dump::SelectionDump>>,
}
fn slice(mut b: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> CuteafdDeviceBuffer {
    debug_assert!(offset + bytes <= b.bytes);
    b.ptr = unsafe { b.ptr.cast::<u8>().add(offset).cast() };
    b.bytes = bytes;
    b
}
fn selection_view(window: &RowWindow, retained_blocks: bool, i: usize,
    buffer: CuteafdDeviceBuffer) -> CuteafdDeviceBuffer {
    match i {
        9 => window.apply(buffer, 2048),
        12 if retained_blocks => window.apply(buffer, 8192),
        _ => buffer,
    }
}
impl<'a> IndexSelectionWave<'a> {
    fn sizes(capacity: usize) -> Result<[usize; 13]> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid index selection capacity"
        );
        Ok([
            48,
            8,
            8,
            WIDTH * 8,
            WIDTH * 4,
            BLOCKS * 4,
            BLOCKS * 8,
            4096,
            V41IndexTopK::scratch_bytes(1, WIDTH)?,
            2048,
            16384,
            V41IndexTopK::block_scratch_bytes(1, BLOCKS)?,
            8192,
        ]
        .map(|n| n * capacity))
    }
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        Ok(Self::sizes(capacity)?.iter().sum())
    }
    pub fn storage_bytes(rows: usize, unit: usize) -> Result<usize> {
        Ok(cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::index_selection_storage_bytes(
            rows as u64, unit as u64)?[0] as usize)
    }
    pub fn follower_storage_bytes(rows: usize, unit: usize) -> Result<usize> {
        Ok(cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::index_selection_storage_bytes(
            rows as u64, unit as u64)?[1] as usize)
    }
    pub fn storage(library: &'a NativeLibrary, rows: usize, unit: usize, readers: &[i32],
        step: Step) -> Result<Rc<IndexSelectionStorage<'a>>> {
        Self::storage_bytes(rows, unit)?;
        let sizes = Self::sizes(unit)?;
        let stream = Rc::new(LoadStream { library, raw: library.cuda_stream_create()? });
        Ok(Rc::new(IndexSelectionStorage {
            #[cfg(feature = "private-top512")]
            // SAFETY: every storage retains this writer until after binding drop.
            // The library owns the module and stays ready through graph teardown.
            fused: match step {
                // One CTA per query trades parallelism for less score traffic.
                // Keep the parallel scorer for decode and speculative verify,
                // independent of the live batch width and graph bucket.
                Step::Decode => None,
                Step::Prefill => Some(Rc::new(unsafe { library.v41_selector()?.bind(stream.raw)? })),
            },
            guard: Rc::new(ScratchGuard::new(library, readers)?), retained_blocks: true, step,
            stream,
            buffers: sizes.into_iter().enumerate().map(|(i, bytes)| {
                DeviceAllocation::new(library, match i {
                    9 => rows * 2048,
                    12 => rows * 8192,
                    _ => bytes,
                }, Tag::workspace("v41/index-selection")).map(Rc::new)
            }).collect::<Result<_>>()?,
            score: library.v41_index_scores()?, top: library.v41_index_topk()?,
            candidates: library.v41_candidate_blocks()?, rows, unit,
        }))
    }
    pub fn on_storage(storage: Rc<IndexSelectionStorage<'a>>) -> Result<Self> {
        let library = storage.stream.library;
        let capacity = storage.unit;
        ensure!(library.cuda_get_device()? == storage.buffers[0].buffer.device_id,
            "index selection storage device differs");
        Ok(Self {
            storage, window: RowWindow::NONE, shared_scratch_busy: None,
            staging: LayerStaging::new(library, metadata_staging_bytes(capacity), 40, "v41/index-metadata")?, capacity,
            graph: None, graphs: crate::shared::decode_graph::GraphBank::with_family("deepseek_v41"),
            capture_ticket: None,
            ready: None, pending: None, in_flight: false, warmed: false,
            audit: std::env::var_os("CUTEAFD_V41_INDEX_AUDIT").is_some_and(|v| v == "1"),
            async_audit: AsyncAudit::new(library, capacity)?,
            selection_dump: crate::shared::selection_dump::shared("deepseek_v41")?,
        })
    }
    pub fn new(library: &'a NativeLibrary, capacity: usize, budget: usize) -> Result<Self> {
        ensure!(Self::device_bytes(capacity)? <= budget, "index selection exceeds budget");
        Self::on_storage(Self::storage(library, capacity, capacity, &[library.cuda_get_device()?], Step::Decode)?)
    }
    /// Only selected IDs and source candidate blocks survive another stage.
    pub fn shared_device_bytes(capacity: usize) -> Result<usize> {
        let sizes = Self::sizes(capacity)?;
        Ok(sizes[9] + sizes[12])
    }
    /// A follower keeps independent row planes but shares all hook-local scratch
    /// and the source stream, so queued hooks are device-ordered across slots.
    pub fn follower_storage(source: &Rc<IndexSelectionStorage<'a>>) -> Result<Rc<IndexSelectionStorage<'a>>> {
        let library = source.stream.library;
        ensure!(library.cuda_get_device()? == source.buffers[0].buffer.device_id,
            "shared index workspace device differs");
        let buffers = source.buffers.iter().enumerate().map(|(i, allocation)| {
            if [9, 12].contains(&i) { DeviceAllocation::new(library,
                if i == 9 { source.rows * 2048 } else { source.unit * 8192 }, Tag::workspace("v41/index-selection")).map(Rc::new) }
            else { Ok(allocation.clone()) }
        }).collect::<Result<_>>()?;
        Ok(Rc::new(IndexSelectionStorage {
            #[cfg(feature = "private-top512")]
            fused: source.fused.clone(),
            guard: source.guard.clone(), retained_blocks: false, step: source.step,
            stream: source.stream.clone(), buffers, rows: source.rows, unit: source.unit,
            score: library.v41_index_scores()?, top: library.v41_index_topk()?,
            candidates: library.v41_candidate_blocks()?,
        }))
    }
    pub fn sharing_scratch(source: &mut Self, budget: usize) -> Result<Self> {
        ensure!(!source.in_flight && source.shared_scratch_busy.is_none(), "index scratch already shared or pending");
        source.storage.stream.require_complete()?;
        ensure!(Self::follower_storage_bytes(source.storage.rows, source.storage.unit)? <= budget,
            "shared index outputs exceed budget");
        let mut value = Self::on_storage(Self::follower_storage(&source.storage)?)?;
        value.window = source.window.clone();
        let busy = Rc::new(Cell::new(false));
        source.shared_scratch_busy = Some(busy.clone());
        value.shared_scratch_busy = Some(busy);
        Ok(value)
    }
    #[cfg(test)]
    pub(super) fn scratch_stream(&self) -> *mut std::ffi::c_void { self.storage.stream.raw }
    pub fn release_scratch(&self) -> Result<()> { self.storage.guard.release() }
    fn acquire_scratch(&self) -> Result<()> {
        #[cfg(test)]
        if SKIP_ACQUIRE.with(|skip| skip.get()) { return Ok(()); }
        // SAFETY: source and follower share this live writer stream.
        unsafe { self.storage.guard.acquire(self.storage.stream.raw) }
    }
    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        crate::shared::memory::row_window::require_rest(self.in_flight || self.ready.is_some(), "index selection", "a selection is in flight or unconsumed")?;
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows
                && range.len() <= self.capacity, "selection window outside reserve or unit");
        }
        self.window = window;
        Ok(())
    }
    fn b(&self, i: usize) -> CuteafdDeviceBuffer {
        selection_view(&self.window, self.storage.retained_blocks, i,
            self.storage.buffers[i].buffer)
    }
    fn synchronize(&self) -> Result<()> {
        unsafe { self.storage.stream.library.cuda_stream_synchronize(self.storage.stream.raw) }
    }
    /// Invalidate published selections without discarding immutable launch shapes.
    pub fn restart(&mut self) -> Result<()> {
        ensure!(!self.in_flight, "index selection pending");
        self.ready = None;
        self.graph = None;
        Ok(())
    }
    pub fn startup_outputs(&self) -> (CuteafdDeviceBuffer, CuteafdDeviceBuffer) {
        (self.b(9), self.b(12))
    }
    pub fn startup_key(&self, query: &IndexQueryGeometry, source: IndexScoreGeometry,
        shared: Option<CuteafdDeviceBuffer>, rows: usize) -> Result<Vec<usize>> {
        ensure!(rows > 0 && rows <= self.capacity && !self.window.is_windowed()
            && query.packed.bytes == rows * 2048 && query.scales.bytes == rows * 128
            && query.head_weights.bytes == rows * 64 && source.capacity == rows,
            "startup index geometry differs");
        let mut groups = Vec::new();
        extend_score_groups(&mut groups, 0, rows, source.binding());
        selection_fingerprint(query, &groups, shared, rows, 1, DECODE_WIDTH_BUCKET, false)
    }
    /// Record stable allocation geometry, never proposal/snapshot identities.
    /// # Safety
    /// Inputs are real admitted owner allocations and remain pinned until all
    /// graphs retire. Recording must never execute their uninitialized contents.
    pub unsafe fn capture_startup(&mut self, query: &IndexQueryGeometry,
        source: IndexScoreGeometry, shared: Option<CuteafdDeviceBuffer>, rows: usize) -> Result<()> {
        let key = self.startup_key(query, source, shared, rows)?;
        ensure!(!self.in_flight && self.ready.is_none()
            && self.graphs.get(&key).is_none(), "startup index key unavailable");
        self.storage.stream.require_complete()?;
        let mut groups = Vec::new();
        extend_score_groups(&mut groups, 0, rows, source.binding());
        let Some(mut ticket) = self.graphs.cache_ticket(&key, super::graph_policy::pinned_shape(self.storage.buffers[0].buffer.device_id, rows as u32), None)
            else { return Ok(()) };
        // SAFETY: only commands are recorded; real metadata is uploaded before replay.
        let captured = unsafe { crate::shared::decode_graph::capture(self.storage.stream.library, self.storage.stream.raw, &mut ticket,
            || self.enqueue(query, &[source], &groups, shared, rows, 1, DECODE_WIDTH_BUCKET, false)) }?;
        let Some((graph, nodes, width, spans, _)) = captured else { return Ok(()) };
        if let Err(error) = self.insert_graph(graph, key, ticket, nodes as u64, width, spans) {
            // SAFETY: insertion failed before taking executable ownership.
            unsafe { self.storage.stream.library.cuda_graph_exec_destroy(graph)?; }
            return Err(error);
        }
        Ok(())
    }
    pub fn visit_graph_banks(&mut self,
        f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn crate::shared::decode_graph::CacheAttached) -> Result<()>,
    ) -> Result<()> {
        f(self.storage.buffers[0].buffer.device_id, "index_selection", false, &mut self.graphs)
    }
    fn select_graph(&mut self, fingerprint: &[usize]) -> Result<bool> {
        self.graph = None;
        self.capture_ticket = None;
        let key = fingerprint.to_vec();
        if let Some(owner) = self.graphs.cached_launch(&key) {
            self.graph = Some((owner.raw, key));
            return Ok(true);
        }
        self.capture_ticket = self.graphs.cache_ticket(&key,
            super::graph_policy::pinned_shape(self.storage.buffers[0].buffer.device_id, fingerprint[1] as u32)
                && fingerprint[fingerprint.len()-3] == DECODE_WIDTH_BUCKET, None);
        if self.capture_ticket.is_none() {
            super::graph_policy::note_miss(format!("index_selection rows={} width={}", fingerprint[1], fingerprint[fingerprint.len()-3]), self.graphs.miss_site(),
                || format!("key={fingerprint:?} cache admission"));
        }
        Ok(self.capture_ticket.is_some())
    }
    fn insert_graph(&mut self, graph: *mut c_void, fingerprint: Vec<usize>, ticket: crate::shared::decode_graph::CaptureTicket, nodes: u64, width: usize, spans: bool) -> Result<()> {
        let device = self.storage.stream.library.cuda_get_device()?;
        // SAFETY: request/cache proposals and wave storage remain pinned by the lane.
        let owner = unsafe { crate::shared::decode_graph::GraphOwner::new(self.storage.stream.library, device, graph, ())? };
        tracing::debug!(target: "cuteafd::graph_capture", site="index_selection", device,
            bank=self as *const Self as usize, key=?fingerprint, "native binding graph captured");
        crate::shared::decode_graph::census::capture_device_key("deepseek_v41", "index_selection",
            &self.graphs as *const _ as usize, device, None, &fingerprint, graph);
        self.graphs.cache_commit(fingerprint.clone(), owner, ticket, nodes, width, spans);
        self.graph = Some((graph, fingerprint));
        Ok(())
    }
    pub fn clear_graph(&mut self) -> Result<()> {
        ensure!(!self.in_flight, "index selection pending");
        self.ready = None;
        self.storage.stream.require_complete()?;
        self.graph = None;
        self.capture_ticket = None;
        self.graphs.cache_clear_drained();
        Ok(())
    }
    unsafe fn enqueue(
        &self,
        query: &IndexQueryGeometry,
        sources: &[IndexScoreGeometry],
        groups: &[ScoreGroup],
        shared: Option<CuteafdDeviceBuffer>,
        rows: usize,
        tiles: usize,
        width: usize,
        use_candidates: bool,
    ) -> Result<()> {
        let source = query.layer == 20;
        let follower = use_candidates;
        let stream = self.storage.stream.raw;
        // The bucket and tile count are part of the graph key. Read each
        // row's live length on device, including zero-length step-2 prefixes.
        // Both diagnostic modes still need the original score scratch.
        if causal_only(width, tiles, follower, self.audit || self.async_audit.is_some()) {
            // SAFETY: matching compressor proposals cover the full causal prefix.
            // The retained ID windows and staged lengths are disjoint and ordered.
            return unsafe { self.storage.top.causal(self.b(1), self.b(9),
                source.then(|| self.b(12)), rows, stream) };
        }
        let passes = if follower { 1 } else { tiles };
        for tile in 0..passes {
            unsafe {
                if follower {
                    self.storage.candidates.expand(
                        shared.context("candidate blocks missing")?,
                        self.b(1),
                        self.b(3),
                        rows,
                        stream,
                    )?;
                } else {
                    self.storage.candidates.tile(
                        self.b(3),
                        self.b(2),
                        rows,
                        width,
                        (tile * width) as u64,
                        stream,
                    )?;
                }
                for group in groups {
                    let (offset, n) = (group.offset, group.rows);
                    let p = sources[group.request];
                    let slots = p.pool_rows.bytes / 8;
                    let stride = p.pool_pages.bytes / (slots * 4);
                    self.storage.score.execute_overlay(
                        slice(query.packed, offset * 2048, n * 2048),
                        slice(query.scales, offset * 128, n * 128),
                        slice(query.head_weights, offset * 64, n * 64),
                        p.packed,
                        p.scales,
                        p.pool_pages,
                        p.pool_rows,
                        slice(self.b(0), offset * 48, n * 48),
                        slice(self.b(3), offset * width * 8, n * width * 8),
                        slice(self.b(4), offset * width * 4, n * width * 4),
                        p.proposal_packed,
                        p.proposal_scales,
                        p.capacity,
                        n,
                        width,
                        slots,
                        stride,
                        p.packed.bytes / 64,
                        stream,
                    )?;
                }
                self.storage.top.update(
                    self.b(4),
                    self.b(3),
                    self.b(7),
                    self.b(8),
                    self.b(9),
                    rows,
                    width,
                    tile == 0,
                    stream,
                )?;
                if source {
                    self.storage.candidates.maxima(
                        self.b(4),
                        self.b(2),
                        self.b(1),
                        self.b(5),
                        self.b(6),
                        rows,
                        width,
                        stream,
                    )?;
                    self.storage.top.update_blocks(
                        self.b(5),
                        self.b(6),
                        self.b(10),
                        self.b(11),
                        self.b(12),
                        rows,
                        width / 8,
                        tile == 0,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
    /// # Safety
    /// Query rows are finite and correspond exactly to the supplied request/token
    /// order; their producers have drained. Proposal borrows are from the matching
    /// source's current wave. No external writes race inputs, caches or outputs.
    /// Results borrow the proposal views until their consumers have drained.
    pub unsafe fn execute<'s>(
        &'s mut self,
        query: &IndexQueryOutput<'_>,
        requests: &[SelectionRequest<'_>],
        shared: Option<&IndexSelectionOutput<'_>>,
    ) -> Result<IndexSelectionOutput<'s>> {
        if self.window.is_windowed() {
            // SAFETY: retained inputs; finish drains outside a chain and only
            // publishes an ordering event inside one.
            unsafe { self.enqueue_selection(query, requests, shared)?;
                crate::shared::memory::chain::finish(self.storage.stream.library, self.storage.stream.raw)?; }
            self.poll_pending()?;
        } else {
            unsafe { self.execute_inner(query, requests, shared, false)?; }
        }
        self.output()
    }
    /// # Safety
    /// Retain query, proposals and optional source candidates through polling or abort.
    pub unsafe fn enqueue_selection(&mut self, query: &IndexQueryOutput<'_>,
        requests: &[SelectionRequest<'_>], shared: Option<&IndexSelectionOutput<'_>>) -> Result<()> {
        let result = unsafe { self.execute_inner(query, requests, shared, true) };
        if result.is_err() { self.abort_pending()?; }
        result
    }
    pub fn poll_pending(&mut self) -> Result<bool> {
        ensure!(self.in_flight && self.pending.is_some(), "no pending index selection");
        let ready = if crate::shared::memory::chain::active() {
            unsafe { crate::shared::memory::chain::finish(self.storage.stream.library, self.storage.stream.raw) }.map(|()| true)
        } else { unsafe { self.storage.stream.library.cuda_stream_query(self.storage.stream.raw) } };
        match ready {
            Ok(false) => Ok(false),
            Ok(true) => { self.ready = self.pending.take(); self.in_flight = false;
                self.warmed = true;
                if let Some(busy) = &self.shared_scratch_busy { busy.set(false); }
                Ok(true) }
            Err(error) => { self.abort_pending()?; Err(error) }
        }
    }
    pub fn abort_pending(&mut self) -> Result<()> {
        self.capture_ticket = None;
        if self.in_flight {
            self.synchronize()?;
            self.in_flight = false; self.pending = None; self.ready = None;
            if let Some(busy) = &self.shared_scratch_busy { busy.set(false); }
        }
        Ok(())
    }
    unsafe fn execute_inner(&mut self, query: &IndexQueryOutput<'_>,
        requests: &[SelectionRequest<'_>], shared: Option<&IndexSelectionOutput<'_>>,
        defer: bool) -> Result<()> {
        ensure!(!self.in_flight, "index selection pending");
        ensure!(!self.shared_scratch_busy.as_ref().is_some_and(|busy| busy.get()), "shared index scratch is pending");
        self.ready = None;
        ensure!(
            [2, 8, 14, 20, 24, 28, 32, 36].contains(&query.layer),
            "invalid selection producer layer"
        );
        ensure!(
            !requests.is_empty() && requests.len() <= cuteafd_core::V41_MAX_REQUESTS,
            "invalid selection request count"
        );
        let rows: usize = requests.iter().map(|r| r.positions.len()).sum();
        ensure!(
            rows > 0 && rows <= self.capacity && self.window.admits(rows),
            "selection rows exceed capacity"
        );
        ensure!(
            query.packed.bytes == rows * 2048
                && query.scales.bytes == rows * 128
                && query.head_weights.bytes == rows * 64,
            "query output row count differs"
        );
        ensure!(
            query.packed.device_id == self.b(0).device_id,
            "selection query device differs"
        );
        let expected_source = if query.layer >= 20 { 20 } else { query.layer };
        let mut bindings = Vec::with_capacity(rows);
        let mut max_length = 0u64;
        let geometry = query.geometry();
        let sources: Vec<_> = requests.iter().map(|r| r.proposal.score_geometry()).collect();
        let mut metadata = Vec::with_capacity(rows);
        let mut groups = Vec::new();
        for (i, r) in requests.iter().enumerate() {
            ensure!(
                !r.positions.is_empty() && r.positions.windows(2).all(|x| x[0] < x[1]),
                "empty or unordered selection request"
            );
            ensure!(
                r.proposal.source_layer == expected_source,
                "index key source layer differs"
            );
            ensure!(
                requests[..i]
                    .iter()
                    .all(|x| !x.proposal.binding().same_request(r.proposal.binding())),
                "duplicate selection request"
            );
            ensure!(
                requests[0]
                    .proposal
                    .binding()
                    .same_pool(r.proposal.binding()),
                "selection state owner differs"
            );
            let p = r.proposal;
            ensure!(p.cache.pool_rows.bytes > 0 && p.cache.slot < p.cache.pool_rows.bytes / 8
                && p.cache.pool_pages.bytes == (p.cache.pool_rows.bytes / 8) * p.cache.device_pages.bytes,
                "index pool table geometry differs");
            extend_score_groups(&mut groups, i, r.positions.len(), sources[i].binding());
            for &position in r.positions {
                let mut m = p.metadata(position)?;
                m[0] = p.cache.slot as u64;
                max_length = max_length.max(m[1]);
                metadata.push(m);
                bindings.push((p.binding(), position));
            }
        }
        // Request partitions and slots live in per-row metadata, not executable
        // geometry. Only distinct proposal/table owners require another launch.
        if query.origin().is_some() {
            ensure!(
                bindings
                    .iter()
                    .map(|(_, p)| *p)
                    .eq(query.bound_tokens()?.iter().copied()),
                "selection token order differs from query producer"
            );
        }
        if query.layer > 20 {
            let s = shared.context("later index layer requires source candidates")?;
            ensure!(
                s.layer == 20 && s.rows == rows && s.bindings == bindings && s.blocks.is_some(),
                "candidate source snapshot or row order differs"
            );
        } else {
            ensure!(
                shared.is_none(),
                "candidate source is unexpected for this layer"
            );
        }
        // Causal scoring masks padded candidates to -inf; top-k excludes them.
        // Width buckets keep context growth inside the bounded decode graph bank.
        let width = tile_width(max_length as usize, DECODE_WIDTH_BUCKET);
        let use_candidates = query.layer > 20 && max_length > WIDTH as u64;
        let tiles = (max_length as usize).div_ceil(width).max(1);
        let shared_blocks = shared.and_then(|s| s.blocks);
        let fingerprint = selection_fingerprint(&geometry, &groups, shared_blocks, rows, tiles, width, use_candidates)?;
        let (host, staging) = self.staging.region(query.layer);
        stage_metadata(staging, &metadata)?;
        // Prefill tails (and any other uncached large shape) bind eagerly.
        let forced_eager = self.window.is_windowed() || crate::shared::decode_graph::census::eager("index")
            || !super::graph_policy::captures_shape(rows as u32);
        let ready = self.warmed || first_replay_capture(self.storage.step, query.layer, rows,
            self.audit || self.async_audit.is_some());
        let mut capture = !forced_eager && ready && self.select_graph(&fingerprint)?;
        // Local ownership cancels admission on every metadata/capture failure.
        let ticket = self.capture_ticket.take();
        if defer {
            self.in_flight = true;
            if let Some(busy) = &self.shared_scratch_busy { busy.set(true); }
            unsafe {
                crate::shared::memory::chain::join(self.storage.stream.library, self.storage.stream.raw)?;
                self.acquire_scratch()?;
            }
        }
        #[cfg(feature = "private-top512")]
        let binding = self.storage.fused.as_ref().filter(|_| {
            fused::eligible(width, tiles, use_candidates, self.audit || self.async_audit.is_some(),
                forced_eager, groups.len())
        }).cloned();
        #[cfg(feature = "private-top512")]
        let fused = binding.is_some();
        #[cfg(not(feature = "private-top512"))]
        let fused = false;
        if !fused && defer {
            // SAFETY: this layer owns its staging region until the stream drains.
            unsafe {
                self.storage.stream.library.copy_host_buffer_h2d_async(self.b(0), host, rows * 48, self.storage.stream.raw)?;
                let mut lengths = host;
                lengths.ptr = host.ptr.cast::<u8>().add(rows * 48).cast(); lengths.bytes = rows * 8;
                self.storage.stream.library.copy_host_buffer_h2d_async(self.b(1), lengths, rows * 8, self.storage.stream.raw)?;
            }
        } else if !fused {
            let (metadata, lengths) = (self.b(0), self.b(1));
            let (_, staged) = self.staging.region(query.layer);
            self.storage.stream.library.copy_h2d(metadata, &staged[..rows * 48])?;
            self.storage.stream.library.copy_h2d(lengths, &staged[rows * 48..rows * 56])?;
        }
        let enqueue = |wave: &Self| {
            #[cfg(feature = "private-top512")]
            if let Some(binding) = binding.as_deref() {
                // Fold the upload into the token graph (base clear + kernel). Fused
                // scoring reads lengths from metadata, never the separate plane.
                // SAFETY: the bank belongs to this wave, the key fixes layer and
                // rows, and the pinned region is rewritten before every replay.
                let stream = wave.storage.stream.raw;
                unsafe {
                    wave.storage.stream.library.copy_host_buffer_h2d_async(wave.b(0), host, rows * 48, stream)?;
                    return wave.enqueue_fused(binding, &geometry, &sources, &groups,
                        shared_blocks, rows, tiles, width, use_candidates, stream);
                }
            }
            // SAFETY: the query and proposal leases cover this wave's launches.
            unsafe { wave.enqueue(&geometry, &sources, &groups, shared_blocks, rows, tiles, width, use_candidates) }
        };
        if capture && self.graph.is_none() {
            let mut ticket = ticket.context("index capture ticket missing")?;
            // SAFETY: recording queues this wave's own work on its stream and runs nothing.
            let captured = unsafe { crate::shared::decode_graph::capture(self.storage.stream.library, self.storage.stream.raw, &mut ticket,
                || enqueue(self)) }?;
            if let Some((graph, nodes, parallel_width, spans, _)) = captured {
                if let Err(error) = self.insert_graph(graph, fingerprint, ticket, nodes as u64, parallel_width, spans) {
                    // SAFETY: insertion failed before taking executable ownership.
                    unsafe { self.storage.stream.library.cuda_graph_exec_destroy(graph)?; }
                    return Err(error);
                }
            } else { capture = false; }
        }
        let dispatch = || unsafe {
            if capture {
                let g = self.graph.as_ref().context("selection graph missing")?.0;
                crate::shared::decode_graph::launch(&self.storage.stream.library, g, self.storage.stream.raw, self.graphs.launch_tally())
            } else { enqueue(self) }
        };
        let launched = if crate::shared::decode_graph::census::enabled() {
            unsafe { self.storage.stream.library.cuda_graph_census_call(self.storage.stream.raw, c"index", rows, capture,
                crate::shared::decode_graph::census::arm(), dispatch) }
        } else { dispatch() };
        if self.audit && launched.is_ok() {
            // SAFETY: execute_inner retains its inputs; the audit drains before reading scratch.
            unsafe { self.audit_scores(query, requests, rows, width)?; }
        }
        if self.async_audit.is_some() && launched.is_ok() {
            // SAFETY: snapshots are retained until the completed-step hook.
            unsafe { self.enqueue_async_audit(query, requests, &metadata, rows, width)?; }
        }
        if launched.is_ok() && self.selection_dump.is_some() && !self.window.is_windowed()
            && requests.iter().all(|r| r.positions.len() == 1) {
            self.dump_selection(query.layer, rows, &metadata, &bindings)?;
        }
        if launched.is_ok() { self.warmed = true; }
        let ready = Ready { origin: query.origin(), layer: query.layer, rows, bindings };
        if defer {
            launched?;
            self.pending = Some(ready);
        } else {
            launched.and(self.synchronize())?;
            self.warmed = true;
            self.ready = Some(ready);
        }
        Ok(())
    }
    /// Diagnostic (`CUTEAFD_DIAG_SELECTION_DUMP`): drains the selection stream
    /// and records a decode step's logical compressed-row ids (row `r` covers
    /// tokens `[r*step, (r+1)*step)`; step 2 at layers 2/8/14, 1 from 20).
    /// Graph-replayed selections are refused so the readback never sits
    /// inside a capture.
    fn dump_selection(&self, layer: usize, rows: usize, metadata: &[[u64; 6]], bindings: &[(IndexBinding, u64)]) -> Result<()> {
        use crate::shared::selection_dump::{self as dump, Layout, Row, ENV_DIR};
        ensure!(self.graph.is_none() && self.graphs.len() == 0, "{ENV_DIR} refuses V4.1 index selection graphs (GPU_GRAPH_RESERVE=0)");
        let step = metadata.first().map_or(1, |m| m[5]);
        ensure!(metadata.iter().all(|m| m[5] == step), "V4.1 selection mixes compression steps");
        let positions: Vec<u64> = bindings.iter().map(|(_, position)| *position).collect();
        let layout = Layout { width: 512, unit_tokens: u32::try_from(step)?, source: layer, heads: 1 };
        dump::record(self.selection_dump.as_deref(), layer, layout, &positions, || {
            self.synchronize()?;
            let mut raw = vec![0u8; rows * 2048];
            self.storage.stream.copy_d2h(&mut raw, slice(self.b(9), 0, rows * 2048))?;
            let ids = dump::i32s(&raw);
            Ok((0..rows).map(|row| Row { position: positions[row], frontier: i32::try_from(metadata[row][1]).unwrap_or(i32::MAX),
                ids: ids[row * 512..(row + 1) * 512].to_vec() }).collect())
        })
    }
    /// Inspect retained snapshots only after the target step has completed.
    pub fn finish_audit(&mut self) -> Result<()> {
        let Some(audit) = self.async_audit.as_mut() else { return Ok(()) };
        // SAFETY: querying does not drain or change stream ordering.
        ensure!(unsafe { self.storage.stream.library.cuda_stream_query(self.storage.stream.raw)? },
            "async index audit inspected before target completion");
        for row in &mut audit.layers {
            let Some((layer, bytes, source_end, description)) = row.pending.take() else { continue };
            let data = row.host.bytes();
            let pooled = &data[..bytes];
            let old = &data[audit.score_bytes..audit.score_bytes + bytes];
            let mismatch = pooled.chunks_exact(4).zip(old.chunks_exact(4)).position(|(a, b)| a != b);
            let hash = |data: &[u8]| data.iter().fold(0xcbf29ce484222325u64,
                |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100000001b3));
            tracing::info!(target: "cuteafd::index_audit", layer, %description,
                pooled_hash = hash(pooled), old_hash = hash(old),
                source_hash = hash(&data[audit.score_bytes * 2..source_end]), ?mismatch,
                "asynchronous live index scorer audit after target step");
            ensure!(mismatch.is_none(), "asynchronous index audit mismatch at layer {layer} element {mismatch:?}");
        }
        Ok(())
    }
    /// # Safety
    /// Inputs and pinned destinations remain live until finish_audit after step completion.
    unsafe fn enqueue_async_audit(&mut self, query: &IndexQueryOutput<'_>,
        requests: &[SelectionRequest<'_>], metadata: &[[u64; 6]], rows: usize, width: usize) -> Result<()> {
        ensure!(requests.len() == 1 && width <= AUDIT_WIDTH,
            "async index audit is limited to one short-context golden request");
        let p = requests[0].proposal;
        ensure!(p.cache.rows <= 2048 && (p.packed.bytes + p.scales.bytes <= AUDIT_SOURCE_BYTES
            || metadata[0][3] == 0), "async index audit source exceeds diagnostic bounds");
        let layer = [2, 8, 14, 20, 24, 28, 32, 36].iter().position(|&l| l == query.layer).unwrap();
        let positions = slice(self.b(3), 0, rows * width * 8);
        let pooled = slice(self.b(4), 0, rows * width * 4);
        let audit = self.async_audit.as_mut().unwrap();
        let saved = &mut audit.layers[layer];
        ensure!(saved.pending.is_none(), "async index audit slot reused before target completion");
        let library = self.storage.stream.library;
        let stream = self.storage.stream.raw;
        let mut host = saved.host.buffer;
        let metadata_offset = audit.score_bytes * 2;
        for (i, values) in metadata.iter().enumerate() {
            for (j, &value) in values.iter().enumerate() {
                saved.host.bytes_mut()[metadata_offset + i * 48 + j * 8..metadata_offset + i * 48 + j * 8 + 8]
                    .copy_from_slice(&(if j == 0 { 0 } else { value }).to_ne_bytes());
            }
        }
        // SAFETY: destinations are disjoint bounded regions of retained pinned storage.
        unsafe {
            library.copy_d2h_host_buffer_async(host, pooled, pooled.bytes, stream)?;
            host.ptr = saved.host.buffer.ptr.cast::<u8>().add(metadata_offset).cast();
            host.bytes = rows * 48;
            library.copy_host_buffer_h2d_async(audit.metadata.buffer, host, rows * 48, stream)?;
            self.storage.score.execute_overlay(query.packed, query.scales, query.head_weights,
                p.cache.packed, p.cache.scales, p.cache.device_pages, p.cache.device_rows,
                slice(audit.metadata.buffer, 0, rows * 48), positions,
                slice(audit.scores.buffer, 0, rows * width * 4), p.packed, p.scales,
                p.capacity, rows, width, 1, p.cache.device_pages.bytes / 4,
                p.cache.packed.bytes / 64, stream)?;
            host = saved.host.buffer;
            host.ptr = host.ptr.cast::<u8>().add(audit.score_bytes).cast();
            host.bytes = audit.score_bytes;
            library.copy_d2h_host_buffer_async(host, audit.scores.buffer, pooled.bytes, stream)?;
        }
        let mut cursor = metadata_offset + rows * 48;
        let mut snapshot = |buffer: CuteafdDeviceBuffer| -> Result<()> {
            if buffer.bytes == 0 { return Ok(()) }
            ensure!(cursor + buffer.bytes <= saved.host.buffer.bytes, "async audit snapshot capacity exceeded");
            let mut host = saved.host.buffer;
            // SAFETY: cursor is bounded above and retained until stream completion.
            unsafe {
                host.ptr = host.ptr.cast::<u8>().add(cursor).cast(); host.bytes = buffer.bytes;
                library.copy_d2h_host_buffer_async(host, buffer, buffer.bytes, stream)?;
            }
            cursor += buffer.bytes;
            Ok(())
        };
        snapshot(p.cache.device_rows)?;
        snapshot(slice(p.cache.device_pages, 0, p.cache.rows.div_ceil(256) * 4))?;
        for (i, &page) in p.cache.pages.iter().take(p.cache.rows.div_ceil(256)).enumerate() {
            let count = (p.cache.rows - i * 256).min(256);
            snapshot(slice(p.cache.packed, page as usize * 256 * 64, count * 64))?;
            snapshot(slice(p.cache.scales, page as usize * 256 * 4, count * 4))?;
        }
        if metadata[0][3] > 0 {
            snapshot(p.packed)?;
            snapshot(p.scales)?;
        }
        saved.pending = Some((query.layer, pooled.bytes, cursor, format!(
            "first={} last={} rows={rows} width={width} slot={} old_pages={:?} pool_pages={:?} keys={:?} proposals={:?} initialized={} descriptor={:?} stream={:?}",
            requests[0].positions[0], requests[0].positions[rows - 1], p.cache.slot,
            p.cache.device_pages.ptr, p.cache.pool_pages.ptr, p.cache.packed.ptr, p.packed.ptr,
            p.cache.rows, metadata[0], stream)));
        Ok(())
    }
    /// Compare live pooled addressing with the original per-request ABI after dispatch.
    /// # Safety
    /// Same input lifetimes as execute_inner; this diagnostic drains its own stream.
    unsafe fn audit_scores(&self, query: &IndexQueryOutput<'_>, requests: &[SelectionRequest<'_>],
        rows: usize, width: usize) -> Result<()> {
        self.synchronize()?;
        let library = self.storage.stream.library;
        let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; buffer.bytes];
            if !bytes.is_empty() { self.storage.stream.copy_d2h(&mut bytes, buffer)?; }
            Ok(bytes)
        };
        let hash = |bytes: &[u8]| bytes.iter().fold(0xcbf29ce484222325u64,
            |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100000001b3));
        let pooled = read(slice(self.b(4), 0, rows * width * 4))?;
        let mut metadata = read(slice(self.b(0), 0, rows * 48))?;
        for row in metadata.chunks_exact_mut(48) { row[..8].fill(0); }
        let local = DeviceAllocation::new(library, metadata.len(), Tag::workspace("v41/index-audit"))?;
        library.copy_h2d(local.buffer, &metadata)?;
        let mut offset = 0;
        for (request, r) in requests.iter().enumerate() {
            let p = r.proposal;
            let n = r.positions.len();
            let slots = p.cache.pool_rows.bytes / 8;
            let stride = p.cache.device_pages.bytes / 4;
            let page_bytes = p.cache.rows.div_ceil(256) * 4;
            let local_pages = read(slice(p.cache.device_pages, 0, page_bytes))?;
            let pool_pages = read(slice(p.cache.pool_pages, p.cache.slot * stride * 4, page_bytes))?;
            let local_length = read(p.cache.device_rows)?;
            let pool_length = read(slice(p.cache.pool_rows, p.cache.slot * 8, 8))?;
            let mut key_hash = 0u64;
            let mut scale_hash = 0u64;
            for (i, page) in pool_pages.chunks_exact(4).enumerate() {
                let page = u32::from_ne_bytes(page.try_into().unwrap()) as usize;
                let count = (p.cache.rows - i * 256).min(256);
                key_hash ^= hash(&read(slice(p.cache.packed, page * 256 * 64, count * 64))?);
                scale_hash ^= hash(&read(slice(p.cache.scales, page * 256 * 4, count * 4))?);
            }
            let descriptor = p.metadata(r.positions[0])?;
            let mut proposal_hash = 0u64;
            let mut proposal_scale_hash = 0u64;
            if descriptor[3] > 0 {
                let packed = read(p.packed)?;
                let scales = read(p.scales)?;
                for row in 0..descriptor[3] as usize {
                    let physical = descriptor[4] as usize + row * descriptor[5] as usize;
                    proposal_hash ^= hash(&packed[physical * 64..(physical + 1) * 64]);
                    proposal_scale_hash ^= hash(&scales[physical * 4..(physical + 1) * 4]);
                }
            }
            tracing::info!(target: "cuteafd::index_audit", layer = query.layer, request,
                first = r.positions[0], last = r.positions[n - 1], rows = n, width,
                old_slot = 0, pool_slot = p.cache.slot, slots, stride,
                old_pages = ?p.cache.device_pages.ptr, pool_pages = ?p.cache.pool_pages.ptr,
                keys = ?p.cache.packed.ptr, proposals = ?p.packed.ptr,
                host_initialized_rows = p.cache.rows, published_rows = u64::from_ne_bytes(pool_length[..8].try_into().unwrap()),
                start = descriptor[2], count = descriptor[3], proposal_offset = descriptor[4], step = descriptor[5],
                key_hash, scale_hash, proposal_hash, proposal_scale_hash,
                table_equal = local_pages == pool_pages, length_equal = local_length == pool_length,
                "live index scorer source audit");
            ensure!(local_pages == pool_pages && local_length == pool_length,
                "index audit table mismatch at layer {} request {request}", query.layer);
            // SAFETY: all original inputs are drained and retained; only scratch scores are overwritten.
            unsafe {
                self.storage.score.execute_overlay(
                    slice(query.packed, offset * 2048, n * 2048),
                    slice(query.scales, offset * 128, n * 128),
                    slice(query.head_weights, offset * 64, n * 64),
                    p.cache.packed, p.cache.scales, p.cache.device_pages, p.cache.device_rows,
                    slice(local.buffer, offset * 48, n * 48),
                    slice(self.b(3), offset * width * 8, n * width * 8),
                    slice(self.b(4), offset * width * 4, n * width * 4),
                    p.packed, p.scales, p.capacity, n, width, 1, stride,
                    p.cache.packed.bytes / 64, self.storage.stream.raw)?;
            }
            offset += n;
        }
        self.synchronize()?;
        let old = read(slice(self.b(4), 0, rows * width * 4))?;
        let mismatch = pooled.chunks_exact(4).zip(old.chunks_exact(4)).position(|(a, b)| a != b);
        tracing::info!(target: "cuteafd::index_audit", layer = query.layer, rows, width,
            pooled_hash = hash(&pooled), old_hash = hash(&old), ?mismatch,
            "live index scorer bitwise audit");
        ensure!(mismatch.is_none(), "index scorer audit mismatch at layer {} row {:?}",
            query.layer, mismatch.map(|i| (i / width, i % width)));
        Ok(())
    }
    /// Borrow completed selection storage. Consumers validate its retained source
    /// bindings against live cache proposals before using these logical row IDs.
    pub fn output(&self) -> Result<IndexSelectionOutput<'_>> {
        let r = self.ready.as_ref().context("index selection output unpublished")?;
        let rows = r.rows;
        Ok(IndexSelectionOutput {
            origin: r.origin,
            selected: slice(self.b(9), 0, rows * 2048),
            rows: r.rows,
            layer: r.layer,
            blocks: (r.layer == 20).then(|| slice(self.b(12), 0, rows * 8192)),
            bindings: &r.bindings,
            _sources: PhantomData,
        })
    }
}
impl Drop for IndexSelectionWave<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.abort_pending() { crate::shared::decode_graph::fatal_drain(Err(error), "pending index selection"); }
        if let Err(error) = self.clear_graph() {
            crate::shared::decode_graph::fatal_drain(Err(error), "index selection");
        }
        if self.async_audit.is_some() {
            if let Err(error) = self.synchronize().and_then(|()| self.finish_audit()) {
                tracing::error!(%error, "final asynchronous index audit failed");
            }
        }
    }
}

#[cfg(test)]
mod graph_tests {
    use super::*;

    #[test]
    fn first_replay_capture_covers_source_and_reindex_only_in_prefill() {
        let rows = cuteafd_core::coordinator_programs::V41_DECODER_REPLAY_ROWS as usize;
        for layer in [20, 24] {
            assert!(first_replay_capture(Step::Prefill, layer, rows, false));
            assert!(!first_replay_capture(Step::Decode, layer, rows, false));
            assert!(!first_replay_capture(Step::Prefill, layer, rows - 1, false));
            assert!(!first_replay_capture(Step::Prefill, layer, rows, true));
        }
        assert!(!first_replay_capture(Step::Prefill, 14, rows, false));
    }

    #[test]
    fn startup_index_geometry_matches_partitioned_runtime_fingerprint() -> Result<()> {
        let buffer = |address, bytes| CuteafdDeviceBuffer {
            ptr: address as *mut c_void, bytes, device_id: 0, flags: 0 };
        for layer in [2, 8, 14, 20, 24, 28, 32, 36] {
            for rows in 1..=cuteafd_core::V41_VERIFY_ROWS {
                let query = IndexQueryGeometry { layer, packed: buffer(0x1000, rows * 2048),
                    scales: buffer(0x2000, rows * 128), head_weights: buffer(0x3000, rows * 64) };
                let source = IndexScoreGeometry { packed: buffer(0x4000, 65536), scales: buffer(0x5000, 4096),
                    pool_pages: buffer(0x6000, 1024), pool_rows: buffer(0x7000, 64),
                    proposal_packed: buffer(0x8000, rows * 64), proposal_scales: buffer(0x9000, rows * 4), capacity: rows };
                let shared = (layer > 20).then(|| buffer(0xa000, rows * 8192));
                let mut runtime = Vec::new();
                for request in 0..rows { extend_score_groups(&mut runtime, request, 1, source.binding()); }
                let mut startup = Vec::new();
                extend_score_groups(&mut startup, 0, rows, source.binding());
                assert_eq!(startup, runtime);
                let actual = selection_fingerprint(&query, &runtime, shared, rows, 1, 512, false)?;
                let mut legacy = vec![layer, rows, 0x1000, 0x2000, 0x3000, rows];
                legacy.extend(source.binding());
                if layer > 20 { legacy.push(0xa000); }
                legacy.extend([512, 0, 1]);
                assert_eq!(actual, legacy);
                assert_eq!(actual, selection_fingerprint(&query, &startup, shared, rows, 1, 512, false)?);
            }
        }
        Ok(())
    }
    #[test]
    fn reserve_growth_retains_source_and_follower_selections() -> Result<()> {
        for unit in [1, 16, 80, 4096] {
            assert_eq!(IndexSelectionWave::storage_bytes(unit, unit)?,
                IndexSelectionWave::device_bytes(unit)?);
            assert_eq!(IndexSelectionWave::storage_bytes(8256, unit)?
                - IndexSelectionWave::device_bytes(unit)?, (8256 - unit) * (8192 + 2048));
            assert_eq!(IndexSelectionWave::follower_storage_bytes(8256, unit)?,
                8256 * 2048 + unit * 8192);
        }
        assert!(IndexSelectionWave::storage_bytes(16, 0).is_err());
        assert!(IndexSelectionWave::storage_bytes(16, 17).is_err());
        assert!(IndexSelectionWave::storage_bytes(8256, 4097).is_err());
        Ok(())
    }

    #[test]
    fn planner_selection_bytes_match_runtime_allocations() -> Result<()> {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::index_selection_storage_bytes;
        for (rows, unit) in [(1, 1), (80, 80), (6144, 2048), (8192, 2048), (8256, 2752), (8256, 4096)] {
            let planned = index_selection_storage_bytes(rows as u64, unit as u64)?;
            // Independently sum the actual allocation sizes, including FFI top-k
            // workspaces; do not just compare two calls of the shared formula.
            let mut source = IndexSelectionWave::sizes(unit)?;
            source[9] = rows * 2048;
            source[12] = rows * 8192;
            assert_eq!(planned[0] as usize, source.into_iter().sum::<usize>());
            assert_eq!(planned[1] as usize, rows * 2048 + unit * 8192);
            assert_eq!(planned[0] as usize, IndexSelectionWave::storage_bytes(rows, unit)?);
            assert_eq!(planned[1] as usize, IndexSelectionWave::follower_storage_bytes(rows, unit)?);
        }
        Ok(())
    }

    #[test]
    fn pipelined_attention_retains_ids_until_the_next_index_producer() -> Result<()> {
        use crate::shared::prefill_pipeline::{prefill_schedule, sequence_units, FfnRoute, Step};
        let producers = [2, 8, 14, 20, 24, 28, 32, 36];
        let routes: Vec<_> = (0..40).map(|layer| if layer < 2 {
            FfnRoute::Local
        } else { FfnRoute::Spark }).collect();
        for span in [65, 129, 257] {
            let units = sequence_units(span, 64, 3, 40)?;
            let steps = prefill_schedule(&routes, &units, 3)?;
            // Exercise both the source and follower view used by b(9). Replaying
            // the old fixed-offset view must corrupt a later attention hook.
            for retained_blocks in [true, false] {
                for windowed in [true, false] {
                    let mut ids = vec![0u32; 3 * 64 * 512];
                    let buffer = CuteafdDeviceBuffer { ptr: ids.as_mut_ptr().cast(),
                        bytes: ids.len() * 4, device_id: 0, ..Default::default() };
                    let mut corrupt = 0;
                    let mut reads = 0;
                    for step in &steps {
                        let Step::Attention { layer, unit } = *step else { continue; };
                        if layer < 2 || (layer < 24) != retained_blocks { continue; }
                        let unit = &units[unit];
                        let window = RowWindow::rows(unit.slot * 64..unit.slot * 64 + unit.rows.len());
                        let view = selection_view(if windowed { &window } else { &RowWindow::NONE },
                            retained_blocks, 9, buffer);
                        let offset = (view.ptr as usize - buffer.ptr as usize) / 4;
                        let rows = &mut ids[offset..offset + unit.rows.len() * 512];
                        let producer = *producers.iter().rev().find(|&&p| p <= layer).unwrap();
                        let expected = (unit.index * 40 + producer + 1) as u32;
                        if producer == layer { rows.fill(expected); }
                        else {
                            reads += 1;
                            corrupt += usize::from(rows.iter().any(|&id| id != expected));
                        }
                    }
                    assert!(reads > 0);
                    if windowed { assert_eq!(corrupt, 0, "span {span}, source {retained_blocks}"); }
                    else { assert!(corrupt > 0, "the old shared output must fail"); }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn index_metadata_staging_covers_c64_and_short_rows() -> Result<()> {
        for count in [1, 16, 33, 64] {
            for rows in [count, count * 7] {
                let metadata: Vec<_> = (0..rows).map(|row|
                    [row as u64 % count as u64, 1000 + row as u64, 2, 3, 4, 5]).collect();
                let capacity = metadata_staging_bytes(4096);
                let mut bytes = vec![0xa5; capacity + 16];
                stage_metadata(&mut bytes[..capacity], &metadata)?;
                let expected: Vec<_> = metadata.iter().flat_map(|m| m.iter().copied())
                    .chain(metadata.iter().map(|m| m[1])).flat_map(u64::to_ne_bytes).collect();
                assert_eq!(&bytes[..expected.len()], &expected);
                assert!(bytes[expected.len()..].iter().all(|&b| b == 0xa5));
                let mut short = vec![0xa5; expected.len() - 1];
                assert!(stage_metadata(&mut short, &metadata).is_err());
                assert!(short.iter().all(|&b| b == 0xa5));
            }
        }
        Ok(())
    }
    #[test]
    fn score_groups_ignore_request_partition_but_preserve_launch_bindings() {
        let binding = [17; 10];
        for partition in [vec![1; 16], vec![8, 8], vec![1, 15], vec![15, 1], vec![16]] {
            let mut groups = Vec::new();
            for (request, rows) in partition.into_iter().enumerate() {
                extend_score_groups(&mut groups, request, rows, binding);
            }
            assert_eq!(groups, vec![ScoreGroup { request: 0, offset: 0, rows: 16, binding }]);
        }
        for field in 0..binding.len() {
            let mut other = binding;
            other[field] += 1;
            let mut groups = Vec::new();
            extend_score_groups(&mut groups, 0, 8, binding);
            extend_score_groups(&mut groups, 1, 3, other);
            extend_score_groups(&mut groups, 2, 5, binding);
            assert_eq!(groups.iter().map(|g| (g.request, g.offset, g.rows)).collect::<Vec<_>>(),
                vec![(0, 0, 8), (1, 8, 3), (2, 11, 5)]);
        }
    }

    #[test]
    fn only_complete_short_searches_skip_scoring() {
        for length in [0usize, 1, 7, 8, 9, 511, 512, 513, WIDTH, WIDTH + 1] {
            let width = tile_width(length, DECODE_WIDTH_BUCKET);
            let tiles = length.div_ceil(width).max(1);
            assert_eq!(causal_only(width, tiles, false, false), length <= 512);
            assert!(!causal_only(width, tiles, false, true));
            assert!(!causal_only(width, tiles, true, false));
        }
        assert!(!causal_only(512, 2, false, false));
    }

    #[test]
    fn tile_buckets_cover_causal_rows_without_unaligned_tiles() {
        for bucket in [8, DECODE_WIDTH_BUCKET] {
            for length in 0..=1_048_576usize {
                let width = tile_width(length, bucket);
                assert!((bucket..=WIDTH).contains(&width) && width % 8 == 0);
                assert!(width >= length.min(WIDTH));
                if length <= WIDTH { assert!(width - length < bucket || length == 0); }
                else { assert_eq!(width, WIDTH); }
            }
        }
    }

    #[test]
    fn peer_selection_preserves_query_snapshot_validation() -> Result<()> {
        let origin=QueryBinding::new(2)?;
        // Only metadata is inspected; these pointers are never dereferenced.
        let buffer=CuteafdDeviceBuffer { ptr: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            bytes: 2048, device_id: 0, flags: 0 };
        let original=IndexSelectionOutput { origin: Some(origin), selected: buffer,
            rows: 1, layer: 2, blocks: Some(buffer), bindings: &[], _sources: PhantomData };
        let mut destination=buffer; destination.device_id=1;
        let peer=unsafe { original.peer_attention(destination)? };
        peer.validate_query(origin)?;
        assert!(peer.validate_query(QueryBinding::new(2)?).is_err());
        // Intermediate layers may reuse this producer, as on the original GPU.
        peer.validate_query(QueryBinding::new(3)?)?;
        assert!(peer.blocks.is_none());
        assert!(unsafe { original.peer_attention(buffer) }.is_err());
        destination.bytes-=1;
        assert!(unsafe { original.peer_attention(destination) }.is_err());
        Ok(())
    }

    #[test]
    fn bounded_index_geometry_keeps_exact_tiles_and_cancels_failed_admission() -> Result<()> {
        use crate::shared::decode_graph::{device::{Basis, Cycle, Preference, Site}, GraphBank};
        let buffer = |address, bytes| CuteafdDeviceBuffer {
            ptr: address as *mut c_void, bytes, device_id: 0, flags: 0 };
        let query = IndexQueryGeometry { layer: 2, packed: buffer(0x1000, 2048),
            scales: buffer(0x2000, 128), head_weights: buffer(0x3000, 64) };
        let mut bank = GraphBank::<Vec<usize>, ()>::new();
        bank.attach_device_for_test(-164_404, 64 << 20, Site { name: "index_selection", cycle: Cycle::Decode,
            preference: Preference::Capture, bootstrap: 16, basis: Basis::Bytes, spans_devices: false })?;
        let key = |length: usize| selection_fingerprint(&query, &[], None, 1,
            length.div_ceil(tile_width(length, DECODE_WIDTH_BUCKET)).max(1),
            tile_width(length, DECODE_WIDTH_BUCKET), false);
        let short = key(512)?;
        let long = key(16385)?;
        assert_eq!(&short[short.len()-3..], &[512, 0, 1]);
        assert_eq!(&long[long.len()-3..], &[16384, 0, 2]);
        assert_ne!(key(16384)?, long, "width saturation must not alias tile counts");
        let cancelled = bank.cache_ticket(&short, false, None).context("first admission")?;
        drop(cancelled); // Metadata upload or capture failure cancels the reservation.
        let ticket = bank.cache_ticket(&long, false, None).context("cancelled bytes reusable")?;
        bank.cache_commit(long.clone(), (), ticket, 3, 1, false);
        bank.cache_measured(16);
        assert!(bank.cached_launch(&long).is_some());
        let ticket = bank.cache_ticket(&short, false, None).context("remaining reserve")?;
        bank.cache_commit(short.clone(), (), ticket, 3, 1, false);
        bank.cache_measured(16);
        let pending = bank.cache_ticket(&key(1024)?, false, None).context("below measured hard remains capturable")?;
        drop(pending);
        // SAFETY: these fixture owners contain no pointers or captured allocations.
        unsafe { bank.cache_evict_persistent(); }
        assert!(bank.cache_ticket(&key(1024)?, false, None).is_some());
        bank.cache_clear_drained();
        Ok(())
    }
}
