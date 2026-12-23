//! GLM 5.x (glm_moe_dsa) coordinator over the exported glm_* programs.
//!
//! One layer: input norm (fused with the previous layer's residual add),
//! MLA producer (writes the launch's latent record, FP8's 656 bytes by default), DSA index producer
//! and top-k on full-indexer layers (shared layers reuse the last full
//! layer's selection), sparse MLA, W_UV + o_proj, post-attention norm, then
//! the dense MLP or the MoE (router, expert input quantization, shared
//! expert, routed experts). The latent and index caches share page ids.
//!
//! A long Spark prefill chunk runs as two lanes of consecutive rows, each with
//! its own workspace and transport ([`GlmEngine::prefill`]): one lane's Spark
//! wave stays in flight while the other lane's GPU layers run.
#[cfg(test)]
use crate::shared::decode_graph::resolve_decode_graph_buckets;
use super::weights::{GlmLayer, GlmWeights};
use crate::shared::launch_grid::Fp8QuantizeGrid;
use crate::shared::memory::{DeviceAllocation, HostAllocation, Tag};
use crate::shared::token_io::{DeviceLogits, TokenEmbedding};
use crate::shared::spark_intake::{copy_parallel, IntakeMode, SparkIntake, SparkLink};
use cuteafd_transport::expert::{
    EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
};
use cuteafd_transport::{
    ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Programs, Scalar, VocabularyHead};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_glm5::families::glm5::GlmDsaConfig;
use crate::shared::peer_split::{PeerExchange, RankDevice, DIRECT};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use cuteafd_loader_placement::serving_capacity::glm_decode_table_width;
use cuteafd_loader_glm5::{serving_capacity::glm_graphs::GlmGraphKey as GraphKey, serving_capacity::glm_graphs::GlmGraphPrevious as Previous};
use std::ffi::c_void;
use crate::shared::experts::rtx::{pair::Pair, ExpertInput, Routes, ExchangeDtype, RtxExpertLayer, SharedHalf};
use crate::shared::decode_graph::{
    BucketedTailCapturePolicy, DecodeGraphBuckets, LiveDecodeRequirements,
    check_bucket_thresholds, resolve_live_program,
    zero_waste_row_bucket, zero_waste_row_buckets,
};
use cuteafd_ffi::{DecodeStepHeader, LiveDecodeAbiRequirements};

#[path = "engine/context.rs"]
mod context;
fn decode_peer_bytes(rows: usize, hidden: usize, exchange: ExchangeDtype) -> usize {
    (rows * hidden * 2).max(rows * hidden * exchange.element_bytes())
}

mod tp2;
mod packing;
pub use packing::validate_manifest_packing_inventory;
mod layers;
mod local_graph;
mod allocation;

/// Expert weights are loaded before KV; execution, pair and check owners bind later.
pub fn resident_expert_weights(
    receipts: &mut [cuteafd_loader_placement::placement::planner::Receipt],
) -> Result<()> {
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::{placement::planner::Domain, placement::planner::Lifetime};
    use std::collections::{BTreeMap, BTreeSet};

    let weight_name = |id: &str| {
        let rest = id.strip_prefix("glm.expert.routed.rank.").and_then(|rest| {
            let (rank, rest) = rest.split_once('.')?;
            (rank == "0" || rank == "1").then_some(rest)?.strip_prefix("weight.")
        }).or_else(|| id.strip_prefix("glm.expert.shared.rank.").and_then(|rest| {
            let (rank, rest) = rest.split_once('.')?;
            (rank == "0" || rank == "1").then_some(rest)?.strip_prefix("layer.")
        }));
        rest.is_some_and(|rest| rest.split('.').next().is_some_and(|layer| layer.parse::<usize>().is_ok()))
    };
    let owners = receipts.iter().map(|receipt| (receipt.allocation.id.as_str(), &receipt.allocation))
        .collect::<BTreeMap<_, _>>();
    ensure!(owners.len() == receipts.len(), "duplicate GLM expert census owner");
    let mut weights = BTreeSet::new();
    for receipt in receipts.iter().filter(|receipt| weight_name(&receipt.allocation.id)) {
        let allocation = &receipt.allocation;
        ensure!(allocation.location.domain == Domain::Device
            && allocation.category == Category::Experts && allocation.group == "resident expert owners",
            "invalid GLM expert weight receipt {}", allocation.id);
        weights.insert(allocation.id.clone());
        if let Some(view) = &allocation.view {
            let root = owners.get(view.backing.as_str()).context("missing GLM expert weight backing")?;
            ensure!(root.view.is_none() && root.location == allocation.location
                && (weight_name(&root.id) || (root.category == Category::Experts && root.group == "weight arena")),
                "invalid GLM expert weight backing {}", view.backing);
            weights.insert(root.id.clone());
        }
    }
    for receipt in receipts.iter() {
        let allocation = &receipt.allocation;
        ensure!(!allocation.view.as_ref().is_some_and(|view| weights.contains(&view.backing))
            || weights.contains(&allocation.id), "nonweight GLM owner aliases weight backing {}", allocation.id);
        if weights.contains(&allocation.id) {
            ensure!(matches!(allocation.lifetime, Lifetime::TARGET | Lifetime::RESIDENT),
                "unexpected GLM expert weight lifetime {}", allocation.id);
        }
    }
    for receipt in receipts {
        if weights.contains(&receipt.allocation.id) { receipt.allocation.lifetime = Lifetime::RESIDENT; }
    }
    Ok(())
}
#[path = "engine/native_dense.rs"]
pub mod native_dense;
#[cfg(test)]
#[path = "engine/exlr8/golden.rs"]
mod exlr8_golden;
pub use cuteafd_loader_glm5::placement::families::glm5::GlmContext;

type Dev<'a> = DeviceAllocation<'a>;

pub const PAGE_ROWS: usize = crate::shared::bms_mla::PAGE_ROWS;

/// Statuses follow the ids in a decode workspace's `select` buffer at a `decode_rows * 4` offset.
fn select_status_offset(decode_rows: usize) -> usize { decode_rows * 4 }
/// One FP8 latent record with RoPE (656 B), which GLM 5.3's native prefill kernel reads. Every
/// other size comes from the configuration ([`GlmDsaConfig::record_bytes`]).
pub const RECORD_BYTES: usize = cuteafd_core::MlaKvLayout::Fp8.record_bytes();
const RECORD_PAGE_BYTES: usize = PAGE_ROWS * RECORD_BYTES;
pub const INDEX_PAGE_BYTES: usize = 8448;
/// Most Spark ranks a step's partials come from (the compact reducer's limit).
const MAX_RANKS: usize = crate::shared::spark_intake::MAX_INTAKE_RANKS;
/// Ranks whose (zero) partials a skipped exchange uploads: the TP4 layout.
const SKIP_RANKS: usize = cuteafd_loader_glm5::placement::families::glm5::SKIP_RANKS;
/// Rows of the default decode-route programs (`_m64`), imported from loader `glm_graphs`.
pub const DECODE_ROWS: usize = cuteafd_loader_glm5::serving_capacity::glm_graphs::DECODE_ROWS;
/// Rows of the wide decode-route programs (`_m128`).
pub const WIDE_DECODE_ROWS: usize = cuteafd_loader_glm5::placement::families::glm5::WIDE_DECODE_ROWS as usize;

/// Decode program capacity suffix for `rows` (`"m64"` for `1..=64`, `"m128"` for `65..=128`).
pub fn decode_cap(rows: usize) -> &'static str {
    if rows > DECODE_ROWS { "m128" } else { "m64" }
}

/// True for decode-route capacity tags (`"m64"` or `"m128"`), false for prefill (`"m4096"`).
pub fn is_decode_cap(cap: &str) -> bool {
    cap != "m4096"
}

/// True for wide-decode-only (`*_m128`) program exports excluded on 64-row launches.
pub fn is_wide_decode_program(name: &str) -> bool {
    let base = name.strip_suffix("_live").unwrap_or(name);
    let base = base.strip_suffix("_f32").or_else(|| base.strip_suffix("_bf16")).unwrap_or(base);
    base.ends_with("_m128")
}
/// Fewest rows per lane worth another exchange per layer.
const MIN_LANE_ROWS: usize = 256;

type GraphExec<'a> = crate::shared::decode_graph::GraphOwner<'a, ()>;


/// Host tables of one step.
#[derive(Clone)]
struct StepTables {
    /// Sequence-local attention tables; empty for an ordinary unit.
    segments: Vec<(crate::shared::prefill_packing::Segment, StepTables)>,
    decode: bool,
    /// True on speculative verify steps (any sequence advancing > 1 row).
    spec: bool,
    positions: Vec<i64>,
    slots: Vec<i64>,
    /// Prefill: the sequence's pages; decode: one padded row per step row.
    page_table: Vec<i32>,
    table_width: usize,
    table_stride: usize,
    cache_lengths: Vec<i32>,
    /// Selected entries per row the sparse MLA reads (every earlier token
    /// below the index top-k; the selection leads each indices row).
    lengths: Vec<i32>,
    /// Leading rows that are real (the rest pad a decode step to its row
    /// bucket and write only the scratch page): the Spark exchange sends these.
    exchange_rows: usize,
}

impl StepTables {
    /// Validates that `self` is an unpacked dense decode step that can be padded to `bucket` rows.
    fn validate_bucket_padding(&self, bucket: usize) -> Result<()> {
        let live = self.positions.len();
        ensure!(
            self.decode && self.segments.is_empty(),
            "GLM bucket padding applies only to unpacked decode steps"
        );
        ensure!(
            self.table_stride == self.table_width
                && self.page_table.len() == live * self.table_stride,
            "GLM bucket padding requires dense decode page tables ({} != {} * {})",
            self.page_table.len(),
            live,
            self.table_stride
        );
        ensure!(
            bucket >= live,
            "GLM decode bucket {bucket} is narrower than {live} live rows"
        );
        Ok(())
    }

    /// Builds a decode step's host tables pre-sized to `bucket` rows (one allocation per vector,
    /// zero reallocation), copying rows `0..live` once and appending rows `live..bucket` under the
    /// AUDIT A8c scratch-page pad contract:
    /// - `positions`: `0` (valid non-negative RoPE/SSMax index; `context::rank_tables` casts `as usize`)
    /// - `slots`: `pool_pages * PAGE_ROWS` (the pool-tail scratch page, NEVER `-1`)
    /// - `page_table`: filled with `pool_pages` across `table_stride` columns
    /// - `cache_lengths` and `lengths`: `0`
    /// - `exchange_rows`: unchanged (`live`), so expert-usage telemetry and diagnostics see real rows only.
    fn build_padded(&self, pool_pages: usize, bucket: usize) -> Result<Self> {
        self.validate_bucket_padding(bucket)?;
        let scratch = i32::try_from(pool_pages).context("GLM scratch page index overflow")?;
        let scratch_slot = i64::from(scratch) * PAGE_ROWS as i64;
        let mut positions = Vec::with_capacity(bucket);
        positions.extend_from_slice(&self.positions);
        positions.resize(bucket, 0);
        let mut slots = Vec::with_capacity(bucket);
        slots.extend_from_slice(&self.slots);
        slots.resize(bucket, scratch_slot);
        let mut cache_lengths = Vec::with_capacity(bucket);
        cache_lengths.extend_from_slice(&self.cache_lengths);
        cache_lengths.resize(bucket, 0);
        let mut lengths = Vec::with_capacity(bucket);
        lengths.extend_from_slice(&self.lengths);
        lengths.resize(bucket, 0);
        let table_len = bucket
            .checked_mul(self.table_stride)
            .context("GLM padded page table length overflow")?;
        let mut page_table = Vec::with_capacity(table_len);
        page_table.extend_from_slice(&self.page_table);
        page_table.resize(table_len, scratch);
        Ok(Self {
            segments: Vec::new(),
            decode: true,
            spec: self.spec,
            positions,
            slots,
            page_table,
            table_width: self.table_width,
            table_stride: self.table_stride,
            cache_lengths,
            lengths,
            exchange_rows: self.exchange_rows,
        })
    }

    #[cfg(test)]
    fn pad_rows(&mut self, pool_pages: usize, bucket: usize) {
        let scratch = pool_pages as i32;
        while self.positions.len() < bucket {
            self.positions.push(0);
            self.slots.push(i64::from(scratch) * PAGE_ROWS as i64);
            self.cache_lengths.push(1);
            self.lengths.push(1);
            self.page_table.extend(std::iter::repeat_n(scratch, self.table_width));
        }
    }
}

/// Per-rank tables for a step: shared zero-copy (or one pre-sized padded allocation)
/// under 1x/heads, or per-GPU sharded tables under context split.
enum RankedTables<'t> {
    Shared(std::borrow::Cow<'t, StepTables>),
    Split([StepTables; 2]),
}

impl std::ops::Index<usize> for RankedTables<'_> {
    type Output = StepTables;
    fn index(&self, rank: usize) -> &StepTables {
        match self {
            Self::Shared(tables) => tables.as_ref(),
            Self::Split(ranks) => &ranks[rank],
        }
    }
}

/// Builds the rank-specific tables for `tables`, optionally padding decode rows to `bucket`
/// directly into the final per-rank allocations (zero intermediate full page-table clone or
/// reallocation). When `bucket` is `None` or equals `tables.positions.len()`, non-context
/// steps borrow `tables` zero-copy and context steps keep exact-row layout byte-identically.
fn build_rank_tables<'t>(
    tables: &'t StepTables,
    context_split: bool,
    pool_pages: usize,
    bucket: Option<usize>,
) -> Result<RankedTables<'t>> {
    if context_split {
        Ok(RankedTables::Split([
            context::rank_tables_bucketed(tables, 0, pool_pages, bucket)?,
            context::rank_tables_bucketed(tables, 1, pool_pages, bucket)?,
        ]))
    } else if let Some(target) = bucket {
        tables.validate_bucket_padding(target)?;
        if target == tables.positions.len() {
            Ok(RankedTables::Shared(std::borrow::Cow::Borrowed(tables)))
        } else {
            Ok(RankedTables::Shared(std::borrow::Cow::Owned(
                tables.build_padded(pool_pages, target)?,
            )))
        }
    } else {
        Ok(RankedTables::Shared(std::borrow::Cow::Borrowed(tables)))
    }
}

/// A prefill step's sequence pages (its page table); empty for a decode step.
fn placement_pages(tables: &StepTables) -> Vec<u32> {
    if tables.decode { Vec::new() } else { tables.page_table.iter().map(|&p| p as u32).collect() }
}

/// A sequence's pages (shared by the latent and index caches) and length.
#[derive(Debug, Clone)]
pub struct GlmPlacement {
    pub pages: Vec<u32>,
    pub len: usize,
    /// The sequence's drafter slot (whose draft state its prefix snapshots carry), if any.
    pub draft_slot: Option<usize>,
    /// Its open-page staging slot over BMS latent pages (`None` on every other record), held
    /// from admission until release ([`super::bms_slots`]).
    pub bms_slot: Option<usize>,
}

impl GlmPlacement {
    pub fn slot(&self, position: usize) -> Result<i64> {
        let page = *self.pages.get(position / PAGE_ROWS).context("position past the sequence's pages")?;
        Ok(i64::from(page) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64)
    }

    /// The first `count` pages as a page-table row.
    fn table(&self, count: usize) -> impl Iterator<Item = i32> + '_ {
        self.pages[..count].iter().map(|&p| p as i32)
    }
}

/// Refcounted pages of the shared latent/index cache pool (goldens and benches; serving takes
/// its pages from the prefix cache's pool).
pub struct PageAllocator {
    pool: cuteafd_engine::prefix::RefPagePool,
    /// The engine's BMS staging slots: each placement holds one until released.
    slots: Option<super::bms_slots::SlotPool>,
    /// The staging slots its placements hold: given back when it drops, as its pages are (tools
    /// and startup checks that never release a placement leak no slot of the engine's pool).
    held: Vec<usize>,
}

impl Drop for PageAllocator {
    fn drop(&mut self) {
        for slot in self.held.drain(..) { super::bms_slots::give(self.slots.as_ref(), Some(slot)); }
    }
}

impl PageAllocator {
    /// `engine`'s pool: parity half pools under context (page `j` on GPU `j mod 2`).
    pub fn new(engine: &GlmEngine<'_>) -> Self {
        Self { pool: if engine.context_kv() { cuteafd_engine::prefix::RefPagePool::parity(engine.pages, PAGE_ROWS, 0) }
            else { cuteafd_engine::prefix::RefPagePool::new(engine.pages, PAGE_ROWS) },
            slots: engine.bms_slots().cloned(), held: Vec::new() }
    }

    /// A staging slot for a new placement (None without BMS pages), held until released.
    fn take_slot(&mut self) -> Result<Option<usize>> {
        let slot = super::bms_slots::take(self.slots.as_ref())?;
        self.held.extend(slot);
        Ok(slot)
    }

    fn give_slot(&mut self, slot: Option<usize>) {
        let Some(slot) = slot else { return };
        if let Some(at) = self.held.iter().position(|&held| held == slot) {
            self.held.swap_remove(at);
            super::bms_slots::give(self.slots.as_ref(), Some(slot));
        } else {
            tracing::error!(slot, "a GLM placement released a BMS staging slot its allocator does not hold");
        }
    }

    /// Reserves every page a sequence of up to `capacity` tokens needs (and, over BMS pages, its
    /// staging slot).
    pub fn admit(&mut self, capacity: usize) -> Result<GlmPlacement> {
        let bms_slot = self.take_slot()?;
        let pages = match self.pool.alloc(self.pool.pages_for(capacity)).context("cache pages exhausted") {
            Ok(pages) => pages,
            Err(error) => { self.give_slot(bms_slot); return Err(error); }
        };
        Ok(GlmPlacement { pages, len: 0, draft_slot: None, bms_slot })
    }

    /// A second sequence starting as `source`'s first `len` rows: full pages shared, the
    /// partial tail page copied by the caller (the returned copy).
    pub fn fork(&mut self, source: &GlmPlacement, len: usize, capacity: usize)
        -> Result<(GlmPlacement, Option<cuteafd_engine::prefix::TailCopy>)> {
        let bms_slot = self.take_slot()?;
        let fork = match self.pool.fork(&source.pages, len, self.pool.pages_for(capacity)).context("cache pages exhausted") {
            Ok(fork) => fork,
            Err(error) => { self.give_slot(bms_slot); return Err(error); }
        };
        Ok((GlmPlacement { pages: fork.pages, len: 0, draft_slot: None, bms_slot }, fork.copy))
    }

    pub fn release(&mut self, placement: GlmPlacement) {
        self.pool.release(&placement.pages);
        self.give_slot(placement.bms_slot);
    }
}

/// One MoE layer of a tapped verify step (real rows only): the norm output the
/// router and shared expert read, the live int32 ids then FP32 gate weights
/// (`rows * topk` each), and the post-FFN residual (including both TP2 halves).
pub struct WidthTap {
    pub layer: usize,
    pub x: Vec<u8>,
    pub routes: Vec<u8>,
    pub delta: Vec<u8>,
}

/// A workspace buffer: a whole allocation, or a view inside one (a prefill
/// slot's rows in a per-field arena, #762). Either way it keeps its owner.
#[derive(Clone)]
struct Buf<'a> {
    buffer: cuteafd_ffi::CuteafdDeviceBuffer,
    _owner: Rc<Dev<'a>>,
}

impl<'a> Buf<'a> {
    fn owned(allocation: Dev<'a>) -> Self {
        Self { buffer: allocation.buffer, _owner: Rc::new(allocation) }
    }

    /// `bytes` at `offset` of this buffer, keeping its owner.
    fn view(&self, offset: usize, bytes: usize) -> Result<Self> {
        ensure!(offset + bytes <= self.buffer.bytes, "workspace view of {bytes} B at {offset} past {} B",
            self.buffer.bytes);
        Ok(Self { buffer: GlmEngine::region(self.buffer, offset, bytes), _owner: self._owner.clone() })
    }
}

/// One step's buffers on one GPU. Decode owns every buffer. A prefill slot's
/// row buffers are views at `slot * unit` into per-field arenas spanning the
/// admitted reserve, and its hook-local storage (program and top-k scratch,
/// logits rows, LM head, EXLR8 execution, native dense scratch, router
/// staging) is the one every slot on the GPU shares (#762): all slots run on
/// the GPU's one stream, and no hook reads that storage after it returns.
#[derive(Clone)]
struct Workspace<'a> {
    usage_rows: Option<Buf<'a>>,
    rows: usize,
    lane: usize,
    h: Buf<'a>,
    x: Buf<'a>,
    query: Buf<'a>,
    q_resid: Buf<'a>,
    q_fp8: Buf<'a>,
    head_weights: Buf<'a>,
    indices: Buf<'a>,
    lengths: Buf<'a>,
    attn: Buf<'a>,
    delta: Buf<'a>,
    positions: Buf<'a>,
    slots: Buf<'a>,
    page_table: Buf<'a>,
    cache_lengths: Buf<'a>,
    scratch: Buf<'a>,
    topk_scratch: Buf<'a>,
    logits: Buf<'a>,
    /// MoE: router logits (FP32), routes, wire rows, shared-expert output,
    /// rank partial planes, and their pinned staging.
    router_logits: Buf<'a>,
    route_ids: Buf<'a>,
    route_weights: Buf<'a>,
    wire: Buf<'a>,
    /// GLM 5.3 prefill slot's FP8 K32 `wire` as a Spark request plane
    /// (`None` on decode workspaces, Mistral Large 4, peer rank, or odd non-page-aligned
    /// diagnostic units; BF16 `x` requests remain host-staged).
    wire_request: Option<Rc<crate::shared::spark_waves::RequestPlane>>,
    shared: Buf<'a>,
    /// Decode and the prefill slots each have an arena; weights remain shared per GPU.
    native_shared: Option<Rc<crate::shared::experts::exlr8::Exlr8Execution<'a>>>,
    /// Native dense scratch (EXLR8 checkpoint dense operands), when the layers run natively.
    native_dense: Option<Rc<native_dense::NativeScratch<'a>>>,
    payload: Option<Buf<'a>>,
    router_host: Rc<RefCell<Option<HostAllocation<'a>>>>,
    /// The step's token ids (U32, gathered from the device embedding table).
    ids: Buf<'a>,
    /// Greedy selection of the logits rows inside the decode graph: U32 ids, then U32 statuses.
    select: Buf<'a>,
    /// The cuBLAS LM head (rank 0 only); dropped before its workspace.
    head: Option<Rc<VocabularyHead<'a>>>,
    _head_workspace: Option<Buf<'a>>,
    core_head: Option<Rc<super::core_runtime::CoreHead<'a>>>,
    core: Option<Rc<super::core_runtime::CoreScratch<'a>>>,
    /// Attention core, down core, reduction target; private to this row slot.
    core_rows: Option<[Buf<'a>; 3]>,
    /// Shared 16-byte `DecodeStepHeader` (`live_rows` at byte 0), decode workspaces only.
    step_header: Option<Buf<'a>>,
}

impl Workspace<'_> {
    pub(super) fn step_header_ref(&self) -> Result<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        let buf = self.step_header.as_ref()
            .context("decode step header not allocated on this workspace")?
            .buffer;
        cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(buf)
    }
}

/// The rows of a prefill call's media chunk (indices relative to the call)
/// that one embed of `t` rows at call offset `begin` covers, rebased to that
/// embed, with their feature rows (`row` bytes each).
fn unit_media(chunk: &cuteafd_engine::media::MediaChunk, begin: usize, t: usize, row: usize) -> (Vec<u32>, Vec<u8>) {
    let (mut indices, mut features) = (Vec::new(), Vec::new());
    for (i, &index) in chunk.indices.iter().enumerate() {
        let index = index as usize;
        if (begin..begin + t).contains(&index) {
            indices.push((index - begin) as u32);
            features.extend_from_slice(&chunk.features[i * row..(i + 1) * row]);
        }
    }
    (indices, features)
}

fn decode_graph_eligible(decode: bool, logit_rows: usize, hooked: bool,
    complete: bool, pending_media: bool) -> bool {
    decode && logit_rows > 0 && !hooked && complete && !pending_media
}

fn usage_lookup() -> Vec<i32> {
    use cuteafd_loader_glm5::placement::families::glm5::USAGE_MAX_ROWS;
    [false, true].into_iter().flat_map(|decode| (0..=USAGE_MAX_ROWS).flat_map(move |rows| {
        if decode { [0, rows as i32] } else { [rows as i32, 0] }
    })).collect()
}

fn usage_lookup_offset(decode: bool, rows: usize) -> Result<usize> {
    use cuteafd_loader_glm5::placement::families::glm5::USAGE_MAX_ROWS;
    ensure!(rows <= USAGE_MAX_ROWS, "GLM usage rows exceed the admitted unit");
    Ok((usize::from(decode) * (USAGE_MAX_ROWS + 1) + rows) * 8)
}

/// # Safety
/// Canonical IDs/row metadata and stream remain live through counter graph retirement.
unsafe fn record_glm_routes(usage: Option<&cuteafd_ffi::expert_usage::ExpertUsage<'_>>,
    device: i32, rank: usize, index: usize, ids: *const c_void, rows: usize,
    real_rows: Option<*const i32>, stream: *mut c_void) -> Result<()> {
    if rank != 0 { return Ok(()); }
    let Some(usage) = usage else { return Ok(()); };
    let real_rows = real_rows.context("GLM canonical usage metadata missing")?;
    for (phase, offset) in [(cuteafd_ffi::expert_usage::UsagePhase::Prefill, 0),
        (cuteafd_ffi::expert_usage::UsagePhase::Decode, 1)] {
        // SAFETY: the replay metadata holds both phase counts; only one is nonzero.
        unsafe { usage.routes(device, index, phase)?.record(ids, rows, Some(real_rows.add(offset)),
            u32::MAX, true, stream)?; }
    }
    Ok(())
}

#[cfg(test)]
mod media_unit_tests {
    #[test]
    fn image_chunks_inject_eagerly_but_following_text_uses_graphs() {
        let route = |pending| super::decode_graph_eligible(true, 1, false, true, pending);
        assert!(route(false), "text decode retains its captured gather");
        assert!(!route(true), "pending image rows must use the injecting path");
        assert!(route(false), "the next text-only call resumes graphs");
        for (decode, rows, hooked, complete) in [
            (false, 1, false, true), (true, 0, false, true),
            (true, 1, true, true), (true, 1, false, false),
        ] {
            assert!(!super::decode_graph_eligible(decode, rows, hooked, complete, false));
        }
    }
    /// A call's media rows split across its units exactly once each, rebased to each unit.
    #[test]
    fn units_partition_the_call_media_rows() {
        let row = 4;
        let chunk = cuteafd_engine::media::MediaChunk { indices: vec![1, 2, 5, 9, 10],
            features: (0..5u8).flat_map(|i| [i; 4]).collect(), mask: Vec::new() };
        let mut seen = Vec::new();
        for (begin, t) in [(0, 3), (3, 4), (7, 5)] {
            let (indices, features) = super::unit_media(&chunk, begin, t, row);
            assert_eq!(features.len(), indices.len() * row);
            assert!(indices.iter().all(|&i| (i as usize) < t));
            for (k, &i) in indices.iter().enumerate() {
                seen.push((begin + i as usize, features[k * row]));
            }
        }
        assert_eq!(seen, [(1, 0), (2, 1), (5, 2), (9, 3), (10, 4)]);
        assert_eq!(super::unit_media(&chunk, 3, 2, row).0, Vec::<u32>::new());
    }
}

/// A GPU's prefill slots: one view per slot into the same arenas.
type SlotViews<'a> = Vec<Workspace<'a>>;

/// A GPU's hook-local step storage ([`Workspace`]), shared by its prefill slots.
struct SharedStep<'a> {
    scratch: Buf<'a>,
    topk_scratch: Buf<'a>,
    native_shared: Option<Rc<crate::shared::experts::exlr8::Exlr8Execution<'a>>>,
    native_dense: Option<Rc<native_dense::NativeScratch<'a>>>,
    router_host: Rc<RefCell<Option<HostAllocation<'a>>>>,
    head: Option<Rc<VocabularyHead<'a>>>,
    head_workspace: Option<Buf<'a>>,
    core_head: Option<Rc<super::core_runtime::CoreHead<'a>>>,
    core: Option<Rc<super::core_runtime::CoreScratch<'a>>>,
    step_header: Option<Buf<'a>>,
}

/// A GPU's row arenas (`step_row_widths` order), each `rows` rows, and the
/// per-slot page tables.
struct StepRows<'a> {
    rows: usize,
    widths: [usize; 19],
    arenas: Vec<Buf<'a>>,
    logits: Buf<'a>,
    select: Buf<'a>,
    payload: Option<Buf<'a>>,
    page_tables: Vec<Buf<'a>>,
    usage_rows: Vec<Buf<'a>>,
    core_rows: Option<[Buf<'a>; 3]>,
}

impl<'a> StepRows<'a> {
    /// The workspace of rows `[first, first + rows)` with `shared` storage and
    /// `page_table` (a placeholder field, zero bytes per row, is the whole
    /// placeholder in every view).
    fn view(&self, shared: &SharedStep<'a>, lane: usize, first: usize, rows: usize, page_table: Buf<'a>) -> Result<Workspace<'a>> {
        ensure!(first + rows <= self.rows, "slot rows {first}+{rows} past the {}-row arenas", self.rows);
        let field = |index: usize| -> Result<Buf<'a>> {
            let width = self.widths[index];
            if width == 0 { return Ok(self.arenas[index].clone()); }
            self.arenas[index].view(first * width, rows * width)
        };
        Ok(Workspace { usage_rows: self.usage_rows.get(lane).cloned(), rows, lane, h: field(0)?, x: field(1)?, query: field(2)?, q_resid: field(3)?, q_fp8: field(4)?,
            head_weights: field(5)?, indices: field(6)?, lengths: field(7)?, attn: field(8)?, delta: field(9)?,
            positions: field(10)?, slots: field(11)?, page_table, cache_lengths: field(12)?,
            scratch: shared.scratch.clone(), topk_scratch: shared.topk_scratch.clone(), logits: self.logits.clone(),
            router_logits: field(13)?, route_ids: field(14)?, route_weights: field(15)?, wire: field(16)?,
            wire_request: None,
            shared: field(17)?, native_shared: shared.native_shared.clone(), native_dense: shared.native_dense.clone(),
            payload: self.payload.as_ref().map(|payload| {
                let row = payload.buffer.bytes / self.rows;
                payload.view(first * row, rows * row)
            }).transpose()?,
            router_host: shared.router_host.clone(), ids: field(18)?,
            select: self.select.view(first * 8, rows * 8)?,
            head: shared.head.clone(), _head_workspace: shared.head_workspace.clone(),
            core_head: shared.core_head.clone(), core: shared.core.clone(),
            core_rows: self.core_rows.as_ref().map(|arenas| -> Result<_> {
                let view = |plane: usize| {
                    let width = arenas[plane].buffer.bytes / self.rows;
                    arenas[plane].view(first * width, rows * width)
                };
                Ok([view(0)?, view(1)?, view(2)?])
            }).transpose()?,
            step_header: shared.step_header.clone() })
    }
}

/// The second GPU of a two-GPU head split (rank 1): its share of every layer
/// (half the heads' q_b, kv_b and o_proj; half the dense and shared-expert
/// intermediate), its copy of the latent and index caches (the replicated
/// latent projection and DSA indexer write identical records on both GPUs),
/// RoPE table, workspaces and captured decode segments.
pub struct GlmPeer<'a> {
    pub device: i32,
    pub stream: *mut c_void,
    stream_owner: Rc<crate::shared::memory::device::Stream<'a>>,
    released: crate::shared::memory::device::Event<'a>,
    pub layers: Vec<GlmLayer<'a>>,
    kv: Vec<Dev<'a>>,
    index: Vec<Option<Dev<'a>>>,
    cos_sin: Dev<'a>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    prefill_slots: RefCell<SlotViews<'a>>,
    graphs: RefCell<crate::shared::decode_graph::GraphBank<GraphKey, GraphExec<'a>>>,
    /// L2 prefetch of its next layer's weights while rank 0 waits in a decode exchange.
    l2: Option<crate::shared::l2_prefetch::L2Prefetch>,
}

/// Exchange slot of layer `index`, lane `lane`: its attention partials (`ffn`
/// false) or its FFN exchange (dense partials, the shared-expert partial from
/// rank 1, the routed + shared sum from rank 0), by layer parity.
fn slot(index: usize, ffn: bool, lane: usize) -> usize {
    4 * lane + 2 * (index % 2) + usize::from(ffn)
}

fn slot_of(index: usize, ffn: bool, lane: usize) -> usize { slot(index, ffn, lane) }

/// The context prefill plan an attention uses: a unit-driven call selects its
/// unit explicitly (set before either rank's attention for that unit); a
/// single-pass step (`usize::MAX`, set by `step_tables`) uses its lane's plan.
fn context_plan_index(unit: usize, lane: usize) -> usize {
    if unit == usize::MAX { lane } else { unit }
}

fn context_single_step(unit: &Cell<usize>, reuse: &Cell<bool>, owner: &RefCell<[Option<(usize, usize)>; 2]>) {
    unit.set(usize::MAX);
    reuse.set(false);
    *owner.borrow_mut() = [None; 2];
}

fn context_staging_turn(owner: &mut [Option<(usize, usize)>; 2], parity: usize, index: usize, lane: usize) -> bool {
    let reuse = lane > 0 && owner[parity] == Some((index, lane - 1));
    owner[parity] = Some((index, lane));
    reuse
}

/// Borrowed workspaces of the head split's second GPU.
enum PeerWorkspaces<'e, 'a> {
    Decode(std::cell::Ref<'e, Option<Workspace<'a>>>),
    Lanes(std::cell::Ref<'e, [Workspace<'a>]>),
}

impl<'a> PeerWorkspaces<'_, 'a> {
    fn get(&self, lane: usize) -> Result<&Workspace<'a>> {
        match self {
            Self::Decode(w) => w.as_ref().context("peer decode workspace"),
            Self::Lanes(w) => w.get(lane).context("peer lane workspace"),
        }
    }
}

/// A step's logits: on the device (one workspace's rows), or downloaded
/// (rows spanning several prefill lanes).
enum StepLogits {
    Device(DeviceLogits),
    Host(Vec<f32>),
}

pub struct GlmEngine<'a> {
    pub spark_bf16: bool,
    /// Per rank: bound native dense programs and the prefill unpack staging
    /// (EXLR8 checkpoint dense operands); empty on the official path.
    pub native_dense: Vec<Option<native_dense::NativePrograms<'a>>>,
    pub native_scratch: Vec<[cuteafd_loader_glm5::families::glm5::native::ScratchLayout; 2]>,
    core_programs: Vec<Option<super::core_runtime::CorePrograms<'a>>>,
    core_admission: Option<cuteafd_loader_glm5::families::glm5::core::CoreCharges>,
    /// Target decode/prefill share one arena; CoreHead enforces same-stream FIFO.
    target_core_head: Option<Rc<super::core_runtime::CoreHead<'a>>>,
    pub exlr8_prefill_activations: super::Exlr8PrefillActivations,
    pub native_experts: Vec<crate::shared::experts::exlr8::NativeExperts<'a>>,
    quantize_grid: Fp8QuantizeGrid,
    pub library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub cfg: GlmDsaConfig,
    pub weights: GlmWeights<'a>,
    pub stream: *mut c_void,
    stream_owner: Rc<crate::shared::memory::device::Stream<'a>>,
    pub max_context: usize,
    pub prefill_rows: usize,
    /// Compiled decode workspace/program capacity (`64` or `128`).
    pub decode_rows: usize,
    /// Resolved serving decode/verify row cap (`1..=decode_rows`).
    pub verify_rows: usize,
    /// Maximum rows per Spark decode handoff (`64` on EXLR8, `decode_rows` on EXL3/FP8).
    pub spark_decode_rows: usize,
    packed_row_cap: Cell<Option<usize>>,
    packed_fallback_reason: RefCell<String>,
    pub pages: usize,
    pub max_pool_tokens_no_onboard: Option<u64>,
    pub admitted_host_config: Option<cuteafd_hostcache::config::Config>,
    /// BMS latent pages (`MLA_KV_CACHE=i4m`, `i4m:i8`; #419 stage 1): staging, launch rows,
    /// seal list and seal programs, bound by [`Self::bind_bms`]. None on every other record.
    bms: Option<super::bms_state::GlmBms<'a>>,
    kv: Vec<Dev<'a>>,
    index: Vec<Option<Dev<'a>>>,
    cos_sin: Dev<'a>,
    /// The one prefill transport: every unit's waves, up to `prefill_lanes`
    /// outstanding, each landing in its own return slot. Declared before
    /// `prefill_slots` so link QPs and device request-plane MRs always drop
    /// before prefill slot arenas are freed. Decode keeps its own link (its
    /// captured graphs bake one intake's planes).
    pub prefill_link: RefCell<Option<SparkLink<'a>>>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    /// Prefill slot views (a serial prefill uses slot 0): every unit in
    /// flight on the one Spark transport owns a slot (PLAN "Prefill
    /// contract"), whose rows are views at `slot * unit` into arenas spanning
    /// the slots' units.
    prefill_slots: RefCell<SlotViews<'a>>,
    /// Prefill slots (every per-slot owner: exchange slots, commit blocks,
    /// KV tables, TP2).
    prefill_lanes: usize,
    /// The prefill shape: `prefill_lanes` units of `prefill_rows`.
    depth: crate::shared::prefill_depth::PrefillDepth,
    /// Recorded after a unit's route/wire copies to its pinned staging: the
    /// host waits for these copies only, never the whole stream.
    staged: Cell<*mut c_void>,
    /// Under context, per staging parity: the (layer, unit) whose attention
    /// last filled it. A unit reuses the view only when its same-sequence
    /// predecessor filled it at this layer; otherwise it gathers its history.
    staging_owner: RefCell<[Option<(usize, usize)>; 2]>,
    /// Set by [`Self::context_unit_turn`] for the attention about to run.
    context_reuse: Cell<bool>,
    /// Probe metadata only: no device synchronization or allocation at dispatch.
    pub last_prefill_units: Cell<usize>,
    /// The prefill unit whose attention runs next (its context gather/commit plan).
    context_unit: Cell<usize>,
    /// Its tokio runtime (receives poll on the engine thread).
    pub prefill_runtime: Option<tokio::runtime::Runtime>,
    terminal: Cell<crate::shared::peer_split::TerminalState>,
    /// Rows one pipelined prefill call streams through its units (`--prefill-span-rows`).
    pub prefill_span_rows: usize,
    /// Benchmarks: MoE layers skip the Spark exchange (see
    /// `EngineArgs::skip_routed_experts`) and reduce zero partials of
    /// [`SKIP_RANKS`] ranks uploaded through this host-mode intake.
    skip: Option<SparkIntake<'a>>,
    /// Host time per phase since the last reset: GPU wait before the expert
    /// request, the Spark exchange, the logits download.
    pub profile: RefCell<[f64; 3]>,
    /// The media rows of the prefill call in flight (absolute start, rows):
    /// each prefill embed overwrites its rows' image features (see
    /// [`Self::prefill_media_device`]). Empty for text and decode.
    pending_media: RefCell<Option<(usize, cuteafd_engine::media::MediaChunk)>>,
    /// Host seconds inside the exchanges: building and posting requests,
    /// copying received partials into the pinned staging.
    pub exchange_host: RefCell<[f64; 4]>,
    /// `glm-golden --width-invariance` only: each MoE layer's input rows, staged
    /// routes and routed+shared output of the steps it verifies.
    pub width_taps: RefCell<Option<Vec<WidthTap>>>,
    graphs: RefCell<crate::shared::decode_graph::GraphBank<GraphKey, GraphExec<'a>>>,
    use_graphs: bool,
    decode_buckets_active: Cell<bool>,
    /// Per-rank owner-backed 16-byte device `DecodeStepHeader` reference while recording/running
    /// a zero-waste bucketed decode graph segment; `None` outside bucketed capture.
    active_step_header: [Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>; 2],
    pub(super) expert_usage: Option<cuteafd_ffi::expert_usage::ExpertUsage<'a>>,
    usage_lookup: Option<HostAllocation<'a>>,
    pub(super) usage_active: Cell<bool>,
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    graphs_ready: Cell<bool>,
    /// The DFlash2 drafter; every step taps its target layers.
    pub drafter: Option<super::drafter::GlmDrafter<'a>>,
    /// Prefix mark slots admission charged (0: none): each a window-ring drafter's draft windows
    /// and, on BMS pages, one request slot's open-page staging.
    pub prefix_mark_slots: usize,
    draft_core_head: Option<super::core_runtime::CoreHead<'a>>,
    pub(super) attention_plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
    /// L2 prefetch of the next layer's weights during decode exchanges.
    pub l2: Option<crate::shared::l2_prefetch::L2Prefetch>,
    /// The token embedding table (resident on this GPU or read from its shard).
    pub embedding: TokenEmbedding<'a>,
    /// Activation policy for selectable FP8 prefill projections; auto uses W8A8.
    pub fp8_prefill: cuteafd_loader_plan::plan::fp8_prefill::Policy,
    /// `CUTEAFD_DIAG_SELECTION_DUMP` (diagnostic): eager decode reads back each
    /// full indexer layer's top-k as logical tokens. None: no drain or copy.
    pub(super) selection_dump: Option<std::sync::Arc<crate::shared::selection_dump::SelectionDump>>,
    /// This engine's GPU (rank 0 of a head split).
    pub device: i32,
    /// Token-split attention (K3): the build's programs, set at construction (each GPU's
    /// pools then hold half the page ids), and once the peer is attached, its buffers and
    /// exchange (dropped before the head split's exchange, whose abort words it borrows).
    context_mode: Option<GlmContext>,
    layer_execution: Option<layers::Execution<'a>>,
    context: Option<context::GlmContextSplit<'a>>,
    /// Per prefill lane (decode: lane 0) and rank: this step's context tables.
    context_units: RefCell<Vec<[context::ContextUnit; 2]>>,
    /// The head split's second GPU and the exchange between the two.
    peer: Option<GlmPeer<'a>>,
    exchange: Option<std::rc::Rc<PeerExchange<'a>>>,
    tp2: Option<Pair<'a>>,
    whole: Option<crate::shared::experts::rtx::pair::Whole<'a>>,
    tp2_exchange: ExchangeDtype,
    force_route_check: Cell<bool>,
}

/// Per layer the latent record pool and (full-indexer layers) the index-key
/// pool, zeroed, and the RoPE table, on the current device.
#[allow(clippy::type_complexity)]
fn caches<'a>(library: &'a NativeLibrary, cfg: &GlmDsaConfig, layers: &[GlmLayer<'_>], pages: usize, max_context: usize,
    rope_alpha: Option<&super::weights::RopeAlpha<'_>>, cos_sin: Dev<'a>)
    -> Result<(Vec<Dev<'a>>, Vec<Option<Dev<'a>>>, Dev<'a>)> {
    let zeroed = |bytes: usize| -> Result<Dev<'a>> {
        let allocation = DeviceAllocation::new(library, bytes.max(256), Tag::kv("glm/kv-pools"))?;
        library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
        Ok(allocation)
    };
    // One page past the pool is the scratch page padded decode rows write.
    let owns = |layer: &GlmLayer<'_>| layer.holds_attention();
    // Each latent owner's records at its own size (656 B with RoPE, 528 B
    // without; a BMS page's headers after its 64 records); a latent-sharing layer
    // reads its source's pool and holds none.
    let kv = layers.iter().enumerate().map(|(index, layer)| zeroed(if owns(layer) && cfg.owns_kv(index) {
        (pages + 1) * cfg.page_bytes(index) } else { 256 })).collect::<Result<Vec<_>>>()?;
    let index = layers.iter()
        .map(|l| (owns(l) && l.full_indexer).then(|| zeroed((pages + 1) * INDEX_PAGE_BYTES)).transpose())
        .collect::<Result<Vec<_>>>()?;
    fill_rotary(library, cfg, rope_alpha, max_context, &cos_sin)?;
    Ok((kv, index, cos_sin))
}

pub(super) fn fill_rotary(library: &NativeLibrary, cfg: &GlmDsaConfig,
    rope_alpha: Option<&super::weights::RopeAlpha<'_>>, max_context: usize, cos_sin: &Dev<'_>) -> Result<()> {
    let table = rotary_table(cfg, rope_alpha, max_context)?;
    ensure!(table.len().checked_mul(4).is_some_and(|bytes| bytes <= cos_sin.buffer.bytes),
        "GLM rotary table exceeds admitted target view");
    library.copy_h2d(cos_sin.buffer, bytes_of(&table))
}

fn rotary_table(cfg: &GlmDsaConfig, rope_alpha: Option<&super::weights::RopeAlpha<'_>>,
    max_context: usize) -> Result<Vec<f32>> {
    // cos | sin of position * theta^(-2i/64), FP32 like the reference's inv_freq;
    // Mistral Large 4: interleaved YaRN with the checkpoint's LeRoPE scale.
    let dim = cfg.qk_rope_head_dim;
    let table = if let Some(ml4) = cfg.variant.ml4() {
        ml4.rope_table(&rope_alpha.context("Mistral Large 4 RoPE needs lerope.alpha")?.values()?, max_context)?
    } else {
    let mut table = vec![0f32; max_context * dim];
    let inv: Vec<f32> = (0..dim / 2).map(|i| 1.0 / (cfg.rope_theta as f32).powf((2 * i) as f32 / dim as f32)).collect();
    for p in 0..max_context {
        for (i, f) in inv.iter().enumerate() {
            let angle = p as f32 * f;
            table[p * dim + i] = angle.cos();
            table[p * dim + dim / 2 + i] = angle.sin();
        }
    }
    table
    };
    Ok(table)
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices viewed as bytes for host->device copies.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
mod paged_layer_tests {
    use super::paged_layers;
    use cuteafd_loader::plan::testing;
    use cuteafd_loader_glm5::families::glm5::GlmDsaConfig;

    /// The prefix snapshot once selected Mistral Large 4's layers by GLM's q-LoRA norm and came
    /// back empty: every family config, on every placement shape, must page the records its
    /// cache holds, and exactly the latent owners'.
    #[test]
    fn every_placement_pages_every_latent_owner_once() {
        for config in [testing::glm5_config(), testing::mistral_large4_config()] {
            let cfg = GlmDsaConfig::from_hf(&config).unwrap();
            let owners: Vec<u8> = (0..cfg.layers).map(|l| (l % 2) as u8).collect();
            // One GPU, a head split (both ranks hold every layer), whole-layer owners.
            let shapes: Vec<Vec<Vec<bool>>> = vec![vec![vec![true; cfg.layers]], vec![vec![true; cfg.layers]; 2],
                (0..2u8).map(|rank| owners.iter().map(|&o| o == rank).collect()).collect()];
            for ranks in shapes {
                let paged: Vec<_> = ranks.iter().map(|holds| paged_layers(&cfg, holds)).collect();
                for rank in &paged { assert!(!rank.is_empty(), "{}: a rank pages nothing", cfg.family_id()); }
                for layer in 0..cfg.layers {
                    let records: Vec<_> = paged.iter().filter_map(|rank| rank.iter().find(|(l, _)| *l == layer)).collect();
                    assert!(!records.is_empty(), "{}: layer {layer} paged nowhere", cfg.family_id());
                    for &&(_, bytes) in &records {
                        assert_eq!(bytes, cfg.owns_kv(layer).then(|| cfg.record_bytes(layer)), "{} layer {layer}", cfg.family_id());
                    }
                }
            }
        }
    }
}

/// The layers a rank's paged state (cache allocation, prefix snapshots) covers, from whether it
/// holds each layer's attention: per layer its index and its latent record row bytes (none on a
/// layer reading another's latent, whose pages its source carries).
pub fn paged_layers(cfg: &GlmDsaConfig, holds: &[bool]) -> Vec<(usize, Option<usize>)> {
    holds.iter().enumerate().filter(|(_, &held)| held)
        .map(|(layer, _)| (layer, cfg.owns_kv(layer).then(|| cfg.record_bytes(layer)))).collect()
}

fn latent_cache<'b, T>(cfg: &GlmDsaConfig, index: usize, caches: &'b [T]) -> &'b T {
    &caches[cfg.kv_source(index)]
}

/// One rank's captured startup keys and the memory samples on either side of
/// the capture pass. The planner measures the same keys against its own
/// declaration, so a coverage or fingerprint mismatch is refused there.
pub struct StartupGraphCapture {
    pub rank: usize,
    pub keys: Vec<cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmGraphKey>,
    pub before: cuteafd_loader_placement::placement::inventory::GraphMemorySample,
    pub after: cuteafd_loader_placement::placement::inventory::GraphMemorySample,
}

/// The caches store `stored` records; the loaded programs write and read `loaded` ones.
fn check_record(stored: cuteafd_core::MlaKvLayout, loaded: cuteafd_core::MlaKvLayout) -> Result<()> {
    ensure!(stored == loaded,
        "the GLM engine stores {stored} latent records, but its loaded programs use {loaded}");
    Ok(())
}

impl<'a> GlmEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: GlmDsaConfig,
        weights: GlmWeights<'a>, stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize, pages: usize,
        embedding: TokenEmbedding<'a>, depth: crate::shared::prefill_depth::PrefillDepth,
        context_mode: Option<GlmContext>, cos_sin: Dev<'a>) -> Result<Self> {
        let stream = stream_owner.raw;
        // Pages, staging and prefix state follow the configuration's record, so the loaded
        // programs must be that record's own.
        check_record(cfg.kv_cache, programs.mla_record())?;
        let prefill_lanes = depth.waves;
        ensure!((1..=4).contains(&prefill_lanes), "GLM prefill lanes must match admitted inventory");
        ensure!(depth.unit_rows == prefill_rows, "GLM prefill depth runs {}-row units, the engine {prefill_rows}",
            depth.unit_rows);
        ensure!(context_mode.is_none() || pages % 2 == 0, "a context pool has two equal halves, not {pages} pages");
        let quantize_grid = Fp8QuantizeGrid::new(library.sm_count()?, None)?;
        ensure!(embedding.hidden() == cfg.hidden, "embedding rows of {} for hidden {}", embedding.hidden(), cfg.hidden);
        let local = if context_mode.is_some() { pages / 2 } else { pages };
        let (kv, index, cos_sin) = caches(library, &cfg, &weights.layers, local, max_context, weights.rope_alpha.as_ref(), cos_sin)?;
        let device = library.cuda_get_device()?;
        Ok(Self { admitted_host_config: None, bms: None, max_pool_tokens_no_onboard: None, packed_row_cap: Cell::new(None), packed_fallback_reason: RefCell::new(String::new()), quantize_grid, device, exlr8_prefill_activations: super::Exlr8PrefillActivations::A16, native_experts: Vec::new(), native_dense: Vec::new(), native_scratch: Vec::new(), core_programs: Vec::new(), core_admission: None, peer: None, exchange: None, tp2: None, whole: None, tp2_exchange: ExchangeDtype::Bf16, force_route_check: Cell::new(false), context_mode, context: None, layer_execution: None,
            context_units: RefCell::new(Vec::new()), library, programs, cfg, weights, stream, stream_owner, max_context, prefill_rows, decode_rows: DECODE_ROWS, verify_rows: DECODE_ROWS, spark_decode_rows: DECODE_ROWS, pages, kv, index, cos_sin,
            decode_workspace: RefCell::new(None), prefill_slots: RefCell::new(Vec::new()),
            prefill_lanes, depth,
            staged: Cell::new(library.cuda_event_create_ordering()?),
            staging_owner: RefCell::new([None; 2]), context_reuse: Cell::new(false), last_prefill_units: Cell::new(0), context_unit: Cell::new(0), prefill_link: RefCell::new(None), prefill_runtime: None,
            attention_plan: cuteafd_core::coordinator_programs::AttentionReductionPlan::new(DECODE_ROWS, None, None)?,
            terminal: Cell::new(crate::shared::peer_split::TerminalState::Active), spark_bf16: false, prefill_span_rows: prefill_lanes * prefill_rows, skip: None, l2: None, profile: RefCell::new([0.0; 3]),
            pending_media: RefCell::new(None),
            exchange_host: RefCell::new([0.0; 4]), width_taps: RefCell::new(None),
            graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()),
            use_graphs: true,
            decode_buckets_active: Cell::new(false),
            active_step_header: [Cell::new(None), Cell::new(None)],
            expert_usage: None, usage_lookup: None, usage_active: Cell::new(false), graph_cycles: RefCell::new(None), graphs_ready: Cell::new(false), drafter: None, prefix_mark_slots: 0, draft_core_head: None, target_core_head: None, embedding, fp8_prefill: Default::default(), selection_dump: None })
    }

    pub(super) fn initialize_usage(&mut self, geometry: Option<cuteafd_core::expert_usage::Geometry>,
        reader: cuteafd_core::expert_usage::Reader) -> Result<()> {
        let Some(geometry) = geometry else { return Ok(()); };
        self.expert_usage = Some(cuteafd_ffi::expert_usage::ExpertUsage::new(self.library, geometry,
            &[cuteafd_ffi::expert_usage::UsageDevice { logical: 0, cuda: self.device }], reader)?);
        let _owner = cuteafd_ffi::memory_ledger::owner("glm.usage.lookup");
        let lookup = HostAllocation::new(self.library,
            cuteafd_loader_glm5::placement::families::glm5::USAGE_LOOKUP_BYTES, Tag::staging("glm/usage-lookup"))?;
        // SAFETY: fresh pinned owner is private; all later readers see immutable row pairs.
        unsafe { std::ptr::copy_nonoverlapping(usage_lookup().as_ptr(), lookup.buffer.ptr.cast(),
            cuteafd_loader_glm5::placement::families::glm5::USAGE_LOOKUP_BYTES / 4); }
        self.usage_lookup = Some(lookup);
        Ok(())
    }

    fn put_usage_rows(&self, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        let (Some(destination), Some(source)) = (&w.usage_rows, &self.usage_lookup) else { return Ok(()); };
        let rows = if self.usage_active.get() { tables.exchange_rows } else { 0 };
        let offset = usage_lookup_offset(tables.decode, rows)?;
        let source = cuteafd_ffi::CuteafdHostBuffer { ptr: source.buffer.ptr.cast::<u8>().wrapping_add(offset).cast(),
            bytes: 8, ..source.buffer };
        // SAFETY: immutable pinned lookup and workspace outlive the stream; outside capture.
        // No staging reuse fence, event synchronization, or new graph capture is needed.
        unsafe { self.library.copy_host_buffer_h2d_async(destination.buffer, source, 8, self.stream) }
    }

    pub fn bind_core(&mut self, admission: Option<cuteafd_loader_glm5::families::glm5::core::CoreCharges>) -> Result<()> {
        ensure!(self.core_programs.is_empty() && self.core_admission.is_none(), "GLM K6 programs already bound");
        ensure!(admission.as_ref().is_none_or(|a| a.ranks.len() == self.ranks()), "GLM K6 admitted rank count");
        for rank in 0..self.ranks() {
            let layers = if rank == 0 { &self.weights.layers } else { &self.peer()?.layers };
            let admitted = admission.as_ref().map(|a| &a.ranks[rank]);
            if let Some(admitted) = admitted {
                let span = cuteafd_loader_glm5::placement::families::glm5::prefill_span(
                    self.prefill_rows as u64, self.prefill_lanes as u64) as usize;
                ensure!(admitted.retained_rows == if admitted.body.is_empty() && admitted.native.is_empty() { 0 } else { self.decode_rows + span },
                    "GLM K6 retained row reserve differs from admission");
            }
            if let Some(admission) = admission.as_ref() {
                self.on(rank, || self.programs.load_matching(|name| {
                    admission_base_program(&admission.programs, name)
                }))?;
            }
            let programs = self.on(rank, || super::core_runtime::CorePrograms::new(self.programs, &self.cfg,
                layers, self.decode_rows, self.prefill_rows, self.ranks(), admitted))?;
            if let (Some(admitted), Some(exchange)) = (admitted, &self.exchange) {
                let prefix = self.prefill_rows.max(self.decode_rows) * self.cfg.hidden * self.tp2_exchange.element_bytes();
                ensure!(exchange.slot_bytes().checked_sub(prefix).and_then(|n| n.checked_mul(4 * self.prefill_lanes))
                    == Some(admitted.receive_suffix), "GLM K6 peer suffix differs from admission");
            }
            self.core_programs.push(programs);
        }
        if matches!(&self.weights.head,super::weights::GlmHead::K6(_) | super::weights::GlmHead::BlockFp8(_)) {
            self.target_core_head = Some(Rc::new(super::core_runtime::CoreHead::new(self.programs, &self.weights.head, self.decode_rows,
                crate::shared::memory::device::Device { library: self.library, id: self.device }, self.stream,
                admission.as_ref().map(|a| &a.ranks[0])
                    .context("GLM native target head has no admitted scratch")?, false,
                Tag::workspace("glm/target-head-projection"))?));
        }
        self.core_admission = admission;
        Ok(())
    }

    pub fn bind_draft_core_head(&mut self) -> Result<()> {
        if let Some(drafter) = &self.drafter {
            if !matches!(&self.weights.head,super::weights::GlmHead::K6(_) | super::weights::GlmHead::BlockFp8(_)) { return Ok(()); }
            let rows = drafter.max_batch_sequences().checked_mul(drafter.cfg.block)
                .context("GLM K6 drafter head row extent overflow")?;
            self.draft_core_head = Some(super::core_runtime::CoreHead::new(self.programs, &self.weights.head, rows,
                crate::shared::memory::device::Device { library: self.library, id: self.device }, self.stream,
                self.core_admission.as_ref().map(|a| &a.ranks[0])
                    .context("GLM native drafter head has no admitted scratch")?, true,
                Tag::drafter_workspace("glm/draft-head-projection"))?);
        }
        Ok(())
    }

    pub fn draft_target_head(&self) -> Result<crate::shared::speculation::dflash::TargetHead<'_>> {
        match &self.weights.head {
            super::weights::GlmHead::K6(_) | super::weights::GlmHead::BlockFp8(_) => Ok(self.draft_core_head.as_ref()
                .context("GLM K6 drafter head scratch not admitted")?.target(&self.weights.head)),
            head => head.target(),
        }
    }

    /// Every layer's latent record pool at its row bytes (64-row pages; none on a layer
    /// reading another's latent) and, on full-indexer layers, its index-key pool (8448 B per
    /// page: 64 x 128 E4M3 keys, then 64 FP32 scales).
    pub fn paged_buffers(&self)
        -> Vec<(Option<(cuteafd_ffi::CuteafdDeviceBuffer, usize)>, Option<cuteafd_ffi::CuteafdDeviceBuffer>)> {
        self.paged_buffers_on(0)
    }

    /// [`Self::paged_buffers`] of rank `rank` (1: the head split's copy on its second GPU).
    /// Rank `rank`'s paged state per attention layer it holds: the latent records at their row
    /// bytes (656 B; Mistral Large 4's NoPE 528 B; none on a layer reading another's latent,
    /// whose pages its source carries) and full-indexer layers' index pages.
    pub fn paged_buffers_on(&self, rank: usize)
        -> Vec<(Option<(cuteafd_ffi::CuteafdDeviceBuffer, usize)>, Option<cuteafd_ffi::CuteafdDeviceBuffer>)> {
        let (kv, index) = match (rank, &self.peer) {
            (1, Some(peer)) => (&peer.kv, &peer.index),
            _ => (&self.kv, &self.index),
        };
        let layers = if rank == 1 { &self.peer.as_ref().unwrap().layers } else { &self.weights.layers };
        let holds: Vec<bool> = layers.iter().map(GlmLayer::holds_attention).collect();
        paged_layers(&self.cfg, &holds).into_iter()
            .map(|(layer, records)| (records.map(|bytes| (kv[layer].buffer, bytes)), index[layer].as_ref().map(|i| i.buffer)))
            .collect()
    }

    /// GPUs this engine runs on: 2 under a head split.
    pub fn ranks(&self) -> usize {
        1 + usize::from(self.peer.is_some())
    }

    /// Allocate and bind a BMS launch's pages (#419 stage 1), after every attachment and the
    /// decode-graph switch: one GPU holding every loaded attention layer, graphless, one prefill
    /// unit at a time. The launch gate (`bms::require_launchable`) refused every other setup
    /// before anything was allocated; these checks keep the engine to it. Nothing for another
    /// record.
    pub fn bind_bms(&mut self) -> Result<()> {
        if !self.cfg.kv_cache.is_bms() { return Ok(()); }
        ensure!(self.bms.is_none(), "GLM BMS pages bound twice");
        ensure!(self.peer.is_none() && self.context_mode.is_none() && self.context.is_none() && self.layer_execution.is_none(),
            "GLM BMS pages are served by one GPU holding every attention layer (no head split, layers or context placement)");
        ensure!(!self.use_graphs && !self.graphs_ready.get() && !self.decode_buckets_active(),
            "GLM BMS pages decode without CUDA graphs (DECODE_GRAPHS=off)");
        ensure!(self.prefill_lanes == 1, "GLM BMS pages prefill one unit at a time (PREFILL_WAVES=1), not {}",
            self.prefill_lanes);
        ensure!(!self.weights.layers.iter().any(GlmLayer::is_native), "EXLR8 GLM 5.3 stores fp8 latent records, not {}",
            self.cfg.kv_cache);
        let holds: Vec<bool> = self.weights.layers.iter().map(GlmLayer::holds_attention).collect();
        let pools: Vec<cuteafd_ffi::CuteafdDeviceBuffer> = self.kv.iter().map(|kv| kv.buffer).collect();
        let device = crate::shared::memory::device::Device { library: self.library, id: self.device };
        self.bms = Some(super::bms_state::GlmBms::new(device, self.stream, self.programs, &self.cfg, &holds, &pools,
            self.prefill_rows, self.prefill_lanes)?);
        Ok(())
    }

    /// The BMS staging-slot pool every placement takes its slot from (None: no BMS pages).
    pub fn bms_slots(&self) -> Option<&super::bms_slots::SlotPool> { self.bms.as_ref().map(|bms| bms.slots()) }

    /// A staging slot for a new placement over BMS pages (None on every other record).
    pub fn take_bms_slot(&self) -> Result<Option<usize>> { super::bms_slots::take(self.bms_slots()) }

    /// Give a released placement's staging slot back.
    pub fn give_bms_slot(&self, slot: Option<usize>) { super::bms_slots::give(self.bms_slots(), slot) }

    /// The open-page segment a prefix mark carries (None: no BMS pages).
    pub fn bms_mark_segment(&self) -> Option<cuteafd_core::BmsMarkSegment> {
        self.bms.as_ref().map(super::bms_state::GlmBms::mark_segment)
    }

    /// Staging slot `slot`'s open pages, as [`Self::bms_mark_segment`] lays them out.
    pub fn bms_slot_staging(&self, slot: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        self.bms.as_ref().context("GLM BMS staging without BMS pages")?.slot_staging(slot)
    }

    /// Seal, on the engine stream, every BMS page the host commits `(placement, length before)`
    /// completed (each placement's committed length now): after a decode round's accept loop and
    /// after each teacher-forced or replayed append piece, before the next step, any prefix
    /// capture or fork and any release. Nothing without BMS pages.
    pub fn seal_committed(&self, commits: &[(&GlmPlacement, usize)]) -> Result<()> {
        let Some(bms) = &self.bms else { return Ok(()) };
        let commits = commits.iter().map(|&(placement, before)| Ok((placement.bms_slot
            .context("GLM BMS commit of a sequence without a staging slot")?, &placement.pages[..], before, placement.len)))
            .collect::<Result<Vec<_>>>()?;
        bms.seal_commits(commits)
    }

    /// Whether the latent pages are BMS pages.
    pub fn bms_pages(&self) -> bool { self.cfg.kv_cache.is_bms() }

    /// Allocates the target's device-driven peer exchange so a TP2 drafter can
    /// bind to the exact same exchange before the KV pool is allocated.
    #[allow(clippy::too_many_arguments)]
    pub fn new_peer_exchange(library: &'a NativeLibrary, cfg: &GlmDsaConfig, device: i32,
        stream: *mut c_void, peer_device: i32, peer_stream: *mut c_void, prefill_lanes: usize,
        prefill_rows: usize, decode_rows: usize, tp2_exchange: ExchangeDtype, core_bytes: usize)
        -> Result<std::rc::Rc<PeerExchange<'a>>> {
        let rows = prefill_rows.max(decode_rows);
        Ok(std::rc::Rc::new(PeerExchange::new_abortable(library,
            [RankDevice { device, stream }, RankDevice { device: peer_device, stream: peer_stream }],
            4 * prefill_lanes.max(1),
            rows * cfg.hidden * (tp2_exchange.element_bytes() + core_bytes),
            decode_peer_bytes(decode_rows, cfg.hidden, tp2_exchange))?))
    }

    /// Attaches the head split's second GPU: `device` with `stream`, holding
    /// `layers` (every layer's rank-1 share, see `GlmLoader::model`). Enables
    /// peer access both ways, loads the programs there, and allocates its
    /// caches, RoPE table and the exchange (four slots per prefill lane).
    pub fn attach_peer(&mut self, device: i32, stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, layers: Vec<GlmLayer<'a>>, cos_sin: Dev<'a>) -> Result<()> {
        self.attach_peer_with_exchange(device, stream_owner, layers, cos_sin, None)
    }

    /// Like [`Self::attach_peer`], reusing a pre-created shared [`PeerExchange`]
    /// already bound to a TP2 drafter (zero extra exchange allocations).
    pub fn attach_peer_with_exchange(&mut self, device: i32, stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, layers: Vec<GlmLayer<'a>>,
        cos_sin: Dev<'a>, shared: Option<std::rc::Rc<PeerExchange<'a>>>) -> Result<()> {
        let stream = stream_owner.raw;
        ensure!(layers.len() == self.weights.layers.len() && layers.iter().chain(&self.weights.layers).all(|l| l.split),
            "attach_peer needs the head-split shares of every loaded layer");
        let rows = self.prefill_rows.max(self.decode_rows);
        let core_bytes = if layers.iter().chain(&self.weights.layers).any(|layer|
            layer.attention_native.values().any(|w| w.layout.ranks > 1
                && w.layout.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input)) { 4 }
        else if layers.iter().chain(&self.weights.layers).any(|layer|
            layer.core.values().any(|weight| weight.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input)) { 2 } else { 0 };
        let expected_slot_bytes = rows * self.cfg.hidden * (self.tp2_exchange.element_bytes() + core_bytes);
        let exchange = match shared {
            Some(exchange) => {
                ensure!(exchange.device(0) == self.device && exchange.device(1) == device
                    && exchange.stream(0) == self.stream && exchange.stream(1) == stream
                    && exchange.slot_bytes() == expected_slot_bytes,
                    "GLM shared peer exchange geometry differs from target head split");
                exchange
            }
            None => Self::new_peer_exchange(self.library, &self.cfg, self.device, self.stream,
                device, stream, self.prefill_lanes, self.prefill_rows, self.decode_rows, self.tp2_exchange, core_bytes)?,
        };
        let wide_decode = self.decode_rows > DECODE_ROWS;
        let peer = exchange.on(1, || -> Result<GlmPeer<'a>> {
            let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms { family: self.cfg.program_family(),
                split_family: self.cfg.split_program_family() };
            self.programs.load_matching(|name| startup_base_program(selected, name) && (wide_decode || !is_wide_decode_program(name)))?;
            let (kv, index, cos_sin) = caches(self.library, &self.cfg, &layers, self.local_pages(), self.max_context,
                self.weights.rope_alpha.as_ref(), cos_sin)?;
            let released = crate::shared::memory::device::Event::new(
                crate::shared::memory::device::Device { library: self.library, id: device })?;
            Ok(GlmPeer { device, stream, stream_owner, released, layers, kv, index, cos_sin, decode_workspace: RefCell::new(None),
                prefill_slots: RefCell::new(Vec::new()), graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()),
                l2: None })
        })?;
        self.peer = Some(peer);
        self.exchange = Some(exchange);
        Ok(())
    }

    /// Whether the KV pools are page-partitioned (token-split attention).
    pub fn context_kv(&self) -> bool {
        self.context_mode.is_some()
    }

    /// Allocates the token-split buffers and exchange once the peer is attached; `extent`:
    /// the admitted compiled context (the staging the solver charged).
    pub fn attach_context(&mut self, extent: usize, manifest: &serde_json::Value) -> Result<()> {
        // Staging views each layer's own record pitch inside the widest; commits carry one
        // record plane per contract (GLM 5.x 656 B; Mistral Large 4 656 and 528 B).
        let context = self.context_mode.context("this engine was built without context attention")?;
        let exchange = self.exchange()?;
        let abort = match (exchange.abort_word(0)?, exchange.abort_word(1)?) {
            (Some(a), Some(b)) => Some([a, b]),
            _ => None,
        };
        let split = context::GlmContextSplit::new(self, context, extent, manifest, abort)?;
        self.context = Some(split);
        Ok(())
    }

    fn peer(&self) -> Result<&GlmPeer<'a>> {
        self.peer.as_ref().context("no head-split peer")
    }

    fn exchange(&self) -> Result<&PeerExchange<'a>> {
        self.exchange.as_deref().context("no head-split exchange")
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

    /// Receive slot `slot` of rank `rank`.
    fn recv(&self, rank: usize, slot: usize) -> Result<*mut c_void> {
        self.exchange()?.recv(rank, slot)
    }

    /// `name` (a `glm_*` program) for `layer`: its head-split share's (`glm2_*`) when split.
    fn program(layer: &GlmLayer<'_>, name: &str) -> String {
        match (if name.starts_with("glm_ffn_") { layer.split } else { layer.attention_split }, name.strip_prefix("glm_")) {
            (true, Some(rest)) => format!("glm2_{rest}"),
            _ => name.to_string(),
        }
    }

    /// `stem` in this variant's program namespace (`glm_norm`, `ml4_norm`).
    fn family_program(&self, stem: &str) -> String {
        format!("{}_{stem}", self.cfg.program_family())
    }

    /// The namespace of `layer`'s attention-head programs: the variant's, or a head
    /// split's share (`ml42_*`) when its heads are split over the two GPUs.
    fn ml4_attention_family(&self, layer: &GlmLayer<'_>) -> &'static str {
        if layer.attention_split { self.cfg.split_program_family().unwrap_or(self.cfg.program_family()) }
        else { self.cfg.program_family() }
    }

    /// GLM 5.3 and Mistral Large 4 zero-waste `*d_live_rows` bucketed decode graphs have cleared
    /// physical bitwise `spec == decode`, fidelity, graph VRAM (`-37.6%` to `-73.6%`), and Stage 2
    /// matched ABBA (`16/16` identical-prompt cells `0.9816–1.0071`, `0` Pass-2 captures, `0` eager
    /// fallbacks) qualification (#315). `auto` captures buckets when every required `*_live`
    /// program/ABI is present and projection thresholds align, and keeps exact-row graphs
    /// otherwise; `on` fails closed on anything missing; `off` stays exact-row.
    pub const QUALIFIED: bool = true;

    /// Whether `DECODE_GRAPH_BUCKETS=auto` is physically qualified for `decode_rows`.
    /// Stage 2 (#315) qualified `decode_rows <= 64`; wide decode (`65..=128`) stays
    /// exact-row under `auto` until wide bucket qualification clears, while explicit
    /// `DECODE_GRAPH_BUCKETS=on` allows opt-in validation.
    pub const fn qualified_for(decode_rows: usize) -> bool {
        Self::QUALIFIED && decode_rows <= DECODE_ROWS
    }

    /// Resolves the effective bucket mode for GLM 5.3 / ML4: `auto` on an unqualified build
    /// or unmeasured wide decode capacity stays exact-row.
    pub fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
        match requested {
            DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
            other => other,
        }
    }

    /// Canonical tail/drafter capture policy for GLM 5.3 / Mistral Large 4 under bucketed decode graphs:
    /// drafter taps, LM head, ML4 logit softcap, and greedy selection run outside capture at exact `live_rows`.
    pub(super) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
        BucketedTailCapturePolicy::ExactRowOutsideGraph;

    /// Records whether decode/verify CUDA graphs are enabled for this engine.
    pub fn set_decode_graphs(&mut self, enabled: bool) {
        self.use_graphs = enabled;
    }

    /// Configures zero-waste `*d_live_rows` bucketed decode graphs (`[1, 4, 8, 16, 32, 48, 64]`,
    /// extended with `[96, 128]` for explicit `on` under wide decode) after peer, context, core,
    /// native, and local-expert attachments complete. Returns whether bucketed decode graphs are active.
    pub fn set_decode_graph_buckets(&mut self, mode: DecodeGraphBuckets) -> Result<bool> {
        let effective = Self::effective_mode(mode, Self::qualified_for(self.decode_rows));
        let buckets = zero_waste_row_buckets(self.decode_rows);
        let family = self.cfg.family_id();
        // Base projection thresholds depend only on already-loaded base specs; collecting them
        // upfront (only when buckets may activate) lets `live_decode_requirements` mutably bind
        // per-rank typed `*_live` handles inside `resolve_decode_graph_buckets`.
        let core_thresholds = (effective != DecodeGraphBuckets::Off && self.use_graphs)
            .then(|| self.collect_core_projection_thresholds());
        let active = crate::shared::decode_graph::resolve_decode_graph_buckets_with_preflight(
            family,
            mode,
            self.use_graphs,
            buckets,
            (effective != mode).then_some(crate::shared::decode_graph::BucketReason::FamilyUnqualified),
            || self.live_decode_requirements(),
            |buckets| {
                let mut thresholds = super::core_runtime::glm_projection_thresholds();
                if let Some(core_thresholds) = core_thresholds {
                    thresholds.extend(core_thresholds?);
                }
                check_bucket_thresholds(buckets, &thresholds)
            },
        )?;
        if active {
            Self::TAIL_CAPTURE_POLICY.validate("glm5 tail", None)?;
        }
        self.decode_buckets_active.set(active);
        Ok(active)
    }

    fn collect_core_projection_thresholds(
        &self,
    ) -> Result<Vec<crate::shared::decode_graph::ProjectionThreshold>> {
        let mut thresholds = Vec::new();
        for core_rank in self.core_programs.iter().flatten() {
            thresholds.extend(core_rank.projections_thresholds(self.decode_rows)?);
        }
        Ok(thresholds)
    }

    pub fn decode_buckets_active(&self) -> bool {
        self.decode_buckets_active.get()
    }

    pub(super) fn active_step_header(&self, rank: usize) -> Option<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        self.active_step_header.get(rank).and_then(Cell::get)
    }

    pub(super) fn active_live_rows(&self, rank: usize) -> *const u32 {
        self.active_step_header(rank).map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
    }

    pub(super) fn enter_live_rows(&self, rank: usize, header: cuteafd_ffi::DecodeStepHeaderDeviceRef) -> LiveRowsScope<'_, 'a> {
        let previous = self.active_step_header[rank].replace(Some(header));
        LiveRowsScope { engine: self, rank, previous }
    }

    fn live_decode_requirements(&mut self) -> LiveDecodeRequirements {
        if let Some(reqs) = glm_live_decode_precheck(
            self.layer_execution.is_some(),
            !self.native_dense.is_empty() || !self.native_experts.is_empty(),
        ) {
            return reqs;
        }
        let is_ml4 = self.cfg.variant.ml4().is_some();
        let specs: Vec<GlmLayerLiveSpec> = self.weights.layers.iter().enumerate()
            .chain(self.peer.iter().flat_map(|p| p.layers.iter().enumerate()))
            .map(|(index, layer)| GlmLayerLiveSpec::from_layer(layer, self.cfg.rope(index), self.cfg.owns_kv(index)))
            .collect();
        let has_moe = specs.iter().any(|l| !l.dense);
        let has_core_split = specs.iter().any(|l| l.core_split_o || (l.dense && l.core_split_down));
        let abi_reqs = glm5_live_decode_abi_requirements(
            is_ml4,
            has_moe,
            self.ranks(),
            has_core_split,
            self.tp2.is_some(),
            self.embedding.device_gather() && self.embedding.supports_live_gather(),
        );
        let mut context_partials = std::collections::BTreeSet::new();
        if let Some(split) = &self.context {
            for table in std::iter::once(&split.partial).chain(split.partial_wide.iter()) {
                for kind in table {
                    for rank_slots in kind {
                        for name in rank_slots {
                            if !name.is_empty() {
                                context_partials.insert(name.clone());
                            }
                        }
                    }
                }
            }
        }
        let needs_fp8_expert_input = !self.spark_bf16
            || self.tp2.as_ref().is_some_and(|p| p.uses_fp8_input())
            || self.whole.as_ref().is_some_and(|w| w.uses_fp8_input());
        let decode_rows = self.decode_rows;
        let caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: self.library.missing_live_decode_abi(abi_reqs),
            is_ml4,
            ranks: self.ranks(),
            decode_rows,
            dense_intermediate: self.cfg.dense_intermediate,
            moe_intermediate: self.cfg.moe_intermediate,
            context_split: self.context.is_some(),
            context_partials: context_partials.into_iter().collect(),
            needs_fp8_expert_input,
        };
        let library = self.library;
        let programs = self.programs;
        let ranks = self.ranks();
        let rank_devices = [
            self.device,
            self.peer.as_ref().map_or(self.device, |peer| peer.device),
        ];
        let core_programs = &mut self.core_programs;
        evaluate_glm_live_decode_requirements(
            &caps,
            &specs,
            |name| {
                probe_and_load_glm_live_program(
                    programs,
                    name,
                    ranks,
                    |rank, body| {
                        crate::shared::peer_split::on_device(library, rank_devices[rank], || Ok(body()))
                    },
                    |programs, live_name, pointers| programs.program(live_name, pointers).map(|_| ()),
                )
            },
            || {
                bind_core_programs_live_per_rank(
                    core_programs,
                    programs,
                    decode_rows,
                    |rank, body| {
                        crate::shared::peer_split::on_device(library, rank_devices[rank], || Ok(body()))
                    },
                )
            },
        )
    }

    /// Launches `name` on rank `rank`'s stream. When `active_live_rows(rank)` is non-null
    /// (inside a bucketed decode graph capture), resolves `{name}_live` via [`resolve_live_program`]
    /// and appends the trailing `live_rows_ptr` device pointer operand.
    fn run_on(&self, rank: usize, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        let live_ptr = self.active_live_rows(rank);
        let (resolved, is_live) = resolve_live_program(self.programs, name, live_ptr)?;
        let mut names: Vec<&str> = Vec::with_capacity(pointers.len() + usize::from(is_live));
        let mut raw: Vec<*mut c_void> = Vec::with_capacity(pointers.len() + usize::from(is_live));
        for &(n, p) in pointers {
            names.push(n);
            raw.push(p);
        }
        if is_live {
            names.push("live_rows_ptr");
            raw.push(live_ptr.cast_mut().cast());
        }
        self.on(rank, || {
            let program = self.programs.program(&resolved, &names)?;
            // SAFETY: every pointer names a live allocation of rank `rank`'s GPU sized for
            // the rows in `scalars`; that rank's stream orders all its launches. When `is_live`
            // is true, `live_rows_ptr` points to this rank's persistent `DecodeStepHeader.live_rows`.
            unsafe { program.launch(&raw, scalars, self.stream_of(rank)) }
        })
            .with_context(|| format!("{resolved} with {scalars:?}"))
    }

    /// On rank `rank`: `h += bf16(first + second)` (`deltas` 2; the same operand
    /// order on both GPUs of a head split), `h += first` (1) or nothing (0),
    /// then `x = weight * RMSNorm(h)`.
    #[allow(clippy::too_many_arguments)]
    fn norm_full(&self, rank: usize, w: &Workspace<'_>, weight: *mut c_void, deltas: i32, rows: Scalar,
        first: *mut c_void, second: *mut c_void) -> Result<()> {
        self.run_on(rank, &self.family_program("norm"), &[("residual", w.h.buffer.ptr), ("delta0", first), ("delta1", second),
            ("weight", weight), ("out", w.x.buffer.ptr)], &[rows, Scalar::I32(deltas)])
    }

    /// Benchmarks: MoE layers skip the Spark exchange from now on.
    pub fn skip_routed_experts(&mut self) -> Result<()> {
        let rows = self.prefill_rows.max(self.decode_rows);
        self.skip = Some(SparkIntake::new(self.library, IntakeMode::Host, SKIP_RANKS, rows, self.cfg.hidden * 2)?);
        Ok(())
    }

    /// Whether MoE layers skip the Spark exchange.
    pub fn skip_routed(&self) -> bool {
        self.skip.is_some()
    }

    /// Step scratch on the current device; a caller with a different kind
    /// (context staging) states it through [`Self::alloc_tagged`].
    fn alloc(&self, bytes: usize) -> Result<Dev<'a>> {
        self.alloc_tagged(bytes, Tag::workspace("glm/step-scratch"))
    }

    fn alloc_tagged(&self, bytes: usize, tag: Tag) -> Result<Dev<'a>> {
        DeviceAllocation::new(self.library, bytes.max(256), tag)
    }

    fn run(&self, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        self.run_on(0, name, pointers, scalars)
    }

    fn scratch(&self, name: &str) -> Result<usize> {
        Ok(self.programs.spec(name)?.scratch.get("scratch").copied().unwrap_or(0) as usize)
    }

    fn workspace(&self, t: usize, decode: bool) -> Result<Workspace<'a>> {
        self.workspace_on(0, t, decode)
    }

    /// Rank `rank`'s workspace for steps of up to `t` rows (rank 1 has no
    /// router, expert or head buffers), allocated on that rank's GPU.
    fn workspace_on(&self, rank: usize, t: usize, decode: bool) -> Result<Workspace<'a>> {
        self.on(rank, || {
            let shared = self.shared_here(rank, t, decode)?;
            let rows = self.rows_here(rank, t, if decode { t } else { t.min(DECODE_ROWS) },
                if decode { t * self.pages * 4 } else { self.pages * 4 }, decode)?;
            rows.view(&shared, 0, 0, t, rows.page_tables[0].clone())
        })
    }

    /// Program and top-k scratch of a step (`decode`: covers `m64`, and `m128` when wide decode is active).
    fn step_scratch(&self, decode: bool) -> Result<cuteafd_loader_glm5::placement::families::glm5::GlmScratch> {
        let split = self.weights.layers.first().is_some_and(|l| l.split);
        let whole = self.weights.layers.iter().any(|layer| layer.attention_owner.is_some());
        let lookup = |name: &str| self.scratch(name).ok().map(|n| n as u64);
        let mut scratch = cuteafd_loader_glm5::placement::families::glm5::step_scratch_rows(
            &self.cfg, split, decode, self.decode_rows as u64, lookup)?;
        if self.cfg.variant.is_glm() && self.weights.layers.iter().any(|layer|
            layer.mlp_numerics == cuteafd_loader_placement::plan::checkpoint::ModuleNumerics::W8A8) {
            let (prefix, dense) = if split { ("glm2", self.cfg.dense_intermediate / 2) } else { ("glm", self.cfg.dense_intermediate) };
            let caps: &[&str] = if !decode { &["m4096"] } else if self.decode_rows > DECODE_ROWS { &["m64", "m128"] } else { &["m64"] };
            for &cap in caps {
                // Declared W8A8 cannot fall back, including decode graph warmup.
                scratch.programs = scratch.programs.max(self.scratch(&format!("{prefix}_ffn_i{dense}_pt_{cap}"))? as u64);
            }
        }
        if whole {
            let extra = cuteafd_loader_glm5::placement::families::glm5::step_scratch_rows(
                &self.cfg, false, decode, self.decode_rows as u64, lookup)?;
            scratch.programs = scratch.programs.max(extra.programs);
            scratch.topk = scratch.topk.max(extra.topk);
        }
        Ok(scratch)
    }

    /// Rank `rank`'s hook-local step storage for units of up to `t` rows, on
    /// the current device: program and top-k scratch, the LM head and its
    /// workspace, the EXLR8 shared-expert execution, native dense scratch and
    /// the pinned router staging. Shared by every prefill slot on the GPU.
    fn shared_here(&self, rank: usize, t: usize, decode: bool) -> Result<SharedStep<'a>> {
        let h = self.cfg.hidden;
        let lead = rank == 0;
        let scratch = self.step_scratch(decode)?;
        let native_head = matches!(self.weights.head, super::weights::GlmHead::K6(_) | super::weights::GlmHead::BlockFp8(_));
        let head_workspace = cuteafd_loader_glm5::placement::families::glm5::head_workspace_bytes(lead, native_head)
            .map(|bytes| self.alloc(bytes as usize).map(Buf::owned)).transpose()?;
        let topk = self.alloc(scratch.topk as usize)?;
        self.library.cuda_zero_bytes(topk.buffer, topk.buffer.bytes)?;
        let step_header = if decode {
            let header = Buf::owned(self.alloc(std::mem::size_of::<DecodeStepHeader>())?);
            // Reserve ordered H2D staging once at workspace creation so bucketed steps never
            // allocate and `decode.upload.0.step_header` matches admission deterministically.
            // SAFETY: `header.buffer` is a live allocation on this rank's GPU.
            unsafe { self.library.reserve_h2d_ordered(header.buffer, self.stream_of(rank))?; }
            Some(header)
        } else {
            None
        };
        Ok(SharedStep {
            scratch: Buf::owned(self.alloc(scratch.programs as usize)?),
            topk_scratch: Buf::owned(topk),
            native_shared: self.native_experts.get(rank)
                .map(|native| native.execution(self.library, self.programs).map(Rc::new)).transpose()?,
            native_dense: if self.weights.layers.iter().any(|l| l.is_native()) {
                let layout = &self.native_scratch.get(rank).context("admitted native scratch rank")?[usize::from(!decode)];
                Some(Rc::new(native_dense::NativeScratch::new(self, layout)?))
            } else { None },
            router_host: Rc::new(RefCell::new(None)),
            // SAFETY: the head workspace lives in every workspace holding the head, which drops first.
            head: if lead && !native_head {
                Some(Rc::new(unsafe { self.library.vocabulary_head_rows(head_workspace.as_ref().context("LM head workspace")?.buffer.ptr, h as u32, t as u32,
                    self.cfg.vocab_size as u32, crate::shared::target_head::TargetHead::configured().native_mode())? }))
            } else {
                None
            },
            head_workspace,
            core_head: if lead { self.target_core_head.clone() } else { None },
            core: self.core_programs.get(rank).and_then(Option::as_ref).map(|programs|
                programs.allocate(crate::shared::memory::device::Device { library: self.library,
                    id: self.exchange_device(rank)? }, t, decode).map(Rc::new)).transpose()?,
            step_header,
        })
    }

    /// Rank `rank`'s row arenas of `rows` rows on the current device (the
    /// planner's `step_row_widths` order), `logits` logits rows, and `tables`
    /// page-table bytes for each of `slots` slots.
    fn rows_here(&self, rank: usize, rows: usize, logits: usize, tables: usize, decode: bool) -> Result<StepRows<'a>> {
        self.rows_slots_here(rank, rows, logits, tables, 1, decode)
    }

    fn rows_slots_here(&self, rank: usize, rows: usize, logits: usize, tables: usize, slots: usize, decode: bool)
        -> Result<StepRows<'a>> {
        let lead = rank == 0;
        let split = self.weights.layers.first().is_some_and(|l| l.split);
        let whole = self.weights.layers.iter().any(|layer| layer.attention_owner.is_some());
        let widths = cuteafd_loader_glm5::placement::families::glm5::step_row_widths(&self.cfg, lead, split && !whole,
            self.tp2.is_some());
        let arenas = widths.iter().map(|&(_, width)| self.alloc(rows * width as usize).map(Buf::owned))
            .collect::<Result<Vec<_>>>()?;
        // Rows beyond a step's tables read the full top-k (as every decode row's lengths).
        let lengths = arenas[7].clone();
        ensure!(widths[7].0 == "lengths" && widths[16].0 == "wire", "GLM step row order");
        let init: Vec<i32> = vec![self.cfg.index_topk as i32; rows];
        self.library.copy_h2d(lengths.buffer, bytes_of(&init))?;
        Ok(StepRows { rows, widths: widths.map(|(_, width)| width as usize), arenas,
            logits: Buf::owned(self.alloc(if lead { logits * self.cfg.vocab_size * 4 } else { 256 })?),
            select: Buf::owned(self.alloc(rows * 8)?),
            payload: self.tp2.as_ref().map(|tp2| self.alloc(tp2.combine.payload_bytes(rows, self.cfg.hidden))
                .map(Buf::owned)).transpose()?,
            usage_rows: if lead && self.expert_usage.is_some() {
                (0..slots).map(|slot| {
                    let kind = if decode { "decode" } else { "prefill" };
                    let _owner = cuteafd_ffi::memory_ledger::owner(&format!("glm.usage.{kind}.{slot}"));
                    let buffer = self.alloc(8)?;
                    self.library.cuda_zero_bytes(buffer.buffer, buffer.buffer.bytes)?;
                    Ok(Buf::owned(buffer))
                }).collect::<Result<_>>()?
            } else { vec![] },
            page_tables: (0..slots).map(|_| self.alloc(tables).map(Buf::owned)).collect::<Result<_>>()?,
            core_rows: if self.core_programs.get(rank).is_some_and(Option::is_some) {
                // Native TP2 attention retains F32; K6 down keeps its BF16 ABI.
                let allocate = |element_bytes| self.alloc(rows * self.cfg.hidden * element_bytes).map(Buf::owned);
                Some([allocate(self.core_admission.as_ref().context("GLM missing core admission")?.ranks[rank].attention_partial_bytes)?,
                    allocate(self.core_admission.as_ref().unwrap().ranks[rank].down_partial_bytes)?, allocate(4)?])
            } else { None } })
    }

    /// Builds both ranks' prefill slot views once: one shared step storage
    /// and one set of row arenas spanning the slots' units per GPU, and one
    /// view per slot. The ordered
    /// upload staging of every view's address is reserved at its widest
    /// extent here, so no prefill call allocates.
    fn ensure_prefill_slots(&self) -> Result<()> {
        for rank in 0..self.ranks() {
            let slots = match (rank, &self.peer) {
                (1, Some(peer)) => &peer.prefill_slots,
                _ => &self.prefill_slots,
            };
            if !slots.borrow().is_empty() { continue; }
            let views = self.on(rank, || self.prefill_slots_here(rank))?;
            *slots.borrow_mut() = views;
        }
        Ok(())
    }

    fn prefill_slots_here(&self, rank: usize) -> Result<SlotViews<'a>> {
        let (unit, slots) = (self.prefill_rows, self.prefill_lanes);
        let reserve = cuteafd_loader_glm5::placement::families::glm5::prefill_span(unit as u64, slots as u64) as usize;
        let shared = self.shared_here(rank, unit, false)?;
        let logits = unit.min(DECODE_ROWS);
        let arenas = self.rows_slots_here(rank, reserve, logits, self.pages * 4, slots, false)?;
        let views = cuteafd_loader_glm5::placement::families::glm5::slot_views(unit as u64, slots as u64).into_iter()
            .enumerate().map(|(slot, rows)| {
                let first = rows.start as usize;
                let len_rows = (rows.end - rows.start) as usize;
                let mut w = arenas.view(&shared, slot, first, len_rows, arenas.page_tables[slot].clone())?;
                if rank == 0 && self.cfg.variant.is_glm() {
                    // SAFETY: each GLM 5.3 prefill slot owns a disjoint `[first, first + len_rows)`
                    // slice of `arenas[16]` (`wire`, FP8 K32), written on `self.stream` before
                    // `moe_wave` and rewritten only after `land` queues `Landed` (on failure or
                    // cancellation, queue pairs quiesce before waits release); `GlmEngine` enables
                    // terminal ownership on `prefill_link`, declares `prefill_link` before
                    // `prefill_slots`, and quiesces -> drains streams -> releases & takes
                    // `prefill_link` under `fatal_drain` in `retire_tp2` and `GlmEngine::drop`.
                    // Mistral Large 4 and BF16 `x` requests stay host-staged.
                    let width = arenas.widths[16];
                    if width > 0 {
                        let region = arenas.arenas[16].buffer;
                        let alloc = arenas.arenas[16]._owner.buffer;
                        w.wire_request = match unsafe {
                            crate::shared::spark_waves::RequestPlane::new_at(
                                region, first * width, len_rows * width, alloc,
                            )
                        } {
                            Ok(plane) => Some(Rc::new(plane)),
                            Err(error) => {
                                if slot == 0 {
                                    tracing::info!(plane = "wire", %error, "GLM prefill request plane fell back to staged");
                                }
                                None
                            }
                        };
                    }
                }
                Ok(w)
            })
            .collect::<Result<SlotViews<'a>>>()?;
        // Ordered uploads key their pinned staging by destination address and
        // size it on first use: reserve each address at its widest view.
        let stream = self.stream_of(rank);
        let mut widest = std::collections::BTreeMap::<usize, cuteafd_ffi::CuteafdDeviceBuffer>::new();
        for w in &views {
            for buffer in [w.positions.buffer, w.slots.buffer, w.page_table.buffer, w.cache_lengths.buffer,
                w.lengths.buffer, w.ids.buffer] {
                let entry = widest.entry(buffer.ptr as usize).or_insert(buffer);
                if buffer.bytes > entry.bytes { *entry = buffer; }
            }
        }
        for buffer in widest.into_values() {
            // SAFETY: a live buffer of this rank, reserved before any upload into it.
            unsafe { self.library.reserve_h2d_ordered(buffer, stream)? };
        }
        Ok(views)
    }

    /// Uploads a table in order on the stream of the rank that owns `dev`
    /// (callers run under [`Self::on`]), after that stream's earlier readers.
    fn put<T: Copy>(&self, dev: &Buf<'_>, values: &[T]) -> Result<()> {
        let bytes = bytes_of(values);
        ensure!(bytes.len() <= dev.buffer.bytes, "table exceeds its buffer");
        let rank = usize::from(self.peer.as_ref().is_some_and(|peer| peer.device == dev.buffer.device_id));
        // SAFETY: a live buffer of that rank; every reader of a rank's step tables and ids
        // (its kernels and graph replays) runs on its stream, outside capture. The whole
        // buffer: its ordered staging is sized once, never regrown under queued work.
        unsafe { self.library.copy_h2d_ordered(dev.buffer, bytes, self.stream_of(rank)) }
    }

    fn download(&self, dev: &Buf<'_>, bytes: usize) -> Result<Vec<u8>> {
        self.stream_owner.drain()?;
        let mut out = vec![0u8; bytes];
        self.stream_owner.copy_d2h(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..dev.buffer })?;
        Ok(out)
    }

    /// Prefills a sequence from its length through every resident layer and
    /// returns the last row's logits when all layers are resident.
    /// `on_layer` receives each layer's output rows (BF16 [t, hidden]).
    pub fn prefill(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<Vec<f32>>> {
        self.prefill_rows_logits(placement, tokens, experts, on_layer, 1)
    }

    /// [`Self::prefill`] leaving the last row's logits on the device.
    pub fn prefill_device(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>, logit_rows: usize) -> Result<Option<DeviceLogits>> {
        match self.prefill_step(placement, tokens, experts, None, logit_rows)? {
            Some(StepLogits::Device(logits)) => Ok(Some(logits)),
            Some(StepLogits::Host(_)) => anyhow::bail!("the last prefill row's logits span lanes"),
            None => Ok(None),
        }
    }

    /// [`Self::prefill_device`] with the request's image features: rows inside a
    /// media span take the encoder's rows instead of their placeholder
    /// embeddings (Mistral spans also carry their marker rows). Text is
    /// unchanged: no spans in range means no injection.
    pub fn prefill_media_device(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>, logit_rows: usize,
        media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<Option<DeviceLogits>> {
        self.with_media(placement.len, tokens.len(), media,
            || self.prefill_device(placement, tokens, experts, logit_rows))
    }

    /// Multirow scoring preserves prefill's host/device routing while injecting image rows.
    pub fn prefill_scoring_media(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>, logit_rows: usize,
        media: &cuteafd_engine::media::RequestMedia) -> Result<Option<Vec<f32>>> {
        self.with_media(placement.len, tokens.len(), Some(media),
            || self.prefill_rows_logits(placement, tokens, experts, None, logit_rows))
    }

    pub fn prefill_streamed_scoring(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        media: &cuteafd_engine::media::RequestMedia, scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        self.with_media(placement.len, tokens.len(), Some(media), ||
            self.prefill_consumer(placement, tokens, experts, None, scoring))
    }

    pub fn prefill_consumer(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        crate::shared::experts::rtx::pair::submit(
            || self.require_live(), || {
                crate::shared::decode_graph::fatal_drain(self.retire_tp2(), "GLM scoring shutdown");
                Ok(())
            }, || {
                self.prefill_step_with(placement, tokens, experts, on_layer, tokens.len(), Some(scoring))?;
                Ok((self.weights.layers.len() == self.cfg.layers)
                    .then_some(crate::shared::probe::ScoreLogits::Recorded))
            })
    }

    fn record_head(&self, w: &Workspace<'_>, rows: usize, offset: usize,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<()> {
        let capacity = w.logits.buffer.bytes / (self.cfg.vocab_size * 4);
        for span in crate::shared::probe::head_spans(rows, capacity.min(DECODE_ROWS))? {
            self.launch_head(w, span.end, span.len())?;
            scoring.record(self.library, offset + span.start, &self.device_logits(w, span.len(), false))?;
        }
        Ok(())
    }

    /// Teacher-forced decode chunks may cross an image span too, not just prefill chunks.
    pub fn verify_scoring_media(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        media: &cuteafd_engine::media::RequestMedia) -> Result<Option<DeviceLogits>> {
        self.with_media(placement.len, tokens.len(), Some(media),
            || self.verify_device(&mut [(placement, tokens.len())], tokens, experts))
    }

    fn with_media<T>(&self, start: usize, rows: usize,
        media: Option<&cuteafd_engine::media::RequestMedia>, run: impl FnOnce() -> Result<T>) -> Result<T> {
        let end = start.checked_add(rows).context("media call extent")?;
        let chunk = match media.filter(|m| !m.spans().is_empty()) {
            Some(media) => {
                let mut chunk = cuteafd_engine::media::MediaChunk::default();
                media.write_chunk(start, end, &mut chunk)?;
                (!chunk.indices.is_empty()).then_some(chunk)
            }
            None => None,
        };
        *self.pending_media.borrow_mut() = chunk.map(|chunk| (start, chunk));
        let result = run();
        *self.pending_media.borrow_mut() = None;
        result
    }

    /// Overwrites this embed's rows (absolute positions of `tables`) that the
    /// pending media chunk covers. `delta` (rows x hidden BF16) and `indices`
    /// are not read before layer 0 writes them, so they stage the rows; all on
    /// this stream, after the embed and before the first norm.
    fn inject_media(&self, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        let pending = self.pending_media.borrow();
        let Some((call, chunk)) = pending.as_ref() else { return Ok(()); };
        let (Some(&first), t) = (tables.positions.first(), tables.positions.len()) else { return Ok(()); };
        let begin = usize::try_from(first)?.checked_sub(*call).context("media rows before the call")?;
        let (indices, features) = unit_media(chunk, begin, t, self.cfg.hidden * 2);
        if indices.is_empty() { return Ok(()); }
        self.library.embedding_injection()?.inject_host(&features, &indices, w.delta.buffer, w.indices.buffer,
            w.h.buffer, t, self.cfg.hidden, 1, self.stream)?;
        Ok(())
    }

    /// Downloads a step's logits (counted in the logits phase).
    fn host_logits(&self, logits: Option<StepLogits>) -> Result<Option<Vec<f32>>> {
        let timer = std::time::Instant::now();
        let out = match logits {
            Some(StepLogits::Device(logits)) => Some(logits.to_host(self.library)?),
            Some(StepLogits::Host(logits)) => Some(logits),
            None => None,
        };
        self.profile.borrow_mut()[2] += timer.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Whether a Spark prefill runs as lanes (a lane transport, every layer resident).
    pub fn pipelined(&self) -> bool {
        self.prefill_lanes > 1 && self.weights.layers.len() == self.cfg.layers && self.prefill_link.borrow().is_some()
    }

    /// Longest chunk one prefill call takes, bounded by the shared span: the
    /// slots' units.
    pub fn prefill_capacity(&self) -> usize {
        if self.pipelined() { self.prefill_span_rows().min(self.depth.call_rows()) }
        else { self.prefill_rows }
    }

    /// Rows one pipelined prefill call streams through its units.
    fn prefill_span_rows(&self) -> usize {
        self.prefill_span_rows.clamp(256, self.max_context.max(256))
    }

    fn prefill_tables(&self, placement: &GlmPlacement, start: usize, t: usize) -> Result<StepTables> {
        packing::sequence_tables(placement, start, t, self.cfg.index_topk)
    }

    /// [`Self::prefill`] returning the logits of the chunk's last `logit_rows` rows.
    /// Without `on_layer`, a Spark chunk of at least 2 x 256 rows runs as
    /// the admitted waves (see [`Self::step_lanes`]).
    pub fn prefill_rows_logits(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>, logit_rows: usize) -> Result<Option<Vec<f32>>> {
        let logits = self.prefill_step(placement, tokens, experts, on_layer, logit_rows)?;
        self.host_logits(logits)
    }

    fn prefill_step(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>, logit_rows: usize) -> Result<Option<StepLogits>> {
        self.prefill_step_with(placement, tokens, experts, on_layer, logit_rows, None)
    }

    fn prefill_step_with(&self, placement: &mut GlmPlacement, tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>, logit_rows: usize,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<StepLogits>> {
        let (start, t) = (placement.len, tokens.len());
        if on_layer.is_none() && self.pipelined() && t >= 2 * MIN_LANE_ROWS && experts.is_some() {
            ensure!(self.bms.is_none(), "GLM BMS pages prefill one unit at a time, never in waves");
            // Equal page-aligned units of at most `prefill_rows`, a multiple of the
            // waves in flight (PLAN "Prefill contract"); each unit's pages start where
            // the previous unit's end.
            ensure!(start + t <= self.max_context, "prefill of {t} rows at {start} exceeds the context");
            let mut link = self.prefill_link.borrow_mut();
            let link = link.as_mut().context("GLM prefill units need the prefill link")?;
            let depth = self.depth;
            ensure!(depth.waves <= link.waves(), "{} prefill waves exceed the link's {} slots", depth.waves, link.waves());
            let cuts = if scoring.is_some() {
                crate::shared::prefill_pipeline::prefill_units(t, depth.unit_rows, depth.waves, MIN_LANE_ROWS)?
            } else {
                crate::shared::prefill_pipeline::retained_logits_units(t, depth.unit_rows, depth.waves,
                    MIN_LANE_ROWS, logit_rows, DECODE_ROWS)?
            };
            let (mut lanes, mut chunks) = (Vec::new(), Vec::new());
            for rows in cuts {
                lanes.push(self.prefill_tables(placement, start + rows.start, rows.len())?);
                chunks.push(&tokens[rows]);
            }
            let runtime = self.prefill_runtime.as_ref().context("GLM prefill runtime")?;
            let logits = self.step_lanes_with(&lanes, &chunks, depth, logit_rows, link, runtime, scoring)?;
            placement.len += t;
            return Ok(logits);
        }
        ensure!(t > 0 && t <= self.prefill_rows && start + t <= self.max_context, "prefill of {t} rows at {start}");
        if let Some(bms) = &self.bms {
            return self.prefill_bms(bms, placement, tokens, experts.is_some(), on_layer, logit_rows, scoring);
        }
        let tables = self.prefill_tables(placement, start, t)?;
        self.last_prefill_units.set(1);
        // Short chunks, callbacks and partial-layer goldens use the same
        // prefill owner as units; the decode link admits decode rows only.
        let head_rows = if scoring.is_some() { 0 } else { logit_rows };
        let logits = if experts.is_some() {
            let mut link = self.prefill_link.borrow_mut();
            let link = link.as_mut().context("GLM Spark prefill needs the prefill link")?;
            let runtime = self.prefill_runtime.as_ref().context("GLM prefill runtime")?;
            self.step(&tables, tokens, head_rows, Some((link, runtime)), on_layer)?
        } else {
            self.step(&tables, tokens, head_rows, None, on_layer)?
        };
        if let Some(scoring) = scoring.filter(|_| self.weights.layers.len() == self.cfg.layers) {
            let work = self.prefill_slots.borrow();
            self.record_head(&work[0], t, 0, scoring)?;
        }
        placement.len += t;
        Ok(logits.map(StepLogits::Device))
    }

    /// [`Self::prefill_step_with`]'s serial call over BMS pages (#419 stage 1): the call runs as
    /// its BMS units ([`super::bms::prefill_units`]: a call resuming inside a page finishes that
    /// page first), one unpacked launch each, every row staging into the request's slot unless
    /// its unit seals its page from the launch rows, the unit's seals around each layer's
    /// attention. The last unit carries the call's logits rows; a scoring call records each
    /// unit's rows.
    #[allow(clippy::too_many_arguments)]
    fn prefill_bms(&self, bms: &super::bms_state::GlmBms<'a>, placement: &mut GlmPlacement, tokens: &[u32], spark: bool,
        mut on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>, logit_rows: usize,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<StepLogits>> {
        let (start, t) = (placement.len, tokens.len());
        let end = start + t;
        let slot = placement.bms_slot.context("GLM BMS prefill of a sequence without a staging slot")?;
        let units = super::bms::prefill_units(start, t, self.prefill_rows)?;
        let head_rows = if scoring.is_some() { 0 } else { logit_rows };
        ensure!(units.len() == 1 || on_layer.is_none(),
            "a BMS prefill call resuming inside a page runs as several units; a layer hook needs one");
        ensure!(units.last().is_some_and(|unit| head_rows <= unit.len() && unit.len() <= bms.region_rows()),
            "GLM BMS prefill of {t} rows at {start}: {head_rows} logits rows past its last unit");
        self.last_prefill_units.set(units.len());
        let mut logits = None;
        for unit in units {
            let tables = self.prefill_tables(placement, unit.start, unit.len())?;
            let (slots, seals) = super::bms_state::prefill_step(slot, &placement.pages, unit.clone(), end)?;
            let chunk = &tokens[unit.start - start..unit.end - start];
            let head = if unit.end == end { head_rows } else { 0 };
            let hook = on_layer.take();
            logits = bms.with_step(slots, Some(seals), || if spark {
                let mut link = self.prefill_link.borrow_mut();
                let link = link.as_mut().context("GLM Spark prefill needs the prefill link")?;
                let runtime = self.prefill_runtime.as_ref().context("GLM prefill runtime")?;
                self.step(&tables, chunk, head, Some((link, runtime)), hook)
            } else {
                self.step(&tables, chunk, head, None, hook)
            })?;
            if let Some(scoring) = scoring.filter(|_| self.weights.layers.len() == self.cfg.layers) {
                let work = self.prefill_slots.borrow();
                self.record_head(&work[0], unit.len(), unit.start - start, scoring)?;
            }
        }
        placement.len = end;
        Ok(logits.map(StepLogits::Device))
    }

    /// Appends each sequence's tokens (one for decode, several for a
    /// speculative verify) at its length in one decode-shaped step; returns
    /// every row's logits. A caller that rejects a suffix sets `len` back:
    /// GLM keeps no recurrent state, and rejected records are overwritten.
    pub fn verify(&self, sequences: &mut [(&mut GlmPlacement, usize)], tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<Vec<f32>>> {
        let logits = self.verify_device_hooked(sequences, tokens, experts, on_layer)?;
        self.host_logits(logits.map(StepLogits::Device))
    }

    /// [`Self::verify`] leaving every row's logits on the device, with the
    /// decode graph's greedy selection of them.
    pub fn verify_device(&self, sequences: &mut [(&mut GlmPlacement, usize)], tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>) -> Result<Option<DeviceLogits>> {
        self.verify_device_hooked(sequences, tokens, experts, None)
    }

    fn verify_device_hooked(&self, sequences: &mut [(&mut GlmPlacement, usize)], tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<DeviceLogits>> {
        Ok(self.verify_device_padded(sequences, tokens, experts, on_layer, None)?.0)
    }

    /// A serving verify step padded to `forced` rows instead of its natural bucket: the
    /// benchmark's verify-timing probe. A forced bucket is one serving itself pads to at this
    /// table width, at least the natural one, so no new graph geometry is captured.
    pub fn verify_timing_device(&self, sequences: &mut [(&mut GlmPlacement, usize)], tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>, forced: Option<usize>)
        -> Result<(Option<DeviceLogits>, crate::shared::probe::verify_timing::Buckets)> {
        self.verify_device_padded(sequences, tokens, experts, None, forced)
    }

    fn verify_device_padded(&self, sequences: &mut [(&mut GlmPlacement, usize)], tokens: &[u32],
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>, forced: Option<usize>)
        -> Result<(Option<DeviceLogits>, crate::shared::probe::verify_timing::Buckets)> {
        use crate::shared::decode_graph::device::Cycle;
        let cycle = if sequences.iter().any(|(_, count)| *count > 1) { Cycle::Verify } else { Cycle::Decode };
        self.graphs.borrow_mut().cache_cycle(cycle);
        if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_cycle(cycle); }
        let rows: usize = sequences.iter().map(|(_, n)| n).sum();
        ensure!(rows > 0 && rows <= self.verify_rows && tokens.len() == rows, "decode step of {rows} rows");
        let mut needed = 1;
        for (placement, count) in sequences.iter() {
            ensure!(placement.len + count <= self.max_context, "decode at {} past the context", placement.len + count - 1);
            // Over BMS pages a step's rows stay in the page its first row opens (RFC #402 C5):
            // a later page's row would restage a row of the open page before it seals.
            ensure!(self.bms.is_none() || *count <= cuteafd_core::max_verify_drafts(placement.len) + 1,
                "GLM BMS decode of {count} rows at {} crosses a page end", placement.len);
            needed = needed.max((placement.len + count).div_ceil(PAGE_ROWS));
        }
        let width = self.table_width_bucket(needed);
        let mut tables = StepTables { segments: Vec::new(), decode: true, spec: matches!(cycle, Cycle::Verify),
            positions: Vec::new(), slots: Vec::new(), page_table: Vec::new(),
            table_width: width, table_stride: width, cache_lengths: Vec::new(), lengths: Vec::new(), exchange_rows: rows };
        for (placement, count) in sequences.iter() {
            let pages = placement.pages.len().min(width);
            for position in placement.len..placement.len + count {
                tables.positions.push(position as i64);
                tables.slots.push(placement.slot(position)?);
                tables.cache_lengths.push((position + 1) as i32);
                // The index top-k selects every earlier token up to its k,
                // leading the row: the sparse MLA reads only those.
                tables.lengths.push((position + 1).min(self.cfg.index_topk) as i32);
                tables.page_table.extend(placement.table(pages));
                tables.page_table.extend(std::iter::repeat_n(0, width - pages));
            }
        }
        let buckets = crate::shared::probe::verify_timing::checked_bucket(rows, forced, Ok)?;
        // Over BMS pages every row stages into its request's open-page slot; the caller seals
        // the pages its host commit completes ([`Self::seal_committed`]).
        let logits = match &self.bms {
            Some(bms) => bms.with_step(super::bms_state::decode_slots(sequences.iter().map(|(placement, count)|
                (placement.bms_slot, *count)))?, None, || self.step(&tables, tokens, rows, experts, on_layer))?,
            None => self.step(&tables, tokens, rows, experts, on_layer)?,
        };
        for (placement, count) in sequences.iter_mut() {
            placement.len += *count;
        }
        Ok((logits, buckets))
    }

    pub fn verify_explore_bucket(&self, rows: usize, _min_end: usize, _max_end: usize) -> usize {
        if self.decode_buckets_active() {
            zero_waste_row_bucket(rows, self.decode_rows)
        } else {
            rows
        }
    }

    /// The page-table width a decode step whose longest row needs `pages`
    /// pages runs with: a power of two from the shared `MIN_PAGE_STRIDE` (64
    /// pages = 4,096 tokens), capped at the pool and context's pages.
    fn table_width_bucket(&self, pages: usize) -> usize {
        glm_decode_table_width(pages, self.max_context, self.pages)
    }

    /// The checked-in working-set reserve identity of this checkpoint.
    fn prewarm_family(&self) -> cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily {
        cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily::of(&self.cfg.variant)
    }

    pub fn configure_graph_cache(&self, policies: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
        bootstraps: &[u64]) -> Result<()> {
        use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
        ensure!(self.selection_dump.is_none(), "{} refuses CUDA graph capture",
            crate::shared::selection_dump::ENV_DIR);
        ensure!(policies.len() == self.ranks() && bootstraps.len() == self.ranks(),
            "glm5: graph cache attach requires one reserve policy and bootstrap per rank");
        for rank in 0..self.ranks() {
            let graphs = if rank == 0 { &self.graphs } else { &self.peer()?.graphs };
            let device = self.on(rank, || self.library.cuda_get_device())?;
            let policy = policies[rank];
            graphs.borrow_mut().attach_device(self.library, device, policy.bytes, Site {
                name: "glm5.decode_local", cycle: Cycle::Decode, preference: Preference::Adaptive,
                bootstrap: bootstraps[rank],
                basis: Basis::Bytes,
                spans_devices: super::graph_sites::spans("glm5.decode_local", false),
            })?;
            crate::shared::decode_graph::device::set_reserve_policy(device, policy)?;
        }
        let streams: Vec<_> = (0..self.ranks()).map(|rank| {
            let device = self.peer.as_ref().filter(|_| rank == 1).map_or(self.device, |peer| peer.device);
            (device, self.stream_of(rank))
        }).collect();
        if policies.iter().any(|policy| policy.bytes > 0) {
            *self.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.library, &streams)?);
        }
        if self.decode_workspace.borrow().is_none() {
            *self.decode_workspace.borrow_mut() = Some(self.workspace(self.decode_rows, true)?);
        }
        drop(self.peer_workspaces(true, 1)?);
        self.graphs_ready.set(true);
        Ok(())
    }

    /// Drains both ranks' streams (the benchmark's verify-timing boundary).
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the engine owns both ranks' streams.
        unsafe { self.library.cuda_stream_synchronize(self.stream)? };
        if self.peer.is_some() {
            let stream = self.stream_of(1);
            self.on(1, || unsafe { self.library.cuda_stream_synchronize(stream) })?;
        }
        Ok(())
    }

    /// Serving replays captured decode graphs: graph cache is configured and ready.
    pub fn production_replay_ready(&self) -> bool { self.graphs_ready.get() }

    fn graph_boundary(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        cycles.poll()?;
        for rank in 0..self.ranks() {
            let graphs = if rank == 0 { &self.graphs } else { &self.peer.as_ref().unwrap().graphs };
            self.on(rank, || {
                // SAFETY: executables capture persistent engine storage; the
                // shared cache retires owners only after the event proof.
                unsafe { graphs.borrow_mut().cache_evict_persistent(); }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn step(&self, tables: &StepTables, tokens: &[u32], logit_rows: usize,
        experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<DeviceLogits>> {
        let experts = std::cell::RefCell::new(experts);
        crate::shared::experts::rtx::pair::submit_scoped(
            || self.require_live(), || {
                let mut guard = experts.borrow_mut();
                let link = guard.as_mut().map(|(link, _)| &mut **link);
                crate::shared::decode_graph::fatal_drain(self.retire_tp2_with(link), "GLM submission shutdown");
                Ok(())
            },
            |scope| {
                self.graph_boundary()?;
                if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.begin(); }
                let mut guard = experts.borrow_mut();
                let result = self.step_inner(scope, tables, tokens, logit_rows,
                    guard.as_mut().map(|(link, rt)| (&mut **link, *rt)), on_layer)?;
                self.graphs.borrow_mut().cache_tick();
                if let Some(peer) = &self.peer { peer.graphs.borrow_mut().cache_tick(); }
                if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
                    // SAFETY: both ranks have queued all graph launches for this step.
                    unsafe { cycles.complete()?; }
                }
                Ok(result)
            })
    }

    fn step_inner(&self, scope: &crate::shared::experts::rtx::pair::SubmissionScope<'_>, tables: &StepTables, tokens: &[u32], logit_rows: usize,
        mut experts: Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        mut on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<DeviceLogits>> {
        let (h, t) = (self.cfg.hidden, tables.positions.len());
        // Decode steps have their own workspace; a serial prefill uses the first lane's.
        if tables.decode && self.decode_workspace.borrow().is_none() {
            *self.decode_workspace.borrow_mut() = Some(self.workspace(self.decode_rows, true)?);
        }
        if !tables.decode { self.ensure_prefill_slots()?; }
        let (decode_workspace, prefill_slots) = (self.decode_workspace.borrow(), self.prefill_slots.borrow());
        let w = if tables.decode { decode_workspace.as_ref().context("workspace")? } else { &prefill_slots[0] };
        ensure!(t <= w.rows && logit_rows <= t, "step exceeds the workspace");
        ensure!(tables.decode || logit_rows <= DECODE_ROWS,
            "prefill logits past {DECODE_ROWS} rows require a row consumer");
        ensure!(tokens.len() == t, "{} tokens for a {t}-row step", tokens.len());
        // The head split's second GPU: its workspace of the same shape and the same tables
        // (under context, each rank's own: slots, half tables, shard lengths).
        let peer_workspaces = self.peer_workspaces(tables.decode, 1)?;
        let w1 = peer_workspaces.as_ref().map(|p| p.get(0)).transpose()?;
        let layers = &self.weights.layers;
        let eligible = self.layer_execution.is_none()
            && decode_graph_eligible(tables.decode, logit_rows, on_layer.is_some(),
                layers.len() == self.cfg.layers, self.pending_media.borrow().is_some());
        // Initialize this step's TP2 route diagnostics BEFORE deciding bucketed vs exact-row
        // execution so interval-triggered diagnostic steps stay unpadded and agree with `replay_on`.
        let (bucketed, bucket) = prepare_decode_step_row_policy(
            eligible,
            self.graphs_ready.get(),
            self.decode_buckets_active(),
            self.force_route_check.get(),
            t,
            w.rows,
            |rows, force| {
                if let Some(pair) = &self.tp2 {
                    pair.begin_checks(&[rows], force)?;
                    Ok(pair.checking())
                } else {
                    Ok(false)
                }
            },
        )?;
        let ranked = self.step_tables(
            &[(w, w1, tables)],
            &[placement_pages(tables)],
            bucketed.then_some(bucket),
        )?;
        if bucketed {
            let header = DecodeStepHeader::new(t, bucket, tables.spec)?;
            let header0 = w.step_header.as_ref().context("rank 0 decode step header")?;
            self.put(header0, header.as_bytes())?;
            if let Some(w1) = w1 {
                let header1 = w1.step_header.as_ref().context("rank 1 decode step header")?;
                self.on(1, || self.put(header1, header.as_bytes()))?;
            }
        }
        let tables = &ranked[0][0];
        let rows = Scalar::I32(t as i32);
        let cap = if tables.decode { decode_cap(t) } else { "m4096" };
        if self.layer_execution.is_some() {
            self.embedding.embed(tokens, w.ids.buffer, 1, w.h.buffer, self.stream)?;
            self.inject_media(w, tables)?;
            return self.layer_step(scope, w, w1.context("owned attention peer")?, &ranked[0],
                t, logit_rows, &mut experts, on_layer);
        }
        // Captured gathers overwrite embeddings; only calls with actual image rows inject eagerly.
        if eligible {
            // The first captured segment gathers the rows from the staged ids (using `gather_live`
            // inside 1x RTX bucketed graphs when supported, or eagerly before capture otherwise).
            let gather = self.embedding.device_gather();
            if gather {
                self.embedding.check(tokens)?;
                self.put(&w.ids, tokens)?;
            } else {
                self.embedding.embed(tokens, w.ids.buffer, 1, w.h.buffer, self.stream)?;
            }
            let head = logit_rows == t;
            self.decode_layers_local(w, w1, &ranked[0], t, bucket, bucketed, &mut experts, gather, head)?;
            if !head {
                self.launch_head(w, t, logit_rows)?;
            }
            if let Some(pair) = &self.tp2 { pair.finish_checks()?; }
            return Ok(Some(self.device_logits(w, logit_rows, head)));
        }
        self.embedding.embed(tokens, w.ids.buffer, 1, w.h.buffer, self.stream)?;
        self.inject_media(w, tables)?;
        let bytes = t * h * 2;
        if let Some(w1) = w1 {
            self.exchange()?.push_to(0, DIRECT, w.h.buffer.ptr, w1.h.buffer.ptr, bytes)?;
        }
        self.norm(w, &layers[0], "input_norm", 0, rows)?;
        for (index, layer) in layers.iter().enumerate() {
            if let Some(w1) = w1 {
                self.peer_attention(index, 0, w1, rows, cap, &ranked[0], bytes)?;
            }
            self.attention_unit(0, w, index, layer, rows, cap, &ranked[0], 0)?;
            // h += attention; x = post_attention_layernorm(h)
            let (attended, ffn) = (slot(index, false, 0), slot(index, true, 0));
            match w1 {
                Some(w1) => {
                    self.publish_projection(0, index, 0, w, layer, "o", t)?;
                    self.exchange()?.wait(0, attended)?;
                    self.projection_norm(0, index, 0, w, layer, "o", layer.ptr("post_norm")?, rows,
                        w.delta.buffer.ptr, self.recv(0, attended)?)?;
                    self.peer_ffn(index, 0, w1, rows, cap, bytes)?;
                }
                None => self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr), ("delta0", w.delta.buffer.ptr),
                    ("delta1", w.delta.buffer.ptr), ("weight", layer.ptr("post_norm")?), ("out", w.x.buffer.ptr)],
                    &[rows, Scalar::I32(1)])?,
            }
            if layer.dense {
                self.ffn(w, layer, self.cfg.dense_intermediate, cap, w.delta.buffer.ptr, rows)?;
                if w1.is_some() {
                    self.publish_projection(0, index, 0, w, layer, "down", t)?;
                }
            } else if self.local_layer(index) {
                self.moe_front(index, w, layer, t, cap)?;
                self.local_ffn(index, 0, w, w1, t, cap)?;
            } else if let Some(skip) = &self.skip {
                self.moe_front(index, w, layer, t, cap)?;
                let ranks = self.moe_skip(w, index, layer, t, cap)?;
                self.reduce(skip.pointers(), w, ranks, t)?;
            } else {
                let (transport, _) = experts.as_mut()
                    .with_context(|| format!("layer {index} is an MoE layer; pass Spark peers for its routed experts"))?;
                self.moe(w, index, layer, t, cap, tables.decode, transport)?;
            }
            if !layer.dense { self.tap_width(w, index, tables.exchange_rows)?; }
            // h += ffn; x = next input_layernorm(h) (or the final norm). Under a head split
            // the FFN output is this GPU's partial plus rank 1's (dense), or the routed sum
            // with this GPU's shared-expert half plus rank 1's half (sent to rank 1 first).
            let weight = match layers.get(index + 1) {
                Some(next) => next.ptr("input_norm")?,
                None => self.weights.norm.buffer.ptr,
            };
            if let Some(w1) = w1 {
                if !layer.dense && !self.tp2_layer(index) && index + 1 < layers.len() {
                    self.exchange()?.push(0, ffn, w.delta.buffer.ptr, bytes)?;
                }
                self.peer_post(index, 0, w1, rows, bytes)?;
                self.exchange()?.wait(0, ffn)?;
                if self.tp2_layer(index) { self.tp2_norm(0, w, weight, index, 0, rows)?; }
                else { self.ffn_norm(0, index, 0, w, layer, weight, rows,
                    w.delta.buffer.ptr, self.recv(0, ffn)?)?; }
            } else {
                self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr), ("delta0", w.delta.buffer.ptr),
                    ("delta1", w.delta.buffer.ptr), ("weight", weight), ("out", w.x.buffer.ptr)],
                    &[rows, Scalar::I32(1)])?;
            }
            if !layer.dense { self.finish_width_tap(w, index, tables.exchange_rows)?; }
            if let Some(drafter) = &self.drafter {
                if tables.segments.is_empty() {
                    let n = t.min(crate::shared::speculation::dflash::TAP_ROWS);
                    drafter.tap(index, w.h.buffer.ptr, t - n, n)?;
                } else {
                    for (s, _) in &tables.segments {
                        drafter.tap_at(index, w.h.buffer.ptr, s.end_row() - s.tap_rows, s.tap_rows, s.tap_offset)?;
                    }
                }
            }
            if let Some(on_layer) = on_layer.as_mut() {
                on_layer(index, &self.download(&w.h, t * h * 2)?)?;
            }
            crate::shared::console::layer_mark(index);
        }
        if let Some(pair) = &self.tp2 { pair.finish_checks()?; }
        if layers.len() < self.cfg.layers || logit_rows == 0 { return Ok(None); }
        self.launch_head(w, t, logit_rows)?;
        Ok(Some(self.device_logits(w, logit_rows, false)))
    }

    /// Logits of the last `n` of `t` rows of the final norm's output into the workspace's logits,
    /// through the shared BF16 target-head route ([`crate::shared::target_head`]).
    fn launch_head(&self, w: &Workspace<'_>, t: usize, n: usize) -> Result<()> {
        self.launch_head_logits(w, t, n)?;
        if let Some(cap) = self.cfg.logit_softcap() {
            // SAFETY: logits holds n rows of vocab F32 on this stream (checked by the head).
            unsafe { self.library.cuda_logits_softcap_f32_async(w.logits.buffer.ptr, n, self.cfg.vocab_size,
                self.cfg.vocab_size, cap as f32, self.stream)? };
        }
        Ok(())
    }

    fn launch_head_logits(&self, w: &Workspace<'_>, t: usize, n: usize) -> Result<()> {
        let h = self.cfg.hidden;
        if matches!(&self.weights.head,super::weights::GlmHead::K6(_) | super::weights::GlmHead::BlockFp8(_)) {
            ensure!(n <= t && t * h * 2 <= w.x.buffer.bytes && n * self.cfg.vocab_size * 4 <= w.logits.buffer.bytes,
                "GLM K6 logits/input exceed workspace");
            let head = w.core_head.as_ref().context("GLM K6 head scratch not admitted")?;
            for first in (0..n).step_by(DECODE_ROWS) {
                let rows = (n - first).min(DECODE_ROWS);
                head.launch(&self.weights.head,
                    crate::shared::prefix::view(w.x.buffer, (t - n + first) * h * 2, rows * h * 2)?,
                    crate::shared::prefix::view(w.logits.buffer, first * self.cfg.vocab_size * 4,
                        rows * self.cfg.vocab_size * 4)?, rows, self.stream)?;
            }
            return Ok(());
        }
        // SAFETY: the final norm's output and the head operands are live buffers of these shapes.
        unsafe {
            let x = w.x.buffer.ptr.cast::<u8>().add((t - n) * h * 2).cast::<std::ffi::c_void>();
            match &self.weights.head {
                super::weights::GlmHead::Bf16(head) => crate::shared::target_head::launch(
                    crate::shared::target_head::TargetHead::configured(), w.head.as_ref().context("LM head")?,
                    x, head.buffer.ptr.cast_const(), w.logits.buffer.ptr.cast(), n, self.stream),
                super::weights::GlmHead::RowFp8(owner) => owner.head_logits(x, w.logits.buffer.ptr.cast(), n, self.stream),
                super::weights::GlmHead::K6(_) | super::weights::GlmHead::BlockFp8(_) => unreachable!("native head handled before the BF16 routes"),
            }
        }
    }

    /// Writes a prefill unit's tables into `w` on `rank`'s stream, ordered after
    /// the work already queued there (a workspace slot reused mid-call).
    fn put_tables_ordered(&self, rank: usize, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        let stream = self.stream_of(rank);
        let put = |dev: &Buf<'_>, bytes: &[u8]| -> Result<()> {
            ensure!(bytes.len() <= dev.buffer.bytes, "table exceeds its buffer");
            // SAFETY: a live buffer of this rank; ordered after earlier readers on its stream.
            // The whole buffer: its ordered staging is sized once, never regrown mid-call.
            self.on(rank, || unsafe { self.library.copy_h2d_ordered(dev.buffer, bytes, stream) })
        };
        if rank == 0 { self.put_usage_rows(w, tables)?; }
        put(&w.positions, bytes_of(&tables.positions))?;
        put(&w.slots, bytes_of(&tables.slots))?;
        put(&w.page_table, bytes_of(&tables.page_table))?;
        put(&w.cache_lengths, bytes_of(&tables.cache_lengths))?;
        put(&w.lengths, bytes_of(&tables.lengths))
    }

    /// Writes a step's tables into `w` (rank 0's).
    fn put_tables(&self, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        self.put_usage_rows(w, tables)?;
        self.put(&w.positions, &tables.positions)?;
        self.put(&w.slots, &tables.slots)?;
        self.put(&w.page_table, &tables.page_table)?;
        self.put(&w.cache_lengths, &tables.cache_lengths)?;
        self.put(&w.lengths, &tables.lengths)
    }


    /// Rank 1's workspaces (the decode one, or its first `count` prefill slots), created on first use.
    fn peer_workspaces(&self, decode: bool, count: usize)
        -> Result<Option<PeerWorkspaces<'_, 'a>>> {
        let Some(peer) = &self.peer else { return Ok(None) };
        if decode {
            if peer.decode_workspace.borrow().is_none() {
                *peer.decode_workspace.borrow_mut() = Some(self.workspace_on(1, self.decode_rows, true)?);
            }
            return Ok(Some(PeerWorkspaces::Decode(peer.decode_workspace.borrow())));
        }
        self.ensure_prefill_slots()?;
        ensure!((1..=self.prefill_lanes).contains(&count), "{count} prefill slots outside the {} slots",
            self.prefill_lanes);
        Ok(Some(PeerWorkspaces::Lanes(std::cell::Ref::map(peer.prefill_slots.borrow(), |views| &views[..count]))))
    }

    /// Rank 0's first `count` prefill slots, created on first use.
    fn slot_workspaces(&self, count: usize) -> Result<std::cell::Ref<'_, [Workspace<'a>]>> {
        self.ensure_prefill_slots()?;
        ensure!((1..=self.prefill_lanes).contains(&count), "{count} prefill slots outside the {} slots",
            self.prefill_lanes);
        Ok(std::cell::Ref::map(self.prefill_slots.borrow(), |views| &views[..count]))
    }

    /// Rank 1's attention half of unit (`index`, `lane`): (layer 0: the embedded
    /// rows and input norm), its heads' attention, the attention all-reduce and
    /// post-attention norm. Both ranks queue this front before either queues FFN work.
    #[allow(clippy::too_many_arguments)]
    fn peer_attention(&self, index: usize, lane: usize, w1: &Workspace<'_>, rows: Scalar, cap: &str,
        tables: &RankedTables<'_>, bytes: usize) -> Result<()> {
        let peer = self.peer()?;
        let (layer, exchange) = (&peer.layers[index], self.exchange()?);
        if index == 0 {
            exchange.wait(1, DIRECT)?;
            self.norm_full(1, w1, layer.ptr("input_norm")?, 0, rows, w1.delta.buffer.ptr, w1.delta.buffer.ptr)?;
        }
        self.attention_unit(1, w1, index, layer, rows, cap, tables, lane)?;
        let attended = slot(index, false, lane);
        self.publish_projection(1, index, lane, w1, layer, "o", scalar_rows(rows)?)?;
        exchange.wait(1, attended)?;
        self.projection_norm(1, index, lane, w1, layer, "o", layer.ptr("post_norm")?, rows,
            w1.delta.buffer.ptr, self.recv(1, attended)?)
    }

    fn peer_ffn(&self, index: usize, lane: usize, w1: &Workspace<'_>, rows: Scalar,
        cap: &str, bytes: usize) -> Result<()> {
        let peer = self.peer()?;
        let (layer, exchange) = (&peer.layers[index], self.exchange()?);
        let ffn = slot(index, true, lane);
        if layer.dense {
            self.ffn_on(1, w1, layer, self.cfg.dense_intermediate, cap, w1.delta.buffer.ptr, rows)?;
            self.publish_projection(1, index, lane, w1, layer, "down", scalar_rows(rows)?)
        } else {
            self.shared_on(1, index, w1, layer, rows, cap)?;
            if self.tp2_layer(index) { Ok(()) }
            else { exchange.push(1, ffn, w1.shared.buffer.ptr, bytes) }
        }
    }

    /// Rank 1's FFN half of unit (`index`, `lane`): rank 0's dense partial or
    /// routed + shared sum in, then the next layer's input norm (nothing after
    /// the last layer). The norm adds the same two operands in the same order as
    /// rank 0's.
    fn peer_post(&self, index: usize, lane: usize, w1: &Workspace<'_>, rows: Scalar, bytes: usize) -> Result<()> {
        let peer = self.peer()?;
        let Some(next) = peer.layers.get(index + 1) else {
            if !self.tp2_layer(index) && Self::core_split(&peer.layers[index], "down") {
                self.exchange()?.wait(1, slot(index, true, lane))?;
            }
            return Ok(());
        };
        let ffn = slot(index, true, lane);
        self.exchange()?.wait(1, ffn)?;
        let received = self.recv(1, ffn)?;
        let (first, second) = if peer.layers[index].dense { (w1.delta.buffer.ptr, received) }
            else { (received, w1.shared.buffer.ptr) };
        if self.tp2_layer(index) {
            self.tp2_norm(1, w1, next.ptr("input_norm")?, index, lane, rows)
        } else { self.ffn_norm(1, index, lane, w1, &peer.layers[index], next.ptr("input_norm")?, rows, first, second) }
    }

    /// `bytes` at `offset` inside `dev`.
    fn region(buffer: cuteafd_ffi::CuteafdDeviceBuffer, offset: usize, bytes: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        debug_assert!(offset + bytes <= buffer.bytes);
        cuteafd_ffi::CuteafdDeviceBuffer {
            // SAFETY: callers pass offsets inside the buffer.
            ptr: unsafe { buffer.ptr.cast::<u8>().add(offset) }.cast(),
            bytes,
            ..buffer
        }
    }

    /// Greedy tokens of the first `rows` logits rows into `select`.
    fn select_greedy(&self, w: &Workspace<'_>, rows: usize) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        let status_offset = select_status_offset(w.rows);
        // SAFETY: the logits rows and the select buffer (ids, then statuses) are live buffers of these shapes.
        unsafe {
            self.library.cuda_logits_greedy_f32_async(w.logits.buffer.ptr, rows, vocab, vocab, w.select.buffer.ptr,
                std::ptr::null_mut(), Self::region(w.select.buffer, status_offset, rows * 4).ptr, self.stream)
        }
    }

    /// The first `rows` logits rows as device logits (`greedy`: with the rows'
    /// selection from [`Self::select_greedy`]).
    fn device_logits(&self, w: &Workspace<'_>, rows: usize, greedy: bool) -> DeviceLogits {
        let vocab = self.cfg.vocab_size;
        let status_offset = select_status_offset(w.rows);
        DeviceLogits { ptr: w.logits.buffer.ptr, rows, vocab, stride: vocab, stream: self.stream,
            greedy: greedy.then(|| (w.select.buffer.ptr.cast_const(), Self::region(w.select.buffer, status_offset, rows * 4).ptr
                .cast_const()).into()) }
    }

    /// [`Self::replay`] on rank `rank`'s stream (its own graphs): a hit launches the
    /// captured segment, a miss captures (or updates a cold donor at the soft cap via
    /// `GraphBank::cache_miss` / `replay_on`), and every failed capture cancels its ticket.
    fn replay_on(&self, rank: usize, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.require_live()?;
        if self.force_route_check.get() || self.tp2.as_ref().is_some_and(|pair| pair.checking()) {
            return segment();
        }
        let graphs = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.graphs,
            _ => &self.graphs,
        };
        let stream = self.stream_of(rank);
        let cached = graphs.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
        if let Some(raw) = cached {
            // SAFETY: the graph's pointers are persistent engine buffers of that rank.
            return self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, raw, stream, graphs.borrow().launch_tally()) });
        }
        if !self.graphs_ready.get() { return segment(); }
        ensure!(self.selection_dump.is_none(), "{} refuses CUDA graph capture",
            crate::shared::selection_dump::ENV_DIR);
        let Some(mut ticket) = graphs.borrow_mut().cache_ticket(&key, false, None) else {
            return segment();
        };
        // No synchronization here: peer segments may not yet have been queued.
        // SAFETY: capture records launches on this rank's persistent stream.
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
            if let Ok((raw, _, _, _, _)) = exec {
                // SAFETY: the capture failed; this executable owns no live launch.
                let _ = self.on(rank, || unsafe { self.library.cuda_graph_exec_destroy(raw) });
            }
            return Err(error);
        }
        let (raw, nodes, width, spans_devices, inspection_error) = match exec {
            Ok(info) => info,
            Err(error) => {
                if graphs.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, rank, ?key, "graph instantiation unavailable; running eagerly");
                }
                return segment();
            }
        };
        if let Some(error) = inspection_error {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(site = "glm5.decode_local", %error,
                "graph topology unknown; retaining executable without chain reuse"));
        }
        let device = if rank == 1 { self.peer()?.device } else { self.device };
        // SAFETY: persistent engine storage outlives the executable, which teardown drains first.
        let graph = unsafe { GraphExec::new(self.library, device, raw, ())? };
        crate::shared::decode_graph::census::capture_key("glm5", "decode_local",
            graphs.as_ptr() as usize, rank as i32, Some(0), &key, graph.raw);
        // Own the executable and ticket before launch: a launch error is drained
        // by the submission guard before either its pointers or owner can retire.
        graphs.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
        let bank = graphs.borrow();
        let graph = bank.get(&key).context("inserted graph")?;
        self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, graph.raw, stream, bank.launch_tally()) })?;
        Ok(())
    }

    /// Per layer, the weights a decode step reads after its routed experts
    /// are out, in read order: the next layer's attention (E4M3 weights and
    /// their scales), post-attention norm, router and shared expert (or dense
    /// MLP); after the last layer the final norm and head.
    pub fn decode_read_order(&self) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        self.decode_read_order_on(0)
    }

    /// Rank 1's L2 prefetch (its shares of the next layer's weights) with `budget`
    /// bytes per layer, issued between its decode segments.
    pub fn attach_peer_l2(&mut self, budget: usize) -> Result<()> {
        let order = self.decode_read_order_on(1);
        let l2 = self.on(1, || crate::shared::l2_prefetch::L2Prefetch::new(self.library, budget, &order))?;
        self.peer.as_mut().context("no head-split peer")?.l2 = Some(l2);
        Ok(())
    }

    /// [`Self::decode_read_order`] of rank `rank`'s shares (rank 1 reads no head).
    fn decode_read_order_on(&self, rank: usize) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        let layers = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.layers,
            _ => &self.weights.layers,
        };
        (0..layers.len()).map(|i| match layers.get(i + 1) {
            Some(next) => next.decode_read_order(),
            None => super::weights::head_read_order(rank,
                (self.weights.norm.buffer.ptr.cast_const(), self.weights.norm.buffer.bytes),
                || self.weights.head.ranges()),
        }).collect()
    }

    /// After layer `index`'s shared expert is queued in a one-lane decode or
    /// verify step: the L2 prefetch of what the step reads next.
    fn prefetch(&self, index: usize) -> Result<()> {
        match &self.l2 {
            Some(l2) => l2.issue(self.library, index, self.stream),
            None => Ok(()),
        }
    }

    pub(super) fn shared_on(&self, rank: usize, index: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>,
        rows: Scalar, cap: &str) -> Result<()> {
        if let Some(native) = self.native_experts.get(rank) {
            let Scalar::I32(rows) = rows else { anyhow::bail!("EXLR8 shared rows must be I32"); };
            let execution = w.native_shared.as_ref().context("EXLR8 lane shared workspace")?;
            self.on(rank, || native.shared(self.library, index, execution, w.x.buffer,
                w.shared.buffer, rows as usize, self.stream_of(rank)))
        } else {
            self.ffn_on(rank, w, layer, self.cfg.moe_intermediate, cap, w.shared.buffer.ptr, rows)
        }
    }

    /// Router, shared expert and the Spark routed experts; leaves
    /// routed + shared in `delta` for the next norm's residual add.
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, t: usize, cap: &str, decode: bool,
        transport: &mut SparkLink<'_>) -> Result<()> {
        self.moe_front(index, w, layer, t, cap)?;
        let waves = transport.exchange()?;
        self.moe_exchange_and_reduce(w, index, layer, t, cap, decode, waves)
    }

    /// Router scores, the sigmoid top-k selection and the wire rows (device only).
    fn moe_front(&self, index: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, t: usize, cap: &str) -> Result<()> {
        self.moe_front_on(0, index, w, layer, t, cap)
    }

    fn moe_front_on(&self, rank: usize, index: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, t: usize, cap: &str) -> Result<()> {
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let rows = Scalar::I32(t as i32);
        let ml4 = self.cfg.variant.ml4().is_some();
        let live_ptr = self.active_live_rows(rank);
        let router = if cap == "m128" { "router_scores_m128" } else { "router_scores" };
        self.run_on(rank, &self.family_program(router), &[("x", w.x.buffer.ptr),
            ("w", layer.ptr("gate")?), ("logits", w.router_logits.buffer.ptr)], &[rows])?;
        if ml4 {
            // Softmax top-k over FP32 logits, renormalized, times the routed scale
            // (the reference router: no BF16 rounding of logits or weights).
            // SAFETY: logits and route outputs are live buffers of `t` rows; when `live_ptr` is
            // non-null it points to this rank's persistent `DecodeStepHeader.live_rows`.
            self.on(rank, || unsafe {
                if !live_ptr.is_null() {
                    self.library.router_select_softmax_live(w.router_logits.buffer.ptr, w.route_ids.buffer.ptr,
                        w.route_weights.buffer.ptr, t, self.cfg.experts, topk, self.cfg.routed_scale as f32, false,
                        live_ptr, self.stream_of(rank))
                } else {
                    self.library.router_select_softmax(w.router_logits.buffer.ptr, w.route_ids.buffer.ptr,
                        w.route_weights.buffer.ptr, t, self.cfg.experts, topk, self.cfg.routed_scale as f32, false,
                        self.stream_of(rank))
                }
            })?;
        } else {
            // SAFETY: logits, bias and route outputs are live buffers of `t` rows; when `live_ptr`
            // is non-null it points to this rank's persistent `DecodeStepHeader.live_rows`.
            self.on(rank, || unsafe {
                if !live_ptr.is_null() {
                    self.library.router_select_live(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?, std::ptr::null(),
                        std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t, self.cfg.experts, topk,
                        self.cfg.routed_scale as f32, true, live_ptr, self.stream_of(rank))
                } else {
                    self.library.router_select(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?, std::ptr::null(),
                        std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t, self.cfg.experts, topk,
                        self.cfg.routed_scale as f32, true, self.stream_of(rank))
                }
            })?;
        }
        // SAFETY: selector produced all t top-k IDs; workspace retains replay row metadata.
        unsafe { record_glm_routes(self.expert_usage.as_ref(), self.device, rank, index,
            w.route_ids.buffer.ptr, t, w.usage_rows.as_ref().map(|b| b.buffer.ptr.cast::<i32>().cast_const()), self.stream_of(rank))?; }
        if self.spark_bf16 && !self.tp2.as_ref().is_some_and(|p| p.uses_fp8_input())
            && !self.whole.as_ref().is_some_and(|owner| owner.uses_fp8_input()) { return Ok(()); }
        let grid = self.quantize_grid.blocks(t, h);
        self.run_on(rank, &self.family_program("expert_input_quant"), &[("source_ptr", w.x.buffer.ptr), ("values_ptr", w.wire.buffer.ptr),
            // SAFETY: the scale rows follow the payload inside each wire row.
            ("scale_rows_ptr", unsafe { w.wire.buffer.ptr.cast::<u8>().add(h) }.cast()),
            ("scale_mma_ptr", w.delta.buffer.ptr)], &[rows, Scalar::I32(grid as i32)])
    }

    /// Routes and wire rows to the link's exchange, the shared expert (and
    /// the decode L2 prefetch) while the Sparks compute, then a device wait
    /// for the wave's planes on the stream; returns the planes' slot. The
    /// host never waits: the reduce that follows on the stream reads the
    /// planes once the worker landed them, then marks them consumed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_exchange(&self, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, t: usize, cap: &str, decode: bool,
        transport: &mut crate::shared::spark_waves::Waves<'_>) -> Result<usize> {
        ensure!(transport.ranks() <= MAX_RANKS, "{} Spark ranks exceed the reduction planes", transport.ranks());
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk, if bf16 { h * 2 } else { h + h / 32 })?;
        self.route_sample(w, index, t, cap)?;
        let timer = std::time::Instant::now();
        // SAFETY: ids, weights and wire rows hold this layer's `t` rows in
        // stream order; the copies read them before later stream work.
        let ticket = unsafe {
            transport.send(t, transport.compact_payload(t), layout, [w.route_ids.buffer, w.route_weights.buffer,
                if bf16 { w.x.buffer } else { w.wire.buffer }], self.stream, crate::shared::spark_waves::single_reply_eligible(t, if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill }),
                Box::new(move |routes, wire| expert_request_parts(routes, wire, index, t, h, topk, decode, bf16)))?
        };
        self.exchange_host.borrow_mut()[0] += timer.elapsed().as_secs_f64();
        // The shared expert runs on the GPU while the worker posts and the Sparks compute.
        self.shared_on_local(0, index, w, layer, Scalar::I32(t as i32), cap)?;
        if decode {
            self.prefetch(index)?;
        }
        let slot = ticket.slot();
        transport.land(ticket, self.stream)?;
        Ok(slot)
    }

    /// Runs [`Self::moe_exchange`] and reduces routed + shared into `w.delta`, chunking decode
    /// Spark handoffs at `self.spark_decode_rows` when `decode && t > self.spark_decode_rows`
    /// (e.g. EXLR8 64-row Spark decode handoff on a 128-row decode batch).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_exchange_and_reduce(&self, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, t: usize,
        cap: &str, decode: bool, transport: &mut crate::shared::spark_waves::Waves<'_>) -> Result<()> {
        if !decode || t <= self.spark_decode_rows {
            let slot = self.moe_exchange(w, index, layer, t, cap, decode, transport)?;
            // SAFETY: the wave landed on this stream; shared and delta are live workspace views.
            return unsafe { transport.reduce(slot, w.shared.buffer.ptr.cast(), w.delta.buffer.ptr.cast(), t, self.stream) };
        }
        ensure!(transport.ranks() <= MAX_RANKS, "{} Spark ranks exceed the reduction planes", transport.ranks());
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let wire_row = if bf16 { h * 2 } else { h + h / 32 };
        self.route_sample(w, index, t, cap)?;
        self.shared_on_local(0, index, w, layer, Scalar::I32(t as i32), cap)?;
        for first in (0..t).step_by(self.spark_decode_rows) {
            let rows = (t - first).min(self.spark_decode_rows);
            let layout = crate::shared::experts::staging::RouteStaging::new(rows, topk, wire_row)?;
            let ids = crate::shared::prefix::view(w.route_ids.buffer, first * topk * 4, rows * topk * 4)?;
            let weights = crate::shared::prefix::view(w.route_weights.buffer, first * topk * 4, rows * topk * 4)?;
            let wire = crate::shared::prefix::view(if bf16 { w.x.buffer } else { w.wire.buffer },
                first * wire_row, rows * wire_row)?;
            let shared = crate::shared::prefix::view(w.shared.buffer, first * h * 2, rows * h * 2)?;
            let delta = crate::shared::prefix::view(w.delta.buffer, first * h * 2, rows * h * 2)?;
            let timer = std::time::Instant::now();
            // SAFETY: chunk views stay within the live workspace buffers in stream order.
            let ticket = unsafe {
                transport.send(rows, transport.compact_payload(rows), layout, [ids, weights, wire], self.stream,
                    crate::shared::spark_waves::single_reply_eligible(rows, ExpertV2SourceKind::Decode),
                    Box::new(move |routes, wire| expert_request_parts(routes, wire, index, rows, h, topk, true, bf16)))?
            };
            self.exchange_host.borrow_mut()[0] += timer.elapsed().as_secs_f64();
            let slot = ticket.slot();
            transport.land(ticket, self.stream)?;
            // SAFETY: the chunk wave landed on this stream; shared and delta chunks are live views.
            unsafe {
                transport.reduce(slot, shared.ptr.cast(), delta.ptr.cast(), rows, self.stream)?;
            }
        }
        self.prefetch(index)
    }

    /// [`Self::moe_exchange`] without the Spark request (benchmarks): the
    /// stage, then zero partials of [`SKIP_RANKS`] ranks uploaded through
    /// the skip intake's pinned staging (a host-mode wave's cost).
    /// With CUTEAFD_EMULATE_EXCHANGE_US a decode step waits that long after
    /// the shared expert (and the L2 prefetch) as a Spark exchange would.
    pub(super) fn moe_skip(&self, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, t: usize, cap: &str) -> Result<usize> {
        let skip = self.skip.as_ref().context("routed experts are not skipped")?;
        self.moe_stage(w, index, layer, t, cap)?;
        if is_decode_cap(cap) {
            let mark = crate::shared::l2_prefetch::exchange_mark(self.library, self.stream)?;
            self.prefetch(index)?;
            crate::shared::l2_prefetch::exchange_wait(self.library, mark)?;
        }
        skip.upload_zeros(t, self.stream)?;
        Ok(SKIP_RANKS)
    }

    /// Width diagnostics only: read the live route operands, not skip-mode staging.
    fn tap_width(&self, w: &Workspace<'_>, layer: usize, rows: usize) -> Result<()> {
        if self.width_taps.borrow().is_none() { return Ok(()); }
        let route_bytes = rows * self.cfg.topk * 4;
        let mut routes = self.download(&w.route_ids, route_bytes)?;
        routes.extend(self.download(&w.route_weights, route_bytes)?);
        let bytes = rows * self.cfg.hidden * 2;
        let tap = WidthTap { layer, x: self.download(&w.x, bytes)?, routes,
            delta: Vec::new() };
        self.width_taps.borrow_mut().as_mut().unwrap().push(tap);
        Ok(())
    }

    fn finish_width_tap(&self, w: &Workspace<'_>, layer: usize, rows: usize) -> Result<()> {
        if self.width_taps.borrow().is_none() { return Ok(()); }
        let output = self.download(&w.h, rows * self.cfg.hidden * 2)?;
        let mut taps = self.width_taps.borrow_mut();
        let tap = taps.as_mut().unwrap().last_mut().context("missing width diagnostic input")?;
        ensure!(tap.layer == layer, "width diagnostic layer changed before its output");
        tap.delta = output;
        Ok(())
    }

    /// Routes and wire rows down to this workspace's pinned staging (the host
    /// waits for them), then the shared expert queued on the GPU. Only the
    /// skip benchmark (a host-mode exchange's cost) and the EXLR8 wire
    /// golden use it; serving goes through [`Self::moe_exchange`].
    pub(super) fn moe_stage(&self, w: &Workspace<'_>, layer_index: usize, layer: &GlmLayer<'_>, t: usize, cap: &str) -> Result<()> {
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk,
            if self.spark_bf16 { h * 2 } else { h + h / 32 })?;
        let route_bytes = layout.route_bytes;
        let mut staging = w.router_host.borrow_mut();
        if staging.as_ref().is_none_or(|pinned| pinned.buffer.bytes < layout.bytes) {
            *staging = Some(HostAllocation::new(w.x._owner.library, layout.bytes, Tag::staging("glm/route-staging"))?);
        }
        let staging = staging.as_ref().context("GLM diagnostic route staging")?;
        let timer = std::time::Instant::now();
        // SAFETY: the pinned regions are large enough; the sync completes them
        // (and this workspace's previous plane uploads, freeing its staging).
        // PROFILE=expert-routes only: this layer-step's MoE input rows (BF16 `x`), downloaded
        // into their own pinned buffer before the existing sync. Off, `input_sample` is `None`.
        let sample = match cuteafd_transport::route_log::input_sample() {
            Some(ordinal) => {
                let rows = t.min(cuteafd_transport::route_log::SAMPLE_ROWS);
                let pinned = HostAllocation::new(self.library, rows * h * 2, Tag::staging("glm/route-sample"))?;
                // SAFETY: `x` holds this layer-step's `t` >= `rows` BF16 rows in stream order; the sync below completes it.
                unsafe { self.library.copy_d2h_host_buffer_async(pinned.buffer, w.x.buffer, rows * h * 2, self.stream)?; }
                Some((ordinal, rows, pinned))
            }
            None => None,
        };
        unsafe {
            layout.enqueue(self.library, staging.buffer,
                [w.route_ids.buffer, w.route_weights.buffer,
                    if self.spark_bf16 { w.x.buffer } else { w.wire.buffer }], self.stream)?;
            // Wait for this unit's copies only: other units' queued work keeps
            // the GPU busy while the host builds and posts the request.
            self.library.cuda_event_record(self.staged.get(), self.stream)?;
            self.library.cuda_event_synchronize(self.staged.get())?;
        }
        self.profile.borrow_mut()[0] += timer.elapsed().as_secs_f64();
        if let Some((ordinal, rows, pinned)) = sample {
            let staged = staging.bytes();
            let word = |offset: usize, i: usize| u32::from_le_bytes(staged[offset + i * 4..][..4].try_into().unwrap());
            cuteafd_transport::route_log::save_sample(cuteafd_transport::route_log::InputSample {
                ordinal, layer: layer_index as u32, wave_rows: t as u32, hidden: h as u32, topk: topk as u32,
                kind: if is_decode_cap(cap) { cuteafd_transport::ExpertV2SourceKind::Decode } else { cuteafd_transport::ExpertV2SourceKind::Prefill },
                x_bf16: pinned.bytes()[..rows * h * 2].to_vec(),
                ids: (0..rows * topk).map(|i| word(0, i) as i32).collect(),
                weights: (0..rows * topk).map(|i| f32::from_bits(word(route_bytes, i))).collect(),
                step: None,
            });
        }
        // The shared expert runs on the GPU while the host sends and the Sparks compute.
        self.shared_on_local(0, layer_index, w, layer, Scalar::I32(t as i32), cap)
    }

    /// A prefill unit's wave on the link's transport worker: routes copy into
    /// the wave slot's pinned staging on the stream, FP8 wire rows go straight
    /// from the GPU `w.wire` request plane via `send_from` on GLM 5.3 (BF16
    /// `w.x`, Mistral Large 4, and odd diagnostic units stage via `send`), the
    /// shared expert queues behind them (reading `w.x` only), and the worker
    /// builds and posts the request once the copies complete. This thread never
    /// waits for the GPU.
    fn moe_wave(&self, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, t: usize, cap: &str,
        transport: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>) -> Result<crate::shared::spark_waves::WaveTicket> {
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk, if bf16 { h * 2 } else { h + h / 32 })?;
        self.route_sample(w, index, t, cap)?;
        let input = if bf16 { w.x.buffer } else { w.wire.buffer };
        // Only GLM 5.3 FP8 wire planes send in place; BF16 `x` and Mistral Large 4 stay staged.
        let request_plane = if bf16 { None } else { w.wire_request.as_deref() };
        let combined_reply = origins.as_ref().map_or_else(
            || crate::shared::spark_waves::single_reply_eligible(t, ExpertV2SourceKind::Prefill),
            crate::shared::prefill_pipeline::ReplyOrigins::combined_reply_eligible);
        let build: crate::shared::spark_waves::BuildRequest = Box::new(move |routes, wire| {
            let mut request = expert_request_parts(routes, wire, index, t, h, topk, false, bf16)?;
            if let Some(origins) = origins { origins.apply(&mut request)?; }
            Ok(request)
        });
        // SAFETY: ids, weights and wire/x rows hold this unit's `t` rows in
        // stream order. `shared_on` below only reads `w.x` (writes `w.shared`),
        // and no step rewrites this prefill slot's `x` or `wire` before its
        // `land` queues `Landed` (on failure or cancellation, queue pairs
        // quiesce before waits release); `retire_tp2` and `GlmEngine::drop`
        // release `prefill_link` registrations after streams drain and before
        // `prefill_slots` can free.
        let ticket = unsafe {
            match request_plane {
                Some(plane) => {
                    ensure!(plane.slice().ptr == input.ptr, "GLM request plane differs from its slot's input slice");
                    transport.send_from(t, transport.compact_payload(t), layout,
                        [w.route_ids.buffer, w.route_weights.buffer], plane, self.stream, combined_reply, build)?
                }
                None => transport.send(t, transport.compact_payload(t), layout,
                    [w.route_ids.buffer, w.route_weights.buffer, input], self.stream, combined_reply, build)?,
            }
        };
        // The shared expert runs on the GPU while the worker sends and the Sparks compute.
        self.shared_on(0, index, w, layer, Scalar::I32(t as i32), cap)?;
        Ok(ticket)
    }

    /// Bytes of the widest prefill wave's pinned staging (routes and wire rows).
    fn wave_staging_bytes(&self) -> Result<usize> {
        let h = self.cfg.hidden;
        Ok(crate::shared::experts::staging::RouteStaging::new(self.prefill_rows, self.cfg.topk,
            if self.spark_bf16 { h * 2 } else { h + h / 32 })?.bytes)
    }

    /// PROFILE=expert-routes only: this layer-step's MoE input rows (BF16 `x`)
    /// into their own pinned buffer, saved once their copy completes.
    fn route_sample(&self, w: &Workspace<'_>, index: usize, t: usize, cap: &str) -> Result<()> {
        let Some(ordinal) = cuteafd_transport::route_log::input_sample() else { return Ok(()) };
        let h = self.cfg.hidden;
        let rows = t.min(cuteafd_transport::route_log::SAMPLE_ROWS);
        let pinned = HostAllocation::new(self.library, rows * h * 2, Tag::staging("glm/route-sample"))?;
        let ids = HostAllocation::new(self.library, rows * self.cfg.topk * 8, Tag::staging("glm/route-sample"))?;
        // SAFETY: `x`, ids and weights hold this layer-step's rows in stream
        // order; the event below completes the copies (diagnostic only).
        unsafe {
            self.library.copy_d2h_host_buffer_async(pinned.buffer, w.x.buffer, rows * h * 2, self.stream)?;
            let half = cuteafd_ffi::CuteafdHostBuffer { ptr: ids.buffer.ptr.cast::<u8>().add(rows * self.cfg.topk * 4).cast(),
                bytes: rows * self.cfg.topk * 4, ..ids.buffer };
            self.library.copy_d2h_host_buffer_async(ids.buffer, w.route_ids.buffer, rows * self.cfg.topk * 4, self.stream)?;
            self.library.copy_d2h_host_buffer_async(half, w.route_weights.buffer, rows * self.cfg.topk * 4, self.stream)?;
            self.library.cuda_event_record(self.staged.get(), self.stream)?;
            self.library.cuda_event_synchronize(self.staged.get())?;
        }
        let staged = ids.bytes();
        let topk = self.cfg.topk;
        let word = |offset: usize, i: usize| u32::from_le_bytes(staged[offset + i * 4..][..4].try_into().unwrap());
        cuteafd_transport::route_log::save_sample(cuteafd_transport::route_log::InputSample {
            ordinal, layer: index as u32, wave_rows: t as u32, hidden: h as u32, topk: topk as u32,
            kind: if is_decode_cap(cap) { cuteafd_transport::ExpertV2SourceKind::Decode } else { cuteafd_transport::ExpertV2SourceKind::Prefill },
            x_bf16: pinned.bytes()[..rows * h * 2].to_vec(),
            ids: (0..rows * topk).map(|i| word(0, i) as i32).collect(),
            weights: (0..rows * topk).map(|i| f32::from_bits(word(rows * topk * 4, i))).collect(),
            step: None,
        });
        Ok(())
    }

    /// Pipelined Spark prefill of consecutive-row lanes of one sequence, each
    /// with its own workspace and transport thread. Units (layer, lane) run
    /// layer-major, so a lane's attention follows its own previous layer and
    /// the earlier lanes' same layer in stream order: later lanes' MLA and
    /// DSA index top-k read earlier lanes' latent and index records from the
    /// caches, and each lane's shared-indexer layers reuse the `indices` its
    /// own workspace kept from its last full layer. A lane's request is built,
    /// posted and received on its thread while this thread queues the other
    /// lanes' GPU layers. Returns the last `logit_rows` rows' logits.
    #[allow(clippy::too_many_arguments)]
    fn step_lanes(&self, lanes: &[StepTables], chunks: &[&[u32]], depth: crate::shared::prefill_depth::PrefillDepth,
        logit_rows: usize, link: &mut SparkLink<'_>, runtime: &tokio::runtime::Runtime) -> Result<Option<StepLogits>> {
        self.step_lanes_with(lanes, chunks, depth, logit_rows, link, runtime, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_lanes_with(&self, lanes: &[StepTables], chunks: &[&[u32]], depth: crate::shared::prefill_depth::PrefillDepth,
        logit_rows: usize, link: &mut SparkLink<'_>, runtime: &tokio::runtime::Runtime,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<StepLogits>> {
        let link = std::cell::RefCell::new(link);
        crate::shared::experts::rtx::pair::submit_scoped(
            || self.require_live(), || {
                crate::shared::decode_graph::fatal_drain(
                    self.retire_tp2_with(Some(*link.borrow_mut())), "GLM submission shutdown");
                Ok(())
            },
            |scope| self.step_lanes_inner(scope, lanes, chunks, depth, logit_rows, *link.borrow_mut(), runtime, scoring))
    }

    fn join_peer_reader(&self) -> Result<()> {
        if let Some(peer) = &self.peer {
            // SAFETY: both streams and this persistent rank-1 event belong to
            // the engine. Previous rank-1 waits already have their pushes queued.
            self.on(1, || unsafe { self.library.cuda_event_record(peer.released.raw, peer.stream) })?;
            unsafe { self.library.cuda_stream_wait_event(self.stream, peer.released.raw)?; }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_lanes_inner(&self, _scope: &crate::shared::experts::rtx::pair::SubmissionScope<'_>, lanes: &[StepTables],
        chunks: &[&[u32]], depth: crate::shared::prefill_depth::PrefillDepth, logit_rows: usize, link: &mut SparkLink<'_>,
        _runtime: &tokio::runtime::Runtime, scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<StepLogits>> {
        // `lanes` are the call's units in order; at most `waves` are in flight,
        // unit `u` holding slot `u % waves` on both ranks.
        let waves = depth.waves.min(lanes.len()).max(1);
        self.last_prefill_units.set(lanes.len());
        ensure!(waves <= link.waves(), "{waves} prefill units in flight exceed the link's {} waves", link.waves());
        let owned = self.slot_workspaces(depth.waves)?;
        let workspaces: Vec<&Workspace<'_>> = owned.iter().take(waves).collect();
        let counts: Vec<usize> = lanes.iter().map(|l| l.positions.len()).collect();
        let starts: Vec<usize> = counts.iter().scan(0, |first, &n| {
            let here = *first;
            *first += n;
            Some(here)
        }).collect();
        let total: usize = counts.iter().sum();
        ensure!(scoring.is_some() || (logit_rows <= counts.last().copied().unwrap_or(0)
            && (logit_rows <= DECODE_ROWS)),
            "prefill logits must lie in the last unit and stay within {DECODE_ROWS} rows without a row consumer");
        ensure!(counts.iter().all(|&n| n <= workspaces[0].rows) && chunks.iter().zip(&counts).all(|(c, &n)| c.len() == n),
            "prefill unit exceeds its workspace");
        let peer_workspaces = self.peer_workspaces(false, depth.waves)?;
        let split = peer_workspaces.is_some();
        // A new cut can alias both ranks' previous slot views. Rank 0's new
        // writes follow rank 1's last reader without draining either stream.
        self.join_peer_reader()?;
        let pages = lanes.iter().map(placement_pages).collect::<Vec<_>>();
        let mut ranked = Vec::with_capacity(lanes.len());
        for tables in lanes {
            ranked.push(build_rank_tables(tables, self.context.is_some(), self.pages, None)?);
        }
        *self.context_units.borrow_mut() = vec![[context::ContextUnit::default(); 2]; lanes.len()];
        let owned_hops = self.layer_execution.as_ref().map(|_| self.validate_owned_units()).transpose()?;
        let layers = &self.weights.layers;
        let cap = "m4096";
        let rows_of = |unit: usize| Scalar::I32(counts[unit] as i32);
        let bytes_of_unit = |unit: usize| counts[unit] * self.cfg.hidden * 2;
        // The drafter taps the call's last TAP_ROWS rows: each unit's part of
        // that window, at its offset among the tap rows.
        let window = total - total.min(crate::shared::speculation::dflash::TAP_ROWS);
        *self.staging_owner.borrow_mut() = [None; 2];
        // Per slot, rank 1's progress when a later unit reuses the slot: its peer
        // workspace is rewritten only after the earlier unit's reads there. Every
        // rank-1 wait already queued has its rank-0 push queued earlier on rank 0's
        // stream, so this cross-GPU wait cannot close a cycle.
        let begin = |unit: usize| -> Result<()> {
            let slot = unit % waves;
            let w = workspaces[slot];
            if unit >= waves {
                // The slot's previous unit committed on rank 0 (stream order). Rank 1's
                // queued work for it must finish before its peer workspace is rewritten.
                self.join_peer_reader()?;
            }
            let ranked = &ranked[unit];
            if unit >= waves { self.put_tables_ordered(0, w, &ranked[0])?; } else { self.put_tables(w, &ranked[0])?; }
            if let Some(peers) = &peer_workspaces {
                let w1 = peers.get(slot)?;
                if unit >= waves {
                    // Rank 1's tables after its previous unit's reads (it waits on rank 0's push below).
                    self.put_tables_ordered(1, w1, &ranked[1])?;
                } else { self.on(1, || self.put_tables(w1, &ranked[1]))?; }
            }
            if self.context.is_some() && lanes[unit].segments.is_empty() {
                let start = lanes[unit].positions.first().map_or(0, |&p| p as usize);
                let mut units = self.context_units.borrow_mut();
                for rank in 0..2 {
                    units[unit][rank] = self.context_prefill_tables(rank, slot, start, start,
                        counts[unit], &pages[unit])?;
                }
            }
            self.embedding.embed(chunks[unit], w.ids.buffer, 1, w.h.buffer, self.stream)?;
            self.inject_media(w, &lanes[unit])?;
            // The rank-1 entry copy is published in this unit's first attention,
            // next to its DIRECT wait: Begin admits several slots before any attention.
            Ok(())
        };
        let attention = |index: usize, unit: usize| -> Result<()> {
            let slot = unit % waves;
            // Both ranks' context attention below read this unit's gather/commit plan.
            self.context_unit.set(unit);
            if let Some(peers) = &peer_workspaces {
                if index == 0 {
                    // Publish the DIRECT mailbox only here, right before rank 1's wait on it.
                    self.exchange()?.push_to(0, DIRECT, workspaces[slot].h.buffer.ptr, peers.get(slot)?.h.buffer.ptr,
                        bytes_of_unit(unit))?;
                }
                self.peer_attention(index, slot, peers.get(slot)?, rows_of(unit), cap,
                    &ranked[unit], bytes_of_unit(unit))?;
            }
            let (w, layer, rows) = (workspaces[slot], &layers[index], rows_of(unit));
            if index == 0 {
                self.norm(w, layer, "input_norm", 0, rows)?;
            }
            self.attention_unit(0, w, index, layer, rows, cap, &ranked[unit], slot)?;
            if split {
                let attended = slot_of(index, false, slot);
                self.publish_projection(0, index, slot, w, layer, "o", counts[unit])?;
                self.exchange()?.wait(0, attended)?;
                self.projection_norm(0, index, slot, w, layer, "o", layer.ptr("post_norm")?, rows,
                    w.delta.buffer.ptr, self.recv(0, attended)?)?;
                self.peer_ffn(index, slot, peer_workspaces.as_ref().context("peer workspaces")?.get(slot)?,
                    rows, cap, bytes_of_unit(unit))?;
            } else {
                self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr), ("delta0", w.delta.buffer.ptr),
                    ("delta1", w.delta.buffer.ptr), ("weight", layer.ptr("post_norm")?), ("out", w.x.buffer.ptr)],
                    &[rows, Scalar::I32(1)])?;
            }
            if layer.dense {
                self.ffn(w, layer, self.cfg.dense_intermediate, cap, w.delta.buffer.ptr, rows)?;
                if split {
                    self.publish_projection(0, index, slot, w, layer, "down", counts[unit])?;
                }
                Ok(())
            } else {
                self.moe_front(index, w, layer, counts[unit], cap)
            }
        };
        // h += ffn (routed partials reduced first); x = the next input norm.
        let post = |index: usize, unit: usize, routed: bool| -> Result<()> {
            let slot = unit % waves;
            let (w, rows) = (workspaces[slot], rows_of(unit));
            let weight = match layers.get(index + 1) {
                Some(next) => next.ptr("input_norm")?,
                None => self.weights.norm.buffer.ptr,
            };
            if split {
                let ffn = slot_of(index, true, slot);
                if routed && index + 1 < layers.len() {
                    self.exchange()?.push(0, ffn, w.delta.buffer.ptr, bytes_of_unit(unit))?;
                }
                self.peer_post(index, slot, peer_workspaces.as_ref().context("peer workspaces")?.get(slot)?,
                    rows, bytes_of_unit(unit))?;
                self.exchange()?.wait(0, ffn)?;
                if self.tp2_layer(index) { self.tp2_norm(0, w, weight, index, slot, rows)?; }
                else { self.ffn_norm(0, index, slot, w, &layers[index], weight, rows,
                    w.delta.buffer.ptr, self.recv(0, ffn)?)?; }
            } else {
                self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr), ("delta0", w.delta.buffer.ptr),
                    ("delta1", w.delta.buffer.ptr), ("weight", weight), ("out", w.x.buffer.ptr)],
                    &[rows, Scalar::I32(1)])?;
            }
            if let Some(drafter) = &self.drafter {
                if !lanes[unit].segments.is_empty() {
                    for (s, _) in &lanes[unit].segments {
                        drafter.tap_at(index, w.h.buffer.ptr, s.end_row() - s.tap_rows, s.tap_rows, s.tap_offset)?;
                    }
                    return Ok(());
                }
                let first = starts[unit];
                let from = first.max(window);
                if from < first + counts[unit] {
                    drafter.tap_at(index, w.h.buffer.ptr, from - first, first + counts[unit] - from, from - window)?;
                }
            }
            Ok(())
        };
        let unit_list: Vec<crate::shared::prefill_pipeline::Unit> = (0..lanes.len()).map(|unit| {
            crate::shared::prefill_pipeline::Unit { index: unit, sequence: 0, segments: lanes[unit].segments.iter().enumerate().map(|(sequence, (s, _))|
                    crate::shared::prefill_pipeline::UnitSegment { sequence, rows: s.first..s.end_row(),
                        tokens: s.start..s.start + s.rows, prompt_end: false, snapshot: false, head: true }).collect(),
                rows: starts[unit]..starts[unit] + counts[unit], layers: 0..layers.len(), slot: unit % waves, barrier: false }
        }).collect();
        let peers: Vec<Option<&Workspace<'_>>> = (0..waves).map(|slot| peer_workspaces.as_ref()
            .map(|p| p.get(slot)).transpose()).collect::<Result<_>>()?;
        // TP2 route diagnostics: every unit checks its own rows on its own slot
        // (slot storage exists before any peer wait); the span always closes,
        // also before an executor error propagates.
        if let Some(pair) = &self.tp2 { pair.start_checks(self.force_route_check.get())?; }
        // Each wave's request build, post, polling and partial uploads run on
        // the link's transport worker while this thread queues GPU work.
        let transport = link.exchange()?;
        ensure!(transport.fits(self.wave_staging_bytes()?), "the prefill link's staging is narrower than its widest wave");
        let mut hooks = UnitHooks { engine: self, workspaces: &workspaces, peers: &peers, layers, counts: &counts,
            begin: &begin, attention: &attention, post: &post, transport, cap, waves,
            ranked: &ranked, total, owned_hops: owned_hops.map(|n| vec![vec![0; n]; lanes.len()]), scoring };
        let ran = crate::shared::prefill_pipeline::run_prefill_units(&mut hooks, &unit_list, waves);
        drop(hooks);
        if let Some(pair) = &self.tp2 { ran.and(pair.finish_span())?; } else { ran?; }
        if scoring.is_some() { return Ok(None); }
        // The last unit's workspace holds the call's last rows.
        let last = lanes.len() - 1;
        self.prefill_logits(&[workspaces[last % waves]], &[counts[last]], logit_rows)
    }

    /// Keep a last-lane suffix on device for serving; only cross-lane logits need a host join.
    fn prefill_logits(&self, work: &[&Workspace<'_>], counts: &[usize], wanted: usize) -> Result<Option<StepLogits>> {
        ensure!(work.len() == counts.len(), "prefill logits workspace geometry");
        match prefill_logits_plan(counts, wanted)? {
            PrefillLogitsPlan::None => Ok(None),
            PrefillLogitsPlan::Device { lane, rows } => {
                self.launch_head(work[lane], counts[lane], rows)?;
                Ok(Some(StepLogits::Device(self.device_logits(work[lane], rows, false))))
            }
            PrefillLogitsPlan::Host(rows) => {
                let mut logits = Vec::with_capacity(wanted * self.cfg.vocab_size);
                for ((w, &count), rows) in work.iter().zip(counts).zip(rows) {
                    if rows > 0 {
                        self.launch_head(w, count, rows)?;
                        logits.extend(self.device_logits(w, rows, false).to_host(self.library)?);
                    }
                }
                Ok(Some(StepLogits::Host(logits)))
            }
        }
    }

    /// A transport's rank planes + shared expert into `delta`. The next
    /// wave on that transport is dispatched only after its stage's stream
    /// sync, which follows this reduce.
    fn reduce(&self, planes: [*const u16; crate::shared::spark_intake::MAX_INTAKE_RANKS], w: &Workspace<'_>, ranks: usize, t: usize) -> Result<()> {
        // SAFETY: the transport's intake planes, shared and delta are live
        // [t, h] BF16 buffers ordered after the wave's intake.
        unsafe {
            self.library.v41_compact_reducer()?.reduce_planes(planes, ranks as u32, w.shared.buffer.ptr.cast(),
                w.delta.buffer.ptr.cast(), t as u32, self.stream)
        }
    }

    fn norm(&self, w: &Workspace<'_>, layer: &GlmLayer<'_>, weight: &str, deltas: i32, rows: Scalar) -> Result<()> {
        self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr), ("delta0", w.delta.buffer.ptr),
            ("delta1", w.delta.buffer.ptr), ("weight", layer.ptr(weight)?), ("out", w.x.buffer.ptr)],
            &[rows, Scalar::I32(deltas)])
    }

    /// Before unit `lane`'s attention at `index` under context: it reuses the layer
    /// parity's staging view when the last attention on it was the previous unit's
    /// at this same layer (that one gathered the history and wrote its rows
    /// there); otherwise it gathers its own whole history. Units of a call are one
    /// sequence in order, so unit `lane - 1` is the predecessor.
    pub(super) fn context_unit_turn(&self, index: usize, lane: usize) -> Result<()> {
        self.context_reuse.set(context_staging_turn(&mut self.staging_owner.borrow_mut(),
            self.cfg.kv_source(index) % 2, index, lane));
        Ok(())
    }

    /// Layer `index`'s attention on `rank` for one unit: `heads` over this rank's
    /// replicated pools, or under context the decode exchange / prefill gather (`lane`
    /// picks the prefill lane's commit blocks).
    #[allow(clippy::too_many_arguments)]
    fn attention_unit(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: Scalar,
        cap: &str, ranked: &RankedTables<'_>, lane: usize) -> Result<()> {
        let tables = &ranked[rank];
        if !tables.segments.is_empty() {
            for (segment, original) in &tables.segments {
                let local = self.segment_workspace(rank, w, segment.first, segment.rows)?;
                let local_tables = if self.context.is_some() { self.rank_tables(original, rank)? } else { original.clone() };
                // Row tables were uploaded once for the combined unit. Only the
                // fixed, startup-reserved page-table address changes per segment;
                // registering a sliced row address here could allocate pinned
                // staging while a peer waits for this hook's publication.
                self.on(rank, || unsafe {
                    // SAFETY: the reserved table is rewritten on its reader's stream.
                    self.library.copy_h2d_ordered(w.page_table.buffer, bytes_of(&local_tables.page_table), self.stream_of(rank))
                })?;
                let rows = Scalar::I32(segment.rows as i32);
                if self.context.is_some() {
                    let pages = placement_pages(original);
                    let unit = self.context_prefill_tables(rank, lane, segment.start, segment.start, segment.rows, &pages)?;
                    self.context_prefill_attention(rank, &local, index, layer, rows, cap, &local_tables, lane, unit)?;
                } else {
                    self.attention_on(rank, &local, index, layer, rows, cap, &local_tables)?;
                }
            }
            return Ok(());
        }
        if self.context.is_none() {
            return self.attention_on(rank, w, index, layer, rows, cap, tables);
        }
        if tables.decode {
            return self.context_decode_attention(rank, w, index, layer, rows, tables.positions.len(), cap, tables);
        }
        let index_of = context_plan_index(self.context_unit.get(), lane);
        let units = self.context_units.borrow();
        let mut unit = units.get(index_of).copied().with_context(|| format!(
            "context prefill unit {index_of} of {} (lane {lane})", units.len()))?[rank];
        drop(units);
        if self.context_reuse.get() {
            // The staging view already holds this unit's history: its predecessor
            // gathered it at this layer and wrote its own rows there.
            unit.shards = [0; 2];
        }
        self.context_prefill_attention(rank, w, index, layer, rows, cap, tables, lane, unit)
    }

    /// Slice row arenas, retaining the stream-ordered program/head/table scratch.
    fn segment_workspace<'w>(&self, rank: usize, w: &Workspace<'w>, first: usize, rows: usize) -> Result<Workspace<'w>> {
        ensure!(first + rows <= w.rows, "packed rows exceed slot");
        let split = self.weights.layers.first().is_some_and(|l| l.split);
        let whole = self.weights.layers.iter().any(|l| l.attention_owner.is_some());
        let widths = cuteafd_loader_glm5::placement::families::glm5::step_row_widths(&self.cfg, rank == 0,
            split && !whole, self.tp2.is_some());
        let mut out = w.clone();
        let fields = [&mut out.h, &mut out.x, &mut out.query, &mut out.q_resid, &mut out.q_fp8,
            &mut out.head_weights, &mut out.indices, &mut out.lengths, &mut out.attn, &mut out.delta,
            &mut out.positions, &mut out.slots, &mut out.cache_lengths, &mut out.router_logits,
            &mut out.route_ids, &mut out.route_weights, &mut out.wire, &mut out.shared, &mut out.ids];
        for (field, (_, width)) in fields.into_iter().zip(widths) {
            if width > 0 { *field = field.view(first * width as usize, rows * width as usize)?; }
        }
        if let Some(retained) = &mut out.core_rows {
            for arena in retained {
                let width = arena.buffer.bytes / w.rows;
                *arena = arena.view(first * width, rows * width)?;
            }
        }
        out.rows = rows;
        Ok(out)
    }

    /// Uploads a step's tables (one per prefill lane, or the decode step) to rank 0's and
    /// rank 1's workspaces, in order on each rank's stream behind the work still reading the
    /// previous tables (no host wait), and returns each lane's per-rank tables: shared under
    /// heads (zero-copy when unpadded, or one pre-sized padded allocation), or each GPU's own
    /// under context ([`context::rank_tables_bucketed`]).
    fn step_tables<'t>(
        &self,
        units: &[(&Workspace<'_>, Option<&Workspace<'_>>, &'t StepTables)],
        pages: &[Vec<u32>],
        bucket: Option<usize>,
    ) -> Result<Vec<RankedTables<'t>>> {
        let mut out = Vec::with_capacity(units.len());
        let mut context_units = Vec::new();
        // Gather lists are one buffer per rank and every unit's history is a prefix
        // of the sequence's pages: upload the units in order so the last (longest)
        // list stays, and each unit's shard counts select its own prefix of it.
        for (lane, (&(w, w1, tables), pages)) in units.iter().zip(pages).enumerate() {
            if self.context.is_some() && !tables.decode && tables.segments.is_empty() {
                let start = tables.positions.first().map_or(0, |&p| p as usize);
                // Each unit records its full history; at its attention it gathers it
                // only when its predecessor's rows are not already in the staging view
                // ([`Self::context_unit_turn`]).
                context_units.push([0, 1].map(|rank| self.context_prefill_tables(rank, lane, start,
                    start, tables.positions.len(), pages)).into_iter().collect::<Result<Vec<_>>>()?
                    .try_into().map_err(|_| anyhow::anyhow!("two ranks"))?);
            }
            let ranked = build_rank_tables(tables, self.context.is_some(), self.pages, bucket)?;
            self.put_tables(w, &ranked[0])?;
            // The BMS writers' staging slots, with the slots they stage beside.
            if let Some(bms) = &self.bms { bms.put_slots(self.library, ranked[0].positions.len())?; }
            if let Some(w1) = w1 {
                self.on(1, || self.put_tables(w1, &ranked[1]))?;
            }
            out.push(ranked);
        }
        *self.context_units.borrow_mut() = context_units;
        // Single-pass steps do not visit context_unit_turn: no staging reuse
        // from a preceding pipelined call is valid for their layer-by-layer pass.
        context_single_step(&self.context_unit, &self.context_reuse, &self.staging_owner);
        Ok(out)
    }

    /// Layer `index`'s attention on rank `rank` into `delta`: under a head split
    /// that rank's heads (the replicated latent record and DSA indexer, its
    /// heads' sparse MLA, W_UV and a partial o_proj sum).
    #[allow(clippy::too_many_arguments)]
    fn attention_on(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: Scalar,
        cap: &str, tables: &StepTables) -> Result<()> {
        let (kv, index_cache, _) = self.rank_caches(rank, index);
        let (kv, index_cache) = (kv.buffer, index_cache.map(|c| c.buffer));
        self.attention_over(rank, w, index, layer, rows, cap, tables, kv, index_cache)
    }

    /// [`Self::attention_on`] over the given latent and index caches (a rank's pools, or a
    /// context prefill's staging view).
    #[allow(clippy::too_many_arguments)]
    fn attention_over(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: Scalar,
        cap: &str, tables: &StepTables, kv: cuteafd_ffi::CuteafdDeviceBuffer,
        index_cache: Option<cuteafd_ffi::CuteafdDeviceBuffer>) -> Result<()> {
        let mode = if tables.decode { "decode" } else { "prefill" };
        let heads = self.cfg.heads / if layer.attention_split { 2 } else { 1 };
        if self.cfg.variant.ml4().is_some() {
            return self.ml4_attention_over(rank, w, index, layer, rows, cap, tables, kv, index_cache);
        }
        self.producer(rank, w, index, layer, rows, cap, kv, w.query.buffer.ptr)?;
        if let Some(index_cache) = index_cache {
            self.index_producer(rank, w, index, layer, rows, cap, index_cache)?;
            self.run_on(rank, &format!("glm_index_topk_{mode}_{cap}"), &[
                ("q_fp8", w.q_fp8.buffer.ptr), ("weights", w.head_weights.buffer.ptr),
                ("index_k_cache", index_cache.ptr), ("page_table", w.page_table.buffer.ptr),
                ("cache_lengths", w.cache_lengths.buffer.ptr), ("output_indices", w.indices.buffer.ptr),
                ("scratch", w.topk_scratch.buffer.ptr)],
                &[rows, Scalar::I32(tables.table_width as i32), Scalar::I32(tables.table_stride as i32)])?;
        }
        if rank == 0 && index_cache.is_some() && tables.decode && self.context.is_none() {
            self.dump_selection(rank, w, index, tables)?;
        }
        // BMS: the pages this prefill unit completes seal before any reader's attention.
        self.seal_bms(index, true)?;
        // Shared-indexer layers read the previous full layer's `indices`.
        // FP8: neither quality tier has a faster native prefill route than BF16 here. The native
        // kernel reads only FP8 records; each other record's prefill reader is its export.
        if !tables.decode && self.cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8 {
            let scale = ((self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim) as f32).powf(-0.5);
            // SAFETY: query, cache, indices, lengths and the attention output are
            // live buffers of the step's rows on this rank's stream.
            self.on(rank, || unsafe {
                self.library.glm_mla_prefill(w.query.buffer.ptr, kv.ptr, w.indices.buffer.ptr,
                    w.lengths.buffer.ptr, w.attn.buffer.ptr, tables.positions.len(), heads,
                    self.cfg.index_topk, RECORD_BYTES, scale * std::f32::consts::LOG2_E, cuteafd_ffi::MlaPrefillKernel::Bf16, self.stream_of(rank))
            })?;
        } else {
            let decode_scalars = [rows, Scalar::I32(self.attention_plan.rows() as i32)];
            let prefill_scalars = [rows];
            let scalars = if tables.decode { &decode_scalars[..] } else { &prefill_scalars[..] };
            self.run_on(rank, &Self::program(layer, &format!("glm_sparse_mla_{mode}_{cap}")), &[
                ("q", w.query.buffer.ptr), ("kv_cache", kv.ptr), ("indices", w.indices.buffer.ptr),
                ("lengths", w.lengths.buffer.ptr), ("out", w.attn.buffer.ptr), ("scratch", w.scratch.buffer.ptr)],
                scalars)?;
        }
        // BMS: the call's final page seals once its last reader has attended over it open.
        self.seal_bms(index, false)?;
        self.o_proj(rank, w, layer, cap, rows)
    }

    /// Diagnostic: drains `rank`'s stream after the top-k and records the real
    /// decode rows' selection as logical token ids (inverted through each row's
    /// page table; context placement keeps its merged selection elsewhere and is
    /// refused at attach). Shared-indexer layers reuse their source's selection,
    /// so only full layers are recorded.
    fn dump_selection(&self, rank: usize, w: &Workspace<'_>, index: usize, tables: &StepTables) -> Result<()> {
        use crate::shared::selection_dump::{self as dump, Layout, Row};
        let rows = tables.exchange_rows;
        let positions: Vec<u64> = tables.positions[..rows].iter().map(|&p| p as u64).collect();
        let layout = Layout { width: self.cfg.index_topk, unit_tokens: 1, source: index, heads: 1 };
        dump::record(self.selection_dump.as_deref(), index, layout, &positions, || {
            let width = self.cfg.index_topk;
            let bytes = rows * width * 4;
            let raw = self.on(rank, || {
                let stream = self.rank_stream(rank);
                stream.drain()?;
                let mut out = vec![0u8; bytes];
                stream.copy_d2h(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..w.indices.buffer })?;
                Ok(out)
            })?;
            let slots = dump::i32s(&raw);
            (0..rows).map(|row| {
                // The row's real pages only (the decode table pads with page 0).
                let pages = (tables.cache_lengths[row] as usize).div_ceil(PAGE_ROWS).min(tables.table_width);
                let table = &tables.page_table[row * tables.table_stride..row * tables.table_stride + pages];
                let length = tables.lengths[row] as usize;
                Ok(Row { position: positions[row], frontier: tables.cache_lengths[row],
                    ids: dump::logical_tokens(&slots[row * width..row * width + length], table, PAGE_ROWS)? })
            }).collect()
        })
    }

    /// Attaches the selection dump: eager decode only (no attached graphs),
    /// heads or whole placement (rank 0 sees every full layer).
    pub(super) fn attach_selection_dump(&mut self, dump: std::sync::Arc<crate::shared::selection_dump::SelectionDump>) -> Result<()> {
        ensure!(self.context.is_none(), "{} needs heads or whole attention placement on GLM 5.3",
            crate::shared::selection_dump::ENV_DIR);
        ensure!(!self.weights.layers.iter().any(|l| l.attention_owner.is_some_and(|gpu| gpu != 0)),
            "{} refuses layers placement on GLM 5.3", crate::shared::selection_dump::ENV_DIR);
        ensure!(!self.graphs_ready.get() && self.graphs.borrow().len() == 0,
            "{} refuses attached CUDA graphs: use --decode-graphs off (DECODE_GRAPHS=off in the launcher)",
            crate::shared::selection_dump::ENV_DIR);
        self.selection_dump = Some(dump);
        Ok(())
    }

    /// Mistral Large 4's attention (`GlmVariant::MistralLarge4`) on the shared
    /// GLM structure: the direct-query K6 producer (query scale, absorb) and,
    /// on latent owners, the record of `wkv_a`; the indexer from LayerNorm(x)
    /// with its query scale and the shared top-k; sparse MLA on the layer's
    /// record contract (656-byte RoPE, 528-byte NoPE) at 128^-0.5; W_UV and wo.
    /// Latent-sharing layers read their source layer's pages (`kv`).
    #[allow(clippy::too_many_arguments)]
    fn ml4_attention_over(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: Scalar,
        cap: &str, tables: &StepTables, kv: cuteafd_ffi::CuteafdDeviceBuffer,
        index_cache: Option<cuteafd_ffi::CuteafdDeviceBuffer>) -> Result<()> {
        let mode = if tables.decode { "decode" } else { "prefill" };
        let rope = self.cfg.rope(index);
        self.ml4_core_producer(rank, w, index, layer, scalar_rows(rows)?, cap, kv, w.query.buffer.ptr, false)?;
        if let Some(index_cache) = index_cache {
            self.ml4_core_index_producer(rank, w, index, layer, scalar_rows(rows)?, cap, index_cache)?;
            self.run_on(rank, &format!("ml4_index_topk_{mode}_{cap}"), &[
                ("q_fp8", w.q_fp8.buffer.ptr), ("weights", w.head_weights.buffer.ptr),
                ("index_k_cache", index_cache.ptr), ("page_table", w.page_table.buffer.ptr),
                ("cache_lengths", w.cache_lengths.buffer.ptr), ("output_indices", w.indices.buffer.ptr),
                ("scratch", w.topk_scratch.buffer.ptr)],
                &[rows, Scalar::I32(tables.table_width as i32), Scalar::I32(tables.table_stride as i32)])?;
        }
        let decode_scalars = [rows, Scalar::I32(self.attention_plan.rows() as i32)];
        let prefill_scalars = [rows];
        let scalars = if tables.decode { &decode_scalars[..] } else { &prefill_scalars[..] };
        let tag = if rope { "" } else { "_nope" };
        let family = self.ml4_attention_family(layer);
        // BMS: a latent owner's completed pages seal before its attention (and so before every
        // later reader's); the call's final page after its last reader's (review I1).
        self.seal_bms(index, true)?;
        self.run_on(rank, &format!("{family}_sparse_mla{tag}_{mode}_{cap}"), &[
            ("q", w.query.buffer.ptr), ("kv_cache", kv.ptr), ("indices", w.indices.buffer.ptr),
            ("lengths", w.lengths.buffer.ptr), ("out", w.attn.buffer.ptr), ("scratch", w.scratch.buffer.ptr)],
            scalars)?;
        self.seal_bms(index, false)?;
        self.ml4_core_o_proj(rank, w, layer, scalar_rows(rows)?, cap)
    }

    /// Rank `rank`'s latent and (full-indexer layers) index-key pools of layer `index`, and its RoPE table.
    /// A latent-sharing layer (`kv_source(index) != index`) reads its source layer's latent pool.
    fn rank_caches(&self, rank: usize, index: usize) -> (&Dev<'a>, Option<&Dev<'a>>, &Dev<'a>) {
        let (_, index_pool, cos_sin) = self.rank_caches_of(rank, index);
        let caches = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.kv,
            _ => &self.kv,
        };
        (latent_cache(&self.cfg, index, caches), index_pool, cos_sin)
    }

    fn rank_caches_of(&self, rank: usize, index: usize) -> (&Dev<'a>, Option<&Dev<'a>>, &Dev<'a>) {
        match (rank, &self.peer) {
            (1, Some(peer)) => (&peer.kv[index], peer.index[index].as_ref(), &peer.cos_sin),
            _ => (&self.kv[index], self.index[index].as_ref(), &self.cos_sin),
        }
    }

    /// The MLA producer on `rank`: the latent record of each row into `kv` at its slot (a
    /// negative or scratch slot skips nothing: padded rows write the scratch page) and the
    /// rows' absorbed query of this rank's heads into `query` (`[t, heads, 576]`, or rows
    /// `query_pitch` bytes apart through a strided view when this differs).
    #[allow(clippy::too_many_arguments)]
    fn producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: Scalar, cap: &str,
        kv: cuteafd_ffi::CuteafdDeviceBuffer, query: *mut c_void) -> Result<()> {
        if layer.core.contains_key("q_a") || layer.attention_native.contains_key("q_a") {
            let context = self.context.is_some() && query != w.query.buffer.ptr;
            return self.core_producer(rank, w, index, layer, scalar_rows(rows)?, cap, kv, query, context);
        }
        if layer.is_native() {
            ensure!(self.bms.is_none(), "EXLR8 GLM 5.3 stores fp8 latent records, not {}", self.cfg.kv_cache);
            let context = self.context.is_some() && query != w.query.buffer.ptr;
            return self.native_producer(rank, w, layer, scalar_rows(rows)?, cap, kv, query, context);
        }
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        let bf16 = layer.range("w_q_b").is_some();
        let variant = if bf16 { format!("glm_producer_bf16_{cap}") } else { format!("glm_producer_{cap}") };
        let mut producer = vec![("x", w.x.buffer.ptr), ("positions", w.positions.buffer.ptr),
            ("kv_slots", w.slots.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr)];
        producer.extend(weight(layer, "w_qkv_a", cap)?);
        producer.extend([("q_a_norm", layer.ptr("q_a_norm")?), ("kv_a_norm", layer.ptr("kv_a_norm")?)]);
        producer.extend(weight(layer, "w_q_b", cap)?);
        producer.extend(weight(layer, "w_uk", cap)?);
        producer.extend([("kv_cache", kv.ptr), ("query", query), ("q_resid", w.q_resid.buffer.ptr),
            ("scratch", w.scratch.buffer.ptr)]);
        let mut scalars = if bf16 { vec![rows] } else { self.projection_scalars(rows, cap, "mla") };
        // Over BMS pages only the BF16-weight producer has a BMS writer: plain FP8 attention
        // weights stay refused for integer records (`check_record_writer`).
        ensure!(bf16 || self.bms.is_none(), "GLM 5.3 FP8 attention weights write FP8 latent records, not {}", self.cfg.kv_cache);
        self.bms_writer(index, &mut producer, &mut scalars)?;
        self.run_on(rank, &Self::program(layer, &variant), &producer, &scalars)
    }

    /// Append a BMS launch's writer operands for model layer `index` ([`super::bms_state::GlmBms::writer`]):
    /// its staging, staging slots and launch rows after the K1 pointers (`run_on` adds a live
    /// twin's `live_rows_ptr` after them), its two strides after the K1 scalars. Nothing without
    /// BMS pages.
    pub(super) fn bms_writer(&self, index: usize, pointers: &mut Vec<(&str, *mut c_void)>, scalars: &mut Vec<Scalar>)
        -> Result<()> {
        let Some(bms) = &self.bms else { return Ok(()) };
        let (operands, strides) = bms.writer(index)?;
        pointers.extend(operands);
        scalars.extend(strides);
        Ok(())
    }

    /// Model layer `index`'s BMS prefill seals, `before` its attention or after it; nothing
    /// without BMS pages or in a decode step.
    fn seal_bms(&self, index: usize, before: bool) -> Result<()> {
        match &self.bms { Some(bms) => bms.seal_prefill(index, before), None => Ok(()) }
    }

    /// The DSA index producer on `rank`: index keys at the rows' slots in `index_cache`,
    /// the FP8 index query and head weights into the workspace.
    fn index_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: Scalar,
        cap: &str, index_cache: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<()> {
        if self.cfg.variant.ml4().is_some() {
            return self.ml4_core_index_producer(rank, w, index, layer, scalar_rows(rows)?, cap, index_cache);
        }
        if layer.is_native() {
            return self.native_index_producer(rank, w, layer, scalar_rows(rows)?, cap, index_cache);
        }
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        let bf16 = layer.range("w_iq").is_some();
        let mut pointers = vec![("x", w.x.buffer.ptr), ("q_resid", w.q_resid.buffer.ptr),
            ("positions", w.positions.buffer.ptr), ("index_slots", w.slots.buffer.ptr),
            ("cos_sin", cos_sin.buffer.ptr)];
        pointers.extend(weight(layer, "w_iq", cap)?);
        pointers.extend([("w_ik", layer.ptr("w_ik")?), ("k_norm_w", layer.ptr("k_norm_w")?),
            ("k_norm_b", layer.ptr("k_norm_b")?), ("index_cache", index_cache.ptr),
            ("q_fp8", w.q_fp8.buffer.ptr), ("head_weights", w.head_weights.buffer.ptr),
            ("scratch", w.scratch.buffer.ptr)]);
        let name = if bf16 { format!("glm_index_producer_bf16_{cap}") } else { format!("glm_index_producer_{cap}") };
        let scalars = if bf16 { vec![rows] } else { self.projection_scalars(rows, cap, "index") };
        self.run_on(rank, &name, &pointers, &scalars)
    }

    /// W_UV + o_proj of this rank's heads over `attn` into `delta` (a partial sum under a split).
    fn o_proj(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, cap: &str, rows: Scalar) -> Result<()> {
        if self.cfg.variant.ml4().is_some() {
            return self.ml4_core_o_proj(rank, w, layer, scalar_rows(rows)?, cap);
        }
        if layer.core.contains_key("o") || layer.attention_native.contains_key("o") {
            return self.core_o_proj(rank, w, layer, scalar_rows(rows)?, cap);
        }
        if layer.is_native() {
            return self.native_o_proj(rank, w, layer, scalar_rows(rows)?, cap);
        }
        let bf16 = layer.range("w_o").is_some();
        let mut o = vec![("attn", w.attn.buffer.ptr)];
        o.extend(weight(layer, "w_uv", cap)?);
        o.extend(weight(layer, "w_o", cap)?);
        o.extend([("out", w.delta.buffer.ptr), ("scratch", w.scratch.buffer.ptr)]);
        let name = if bf16 { format!("glm_o_bf16_{cap}") } else { format!("glm_o_{cap}") };
        let scalars = if bf16 { vec![rows] } else { self.projection_scalars(rows, cap, "mla") };
        self.run_on(rank, &Self::program(layer, &name), &o, &scalars)
    }

    /// Scalars of the programs over FP8 weights: `rows`, plus the prefill
    /// programs' `fp8_rows` (1: W8A8, 0: W8A16).
    pub(super) fn projection_scalars(&self, rows: Scalar, cap: &str, group: &'static str) -> Vec<Scalar> {
        if is_decode_cap(cap) {
            vec![rows]
        } else {
            vec![rows, Scalar::I32(i32::from(self.fp8_group(group)))]
        }
    }

    fn fp8_group(&self, group: &'static str) -> bool {
        self.fp8_prefill.requests(cuteafd_loader_plan::plan::fp8_prefill::Group::auto(group))
    }

    /// SwiGLU MLP (dense layers, or the shared expert) into `out`.
    fn ffn(&self, w: &Workspace<'_>, layer: &GlmLayer<'_>, intermediate: usize, cap: &str, out: *mut c_void,
        rows: Scalar) -> Result<()> {
        self.ffn_on(0, w, layer, intermediate, cap, out, rows)
    }

    /// [`Self::ffn`] on rank `rank`; a head-split layer runs its slice of the
    /// `intermediate` (a partial sum).
    #[allow(clippy::too_many_arguments)]
    fn ffn_on(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, intermediate: usize, cap: &str,
        out: *mut c_void, rows: Scalar) -> Result<()> {
        if layer.core.contains_key("gate") || layer.attention_native.contains_key("gate") {
            let rows = scalar_rows(rows)?;
            let out = cuteafd_ffi::CuteafdDeviceBuffer { ptr: out, bytes: rows * self.cfg.hidden * 2,
                device_id: self.exchange_device(rank)?, flags: 0 };
            return self.core_ffn(rank, w, layer, rows, out);
        }
        if layer.is_native() && layer.dense {
            let rows = scalar_rows(rows)?;
            let out = cuteafd_ffi::CuteafdDeviceBuffer { ptr: out, bytes: rows * self.cfg.hidden * 2,
                device_id: self.exchange_device(rank)?, flags: 0 };
            return self.native_ffn(rank, w, layer, rows, is_decode_cap(cap), out);
        }
        let intermediate = intermediate / if layer.split { 2 } else { 1 };
        let declared_w8a8 = layer.mlp_numerics == cuteafd_loader_placement::plan::checkpoint::ModuleNumerics::W8A8;
        if declared_w8a8 || (!is_decode_cap(cap) && self.fp8_group("ffn")
            && layer.range("w_gate_up_tscale").is_some()) {
            // ModelOpt per-tensor FP8: static W8A8 with the checkpoint's input and weight scales.
            let pointers = [("x", w.x.buffer.ptr), ("w_gate_up_fp8", layer.ptr("w_gate_up_fp8")?),
                ("w_gate_up_tscale", layer.ptr("w_gate_up_tscale")?), ("w_down_fp8", layer.ptr("w_down_fp8")?),
                ("w_down_tscale", layer.ptr("w_down_tscale")?), ("out", out), ("scratch", w.scratch.buffer.ptr)];
            return self.run_on(rank, &Self::program(layer, &format!("glm_ffn_i{intermediate}_pt_{cap}")), &pointers,
                &[rows]);
        }
        let mut pointers = vec![("x", w.x.buffer.ptr)];
        pointers.extend(weight(layer, "w_gate_up", cap)?);
        pointers.extend(weight(layer, "w_down", cap)?);
        pointers.extend([("out", out), ("scratch", w.scratch.buffer.ptr)]);
        if layer.range("w_gate_up").is_some() {
            // A checkpoint's BF16 shared expert on its own weights.
            return self.run_on(rank, &Self::program(layer, &format!("glm_ffn_i{intermediate}_bf16_{cap}")), &pointers,
                &[rows]);
        }
        self.run_on(rank, &Self::program(layer, &format!("glm_ffn_i{intermediate}_{cap}")), &pointers,
            &self.projection_scalars(rows, cap, "ffn"))
    }
}

/// The live row count a program scalar carries.
fn scalar_rows(rows: Scalar) -> Result<usize> {
    match rows { Scalar::I32(n) if n > 0 => Ok(n as usize), other => anyhow::bail!("row scalar {other:?}") }
}

impl<'a> GlmEngine<'a> {
    /// Rank `rank`'s device id.
    fn exchange_device(&self, rank: usize) -> Result<i32> {
        Ok(if rank == 0 { self.device } else { self.peer()?.device })
    }


}

/// GLM's per-unit hooks over the unchanged lane arithmetic. Unit `u` holds
/// workspace slot `u % waves` (rank 0's and rank 1's) and that slot's
/// exchange lane; its Spark waves go out on the prefill link, one return slot each.
struct UnitHooks<'h, 'a, 'l, B, A, P> {
    engine: &'h GlmEngine<'a>,
    workspaces: &'h [&'h Workspace<'a>],
    /// Rank 1's workspace per slot (borrowed once for the call).
    peers: &'h [Option<&'h Workspace<'a>>],
    layers: &'h [GlmLayer<'a>],
    counts: &'h [usize],
    begin: &'h B,
    attention: &'h A,
    post: &'h P,
    transport: &'h mut crate::shared::spark_waves::Waves<'l>,
    cap: &'static str,
    waves: usize,
    ranked: &'h [RankedTables<'h>],
    total: usize,
    owned_hops: Option<Vec<Vec<usize>>>,
    scoring: Option<crate::shared::probe::ScoringRows<'h>>,
}

enum UnitTicket {
    Spark(crate::shared::spark_waves::WaveTicket),
    Owned(layers::Ticket),
}

impl<B, A, P> crate::shared::prefill_pipeline::PrefillHooks for UnitHooks<'_, '_, '_, B, A, P>
where B: Fn(usize) -> Result<()>,
      A: Fn(usize, usize) -> Result<()>,
      P: Fn(usize, usize, bool) -> Result<()> {
    type Ticket = UnitTicket;
    fn route(&self, layer: usize) -> crate::shared::prefill_pipeline::FfnRoute {
        if self.layers[layer].dense || self.engine.local_layer(layer) {
            crate::shared::prefill_pipeline::FfnRoute::Local
        } else { crate::shared::prefill_pipeline::FfnRoute::Spark }
    }
    fn begin_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        if let Some(pair) = &self.engine.tp2 { pair.begin_unit(unit.slot, unit.index, self.counts[unit.index])?; }
        (self.begin)(unit.index)
    }
    fn attention(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        if let Some(hops) = &mut self.owned_hops {
            return self.engine.owned_unit_attention([self.workspaces[unit.slot], self.peers[unit.slot].context("owned peer")?],
                &self.ranked[unit.index], unit, layer, self.total, &mut hops[unit.index]);
        }
        self.engine.context_unit_turn(layer, unit.index)?;
        (self.attention)(layer, unit.index)
    }
    fn local_ffn(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        if self.owned_hops.is_some() {
            let work = [self.workspaces[unit.slot], self.peers[unit.slot].context("owned peer")?];
            let ticket = self.engine.owned_unit_begin(work, &self.ranked[unit.index], unit, layer, self.total, self.transport)?;
            return self.engine.owned_unit_finish(work, &self.ranked[unit.index], unit, layer, self.total, self.transport, ticket);
        }
        let slot = unit.index % self.waves;
        if self.engine.local_layer(layer) {
            self.engine.local_ffn(layer, slot, self.workspaces[slot], self.peers[slot], self.counts[unit.index], self.cap)?;
        }
        (self.post)(layer, unit.index, false)
    }
    fn send_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit)
        -> Result<UnitTicket> {
        if self.owned_hops.is_some() {
            return self.engine.owned_unit_begin([self.workspaces[unit.slot], self.peers[unit.slot].context("owned peer")?],
                &self.ranked[unit.index], unit, layer, self.total, self.transport).map(UnitTicket::Owned);
        }
        let w = self.workspaces[unit.index % self.waves];
        let rows = self.counts[unit.index];
        self.engine.moe_wave(w, layer, &self.layers[layer], rows, self.cap, self.transport, unit.reply_origins()?).map(UnitTicket::Spark)
    }
    fn land_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit,
        ticket: UnitTicket) -> Result<()> {
        let wave = match ticket {
            UnitTicket::Owned(ticket) => return self.engine.owned_unit_finish(
                [self.workspaces[unit.slot], self.peers[unit.slot].context("owned peer")?],
                &self.ranked[unit.index], unit, layer, self.total, self.transport, ticket),
            UnitTicket::Spark(wave) => wave,
        };
        let slot = wave.slot();
        self.transport.land(wave, self.engine.stream)?;
        // The reduce reads the return slot this wave just landed in; the slot
        // takes its next wave only after that reduce.
        let w = self.workspaces[unit.index % self.waves];
        // SAFETY: the wave landed on this stream and the unit owns these workspace views.
        unsafe { self.transport.reduce(slot, w.shared.buffer.ptr.cast(), w.delta.buffer.ptr.cast(),
            self.counts[unit.index], self.engine.stream)?; }
        (self.post)(layer, unit.index, true)
    }
    fn end_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        if let Some(hops) = &mut self.owned_hops {
            self.engine.owned_unit_exit([self.workspaces[unit.slot], self.peers[unit.slot].context("owned peer")?],
                &self.ranked[unit.index], unit, self.total, &mut hops[unit.index])?;
        }
        // Drains (diagnostics only) and compares this unit's routes before its slot is reused.
        if let Some(pair) = &self.engine.tp2 { pair.finish_unit(unit.slot, unit.index)?; }
        if let Some(scoring) = self.scoring.filter(|_| self.layers.len() == self.engine.cfg.layers) {
            self.engine.record_head(self.workspaces[unit.slot], unit.rows.len(), unit.rows.start, scoring)?;
        }
        Ok(())
    }
    fn commit_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> { Ok(()) }
}


/// The expert request of `t` staged rows: expert ids (U32) and gate
/// weights (F32) `[t, topk]`, then the FP8 wire rows, as `moe_stage` lays
/// them out in the pinned router staging.
#[allow(clippy::too_many_arguments)]
fn expert_request(staged: &[u8], index: usize, t: usize, h: usize, topk: usize, decode: bool,
    bf16: bool) -> Result<ExpertProtocolV2Request> {
    let layout = crate::shared::experts::staging::RouteStaging::new(t, topk,
        if bf16 { h * 2 } else { h + h / 32 })?;
    let routes = layout.routes(staged)?;
    let mut wire = vec![0u8; layout.wire_bytes];
    copy_parallel(&mut wire, layout.wire(staged)?);
    expert_request_parts(routes, wire.into(), index, t, h, topk, decode, bf16)
}

/// The expert request of `t` rows from its route entries and wire rows
/// (`wire` is shared, e.g. a view of a wave slot's pinned staging).
#[allow(clippy::too_many_arguments)]
fn expert_request_parts(routes: Vec<cuteafd_transport::ExpertProtocolV2RouteEntry>, wire: bytes::Bytes,
    index: usize, t: usize, h: usize, topk: usize, decode: bool, bf16: bool) -> Result<ExpertProtocolV2Request> {
    let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
    let mut request = ExpertProtocolV2Request::new_bytes(index as u64 + 1, 17, index as u32, h as u32,
        if bf16 { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 },
        (0..t as u32).map(|row| ExpertProtocolV2RowDescriptor {
            row_id: u64::from(row), source_kind: kind, source_request_id: 1,
            token_position: u64::from(row), route_offset: row * topk as u32, route_count: topk as u32,
        }).collect(),
        routes, wire)?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

/// A weight's program pointers: the checkpoint's BF16 operand when the layer holds one (the
/// BF16 programs), else its E4M3 copy and FP32 scales (prefill programs read `w_qkv_a`'s
/// per-row scales, K-block major).
fn weight(layer: &GlmLayer<'_>, name: &'static str, cap: &str) -> Result<Vec<(&'static str, *mut c_void)>> {
    if layer.range(name).is_some() {
        return Ok(vec![(name, layer.ptr(name)?)]);
    }
    let (fp8, scale, kscale) = super::weights::fp8_operand_names(name);
    let scale = if !is_decode_cap(cap) && !kscale.is_empty() { kscale } else { scale };
    Ok(vec![(fp8, layer.ptr(fp8)?), (scale, layer.ptr(scale)?)])
}

#[derive(Debug, PartialEq, Eq)]
enum PrefillLogitsPlan {
    None,
    Device { lane: usize, rows: usize },
    Host(Vec<usize>),
}

fn prefill_logits_plan(counts: &[usize], wanted: usize) -> Result<PrefillLogitsPlan> {
    ensure!(!counts.is_empty() && counts.iter().all(|&rows| rows > 0), "empty prefill lanes");
    let total: usize = counts.iter().sum();
    ensure!(wanted <= total, "prefill logits exceed lane rows");
    if wanted == 0 { return Ok(PrefillLogitsPlan::None); }
    let lane = counts.len() - 1;
    if wanted <= counts[lane] { return Ok(PrefillLogitsPlan::Device { lane, rows: wanted }); }
    let mut first = 0;
    Ok(PrefillLogitsPlan::Host(counts.iter().map(|&rows| {
        let count = (first + rows).saturating_sub((total - wanted).max(first));
        first += rows;
        count
    }).collect()))
}

#[cfg(test)]
mod long_graph_tests {
    use super::*;

    #[test]
    fn native_expert_request_preserves_fp8_rows_and_bf16_response_contract() -> Result<()> {
        for rows in [1, 8, 64, 65] {
            let (hidden, topk) = (128, 2);
            let routes = rows * topk;
            let mut staged = Vec::new();
            for id in 0..routes { staged.extend_from_slice(&((id % 256) as u32).to_le_bytes()); }
            for _ in 0..routes { staged.extend_from_slice(&0.5f32.to_le_bytes()); }
            let wire = vec![0x3c; rows * (hidden + hidden / 32)];
            staged.extend_from_slice(&wire);
            let request = expert_request(&staged, 3, rows, hidden, topk, false, false)?;
            assert_eq!(request.header.hidden_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32);
            assert_eq!(request.header.flags, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16);
            assert_eq!(request.hidden_payload.as_ref(), wire.as_slice());
            assert_eq!(request.routes.len(), routes);
            assert!(expert_request(&staged[..staged.len() - 1], 3, rows, hidden, topk,
                false, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn prefill_last_lane_logits_stay_on_device_for_every_executor() {
        for counts in [vec![4096], vec![4096, 1024], vec![4096, 4096, 17]] {
            let lane = counts.len() - 1;
            for rows in [1, counts[lane]] {
                assert_eq!(prefill_logits_plan(&counts, rows).unwrap(), PrefillLogitsPlan::Device { lane, rows });
            }
            assert_eq!(prefill_logits_plan(&counts, 0).unwrap(), PrefillLogitsPlan::None);
            if lane > 0 {
                let mut expected = vec![0; counts.len()];
                expected[lane - 1] = 1;
                expected[lane] = counts[lane];
                assert_eq!(prefill_logits_plan(&counts, counts[lane] + 1).unwrap(), PrefillLogitsPlan::Host(expected));
                assert_eq!(prefill_logits_plan(&counts, counts.iter().sum()).unwrap(), PrefillLogitsPlan::Host(counts.clone()));
            }
            assert!(prefill_logits_plan(&counts, counts.iter().sum::<usize>() + 1).is_err());
        }
        assert!(prefill_logits_plan(&[], 0).is_err());
        assert!(prefill_logits_plan(&[4096, 0], 1).is_err());
    }


    #[test]
    fn stored_and_loaded_records_must_match() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8RopeI8, I4, I8};
        let records = [Fp8, Bf16, I8, I8RopeI8, I4, I4RopeI8];
        for stored in records {
            for loaded in records {
                let result = super::check_record(stored, loaded);
                assert_eq!(result.is_ok(), stored == loaded, "{stored} {loaded}");
                if let Err(error) = result {
                    assert_eq!(error.to_string(), format!("the GLM engine stores {stored} latent records, \
                        but its loaded programs use {loaded}"));
                }
            }
        }
    }

    /// The native prefill kernel reads FP8 records only. Its one call is FP8-only, and every
    /// other record takes the next branch, which runs the exports. Heads, layers, split context,
    /// packed segments and replay all get their prefill reader there. ML4 only runs exports.
    #[test]
    fn only_fp8_records_reach_the_native_prefill() {
        let source = include_str!("engine.rs");
        let source = &source[..source.find("\n    fn stored_and_loaded_records_must_match").unwrap()];
        let calls: Vec<_> = source.match_indices("self.library.glm_mla_prefill(").map(|(at, _)| at).collect();
        let body = source.find("\n    fn attention_over(").unwrap();
        assert!(matches!(calls[..], [call] if call > body));
        let guard = body + source[body..calls[0]].rfind(
            "if !tables.decode && self.cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8 {").unwrap();
        assert_eq!(source[guard..calls[0]].matches("} else {").count(), 0);
        let rest = &source[calls[0]..];
        assert!(rest.find("} else {").unwrap() < rest.find("glm_sparse_mla_{mode}_{cap}").unwrap());
        assert!(rest.find("glm_sparse_mla_{mode}_{cap}").unwrap() < rest.find("self.o_proj(").unwrap());
        for other in [include_str!("engine/context.rs"), include_str!("engine/layers.rs"), include_str!("engine/packing.rs"),
            include_str!("engine/local_graph.rs"), include_str!("engine/tp2.rs"), include_str!("engine/native_dense.rs")] {
            assert!(!other.contains("glm_mla_prefill("));
        }
    }

    #[test]
    fn scratch_page_records_stay_within_allocated_pool_tail() {
        let pages = 22_018;
        let width = 1_048_576 / PAGE_ROWS;
        let mut tables = StepTables { segments: Vec::new(), decode: true, spec: false, positions: vec![200_000; 3],
            slots: vec![123 * PAGE_ROWS as i64; 3], page_table: vec![123; 3 * width],
            table_width: width, table_stride: width, cache_lengths: vec![200_001; 3],
            lengths: vec![2048; 3], exchange_rows: 3 };
        tables.pad_rows(pages, 4);
        let slot = tables.slots[3] as usize;
        assert_eq!(slot, pages * PAGE_ROWS);
        assert!((slot + 1) * RECORD_BYTES <= (pages + 1) * RECORD_PAGE_BYTES);
        assert!((slot + 1) * 132 <= (pages + 1) * INDEX_PAGE_BYTES);
        assert_eq!(INDEX_PAGE_BYTES, PAGE_ROWS * 132);
    }
}

/// RAII scope guard that activates a per-rank owner-backed 16-byte `DecodeStepHeader`
/// device reference for zero-waste bucketed decode graph capture and restores the prior
/// value on drop.
pub(super) struct LiveRowsScope<'b, 'a> {
    engine: &'b GlmEngine<'a>,
    rank: usize,
    previous: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,
}

impl Drop for LiveRowsScope<'_, '_> {
    fn drop(&mut self) {
        self.engine.active_step_header[self.rank].set(self.previous);
    }
}

/// Pure launch-level capabilities for evaluating GLM 5.3 / Mistral Large 4 zero-waste
/// `*d_live_rows` bucketed decode admission without touching CUDA.
#[derive(Debug, Clone)]
struct GlmLiveDecodeCaps {
    missing_live_decode_abi: Vec<&'static str>,
    is_ml4: bool,
    ranks: usize,
    decode_rows: usize,
    dense_intermediate: usize,
    moe_intermediate: usize,
    context_split: bool,
    context_partials: Vec<String>,
    needs_fp8_expert_input: bool,
}

/// Per-layer pure descriptor for evaluating GLM 5.3 / Mistral Large 4 `*_live` decode requirements.
#[derive(Debug, Clone)]
struct GlmLayerLiveSpec {
    dense: bool,
    full_indexer: bool,
    rope: bool,
    owns_kv: bool,
    split: bool,
    attention_split: bool,
    w8a8_mlp: bool,
    core_qa: bool,
    core_qb: bool,
    core_kva: bool,
    core_index_q: bool,
    core_o: bool,
    core_gate: bool,
    core_gate_inter: Option<usize>,
    core_split_o: bool,
    core_split_down: bool,
    bf16_q_b: bool,
    bf16_iq: bool,
    bf16_o: bool,
    bf16_gate_up: bool,
}

impl GlmLayerLiveSpec {
    fn from_layer(layer: &GlmLayer<'_>, rope: bool, owns_kv: bool) -> Self {
        let core_gate = layer.core.contains_key("gate") || layer.attention_native.contains_key("gate");
        let core_gate_inter = layer.core.get("gate").map(|w| w.shape[0])
            .or_else(|| layer.attention_native.get("gate").map(|w| w.layout.shape[0]));
        Self {
            dense: layer.dense,
            full_indexer: layer.full_indexer,
            rope,
            owns_kv,
            split: layer.split,
            attention_split: layer.attention_split,
            w8a8_mlp: layer.mlp_numerics == cuteafd_loader_placement::plan::checkpoint::ModuleNumerics::W8A8,
            core_qa: layer.core.contains_key("q_a") || layer.attention_native.contains_key("q_a"),
            core_qb: layer.core.contains_key("q_b") || layer.attention_native.contains_key("q_b"),
            core_kva: layer.core.contains_key("kv_a") || layer.attention_native.contains_key("kv_a"),
            core_index_q: layer.core.contains_key("index_q"),
            core_o: layer.core.contains_key("o") || layer.attention_native.contains_key("o"),
            core_gate,
            core_gate_inter,
            core_split_o: GlmEngine::core_split(layer, "o"),
            core_split_down: GlmEngine::core_split(layer, "down"),
            bf16_q_b: layer.range("w_q_b").is_some(),
            bf16_iq: layer.range("w_iq").is_some(),
            bf16_o: layer.range("w_o").is_some(),
            bf16_gate_up: layer.range("w_gate_up").is_some(),
        }
    }
}

/// Native `libcuteafd_native.so` `*_live` ABI symbols required inside bucketed decode graphs
/// for GLM 5.3 and Mistral Large 4.
///
/// Note: LM head, ML4 logit softcap, greedy selection, drafter taps (`ExactRowOutsideGraph`),
/// `Whole` routed FFN, `Pair::enqueue` (`tp2_rank_local`), and 2-GPU/tapped/tail Spark reductions
/// run outside bucketed capture at exact `live_rows`. On single-GPU non-tapped layers
/// (`local_graph.rs`), row-independent Spark `ReplyReduction::launch` is captured in `sub = 0` at
/// `graph_rows <= reduction.capacity()` (padded rows in `w.delta` are ignored by the
/// `*d_live_rows`-guarded `input_norm` that follows, and `waves.consumed` stays outside capture).
/// None of `vocab_head_rows`, `logits_greedy_f32`, or `rtx_tp2_partial` is required inside
/// bucketed graphs.
fn glm5_live_decode_abi_requirements(
    is_ml4: bool,
    has_moe: bool,
    ranks: usize,
    has_core_split: bool,
    has_tp2: bool,
    device_live_embed_gather: bool,
) -> LiveDecodeAbiRequirements {
    LiveDecodeAbiRequirements {
        router_select: has_moe && !is_ml4,
        router_select_softmax: has_moe && is_ml4,
        embed_gather_bf16: ranks == 1 && device_live_embed_gather,
        rtx_tp2_sum: has_tp2,
        load_narrow_f32_bf16: ranks > 1 && has_core_split,
        bf16_f32_add: ranks > 1 && has_core_split,
        ..Default::default()
    }
}

fn collect_glm_layer_live_decode_requirements(
    layer: &GlmLayerLiveSpec,
    caps: &GlmLiveDecodeCaps,
    ineligible: &mut std::collections::BTreeSet<String>,
    required: &mut std::collections::BTreeSet<String>,
) {
    let ffn_prefix = if layer.split { "glm2" } else { "glm" };
    let caps_list: &[&str] = if caps.decode_rows > DECODE_ROWS { &["m64", "m128"] } else { &["m64"] };
    if caps.is_ml4 {
        let tag = if layer.rope { "" } else { "_nope" };
        let attn_family = if layer.attention_split { "ml42" } else { "ml4" };
        // ML4 attention (`ml4_attention_over` / `ml4_core_producer` / `ml4_core_o_proj`) has
        // no non-core attention producer: `q_b` and `o` are always dispatched through
        // `core_linear`, and latent-owning layers (`owns_kv`) require staged `kv_a` +
        // `ml4_rank_pack`. Fail closed at admission if any required staged projection is absent.
        if !layer.core_qb {
            ineligible.insert(
                "ML4 layer without core/attention_native q_b has no bucketed live attention producer"
                    .to_string(),
            );
        }
        if layer.owns_kv && !layer.core_kva {
            ineligible.insert(
                "ML4 latent-owning layer without core/attention_native kv_a has no bucketed live attention producer"
                    .to_string(),
            );
        }
        if !layer.core_o {
            ineligible.insert(
                "ML4 layer without core/attention_native o has no bucketed live o_proj".to_string(),
            );
        }
        for &cap in caps_list {
            required.insert(format!("{attn_family}_query_scale{tag}_{cap}_live"));
            required.insert(format!("{attn_family}_absorb{tag}_{cap}_live"));
            if layer.core_kva {
                required.insert(format!("ml4_rank_pack{tag}_{cap}_live"));
            }
            if layer.full_indexer {
                required.insert(format!("ml4_index_layer_norm_{cap}_live"));
                if !layer.core_index_q {
                    required.insert(format!("ml4_index_q_{cap}_live"));
                }
                required.insert(format!("ml4_index_query_scale_{cap}_live"));
                required.insert("ml4_index_kw_live".to_string());
                required.insert(format!("ml4_index_post{tag}_{cap}_live"));
                if !caps.context_split {
                    required.insert(format!("ml4_index_topk_decode_{cap}_live"));
                }
            }
            if !caps.context_split {
                required.insert(format!("{attn_family}_sparse_mla{tag}_decode_{cap}_live"));
            }
            required.insert(format!("{attn_family}_values_{cap}_live"));
        }
    } else {
        let attn_prefix = if layer.attention_split { "glm2" } else { "glm" };
        for &cap in caps_list {
            if layer.core_qa {
                required.insert(format!("{attn_prefix}_stage_rank_pack_{cap}_live"));
                required.insert(format!("{attn_prefix}_stage_absorb_bf16_{cap}_live"));
                required.insert(format!("{attn_prefix}_stage_query_rope_{cap}_live"));
            } else if layer.bf16_q_b {
                required.insert(format!("{attn_prefix}_producer_bf16_{cap}_live"));
            } else {
                required.insert(format!("{attn_prefix}_producer_{cap}_live"));
            }
            if layer.full_indexer {
                if layer.bf16_iq {
                    required.insert(format!("glm_index_producer_bf16_{cap}_live"));
                } else {
                    required.insert(format!("glm_index_producer_{cap}_live"));
                }
                if !caps.context_split {
                    required.insert(format!("glm_index_topk_decode_{cap}_live"));
                }
            }
            if !caps.context_split {
                required.insert(format!("{attn_prefix}_sparse_mla_decode_{cap}_live"));
            }
            if layer.core_o {
                required.insert(format!("{attn_prefix}_stage_values_bf16_{cap}_live"));
            } else if layer.bf16_o {
                required.insert(format!("{attn_prefix}_o_bf16_{cap}_live"));
            } else {
                required.insert(format!("{attn_prefix}_o_{cap}_live"));
            }
        }
    }

    // Shared FFN dispatch (`ffn_on`): staged `core_ffn` (`ml4_swiglu_i*` / `glm[2]_stage_swiglu_i*`),
    // ModelOpt static W8A8 per-tensor FFN (ineligible: no `*_live` dispatcher), or fused
    // `glm[2]_ffn_i*[_bf16]_m64` (plus `_m128` at `DECODE_ROWS > 64`).
    if layer.core_gate {
        let intermediate = layer.core_gate_inter.unwrap_or_else(|| {
            (if layer.dense { caps.dense_intermediate } else { caps.moe_intermediate })
                / if layer.split { 2 } else { 1 }
        });
        if caps.is_ml4 {
            required.insert(format!("ml4_swiglu_i{intermediate}_live"));
        } else {
            required.insert(format!("{ffn_prefix}_stage_swiglu_i{intermediate}_live"));
        }
    } else if layer.w8a8_mlp {
        ineligible.insert(
            "W8A8 per-tensor dense FFN (glm_ffn_*_pt_m64) has no *_live dispatcher".to_string(),
        );
    } else {
        let inter = if layer.dense { caps.dense_intermediate } else { caps.moe_intermediate }
            / if layer.split { 2 } else { 1 };
        for &cap in caps_list {
            if layer.bf16_gate_up {
                required.insert(format!("{ffn_prefix}_ffn_i{inter}_bf16_{cap}_live"));
            } else {
                required.insert(format!("{ffn_prefix}_ffn_i{inter}_{cap}_live"));
            }
        }
    }
}

/// Matches only exact-row base programs from `CoreCharges::programs` at startup.
/// Optional `*_live` twins stay excluded until bucket admission (`set_decode_graph_buckets`)
/// so `--decode-graph-buckets off` never loads them and `Auto` falls back on load failures.
fn admission_base_program(admitted: &[String], name: &str) -> bool {
    !name.ends_with("_live") && admitted.iter().any(|n| n == name)
}

/// Startup base-program filter for `CoordinatorPrograms`: excludes optional `*_live` twins
/// so they are validated and loaded per-rank only during bucket admission.
fn startup_base_program(
    selected: cuteafd_core::coordinator_programs::CoordinatorPrograms<'_>,
    name: &str,
) -> bool {
    !name.ends_with("_live") && selected.contains(name)
}

/// Initializes this step's TP2 route diagnostics before deciding whether the step uses
/// zero-waste bucketed decode graphs (`bucketed == true`, padded to `bucket`) or exact-row
/// unpadded execution (`bucketed == false`, `bucket == live_rows`).
///
/// Running `begin_checks` first guarantees that an interval-triggered diagnostic step
/// (without `force_route_check`) chooses exact-row unpadded execution, matching `replay_on`.
#[allow(clippy::too_many_arguments)]
fn prepare_decode_step_row_policy(
    eligible: bool,
    graphs_ready: bool,
    decode_buckets_active: bool,
    force_route_check: bool,
    live_rows: usize,
    max_rows: usize,
    begin_checks: impl FnOnce(usize, bool) -> Result<bool>,
) -> Result<(bool, usize)> {
    let checking = begin_checks(live_rows, force_route_check)?;
    let graphed = eligible && graphs_ready && !force_route_check && !checking;
    let bucketed = graphed && decode_buckets_active;
    let bucket = if bucketed {
        zero_waste_row_bucket(live_rows, max_rows)
    } else {
        live_rows
    };
    Ok((bucketed, bucket))
}

/// Verifies that `live_name` (`{base_name}_live`) exists in `programs` on the current device
/// and satisfies its exact-row base program's ABI plus trailing `live_rows_ptr`
/// (`validate_live_twin`): matching export name, base pointers in order + trailing
/// `"live_rows_ptr"`, scalar kinds, capacity rows, scratch operands/bytes, and geometry +
/// `"live_rows": true`. Returns the validated pointer names for loading.
fn validate_glm_live_program_spec(
    programs: &Programs<'_>,
    live_name: &str,
    rank: usize,
) -> std::result::Result<Vec<String>, String> {
    let Some(base_name) = live_name.strip_suffix("_live") else {
        return Err(format!("{live_name} (not a *_live program name)"));
    };
    let live_spec = match programs.spec_optional(live_name) {
        Ok(Some(spec)) => spec,
        Ok(None) => return Err(live_name.to_owned()),
        Err(err) => return Err(format!("{live_name} (rank {rank}: {err:#})")),
    };
    let base_spec = match programs.spec(base_name) {
        Ok(spec) => spec,
        Err(err) => return Err(format!("{live_name} (rank {rank}: missing base {base_name}: {err:#})")),
    };
    cuteafd_ffi::validate_live_twin(base_spec, live_spec, &[])
        .map_err(|err| format!("{live_name} (rank {rank}: ABI mismatch: {err:#})"))?;
    Ok(live_spec.pointers.clone())
}

/// Validates and loads `live_name` (`{base_name}_live`) on every participating rank `0..ranks`
/// before bucketed decode graphs activate.
///
/// Running both manifest/ABI validation (`validate_glm_live_program_spec`, which queries the
/// rank's current device for card-specific SM specs) and CUDA module loading
/// (`load_on_current_device`, i.e., `Programs::program`) inside `on_rank` guarantees that:
/// - `DecodeGraphBuckets::Off` never loads optional `*_live` twins;
/// - any missing export, record-ABI error, ABI mismatch, device-switch failure, or per-rank
///   CUDA load failure is reported through [`LiveDecodeRequirements`] so `Auto` falls back
///   cleanly and `On` fails closed with per-rank diagnostics;
/// - `replay_on` never encounters an unloaded live export during segment capture.
fn probe_and_load_glm_live_program<F, L>(
    programs: &Programs<'_>,
    live_name: &str,
    ranks: usize,
    mut on_rank: F,
    mut load_on_current_device: L,
) -> std::result::Result<(), String>
where
    F: FnMut(usize, &mut dyn FnMut() -> std::result::Result<(), String>) -> Result<std::result::Result<(), String>>,
    L: FnMut(&Programs<'_>, &str, &[&str]) -> Result<()>,
{
    let rank_count = ranks.max(1);
    for rank in 0..rank_count {
        let rank_result = on_rank(rank, &mut || {
            let pointers = validate_glm_live_program_spec(programs, live_name, rank)?;
            let pointer_names: Vec<&str> = pointers.iter().map(String::as_str).collect();
            load_on_current_device(programs, live_name, &pointer_names)
                .map_err(|err| format!("{live_name} (rank {rank} load failed: {err:#})"))
        });
        match rank_result {
            Ok(Ok(())) => {}
            Ok(Err(reason)) => return Err(reason),
            Err(err) => {
                return Err(format!(
                    "{live_name} (rank {rank} device switch failed: {err:#})"
                ));
            }
        }
    }
    Ok(())
}

/// Validates and loads typed `CorePrograms` `*_live` handles (Trellis, FP8 decode, BF16)
/// on every participating rank during bucket admission. Any missing export, ABI mismatch,
/// CUDA load error, or device-switch error is returned via [`LiveDecodeRequirements::missing`]
/// so `Auto` falls back cleanly and `On` fails closed with per-rank diagnostics.
fn bind_core_programs_live_per_rank<'a, F>(
    core_programs: &mut [Option<super::core_runtime::CorePrograms<'a>>],
    programs: &'a Programs<'a>,
    decode_rows: usize,
    mut on_rank: F,
) -> Vec<LiveDecodeRequirements>
where
    F: FnMut(usize, &mut dyn FnMut() -> LiveDecodeRequirements) -> Result<LiveDecodeRequirements>,
{
    let mut out = Vec::new();
    for (rank, slot) in core_programs.iter_mut().enumerate() {
        let Some(core) = slot.as_mut() else { continue; };
        match on_rank(rank, &mut || core.bind_live_decode(programs, rank, decode_rows)) {
            Ok(req) => out.push(req),
            Err(err) => out.push(LiveDecodeRequirements::checked(
                Vec::new(),
                vec![format!("core_programs (rank {rank} device switch failed: {err:#})")],
            )),
        }
    }
    out
}

fn glm_live_decode_precheck(layer_execution: bool, exlr8_native: bool) -> Option<LiveDecodeRequirements> {
    if layer_execution {
        return Some(LiveDecodeRequirements::ineligible(
            "requires rank-local decode graphs (not per-layer execution)",
        ));
    }
    if exlr8_native {
        return Some(LiveDecodeRequirements::ineligible(
            "not yet enabled for EXLR8 native checkpoints",
        ));
    }
    None
}

fn evaluate_glm_live_decode_requirements(
    caps: &GlmLiveDecodeCaps,
    layers: &[GlmLayerLiveSpec],
    mut check_program: impl FnMut(&str) -> std::result::Result<(), String>,
    bind_core_live: impl FnOnce() -> Vec<LiveDecodeRequirements>,
) -> LiveDecodeRequirements {
    let mut missing_set = std::collections::BTreeSet::new();
    let mut ineligible = std::collections::BTreeSet::new();
    for sym in &caps.missing_live_decode_abi {
        missing_set.insert(format!("libcuteafd_native.so:{sym}"));
    }
    let prefix = if caps.is_ml4 { "ml4" } else { "glm" };
    let caps_list: &[&str] = if caps.decode_rows > DECODE_ROWS { &["m64", "m128"] } else { &["m64"] };
    let mut required = std::collections::BTreeSet::new();
    required.insert(format!("{prefix}_norm_live"));
    if layers.iter().any(|l| !l.dense) {
        required.insert(format!("{prefix}_router_scores_live"));
        if caps.decode_rows > DECODE_ROWS {
            required.insert(format!("{prefix}_router_scores_m128_live"));
        }
        if caps.needs_fp8_expert_input {
            required.insert(format!("{prefix}_expert_input_quant_live"));
        }
    }
    if !caps.is_ml4
        && caps.ranks > 1
        && layers.iter().any(|l| !l.core_split_o || (l.dense && !l.core_split_down))
    {
        required.insert("glm_norm_head_split_live".to_string());
    }
    if caps.context_split {
        for &cap in caps_list {
            required.insert(format!("{prefix}_scored_index_topk_decode_{cap}_live"));
        }
        required.insert(format!("{prefix}_dsa_candidate_merge_live"));
        required.insert(format!("{prefix}_lse_combine2_live"));
        for partial in &caps.context_partials {
            required.insert(format!("{partial}_live"));
        }
    }
    for layer in layers {
        collect_glm_layer_live_decode_requirements(layer, caps, &mut ineligible, &mut required);
    }
    if ineligible.is_empty() {
        for core_req in bind_core_live() {
            ineligible.extend(core_req.ineligible);
            missing_set.extend(core_req.missing);
        }
    }
    if ineligible.is_empty() {
        for name in required {
            if let Err(reason) = check_program(&name) {
                missing_set.insert(reason);
            }
        }
    }
    LiveDecodeRequirements::checked(
        ineligible.into_iter().collect(),
        missing_set.into_iter().collect(),
    )
}

impl Drop for GlmEngine<'_> {
    fn drop(&mut self) {
        if self.tp2.is_some() || self.layer_execution.is_some() || self.core_admission.is_some()
            || (!self.native_experts.is_empty() && self.peer.is_some())
            || self.drafter.as_ref().is_some_and(|drafter| drafter.is_remote() || drafter.is_tp2())
            || self.prefill_link.borrow().is_some() {
            crate::shared::decode_graph::fatal_drain(self.retire_tp2(), "GLM peer engine retirement");
            if let Ok(mut slot) = self.prefill_link.try_borrow_mut() {
                if let Some(link) = slot.take() {
                    crate::shared::decode_graph::fatal_drain(
                        self.on(0, || { drop(link); Ok(()) }), "GLM prefill link drop");
                }
            }
        }
        if self.graphs.borrow().len() > 0 || self.peer.as_ref().is_some_and(|peer| peer.graphs.borrow().len() > 0) {
            crate::shared::decode_graph::fatal_drain(self.synchronize(), "GLM graph retirement");
        }
        if !self.native_experts.is_empty() || self.expert_usage.is_some() || self.bms.is_some() {
            // SAFETY: native shared execution, workspace and BMS owners remain live until this drain.
            crate::shared::decode_graph::fatal_drain(unsafe {
                self.library.cuda_stream_synchronize(self.stream)
            }, "GLM EXLR8 engine retirement");
        }
    }
}

#[cfg(test)]
mod native_decode_order_tests {
    use super::slot;
    use crate::shared::peer_split::{DIRECT, order::{self, host::{check_host, HostSchedule}}};

    // The ordinary head/context decode's main exchange, including the seven
    // onboard layers from the failing native warm-up. Capture can synchronize
    // the already-queued peer stream before it launches the new segment.
    fn schedule(native: bool, local_end: usize, old_order: bool, sync_at: Option<usize>) -> HostSchedule {
        let mut s = HostSchedule::default();
        let meet = |s: &mut HostSchedule, rank, layer| {
            s.push(rank, "main", slot(layer, true, 0), format!("rank{rank} shared push L{layer}"));
            s.wait(rank, "main", slot(layer, true, 0), format!("rank{rank} shared wait L{layer}"));
        };
        let peer = |s: &mut HostSchedule, layer| {
            if sync_at.is_none() || sync_at == Some(layer) {
                s.sync(1, format!("instantiate peer L{layer}"));
            }
            s.wait(1, "main", if layer == 0 { DIRECT } else { slot(layer - 1, true, 0) },
                format!("rank1 previous wait L{layer}"));
            s.push(1, "main", slot(layer, false, 0), format!("rank1 attention push L{layer}"));
            s.wait(1, "main", slot(layer, false, 0), format!("rank1 attention wait L{layer}"));
            if native && layer >= 3 { meet(s, 1, layer); }
            if layer < 3 || (!native && layer >= local_end) {
                s.push(1, "main", slot(layer, true, 0), format!("rank1 output push L{layer}"));
            }
            if native && layer == 77 && layer >= local_end {
                s.wait(1, "main", slot(layer, true, 0), "rank1 terminal wait");
            }
        };
        for layer in 0..=78 {
            s.sync(0, format!("instantiate rank0 L{layer}"));
            if layer == 0 { s.push(0, "main", DIRECT, "embedding"); }
            else {
                if layer > local_end && (native || layer < 78) {
                    s.push(0, "main", slot(layer - 1, true, 0), format!("rank0 routed push L{}", layer - 1));
                }
                if !native || layer <= local_end {
                    s.wait(0, "main", slot(layer - 1, true, 0), format!("rank0 previous wait L{layer}"));
                }
            }
            if layer == 78 { break; }
            s.push(0, "main", slot(layer, false, 0), format!("rank0 attention push L{layer}"));
            s.wait(0, "main", slot(layer, false, 0), format!("rank0 attention wait L{layer}"));
            if layer < 3 { s.push(0, "main", slot(layer, true, 0), format!("rank0 dense push L{layer}")); }
            if layer == 0 { peer(&mut s, 0); }
            if (3..local_end).contains(&layer) {
                if native { meet(&mut s, 0, layer); }
                for rank in 0..2 { s.push(rank, "main", slot(layer, true, 0), format!("rank{rank} local push L{layer}")); }
                if layer == 77 { s.wait(1, "main", slot(layer, true, 0), "rank1 local terminal wait"); }
            }
            let remote = layer >= local_end;
            let deferred = native && remote && !old_order;
            if !deferred && layer < 77 { peer(&mut s, layer + 1); }
            if native && remote { meet(&mut s, 0, layer); }
            if deferred && layer < 77 { peer(&mut s, layer + 1); }
        }
        s
    }

    #[test]
    fn native_shared_meet_precedes_next_peer_instantiation() {
        // The real watchdog was rank1 L51's meet while instantiating peer L52.
        let old = schedule(true, 10, true, Some(52));
        order::check(&old.streams()).unwrap();
        let failure = check_host(&old).unwrap_err();
        assert_eq!(failure.sync, "instantiate peer L52");
        assert_eq!(failure.blocked[1].as_deref(), Some("rank1 shared wait L51"));
        let fixed = schedule(true, 10, false, Some(52));
        assert_eq!(old.streams().streams, fixed.streams().streams, "only host issue order changes");
        check_host(&fixed).unwrap();
        for local_end in [3, 4, 10, 77, 78] {
            for native in [false, true] {
                let one = schedule(native, local_end, false, None);
                check_host(&one).unwrap();
                let mut repeated = one.clone();
                repeated.ops.extend(one.ops);
                check_host(&repeated).unwrap();
            }
        }
        // Bind the modeled seam to local_graph.rs: Rank 1's next-layer staging always runs
        // after Rank 0's Spark exchange completion so no peer wait is unmatched.
        let local = include_str!("engine/local_graph.rs");
        let exchange = local.find("self.moe_exchange(").unwrap();
        let skip = local.find("self.moe_skip(").unwrap();
        let stage_next = local.find("self.local_stage_rank1_attention(index + 1,").unwrap();
        assert!(skip < stage_next && exchange < stage_next);
    }
}

#[cfg(test)]
mod prefill_unit_tests {
    #[test]
    fn streamed_scoring_keeps_serving_cuts_and_consumes_before_slot_reuse() {
        let source = include_str!("engine.rs");
        let pass = source.split("fn prefill_step_with(").nth(1).unwrap()
            .split("pub fn verify(").next().unwrap();
        assert!(pass.contains("let cuts = if scoring.is_some()"));
        assert!(pass.contains("prefill_units(t, depth.unit_rows, depth.waves, MIN_LANE_ROWS)"));
        assert!(pass.contains("let head_rows = if scoring.is_some() { 0 } else { logit_rows }"));
        let end = source.split("fn end_unit(").nth(1).unwrap().split("fn commit_unit(").next().unwrap();
        assert!(end.find("owned_unit_exit").unwrap() < end.find("record_head").unwrap());
        assert!(end.contains("unit.rows.len(), unit.rows.start, scoring"));
        let head = source.split("fn record_head(").nth(1).unwrap()
            .split("pub fn verify_scoring_media(").next().unwrap();
        assert!(head.contains("capacity.min(DECODE_ROWS)"));
        assert!(head.find("self.launch_head(").unwrap() < head.find("scoring.record(").unwrap());
        assert!(!head.contains("Vec::"));
        let serve = include_str!("serve.rs");
        assert!(serve.contains("probe::validate_scoring(&job.probe, true)"));
        assert!(serve.contains("let prefill_rows = engine.prefill_capacity();"));
        assert!(serve.contains("engine.prefill_streamed_scoring("));
    }

    #[test]
    fn scoring_head_tiles_cover_recycled_unit_positions_once() {
        use crate::shared::prefill_pipeline::prefill_units;
        for total in [1, 63, 64, 65, 511, 512, 4096, 8192, 12417] {
            let cuts = prefill_units(total, 4096, 3, super::MIN_LANE_ROWS).unwrap();
            let mut positions = Vec::new();
            for unit in cuts {
                for span in crate::shared::probe::head_spans(unit.len(), super::DECODE_ROWS).unwrap() {
                    positions.extend(unit.start + span.start..unit.start + span.end);
                }
            }
            assert_eq!(positions, (0..total).collect::<Vec<_>>());
        }
    }

    #[test]
    fn serial_prefill_never_uses_decode_transport_or_eager_host_staging() {
        let source = include_str!("engine.rs");
        let fallback = source.split("fn prefill_step(").nth(1).unwrap()
            .split("fn step(").next().unwrap();
        let check = |body: &str| body.contains("self.prefill_link.borrow_mut()")
            && body.contains("self.step(&tables, tokens, head_rows, Some((link, runtime)), on_layer)?")
            && !body.contains("self.step(&tables, tokens, head_rows, experts, on_layer)?");
        assert!(check(fallback));
        assert!(!check(&fallback.replace("Some((link, runtime))", "experts")));
        let shared = source.split("fn shared_here(").nth(1).unwrap()
            .split("fn ").next().unwrap();
        assert!(shared.contains("router_host: Rc::new(RefCell::new(None))"));
        let stage = source.split("fn moe_stage(").nth(1).unwrap().split("fn moe_wave(").next().unwrap();
        assert!(stage.contains("HostAllocation::new(w.x._owner.library, layout.bytes, Tag::staging(\"glm/route-staging\"))?"));
    }

    #[test]
    fn prefill_reuses_tables_after_device_ordered_peer_readers_without_a_host_drain() {
        let source = include_str!("engine.rs");
        let inner = source.split("fn step_lanes_inner(").nth(1).unwrap()
            .split("fn prefill_logits(").next().unwrap();
        assert!(!inner.contains("cuda_stream_synchronize("));
        assert!(inner.find("self.join_peer_reader()?").unwrap() < inner.find("self.put_tables(").unwrap());
        let join = source.split("fn join_peer_reader(").nth(1).unwrap().split("fn step_lanes_inner(").next().unwrap();
        assert!(join.contains("cuda_event_record(peer.released.raw, peer.stream)"));
        assert!(join.contains("cuda_stream_wait_event(self.stream, peer.released.raw)"));
        assert!(!join.contains("synchronize("));
        let head = source.split("fn prefill_logits(").nth(1).unwrap().split("fn reduce(").next().unwrap();
        assert!(head.contains("PrefillLogitsPlan::None => Ok(None)"));
        assert!(!head.contains("cuda_stream_synchronize("));
        let serving = include_str!("serve.rs");
        assert!(serving.contains("usize::from(end == p.tokens.len())"));
        // A non-final chunk is explicitly headless, unlike the final one.
        assert_eq!(usize::from(4096 == 8192), 0);
        assert_eq!(usize::from(8192 == 8192), 1);
    }

    #[test]
    fn context_plans_follow_the_unit_for_both_ranks_and_reset_for_single_steps() {
        // A unit-driven call selects the unit on both ranks; a single-pass step
        // falls back to its lane, whatever an earlier call left behind.
        assert_eq!(super::context_plan_index(3, 1), 3);
        assert_eq!(super::context_plan_index(usize::MAX, 0), 0);
        assert_eq!(super::context_plan_index(usize::MAX, 2), 2);
        let source = include_str!("engine.rs");
        let body = source.split("let attention = |index: usize, unit: usize|").nth(1).unwrap()
            .split("let post = |index").next().unwrap();
        let set = body.find("self.context_unit.set(unit)").expect("unit attention selects its plan");
        let peer = body.find("self.peer_attention(").expect("rank 1 attention");
        let own = body.find("self.attention_unit(0,").expect("rank 0 attention");
        assert!(set < peer && set < own, "the plan is selected before either rank's attention");
        let tables = source.split("fn step_tables<").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(tables.contains("context_single_step(&self.context_unit, &self.context_reuse, &self.staging_owner)"),
            "single-pass steps reset both their cursor and staging reuse");

        let (unit, reuse, owner) = (std::cell::Cell::new(0), std::cell::Cell::new(false),
            std::cell::RefCell::new([None; 2]));
        // Three units at every layer leave a valid reuse decision for the last
        // unit, but that decision must not leak into a short continuation.
        for layer in 0..78 {
            for lane in 0..3 {
                unit.set(lane);
                reuse.set(super::context_staging_turn(&mut owner.borrow_mut(), layer % 2, layer, lane));
            }
        }
        assert!(reuse.get());
        assert_eq!(owner.borrow()[1], Some((77, 2)));
        super::context_single_step(&unit, &reuse, &owner);
        assert_eq!(unit.get(), usize::MAX);
        assert!(!reuse.get());
        assert_eq!(*owner.borrow(), [None; 2]);
        for _layer in 0..78 {
            for rank in 0..2 {
                let history = [65, 64];
                let gathered = if reuse.get() { [0; 2] } else { history };
                assert_eq!(gathered[rank], history[rank], "the continuation gathers all history on both ranks");
            }
        }
        assert!(!super::context_staging_turn(&mut owner.borrow_mut(), 0, 0, 1),
            "a new pipelined call cannot reuse the preceding call's ownership");
    }

    /// GLM's hook mapping for TP2 route diagnostics (begin at Begin on the
    /// unit's slot, capture in the TP2 local FFN, finish at End, span closed
    /// after the executor) over the real executor on a long span: every unit
    /// is checked, including units on recycled slots, and a later unit's
    /// corruption fails strict checks naming that unit and slot.
    #[test]
    fn route_checks_cover_every_unit_on_recycled_slots() {
        use crate::shared::experts::rtx::{routes::SlotRouteChecks, RouteCheck};
        use crate::shared::prefill_pipeline::{run_prefill_units, sequence_units, FfnRoute, PrefillHooks, Unit};
        struct Hooks { checks: SlotRouteChecks<Vec<RouteCheck>>, corrupt: Option<usize>, checked: Vec<usize> }
        impl PrefillHooks for Hooks {
            type Ticket = ();
            fn route(&self, layer: usize) -> FfnRoute { if layer % 2 == 0 { FfnRoute::Local } else { FfnRoute::Spark } }
            fn begin_unit(&mut self, unit: &Unit) -> anyhow::Result<()> {
                self.checks.begin(unit.slot, unit.index, unit.rows.len(), true)
            }
            fn attention(&mut self, _: usize, _: &Unit) -> anyhow::Result<()> { Ok(()) }
            fn local_ffn(&mut self, layer: usize, unit: &Unit) -> anyhow::Result<()> {
                let rows = unit.rows.len();
                let ids = vec![0u8; rows * 2 * 8];
                let mut peer = ids.clone();
                if self.corrupt == Some(unit.index) && layer == 2 { peer[3 * 8] ^= 1; }
                self.checks.storage(unit.slot, unit.index)?.unwrap()
                    .push(RouteCheck { layer, rows, topk: 2, ranks: [ids, peer] });
                Ok(())
            }
            fn send_experts(&mut self, _: usize, _: &Unit) -> anyhow::Result<()> { Ok(()) }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> anyhow::Result<()> { Ok(()) }
            fn end_unit(&mut self, unit: &Unit) -> anyhow::Result<()> {
                let identity = self.checks.finish(unit.slot, unit.index,
                    |storage, rows| { assert!(storage.iter().all(|c| c.rows == rows)); Ok(std::mem::take(storage)) })?;
                assert_eq!(identity.unwrap().layers_checked, 2);
                self.checked.push(unit.index);
                Ok(())
            }
            fn commit_unit(&mut self, _: &Unit) -> anyhow::Result<()> { Ok(()) }
        }
        let run = |corrupt| {
            let units = sequence_units(16384, 4096, 2, 4).unwrap();
            assert!(units.len() > 2 && units.iter().any(|u| u.index >= 2 && u.slot == u.index % 2));
            let mut hooks = Hooks { checks: SlotRouteChecks::new(vec![Vec::new(), Vec::new()], true).unwrap(),
                corrupt, checked: Vec::new() };
            let ran = run_prefill_units(&mut hooks, &units, 2);
            let result = ran.and(hooks.checks.finish_span());
            (result, hooks.checked)
        };
        let (result, checked) = run(None);
        result.unwrap();
        assert_eq!(checked, vec![0, 1, 2, 3], "every unit, including those on recycled slots, is checked");
        let (result, checked) = run(Some(3));
        let error = result.unwrap_err().to_string();
        assert!(error.contains("unit 3, slot 1, layer 2, row 3"), "{error}");
        assert_eq!(checked, vec![0, 1, 2]);
        // The engine wires that mapping, with no single-slot-only gate.
        let source = include_str!("engine.rs");
        assert!(!source.contains(concat!("route_checks = lanes.len() ", "<= waves")));
        let hooks = source.split("impl<B, A, P> crate::shared::prefill_pipeline::PrefillHooks").nth(1).unwrap();
        assert!(hooks.contains("pair.begin_unit(unit.slot, unit.index"));
        assert!(hooks.contains("pair.finish_unit(unit.slot, unit.index)"));
        assert!(source.contains("ran.and(pair.finish_span())"), "the span closes even when the executor fails");
    }

    #[test]
    fn unit_entry_is_published_in_its_first_attention_not_at_begin() {
        // The schedule emits Begin for every live slot before any attention; one
        // DIRECT flag sequence serves all slots, so an entry pushed at Begin could
        // satisfy an earlier unit's wait. Publish beside rank 1's wait instead.
        let source = include_str!("engine.rs");
        let begin = source.split("let begin = |unit: usize|").nth(1).unwrap()
            .split("let attention = |index: usize, unit: usize|").next().unwrap();
        assert!(!begin.contains("push_to(0, DIRECT"), "Begin publishes no DIRECT mailbox");
        let attention = source.split("let attention = |index: usize, unit: usize|").nth(1).unwrap()
            .split("let post = |index").next().unwrap();
        let first = attention.find("if index == 0 {").expect("first-layer entry publish");
        let push = attention.find("push_to(0, DIRECT").expect("unit entry pushed in attention");
        let wait = attention.find("self.peer_attention(").expect("rank 1 waits in peer_attention");
        assert!(first < push && push < wait, "entry push precedes rank 1's wait, inside the first layer only");
        let peer = source.split("fn peer_attention(").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(peer.find("exchange.wait(1, DIRECT)").is_some_and(|w| w < peer.find("attention_unit(1,").unwrap()));
    }
}

#[cfg(test)]
mod bms_slot_tests {
    use super::*;

    /// Each placement of a BMS engine holds one staging slot from admission until release; a
    /// failed admission takes none, and an allocator gives back what its placements still hold
    /// when it drops (startup checks and tools that never release leak no slot).
    #[test]
    fn placements_hold_one_staging_slot_until_release() {
        let slots = super::super::bms_slots::BmsSlots::pool(2);
        let allocator = || PageAllocator { pool: cuteafd_engine::prefix::RefPagePool::new(4, PAGE_ROWS),
            slots: Some(slots.clone()), held: Vec::new() };
        let mut pages = allocator();
        let a = pages.admit(64).unwrap();
        let (b, _) = pages.fork(&a, 0, 64).unwrap();
        assert_eq!((a.bms_slot, b.bms_slot), (Some(0), Some(1)));
        assert!(pages.admit(64).unwrap_err().to_string().contains("BMS open-page staging slots is held"));
        pages.release(a);
        assert_eq!(slots.borrow().free(), 1);
        // Pages exhausted: the slot taken for it comes straight back.
        assert!(pages.admit(64 * 8).is_err());
        assert_eq!(slots.borrow().free(), 1);
        drop(pages);
        assert_eq!(slots.borrow().free(), 2);
        // Without BMS pages no placement holds a slot.
        let mut plain = PageAllocator { pool: cuteafd_engine::prefix::RefPagePool::new(4, PAGE_ROWS), slots: None,
            held: Vec::new() };
        assert_eq!(plain.admit(64).unwrap().bms_slot, None);
    }
}

#[cfg(test)]
mod decode_extent_tests {
    use super::*;

    #[test]
    fn ml4_decode_extent_matches_checkpoint_transfers() -> Result<()> {
        let cfg = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::mistral_large4_config())?;
        assert_eq!((cfg.hidden, cfg.topk), (6144, 4));
        let residual_hop = DECODE_ROWS * cfg.hidden * std::mem::size_of::<u16>();
        assert_eq!(residual_hop, 786_432);
        for exchange in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
            let projection = DECODE_ROWS * cfg.hidden * std::mem::size_of::<u16>();
            let routed = DECODE_ROWS * cfg.hidden * exchange.element_bytes();
            assert_eq!(decode_peer_bytes(DECODE_ROWS, cfg.hidden, exchange),
                [residual_hop, projection, routed].into_iter().max().unwrap());
        }
        Ok(())
    }

    #[test]
    fn declared_decode_extent_is_largest_single_transfer() {
        use crate::shared::experts::rtx::pair::PackedRoutes;
        for hidden in [6144, 7168] {
            for exchange in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
                let attention = DECODE_ROWS * hidden * 2;
                let projection = DECODE_ROWS * hidden * 2;
                let routed = DECODE_ROWS * hidden * exchange.element_bytes();
                assert_eq!(decode_peer_bytes(DECODE_ROWS, hidden, exchange),
                    [attention, projection, routed].into_iter().max().unwrap());
                let routes = PackedRoutes::new(DECODE_ROWS, 8);
                assert_eq!(PackedRoutes::with_input_bytes(DECODE_ROWS, 8, 0),
                    (routes.weights + routes.section).next_multiple_of(16));
            }
        }
    }
}

#[cfg(test)]
mod live_bucket_tests {
    use super::*;
    use cuteafd_ffi::LiveDecodeAbiSymbol;
    use std::collections::BTreeSet;

    fn base_layer(dense: bool, full_indexer: bool, rope: bool, split: bool) -> GlmLayerLiveSpec {
        GlmLayerLiveSpec {
            dense,
            full_indexer,
            rope,
            owns_kv: true,
            split,
            attention_split: split,
            w8a8_mlp: false,
            core_qa: false,
            core_qb: false,
            core_kva: false,
            core_index_q: false,
            core_o: false,
            core_gate: false,
            core_gate_inter: None,
            core_split_o: false,
            core_split_down: false,
            bf16_q_b: false,
            bf16_iq: false,
            bf16_o: false,
            bf16_gate_up: false,
        }
    }

    #[test]
    fn rank_tables_bucket_padding_preserves_audit_a8c_without_intermediate_clone() -> Result<()> {
        let pages = 64usize; // 32 local pages per GPU under context split
        let width = 8usize;
        let half = width.div_ceil(2);
        let scratch_slot = (pages * PAGE_ROWS) as i64;
        let local_scratch_page = (pages / 2) as i32;
        let local_scratch_slot = ((pages / 2) * PAGE_ROWS) as i64;

        for live in [1usize, 2, 3, 5, 17, 49, 64] {
            let bucket = zero_waste_row_bucket(live, DECODE_ROWS);
            assert!(bucket >= live && bucket <= DECODE_ROWS);
            let mut positions = Vec::with_capacity(live);
            let mut slots = Vec::with_capacity(live);
            let mut page_table = Vec::with_capacity(live * width);
            let mut cache_lengths = Vec::with_capacity(live);
            let mut lengths = Vec::with_capacity(live);
            for r in 0..live {
                let pos = 128 + r;
                // Logical page 2 (parity 0 -> GPU 0, physical page 4).
                let phys_page = 4i64;
                positions.push(pos as i64);
                slots.push(phys_page * PAGE_ROWS as i64 + (pos % PAGE_ROWS) as i64);
                cache_lengths.push((pos + 1) as i32);
                lengths.push((pos + 1).min(2048) as i32);
                page_table.extend([0i32, 1, 4, 0, 0, 0, 0, 0]);
            }
            let tables = StepTables {
                segments: Vec::new(),
                decode: true,
                spec: live > 1,
                positions: positions.clone(),
                slots: slots.clone(),
                page_table: page_table.clone(),
                table_width: width,
                table_stride: width,
                cache_lengths: cache_lengths.clone(),
                lengths: lengths.clone(),
                exchange_rows: live,
            };

            // 1. Non-context (1x / 2x head-split): shared across both ranks without intermediate clone.
            let heads = build_rank_tables(&tables, false, pages, Some(bucket))?;
            assert!(std::ptr::eq(&heads[0], &heads[1]), "head-split shares one table across ranks");
            if bucket == live {
                assert!(
                    std::ptr::eq(&heads[0], &tables),
                    "exact-row bucket must borrow input StepTables zero-copy"
                );
            } else {
                assert_eq!(heads[0].positions.capacity(), bucket);
                assert_eq!(heads[0].slots.capacity(), bucket);
                assert_eq!(heads[0].cache_lengths.capacity(), bucket);
                assert_eq!(heads[0].lengths.capacity(), bucket);
                assert_eq!(heads[0].page_table.capacity(), bucket * width);
            }
            let padded = &heads[0];
            assert_eq!(padded.positions.len(), bucket);
            assert_eq!(padded.slots.len(), bucket);
            assert_eq!(padded.cache_lengths.len(), bucket);
            assert_eq!(padded.lengths.len(), bucket);
            assert_eq!(padded.page_table.len(), bucket * width);
            assert_eq!(padded.exchange_rows, live, "exchange_rows must remain exact live rows");
            assert_eq!(padded.spec, live > 1);
            // Live prefix unchanged.
            assert_eq!(&padded.positions[..live], &positions[..]);
            assert_eq!(&padded.slots[..live], &slots[..]);
            assert_eq!(&padded.cache_lengths[..live], &cache_lengths[..]);
            assert_eq!(&padded.lengths[..live], &lengths[..]);
            assert_eq!(&padded.page_table[..live * width], &page_table[..]);
            // AUDIT A8c: padded tail uses scratch page (`pool_pages * PAGE_ROWS`), NEVER -1,
            // with `positions = 0` and zeroed cache/selected lengths.
            for r in live..bucket {
                assert_eq!(padded.positions[r], 0);
                assert_eq!(padded.slots[r], scratch_slot);
                assert!(padded.slots[r] >= 0, "AUDIT A8c forbids -1 pad sentinel");
                assert_eq!(padded.cache_lengths[r], 0);
                assert_eq!(padded.lengths[r], 0);
                assert!(padded.page_table[r * width..(r + 1) * width].iter().all(|&p| p == pages as i32));
            }

            // 2. Context split: builds both rank-specific tables directly from unpadded `tables`
            //    with pre-sized buffers and appends local scratch sentinel rows in place.
            let unpadded_ctx = build_rank_tables(&tables, true, pages, None)?;
            let padded_ctx = build_rank_tables(&tables, true, pages, Some(bucket))?;
            for rank in 0..2 {
                let exact = &unpadded_ctx[rank];
                let ranked = &padded_ctx[rank];
                assert_eq!(ranked.exchange_rows, live);
                assert_eq!((ranked.table_width, ranked.table_stride), (half, half));
                assert_eq!(ranked.positions.len(), bucket);
                assert_eq!(ranked.positions.capacity(), bucket);
                assert_eq!(ranked.slots.capacity(), bucket);
                assert_eq!(ranked.cache_lengths.capacity(), bucket);
                assert_eq!(ranked.lengths.capacity(), bucket);
                assert_eq!(ranked.page_table.len(), bucket * half);
                assert_eq!(ranked.page_table.capacity(), bucket * half);
                // Live rows match unpadded context rank_tables byte-identically.
                assert_eq!(&ranked.positions[..live], &exact.positions[..]);
                assert_eq!(&ranked.slots[..live], &exact.slots[..]);
                assert_eq!(&ranked.cache_lengths[..live], &exact.cache_lengths[..]);
                assert_eq!(&ranked.lengths[..live], &exact.lengths[..]);
                assert_eq!(&ranked.page_table[..live * half], &exact.page_table[..]);
                // Padded tail maps directly to each rank's local scratch page.
                for r in live..bucket {
                    assert_eq!(ranked.positions[r], 0);
                    assert_eq!(ranked.slots[r], local_scratch_slot);
                    assert!(ranked.slots[r] >= 0, "AUDIT A8c forbids -1 pad sentinel");
                    assert_eq!(ranked.cache_lengths[r], 0);
                    assert_eq!(ranked.lengths[r], 0);
                    assert!(ranked.page_table[r * half..(r + 1) * half]
                        .iter().all(|&p| p == local_scratch_page));
                }
            }
        }

        // Fail-closed guards: prefill, packed segments, non-dense page table, and bucket < live.
        let prefill = StepTables {
            segments: Vec::new(), decode: false, spec: false,
            positions: vec![0, 1], slots: vec![0, 1], page_table: vec![0],
            table_width: 1, table_stride: 0, cache_lengths: vec![1, 2],
            lengths: vec![1, 2], exchange_rows: 2,
        };
        let narrow = StepTables {
            segments: Vec::new(), decode: true, spec: false,
            positions: vec![0, 1, 2], slots: vec![0, 1, 2], page_table: vec![0; 3],
            table_width: 1, table_stride: 1, cache_lengths: vec![1, 2, 3],
            lengths: vec![1, 2, 3], exchange_rows: 3,
        };
        let sparse = StepTables {
            table_width: 2, table_stride: 1, ..narrow.clone()
        };
        for context_split in [false, true] {
            assert!(build_rank_tables(&prefill, context_split, pages, Some(4)).is_err());
            assert!(build_rank_tables(&narrow, context_split, pages, Some(2)).is_err());
            assert!(build_rank_tables(&sparse, context_split, pages, Some(4)).is_err());
        }
        // Ensure `step_inner` forwards `bucket` into `step_tables` directly (no intermediate padded clone).
        let source = include_str!("engine.rs");
        let step_body = source.split("fn step_inner(").nth(1).unwrap()
            .split("fn step_tables<").next().unwrap();
        assert!(!step_body.contains("padded_to("));
        assert!(step_body.contains("bucketed.then_some(bucket)"));
        Ok(())
    }

    #[test]
    fn glm5_and_ml4_live_decode_abi_requirements_cover_variant_and_topology() {
        // GLM 5.3 1x RTX MoE + live BF16 embed gather.
        let glm_1x = glm5_live_decode_abi_requirements(false, true, 1, false, false, true);
        assert_eq!(glm_1x.symbols(), vec![
            LiveDecodeAbiSymbol::RouterSelect,
            LiveDecodeAbiSymbol::EmbedGatherBf16,
        ]);
        // ML4 2x RTX TP2 + split core: softmax router + TP2 sum + narrow/bf16_f32_add;
        // no EmbedGatherBf16 (eager on 2x), no VocabHeadRows/LogitsGreedyF32 (ExactRowOutsideGraph).
        let ml4_2x = glm5_live_decode_abi_requirements(true, true, 2, true, true, true);
        assert_eq!(ml4_2x.symbols(), vec![
            LiveDecodeAbiSymbol::RouterSelectSoftmax,
            LiveDecodeAbiSymbol::RtxTp2Sum,
            LiveDecodeAbiSymbol::LoadNarrowF32Bf16,
            LiveDecodeAbiSymbol::Bf16F32Add,
        ]);
        // ExactRowOutsideGraph tail policy keeps LM head, ML4 softcap, and greedy selection outside capture.
        assert!(!GlmEngine::TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
        assert!(GlmEngine::TAIL_CAPTURE_POLICY.validate("glm5 tail", None).is_ok());
    }

    #[test]
    fn glm5_and_ml4_live_requirements_cover_fp8_bf16_trellis_w8a8_and_context_split() -> Result<()> {
        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &super::super::core_runtime::glm_projection_thresholds());
        let none_present = |n: &str| Err(n.to_owned());
        let all_present = |_: &str| Ok(());

        // 1. GLM 5.3 FP8 1x RTX (dense + MoE).
        let glm_1x_caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: false,
            ranks: 1,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            context_split: false,
            context_partials: Vec::new(),
            needs_fp8_expert_input: true,
        };
        let glm_1x_layers = vec![base_layer(true, true, true, false), base_layer(false, true, true, false)];
        let glm_1x_expected: BTreeSet<&str> = [
            "glm_norm_live",
            "glm_router_scores_live",
            "glm_expert_input_quant_live",
            "glm_producer_m64_live",
            "glm_index_producer_m64_live",
            "glm_index_topk_decode_m64_live",
            "glm_sparse_mla_decode_m64_live",
            "glm_o_m64_live",
            "glm_ffn_i12288_m64_live",
            "glm_ffn_i2048_m64_live",
        ].into_iter().collect();
        let req = evaluate_glm_live_decode_requirements(&glm_1x_caps, &glm_1x_layers, none_present, Vec::new);
        assert!(req.ineligible.is_empty());
        assert_eq!(req.missing.iter().map(String::as_str).collect::<BTreeSet<_>>(), glm_1x_expected);
        assert!(resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets,
            || evaluate_glm_live_decode_requirements(
                &glm_1x_caps,
                &glm_1x_layers,
                |n| glm_1x_expected.contains(n).then_some(()).ok_or_else(|| n.to_owned()),
                Vec::new,
            ),
            aligned,
        )?);
        // Removing any single required live symbol falls back in Auto and fails closed in On.
        let one_missing = |n: &str| (glm_1x_expected.contains(n) && n != "glm_o_m64_live")
            .then_some(()).ok_or_else(|| n.to_owned());
        assert!(!resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::Auto, true, buckets,
            || evaluate_glm_live_decode_requirements(&glm_1x_caps, &glm_1x_layers, one_missing, Vec::new),
            aligned,
        )?);
        let err = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets,
            || evaluate_glm_live_decode_requirements(&glm_1x_caps, &glm_1x_layers, one_missing, Vec::new),
            aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("glm_o_m64_live"), "{err:#}");

        // 2. GLM 5.3 BF16 2x RTX context-split.
        let glm_2x_ctx_caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: false,
            ranks: 2,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            context_split: true,
            context_partials: vec!["glm_sparse_mla_partial_h0_s4_m64".into(), "glm_sparse_mla_partial_h32_s4_m64".into()],
            needs_fp8_expert_input: true,
        };
        let mut bf16_dense = base_layer(true, true, true, true);
        bf16_dense.bf16_q_b = true;
        bf16_dense.bf16_iq = true;
        bf16_dense.bf16_o = true;
        bf16_dense.bf16_gate_up = true;
        let mut bf16_moe = bf16_dense.clone();
        bf16_moe.dense = false;
        let req_ctx = evaluate_glm_live_decode_requirements(
            &glm_2x_ctx_caps, &[bf16_dense, bf16_moe], none_present, Vec::new,
        );
        let ctx_missing: BTreeSet<&str> = req_ctx.missing.iter().map(String::as_str).collect();
        for expected in [
            "glm_norm_live", "glm_norm_head_split_live", "glm_router_scores_live",
            "glm_expert_input_quant_live", "glm2_producer_bf16_m64_live",
            "glm_index_producer_bf16_m64_live", "glm2_o_bf16_m64_live",
            "glm2_ffn_i6144_bf16_m64_live", "glm2_ffn_i1024_bf16_m64_live",
            "glm_scored_index_topk_decode_m64_live", "glm_dsa_candidate_merge_live",
            "glm_lse_combine2_live", "glm_sparse_mla_partial_h0_s4_m64_live",
            "glm_sparse_mla_partial_h32_s4_m64_live",
        ] {
            assert!(ctx_missing.contains(expected), "missing {expected} from {ctx_missing:?}");
        }
        assert!(!ctx_missing.contains("glm2_sparse_mla_decode_m64_live"), "context split uses partials");

        // 3. ModelOpt static W8A8 dense FFN fails closed in On and falls back in Auto.
        let mut w8a8 = base_layer(true, true, true, false);
        w8a8.w8a8_mlp = true;
        let w8a8_req = evaluate_glm_live_decode_requirements(&glm_1x_caps, &[w8a8], all_present, Vec::new);
        assert!(w8a8_req.ineligible.iter().any(|r| r.contains("W8A8")));
        assert!(!resolve_decode_graph_buckets("glm5", DecodeGraphBuckets::Auto, true, buckets, || w8a8_req, aligned)?);

        // 4. Mistral Large 4 (RoPE + NoPE + shared latent + 2x RTX context-split).
        let ml4_caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: true,
            ranks: 2,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 24576,
            moe_intermediate: 6144,
            context_split: true,
            context_partials: vec![
                "ml4_sparse_mla_partial_h0_s4_m64".into(),
                "ml4_sparse_mla_nope_partial_h32_s4_m64".into(),
            ],
            needs_fp8_expert_input: true,
        };
        let mut ml4_rope = base_layer(true, true, true, true);
        ml4_rope.owns_kv = true;
        ml4_rope.core_qb = true;
        ml4_rope.core_kva = true;
        ml4_rope.core_o = true;
        ml4_rope.core_gate = true;
        ml4_rope.core_gate_inter = Some(12288);
        let mut ml4_nope_shared = base_layer(false, false, false, true);
        ml4_nope_shared.owns_kv = false; // borrows latent
        ml4_nope_shared.core_qb = true;
        ml4_nope_shared.core_kva = false;
        ml4_nope_shared.core_o = true;
        ml4_nope_shared.core_gate = true;
        ml4_nope_shared.core_gate_inter = Some(3072);
        let ml4_req = evaluate_glm_live_decode_requirements(
            &ml4_caps, &[ml4_rope.clone(), ml4_nope_shared.clone()], none_present, Vec::new,
        );
        assert!(ml4_req.ineligible.is_empty());
        let ml4_missing: BTreeSet<&str> = ml4_req.missing.iter().map(String::as_str).collect();
        for expected in [
            "ml4_norm_live", "ml4_router_scores_live", "ml4_expert_input_quant_live",
            "ml42_query_scale_m64_live", "ml42_query_scale_nope_m64_live",
            "ml42_absorb_m64_live", "ml42_absorb_nope_m64_live",
            "ml4_rank_pack_m64_live", "ml42_values_m64_live",
            "ml4_index_layer_norm_m64_live", "ml4_index_q_m64_live",
            "ml4_index_query_scale_m64_live", "ml4_index_kw_live", "ml4_index_post_m64_live",
            "ml4_swiglu_i12288_live", "ml4_swiglu_i3072_live",
            "ml4_scored_index_topk_decode_m64_live", "ml4_dsa_candidate_merge_live",
            "ml4_lse_combine2_live", "ml4_sparse_mla_partial_h0_s4_m64_live",
            "ml4_sparse_mla_nope_partial_h32_s4_m64_live",
        ] {
            assert!(ml4_missing.contains(expected), "missing {expected} from {ml4_missing:?}");
        }
        assert!(!ml4_missing.contains("ml4_rank_pack_nope_m64_live"), "latent-borrowing NoPE layer skips rank_pack");

        // 5. Core-level missing shared live twins (FP8 / BF16 / K6 / fused K8 output egress)
        // surface via `missing` (never marked ineligible), failing closed in On and falling back in Auto.
        for missing_twin in [
            "native_attention_n6144_k4096_m64_f32_live",
            "draft_bf16_k6144_n576_live",
            "dense_trellis_k6_trellis_output_n6144_bf16_live",
            "dense_trellis_k6_trellis_ml4_o_tp2_mcg_live",
        ] {
            let eval = || {
                let core_req = LiveDecodeRequirements::checked(Vec::new(), vec![missing_twin.to_string()]);
                evaluate_glm_live_decode_requirements(
                    &ml4_caps, &[ml4_rope.clone(), ml4_nope_shared.clone()], all_present, || vec![core_req],
                )
            };
            let r = eval();
            assert!(r.ineligible.is_empty(), "{missing_twin}: {:?}", r.ineligible);
            assert_eq!(r.missing, vec![missing_twin.to_string()]);
            assert!(!resolve_decode_graph_buckets("mistral_large4", DecodeGraphBuckets::Auto, true, buckets, eval, aligned)?);
            let err = resolve_decode_graph_buckets("mistral_large4", DecodeGraphBuckets::On, true, buckets, eval, aligned).unwrap_err();
            assert!(err.to_string().contains(missing_twin), "{err:#}");
        }
        // When all ML4 + shared core live twins are present, On succeeds with zero ineligibility.
        assert!(resolve_decode_graph_buckets(
            "mistral_large4", DecodeGraphBuckets::On, true, buckets,
            || evaluate_glm_live_decode_requirements(&ml4_caps, &[ml4_rope.clone(), ml4_nope_shared.clone()], all_present, Vec::new),
            aligned,
        )?);

        // 6. Projection thresholds align with [1, 4, 8, 16, 32, 48, 64] and reject straddled buckets.
        assert!(aligned(buckets).is_ok());
        assert!(aligned(&[1, 12, 64]).is_err());
        Ok(())
    }

    #[test]
    fn live_twin_abi_mismatch_falls_back_in_auto_and_fails_closed_in_on() -> Result<()> {
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &super::super::core_runtime::glm_projection_thresholds());
        let caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: false,
            ranks: 1,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            context_split: false,
            context_partials: Vec::new(),
            needs_fp8_expert_input: true,
        };
        let layers = vec![base_layer(true, true, true, false), base_layer(false, true, true, false)];

        let mk_entry = |name: &str, ptrs: &[&str], scalars: &[&str], cap: u32, scratch: Option<u64>, geom: serde_json::Value| {
            let scratch_map = match scratch {
                Some(bytes) => json!({"scratch": bytes}),
                None => json!({}),
            };
            json!({
                "name": name,
                "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": scalars.iter().map(|t| json!({"type": t})).collect::<Vec<_>>(),
                "scratch_bytes_at_capacity": scratch_map,
                "geometry": geom,
            })
        };

        let base_catalog = || -> Vec<serde_json::Value> {
            let specs: &[(&str, &[&str], &[&str], u32, Option<u64>, serde_json::Value)] = &[
                ("glm_norm", &["residual", "delta0", "delta1", "weight", "out"], &["int32", "int32"], 4096, None, json!({"hidden": 6144})),
                ("glm_router_scores", &["x", "w", "logits"], &["int32"], 4096, None, json!({"hidden": 6144, "experts": 256})),
                ("glm_expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"], &["int32", "int32"], 4096, None, json!({"hidden": 6144})),
                ("glm_producer_m64", &["x", "positions", "kv_slots", "scratch"], &["int32"], 64, Some(512), json!({"hidden": 6144, "max_rows": 64})),
                ("glm_index_producer_m64", &["x", "q_resid", "index_cache", "scratch"], &["int32"], 64, Some(512), json!({"hidden": 6144, "max_rows": 64})),
                ("glm_index_topk_decode_m64", &["q_fp8", "weights", "index_k_cache", "page_table", "cache_lengths", "output_indices", "scratch"], &["int32", "int32", "int32"], 64, Some(1024), json!({"topk": 2048, "max_rows": 64})),
                ("glm_sparse_mla_decode_m64", &["q", "kv_cache", "indices", "lengths", "out", "scratch"], &["int32", "int32"], 64, Some(2048), json!({"heads": 64, "max_rows": 64})),
                ("glm_o_m64", &["attn", "w_uv", "w_o", "out", "scratch"], &["int32"], 64, Some(256), json!({"hidden": 6144, "heads": 64, "max_rows": 64})),
                ("glm_ffn_i12288_m64", &["x", "w_gate_up", "w_down", "out", "scratch"], &["int32"], 64, Some(512), json!({"hidden": 6144, "inter": 12288, "max_rows": 64})),
                ("glm_ffn_i2048_m64", &["x", "w_gate_up", "w_down", "out", "scratch"], &["int32"], 64, Some(256), json!({"hidden": 6144, "inter": 2048, "max_rows": 64})),
            ];
            let mut entries = Vec::with_capacity(specs.len() * 2);
            for (name, ptrs, scalars, cap, scratch, geom) in specs {
                entries.push(mk_entry(name, ptrs, scalars, *cap, *scratch, geom.clone()));
                let mut live_ptrs = ptrs.to_vec();
                live_ptrs.push("live_rows_ptr");
                let mut live_geom = geom.clone();
                live_geom["live_rows"] = json!(true);
                entries.push(mk_entry(&format!("{name}_live"), &live_ptrs, scalars, *cap, *scratch, live_geom));
            }
            entries
        };

        let eval_entries = |entries: Vec<serde_json::Value>| -> Result<(LiveDecodeRequirements, bool, Result<bool>)> {
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
            let eval = || evaluate_glm_live_decode_requirements(
                &caps,
                &layers,
                |name| {
                    probe_and_load_glm_live_program(
                        &programs,
                        name,
                        caps.ranks,
                        |_rank, body| Ok(body()),
                        |programs, live_name, pointers| programs.program(live_name, pointers).map(|_| ()),
                    )
                },
                Vec::new,
            );
            let req = eval();
            let auto = resolve_decode_graph_buckets("glm5", DecodeGraphBuckets::Auto, true, buckets, eval, aligned)?;
            let on = resolve_decode_graph_buckets("glm5", DecodeGraphBuckets::On, true, buckets, eval, aligned);
            Ok((req, auto, on))
        };

        // 1. Valid twins matching base ABI + trailing `live_rows_ptr` enable buckets in both Auto and On.
        let (ok_req, ok_auto, ok_on) = eval_entries(base_catalog())?;
        assert!(ok_req.ineligible.is_empty() && ok_req.missing.is_empty(), "{ok_req:?}");
        assert!(ok_auto);
        assert!(ok_on?);

        // 2. Present-but-ABI-incompatible `glm_o_m64_live` must fall back cleanly in Auto and fail closed in On.
        let cases: Vec<(&str, Box<dyn Fn(&mut serde_json::Value)>)> = vec![
            ("missing trailing live_rows_ptr", Box::new(|entry| {
                entry["pointers"].as_array_mut().unwrap().pop();
            })),
            ("wrong trailing pointer name", Box::new(|entry| {
                *entry["pointers"].as_array_mut().unwrap().last_mut().unwrap() = json!({"name": "live_rows"});
            })),
            ("reordered base pointers", Box::new(|entry| {
                entry["pointers"].as_array_mut().unwrap().swap(0, 1);
            })),
            ("mismatched scalar_kinds", Box::new(|entry| {
                entry["scalars"].as_array_mut().unwrap().push(json!({"type": "int32"}));
            })),
            ("missing geometry.live_rows", Box::new(|entry| {
                entry["geometry"].as_object_mut().unwrap().remove("live_rows");
            })),
            ("mismatched capacity_rows", Box::new(|entry| {
                entry["capacity_rows"] = json!(4096);
            })),
            ("exceeded scratch bytes", Box::new(|entry| {
                entry["scratch_bytes_at_capacity"]["scratch"] = json!(512);
            })),
            ("mismatched geometry attribute", Box::new(|entry| {
                entry["geometry"]["hidden"] = json!(4096);
            })),
        ];
        for (label, mutate) in cases {
            let mut entries = base_catalog();
            let target = entries.iter_mut()
                .find(|e| e["name"] == "glm_o_m64_live")
                .expect("glm_o_m64_live fixture");
            mutate(target);
            let (req, auto, on) = eval_entries(entries)?;
            assert!(req.ineligible.is_empty(), "{label}: {:?}", req.ineligible);
            assert!(
                req.missing.iter().any(|m| m.contains("glm_o_m64_live") && m.contains("ABI mismatch")),
                "{label}: expected glm_o_m64_live ABI mismatch in {:?}", req.missing
            );
            assert!(!auto, "{label}: Auto must fall back to exact-row graphs");
            let err = on.unwrap_err();
            assert!(
                err.to_string().contains("glm_o_m64_live") && err.to_string().contains("ABI mismatch"),
                "{label}: {err:#}"
            );
        }

        // 3. A `*_live` twin without its base program also falls back in Auto and fails closed in On.
        let mut orphan = base_catalog();
        orphan.retain(|e| e["name"] != "glm_o_m64");
        let (req, auto, on) = eval_entries(orphan)?;
        assert!(req.missing.iter().any(|m| m.contains("glm_o_m64_live") && m.contains("missing base glm_o_m64")),
            "{:?}", req.missing);
        assert!(!auto);
        assert!(on.unwrap_err().to_string().contains("missing base glm_o_m64"));
        Ok(())
    }

    #[test]
    fn interval_route_check_step_uses_exact_unpadded_execution_without_force_flag() -> Result<()> {
        // Mirrors `Pair::start_checks` / `Pair::finish_checks` with `CUTEAFD_ROUTE_CHECK=3`
        // and `force_route_check == false`.
        struct IntervalChecks {
            interval: usize,
            steps: usize,
            checking: bool,
        }
        impl IntervalChecks {
            fn begin_checks(&mut self, _rows: usize, force: bool) -> Result<bool> {
                self.steps += 1;
                self.checking = force || (self.interval > 0 && self.steps % self.interval == 0);
                Ok(self.checking)
            }
            fn finish_checks(&mut self) {
                self.checking = false;
            }
        }

        let live = 3usize;
        let width = 8usize;
        let pages = 64usize;
        let tables = StepTables {
            segments: Vec::new(),
            decode: true,
            spec: false,
            positions: vec![10, 20, 30],
            slots: vec![10, 20, 30],
            page_table: vec![0; live * width],
            table_width: width,
            table_stride: width,
            cache_lengths: vec![11, 21, 31],
            lengths: vec![11, 21, 31],
            exchange_rows: live,
        };

        let mut checks = IntervalChecks { interval: 3, steps: 0, checking: false };
        let force_route_check = false;
        for step in 1..=6 {
            // Before the step begins, `checking` is false (previous step finished).
            assert!(!checks.checking);
            let (bucketed, bucket) = prepare_decode_step_row_policy(
                true,
                true,
                true,
                force_route_check,
                live,
                DECODE_ROWS,
                |rows, force| checks.begin_checks(rows, force),
            )?;
            let replay_bypasses_capture = force_route_check || checks.checking;
            let ranked = build_rank_tables(&tables, false, pages, bucketed.then_some(bucket))?;
            if step % 3 == 0 {
                // Interval-triggered diagnostic step WITHOUT `force_route_check`:
                // must select exact-row unpadded execution, agreeing with `replay_on`.
                assert!(checks.checking, "step {step} should trigger interval check");
                assert!(replay_bypasses_capture, "step {step}: replay_on must bypass capture");
                assert!(!bucketed, "step {step}: interval check must disable bucketed execution");
                assert_eq!(bucket, live, "step {step}: interval check must stay at exact live rows");
                assert_eq!(ranked[0].positions.len(), live);
                assert!(
                    std::ptr::eq(&ranked[0], &tables),
                    "step {step}: exact-row diagnostic step must not pad StepTables"
                );
            } else {
                assert!(!checks.checking, "step {step} should not trigger interval check");
                assert!(!replay_bypasses_capture);
                assert!(bucketed, "step {step}: ordinary decode step uses zero-waste buckets");
                assert_eq!(bucket, 4);
                assert_eq!(ranked[0].positions.len(), 4);
            }
            checks.finish_checks();
        }

        // A failing `begin_checks` propagates without computing a bucket policy.
        let err = prepare_decode_step_row_policy(
            true, true, true, false, live, DECODE_ROWS,
            |_, _| anyhow::bail!("undrained TP2 route diagnostics"),
        ).unwrap_err();
        assert!(err.to_string().contains("undrained TP2 route diagnostics"), "{err:#}");

        // Structural contract on `step_inner`: input length check precedes `begin_checks`,
        // `begin_checks` runs once inside `prepare_decode_step_row_policy` BEFORE `step_tables`.
        let source = include_str!("engine.rs");
        let step_body = source.split("fn step_inner(").nth(1).unwrap()
            .split("fn launch_head(").next().unwrap();
        let token_check = step_body.find("ensure!(tokens.len() == t").expect("token length check");
        let begin_pos = step_body.find("pair.begin_checks(").expect("pair.begin_checks call");
        let tables_pos = step_body.find("self.step_tables(").expect("step_tables call");
        assert_eq!(step_body.matches("pair.begin_checks(").count(), 1, "no double begin_checks call");
        assert!(token_check < begin_pos, "validate tokens.len() before mutating check state");
        assert!(begin_pos < tables_pos, "begin_checks must precede step_tables/padding");
        Ok(())
    }

    #[test]
    fn startup_base_loading_skips_live_twins_and_admission_loads_every_rank() -> Result<()> {
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &super::super::core_runtime::glm_projection_thresholds());
        let caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: false,
            ranks: 2,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            context_split: false,
            context_partials: Vec::new(),
            needs_fp8_expert_input: true,
        };
        let layers = vec![base_layer(true, true, true, true), base_layer(false, true, true, true)];

        let mk_entry = |name: &str, ptrs: &[&str], scalars: &[&str], cap: u32, scratch: Option<u64>, geom: serde_json::Value| {
            let scratch_map = match scratch {
                Some(bytes) => json!({"scratch": bytes}),
                None => json!({}),
            };
            json!({
                "name": name,
                "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": scalars.iter().map(|t| json!({"type": t})).collect::<Vec<_>>(),
                "scratch_bytes_at_capacity": scratch_map,
                "geometry": geom,
            })
        };
        let specs: &[(&str, &[&str], &[&str], u32, Option<u64>, serde_json::Value)] = &[
            ("glm_norm", &["residual", "delta0", "delta1", "weight", "out"], &["int32", "int32"], 4096, None, json!({"hidden": 6144})),
            ("glm_norm_head_split", &["residual", "delta0", "delta1", "weight", "out"], &["int32", "int32"], 4096, None, json!({"hidden": 6144, "head_split": true})),
            ("glm_router_scores", &["x", "w", "logits"], &["int32"], 4096, None, json!({"hidden": 6144, "experts": 256})),
            ("glm_expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"], &["int32", "int32"], 4096, None, json!({"hidden": 6144})),
            ("glm2_producer_m64", &["x", "positions", "kv_slots", "scratch"], &["int32"], 64, Some(512), json!({"hidden": 6144, "heads": 32, "max_rows": 64})),
            ("glm_index_producer_m64", &["x", "q_resid", "index_cache", "scratch"], &["int32"], 64, Some(512), json!({"hidden": 6144, "max_rows": 64})),
            ("glm_index_topk_decode_m64", &["q_fp8", "weights", "index_k_cache", "page_table", "cache_lengths", "output_indices", "scratch"], &["int32", "int32", "int32"], 64, Some(1024), json!({"topk": 2048, "max_rows": 64})),
            ("glm2_sparse_mla_decode_m64", &["q", "kv_cache", "indices", "lengths", "out", "scratch"], &["int32", "int32"], 64, Some(2048), json!({"heads": 32, "max_rows": 64})),
            ("glm2_o_m64", &["attn", "w_uv", "w_o", "out", "scratch"], &["int32"], 64, Some(256), json!({"hidden": 6144, "heads": 32, "max_rows": 64})),
            ("glm2_ffn_i6144_m64", &["x", "w_gate_up", "w_down", "out", "scratch"], &["int32"], 64, Some(512), json!({"hidden": 6144, "inter": 6144, "max_rows": 64})),
            ("glm2_ffn_i1024_m64", &["x", "w_gate_up", "w_down", "out", "scratch"], &["int32"], 64, Some(256), json!({"hidden": 6144, "inter": 1024, "max_rows": 64})),
        ];
        let mut entries = Vec::with_capacity(specs.len() * 2);
        let mut base_names = Vec::new();
        let mut live_names = BTreeSet::new();
        for (name, ptrs, scalars, cap, scratch, geom) in specs {
            base_names.push((*name).to_owned());
            entries.push(mk_entry(name, ptrs, scalars, *cap, *scratch, geom.clone()));
            let mut live_ptrs = ptrs.to_vec();
            live_ptrs.push("live_rows_ptr");
            let mut live_geom = geom.clone();
            live_geom["live_rows"] = json!(true);
            let live_name = format!("{name}_live");
            live_names.insert(live_name.clone());
            entries.push(mk_entry(&live_name, &live_ptrs, scalars, *cap, *scratch, live_geom));
        }

        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;

        // 1. Startup base-program filters (`admission_base_program` and `startup_base_program`)
        //    load ONLY exact-row base programs and never touch optional `*_live` twins.
        fixture.record_program_loads(&library)?;
        let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
            family: "glm",
            split_family: Some("glm2"),
        };
        programs.load_matching(|name| startup_base_program(selected, name))?;
        let loaded_after_startup = fixture.loaded_programs(&library, &entries)?;
        assert_eq!(loaded_after_startup, base_names.iter().cloned().collect::<BTreeSet<_>>());
        assert!(loaded_after_startup.iter().all(|n| !n.ends_with("_live")));

        fixture.record_program_loads(&library)?;
        programs.load_matching(|name| admission_base_program(&base_names, name))?;
        let loaded_after_core_base = fixture.loaded_programs(&library, &entries)?;
        assert_eq!(loaded_after_core_base, base_names.iter().cloned().collect::<BTreeSet<_>>());
        assert!(loaded_after_core_base.iter().all(|n| !n.ends_with("_live")));

        // 2. `--decode-graph-buckets off` succeeds without invoking the live loader even when
        //    every live twin would fail to load.
        fixture.record_program_loads(&library)?;
        let off_active = resolve_decode_graph_buckets(
            "glm5",
            DecodeGraphBuckets::Off,
            true,
            buckets,
            || panic!("Off must never probe or load optional *_live twins"),
            aligned,
        )?;
        assert!(!off_active);
        assert!(fixture.loaded_programs(&library, &entries)?.is_empty());

        // 3. Bucket admission in `Auto` / `On` validates AND loads every required `*_live`
        //    program on every participating rank (0 and 1) via `Programs::program`.
        fixture.record_program_loads(&library)?;
        let per_rank_loaded = RefCell::new([BTreeSet::<String>::new(), BTreeSet::<String>::new()]);
        let active = resolve_decode_graph_buckets(
            "glm5",
            DecodeGraphBuckets::On,
            true,
            buckets,
            || {
                evaluate_glm_live_decode_requirements(
                    &caps,
                    &layers,
                    |name| {
                        let current_rank = Cell::new(0usize);
                        probe_and_load_glm_live_program(
                            &programs,
                            name,
                            caps.ranks,
                            |rank, body| {
                                current_rank.set(rank);
                                Ok(body())
                            },
                            |programs, live_name, pointers| {
                                programs.program(live_name, pointers)?;
                                per_rank_loaded.borrow_mut()[current_rank.get()].insert(live_name.to_owned());
                                Ok(())
                            },
                        )
                    },
                    Vec::new,
                )
            },
            aligned,
        )?;
        assert!(active);
        assert_eq!(fixture.loaded_programs(&library, &entries)?, live_names);
        assert_eq!(per_rank_loaded.borrow()[0], live_names, "rank 0 must load all required live twins");
        assert_eq!(per_rank_loaded.borrow()[1], live_names, "rank 1 must load all required live twins");

        // 4. A CUDA load failure on rank 1 (while rank 0 succeeds) is reported through
        //    `LiveDecodeRequirements`: `Auto` falls back cleanly and `On` fails closed with
        //    both the failing rank and program name.
        let eval_rank1_load_failure = || {
            evaluate_glm_live_decode_requirements(
                &caps,
                &layers,
                |name| {
                    let current_rank = Cell::new(0usize);
                    probe_and_load_glm_live_program(
                        &programs,
                        name,
                        caps.ranks,
                        |rank, body| {
                            current_rank.set(rank);
                            Ok(body())
                        },
                        |programs, live_name, pointers| {
                            if current_rank.get() == 1 && live_name == "glm2_o_m64_live" {
                                anyhow::bail!("loading glm2_o_m64_live failed with CUDA status 209");
                            }
                            programs.program(live_name, pointers).map(|_| ())
                        },
                    )
                },
                Vec::new,
            )
        };
        assert!(!resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::Auto, true, buckets, eval_rank1_load_failure, aligned,
        )?);
        let err = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets, eval_rank1_load_failure, aligned,
        ).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("glm2_o_m64_live") && msg.contains("rank 1 load failed") && msg.contains("CUDA status 209"),
            "unexpected On error: {msg}"
        );

        // 5. A device-switch error on rank 1 also falls back in `Auto` and fails closed in `On`.
        let eval_rank1_switch_failure = || {
            evaluate_glm_live_decode_requirements(
                &caps,
                &layers,
                |name| {
                    probe_and_load_glm_live_program(
                        &programs,
                        name,
                        caps.ranks,
                        |rank, body| {
                            if rank == 1 {
                                anyhow::bail!("cudaSetDevice(1) failed");
                            }
                            Ok(body())
                        },
                        |programs, live_name, pointers| programs.program(live_name, pointers).map(|_| ()),
                    )
                },
                Vec::new,
            )
        };
        assert!(!resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::Auto, true, buckets, eval_rank1_switch_failure, aligned,
        )?);
        let err = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets, eval_rank1_switch_failure, aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("rank 1 device switch failed"), "{err:#}");

        // 6. An ineligible launch (e.g. static W8A8 dense FFN) must not invoke either the
        //    GLM/ML4 live loader or typed `CorePrograms` live binding.
        let mut w8a8 = base_layer(true, true, true, true);
        w8a8.w8a8_mlp = true;
        let ineligible_req = evaluate_glm_live_decode_requirements(
            &caps,
            &[w8a8],
            |name| panic!("ineligible launch must not load live program {name}"),
            || panic!("ineligible launch must not bind typed CorePrograms live twins"),
        );
        assert!(ineligible_req.ineligible.iter().any(|r| r.contains("W8A8")));

        // 7. Structural guard: `bind_core` and `attach_peer_with_exchange` use base-only
        //    loading helpers, never eagerly matching `*_live` twins at startup, and
        //    `live_decode_requirements` binds typed `CorePrograms` live twins per rank.
        let source = include_str!("engine.rs");
        let bind_core_body = source.split("fn bind_core(").nth(1).unwrap()
            .split("fn bind_draft_core_head(").next().unwrap();
        assert!(bind_core_body.contains("admission_base_program(&admission.programs, name)"));
        assert!(!bind_core_body.contains("strip_suffix(\"_live\")"));
        let attach_body = source.split("fn attach_peer_with_exchange(").nth(1).unwrap()
            .split("pub fn context_kv(").next().unwrap();
        assert!(attach_body.contains("startup_base_program(selected, name)"));
        let live_reqs_body = source.split("fn live_decode_requirements(").nth(1).unwrap()
            .split("fn run_on(").next().unwrap();
        assert!(live_reqs_body.contains("bind_core_programs_live_per_rank("));
        Ok(())
    }

    #[test]
    fn bind_core_programs_live_per_rank_isolates_rank1_load_and_switch_failures() -> Result<()> {
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        let (k, n) = (128usize, 256usize);
        let fp8_base = format!("native_attention_n{n}_k{k}_m64");
        let fp8_live = format!("{fp8_base}_live");
        let bf16_base = format!("draft_bf16_k{k}_n{n}");
        let bf16_live = format!("{bf16_base}_live");
        let entries = vec![
            json!({"name": fp8_base, "capacity_rows": 64,
                "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": {"input_features": k, "output_features": n, "output_dtype": "torch.bfloat16",
                    "max_rows": 64, "decode_rows": 64, "scale_block": 128, "storage": "row_major_e4m3",
                    "reduction": "canonical_fp8_gemv64_w8a16"}}),
            json!({"name": fp8_live, "capacity_rows": 64,
                "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}, {"name": "live_rows_ptr"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": {"input_features": k, "output_features": n, "output_dtype": "torch.bfloat16",
                    "max_rows": 64, "decode_rows": 64, "scale_block": 128, "storage": "row_major_e4m3",
                    "reduction": "canonical_fp8_gemv64_w8a16", "live_rows": true}}),
            json!({"name": bf16_base, "capacity_rows": 4096,
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]}}),
            json!({"name": bf16_live, "capacity_rows": 4096,
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}, {"name": "live_rows_ptr"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]], "live_rows": true}}),
        ];
        fixture.register_programs(&library, &entries)?;
        // Fail FP8 live load ONLY on device 1 (rank 1), while device 0 (rank 0) succeeds.
        fixture.fail_program_load(&library, &entries, &fp8_live, Some(1), 209)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;

        let rank_devices = [0i32, 1i32];
        let mut core_programs = vec![
            Some(crate::shared::peer_split::on_device(&library, 0, || {
                super::super::core_runtime::CorePrograms::for_live_bind_test(&programs, &[(k, n)], &[(k, n)])
            })?),
            Some(crate::shared::peer_split::on_device(&library, 1, || {
                super::super::core_runtime::CorePrograms::for_live_bind_test(&programs, &[(k, n)], &[(k, n)])
            })?),
        ];
        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &super::super::core_runtime::glm_projection_thresholds());
        let caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: false,
            ranks: 2,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            context_split: false,
            context_partials: Vec::new(),
            needs_fp8_expert_input: false,
        };
        let all_ok = |_: &str| Ok(());

        // Rank 1 FP8 live CUDA load failure -> Auto falls back, On fails closed naming rank 1 + CUDA 209.
        let auto = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::Auto, true, buckets,
            || evaluate_glm_live_decode_requirements(&caps, &[], all_ok, || {
                bind_core_programs_live_per_rank(&mut core_programs, &programs, DECODE_ROWS, |rank, body| {
                    crate::shared::peer_split::on_device(&library, rank_devices[rank], || Ok(body()))
                })
            }),
            aligned,
        )?;
        assert!(!auto);
        let err = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets,
            || evaluate_glm_live_decode_requirements(&caps, &[], all_ok, || {
                bind_core_programs_live_per_rank(&mut core_programs, &programs, DECODE_ROWS, |rank, body| {
                    crate::shared::peer_split::on_device(&library, rank_devices[rank], || Ok(body()))
                })
            }),
            aligned,
        ).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(&fp8_live) && msg.contains("rank 1:") && msg.contains("CUDA status 209"), "{msg}");

        // Device-switch failure on rank 1 -> Auto falls back, On fails closed naming rank 1 switch failure.
        let err = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets,
            || evaluate_glm_live_decode_requirements(&caps, &[], all_ok, || {
                bind_core_programs_live_per_rank(&mut core_programs, &programs, DECODE_ROWS, |rank, body| {
                    if rank == 1 { anyhow::bail!("cudaSetDevice(1) failed"); }
                    crate::shared::peer_split::on_device(&library, rank_devices[rank], || Ok(body()))
                })
            }),
            aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("rank 1 device switch failed"), "{err:#}");

        // Clearing the rank 1 fault lets both ranks bind cleanly and activate in On.
        fixture.fail_program_load(&library, &entries, &fp8_live, Some(1), 0)?;
        let active = resolve_decode_graph_buckets(
            "glm5", DecodeGraphBuckets::On, true, buckets,
            || evaluate_glm_live_decode_requirements(&caps, &[], all_ok, || {
                bind_core_programs_live_per_rank(&mut core_programs, &programs, DECODE_ROWS, |rank, body| {
                    crate::shared::peer_split::on_device(&library, rank_devices[rank], || Ok(body()))
                })
            }),
            aligned,
        )?;
        assert!(active);
        Ok(())
    }

    #[test]
    fn qualified_auto_captures_buckets_while_unqualified_and_off_never_probe() -> Result<()> {
        assert!(GlmEngine::QUALIFIED);
        assert_eq!(GlmEngine::effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(GlmEngine::effective_mode(DecodeGraphBuckets::Auto, GlmEngine::QUALIFIED), DecodeGraphBuckets::Auto);
        assert_eq!(GlmEngine::effective_mode(DecodeGraphBuckets::On, GlmEngine::QUALIFIED), DecodeGraphBuckets::On);
        assert_eq!(GlmEngine::effective_mode(DecodeGraphBuckets::Off, GlmEngine::QUALIFIED), DecodeGraphBuckets::Off);

        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let probed = Cell::new(false);
        let ready = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        let aligned = |_: &[usize]| Ok(());
        for family in ["glm5", "mistral_large4"] {
            probed.set(false);
            let auto_active = resolve_decode_graph_buckets(
                family,
                GlmEngine::effective_mode(DecodeGraphBuckets::Auto, GlmEngine::QUALIFIED),
                true,
                buckets,
                || {
                    probed.set(true);
                    ready()
                },
                aligned,
            )?;
            assert!(auto_active, "{family} qualified auto must activate when ready");
            assert!(probed.get(), "{family} qualified auto must probe live requirements");

            probed.set(false);
            let unqualified_auto = resolve_decode_graph_buckets(
                family,
                GlmEngine::effective_mode(DecodeGraphBuckets::Auto, false),
                true,
                buckets,
                || {
                    probed.set(true);
                    ready()
                },
                aligned,
            )?;
            assert!(!unqualified_auto, "{family} unqualified auto must stay exact-row");
            assert!(!probed.get(), "{family} unqualified auto must not probe live requirements");

            probed.set(false);
            let off_active = resolve_decode_graph_buckets(
                family,
                GlmEngine::effective_mode(DecodeGraphBuckets::Off, GlmEngine::QUALIFIED),
                true,
                buckets,
                || {
                    probed.set(true);
                    ready()
                },
                aligned,
            )?;
            assert!(!off_active, "{family} off must stay exact-row");
            assert!(!probed.get(), "{family} off must not probe live requirements");

            let auto_missing = resolve_decode_graph_buckets(
                family,
                GlmEngine::effective_mode(DecodeGraphBuckets::Auto, GlmEngine::QUALIFIED),
                true,
                buckets,
                || LiveDecodeRequirements::checked(Vec::new(), vec!["glm_norm_live".into()]),
                aligned,
            )?;
            assert!(!auto_missing, "{family} qualified auto must fall back on a missing twin");

            let auto_ineligible = resolve_decode_graph_buckets(
                family,
                GlmEngine::effective_mode(DecodeGraphBuckets::Auto, GlmEngine::QUALIFIED),
                true,
                buckets,
                || LiveDecodeRequirements::ineligible("static per-tensor W8A8 FFN"),
                aligned,
            )?;
            assert!(!auto_ineligible, "{family} qualified auto must fall back on an ineligible launch");

            let on_active = resolve_decode_graph_buckets(
                family,
                GlmEngine::effective_mode(DecodeGraphBuckets::On, GlmEngine::QUALIFIED),
                true,
                buckets,
                ready,
                aligned,
            )?;
            assert!(on_active, "{family} explicit on must activate when ready");
        }
        Ok(())
    }

    #[test]
    fn ml4_live_requirements_check_w8a8_non_core_ffn_and_non_core_attention_fail_closed() -> Result<()> {
        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &super::super::core_runtime::glm_projection_thresholds());
        let none_present = |n: &str| Err(n.to_owned());

        let ml4_caps = |ranks: usize| GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: true,
            ranks,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 24576,
            moe_intermediate: 6144,
            context_split: false,
            context_partials: Vec::new(),
            needs_fp8_expert_input: true,
        };
        let ml4_layer = |dense: bool, split: bool, owns_kv: bool| {
            let mut layer = base_layer(dense, owns_kv, owns_kv, split);
            layer.owns_kv = owns_kv;
            layer.core_qb = true;
            layer.core_kva = owns_kv;
            layer.core_o = true;
            layer.core_gate = true;
            layer.core_gate_inter = Some(
                (if dense { 24576 } else { 6144 }) / if split { 2 } else { 1 },
            );
            layer
        };

        // 1. ML4 with static W8A8 FFN (`!core_gate && w8a8_mlp`) is ineligible fail-closed:
        //    neither live program loading nor typed CorePrograms live binding runs.
        let mut ml4_w8a8 = ml4_layer(true, false, true);
        ml4_w8a8.core_gate = false;
        ml4_w8a8.core_gate_inter = None;
        ml4_w8a8.w8a8_mlp = true;
        let eval_w8a8 = || {
            evaluate_glm_live_decode_requirements(
                &ml4_caps(1),
                &[ml4_w8a8.clone()],
                |name| panic!("ineligible ML4 W8A8 launch must not probe/load {name}"),
                || panic!("ineligible ML4 W8A8 launch must not bind CorePrograms"),
            )
        };
        let w8a8_req = eval_w8a8();
        assert!(
            w8a8_req.ineligible.iter().any(|r| r.contains("W8A8")),
            "expected W8A8 ineligibility, got {w8a8_req:?}"
        );
        assert!(!resolve_decode_graph_buckets(
            "mistral_large4", DecodeGraphBuckets::Auto, true, buckets, eval_w8a8, aligned,
        )?);
        let err = resolve_decode_graph_buckets(
            "mistral_large4", DecodeGraphBuckets::On, true, buckets, eval_w8a8, aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("W8A8"), "{err:#}");

        // 2. ML4 without core gate falls through in `ffn_on` to `glm[2]_ffn_i{inter}[_bf16]_m64`,
        //    so admission must require the matching `*_live` program (not `ml4_swiglu_*_live`)
        //    and fail closed in `On` / fall back in `Auto` when absent.
        for (dense, split, bf16, expected_ffn) in [
            (true, false, false, "glm_ffn_i24576_m64_live"),
            (true, false, true, "glm_ffn_i24576_bf16_m64_live"),
            (true, true, false, "glm2_ffn_i12288_m64_live"),
            (true, true, true, "glm2_ffn_i12288_bf16_m64_live"),
            (false, false, false, "glm_ffn_i6144_m64_live"),
            (false, false, true, "glm_ffn_i6144_bf16_m64_live"),
            (false, true, false, "glm2_ffn_i3072_m64_live"),
            (false, true, true, "glm2_ffn_i3072_bf16_m64_live"),
        ] {
            let caps = ml4_caps(if split { 2 } else { 1 });
            let mut layer = ml4_layer(dense, split, true);
            layer.core_gate = false;
            layer.core_gate_inter = None;
            layer.bf16_gate_up = bf16;
            let req = evaluate_glm_live_decode_requirements(&caps, &[layer.clone()], none_present, Vec::new);
            assert!(req.ineligible.is_empty(), "{expected_ffn}: {:?}", req.ineligible);
            let missing: BTreeSet<&str> = req.missing.iter().map(String::as_str).collect();
            assert!(
                missing.contains(expected_ffn),
                "expected {expected_ffn} in {missing:?}"
            );
            assert!(
                !missing.iter().any(|n| n.contains("swiglu")),
                "non-core ML4 FFN must not require swiglu: {missing:?}"
            );
            // If only that non-core FFN live twin is missing, Auto falls back and On fails closed.
            let missing_only_ffn = |n: &str| {
                if n == expected_ffn { Err(n.to_owned()) } else { Ok(()) }
            };
            assert!(!resolve_decode_graph_buckets(
                "mistral_large4", DecodeGraphBuckets::Auto, true, buckets,
                || evaluate_glm_live_decode_requirements(&caps, &[layer.clone()], missing_only_ffn, Vec::new),
                aligned,
            )?);
            let err = resolve_decode_graph_buckets(
                "mistral_large4", DecodeGraphBuckets::On, true, buckets,
                || evaluate_glm_live_decode_requirements(&caps, &[layer.clone()], missing_only_ffn, Vec::new),
                aligned,
            ).unwrap_err();
            assert!(err.to_string().contains(expected_ffn), "{err:#}");
        }

        // 3. ML4 non-core attention producers (`q_b`, latent-owning `kv_a`, or `o` missing from
        //    `core`/`attention_native`) must fail closed as ineligible at admission rather than
        //    failing inside `replay_on` during first bucketed capture.
        for (label, mutate, expected_substr) in [
            ("missing core q_b", (|l: &mut GlmLayerLiveSpec| l.core_qb = false) as fn(&mut GlmLayerLiveSpec), "q_b"),
            ("missing core kv_a on latent owner", (|l: &mut GlmLayerLiveSpec| { l.owns_kv = true; l.core_kva = false; }) as fn(&mut GlmLayerLiveSpec), "kv_a"),
            ("missing core o", (|l: &mut GlmLayerLiveSpec| l.core_o = false) as fn(&mut GlmLayerLiveSpec), "o_proj"),
        ] {
            let mut layer = ml4_layer(true, false, true);
            mutate(&mut layer);
            let eval = || {
                evaluate_glm_live_decode_requirements(
                    &ml4_caps(1),
                    &[layer.clone()],
                    |name| panic!("{label}: ineligible ML4 launch must not probe/load {name}"),
                    || panic!("{label}: ineligible ML4 launch must not bind CorePrograms"),
                )
            };
            let req = eval();
            assert!(
                req.ineligible.iter().any(|r| r.contains(expected_substr)),
                "{label}: expected {expected_substr:?} in {:?}", req.ineligible
            );
            assert!(!resolve_decode_graph_buckets(
                "mistral_large4", DecodeGraphBuckets::Auto, true, buckets, eval, aligned,
            )?);
            let err = resolve_decode_graph_buckets(
                "mistral_large4", DecodeGraphBuckets::On, true, buckets, eval, aligned,
            ).unwrap_err();
            assert!(err.to_string().contains(expected_substr), "{label}: {err:#}");
        }

        // Contrast: a latent-borrowing ML4 layer (`owns_kv = false, core_kva = false`) with
        // staged `q_b` and `o` stays eligible and does not require `ml4_rank_pack*_live`.
        let borrower = ml4_layer(false, false, false);
        let borrower_req = evaluate_glm_live_decode_requirements(
            &ml4_caps(1), &[borrower], none_present, Vec::new,
        );
        assert!(borrower_req.ineligible.is_empty(), "{borrower_req:?}");
        assert!(
            !borrower_req.missing.iter().any(|n| n.starts_with("ml4_rank_pack")),
            "latent-borrowing ML4 layer must not require ml4_rank_pack: {:?}", borrower_req.missing
        );
        Ok(())
    }

    /// Admission charges the graph working set of the mode the planner resolves
    /// (`cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_buckets`, before any library
    /// or programs load); the engine charges the mode `set_decode_graph_buckets`
    /// resolves. They agree for every requested mode, graph switch, attention
    /// placement, EXLR8 native flag, and static W8A8 FFN flag when every `*_live`
    /// twin and ABI symbol is present and thresholds align.
    #[test]
    fn planned_bucket_mode_agrees_with_engine_resolver() {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_glm5::{serving_capacity::glm_graphs::glm_buckets, serving_capacity::glm_graphs::GlmBucketEligibility};

        assert!(GlmEngine::QUALIFIED, "GLM 5.3 and ML4 are qualified for bucketed decode graphs");
        let buckets = zero_waste_row_buckets(DECODE_ROWS);
        let all_present = |_: &str| Ok(());
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &super::super::core_runtime::glm_projection_thresholds());
        let caps = GlmLiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            is_ml4: false,
            ranks: 2,
            decode_rows: DECODE_ROWS,
            dense_intermediate: 16384,
            moe_intermediate: 2048,
            context_split: true,
            context_partials: vec![
                "glm_sparse_mla_partial_h0_s2_m64".to_string(),
                "glm_sparse_mla_partial_h32_s2_m64".to_string(),
            ],
            needs_fp8_expert_input: true,
        };

        let mut outcomes = std::collections::BTreeSet::new();
        for decode_rows in [DECODE_ROWS, WIDE_DECODE_ROWS] {
            let buckets = zero_waste_row_buckets(decode_rows);
            let mut caps = caps.clone();
            caps.decode_rows = decode_rows;
            for mode in [DecodeGraphBuckets::Off, DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
                for decode_graphs in [false, true] {
                    for attention in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
                        for exlr8_native in [false, true] {
                            for static_w8a8_mlp in [false, true] {
                                let eligibility = GlmBucketEligibility {
                                    decode_graphs,
                                    decode_rows: decode_rows as u32,
                                    attention,
                                    exlr8_native,
                                    static_w8a8_mlp,
                                };
                                let planned = glm_buckets(mode.into(), eligibility);
                                let effective = GlmEngine::effective_mode(mode, GlmEngine::qualified_for(decode_rows));
                                let layer = GlmLayerLiveSpec {
                                    dense: true,
                                    full_indexer: true,
                                    rope: true,
                                    owns_kv: true,
                                    split: true,
                                    attention_split: true,
                                    w8a8_mlp: static_w8a8_mlp,
                                    core_qa: false,
                                    core_qb: false,
                                    core_kva: false,
                                    core_index_q: false,
                                    core_o: false,
                                    core_gate: false,
                                    core_gate_inter: None,
                                    core_split_o: false,
                                    core_split_down: false,
                                    bf16_q_b: false,
                                    bf16_iq: false,
                                    bf16_o: false,
                                    bf16_gate_up: false,
                                };
                                let engine = resolve_decode_graph_buckets(
                                    "glm5",
                                    effective,
                                    decode_graphs,
                                    buckets,
                                    || {
                                        if let Some(reqs) = glm_live_decode_precheck(
                                            attention == AttentionPlacement::Layers,
                                            exlr8_native,
                                        ) {
                                            return reqs;
                                        }
                                        evaluate_glm_live_decode_requirements(&caps, &[layer.clone()], all_present, Vec::new)
                                    },
                                    aligned,
                                );
                                match engine {
                                    Ok(active) => assert_eq!(
                                        planned, Ok(active),
                                        "rows={decode_rows} {mode:?} graphs={decode_graphs} attn={attention:?} exlr8={exlr8_native} w8a8={static_w8a8_mlp}"
                                    ),
                                    Err(error) => {
                                        assert_eq!(mode, DecodeGraphBuckets::On, "{error:#}");
                                        assert!(
                                            planned.is_err(),
                                            "rows={decode_rows} {mode:?} graphs={decode_graphs} attn={attention:?} exlr8={exlr8_native} w8a8={static_w8a8_mlp}: {error:#}"
                                        );
                                    }
                                }
                                if decode_rows == DECODE_ROWS {
                                    outcomes.insert((format!("{mode:?}"), decode_graphs, planned.ok()));
                                }
                            }
                        }
                    }
                }
            }
        }
        // Wide m128 stays exact-row under Auto until qualified, while On activates.
        assert!(!GlmEngine::qualified_for(WIDE_DECODE_ROWS));
        assert_eq!(glm_buckets(DecodeGraphBuckets::Auto.into(), GlmBucketEligibility::rank_local(true, 128)), Ok(false));
        assert_eq!(glm_buckets(DecodeGraphBuckets::On.into(), GlmBucketEligibility::rank_local(true, 128)), Ok(true));
        // Both outcomes occur under Auto and On with graphs enabled, so the sweep is non-vacuous.
        assert!(outcomes.contains(&("Auto".into(), true, Some(true)))
            && outcomes.contains(&("Auto".into(), true, Some(false))));
        assert!(outcomes.contains(&("On".into(), true, Some(true)))
            && outcomes.contains(&("On".into(), true, None)));
        assert!(outcomes.contains(&("On".into(), false, None))
            && !outcomes.contains(&("On".into(), false, Some(false))));
    }
}

#[cfg(test)]
mod spark_link_teardown_tests {
    use super::*;

    /// Drop-order and terminal-ownership contract for GLM 5.3 / ML4:
    /// - `transport` and `prefill_link` both enable terminal ownership before bootstrap;
    /// - `GlmEngine` declares `prefill_link` before `prefill_slots` and `decode_workspace`;
    /// - `GlmEngine::drop` runs `retire_tp2` under `fatal_drain` whenever `prefill_link` is set;
    /// - `retire_tp2_with` quiesces QPs -> drains streams -> drains copies -> releases & takes
    ///   `prefill_link` before any workspace arena can drop;
    /// - `moe_wave` routes prefill through `send_from` while decode/serial `moe_exchange`
    ///   stays strictly staged.
    #[test]
    fn drop_order_terminal_ownership_and_staged_waves_contract() {
        let engine = include_str!("engine.rs").split("\nmod spark_link_teardown_tests").next().unwrap();
        let fields = engine.split_once("pub struct GlmEngine<'a> {").unwrap().1
            .split_once("\n}\n").unwrap().0
            .lines()
            .filter_map(|line| line.trim().trim_start_matches("pub(super) ").trim_start_matches("pub ")
                .split_once(':').map(|(field, _)| field.to_owned()))
            .filter(|field| !field.starts_with("//"))
            .collect::<Vec<_>>();
        let at = |field: &str| fields.iter().position(|f| f == field).unwrap_or_else(|| panic!("missing {field}"));
        assert!(at("prefill_link") < at("prefill_slots"), "prefill_link must drop before prefill_slots");
        assert!(at("prefill_link") < at("decode_workspace"), "prefill_link must drop before decode_workspace");

        let drop_impl = engine.split("impl Drop for GlmEngine<'_> {").nth(1).unwrap();
        assert!(drop_impl.contains("self.prefill_link.borrow().is_some()"));
        assert!(drop_impl.contains("fatal_drain(self.retire_tp2(), \"GLM peer engine retirement\")"));

        let tp2 = include_str!("engine/tp2.rs");
        let retire = tp2.split("pub(super) fn retire_tp2_with(").nth(1).unwrap()
            .split("pub fn prime_tp2(").next().unwrap();
        assert!(retire.find("terminal_quiesce").unwrap() < retire.find("cuda_stream_synchronize").unwrap());
        assert!(retire.find("cuda_stream_synchronize").unwrap() < retire.find("terminal_drain_copies").unwrap());
        assert!(retire.find("terminal_drain_copies").unwrap() < retire.find("terminal_release").unwrap());
        assert!(retire.find("terminal_release").unwrap() < retire.find("drop(guard.take())").unwrap());

        let glm_mod = include_str!("mod.rs");
        let links_block = glm_mod.split("let mut transport = selected_peers").nth(1).unwrap()
            .split("let runtime = tokio::runtime").next().unwrap();
        assert_eq!(links_block.matches("link.enable_terminal_ownership(self.library.clone())?;").count(), 2,
            "both decode transport and prefill_link must enable terminal ownership");
        let teardown_block = glm_mod.split("let result = body(&engine").nth(1).unwrap()
            .split("std::rc::Rc::into_inner(stream_owner)").next().unwrap();
        assert!(teardown_block.contains("link.terminal_quiesce()?"));
        assert!(teardown_block.contains("link.terminal_release()?"));

        let moe_wave = engine.split("fn moe_wave(").nth(1).unwrap().split("fn wave_staging_bytes(").next().unwrap();
        assert!(moe_wave.contains("transport.send(") && moe_wave.contains("transport.send_from("));
        assert!(moe_wave.contains("if bf16 { None } else { w.wire_request.as_deref() }"),
            "BF16 wire requests must stay host-staged");
        let moe_exchange = engine.split("pub(super) fn moe_exchange(").nth(1).unwrap()
            .split("pub(super) fn moe_skip(").next().unwrap();
        assert!(!moe_exchange.contains("send_from("), "decode/serial moe_exchange must stay strictly staged");
    }

    /// Calls `GlmEngine::prefill_slots_here` directly on a fixture engine:
    /// - GLM 5.3 rank 0 builds ONE shared `RequestPlane` region over `arenas[16]`
    ///   (`wire`, FP8 K32) across every standard serving `(slots, unit)` pair with
    ///   exact per-slot byte offsets and pointers matching `w.wire.buffer`;
    /// - Odd diagnostic units (`unit = 300`) fall back to `None` (staged);
    /// - Peer rank (`rank = 1`) keeps `wire_request == None`;
    /// - Mistral Large 4 (`!cfg.variant.is_glm()`) stays strictly staged (`wire_request == None`).
    #[test]
    fn prefill_slots_here_builds_single_mr_fp8_wire_planes_and_keeps_ml4_and_odd_staged() -> Result<()> {
        use serde_json::json;
        use crate::shared::memory::device::{Allocation, Device, Stream};
        use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 40)?;
        fixture.immediate_copies(&library)?;
        let mk_prog = |name: &str| json!({
            "name": name,
            "capacity_rows": 4096,
            "pointers": [],
            "scalars": [],
            "scratch_bytes_at_capacity": {"scratch": 4096},
            "geometry": {},
        });
        let entries: Vec<_> = [
            "glm_index_producer_m4096", "glm_producer_m4096", "glm_sparse_mla_prefill_m4096",
            "glm_o_m4096", "glm_ffn_i2048_m4096", "glm_ffn_i12288_m4096",
            "glm_index_topk_prefill_m4096",
            "ml4_sparse_mla_prefill_m4096", "ml4_sparse_mla_nope_prefill_m4096",
            "ml4_index_topk_prefill_m4096",
        ].into_iter().map(mk_prog).collect();
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        let device = Device { library: &library, id: 0 };

        let build_engine = |cfg: GlmDsaConfig, unit: usize, slots: usize| -> Result<(GlmEngine<'_>, tempfile::NamedTempFile)> {
            let glm_cfg = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config())?;
            let table = tempfile::NamedTempFile::new()?;
            table.as_file().set_len((cfg.hidden * 2) as u64)?;
            let (embedding, ()) = TokenEmbedding::load(&library, EmbedSource {
                path: table.path().to_owned(), offset: 0, vocab: 1, hidden: cfg.hidden,
                snapshot: None, tensor_name: "embed".into(),
            }, EmbedPlacement::Gpu, || Ok(()))?;
            let weights = GlmWeights {
                layers: Vec::new(),
                norm: DeviceAllocation::from_allocation(Allocation::new(device, 256, crate::shared::memory::TEST)?),
                head: super::super::weights::GlmHead::Bf16(
                    DeviceAllocation::from_allocation(Allocation::new(device, 256, crate::shared::memory::TEST)?),
                ),
                rope_alpha: None,
            };
            let max_context = 64usize;
            let cos_sin = DeviceAllocation::from_allocation(
                Allocation::new(device, max_context * glm_cfg.qk_rope_head_dim * 4, crate::shared::memory::TEST)?,
            );
            let depth = crate::shared::prefill_depth::PrefillDepth { unit_rows: unit, waves: slots };
            let mut engine = GlmEngine::new(&library, &programs, glm_cfg, weights, Rc::new(Stream::new(device)?),
                max_context, unit, 4, embedding, depth, None, cos_sin)?;
            engine.cfg = cfg;
            Ok((engine, table))
        };

        let glm_cfg = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config())?;
        let widths = cuteafd_loader_glm5::placement::families::glm5::step_row_widths(&glm_cfg, true, false, false);
        assert_eq!(widths[16].0, "wire");
        let wire_width = widths[16].1 as usize;

        for slots in 1..=4usize {
            for unit in [64usize, 256, 2048, 2752, 4096] {
                let (engine, _table) = build_engine(glm_cfg.clone(), unit, slots)?;
                let reserve = cuteafd_loader_glm5::placement::families::glm5::prefill_span(unit as u64, slots as u64) as usize;
                let expected_views = cuteafd_loader_glm5::placement::families::glm5::slot_views(unit as u64, slots as u64);
                let views = engine.prefill_slots_here(0)?;
                assert_eq!(views.len(), slots);
                let shared_ptr = views[0].wire_request.as_ref()
                    .unwrap_or_else(|| panic!("GLM 5.3 {slots}x{unit} slot 0 must build FP8 wire RequestPlane"))
                    .region().ptr;
                for (slot, (view, rows)) in views.iter().zip(&expected_views).enumerate() {
                    let first = rows.start as usize;
                    let len = (rows.end - rows.start) as usize;
                    let rp = view.wire_request.as_ref()
                        .unwrap_or_else(|| panic!("GLM 5.3 {slots}x{unit} slot {slot} missing wire_request"));
                    assert_eq!(rp.region().ptr, shared_ptr, "all slots must share one MR region");
                    assert_eq!(rp.region().bytes, reserve * wire_width);
                    assert_eq!(rp.offset(), first * wire_width);
                    assert_eq!(rp.slice().ptr, view.wire.buffer.ptr);
                    assert_eq!(rp.slice().bytes, len * wire_width);
                }
            }
        }

        // Peer rank (rank 1) keeps wire_request == None.
        let (peer_engine, _table) = build_engine(glm_cfg.clone(), 2048, 2)?;
        let peer_views = peer_engine.prefill_slots_here(1)?;
        assert_eq!(peer_views.len(), 2);
        assert!(peer_views.iter().all(|v| v.wire_request.is_none()));

        // Odd diagnostic unit (`300 * 6336 % 4096 == 2560`) falls back cleanly to staged.
        assert_ne!((300 * wire_width) % 4096, 0);
        let (odd_engine, _table) = build_engine(glm_cfg, 300, 1)?;
        let odd_views = odd_engine.prefill_slots_here(0)?;
        assert_eq!(odd_views.len(), 1);
        assert!(odd_views[0].wire_request.is_none());

        // Mistral Large 4 (`!cfg.variant.is_glm()`) stays strictly host-staged on every slot.
        let ml4_cfg = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::mistral_large4_config())?;
        assert!(!ml4_cfg.variant.is_glm());
        let (ml4_engine, _table) = build_engine(ml4_cfg, 2048, 2)?;
        let ml4_views = ml4_engine.prefill_slots_here(0)?;
        assert_eq!(ml4_views.len(), 2);
        assert!(ml4_views.iter().all(|v| v.wire_request.is_none()));
        Ok(())
    }
}

#[cfg(test)]
#[path = "engine/usage_tests.rs"]
mod usage_tests;
