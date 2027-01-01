//! Shared hybrid Qwen coordinator with checkpoint-specific native program bindings.
//!
//! Four hyper-connection streams (BF16 `[rows, 4, H]`) run through every
//! layer: the attention site's input (`hc_pre`, or the previous layer's fused
//! `hc_post_pre`), the attention sublayer, `hc_post_pre` into the streams and
//! onto the MLP site, the MoE, and the next fused post/pre (`hc_post` after
//! the last layer, then the stream mixer `head` and lm_head). PLE (layer 1)
//! adds its n-gram features to the streams before that layer's attention site.
//!
//! Attention: Gated DeltaNet layers keep per-sequence FP32 recurrent state
//! and short-conv state (the last three q/k/v inputs) in slot pools, one slot
//! per sequence shared by every GDN layer (and the PLE conv state); full
//! attention layers keep BF16 K/V records in 64-row pages and one pooled index
//! key per completed 4-token block in pool pages (64 blocks per page). The raw
//! index keys of a sequence's open block live in its slot's index tail; a
//! speculative step records its rows' keys instead, and the commit rebuilds
//! the tails from the accepted ones. Up to 2051 visible tokens every
//! token is attended; past that the top 512 blocks (qwen4_index_topk) expand
//! to tokens plus the open tail block.
//!
//! MoE: FP32 router logits, the native softmax top-10 (logits and weights
//! rounded to BF16 as the reference), the shared expert with its sigmoid
//! gate, and routed experts on this GPU (FP8/NVFP4 packages fully resident
//! by default, EXL3 packages with their admitted resident window) or on the Sparks.
use super::programs::{prefix, FixedProgram};
use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
use super::weights::{MtpFeedback, Qwen4Head, Qwen4Layer, Qwen4Weights};
use crate::shared::experts::fp8::Fp8Experts;
use crate::shared::experts::rtx::owner_tp2::OwnerTp2;
use crate::shared::index_tail::{IndexTailLayout, IndexTails};
use crate::shared::launch_grid::Fp8QuantizeGrid;
use cuteafd_ffi::expert_usage::UsagePhase;
use crate::shared::memory::{HostAllocation, Tag};
use crate::shared::qwen::{GdnBank, LayerStateMap, REPLAY_ROWS};
use crate::shared::memory::device::{Allocation, Device, DeviceOwner};
use std::rc::Rc;
use crate::shared::token_io::{DeviceLogits, TokenEmbedding};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Programs, Scalar, VocabularyHead, VOCABULARY_HEAD_WORKSPACE};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors;
use cuteafd_loader_qwen4::{families::qwen4::NgramHistory, families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
use crate::shared::spark_intake::SparkLink;
use cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
use cuteafd_transport::{
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
};
use std::cell::{Cell, RefCell};
use crate::shared::decode_graph::GraphBank;
use std::ffi::c_void;
use std::sync::Arc;

type Dev<'a> = Rc<Allocation<'a>>;

#[path = "engine_compact.rs"]
mod compact;
#[path = "engine_heads.rs"]
mod heads;
#[path = "engine_speculation.rs"]
mod speculation;
pub(super) use speculation::verify_widths;
pub use heads::HeadSplit;
pub(crate) use heads::head_split_needs_copy_streams;
#[cfg(test)]
pub(super) use heads::tests::{
    qwen4_moe_head_split_manifest, qwen4_moe_test_config, PROGRAMS as FLASH_TEST_PROGRAMS,
};

pub const PAGE_ROWS: usize = 64;
/// Views are 256-byte aligned; `PAGE_ROWS` rows of every supported record size
/// (1040, 2048, 1072, 816 or 560 bytes) total a multiple of 256 bytes.
const INDEX_DIM_BYTES: usize = INDEX_DIM * 2;

/// Bytes of one K/V record, and of a page of [`PAGE_ROWS`] records (with its block headers on BMS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvWidth { pub record: usize, pub page: usize }

/// One full-attention layer's paged cache on one GPU: K/V records and pooled block keys.
#[derive(Clone, Copy)]
pub struct PagedCache { pub width: KvWidth, pub planes: [cuteafd_ffi::CuteafdDeviceBuffer; 2] }

/// One pooled record set's physical request: the KV records, then the pooled
/// block keys at an aligned offset. One arena per record set, so admission
/// prices a single cudaMalloc rounding for the set instead of one per part
/// (`qwen4.rs` `pooled_backing`).
fn record_arena_bytes(pages: usize, pool_pages: usize, kv_page_bytes: usize) -> Result<(usize, usize)> {
    pages.checked_mul(kv_page_bytes)
        .zip(pool_pages.checked_mul(PAGE_ROWS * INDEX_DIM_BYTES))
        .ok_or_else(|| anyhow::anyhow!("Qwen record arena overflow"))
}

/// The program that rebuilds an owner's index tails after a speculative step of up to `decode_rows` rows.
fn index_commit(decode_rows: usize) -> FixedProgram {
    if decode_rows <= DECODE_ROWS { FixedProgram::IndexCommit } else { FixedProgram::IndexCommit128 }
}

/// The MTP layer's tails: its canonical ones, and the copy its chained drafts advance.
const MTP_TAIL: usize = 0;
const MTP_DRAFT_TAIL: usize = 1;

/// `layers` owner-local full-attention layers' tails of raw BF16 index keys.
fn index_tail_layout(layers: usize, slots: usize) -> IndexTailLayout {
    IndexTailLayout { layers, slots, row_bytes: INDEX_DIM_BYTES }
}

/// Rows of the decode-shaped programs (`_m64`).
/// Parts of the Qwen4 MoE split-K router that `router_partials` writes and the fused
/// decode select folds; `programs.rs` pins it to the program geometry (#552 stage 3).
pub const ROUTER_SPLITS: usize = 4;
pub const DECODE_ROWS: usize = cuteafd_loader_qwen4::families::qwen4::VERIFY_ROWS;
use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::QwenGraphShapeKey, serving_capacity::qwen_graphs::QWEN_MIN_PAGE_STRIDE};

/// Selected-slot row width of the sparse attention (2048 + 3, padded to 64).
pub const SPARSE_TOPK: usize = 2112;
/// BF16 index-key width, independent of the K/V record format.
pub const INDEX_DIM: usize = 128;
const MAX_RANKS: usize = crate::shared::spark_intake::MAX_INTAKE_RANKS;
const HC: usize = 4;
/// Tokens per QSA index block, and blocks per pool-cache page.
pub const BLOCK: usize = 4;
const POOL_PAGE_TOKENS: usize = BLOCK * PAGE_ROWS;
/// Record pages per allocation unit: a unit is four consecutive 64-row record pages (256 tokens)
/// and the pool-cache page of the same index (64 blocks of 4 tokens), so one refcounted unit
/// index names every paged byte of 256 positions (the prefix cache's page).
pub const UNIT_PAGES: usize = BLOCK;
pub const UNIT_ROWS: usize = POOL_PAGE_TOKENS;
/// Most rows one launch of the E4M3 head (`qwen4_head_fp8`) takes; wider
/// logits calls run it in spans of this many rows.
pub const FP8_HEAD_ROWS: usize = 64;

/// `(first row, rows)` spans of at most [`FP8_HEAD_ROWS`] covering `rows` logits rows.
pub fn fp8_head_spans(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows).step_by(FP8_HEAD_ROWS).map(move |first| (first, FP8_HEAD_ROWS.min(rows - first)))
}

/// Widest checkpoint-native wire geometry, with no expert layer or dummy rows.
pub fn spark_session_shape(cfg: &Qwen4Config, rows: usize, bf16: bool)
    -> Result<cuteafd_transport::SparkSessionShape> {
    let dtype = if bf16 { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 };
    let mut shape = cuteafd_transport::SparkSessionShape::new(rows as u32, cfg.hidden as u32, cfg.topk as u32, dtype)?;
    shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(shape)
}

/// Target rows a sequence may hold for its MTP canonical history before the
/// next draft step (the MTP stash, per state slot).
pub const MTP_PENDING_ROWS: usize = 64;

/// The graph check's wide plain steps (prompt rows, sequences): the EXL3 packages' 16- and 80-row capacities, a full
/// step, and a full step past the dense context, where full attention selects its blocks.
const WIDE_GRAPH_CHECKS: [(usize, usize); 4] = [(32, 16), (32, 32), (32, 64), (2100, 64)];

fn remote_front_plane_bytes(rows: usize, hidden: usize, topk: usize, bf16: bool) -> [usize; 3] {
    let input = if bf16 { hidden * 2 } else { hidden + hidden / 32 };
    [rows * input, rows * topk * 4, rows * topk * 4]
        .map(|bytes| bytes.next_multiple_of(16))
}

/// The MTP layer stays resident locally even when backbone experts run on Sparks.
pub enum MtpExperts<'a> {
    Whole(crate::shared::experts::rtx::pair::Whole<'a>),
    Tp2(RefCell<OwnerTp2<'a>>),
    Fp8(Fp8Experts<'a>),
    Exl3(RefCell<crate::shared::experts::exl3::local::LocalExperts<'a>>),
}
impl MtpExperts<'_> {
    pub fn wire(&self) -> bool {
        match self {
            Self::Whole(whole) => whole.uses_fp8_input(),
            Self::Tp2(pair) => pair.borrow().wire,
            Self::Fp8(_) => false,
            Self::Exl3(_) => true,
        }
    }
    pub fn layers(&self) -> Option<Vec<usize>> {
        match self {
            Self::Whole(whole) => Some(whole.layers.clone()),
            Self::Tp2(pair) => Some(pair.borrow().experts[0].layers().to_vec()),
            Self::Fp8(_) | Self::Exl3(_) => None,
        }
    }
}

/// Resident routed layers, independent of any Spark fallback.
pub enum LocalRouted<'a> {
    Whole(crate::shared::experts::rtx::pair::Whole<'a>),
    Tp2(RefCell<OwnerTp2<'a>>),
    /// `ATTENTION_PLACEMENT=heads`: both GPUs run every layer and sum their partials.
    Heads(HeadSplit<'a>),
}
impl LocalRouted<'_> {
    pub fn layers(&self) -> Vec<usize> {
        match self { Self::Whole(whole) => whole.layers.clone(),
            Self::Tp2(pair) => pair.borrow().experts[0].layers().to_vec(), Self::Heads(split) => split.layers() }
    }
    fn wire(&self) -> bool {
        match self { Self::Whole(whole) => whole.uses_fp8_input(), Self::Tp2(pair) => pair.borrow().wire,
            Self::Heads(split) => split.uses_fp8_input() }
    }
    fn group_rows(&self, rows: usize) -> Result<usize> {
        match self {
            Self::Whole(whole) => whole.group_rows(rows),
            Self::Heads(split) => split.group_rows(rows),
            Self::Tp2(pair) => {
                let pair = pair.borrow();
                let group = pair.experts[0].group_rows(rows)?;
                ensure!(pair.experts[1].group_rows(rows)? == group, "Qwen TP2 grouping differs");
                Ok(group)
            }
        }
    }
    fn weight_read_bytes(&self) -> Result<usize> {
        match self { Self::Whole(whole) => whole.weight_read_bytes(),
            Self::Tp2(pair) => pair.borrow().experts.iter().map(|rank| rank.weight_read_bytes())
                .collect::<Result<Vec<_>>>()?.into_iter().max().context("Qwen TP2 ranks missing"),
            Self::Heads(split) => split.weight_read_bytes() }
    }
}

/// All-local and all-Spark are endpoints of the same admitted hybrid.
pub struct HybridExperts<'a> {
    /// First before `local`: `OnlineStepDriver`'s `GpuRepackExecutor` drops before the weight arena.
    pub partial: Option<RefCell<super::expert_cache::PartialExpertCache<'a>>>,
    pub local: Option<LocalRouted<'a>>,
    pub local_layers: Vec<usize>,
    pub transport: Vec<RefCell<SparkLink<'a>>>,
    pub mtp: Option<MtpExperts<'a>>,
    /// A zero-local dual still needs abort words for its attention hops.
    pub terminal: Option<crate::shared::peer_split::PeerExchange<'a>>,
}
impl HybridExperts<'_> {
    pub fn local_layer(&self, layer: usize) -> bool { self.local_layers.binary_search(&layer).is_ok() }
    pub(super) fn spark_world_size(&self) -> usize {
        self.transport.first().map_or(0, |link| link.borrow().world_size())
    }
    fn with_peer<T>(&self, body: impl FnOnce(&crate::shared::peer_split::PeerExchange<'_>) -> Result<T>) -> Result<Option<T>> {
        match &self.local {
            Some(LocalRouted::Tp2(pair)) => body(&pair.borrow().exchange).map(Some),
            Some(LocalRouted::Heads(split)) => body(&split.exchange).map(Some),
            _ => self.terminal.as_ref().map(body).transpose(),
        }
    }
    /// Visits every active TP2 peer exchange (target/terminal, head-split routes and TP2 MTP) for liveness,
    /// abort publication, and terminal completion.
    fn for_each_peer(&self, mut body: impl FnMut(&crate::shared::peer_split::PeerExchange<'_>) -> Result<()>) -> Result<()> {
        self.with_peer(&mut body)?;
        if let Some(LocalRouted::Heads(split)) = &self.local {
            if let Some(pair) = &split.pair {
                body(&pair.routes)?;
            }
        }
        if let Some(MtpExperts::Tp2(pair)) = &self.mtp {
            body(&pair.borrow().exchange)?;
        }
        Ok(())
    }
}

pub enum Experts<'a> {
    Hybrid(HybridExperts<'a>),
    /// Plumbing diagnostics, never a production expert source.
    SharedOnly,
}

/// Appends one row's page list padded with zeros (or cut) to `stride` entries,
/// without a per-row allocation.
fn extend_padded(table: &mut Vec<i32>, pages: &[i32], stride: usize) {
    let kept = pages.len().min(stride);
    table.extend_from_slice(&pages[..kept]);
    table.resize(table.len() + stride - kept, 0);
}

/// Host tables of one step.
#[derive(Default, Clone)]
struct StepTables {
    decode: bool,
    header: Option<cuteafd_ffi::DecodeStepHeader>,
    /// A speculative verify: GDN and PLE record replay inputs instead of
    /// advancing their state (`commit` applies the accepted rows).
    spec: bool,
    positions: Vec<i64>,
    rope_positions: Vec<[i32; 3]>,
    block_rope_positions: Vec<[i32; 3]>,
    /// K/V record slot per row.
    kv_slots: Vec<i64>,
    /// GDN / PLE state and index tail slot per row.
    slots: Vec<i32>,
    /// First step row of each row's sequence.
    seq_first: Vec<i32>,
    /// Pool index-cache slot of the block a row completes, else -1.
    pool_slots: Vec<i64>,
    /// Complete blocks each row sees.
    cache_lengths: Vec<i32>,
    /// Record pages and pool pages: one shared table (prefill) or one padded row per step row.
    page_table: Vec<i32>,
    pool_table: Vec<i32>,
    /// Row stride of the page tables (0: every row reads one shared table).
    page_stride: usize,
    pool_stride: usize,
    /// Pages of the shared table (prefill) or of each padded row (decode).
    page_width: usize,
    pool_width: usize,
    /// Whether any row sees more than 2051 tokens (the block top-k runs).
    long: bool,
    /// PLE table rows [rows, 16].
    ple_ids: Vec<i64>,
}

impl crate::shared::mapped_table::RowSource for StepTables {
    fn units(&self) -> usize { 1 }
    fn rows(&self, unit: usize) -> &[i64] { assert_eq!(unit, 0); &self.ple_ids }
}

/// Executed extent of the last successful verify, keyed by the scheduler's real rows and mode.
#[derive(Default)]
struct LastVerify(Cell<Option<(usize, bool, usize)>>);

impl LastVerify {
    fn clear(&self) {
        self.0.set(None);
    }

    fn completed(&self, rows: usize, tables: &StepTables) {
        self.0.set(Some((rows, tables.spec, tables.positions.len())));
    }

    fn rows_for(&self, rows: usize, speculative: bool) -> usize {
        match self.0.get() {
            Some((live, spec, executed)) if (live, spec) == (rows, speculative) => executed,
            _ => rows,
        }
    }
}

impl StepTables {
    fn check_workspace_rows(&self, workspace_rows: usize) -> Result<()> {
        let staged = self.positions.len();
        ensure!(staged <= workspace_rows && self.kv_slots.len() == staged,
            "Qwen step has {staged} staged rows and {} KV slots for a {workspace_rows}-row workspace", self.kv_slots.len());
        if let Some(header) = self.header {
            ensure!(header.bucket_rows as usize == staged && header.live_rows <= header.bucket_rows,
                "Qwen decode header {}/{} disagrees with {staged} staged rows", header.live_rows, header.bucket_rows);
        }
        Ok(())
    }

    /// Keep the mapped PLE gather and embedding upload at their real token counts.
    /// Only device metadata read by bucketed layer programs needs sentinel rows.
    fn pad_decode(&mut self, bucket: usize) -> Result<()> {
        let live = self.positions.len();
        ensure!(self.decode && live > 0 && live <= bucket, "invalid Qwen decode extent {live}/{bucket}");
        self.header = Some(cuteafd_ffi::DecodeStepHeader::new(live, bucket, self.spec)?);
        for row in live..bucket {
            let mask = crate::shared::decode_graph::masked_row(row);
            self.positions.push(mask.position);
            self.rope_positions.push([0; 3]);
            self.block_rope_positions.push([0; 3]);
            self.kv_slots.push(mask.kv_slot);
            self.slots.push(mask.state_slot);
            self.seq_first.push(mask.seq_first);
            self.pool_slots.push(mask.pool_slot);
            self.cache_lengths.push(mask.cache_length);
            self.page_table.extend(std::iter::repeat_n(0, self.page_stride));
            self.pool_table.extend(std::iter::repeat_n(0, self.pool_stride));
        }
        Ok(())
    }

    fn unit(&self, rows: std::ops::Range<usize>, ple_rows: usize, dense_context: usize) -> Self {
        let n = rows.len();
        let positions = self.positions[rows.clone()].to_vec();
        Self { long: positions.iter().any(|&p| p as usize + 1 > dense_context), positions,
            rope_positions: self.rope_positions[rows.clone()].to_vec(),
            block_rope_positions: self.block_rope_positions[rows.clone()].to_vec(),
            kv_slots: self.kv_slots[rows.clone()].to_vec(), slots: self.slots[rows.clone()].to_vec(),
            seq_first: vec![0; n], pool_slots: self.pool_slots[rows.clone()].to_vec(),
            cache_lengths: self.cache_lengths[rows.clone()].to_vec(),
            page_table: self.page_table.clone(), pool_table: self.pool_table.clone(),
            page_width: self.page_width, pool_width: self.pool_width,
            ple_ids: self.ple_ids[rows.start * ple_rows..rows.end * ple_rows].to_vec(),
            ..Default::default() }
    }
}

/// A sequence's allocation units (and the record and pool pages they expand to), its GDN/PLE
/// state slot, its length, the rows its state holds and its n-gram history.
#[derive(Debug, Clone)]
pub struct Qwen4Placement {
    pub units: Vec<u32>,
    pub pages: Vec<i32>,
    pub pool_pages: Vec<i32>,
    pub slot: i32,
    pub len: usize,
    /// Rows the GDN recurrent/conv and PLE conv state has consumed: `len` after a prefill or a
    /// plain verify; a speculative verify leaves it until the kept rows are committed and the
    /// placement rewound ([`Qwen4Engine::rewind`]).
    pub state_len: usize,
    /// Contiguous canonical MTP rows; proposals and pending hidden rows do not count.
    pub mtp_frontier: std::cell::Cell<usize>,
    pub mtp_snapshot_pending: std::cell::Cell<bool>,
    pub history: NgramHistory,
    /// Request metadata from native ids/span grids, recomputed on prefix restore.
    /// Never radix keys; rotary coordinates never change logical cache rows.
    pub rope: cuteafd_loader_io::media::rope::RopePositions,
    pub media: Option<cuteafd_engine::media::RequestMedia>,
}

impl Qwen4Placement {
    /// A fresh sequence over `units` with state slot `slot` and n-gram history `history`.
    pub fn new(units: Vec<u32>, slot: i32, history: NgramHistory) -> Self {
        let pages = units.iter().flat_map(|&u| (0..UNIT_PAGES as i32).map(move |i| u as i32 * UNIT_PAGES as i32 + i))
            .collect();
        let pool_pages = units.iter().map(|&u| u as i32).collect();
        Self { units, pages, pool_pages, slot, len: 0, state_len: 0, mtp_frontier: Default::default(), mtp_snapshot_pending: Default::default(), history, rope: Default::default(), media: None }
    }

    /// Appends freshly reserved units (a decode top-up) with their record and pool pages.
    pub fn extend(&mut self, units: &[u32]) {
        self.pages.extend(units.iter().flat_map(|&u| (0..UNIT_PAGES as i32).map(move |i| u as i32 * UNIT_PAGES as i32 + i)));
        self.pool_pages.extend(units.iter().map(|&u| u as i32));
        self.units.extend_from_slice(units);
    }

    pub(super) fn packed_table_entries(&self) -> [usize; 2] {
        [self.pages.len(), self.pool_pages.len()]
    }

    pub fn record(&self, position: usize) -> Result<i64> {
        let page = *self.pages.get(position / PAGE_ROWS).context("position past the sequence's pages")?;
        Ok(i64::from(page) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64)
    }

    /// Pool-cache slot of the block `position` completes, or -1.
    pub fn pool_slot(&self, position: usize) -> Result<i64> {
        if position % BLOCK != BLOCK - 1 {
            return Ok(-1);
        }
        let page = *self.pool_pages.get(position / POOL_PAGE_TOKENS).context("position past the pool pages")?;
        Ok(i64::from(page) * PAGE_ROWS as i64 + ((position / BLOCK) % PAGE_ROWS) as i64)
    }
}

/// Validate the complete retained Whole256 placement even on a short call
/// which seals nothing, or on an all-GDN diagnostic with no seal consumers.
fn validate_prepared_placement(p: &Qwen4Placement, end: usize, slots: usize, pages: usize, pool_pages: usize) -> Result<()> {
    ensure!(p.slot >= 0 && (p.slot as usize) < slots, "Qwen prepared BMS slot outside admission");
    ensure!(end.div_ceil(UNIT_ROWS) <= p.units.len() && p.units.len().checked_mul(UNIT_PAGES) == Some(p.pages.len())
        && p.pool_pages.len() == p.units.len(), "Qwen prepared BMS Whole256 table extent");
    let mut seen = std::collections::BTreeSet::new();
    for (index, &unit) in p.units.iter().enumerate() {
        let unit = usize::try_from(unit)?;
        ensure!(unit < pool_pages && seen.insert(unit) && p.pool_pages[index] == i32::try_from(unit)?,
            "Qwen prepared BMS invalid/aliased pool unit");
        let first = unit.checked_mul(UNIT_PAGES).context("Qwen Whole256 page overflow")?;
        for row in 0..UNIT_PAGES {
            let page = first.checked_add(row).context("Qwen Whole256 page overflow")?;
            ensure!(page < pages && p.pages[index * UNIT_PAGES + row] == i32::try_from(page)?,
                "Qwen prepared BMS record table differs from Whole256 unit");
        }
    }
    Ok(())
}

/// Complete pure producer plan, kept independently of the number of live wave slots.
struct PreparedPrefillPlan {
    units: Option<Vec<crate::shared::prefill_pipeline::Unit>>,
    lead: Option<usize>,
    members: Vec<super::bms::ActivePrefill>,
}

fn plan_prepared_prefill(p: &Qwen4Placement, rows: usize, span: usize, context: usize,
    shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>, use_units: bool,
    resident: usize, layers: usize, slots: usize, pages: usize, pool_pages: usize) -> Result<PreparedPrefillPlan> {
    let start = p.len;
    let unit_rows = cuteafd_loader_qwen4::families::qwen4::bms_launch_rows(span, shape);
    validate_prefill_span(rows, start, if use_units { span } else { unit_rows }, context)?;
    let end = start.checked_add(rows).context("Qwen prepared prefill overflow")?;
    validate_prepared_placement(p, end, slots, pages, pool_pages)?;
    let (units, lead, ranges) = if use_units {
        let shape = shape.context("Qwen prepared unit shape absent")?.validate()?;
        ensure!(usize::try_from(shape.slot_rows())? == span, "Qwen prepared span differs from unit shape");
        let mut units = crate::shared::bms_seal::call_units(true, start, rows, shape.unit_rows as usize, 1, resident)?;
        for unit in &mut units { unit.slot = unit.index % shape.waves as usize; }
        let ranges = units.iter().map(|u| start + u.rows.start..start + u.rows.end).collect::<Vec<_>>();
        (Some(units), None, ranges)
    } else {
        let first = if start % cuteafd_core::KV_BMS_SEAL_ROWS != 0 {
            cuteafd_core::prefill_unit_end(start, end, unit_rows)?
        } else { end };
        let lead = (first < end).then_some(first - start);
        let mut ranges = vec![start..first];
        // The direct hooked partial model intentionally returns None after the lead.
        if lead.is_some() && resident == layers { ranges.push(first..end); }
        (None, lead, ranges)
    };
    let members = ranges.into_iter().map(|unit| {
        // Validate pure rope/media extents before any issue; rows() mutates PLE history.
        for position in unit.clone() {
            p.rope.at(position)?;
            p.rope.at(position - position % BLOCK)?;
        }
        embedding_media(&[(p, unit.start, unit.len())])?;
        let sealer = super::bms::unit_sealer(p.slot, &p.units, UNIT_ROWS, unit.clone(), end)?;
        Ok(super::bms::ActivePrefill { unit, call_end: end, sealer })
    }).collect::<Result<Vec<_>>>()?;
    Ok(PreparedPrefillPlan { units, lead, members })
}

struct PreparedExecution<'p, 's, 'a> {
    plan: &'p PreparedPrefillPlan,
    scope: Option<&'p crate::shared::bms_kernels::PreparedScope<'s, 'a>>,
}
impl<'p, 's, 'a> PreparedExecution<'p, 's, 'a> {
    fn visit(&self, index: usize) -> Result<super::bms::PreparedVisit<'_, 's, 'a>> {
        Ok(super::bms::PreparedVisit { active: self.plan.members.get(index).context("Qwen prepared member missing")?,
            member: index, scope: self.scope })
    }
}

/// Pack media rows in the same order as native token gathers (MTP uses p+1).
fn embedding_media(groups: &[(&Qwen4Placement, usize, usize)]) -> Result<cuteafd_engine::media::MediaChunk> {
    let mut packed = cuteafd_engine::media::MediaChunk::default();
    let mut offset = 0usize;
    for &(placement, start, rows) in groups {
        if let Some(media) = placement.media.as_ref().filter(|media| media.needed(start, start + rows).next().is_some()) {
            let mut chunk = cuteafd_engine::media::MediaChunk::default();
            media.write_chunk(start, start + rows, &mut chunk)?;
            packed.indices.extend(chunk.indices.iter().map(|&index| index + offset as u32));
            packed.features.extend(chunk.features);
        }
        offset += rows;
    }
    Ok(packed)
}

fn mtp_embedding_media(groups: &[MtpGroup<'_>]) -> Result<cuteafd_engine::media::MediaChunk> {
    let rows: Vec<_> = groups.iter().flat_map(|group| group.rows.iter()
        .map(move |row| (group.placement, row.position + 1, 1))).collect();
    embedding_media(&rows)
}

/// The n-gram history after `tokens` (the PLE hash's context is a pure function of the token ids:
/// their last `ngram_size - 1`, EOS before the first).
pub fn history_of(cfg: &Qwen4Config, tokens: &[u32]) -> NgramHistory {
    ngram_history(cfg.eos, cfg.ngram_size, tokens)
}

fn ngram_history(eos: u32, ngram_size: usize, tokens: &[u32]) -> NgramHistory {
    let context = ngram_size - 1;
    let mut history = vec![eos; context];
    history.extend_from_slice(&tokens[tokens.len().saturating_sub(context)..]);
    NgramHistory(history.split_off(history.len() - context))
}

/// Per-unit prefill row width (`prefill_shape.unit_rows` when unit prefill is active,
/// otherwise the monolithic `prefill_rows`).
pub(super) fn prefill_unit_rows_for(
    prefill_rows: usize,
    prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
) -> usize {
    prefill_shape.map_or(prefill_rows, |shape| shape.unit_rows as usize)
}

/// Packed prefill limits. `packs` is the shared `qwen4::packs_prefill`
/// predicate (host pricing and admission use the same one). One owner packs
/// without residual hops; two MoE owners pack across their admitted hop link
/// (`PackedHooks` leases both owners' decode page tables). Anything else runs
/// prompts singly through `UnitHooks` / `run_prefill_units`.
#[allow(clippy::too_many_arguments)]
pub(super) fn packed_limits_for(
    owners: usize,
    has_hops: bool,
    packs: bool,
    prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
    prefill_rows: usize,
    packed_row_cap: Option<usize>,
    has_mtp: bool,
    max_context: usize,
    has_block_drafter: bool,
) -> Option<crate::shared::prefill_packing::Limits> {
    if !packs || has_hops != (owners == 2) {
        return None;
    }
    let rows = prefill_shape.map_or(prefill_rows, |s| s.unit_rows as usize);
    Some(crate::shared::prefill_packing::Limits {
        rows: packed_row_cap.unwrap_or(rows),
        chunk_rows: if has_mtp && prefill_shape.is_none() {
            MTP_PENDING_ROWS.min(rows)
        } else {
            rows
        },
        max_context,
        taps: has_block_drafter.then_some(crate::shared::speculation::dflash::TAP_ROWS),
    })
}

/// Actual future host owners against the admitted recipe owners (see
/// `Qwen4Engine::admit_host_memory`); `units` is the engine's pool pages.
pub(super) fn validate_admitted_host(host: &cuteafd_loader_qwen4::placement::families::qwen4::QwenHost,
    tables: &[(String, u64)], prefix_bytes: u64, units: u64) -> Result<()> {
    let mut logits = 0u64;
    for (name, bytes) in tables {
        let parts: Vec<_> = name.split('/').collect();
        let bound = match parts.as_slice() {
            ["qwen4", "owner-0", "mtp-prefill", "pinned-logits"] => host.mtp_pinned_logits,
            ["qwen4", _, _, "pinned-logits"] => {
                logits = logits.checked_add(*bytes).context("Qwen pinned logits overflow")?;
                continue;
            }
            ["qwen4", owner, kind, "staging"] => {
                let owner: usize = owner.strip_prefix("owner-").context("Qwen upload owner")?.parse()?;
                let bounds = host.uploads.get(owner).context("Qwen upload owner was not admitted")?;
                match *kind {
                    "prefill" => bounds[0],
                    "decode" => bounds[1],
                    "mtp-prefill" => host.mtp_upload.context("Qwen MTP prefill uploads were not admitted")?,
                    other => anyhow::bail!("unadmitted Qwen upload owner {other}"),
                }.at(units).context("Qwen upload bound overflow")?
            }
            ["staging", "mapped-table-worker"] => host.ple.context("Qwen PLE was not admitted")?.worker,
            ["mapped-table", "row-cache"] => host.ple.context("Qwen PLE was not admitted")?.row_cache,
            ["remote-arena", "engram-scratch"] => host.ple.context("Qwen PLE was not admitted")?.engram_scratch,
            _ => anyhow::bail!("unadmitted Qwen host owner {name}"),
        };
        ensure!(*bytes <= bound, "Qwen host owner {name} needs {bytes} bytes, admitted {bound}");
    }
    ensure!(logits <= host.pinned_logits,
        "Qwen pinned logits need {logits} bytes, admitted {}", host.pinned_logits);
    ensure!(prefix_bytes <= host.prefix_quota,
        "Qwen host prefix needs {prefix_bytes} bytes, admitted {}", host.prefix_quota);
    tracing::info!(owners = tables.len(), prefix_bytes, "Qwen host owners within the admitted recipe");
    Ok(())
}

#[cfg(test)]
mod tests {
    use cuteafd_loader_qwen4::families::qwen4::NgramHasher;

    #[test]
    fn qwen_moe_hybrid_state_follows_target_and_mtp_geometry() -> anyhow::Result<()> {
        use super::{hybrid_state_map, Qwen4Config};
        use cuteafd_loader_qwen4::{families::qwen4::Qwen4Attention::Full, families::qwen4::Qwen4Attention::Gdn};
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        assert_eq!(cfg.attention, [Gdn, Gdn, Gdn, Full].repeat(10));
        let owners = [vec![0; 20], vec![1; 20]].concat();
        let map = hybrid_state_map(&cfg, &cfg.attention, Some(Full), &owners, 2)?;
        assert_eq!(map.gdn_layers, [15, 15]);
        assert_eq!(map.layers.iter().filter(|home| home.gdn_ordinal.is_none()).count(), 10);
        let bank = crate::shared::qwen::GdnLayout::new(cfg.gdn_geometry())?;
        assert_eq!((bank.state_slot_bytes, bank.conv_slot_bytes), (2_097_152, 49_152));
        assert_eq!(cfg.hc_width() * 2, 16_384); // one MTP pending hidden row
        assert_eq!((cfg.ple_conv - 1) * cfg.ngram_size * cfg.hc_width() * 2, 147_456);
        assert!(hybrid_state_map(&cfg, &[Full], None, &[0], 1).is_err());
        assert!(hybrid_state_map(&cfg, &[Gdn], Some(Gdn), &[0], 1).is_err());
        assert!(hybrid_state_map(&cfg, &[Gdn], None, &[0, 0], 1).is_err());
        Ok(())
    }

    #[test]
    fn packed_limits_follow_the_shared_predicate_on_one_and_two_owners() {
        use super::{packed_limits_for, MTP_PENDING_ROWS};
        use cuteafd_loader_qwen4::families::qwen4::packs_prefill;
        use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture::FlashNext, families::qwen4::config::Qwen4Architecture::Moe};
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        // A block drafter keeps each call's last TAP_ROWS rows, wherever the units cut them.
        let taps = crate::shared::speculation::dflash::TAP_ROWS;
        assert_eq!(super::unit_tap_span(100, &(0..100)), Some((0, 100, 0)));
        assert_eq!(super::unit_tap_span(taps + 1024, &(0..1024)), None);
        assert_eq!(super::unit_tap_span(taps + 1024, &(512..taps + 1024)), Some((512, taps, 0)));
        assert_eq!(super::unit_tap_span(8192, &(4096..8192)), Some((taps, taps, 0)));
        assert_eq!(super::unit_tap_span(8192 + 100, &(4096..8192)), Some((taps + 100, taps - 100, 0)));
        assert_eq!(super::unit_tap_span(8192 + 100, &(8192..8292)), Some((0, 100, taps - 100)));
        let wave1 = Some(PrefillShape { unit_rows: 4096, waves: 1 });
        // 1-RTX with waves == 1 unit prefill keeps full unit_rows chunking even with MTP
        // (separate mtp_prefill_workspace handles MTP prefill).
        let limits = packed_limits_for(1, false, true, wave1, 4096, None, true, 131_072, false).unwrap();
        assert_eq!((limits.rows, limits.chunk_rows, limits.max_context), (4096, 4096, 131_072));
        // Without unit prefill, MTP caps packed chunk_rows to MTP_PENDING_ROWS.
        let monolithic = packed_limits_for(1, false, true, None, 4096, Some(2048), true, 131_072, false).unwrap();
        assert_eq!((monolithic.rows, monolithic.chunk_rows), (2048, MTP_PENDING_ROWS));
        // Two MoE owners with local experts and no MTP pack across their hop link.
        assert!(packs_prefill(Moe, 2, false, false));
        let dual = packed_limits_for(2, true, true, wave1, 4096, None, false, 131_072, false).unwrap();
        assert_eq!((dual.rows, dual.chunk_rows), (4096, 4096));
        // Two owners without the hop link, one owner with one, or a refusing predicate stay unpacked.
        assert!(packed_limits_for(2, false, true, wave1, 4096, None, false, 131_072, false).is_none());
        assert!(packed_limits_for(1, true, true, wave1, 4096, None, false, 131_072, false).is_none());
        assert!(packed_limits_for(2, true, false, wave1, 4096, None, false, 131_072, false).is_none());
        // The predicate keeps FlashNext's one-owner rule and refuses two owners with Sparks or MTP.
        assert!(packs_prefill(FlashNext, 1, true, true) && packs_prefill(Moe, 1, true, true));
        assert!(!packs_prefill(FlashNext, 2, false, false));
        assert!(!packs_prefill(Moe, 2, true, false) && !packs_prefill(Moe, 2, false, true));
        assert!(!packs_prefill(Moe, 3, false, false));
    }

    #[test]
    fn a_decode_top_up_matches_a_placement_built_over_all_its_units() {
        let history = || NgramHasher::from_config(1000, 20_000_000, 3, 2, 0, 1234, 7).start();
        let mut grown = super::Qwen4Placement::new(vec![4, 0], 1, history());
        grown.extend(&[6, 2]);
        let whole = super::Qwen4Placement::new(vec![4, 0, 6, 2], 1, history());
        assert_eq!((&grown.units, &grown.pages, &grown.pool_pages), (&whole.units, &whole.pages, &whole.pool_pages));
    }

    #[test]
    fn mtp_source_charge_uses_scheduler_verify_budget() -> anyhow::Result<()> {
        use super::{DECODE_ROWS, MTP_DEFERRED_STEPS};
        use cuteafd_core::{DraftControl, DraftHistory, DrafterSpec, HeadScore};
        assert_eq!(DECODE_ROWS, cuteafd_loader_qwen4::families::qwen4::VERIFY_ROWS);
        let spec = DrafterSpec { block: MTP_DEFERRED_STEPS, head: HeadScore::None, copy: 0 };
        for control in [DraftControl::History, DraftControl::Fixed(MTP_DEFERRED_STEPS)] {
            for requests in 1..=DECODE_ROWS {
                let plan: Vec<_> = (0..requests as u64).map(|id| (id, MTP_DEFERRED_STEPS)).collect();
                let depths = DraftHistory::new(spec, control).plan(&plan, DECODE_ROWS);
                assert!(depths.iter().map(|depth| depth + 1).sum::<usize>() <= DECODE_ROWS);
                assert!(depths.iter().all(|&depth| depth <= MTP_DEFERRED_STEPS));
            }
        }
        // Unbudgeted, a full lane of full chains would not fit.
        assert!(DECODE_ROWS * (MTP_DEFERRED_STEPS + 1) > DECODE_ROWS);
        Ok(())
    }

    #[test]
    fn padded_page_rows_match_clone_and_resize() {
        for (pages, stride) in [(vec![3, 1], 4), (vec![7, 8, 9], 3), (vec![5, 6, 7], 2), (vec![], 2)] {
            let mut table = vec![-1];
            super::extend_padded(&mut table, &pages, stride);
            let mut expected = pages.clone();
            expected.resize(stride, 0);
            assert_eq!(table[1..], expected[..]);
        }
    }

    #[test]
    fn serving_graphs_default_on_and_respect_the_explicit_opt_out() {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Cli { #[command(flatten)] engine: super::super::EngineArgs }
        let parse = |extra: &[&str]| Cli::try_parse_from(["t", "--snapshot", "/m", "--native-lib", "/l.so"]
            .into_iter().chain(extra.iter().copied())).unwrap().engine.decode_graphs;
        assert!(parse(&[]));
        assert!(parse(&["--decode-graphs", "true"]));
        assert!(!parse(&["--decode-graphs", "false"]));
    }

    #[test]
    fn bucketed_step_masks_state_and_keeps_real_ple_rows() -> anyhow::Result<()> {
        use super::*;
        let mut tables = StepTables {
            decode: true, spec: true, positions: vec![6, 7], kv_slots: vec![70, 71],
            rope_positions: vec![[6; 3], [7; 3]], block_rope_positions: vec![[4; 3]; 2],
            pool_slots: vec![-1, 12], slots: vec![3; 2], seq_first: vec![0; 2],
            cache_lengths: vec![1, 2], page_stride: 2, pool_stride: 1,
            page_table: vec![8, 9, 8, 9], pool_table: vec![4, 4],
            ple_ids: vec![80, 81, 90, 91], ..Default::default()
        };
        let exact = tables.clone();
        assert!(tables.pad_decode(1).is_err());
        tables.pad_decode(4)?;
        let h = tables.header.unwrap();
        assert_eq!((h.live_rows, h.bucket_rows, h.flags), (2, 4, cuteafd_ffi::DECODE_STEP_FLAG_SPEC));
        exact.check_workspace_rows(2)?;
        assert!(exact.check_workspace_rows(1).is_err());
        tables.check_workspace_rows(4)?;
        assert!(tables.check_workspace_rows(2).is_err());
        let mut truncated = tables.clone();
        truncated.positions.truncate(2);
        truncated.kv_slots.truncate(2);
        assert!(truncated.check_workspace_rows(4).is_err());
        assert_eq!(tables.positions, [6, 7, -1, -1]);
        assert_eq!(tables.kv_slots, [70, 71, -1, -1]);
        assert_eq!(tables.pool_slots, [-1, 12, -1, -1]);
        assert_eq!(tables.slots, [3, 3, -1, -1]);
        assert_eq!(tables.seq_first, [0, 0, 2, 3]);
        assert_eq!(tables.cache_lengths, [1, 2, 0, 0]);
        assert_eq!(tables.rope_positions[2..], [[0; 3]; 2]);
        assert_eq!(tables.block_rope_positions[2..], [[0; 3]; 2]);
        assert_eq!(tables.page_table, [8, 9, 8, 9, 0, 0, 0, 0]);
        assert_eq!(tables.pool_table, [4, 4, 0, 0]);
        assert_eq!(tables.ple_ids, exact.ple_ids);
        let key = |t: &StepTables, n| GraphKey::new(2, n, Some(Qwen4Attention::Full), t);
        assert_ne!(key(&exact, 4), key(&tables, 2));
        let mut next = tables.clone();
        next.header = Some(cuteafd_ffi::DecodeStepHeader::new(3, 4, true)?);
        assert_eq!(key(&tables, 2), key(&next, 3));
        Ok(())
    }

    /// Reopen the hosted checkpoint, actual serve settings and linked coordinator table on CPU.
    #[test]
    #[ignore = "requires the hosted FlashNext report and sealed SM120 role"]
    fn hosted_flash_auto_matches_linked_runtime_closure() -> anyhow::Result<()> {
        use super::*;
        use crate::families::qwen4::{attention_plan, expert_catalog, EngineArgs};
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use clap::Parser;
        #[derive(Parser)]
        struct Command { #[command(flatten)] engine: EngineArgs }

        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_FLASH_TEST_MANIFEST")?);
        let native = manifest.with_file_name("libcuteafd_native.so");
        let report: serde_json::Value = serde_json::from_slice(&std::fs::read(std::env::var("CUTEAFD_QWEN4_FLASH_TEST_REPORT")?)?)?;
        let settings = report["server"]["configuration"]["settings"].as_array().context("hosted serve settings")?;
        let setting = |key: &str| settings.iter().find(|row| row["name"] == key)
            .and_then(|row| row["value"].as_str()).with_context(|| format!("missing setting {key}"));
        let mut argv = vec!["qwen".to_string(), "--snapshot".into(), std::env::var("CUTEAFD_QWEN4_FLASH_TEST_SNAPSHOT")?,
            "--native-lib".into(), native.display().to_string(), "--manifest".into(), manifest.display().to_string()];
        for key in ["slots", "mtp", "decode-rows", "prefill-rows", "prefill-units", "prefill-waves",
                "prefill-packing", "gqa-kv-cache", "fp8-decode", "mtp-fp8-head", "max-context-tokens"] {
            argv.extend([format!("--{key}"), setting(key)?.to_owned()]);
        }
        assert_eq!(setting("local-experts")?, "true");
        argv.push("--local-experts".into());
        let args = Command::try_parse_from(argv)?.engine;
        assert_eq!(args.decode_graph_buckets, DecodeGraphBuckets::Auto);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_qwen4::FAMILIES, &args.snapshot, args.local_experts, args.mtp > 0)?;
        let cfg = Qwen4Config::read(&args.snapshot)?;
        let catalog = expert_catalog(&args)?;
        let prefill = args.resolved_prefill()?;
        let rows = args.resolved_decode_rows(args.slots as u64)?;
        let shape = args.flash_decode_shape(&checkpoint, catalog.as_ref(), prefill, rows);
        assert_eq!((prefill.unit_rows, prefill.waves, prefill.span_rows, cfg.mtp_layers, args.mtp), (4096, 1, 4096, 1, 3));
        // SAFETY: the test runner checks the sealed role and links its matching CuTe runtime.
        // Table lookup with an explicit SM count reads host metadata without opening a CUDA context.
        let library = unsafe { NativeLibrary::load_for_experts(&native, cuteafd_core::ExpertGeometry::QWEN4) }?;
        let programs = library.programs()?.with_manifest_for_sms(&manifest, 188)?;
        let observed = std::cell::RefCell::new(std::collections::BTreeSet::new());
        let live = shape.live(args.decode_graph_buckets.into(), args.decode_graphs,
            args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact, |name| {
                observed.borrow_mut().insert((0, name.to_owned()));
                programs.contains(name)
            });
        assert!(live);
        let required = required_live_programs(cfg.architecture, args.kv_format, decode_cap_for(rows),
            cfg.attention.iter().enumerate().map(|(index, &attention)| LiveLayer {
                owner: 0, attention, w8: args.fp8_decode, ple_fp8: cfg.ple_layers.contains(&index).then_some(true),
            }));
        assert_eq!(observed.into_inner(), required);
        let selected = |name: &str| cuteafd_loader_qwen4::families::qwen4::selected_program(name, args.kv_format, live);
        let programs = programs.with_attention_plan(attention_plan(&args, true)?, selected)?;
        crate::families::qwen4::programs::validate_selected(&cfg, &programs, args.max_context, args.kv_format, selected)?;
        assert!(required.iter().all(|(_, name)| programs.contains(name) && selected(name)));
        eprintln!("hosted FlashNext prefill={prefill:?} requested MTP={} retained={} required={} selected={}",
            args.mtp, cfg.mtp_layers, required.len(), programs.names().filter(|name| selected(name)).count());
        Ok(())
    }

    #[test]
    fn qwen_live_bucket_mode_validates_each_rank_and_projection_boundary() -> anyhow::Result<()> {
        use super::*;
        use crate::shared::decode_graph::{zero_waste_row_buckets, DecodeGraphBuckets::*};
        use cuteafd_loader_qwen4::families::qwen4::decode_graph_buckets;
        use std::collections::BTreeSet;
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../../../cuteafd-daemon/tests/fixtures/qwen4_flash_live_decode.json"))?;
        let historical: BTreeSet<_> = manifest["exported_live_names"].as_array().unwrap().iter()
            .map(|name| name.as_str().unwrap().to_owned()).collect();
        assert_eq!(historical.len(), 26);
        let mut required_names = historical;
        for (fp8, prefill, decode) in [(true, "qwen4_ple_fp8", "qwen4_ple_fp8_decode"),
                (false, "qwen4_ple_bf16", "qwen4_ple_bf16_decode")] {
            assert_eq!(cuteafd_loader_qwen4::families::qwen4::flash_ple_program(fp8, false), prefill);
            assert_eq!(cuteafd_loader_qwen4::families::qwen4::flash_ple_program(fp8, true), decode);
            assert!(required_names.remove(&format!("{prefill}_live")));
            assert!(required_names.insert(format!("{decode}_live")));
        }
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8};
        let required = |layout, cap| {
            let layers = (0..2).flat_map(|owner| [false,true].into_iter().flat_map(move |w8|
                [Qwen4Attention::Full, Qwen4Attention::Gdn].into_iter().map(move |attention|
                    LiveLayer { owner, attention, w8, ple_fp8: Some(w8) })));
            required_live_programs(Qwen4Architecture::FlashNext, layout, cap, layers)
        };
        let both_ranks: BTreeSet<_> = [Bf16, Fp8].into_iter().flat_map(|layout|
            ["m64", "m128"].into_iter().flat_map(move |cap| required(layout, cap))).collect();
        for rank in 0..2 {
            let names: BTreeSet<_> = both_ranks.iter().filter(|(owner, _)| *owner == rank)
                .map(|(_, name)| name.clone()).collect();
            assert_eq!(names, required_names);
        }
        let buckets = decode_graph_buckets(128);
        let resolve = |mode, graphs, ladder: &[usize], required: &BTreeSet<(usize,String)>, linked: &BTreeSet<(usize,String)>| {
            resolve_qwen_buckets("qwen4", mode, graphs, ladder, true, true, None, || required.clone(),
                |rank, name| linked.contains(&(rank, name.to_owned())))
        };
        assert!(!resolve(Off, true, buckets, &both_ranks, &both_ranks)?);
        assert!(resolve(Auto, true, buckets, &both_ranks, &both_ranks)?);
        assert!(resolve(On, false, buckets, &both_ranks, &both_ranks).unwrap_err().to_string().contains("decode-graphs"));
        assert!(resolve(On, true, buckets, &both_ranks, &both_ranks)?);
        assert!(resolve(On, true, zero_waste_row_buckets(128), &both_ranks, &both_ranks).unwrap_err()
            .to_string().contains("ple.kv"));
        for rank in 0..2 {
            let mut linked = both_ranks.clone();
            linked.remove(&(rank, "qwen4_ple_fp8_decode_live".into()));
            assert!(resolve(On, true, buckets, &both_ranks, &linked).unwrap_err()
                .to_string().contains(&format!("rank {rank} qwen4_ple_fp8_decode_live")));
        }
        let integer_kv = required(I8, "m64");
        assert!(resolve(On, true, buckets, &integer_kv, &both_ranks).unwrap_err().to_string().contains("kv_i8"));
        assert!(!resolve(Auto, true, buckets, &integer_kv, &both_ranks)?);
        Ok(())
    }

    #[test]
    fn qwen_step_header_and_graph_key_follow_the_ple_boundary() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_loader_qwen4::{families::qwen4::decode_graph_bucket, families::qwen4::decode_graph_buckets};
        assert_eq!(decode_graph_buckets(64), [1,4,8,16,24,32,48,64]);
        assert_eq!(decode_graph_buckets(128), [1,4,8,16,24,32,48,64,96,128]);
        assert!(StepTables { decode: true, ..Default::default() }.pad_decode(1).is_err());
        assert!(StepTables { positions: vec![0], ..Default::default() }.pad_decode(1).is_err());
        assert!(decode_graph_bucket(0, 128).is_err());
        assert!(decode_graph_bucket(129, 128).is_err());
        let measured = LastVerify::default();
        for (live, bucket) in [(16,16),(17,24),(23,24),(24,24),(25,32),(32,32),(65,96),(97,128)] {
            let mut tables = StepTables { decode: true, spec: false, positions: (0..live as i64).collect(), ..Default::default() };
            measured.completed(live, &tables);
            assert_eq!(measured.rows_for(live, false), live); // Direct eager execution.
            let actual = decode_graph_bucket(live, 128)?;
            tables.pad_decode(actual)?;
            let header = tables.header.unwrap();
            assert_eq!((header.live_rows as usize,header.bucket_rows as usize,header.flags), (live,bucket,0));
            assert_eq!(tables.positions.len(), bucket);
            let key = GraphKey::new(0, live, Some(Qwen4Attention::Full), &tables);
            assert!(key.live);
            assert_eq!(key.rows, bucket);
            measured.completed(live, &tables); // Replay and ticket-refused eager execute this same segment.
            assert_eq!(measured.rows_for(live, false), bucket);
            assert_eq!(measured.rows_for(live, true), live);
            assert_eq!(measured.rows_for(live + 1, false), live + 1);
            measured.clear();
            assert_eq!(measured.rows_for(live, false), live);
        }
        Ok(())
    }

    #[test]
    fn graph_keys_retain_only_baked_attention_scalars() {
        use super::*;
        let tables = StepTables { spec: true, long: true, page_width: 64, page_stride: 64,
            pool_width: 8, pool_stride: 16, ..Default::default() };
        let mut changed = tables.clone();
        changed.pool_width = 32;
        for attention in [Some(Qwen4Attention::Full), Some(Qwen4Attention::Gdn), None] {
            let key = |tables: &StepTables| GraphKey::new(3, 8, attention, tables);
            assert_eq!(key(&tables), key(&changed));
            let mut geometry = tables.clone();
            geometry.page_width *= 2;
            geometry.page_stride *= 2;
            geometry.pool_stride *= 2;
            assert_eq!(key(&tables) == key(&geometry), attention != Some(Qwen4Attention::Full));
            let mut spec = tables.clone();
            spec.spec = false;
            assert_eq!(key(&tables) == key(&spec), attention.is_none());
        }
        let mut short = tables.clone();
        short.long = false;
        let mut other = short.clone();
        other.pool_stride *= 2;
        assert_eq!(GraphKey::new(3, 8, Some(Qwen4Attention::Full), &short),
            GraphKey::new(3, 8, Some(Qwen4Attention::Full), &other));
        assert_ne!(GraphKey::new(3, 8, Some(Qwen4Attention::Gdn), &other),
            GraphKey::new(3, 8, None, &other));
        // Exact live row counts key distinctly (no bucketing).
        for rows in [1, 3, 5, 9, 17, 25, 33, 37, 64] {
            assert_eq!(GraphKey::new(3, rows, Some(Qwen4Attention::Gdn), &short).rows, rows);
        }
    }

    #[test]
    fn qwen4_moe_single_0spark_graph_policy_is_rank_local_unpinned_and_fits_w1_below_soft_cap() -> anyhow::Result<()> {
        use super::*;
        use crate::shared::decode_graph::device::{self, Basis, Cycle, Preference, Site};
        use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve, serving_capacity::qwen_graphs::QwenGraphShapeKey, serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_BYTES_PER_GRAPH};
        let resolved = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            qwen4_moe_resolve_reserve(QwenGraphShapeKey::Single0Spark, 0)
        })?;
        assert_eq!(
            (resolved.base_bytes, resolved.growth_headroom, resolved.bytes, resolved.source),
            (134 << 20, Some(4 << 20), 138 << 20, "working-set reserve"),
        );

        let dev = -324_201;
        let site = Site {
            name: "qwen4_moe.segment",
            cycle: Cycle::Decode,
            preference: Preference::Adaptive,
            bootstrap: QWEN4_MOE_GRAPH_BYTES_PER_GRAPH,
            basis: Basis::Bytes,
            spans_devices: super::super::graph_spanning::spans("qwen4_moe.segment"),
        };
        assert!(!site.spans_devices, "qwen4_moe.segment must stay rank-local (Scope::Local)");
        let mut bank: GraphBank<GraphKey, u64> = GraphBank::with_family("qwen4_moe");
        bank.attach_device_for_test(dev, resolved.bytes, site)?;
        device::set_reserve_policy(dev, resolved)?;
        bank.cache_cycle(Cycle::Decode);

        // Capture and settle the full measured W1Full hot-geometry set (rows 1..=4,
        // short + long, page_stride=64 & 128 across 41 segments -> 284 unique keys)
        // lazily with pinned=false, replaying the exact qwen324-census-run1 physical
        // growth profile (19 x 2 MiB chunks + 265 x 0 B = 39,845,888 B / 38 MiB).
        let mut keys = Vec::new();
        for rows in 1..=4usize {
            for (long, page_stride, pool_stride) in [
                (false, 64usize, 0usize),
                (true, 64, 16),
                (false, 128, 0),
                (true, 128, 32),
            ] {
                let tables = StepTables {
                    decode: true,
                    spec: false,
                    long,
                    page_width: page_stride,
                    page_stride,
                    pool_stride,
                    ..Default::default()
                };
                for seg in 0..=40usize {
                    let attn = if seg == 40 {
                        None
                    } else if seg % 4 == 3 {
                        Some(Qwen4Attention::Full)
                    } else {
                        Some(Qwen4Attention::Gdn)
                    };
                    let key = GraphKey::new(seg, rows, attn, &tables);
                    if bank.get(&key).is_some() {
                        continue;
                    }
                    let ticket = bank.cache_ticket(&key, false, None)
                        .unwrap_or_else(|| panic!("W1Full key {key:?} must capture below 134 MiB soft cap"));
                    let nodes = if seg == 40 { 8 } else if attn == Some(Qwen4Attention::Full) { if long { 21 } else { 18 } } else { 16 };
                    bank.cache_commit(key, keys.len() as u64, ticket, nodes, 1, false);
                    let growth = if keys.len() < 19 { 2u64 << 20 } else { 0 };
                    bank.cache_measured(growth);
                    keys.push(key);
                }
            }
        }
        assert_eq!(keys.len(), 284, "W1Full must contain exactly 284 unique qwen4_moe.segment keys");
        assert_eq!(bank.len(), 284);
        // Every captured W1Full key replays from the bank with zero misses or evictions.
        for key in &keys {
            assert!(bank.cached_launch(key).is_some(), "W1Full key {key:?} must hit on replay");
        }
        bank.cache_tick();

        let snap = device::snapshots().into_iter().find(|s| s.device == dev).expect("test device snapshot");
        assert_eq!(snap.reserve, 138 << 20);
        assert_eq!(snap.soft.limit, 134 << 20);
        assert_eq!(snap.soft.margin, 4 << 20);
        assert_eq!(snap.charged, 39_845_888);
        assert_eq!(snap.pending_capture, 0);
        assert_eq!(snap.pinned, 0, "no untraced pins on lazy exact-row qwen4_moe.segment");
        assert_eq!(snap.spanning_bytes, 0);
        assert_eq!(snap.reserve_policy, Some(resolved));
        assert_eq!(snap.native_pools.live_execs, 284);
        assert!(snap.charged < snap.soft.limit);
        assert!(!snap.hard_stopped);
        let decode_counters = snap.cycles.get(&Cycle::Decode).expect("decode cycle counters");
        assert_eq!(decode_counters.captures, 284);
        assert_eq!(decode_counters.misses, 284);
        assert_eq!(decode_counters.hits, 284);
        assert_eq!(decode_counters.evictions, 0);
        assert_eq!(decode_counters.donor_rekeys, 0);
        assert_eq!(decode_counters.eager_runs, 0);

        // `validate_moe_startup_args` threads `--decode-graphs true` on Single0Spark cleanly
        // into `moe_plan::Shape { graphs: true, rtx: 1, sparks: 0, .. }`.
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Cli { #[command(flatten)] engine: super::super::EngineArgs }
        let cli = Cli::try_parse_from([
            "t", "--snapshot", "/m", "--native-lib", "/l.so",
            "--local-experts", "--decode-graphs", "true", "--prefill-rows", "128",
        ])?;
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let plan = super::super::validate_moe_startup_args(
            &cli.engine,
            &cfg,
            cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode::DirectMount,
        )?;
        assert!(plan.shape.graphs);
        assert_eq!((plan.shape.rtx, plan.shape.sparks, plan.shape.decode_rows), (1, 0, 64));
        Ok(())
    }

    #[test]
    fn media_gathers_pack_sequences_and_shift_mtp_by_one_native_row() {
        use cuteafd_engine::media::{EmbeddingCache, ImageKey, MediaSpan, RequestMedia};
        let key = ImageKey([7;32]);
        let mut cache = EmbeddingCache::new(16);
        let pin = cache.reserve(key, 16).unwrap();
        let payload: Vec<u8> = (0..16).collect();
        let lease = cache.complete(key, std::sync::Arc::from(payload.clone())).unwrap();
        let mut media = RequestMedia::new(vec![MediaSpan { start: 2, len: 4, key: key.into() }], 2, 8).unwrap();
        media.attach(lease).unwrap(); drop(pin);
        let mut image = super::Qwen4Placement::new(vec![0], 0, super::NgramHistory(vec![0]));
        image.media = Some(media);
        let text = super::Qwen4Placement::new(vec![1], 1, super::NgramHistory(vec![0]));
        let packed = super::embedding_media(&[(&text, 0, 2), (&image, 1, 6)]).unwrap();
        assert_eq!(packed.indices, [3,4,5,6]); assert_eq!(packed.features, payload);
        // MTP row p embeds token p+1, including the first image row.
        let shifted = super::mtp_embedding_media(&[super::MtpGroup { placement: &image, rows: vec![
            super::MtpRow { position: 1, token: 248056, source: 0 },
            super::MtpRow { position: 4, token: 248056, source: 1 },
        ] }]).unwrap();
        assert_eq!(shifted.indices, [0,1]); assert_eq!(shifted.features, [0,1,2,3,12,13,14,15]);
        assert!(super::embedding_media(&[(&image, 8, 2)]).unwrap().indices.is_empty());
    }

    #[test]
    fn fp8_head_spans_cover_every_logits_row_once() {
        for rows in 1..=4096 {
            let mut next = 0;
            for (first, n) in super::fp8_head_spans(rows) {
                assert_eq!(first, next);
                assert!((1..=super::FP8_HEAD_ROWS).contains(&n));
                next += n;
            }
            assert_eq!(next, rows);
        }
        assert_eq!(super::fp8_head_spans(0).count(), 0);
    }

    #[test]
    fn image_rotary_metadata_leaves_logical_slots_and_native_ple_history_unchanged() {
        use cuteafd_loader_io::media::rope::{ImageSpan, RopePositions};
        use cuteafd_loader_qwen4::families::qwen4::NgramHistory;
        let ids = [10, 248053, 248056, 248056, 248056, 248056, 248056, 248056, 248054];
        let images = [ImageSpan { start: 2, grid: [1, 4, 6] }];
        let hasher = NgramHasher::from_config(248_320, 20_000_000, 3, 8, 0, 1234, 248044);
        let mut placement = super::Qwen4Placement::new(vec![2], 0, NgramHistory(vec![248044; 2]));
        let before: Vec<_> = (0..ids.len()).map(|row| (placement.record(row).unwrap(),
            placement.pool_slot(row).unwrap())).collect();
        placement.rope = RopePositions::new(&ids, &images, 248056, 2).unwrap();
        assert_eq!(placement.rope.at(7).unwrap(), [2, 3, 4]);
        assert_eq!(placement.rope.at(8).unwrap(), [5; 3]);
        for (row, expected) in before.into_iter().enumerate() {
            assert_eq!((placement.record(row).unwrap(), placement.pool_slot(row).unwrap()), expected);
        }
        let mut history = hasher.start();
        hasher.hash(&mut history, &ids, &mut Vec::new()).unwrap();
        assert_eq!(super::ngram_history(248044, 3, &ids), history);
        assert_eq!(history.0, vec![248056, 248054]);
        // Prefix restoration installs rebuilt request metadata, not cached radix ids.
        placement.rope = RopePositions::new(&ids, &images, 248056, 2).unwrap();
        assert_eq!(placement.rope.at(4).unwrap(), [2, 2, 4]);
        assert_eq!(placement.rope.at(ids.len()).unwrap(), [6; 3]);
    }

    #[test]
    fn qwen549_hint_hash_matches_verify_rolling_history() -> anyhow::Result<()> {
        use crate::shared::qwen::scheduler::{decode_hint, bounded_hint_members};
        const EOS: u32 = 248044;
        let hasher = NgramHasher::from_config(248_320, 20_000_000, 3, 8, 0, 1234, EOS);
        // The existing checkpoint hash fixture, including an EOS boundary.
        let history_a = [248045, 8678, 198, 24342, 286, 4879];
        let history_b = [248045, EOS, 369, 716];
        let rows_a = [4879, EOS, 369];
        let rows_b = [716, 310, 974];
        let members = [decode_hint(&history_a, &rows_a).unwrap(), decode_hint(&history_b, &rows_b).unwrap()];
        let mut complete = Vec::new();
        for cap in [2, 4, 6] {
            let mut hinted = Vec::new();
            let mut verify = Vec::new();
            for (prefix, rows) in bounded_hint_members(&members, cap) {
                // Actual adapter history builder (the verify step instead has the
                // rolling placement history from prior prefill/commit).
                hasher.hash(&mut super::ngram_history(EOS, 3, prefix), rows, &mut hinted)?;
                let mut placement = hasher.start();
                hasher.hash(&mut placement, prefix, &mut Vec::new())?;
                hasher.hash(&mut placement, rows, &mut verify)?;
            }
            assert_eq!(hinted, verify);
            assert_eq!(hinted.len(), cap * 16);
            if cap == 6 { complete = hinted; }
        }
        // Use a non-EOS first draft too: old trigram context duplicates the anchor.
        let mut wrong_b = history_b.to_vec();
        wrong_b.push(rows_b[0]);
        let mut bad = Vec::new();
        hasher.hash(&mut super::ngram_history(EOS, 3, &wrong_b), &rows_b[1..], &mut bad)?;
        assert_ne!(&bad[..16], &complete[4*16..5*16]);
        assert_eq!(&bad[..8], &complete[4*16..4*16+8], "bigram still has the right anchor");
        assert_ne!(&bad[8..16], &complete[4*16+8..5*16], "duplicated anchor changes trigram rows");
        Ok(())
    }

    #[test]
    fn history_after_tokens_is_what_the_hash_leaves() {
        for ngram in [2usize, 3, 5] {
            let hasher = NgramHasher::from_config(1000, 20_000_000, ngram, 2, 0, 1234, 7);
            for len in [0usize, 1, 2, 3, 9] {
                let tokens: Vec<u32> = (0..len as u32).map(|t| if t == 4 { 7 } else { 100 + t }).collect();
                let mut history = hasher.start();
                hasher.hash(&mut history, &tokens, &mut Vec::new()).unwrap();
                assert_eq!(super::ngram_history(7, ngram, &tokens), history, "ngram {ngram} len {len}");
            }
        }
    }
}

/// Refcounted allocation units and free state slots (goldens and benches; serving takes its
/// units from the prefix cache's pool).
pub struct Allocator {
    units: cuteafd_engine::prefix::RefPagePool,
    slots: Vec<i32>,
    cfg: Qwen4Config,
}

impl Allocator {
    /// Over an engine of `pages` record pages (a whole number of units) and `slots` state slots.
    pub fn new(pages: usize, slots: usize, cfg: &Qwen4Config) -> Self {
        Self { units: cuteafd_engine::prefix::RefPagePool::new(pages / UNIT_PAGES, UNIT_ROWS),
            slots: (0..slots as i32).rev().collect(), cfg: cfg.clone() }
    }

    /// Reserves every unit a sequence of up to `capacity` tokens needs and a state slot (the
    /// engine zeroes the slot and maps the pool pages before the first step).
    pub fn admit(&mut self, capacity: usize) -> Result<Qwen4Placement> {
        let slot = self.slots.pop().context("state slots exhausted")?;
        match self.units.alloc(self.units.pages_for(capacity)) {
            Ok(units) => Ok(Qwen4Placement::new(units, slot, history_of(&self.cfg, &[]))),
            Err(error) => {
                self.slots.push(slot);
                Err(error).context("cache pages exhausted")
            }
        }
    }

    /// A second sequence starting as `source`'s first `len` rows (`tokens`): full units shared,
    /// the partial tail unit copied by the caller (the returned copy), its own state slot.
    pub fn fork(&mut self, source: &Qwen4Placement, tokens: &[u32], capacity: usize)
        -> Result<(Qwen4Placement, Option<cuteafd_engine::prefix::TailCopy>)> {
        let slot = self.slots.pop().context("state slots exhausted")?;
        match self.units.fork(&source.units, tokens.len(), self.units.pages_for(capacity)) {
            Ok(fork) => {
                let mut placement = Qwen4Placement::new(fork.pages, slot, history_of(&self.cfg, tokens));
                placement.rope = source.rope.clone();
                placement.media = source.media.clone();
                Ok((placement, fork.copy))
            },
            Err(error) => {
                self.slots.push(slot);
                Err(error).context("cache pages exhausted")
            }
        }
    }

    pub fn release(&mut self, placement: Qwen4Placement) {
        self.units.release(&placement.units);
        self.slots.push(placement.slot);
    }
}

struct Workspace<'a> {
    ple_program: Option<&'static str>,
    rows: usize,
    /// Decode/verify (fixed `decode_rows` extent) rather than prefill: the
    /// phase picks per-step kernels, never the live row count.
    decode: bool,
    slot_rows: usize,
    row_offset: Cell<usize>,
    position: Cell<usize>,
    units: Cell<bool>,
    streams: [Dev<'a>; 2],
    inject: Dev<'a>,
    x: Dev<'a>,
    delta: Dev<'a>,
    /// The shared expert's output: BF16, or this GPU's FP32 partial with the head split.
    shared: Dev<'a>,
    /// With the head split, this GPU's partials.
    half: Option<heads::Partials<'a>>,
    routed: Dev<'a>,
    positions: Dev<'a>,
    rope_positions: Dev<'a>,
    block_rope_positions: Dev<'a>,
    kv_slots: Dev<'a>,
    slots: Dev<'a>,
    seq_first: Dev<'a>,
    local_seq_first: Option<Dev<'a>>,
    table_view: Cell<Option<usize>>,
    pool_slots: Dev<'a>,
    /// Decode owners use the admitted cache-length plane only for the step header.
    /// Prefill owners retain their own allocation and upload ordinary cache lengths.
    index_metadata: Dev<'a>,
    page_table: Dev<'a>,
    pool_table: Dev<'a>,
    ple_ids: Dev<'a>,
    /// Mapped PLE table: the step's gathered rows ([rows x 16, row bytes]) and
    /// the identity ids the program reads them with.
    ple_rows: Option<(Dev<'a>, Dev<'a>)>,
    query: Dev<'a>,
    gate: Dev<'a>,
    index_q: Dev<'a>,
    attn: Dev<'a>,
    blocks: Dev<'a>,
    indices: Dev<'a>,
    lengths: Dev<'a>,
    scratch: Dev<'a>,
    topk_scratch: Dev<'a>,
    logits: Dev<'a>,
    logit_rows: usize,
    logit_offset: Cell<usize>,
    /// Terminal target rows retained until the span's canonical MTP hand-off.
    terminal_streams: Option<Dev<'a>>,
    /// Qwen4 MoE decode: the next attention site's normed streams, written by
    /// `add_post_norm` with the MoE output and read by `hc_normed` (#552 stage 3).
    normed: Option<Dev<'a>>,
    terminal_valid: Cell<bool>,
    router_logits: Dev<'a>,
    route_ids: Dev<'a>,
    route_weights: Dev<'a>,
    wire: Dev<'a>,
    /// MTP steps: the source row of each row's feedback, and the greedy draft
    /// (U32 token, FP32 logit) of each head row.
    hidden_rows: Dev<'a>,
    argmax: Dev<'a>,
    /// The step's token ids (U32, gathered from the device embedding table;
    /// MTP chain steps: indices into the previous step's drafts).
    ids: Dev<'a>,
    /// Greedy selection of the logits rows inside the decode graph: U32 ids, then U32 statuses.
    select: Dev<'a>,
    /// Immutable pinned sources through every queued metadata read.
    staging: RefCell<crate::shared::token_table::RetainedUploads<'a>>,
    /// Pinned landing of the logits rows.
    logits_host: RefCell<HostAllocation<'a>>,
    head: Option<VocabularyHead<'a>>,
    _head_workspace: Dev<'a>,
}

/// Facts needed to construct exactly one serving step workspace. There are no
/// model weights or state banks in this factory; the owner derives these facts
/// before making the same allocation calls used by the retained serving slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WorkspacePle { fp8: bool, row_bytes: usize }

/// Matches `moe_plan.rs` (`cfg.ple_layers.iter().any(|&layer| owners[layer] == rank)`)
/// over the engine's loaded layer ownership map.
fn owner_has_ple(ple_layers: &[usize], state_map: &LayerStateMap, owner: usize) -> bool {
    ple_layers.iter().any(|&layer| state_map.layers.get(layer).is_some_and(|home| home.owner == owner))
}

fn workspace_ple_for_owner(
    ple_layers: &[usize],
    state_map: &LayerStateMap,
    owner: usize,
    engine_ple: Option<WorkspacePle>,
    mtp_only: bool,
) -> Option<WorkspacePle> {
    if mtp_only || !owner_has_ple(ple_layers, state_map, owner) {
        None
    } else {
        engine_ple
    }
}

fn validate_rank_ple_access(
    ple_layers: &[usize],
    state_map: &LayerStateMap,
    owner: usize,
    has_ple_rows: bool,
    op: &str,
) -> Result<()> {
    ensure!(
        owner_has_ple(ple_layers, state_map, owner),
        "{op} invoked on rank {owner} which owns no PLE layer"
    );
    ensure!(
        has_ple_rows,
        "{op} invoked on rank {owner} without PLE gathered-row workspace"
    );
    Ok(())
}

use cuteafd_loader_qwen4::families::qwen4::WorkspaceStepLayers as StepLayers;

fn workspace_scratch_programs(
    arch: Qwen4Architecture,
    decode: bool,
    decode_rows: usize,
    kv_format: cuteafd_core::GqaRowServingLayout,
    ple: Option<WorkspacePle>,
    mtp_only: bool,
    compact: bool,
    layers: StepLayers,
) -> Result<(Vec<String>, Option<&'static str>)> {
    cuteafd_loader_qwen4::families::qwen4::workspace_scratch_programs(
        arch,
        decode,
        decode_rows,
        kv_format,
        ple.map(|p| p.fp8),
        mtp_only,
        compact,
        layers,
    )
}

/// Resolve the same scratch planes as the dedicated, whole-rank MTP prefill slot.
pub(super) fn fitq2_mtp_scratch(
    programs: &Programs<'_>,
    decode_rows: usize,
    kv_format: cuteafd_core::GqaRowServingLayout,
) -> Result<(u64, u64)> {
    let (names, _) = workspace_scratch_programs(
        Qwen4Architecture::Moe, false, decode_rows, kv_format, None, true, false, StepLayers::Whole,
    )?;
    let scratch = |name: &str| -> Result<u64> {
        Ok(programs.spec(name)?.scratch.get("scratch").copied().unwrap_or(0) as u64)
    };
    let mut general = 0;
    for name in names {
        general = general.max(scratch(&name)?);
    }
    let topk_name = cuteafd_loader_qwen4::families::qwen4::workspace_index_topk_program(
        Qwen4Architecture::Moe,
        false,
        decode_rows,
    );
    Ok((general, scratch(&topk_name)?))
}

struct WorkspaceFactory<'a, 'b> {
    library: &'a NativeLibrary,
    programs: &'b Programs<'a>,
    cfg: &'b Qwen4Config,
    pages: usize,
    pool_pages: usize,
    prefill_rows: usize,
    decode_rows: usize,
    kv_format: cuteafd_core::GqaRowServingLayout,
    ple: Option<WorkspacePle>,
    mtp_only: bool,
    compact: bool,
    /// `cfg` is the geometry of the widest of them.
    layers: StepLayers,
    unit_prefill: bool,
    host: HostUploadFlags,
    bf16_lead_head: bool,
}

/// The inputs of every engine workspace's retained host upload owner.
/// `WorkspaceFactory::create` allocates from this value and
/// `future_host_workspaces` admits from it, so each arena's capacity is the
/// census estimate by construction (#340 D: every owner of a two-owner pack
/// refills its decode page/pool tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HostUploadFlags {
    spark: bool,
    mtp: bool,
    /// Stage raw `ple_ids` only when the engine has no mapped PLE table.
    ple_ids: bool,
    /// The shared `qwen4::packs_prefill` predicate over the admitted topology.
    packs: bool,
}

impl HostUploadFlags {
    pub(super) fn new(architecture: Qwen4Architecture, owners: usize, spark: bool, mtp: bool, ple_ids: bool) -> Self {
        Self { spark, mtp, ple_ids, packs: cuteafd_loader_qwen4::families::qwen4::packs_prefill(architecture, owners, spark, mtp) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn workspace(self, cfg: &Qwen4Config, rows: usize, decode: bool, pages: usize, pool_pages: usize,
        units: usize, logits: usize) -> Result<super::admission::HostWorkspaceBytes> {
        super::admission::HostWorkspaceBytes::new(cfg, rows, decode, pages, pool_pages, units,
            self.spark, self.mtp, self.ple_ids, logits, self.packs)
    }
}

impl<'a> WorkspaceFactory<'a, '_> {
    fn scratch(&self, name: &str) -> Result<usize> {
        Ok(self.programs.spec(name)?.scratch.get("scratch").copied().unwrap_or(0) as usize)
    }

    fn alloc(&self, bytes: usize) -> Result<Dev<'a>> {
        self.alloc_tagged(bytes, Tag::workspace("qwen4/step-workspace"))
    }

    fn alloc_tagged(&self, bytes: usize, tag: Tag) -> Result<Dev<'a>> {
        let bytes = bytes.max(256);
        Ok(Rc::new(Allocation::new(Device { library: self.library, id: self.library.cuda_get_device()? }, bytes, tag)?))
    }

    fn create(&self, t: usize, decode: bool, logit_rows: usize, span: usize, terminal_rows: usize, units: usize)
        -> Result<Workspace<'a>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("workspace");
        let h = self.cfg.hidden;
        let arch = self.cfg.architecture;
        let (names, ple_program) = workspace_scratch_programs(arch, decode, self.decode_rows, self.kv_format, self.ple, self.mtp_only,
            self.compact, self.layers)?;
        let half = self.layers != StepLayers::Whole;
        let mut scratch = 0;
        for name in names {
            // Flash Next also probes optional FP8 exports across its supported weight modes.
            let bytes = self.scratch(&name);
            scratch = scratch.max(if arch == Qwen4Architecture::Moe || ple_program == Some(name.as_str()) {
                bytes?
            } else { bytes.unwrap_or(0) });
        }
        let topk_name = cuteafd_loader_qwen4::families::qwen4::workspace_index_topk_program(
            arch,
            decode,
            self.decode_rows,
        );
        let topk = self.scratch(&topk_name);
        let topk_scratch = if arch == Qwen4Architecture::Moe {
            topk?
        } else { topk.unwrap_or(0) };
        let blocks = self.cfg.index_budget / BLOCK;
        let tables = super::admission::StepTableBytes::new(t, decode, self.pages, self.pool_pages, self.cfg.ple_rows())?;
        let host = if !decode && self.unit_prefill && units == 0 {
            super::admission::HostWorkspaceBytes::mtp(&self.cfg, t, self.pages, self.pool_pages, self.prefill_rows.div_ceil(t))?
        } else {
            self.host.workspace(self.cfg, t, decode, self.pages, self.pool_pages, units, logit_rows)?
        };
        let head_workspace = self.alloc(VOCABULARY_HEAD_WORKSPACE)?;
        let (topk, heads, hd) = (self.cfg.topk, self.cfg.heads, self.cfg.head_dim);
        Ok(Workspace {
            ple_program, rows: t, decode, slot_rows: span, row_offset: Cell::new(0), position: Cell::new(0), units: Cell::new(false),
            streams: [self.alloc(span * HC * h * 2)?, self.alloc(span * HC * h * 2)?],
            inject: self.alloc(span * HC * 2)?,
            x: self.alloc(span * h * 2)?,
            delta: self.alloc(span * h * 2)?,
            shared: self.alloc(span * h * if half { 4 } else { 2 })?,
            half: half.then(|| Ok::<_, anyhow::Error>(heads::Partials { sum: self.alloc(span * h * 4)?,
                payload: self.alloc(span * h * 2)? })).transpose()?,
            routed: self.alloc(t * h * 2)?,
            positions: self.alloc(tables.positions)?,
            rope_positions: self.alloc(tables.rope_positions)?,
            block_rope_positions: self.alloc(tables.block_rope_positions)?,
            kv_slots: self.alloc(tables.kv_slots)?,
            slots: self.alloc(tables.slots)?,
            seq_first: self.alloc(tables.seq_first)?,
            local_seq_first: if decode { None } else {
                let zero = self.alloc(tables.seq_first)?;
                self.library.cuda_zero_bytes(zero.buffer, zero.buffer.bytes)?;
                Some(zero)
            },
            table_view: Cell::new(None),
            pool_slots: self.alloc(tables.pool_slots)?,
            index_metadata: self.alloc(tables.cache_lengths)?,
            page_table: self.alloc(tables.page_table)?,
            pool_table: self.alloc(tables.pool_table)?,
            ple_ids: self.alloc(tables.ple_ids)?,
            ple_rows: match self.ple.as_ref() {
                Some(ple) => {
                    let local_rows = t * self.cfg.ple_rows();
                    let ring_rows = span * self.cfg.ple_rows();
                    let local = self.alloc(local_rows * 8)?;
                    let ids = (0..local_rows as i64).collect::<Vec<i64>>();
                    let bytes = bytes_of(&ids);
                    self.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer { bytes: bytes.len(), ..local.buffer }, bytes)?;
                    Some((self.alloc_tagged(ring_rows * ple.row_bytes, Tag::staging("qwen4/ple-gather-rows"))?, local))
                }
                None => None,
            },
            query: self.alloc(t * heads * hd * 2)?,
            gate: self.alloc(t * heads * hd * 2)?,
            index_q: self.alloc(t * self.cfg.index_heads * INDEX_DIM * 2)?,
            attn: self.alloc(t * heads * hd * 2)?,
            blocks: self.alloc(t * blocks * 4)?,
            indices: self.alloc(t * SPARSE_TOPK * 4)?,
            lengths: self.alloc(t * 4)?,
            scratch: self.alloc(scratch)?,
            topk_scratch: {
                let zero = self.alloc(topk_scratch)?;
                self.library.cuda_zero_bytes(zero.buffer, zero.buffer.bytes)?;
                zero
            },
            logits: self.alloc(logit_rows * self.cfg.vocab_size * 4)?,
            logit_rows, logit_offset: Cell::new(0),
            terminal_streams: (terminal_rows > 0).then(|| self.alloc(terminal_rows * HC * h * 2)).transpose()?,
            normed: (decode && self.cfg.architecture == Qwen4Architecture::Moe)
                .then(|| self.alloc(t * HC * h * 2)).transpose()?,
            terminal_valid: Cell::new(false),
            router_logits: self.alloc(t * self.cfg.experts * 4)?,
            route_ids: self.alloc(t * topk * 4)?,
            route_weights: self.alloc(t * topk * 4)?,
            wire: self.alloc(t * (h + h / 32))?,
            hidden_rows: self.alloc(t * 4)?,
            argmax: self.alloc(logit_rows * 8)?,
            ids: self.alloc(tables.ids)?,
            select: self.alloc(logit_rows * 8)?,
            logits_host: RefCell::new(HostAllocation::new(self.library,
                usize::try_from(host.logits)?, Tag::staging("qwen4/logits-host"))?),
            staging: RefCell::new(crate::shared::token_table::RetainedUploads::new(
                Device { library: self.library, id: self.library.cuda_get_device()? }, host.uploads)?),
            // Target and MTP logits return to owner zero; peer workspaces never project.
            // SAFETY: the workspace buffer lives in the same struct and drops after the head.
            head: if self.bf16_lead_head {
                Some(unsafe { self.library.vocabulary_head_rows(head_workspace.buffer.ptr, h as u32, logit_rows as u32,
                    self.cfg.vocab_size as u32, crate::shared::target_head::TargetHead::configured().native_mode())? })
            } else { None },
            _head_workspace: head_workspace,
        })
    }
}

/// Address pair for a sequence's contiguous metadata. The caller borrows its
/// workspace through submission; the engine retains that workspace through drain.
#[derive(Clone, Copy)]
pub(super) struct AttentionTables {
    pages: *mut c_void,
    pools: *mut c_void,
    width: usize,
}

impl Workspace<'_> {
    fn row_table(&self, buffer: &Dev<'_>, width: usize) -> *mut c_void {
        buffer.buffer.ptr.wrapping_byte_add(self.table_view.get().unwrap_or(0) * width)
    }

    fn first_table(&self) -> *mut c_void {
        if self.table_view.get().is_some() {
            self.local_seq_first.as_ref().expect("prefill member first plane").buffer.ptr
        } else { self.seq_first.buffer.ptr }
    }

    fn attention_tables(&self, [page_offset, pool_offset]: [usize; 2], width: usize) -> AttentionTables {
        AttentionTables {
            pages: self.page_table.buffer.ptr.wrapping_byte_add(page_offset * size_of::<i32>()),
            pools: self.pool_table.buffer.ptr.wrapping_byte_add(pool_offset * size_of::<i32>()),
            width,
        }
    }

    fn live(&self, buffer: &Dev<'_>, stride: usize) -> *mut c_void {
        self.live_buffer(buffer, stride).ptr
    }
    fn unit_offset(slot: usize, unit_rows: usize) -> usize { slot * unit_rows }

    fn live_buffer(&self, buffer: &Dev<'_>, stride: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        let offset = self.row_offset.get() * stride;
        assert!(offset < buffer.buffer.bytes);
        cuteafd_ffi::CuteafdDeviceBuffer { ptr: buffer.buffer.ptr.wrapping_byte_add(offset),
            bytes: buffer.buffer.bytes - offset, ..buffer.buffer }
    }

    fn ple_slot_range(row_offset: usize, unit_rows: usize, ple_rows: usize, row_bytes: usize) -> (usize, usize) {
        let row_stride = ple_rows * row_bytes;
        (row_offset * row_stride, unit_rows * row_stride)
    }

    /// Disjoint per-wave-slot device slice inside `ple_rows.0` so overlapping
    /// multi-wave prefill slots never alias or serialize PLE H2D landings.
    fn ple_slot_buffer(&self, gathered: &Dev<'_>, ple_rows: usize, row_bytes: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        let (offset, bytes) = Self::ple_slot_range(self.row_offset.get(), self.rows, ple_rows, row_bytes);
        assert!(offset.checked_add(bytes).is_some_and(|end| end <= gathered.buffer.bytes),
            "PLE ring slot [{offset}..+{bytes}) exceeds gathered workspace {}", gathered.buffer.bytes);
        cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: gathered.buffer.ptr.wrapping_byte_add(offset),
            bytes,
            ..gathered.buffer
        }
    }
}

/// One MTP row: the pair (target or draft pre-mixer streams at `position`,
/// the token at `position + 1`), its streams read from row `source` of the step's source.
#[derive(Debug, Clone, Copy)]
pub struct MtpRow {
    pub position: usize,
    pub token: u32,
    pub source: i32,
}

/// A sequence's rows of an MTP step (contiguous, in position order).
pub struct MtpGroup<'p> {
    pub placement: &'p Qwen4Placement,
    pub rows: Vec<MtpRow>,
}

/// The tokens an MTP step embeds.
#[derive(Debug, Clone, Copy)]
pub enum MtpTokens<'t> {
    /// Host token ids, one per row.
    Host(&'t [u32]),
    /// Chain steps: row `r` embeds draft `index[r]` of the deferred step `step`.
    Drafts { step: usize, index: &'t [u32] },
}

/// What an MTP step with head rows hands back.
#[derive(Debug, Clone, Copy)]
pub enum MtpOut {
    /// Each head row's greedy draft (token, logit) now, and with `logits`
    /// the head rows' FP32 logits (synchronizes).
    Download { logits: bool },
    /// The drafts stay on the device as step `step` of the draft cycle
    /// ([`Qwen4Engine::mtp_drafts`] reads them back).
    Defer { step: usize },
}

/// Draft steps one cycle can defer (the most drafts a sequence verifies).
pub const MTP_DEFERRED_STEPS: usize = DECODE_ROWS;

/// Where an MTP step reads its rows' streams.
#[derive(Debug, Clone, Copy)]
pub enum MtpSource {
    /// The stash of target rows (row `slot * MTP_PENDING_ROWS + i`).
    Pending,
    /// The previous MTP step's output streams in the same workspace.
    Chain,
    /// The workspace's final target streams of its last step (prefill).
    Target,
    /// A caller buffer of `[rows, 4, H]` streams (golden checks).
    Buffer(*mut c_void),
}

fn validate_layer_owners(owners: &[usize], devices: usize) -> Result<()> {
    ensure!(!owners.is_empty() && matches!(devices, 1 | 2), "invalid Qwen attention owners");
    ensure!(owners.iter().all(|&owner| owner < devices), "Qwen attention owner out of range");
    if devices == 1 { return Ok(()); }
    cuteafd_loader_qwen4::placement::families::qwen4::check_dual_layer_owners(owners)
}

/// Diagnostic runs may load a prefix of the target. Preserve its checkpoint layer order
/// when assigning compact GDN ordinals, and give the separate MTP layer only QSA state.
fn hybrid_state_map(cfg: &Qwen4Config, kinds: &[Qwen4Attention], mtp: Option<Qwen4Attention>,
    owners: &[usize], devices: usize) -> Result<LayerStateMap> {
    ensure!(cfg.attention.starts_with(kinds), "Qwen target layer kinds disagree with the checkpoint");
    ensure!(mtp.is_none() || (mtp == Some(Qwen4Attention::Full) && cfg.mtp_layers == 1),
        "Qwen MTP requires one separate full-attention layer");
    validate_layer_owners(owners, devices)?;
    LayerStateMap::new(kinds, owners, devices)
}

pub struct Qwen4Engine<'a> {
    terminal: Cell<crate::shared::peer_split::TerminalState>,
    pub spark_bf16: bool,
    quantize_grids: Vec<Fp8QuantizeGrid>,
    active_owner: Cell<usize>,
    pub library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub cfg: Qwen4Config,
    /// One GPU's geometry with the head split (`ATTENTION_PLACEMENT=heads`); `kv`, `index` and the GDN banks
    /// then hold GPU 0's halves of every layer followed by GPU 1's.
    half: Option<Qwen4Config>,
    pub weights: Qwen4Weights<'a>,
    pub ple: Option<super::ple::PleTable<'a>>,
    pub stream: *mut c_void,
    rank_streams: Vec<Rc<crate::shared::memory::device::Stream<'a>>>,
    pub max_context: usize,
    pub prefill_rows: usize,
    pub(super) prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
    pub(super) host_prefix_config: Option<cuteafd_hostcache::config::Config>,
    host_memory_admitted: bool,
    /// What every prefix mark holds of the external drafter, on the first card (`--prefix-draft`).
    pub(super) mark_ring_bytes: usize,
    /// Host owners the recipe admitted before allocation; None without a solve.
    pub(super) admitted_host: Option<cuteafd_loader_qwen4::placement::families::qwen4::QwenHost>,
    request_id: Cell<u64>,
    pub pages: usize,
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    /// The target layers' records; half the KV heads each with the head split.
    pub kv_width: KvWidth,
    /// The MTP layer's records, always whole.
    pub mtp_kv_width: KvWidth,
    pub slots: usize,
    /// Option (a) BMS open-page staging, launch rows, split sealer and staging slots when BMS is active.
    bms: Option<super::bms::Qwen4Bms<'a>>,
    /// Root full-attention KV arenas backing `kv` + `index` views (4 KiB dma-buf exportable when `KV_TIER=spark|spark-ddr5`).
    kv_arenas: Vec<Dev<'a>>,
    /// Admitted `#1519` Spark KV-tiering spec consumed once by `serve::prefix_cache`.
    pub(super) spark_kv_tier: RefCell<crate::shared::prefix::SparkKvTierSlot>,
    /// Human-readable topology tag for Spark KV-tier runtime diagnostics (`NxRTX+MxSpark`).
    pub(super) spark_kv_topology: RefCell<String>,
    /// Exact runtime Spark KV vault unit capacity (`SparkKvTierPlan::runtime_capacity_units`) for `#1623` parity.
    pub(super) spark_kv_units: Cell<u64>,
    /// Planner-admitted `#1623` `KV_TIER` host-vault plan verified non-tautologically before runtime allocation.
    pub(super) planned_kv_tier_host: RefCell<Option<cuteafd_core::prefix::KvTierHostVaultPlan>>,
    /// Per full layer: the K/V record pool ([`Self::cache`]).
    kv: Vec<Option<Dev<'a>>>,
    /// One global layer map; recurrent pools are compact only within an owner.
    state_map: LayerStateMap,
    gdn_banks: Vec<DeviceOwner<'a, GdnBank<'a>>>,
    /// Per full layer: pooled block keys, and its ordinal among its owner's full layers.
    index: Vec<Option<(Dev<'a>, usize)>>,
    /// Per owner: the raw index keys (BF16, 128 wide) of each sequence's open block in every full
    /// layer, and the speculative steps' records.
    index_tails: Vec<Option<IndexTails<'a>>>,
    /// PLE conv state pool (BF16 [slots, 9, 4H]) and its speculative replay record ([64, 4H]).
    ple_state: Option<Dev<'a>>,
    ple_replay: Option<Dev<'a>>,
    /// Mapped PLE table: the current step's rows, gathering until the PLE layer.
    ple_pending: RefCell<Option<crate::shared::mapped_table::PendingRows>>,
    /// The MTP layer's K/V records, pooled block keys and index tails (`MTP_TAIL`, `MTP_DRAFT_TAIL`),
    /// and the stash of target pre-mixer stream rows awaiting the MTP (BF16 [slots, 64, 4, H]).
    mtp_kv: Option<(Dev<'a>, Dev<'a>, IndexTails<'a>)>,
    /// Whether the last MTP step was a chained draft, so `MTP_DRAFT_TAIL` continues the chain.
    mtp_chained: Cell<bool>,
    mtp_pending: Option<Dev<'a>>,
    /// Where the last step left its final streams (decode, stream buffer).
    last_streams: std::cell::Cell<(bool, usize)>,
    last_stream_offset: Cell<usize>,
    /// Where the last MTP step left its output streams (decode, stream buffer).
    mtp_streams: std::cell::Cell<(bool, usize)>,
    /// Pool-cache pages: one per allocation unit (`pages / UNIT_PAGES`).
    pub pool_pages: usize,
    workspace: RefCell<Option<Workspace<'a>>>,
    mtp_prefill_workspace: RefCell<Option<Workspace<'a>>>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    peer_workspace: RefCell<Option<Workspace<'a>>>,
    peer_decode_workspace: RefCell<Option<Workspace<'a>>>,
    workspaces_prepared: Cell<bool>,
    experts: Option<Experts<'a>>,
    hops: Option<crate::shared::peer_split::hop::HopLink<'a>>,
    /// Host seconds: GPU wait before expert exchanges, the exchanges.
    pub profile: RefCell<[f64; 2]>,
    graphs: RefCell<Vec<GraphBank<GraphKey, GraphExec<'a>>>>,
    pub(super) use_graphs: bool,
    pub(super) bucketed: bool,
    last_verify: LastVerify,
    /// Non-null only while issuing the body of a live graph segment.
    live_rows_ptr: Cell<*mut c_void>,
    /// Per-rank program and arena ownership observed by the graph census.
    pub(super) census_owners: Vec<super::graph_census::CensusOwner>,
    /// Per-rank graph reserves admitted by `QwenMoe` for `Qwen4Architecture::Moe`.
    pub(super) moe_graph_reserves: Option<Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>>,
    /// Test-only override for BF16 target head mode on CPU fixtures that omit `launch_tensor_invariant`.
    #[cfg(test)]
    pub(super) target_head_override: Option<crate::shared::target_head::TargetHead>,
    /// The bounded graph cache is configured for this launch: lazy exact-row
    /// capture and miss accounting are on. Cleared only by `--decode-graphs false`.
    graph_capture: Cell<bool>,
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    /// Observer seeded and startup graph initialization completed.
    graph_warmed: Cell<bool>,
    /// Prefill programs over FP8-only projections quantize their activations
    /// (W8A8, `fp8_rows` 1) instead of W8A16 (`--fp8-prefill-w8a8`).
    pub w8a8_prefill: bool,
    packed_row_cap: Cell<Option<usize>>,
    /// L2 prefetch of the next layer's weights during decode exchanges.
    pub l2: Option<crate::shared::l2_prefetch::L2Prefetch>,
    /// The token embedding table (resident on this GPU or read from its shard).
    pub embedding: TokenEmbedding<'a>,
    /// Active decode/verify row capacity (`64` or `128`).
    pub decode_rows: usize,
    /// Deferred MTP drafts of a cycle: U32 [MTP_DEFERRED_STEPS, decode_rows].
    /// Allocated only when native MTP weights are loaded.
    mtp_drafts: Option<Dev<'a>>,
    pub(super) attention_plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
    /// The external DFlash2 drafter (`--draft`), installed after the target is resident.
    dflash: std::cell::OnceCell<super::dflash::Qwen4Dflash<'a>>,
    /// Rows of the running prefill call the drafter taps, as (first row, rows, first tap row)
    /// relative to the rows a layer entry covers; None taps the entry's tail from tap row 0.
    tap_spans: RefCell<Option<Vec<(usize, usize, usize)>>>,
    /// An MC compact view's trellis core (#610), bound after admission.
    compact: Option<compact::CompactCore<'a>>,
    /// Opt-in elastic VMM KV plane pool & coordinator (`None` when `ELASTIC_VMM=off`).
    elastic_vmm: Option<super::elastic::Qwen4ElasticVmmState<'a>>,
    /// Test-only CPU mock exchange backing `with_partial_spark_exchange` while preserving the real
    /// `self.spark_link(0).borrow_mut()` lock/drop lifecycle.
    #[cfg(test)]
    pub(crate) test_partial_exchange:
        Option<RefCell<crate::shared::spark_waves::test_support::MockExchange<'a>>>,
}

/// What a graph holds of its segment's layer. Only the head split cuts a layer into parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Part {
    Whole,
    /// Up to the attention partial.
    Attention,
    /// The attention sum and the step into the FFN.
    Ffn,
    /// GPU 0's streams finished for this segment: through its PLE, or into the head after the last layer.
    Finish,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct GraphKey {
    live: bool,
    segment: usize,
    part: Part,
    /// Segments `segment..` through the head as one executable (#552 stage 5).
    tail: bool,
    rows: usize,
    spec: bool,
    head: bool,
    long: bool,
    page_width: usize,
    page_stride: usize,
    pool_stride: usize,
}

impl GraphKey {
    fn new(segment: usize, rows: usize, attention: Option<Qwen4Attention>, tables: &StepTables) -> Self {
        Self::for_segment(segment, attention, rows, tables.header.map(|header| header.bucket_rows as usize),
            tables.spec, tables.long, [tables.page_width, tables.page_stride, tables.pool_stride])
    }

    pub(super) fn for_segment(segment: usize, attention: Option<Qwen4Attention>, rows: usize,
        bucket: Option<usize>, spec: bool, long: bool, strides: [usize; 3]) -> Self {
        let full = attention == Some(Qwen4Attention::Full);
        Self { segment, part: Part::Whole, tail: false, rows: bucket.unwrap_or(rows), live: bucket.is_some(), spec: attention.is_some() && spec,
            head: attention.is_none(), long: full && long, page_width: if full { strides[0] } else { 0 },
            page_stride: if full { strides[1] } else { 0 }, pool_stride: if full && long { strides[2] } else { 0 } }
    }

    /// Exact-row segments `first..=layers` (the head included) as one executable: keyed by
    /// everything any of its layers' keys holds, the full-attention table geometry included.
    pub(super) fn tail(first: usize, rows: usize, spec: bool, long: bool, strides: [usize; 3]) -> Self {
        Self { segment: first, part: Part::Whole, tail: true, rows, live: false, spec, head: true, long, page_width: strides[0],
            page_stride: strides[1], pool_stride: if long { strides[2] } else { 0 } }
    }

    /// `part` of head-split layer `index`, whose `attention` is None after the last layer. Only the attention part
    /// reads the attention tables.
    fn heads(part: Part, index: usize, rows: usize, attention: Option<Qwen4Attention>, tables: &StepTables) -> Self {
        let bucket = tables.header.map(|header| header.bucket_rows as usize);
        let key = match part {
            Part::Whole | Part::Attention => Self::new(index, rows, attention, tables),
            Part::Ffn => Self::for_segment(index, Some(Qwen4Attention::Gdn), rows, bucket, false, false, [0; 3]),
            Part::Finish => Self::for_segment(index, attention.map(|_| Qwen4Attention::Gdn), rows, bucket, tables.spec, false, [0; 3]),
        };
        Self { part, ..key }
    }

    fn tail_for(first: usize, rows: usize, tables: &StepTables) -> Self {
        Self::tail(first, rows, tables.spec, tables.long, [tables.page_width, tables.page_stride, tables.pool_stride])
    }
}

/// Whether exact-row decode replays segments `1..=layers` as one tail executable (#552 stage 5):
/// every layer resident, PLE (if any) no later than layer 1 (its rows are finished before the
/// tail launch), and every MoE block from layer 1 on capturable inside its segment. The engine's
/// decode path and the graph census both decide the executable layout with this predicate.
pub(super) fn tail_graph_layout(ple_layers: &[usize], resident_layers: usize, layers: usize,
    capturable: impl Fn(usize) -> bool) -> bool {
    resident_layers == layers && ple_layers.iter().all(|&index| index <= 1) && (1..layers).all(capturable)
}

struct GraphExec<'a>(*mut c_void, Device<'a>);

impl Drop for GraphExec<'_> {
    fn drop(&mut self) {
        if self.1.library.is_quarantined_after_failed_drain() { return; }
        // SAFETY: the executable graph is owned here and its execution stream drained.
        let _ = self.1.run(|| unsafe { self.1.library.cuda_graph_exec_destroy(self.0) });
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices viewed as bytes for host->device copies.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// Where the step's streams live after each layer (for callbacks and forcing).
type LayerHook<'h> = Option<&'h mut dyn FnMut(usize, &[u8]) -> Result<()>>;
type Forced<'h> = Option<&'h dyn Fn(usize) -> Option<Vec<u8>>>;
type CheckedForced<'h> = Option<&'h dyn Fn(usize) -> Result<Option<Vec<u8>>>>;

struct LiveLayer {
    owner: usize,
    attention: Qwen4Attention,
    w8: bool,
    ple_fp8: Option<bool>,
}

fn required_live_programs(arch: Qwen4Architecture, layout: cuteafd_core::GqaRowServingLayout, cap: &str,
    layers: impl IntoIterator<Item = LiveLayer>) -> std::collections::BTreeSet<(usize, String)> {
    let mut required = std::collections::BTreeSet::new();
    for layer in layers {
        let mut add = |name: &str| { required.insert((layer.owner, format!("{name}_live"))); };
        for op in [FixedProgram::HcPre, FixedProgram::HcPostPre, FixedProgram::HcPost] { add(op.name(arch)); }
        if let Some(fp8) = layer.ple_fp8 {
            add(if arch == Qwen4Architecture::FlashNext { cuteafd_loader_qwen4::families::qwen4::flash_ple_program(fp8, true) }
                else { FixedProgram::PleFp8.name(arch) });
        }
        match layer.attention {
            Qwen4Attention::Gdn => add(&layer_program_name(arch, layer.w8, "gdn", cap)),
            Qwen4Attention::Full => {
                add(&layer_program_name(arch, layer.w8, "attn_projection", cap));
                add(&kv_program_name(arch, layout, "attn_post_c"));
                add(&format!("{}index_topk_{cap}", prefix(arch)));
                add(FixedProgram::IndexExpand.name(arch));
                add(&format!("{}_{cap}", kv_program_name(arch, layout, "sparse_gqa")));
                add(&layer_program_name(arch, layer.w8, "attn_o", cap));
            }
        }
    }
    required
}

fn resolve_qwen_buckets(family: &str, mode: crate::shared::decode_graph::DecodeGraphBuckets,
    graphs: impl Into<crate::shared::decode_graph::DecodeGraphState>, buckets: &[usize], ple: bool, selected: bool,
    reason: Option<crate::shared::decode_graph::BucketReason>,
    required: impl FnOnce() -> std::collections::BTreeSet<(usize, String)>,
    linked: impl Fn(usize, &str) -> bool) -> Result<bool> {
    use crate::shared::decode_graph::{self, BucketReason, DecodeGraphBuckets, LiveDecodeRequirements, ProjectionThreshold};
    let reason = reason.or_else(|| (mode == DecodeGraphBuckets::Auto && !selected).then_some(BucketReason::FamilyUnqualified));
    decode_graph::resolve_decode_graph_buckets_with_preflight(family, mode, graphs, buckets, reason, || {
        let missing = required().into_iter().filter(|(rank, name)| !linked(*rank, name))
            .map(|(rank, name)| format!("rank {rank} {name}")).collect();
        LiveDecodeRequirements::checked(Vec::new(), missing)
    }, |buckets| {
        let ple_kv = [ProjectionThreshold { name: "ple.kv", skinny_rows: cuteafd_loader_qwen4::families::qwen4::PLE_SKINNY_ROWS }];
        decode_graph::check_bucket_thresholds(buckets, if ple { &ple_kv } else { &[] })
    })
}

struct RestoreCell<'c, T: Copy>(&'c Cell<T>, T);
impl<T: Copy> Drop for RestoreCell<'_, T> {
    fn drop(&mut self) { self.0.set(self.1); }
}

impl<'a> Qwen4Engine<'a> {
    pub fn decode_cap(&self) -> &'static str {
        decode_cap_for(self.decode_rows)
    }

    pub(super) fn configure_buckets(&mut self, mode: crate::shared::decode_graph::DecodeGraphBuckets, selected: bool,
        reason: Option<crate::shared::decode_graph::BucketReason>) -> Result<()> {
        use crate::shared::decode_graph::{BucketReason, DecodeGraphState};
        let reason = if self.kv_format.bms_layout().is_some() { Some(BucketReason::BmsUnqualified) } else { reason };
        let graphs = self.moe_graph_reserves.as_ref().map_or_else(|| self.use_graphs.into(),
            |reserves| DecodeGraphState::effective(self.use_graphs, reserves.iter().copied()));
        let ple = self.cfg.ple_layers.iter().any(|&index| index < self.weights.layers.len());
        let arch = self.cfg.architecture;
        let kv = self.kv_format;
        let cap = self.decode_cap().to_owned();
        let half = self.half.is_some();
        let has_full = self.weights.layers.iter().any(|layer| layer.attention == Qwen4Attention::Full);
        let has_gdn = self.weights.layers.iter().any(|layer| layer.attention == Qwen4Attention::Gdn);
        let ple_fp8 = self.ple.as_ref().is_some_and(|p| p.fp8);
        self.bucketed = resolve_qwen_buckets(self.cfg.family_id(), mode, graphs,
            cuteafd_loader_qwen4::families::qwen4::decode_graph_buckets(self.decode_rows), ple, selected, reason,
            || {
                if half {
                    let mut req = std::collections::BTreeSet::new();
                    let pfx = heads::prefix(arch);
                    let suffix = kv.program_suffix();
                    for rank in 0..2 {
                        for op in [FixedProgram::HcPre, FixedProgram::HcPostPre, FixedProgram::HcPost] {
                            req.insert((rank, format!("{}_live", op.name(arch))));
                        }
                        if rank == 0 && ple {
                            let ple_name = if arch == Qwen4Architecture::FlashNext {
                                cuteafd_loader_qwen4::families::qwen4::flash_ple_program(ple_fp8, true)
                            } else {
                                FixedProgram::PleFp8.name(arch)
                            };
                            req.insert((0, format!("{ple_name}_live")));
                        }
                        if has_gdn {
                            req.insert((rank, format!("{pfx}gdn_{cap}_live")));
                        }
                        if has_full {
                            req.insert((rank, format!("{pfx}attn_projection_{cap}_live")));
                            req.insert((rank, format!("{pfx}attn_post_c{suffix}_live")));
                            req.insert((rank, format!("{}index_topk_{cap}_live", prefix(arch))));
                            req.insert((rank, format!("{}_live", FixedProgram::IndexExpand.name(arch))));
                            req.insert((rank, format!("{pfx}sparse_gqa{suffix}_{cap}_live")));
                            req.insert((rank, format!("{pfx}attn_o_{cap}_live")));
                        }
                        req.insert((rank, format!("{}_live", heads::shared(arch))));
                    }
                    req
                } else {
                    required_live_programs(arch, kv, &cap,
                        self.weights.layers.iter().enumerate().map(|(index, layer)| LiveLayer {
                            owner: self.state_map.layers[index].owner, attention: layer.attention, w8: Self::w8(layer),
                            ple_fp8: self.cfg.ple_layers.contains(&index).then_some(ple_fp8),
                        }))
                }
            }, |rank, name| self.gdn_banks[rank].programs.contains(name))?;
        Ok(())
    }

    /// Decode graphs keyed by each step's own row count (no live-row buckets).
    pub(super) fn exact_row_graphs(&self) -> bool { self.use_graphs && !self.bucketed }

    pub(super) fn last_verify_rows(&self, rows: usize, speculative: bool) -> usize {
        self.last_verify.rows_for(rows, speculative)
    }

    fn is_decode_cap(cap: &str) -> bool {
        matches!(cap, "m64" | "m128")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, stream: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize,
        pages: usize, slots: usize, kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>) -> Result<Self> {
        Self::new_with_decode_rows(library, programs, cfg, weights, ple, stream, max_context, prefill_rows, None, pages, slots, DECODE_ROWS, kv_format, embedding)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_decode_rows(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, stream: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize,
        prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize, kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>) -> Result<Self> {
        Self::new_with_decode_rows_elastic(library, programs, cfg, weights, ple, stream, max_context, prefill_rows, prefill_shape, pages, slots, decode_rows, kv_format, embedding, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_decode_rows_elastic(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, stream: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize,
        prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize, kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>,
        elastic: Option<super::elastic::Qwen4ElasticSetup>) -> Result<Self> {
        Self::new_with_decode_rows_dmabuf(library, programs, cfg, weights, ple, stream, max_context, prefill_rows, prefill_shape, pages, slots, decode_rows, kv_format, embedding, elastic, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_decode_rows_dmabuf(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, stream: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize,
        prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize, kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>,
        elastic: Option<super::elastic::Qwen4ElasticSetup>, dmabuf_kv: bool) -> Result<Self> {
        let device = Device { library, id: library.cuda_get_device()? };
        let owners = vec![0; weights.layers.len()];
        Self::new_placed_with_decode_rows_dmabuf(library, cfg, weights, ple, &owners, &[(device, programs, stream)],
            max_context, prefill_rows, prefill_shape, pages, slots, decode_rows, kv_format, embedding, elastic, dmabuf_kv)
    }

    /// Whole-width attention owners; head, embedding and MTP remain on rank zero.
    /// Execution is enabled separately, after TP2 exchange and graph admission.
    #[allow(clippy::too_many_arguments)]
    pub fn new_placed(library: &'a NativeLibrary, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, owners: &[usize],
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<crate::shared::memory::device::Stream<'a>>)], max_context: usize,
        prefill_rows: usize, pages: usize, slots: usize,
        kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>) -> Result<Self> {
        Self::new_placed_with_decode_rows_elastic(library, cfg, weights, ple, owners, ranks, max_context, prefill_rows,
            None, pages, slots, DECODE_ROWS, kv_format, embedding, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_placed_with_decode_rows(library: &'a NativeLibrary, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, owners: &[usize],
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<crate::shared::memory::device::Stream<'a>>)], max_context: usize,
        prefill_rows: usize, prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize,
        kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>) -> Result<Self> {
        Self::new_placed_with_decode_rows_elastic(
            library, cfg, weights, ple, owners, ranks, max_context, prefill_rows, prefill_shape,
            pages, slots, decode_rows, kv_format, embedding, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_placed_with_decode_rows_elastic(library: &'a NativeLibrary, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, owners: &[usize],
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<crate::shared::memory::device::Stream<'a>>)], max_context: usize,
        prefill_rows: usize, prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize,
        kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>,
        elastic: Option<super::elastic::Qwen4ElasticSetup>) -> Result<Self> {
        Self::new_placed_with_decode_rows_dmabuf(
            library, cfg, weights, ple, owners, ranks, max_context, prefill_rows, prefill_shape,
            pages, slots, decode_rows, kv_format, embedding, elastic, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_placed_with_decode_rows_dmabuf(library: &'a NativeLibrary, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, owners: &[usize],
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<crate::shared::memory::device::Stream<'a>>)], max_context: usize,
        prefill_rows: usize, prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize,
        kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>,
        elastic: Option<super::elastic::Qwen4ElasticSetup>, dmabuf_kv: bool) -> Result<Self> {
        let allow_rotated_i4mr = cfg.architecture == Qwen4Architecture::Moe
            && cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                ranks.len(), 0, kv_format,
            );
        Self::new_placed_with_decode_rows_inner(
            library, cfg, weights, ple, owners, ranks, max_context, prefill_rows, prefill_shape,
            pages, slots, decode_rows, kv_format, embedding, allow_rotated_i4mr, elastic, dmabuf_kv,
        )
    }

    /// Private BMS candidate constructor admitting rotated `i4mr` across all layouts while public
    /// [`Self::new_placed_with_decode_rows`] enforces `is_public_rht128_i4mr` (`1..=2` RTX,
    /// `0..=8` Sparks on Qwen4 MoE) and keeps FlashNext, `i8:i4mr`, native MTP, and
    /// `decode_rows > 64` refused everywhere. Compiled only with `--features bms-rht128-candidate`.
    #[cfg(feature = "bms-rht128-candidate")]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn new_bms_candidate_placed_with_decode_rows(library: &'a NativeLibrary, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, owners: &[usize],
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<crate::shared::memory::device::Stream<'a>>)], max_context: usize,
        prefill_rows: usize, prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize,
        kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>) -> Result<Self> {
        Self::new_placed_with_decode_rows_inner(
            library, cfg, weights, ple, owners, ranks, max_context, prefill_rows, prefill_shape,
            pages, slots, decode_rows, kv_format, embedding, true, None, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_placed_with_decode_rows_inner(library: &'a NativeLibrary, cfg: Qwen4Config, weights: Qwen4Weights<'a>,
        ple: Option<super::ple::PleTable<'a>>, owners: &[usize],
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<crate::shared::memory::device::Stream<'a>>)], max_context: usize,
        prefill_rows: usize, prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        pages: usize, slots: usize, decode_rows: usize,
        kv_format: cuteafd_core::GqaRowServingLayout, embedding: TokenEmbedding<'a>,
        allow_rotated_i4mr: bool, elastic: Option<super::elastic::Qwen4ElasticSetup>, dmabuf_kv: bool) -> Result<Self> {
        ensure!(
            !(dmabuf_kv && elastic.as_ref().is_some_and(|s| s.config.enabled)),
            "Qwen4 KV_TIER=spark|spark-ddr5 cannot combine dma-buf KV arenas with ELASTIC_VMM=on (#1521)"
        );
        let rotated_i4mr = allow_rotated_i4mr && kv_format == cuteafd_core::GqaRowServingLayout::I4mr;
        if kv_format.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) && !rotated_i4mr {
            cuteafd_core::require_p3d_row_serving(cfg.family_id(), kv_format, None)?;
        }
        let decode_rows = cuteafd_loader_qwen4::families::qwen4::decode_capacity(decode_rows);
        if kv_format.bms_layout().is_some() {
            ensure!(weights.mtp.is_none(),
                "{} BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off", cfg.family_id());
            ensure!(decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
                "{}", cuteafd_core::BmsError::DecodeRows(decode_rows));
        }
        let decode_cap = decode_cap_for(decode_rows);
        let gdn_commit = if decode_rows <= DECODE_ROWS { FixedProgram::GdnCommit } else { FixedProgram::GdnCommit128 };
        let gdn_commit_program = if weights.peer_layers.is_empty() { gdn_commit.name(cfg.architecture) } else { heads::gdn_commit(cfg.architecture) };
        let index_commit_program = index_commit(decode_rows).name(cfg.architecture);
        ensure!(!ranks.is_empty() && ranks.len() <= 2, "Qwen supports one or two attention owners");
        ensure!(ranks.iter().all(|(device, _, _)| std::ptr::eq(device.library, library)),
            "Qwen attention owners use different native libraries");
        ensure!(ranks.len() == 1 || ranks[0].0.id != ranks[1].0.id, "duplicate Qwen owner device");
        let (home, programs, stream) = (ranks[0].0, ranks[0].1, ranks[0].2.raw);
        let rank_streams: Vec<_> = ranks.iter().map(|(_, _, s)| Rc::clone(s)).collect();
        let _home_scope = home.enter()?;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("kv");
        let kinds: Vec<_> = weights.layers.iter().map(|layer| layer.attention).collect();
        let half = (!weights.peer_layers.is_empty()).then(|| heads::geometry(&cfg, &weights, owners, ranks, max_context, decode_rows, kv_format))
            .transpose()?;
        // With the head split GPU 0 is the entry owner of every layer.
        let entry = vec![0; weights.layers.len()];
        let owners = if half.is_some() { &entry[..] } else { owners };
        let state_map = if half.is_some() { LayerStateMap::replicated(&kinds, ranks.len())? } else {
            hybrid_state_map(&cfg, &kinds, weights.mtp.as_ref().map(|m| m.layer.attention), owners, ranks.len())? };
        let quantize_grids = ranks.iter().map(|(device, _, _)|
            device.run(|| Ok(Fp8QuantizeGrid::new(library.sm_count()?, None)?))).collect::<Result<Vec<_>>>()?;
        ensure!(embedding.hidden() == cfg.hidden, "embedding rows of {} for hidden {}", embedding.hidden(), cfg.hidden);
        if cfg.architecture == Qwen4Architecture::FlashNext {
            cfg.check_programs()?;
        }
        for (_, programs, _) in ranks {
            super::programs::validate_selected(&cfg, programs, max_context, kv_format, |name|
                !name.ends_with("_live") && super::programs::selected(cfg.architecture, name, kv_format))?;
        }
        // The MTP layer's records keep every KV head, the head split's target records half of them.
        let mtp_kv_width = KvWidth { record: kv_format.record_bytes(cfg.kv_heads, cfg.head_dim), page: kv_format.page_bytes(cfg.kv_heads, cfg.head_dim, PAGE_ROWS) };
        let kv_width = half.as_ref().map_or(mtp_kv_width, |half| KvWidth { record: half.kv_record_bytes(kv_format), page: half.kv_page_bytes(kv_format) });
        let kv_suffix = kv_format.program_suffix();
        let namespace = prefix(cfg.architecture);
        for (owner, (_, owner_programs, _)) in ranks.iter().enumerate() {
            for cap in [decode_cap, "m4096"] {
                // `heads::geometry` checked the half programs; the MTP layer runs the whole ones.
                for layer in weights.layers.iter().enumerate()
                    .filter(|(global, layer)| !layer.half && owners[*global] == owner).map(|(_, layer)| layer)
                    .chain(weights.mtp.iter().filter(|_| owner == 0).map(|m| &m.layer))
                    .filter(|layer| layer.attention == Qwen4Attention::Full) {
                    owner_programs.spec(&format!("{namespace}sparse_gqa{kv_suffix}_{cap}"))?;
                    let stem = if Self::w8(layer) { "attn_projection_w8" } else { "attn_projection" };
                    owner_programs.spec(&format!("{namespace}{stem}_{cap}"))?;
                    owner_programs.spec(&format!("{namespace}attn_post_c{kv_suffix}"))?;
                    owner_programs.spec(index_commit_program)?;
                }
            }
        }
        let zeroed = |bytes: usize, tag: Tag| -> Result<Dev<'a>> {
            let allocation = Rc::new(Allocation::new(Device { library, id: library.cuda_get_device()? }, bytes.max(256), tag)?);
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        // Whole allocation units: four record pages and one pool page each.
        let mut pages = pages.max(1).next_multiple_of(UNIT_PAGES);
        let mut pool_pages = pages / UNIT_PAGES;
        let mut max_context = max_context;
        let mut elastic_vmm: Option<super::elastic::Qwen4ElasticVmmState<'a>> = None;
        let mut elastic_kv_iter: Option<std::vec::IntoIter<cuteafd_ffi::CuteafdDeviceBuffer>> = None;
        let mut elastic_device_id: Option<i32> = None;
        if let Some(setup) = elastic.as_ref().filter(|s| s.config.enabled) {
            ensure!(
                half.is_none(),
                "ELASTIC_VMM=on refuses head-split TP2 on Qwen4; use 1x RTX or whole-layer placement"
            );
            let elastic_owner = 0usize;
            let elastic_dev = ranks[elastic_owner].0;
            let n_elastic_planes = weights
                .layers
                .iter()
                .enumerate()
                .filter(|(global, layer)| {
                    owners[*global] == elastic_owner
                        && !layer.half
                        && layer.attention == Qwen4Attention::Full
                })
                .count();
            let orig_pages = pages;
            let orig_pool_pages = pool_pages;
            let static_sidecar_reserve =
                usize::try_from(crate::shared::elastic_vmm::registered_static_sidecar_reserve_bytes())
                    .context("elastic static sidecar reserve overflow")?;
            let eager_blas_extra = if crate::shared::memory_report::reconcile::device_needs_eager_blas_reserve(
                elastic_owner,
                elastic_dev.id,
            ) {
                super::elastic::elastic_eager_blas_extra_bytes()
            } else {
                0
            };
            let geom = super::elastic::align_elastic_plane_geometry(
                pages,
                kv_width.page,
                n_elastic_planes,
                setup.config.slab_bytes(),
                static_sidecar_reserve.saturating_add(eager_blas_extra),
            )?;
            pages = geom.effective_pages;
            pool_pages = geom.effective_pool_pages;
            max_context = max_context.min(pages * PAGE_ROWS);
            // Keep memory reconciliation exact to the byte after trimming planes to slab_bytes
            // (+ sidecar static graph reserve + EAGER BLAS reserve when CUDA_MODULE_LOADING=EAGER).
            let (orig_rec, orig_pool) = record_arena_bytes(orig_pages, orig_pool_pages, kv_width.page)?;
            let (_, aligned_pool) = record_arena_bytes(pages, pool_pages, kv_width.page)?;
            let mut orig_total = n_elastic_planes * (orig_rec + orig_pool);
            let mut aligned_total = n_elastic_planes * (geom.plane_bytes + aligned_pool);
            if weights.mtp.is_some() {
                let (omr, omp) = record_arena_bytes(orig_pages, orig_pool_pages, mtp_kv_width.page)?;
                let (amr, amp) = record_arena_bytes(pages, pool_pages, mtp_kv_width.page)?;
                orig_total += omr + omp;
                aligned_total += amr + amp;
            }
            let kv_delta = (aligned_total as i64) - (orig_total as i64);
            crate::shared::memory_report::reconcile::adjust_elastic_primary_kv_bytes(
                elastic_owner,
                kv_delta,
            );
            if eager_blas_extra > 0 {
                crate::shared::memory_report::reconcile::add_elastic_named_reserve(
                    elastic_owner,
                    crate::shared::memory_report::reconcile::EAGER_BLAS_INIT_RESERVE_NAME,
                    eager_blas_extra as u64,
                );
            }
            let primary_fence_streams = vec![ranks[elastic_owner].2.raw];
            let (state, kv_bufs) = super::elastic::Qwen4ElasticVmmState::new(
                setup,
                elastic_dev,
                cfg.family_id(),
                n_elastic_planes,
                geom,
                primary_fence_streams,
            )?;
            elastic_vmm = Some(state);
            elastic_kv_iter = Some(kv_bufs.into_iter());
            elastic_device_id = Some(elastic_dev.id);
        } else {
            // Static in-process sidecars (e.g. `SIDECAR_LFM3=... ELASTIC_VMM=off`) also run the
            // coordinator under `CUDA_MODULE_LOADING=EAGER`. Pure-CuTe sidecars like LFM3 do not
            // initialize cuBLAS before primary baseline sampling, so primary Qwen4 pays the ~244 MiB
            // SM120 EAGER cuBLAS/cuBLASLt module delta above the 2 MiB LAZY allowance. Trim primary
            // KV cleanly and record the exact named reserve so `memory_reconciliation` stays exact.
            let raw_eager_blas_extra = super::elastic::elastic_eager_blas_extra_bytes();
            if raw_eager_blas_extra > 0 {
                let need_ranks: Vec<usize> = ranks
                    .iter()
                    .enumerate()
                    .filter(|(owner, (dev, _, _))| {
                        crate::shared::memory_report::reconcile::device_needs_eager_blas_reserve(
                            *owner,
                            dev.id,
                        )
                    })
                    .map(|(owner, _)| owner)
                    .collect();
                if !need_ranks.is_empty() {
                    let rank_planes: Vec<(usize, usize, bool)> = (0..ranks.len())
                        .map(|owner| {
                            let n_full = weights
                                .layers
                                .iter()
                                .enumerate()
                                .map(|(global, layer)| (owners[global], layer))
                                .chain(weights.peer_layers.iter().map(|layer| (1usize, layer)))
                                .filter(|(layer_owner, layer)| {
                                    *layer_owner == owner && layer.attention == Qwen4Attention::Full
                                })
                                .count();
                            let has_mtp = owner == 0 && weights.mtp.is_some();
                            (owner, n_full, has_mtp)
                        })
                        .collect();
                    let orig_pages = pages;
                    let orig_pool_pages = pool_pages;
                    let trimmed_pages = super::elastic::trim_static_eager_blas_pages(
                        pages,
                        kv_width.page,
                        mtp_kv_width.page,
                        PAGE_ROWS * INDEX_DIM_BYTES,
                        &rank_planes,
                        &need_ranks,
                        raw_eager_blas_extra,
                    )?;
                    if trimmed_pages < orig_pages {
                        pages = trimmed_pages;
                        pool_pages = pages / UNIT_PAGES;
                        max_context = max_context.min(pages * PAGE_ROWS);
                        let (orig_rec, orig_pool) =
                            record_arena_bytes(orig_pages, orig_pool_pages, kv_width.page)?;
                        let (new_rec, new_pool) =
                            record_arena_bytes(pages, pool_pages, kv_width.page)?;
                        let (orig_mtp_rec, orig_mtp_pool) =
                            record_arena_bytes(orig_pages, orig_pool_pages, mtp_kv_width.page)?;
                        let (new_mtp_rec, new_mtp_pool) =
                            record_arena_bytes(pages, pool_pages, mtp_kv_width.page)?;
                        for &(owner, n_full, has_mtp) in &rank_planes {
                            let mut orig_total = n_full * (orig_rec + orig_pool);
                            let mut new_total = n_full * (new_rec + new_pool);
                            if has_mtp {
                                orig_total += orig_mtp_rec + orig_mtp_pool;
                                new_total += new_mtp_rec + new_mtp_pool;
                            }
                            let kv_delta = (new_total as i64) - (orig_total as i64);
                            crate::shared::memory_report::reconcile::adjust_elastic_primary_kv_bytes(
                                owner,
                                kv_delta,
                            );
                        }
                    }
                    for owner in need_ranks {
                        crate::shared::memory_report::reconcile::add_elastic_named_reserve(
                            owner,
                            crate::shared::memory_report::reconcile::EAGER_BLAS_INIT_RESERVE_NAME,
                            raw_eager_blas_extra as u64,
                        );
                    }
                }
            }
        }

        let (mut kv, mut index, mut kv_arenas) = (Vec::new(), Vec::new(), Vec::new());
        let mut full_layers = vec![0usize; ranks.len()];
        for (global, owner, layer) in weights.layers.iter().enumerate().map(|(global, layer)| (global, owners[global], layer))
            .chain(weights.peer_layers.iter().enumerate().map(|(global, layer)| (global, 1, layer))) {
            let device = ranks[owner].0;
            ensure!(layer.device()? == device.id, "Qwen layer {global} weights are not on their attention owner");
            let _layer_scope = device.enter()?;
            match layer.attention {
                Qwen4Attention::Full => {
                    let (records, pooled) = record_arena_bytes(pages, pool_pages, kv_width.page)?;
                    if elastic_device_id == Some(device.id) && owner == 0 && !layer.half {
                        // ELASTIC_VMM=on: uniform full-attention KV record planes backed by
                        // 16 MiB-aligned NativeElasticVmmPool planes; small static pooled keys
                        // stay in their own separate non-elastic allocation.
                        let vmm_buf = elastic_kv_iter
                            .as_mut()
                            .and_then(Iterator::next)
                            .context("Qwen4 elastic VMM plane count mismatch")?;
                        ensure!(
                            vmm_buf.bytes >= records,
                            "Qwen4 elastic VMM plane ({} B) smaller than required records ({records} B)",
                            vmm_buf.bytes
                        );
                        // Expose an exact `records`-byte view over the 16 MiB-aligned VMM backing so
                        // BMS formats (`i4m`, `i4mr`) see exact `pages * kv_width.page` pool bytes.
                        // SAFETY: `Qwen4Engine` declares `kv` before `elastic_vmm`, so every `vmm_alloc`
                        // view drops before `Qwen4ElasticVmmState` / `NativeElasticVmmPool` is destroyed;
                        // primary KV VAs remain mapped at all times (either to physical KV slabs or to
                        // `dummy_zero_handle`) and live page tables never reference withheld/lent slabs.
                        let vmm_alloc = Rc::new(unsafe { Allocation::borrowed_external(device, vmm_buf)? });
                        kv.push(Some(Rc::new(Allocation::view(&vmm_alloc, 0, records)?)));
                        let pooled_alloc = zeroed(pooled, Tag::kv("qwen4/kv-pooled-keys"))?;
                        index.push(Some((pooled_alloc, full_layers[owner])));
                    } else {
                        // ELASTIC_VMM=off: default single arena, upgraded to 4 KiB dma-buf
                        // exportable root arena under `KV_TIER=spark|spark-ddr5` (`#1521`).
                        let logical_bytes = records
                            .checked_add(pooled)
                            .context("Qwen4 KV arena byte overflow")?;
                        let arena = if dmabuf_kv {
                            let raw_bytes = logical_bytes
                                .checked_add(cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES)
                                .context("Qwen4 dma-buf KV arena byte overflow")?;
                            let alloc = Rc::new(Allocation::dmabuf_exportable_exact_raw(
                                device,
                                logical_bytes,
                                raw_bytes,
                                Tag::kv("qwen4/kv-arena"),
                            )?);
                            library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
                            alloc
                        } else {
                            zeroed(logical_bytes, Tag::kv("qwen4/kv-arena"))?
                        };
                        kv_arenas.push(Rc::clone(&arena));
                        kv.push(Some(Rc::new(Allocation::view(&arena, 0, records)?)));
                        index.push(Some((Rc::new(Allocation::view(&arena, records, pooled)?), full_layers[owner])));
                    }
                    full_layers[owner] += 1;
                }
                Qwen4Attention::Gdn => {
                    kv.push(None);
                    index.push(None);
                }
            }
        }
        let gdn_banks = ranks.iter().enumerate().map(|(owner, (device, programs, stream))|
            device.own(|| GdnBank::new_with_replay_rows(library, programs, stream.raw, half.as_ref().unwrap_or(&cfg).gdn_geometry(), state_map.gdn_layers[owner], slots, gdn_commit_program, decode_rows)))
            .collect::<Result<Vec<_>>>()?;
        let index_tails = ranks.iter().zip(&full_layers).map(|((device, _, _), &layers)| device.run(||
            IndexTails::new(library, index_tail_layout(layers, slots), decode_rows,
                Tag::kv("qwen4/index-tails"), Tag::kv("qwen4/index-replay")))).collect::<Result<Vec<_>>>()?;
        ensure!(weights.head.allocations().iter().all(|a| a.device.id == home.id)
            && weights.mixer.iter().all(|a| a.device.id == home.id), "Qwen head must stay on owner zero");
        if let Some(mtp) = &weights.mtp {
            ensure!(mtp.layer.device()? == home.id && mtp.envelope().iter().all(|(_, a)| a.device.id == home.id),
                "Qwen MTP must stay on owner zero");
            let residency = mtp.residency(cfg.hidden)?;
            if mtp.layer.compact() {
                ensure!(cfg.architecture == Qwen4Architecture::Moe && matches!(weights.head, Qwen4Head::Trellis(_)),
                    "split MTP requires a compact Qwen4 MoE target");
            }
            if matches!(mtp.feedback, MtpFeedback::Split(_)) {
                programs.spec("qwen4moe_mtp_norm")?;
            }
            tracing::info!(device = home.id, residency, feedback_format = mtp.feedback.format(),
                payload_bytes = mtp.bytes(), "Qwen4 MTP dense weights");
        }
        let ple_owner = cfg.ple_layers.first().filter(|&&index| index < owners.len()).map(|&index| owners[index]);
        if let Some(table) = &ple {
            for &index in cfg.ple_layers.iter().filter(|&&index| index < owners.len()) {
                ensure!(table.device == ranks[owners[index]].0.id,
                    "Qwen PLE table must load on its attention owner");
            }
        }
        let (ple_state, ple_replay) = if weights.layers.len() > cfg.ple_layers.first().copied().unwrap_or(usize::MAX) {
            let _ple_scope = ranks[ple_owner.context("Qwen PLE state owner")?].0.enter()?;
            (Some(zeroed(slots * (cfg.ple_conv - 1) * cfg.ngram_size * cfg.hc_width() * 2, Tag::kv("qwen4/ple-state"))?),
             Some(zeroed(decode_rows * cfg.hc_width() * 2, Tag::kv("qwen4/ple-replay"))?))
        } else {
            (None, None)
        };
        // The MTP layer's own attention cache and its per-slot stash of target
        // rows (snapshotted with the rest of a slot's state) are drafter state.
        let (mtp_kv, mtp_pending, mtp_drafts) = if weights.mtp.is_some() {
            let (records, pooled) = record_arena_bytes(pages, pool_pages, mtp_kv_width.page)?;
            let arena = zeroed(records + pooled, Tag::drafter_kv("qwen4/mtp-kv-arena"))?;
            // MTP steps are never speculative in the replay sense: chained drafts advance their own copy.
            let tail = Tag::drafter_kv("qwen4/mtp-index-tails");
            let tails = IndexTails::new(library, index_tail_layout(MTP_DRAFT_TAIL + 1, slots), 0, tail, tail)?
                .context("MTP index tails")?;
            (Some((Rc::new(Allocation::view(&arena, 0, records)?),
                Rc::new(Allocation::view(&arena, records, pooled)?), tails)),
             Some(zeroed(slots * MTP_PENDING_ROWS * cfg.hc_width() * 2, Tag::drafter_kv("qwen4/mtp-stash"))?),
             Some(zeroed(MTP_DEFERRED_STEPS * decode_rows * 4, Tag::drafter_workspace("qwen4/mtp-drafts"))?))
        } else {
            (None, None, None)
        };
        let bms = if kv_format.bms_layout().is_some() {
            let launch_rows = cuteafd_loader_qwen4::families::qwen4::bms_launch_rows(prefill_rows, prefill_shape);
            Some(super::bms::Qwen4Bms::new(
                &cfg, kv_format, ranks, owners, &kv, pages, UNIT_ROWS, slots,
                launch_rows, prefill_rows, decode_rows,
            )?)
        } else {
            None
        };
        let graphs = (0..gdn_banks.len()).map(|_| GraphBank::with_family(cfg.family_id())).collect::<Vec<_>>();
        Ok(Self { terminal: Cell::new(crate::shared::peer_split::TerminalState::Active), quantize_grids, active_owner: Cell::new(0), library, programs, cfg, half, weights, ple, stream, rank_streams, max_context, prefill_rows, prefill_shape, host_prefix_config: None, host_memory_admitted: false, mark_ring_bytes: 0, admitted_host: None, request_id: Cell::new(1), pages, slots, kv_format, kv_width, mtp_kv_width, bms, kv_arenas, spark_kv_tier: RefCell::new(crate::shared::prefix::SparkKvTierSlot::Unadmitted), spark_kv_topology: RefCell::new(String::new()), spark_kv_units: Cell::new(0), planned_kv_tier_host: RefCell::new(None), kv, state_map, gdn_banks, index, index_tails, ple_state, ple_replay, ple_pending: RefCell::new(None),
            mtp_kv, mtp_chained: Cell::new(false), mtp_pending,
            last_streams: std::cell::Cell::new((false, 0)), last_stream_offset: Cell::new(0), mtp_streams: std::cell::Cell::new((false, 0)),
            pool_pages, workspace: RefCell::new(None), mtp_prefill_workspace: RefCell::new(None),
            decode_workspace: RefCell::new(None), peer_workspace: RefCell::new(None),
            peer_decode_workspace: RefCell::new(None), workspaces_prepared: Cell::new(false), experts: None, hops: None, profile: RefCell::new([0.0; 2]),
            graphs: RefCell::new(graphs),
            use_graphs: true, bucketed: false, last_verify: LastVerify::default(), live_rows_ptr: Cell::new(std::ptr::null_mut()),
            census_owners: Vec::new(), moe_graph_reserves: None,
            #[cfg(test)]
            target_head_override: None,
            graph_capture: Cell::new(false),
            graph_cycles: RefCell::new(None),
            graph_warmed: Cell::new(false),
            w8a8_prefill: false, spark_bf16: false,
            packed_row_cap: Cell::new(None),
            l2: None, embedding,
            decode_rows,
            mtp_drafts,
            dflash: std::cell::OnceCell::new(), tap_spans: RefCell::new(None), compact: None,
            elastic_vmm,
            #[cfg(test)]
            test_partial_exchange: None,
            attention_plan: cuteafd_core::coordinator_programs::AttentionReductionPlan::new(DECODE_ROWS, None, None)? })
    }

    /// The resolved capture shape: one or two layer owners, and whether Sparks
    /// are attached (a 0-Spark card captures no onboarding graphs; a TP1 card
    /// captures no TP2 peer segments).
    fn graph_shape(&self) -> QwenGraphShapeKey {
        QwenGraphShapeKey::resolve(self.gdn_banks.len(),
            self.has_sparks())
    }

    /// Attach the per-owner graph banks: one bounded cache per physical device,
    /// charged to the family's graph reserve before KV sizing. Returns each
    /// device's resolved reserve.
    pub fn configure_graph_cache(&self) -> Result<Vec<u64>> {
        self.configure_graph_cache_with_trial(None)
    }

    pub(super) fn configure_graph_cache_with_trial(&self, live_trial: Option<super::graph_census::LiveTrialTicket>) -> Result<Vec<u64>> {
        let shape = self.graph_shape();
        let mut reserves = Vec::new();
        for (owner, bank) in self.graphs.borrow_mut().iter_mut().enumerate() {
            let resolved = if self.cfg.architecture == Qwen4Architecture::Moe {
                if !self.use_graphs {
                    cuteafd_loader_placement::placement::graph_reserve::disabled(owner)
                } else {
                    let admitted = self.moe_graph_reserves.as_ref().context(
                        "Qwen4 MoE decode graphs require admitted graph working-set reserves from QwenMoe",
                    )?;
                    *admitted.get(owner).context("Qwen4 MoE graph reserve missing for attention owner")?
                }
            } else if self.half.is_some() {
                if self.use_graphs { cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen_heads_resolve_reserve(owner).map_err(anyhow::Error::msg)? }
                else { cuteafd_loader_placement::placement::graph_reserve::disabled(owner) }
            } else {
                cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen_resolve_reserve(shape, owner)
                    .map_err(anyhow::Error::msg)?
            };
            let mut site = super::graph_spanning::segment(self.cfg.architecture, self.bucketed);
            match (self.cfg.architecture, self.bucketed, live_trial.as_ref()) {
                (Qwen4Architecture::Moe, true, Some(trial)) => {
                    ensure!(self.census_owners.get(owner).is_some_and(|owner| owner.live_core)
                        && resolved.source == "golden graph-census trial cap" && resolved.bytes == trial.cap_bytes,
                        "Qwen4 MoE live trial ticket requires the admitted golden census owner");
                    site.bootstrap = trial.bytes.get();
                }
                (Qwen4Architecture::Moe, true, None) => {
                    ensure!(resolved.source != "golden graph-census trial cap",
                        "Qwen4 MoE golden live census requires its isolated trial ticket");
                }
                (Qwen4Architecture::Moe, false, None) | (Qwen4Architecture::FlashNext, _, None) => {}
                _ => anyhow::bail!("Qwen4 MoE live graphs require a measured census or an isolated golden trial ticket"),
            };
            bank.attach_device(self.library, self.gdn_banks[owner].device.id, resolved.bytes, site)?;
            crate::shared::decode_graph::device::set_reserve_policy(self.gdn_banks[owner].device.id, resolved)?;
            tracing::info!(family = self.cfg.family_id(), rank = owner, reserve = resolved.bytes, source = resolved.source,
                soft_cap = resolved.base_bytes, growth_headroom = ?resolved.growth_headroom,
                bootstrap = site.bootstrap, provisional_live_trial_ticket_bytes = ?live_trial.as_ref().map(|t| t.bytes.get()),
                shape = ?shape, "Qwen graph reserve");
            reserves.push(resolved.bytes);
        }
        if self.use_graphs && reserves.iter().any(|&bytes| bytes > 0) {
            *self.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.library, &self.gdn_banks.iter().map(|bank| (bank.device.id, bank.stream)).collect::<Vec<_>>())?);
        }
        self.graph_capture.set(self.use_graphs);
        Ok(reserves)
    }

    /// Visit every owner's bank (the shared observer's pass interface).
    fn visit_graphs(&self, visit: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        let mut graphs = self.graphs.borrow_mut();
        let site = super::graph_spanning::segment(self.cfg.architecture, self.bucketed);
        for (owner, bank) in graphs.iter_mut().enumerate() {
            visit(self.gdn_banks[owner].device.id, site.name, site.spans_devices, bank)?;
        }
        Ok(())
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        // SAFETY: graph operands are borrowed persistent engine storage.
        unsafe { cycles.begin_persistent(|visit| self.visit_graphs(visit)) }
    }

    fn graph_completed(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        for bank in self.graphs.borrow_mut().iter_mut() { bank.cache_tick(); }
        // SAFETY: all owners' launches for the submitted step are queued.
        unsafe { cycles.complete() }
    }

    /// Attribute the whole step's replay work to its cycle.
    fn graph_cycle(&self, tables: &StepTables) {
        use crate::shared::decode_graph::device::Cycle;
        let cycle = if !tables.decode { Cycle::Prefill }
            else if tables.spec { Cycle::Verify }
            else { Cycle::Decode };
        for bank in self.graphs.borrow_mut().iter_mut() { bank.cache_cycle(cycle); }
    }

    /// Poll event-backed cycle completion and settle pending boundary observations.
    pub(super) fn poll_graph_cycles(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        if let Some(cycles) = cycles.as_mut() {
            cycles.poll()?;
        }
        Ok(())
    }

    /// Physical CUDA ordinals of every attention owner rank (`[d0]` for 1-RTX, `[d0, d1]` for 2-RTX).
    pub(super) fn owner_device_ids(&self) -> Vec<i32> {
        self.gdn_banks.iter().map(|bank| bank.device.id).collect()
    }

    /// Whether each GPU holds half of every layer's K/V heads.
    pub(super) fn head_split_kv(&self) -> bool { self.half.is_some() }

    /// Whole-layer attention owner rank (`0` or `1`) of every loaded target layer.
    pub(super) fn layer_owners(&self) -> Vec<usize> {
        self.state_map.layers.iter().map(|home| home.owner).collect()
    }

    /// Count of currently retained graph executables per attention owner rank.
    pub(super) fn captured_graphs_per_rank(&self) -> Vec<usize> {
        self.graphs.borrow().iter().map(|bank| bank.len()).collect()
    }

    /// Connected Spark world size (`0` when running all-local without Spark links).
    pub(super) fn spark_world_size(&self) -> usize {
        match &self.experts {
            Some(Experts::Hybrid(experts)) => experts.spark_world_size(),
            _ => 0,
        }
    }

    /// Count of target layers whose routed experts are resident locally on RTX.
    pub(super) fn local_expert_layer_count(&self) -> usize {
        match &self.experts {
            Some(Experts::Hybrid(experts)) => experts.local_layers.len(),
            _ => 0,
        }
    }

    /// Count of target layers whose routed experts execute remotely on Sparks.
    pub(super) fn remote_expert_layer_count(&self) -> usize {
        (0..self.weights.layers.len()).filter(|&layer| self.spark_layer(layer)).count()
    }

    /// Per-unit prefill row width (`prefill_shape.unit_rows` when unit prefill is active).
    pub(super) fn prefill_unit_rows(&self) -> usize {
        prefill_unit_rows_for(self.prefill_rows, self.prefill_shape)
    }

    /// Prefill pipeline depth in waves (`1` locally, `1..=4` with Sparks).
    pub(super) fn prefill_waves(&self) -> usize {
        self.prefill_shape.map_or(1, |shape| shape.waves as usize)
    }

    pub(super) fn census_state_buffers(&self) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        let mut buffers = self.persistent_state_buffers();
        buffers.extend(self.paged_buffers().into_iter().flat_map(|cache| cache.planes));
        buffers
    }

    /// The graph check's steps (prompt rows, sequences, rows of each, speculative) with `tokens` at hand, and the wide ones
    /// that this launch can't hold.
    #[allow(clippy::type_complexity)]
    fn graph_checks(&self, tokens: usize) -> (Vec<(usize, usize, usize, bool)>, Vec<String>) {
        let mut cases = vec![
            (32, 1, 1, false), (32, 5, 1, false), (32, 9, 1, false),
            (32, 1, 3, true), (32, 1, 5, true), (32, 1, 9, true),
            (32, 1, 17, true), (32, 1, 25, true), (32, 1, 33, true), (32, 1, 37, true),
        ];
        let mut missing = Vec::new();
        for (width, spec) in [(1, false), (5, true), (13, true)] {
            if tokens >= 2140 && self.max_context >= 2140 && self.pages >= 40 {
                cases.push((2100, 1, width, spec));
            } else {
                missing.push(format!("(prefill=2100, rows={width}, spec={spec}) needs 40 pages and 2140 tokens"));
            }
        }
        for (prefill, rows) in WIDE_GRAPH_CHECKS {
            let pages = rows * (prefill + 2).div_ceil(UNIT_ROWS) * UNIT_PAGES;
            if rows <= self.decode_rows.min(self.slots) && pages <= self.pages && prefill + 2 <= tokens.min(self.max_context) {
                cases.push((prefill, rows, 1, false));
            } else {
                missing.push(format!("(prefill={prefill}, rows={rows}, spec=false) needs {rows} slots, {pages} pages and {} tokens", prefill + 2));
            }
        }
        if self.bms.is_some() {
            // RFC #402 C5: a BMS verify round stays inside its anchor's 64-token page.
            for (prefill, _, width, spec) in &mut cases {
                let fits = cuteafd_core::max_verify_drafts(*prefill) + 1;
                if *width > fits { missing.push(format!("(prefill={prefill}, rows={width}, spec={spec}) with BMS, {fits} rows instead")); }
                *width = fits.min(*width);
            }
        }
        (cases, missing)
    }

    /// Names what a diagnostic leaves out. Call it before anything can fail.
    fn report_gaps(check: &str, gaps: &[String]) {
        for gap in gaps { println!("{check}: NOT CHECKED: {gap}"); }
    }

    /// Ends a diagnostic over `steps` bit-identical steps: says whether it left anything out.
    fn report_coverage(check: &str, steps: usize, gaps: &[String]) {
        if gaps.is_empty() {
            println!("{check}: COMPLETE, {steps} steps bit-identical");
        } else {
            println!("{check}: INCOMPLETE, {steps} steps bit-identical as far as checked, {} NOT CHECKED", gaps.len());
        }
    }

    /// Graphs replayed so far on each GPU that this engine decodes on.
    fn graph_replays(&self) -> Vec<(i32, u64)> {
        let snapshots = crate::shared::decode_graph::device::snapshots();
        self.gdn_banks.iter().map(|bank| bank.device.id).map(|device| (device, snapshots.iter().filter(|snapshot| snapshot.device == device)
            .flat_map(|snapshot| snapshot.cycles.values()).map(|counters| counters.hits).sum())).collect()
    }

    /// Fails unless every GPU has replayed a graph since `before`; one that ran without graphs would compare nothing.
    fn ensure_replayed(&self, before: &[(i32, u64)]) -> Result<()> {
        for ((device, now), (_, before)) in self.graph_replays().into_iter().zip(before) {
            ensure!(now > *before, "GPU {device} replayed no graph");
        }
        Ok(())
    }

    /// The first `slots` state slots and every attention cache, on every GPU.
    pub(super) fn graph_check_buffers(&self, slots: usize) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        let mut buffers: Vec<_> = (0..slots.min(self.slots)).flat_map(|slot| self.slot_regions(slot)).collect();
        if let Some(bms) = &self.bms {
            buffers.extend(bms.ranks.iter().flatten().map(|rank| rank.staging.buffer));
        }
        buffers.extend(self.paged_buffers().into_iter().flat_map(|cache| cache.planes));
        buffers
    }

    pub(super) fn snapshot_device_buffers(&self, buffers: &[cuteafd_ffi::CuteafdDeviceBuffer]) -> Result<Vec<Vec<u8>>> {
        self.drain_state()?;
        buffers.iter().map(|&buffer| {
            let mut bytes = vec![0; buffer.bytes];
            let stream = self.rank_streams.iter().find(|s| s.device.id == buffer.device_id)
                .context("Qwen state stream missing for device")?;
            stream.copy_d2h(&mut bytes, buffer)?;
            Ok(bytes)
        }).collect()
    }

    pub(super) fn restore_device_buffers(
        &self,
        buffers: &[cuteafd_ffi::CuteafdDeviceBuffer],
        saved: &[Vec<u8>],
    ) -> Result<()> {
        self.drain_state()?;
        for (&buffer, bytes) in buffers.iter().zip(saved) {
            Device { library: self.library, id: buffer.device_id }.run(|| {
                self.library.copy_h2d(buffer, bytes)
            })?;
        }
        Ok(())
    }

    pub(super) fn verify_graphed_greedy(&self, logits: &DeviceLogits, graphed: &[f32], rows: usize) -> Result<()> {
        let crate::shared::token_io::EngineGreedy { ids, statuses, .. } =
            logits.greedy.context("Qwen graphed greedy selection missing")?;
        let device = self.gdn_banks[0].device.id;
        let mut selected = vec![0u8; rows * 4];
        let mut status = vec![0u8; rows * 4];
        for (ptr, bytes) in [(ids, &mut selected), (statuses, &mut status)] {
            self.rank_streams[0].copy_d2h(bytes, cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: ptr.cast_mut(), bytes: rows * 4, device_id: device, ..Default::default()
            })?;
        }
        ensure!(status.iter().all(|&byte| byte == 0), "Qwen graphed greedy selection/status failed");
        for (row, id) in selected.chunks_exact(4).enumerate() {
            let values = &graphed[row * self.cfg.vocab_size..][..self.cfg.vocab_size];
            let expected = (1..values.len()).fold(0, |best, i| if values[i] > values[best] { i } else { best });
            ensure!(u32::from_le_bytes(id.try_into()?) as usize == expected, "Qwen graphed greedy id differs");
        }
        Ok(())
    }

    pub fn set_experts(&mut self, experts: Experts<'a>) {
        self.experts = Some(experts);
    }

    pub fn install_hybrid(&mut self, mut experts: HybridExperts<'a>,
        placement: &cuteafd_loader_placement::placement::Placement, spec: cuteafd_loader_placement::placement::HopSpec) -> Result<()> {
        let planned = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        if let Some(partial) = &experts.partial {
            let partial = partial.borrow();
            ensure!(
                self.gdn_banks.len() == 1 && !experts.transport.is_empty(),
                "Qwen partial expert cache requires 1 coordinator GPU and active Sparks"
            );
            ensure!(
                experts.local_layers == planned,
                "Qwen resident expert IDs differ from admitted whole-pinned homes"
            );
            let mut expected_whole = planned.clone();
            for &layer_id in partial.layers.keys() {
                ensure!(
                    expected_whole.binary_search(&layer_id).is_err(),
                    "Qwen partial expert layer {layer_id} overlaps whole-pinned layer"
                );
                expected_whole.push(layer_id);
            }
            expected_whole.sort_unstable();
            ensure!(
                matches!(&experts.local, Some(LocalRouted::Whole(_)))
                    && experts.local.as_ref().map_or_else(Vec::new, LocalRouted::layers) == expected_whole,
                "Qwen partial expert cache Whole layers differ from admitted pinned+partial union"
            );
        } else {
            ensure!(experts.local_layers == planned
                && experts.local.as_ref().map_or_else(Vec::new, LocalRouted::layers) == planned,
                "Qwen resident expert IDs differ from admitted homes");
        }
        validate_moe_mtp_mode(
            self.cfg.architecture,
            matches!(&experts.mtp, Some(MtpExperts::Tp2(_))),
            placement.draft_experts.is_some(),
            experts.mtp.is_some(),
        )?;
        if let Some(mtp) = &experts.mtp {
            if matches!(mtp, MtpExperts::Tp2(_)) {
                ensure!(self.gdn_banks.len() == 2, "Qwen TP2 MTP experts require two attention owners");
            }
            if let Some(layers) = mtp.layers() {
                ensure!(layers == [self.cfg.layers], "Qwen MTP expert layer IDs differ from model");
            }
        }
        if self.kv_format == cuteafd_core::GqaRowServingLayout::I4mr {
            validate_hybrid_i4mr(
                self.cfg.architecture,
                self.gdn_banks.len(),
                experts.spark_world_size(),
                self.kv_format,
            )?;
        }
        ensure!(matches!(&experts.local, Some(LocalRouted::Heads(_))) == self.half.is_some(),
            "Qwen head-split weights and experts come together");
        if self.half.is_some() {
            ensure!(
                placement.layers.iter().all(|layer| layer.mode == cuteafd_loader_placement::placement::LayerMode::HeadSplit)
                    && (self.cfg.architecture == Qwen4Architecture::Moe || experts.transport.is_empty()),
                "Qwen head split differs from admission"
            );
            ensure!(experts.mtp.is_some() == self.weights.mtp.is_some(), "the Qwen MTP layer's weights and experts come together");
        } else if self.gdn_banks.len() == 2 {
            let ranks = [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
                device: self.gdn_banks[rank].device.id, stream: self.gdn_banks[rank].stream });
            let modes: Vec<_> = self.state_map.layers.iter().map(|home| cuteafd_loader_placement::placement::LayerMode::Whole {
                gpu: home.owner as u8, ffn: cuteafd_loader_placement::placement::FfnMode::Owner }).collect();
            ensure!(placement.layers.iter().map(|layer| layer.mode).eq(modes.iter().copied()),
                "Qwen attention owners differ from admission");
            let hops = cuteafd_loader_placement::placement::plan_hops(&modes, &spec)?;
            ensure!(placement.hops == hops && hops.len() == 2, "Qwen cutover and exit must be admitted");
            if experts.local.is_none() {
                experts.terminal = Some(crate::shared::peer_split::PeerExchange::new_abortable(
                    self.library, ranks, 1, 256, 256)?);
            }
            let mut link = crate::shared::peer_split::hop::HopLink::new(self.library, ranks, &hops,
                spec, self.decode_rows * spec.row_bytes as usize)?;
            experts.with_peer(|peer| link.attach_abort([
                peer.abort_word(0)?.context("Qwen rank zero abort")?,
                peer.abort_word(1)?.context("Qwen rank one abort")?]))?.context("Qwen dual terminal owner")?;
            self.hops = Some(link);
        }
        self.experts = Some(Experts::Hybrid(experts));
        Ok(())
    }

    /// The shared packed-prefill predicate over this engine's admitted topology (#340 D).
    pub fn packs_prefill(&self) -> bool {
        self.host_upload_flags().packs
    }

    /// Host upload inputs shared by workspace allocation and the host census.
    fn host_upload_flags(&self) -> HostUploadFlags {
        HostUploadFlags::new(self.cfg.architecture, self.gdn_banks.len(), self.has_sparks(),
            self.weights.mtp.is_some(), self.ple.is_none())
    }

    pub fn has_sparks(&self) -> bool {
        matches!(&self.experts, Some(Experts::Hybrid(experts)) if !experts.transport.is_empty())
    }
    pub fn spark_layer(&self, layer: usize) -> bool {
        layer < self.weights.layers.len()
            && matches!(&self.experts, Some(Experts::Hybrid(experts)) if !experts.local_layer(layer))
    }
    fn spark_link(&self, owner: usize) -> Option<&RefCell<SparkLink<'a>>> {
        match &self.experts { Some(Experts::Hybrid(experts)) => experts.transport.get(owner), _ => None }
    }

    /// Admit all still-lazy host consumers, including a frozen serving cache quota.
    pub(super) fn admit_host_memory(&mut self, args: &super::EngineArgs) -> Result<()> {
        ensure!(!self.host_memory_admitted, "Qwen host memory was already admitted");
        let sidecar_mirrors = if self.elastic_vmm.is_some() {
            crate::shared::elastic_vmm::registered_sidecar_host_mirrors()
        } else {
            Vec::new()
        };
        let (config, scoring, headroom) = match &args.planner_host_prefix {
            Some((prefix, lanes)) => {
                let prefix = prefix.with_scoring(self.decode_rows,
                    self.prefill_rows, self.cfg.vocab_size)?;
                let layout = super::prefix::Qwen4Prefix::geometry(self)?;
                let mut cfg = prefix.resolve_host_config(layout, self.max_context, *lanes)?;
                if !sidecar_mirrors.is_empty() {
                    let mem = crate::shared::prefix::budget::host_memory()?;
                    let chunk = cfg.as_ref().map_or(256u64 << 20, |c| c.chunk_bytes);
                    let explicit = match prefix.host_cache_bytes {
                        crate::shared::prefix::HostBudget::Bytes(b) => Some(b),
                        crate::shared::prefix::HostBudget::Auto => None,
                    };
                    let (admitted_prefix, _) = crate::shared::prefix::budget::resolve_bytes_with_sidecar_mirrors(
                        layout,
                        explicit,
                        *lanes,
                        self.max_context,
                        chunk,
                        mem,
                        &sidecar_mirrors,
                        prefix.host_cache_headroom_bytes,
                    )?;
                    if let Some(c) = &mut cfg {
                        c.bytes = c.bytes.min(admitted_prefix);
                        if c.bytes == 0 {
                            cfg = None;
                        }
                    }
                }
                (cfg, prefix.scoring_host_bytes, prefix.host_cache_headroom_bytes)
            }
            None => (None, cuteafd_core::memory_layout::host_logits_bytes(
                self.decode_rows as u64,
                self.prefill_rows as u64, self.cfg.vocab_size as u64).context("Qwen host scoring overflow")?, 0),
        };
        let tables = self.future_host_workspaces()?;
        match &self.admitted_host {
            // The recipe charged every host owner against one host sample before
            // allocation; check the actual owners fit what it admitted.
            Some(host) => {
                self.validate_admitted_host(host, &tables, config.as_ref().map_or(0, |c| c.bytes))?;
                if !sidecar_mirrors.is_empty() {
                    let _ = crate::shared::prefix::budget::admit_with_sidecar_mirrors(
                        config.as_ref().map_or(0, |c| c.bytes),
                        &sidecar_mirrors,
                        scoring,
                        headroom,
                    )?;
                }
            }
            None => {
                if !sidecar_mirrors.is_empty() {
                    let _ = crate::shared::prefix::budget::admit_with_sidecar_mirrors(
                        config.as_ref().map_or(0, |c| c.bytes),
                        &sidecar_mirrors,
                        scoring,
                        headroom,
                    )?;
                } else {
                    let views: Vec<_> = tables.iter().map(|(name, bytes)| (name.as_str(), *bytes)).collect();
                    crate::shared::memory::budget::admit_host_memory(config.as_ref().map_or(0, |c| c.bytes),
                        &views, scoring, headroom)?;
                }
            }
        }
        if args.kv_tier_mode().is_enabled() {
            let raw_quota = config.as_ref().map_or(0, |c| c.bytes);
            ensure!(
                raw_quota > 0,
                "Qwen4 KV_TIER={} requires positive admitted HOST_CACHE_BYTES for vaulted positional marks (#1521)",
                args.kv_tier_mode().label()
            );
            if let Some((prefix, lanes)) = &args.planner_host_prefix {
                let layout = super::prefix::Qwen4Prefix::geometry(self)?;
                let host_geom = cuteafd_core::prefix::HostCacheGeometry {
                    unit_rows: u64::try_from(layout.page_rows)?,
                    page_bytes: u64::try_from(layout.page_bytes)?,
                    mark_bytes: u64::try_from(layout.mark_bytes)?,
                    draft_bytes: u64::try_from(layout.draft_bytes)?,
                    draft_page_bytes: u64::try_from(layout.draft_page_bytes)?,
                };
                let explicit_host_budget = matches!(
                    prefix.host_cache_bytes,
                    crate::shared::prefix::HostBudget::Bytes(_)
                );
                let entries = prefix.mark_rule_with_host(*lanes, true).entries as u64;
                let planned = if let Some(admitted) = &self.admitted_host {
                    let admitted_plan = admitted.kv_tier_host.with_context(|| {
                        format!(
                            "Qwen4 KV_TIER={} missing finalized admitted host vault plan",
                            args.kv_tier_mode().label()
                        )
                    })?;
                    let expected_admitted =
                        cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                            args.kv_tier_mode().into_plan_mode(),
                            admitted.prefix_quota,
                            explicit_host_budget,
                            self.spark_kv_units.get(),
                            host_geom,
                            entries,
                            Some(prefix.prefix_cache_min_tokens as u64),
                        )?;
                    ensure!(
                        admitted_plan == expected_admitted,
                        "Qwen4 KV_TIER={} admitted host vault plan ({admitted_plan:?}) drifted from finalized runtime plan ({expected_admitted:?})",
                        args.kv_tier_mode().label()
                    );
                    if raw_quota == admitted.prefix_quota {
                        admitted_plan
                    } else {
                        let narrowed =
                            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                                args.kv_tier_mode().into_plan_mode(),
                                raw_quota,
                                explicit_host_budget,
                                self.spark_kv_units.get(),
                                host_geom,
                                entries,
                                Some(prefix.prefix_cache_min_tokens as u64),
                            )?;
                        ensure!(
                            narrowed.total_pinned_bytes <= admitted_plan.total_pinned_bytes,
                            "Qwen4 KV_TIER={} narrowed runtime host vault ({} B) exceeds admitted plan ({} B)",
                            args.kv_tier_mode().label(),
                            narrowed.total_pinned_bytes,
                            admitted_plan.total_pinned_bytes
                        );
                        narrowed
                    }
                } else {
                    cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                        args.kv_tier_mode().into_plan_mode(),
                        raw_quota,
                        explicit_host_budget,
                        self.spark_kv_units.get(),
                        host_geom,
                        entries,
                        Some(prefix.prefix_cache_min_tokens as u64),
                    )?
                };
                *self.planned_kv_tier_host.borrow_mut() = Some(planned);
            }
        }
        self.host_prefix_config = config;
        self.host_memory_admitted = true;
        Ok(())
    }

    /// Actual future host owners against the admitted recipe owners: retained
    /// uploads within their page-linear bounds, pinned logits within the
    /// admitted landing, the PLE table's own staging and cache exactly, and the
    /// resolved host prefix within its admitted quota.
    fn validate_admitted_host(&self, host: &cuteafd_loader_qwen4::placement::families::qwen4::QwenHost,
        tables: &[(String, u64)], prefix_bytes: u64) -> Result<()> {
        // One pool unit per 256-token pool page, the host curves' page domain.
        validate_admitted_host(host, tables, prefix_bytes, self.pool_pages as u64)
    }

    fn future_host_workspaces(&self) -> Result<Vec<(String, u64)>> {
        use super::admission::HostWorkspaceBytes;
        let mut demands = Vec::new();
        if let Some(ple) = &self.ple {
            demands.push(("staging/mapped-table-worker".to_owned(), ple.mapped().host_workspace_bytes() as u64));
            demands.push(("mapped-table/row-cache".to_owned(), ple.mapped().cache_bytes() as u64));
            if ple.engram_scratch_bytes() > 0 {
                demands.push(("remote-arena/engram-scratch".to_owned(), ple.engram_scratch_bytes()));
            }
        }
        let flags = self.host_upload_flags();
        for owner in 0..self.gdn_banks.len() {
            for decode in [false, true] {
                if self.workspace_slot(owner, decode)?.borrow().is_some() { continue; }
                let rows = if decode { self.decode_rows } else { self.prefill_shape
                    .map_or(self.prefill_rows, |shape| shape.unit_rows as usize) };
                let logits = if decode { self.decode_rows } else { 1 };
                // The same flags and formula WorkspaceFactory::create allocates from.
                let host = flags.workspace(&self.cfg, rows, decode, self.pages, self.pool_pages,
                    if decode { 0 } else { self.prefill_shape.map_or(0, |shape| shape.waves as usize) }, logits)?;
                let label = format!("qwen4/owner-{owner}/{}", if decode { "decode" } else { "prefill" });
                for (kind, bytes) in [("staging", host.staging), ("pinned-logits", host.logits)] {
                    if bytes > 0 { demands.push((format!("{label}/{kind}"), bytes)); }
                }
            }
        }
        if self.prefill_shape.is_some() && self.weights.mtp.is_some() && self.mtp_prefill_workspace.borrow().is_none() {
            let host = HostWorkspaceBytes::mtp(&self.cfg, self.mtp_prefill_rows(),
                self.pages, self.pool_pages, self.prefill_rows.div_ceil(self.mtp_prefill_rows()))?;
            for (kind, bytes) in [("staging", host.staging), ("pinned-logits", host.logits)] {
                demands.push((format!("qwen4/owner-0/mtp-prefill/{kind}"), bytes));
            }
        }
        Ok(demands)
    }

    /// Size every unit-table upload before a request can queue prefill work.
    pub fn prepare_prefill_units(&self) -> Result<()> {
        let Some(shape) = self.prefill_shape else { return Ok(()) };
        let shape = shape.validate()?;
        for owner in 0..self.gdn_banks.len() {
            self.on_owner(owner, || {
                let slot = self.workspace_slot(owner, false)?;
                if slot.borrow().is_none() {
                    *slot.borrow_mut() = Some(self.workspace_rows(shape.unit_rows as usize, false,
                        1, shape.slot_rows() as usize,
                        if owner == 0 && self.weights.mtp.is_some() { self.prefill_rows } else { 0 }, shape.waves as usize, false)?);
                }
                Ok(())
            })?;
        }
        if self.weights.mtp.is_some() && self.mtp_prefill_workspace.borrow().is_none() {
            *self.mtp_prefill_workspace.borrow_mut() = Some(self.on_owner(0, ||
                self.workspace_mtp_prefill(self.mtp_prefill_rows()))?);
        }
        Ok(())
    }

    /// Retain every admitted serving workspace and private Lt plan before capture or Ready.
    pub fn prepare_serving_workspaces(&self) -> Result<()> {
        self.prepare_prefill_units()?;
        for owner in 0..self.gdn_banks.len() {
            for decode in [false, true] {
                self.on_owner(owner, || {
                    let slot = self.workspace_slot(owner, decode)?;
                    if slot.borrow().is_none() {
                        let rows = if decode { self.decode_rows } else { self.prefill_rows };
                        let logits = if decode { self.decode_rows } else { 1 };
                        *slot.borrow_mut() = Some(self.workspace(rows, decode, logits)?);
                    }
                    Ok(())
                })?;
            }
        }
        self.drain_state()?;
        self.workspaces_prepared.set(true);
        Ok(())
    }

    fn allow_workspace_creation(&self) -> Result<()> {
        ensure!(!self.workspaces_prepared.get(), "Qwen serving workspace was not prepared before Ready");
        Ok(())
    }

    /// Seed each physical device's graph memory observer before lazy first-use
    /// exact-row capture opens. Startup prewarm and pins are empty: both
    /// `qwen4.segment` and `qwen4_moe.segment` are rank-local (`Scope::Local`)
    /// on 1 and 2 GPUs, so every exact row shape captures lazily on first
    /// serving use under the shared working-set soft-cap and default donor rule
    /// (no untraced pins).
    pub fn warm_decode_graphs(&self, sequences: usize, _speculation: bool) -> Result<usize> {
        ensure!(!self.graph_warmed.get(), "Qwen decode graphs already initialized");
        if !self.use_graphs { return Ok(0); }
        ensure!(self.graph_capture.get(), "Qwen graphs must be configured before initialization");
        cuteafd_core::concurrency::validate(self.cfg.family_id(), sequences as u64)?;
        self.drain_state()?;
        for bank in &self.gdn_banks {
            crate::shared::decode_graph::device::observe_device(self.library, bank.device.id)?;
        }
        self.graph_warmed.set(true);
        tracing::info!(family = self.cfg.family_id(), shape = ?self.graph_shape(), bucketed = self.bucketed,
            "Qwen decode graphs ready (0 startup prewarm shapes; lazy capture)");
        Ok(0)
    }

    /// Compare exact-row graphed decode/verify logits and persistent cache/state
    /// bytes (including unused storage) against ungraphed eager execution across
    /// non-bucket row counts, both short and long contexts. Plain steps go up to the
    /// step's full width where the launch has the slots and pages. Prints and returns what it left out.
    /// Run only before serving: this diagnostic owns its allocator and state slots.
    pub fn check_decode_graphs(&self, tokens: &[u32]) -> Result<Vec<String>> {
        let (cases, missing) = self.graph_checks(tokens.len());
        Self::report_gaps("qwen4 exact-row graph check", &missing);
        ensure!(self.use_graphs && self.graph_capture.get() && self.weights.layers.len() == self.cfg.layers,
            "Qwen exact-row graph check needs all layers and configured graphs");
        ensure!(tokens.len() >= 69 && self.max_context >= 69 && self.slots >= 10 && self.pages >= 40,
            "Qwen exact-row graph check needs 69 tokens, ten slots and forty pages");
        self.check_graph_cases(tokens, &cases)?;
        Self::report_coverage("qwen4 exact-row graph check", cases.len(), &missing);
        Ok(missing)
    }

    fn check_graph_cases(&self, tokens: &[u32], cases: &[(usize, usize, usize, bool)]) -> Result<()> {
        for &(prefill, sequences, width, spec) in cases {
            let mut allocator = Allocator::new(self.pages, self.slots, &self.cfg);
            let mut placements: Vec<_> = (0..sequences).map(|_| allocator.admit(prefill + width + 1)).collect::<Result<_>>()?;
            for placement in &mut placements {
                for chunk in tokens[..prefill].chunks(self.prefill_rows) {
                    self.prefill_device(placement, chunk, None, None, 1)?;
                }
            }
            let original = placements.clone();
            // Beside the sequences' own, at least ten state slots as in the smallest launch this check runs on.
            let buffers = self.graph_check_buffers(sequences.max(10));
            let snapshot = |buffers: &[cuteafd_ffi::CuteafdDeviceBuffer]| self.snapshot_device_buffers(buffers);
            let before = snapshot(&buffers)?;
            let input = &tokens[prefill..prefill + width];
            let mut groups: Vec<_> = placements.iter_mut().map(|p| (p, input)).collect();
            let eager = self.verify_device_ungraphed(&mut groups, spec)?
                .context("Qwen graph check eager logits")?.to_host(self.library)?;
            let eager_state = snapshot(&buffers)?;
            // Run graphed twice from the identical restored state: first pass captures
            // (or donor-updates at the W1 soft cap), second pass replays the cached graph.
            let mut pass1_hits = Vec::new();
            for pass in 0..2 {
                self.restore_device_buffers(&buffers, &before)?;
                placements = original.clone();
                if pass == 1 {
                    pass1_hits = self.graph_replays();
                }
                let mut groups: Vec<_> = placements.iter_mut().map(|p| (p, input)).collect();
                let logits = self.verify_device(&mut groups, spec)?.context("Qwen graph check logits")?;
                let graphed = logits.to_host(self.library)?;
                let rows = sequences * width;
                self.verify_graphed_greedy(&logits, &graphed, rows)?;
                ensure!(eager.len() == graphed.len() && eager.iter().zip(&graphed).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Qwen exact-row graph (prefill={prefill}, rows={rows}, spec={spec}, pass={pass}) changed logits");
                ensure!(snapshot(&buffers)? == eager_state,
                    "Qwen exact-row graph (prefill={prefill}, rows={rows}, spec={spec}, pass={pass}) changed persistent cache/state bytes");
            }
            self.ensure_replayed(&pass1_hits).with_context(|| format!(
                "Qwen exact-row graph check (prefill={prefill}, rows={}, spec={spec})", sequences * width))?;
            println!("qwen4 exact-row graph check (prefill={prefill}, rows={}, spec={spec}): 0 state bytes differ, logits bit-identical, graphs={}, replays={:?}",
                sequences * width, self.captured_graphs(), self.graph_replays());
        }
        self.drain_state()
    }

    pub(super) fn golden_kv_records(&self) -> serde_json::Value {
        use crate::shared::golden_kv::{owner, records};
        let record = cuteafd_core::KvRecords::gqa_serving_rows(self.kv_format, self.cfg.kv_heads, self.cfg.head_dim);
        // Construction requires the MTP layer on owner zero, with its own KV allocation.
        let draft = self.mtp_kv.iter().map(|_| owner(0, "mtp", 0, "whole",
            cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::NativeMtp, record))).collect();
        if let Some(half) = &self.half {
            let record = cuteafd_core::KvRecords::gqa_serving_rows(self.kv_format, half.kv_heads, half.head_dim);
            let layers = self.weights.layers.len();
            return records(self.kv.iter().enumerate().filter(|(_, kv)| kv.is_some()).map(|(at, _)|
                owner(at / layers, "kv", at % layers, "heads", record)).collect(), vec![], draft);
        }
        let split = if self.state_map.gdn_layers.len() == 1 { "whole" } else { "layers" };
        let target = self.kv.iter().zip(&self.state_map.layers).enumerate().filter_map(|(layer,(kv,home))|
            kv.as_ref().map(|_| owner(home.owner, "kv", layer, split, record))).collect();
        records(target, vec![], draft)
    }

    /// Enable lazy graph capture/replay in golden wide-batch verification without
    /// running the startup prewarm pass over unrelated narrow shapes.
    pub(super) fn enable_lazy_graphs_for_golden(&self) -> Result<()> {
        if !self.use_graphs { return Ok(()); }
        ensure!(self.graph_capture.get(), "Qwen graphs must be configured before enabling lazy capture");
        for bank in &self.gdn_banks {
            crate::shared::decode_graph::device::observe_device(self.library, bank.device.id)?;
        }
        self.graph_warmed.set(true);
        Ok(())
    }
    /// Logical record traffic, not measured DRAM traffic (GQA reuse and L2 can reduce it).
    /// Called only for the opt-in per-cycle trace, after the device work completes.
    pub fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let full_layers = self.weights.layers.iter().filter(|l| l.attention == Qwen4Attention::Full).count();
        let records: usize = contexts.iter().flatten().map(|&n| n.min(SPARSE_TOPK)).sum();
        let hint = self.attention_plan.rows();
        let splits = if hint == 1 { 64 } else if hint <= 4 { 32 } else { 16 };
        let program = self.kv_program("sparse_gqa");
        let record_bytes = self.kv_width.record;
        let cap = self.decode_cap();
        let arch = self.cfg.architecture;
        crate::shared::speculation_trace::Deferred::new(move || {
            let mut trace = serde_json::json!({"program": format!("{program}_{cap}"), "physical_rows": rows,
            "record_bytes": record_bytes, "target_full_layers": full_layers,
            "logical_records_per_layer_upper_bound": records,
            "logical_record_bytes_upper_bound": records as u64 * record_bytes as u64 * full_layers as u64,
            "traffic_scope": "target verify; exact for dense contexts, upper bound for sparse; excludes index/query, padding and MTP draft; not DRAM bytes"});
            if arch == Qwen4Architecture::Moe {
                trace["route"] = serde_json::json!("direct");
            } else {
                trace["route"] = serde_json::json!("selected_split");
                trace["splits"] = serde_json::json!(splits);
                trace["qk_tile"] = serde_json::json!([16, 32, 16]);
                trace["pv_tile"] = serde_json::json!([16, 256, 16]);
                trace["kv_warps"] = serde_json::json!(2);
            }
            trace
        })
    }

    pub fn captured_graphs(&self) -> usize {
        self.graphs.borrow().iter().map(|bank| bank.len()).sum()
    }

    pub fn experts(&self) -> Option<&Experts<'a>> {
        self.experts.as_ref()
    }

    /// Per MoE layer, the weights a decode step reads after its routed
    /// experts, in read order: the next layer's attention site, attention
    /// (the E4M3 weights and scales of FP8-only projections), MLP site,
    /// router and shared expert; after the last layer the mixer and LM head.
    pub fn decode_read_order(&self) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        let layers = &self.weights.layers;
        (0..layers.len()).map(|i| match layers.get(i + 1) {
            Some(next) => {
                let attention: &[&str] = match next.attention {
                    Qwen4Attention::Gdn => &["w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out"],
                    Qwen4Attention::Full => &["w_in", "q_norm", "k_norm", "iq_norm", "ik_norm", "w_o"],
                };
                let names: Vec<&str> = ["attn.norm", "attn.w_di", "attn.w_up"].iter().chain(attention)
                    .chain(&["w_ba", "mlp.norm", "mlp.w_di", "mlp.w_up", "gate", "shared.w_gate_up", "shared.w_down",
                        "shared.w_gate"])
                    .copied().collect();
                let mut ranges = crate::shared::l2_prefetch::operands(&names, |n| next.range(n));
                // A split layer's trellis payloads and H128 vectors, or its E4M3 values and scales.
                ranges.extend(next.split_ranges());
                ranges
            }
            None => self.weights.mixer.iter().chain(self.weights.head.allocations())
                .map(|a| (a.buffer.ptr.cast_const(), a.buffer.bytes)).collect(),
        }).collect()
    }

    /// After layer `index`'s shared expert is queued in a decode step: the
    /// L2 prefetch of what the step reads next; with local experts only under
    /// CUTEAFD_EMULATE_EXCHANGE_US (benchmarks), with a Spark-like wait.
    fn exchange_window(&self, index: usize, decode: bool, local: bool) -> Result<()> {
        if !decode {
            return Ok(());
        }
        let mark = if local { crate::shared::l2_prefetch::exchange_mark(self.library, self.execution_stream())? } else { None };
        if local && mark.is_none() {
            return Ok(());
        }
        if let Some(l2) = &self.l2 {
            l2.issue(self.library, index, self.execution_stream())?;
        }
        crate::shared::l2_prefetch::exchange_wait(self.library, mark)
    }

    /// Before a sequence's first step: zeroes its state slot.
    pub fn start(&self, placement: &Qwen4Placement) -> Result<()> {
        self.reset_slot(placement.slot)
    }

    /// Every full-attention layer's paged cache (the MTP layer's last, when loaded): K/V
    /// records in 64-row record pages, and pooled block keys (256 B per block, 64 blocks per pool page).
    pub fn paged_buffers(&self) -> Vec<PagedCache> {
        let mut out: Vec<_> = self.kv.iter().zip(&self.index).filter_map(|(kv, index)| match (kv, index) {
            (Some(kv), Some((pools, _))) => Some(PagedCache { width: self.kv_width, planes: [kv.buffer, pools.buffer] }),
            _ => None,
        }).collect();
        if let Some((kv, pools, _)) = &self.mtp_kv {
            out.push(PagedCache { width: self.mtp_kv_width, planes: [kv.buffer, pools.buffer] });
        }
        out
    }

    pub fn kv_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.kv_arenas.clone()
    }

    /// Attaches the admitted `#1519` Spark KV-tiering spec, topology tag, and exact runtime
    /// Spark vault unit capacity (`SparkKvTierPlan::runtime_capacity_units`) consumed once by
    /// `serve::prefix_cache` and `admit_host_memory`.
    pub fn set_spark_kv_tier(
        &self,
        spec: crate::shared::prefix::SparkKvTierSpec,
        topology: String,
        spark_kv_units: u64,
    ) {
        *self.spark_kv_tier.borrow_mut() = crate::shared::prefix::SparkKvTierSlot::Ready(spec);
        *self.spark_kv_topology.borrow_mut() = topology;
        self.spark_kv_units.set(spark_kv_units);
    }

    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        let mut owners = Vec::new();
        for (kv, index) in self.kv.iter().zip(&self.index) {
            if let (Some(kv), Some((pools, _))) = (kv, index) {
                owners.extend([kv.clone(), pools.clone()]);
            }
        }
        if let Some((kv, pools, tails)) = &self.mtp_kv {
            owners.extend([kv.clone(), pools.clone(), tails.tails.clone()]);
        }
        owners.extend(self.index_tails.iter().flatten().map(|tails| tails.tails.clone()));
        for bank in &self.gdn_banks {
            owners.extend([&bank.conv, &bank.state].into_iter().filter_map(|p| p.as_ref().cloned()));
        }
        owners.extend(self.ple_state.as_ref().cloned());
        owners.extend(self.mtp_pending.as_ref().cloned());
        owners
    }

    pub fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> {
        self.bms.as_ref().map(|_| self as &dyn crate::shared::bms_seal::BmsPageSealer)
    }

    pub(super) fn rht128_digest(&self) -> Option<[u8; 32]> {
        self.bms.as_ref().and_then(|bms| bms.rht128_digest)
    }

    pub fn bms_mark_regions(&self, slot: usize)
        -> Result<Vec<(cuteafd_ffi::CuteafdDeviceBuffer, cuteafd_core::BmsMarkSegment)>> {
        match &self.bms {
            Some(bms) => bms.mark_regions(slot),
            None => Ok(Vec::new()),
        }
    }

    fn stage_bms_slots(
        &self,
        owner: usize,
        tables: &StepTables,
        explicit_prefill: Option<(&std::ops::Range<usize>, usize)>,
    ) -> Result<()> {
        let Some(bms) = &self.bms else { return Ok(()); };
        let Some(rank) = bms.rank(owner) else { return Ok(()); };
        let prefill = if tables.decode {
            None
        } else {
            let (unit, call_end) = explicit_prefill.context("Qwen BMS prefill staged without prepared member")?;
            Some((unit.clone(), call_end))
        };
        let slots = super::bms::staging_slots(
            &tables.positions,
            &tables.slots,
            prefill.as_ref().map(|(unit, end)| (unit, *end)),
        )?;
        rank.upload_staging_slots(&slots)
    }

    /// Every execution owner's (device, stream): the streams that read and write its KV pages
    /// and GDN state (prefix copies fence against them).
    pub fn owner_streams(&self) -> Vec<(i32, *mut c_void)> {
        self.gdn_banks.iter().map(|bank| (bank.device.id, bank.stream)).collect()
    }

    pub fn state_stream(&self, device: i32) -> Result<*mut c_void> {
        self.gdn_banks.iter().find(|bank| bank.device.id == device)
            .map(|bank| bank.stream).context("Qwen snapshot device without an execution stream")
    }

    pub fn elastic_vmm(&self) -> Option<&super::elastic::Qwen4ElasticVmmState<'a>> {
        self.elastic_vmm.as_ref()
    }

    fn check_elastic_page_tables(
        &self,
        page_table: &[i32],
        pool_table: &[i32],
        is_decode: bool,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        match &self.elastic_vmm {
            Some(state) => state.check_launch_page_tables(page_table, pool_table, is_decode),
            None => Ok(None),
        }
    }

    pub fn has_online_expert_cache(&self) -> bool {
        matches!(
            &self.experts,
            Some(Experts::Hybrid(experts))
                if experts.partial.as_ref().is_some_and(|p| p.borrow().has_online())
        )
    }

    pub fn online_expert_cache_telemetry(
        &self,
    ) -> Option<crate::shared::experts::cache::OnlineCacheTelemetry> {
        let Some(Experts::Hybrid(experts)) = &self.experts else {
            return None;
        };
        experts.partial.as_ref()?.borrow().telemetry()
    }

    /// Pin the active resident-expert map snapshot across one draft + verify + commit round
    /// (`#1520` Step 4 Option C3).
    pub fn begin_online_expert_round(&self) -> Result<()> {
        if !self.has_online_expert_cache() {
            return Ok(());
        }
        self.require_live()?;
        if let Some(Experts::Hybrid(experts)) = &self.experts {
            if let Some(partial) = &experts.partial {
                partial.borrow_mut().begin_round();
            }
        }
        Ok(())
    }

    /// Non-blocking mid-round `#1518` pull/repack transfer pump invoked between draft and verify
    /// while keeping the pinned resident-expert map immutable.
    pub fn pump_online_expert_transfers_guarded(&self) -> Result<()> {
        if !self.has_online_expert_cache() {
            return Ok(());
        }
        self.require_live()?;
        struct PanicGuard<'e, 'a>(&'e Qwen4Engine<'a>, bool);
        impl Drop for PanicGuard<'_, '_> {
            fn drop(&mut self) {
                if !self.1 {
                    let _ = self.0.shutdown_submission();
                }
            }
        }
        let mut guard = PanicGuard(self, false);
        let res = match &self.experts {
            Some(Experts::Hybrid(experts)) => match &experts.partial {
                Some(partial) => partial.borrow_mut().pump_transfers(),
                None => Ok(()),
            },
            _ => Ok(()),
        };
        match res {
            Ok(()) => {
                guard.1 = true;
                Ok(())
            }
            Err(err) => {
                guard.1 = true;
                self.shutdown_submission()?;
                Err(err)
            }
        }
    }

    /// Release the active round-level map pin before `accept` (or on error/cancel drop).
    pub fn end_online_expert_round(&self) {
        if let Some(Experts::Hybrid(experts)) = &self.experts {
            if let Some(partial) = &experts.partial {
                partial.borrow_mut().end_round();
            }
        }
    }

    /// Prefill-boundary hook (`#1746`/`#1743`/`#1649`): advances already-ordered `#1518` pulls
    /// and async GPU repacks, frees staging slots, and commits ready swaps when unpinned without
    /// draining decode route deltas or ordering new swaps. Guarded by live-state + fail-closed
    /// terminal shutdown on error or panic.
    pub fn land_online_expert_transfers_guarded(&self) -> Result<()> {
        if !self.has_online_expert_cache() {
            return Ok(());
        }
        self.require_live()?;
        struct PanicGuard<'e, 'a>(&'e Qwen4Engine<'a>, bool);
        impl Drop for PanicGuard<'_, '_> {
            fn drop(&mut self) {
                if !self.1 {
                    let _ = self.0.shutdown_submission();
                }
            }
        }
        let mut guard = PanicGuard(self, false);
        let res = match &self.experts {
            Some(Experts::Hybrid(experts)) => match &experts.partial {
                Some(partial) => partial.borrow_mut().land_transfers(),
                None => Ok(()),
            },
            _ => Ok(()),
        };
        match res {
            Ok(()) => {
                guard.1 = true;
                Ok(())
            }
            Err(err) => {
                guard.1 = true;
                self.shutdown_submission()?;
                Err(err)
            }
        }
    }

    /// Legal step-boundary hook (`EXPERT_SWAP_BOUNDARY=on`), guarded by live-state + fail-closed
    /// terminal shutdown on error or panic.
    pub fn tick_online_expert_cache_guarded(&self) -> Result<()> {
        if !self.has_online_expert_cache() {
            return Ok(());
        }
        self.require_live()?;
        struct PanicGuard<'e, 'a>(&'e Qwen4Engine<'a>, bool);
        impl Drop for PanicGuard<'_, '_> {
            fn drop(&mut self) {
                if !self.1 {
                    let _ = self.0.shutdown_submission();
                }
            }
        }
        let mut guard = PanicGuard(self, false);
        match self.tick_online_expert_cache() {
            Ok(()) => {
                guard.1 = true;
                Ok(())
            }
            Err(err) => {
                guard.1 = true;
                self.shutdown_submission()?;
                Err(err)
            }
        }
    }

    fn tick_online_expert_cache(&self) -> Result<()> {
        let Some(Experts::Hybrid(experts)) = &self.experts else {
            return Ok(());
        };
        let Some(partial) = &experts.partial else {
            return Ok(());
        };
        partial.borrow_mut().tick()
    }

    fn drain_online_repack_shutdown(&self) -> Result<()> {
        let Some(Experts::Hybrid(experts)) = &self.experts else {
            return Ok(());
        };
        let Some(partial) = &experts.partial else {
            return Ok(());
        };
        self.gdn_banks[0]
            .device
            .run(|| partial.borrow().drain_repack_shutdown())
    }

    /// Before layer 0 / CUDA graph replay of a decode step on GPU 0: sync any changed online swap
    /// metadata via ring-framed stream-ordered copies (zero `stream.drain()`).
    ///
    /// # Safety
    /// Forwarded to [`super::expert_cache::PartialExpertCache::begin_step`] on GPU 0's live decode stream.
    unsafe fn begin_online_expert_step(
        &self,
        stream: *mut c_void,
    ) -> Result<Option<(crate::shared::experts::cache::SwapEpoch, usize)>> {
        let Some(Experts::Hybrid(experts)) = &self.experts else {
            return Ok(None);
        };
        let Some(partial) = &experts.partial else {
            return Ok(None);
        };
        // SAFETY: forwarded from caller.
        unsafe { partial.borrow_mut().begin_step(stream) }
    }

    /// After a decode step completes submission on GPU 0: record the matching non-blocking GPU
    /// completion event on `stream`.
    ///
    /// # Safety
    /// Forwarded to [`super::expert_cache::PartialExpertCache::end_step`] on GPU 0's live decode stream.
    unsafe fn end_online_expert_step(
        &self,
        token: Option<(crate::shared::experts::cache::SwapEpoch, usize)>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(Experts::Hybrid(experts)) = &self.experts else {
            return Ok(());
        };
        let Some(partial) = &experts.partial else {
            return Ok(());
        };
        // SAFETY: forwarded from caller.
        unsafe { partial.borrow_mut().end_step(token, stream) }
    }

    pub fn require_live(&self) -> Result<()> {
        use crate::shared::peer_split::{TerminalPeerError, TerminalState};
        if self.terminal.get() != TerminalState::Active {
            return Err(TerminalPeerError::Closed(self.terminal.get()).into());
        }
        if let Some(Experts::Hybrid(experts)) = &self.experts {
            experts.for_each_peer(|peer| peer.require_live())?;
        }
        Ok(())
    }

    fn shutdown_submission(&self) -> Result<()> {
        use crate::shared::{experts::rtx::pair::{teardown, Teardown}, peer_split::TerminalState};
        if self.terminal.get() == TerminalState::Drained { return Ok(()); }
        self.terminal.set(TerminalState::Aborting);
        let result = teardown(&mut Teardown {
            abort: || {
                if let Some(Experts::Hybrid(experts)) = &self.experts {
                    experts.for_each_peer(|peer| {
                        if peer.terminal_state() != TerminalState::Aborting {
                            let _scope = self.gdn_banks[0].device.enter()?;
                            peer.publish_abort()?;
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            },
            ranks: || {
                self.drain_state()?;
                if let Err(err) = self.drain_online_repack_shutdown() {
                    self.library.quarantine_module_after_failed_drain();
                    return Err(err);
                }
                Ok(())
            },
            links: || {
                if let Some(Experts::Hybrid(experts)) = &self.experts { for link in &experts.transport { link.try_borrow_mut()?.terminal_quiesce()?; } }
                #[cfg(test)]
                if let Some(mock) = &self.test_partial_exchange {
                    let _guard = mock.try_borrow_mut()?;
                }
                Ok(())
            },
            copies: || {
                if let Some(Experts::Hybrid(experts)) = &self.experts { for link in &experts.transport { link.try_borrow()?.terminal_drain_copies()?; } }
                Ok(())
            },
            graphs: || {
                if let Some(Experts::Hybrid(experts)) = &self.experts { for link in &experts.transport { link.try_borrow_mut()?.terminal_release()?; } }
                // The ranks above drained every consumer; captured storage is persistent engine storage.
                for bank in self.graphs.borrow_mut().iter_mut() { bank.cache_clear_drained(); }
                Ok(())
            },
            finish: |drained| {
                self.terminal.set(if drained { TerminalState::Drained } else { TerminalState::Retained });
                if let Some(Experts::Hybrid(experts)) = &self.experts { let _ = experts.for_each_peer(|peer| { peer.finish_terminal(drained); Ok(()) }); }
            },
        });
        crate::shared::decode_graph::fatal_drain(result, "Qwen submission shutdown"); Ok(())
    }

    /// Request-local cancellation (#1817, `pair::submit_recoverable`). A
    /// host-gather timeout is raised at its consumer before that consumer
    /// queued anything, but earlier layers of the step are already queued.
    /// With one owner and coordinator-local experts they are plain stream work:
    /// drop the step's unconsumed table tickets, drain the execution stream,
    /// then the table's upload stream (returning its copied slots), and
    /// observe the graph boundary a capture in the step may have opened.
    /// TP2 and Spark layouts hold peer or Spark waits that only the terminal
    /// abort words can release, so they refuse and retire as before (#1842).
    /// Packed metadata pressure is earlier: at most one ordered table copy
    /// has issued, and its upload fence precedes this stream's drain.
    fn cancel_submission(&self, kind: crate::shared::experts::rtx::pair::Recovery) -> Result<()> {
        use crate::shared::experts::rtx::pair::Recovery;
        ensure!(
            !self.has_online_expert_cache(),
            "Qwen online expert cache steps cannot recover without terminal drain"
        );
        if kind == Recovery::HostGather {
            ensure!(self.gdn_banks.len() == 1 && self.hops.is_none()
                && !self.has_sparks(),
                "Qwen host-gather recovery needs one owner without peer or Spark work in flight");
        }
        drop(self.ple_pending.borrow_mut().take());
        self.drain_state()?;
        if let Some(ple) = &self.ple { ple.mapped().drain()?; }
        // An early return skipped the step's own cursor resets; no later step may
        // inherit a packed member view, unit slot offset or stale MTP terminal rows.
        for slot in [&self.workspace, &self.mtp_prefill_workspace, &self.decode_workspace,
            &self.peer_workspace, &self.peer_decode_workspace] {
            if let Some(w) = slot.try_borrow()?.as_ref() {
                w.table_view.set(None); w.row_offset.set(0); w.logit_offset.set(0); w.position.set(0);
                w.units.set(false); w.terminal_valid.set(false);
            }
        }
        self.last_stream_offset.set(0);
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.abandon(); }
        Ok(())
    }

    pub fn drain_state(&self) -> Result<()> {
        let mut failures = Vec::new();
        for bank in &self.gdn_banks {
            // SAFETY: each bank owns its execution stream and live state allocations.
            if let Err(error) = bank.device.run(|| unsafe { self.library.cuda_stream_synchronize(bank.stream) }) {
                failures.push(format!("owner {}: {error:#}", bank.device.id));
            }
        }
        if let Some(Experts::Hybrid(HybridExperts { local: Some(LocalRouted::Heads(split)), .. })) = &self.experts {
            if let Err(error) = split.exchange.drain_copy_streams() {
                failures.push(format!("head split copy streams: {error:#}"));
            }
        }
        ensure!(failures.is_empty(), "{}", failures.join("; ")); Ok(())
    }

    /// A partial-model diagnostic has no logits readback to retire its rows.
    fn drain_partial_step(&self) -> Result<()> {
        drop(self.ple_pending.borrow_mut().take());
        self.drain_state()?;
        Ok(())
    }

    /// `bytes` at `offset` inside `pool`.
    fn region(pool: &Dev<'_>, offset: usize, bytes: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        debug_assert!(offset + bytes <= pool.buffer.bytes);
        cuteafd_ffi::CuteafdDeviceBuffer {
            // SAFETY: callers pass offsets inside the pool.
            ptr: unsafe { pool.buffer.ptr.cast::<u8>().add(offset) }.cast(),
            bytes,
            ..pool.buffer
        }
    }

    /// Every per-slot state region of `slot` (GDN conv + recurrent state per
    /// GDN layer, PLE conv state, index tail per full layer).
    pub fn slot_regions(&self, slot: usize) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        let mut regions = Vec::new();
        for layer in &self.state_map.layers {
            let Some(ord) = layer.gdn_ordinal else { continue };
            let banks = if self.half.is_some() { &self.gdn_banks[..] } else { std::slice::from_ref(&self.gdn_banks[layer.owner]) };
            for bank in banks { regions.extend(bank.slot_regions(ord, slot)); }
        }
        if let Some(ple) = &self.ple_state {
            let per = ple.buffer.bytes / self.slots;
            regions.push(Self::region(ple, slot * per, per));
        }
        regions.extend(self.index_tails.iter().flatten().flat_map(|tails|
            (0..tails.layout.layers).map(move |layer| tails.slot_region(layer, slot))));
        regions
    }

    /// With MTP, `slot`'s canonical index tail in the MTP layer (`MTP_TAIL`): per-sequence state
    /// like the target's tails, so marks, slot resets and the packed state all include it.
    pub fn mtp_tail_region(&self, slot: usize) -> Option<cuteafd_ffi::CuteafdDeviceBuffer> {
        self.mtp_kv.as_ref().map(|(_, _, tails)| tails.slot_region(MTP_TAIL, slot))
    }

    /// [`Self::slot_regions`], then with MTP its layer's canonical index tail and, last, the pending
    /// hidden row.
    pub fn snapshot_regions(&self, slot: usize) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        let mut regions = self.slot_regions(slot);
        regions.extend(self.mtp_tail_region(slot));
        if let Some(pending) = &self.mtp_pending {
            let row = self.cfg.hc_width() * 2;
            regions.push(Self::region(pending, slot * MTP_PENDING_ROWS * row, row));
        }
        regions
    }

    pub fn mtp_keep_last_pending(&self, slot: i32, last: usize) -> Result<()> {
        self.require_mtp_owner0("mtp_keep_last_pending")?;
        let pending = self.mtp_pending.as_ref().context("MTP stash absent")?;
        let slot = usize::try_from(slot)?;
        ensure!(slot < self.slots && last < MTP_PENDING_ROWS, "invalid MTP snapshot pending row");
        if last > 0 {
            let row = self.cfg.hc_width() * 2;
            let dst = Self::region(pending, slot * MTP_PENDING_ROWS * row, row);
            let src = Self::region(pending, (slot * MTP_PENDING_ROWS + last) * row, row);
            // SAFETY: disjoint rows in retained stash storage, ordered after canonical forwards.
            unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, row, self.execution_stream())?; }
        }
        Ok(())
    }

    fn persistent_state_buffers(&self) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        let mut buffers: Vec<_> = self.gdn_banks.iter().flat_map(|bank|
            [&bank.conv, &bank.state].into_iter().filter_map(|pool| pool.as_ref().map(|p| p.buffer))).collect();
        buffers.extend(self.ple_state.as_ref().map(|p| p.buffer));
        buffers.extend(self.index_tails.iter().flatten().map(|tails| tails.tails.buffer));
        if let Some(bms) = &self.bms {
            buffers.extend(bms.ranks.iter().flatten().map(|rank| rank.staging.buffer));
        }
        buffers
    }

    /// Global GDN layer's conv/state/replay pointers inside its owner's bank (the active GPU's with the head split).
    fn gdn_pools(&self, index: usize) -> Result<[*mut c_void; 3]> {
        let layer = self.state_map.layers.get(index).context("GDN global layer out of range")?;
        let ord = layer.gdn_ordinal.context("GDN layer without a state pool")?;
        let bank = &self.gdn_banks[if self.half.is_some() { self.active_owner.get() } else { layer.owner }];
        bank.pools(ord)
    }

    /// Full layer `index`'s record pool, (index tails, speculative record) and pooled block keys on its owner
    /// (the active GPU with the head split).
    fn cache(&self, index: usize, spec: bool) -> Result<(*mut c_void, [*mut c_void; 2], *mut c_void)> {
        let (at, owner) = if self.half.is_some() {
            (index + self.active_owner.get() * self.weights.layers.len(), self.active_owner.get())
        } else { (index, self.state_map.layers[index].owner) };
        let cache = self.kv[at].as_ref().context("full attention layer without a record pool")?;
        let (blocks, ordinal) = self.index[at].as_ref().context("full attention layer without an index cache")?;
        let tails = self.index_tails[owner].as_ref().context("full attention layer without index tails")?;
        Ok((cache.buffer.ptr, tails.operands(*ordinal, spec)?, blocks.buffer.ptr))
    }

    /// Zeroes a sequence's state (before its first step).
    pub fn reset_slot(&self, slot: i32) -> Result<()> {
        if let Some(bms) = &self.bms { bms.require_idle()?; }
        self.reset_slot_body(slot)
    }

    fn reset_slot_body(&self, slot: i32) -> Result<()> {
        if let Some(draft) = self.dflash() { draft.reset(slot, 0)?; }
        let slot = usize::try_from(slot)?;
        ensure!(slot < self.slots, "state slot {slot} out of range");
        // The MTP layer's tails too: its canonical one rides in every mark, and a chain copies it
        // into the draft one, so neither may carry a previous sequence's rows.
        let mtp_tails = self.mtp_kv.iter().flat_map(|(_, _, tails)|
            [MTP_TAIL, MTP_DRAFT_TAIL].map(|ordinal| tails.slot_region(ordinal, slot)));
        for region in self.slot_regions(slot).into_iter().chain(mtp_tails) {
            Device { library: self.library, id: region.device_id }.run(||
                self.library.cuda_zero_bytes(region, region.bytes))?;
        }
        if let Some(bms) = &self.bms {
            bms.zero_slot(slot)?;
        }
        Ok(())
    }

    fn execution_stream(&self) -> *mut c_void {
        self.gdn_banks[self.active_owner.get()].stream
    }

    fn execution_programs(&self) -> &'a Programs<'a> {
        self.gdn_banks[self.active_owner.get()].programs
    }

    fn on_owner<T>(&self, owner: usize, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let bank = self.gdn_banks.get(owner).context("Qwen execution owner out of range")?;
        // Single-device engines retain their startup CUDA device, as before hybrid
        // dispatch. Only multi-owner execution needs per-hook device switching.
        if self.gdn_banks.len() == 1 { return work(); }
        let _restore = RestoreCell(&self.active_owner, self.active_owner.replace(owner));
        bank.device.run(work)
    }

    fn workspace_slot(&self, owner: usize, decode: bool) -> Result<&RefCell<Option<Workspace<'a>>>> {
        match (owner, decode) {
            (0, false) => Ok(&self.workspace), (0, true) => Ok(&self.decode_workspace),
            (1, false) => Ok(&self.peer_workspace), (1, true) => Ok(&self.peer_decode_workspace),
            _ => anyhow::bail!("Qwen workspace owner out of range"),
        }
    }

    fn run(&self, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        let live = self.live_rows_ptr.get();
        let active;
        let mut names: Vec<&str> = pointers.iter().map(|(n, _)| *n).collect();
        let mut raw: Vec<*mut c_void> = pointers.iter().map(|(_, p)| *p).collect();
        let name = if live.is_null() { name } else {
            let (resolved, append) = crate::shared::decode_graph::resolve_live_program(self.execution_programs(), name, live.cast())?;
            active = resolved;
            if append { names.push("live_rows_ptr"); raw.push(live); }
            &active
        };
        let program = self.execution_programs().program(name, &names)?;
        // SAFETY: every pointer names a live allocation sized for the rows in
        // `scalars`; the stream orders all launches of this engine.
        unsafe { program.launch(&raw, scalars, self.execution_stream()) }.with_context(|| format!("{name} with {scalars:?}"))
    }

    fn workspace(&self, t: usize, decode: bool, logit_rows: usize) -> Result<Workspace<'a>> {
        self.workspace_rows(t, decode, logit_rows, t, 0, 0, false)
    }

    /// Standalone prefill workspace for MTP layer 0: omits unused PLE gather storage and scratch.
    fn workspace_mtp_prefill(&self, t: usize) -> Result<Workspace<'a>> {
        self.workspace_rows(t, false, 1, t, 0, 0, true)
    }

    fn rank_owns_ple(&self, owner: usize) -> bool {
        owner_has_ple(&self.cfg.ple_layers, &self.state_map, owner)
    }

    fn workspace_rows(&self, t: usize, decode: bool, logit_rows: usize, span: usize, terminal_rows: usize, units: usize, mtp_only: bool)
        -> Result<Workspace<'a>> {
        self.allow_workspace_creation()?;
        let owner = self.active_owner.get();
        let engine_ple = self.ple.as_ref().map(|ple| WorkspacePle { fp8: ple.fp8, row_bytes: ple.row_bytes });
        // As `qwen_heads_step_requests` prices them: the MTP layer has its own workspace for prefill units only.
        let (layers, cfg) = match &self.half {
            None => (StepLayers::Whole, &self.cfg),
            Some(_) if mtp_only => (StepLayers::Whole, &self.cfg),
            Some(_) if owner == 0 && self.weights.mtp.is_some() && (decode || self.prefill_shape.is_none()) => (StepLayers::HalfAndMtp, &self.cfg),
            Some(half) => (StepLayers::Half, half),
        };
        WorkspaceFactory {
            library: self.library, programs: self.execution_programs(), cfg,
            pages: self.pages, pool_pages: self.pool_pages, prefill_rows: self.prefill_rows,
            decode_rows: self.decode_rows, kv_format: self.kv_format,
            ple: workspace_ple_for_owner(&self.cfg.ple_layers, &self.state_map, owner, engine_ple, mtp_only),
            mtp_only,
            compact: !mtp_only && self.weights.layers.iter().any(Qwen4Layer::compact),
            layers, unit_prefill: self.prefill_shape.is_some(), host: self.host_upload_flags(),
            bf16_lead_head: owner == 0 && matches!(self.weights.head, Qwen4Head::Bf16(_)),
        }.create(t, decode, logit_rows, span, terminal_rows, units)
    }

    fn put<T: Copy>(&self, dev: &Dev<'_>, values: &[T]) -> Result<()> {
        let bytes = bytes_of(values);
        ensure!(bytes.len() <= dev.buffer.bytes, "table exceeds its buffer");
        if bytes.is_empty() {
            return Ok(());
        }
        self.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer { bytes: bytes.len(), ..dev.buffer }, bytes)
    }

    /// Stage the step's ids for a device gather from either table placement.
    /// With `defer_gather`, the decode graph's first segment gathers the rows.
    fn stage_embedding(&self, w: &Workspace<'_>, tokens: &[u32], copies: usize, out: &Dev<'_>, defer_gather: bool)
        -> Result<()> {
        self.embedding.check(tokens)?;
        self.stage_table(w, &w.ids, tokens)?;
        if !defer_gather {
            // SAFETY: the ids are staged on this stream; `out` holds the rows.
            unsafe { self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), tokens.len(), copies,
                std::ptr::null(), w.live(out, copies * self.cfg.hidden * 2), None, crate::shared::peer_split::RankDevice {
                    device: self.gdn_banks[self.active_owner.get()].device.id, stream: self.execution_stream() })? };
        }
        Ok(())
    }

    /// Queues `bytes` into `dst` through the workspace's pinned staging.
    fn stage(&self, w: &Workspace<'_>, dst: cuteafd_ffi::CuteafdDeviceBuffer, bytes: &[u8]) -> Result<()> {
        // SAFETY: this workspace and all table readers share the execution
        // stream; the arena retains each immutable source through its read.
        unsafe { w.staging.borrow_mut().upload(dst, bytes, self.execution_stream()) }
    }

    fn stage_table<T: Copy>(&self, w: &Workspace<'_>, dev: &Dev<'_>, values: &[T]) -> Result<()> {
        self.stage(w, dev.buffer, bytes_of(values))
    }

    pub fn stream_for_device(&self, device_id: i32) -> Result<&crate::shared::memory::device::Stream<'a>> {
        self.rank_streams
            .iter()
            .find(|s| s.device.id == device_id)
            .map(Rc::as_ref)
            .with_context(|| format!("Qwen state stream missing for device {device_id}"))
    }

    fn require_mtp_owner0(&self, op: &str) -> Result<()> {
        validate_mtp_owner0(
            self.active_owner.get(),
            self.library.cuda_get_device()?,
            self.gdn_banks[0].device.id,
            self.execution_stream(),
            self.gdn_banks[0].stream,
            op,
        )
    }

    fn mtp_drafts_buffer(&self) -> Result<&Dev<'a>> {
        self.mtp_drafts.as_ref().context("MTP deferred drafts buffer absent (MTP is disabled)")
    }

    fn download(&self, dev: &Dev<'_>, bytes: usize) -> Result<Vec<u8>> {
        let stream = &self.rank_streams[self.active_owner.get()];
        validate_download_buffer(dev.buffer.device_id, stream.device.id, bytes, dev.buffer.bytes)?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; bytes];
        // `Stream::copy_d2h` invokes `cuteafd_copy_d2h`, which enqueues an async D2H copy
        // ordered on `stream` followed by one `cudaStreamSynchronize(stream)`.
        stream.copy_d2h(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..dev.buffer })?;
        Ok(out)
    }

    /// Read the PLE rows of `tokens[resume..]` (after `history`, the n-gram
    /// history at `resume`) into the table's row cache ahead of its gathers,
    /// in the units the prefill runs: each scheduler chunk (ends `chunk_ends`)
    /// cut as `prefill_units` cuts it, `waves` deep. None without a mapped table.
    pub fn read_ahead_ple(&self, history: &NgramHistory, tokens: &[u32], resume: usize, chunk_ends: &[usize])
        -> Option<cuteafd_loader_io::LookaheadHandle> {
        let (ple, mapped) = self.ple.as_ref().map(|p| (p, p.mapped()))?;
        if resume >= tokens.len() { return None; }
        let units = match self.ple_units(resume, tokens.len(), chunk_ends) {
            Ok(units) => units,
            Err(error) => { tracing::warn!("PLE look-ahead not started: {error:#}"); return None; }
        };
        let (hasher, mut history) = (ple.hasher.clone(), history.clone());
        let source = cuteafd_loader_io::formats::mapped_table::token_table::HashedSource {
            tokens: tokens[resume..].to_vec(),
            hash: move |tokens: &[u32], rows: &mut Vec<u64>| {
                let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
                hasher.hash(&mut history, tokens, &mut ids)?;
                rows.extend(ids.into_iter().map(|id| id as u64));
                Ok(())
            },
        };
        Some(mapped.start_lookahead(self.request_id.get(), resume as u64, Box::new(source), units))
    }

    /// The prefill units of `tokens[resume..end]` (absolute ends) and their depth.
    fn ple_units(&self, resume: usize, end: usize, chunk_ends: &[usize]) -> Result<cuteafd_loader_io::TableUnitPlan> {
        let (unit_rows, waves) = self.prefill_shape.map_or((self.prefill_rows, 1),
            |shape| (shape.unit_rows as usize, shape.waves as usize));
        let (mut ends, mut calls) = (Vec::new(), Vec::new());
        let mut at = resume;
        for &chunk_end in chunk_ends.iter().filter(|&&e| e > resume).chain(std::iter::once(&end)) {
            if chunk_end <= at { continue; }
            // Each scheduler chunk is one prefill call.
            calls.push(ends.len());
            if self.prefill_shape.is_some() {
                let units = crate::shared::prefill_pipeline::sequence_units(chunk_end - at, unit_rows, 1, 1)?;
                ends.extend(units.iter().map(|unit| (at + unit.rows.end) as u64));
            } else { ends.push(chunk_end as u64); }
            at = chunk_end;
        }
        Ok(cuteafd_loader_io::TableUnitPlan { ends, depth: waves.max(1), calls })
    }

    /// Read a complete verify round's PLE rows into the row cache now.
    pub fn prefetch_ple_decode(&self, members: &[(&[u32], &[u32])]) {
        let Some((ple, mapped)) = self.ple.as_ref().map(|p| (p, p.mapped())) else { return };
        let members = crate::shared::qwen::scheduler::bounded_hint_members(members, mapped.decode_hint_tokens());
        let mut ids = Vec::with_capacity(members.iter().map(|(_, rows)| rows.len() * self.cfg.ple_rows()).sum());
        let result = members.iter().try_for_each(|(history, tokens)|
            ple.hasher.hash(&mut history_of(&self.cfg, history), tokens, &mut ids))
            .and_then(|()| mapped.prefetch_decode(&ids));
        if let Err(error) = result { tracing::warn!("PLE decode prefetch: {error:#}"); }
    }

    /// Logs the mapped PLE table's stats since the previous call.
    pub fn log_table_stats(&self, event: &str) {
        if let Some(mapped) = self.ple.as_ref().map(|p| p.mapped()) {
            mapped.log_interval(event);
        }
    }

    /// Per-row positions, record and pool slots, blocks seen, PLE rows.
    fn rows(&self, placement: &mut Qwen4Placement, tokens: &[u32], first: i32, tables: &mut StepTables) -> Result<()> {
        let start = placement.len;
        for (i, _) in tokens.iter().enumerate() {
            let position = start + i;
            ensure!(position < self.max_context, "position {position} past the context {}", self.max_context);
            tables.positions.push(position as i64);
            tables.rope_positions.push(placement.rope.at(position)?);
            tables.block_rope_positions.push(placement.rope.at(position - position % BLOCK)?);
            tables.kv_slots.push(placement.record(position)?);
            tables.pool_slots.push(placement.pool_slot(position)?);
            tables.slots.push(placement.slot);
            tables.seq_first.push(first);
            tables.cache_lengths.push(((position + 1) / BLOCK) as i32);
            tables.long |= position + 1 > self.cfg.dense_context();
            tables.pool_width = tables.pool_width.max((position + 1).div_ceil(POOL_PAGE_TOKENS));
        }
        if let Some(ple) = &self.ple {
            // These are native embedding ids, including image placeholders, not
            // prefix-cache radix keys. The reference uses ple_input_ids=input_ids.
            ple.hasher.hash(&mut placement.history, tokens, &mut tables.ple_ids)?;
        }
        Ok(())
    }

    /// Prefills a sequence from its length through every resident layer and
    /// returns the logits of the last `logit_rows` rows when all layers are
    /// resident. `on_layer` receives each layer's output streams (BF16 [t, 4,
    /// H]); with `forced`, `forced(l)` (when it returns rows) replaces the
    /// streams after layer `l`, so each layer's comparison measures that layer alone.
    pub fn prefill_forced(&self, placement: &mut Qwen4Placement, tokens: &[u32], on_layer: LayerHook<'_>,
        forced: Forced<'_>, logit_rows: usize) -> Result<Option<Vec<f32>>> {
        self.prefill_device(placement, tokens, on_layer, forced, logit_rows)?
            .map(|logits| logits.to_host(self.library)).transpose()
    }

    /// [`Self::prefill_forced`] leaving the logits on the device.
    pub fn prefill_device(&self, placement: &mut Qwen4Placement, tokens: &[u32], mut on_layer: LayerHook<'_>,
        forced: Forced<'_>, logit_rows: usize) -> Result<Option<DeviceLogits>> {
        if self.bms.is_some() {
            return self.prefill_prepared(placement, tokens, on_layer, forced, logit_rows, None);
        }
        if self.prefill_shape.is_some() && on_layer.is_none() && forced.is_none() {
            return crate::shared::experts::rtx::pair::submit_recoverable(|| self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(),
                |_| self.prefill_units(placement, tokens, logit_rows));
        }
        self.last_stream_offset.set(0);
        let (t, start) = (tokens.len(), placement.len);
        let max_chunk = self.prefill_rows.min(4096);
        ensure!(t > 0 && t <= max_chunk && start + t <= self.max_context, "prefill of {t} rows at {start}");
        let call_end = start + t;
        let forced_checked_fn = |layer: usize| -> Result<Option<Vec<u8>>> { Ok(forced.and_then(|f| f(layer))) };
        let forced_checked: CheckedForced<'_> = forced.map(|_| &forced_checked_fn as &dyn Fn(usize) -> Result<Option<Vec<u8>>>);
        self.prefill_device_chunk(placement, tokens, call_end, &mut on_layer, forced_checked, logit_rows.clamp(1, t), None)
    }

    /// One pure plan, all-rank plan, one recoverable-or-terminal outer guard.
    /// The borrowed scope stays live through every head/hop/callback enqueue.
    fn prefill_prepared(&self, placement: &mut Qwen4Placement, tokens: &[u32], mut on_layer: LayerHook<'_>,
        forced: Forced<'_>, logit_rows: usize, scoring: Option<crate::shared::probe::ScoringRows<'_>>)
        -> Result<Option<DeviceLogits>> {
        let bms = self.bms.as_ref().context("Qwen prepared BMS storage absent")?;
        bms.require_idle()?;
        self.require_live()?;
        let use_units = self.prefill_shape.is_some() && on_layer.is_none() && forced.is_none();
        if use_units { ensure!(self.experts.is_some(), "Qwen prefill units need admitted experts"); }
        if scoring.is_some() { ensure!(logit_rows > 0 && logit_rows <= tokens.len(), "Qwen scoring logits extent"); }
        let plan = plan_prepared_prefill(placement, tokens.len(), self.prefill_rows, self.max_context,
            self.prefill_shape, use_units, self.weights.layers.len(), self.cfg.layers, self.slots, self.pages, self.pool_pages)?;
        let refs = plan.members.iter().map(|member| &member.sealer).collect::<Vec<_>>();
        let rank_plan = bms.prepared_sealer().map(|sealer| sealer.plan_prefill(&refs)).transpose()?;
        let _producer = bms.begin_producer()?;
        let issued = Cell::new(false);
        crate::shared::experts::rtx::pair::submit_recoverable(|| self.require_live(), |kind| {
            ensure!(!issued.get(), "Qwen prepared BMS issuance cannot recover request-locally");
            self.cancel_submission(kind)
        }, || self.shutdown_submission(), |_| {
            // Includes an issue call failing before it returns its scope; the
            // no-consumer branch also becomes terminal once the body starts.
            issued.set(true);
            let scope = match (bms.prepared_sealer(), rank_plan) {
                (Some(sealer), Some(plan)) => Some(sealer.issue(plan)?),
                (None, None) => None,
                _ => anyhow::bail!("Qwen prepared BMS owner/plan mismatch"),
            };
            let output = {
                let execution = PreparedExecution { plan: &plan, scope: scope.as_ref() };
                if use_units {
                    self.prefill_units_with(placement, tokens, logit_rows, scoring, Some(&execution))?
                } else {
                    self.last_stream_offset.set(0);
                    let call_end = plan.members[0].call_end;
                    if let Some(lead) = plan.lead {
                        self.prefill_device_split(placement, tokens, lead, call_end, &mut on_layer,
                            forced, logit_rows, scoring, Some(&execution))?
                    } else {
                        let checked = |layer| -> Result<Option<Vec<u8>>> { Ok(forced.and_then(|f| f(layer))) };
                        let forced_checked: CheckedForced<'_> = forced.map(|_| &checked as &dyn Fn(usize) -> Result<Option<Vec<u8>>>);
                        let visit = execution.visit(0)?;
                        let projected = if scoring.is_some() { 1 } else { logit_rows.clamp(1, tokens.len()) };
                        let output = self.prefill_device_chunk(placement, tokens, call_end, &mut on_layer,
                            forced_checked, projected, Some(&visit))?;
                        if let Some(scoring) = scoring.filter(|_| output.is_some()) {
                            let workspace = self.workspace.borrow();
                            let w = workspace.as_ref().context("Qwen scoring workspace")?;
                            let (_, cur) = self.last_streams.get();
                            self.on_owner(0, || self.record_head(w, &w.streams[cur], tokens.len(), logit_rows, scoring))?;
                        }
                        output
                    }
                }
            };
            if let Some(scope) = scope { scope.finish()?; }
            Ok(output)
        })
    }

    /// Ensure the prefill workspace's logits plane can hold all `logit_rows` before chunk 1 of a
    /// straddled offline/diagnostic `prefill_device` call (`first_head > 0`, `logit_rows >= 2`) so
    /// chunk 2 never reallocates and wipes chunk 1's projected logits.
    ///
    /// Serving contract parity with non-BMS `step_inner`/`step_placed`: `prepare_serving_workspaces`
    /// fixes prefill `w.logit_rows = 1`, serving prefill always calls `prefill_device(..., 1)`
    /// (`first_head == 0`, so this helper is never entered), and multi-row serving scoring always
    /// uses `prefill_scoring` (`streamed_prefill_scoring() == true`, `scoring.is_some()`). Any
    /// attempt to grow or create a workspace after `workspaces_prepared` fails closed via
    /// `allow_workspace_creation()`.
    fn ensure_prefill_workspace_logits(&self, logit_rows: usize) -> Result<()> {
        let capacity = self.prefill_rows;
        for owner in 0..self.gdn_banks.len() {
            self.on_owner(owner, || {
                let slot = self.workspace_slot(owner, false)?;
                if slot.borrow().as_ref().is_some_and(|w| w.logit_rows < logit_rows || w.rows < capacity) {
                    self.allow_workspace_creation()?;
                    self.drain_state()?;
                    *slot.borrow_mut() = None;
                }
                if slot.borrow().is_none() {
                    self.allow_workspace_creation()?;
                    *slot.borrow_mut() = Some(self.workspace(capacity, false, logit_rows.max(1))?);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_device_split(
        &self,
        placement: &mut Qwen4Placement,
        tokens: &[u32],
        lead: usize,
        call_end: usize,
        on_layer: &mut LayerHook<'_>,
        forced: Forced<'_>,
        logit_rows: usize,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>,
        prepared: Option<&PreparedExecution<'_, '_, 'a>>,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(self.bms.is_some() == prepared.is_some(),
            "Qwen BMS split dispatch lacks its prepared execution");
        let t = tokens.len();
        let stream_row = HC * self.cfg.hidden * 2;
        let requested_logits = if scoring.is_some() { logit_rows } else { logit_rows.clamp(1, t) };
        let (first_head, second_head, second_offset) = bms_split_head_rows(lead, t, requested_logits);
        let straddled_device = scoring.is_none() && first_head > 0;
        if straddled_device {
            // Ensure the logits plane fits all requested rows before chunk 1 writes `[0..first_head]`,
            // so chunk 2 never reallocates and wipes chunk 1's projected logits.
            self.ensure_prefill_workspace_logits(requested_logits)?;
        }
        let mut first_layers: Vec<Option<Vec<u8>>> = Vec::new();
        let forced_first_fn = |layer: usize| slice_forced_bytes(forced, layer, 0, lead, t, stream_row);
        let forced_first: CheckedForced<'_> = forced.map(|_| &forced_first_fn as &dyn Fn(usize) -> Result<Option<Vec<u8>>>);
        let first_logits_req = if straddled_device { first_head } else { 0 };
        let first_visit = prepared.map(|p| p.visit(0)).transpose()?;
        // Scope DFlash2 tap rows across both BMS split chunks so chunk 2 does not overwrite
        // chunk 1's tail rows in tap[0..] on a mid-page prefix-cache resume (#788).
        let (first_tap_spans, second_tap_spans) = match self.dflash.get().is_some().then(|| bms_split_tap_spans(t, lead)) {
            Some([first, second]) => (Some(first), Some(second)),
            None => (None, None),
        };
        let first_taps = first_tap_spans.map(|spans| {
            *self.tap_spans.borrow_mut() = Some(spans);
            ClearTapSpans(&self.tap_spans)
        });
        let first = if on_layer.is_some() {
            let mut capture = |layer: usize, bytes: &[u8]| -> Result<()> {
                if first_layers.len() <= layer {
                    first_layers.resize(layer + 1, None);
                }
                first_layers[layer] = Some(bytes.to_vec());
                Ok(())
            };
            let mut hook: LayerHook<'_> = Some(&mut capture);
            self.prefill_device_chunk(placement, &tokens[..lead], call_end, &mut hook, forced_first, first_logits_req, first_visit.as_ref())?
        } else {
            self.prefill_device_chunk(placement, &tokens[..lead], call_end, &mut None, forced_first, first_logits_req, first_visit.as_ref())?
        };
        drop(first_taps);
        if first.is_none() {
            return Ok(None);
        }
        if let Some(scoring) = scoring {
            if first_head > 0 {
                let workspace = self.workspace.borrow();
                let w = workspace.as_ref().context("Qwen scoring workspace")?;
                let (_, cur) = self.last_streams.get();
                self.on_owner(0, || self.record_head(w, &w.streams[cur], lead, first_head, scoring))?;
            }
        }
        let forced_second_fn = |layer: usize| slice_forced_bytes(forced, layer, lead, t, t, stream_row);
        let forced_second: CheckedForced<'_> = forced.map(|_| &forced_second_fn as &dyn Fn(usize) -> Result<Option<Vec<u8>>>);
        let second_logits_req = if scoring.is_some() || straddled_device { 0 } else { second_head };
        let second_visit = prepared.map(|p| p.visit(1)).transpose()?;
        let second_taps = second_tap_spans.map(|spans| {
            *self.tap_spans.borrow_mut() = Some(spans);
            ClearTapSpans(&self.tap_spans)
        });
        let second = if let Some(user_hook) = on_layer.as_deref_mut() {
            let mut stitch = |layer: usize, second_bytes: &[u8]| -> Result<()> {
                let mut combined = first_layers
                    .get_mut(layer)
                    .and_then(Option::take)
                    .with_context(|| format!("Qwen4 BMS split prefill missing layer {layer} chunk 1 output"))?;
                combined.extend_from_slice(second_bytes);
                user_hook(layer, &combined)
            };
            let mut hook: LayerHook<'_> = Some(&mut stitch);
            self.prefill_device_chunk(placement, &tokens[lead..], call_end, &mut hook, forced_second, second_logits_req, second_visit.as_ref())?
        } else {
            self.prefill_device_chunk(placement, &tokens[lead..], call_end, &mut None, forced_second, second_logits_req, second_visit.as_ref())?
        };
        drop(second_taps);
        if second.is_none() {
            return Ok(None);
        }
        if let Some(scoring) = scoring {
            if second_head > 0 {
                let workspace = self.workspace.borrow();
                let w = workspace.as_ref().context("Qwen scoring workspace")?;
                let (_, cur) = self.last_streams.get();
                self.on_owner(0, || {
                    self.record_head(
                        w,
                        &w.streams[cur],
                        t - lead,
                        second_head,
                        crate::shared::probe::ScoringRows { position: scoring.position + second_offset, ..scoring },
                    )
                })?;
            }
            return Ok(second);
        }
        if straddled_device {
            return self.on_owner(0, || {
                let workspace = self.workspace.borrow();
                let w = workspace.as_ref().context("Qwen split workspace")?;
                let (_, cur) = self.last_streams.get();
                w.logit_offset.set(second_offset);
                let projected = self.head(
                    w,
                    &w.streams[cur],
                    t - lead,
                    Scalar::I32(i32::try_from(t - lead)?),
                    second_head,
                );
                w.logit_offset.set(0);
                projected?;
                Ok(Some(self.device_logits(w, requested_logits, false)))
            });
        }
        Ok(second)
    }

    fn prefill_device_chunk(&self, placement: &mut Qwen4Placement, tokens: &[u32], call_end: usize,
        on_layer: &mut LayerHook<'_>, forced: CheckedForced<'_>, logit_rows: usize,
        visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<Option<DeviceLogits>> {
        ensure!(self.bms.is_some() == visit.is_some(),
            "Qwen BMS direct chunk lacks its prepared visit");
        let (t, start) = (tokens.len(), placement.len);
        if let Some(visit) = visit {
            ensure!(visit.active.unit == (start..start + t) && visit.active.call_end == call_end,
                "Qwen prepared direct member differs from immutable plan");
        }
        if start == 0 {
            if visit.is_some() { self.reset_slot_body(placement.slot)?; }
            else { self.start(placement)?; }
        }
        let mut tables = StepTables { page_table: placement.pages.clone(), pool_table: placement.pool_pages.clone(),
            page_stride: 0, pool_stride: 0, page_width: placement.pages.len(), ..Default::default() };
        self.rows(placement, tokens, 0, &mut tables)?;
        let media = embedding_media(&[(placement, start, t)])?;
        let mut hook = on_layer.as_mut().map(|f| -> &mut dyn FnMut(usize, &[u8]) -> Result<()> { &mut **f });
        let tables = Arc::new(tables);
        let logits = if visit.is_some() {
            self.step_body(&tables, tokens, logit_rows.min(t), hook.take(), forced, &media, true, visit)?
        } else {
            self.step(&tables, tokens, logit_rows.min(t), hook.take(), forced, &media, true)?
        };
        placement.len += t;
        placement.state_len = placement.len;
        Ok(logits)
    }

    pub fn prefill_scoring(&self, placement: &mut Qwen4Placement, tokens: &[u32], logit_rows: usize,
        position: usize, probe: &crate::shared::probe::ProbeRef)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        if logit_rows <= 1 {
            return Ok(self.prefill_device(placement, tokens, None, None, logit_rows)?
                .map(crate::shared::probe::ScoreLogits::Device));
        }
        self.prefill_consumer(placement, tokens, None, None, logit_rows,
            crate::shared::probe::ScoringRows { consumer: probe, position })
    }

    /// Preserve diagnostic layer hooks and transformer cuts while consuming bounded head tiles.
    pub fn prefill_consumer(&self, placement: &mut Qwen4Placement, tokens: &[u32],
        on_layer: LayerHook<'_>, forced: Forced<'_>, logit_rows: usize,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        ensure!(logit_rows > 0 && logit_rows <= tokens.len(), "Qwen scoring logits extent");
        if self.bms.is_some() {
            return Ok(self.prefill_prepared(placement, tokens, on_layer, forced, logit_rows, Some(scoring))?
                .map(|_| crate::shared::probe::ScoreLogits::Recorded));
        }
        crate::shared::experts::rtx::pair::submit_recoverable(|| self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(), |_| {
            if self.prefill_shape.is_some() && on_layer.is_none() && forced.is_none() {
                if self.prefill_units_with(placement, tokens, logit_rows, Some(scoring), None)?.is_none() { return Ok(None); }
            } else {
                if self.prefill_device(placement, tokens, on_layer, forced, 1)?.is_none() { return Ok(None); }
                let workspace = self.workspace.borrow();
                let w = workspace.as_ref().context("Qwen scoring workspace")?;
                let (_, cur) = self.last_streams.get();
                self.on_owner(0, || self.record_head(w, &w.streams[cur], tokens.len(), logit_rows, scoring))?;
            }
            Ok(Some(crate::shared::probe::ScoreLogits::Recorded))
        })
    }

    fn prefill_units(&self, placement: &mut Qwen4Placement, tokens: &[u32], logit_rows: usize)
        -> Result<Option<DeviceLogits>> {
        self.prefill_units_with(placement, tokens, logit_rows, None, None)
    }

    fn prefill_units_with(&self, placement: &mut Qwen4Placement, tokens: &[u32], logit_rows: usize,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>,
        prepared: Option<&PreparedExecution<'_, '_, 'a>>) -> Result<Option<DeviceLogits>> {
        use crate::shared::prefill_pipeline::{run_prefill_units, sequence_units};
        ensure!(self.bms.is_some() == prepared.is_some(),
            "Qwen BMS units dispatch lacks its prepared execution");
        let shape = self.prefill_shape.context("Qwen prefill unit shape")?.validate()?;
        ensure!(self.experts.is_some(), "Qwen prefill units need admitted experts");
        let (t, start) = (tokens.len(), placement.len);
        validate_prefill_span(t, start, self.prefill_rows, self.max_context)?;
        let logit_rows = logit_rows.clamp(1, t);
        if start == 0 {
            if prepared.is_some() { self.reset_slot_body(placement.slot)?; }
            else { self.start(placement)?; }
        }
        let mut tables = StepTables { page_table: placement.pages.clone(), pool_table: placement.pool_pages.clone(),
            page_width: placement.pages.len(), ..Default::default() };
        self.rows(placement, tokens, 0, &mut tables)?;
        let waves = shape.waves as usize;
        // Keep the cuts independent of wave count for same-cut identity checks; on BMS, finish any
        // mid-page resumed page in its own first unit before page-aligned units.
        let mut units = if let Some(prepared) = prepared {
            prepared.plan.units.as_ref().context("Qwen prepared units missing")?.clone()
        } else {
            sequence_units(t, shape.unit_rows as usize, 1, self.weights.layers.len())?
        };
        if prepared.is_none() { for unit in &mut units { unit.slot = unit.index % waves; } }
        let retained_rows = if scoring.is_some() { 1 } else { logit_rows };
        for owner in 0..self.gdn_banks.len() {
            self.on_owner(owner, || {
                let slot = self.workspace_slot(owner, false)?;
                let replace = slot.borrow().as_ref().is_none_or(|w| w.rows != shape.unit_rows as usize
                    || w.slot_rows != shape.slot_rows() as usize || w.logit_rows < retained_rows);
                if replace {
                    self.allow_workspace_creation()?;
                    self.drain_state()?;
                    *slot.borrow_mut() = Some(self.workspace_rows(shape.unit_rows as usize, false,
                        retained_rows, shape.slot_rows() as usize,
                        if owner == 0 && self.weights.mtp.is_some() { self.prefill_rows } else { 0 }, shape.waves as usize, false)?);
                }
                Ok(())
            })?;
        }
        self.prepare_prefill_units()?;
        let root = self.workspace.borrow();
        let peer = self.peer_workspace.borrow();
        let w = root.as_ref().context("Qwen prefill workspace")?;
        let work = [Some(w), peer.as_ref()];
        for w in work.iter().flatten() { w.terminal_valid.set(false); w.units.set(true); }
        let unit_tables: Arc<Vec<_>> = Arc::new(units.iter().map(|unit| tables.unit(unit.rows.clone(),
            if self.ple.is_some() { self.cfg.ple_rows() } else { 0 }, self.cfg.dense_context())).collect());
        let ple_batch = self.ple.as_ref().map(|ple| ple.mapped().batch(Arc::clone(&unit_tables)
            as Arc<dyn crate::shared::mapped_table::RowSource>));
        let mut links = match &self.experts {
            Some(Experts::Hybrid(experts)) => experts.transport.iter().map(RefCell::borrow_mut).collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        let mut transports = Vec::new();
        for link in &mut links {
            let exchange = link.exchange()?;
            ensure!(exchange.fits(self.wave_staging_bytes(shape.unit_rows as usize)?),
                "Spark exchange staging is narrower than a prefill unit");
            transports.push(exchange);
        }
        let mut hooks = UnitHooks { engine: self, transports, work, placement, tokens,
            tables: unit_tables, ple_batch, current: vec![[0; 2]; units.len()],
            entered: vec![false; units.len()], pending: (0..units.len()).map(|_| None).collect(), logit_rows, scoring,
            prepared };
        let result = if self.half.is_some() { hooks.run_heads(&units) } else { run_prefill_units(&mut hooks, &units, waves) };
        for w in work.iter().flatten() {
            w.row_offset.set(0); w.logit_offset.set(0); w.position.set(0); w.units.set(false);
        }
        self.last_stream_offset.set(0);
        result?;
        w.terminal_valid.set(w.terminal_streams.is_some());
        placement.len += t;
        placement.state_len = placement.len;
        tracing::debug!(rows = t, unit_rows = shape.unit_rows, waves, units = units.len(), "Qwen prefill units");
        if self.weights.layers.len() < self.cfg.layers {
            self.drain_partial_step()?;
            return Ok(None);
        }
        Ok(Some(self.device_logits(w, retained_rows, false)))
    }

    pub fn configure_packing(&self, mode: crate::shared::prefill_packing::PackingMode) -> Result<()> {
        use crate::shared::prefill_packing::{PackingMode, log_mode};
        if mode == PackingMode::Unrestricted { self.packed_row_cap.set(None); return Ok(()); }
        let rows = self.prefill_shape.map_or(self.prefill_rows, |s| s.unit_rows as usize);
        let cap = match &self.experts {
            Some(Experts::Hybrid(experts)) if experts.local.is_none() => self.spark_link(0)
                .context("Qwen remote grouping")?.borrow().installed_grouping()?.iter()
                .map(|report| report.packed_row_cap(self.spark_bf16)).min().unwrap_or(0).min(rows),
            Some(Experts::SharedOnly) => rows,
            // The shared RTX trait has no arithmetic-route boundary metadata.
            _ => 0,
        };
        let cap = cap.min(self.coordinator_packed_cap(rows)?);
        self.packed_row_cap.set(Some(cap));
        log_mode(mode, cap);
        Ok(())
    }

    fn coordinator_packed_cap(&self, rows: usize) -> Result<usize> {
        let inventory = super::programs::packed_inventory(self.cfg.architecture,
            self.programs.names().filter(|name| !name.ends_with("_live") && super::programs::selected(self.cfg.architecture, name, self.kv_format)))?;
        let cap = crate::shared::prefill_packing::coordinator_row_cap(self.programs, inventory, rows)?;
        Ok(super::programs::ple_packed_cap(cap, self.ple.is_some()))
    }

    pub fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        if self.kv_format.bms_layout().is_some() || self.half.is_some() {
            return None;
        }
        packed_limits_for(
            self.gdn_banks.len(),
            self.hops.is_some(),
            self.packs_prefill(),
            self.prefill_shape,
            self.prefill_rows,
            self.packed_row_cap.get(),
            self.weights.mtp.is_some(),
            self.max_context,
            self.dflash.get().is_some(),
        )
    }

    /// Installs the external drafter once the target and its workspaces are resident.
    pub(super) fn install_dflash(&self, draft: super::dflash::Qwen4Dflash<'a>) -> Result<()> {
        ensure!(self.weights.mtp.is_none()
            && (self.gdn_banks.len() == 1 || self.gdn_banks.len() == 2 && (self.hops.is_some() || self.half.is_some())),
            "Qwen4 DFlash2 needs one or two RTX coordinators without native MTP");
        ensure!(draft.tapped_layers().all(|layer| layer + 1 < self.weights.layers.len()
            && !self.cfg.ple_layers.contains(&(layer + 1))),
            "Qwen4 DFlash2 taps a layer whose successor is absent or adds its PLE in place");
        self.dflash.set(draft).map_err(|_| anyhow::anyhow!("Qwen4 DFlash2 drafter installed twice"))
    }

    pub(super) fn dflash(&self) -> Option<&super::dflash::Qwen4Dflash<'a>> { self.dflash.get() }

    pub(super) fn packed_table_budget(&self) -> crate::shared::prefill_packing::TableBudget {
        // Admission charges decode_rows full-pool metadata rows. A sequence can
        // use no more than one such row, regardless of shared physical pages.
        crate::shared::prefill_packing::TableBudget([self.decode_rows * self.pages, self.decode_rows * self.pool_pages])
    }

    pub fn prefill_packed(&self, sequences: &mut [crate::shared::qwen::scheduler::PrefillSeq<'_,
        Qwen4Placement, super::speculate::MtpSeq>],
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
        -> Result<Vec<Result<()>>> {
        // Capacity refusal is request-local. The scheduler applies these bounds
        // before forming the group; direct callers must also check before any
        // mutation, CUDA submission, or terminal guard.
        let limits = self.packed_limits().context("Qwen packing requires an admitted packing topology")?;
        let owners = self.gdn_banks.len();
        let segments = crate::shared::prefill_packing::plan(&sequences.iter()
            .map(|s| (s.start, s.tokens.len())).collect::<Vec<_>>(), &limits)?;
        let offsets = self.packed_table_budget().offsets(sequences.iter().map(|s| s.placement.packed_table_entries()))?;
        ensure!(sequences.iter().enumerate().all(|(i, s)| s.start == s.placement.len
            && !sequences[..i].iter().any(|p| p.placement.slot == s.placement.slot)),
            "Qwen packed frontier or state-slot alias");
        if let Some(bms) = &self.bms { bms.require_idle()?; }
        crate::shared::experts::rtx::pair::submit_recoverable(|| self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(), |_| {
            ensure!(self.bms.is_none(), "Qwen4 packed prefill is unsupported with BMS KV cache");
            ensure!(self.execution_stream() == self.gdn_banks[0].stream,
                "Qwen packed tables must share the decode execution stream");
            // A sole lane issues all readers and writers in each owner stream's order.
            // Exclusively borrow every attention owner's decode tables through target
            // + MTP submission; verify cannot submit reentrantly from a head callback.
            // Captured pointers stay fixed and step_inner rewrites both planes before replay.
            let mut leases = Vec::with_capacity(owners);
            for owner in 0..owners {
                let mut lease = self.workspace_slot(owner, true)?.try_borrow_mut()?;
                if lease.is_none() {
                    *lease = Some(self.on_owner(owner, || self.workspace(self.decode_rows, true, self.decode_rows))?);
                }
                leases.push(lease);
            }
            let decodes = leases.iter().map(|lease| lease.as_ref().context("Qwen packed decode metadata owner"))
                .collect::<Result<Vec<_>>>()?;
            let (mut pages, mut pools) = (Vec::new(), Vec::new());
            for s in sequences.iter() {
                pages.extend_from_slice(&s.placement.pages);
                pools.extend_from_slice(&s.placement.pool_pages);
            }
            if let Some((patched_pages, patched_pools)) = self.check_elastic_page_tables(&pages, &pools, false)? {
                pages = patched_pages;
                pools = patched_pools;
            }
            // Only the borrowed owners stage the page IDs. If the previous
            // sources have not retired, fail this pack before touching state,
            // PLE or Spark. A first successful upload can still be in flight.
            for (owner, decode) in decodes.iter().enumerate() {
                self.on_owner(owner, || {
                    self.stage_table(decode, &decode.page_table, &pages)?;
                    self.stage_table(decode, &decode.pool_table, &pools)
                }).map_err(packed_upload_error)?;
            }
            let mut tables: Vec<StepTables> = Vec::with_capacity(sequences.len());
            for (i, s) in sequences.iter_mut().enumerate() {
                if s.start == 0 { self.start(s.placement)?; }
                let mut table = StepTables { page_width: s.placement.pages.len(), ..Default::default() };
                self.rows(s.placement, s.tokens, 0, &mut table)?;
                ensure!(table.positions.len() == segments[i].rows, "Qwen packed rows differ");
                tables.push(table);
            }
            let tokens = sequences.iter().flat_map(|s| s.tokens.iter().copied()).collect::<Vec<_>>();
            if self.prefill_shape.is_some() { self.prepare_prefill_units()?; }
            for owner in 0..owners {
                let slot = self.workspace_slot(owner, false)?;
                if slot.borrow().is_none() {
                    *slot.borrow_mut() = Some(self.on_owner(owner, || self.workspace(self.prefill_rows, false, 1))?);
                }
            }
            let workspaces = (0..owners).map(|owner| Ok(self.workspace_slot(owner, false)?.borrow()))
                .collect::<Result<Vec<_>>>()?;
            let work = workspaces.iter().map(|w| w.as_ref().context("Qwen packed workspace"))
                .collect::<Result<Vec<_>>>()?;
            let w = work[0];
            for w in &work {
                ensure!(tokens.len() <= w.rows, "Qwen pack exceeds admitted unit");
                w.row_offset.set(0); w.logit_offset.set(0); w.units.set(false); w.terminal_valid.set(false);
            }
            self.last_stream_offset.set(0);
            let mut all = StepTables::default();
            // Each owner's Full layers read the members' pages from that owner's leased tables.
            let views = decodes.iter().map(|decode| offsets.iter().zip(&tables).map(|(&offsets, table)|
                decode.attention_tables(offsets, table.page_width)).collect::<Vec<_>>()).collect::<Vec<_>>();
            for (s, t) in segments.iter().zip(&tables) {
                all.positions.extend_from_slice(&t.positions);
                all.rope_positions.extend_from_slice(&t.rope_positions);
                all.block_rope_positions.extend_from_slice(&t.block_rope_positions);
                all.kv_slots.extend_from_slice(&t.kv_slots);
                all.slots.extend_from_slice(&t.slots);
                all.seq_first.extend(std::iter::repeat_n(s.first as i32, s.rows));
                all.pool_slots.extend_from_slice(&t.pool_slots);
                all.cache_lengths.extend_from_slice(&t.cache_lengths);
                all.ple_ids.extend_from_slice(&t.ple_ids);
            }
            let all = Arc::new(all);
            for (owner, w) in work.iter().enumerate() {
                w.table_view.set(None);
                self.on_owner(owner, || self.stage_step_tables(w, &all))?;
            }
            if let Some(mapped) = self.ple.as_ref().map(|p| p.mapped()) {
                drop(self.ple_pending.borrow_mut().take());
                *self.ple_pending.borrow_mut() = Some(mapped.begin(Arc::clone(&all)
                    as Arc<dyn crate::shared::mapped_table::RowSource>, false)?);
            }
            self.stage_embedding(w, &tokens, HC, &w.streams[0], false)?;
            use crate::shared::prefill_pipeline::{run_prefill_units, Unit, UnitSegment};
            let unit = Unit { index: 0, sequence: 0, rows: 0..tokens.len(),
                layers: 0..self.weights.layers.len(), slot: 0, barrier: false,
                segments: segments.iter().enumerate().map(|(i, s)| UnitSegment {
                    sequence: i, rows: s.first..s.end_row(), tokens: s.start..s.start + s.rows,
                    prompt_end: sequences[i].next.is_none(), snapshot: false, head: true,
                }).collect() };
            let run = |transport| -> Result<usize> {
                let mut hooks = PackedHooks { engine: self, work: &work, tables: &tables, segments: &segments,
                    views: &views, transport, cur: [0; 2], entered: false };
                // Each member's tail keeps its planned tap rows.
                *self.tap_spans.borrow_mut() = Some(segments.iter().filter(|s| s.tap_rows > 0)
                    .map(|s| (s.end_row() - s.tap_rows, s.tap_rows, s.tap_offset)).collect());
                // One queued pack is one shared unit; cross-pack lookahead belongs to the scheduler.
                let _spans = ClearTapSpans(&self.tap_spans);
                run_prefill_units(&mut hooks, &[unit], 1)?;
                Ok(hooks.cur[0])
            };
            let cur = match self.spark_link(0) {
                Some(transport) => {
                    let mut link = transport.borrow_mut();
                    run(Some(link.exchange()?))?
                }
                _ => run(None)?,
            };
            for w in &work { w.table_view.set(None); }
            self.last_streams.set((false, cur)); self.last_stream_offset.set(0);
            if let Some(terminal) = &w.terminal_streams {
                // SAFETY: packed rows fit the existing terminal span and share its producer stream.
                unsafe { crate::shared::memory::device::copy_device_ordered(self.library, terminal.buffer,
                    w.streams[cur].buffer, tokens.len() * HC * self.cfg.hidden * 2, self.execution_stream())?; }
                w.terminal_valid.set(true);
            }
            for s in sequences.iter_mut() { s.placement.len += s.tokens.len(); s.placement.state_len = s.placement.len; }
            let result = crate::shared::prefill_packing::finish_members(sequences.len(), |i| {
                let s = &segments[i];
                w.row_offset.set(s.first); w.position.set(s.start);
                self.head(w, &w.streams[cur], s.rows, Scalar::I32(s.rows as i32), 1)?;
                Ok(self.device_logits(w, 1, false))
            }, on_logits);
            w.row_offset.set(0);
            let outcomes = result?;
            drop(work);
            drop(workspaces);
            if self.dflash.get().is_some() {
                super::dflash::prefill_packed(self, sequences, &segments)?;
            } else {
                super::speculate::prefill_packed(self, sequences, &segments, &views[0])?;
            }
            Ok(outcomes)
        })
    }

    pub fn mtp_prefill_rows(&self) -> usize {
        self.prefill_shape.map_or(self.prefill_rows, |shape| shape.unit_rows as usize)
    }

    pub fn prefill(&self, placement: &mut Qwen4Placement, tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        self.prefill_forced(placement, tokens, None, None, 1)
    }

    /// Appends each sequence's tokens (one for decode, several for a verify)
    /// at its length in one decode-shaped step; returns every row's logits.
    /// GDN and PLE state advance in place: a caller rejecting a suffix must replay.
    pub fn verify(&self, sequences: &mut [(&mut Qwen4Placement, &[u32])], on_layer: LayerHook<'_>)
        -> Result<Option<Vec<f32>>> {
        self.verify_step(sequences, on_layer, false, true)?.map(|logits| logits.to_host(self.library)).transpose()
    }

    /// [`Self::verify`] as a speculative step: the GDN and PLE state stay as
    /// they were and each row's replay inputs are recorded; [`Self::commit`]
    /// then applies each sequence's accepted rows (and the caller rewinds the
    /// placements with [`Self::rewind`]). K/V records past the accepted rows
    /// are overwritten when those positions come again.
    pub fn verify_spec(&self, sequences: &mut [(&mut Qwen4Placement, &[u32])], on_layer: LayerHook<'_>)
        -> Result<Option<Vec<f32>>> {
        self.verify_step(sequences, on_layer, true, true)?.map(|logits| logits.to_host(self.library)).transpose()
    }

    /// [`Self::verify`] (`spec`: [`Self::verify_spec`]) leaving every row's
    /// logits on the device, with the decode graph's greedy selection of them.
    pub fn verify_device(&self, sequences: &mut [(&mut Qwen4Placement, &[u32])], spec: bool)
        -> Result<Option<DeviceLogits>> {
        self.verify_step(sequences, None, spec, true)
    }

    /// Eager control arm of the graph oracles and probe scoring; never captures serving graphs.
    pub fn verify_device_ungraphed(&self, sequences: &mut [(&mut Qwen4Placement, &[u32])], spec: bool)
        -> Result<Option<DeviceLogits>> {
        self.verify_step(sequences, None, spec, false)
    }

    fn verify_step(&self, sequences: &mut [(&mut Qwen4Placement, &[u32])], on_layer: LayerHook<'_>,
        spec: bool, graphs: bool) -> Result<Option<DeviceLogits>> {
        self.last_verify.clear();
        if let Some(bms) = &self.bms { bms.require_idle()?; }
        let rows: usize = sequences.iter().map(|(_, t)| t.len()).sum();
        // A packed head callback cannot re-enter decode before the pack's MTP
        // has submitted its last read of the borrowed planes.
        drop(self.decode_workspace.try_borrow()?);
        ensure!(rows > 0 && rows <= self.decode_rows, "decode step of {rows} rows");
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect();
        let live_tokens = sequences.iter().map(|(p, t)| p.len + t.len()).max().unwrap_or(1);
        let allocated = |n, unit| crate::shared::context::decode_allocation_units(n, live_tokens, unit);
        let page_stride = allocated(sequences.iter().map(|(p, _)| p.pages.len()).max().unwrap_or(1), PAGE_ROWS)
            .next_power_of_two().max(QWEN_MIN_PAGE_STRIDE).min(self.pages);
        let pool_stride = allocated(sequences.iter().map(|(p, _)| p.pool_pages.len()).max().unwrap_or(1), UNIT_ROWS)
            .next_power_of_two().min(self.pool_pages);
        let mut tables = StepTables { decode: true, spec, page_stride, pool_stride, page_width: page_stride,
            ..Default::default() };
        for (placement, tokens) in sequences.iter_mut() {
            if placement.len == 0 {
                self.start(placement)?;
            }
            let first = tables.kv_slots.len() as i32;
            self.rows(placement, tokens, first, &mut tables)?;
            for _ in 0..tokens.len() {
                extend_padded(&mut tables.page_table, &placement.pages, page_stride);
                extend_padded(&mut tables.pool_table, &placement.pool_pages, pool_stride);
            }
        }
        tables.pool_width = tables.pool_width.next_power_of_two().min(pool_stride);
        let media = if sequences.iter().any(|(p, t)| p.media.as_ref()
            .is_some_and(|media| media.needed(p.len, p.len + t.len()).next().is_some())) {
            let media_rows: Vec<_> = sequences.iter().map(|(p, t)| (&**p, p.len, t.len())).collect();
            embedding_media(&media_rows)?
        } else { Default::default() };
        if self.bucketed && self.use_graphs && graphs && self.graph_capture.get() && on_layer.is_none() && media.indices.is_empty() {
            tables.pad_decode(cuteafd_loader_qwen4::families::qwen4::decode_graph_bucket(rows, self.decode_rows)?)?;
        }
        let tables = Arc::new(tables);
        let logits = self.step(&tables, &tokens, rows, on_layer, None, &media, graphs)?;
        self.last_verify.completed(rows, &tables);
        for (placement, tokens) in sequences.iter_mut() {
            placement.len += tokens.len();
            if !spec {
                placement.state_len = placement.len;
            }
        }
        Ok(logits)
    }

    /// Applies each sequence's accepted rows of the last speculative step to
    /// the GDN and PLE state and the index tails: `(state slot, first step row, accepted rows)`.
    pub fn commit(&self, accepted: &[(i32, usize, usize)]) -> Result<()> {
        if let Some(bms) = &self.bms { bms.require_idle()?; }
        let n = accepted.len();
        if n == 0 {
            return Ok(());
        }
        ensure!(n <= self.decode_rows, "commit of {n} sequences");
        let mut table = vec![0i32; 3 * n];
        for (i, &(slot, first, keep)) in accepted.iter().enumerate() {
            ensure!(first + keep <= self.decode_rows && usize::try_from(slot).is_ok_and(|s| s < self.slots),
                "commit of rows {first}+{keep} in slot {slot}");
            (table[i], table[n + i], table[2 * n + i]) = (slot, i32::try_from(first)?, i32::try_from(keep)?);
        }
        // Each bank uploads its commit table in order on its own stream (GdnBank::commit),
        // behind that owner's verify work and the previous commit's readers.
        let i32s = |v: usize| -> Result<Scalar> { Ok(Scalar::I32(i32::try_from(v)?)) };
        for (bank, tails) in self.gdn_banks.iter().zip(&self.index_tails) {
            bank.device.run(|| {
                bank.commit(&table, n)?;
                let Some(tails) = tails else { return Ok(()) };
                let [tail, records] = tails.pools()?;
                let program = bank.programs.program(index_commit(self.decode_rows).name(self.cfg.architecture),
                    &["tails", "replay", "tables"])?;
                // SAFETY: the tails, their records and the uploaded commit table belong to this owner.
                unsafe { program.launch(&[tail, records, bank.commit_tables.buffer.ptr],
                    &[i32s(n)?, i32s(tails.layout.layers)?, i32s(tails.layout.slots)?], bank.stream) }
            })?;
        }
        if let (Some(state), Some(replay)) = (&self.ple_state, &self.ple_replay) {
            let bank = self.gdn_banks.iter().find(|bank| bank.device.id == state.device.id)
                .context("Qwen PLE commit owner")?;
            let ple_commit = if self.decode_rows <= DECODE_ROWS { FixedProgram::PleCommit } else { FixedProgram::PleCommit128 };
            bank.device.run(|| {
                let program = bank.programs.program(ple_commit.name(self.cfg.architecture), &["conv_state", "replay", "tables"])?;
                // SAFETY: PLE pools and this bank's uploaded commit table belong to the same owner.
                unsafe { program.launch(&[state.buffer.ptr, replay.buffer.ptr, bank.commit_tables.buffer.ptr],
                    &[i32s(n)?], bank.stream) }
            })?;
        }
        Ok(())
    }

    /// After a speculative step: `placement` keeps the `kept` tokens it verified
    /// from `start`, whose n-gram history was `history` before the step. The caller commits
    /// the kept rows to the state ([`Self::commit`]) with this rewind.
    pub fn rewind(&self, placement: &mut Qwen4Placement, start: usize, history: NgramHistory, kept: &[u32])
        -> Result<()> {
        if let Some(bms) = &self.bms { bms.require_idle()?; }
        placement.len = start + kept.len();
        placement.state_len = placement.len;
        placement.history = history;
        if let Some(ple) = &self.ple {
            ple.hasher.hash(&mut placement.history, kept, &mut Vec::new())?;
        }
        Ok(())
    }

    pub fn last_target_decode(&self) -> bool {
        self.last_streams.get().0
    }

    /// Copies target stream rows of the last step (`decode`: the decode
    /// workspace, else the prefill one) into the MTP stash: `(state slot,
    /// first step row, rows, first stash row)` per sequence.
    pub fn mtp_stash(&self, decode: bool, rows: &[(i32, usize, usize, usize)]) -> Result<()> {
        self.require_mtp_owner0("mtp_stash")?;
        let pending = self.mtp_pending.as_ref().context("MTP is not loaded")?;
        let (last_decode, cur) = self.last_streams.get();
        ensure!(last_decode == decode, "the stash reads the last step's workspace");
        let workspace = if decode { self.decode_workspace.borrow() } else { self.workspace.borrow() };
        let w = workspace.as_ref().context("no step ran")?;
        let row = HC * self.cfg.hidden * 2;
        for &(slot, first, count, at) in rows {
            let slot = usize::try_from(slot)?;
            ensure!(slot < self.slots && at + count <= MTP_PENDING_ROWS && first + count <= if decode { w.rows } else { self.prefill_rows },
                "MTP stash of rows {first}+{count} at {at}");
            if count == 0 {
                continue;
            }
            let dst = Self::region(pending, (slot * MTP_PENDING_ROWS + at) * row, count * row);
            let source = if !decode && w.terminal_valid.get() {
                w.terminal_streams.as_ref().context("missing terminal target rows")?
            } else { &w.streams[cur] };
            let src = Self::region(source, first * row, count * row);
            // SAFETY: both regions lie inside live buffers; the stream orders the copy.
            unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, count * row, self.execution_stream())? };
        }
        Ok(())
    }

    /// One MTP step over `groups` (each sequence's rows contiguous) in the
    /// decode workspace (`decode`, at most 64 rows) or the prefill one,
    /// embedding `tokens`. Rows read their streams from `source`; the output
    /// streams stay in the workspace for a following [`MtpSource::Chain`]
    /// step. With `heads` (step rows), each head row's greedy draft is
    /// returned (token, logit; and with `logits` the head rows' FP32 logits)
    /// or deferred on the device, per `out`. Deferred and head-less steps
    /// queue without a host wait while the staging lasts.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn mtp_step(&self, decode: bool, groups: &[MtpGroup<'_>], source: MtpSource, heads: &[usize],
        tokens: MtpTokens<'_>, output: MtpOut) -> Result<(Vec<(u32, f32)>, Option<Vec<f32>>)> {
        self.mtp_step_with_tables(decode, groups, source, heads, tokens, output, None)
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn mtp_step_with_tables(&self, decode: bool, groups: &[MtpGroup<'_>], source: MtpSource,
        heads: &[usize], tokens: MtpTokens<'_>, output: MtpOut, packed: Option<AttentionTables>)
        -> Result<(Vec<(u32, f32)>, Option<Vec<f32>>)> {
        self.require_mtp_owner0("mtp_step")?;
        if packed.is_some() {
            ensure!(!decode && self.gdn_banks.len() == 1 && self.execution_stream() == self.gdn_banks[0].stream
                && self.decode_workspace.try_borrow().is_err(), "Qwen MTP requires the packed decode-table lease");
        } else if decode {
            drop(self.decode_workspace.try_borrow()?);
        }
        let mtp = self.weights.mtp.as_ref().context("MTP is not loaded (--mtp)")?;
        let (kv, blocks, tails) = self.mtp_kv.as_ref().context("MTP pools")?;
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        let t: usize = groups.iter().map(|g| g.rows.len()).sum();
        let capacity = if decode { self.decode_rows } else { self.mtp_prefill_rows() };
        let token_rows = match tokens { MtpTokens::Host(t) => t.len(), MtpTokens::Drafts { index, .. } => index.len() };
        ensure!(t > 0 && t <= capacity && heads.len() <= t && token_rows == t, "MTP step of {t} rows");
        let mut tables = StepTables { decode, ..Default::default() };
        let mut hidden_rows = Vec::with_capacity(t);
        if decode {
            let live_tokens = groups.iter().flat_map(|g| g.rows.iter().map(|row| row.position + 1))
                .max().unwrap_or(1);
            let stride = |n: usize, unit: usize, total: usize|
                crate::shared::context::decode_allocation_units(n, live_tokens, unit).next_power_of_two().min(total);
            tables.page_stride = stride(groups.iter().map(|g| g.placement.pages.len()).max().unwrap_or(1),
                PAGE_ROWS, self.pages);
            tables.pool_stride = stride(groups.iter().map(|g| g.placement.pool_pages.len()).max().unwrap_or(1),
                UNIT_ROWS, self.pool_pages);
            tables.page_width = tables.page_stride;
        } else {
            ensure!(groups.len() == 1, "a prefill-shaped MTP step takes one sequence");
            if packed.is_none() {
                tables.page_table = groups[0].placement.pages.clone();
                tables.pool_table = groups[0].placement.pool_pages.clone();
            }
            tables.page_width = groups[0].placement.pages.len();
        }
        for group in groups {
            let first = tables.kv_slots.len() as i32;
            let placement = group.placement;
            for row in &group.rows {
                let position = row.position;
                ensure!(position < self.max_context, "MTP position {position} past the context");
                tables.positions.push(position as i64);
                tables.rope_positions.push(placement.rope.at(position)?);
                tables.block_rope_positions.push(placement.rope.at(position - position % BLOCK)?);
                tables.kv_slots.push(placement.record(position)?);
                tables.pool_slots.push(placement.pool_slot(position)?);
                tables.slots.push(placement.slot);
                tables.seq_first.push(first);
                tables.cache_lengths.push(((position + 1) / BLOCK) as i32);
                tables.long |= position + 1 > self.cfg.dense_context();
                tables.pool_width = tables.pool_width.max((position + 1).div_ceil(POOL_PAGE_TOKENS));
                hidden_rows.push(match source {
                    MtpSource::Pending => i32::try_from(usize::try_from(placement.slot)? * MTP_PENDING_ROWS)?
                        + row.source,
                    _ => row.source,
                });
                if decode {
                    extend_padded(&mut tables.page_table, &placement.pages, tables.page_stride);
                    extend_padded(&mut tables.pool_table, &placement.pool_pages, tables.pool_stride);
                }
            }
        }
        if decode {
            tables.pool_width = tables.pool_width.next_power_of_two().min(tables.pool_stride);
        }
        let separate = !decode && self.prefill_shape.is_some();
        let slot = if decode { &self.decode_workspace } else if separate { &self.mtp_prefill_workspace } else { &self.workspace };
        if slot.borrow().is_none() {
            *slot.borrow_mut() = Some(if separate {
                self.workspace_mtp_prefill(capacity)?
            } else {
                self.workspace(capacity, decode, if decode { self.decode_rows } else { 1 })?
            });
        }
        let workspace = slot.borrow();
        let w = workspace.as_ref().context("workspace")?;
        ensure!(heads.len() <= w.logit_rows, "{} MTP head rows exceed the workspace's {}", heads.len(), w.logit_rows);
        // Source streams, and the buffer the feedback writes (never the source).
        let (src, dst) = match source {
            MtpSource::Pending => (self.mtp_pending.as_ref().context("MTP stash")?.buffer.ptr, 0),
            MtpSource::Buffer(ptr) => (ptr, 0),
            MtpSource::Chain => {
                let (d, cur) = self.mtp_streams.get();
                ensure!(d == decode, "an MTP chain step follows an MTP step in the same workspace");
                (w.live(&w.streams[cur], HC * self.cfg.hidden * 2), cur ^ 1)
            }
            MtpSource::Target => {
                let (d, cur) = self.last_streams.get();
                ensure!(d == decode, "the MTP reads the last target step of the same workspace");
                if separate {
                    let target = self.workspace.borrow();
                    let target = target.as_ref().context("no target prefill ran")?;
                    let source = if target.terminal_valid.get() {
                        target.terminal_streams.as_ref().context("missing terminal target rows")?
                    } else { &target.streams[cur] };
                    (source.buffer.ptr, 0)
                } else { (w.streams[cur].buffer.ptr, cur ^ 1) }
            }
        };
        self.stage_table(w, &w.positions, &tables.positions)?;
        self.stage_table(w, &w.rope_positions, &tables.rope_positions)?;
        self.stage_table(w, &w.block_rope_positions, &tables.block_rope_positions)?;
        self.stage_table(w, &w.kv_slots, &tables.kv_slots)?;
        self.stage_table(w, &w.slots, &tables.slots)?;
        self.stage_table(w, &w.seq_first, &tables.seq_first)?;
        self.stage_table(w, &w.pool_slots, &tables.pool_slots)?;
        if !decode { self.stage_table(w, &w.index_metadata, &tables.cache_lengths)?; }
        let patched_tables = self.check_elastic_page_tables(&tables.page_table, &tables.pool_table, decode)?;
        let (page_table_slice, pool_table_slice) = match &patched_tables {
            Some((p, q)) => (p.as_slice(), q.as_slice()),
            None => (tables.page_table.as_slice(), tables.pool_table.as_slice()),
        };
        self.stage_table(w, &w.page_table, page_table_slice)?;
        self.stage_table(w, &w.pool_table, pool_table_slice)?;
        self.stage_bms_slots(self.active_owner.get(), &tables, None)?;
        self.stage_table(w, &w.hidden_rows, &hidden_rows)?;
        match tokens {
            MtpTokens::Host(tokens) => self.stage_embedding(w, tokens, 1, &w.x, false)?,
            MtpTokens::Drafts { step, index } => {
                ensure!(step < MTP_DEFERRED_STEPS && index.iter().all(|&i| (i as usize) < self.decode_rows),
                    "MTP chain step reads draft step {step}");
                self.stage_table(w, &w.ids, index)?;
                let drafts = Self::region(self.mtp_drafts_buffer()?, step * self.decode_rows * 4, self.decode_rows * 4);
                // SAFETY: the drafts of `step` and the staged indices are ordered on this
                // stream before the gather; `x` holds t rows.
                unsafe { self.embedding.embed_device_ids(drafts, Some((w.ids.buffer.ptr.cast_const(), index)), t, 1,
                    None, w.live_buffer(&w.x, self.cfg.hidden * 2), self.execution_stream())? };
            }
        }
        if matches!(tokens, MtpTokens::Host(_)) && groups.iter().any(|group| group.placement.media.as_ref()
            .is_some_and(|media| group.rows.iter().any(|row| media.needed(row.position + 1, row.position + 2).next().is_some()))) {
            let media = mtp_embedding_media(groups)?;
            self.inject_media(w, &media, &tables.seq_first, &w.x, t, 1)?;
        }
        let rows = Scalar::I32(t as i32);
        let cap = if decode { self.decode_cap() } else { "m4096" };
        let embed = w.live(&w.x, h * 2);
        let streams = w.live(&w.streams[dst], HC * h * 2);
        let delta = w.live(&w.delta, h * 2);
        let inject = w.live(&w.inject, HC * 2);
        match &mtp.feedback {
            MtpFeedback::Fused([hidden, embedding]) => {
                self.run(FixedProgram::Feedback.name(self.cfg.architecture), &[("hidden", src),
                    ("hidden_rows", w.hidden_rows.buffer.ptr), ("embed", embed), ("norm_hidden", mtp.norm_hidden.buffer.ptr),
                    ("norm_embed", mtp.norm_embed.buffer.ptr), ("fc_hidden", hidden.buffer.ptr),
                    ("fc_embed", embedding.buffer.ptr), ("streams", streams), ("delta", delta), ("inject", inject),
                    ("scratch", w.scratch.buffer.ptr)], &[rows])?;
            }
            MtpFeedback::Split(pair) => {
                // Reuse the two BF16 planes already charged for fused feedback.
                // Both FCs finish reading them before post_pre reuses the scratch.
                let row = h * 2;
                let offset = (t * HC * row).next_multiple_of(256);
                ensure!(offset + t * row <= w.scratch.buffer.bytes, "MTP normalization exceeds feedback scratch");
                let normed_hidden = w.scratch.buffer.ptr;
                let normed_embed = Self::region(&w.scratch, offset, t * row).ptr;
                self.run("qwen4moe_mtp_norm", &[("hidden", src), ("hidden_rows", w.hidden_rows.buffer.ptr),
                    ("embed", embed), ("norm_hidden", mtp.norm_hidden.buffer.ptr), ("norm_embed", mtp.norm_embed.buffer.ptr),
                    ("normed_hidden", normed_hidden), ("normed_embed", normed_embed), ("inject", inject)], &[rows])?;
                self.compact_feedback(w, pair, [normed_hidden, normed_embed], [streams, delta], t)?;
            }
        }
        // The embedding branch joins every stream (unit injection), then the attention site.
        self.post_pre(w, dst, &mtp.layer, "attn", rows)?;
        let pages = packed.unwrap_or_else(|| w.attention_tables([0; 2], tables.page_width));
        // Chained drafts run ahead of the canonical rows, so they advance a copy of the tails that
        // the chain's first step takes.
        let chained = matches!(source, MtpSource::Chain);
        if chained && !self.mtp_chained.get() {
            let pool = tails.tails.buffer;
            let (from, to) = (tails.layout.layer(pool, MTP_TAIL)?, tails.layout.layer(pool, MTP_DRAFT_TAIL)?);
            // SAFETY: disjoint layers of the live tail pool, ordered behind the canonical step.
            unsafe { crate::shared::memory::device::copy_device_ordered(self.library, to, from, from.bytes, self.execution_stream())?; }
        }
        self.mtp_chained.set(chained);
        let tails = tails.operands(if chained { MTP_DRAFT_TAIL } else { MTP_TAIL }, false)?;
        self.attend(w, None, &mtp.layer, kv.buffer.ptr, tails, blocks.buffer.ptr, rows, cap, &tables, pages, None)?;
        self.post_pre(w, dst ^ 1, &mtp.layer, "mlp", rows)?;
        self.moe(w, self.cfg.layers, &mtp.layer, t, rows, decode)?;
        let mut out = dst;
        self.post(w, &mut out, rows)?;
        self.mtp_streams.set((decode, out));
        if heads.is_empty() {
            return Ok((Vec::new(), None));
        }
        let [norm, down, up] = &mtp.mixer;
        self.run(FixedProgram::Head.name(self.cfg.architecture), &[("streams", w.live(&w.streams[out], HC * self.cfg.hidden * 2)), ("norm", norm.buffer.ptr),
            ("w_down", down.buffer.ptr), ("w_up", up.buffer.ptr), ("out", w.live(&w.x, self.cfg.hidden * 2)),
            ("scratch", w.scratch.buffer.ptr)], &[rows])?;
        // The head rows, gathered contiguously into `delta`.
        let row = h * 2;
        for (i, &r) in heads.iter().enumerate() {
            ensure!(r < t, "MTP head row {r} of {t}");
            // SAFETY: row r of `x` and row i of `delta` lie inside [t, H] buffers.
            unsafe {
                crate::shared::memory::device::copy_device_ordered(self.library, Self::region(&w.delta, i * row, row), Self::region(&w.x, r * row, row),
                    row, self.execution_stream())?;
            }
        }
        let n = heads.len();
        ensure!(n <= self.decode_rows, "{n} MTP head rows");
        // The target's head (one representation shared with the drafts).
        self.logits(w, w.live(&w.delta, self.cfg.hidden * 2), n)?;
        // SAFETY: the logits and the argmax outputs are live buffers of these shapes.
        unsafe {
            self.library.cuda_logits_argmax_checked_f32_async(
                cuteafd_ffi::CuteafdDeviceBuffer { bytes: n * vocab * 4, ..w.logits.buffer },
                Self::region(&w.argmax, 0, n * 4), Self::region(&w.argmax, n * 4, n * 4), n, vocab, self.execution_stream())?;
        }
        let logits = match output {
            MtpOut::Defer { step } => {
                ensure!(step < MTP_DEFERRED_STEPS, "deferred MTP step {step}");
                let at = Self::region(self.mtp_drafts_buffer()?, step * self.decode_rows * 4, n * 4);
                // SAFETY: both regions are live; the stream orders the copy after the argmax.
                unsafe { crate::shared::memory::device::copy_device_ordered(self.library, at, Self::region(&w.argmax, 0, n * 4), n * 4, self.execution_stream())? };
                return Ok((Vec::new(), None));
            }
            MtpOut::Download { logits } => logits,
        };
        let best = self.download(&w.argmax, n * 8)?;
        let word = |i: usize| u32::from_le_bytes(best[i * 4..i * 4 + 4].try_into().unwrap());
        let drafts = (0..n).map(|i| (word(i), f32::from_bits(word(n + i)))).collect();
        let logits = if logits { Some(self.download_logits(w, n)?) } else { None };
        Ok((drafts, logits))
    }

    /// The deferred drafts of a cycle's steps: `counts[s]` drafts of step `s`
    /// (synchronizes).
    pub fn mtp_drafts(&self, counts: &[usize]) -> Result<Vec<Vec<u32>>> {
        self.require_mtp_owner0("mtp_drafts")?;
        ensure!(counts.len() <= MTP_DEFERRED_STEPS && counts.iter().all(|&n| n <= self.decode_rows), "deferred drafts");
        let bytes = self.download(self.mtp_drafts_buffer()?, counts.len() * self.decode_rows * 4)?;
        Ok(counts.iter().enumerate().map(|(s, &n)| (0..n).map(|i| {
            let at = (s * self.decode_rows + i) * 4;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
        }).collect()).collect())
    }

    /// The last MTP step's output streams (BF16 [rows, 4, H]).
    pub fn mtp_output(&self, rows: usize) -> Result<Vec<u8>> {
        self.require_mtp_owner0("mtp_output")?;
        let (decode, cur) = self.mtp_streams.get();
        let workspace = if decode { self.decode_workspace.borrow() }
            else if self.prefill_shape.is_some() { self.mtp_prefill_workspace.borrow() } else { self.workspace.borrow() };
        let w = workspace.as_ref().context("no MTP step ran")?;
        self.download(&w.streams[cur], rows * HC * self.cfg.hidden * 2)
    }

    fn inject_media(&self, w: &Workspace<'_>, media: &cuteafd_engine::media::MediaChunk,
        seq_first: &[i32], out: &Dev<'_>, rows: usize, copies: usize) -> Result<()> {
        if media.indices.is_empty() { return Ok(()); }
        // Scratch is consumed before norm/feedback; injection drains before the
        // reused sequence table is restored. Graph storage stays unchanged.
        self.library.embedding_injection()?.inject_host(&media.features, &media.indices,
            w.live_buffer(&w.delta, self.cfg.hidden * 2), w.seq_first.buffer, w.live_buffer(out, copies * self.cfg.hidden * 2), rows, self.cfg.hidden, copies, self.execution_stream())?;
        self.put(&w.seq_first, seq_first)
    }



    fn step(&self, tables: &Arc<StepTables>, tokens: &[u32], logit_rows: usize, on_layer: LayerHook<'_>,
        forced: CheckedForced<'_>, media: &cuteafd_engine::media::MediaChunk, graphs: bool) -> Result<Option<DeviceLogits>> {
        if let Some(bms) = &self.bms { bms.require_idle()?; }
        crate::shared::experts::rtx::pair::submit_recoverable(|| self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(), |_| {
            self.step_body(tables, tokens, logit_rows, on_layer, forced, media, graphs, None)
        })
    }

    /// Prepared direct chunks run this body under the enclosing producer guard;
    /// decode and non-BMS step callers retain their own submission guard above.
    fn step_body(&self, tables: &Arc<StepTables>, tokens: &[u32], logit_rows: usize, on_layer: LayerHook<'_>,
        forced: CheckedForced<'_>, media: &cuteafd_engine::media::MediaChunk, graphs: bool,
        visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<Option<DeviceLogits>> {
        if !tables.decode && self.bms.is_some() {
            ensure!(visit.is_some(), "Qwen prepared direct step lacks member");
        }
        self.begin_graph_cycle()?;
        let output = self.step_inner(tables, tokens, logit_rows, on_layer, forced, media, graphs, visit)?;
        self.graph_completed()?;
        Ok(output)
    }

    fn step_inner(&self, tables: &Arc<StepTables>, tokens: &[u32], logit_rows: usize, mut on_layer: LayerHook<'_>,
        forced: CheckedForced<'_>, media: &cuteafd_engine::media::MediaChunk, graphs: bool, visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<Option<DeviceLogits>> {
        self.last_stream_offset.set(0);
        self.graph_cycle(tables);
        if let Some(w) = self.workspace.borrow().as_ref() {
            w.row_offset.set(0); w.logit_offset.set(0); w.units.set(false);
            w.terminal_valid.set(false);
        }
        ensure!(self.gdn_banks.len() == 1 || self.hops.is_some() || self.half.is_some(),
            "Qwen dual owner execution needs TP2 exchange and owner graph admission");
        if self.gdn_banks.len() == 2 {
            return self.step_placed(tables, tokens, logit_rows, on_layer, forced, media, graphs, visit);
        }
        let (h, t) = (self.cfg.hidden, tables.header.map_or(tables.kv_slots.len(), |h| h.live_rows as usize));
        let (slot, capacity) = if tables.decode { (&self.decode_workspace, self.decode_rows) } else { (&self.workspace, self.prefill_rows) };
        if slot.borrow().as_ref().is_some_and(|w| w.logit_rows < logit_rows || w.rows < capacity) {
            self.allow_workspace_creation()?;
            *slot.borrow_mut() = None;
        }
        if slot.borrow().is_none() {
            let rows = if tables.decode { self.decode_rows } else { logit_rows.max(1) };
            *slot.borrow_mut() = Some(self.workspace(capacity, tables.decode, rows)?);
        }
        let workspace = slot.borrow();
        let w = workspace.as_ref().context("workspace")?;
        w.position.set(tables.positions.first().copied().unwrap_or(0) as usize);
        ensure!(tokens.len() == t && logit_rows <= t, "invalid Qwen step rows");
        tables.check_workspace_rows(w.rows)?;
        self.stage_step_tables_with_bms(w, tables, visit.map(|v| (&v.active.unit, v.active.call_end)))?;
        if let Some(mapped) = self.ple.as_ref().map(|p| p.mapped()) {
            // Gather real PLE rows while the layers before its consumer are queued.
            drop(self.ple_pending.borrow_mut().take());
            *self.ple_pending.borrow_mut() = Some(mapped.begin(Arc::clone(tables) as Arc<dyn crate::shared::mapped_table::RowSource>, tables.decode)?);
        }
        // Streams start as four copies of the embedding.
        let row = h * 2;
        let graphed = graphs && self.use_graphs && self.graph_capture.get() && tables.decode
            && on_layer.is_none() && forced.is_none() && media.indices.is_empty();
        self.stage_embedding(w, tokens, HC, &w.streams[0], graphed && tables.header.is_none())?;
        self.inject_media(w, media, &tables.seq_first, &w.streams[0], t, HC)?;
        let rows = Scalar::I32(t as i32);
        let online_token = if tables.decode {
            // SAFETY: `self.execution_stream()` is GPU 0's live decode stream; `end_online_expert_step`
            // runs on the same stream before returning, and any error drains/terminates the engine
            // immediately so no unfinished epoch or ring slot can leak across steps.
            match unsafe { self.begin_online_expert_step(self.execution_stream()) } {
                Ok(token) => token,
                Err(err) => {
                    self.shutdown_submission()?;
                    return Err(err);
                }
            }
        } else {
            None
        };
        let step_result = if graphed {
            self.decode_graphed(w, tables, t, rows, logit_rows)
        } else {
            let cap = if tables.decode { self.decode_cap() } else { "m4096" };
            let layers = &self.weights.layers;
            let mut cur = 0usize;
            let spec = tables.spec;
            (|| -> Result<Option<DeviceLogits>> {
                if self.cfg.ple_layers.contains(&0) {
                    self.finish_ple(w)?;
                }
                self.enter(w, &mut cur, None, &layers[0], 0, rows, spec)?;
                for (index, layer) in layers.iter().enumerate() {
                    match layer.attention {
                        Qwen4Attention::Gdn => self.gdn(w, index, layer, rows, cap, spec)?,
                        Qwen4Attention::Full => self.full(w, index, layer, rows, cap, tables, visit)?,
                    }
                    // Attention back into the streams, then the MLP site's input.
                    self.post_pre(w, cur, layer, "mlp", rows)?;
                    cur ^= 1;
                    self.moe(w, index, layer, t, rows, tables.decode)?;
                    let forced_rows = forced.map(|f| f(index)).transpose()?.flatten();
                    match layers.get(index + 1) {
                        Some(next) => {
                            let has_ple = self.cfg.ple_layers.contains(&(index + 1));
                            if has_ple || on_layer.is_some() || forced_rows.is_some() {
                                // Materialize this layer's output first (PLE and hooks see it).
                                self.post(w, &mut cur, rows)?;
                                if let Some(on_layer) = on_layer.as_mut() {
                                    on_layer(index, &self.download(&w.streams[cur], t * HC * row)?)?;
                                }
                                if let Some(rows_forced) = forced_rows {
                                    ensure!(rows_forced.len() == t * HC * row, "teacher-forced streams of the wrong size");
                                    self.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows_forced.len(),
                                        ..w.streams[cur].buffer }, &rows_forced)?;
                                }
                                if has_ple {
                                    self.finish_ple(w)?;
                                }
                                self.enter(w, &mut cur, None, next, index + 1, rows, spec)?;
                            } else {
                                self.enter(w, &mut cur, Some(()), next, index + 1, rows, spec)?;
                            }
                        }
                        None => {
                            self.post(w, &mut cur, rows)?;
                            if let Some(on_layer) = on_layer.as_mut() {
                                on_layer(index, &self.download(&w.streams[cur], t * HC * row)?)?;
                            }
                        }
                    }
                    crate::shared::console::layer_mark(index);
                }
                self.last_streams.set((tables.decode, cur));
                if layers.len() < self.cfg.layers {
                    self.drain_partial_step()?;
                    return Ok(None);
                }
                if logit_rows > 0 {
                    self.head(w, &w.streams[cur], t, rows, logit_rows)?;
                }
                Ok(Some(self.device_logits(w, logit_rows, false)))
            })()
        };
        match step_result {
            Ok(output) => {
                // SAFETY: paired with `begin_online_expert_step` on the same live stream;
                // terminate/drain immediately on error so no ring slot leaks.
                if let Err(err) = unsafe { self.end_online_expert_step(online_token, self.execution_stream()) } {
                    self.shutdown_submission()?;
                    return Err(err);
                }
                Ok(output)
            }
            Err(err) => {
                if online_token.is_some() {
                    self.shutdown_submission()?;
                }
                Err(err)
            }
        }
    }

    fn stage_step_tables(&self, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        self.stage_step_tables_with_bms(w, tables, None)
    }

    fn stage_step_tables_with_bms(
        &self,
        w: &Workspace<'_>,
        tables: &StepTables,
        bms_prefill: Option<(&std::ops::Range<usize>, usize)>,
    ) -> Result<()> {
        let mut planes: Vec<(cuteafd_ffi::CuteafdDeviceBuffer, &[u8])> = vec![
            (w.positions.buffer, bytes_of(&tables.positions)),
            (w.rope_positions.buffer, bytes_of(&tables.rope_positions)),
            (w.block_rope_positions.buffer, bytes_of(&tables.block_rope_positions)),
            (w.kv_slots.buffer, bytes_of(&tables.kv_slots)),
            (w.slots.buffer, bytes_of(&tables.slots)),
            (w.seq_first.buffer, bytes_of(&tables.seq_first)),
            (w.pool_slots.buffer, bytes_of(&tables.pool_slots)),
        ];
        if let Some(header) = &tables.header {
            // Index top-k derives lengths from positions. In a decode workspace its
            // otherwise unused cache-length plane can hold the stream-ordered header.
            planes.push((w.index_metadata.buffer, &header.as_bytes()[..]));
        } else if !tables.decode {
            planes.push((w.index_metadata.buffer, bytes_of(&tables.cache_lengths)));
        }
        let patched_tables = self.check_elastic_page_tables(&tables.page_table, &tables.pool_table, tables.decode)?;
        let (page_table_slice, pool_table_slice) = match &patched_tables {
            Some((p, q)) => (p.as_slice(), q.as_slice()),
            None => (tables.page_table.as_slice(), tables.pool_table.as_slice()),
        };
        planes.push((w.page_table.buffer, bytes_of(page_table_slice)));
        planes.push((w.pool_table.buffer, bytes_of(pool_table_slice)));
        if self.ple.as_ref().map(|p| p.mapped()).is_none() {
            planes.push((w.ple_ids.buffer, bytes_of(&tables.ple_ids)));
        }
        // SAFETY: this workspace and all table readers share the execution
        // stream; the arena retains the immutable source range through its read.
        // Every plane is its own workspace allocation, so the batch's
        // destinations are disjoint as upload_batch requires.
        unsafe { w.staging.borrow_mut().upload_batch(&planes, self.execution_stream())? };
        self.stage_bms_slots(self.active_owner.get(), tables, bms_prefill)?;
        Ok(())
    }

    /// Unfused ownership transitions: post on the old owner, hop, then pre on
    /// the new owner. Same-owner boundaries retain the fused post/pre path.
    #[allow(clippy::too_many_arguments)]
    fn step_placed(&self, tables: &Arc<StepTables>, tokens: &[u32], logit_rows: usize, mut on_layer: LayerHook<'_>,
        forced: CheckedForced<'_>, media: &cuteafd_engine::media::MediaChunk, graphs: bool, visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<Option<DeviceLogits>> {
        let graphed = graphs && self.use_graphs && self.graph_capture.get() && tables.decode
            && on_layer.is_none() && forced.is_none() && media.indices.is_empty();
        let (t, h) = (tables.header.map_or(tables.kv_slots.len(), |h| h.live_rows as usize), self.cfg.hidden);
        ensure!(tokens.len() == t && logit_rows <= t, "invalid Qwen owner step rows");
        let capacity = if tables.decode { self.decode_rows } else { self.prefill_rows };
        for owner in 0..2 {
            self.on_owner(owner, || {
                let slot = self.workspace_slot(owner, tables.decode)?;
                if slot.borrow().as_ref().is_some_and(|w| w.logit_rows < logit_rows || w.rows < capacity) {
                    self.allow_workspace_creation()?;
                    self.drain_state()?;
                    *slot.borrow_mut() = None;
                }
                if slot.borrow().is_none() {
                    *slot.borrow_mut() = Some(self.workspace(capacity, tables.decode,
                        if tables.decode { self.decode_rows } else { logit_rows.max(1) })?);
                }
                let workspace = slot.borrow();
                let w = workspace.as_ref().context("Qwen owner workspace")?;
                tables.check_workspace_rows(w.rows)?;
                self.stage_step_tables_with_bms(w, tables, visit.map(|v| (&v.active.unit, v.active.call_end)))
            })?;
        }
        let root = self.workspace_slot(0, tables.decode)?.borrow();
        let peer = self.workspace_slot(1, tables.decode)?.borrow();
        let work = [root.as_ref().context("root workspace")?, peer.as_ref().context("peer workspace")?];
        if let Some(mapped) = self.ple.as_ref().map(|p| p.mapped()) {
            drop(self.ple_pending.borrow_mut().take());
            *self.ple_pending.borrow_mut() = Some(mapped.begin(Arc::clone(tables) as Arc<dyn crate::shared::mapped_table::RowSource>, tables.decode)?);
        }
        self.on_owner(0, || {
            // The head split sends the embedded rows to GPU 1 before its first graph.
            self.stage_embedding(work[0], tokens, HC, &work[0].streams[0], graphed && tables.header.is_none() && self.half.is_none())?;
            self.inject_media(work[0], media, &tables.seq_first, &work[0].streams[0], t, HC)
        })?;
        let rows = Scalar::I32(i32::try_from(t)?);
        let cap = if tables.decode { self.decode_cap() } else { "m4096" };
        if self.half.is_some() {
            let head = graphed && logit_rows == t && self.weights.layers.len() == self.cfg.layers;
            let live = tables.header.is_some();
            let cur = if self.has_sparks() {
                let mut link = self.spark_link(0).context("Qwen head split missing Spark link")?.borrow_mut();
                let exchange = link.exchange()?;
                self.heads_layers(work, tables, t, 0, graphed, head, on_layer, forced, Some(exchange), None)?
            } else {
                self.heads_layers(work, tables, t, 0, graphed, head, on_layer, forced, None, None)?
            };
            return self.on_owner(0, || {
                if !head { return self.placed_logits(work[0], tables.decode, cur, t, logit_rows); }
                self.last_streams.set((true, cur));
                if live {
                    self.head(work[0], &work[0].streams[cur], t, rows, t)?;
                    self.select_greedy(work[0], t)?;
                }
                Ok(Some(self.device_logits(work[0], logit_rows, true)))
            });
        }
        if graphed { return self.decode_placed(work, tables, t, rows, logit_rows); }
        let hops = self.hops.as_ref().context("Qwen dual residual hops")?;
        let mut cur = [0; 2];
        let layers = &self.weights.layers;
        self.on_owner(0, || {
            if self.cfg.ple_layers.contains(&0) { self.finish_ple(work[0])?; }
            self.enter(work[0], &mut cur[0], None, &layers[0], 0, rows, tables.spec)
        })?;
        for (index, layer) in layers.iter().enumerate() {
            let owner = self.state_map.layers[index].owner;
            let w = work[owner];
            self.on_owner(owner, || {
                match layer.attention {
                    Qwen4Attention::Gdn => self.gdn(w, index, layer, rows, cap, tables.spec)?,
                    Qwen4Attention::Full => self.full(w, index, layer, rows, cap, tables, visit)?,
                }
                self.post_pre(w, cur[owner], layer, "mlp", rows)?;
                cur[owner] ^= 1;
                self.moe(w, index, layer, t, rows, tables.decode)
            })?;
            let next = layers.get(index + 1);
            let next_owner = next.map(|_| self.state_map.layers[index + 1].owner);
            let forced_rows = forced.map(|force| force(index)).transpose()?.flatten();
            let materialize = next.is_none() || next_owner != Some(owner) || on_layer.is_some()
                || forced_rows.is_some() || self.cfg.ple_layers.contains(&(index + 1));
            self.on_owner(owner, || {
                if materialize {
                    self.post(w, &mut cur[owner], rows)?;
                    if let Some(hook) = on_layer.as_mut() { hook(index, &self.download(&w.streams[cur[owner]], t * HC * h * 2)?)?; }
                    if let Some(bytes) = forced_rows {
                        ensure!(bytes.len() == t * HC * h * 2, "invalid forced owner streams");
                        self.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer { bytes: bytes.len(),
                            ..w.streams[cur[owner]].buffer }, &bytes)?;
                    }
                }
                Ok(())
            })?;
            crate::shared::console::layer_mark(index);
            if let Some(next) = next {
                let next_owner = next_owner.context("Qwen next attention owner")?;
                if next_owner != owner {
                    let ticket = hops.send(0, 0, w.streams[cur[owner]].buffer.ptr, t)?;
                    let landed = hops.land(ticket)?;
                    self.on_owner(next_owner, || {
                        let dst = work[next_owner].streams[cur[next_owner]].buffer;
                        let src = cuteafd_ffi::CuteafdDeviceBuffer { ptr: landed, ..dst };
                        // SAFETY: hop wait precedes this same-owner copy into persistent streams.
                        unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, t * HC * h * 2, self.execution_stream()) }
                    })?;
                }
                self.on_owner(next_owner, || {
                    if self.cfg.ple_layers.contains(&(index + 1)) { self.finish_ple(work[next_owner])?; }
                    self.enter(work[next_owner], &mut cur[next_owner], (!materialize).then_some(()), next,
                        index + 1, rows, tables.spec)
                })?;
            }
        }
        let ticket = hops.send(1, 0, work[1].streams[cur[1]].buffer.ptr, t)?;
        let landed = hops.land(ticket)?;
        self.on_owner(0, || {
            let dst = work[0].streams[cur[0]].buffer;
            let src = cuteafd_ffi::CuteafdDeviceBuffer { ptr: landed, ..dst };
            // SAFETY: exit wait precedes the head/MTP owner-zero stream copy.
            unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, t * HC * h * 2, self.execution_stream())?; }
            self.placed_logits(work[0], tables.decode, cur[0], t, logit_rows)
        })
    }

    /// The end of an eager two-GPU step on the entry GPU: its final streams are in buffer `cur`.
    fn placed_logits(&self, w: &Workspace<'_>, decode: bool, cur: usize, t: usize, logit_rows: usize) -> Result<Option<DeviceLogits>> {
        self.last_streams.set((decode, cur));
        if self.weights.layers.len() < self.cfg.layers { self.drain_partial_step()?; return Ok(None); }
        if logit_rows > 0 {
            self.head(w, &w.streams[cur], t, Scalar::I32(i32::try_from(t)?), logit_rows)?;
        }
        Ok(Some(self.device_logits(w, logit_rows, false)))
    }

    fn decode_placed(&self, work: [&Workspace<'_>; 2], tables: &StepTables, t: usize,
        rows: Scalar, logit_rows: usize) -> Result<Option<DeviceLogits>> {
        let layers = &self.weights.layers;
        let n = layers.len();
        let hops = self.hops.as_ref().context("Qwen graph residual hops")?;
        let head = n == self.cfg.layers && logit_rows == t;
        let key = |segment| GraphKey::new(segment, t, layers.get(segment).map(|layer| layer.attention), tables);
        let mut cur = [0; 2];
        for (index, layer) in layers.iter().enumerate() {
            let owner = self.state_map.layers[index].owner;
            let w = work[owner];
            let boundary = index > 0 && self.state_map.layers[index - 1].owner != owner;
            if boundary {
                self.on_owner(0, || {
                    let mut c = cur[0];
                    self.post(work[0], &mut c, rows)
                })?;
                cur[0] ^= 1;
                let ticket = hops.send(0, 0, work[0].streams[cur[0]].buffer.ptr, t)?;
                let landed = hops.land(ticket)?;
                self.on_owner(1, || {
                    let dst = w.streams[cur[1]].buffer;
                    let src = cuteafd_ffi::CuteafdDeviceBuffer { ptr: landed, ..dst };
                    // SAFETY: cutover land orders this copy before owner-one attention graph.
                    unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, t * HC * self.cfg.hidden * 2, self.execution_stream()) }
                })?;
            }
            self.on_owner(owner, || {
                if self.cfg.ple_layers.contains(&index) { self.finish_ple(w)?; }
                let start = cur[owner];
                let layer_key = key(index);
                self.replay_layer(w, layer_key, || {
                    let rows = Scalar::I32(layer_key.rows as i32);
                    let mut c = start;
                    if index == 0 && !layer_key.live && self.embedding.device_gather() {
                        // SAFETY: staged token ids and persistent root streams cover this graph bucket.
                        unsafe { self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, HC,
                            std::ptr::null(), w.live(&w.streams[0], HC * self.cfg.hidden * 2), None, crate::shared::peer_split::RankDevice {
                                device: self.gdn_banks[self.active_owner.get()].device.id, stream: self.execution_stream() })?; }
                    }
                    if index == 0 || boundary {
                        self.enter(w, &mut c, None, layer, index, rows, tables.spec)?;
                    } else if self.cfg.ple_layers.contains(&index) {
                        self.post(w, &mut c, rows)?;
                        self.enter(w, &mut c, None, layer, index, rows, tables.spec)?;
                    } else {
                        self.enter(w, &mut c, Some(()), layer, index, rows, tables.spec)?;
                    }
                    match layer.attention {
                        Qwen4Attention::Gdn => self.gdn(w, index, layer, rows, self.decode_cap(), tables.spec)?,
                        Qwen4Attention::Full => self.full(w, index, layer, rows, self.decode_cap(), tables, None)?,
                    }
                    self.post_pre(w, c, layer, "mlp", rows)?;
                    // Routed experts run between segments (and outside capture).
                    Ok(())
                })?;
                if index == 0 || boundary { cur[owner] ^= 1; }
                self.moe_front(w, index, layer, t, rows)?;
                self.moe_experts(w, index, t, rows, true)?;
                Ok(())
            })?;
            crate::shared::console::layer_mark(index);
        }
        self.on_owner(1, || {
            let mut c = cur[1];
            self.post(work[1], &mut c, rows)
        })?;
        cur[1] ^= 1;
        let ticket = hops.send(1, 0, work[1].streams[cur[1]].buffer.ptr, t)?;
        let landed = hops.land(ticket)?;
        self.on_owner(0, || {
            let dst = work[0].streams[cur[0]].buffer;
            let src = cuteafd_ffi::CuteafdDeviceBuffer { ptr: landed, ..dst };
            // SAFETY: exit land precedes persistent root stream copy/head graph.
            unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, t * HC * self.cfg.hidden * 2, self.execution_stream())?; }
            if head && tables.header.is_none() {
                self.replay(key(n), || {
                    self.head(work[0], &work[0].streams[cur[0]], t, rows, t)?;
                    self.select_greedy(work[0], t)
                })?;
            }
            self.last_streams.set((true, cur[0]));
            if n < self.cfg.layers { self.drain_partial_step()?; return Ok(None); }
            if !head || tables.header.is_some() { self.head(work[0], &work[0].streams[cur[0]], t, rows, logit_rows)?; }
            if head && tables.header.is_some() { self.select_greedy(work[0], t)?; }
            Ok(Some(self.device_logits(work[0], logit_rows, head)))
        })
    }

    /// The stream mixer and lm_head over the last `logit_rows` rows, and with
    /// `greedy` the rows' greedy tokens into `select` (decode graphs).
    fn mix_head(&self, w: &Workspace<'_>, streams: &Dev<'_>, rows: Scalar) -> Result<()> {
        let [norm, down, up] = &self.weights.mixer;
        self.run(FixedProgram::Head.name(self.cfg.architecture), &[("streams", w.live(streams, HC * self.cfg.hidden * 2)), ("norm", norm.buffer.ptr),
            ("w_down", down.buffer.ptr), ("w_up", up.buffer.ptr), ("out", w.live(&w.x, self.cfg.hidden * 2)),
            ("scratch", w.scratch.buffer.ptr)], &[rows])
    }

    fn head(&self, w: &Workspace<'_>, streams: &Dev<'_>, t: usize, rows: Scalar, logit_rows: usize) -> Result<()> {
        self.mix_head(w, streams, rows)?;
        ensure!(logit_rows <= t, "{logit_rows} logits rows of a {t}-row step");
        let x = w.live(&w.x, self.cfg.hidden * 2).cast::<u8>()
            .wrapping_add((t - logit_rows) * self.cfg.hidden * 2).cast();
        self.logits(w, x, logit_rows)
    }

    fn record_head(&self, w: &Workspace<'_>, streams: &Dev<'_>, rows: usize, logit_rows: usize,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<()> {
        ensure!(logit_rows > 0 && logit_rows <= rows, "Qwen scoring head extent");
        self.mix_head(w, streams, Scalar::I32(i32::try_from(rows)?))?;
        // The ordinary prefill plane can be just one row. Consume each tile
        // before reuse without growing that admitted plane or changing unit cuts.
        w.logit_offset.set(0);
        for span in crate::shared::probe::head_spans(logit_rows, w.logit_rows.min(DECODE_ROWS))? {
            let x = w.live(&w.x, self.cfg.hidden * 2).cast::<u8>()
                .wrapping_add((rows - logit_rows + span.start) * self.cfg.hidden * 2).cast();
            self.logits(w, x, span.len())?;
            scoring.record(self.library, span.start, &self.device_logits(w, span.len(), false))?;
        }
        Ok(())
    }

    /// FP32 logits of `rows` BF16 head inputs at `x` (rows of `[*, H]`) into the
    /// workspace's logits rows, through the one resident LM head: the BF16 head
    /// GEMM, or the E4M3 `qwen4_head_fp8` in spans of 16 rows.
    fn logits(&self, w: &Workspace<'_>, x: *mut c_void, rows: usize) -> Result<()> {
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        ensure!(
            w.logit_offset.get().checked_add(rows).is_some_and(|end| end <= w.logit_rows),
            "{}+{} logits rows exceed the workspace's {}",
            w.logit_offset.get(),
            rows,
            w.logit_rows
        );
        if rows == 0 {
            return Ok(());
        }
        match &self.weights.head {
            // SAFETY: `x` holds `rows` head inputs; the head and the logits rows are live buffers of these shapes.
            Qwen4Head::Bf16(head) => unsafe {
                #[cfg(test)]
                let mode = self.target_head_override.unwrap_or_else(crate::shared::target_head::TargetHead::configured);
                #[cfg(not(test))]
                let mode = crate::shared::target_head::TargetHead::configured();
                crate::shared::target_head::launch(mode, w.head.as_ref().context("BF16 head not constructed")?,
                    x.cast_const(), head.buffer.ptr.cast_const(), Self::region(&w.logits, w.logit_offset.get() * vocab * 4, rows * vocab * 4).ptr.cast(), rows, self.execution_stream())
            },
            Qwen4Head::Trellis(_) | Qwen4Head::BlockFp8 { .. } => self.compact_logits(w, x, rows),
            Qwen4Head::Fp8 { values, scales } => {
                ensure!(self.cfg.architecture == Qwen4Architecture::FlashNext, "Qwen4 MoE needs its checkpoint BF16 vocabulary head");
                for (first, n) in fp8_head_spans(rows) {
                    let input = x.cast::<u8>().wrapping_add(first * h * 2).cast();
                    let out = Self::region(&w.logits, (w.logit_offset.get() + first) * vocab * 4, n * vocab * 4).ptr;
                    self.run("qwen4_head_fp8", &[("x", input), ("w_fp8", values.buffer.ptr),
                        ("scale", scales.buffer.ptr), ("logits", out)], &[Scalar::I32(n as i32)])?;
                }
                Ok(())
            }
        }
    }

    /// Greedy tokens of the first `rows` logits rows into `select`.
    fn select_greedy(&self, w: &Workspace<'_>, rows: usize) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        // SAFETY: the logits rows and the select buffer (ids, then statuses) are live buffers of these shapes.
        unsafe {
            self.library.cuda_logits_greedy_f32_async(w.logits.buffer.ptr, rows, vocab, vocab, w.select.buffer.ptr,
                std::ptr::null_mut(), Self::region(&w.select, rows * 4, rows * 4).ptr, self.execution_stream())
        }
    }

    /// The first `rows` logits rows as device logits (`greedy`: with the rows'
    /// selection from [`Self::select_greedy`]).
    fn device_logits(&self, w: &Workspace<'_>, rows: usize, greedy: bool) -> DeviceLogits {
        let vocab = self.cfg.vocab_size;
        DeviceLogits { ptr: w.logits.buffer.ptr, rows, vocab, stride: vocab, stream: self.execution_stream(),
            greedy: greedy.then(|| (w.select.buffer.ptr.cast_const(), Self::region(&w.select, rows * 4, rows * 4).ptr
                .cast_const()).into()) }
    }

    /// The first `rows` logits rows through the pinned landing buffer.
    fn download_logits(&self, w: &Workspace<'_>, rows: usize) -> Result<Vec<f32>> {
        let n = rows * self.cfg.vocab_size;
        let host = w.logits_host.borrow();
        ensure!(n * 4 <= host.buffer.bytes, "logits rows exceed the landing buffer");
        // SAFETY: the pinned buffer holds n floats; the sync completes the copy before the read.
        unsafe {
            self.library.copy_d2h_host_buffer_async(host.buffer, w.logits.buffer, n * 4, self.execution_stream())?;
            self.library.cuda_stream_synchronize(self.execution_stream())?;
            Ok(std::slice::from_raw_parts(host.buffer.ptr.cast::<f32>(), n).to_vec())
        }
    }

    /// Whether layer `index`'s MoE block (router, shared expert, routed experts) is
    /// capture-safe: Qwen4 MoE with the layer's experts resident whole on this
    /// device (no Spark exchange, no TP2 pair), BF16 expert input, and no emulated
    /// exchange window (its host wait cannot run inside a capture).
    pub(super) fn moe_capturable(&self, index: usize) -> bool {
        self.cfg.architecture == Qwen4Architecture::Moe
            && crate::shared::l2_prefetch::emulated_exchange_us() == 0
            && matches!(self.experts.as_ref(), Some(Experts::Hybrid(experts)) if index < self.cfg.layers
                && experts.local_layer(index)
                && matches!(experts.local.as_ref(), Some(local @ LocalRouted::Whole(_)) if !local.wire()))
    }

    /// A decode step as captured segments: segment `i` finishes layer `i - 1`
    /// (its MoE output into the streams) and runs layer `i` up to its routed
    /// experts, which run (on the Sparks or a TP2 pair) between segments; resident
    /// whole-expert layers capture their MoE block in the segment. Every
    /// post flips the stream buffer: segment 0 flips once (the MLP site),
    /// later layers twice (their attention entry, then the MLP site), and the
    /// final segment once; the parity is the same every step, so replays
    /// track it without running the closures.
    fn decode_graphed(&self, w: &Workspace<'_>, tables: &StepTables, t: usize, rows: Scalar, logit_rows: usize)
        -> Result<Option<DeviceLogits>> {
        let layers = &self.weights.layers;
        // Every layer resident: the last segment ends in the head and the greedy selection.
        let head = layers.len() == self.cfg.layers && logit_rows == t;
        let gather = self.embedding.device_gather() && tables.header.is_none();
        // #552 stage 5: segments 1..=layers (the PLE layer included, its rows finished first) replay
        // as one executable: the same launches in the same order, without a graph boundary per
        // layer. Its segments are recorded only inside the capture callback, so a warm replay
        // builds nothing.
        let tail = head && tables.header.is_none() && self.tail_graph_eligible();
        let mut cur = 0usize;
        let mut tail_start = None;
        for index in 0..=layers.len() {
            let start = cur;
            if self.cfg.ple_layers.contains(&index) {
                self.finish_ple(w)?;
            }
            if tail && index > 0 {
                // Recorded by the tail replay's capture callback; eligibility put its MoE block inside.
                tail_start.get_or_insert(start);
            } else {
                let key = GraphKey::new(index, t, layers.get(index).map(|layer| layer.attention), tables);
                // Fixed-row segments of resident whole-expert layers capture their MoE block too.
                let moe_inside = index < layers.len() && !key.live && self.moe_capturable(index);
                let fused_out = index < layers.len() && self.post_norm_fused(w, index, layers.len());
                let next_start = start ^ usize::from(index == 0);
                let segment = || self.decode_segment(w, tables, t, rows, index, start, head, gather);
                if index == layers.len() && (!head || key.live) { segment()?; } else { self.replay_layer(w, key, segment)?; }
                if index < layers.len() && !moe_inside {
                    self.moe_front(w, index, &layers[index], t, rows)?;
                    if fused_out {
                        self.moe_experts_post_norm(w, index, t, rows, next_start, &layers[index + 1])?;
                    } else {
                        self.moe_experts(w, index, t, rows, true)?;
                    }
                }
            }
            cur ^= if index == 0 || index == layers.len() { 1 } else { 0 };
            if index < layers.len() {
                crate::shared::console::layer_mark(index);
            }
        }
        if let Some(start) = tail_start {
            // Every tail layer starts on the same stream parity (no flip between 1 and layers).
            self.replay_layer(w, GraphKey::tail_for(1, t, tables), || (1..=layers.len())
                .try_for_each(|index| self.decode_segment(w, tables, t, rows, index, start, head, gather)))?;
        }
        self.last_streams.set((true, cur));
        if layers.len() < self.cfg.layers {
            self.drain_partial_step()?;
            return Ok(None);
        }
        if !head || tables.header.is_some() {
            self.head(w, &w.streams[cur], t, rows, logit_rows)?;
        }
        if head && tables.header.is_some() { self.select_greedy(w, t)?; }
        Ok(Some(self.device_logits(w, logit_rows, head)))
    }

    /// Whether this engine's exact-row decode takes the single tail executable ([`tail_graph_layout`]).
    pub(super) fn tail_graph_eligible(&self) -> bool {
        tail_graph_layout(&self.cfg.ple_layers, self.weights.layers.len(), self.cfg.layers,
            |index| self.moe_capturable(index))
    }

    /// Decode segment `index` of [`Self::decode_graphed`], entered on stream buffer `start`:
    /// segment `i` finishes layer `i - 1` and runs layer `i` (with its MoE block when capturable);
    /// the last segment ends in the head and the greedy selection.
    #[allow(clippy::too_many_arguments)]
    fn decode_segment(&self, w: &Workspace<'_>, tables: &StepTables, t: usize, rows: Scalar, index: usize,
        start: usize, head: bool, gather: bool) -> Result<()> {
        let layers = &self.weights.layers;
        let key = GraphKey::new(index, t, layers.get(index).map(|layer| layer.attention), tables);
        let moe_inside = index < layers.len() && !key.live && self.moe_capturable(index);
        // MoE output straight into the next attention site's norm (#552 stage 3 c1).
        let fused_in = index > 0 && index < layers.len() && self.post_norm_fused(w, index - 1, layers.len());
        let fused_out = index < layers.len() && self.post_norm_fused(w, index, layers.len());
        let next_start = start ^ usize::from(index == 0);
        let rows = if index == layers.len() && (!head || key.live) { rows } else { Scalar::I32(key.rows as i32) };
        let mut c = start;
        let Some(layer) = layers.get(index) else {
            self.post(w, &mut c, rows)?;
            if head && !key.live {
                self.head(w, &w.streams[c], t, rows, t)?;
                self.select_greedy(w, t)?;
            }
            return Ok(());
        };
        let spec = tables.spec;
        if index == 0 && gather {
            // SAFETY: the step's ids are staged before the replay; the streams hold its rows.
            unsafe { self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, HC, std::ptr::null(),
                w.live(&w.streams[0], HC * self.cfg.hidden * 2), None, crate::shared::peer_split::RankDevice {
                    device: self.gdn_banks[self.active_owner.get()].device.id, stream: self.execution_stream() })? };
        }
        if index == 0 {
            self.enter(w, &mut c, None, layer, index, rows, spec)?;
        } else if self.cfg.ple_layers.contains(&index) {
            self.post(w, &mut c, rows)?;
            self.enter(w, &mut c, None, layer, index, rows, spec)?;
        } else if fused_in {
            self.enter_normed(w, &mut c, layer, index, rows)?;
        } else {
            self.enter(w, &mut c, Some(()), layer, index, rows, spec)?;
        }
        match layer.attention {
            Qwen4Attention::Gdn => self.gdn(w, index, layer, rows, self.decode_cap(), spec)?,
            Qwen4Attention::Full => self.full(w, index, layer, rows, self.decode_cap(), tables, None)?,
        }
        self.post_pre(w, c, layer, "mlp", rows)?;
        if moe_inside {
            self.moe_front(w, index, layer, t, rows)?;
            if fused_out {
                self.moe_experts_post_norm(w, index, t, rows, next_start, &layers[index + 1])?;
            } else {
                self.moe_experts(w, index, t, rows, true)?;
            }
        }
        // Otherwise the routed experts run between segments (and outside capture).
        Ok(())
    }

    /// A cached launch retains the owner-local header address, while eager capture
    /// fallback issues the identical live program against the current upload.
    fn replay_layer(&self, w: &Workspace<'_>, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        let ptr = if key.live { w.index_metadata.buffer.ptr } else { std::ptr::null_mut() };
        let _restore = RestoreCell(&self.live_rows_ptr, self.live_rows_ptr.replace(ptr));
        self.replay(key, segment)
    }

    fn replay(&self, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.require_live()?;
        let owner = self.active_owner.get();
        let cached = self.graphs.borrow_mut()[owner].cached_launch(&key).map(|graph| graph.0);
        if let Some(graph) = cached {
            // SAFETY: the graph's pointers are persistent engine buffers.
            unsafe { crate::shared::decode_graph::launch(&self.library, graph, self.execution_stream(), self.graphs.borrow()[owner].launch_tally())?; }
            return self.ple_consumed(&key);
        }
        // Graphs unconfigured, or a step before initialization: run the segment
        // ungraphed without recording a miss.
        if !self.graph_capture.get() || !self.graph_warmed.get() {
            segment()?;
            return self.ple_consumed(&key);
        }
        let ticket = self.graphs.borrow_mut()[owner].cache_ticket(&key, false, None);
        let Some(mut ticket) = ticket else {
            // The policy ran it eagerly (reserve/headroom or no headroom counted):
            // record the shape once so the next trace can inspect it.
            self.miss_graph(key);
            segment()?;
            return self.ple_consumed(&key);
        };
        // SAFETY: capture records this stream's launches; nothing in a segment
        // synchronizes the host or allocates.
        if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&self.library, self.execution_stream(), &ticket) } {
            if self.graphs.borrow_mut()[owner].cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "Qwen graph capture unavailable; running eagerly");
            }
            segment()?;
            return self.ple_consumed(&key);
        }
        let captured = segment();
        // SAFETY: ends the capture begun above on the same stream.
        let exec = unsafe { crate::shared::decode_graph::end_capture(&self.library, self.execution_stream(), &mut ticket) };
        if let Err(error) = captured {
            self.graphs.borrow_mut()[owner].cache_ticket_failed(ticket, exec.as_ref().err().unwrap_or(&error));
            if let Ok((raw, _, _, _, _)) = exec {
                // SAFETY: the unlaunched executable owns no queued work.
                unsafe { let _ = self.library.cuda_graph_exec_destroy(raw); }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans_devices, inspection_error) = match exec {
            Ok(info) => info,
            Err(error) => {
                if self.graphs.borrow_mut()[owner].cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "Qwen graph instantiation unavailable; running eagerly");
                }
                segment()?;
                return self.ple_consumed(&key);
            }
        };
        if let Some(error) = inspection_error {
            static WARNED: std::sync::Once = std::sync::Once::new();
            let site = super::graph_spanning::segment(self.cfg.architecture, self.bucketed);
            WARNED.call_once(|| tracing::warn!(site = site.name, %error,
                "graph topology unknown; retaining executable without chain reuse"));
        }
        crate::shared::decode_graph::census::capture_key(self.cfg.family_id(), "decode",
            self.graphs.as_ptr() as usize, owner as i32, Some(0), &key, raw);
        let ticket_id = ticket.id();
        let ticket_updated = ticket.updated();
        let device_id = self.library.cuda_get_device()?;
        let graph = GraphExec(raw, Device { library: self.library, id: device_id });
        self.graphs.borrow_mut()[owner].cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
        {
            let banks = self.graphs.borrow();
            let graph = banks[owner].get(&key).context("inserted Qwen graph")?.0;
            // SAFETY: the new graph reads and writes persistent engine buffers.
            unsafe { crate::shared::decode_graph::launch(&self.library, graph, self.execution_stream(), banks[owner].launch_tally())?; }
        }
        self.ple_consumed(&key)?;
        // Opt-in diagnostic-only isolated single-capture boundary observation.
        // Zero lock/sync overhead in normal serving (`DIAGNOSTIC_ISOLATE_OBSERVERS == 0`).
        if !ticket_updated && crate::shared::decode_graph::device::diagnostic_isolate_captures(device_id) {
            self.drain_state()?;
            crate::shared::decode_graph::device::observe_isolated_capture(self.library, device_id, ticket_id)?;
        }
        Ok(())
    }

    /// The PLE reader of a graphed layer segment has just been launched: its
    /// mapped rows are consumed, and no later layer is queued yet.
    fn ple_consumed(&self, key: &GraphKey) -> Result<()> {
        if matches!(key.part, Part::Whole | Part::Finish) && self.cfg.ple_layers.contains(&key.segment) {
            if let Some(ple) = &self.ple {
                ensure!(
                    self.rank_owns_ple(self.active_owner.get()),
                    "ple_consumed invoked on rank {} which owns no PLE layer",
                    self.active_owner.get()
                );
                // SAFETY: this segment is the last work queued on the stream.
                unsafe { ple.mapped().consumed(self.execution_stream())?; }
            }
        }
        Ok(())
    }

    /// Record and warn about one ungraphed decode shape. The warning names the
    /// family, the shape key and the engine's request context exactly once per
    /// variant; every occurrence joins the process-wide `/v1/stats`
    /// `graph_missing_variants` inventory that `probe::graph_capture_stats`
    /// publishes.
    fn miss_graph(&self, key: GraphKey) {
        let variant = format!("rows={} live={} spec={} head={} long={} page_width={} page_stride={} pool_stride={}",
            key.rows, key.live, key.spec, key.head, key.long, key.page_width, key.page_stride, key.pool_stride);
        crate::shared::decode_graph::note_eager(self.cfg.family_id(), &variant, || format!(
            "segment={} max_context={} slots={} pages={}",
            key.segment, self.max_context, self.slots, self.pages));
    }

    fn site<'l>(layer: &'l Qwen4Layer<'_>, site: &str) -> Result<[*mut c_void; 3]> {
        Ok([layer.ptr(&format!("{site}.norm"))?, layer.ptr(&format!("{site}.w_di"))?,
            layer.ptr(&format!("{site}.w_up"))?])
    }

    /// Into layer `index`'s attention site: with `posted` = None the streams
    /// in `cur` are this layer's input (PLE first when it has one, then
    /// `hc_pre`); with Some the previous MoE output is still in `delta` and
    /// `hc_post_pre` posts it (into the other buffer) and enters.
    #[allow(clippy::too_many_arguments)]
    fn enter(&self, w: &Workspace<'_>, cur: &mut usize, posted: Option<()>, layer: &Qwen4Layer<'_>, index: usize,
        rows: Scalar, spec: bool) -> Result<()> {
        let Scalar::I32(count) = rows else { anyhow::bail!("Qwen layer entry rows are not I32") };
        if posted.is_some() {
            self.post_pre(w, *cur, layer, "attn", rows)?;
            *cur ^= 1;
            return self.tap_entry(w, index, count as usize);
        }
        if self.cfg.ple_layers.contains(&index) {
            self.ple(w, &w.streams[*cur], layer, rows, spec)?;
        }
        self.hc_pre(w, *cur, layer, rows)?;
        self.tap_entry(w, index, count as usize)
    }

    /// The finished streams `cur` into `layer`'s attention site.
    fn hc_pre(&self, w: &Workspace<'_>, cur: usize, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let [norm, di, up] = Self::site(layer, "attn")?;
        self.run(FixedProgram::HcPre.name(self.cfg.architecture), &[("residual", w.live(&w.streams[cur], HC * self.cfg.hidden * 2)), ("norm", norm), ("w_di", di),
            ("w_up", up), ("y", w.live(&w.x, self.cfg.hidden * 2)), ("inject", w.live(&w.inject, HC * 2)), ("scratch", w.scratch.buffer.ptr)],
            &[rows])
    }

    /// `enter` of a layer whose previous MoE output already ran `add_post_norm`
    /// ([`Self::post_norm_fused`]): the site's down/gate/up/mix from `normed`.
    fn enter_normed(&self, w: &Workspace<'_>, cur: &mut usize, layer: &Qwen4Layer<'_>, index: usize, rows: Scalar)
        -> Result<()> {
        let [_, di, up] = Self::site(layer, "attn")?;
        let Scalar::I32(count) = rows else { anyhow::bail!("Qwen layer entry rows are not I32") };
        let normed = w.normed.as_ref().context("Qwen decode workspace has no normed streams")?;
        self.run(FixedProgram::HcNormed.name(self.cfg.architecture), &[("normed", w.live(normed, HC * self.cfg.hidden * 2)),
            ("inject", w.live(&w.inject, HC * 2)), ("w_di", di), ("w_up", up), ("y", w.live(&w.x, self.cfg.hidden * 2)),
            ("scratch", w.scratch.buffer.ptr)], &[rows])?;
        *cur ^= 1;
        self.tap_entry(w, index, count as usize)
    }

    /// #552 stage 3 (c1): layer `index`'s MoE output is added (routed + shared), posted into
    /// the streams and normed for layer `index + 1`'s attention site in one launch, and that
    /// site then runs `hc_normed`. Static per topology and phase (decode workspaces with a
    /// normed plane), never per row count; the MoE side and the next entry both ask this.
    fn post_norm_fused(&self, w: &Workspace<'_>, index: usize, layers: usize) -> bool {
        w.normed.is_some() && index + 1 < layers && index + 1 < self.cfg.layers
            && !self.cfg.ple_layers.contains(&(index + 1))
            && matches!(self.experts.as_ref(), Some(Experts::Hybrid(experts)) if experts.local_layer(index)
                && matches!(experts.local.as_ref(), Some(LocalRouted::Whole(whole)) if whole.routed_bf16()))
    }

    /// [`Self::moe_experts`] of a [`Self::post_norm_fused`] layer: the routed experts without the
    /// backend's shared add, then `add_post_norm` into layer `next`'s attention site (streams
    /// `cur` into `cur ^ 1`, `normed`). `delta` is written too, exactly as the add would.
    fn moe_experts_post_norm(&self, w: &Workspace<'_>, index: usize, t: usize, rows: Scalar, cur: usize,
        next: &Qwen4Layer<'_>) -> Result<()> {
        let h = self.cfg.hidden;
        let Some(Experts::Hybrid(experts)) = self.experts.as_ref() else { anyhow::bail!("Qwen fused post-norm needs resident experts") };
        let local = experts.local.as_ref().context("Qwen resident layer has no owner")?;
        let LocalRouted::Whole(whole) = local else { anyhow::bail!("Qwen fused post-norm needs whole experts") };
        let normed = w.normed.as_ref().context("Qwen decode workspace has no normed streams")?;
        self.exchange_window(index, true, true)?;
        let input = self.routed_input(w, local);
        let routes = crate::shared::experts::rtx::Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
        // SAFETY: owner-local operands persist; add_post_norm consumes the routed rows in stream
        // order before another layer can reuse the backend output.
        let routed = unsafe { whole.enqueue_routed(UsagePhase::Decode, index, t, input, routes, self.execution_stream(),
            &mut || crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen whole abort"))? };
        let [norm, _, _] = Self::site(next, "attn")?;
        self.run(FixedProgram::AddPostNorm.name(self.cfg.architecture), &[("a", routed.ptr), ("b", w.live(&w.shared, h * 2)),
            ("residual", w.live(&w.streams[cur], HC * h * 2)), ("inject", w.live(&w.inject, HC * 2)), ("norm", norm),
            ("out", w.live(&w.delta, h * 2)), ("residual_out", w.live(&w.streams[cur ^ 1], HC * h * 2)),
            ("normed", w.live(normed, HC * h * 2))], &[rows])
    }

    /// The drafter's tap of layer `index - 1`: the hidden state layer `index` reads, its
    /// attention site's mix of the four streams (`x`, just written by the entry; measured the
    /// best tap source, #551). `rows` rows at the workspace's live offset, on the layer
    /// owner's stream; inside a captured decode segment the tap is part of its graph.
    /// On 2 RTX the drafter lives with the head on owner zero: an owner-one tap writes its
    /// rows into the drafter's tap buffer over peer access, after the step's cutover land
    /// (so after every earlier drafter read on owner zero's stream) and before the exit
    /// hop that owner zero lands ahead of any drafter read.
    fn tap_entry(&self, w: &Workspace<'_>, index: usize, rows: usize) -> Result<()> {
        let Some(draft) = self.dflash.get() else { return Ok(()) };
        if index == 0 || !draft.taps(index - 1) { return Ok(()); }
        let owner = self.active_owner.get();
        ensure!(if owner == 0 { self.execution_stream() == self.stream } else { self.hops.is_some() },
            "Qwen DFlash2 taps need the drafter's rank-0 stream or an admitted exit hop");
        let stream = self.execution_stream();
        let mixed = w.live(&w.x, self.cfg.hidden * 2).cast_const();
        // SAFETY: the owner's device is current (`on_owner`); peer access is enabled both
        // ways on 2 RTX, and the hop ordering above holds on every step path.
        match self.tap_spans.borrow().as_deref() {
            Some(spans) => spans.iter().try_for_each(|&(first, count, to)| {
                ensure!(first + count <= rows, "Qwen DFlash2 tap span outside its {rows}-row entry");
                unsafe { draft.tap(index - 1, mixed, first, count, to, stream) }
            }),
            None => {
                let count = rows.min(crate::shared::speculation::dflash::TAP_ROWS);
                unsafe { draft.tap(index - 1, mixed, rows - count, count, 0, stream) }
            }
        }
    }

    /// `delta` (the finished sublayer's output) into streams `cur` (written
    /// to the other buffer), then `site`'s input from them.
    fn post_pre(&self, w: &Workspace<'_>, cur: usize, layer: &Qwen4Layer<'_>, site: &str, rows: Scalar) -> Result<()> {
        let [norm, di, up] = Self::site(layer, site)?;
        self.run(FixedProgram::HcPostPre.name(self.cfg.architecture), &[("x", w.live(&w.delta, self.cfg.hidden * 2)), ("residual", w.live(&w.streams[cur], HC * self.cfg.hidden * 2)),
            ("inject", w.live(&w.inject, HC * 2)), ("norm", norm), ("w_di", di), ("w_up", up),
            ("residual_out", w.live(&w.streams[cur ^ 1], HC * self.cfg.hidden * 2)), ("y", w.live(&w.x, self.cfg.hidden * 2)), ("scratch", w.scratch.buffer.ptr)],
            &[rows])
    }

    /// `delta` into streams `cur` alone (written to the other buffer).
    fn post(&self, w: &Workspace<'_>, cur: &mut usize, rows: Scalar) -> Result<()> {
        self.run(FixedProgram::HcPost.name(self.cfg.architecture), &[("x", w.live(&w.delta, self.cfg.hidden * 2)), ("residual", w.live(&w.streams[*cur], HC * self.cfg.hidden * 2)),
            ("inject", w.live(&w.inject, HC * 2)), ("out", w.live(&w.streams[*cur ^ 1], HC * self.cfg.hidden * 2))], &[rows])?;
        *cur ^= 1;
        Ok(())
    }

    /// Late landing, outside graph capture: preceding-layer work is already
    /// queued before waiting for this consumer's rows.
    fn finish_ple(&self, w: &Workspace<'_>) -> Result<()> {
        let Some(table) = self.ple.as_ref() else {
            return Ok(());
        };
        validate_rank_ple_access(&self.cfg.ple_layers, &self.state_map, self.active_owner.get(),
            w.ple_rows.is_some(), "finish_ple")?;
        let (rows, _) = w.ple_rows.as_ref().context("PLE layer without gathered-row workspace")?;
        let pending = self.ple_pending.borrow_mut().take().context("the step's PLE rows were not gathered")?;
        let dst = w.ple_slot_buffer(rows, self.cfg.ple_rows(), table.row_bytes);
        // SAFETY: the engine owns this stream; each wave slot's PLE slice outlives the step.
        unsafe { table.mapped().finish(pending, dst, self.execution_stream())? };
        Ok(())
    }

    fn ple(&self, w: &Workspace<'_>, streams: &Dev<'_>, layer: &Qwen4Layer<'_>, rows: Scalar, spec: bool)
        -> Result<()> {
        validate_rank_ple_access(&self.cfg.ple_layers, &self.state_map, self.active_owner.get(),
            w.ple_rows.is_some(), "ple")?;
        let table = self.ple.as_ref().context("PLE layer without the n-gram table")?;
        let state = self.ple_state.as_ref().context("PLE conv state")?;
        let replay = self.ple_replay.as_ref().context("PLE replay record")?;
        let name = w.ple_program.context("PLE layer without a selected workspace program")?;
        // Mapped: the step's rows were gathered in id order into this wave slot's slice,
        // so identity ids read them relative to the slot base pointer.
        let (gathered, local) = w.ple_rows.as_ref().context("PLE layer without gathered-row workspace")?;
        let (ids, gathered) = (local.buffer.ptr, w.ple_slot_buffer(gathered, self.cfg.ple_rows(), table.row_bytes).ptr);
        self.run(name, &[("streams", w.live(streams, HC * self.cfg.hidden * 2)), ("ids", ids), ("table", gathered),
            ("scale", layer.ptr("ple.scale")?), ("w_kv", layer.ptr("ple.w_kv")?),
            ("norm_key", layer.ptr("ple.norm_key")?), ("norm_query", layer.ptr("ple.norm_query")?),
            ("norm_conv", layer.ptr("ple.norm_conv")?), ("conv_w", layer.ptr("ple.conv_w")?),
            ("conv_state", state.buffer.ptr), ("slots", w.slots.buffer.ptr), ("seq_first", w.seq_first.buffer.ptr),
            ("replay", replay.buffer.ptr), ("scratch", w.scratch.buffer.ptr)], &[rows, Scalar::I32(i32::from(spec))])?;
        // SAFETY: the PLE program is this destination's final reader.
        unsafe { table.mapped().consumed(self.execution_stream()) }
    }

    /// Layers whose projections are held FP8-only (`--fp8-decode`) take the
    /// `_w8` programs in every step shape; the prefill programs then add the
    /// W8A8 switch (`fp8_rows`).
    fn w8(layer: &Qwen4Layer<'_>) -> bool {
        layer.has("w_in_fp8")
    }

    /// The step scalars of a program over `layer`'s projections: `rows`,
    /// plus `fp8_rows` for FP8-only prefill programs.
    fn w8_scalars(&self, layer: &Qwen4Layer<'_>, rows: Scalar, cap: &str) -> Vec<Scalar> {
        let mut scalars = vec![rows];
        if Self::w8(layer) && !Self::is_decode_cap(cap) {
            scalars.push(Scalar::I32(i32::from(self.w8a8_prefill)));
        }
        scalars
    }

    /// `name`'s BF16 operand, or with FP8-only projections its E4M3 values and scales.
    fn projection(layer: &Qwen4Layer<'_>, name: &'static str) -> Result<Vec<(&'static str, *mut c_void)>> {
        if Self::w8(layer) {
            let (q, s) = cuteafd_loader_qwen4::families::qwen4::resident::fp8_operands(name).context("projection")?;
            Ok(vec![(q, layer.ptr(q)?), (s, layer.ptr(s)?)])
        } else {
            Ok(vec![(name, layer.ptr(name)?)])
        }
    }

    fn kv_program(&self, stem: &str) -> String {
        kv_program_name(self.cfg.architecture, self.kv_format, stem)
    }

    /// `stem` over `layer`'s K/V records: the half programs for one GPU's half.
    fn layer_kv_program(&self, layer: &Qwen4Layer<'_>, stem: &str) -> String {
        if layer.half { format!("{}{stem}{}", heads::prefix(self.cfg.architecture), self.kv_format.program_suffix()) } else { self.kv_program(stem) }
    }

    /// Where `layer`'s attention leaves its output: BF16 `delta`, or a half's FP32 partial.
    fn attention_out(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>) -> Result<*mut c_void> {
        Ok(if layer.half { w.live(&w.partials()?.sum, self.cfg.hidden * 4) } else { w.live(&w.delta, self.cfg.hidden * 2) })
    }

    fn program(&self, layer: &Qwen4Layer<'_>, stem: &str, cap: &str) -> String {
        if layer.half { return format!("{}{stem}_{cap}", heads::prefix(self.cfg.architecture)); }
        layer_program_name(self.cfg.architecture, Self::w8(layer), stem, cap)
    }

    fn gdn(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, rows: Scalar, cap: &str, spec: bool)
        -> Result<()> {
        if layer.compact() { return self.compact_gdn(w, index, layer, rows, cap, spec); }
        let [conv, state, replay] = self.gdn_pools(index)?;
        let mut pointers = vec![("x", w.live(&w.x, self.cfg.hidden * 2))];
        pointers.extend(Self::projection(layer, "w_in")?);
        pointers.extend([("conv_w", layer.ptr("conv_w")?), ("a_log", layer.ptr("a_log")?),
            ("dt_bias", layer.ptr("dt_bias")?), ("norm_w", layer.ptr("norm_w")?)]);
        pointers.extend(Self::projection(layer, "w_out")?);
        pointers.extend([("conv_state", conv), ("state", state), ("slots", w.row_table(&w.slots, 4)),
            ("seq_first", w.first_table()), ("out", self.attention_out(w, layer)?)]);
        // Decode capacities record speculative replay inputs (spec) or advance the state.
        let decode = Self::is_decode_cap(cap);
        if decode {
            pointers.push(("replay", replay));
        }
        pointers.push(("scratch", w.scratch.buffer.ptr));
        let name = self.program(layer, "gdn", cap);
        if decode {
            self.run(&name, &pointers, &[rows, Scalar::I32(i32::from(spec))])
        } else {
            ensure!(!spec, "speculative steps take the decode programs");
            self.run(&name, &pointers, &self.w8_scalars(layer, rows, cap))
        }
    }

    fn full(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, rows: Scalar, cap: &str,
        tables: &StepTables, visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<()> {
        let (cache, tails, blocks) = self.cache(index, tables.spec)?;
        let pages = w.attention_tables([0; 2], tables.page_width);
        self.attend(w, Some(index), layer, cache, tails, blocks, rows, cap, tables, pages, visit)
    }

    fn packed_full(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, rows: Scalar,
        tables: &StepTables, pages: AttentionTables) -> Result<()> {
        let (cache, tails, blocks) = self.cache(index, tables.spec)?;
        self.attend(w, Some(index), layer, cache, tails, blocks, rows, "m4096", tables, pages, None)
    }

    /// Full attention of `layer` over the record pool `cache`, the (index tails, speculative record)
    /// `tails` and pooled block keys `blocks` (a target layer's or the MTP layer's).
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, w: &Workspace<'_>, global_layer: Option<usize>, layer: &Qwen4Layer<'_>, cache: *mut c_void, tails: [*mut c_void; 2],
        blocks: *mut c_void, rows: Scalar, cap: &str, tables: &StepTables, pages: AttentionTables, visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<()> {
        self.attend_records(w, global_layer, layer, cache, tails, blocks, rows, cap, tables, visit)?;
        if tables.long {
            let Scalar::I32(count) = rows else { anyhow::bail!("Qwen attention rows are not I32") };
            self.index_topk(w, blocks, 0..count as usize, cap, tables, pages.pools)?;
        }
        self.attend_blocks(w, global_layer, layer, cache, rows, cap, tables, pages, visit)
    }

    /// The best index blocks of `rows` into those rows of `w.blocks`.
    fn index_topk(&self, w: &Workspace<'_>, blocks: *mut c_void, rows: std::ops::Range<usize>, cap: &str, tables: &StepTables, pools: *mut c_void)
        -> Result<()> {
        let from = |plane: *mut c_void, stride: usize| plane.wrapping_byte_add(rows.start * stride);
        self.run(&format!("{}index_topk_{cap}", prefix(self.cfg.architecture)), &[
            ("index_q", from(w.index_q.buffer.ptr, self.cfg.index_heads * INDEX_DIM * 2)),
            ("positions", from(w.row_table(&w.positions, 8), 8)), ("index_cache", blocks),
            ("page_table", from(pools, tables.pool_stride * 4)), ("output_indices", from(w.blocks.buffer.ptr, self.block_row_bytes())),
            ("scratch", w.topk_scratch.buffer.ptr)], &[Scalar::I32(i32::try_from(rows.len())?), Scalar::I32(tables.pool_stride as i32)])
    }

    /// One row of selected index blocks.
    fn block_row_bytes(&self) -> usize { self.cfg.index_budget / BLOCK * 4 }

    /// The first part of [`Self::attend`]: the rows' projections, K/V records and index keys.
    #[allow(clippy::too_many_arguments)]
    fn attend_records(&self, w: &Workspace<'_>, global_layer: Option<usize>, layer: &Qwen4Layer<'_>, cache: *mut c_void, tails: [*mut c_void; 2],
        blocks: *mut c_void, rows: Scalar, cap: &str, tables: &StepTables, visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<()> {
        if layer.compact() {
            self.compact_attention_input(w, layer, rows)?;
        } else {
            let mut pointers = vec![("x", w.live(&w.x, self.cfg.hidden * 2))];
            pointers.extend(Self::projection(layer, "w_in")?);
            pointers.push(("scratch", w.scratch.buffer.ptr));
            self.run(&self.program(layer, "attn_projection", cap), &pointers, &self.w8_scalars(layer, rows, cap))?;
        }
        // The BF16 projection is the prefix of the same scratch allocation used by the fused producer.
        let mut post_pointers = vec![("proj", w.scratch.buffer.ptr), ("q_norm", layer.ptr("q_norm")?), ("k_norm", layer.ptr("k_norm")?),
            ("iq_norm", layer.ptr("iq_norm")?), ("ik_norm", layer.ptr("ik_norm")?),
            ("rope_positions", w.row_table(&w.rope_positions, 12)),
            ("block_rope_positions", w.row_table(&w.block_rope_positions, 12)),
            ("positions", w.row_table(&w.positions, 8)), ("kv_slots", w.row_table(&w.kv_slots, 8)),
            ("pool_slots", w.row_table(&w.pool_slots, 8)), ("state_slots", w.row_table(&w.slots, 4)),
            ("seq_first", w.first_table()), ("kv_cache", cache), ("tails", tails[0]), ("replay", tails[1]),
            ("index_cache", blocks), ("query", w.query.buffer.ptr), ("gate", w.gate.buffer.ptr),
            ("index_q", w.index_q.buffer.ptr)];
        let spec = Scalar::I32(i32::from(tables.spec));
        if let Some(bms) = &self.bms {
            let layer_idx = global_layer.context("Qwen4 BMS does not support MTP attention")?;
            let rank = bms.rank(self.active_owner.get()).context("Qwen4 BMS missing rank storage")?;
            let layer_staging = rank.layer_staging_ptr(layer_idx)?;
            let launch_stride = if tables.decode { 0i64 } else { rank.launch_rows_stride };
            post_pointers.extend([
                ("staging", layer_staging),
                ("staging_slots", rank.staging_slots.buffer.ptr),
                ("launch_rows", rank.launch_rows.buffer.ptr),
            ]);
            if self.kv_format == cuteafd_core::GqaRowServingLayout::I4mr {
                let ptrs = rank.rht128.layer_ptrs(layer_idx)?;
                post_pointers.push(("k_signs", ptrs.require_k(layer_idx)? as *mut c_void));
                post_pointers.push(("v_signs", ptrs.require_v(layer_idx)? as *mut c_void));
            }
            self.run(
                &self.kv_program("attn_post_c"),
                &post_pointers,
                &[rows, spec, Scalar::I64(rank.slot_stride), Scalar::I64(launch_stride)],
            )?;
            if !tables.decode {
                bms.attention_seals(layer_idx, self.active_owner.get(), visit, true)?;
            }
        } else {
            self.run(&self.layer_kv_program(layer, "attn_post_c"), &post_pointers, &[rows, spec])?;
        }
        Ok(())
    }

    /// The rest of [`Self::attend`], from the selected blocks on.
    #[allow(clippy::too_many_arguments)]
    fn attend_blocks(&self, w: &Workspace<'_>, global_layer: Option<usize>, layer: &Qwen4Layer<'_>, cache: *mut c_void, rows: Scalar,
        cap: &str, tables: &StepTables, pages: AttentionTables, visit: Option<&super::bms::PreparedVisit<'_, '_, 'a>>) -> Result<()> {
        self.run(FixedProgram::IndexExpand.name(self.cfg.architecture), &[("positions", w.row_table(&w.positions, 8)), ("blocks", w.blocks.buffer.ptr),
            ("indices", w.indices.buffer.ptr), ("lengths", w.lengths.buffer.ptr)], &[rows])?;
        let mut gqa_pointers = vec![
            ("query", w.query.buffer.ptr),
            ("kv_cache", cache),
            ("positions", w.row_table(&w.positions, 8)),
            ("page_table", pages.pages),
            ("indices", w.indices.buffer.ptr),
            ("out", w.attn.buffer.ptr),
            ("scratch", w.scratch.buffer.ptr),
        ];
        if self.kv_format == cuteafd_core::GqaRowServingLayout::I4mr {
            let layer_idx = global_layer.context("Qwen4 BMS does not support MTP attention")?;
            let rank = self
                .bms
                .as_ref()
                .and_then(|bms| bms.rank(self.active_owner.get()))
                .context("Qwen4 BMS missing rank storage")?;
            gqa_pointers.push(("v_signs", rank.rht128.require_v_ptr(layer_idx)? as *mut c_void));
        }
        self.run(&format!("{}_{cap}", self.layer_kv_program(layer, "sparse_gqa")), &gqa_pointers,
            &[rows, Scalar::I32(pages.width as i32), Scalar::I32(tables.page_stride as i32),
                Scalar::I32(self.attention_plan.rows() as i32)])?;
        if let Some(bms) = &self.bms {
            if !tables.decode {
                let layer_idx = global_layer.context("Qwen4 BMS does not support MTP attention")?;
                bms.attention_seals(layer_idx, self.active_owner.get(), visit, false)?;
            }
        }
        if layer.compact() { return self.compact_attention_output(w, layer, rows); }
        let mut pointers = vec![("attn", w.attn.buffer.ptr), ("gate", w.gate.buffer.ptr)];
        pointers.extend(Self::projection(layer, "w_o")?);
        pointers.extend([("out", self.attention_out(w, layer)?), ("scratch", w.scratch.buffer.ptr)]);
        self.run(&self.program(layer, "attn_o", cap), &pointers, &self.w8_scalars(layer, rows, cap))
    }

    /// Router, shared expert and routed experts; leaves `bf16(routed + shared)` in `delta`.
    fn moe(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, t: usize, rows: Scalar, decode: bool)
        -> Result<()> {
        self.moe_front(w, index, layer, t, rows)?;
        self.moe_experts(w, index, t, rows, decode)
    }

    /// Router logits and softmax top-k selection (without running the shared expert or FP8 wire quant).
    fn moe_router(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, t: usize, rows: Scalar) -> Result<()> {
        let scores = [("x", w.live(&w.x, self.cfg.hidden * 2)), ("w", layer.ptr("gate")?),
            ("logits", w.router_logits.buffer.ptr), ("scratch", w.scratch.buffer.ptr)];
        // Decode/verify workspaces (64- or 128-row extents): the split-K router parts alone, then
        // the block select folds them (FoldScores) in the same launch. Prefill keeps router_scores
        // and the plain block select. Chosen by phase, never by rows.
        if self.cfg.architecture == Qwen4Architecture::Moe && w.decode {
            self.run(FixedProgram::RouterPartials.name(self.cfg.architecture),
                &[scores[0], scores[1], scores[3]], &[rows])?;
            let Scalar::I32(part_rows) = rows else { anyhow::bail!("Qwen router rows are not I32") };
            // SAFETY: the parts ([ROUTER_SPLITS, part_rows, experts] FP32 at scratch + 0) and the
            // route outputs are live buffers on this stream.
            unsafe {
                self.library.router_fold_select_softmax(w.scratch.buffer.ptr, ROUTER_SPLITS,
                    usize::try_from(part_rows)?, w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t,
                    self.cfg.experts, self.cfg.topk, 1.0, self.execution_stream())?;
            }
        } else {
            // Qwen4 MoE's split-K router folds FP32 partials from the step scratch; Flash Next's takes none.
            let scores = if self.cfg.architecture == Qwen4Architecture::Moe { &scores[..] } else { &scores[..3] };
            self.run(FixedProgram::Scores.name(self.cfg.architecture), scores, &[rows])?;
            // SAFETY: logits and route outputs are live buffers of `t` rows.
            unsafe {
                self.library.router_select_softmax(w.router_logits.buffer.ptr, w.route_ids.buffer.ptr,
                    w.route_weights.buffer.ptr, t, self.cfg.experts, self.cfg.topk, 1.0, true, self.execution_stream())?;
            }
        }
        Ok(())
    }

    /// Router logits, the softmax top-10, the shared expert (into `shared`)
    /// and, for wire-fed experts, the FP8 K32 wire rows. No host sync.
    fn moe_front(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, t: usize, rows: Scalar)
        -> Result<()> {
        let h = self.cfg.hidden;
        let experts = self.experts.as_ref().with_context(|| format!(
            "layer {index} needs routed experts: pass --local-experts, Spark --peers or --shared-only"))?;
        self.moe_router(w, layer, t, rows)?;
        if !self.spark_layer(index) { self.shared(w, layer, rows)?; }
        let wire = match experts {
            Experts::Hybrid(experts) if index < self.cfg.layers && experts.local_layer(index) =>
                experts.local.as_ref().context("Qwen resident expert owner")?.wire(),
            Experts::Hybrid(experts) if index == self.cfg.layers =>
                experts.mtp.as_ref().is_some_and(MtpExperts::wire),
            Experts::Hybrid(_) => !self.spark_bf16,
            Experts::SharedOnly => false,
        };
        if wire {
            let grid = self.quantize_grids[self.active_owner.get()].blocks(t, h);
            ensure!(self.cfg.architecture == Qwen4Architecture::FlashNext, "Qwen4 MoE expert bindings require BF16 input");
            self.run("qwen4_expert_input_quant", &[("source_ptr", w.live(&w.x, self.cfg.hidden * 2)), ("values_ptr", w.wire.buffer.ptr),
                // SAFETY: the scale rows follow the payload inside each wire row.
                ("scale_rows_ptr", unsafe { w.wire.buffer.ptr.cast::<u8>().add(h) }.cast()),
                ("scale_mma_ptr", w.live(&w.delta, self.cfg.hidden * 2))], &[rows, Scalar::I32(grid as i32)])?;
        }
        Ok(())
    }

    /// What the resident routed experts read: their FP8 wire rows or the BF16 hidden rows.
    fn routed_input(&self, w: &Workspace<'_>, local: &LocalRouted<'_>) -> crate::shared::experts::rtx::ExpertInput {
        use crate::shared::experts::rtx::ExpertInput;
        if local.wire() { ExpertInput::Fp8K32(w.wire.buffer.ptr) } else { ExpertInput::Bf16(w.live(&w.x, self.cfg.hidden * 2)) }
    }

    fn shared(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        if layer.compact() { return self.compact_shared(w, layer, rows); }
        let (name, width) = if layer.half { (heads::shared(self.cfg.architecture), 4) } else { (FixedProgram::Shared.name(self.cfg.architecture), 2) };
        self.run(name, &[("x", w.live(&w.x, self.cfg.hidden * 2)), ("w_gate_up", layer.ptr("shared.w_gate_up")?),
            ("w_down", layer.ptr("shared.w_down")?), ("out", w.live(&w.shared, self.cfg.hidden * width)), ("scratch", w.scratch.buffer.ptr)],
            &[rows])
    }

    /// The routed experts of layer `index` (the front ran); leaves
    /// `bf16(routed + shared)` in `delta`.
    fn moe_experts(&self, w: &Workspace<'_>, index: usize, t: usize, rows: Scalar, decode: bool) -> Result<()> {
        let h = self.cfg.hidden;
        // Decode and verify run the owner's decode program, prefill units its prefill program.
        let phase = if decode { UsagePhase::Decode } else { UsagePhase::Prefill };
        match self.experts.as_ref().context("MoE layer without experts")? {
            Experts::Hybrid(experts) if index < self.cfg.layers => {
                if !experts.local_layer(index) {
                    if decode && self.active_owner.get() == 0 {
                        if let Some((bitset_off, skip_spark)) = experts
                            .partial
                            .as_ref()
                            .and_then(|p| p.borrow().layer_entry(index))
                        {
                            return self.moe_experts_partial_decode(
                                experts, w, index, t, rows, bitset_off, skip_spark,
                            );
                        }
                    }
                    let mut link = self.spark_link(0).context("Qwen remote layer has no landing link")?.borrow_mut();
                    let exchange = link.exchange()?;
                    if self.active_owner.get() == 0 {
                        let wave = self.wave_send(w, index, t, rows, decode, exchange, None)?;
                        return self.wave_land(w, index, t, wave, exchange);
                    }
                    let landing = self.workspace_slot(0, decode)?.borrow();
                    let landing = landing.as_ref().context("Qwen Spark landing workspace")?;
                    let wave = self.remote_wave_send(w, landing, index, t, rows, decode, exchange, None)?;
                    self.on_owner(0, || self.wave_land(landing, index, t, wave, exchange))?;
                    return self.remote_return(1, landing, w, t);
                }
                self.exchange_window(index, decode, true)?;
                let local = experts.local.as_ref().context("Qwen resident layer has no owner")?;
                let input = self.routed_input(w, local);
                let routes = crate::shared::experts::rtx::Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
                // SAFETY: owner-local operands persist and the serialized backend combines
                // before another layer/unit can reuse its workspace.
                return unsafe { match local {
                    LocalRouted::Whole(whole) => whole.enqueue_phase(phase, index, t, input, routes,
                        w.live_buffer(&w.shared, h * 2), w.live_buffer(&w.delta, h * 2), self.execution_stream(),
                        &mut || crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen whole abort")),
                    LocalRouted::Tp2(pair) => {
                        let (mut pair, owner) = (pair.borrow_mut(), self.active_owner.get());
                        let ptr = match input { crate::shared::experts::rtx::ExpertInput::Fp8K32(ptr)
                            | crate::shared::experts::rtx::ExpertInput::Bf16(ptr) => ptr };
                        let (shared, out) = (w.live(&w.shared, h * 2), w.live(&w.delta, h * 2));
                        if decode { pair.enqueue(owner, index, t, ptr, routes, shared, out) }
                        else { pair.enqueue_prefill(owner, index, t, ptr, routes, shared, out) }
                    }
                    LocalRouted::Heads(_) => anyhow::bail!("Qwen head-split experts run through heads_layers"),
                } };
            }
            Experts::Hybrid(experts) => {
                ensure!(index == self.cfg.layers, "unknown Qwen expert layer {index}");
                match experts.mtp.as_ref().context("Qwen independent MTP expert owner missing")? {
                    MtpExperts::Whole(whole) => {
                        self.require_mtp_owner0("moe_mtp_whole")?;
                        let input = if whole.uses_fp8_input() { crate::shared::experts::rtx::ExpertInput::Fp8K32(w.wire.buffer.ptr) }
                            else { crate::shared::experts::rtx::ExpertInput::Bf16(w.live(&w.x, h * 2)) };
                        // SAFETY: target and MTP share one serialized owner-zero stream,
                        // and the shared scratch/output outlive both consumers.
                        return unsafe { whole.enqueue_phase(phase, index, t, input,
                            crate::shared::experts::rtx::Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr },
                            w.live_buffer(&w.shared, h * 2), w.live_buffer(&w.delta, h * 2), self.execution_stream(),
                            &mut || crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen MTP abort")) };
                    }
                    MtpExperts::Tp2(pair) => {
                        ensure!(self.active_owner.get() == 0, "Qwen TP2 MTP experts run on head owner zero");
                        let ptr = if pair.borrow().wire { w.wire.buffer.ptr } else { w.live(&w.x, h * 2) };
                        let routes = crate::shared::experts::rtx::Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
                        // SAFETY: MTP runs on head owner zero; operands persist until both
                        // exchange streams drain and OwnerTp2 serializes broadcast/reduce.
                        return unsafe { pair.borrow_mut().enqueue(self.active_owner.get(), index, t,
                            ptr, routes, w.live(&w.shared, h * 2), w.live(&w.delta, h * 2)) };
                    }
                    MtpExperts::Fp8(experts) => {
                        let resident = experts.index_of(index)?;
                        // SAFETY: independent MTP input/routes/output live on the head-owner stream.
                        unsafe { experts.run(resident, t, w.live(&w.x, h * 2), w.route_ids.buffer.ptr,
                            w.route_weights.buffer.ptr, w.routed.buffer.ptr, self.execution_stream())?; }
                    }
                    MtpExperts::Exl3(experts) => {
                        let mut experts = experts.borrow_mut();
                        // SAFETY: the full-width MTP scratch and operands persist until stream drainage.
                        unsafe {
                            experts.run(crate::shared::experts::exl3::local::LocalLayer::Stage(0), t,
                                w.wire.buffer.ptr, w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                                w.live(&w.shared, h * 2), self.execution_stream())?;
                            crate::shared::memory::device::copy_device_ordered(self.library,
                                w.live_buffer(&w.delta, h * 2), experts.output.buffer, t * h * 2, self.execution_stream())?;
                        }
                        return Ok(());
                    }
                }
            }
            Experts::SharedOnly => {
                // SAFETY: both BF16 planes persist on the same ordered owner stream.
                unsafe { crate::shared::memory::device::copy_device_ordered(self.library,
                    w.live_buffer(&w.delta, h * 2), w.live_buffer(&w.shared, h * 2), t * h * 2, self.execution_stream())?; }
                return Ok(());
            }
        }
        self.run(FixedProgram::Add.name(self.cfg.architecture), &[("a", w.routed.buffer.ptr), ("b", w.live(&w.shared, self.cfg.hidden * 2)), ("out", w.live(&w.delta, self.cfg.hidden * 2))],
            &[rows])
    }

    fn remote_front(&self, source: &Workspace<'_>, landing: &Workspace<'_>, rows: usize) -> Result<()> {
        ensure!(self.active_owner.get() == 1, "Qwen remote front owner");
        let Some(Experts::Hybrid(experts)) = &self.experts else { anyhow::bail!("Qwen hybrid missing") };
        experts.with_peer(|peer| {
            // Protect the landing scratch from a previous unit's reader before
            // peer writes it; every edge is on the existing owner streams.
            peer.signal(0, 0)?;
            peer.wait(1, 0)?;
            let input = if self.spark_bf16 { (source.live_buffer(&source.x, self.cfg.hidden * 2),
                landing.live_buffer(&landing.x, self.cfg.hidden * 2)) }
                else { (source.wire.buffer, landing.wire.buffer) };
            let buffers = [input, (source.route_ids.buffer, landing.route_ids.buffer),
                (source.route_weights.buffer, landing.route_weights.buffer)];
            let bytes = remote_front_plane_bytes(rows, self.cfg.hidden, self.cfg.topk, self.spark_bf16);
            for ((source, destination), bytes) in buffers.iter().zip(bytes) {
                ensure!(bytes <= source.bytes && bytes <= destination.bytes, "Qwen remote plane exceeds workspace");
            }
            let mut index = 0;
            let planes = buffers.map(|(source, destination)| {
                let bytes = bytes[index] as u64;
                index += 1;
                cuteafd_ffi::peer_exchange::PeerPlane {
                    source: source.ptr, destination: destination.ptr, rows: 1, row_bytes: bytes,
                    source_pitch: bytes, destination_pitch: bytes }
            });
            peer.push_planes(1, 0, &planes)?;
            peer.wait(0, 0)
        })?.context("Qwen remote front needs peer owner")?;
        Ok(())
    }

    /// Stage the routed planes on GPU0 before issuing the GPU1 shared FFN.
    /// Its result has a separate publication from the request, and lives in
    /// the unit slot until the matching land/reduce (FIFO on the link).
    fn remote_wave_send(&self, source: &Workspace<'_>, landing: &Workspace<'_>,
        index: usize, t: usize, rows: Scalar, decode: bool,
        exchange: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>) -> Result<crate::shared::spark_waves::WaveTicket> {
        self.remote_front(source, landing, t)?;
        let ticket = self.on_owner(0, || self.wave_send(landing, index, t, rows, decode, exchange, origins))?;
        self.shared(source, &self.weights.layers[index], rows)?;
        let stride = self.cfg.hidden * 2;
        let source = source.live_buffer(&source.shared, stride);
        let destination = landing.live_buffer(&landing.shared, stride);
        let bytes = t * stride;
        ensure!(bytes <= source.bytes && bytes <= destination.bytes, "Qwen remote shared plane exceeds workspace");
        let Some(Experts::Hybrid(experts)) = &self.experts else { anyhow::bail!("Qwen hybrid missing") };
        // DIRECT also serves the return, but in the opposite direction (each
        // rank keeps independent send and receive sequences).
        // Keep the shared transfer on the same SM-copy path as the original
        // bundled planes, rather than queue a copy-engine transfer behind waits.
        let bytes = bytes as u64;
        let plane = cuteafd_ffi::peer_exchange::PeerPlane { source: source.ptr, destination: destination.ptr,
            rows: 1, row_bytes: bytes, source_pitch: bytes, destination_pitch: bytes };
        experts.with_peer(|peer| peer.push_planes(1, crate::shared::peer_split::DIRECT, &[plane]))?
            .context("Qwen remote shared needs peer owner")?;
        Ok(ticket)
    }

    fn remote_return(&self, owner: usize, landing: &Workspace<'_>, destination: &Workspace<'_>, rows: usize) -> Result<()> {
        ensure!(owner == 1, "Qwen remote return owner");
        let Some(Experts::Hybrid(experts)) = &self.experts else { anyhow::bail!("Qwen hybrid missing") };
        experts.with_peer(|peer| {
            peer.push_to(0, crate::shared::peer_split::DIRECT, landing.live(&landing.delta, self.cfg.hidden * 2),
                destination.live(&destination.delta, self.cfg.hidden * 2), rows * self.cfg.hidden * 2)?;
            peer.wait(1, crate::shared::peer_split::DIRECT)
        })?.context("Qwen remote return needs peer owner")?;
        Ok(())
    }

    /// Launches the non-blocking Spark RDMA wave without running the shared expert
    /// (used directly by `heads_layers` so both GPUs run their shared halves in parallel).
    fn wave_send_only(&self, w: &Workspace<'_>, index: usize, t: usize, decode: bool,
        exchange: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>) -> Result<crate::shared::spark_waves::WaveTicket> {
        let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk, if bf16 { h * 2 } else { h + h / 32 })?;
        ensure!(exchange.ranks() <= MAX_RANKS, "{} Spark ranks exceed the reduction planes", exchange.ranks());
        let sized = |buffer: cuteafd_ffi::CuteafdDeviceBuffer, bytes: usize| cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..buffer };
        let input = if bf16 { w.live_buffer(&w.x, h * 2) } else { w.wire.buffer };
        let request_id = self.request_id.get();
        self.request_id.set(request_id.checked_add(1).context("Qwen Spark request id overflow")?);
        let position = w.position.get();
        // SAFETY: ids, weights and input rows hold this wave's `t` rows in
        // stream order; the copies read them before later stream work.
        let combined_reply = origins.as_ref().map_or_else(|| crate::shared::spark_waves::single_reply_eligible(t, kind),
            crate::shared::prefill_pipeline::ReplyOrigins::combined_reply_eligible);
        unsafe {
            exchange.send(t, exchange.compact_payload(t), layout, [sized(w.route_ids.buffer, layout.route_bytes),
                sized(w.route_weights.buffer, layout.route_bytes), sized(input, layout.wire_bytes)],
                self.execution_stream(), combined_reply, Box::new(move |routes, wire| {
                    let mut request = ExpertProtocolV2Request::new_bytes(request_id, 17, index as u32, h as u32,
                        if bf16 { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 },
                        (0..t as u32).map(|row| ExpertProtocolV2RowDescriptor {
                            row_id: u64::from(row), source_kind: kind, source_request_id: 1,
                            token_position: (position + row as usize) as u64, route_offset: row * topk as u32,
                            route_count: topk as u32,
                        }).collect(),
                        routes, wire)?;
                    if let Some(origins) = origins { origins.apply(&mut request)?; }
                    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                    Ok(request)
                }))
        }
    }

    /// A wave on the link's exchange: router outputs and wire rows copy into
    /// the wave slot's pinned staging, the shared expert (and in a decode
    /// step the L2 prefetch) queues behind them, and the worker builds and
    /// posts the request once the copies complete. This thread does not wait
    /// for the GPU. Complete with [`Self::wave_land`].
    fn wave_send(&self, w: &Workspace<'_>, index: usize, t: usize, rows: Scalar, decode: bool,
        exchange: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>) -> Result<crate::shared::spark_waves::WaveTicket> {
        let ticket = self.wave_send_only(w, index, t, decode, exchange, origins)?;
        // The shared expert runs during the exchange (the L2 prefetch behind it).
        if self.state_map.layers[index].owner == self.active_owner.get() {
            self.shared(w, &self.weights.layers[index], rows)?;
        }
        self.exchange_window(index, decode, false)?;
        Ok(ticket)
    }

    /// The land half of [`Self::wave_send`]: the stream waits for the wave's
    /// planes and sums them with the shared expert into `delta`.
    fn wave_land(&self, w: &Workspace<'_>, index: usize, t: usize, wave: crate::shared::spark_waves::WaveTicket,
        exchange: &mut crate::shared::spark_waves::Waves<'_>) -> Result<()> {
        let slot = wave.slot();
        exchange.land(wave, self.execution_stream())?;
        if self.state_map.layers[index].owner != self.active_owner.get() {
            let Some(Experts::Hybrid(experts)) = &self.experts else { anyhow::bail!("Qwen hybrid missing") };
            experts.with_peer(|peer| peer.wait(0, crate::shared::peer_split::DIRECT))?
                .context("Qwen remote shared needs peer owner")?;
        }
        // SAFETY: the shared-expert plane and `delta` are live [t, h] BF16
        // buffers; the slot's planes are ordered after the wave by `land`.
        unsafe {
            exchange.reduce(slot, w.live(&w.shared, self.cfg.hidden * 2).cast(),
                w.live(&w.delta, self.cfg.hidden * 2).cast(), t, self.execution_stream())
        }
    }

    /// Decode-only `#1576` partial-layer expert dispatch on GPU 0:
    /// - When `skip_spark == true` (100% resident in partial cache), runs full RTX Whole locally.
    /// - Otherwise splits routes by residency bitset, launches a masked Spark decode wave for cold
    ///   experts, overlaps GPU 0 shared + RTX hot execution into `hot_plus_shared`, and reduces
    ///   landed Spark cold replies with `hot_plus_shared` into `delta`.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_partial_decode(
        &self,
        experts: &HybridExperts<'a>,
        w: &Workspace<'_>,
        index: usize,
        t: usize,
        rows: Scalar,
        bitset_off: usize,
        skip_spark: bool,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let local = experts
            .local
            .as_ref()
            .context("Qwen partial expert cache missing Whole RTX owner")?;
        let LocalRouted::Whole(whole) = local else {
            anyhow::bail!("Qwen partial expert cache requires Whole RTX owner");
        };
        if skip_spark {
            self.shared(w, &self.weights.layers[index], rows)?;
            self.exchange_window(index, true, true)?;
            let input = self.routed_input(w, local);
            let routes = crate::shared::experts::rtx::Routes {
                ids: w.route_ids.buffer.ptr,
                weights: w.route_weights.buffer.ptr,
            };
            let mut whole_aborted = false;
            // SAFETY: complete layer resident in single-card Whole arena on GPU 0's serialized stream.
            let res = unsafe {
                whole.enqueue_phase(
                    UsagePhase::Decode,
                    index,
                    t,
                    input,
                    routes,
                    w.live_buffer(&w.shared, h * 2),
                    w.live_buffer(&w.delta, h * 2),
                    self.execution_stream(),
                    &mut || {
                        whole_aborted = true;
                    },
                )
            };
            if res.is_err() && whole_aborted {
                crate::shared::decode_graph::fatal_drain(
                    self.shutdown_submission(),
                    "Qwen partial whole abort",
                );
            }
            return res;
        }

        let (rtx_ids_slice, cold_masks_slice, hot_shared_slice, bitset_ptr) = {
            let partial = experts
                .partial
                .as_ref()
                .context("Qwen partial expert cache missing")?
                .borrow();
            ensure!(
                t <= partial.max_rows,
                "Qwen partial decode rows {t} exceed max_rows {}",
                partial.max_rows
            );
            let route_bytes = t
                .checked_mul(self.cfg.topk * 4)
                .context("Qwen partial route bytes overflow")?;
            let mask_bytes = t.checked_mul(4).context("Qwen partial mask bytes overflow")?;
            let out_bytes = t
                .checked_mul(h * 2)
                .context("Qwen partial output bytes overflow")?;
            let rtx_ids = partial.rtx_ids_buffer();
            let cold_masks = partial.cold_masks_buffer();
            let hot_shared = partial.hot_plus_shared_buffer();
            ensure!(
                route_bytes <= rtx_ids.bytes
                    && mask_bytes <= cold_masks.bytes
                    && out_bytes <= hot_shared.bytes,
                "Qwen partial split buffers undersized for {t} rows"
            );
            (
                cuteafd_ffi::CuteafdDeviceBuffer {
                    bytes: route_bytes,
                    ..rtx_ids
                },
                cuteafd_ffi::CuteafdDeviceBuffer {
                    bytes: mask_bytes,
                    ..cold_masks
                },
                cuteafd_ffi::CuteafdDeviceBuffer {
                    bytes: out_bytes,
                    ..hot_shared
                },
                partial.bitset_ptr(bitset_off),
            )
        };

        // SAFETY: `route_ids`, `bitset_ptr`, `rtx_ids_slice`, and `cold_masks_slice` are live
        // GPU 0 buffers for `t` rows ordered on `self.execution_stream()`.
        unsafe {
            self.library.split_routes_by_bitset(
                w.route_ids.buffer.ptr,
                bitset_ptr,
                rtx_ids_slice.ptr,
                cold_masks_slice.ptr,
                t,
                self.cfg.topk,
                self.cfg.experts,
                self.execution_stream(),
            )?;
        }

        // Send the masked Spark wave first, then release `link` and `exchange` borrows immediately
        // so overlapped GPU 0 hot execution never holds `link` borrowed if terminal teardown runs.
        let wave = self.with_partial_spark_exchange(|exchange| {
            self.wave_send_masked(w, index, t, cold_masks_slice, exchange)
        })?;

        // Overlap GPU 0 shared + RTX hot slots while masked Spark decode wave runs remotely.
        // Defer terminal shutdown until both `exchange`/`link` and `whole.backend` borrows have
        // been released so `shutdown_submission()` can quiesce `link` cleanly without turning a
        // launch or completion-record error into a fatal drain failure (both `static` and `on`).
        let mut hot_aborted = false;
        let overlap_result: Result<()> = (|| {
            self.shared(w, &self.weights.layers[index], rows)?;
            let input = self.routed_input(w, local);
            let rtx_routes = crate::shared::experts::rtx::Routes {
                ids: rtx_ids_slice.ptr,
                weights: w.route_weights.buffer.ptr,
            };
            // SAFETY: `rtx_ids_slice` holds hot routes (-1 for cold), `shared` is ready on stream,
            // and `hot_shared_slice` is disjoint from `delta` and in-flight Spark staging.
            unsafe {
                whole.enqueue_phase(
                    UsagePhase::Decode,
                    index,
                    t,
                    input,
                    rtx_routes,
                    w.live_buffer(&w.shared, h * 2),
                    hot_shared_slice,
                    self.execution_stream(),
                    &mut || {
                        hot_aborted = true;
                    },
                )?;
            }
            self.exchange_window(index, true, false)?;
            Ok(())
        })();
        if let Err(err) = overlap_result {
            let site = if hot_aborted {
                "Qwen partial hot abort"
            } else {
                "Qwen partial overlap abort"
            };
            crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), site);
            return Err(err);
        }

        self.with_partial_spark_exchange(|exchange| {
            let slot = wave.slot();
            exchange.land(wave, self.execution_stream())?;
            // SAFETY: `hot_shared_slice` holds `bf16(rtx_hot + shared)` and `delta` is live `[t, h]`
            // BF16 on `self.execution_stream()`; Spark cold replies are ordered after `exchange.land`.
            unsafe {
                exchange.reduce(
                    slot,
                    hot_shared_slice.ptr.cast(),
                    w.live(&w.delta, h * 2).cast(),
                    t,
                    self.execution_stream(),
                )
            }
        })
    }

    /// Borrow GPU 0's Spark link exchange strictly for a single send or land/reduce call so the
    /// `RefCell` borrow is always released before local overlapped execution or terminal teardown.
    fn with_partial_spark_exchange<T>(
        &self,
        f: impl FnOnce(&mut crate::shared::spark_waves::Waves<'a>) -> Result<T>,
    ) -> Result<T> {
        let mut link = self
            .spark_link(0)
            .context("Qwen partial layer has no Spark link")?
            .borrow_mut();
        #[cfg(test)]
        if let Some(mock) = &self.test_partial_exchange {
            let mut mock = mock.borrow_mut();
            return f(&mut mock.waves);
        }
        let exchange = link.exchange()?;
        f(exchange)
    }

    #[cfg(test)]
    pub(crate) fn test_run_partial_decode_layer(&self, index: usize, t: usize) -> Result<()> {
        let rows = Scalar::I32(i32::try_from(t)?);
        let online_token = if self.has_online_expert_cache() {
            // SAFETY: test invokes `end_online_expert_step` or `shutdown_submission` on the same stream.
            match unsafe { self.begin_online_expert_step(self.execution_stream()) } {
                Ok(token) => token,
                Err(err) => {
                    self.shutdown_submission()?;
                    return Err(err);
                }
            }
        } else {
            None
        };
        let step_result = (|| -> Result<()> {
            if self.decode_workspace.borrow().is_none() {
                *self.decode_workspace.borrow_mut() = Some(self.workspace(self.decode_rows, true, self.decode_rows)?);
            }
            let workspace = self.decode_workspace.borrow();
            let w = workspace.as_ref().context("test decode workspace")?;
            self.moe_experts(w, index, t, rows, true)
        })();
        match step_result {
            Ok(()) => {
                // SAFETY: paired with `begin_online_expert_step` on the same live stream.
                if let Err(err) = unsafe { self.end_online_expert_step(online_token, self.execution_stream()) } {
                    self.shutdown_submission()?;
                    return Err(err);
                }
                Ok(())
            }
            Err(err) => {
                if online_token.is_some() {
                    self.shutdown_submission()?;
                }
                Err(err)
            }
        }
    }

    /// Masked decode variant of [`Self::wave_send`] (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`,
    /// `#1520` §5.4): submits only cold experts to Sparks while caller overlaps GPU 0 shared +
    /// RTX hot experts before calling `exchange.land` + `exchange.reduce`.
    fn wave_send_masked(
        &self,
        w: &Workspace<'_>,
        index: usize,
        t: usize,
        cold_masks: cuteafd_ffi::CuteafdDeviceBuffer,
        exchange: &mut crate::shared::spark_waves::Waves<'_>,
    ) -> Result<crate::shared::spark_waves::WaveTicket> {
        let kind = ExpertV2SourceKind::Decode;
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let layout = crate::shared::experts::staging::RouteStaging::with_masks(
            t,
            topk,
            if bf16 { h * 2 } else { h + h / 32 },
        )?;
        ensure!(
            exchange.ranks() <= MAX_RANKS,
            "{} Spark ranks exceed the reduction planes",
            exchange.ranks()
        );
        let sized = |buffer: cuteafd_ffi::CuteafdDeviceBuffer, bytes: usize| {
            cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..buffer }
        };
        let input = if bf16 {
            w.live_buffer(&w.x, h * 2)
        } else {
            w.wire.buffer
        };
        let request_id = self.request_id.get();
        self.request_id.set(
            request_id
                .checked_add(1)
                .context("Qwen Spark request id overflow")?,
        );
        let position = w.position.get();
        let combined_reply = crate::shared::spark_waves::single_reply_eligible(t, kind);
        // SAFETY: `route_ids`, `route_weights`, `input`, and `cold_masks` hold `t` rows in stream
        // order on `self.execution_stream()` before any subsequent work reuses them.
        unsafe {
            exchange.send_masked(
                t,
                exchange.compact_payload(t),
                layout,
                [
                    sized(w.route_ids.buffer, layout.route_bytes),
                    sized(w.route_weights.buffer, layout.route_bytes),
                    sized(input, layout.wire_bytes),
                ],
                cold_masks,
                self.execution_stream(),
                combined_reply,
                Box::new(move |routes, wire| {
                    let mut request = ExpertProtocolV2Request::new_bytes(
                        request_id,
                        17,
                        index as u32,
                        h as u32,
                        if bf16 {
                            ExpertV2Dtype::Bf16
                        } else {
                            ExpertV2Dtype::Fp8E4m3Ue8m0K32
                        },
                        (0..t as u32)
                            .map(|row| ExpertProtocolV2RowDescriptor {
                                row_id: u64::from(row),
                                source_kind: kind,
                                source_request_id: 1,
                                token_position: (position + row as usize) as u64,
                                route_offset: row * topk as u32,
                                route_count: topk as u32,
                            })
                            .collect(),
                        routes,
                        wire,
                    )?;
                    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                    Ok(request)
                }),
            )
        }
    }

    /// Bytes of the widest prefill wave's pinned staging (routes and wire rows).
    fn wave_staging_bytes(&self, rows: usize) -> Result<usize> {
        let h = self.cfg.hidden;
        Ok(crate::shared::experts::staging::RouteStaging::new(rows, self.cfg.topk,
            if self.spark_bf16 { h * 2 } else { h + h / 32 })?.bytes)
    }
}

/// The part of a prefill unit's `rows` (call-relative) inside the call's last `TAP_ROWS` of
/// `tokens`: (first row within the unit, rows, first tap row).
fn unit_tap_span(tokens: usize, rows: &std::ops::Range<usize>) -> Option<(usize, usize, usize)> {
    let tail = tokens - tokens.min(crate::shared::speculation::dflash::TAP_ROWS);
    let first = rows.start.max(tail);
    (first < rows.end).then(|| (first - rows.start, rows.end - first, first - tail))
}

/// Validate that a hybrid Qwen4 engine using `GQA_KV_CACHE=i4mr` stays within the
/// public Qwen4 MoE RHT-128 bounds (`1..=2` RTX coordinators, `0..=8` Spark world size) (#788).
fn validate_hybrid_i4mr(
    architecture: Qwen4Architecture,
    rtx: usize,
    sparks: usize,
    kv_format: cuteafd_core::GqaRowServingLayout,
) -> Result<()> {
    ensure!(
        architecture == Qwen4Architecture::Moe
            && cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                rtx, sparks, kv_format,
            ),
        "Qwen4 MoE GQA_KV_CACHE=i4mr requires 1..=2 RTX coordinators and 0..=8 Sparks"
    );
    Ok(())
}

/// Call-relative DFlash2 tap spans for the two chunks (`0..lead` and `lead..total`) of a
/// BMS mid-page `prefill_device_split` call (#788). Each chunk gets its exact slice of the
/// call's final `min(total, TAP_ROWS)` rows so chunk 2 never overwrites chunk 1's tap rows.
fn bms_split_tap_spans(total: usize, lead: usize) -> [Vec<(usize, usize, usize)>; 2] {
    [
        unit_tap_span(total, &(0..lead)).into_iter().collect(),
        unit_tap_span(total, &(lead..total)).into_iter().collect(),
    ]
}

/// Ends a packed unit's tap spans however the unit returns.
struct ClearTapSpans<'s>(&'s RefCell<Option<Vec<(usize, usize, usize)>>>);

impl Drop for ClearTapSpans<'_> {
    fn drop(&mut self) { *self.0.borrow_mut() = None; }
}

/// A queued pack uses the shared executor; its immutable metadata is uploaded once.
struct PackedHooks<'e, 'w, 't, 'a, 'r, 'n> {
    engine: &'e Qwen4Engine<'a>,
    /// One packed workspace per attention owner (owner 0 holds embedding and head).
    work: &'w [&'w Workspace<'a>],
    tables: &'t [StepTables],
    segments: &'t [crate::shared::prefill_packing::Segment],
    /// Per owner, each member's view into that owner's leased decode page tables.
    views: &'t [Vec<AttentionTables>],
    transport: Option<&'r mut crate::shared::spark_waves::Waves<'n>>,
    cur: [usize; 2],
    entered: bool,
}

impl PackedHooks<'_, '_, '_, '_, '_, '_> {
    fn owner(&self, layer: usize) -> usize { self.engine.state_map.layers[layer].owner }
    fn aggregate(&self) {
        for w in self.work {
            w.row_offset.set(0);
            w.table_view.set(None);
            w.position.set(0);
        }
    }
    /// The pack's residual crosses owners exactly like an eager placed step:
    /// the sender's materialized streams land in the receiver's current plane.
    fn hop(&mut self, ordinal: usize, from: usize, to: usize, rows: usize) -> Result<()> {
        let engine = self.engine;
        let hops = engine.hops.as_ref().context("Qwen packed residual hops")?;
        let ticket = hops.send(ordinal, 0, self.work[from].streams[self.cur[from]].buffer.ptr, rows)?;
        let landed = hops.land(ticket)?;
        let dst = self.work[to].streams[self.cur[to]].buffer;
        engine.on_owner(to, || {
            let src = cuteafd_ffi::CuteafdDeviceBuffer { ptr: landed, ..dst };
            // SAFETY: the hop wait precedes this same-owner copy into the owner's persistent streams.
            unsafe { crate::shared::memory::device::copy_device_ordered(engine.library, dst, src,
                rows * HC * engine.cfg.hidden * 2, engine.execution_stream()) }
        })
    }
    fn finish(&mut self, layer: usize, rows: usize) -> Result<()> {
        self.aggregate();
        let engine = self.engine;
        let n = Scalar::I32(rows as i32);
        let owner = self.owner(layer);
        let Some(next) = engine.weights.layers.get(layer + 1) else {
            engine.on_owner(owner, || engine.post(self.work[owner], &mut self.cur[owner], n))?;
            return if owner != 0 { self.hop(1, owner, 0, rows) } else { Ok(()) };
        };
        let ple = engine.cfg.ple_layers.contains(&(layer + 1));
        let next_owner = self.owner(layer + 1);
        if next_owner != owner {
            engine.on_owner(owner, || engine.post(self.work[owner], &mut self.cur[owner], n))?;
            self.hop(0, owner, next_owner, rows)?;
        }
        let posted = next_owner == owner && !ple;
        engine.on_owner(next_owner, || {
            let w = self.work[next_owner];
            if ple {
                if next_owner == owner { engine.post(w, &mut self.cur[owner], n)?; }
                engine.finish_ple(w)?;
            }
            engine.enter(w, &mut self.cur[next_owner], posted.then_some(()), next, layer + 1, n, false)
        })
    }
    fn local_owner(&self, layer: usize, hook: &str) -> Result<()> {
        ensure!(self.work.len() == 1 && self.owner(layer) == 0, "Qwen packed {hook} needs one attention owner");
        Ok(())
    }
}

impl crate::shared::prefill_pipeline::PrefillHooks for PackedHooks<'_, '_, '_, '_, '_, '_> {
    type Ticket = crate::shared::spark_waves::WaveTicket;
    fn route(&self, layer: usize) -> crate::shared::prefill_pipeline::FfnRoute {
        if self.engine.spark_layer(layer) { crate::shared::prefill_pipeline::FfnRoute::Spark }
        else { crate::shared::prefill_pipeline::FfnRoute::Local }
    }
    fn begin_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> { Ok(()) }
    fn attention(&mut self, index: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let engine = self.engine;
        let rows = Scalar::I32(unit.rows.len() as i32);
        let owner = self.owner(index);
        let w = self.work[owner];
        engine.on_owner(owner, || {
            if !self.entered {
                ensure!(index == 0 && owner == 0, "Qwen packed entry must start on the embedding owner");
                if engine.cfg.ple_layers.contains(&0) { engine.finish_ple(w)?; }
                engine.enter(w, &mut self.cur[0], None, &engine.weights.layers[0], 0, rows, false)?;
                self.entered = true;
            }
            let layer = &engine.weights.layers[index];
            for ((s, table), &view) in self.segments.iter().zip(self.tables).zip(&self.views[owner]) {
                w.row_offset.set(s.first); w.position.set(s.start); w.table_view.set(Some(s.first));
                let n = Scalar::I32(s.rows as i32);
                match layer.attention {
                    Qwen4Attention::Gdn => engine.gdn(w, index, layer, n, "m4096", false)?,
                    Qwen4Attention::Full => engine.packed_full(w, index, layer, n, table, view)?,
                }
            }
            w.row_offset.set(0); w.table_view.set(None); w.position.set(0);
            engine.post_pre(w, self.cur[owner], layer, "mlp", rows)?;
            self.cur[owner] ^= 1;
            Ok(())
        })
    }
    fn local_ffn(&mut self, index: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let engine = self.engine;
        let owner = self.owner(index);
        let rows = Scalar::I32(unit.rows.len() as i32);
        engine.on_owner(owner, || engine.moe(self.work[owner], index, &engine.weights.layers[index], unit.rows.len(), rows, false))?;
        self.finish(index, unit.rows.len())
    }
    fn send_experts(&mut self, index: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<Self::Ticket> {
        self.local_owner(index, "Spark send")?;
        let rows = Scalar::I32(unit.rows.len() as i32);
        self.engine.moe_front(self.work[0], index, &self.engine.weights.layers[index], unit.rows.len(), rows)?;
        self.engine.wave_send(self.work[0], index, unit.rows.len(), rows, false,
            self.transport.as_mut().context("packed Spark exchange")?, unit.reply_origins()?)
    }
    fn land_experts(&mut self, index: usize, unit: &crate::shared::prefill_pipeline::Unit, ticket: Self::Ticket) -> Result<()> {
        self.local_owner(index, "Spark land")?;
        self.engine.wave_land(self.work[0], index, unit.rows.len(), ticket, self.transport.as_mut().context("packed Spark exchange")?)?;
        self.finish(index, unit.rows.len())
    }
    fn end_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> { self.aggregate(); Ok(()) }
    fn commit_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> { Ok(()) }
}

/// Live rows survive hooks in slot planes; all tables and scratch are shared
/// and rewritten on the execution stream before the hook that consumes them.
struct UnitHooks<'e, 'w, 'p, 't, 'a, 'r, 'n, 'c, 's> {
    engine: &'e Qwen4Engine<'a>,
    transports: Vec<&'r mut crate::shared::spark_waves::Waves<'n>>,
    work: [Option<&'w Workspace<'a>>; 2],
    placement: &'p Qwen4Placement,
    tokens: &'t [u32],
    tables: Arc<Vec<StepTables>>,
    ple_batch: Option<Arc<crate::shared::mapped_table::RowBatch>>,
    current: Vec<[usize; 2]>,
    entered: Vec<bool>,
    pending: Vec<Option<crate::shared::mapped_table::PendingRows>>,
    logit_rows: usize,
    scoring: Option<crate::shared::probe::ScoringRows<'t>>,
    prepared: Option<&'c PreparedExecution<'c, 's, 'a>>,
}

impl<'a, 'w> UnitHooks<'_, 'w, '_, '_, 'a, '_, '_, '_, '_> {
    fn owner(&self, layer: usize) -> usize { self.engine.state_map.layers[layer].owner }
    fn workspace(&self, owner: usize) -> Result<&'w Workspace<'a>> { self.work[owner].context("Qwen unit owner workspace") }
    fn select(&self, owner: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let shape = self.engine.prefill_shape.context("Qwen prefill shape")?;
        let w = self.workspace(owner)?;
        w.row_offset.set(Workspace::unit_offset(unit.slot, shape.unit_rows as usize));
        w.position.set(self.tables[unit.index].positions[0] as usize);
        let visit = self.prepared.map(|prepared| prepared.visit(unit.index)).transpose()?;
        let prefill = if let Some(visit) = &visit {
            ensure!(visit.active.unit.start == self.tables[unit.index].positions[0] as usize
                && visit.active.unit.len() == unit.rows.len(), "Qwen prepared unit differs from immutable member");
            Some((visit.active.unit.clone(), visit.active.call_end))
        } else { None };
        self.engine.stage_step_tables_with_bms(
            w,
            &self.tables[unit.index],
            prefill.as_ref().map(|(range, end)| (range, *end)),
        )
    }
    fn enter(&mut self, index: usize, unit: &crate::shared::prefill_pipeline::Unit, posted: bool) -> Result<()> {
        let owner = self.owner(index);
        let engine = self.engine;
        engine.on_owner(owner, || {
            // The current hook (or cutover hop) already selected this unit.
            // Entering the next same-owner layer must not upload its tables again.
            if engine.cfg.ple_layers.contains(&index) {
                *engine.ple_pending.borrow_mut() = self.pending[unit.index].take();
                engine.finish_ple(self.workspace(owner)?)?;
            }
            let w = self.work[owner].context("Qwen unit entry workspace")?;
            // Only an entry that reads a tapped layer's output plans tap rows: the call's tail
            // lands in tap rows 0.., whichever unit and wave slot holds each row.
            let _spans = (index > 0 && engine.dflash.get().is_some_and(|draft| draft.taps(index - 1))).then(|| {
                *engine.tap_spans.borrow_mut() = Some(unit_tap_span(self.tokens.len(), &unit.rows).into_iter().collect());
                ClearTapSpans(&engine.tap_spans)
            });
            engine.enter(w, &mut self.current[unit.index][owner], posted.then_some(()),
                &engine.weights.layers[index], index, Scalar::I32(unit.rows.len() as i32), false)
        })?;
        self.entered[unit.index] = true;
        Ok(())
    }
    fn hop(&self, ordinal: usize, from: usize, to: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let engine = self.engine;
        let src = self.workspace(from)?;
        let dst = self.workspace(to)?;
        let stride = HC * engine.cfg.hidden * 2;
        let hops = engine.hops.as_ref().context("Qwen unit residual hops")?;
        let ticket = hops.send(ordinal, 0, src.live(&src.streams[self.current[unit.index][from]], stride), unit.rows.len())?;
        let landed = hops.land(ticket)?;
        engine.on_owner(to, || {
            self.select(to, unit)?;
            let output = dst.live_buffer(&dst.streams[self.current[unit.index][to]], stride);
            let input = cuteafd_ffi::CuteafdDeviceBuffer { ptr: landed, ..output };
            // SAFETY: the admitted hop wait precedes the owner-local slot copy.
            unsafe { crate::shared::memory::device::copy_device_ordered(engine.library, output, input,
                unit.rows.len() * stride, engine.execution_stream()) }
        })
    }
    fn finish_ffn(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let owner = self.owner(layer);
        let next = (layer + 1 < self.engine.weights.layers.len()).then_some(layer + 1);
        let materialize = next.is_none_or(|next| self.owner(next) != owner || self.engine.cfg.ple_layers.contains(&next));
        if materialize {
            self.engine.on_owner(owner, || self.engine.post(self.work[owner].context("Qwen unit post workspace")?,
                &mut self.current[unit.index][owner], Scalar::I32(unit.rows.len() as i32)))?;
        }
        if let Some(next) = next {
            if self.owner(next) != owner { self.hop(0, owner, self.owner(next), unit)?; }
            self.enter(next, unit, !materialize)
        } else {
            if owner != 0 { self.hop(1, owner, 0, unit)?; }
            Ok(())
        }
    }
}

impl crate::shared::prefill_pipeline::PrefillHooks for UnitHooks<'_, '_, '_, '_, '_, '_, '_, '_, '_> {
    type Ticket = crate::shared::spark_waves::WaveTicket;
    fn route(&self, layer: usize) -> crate::shared::prefill_pipeline::FfnRoute {
        if self.engine.spark_layer(layer) { crate::shared::prefill_pipeline::FfnRoute::Spark }
        else { crate::shared::prefill_pipeline::FfnRoute::Local }
    }
    fn begin_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let engine = self.engine;
        if let Some(mapped) = engine.ple.as_ref().map(|ple| ple.mapped()) {
            let batch = self.ple_batch.as_ref().context("Qwen PLE prefill batch")?;
            for index in unit.index..(unit.index + mapped.depth()).min(self.pending.len()) {
                if self.pending[index].is_none() { self.pending[index] = Some(mapped.begin_unit(batch, index, false)?); }
            }
        }
        engine.on_owner(0, || {
            self.select(0, unit)?;
            let w = self.workspace(0)?;
            engine.stage_embedding(w, &self.tokens[unit.rows.clone()], HC, &w.streams[0], false)?;
            let start = self.tables[unit.index].positions[0] as usize;
            let media = embedding_media(&[(self.placement, start, unit.rows.len())])?;
            engine.inject_media(w, &media, &self.tables[unit.index].seq_first, &w.streams[0], unit.rows.len(), HC)
        })
    }
    fn attention(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let owner = self.owner(layer);
        let visit = self.prepared.map(|prepared| prepared.visit(unit.index)).transpose()?;
        self.engine.on_owner(owner, || {
            self.select(owner, unit)?;
            if !self.entered[unit.index] { self.enter(layer, unit, false)?; }
            let w = self.work[owner].context("Qwen unit attention workspace")?;
            let rows = Scalar::I32(unit.rows.len() as i32);
            let weights = &self.engine.weights.layers[layer];
            match weights.attention {
                Qwen4Attention::Gdn => self.engine.gdn(w, layer, weights, rows, "m4096", false)?,
                Qwen4Attention::Full => self.engine.full(w, layer, weights, rows, "m4096", &self.tables[unit.index], visit.as_ref())?,
            }
            self.engine.post_pre(w, self.current[unit.index][owner], weights, "mlp", rows)?;
            self.current[unit.index][owner] ^= 1;
            Ok(())
        })
    }
    fn local_ffn(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let owner = self.owner(layer);
        self.engine.on_owner(owner, || {
            self.select(owner, unit)?;
            self.engine.moe(self.workspace(owner)?, layer, &self.engine.weights.layers[layer],
                unit.rows.len(), Scalar::I32(unit.rows.len() as i32), false)
        })?;
        self.finish_ffn(layer, unit)
    }
    fn send_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<Self::Ticket> {
        let owner = self.owner(layer);
        self.engine.on_owner(owner, || {
            self.select(owner, unit)?;
            let w = self.work[owner].context("Qwen unit send workspace")?;
            let rows = Scalar::I32(unit.rows.len() as i32);
            self.engine.moe_front(w, layer, &self.engine.weights.layers[layer], unit.rows.len(), rows)?;
            if owner == 1 {
                self.engine.on_owner(0, || self.select(0, unit))?;
                return self.engine.remote_wave_send(w, self.work[0].context("Qwen unit landing workspace")?,
                    layer, unit.rows.len(), rows, false, self.transports.get_mut(0)
                        .context("Qwen unit Spark landing link")?, unit.reply_origins()?);
            }
            self.engine.on_owner(0, || self.engine.wave_send(self.work[0].context("Qwen unit landing workspace")?,
                layer, unit.rows.len(), rows, false, self.transports.get_mut(0)
                    .context("Qwen unit Spark landing link")?, unit.reply_origins()?))
        })
    }
    fn land_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit, ticket: Self::Ticket) -> Result<()> {
        let owner = self.owner(layer);
        self.engine.on_owner(owner, || {
            self.select(owner, unit)?;
            let w = self.work[owner].context("Qwen unit land workspace")?;
            if owner == 1 { self.engine.on_owner(0, || self.select(0, unit))?; }
            self.engine.on_owner(0, || self.engine.wave_land(self.work[0].context("Qwen unit landing workspace")?,
                layer, unit.rows.len(), ticket, self.transports.get_mut(0).context("Qwen unit Spark landing link")?))?;
            if owner == 1 { self.engine.remote_return(owner, self.work[0].context("Qwen unit landing workspace")?, w, unit.rows.len())?; }
            Ok(())
        })?;
        self.finish_ffn(layer, unit)
    }
    fn end_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let engine = self.engine;
        engine.on_owner(0, || {
            self.select(0, unit)?;
            let w = self.workspace(0)?;
            let cur = self.current[unit.index][0];
            if let Some(terminal) = &w.terminal_streams {
                let stride = HC * engine.cfg.hidden * 2;
                let bytes = unit.rows.len() * stride;
                let src = w.live_buffer(&w.streams[cur], stride);
                let dst = Qwen4Engine::region(terminal, unit.rows.start * stride, bytes);
                // SAFETY: unit owns its slot and distinct admitted terminal span.
                unsafe { crate::shared::memory::device::copy_device_ordered(engine.library, dst, src, bytes, engine.execution_stream())?; }
            }
            let first = self.tokens.len() - self.logit_rows;
            let count = unit.rows.end.saturating_sub(unit.rows.start.max(first));
            if count > 0 && engine.weights.layers.len() == engine.cfg.layers {
                let offset = unit.rows.start.max(first) - first;
                if let Some(scoring) = self.scoring {
                    engine.record_head(w, &w.streams[cur], unit.rows.len(), count,
                        crate::shared::probe::ScoringRows { position: scoring.position + offset, ..scoring })?;
                } else {
                    w.logit_offset.set(offset);
                    engine.head(w, &w.streams[cur], unit.rows.len(), Scalar::I32(unit.rows.len() as i32), count)?;
                }
            }
            engine.last_streams.set((false, cur));
            Ok(())
        })
    }
    fn commit_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> { Ok(()) }
}

fn slice_forced_bytes(
    forced: Forced<'_>,
    layer: usize,
    row_start: usize,
    row_end: usize,
    total_rows: usize,
    stream_row_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    let Some(f) = forced else { return Ok(None); };
    let Some(bytes) = f(layer) else { return Ok(None); };
    let expected = total_rows
        .checked_mul(stream_row_bytes)
        .with_context(|| format!("Qwen4 forced row bytes overflow ({total_rows} * {stream_row_bytes})"))?;
    let start = row_start
        .checked_mul(stream_row_bytes)
        .with_context(|| format!("Qwen4 forced row start overflow ({row_start} * {stream_row_bytes})"))?;
    let end = row_end
        .checked_mul(stream_row_bytes)
        .with_context(|| format!("Qwen4 forced row end overflow ({row_end} * {stream_row_bytes})"))?;
    if bytes.len() != expected {
        return Ok(Some(bytes));
    }
    ensure!(
        start <= end && end <= bytes.len(),
        "Qwen4 forced row slice {start}..{end} outside {} B",
        bytes.len()
    );
    Ok(Some(bytes[start..end].to_vec()))
}

fn bms_split_head_rows(lead: usize, total: usize, logit_rows: usize) -> (usize, usize, usize) {
    let head_first = total.saturating_sub(logit_rows);
    let first_head = lead.saturating_sub(head_first);
    let second_head = total.saturating_sub(head_first.max(lead));
    (first_head, second_head, first_head)
}

fn packed_upload_error(error: anyhow::Error) -> anyhow::Error {
    use crate::shared::experts::rtx::pair::{RecoverableStepError, Recovery};
    if error.is::<crate::shared::token_table::UploadPressure>() {
        RecoverableStepError::new(Recovery::PackedMetadata, error.to_string()).into()
    } else {
        error
    }
}

fn validate_prefill_span(rows: usize, start: usize, admitted_span: usize, max_context: usize) -> Result<()> {
    ensure!(rows > 0 && rows <= admitted_span
        && start.checked_add(rows).is_some_and(|end| end <= max_context),
        "prefill of {rows} rows at {start} exceeds admitted span {admitted_span} or context {max_context}");
    Ok(())
}

pub(super) fn validate_mtp_owner0(
    active_owner: usize,
    current_device: i32,
    owner0_device: i32,
    active_stream: *mut c_void,
    owner0_stream: *mut c_void,
    op: &str,
) -> Result<()> {
    ensure!(
        active_owner == 0,
        "Qwen MTP {op} must execute on owner 0, got active owner {active_owner}"
    );
    ensure!(
        current_device == owner0_device,
        "Qwen MTP {op} active CUDA device {current_device} differs from owner 0 device {owner0_device}"
    );
    ensure!(
        active_stream == owner0_stream,
        "Qwen MTP {op} execution stream differs from owner 0 stream"
    );
    Ok(())
}

pub(super) fn validate_download_buffer(
    buffer_device: i32,
    stream_device: i32,
    requested: usize,
    buffer_bytes: usize,
) -> Result<()> {
    ensure!(
        buffer_device == stream_device,
        "Qwen download buffer device {buffer_device} differs from active stream device {stream_device}"
    );
    ensure!(
        requested <= buffer_bytes,
        "Qwen download of {requested} bytes exceeds buffer extent {buffer_bytes}"
    );
    Ok(())
}

pub(super) const fn decode_cap_for(decode_rows: usize) -> &'static str {
    if decode_rows <= DECODE_ROWS { "m64" } else { "m128" }
}

pub(super) fn kv_program_name(
    arch: Qwen4Architecture,
    kv_format: cuteafd_core::GqaRowServingLayout,
    stem: &str,
) -> String {
    format!("{}{stem}{}", prefix(arch), kv_format.program_suffix())
}

pub(super) fn layer_program_name(arch: Qwen4Architecture, w8: bool, stem: &str, cap: &str) -> String {
    let namespace = prefix(arch);
    if w8 {
        format!("{namespace}{stem}_w8_{cap}")
    } else {
        format!("{namespace}{stem}_{cap}")
    }
}

/// Largest live verify batch width whose forward math is guaranteed bitwise identical
/// to serial 1-row decode (`verify_device(..., false)`).
///
/// - `Qwen4Architecture::Moe`: every operator (including `qwen4moe_ple_fp8`, which uses
///   `TmaBf16Projection(..., tiles_by_rows=())`, direct-reduction `qwen4moe_sparse_gqa`,
///   static-capacity `qwen4moe_w8a8`, and split-K-disabled `VocabularyHead::launch_tensor_invariant`)
///   uses one row-count-invariant accumulation order across all `1..=DECODE_ROWS`.
/// - FlashNext retains its qualified 24-row PLE verify ceiling. Its dedicated decode/verify
///   PLE export uses singleton SIMT at every row count; packed prefill keeps its routed projection.
pub(super) fn exact_verify_rows(arch: Qwen4Architecture, has_ple: bool) -> usize {
    match arch {
        Qwen4Architecture::Moe => DECODE_ROWS,
        Qwen4Architecture::FlashNext => super::programs::ple_packed_cap(DECODE_ROWS, has_ple),
    }
}

pub(super) fn validate_moe_mtp_mode(
    arch: Qwen4Architecture,
    is_tp2: bool,
    draft_experts_present: bool,
    mtp_present: bool,
) -> Result<()> {
    if arch == Qwen4Architecture::Moe {
        ensure!(
            !is_tp2,
            "Qwen4 MoE native MTP runs Whole on rank 0; TP2 MTP experts are disallowed"
        );
        ensure!(
            draft_experts_present == mtp_present,
            "Qwen4 MoE hybrid MTP presence ({mtp_present}) disagrees with Placement::draft_experts ({draft_experts_present})"
        );
    }
    Ok(())
}

#[cfg(test)]
mod gather_recovery_tests {
    /// #1817: every Qwen submission boundary takes the request-local path,
    /// and host-gather recovery is refused unless one owner holds no peer or
    /// Spark work (TP2 and Spark retire terminally; #1842).
    #[test]
    fn qwen_boundaries_recover_host_gathers_only_without_peer_or_spark_work() {
        let source = include_str!("engine.rs");
        let body = source.split("\n#[cfg(test)]\nmod gather_recovery_tests").next().unwrap();
        assert!(!body.contains("pair::submit(") && !body.contains("pair::submit_scoped("));
        assert_eq!(body.matches("pair::submit_recoverable(|| self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(),").count(), 4);
        assert_eq!(body.matches("pair::submit_recoverable(|| self.require_live(), |kind| {").count(), 1);
        let commit = source.split_once("\nimpl crate::shared::bms_seal::BmsPageSealer for Qwen4Engine").unwrap().1
            .split_once("impl Drop for Qwen4Engine").unwrap().0;
        assert_eq!(commit.matches("pair::submit_recoverable(|| self.require_live(), |kind| {").count(), 1);
        assert!(commit.find("validate_prepared_commit").unwrap() < commit.find("plan_commit(seals)").unwrap());
        assert!(commit.find("plan_commit(seals)").unwrap() < commit.find("pair::submit_recoverable").unwrap());
        assert!(commit.find("issued.set(true)").unwrap() < commit.find("sealer.issue(plan)").unwrap());
        assert!(commit.contains("scope.seal_commit()?"));
        let prepared = body.split_once("    fn prefill_prepared(").unwrap().1.split_once("    /// Ensure the prefill workspace").unwrap().0;
        assert!(prepared.find("plan_prepared_prefill").unwrap() < prepared.find("plan_prefill(&refs)").unwrap());
        assert!(prepared.find("plan_prefill(&refs)").unwrap() < prepared.find("pair::submit_recoverable").unwrap());
        assert!(prepared.find("issued.set(true)").unwrap() < prepared.find("sealer.issue(plan)").unwrap());
        assert!(prepared.find("scope.finish()?").unwrap() > prepared.find("self.prefill_device_split").unwrap());
        assert!(!prepared.contains("self.prefill_device(placement"));
        assert!(prepared.contains("ensure!(!issued.get()"));
        let cancel = body.split("    fn cancel_submission(").nth(1).unwrap().split("    pub fn drain_state(").next().unwrap();
        assert!(cancel.contains("self.gdn_banks.len() == 1 && self.hops.is_none()"));
        assert!(cancel.contains("!self.has_sparks()"));
        // Drop tickets, drain the consumers, then the table's own copies, then the graph boundary.
        let order = ["self.ple_pending.borrow_mut().take()", "self.drain_state()?", "ple.mapped().drain()?",
            "w.terminal_valid.set(false)", "cycles.abandon()"];
        let at: Vec<_> = order.iter().map(|needle| cancel.find(needle).unwrap_or_else(|| panic!("{needle}"))).collect();
        assert!(at.windows(2).all(|pair| pair[0] < pair[1]), "cancellation order {at:?}");
    }

    #[test]
    fn qwen_graph_boundary_records_without_a_host_drain() {
        let source = include_str!("engine.rs");
        let completed = source.split("    fn graph_completed(").nth(1).unwrap()
            .split("    /// Attribute the whole step's replay work").next().unwrap();
        assert!(completed.contains("cycles.complete()"));
        assert!(!completed.contains("drain_state") && !completed.contains("observe_completed"));
        let step = source.split("    fn step(").nth(1).unwrap().split("    fn step_inner(").next().unwrap();
        assert!(step.find("self.begin_graph_cycle()?").unwrap() < step.find("self.step_inner(").unwrap());
        assert!(step.find("self.step_inner(").unwrap() < step.find("self.graph_completed()?").unwrap());
    }
}

#[cfg(test)]
mod prepared_bms_contract_tests {
    use super::*;
    use crate::shared::bms_seal::{BmsSeal, FROM_STAGING};
    #[test]
    fn prepared_qwen_prefill_plans_all_members_and_refuses_bad_empty_seal_geometry() -> Result<()> {
        let hf = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let mut p = Qwen4Placement::new((1..34).collect(), 3, NgramHistory(vec![0]));
        p.len = 63;
        let shape = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2752, waves: 3 };
        let plan = plan_prepared_prefill(&p, 8256, 8256, 32768, Some(shape), true,
            cfg.layers, cfg.layers, 8, 256, 64)?;
        assert_eq!(plan.members.len(), 4);
        assert_eq!(plan.units.as_ref().unwrap().last().unwrap().slot, 0);
        assert_eq!(plan.members[0].unit, 63..64);
        assert_eq!(plan.members.last().unwrap().unit.end, 8319);
        let partial = plan_prepared_prefill(&p, 65, 8256, 32768, Some(shape), false,
            4, cfg.layers, 8, 256, 64)?;
        assert_eq!(partial.lead, Some(1));
        assert_eq!(partial.members.len(), 1);
        assert_eq!(partial.members[0].call_end, 128);
        let full = plan_prepared_prefill(&p, 65, 8256, 32768, Some(shape), false,
            cfg.layers, cfg.layers, 8, 256, 64)?;
        assert_eq!(full.members.len(), 2);
        assert_eq!(full.members[1].unit, 64..128);
        // Partial GDN-only multi-unit still executes every member (unlike direct cut).
        let gdn = plan_prepared_prefill(&p, 8256, 8256, 32768, Some(shape), true, 3, cfg.layers, 8, 256, 64)?;
        assert_eq!(gdn.members.len(), plan.members.len());
        p.len = 0;
        assert!(plan_prepared_prefill(&p, 1, 8256, 32768, Some(shape), false, 3, cfg.layers, 8, 256, 64)?.members[0].sealer.is_empty());
        p.pages[0] += 1;
        assert!(plan_prepared_prefill(&p, 1, 8256, 32768, Some(shape), false, 3, cfg.layers, 8, 256, 64).is_err());
        p.pages[0] -= 1;
        p.slot = 8;
        assert!(plan_prepared_prefill(&p, 1, 8256, 32768, Some(shape), false, 3, cfg.layers, 8, 256, 64).is_err());
        p.slot = 3;
        p.units[1] = p.units[0];
        assert!(plan_prepared_prefill(&p, 1, 8256, 32768, Some(shape), false, 3, cfg.layers, 8, 256, 64).is_err());
        Ok(())
    }

    #[test]
    fn flashnext_prepared_prefill_covers_direct_hooks_and_wave_reuse() -> Result<()> {
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let mut p = Qwen4Placement::new((1..18).collect(), 3, NgramHistory(vec![0; cfg.ngram_size.saturating_sub(1)]));
        p.len = 63;
        let span = 4096;
        let direct = plan_prepared_prefill(&p, span, span, 32768, None, false,
            cfg.layers, cfg.layers, 8, 128, 32)?;
        assert_eq!(direct.lead, Some(1));
        assert_eq!(direct.members.iter().map(|m| m.unit.clone()).collect::<Vec<_>>(), [63..64, 64..4159]);
        let shaped = plan_prepared_prefill(&p, span, span, 32768,
            Some(cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2048, waves: 2 }),
            true, cfg.layers, cfg.layers, 8, 128, 32)?;
        let units = shaped.units.as_ref().context("wave units")?;
        assert_eq!(units.iter().map(|u| u.slot).collect::<Vec<_>>(), [0, 1, 0]);
        // Same completed Whole256 subpages, regardless of unit-local row origins.
        let sealed_pages = |plan: &PreparedPrefillPlan| {
            let mut pages = plan.members.iter().flat_map(|m| m.sealer.lists().into_iter().flatten())
                .map(|seal| (seal.unit, seal.row)).collect::<Vec<_>>();
            pages.sort_unstable();
            pages
        };
        let pages = sealed_pages(&direct);
        assert_eq!(pages.len(), 64);
        assert_eq!(pages, sealed_pages(&shaped));
        assert!(pages.windows(2).all(|pair| pair[0] != pair[1]));
        // A diagnostic without any full layer returns after its leading direct
        // chunk. Do not demand a visit to later pages it never executes.
        let first_full = cfg.attention.iter().position(|&a| a == Qwen4Attention::Full).context("first full")?;
        let partial = plan_prepared_prefill(&p, span, span, 32768, None, false,
            first_full, cfg.layers, 8, 128, 32)?;
        assert_eq!(partial.members.len(), 1);
        assert_eq!(partial.members[0].unit, 63..64);
        assert!(plan_prepared_prefill(&p, span + 1, span, 32768, None, false, cfg.layers, cfg.layers, 8, 128, 32).is_err());
        p.len = 0;
        p.pages[0] += 1;
        // Even short calls with no completed page must reject an invalid table.
        assert!(plan_prepared_prefill(&p, 1, span, 32768, None, false, cfg.layers, cfg.layers, 8, 128, 32).is_err());
        Ok(())
    }

    #[test]
    fn prepared_qwen_commit_checks_whole256_one_page_per_slot_even_without_consumers() -> Result<()> {
        let a = BmsSeal { slot: 3, unit: 7, row: 192, start: FROM_STAGING };
        validate_prepared_commit(&[], 8, 32, 8)?;
        validate_prepared_commit(&[a, BmsSeal { slot: 4, row: 0, ..a }], 8, 32, 8)?;
        for bad in [BmsSeal { row: 256, ..a }, BmsSeal { row: 1, ..a }, BmsSeal { slot: 8, ..a },
            BmsSeal { unit: 8, ..a }, BmsSeal { start: 0, ..a }] {
            assert!(validate_prepared_commit(&[bad], 8, 32, 8).is_err());
        }
        assert!(validate_prepared_commit(&[a, BmsSeal { row: 0, ..a }], 8, 32, 8).is_err());
        assert!(validate_prepared_commit(&[a, BmsSeal { slot: 4, ..a }], 8, 32, 8).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod prefill_unit_tests {
    use super::*;
    use crate::shared::prefill_pipeline::{prefill_schedule, sequence_units, FfnRoute, Step};
    use std::ops::Range;

    #[test]
    fn streamed_head_tiles_respect_the_existing_one_row_plane() -> Result<()> {
        for rows in [1usize, 63, 64, 65, 511, 4096, 8192] {
            for wanted in [1, rows.div_ceil(2), rows] {
                for capacity in [1, 64] {
                    let first = rows - wanted;
                    let mut positions = Vec::new();
                    for unit in sequence_units(rows, 2048, 1, 2)? {
                        let begin = unit.rows.start.max(first);
                        let count = unit.rows.end.saturating_sub(begin);
                        if count == 0 { continue; }
                        for span in crate::shared::probe::head_spans(count, capacity)? {
                            assert!(span.len() <= capacity);
                            positions.extend(span.map(|row| 1000 + begin - first + row));
                        }
                    }
                    assert_eq!(positions, (1000..1000 + wanted).collect::<Vec<_>>());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn remote_front_planes_align_odd_decode_and_prefill_rows() {
        for rows in [1usize, 41, 2752] {
            for bf16 in [false, true] {
                let bytes = remote_front_plane_bytes(rows, 2560, 10, bf16);
                assert!(bytes.iter().all(|bytes| bytes % 16 == 0));
                assert_eq!(bytes[1], (rows * 40).next_multiple_of(16));
                assert_eq!(bytes[2], bytes[1]);
                assert!(bytes[1] >= rows * 40 && bytes[1] < rows * 40 + 16);
            }
        }
    }

    #[test]
    fn dual_hybrid_uses_one_spark_link_on_the_landing_owner() {
        let source = include_str!("hybrid.rs");
        let links = source.split_once("        let mut transport = Vec::new();").unwrap().1
            .split_once("        Ok(engine::HybridExperts").unwrap().0;
        assert_eq!(links.matches("self.spark_link(args, &peers)").count(), 1);
        assert!(links.contains("devices[0].run("));
        assert!(!links.contains("for device in devices"));
        assert_eq!(cuteafd_loader_plan::plan::layout::spark_endpoints("qwen4", 1), 1);
        let source = include_str!("engine.rs");
        let begin = source.split_once("    fn remote_front(").unwrap().1.split_once("    fn remote_wave_send(").unwrap().0;
        assert!(begin.contains("peer.push_planes(1, 0"));
        assert!(begin.contains("peer.wait(0, 0)"));
        assert!(!begin.contains("synchronize"));
        assert!(!begin.contains("self.shared("));
        assert!(!begin.contains("source.shared"));
        assert!(begin.find("peer.signal(0, 0)").unwrap() < begin.find("peer.wait(1, 0)").unwrap());
        assert!(begin.find("peer.wait(1, 0)").unwrap() < begin.find("peer.push_planes(1, 0").unwrap());
    }

    #[test]
    fn remote_spark_send_precedes_shared_and_land_waits_for_both() {
        let source = include_str!("engine.rs");
        let send = source.split_once("    fn remote_wave_send(").unwrap().1
            .split_once("    fn remote_return(").unwrap().0;
        assert!(send.find("self.remote_front(").unwrap() < send.find("self.wave_send(").unwrap());
        assert!(send.find("self.wave_send(").unwrap() < send.find("self.shared(").unwrap());
        assert!(send.find("self.shared(").unwrap() < send.find("peer.push_planes(1, crate::shared::peer_split::DIRECT").unwrap());
        let land = source.split_once("    fn wave_land(").unwrap().1
            .split_once("    fn wave_staging_bytes(").unwrap().0;
        assert!(land.find("exchange.land(").unwrap() < land.find("exchange.reduce(").unwrap());
        assert!(land.find("peer.wait(0, crate::shared::peer_split::DIRECT)").unwrap() < land.find("exchange.reduce(").unwrap());
        let decode = source.split_once("    fn moe_experts(").unwrap().1
            .split_once("    fn remote_front(").unwrap().0;
        assert!(decode.find("self.remote_wave_send(").unwrap() < decode.rfind("self.wave_land(").unwrap());
        let prefill = source.split_once("impl crate::shared::prefill_pipeline::PrefillHooks for UnitHooks").unwrap().1;
        assert!(prefill.find("self.engine.remote_wave_send(").unwrap() < prefill.find("self.engine.wave_land(").unwrap());
    }

    #[test]
    fn single_owner_hooks_do_not_switch_the_cuda_device() {
        let source = include_str!("engine.rs");
        let owner = source.split_once("    fn on_owner<T>").unwrap().1
            .split_once("    fn workspace_slot(").unwrap().0;
        let single = owner.find("if self.gdn_banks.len() == 1 { return work(); }").unwrap();
        assert!(owner.find("self.gdn_banks.get(owner)").unwrap() < single,
            "invalid owner IDs must still refuse");
        assert!(single < owner.find("self.active_owner.replace(owner)").unwrap());
        assert!(single < owner.find("bank.device.run(work)").unwrap(),
            "single-device nested hooks must bypass CUDA get/set calls");
    }

    #[test]
    fn all_spark_units_upload_tables_only_at_the_original_five_hook_sites() {
        let source = include_str!("engine.rs");
        let hooks = source.split_once("impl<'a, 'w> UnitHooks<").unwrap().1
            .split_once("fn validate_prefill_span(").unwrap().0;
        let enter = hooks.split_once("    fn enter(").unwrap().1.split_once("    fn hop(").unwrap().0;
        assert!(!enter.contains("self.select("), "same-owner enter must not upload tables");
        for name in ["begin_unit", "attention", "send_experts", "land_experts", "end_unit"] {
            let body = hooks.split_once(&format!("    fn {name}(")).unwrap().1
                .split_once("\n    fn ").map_or_else(|| hooks.split_once(&format!("    fn {name}(")).unwrap().1,
                    |(body, _)| body);
            let remote_only = body.matches("|| self.select(0, unit)").count();
            assert_eq!(body.matches("self.select(").count() - remote_only, 1, "{name}");
        }
        let attention = hooks.split_once("    fn attention(").unwrap().1.split_once("    fn local_ffn(").unwrap().0;
        assert!(attention.find("self.select(").unwrap() < attention.find("self.enter(").unwrap());
        // Dev all-Spark: one begin/end per unit, attention/send/land per layer.
        // Pin each unit's ordered upload sites, including a fourth, 41-row tail.
        for (span, lengths) in [(8192, vec![2752, 2752, 2688]),
            (8297, vec![2752, 2752, 2752, 41])] {
            for waves in [1, 2, 3] {
                let mut units = sequence_units(span, 2752, 1, 48).unwrap();
                for unit in &mut units { unit.slot = unit.index % waves; }
                assert_eq!(units.iter().map(|unit| unit.rows.len()).collect::<Vec<_>>(), lengths);
                let schedule = prefill_schedule(&vec![FfnRoute::Spark; 48], &units, waves).unwrap();
                let mut actual = vec![Vec::new(); units.len()];
                for step in schedule {
                    let (unit, site, layer) = match step {
                        Step::Begin { unit } => (unit, "begin", None),
                        Step::Attention { unit, layer } => (unit, "attention", Some(layer)),
                        Step::Send { unit, layer } => (unit, "send", Some(layer)),
                        Step::Land { unit, layer } => (unit, "land", Some(layer)),
                        Step::End { unit } => (unit, "end", None),
                        Step::Commit { .. } => continue,
                        Step::Local { .. } => panic!("all-Spark unit dispatched a local FFN"),
                    };
                    actual[unit].push((site, layer, units[unit].rows.len()));
                }
                for (unit, sites) in actual.iter().enumerate() {
                    let rows = lengths[unit];
                    let mut expected = vec![("begin", None, rows)];
                    for layer in 0..48 {
                        expected.extend([("attention", Some(layer), rows),
                            ("send", Some(layer), rows), ("land", Some(layer), rows)]);
                    }
                    expected.push(("end", None, rows));
                    assert_eq!(*sites, expected, "span={span} waves={waves} unit={unit}");
                }
                assert_eq!(actual.iter().map(Vec::len).sum::<usize>(),
                    if span == 8297 { 584 } else { 438 });
            }
        }
    }

    #[test]
    fn streamed_scoring_preserves_units_and_consumes_head_before_reuse() {
        let source = include_str!("engine.rs");
        let units = source.split_once("    fn prefill_units_with(").unwrap().1
            .split_once("    pub fn configure_packing").unwrap().0;
        assert!(units.contains("let retained_rows = if scoring.is_some() { 1 } else { logit_rows }"));
        assert!(units.contains("sequence_units(t, shape.unit_rows as usize, 1, self.weights.layers.len())"));
        let head = source.split_once("    fn record_head(").unwrap().1.split_once("    /// FP32 logits").unwrap().0;
        assert!(head.contains("head_spans(logit_rows, w.logit_rows.min(DECODE_ROWS))"));
        assert!(head.find("self.mix_head").unwrap() < head.find("head_spans").unwrap());
        assert!(head.find("self.logits(").unwrap() < head.find("scoring.record(").unwrap());
        assert!(!head.contains("workspace("));
        let hooks = source.split_once("struct UnitHooks<").unwrap().1
            .split_once("fn validate_prefill_span(").unwrap().0;
        assert!(hooks.contains("engine.record_head(w, &w.streams[cur]"));
    }

    #[test]
    fn unit_tables_keep_absolute_addresses_and_reset_sequence_rows() -> Result<()> {
        for (start, count) in [0usize, 63, 255, 1023, 2047, 4093].into_iter()
            .flat_map(|start| [4096, 8192, 8256].map(|count| (start, count))) {
            let ple_rows = 16;
            let mut whole = StepTables { page_table: vec![9, 4, 7, 2], pool_table: vec![3, 8],
                page_width: 4, pool_width: 2, ..Default::default() };
            for row in 0..count {
                let position = start + row;
                whole.positions.push(position as i64);
                whole.rope_positions.push([position as i32, 2 * position as i32, 3 * position as i32]);
                whole.block_rope_positions.push([(position / BLOCK * BLOCK) as i32; 3]);
                whole.kv_slots.push((700 + position) as i64);
                whole.pool_slots.push(if position % BLOCK == BLOCK - 1 { (position / BLOCK) as i64 } else { -1 });
                whole.slots.push(5);
                whole.seq_first.push(0);
                whole.cache_lengths.push(((position + 1) / BLOCK) as i32);
                whole.ple_ids.extend((0..ple_rows).map(|head| (position * ple_rows + head) as i64));
            }
            for width in [512, 1024, 2048, 2752, 4096] {
                for unit in sequence_units(count, width, 1, 48)? {
                    let rows = unit.rows;
                    let local = whole.unit(rows.clone(), ple_rows, 2051);
                    assert_eq!(local.positions, whole.positions[rows.clone()]);
                    assert_eq!(local.rope_positions, whole.rope_positions[rows.clone()]);
                    assert_eq!(local.block_rope_positions, whole.block_rope_positions[rows.clone()]);
                    assert_eq!(local.kv_slots, whole.kv_slots[rows.clone()]);
                    assert_eq!(local.pool_slots, whole.pool_slots[rows.clone()]);
                    assert_eq!(local.slots, whole.slots[rows.clone()]);
                    assert_eq!(local.cache_lengths, whole.cache_lengths[rows.clone()]);
                    assert_eq!(local.ple_ids, whole.ple_ids[rows.start * ple_rows..rows.end * ple_rows]);
                    assert_eq!(local.page_table, whole.page_table);
                    assert_eq!(local.pool_table, whole.pool_table);
                    assert_eq!((local.page_width, local.pool_width), (whole.page_width, whole.pool_width));
                    assert_eq!((local.page_stride, local.pool_stride), (0, 0));
                    assert_eq!(local.long, local.positions.iter().any(|&p| p + 1 > 2051));
                    assert_eq!(local.seq_first, vec![0; rows.len()]);
                    // A whole-step view would leave negative first-row indices
                    // at every nonzero cut; GDN/PLE must see a new local row 0.
                    if rows.start > 0 { assert_ne!(local.seq_first[0], whole.seq_first[rows.start] - rows.start as i32); }
                    assert!(!local.decode && !local.spec);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_workspace_allocations_equal_shared_admission_for_all_wave_counts() -> Result<()> {
        let mut config = cuteafd_loader_placement::plan::testing::qwen4_config(48);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
        config["text_config"]["ple_embed_dim"] = 2560.into();
        config["text_config"]["ngram_size"] = 3.into();
        config["text_config"]["heads_per_ngram"] = 8.into();
        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
        let moe = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        // Both architectures allocate their step workspace through the one `workspace_rows`.
        for cfg in [Qwen4Config::from_hf(&config)?, Qwen4Config::from_moe_hf(&moe)?] {
            prefill_workspace_allocations_equal_shared_admission(&cfg)?;
        }
        Ok(())
    }

    fn prefill_workspace_allocations_equal_shared_admission(cfg: &Qwen4Config) -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::qwen_admission, serving_capacity::qwen_graphs::QwenAdmissionInputs};
        let (h, heads, hd, topk) = (cfg.hidden as u64, cfg.heads as u64, cfg.head_dim as u64, cfg.topk as u64);
        for (rows, waves) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4), (512, 4)] {
            let shape = PrefillShape { unit_rows: rows, waves }.validate()?;
            for mtp in [false, true] {
                for mapped in [None, Some(160u64), Some(320)] {
                    let span = shape.slot_rows();
                    // Mirror workspace_rows allocations, independently of the loader's
                    // workspace formula: live planes use span, all hook scratch uses rows.
                    let mut buffers = vec![span * 4 * h * 2, span * 4 * h * 2, span * 4 * 2,
                        span * h * 2, span * h * 2, span * h * 2, rows * h * 2,
                        rows * heads * hd * 2, rows * heads * hd * 2,
                        rows * cfg.index_heads as u64 * INDEX_DIM as u64 * 2, rows * heads * hd * 2,
                        rows * (cfg.index_budget / BLOCK) as u64 * 4, rows * SPARSE_TOPK as u64 * 4,
                        rows * 4, 0, 0, cfg.vocab_size as u64 * 4,
                        rows * cfg.experts as u64 * 4, rows * topk * 4, rows * topk * 4,
                        rows * (h + h / 32), rows * 4, 8, 8, VOCABULARY_HEAD_WORKSPACE as u64];
                    let tables = super::super::admission::StepTableBytes::new(rows as usize, false, 0, 0, cfg.ple_rows())?;
                    buffers.extend([tables.positions, tables.rope_positions, tables.block_rope_positions,
                        tables.kv_slots, tables.slots, tables.seq_first, tables.pool_slots,
                        tables.cache_lengths, tables.page_table, tables.pool_table, tables.ple_ids, tables.ids]
                        .map(|bytes| bytes as u64));
                    buffers.push(rows * 4); // Immutable sequence-local zero origins for packed attention.
                    if let Some(width) = mapped {
                        buffers.extend([rows * cfg.ple_rows() as u64 * 8, span * cfg.ple_rows() as u64 * width]);
                    }
                    if mtp { buffers.push(span * 4 * h * 2); }
                    let runtime = buffers.into_iter().map(|bytes| bytes.max(256)).sum::<u64>();
                    let admitted = qwen_admission(&QwenAdmissionInputs {
                        cfg, layers: cfg.layers, mtp,
                        kv_format: cuteafd_core::GqaRowServingLayout::Fp8, manifest: None,
                        prefill_rows: span, prefill_shape: Some(shape), slots: 8, mark_bytes: 0,
                        ple: mapped.map(|width| (width, width == 160)),
                        future_expert_bytes: 0, headroom: 0, decode_rows: 64,
                    })?;
                    let planned = admitted.items.iter().find(|item| item.1 == "prefill step").unwrap().2;
                    assert_eq!(planned, runtime, "{shape:?}, MTP {mtp}, PLE {mapped:?}");
                    if mtp {
                        // Standalone MTP prefill workspace omits unused PLE gather storage and terminal rows.
                        let mut mtp_buffers = vec![rows * 4 * h * 2, rows * 4 * h * 2, rows * 4 * 2,
                            rows * h * 2, rows * h * 2, rows * h * 2, rows * h * 2,
                            rows * heads * hd * 2, rows * heads * hd * 2,
                            rows * cfg.index_heads as u64 * INDEX_DIM as u64 * 2, rows * heads * hd * 2,
                            rows * (cfg.index_budget / BLOCK) as u64 * 4, rows * SPARSE_TOPK as u64 * 4,
                            rows * 4, 0, 0, cfg.vocab_size as u64 * 4,
                            rows * cfg.experts as u64 * 4, rows * topk * 4, rows * topk * 4,
                            rows * (h + h / 32), rows * 4, 8, 8, VOCABULARY_HEAD_WORKSPACE as u64];
                        mtp_buffers.extend([tables.positions, tables.rope_positions, tables.block_rope_positions,
                            tables.kv_slots, tables.slots, tables.seq_first, tables.pool_slots,
                            tables.cache_lengths, tables.page_table, tables.pool_table, tables.ple_ids, tables.ids]
                            .map(|bytes| bytes as u64));
                        mtp_buffers.push(rows * 4);
                        let mtp_runtime = mtp_buffers.into_iter().map(|bytes| bytes.max(256)).sum::<u64>();
                        let mtp_planned = admitted.items.iter().find(|item| item.1 == "prefill MTP step").unwrap().2;
                        assert_eq!(mtp_planned, mtp_runtime, "MTP prefill {shape:?}, PLE {mapped:?}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn diagnostic_prefill_cannot_exceed_its_admitted_terminal_and_logit_span() -> Result<()> {
        let admitted = 16384;
        validate_prefill_span(admitted, 7, admitted, 32768)?;
        assert!(validate_prefill_span(admitted + 1, 7, admitted, 32768).is_err());
        assert!(validate_prefill_span(512, usize::MAX, admitted, usize::MAX).is_err());
        assert!(validate_prefill_span(0, 0, admitted, 32768).is_err());
        Ok(())
    }

    #[test]
    fn ple_staging_ring_slots_are_disjoint_and_cover_every_live_wave() {
        // Both Qwen4 MoE (ple_rows=16, row_bytes=128) and FlashNext (ple_rows=16, row_bytes=160).
        for (ple_rows, row_bytes) in [(16usize, 128usize), (16, 160), (16, 320)] {
            for (unit_rows, waves) in [(64usize, 1usize), (128, 1), (4096, 1), (4096, 2), (2752, 3), (2048, 4)] {
                let total_bytes = unit_rows * waves * ple_rows * row_bytes;
                let mut covered: Vec<std::ops::Range<usize>> = Vec::with_capacity(waves);
                for slot in 0..waves {
                    let row_offset = Workspace::unit_offset(slot, unit_rows);
                    let (offset, bytes) = Workspace::ple_slot_range(row_offset, unit_rows, ple_rows, row_bytes);
                    assert_eq!(bytes, unit_rows * ple_rows * row_bytes);
                    assert!(offset + bytes <= total_bytes);
                    let range = offset..offset + bytes;
                    for prev in &covered {
                        assert!(prev.end <= range.start || range.end <= prev.start,
                            "overlapping PLE ring slots {prev:?} and {range:?}");
                    }
                    covered.push(range);
                }
                assert_eq!(covered.first().unwrap().start, 0);
                assert_eq!(covered.last().unwrap().end, total_bytes);
                assert!(covered.windows(2).all(|pair| pair[0].end == pair[1].start));
            }
        }
    }

    #[test]
    fn tp2_rank_ple_workspace_gates_on_rank_ple_ownership_and_fails_closed() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen_step_workspace_requests;
        use std::collections::BTreeMap;

        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        assert_eq!(cfg.layers, 40);
        // Checkpoint `ple_layer_ids: [2]` maps to 0-based decoder layer 1.
        assert_eq!(cfg.ple_layers, vec![1]);

        let manifest_rows: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"
        ))?;
        let scratch_by_name: BTreeMap<String, usize> = manifest_rows.iter().map(|entry| {
            let name = entry["name"].as_str().unwrap().to_owned();
            let bytes = entry["scratch"].get("scratch").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            (name, bytes)
        }).collect();
        let max_scratch = |names: &[String]| -> usize {
            names.iter().map(|name| *scratch_by_name.get(name).unwrap_or_else(|| panic!("missing {name}"))).max().unwrap_or(0)
        };

        // 2x RTX TP2 layout matching Gate B1: layers 0..16 on rank 0, 16..40 on rank 1.
        let owners_r0_ple: Vec<usize> = (0..cfg.layers).map(|layer| usize::from(layer >= 16)).collect();
        let state_map = hybrid_state_map(&cfg, &cfg.attention, Some(Qwen4Attention::Full), &owners_r0_ple, 2)?;
        let row_bytes = cfg.ple_dim / cfg.ple_rows();
        assert_eq!((cfg.ple_rows(), row_bytes), (16, 128));
        let engine_ple = Some(WorkspacePle { fp8: true, row_bytes });

        // Exact predicate parity with `moe_plan.rs:2121-2122`:
        // `let ple = cfg.ple_layers.iter().any(|&layer| owners[layer] == rank);`
        for rank in 0..2 {
            let planner_ple = cfg.ple_layers.iter().any(|&layer| owners_r0_ple[layer] == rank);
            assert_eq!(owner_has_ple(&cfg.ple_layers, &state_map, rank), planner_ple);
            assert_eq!(
                workspace_ple_for_owner(&cfg.ple_layers, &state_map, rank, engine_ple, false),
                if planner_ple { engine_ple } else { None },
            );
            // Standalone MTP prefill workspace never attaches PLE on any rank.
            assert_eq!(
                workspace_ple_for_owner(&cfg.ple_layers, &state_map, rank, engine_ple, true),
                None,
            );
        }

        let r0_ple = workspace_ple_for_owner(&cfg.ple_layers, &state_map, 0, engine_ple, false);
        let r1_ple = workspace_ple_for_owner(&cfg.ple_layers, &state_map, 1, engine_ple, false);
        assert_eq!(r0_ple, engine_ple);
        assert_eq!(r1_ple, None);

        // Decode workspace: rank 0 includes `qwen4moe_ple_fp8` (234,881,024 B);
        // rank 1 omits it and drops back to `qwen4moe_hc_pre` (139,493,376 B), zero PLE inflation.
        for decode_rows in [64usize, 128] {
            let (r0_names, _) = workspace_scratch_programs(
                Qwen4Architecture::Moe, true, decode_rows, GqaRowServingLayout::Fp8, r0_ple, false, false, StepLayers::Whole,
            )?;
            let (r1_names, _) = workspace_scratch_programs(
                Qwen4Architecture::Moe, true, decode_rows, GqaRowServingLayout::Fp8, r1_ple, false, false, StepLayers::Whole,
            )?;
            assert!(r0_names.iter().any(|n| n == "qwen4moe_ple_fp8"));
            assert!(!r1_names.iter().any(|n| n == "qwen4moe_ple_fp8"));
            assert_eq!(max_scratch(&r0_names), 234_881_024);
            assert_eq!(max_scratch(&r1_names), 139_493_376);
            assert_eq!(max_scratch(&r0_names) - max_scratch(&r1_names), 95_387_648);

            // Rank 1 decode workspace omits both `ple_rows` and `local` PLE IDs.
            let r0_req = qwen_step_workspace_requests(
                &cfg, decode_rows as u64, 1, true, 0,
                r0_ple.map(|p| p.row_bytes as u64), max_scratch(&r0_names) as u64, 0,
            );
            let r1_req = qwen_step_workspace_requests(
                &cfg, decode_rows as u64, 1, true, 0,
                r1_ple.map(|p| p.row_bytes as u64), max_scratch(&r1_names) as u64, 0,
            );
            let ple_staging = decode_rows as u64 * cfg.ple_rows() as u64 * (8 + row_bytes as u64);
            assert_eq!(r0_req.activation.len() - r1_req.activation.len(), 2);
            assert_eq!(r0_req.bytes() - r1_req.bytes(), 95_387_648 + ple_staging);
        }

        // Prefill workspace: rank 1 omits `qwen4moe_ple_fp8`, `ple_rows`, and `local` PLE IDs;
        // MTP-only prefill also omits PLE and fails closed if handed `ple: Some(...)`.
        let (prefill_r1_names, _) = workspace_scratch_programs(
            Qwen4Architecture::Moe, false, 64, GqaRowServingLayout::Fp8, r1_ple, false, false, StepLayers::Whole,
        )?;
        assert!(!prefill_r1_names.iter().any(|n| n == "qwen4moe_ple_fp8"));
        let (mtp_names, _) = workspace_scratch_programs(
            Qwen4Architecture::Moe, false, 64, GqaRowServingLayout::Fp8, None, true, false, StepLayers::Whole,
        )?;
        assert!(!mtp_names.iter().any(|n| n == "qwen4moe_ple_fp8"));
        assert!(workspace_scratch_programs(
            Qwen4Architecture::Moe, false, 64, GqaRowServingLayout::Fp8, engine_ple, true, false, StepLayers::Whole,
        ).is_err());

        let prefill_r0_req = qwen_step_workspace_requests(
            &cfg, 4096, 1, false, 0, r0_ple.map(|p| p.row_bytes as u64), 310_230_016, 0,
        );
        let prefill_r1_req = qwen_step_workspace_requests(
            &cfg, 4096, 1, false, 0, r1_ple.map(|p| p.row_bytes as u64), 310_230_016, 0,
        );
        assert_eq!(prefill_r0_req.activation.len() - prefill_r1_req.activation.len(), 2);
        assert_eq!(
            prefill_r0_req.bytes() - prefill_r1_req.bytes(),
            4096 * cfg.ple_rows() as u64 * (8 + row_bytes as u64),
        );

        // Also cover explicit `ple_layers = [2]` (0-based) and inverted ownership where rank 1 owns PLE.
        assert!(owner_has_ple(&[2], &state_map, 0));
        assert!(!owner_has_ple(&[2], &state_map, 1));
        let owners_r1_ple: Vec<usize> = (0..cfg.layers).map(|layer| usize::from(layer >= 1)).collect();
        let state_map_r1 = hybrid_state_map(&cfg, &cfg.attention, Some(Qwen4Attention::Full), &owners_r1_ple, 2)?;
        assert_eq!(workspace_ple_for_owner(&cfg.ple_layers, &state_map_r1, 0, engine_ple, false), None);
        assert_eq!(workspace_ple_for_owner(&cfg.ple_layers, &state_map_r1, 1, engine_ple, false), engine_ple);

        // FlashNext non-PLE rank omits both `qwen4_ple_fp8` and `qwen4_ple_bf16` scratch.
        let (flash_r0_fp8, _) = workspace_scratch_programs(
            Qwen4Architecture::FlashNext, true, 64, GqaRowServingLayout::Fp8,
            Some(WorkspacePle { fp8: true, row_bytes: 160 }), false, false, StepLayers::Whole,
        )?;
        let (flash_r0_bf16, _) = workspace_scratch_programs(
            Qwen4Architecture::FlashNext, true, 64, GqaRowServingLayout::Fp8,
            Some(WorkspacePle { fp8: false, row_bytes: 320 }), false, false, StepLayers::Whole,
        )?;
        let (flash_r1_none, _) = workspace_scratch_programs(
            Qwen4Architecture::FlashNext, true, 64, GqaRowServingLayout::Fp8, None, false, false, StepLayers::Whole,
        )?;
        let ple_names = |names: Vec<String>| names.into_iter().filter(|n| n.starts_with("qwen4_ple_")).collect::<Vec<_>>();
        assert_eq!(ple_names(flash_r0_fp8), ["qwen4_ple_fp8_decode"]);
        assert_eq!(ple_names(flash_r0_bf16), ["qwen4_ple_bf16_decode"]);
        assert!(ple_names(flash_r1_none).is_empty());

        // Fail-closed runtime PLE guard: non-PLE ranks and workspaces without `ple_rows` are rejected.
        validate_rank_ple_access(&cfg.ple_layers, &state_map, 0, true, "finish_ple")?;
        validate_rank_ple_access(&cfg.ple_layers, &state_map, 0, true, "ple")?;
        assert!(validate_rank_ple_access(&cfg.ple_layers, &state_map, 0, false, "finish_ple").is_err());
        assert!(validate_rank_ple_access(&cfg.ple_layers, &state_map, 1, false, "finish_ple").is_err());
        assert!(validate_rank_ple_access(&cfg.ple_layers, &state_map, 1, true, "finish_ple").is_err());
        assert!(validate_rank_ple_access(&cfg.ple_layers, &state_map, 1, false, "ple").is_err());
        Ok(())
    }

    const LIVE: [&str; 6] = ["streams0", "streams1", "inject", "x", "delta", "shared"];

    /// Replay the executor's actual order with Qwen's post/pre writes in
    /// landing, including its next-layer x surviving another unit's hooks.
    fn replay(span: usize, width: usize, waves: usize, zero_plane: Option<&str>, scratch_alias: bool)
        -> Result<Option<String>> {
        let mut units = sequence_units(span, width, 1, 48)?;
        for unit in &mut units { unit.slot = unit.index % waves; }
        let routes = vec![FfnRoute::Spark; 48];
        let mut current = vec![0usize; units.len()];
        let mut entered = vec![false; units.len()];
        let mut live = Vec::<(usize, &'static str, Range<usize>)>::new();
        for step in prefill_schedule(&routes, &units, waves)? {
            let (index, mut writes) = match step {
                Step::Begin { unit } => (unit, vec!["streams0"]),
                Step::Attention { unit, .. } => {
                    let mut writes = vec!["delta"];
                    if !entered[unit] { writes.extend(["inject", "x"]); }
                    current[unit] ^= 1;
                    writes.extend([LIVE[current[unit]], "inject", "x"]);
                    (unit, writes)
                }
                Step::Send { unit, .. } => (unit, vec!["shared"]),
                Step::Land { unit, layer } => {
                    current[unit] ^= 1;
                    entered[unit] = true;
                    let mut writes = vec!["delta", LIVE[current[unit]]];
                    if layer + 1 < 48 { writes.extend(["inject", "x"]); }
                    (unit, writes)
                }
                Step::End { unit } => (unit, vec!["x"]),
                Step::Commit { unit } => { live.retain(|(owner, _, _)| *owner != unit); continue; }
                Step::Local { .. } => unreachable!(),
            };
            // Hook-local tables, query/gate/index/attn, routes/wire and scratch
            // stay separate from all six live planes, at row zero.
            writes.extend(["tables", "query", "gate", "index_q", "attn", "blocks", "indices",
                "lengths", "scratch", "topk_scratch", "router_logits", "route_ids", "route_weights", "wire"]);
            for plane in writes {
                let (plane, first) = if plane == "scratch" && scratch_alias { ("x", 0) }
                    else { (plane, if LIVE.contains(&plane) && zero_plane != Some(plane) {
                        Workspace::unit_offset(units[index].slot, width)
                    } else { 0 }) };
                let range = first..first + units[index].rows.len();
                if let Some((owner, _, _)) = live.iter().find(|(owner, held, rows)| *owner != index
                    && *held == plane && rows.start < range.end && range.start < rows.end) {
                    return Ok(Some(format!("{step:?} overwrites unit {owner} {plane}")));
                }
                if LIVE.contains(&plane) {
                    live.retain(|(owner, held, _)| *owner != index || *held != plane);
                    live.push((index, plane, range));
                }
            }
        }
        Ok(None)
    }

    #[test]
    fn real_schedule_preserves_all_qwen_live_planes_and_catches_shared_rows() -> Result<()> {
        for (span, width) in [(1, 512), (513, 512), (4096, 512), (4096, 2048), (3971, 1024),
            (8192, 4096), (8192, 2048), (8256, 2752), (16513, 2752), (16385, 2048)] {
            for waves in 1..=4 {
                assert_eq!(replay(span, width, waves, None, false)?, None, "{span}/{width}/{waves}");
            }
        }
        for plane in LIVE {
            let hazard = replay(4096, 1024, 2, Some(plane), false)?.expect("row-zero negative control");
            assert!(hazard.contains(plane), "{hazard}");
        }
        assert!(replay(4096, 1024, 2, None, true)?.unwrap().contains("x"));
        Ok(())
    }
}

fn validate_prepared_commit(seals: &[crate::shared::bms_seal::BmsSeal], admitted_slots: usize,
    pages: usize, pool_pages: usize) -> Result<()> {
    use crate::shared::bms_seal::FROM_STAGING;
    let mut slots = std::collections::BTreeSet::new();
    let mut seen_pages = std::collections::BTreeSet::new();
    for seal in seals {
        ensure!(seal.start == FROM_STAGING && seal.slot >= 0 && (seal.slot as usize) < admitted_slots
            && slots.insert(seal.slot), "Qwen prepared commit must seal one page per admitted slot from staging");
        ensure!((seal.unit as usize) < pool_pages && seal.row as usize % PAGE_ROWS == 0
            && (seal.row as usize) < UNIT_ROWS, "Qwen prepared commit Whole256 extent");
        let page = (seal.unit as usize).checked_mul(UNIT_PAGES)
            .and_then(|p| p.checked_add(seal.row as usize / PAGE_ROWS)).context("Qwen commit page overflow")?;
        ensure!(page < pages && i32::try_from(page).is_ok() && seen_pages.insert(page), "Qwen prepared commit outside record pool");
    }
    Ok(())
}

impl crate::shared::bms_seal::BmsPageSealer for Qwen4Engine<'_> {
    fn seal(&self, site: crate::shared::bms_seal::SealSite, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        use crate::shared::bms_seal::SealSite;
        let bms = self.bms.as_ref().context("Qwen prepared commit without BMS")?;
        ensure!(site == SealSite::Commit, "Qwen prepared public sealer accepts only Commit");
        bms.require_idle()?;
        self.require_live()?;
        validate_prepared_commit(seals, self.slots, self.pages, self.pool_pages)?;
        if seals.is_empty() { return Ok(()); }
        let Some(sealer) = bms.prepared_sealer() else { return Ok(()); }; // proven zero-full diagnostic
        let plan = sealer.plan_commit(seals)?;
        let _producer = bms.begin_producer()?;
        let issued = Cell::new(false);
        crate::shared::experts::rtx::pair::submit_recoverable(|| self.require_live(), |kind| {
            ensure!(!issued.get(), "Qwen prepared BMS commit cannot recover after issue");
            self.cancel_submission(kind)
        }, || self.shutdown_submission(), |_| {
            issued.set(true);
            let scope = sealer.issue(plan)?;
            scope.seal_commit()?;
            scope.finish()
        })
    }
}

impl Drop for Qwen4Engine<'_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen engine retirement");
        if let Some(ple) = &self.ple {
            ple.fail_and_drain_spark_reader("Qwen4Engine retirement");
        }
    }
}

#[cfg(test)]
mod packed_route_fixture {
    use super::*;
    use super::super::{speculate, prefix};
    use crate::shared::qwen::scheduler::PrefillSeq;
    use clap::Parser;

    #[derive(Parser)]
    struct Args {
        #[command(flatten)]
        engine: super::super::EngineArgs,
    }

    fn regions(engine: &Qwen4Engine<'_>, slot: i32) -> Result<Vec<Vec<u8>>> {
        engine.slot_regions(slot as usize).into_iter().map(|buffer| {
            // SAFETY: the engine retains the region and its owning execution stream.
            unsafe { engine.library.cuda_stream_synchronize(engine.state_stream(buffer.device_id)?)?; }
            let mut bytes = vec![0; buffer.bytes];
            engine.library.copy_d2h_quiescent(&mut bytes, buffer)?;
            Ok(bytes)
        }).collect()
    }

    #[test]
    fn shared_128k_prefix_uses_physical_units_once_and_fits_decode_metadata() -> Result<()> {
        let shared = 131_072 / UNIT_ROWS;
        let members = 16;
        let private = 3;
        let pool = 1_122_560 / UNIT_ROWS;
        let entries = [(shared + private) * UNIT_PAGES, shared + private];
        assert_eq!((shared + members * private) * UNIT_ROWS, 143_360);
        assert!(shared + members * private < pool && members * (shared + private) > pool);
        let old = crate::shared::prefill_packing::TableBudget([pool * UNIT_PAGES, pool]);
        assert!(!old.fits(std::iter::repeat_n(entries, members)));
        let decode = crate::shared::prefill_packing::TableBudget([DECODE_ROWS * pool * UNIT_PAGES, DECODE_ROWS * pool]);
        let offsets = decode.offsets(std::iter::repeat_n(entries, members))?;
        assert_eq!(offsets[15], [15 * entries[0], 15 * entries[1]]);
        let shape = super::super::admission::StepTableBytes::new(DECODE_ROWS, true, pool * UNIT_PAGES, pool, 0)?;
        assert_eq!(shape.page_table + shape.pool_table, 5_612_800);
        assert!(members * (entries[0] + entries[1]) * size_of::<i32>() < shape.page_table + shape.pool_table);
        Ok(())
    }

    #[test]
    #[ignore = "requires sealed Qwen native artifact, official reference and GPU"]
    fn packed_native_genuine_rows() -> Result<()> {
        #[derive(Parser)]
        struct Cli { #[command(flatten)] args: super::super::GoldenArgs }
        let snapshot = std::env::var("CUTEAFD_FIXTURE_MODEL")?;
        let golden = std::env::var("CUTEAFD_FIXTURE_REFERENCE")?;
        let args = Cli::try_parse_from(["fixture", "--snapshot", &snapshot, "--golden", &golden,
            "--local-experts", "--mtp", "3", "--pool-tokens", "65536", "--slots", "16",
            "--packed-check", "8", "--prefill-packing", "unrestricted"])?;
        tokio::runtime::Builder::new_current_thread().enable_all().build()?
            .block_on(super::super::run_golden(args.args))
    }

    /// The MTP layer's open-block tail is per-sequence state like the target's tails: the packed
    /// state reads it, and a slot reset zeroes it (#945 review #3382).
    #[test]
    #[ignore = "requires sealed Qwen native artifact, checkpoint, reference and GPU"]
    fn mtp_index_tail_is_packed_and_reset() -> Result<()> {
        let snapshot = std::env::var("CUTEAFD_FIXTURE_MODEL")?;
        let golden = std::env::var("CUTEAFD_FIXTURE_REFERENCE")?;
        let args = Args::try_parse_from(["fixture", "--snapshot", &snapshot, "--local-experts", "--mtp", "3",
            "--pool-tokens", "65536", "--slots", "16"])?;
        let windows = super::super::fidelity_windows(std::path::Path::new(&golden), None, true)?;
        let opened = super::super::open(&args.engine)?;
        opened.with_engine(&args.engine, |engine| {
            // The target prefill does not run the MTP layer; speculate::prefill_chunk does, right after it (as
            // the server does). With no next token it keeps the last row pending, so the MTP layer covers 2049
            // rows: one row of the 4-token block stays open in its tail.
            const N: usize = 2050;
            let text = &windows.iter().find(|w| w.tokens.len() > N).context("the reference has no window past 2050 rows")?.tokens;
            let mut allocator = Allocator::new(engine.pages, engine.slots, &engine.cfg);
            let (mut a, mut b) = (allocator.admit(N + 64)?, allocator.admit(N + 64)?);
            for p in [&mut a, &mut b] {
                engine.prefill_device(p, &text[..N], None, None, 1)?;
                speculate::prefill_chunk(engine, p, 0, &text[..N], None, &mut speculate::MtpSeq::default())?;
                ensure!(p.mtp_frontier.get() == N - 1, "the MTP layer covers {} of {N} rows", p.mtp_frontier.get());
            }
            ensure!(prefix::packed_state(engine, &a)? == prefix::packed_state(engine, &b)?, "the same prompt packs differently");
            // The MTP layer's canonical tail follows the target's regions in the snapshot.
            let tail = |p: &Qwen4Placement| engine.snapshot_regions(p.slot as usize)[engine.slot_regions(p.slot as usize).len()];
            let read = |buffer: cuteafd_ffi::CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                // SAFETY: the engine retains the region and its owning execution stream.
                unsafe { engine.library.cuda_stream_synchronize(engine.state_stream(buffer.device_id)?)?; }
                let mut bytes = vec![0; buffer.bytes];
                engine.library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok(bytes)
            };
            ensure!(read(tail(&a))?.iter().any(|&x| x != 0), "the MTP tail holds no open rows after {N} rows");
            let zero = |buffer: cuteafd_ffi::CuteafdDeviceBuffer| Device { library: engine.library, id: buffer.device_id }
                .run(|| engine.library.cuda_zero_bytes(buffer, buffer.bytes));
            zero(tail(&b))?;
            ensure!(prefix::packed_state(engine, &a)? != prefix::packed_state(engine, &b)?,
                "the packed state does not read the MTP layer's tail");
            engine.reset_slot(a.slot)?;
            ensure!(read(tail(&a))?.iter().all(|&x| x == 0), "a slot reset leaves the MTP layer's tail");
            Ok(())
        })
    }

    /// Speculative steps against the plain steps of the rows they keep: four sequences, one per remainder
    /// of the 4-token block, share every step; the kept counts (0..=4) throw drafts away inside a block and
    /// across its boundary. State slots (index tails included), paged rows and the next logits stay equal.
    #[test]
    #[ignore = "requires sealed Qwen native artifact, checkpoint, reference and GPU"]
    fn speculative_index_tails_match_plain_steps() -> Result<()> {
        let snapshot = std::env::var("CUTEAFD_FIXTURE_MODEL")?;
        let golden = std::env::var("CUTEAFD_FIXTURE_REFERENCE")?;
        let args = Args::try_parse_from(["fixture", "--snapshot", &snapshot, "--local-experts",
            "--pool-tokens", "65536", "--slots", "16"])?;
        let windows = super::super::fidelity_windows(std::path::Path::new(&golden), None, true)?;
        let opened = super::super::open(&args.engine)?;
        opened.with_engine(&args.engine, |engine| {
            const ROWS: usize = 4;
            let keeps = [[4, 1, 2, 3], [0, 4, 3, 1], [2, 0, 4, 2], [3, 2, 1, 0], [1, 3, 0, 4]];
            let mut allocator = Allocator::new(engine.pages, engine.slots, &engine.cfg);
            let starts: Vec<usize> = (0..BLOCK).map(|r| 2048 + 40 * r + r).collect();
            let mut spec = starts.iter().map(|&n| allocator.admit(n + 64)).collect::<Result<Vec<_>>>()?;
            let mut plain = starts.iter().map(|&n| allocator.admit(n + 64)).collect::<Result<Vec<_>>>()?;
            let long: Vec<_> = windows.iter().filter(|w| w.tokens.len() > 2048 + 200).collect();
            ensure!(!long.is_empty(), "the reference has no window past the dense context");
            let text = |i: usize| &long[i % long.len()].tokens;
            for set in [&mut spec, &mut plain] {
                for (i, placement) in set.iter_mut().enumerate() {
                    engine.prefill_device(placement, &text(i)[..starts[i]], None, None, 1)?;
                }
            }
            for keep in keeps {
                let at: Vec<usize> = spec.iter().map(|p| p.len).collect();
                let history: Vec<_> = spec.iter().map(|p| p.history.clone()).collect();
                let mut batch: Vec<_> = spec.iter_mut().enumerate().map(|(i, p)| (p, &text(i)[at[i]..at[i] + ROWS])).collect();
                engine.verify_device(&mut batch, true)?.context("speculative logits")?;
                engine.commit(&spec.iter().zip(keep).enumerate().map(|(i, (p, k))| (p.slot, i * ROWS, k)).collect::<Vec<_>>())?;
                for (i, history) in history.into_iter().enumerate() {
                    engine.rewind(&mut spec[i], at[i], history, &text(i)[at[i]..at[i] + keep[i]])?;
                }
                let mut batch: Vec<_> = plain.iter_mut().enumerate().filter(|(i, _)| keep[*i] > 0)
                    .map(|(i, p)| (p, &text(i)[at[i]..at[i] + keep[i]])).collect();
                engine.verify_device(&mut batch, false)?.context("plain logits")?;
                for i in 0..BLOCK {
                    ensure!(prefix::packed_state(engine, &spec[i])? == prefix::packed_state(engine, &plain[i])?,
                        "sequence {i} kept {} of {ROWS} rows from {}: state differs", keep[i], at[i]);
                }
            }
            for i in 0..BLOCK {
                let next = [text(i)[spec[i].len]];
                let mut row = |p: &mut Qwen4Placement| engine.verify(&mut [(p, &next)], None);
                ensure!(row(&mut spec[i])? == row(&mut plain[i])?, "sequence {i}: the next logits differ");
            }
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires sealed Qwen native artifact, checkpoint, reference and GPU"]
    fn packed_totals_at_most_64_discriminator() -> Result<()> {
        let snapshot = std::env::var("CUTEAFD_FIXTURE_MODEL")?;
        let golden = std::env::var("CUTEAFD_FIXTURE_REFERENCE")?;
        let args = Args::try_parse_from(["fixture", "--snapshot", &snapshot,
            "--local-experts", "--mtp", "3", "--pool-tokens", "65536",
            "--slots", "16", "--prefill-packing", "unrestricted"])?;
        let windows = super::super::fidelity_windows(std::path::Path::new(&golden), None, false)?;
        let opened = super::super::open(&args.engine)?;
        opened.with_engine(&args.engine, |engine| {
            let mut names = Vec::new();
            for (layer, home) in engine.state_map.layers.iter().enumerate() {
                if home.gdn_ordinal.is_some() {
                    names.push(format!("rank{} layer{layer} GDN.conv", home.owner));
                    names.push(format!("rank{} layer{layer} GDN.recurrent", home.owner));
                }
            }
            if engine.ple_state.is_some() {
                names.push(format!("rank0 layer{} PLE.conv", engine.cfg.ple_layers[0]));
            }
            for (owner, tails) in engine.index_tails.iter().enumerate() {
                names.extend((0..tails.as_ref().map_or(0, |t| t.layout.layers)).map(|i| format!("rank{owner} full{i} index tail")));
            }
            let mut every_equal = true;
            let shapes: &[&[usize]] = if std::env::var_os("CUTEAFD_FIXTURE_REVERSE").is_some() {
                &[&[29, 9, 7], &[40, 24]]
            } else { &[&[7, 9], &[7, 17], &[7, 9, 29], &[24, 40]] };
            for &lengths in shapes {
                let total: usize = lengths.iter().sum();
                let mut allocator = Allocator::new(engine.pages, engine.slots, &engine.cfg);
                let mut packed = lengths.iter().map(|&n| allocator.admit(n + 1)).collect::<Result<Vec<_>>>()?;
                let mut alone = lengths.iter().map(|&n| allocator.admit(n + 1)).collect::<Result<Vec<_>>>()?;
                let tokens = lengths.iter().enumerate().map(|(i, &n)| {
                    let source = &windows[i].tokens;
                    (0..n).map(|j| source[(i * 97 + j) % source.len()]).collect::<Vec<_>>()
                }).collect::<Vec<_>>();
                let mut drafts = vec![speculate::MtpSeq::default(); lengths.len()];
                let mut logits = vec![Vec::new(); lengths.len()];
                let mut sequences = packed.iter_mut().zip(&tokens).zip(&mut drafts).map(|((placement, tokens), draft)| {
                    PrefillSeq { placement, tokens, start: 0, next: None, draft, neural: true }
                }).collect::<Vec<_>>();
                for result in engine.prefill_packed(&mut sequences, &mut |i, head| {
                    logits[i] = head.row_host(engine.library, 0)?;
                    Ok(Ok(()))
                })? { result?; }
                drop(sequences);
                for i in 0..lengths.len() {
                    let head = engine.prefill_device(&mut alone[i], &tokens[i], None, None, 1)?
                        .context("singleton full-model head")?.row_host(engine.library, 0)?;
                    let mut draft = speculate::MtpSeq::default();
                    speculate::prefill_chunk(engine, &alone[i], 0, &tokens[i], None, &mut draft)?;
                    let equal = logits[i].iter().map(|x| x.to_bits()).eq(head.iter().map(|x| x.to_bits()));
                    let state = prefix::packed_state(engine, &packed[i])? == prefix::packed_state(engine, &alone[i])?;
                    let a = regions(engine, packed[i].slot)?;
                    let b = regions(engine, alone[i].slot)?;
                    ensure!(a.len() == names.len() && b.len() == names.len(), "state labels drifted");
                    let first = a.iter().zip(&b).enumerate().find(|(_, (a, b))| a != b);
                    let ple = names.iter().position(|n| n.contains("PLE.conv"))
                        .map(|p| a[p] == b[p]);
                    if let Some((plane, (a, b))) = first {
                        let byte = a.iter().zip(b).position(|(a, b)| a != b).unwrap();
                        println!("discriminator total{total} member{i}: first differing tensor {} byte{byte}", names[plane]);
                    } else if !state {
                        println!("discriminator total{total} member{i}: target slot planes equal; first differing canonical plane is paged KV/index or MTP stash/history");
                    }
                    let (kl, _) = crate::shared::golden_scores::scored_kl(&head, &logits[i], head.len())?;
                    println!("discriminator total{total} member{i} rows{}: logits_bytes={equal} canonical_state_bytes={state} PLE.conv_equal={ple:?} KL={kl:.9}", lengths[i]);
                    every_equal &= equal && state;
                }
            }
            println!("discriminator all totals <=64 byte-identical: {every_equal}");
            Ok(())
        })
    }
}

#[cfg(test)]
mod owner_state_tests {
    use super::*;

    #[test]
    fn owner_tp2_cutover_and_exit_queues_drain() -> Result<()> {
        use crate::shared::peer_split::order::{check, Schedule};
        for layers in 2..49 {
            for cutover in 1..layers {
                let mut schedule = Schedule::default();
                for _step in 0..3 {
                    for layer in 0..layers {
                        let owner = usize::from(layer >= cutover);
                        if layer == cutover {
                            schedule.push(0, "hop", 0, "cutover send");
                            schedule.wait(1, "hop", 0, "cutover land");
                        }
                        schedule.push(owner, "experts", 0, "owner input/routes");
                        schedule.wait(1 - owner, "experts", 0, "peer input/routes");
                        schedule.push(1 - owner, "experts", 1, "peer partial");
                        schedule.wait(owner, "experts", 1, "owner partial");
                    }
                    schedule.push(1, "hop", 1, "exit send");
                    schedule.wait(0, "hop", 1, "head exit land");
                    schedule.end_request();
                }
                check(&schedule).map_err(|error| anyhow::anyhow!(error.to_string()))?;
                if matches!(layers, 2 | 4 | 8) {
                    crate::shared::peer_split::order::check_submission_faults(&schedule)
                        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_layer_owners_require_one_contiguous_cutover() -> Result<()> {
        for layers in 2..49 {
            for cutover in 1..layers {
                let owners: Vec<_> = (0..layers).map(|layer| usize::from(layer >= cutover)).collect();
                validate_layer_owners(&owners, 2)?;
            }
        }
        for owners in [vec![], vec![0, 0], vec![1, 1], vec![1, 0], vec![0, 1, 0], vec![0, 1, 2]] {
            assert!(validate_layer_owners(&owners, 2).is_err(), "accepted {owners:?}");
        }
        validate_layer_owners(&[0, 0, 0], 1)?;
        assert!(validate_layer_owners(&[0, 1], 1).is_err());
        Ok(())
    }

    #[test]
    fn global_layer_state_map_keeps_owner_local_gdn_ordinals() -> Result<()> {
        use Qwen4Attention::{Full, Gdn};
        let kinds = [Gdn, Gdn, Full, Gdn, Full, Gdn, Gdn, Full];
        for cutover in 1..kinds.len() {
            let owners: Vec<_> = (0..kinds.len()).map(|i| usize::from(i >= cutover)).collect();
            let map = LayerStateMap::new(&kinds, &owners, 2)?;
            let mut counts = [0; 2];
            for (global, home) in map.layers.iter().enumerate() {
                assert_eq!(home.owner, owners[global]);
                if kinds[global] == Gdn {
                    assert_eq!(home.gdn_ordinal, Some(counts[home.owner]));
                    counts[home.owner] += 1;
                } else { assert_eq!(home.gdn_ordinal, None); }
            }
            assert_eq!(map.gdn_layers, counts);
            assert_eq!(counts.iter().sum::<usize>(), 5);
        }
        assert!(LayerStateMap::new(&kinds, &[0], 2).is_err());
        assert!(LayerStateMap::new(&[Gdn], &[2], 2).is_err());
        Ok(())
    }

    #[test]
    fn tp2_mtp_owner_participates_in_bf16_dispatch_and_terminal_peer_lifecycle() {
        let source = include_str!("engine.rs");
        let front = source.split_once("    fn moe_front(").unwrap().1
            .split_once("    fn shared(").unwrap().0;
        assert!(front.contains("experts.mtp.as_ref().is_some_and(MtpExperts::wire)"));
        let dispatch = source.split_once("    fn moe_experts(").unwrap().1
            .split_once("    fn remote_front(").unwrap().0;
        // A prefill step names its phase on every owner of the target's experts.
        assert!(dispatch.contains("LocalRouted::Whole(whole) => whole.enqueue_phase(phase,"));
        assert!(dispatch.contains("if decode { pair.enqueue(owner, index, t, ptr, routes, shared, out) }\n                        \
            else { pair.enqueue_prefill(owner, index, t, ptr, routes, shared, out) }"));
        assert!(include_str!("engine_heads.rs").contains("else { pair.enqueue_prefill("));
        // Whole MTP must select BF16 vs FP8 from uses_fp8_input(), never hardcoding Fp8K32.
        let whole_arm = dispatch.split_once("MtpExperts::Whole(whole) =>").unwrap().1
            .split_once("MtpExperts::Tp2(pair) =>").unwrap().0;
        assert!(whole_arm.contains("whole.uses_fp8_input()"));
        assert!(whole_arm.contains("ExpertInput::Bf16(w.live(&w.x, h * 2))"));
        // TP2 MTP must run on head owner zero and honor wire/BF16 input selection.
        let tp2_arm = dispatch.split_once("MtpExperts::Tp2(pair) =>").unwrap().1
            .split_once("MtpExperts::Fp8(experts) =>").unwrap().0;
        assert!(tp2_arm.contains("self.active_owner.get() == 0"));
        assert!(tp2_arm.contains("pair.borrow().wire"));
        assert!(tp2_arm.contains("pair.borrow_mut().enqueue("));
        // Liveness, abort publication, and terminal completion must visit every peer exchange,
        // including MtpExperts::Tp2.
        let require = source.split_once("    pub fn require_live(").unwrap().1
            .split_once("    fn shutdown_submission(").unwrap().0;
        assert!(require.contains("experts.for_each_peer(|peer| peer.require_live())"));
        let shutdown = source.split_once("    fn shutdown_submission(").unwrap().1
            .split_once("    fn cancel_submission(").unwrap().0;
        assert_eq!(shutdown.matches("experts.for_each_peer(").count(), 2);
        let install = source.split_once("    pub fn install_hybrid(").unwrap().1
            .split_once("    pub fn has_sparks(").unwrap().0;
        assert!(install.contains("matches!(mtp, MtpExperts::Tp2(_))"));
        assert!(install.contains("layers == [self.cfg.layers]"));
        // Serving dispatches through one shared QwenMoe admission over live samples before
        // allocation, after per-rank code checks; no receipt or diagnostic path remains.
        let mod_src = include_str!("mod.rs");
        let media = mod_src.split_once("    pub(super) fn with_engine_media<T>").unwrap().1
            .split_once("let requested =").unwrap().0;
        assert!(media.contains("if self.cfg.architecture == Qwen4Architecture::Moe"));
        assert!(media.contains("self.with_moe_engine_media("));
        let moe_start = mod_src.split_once("    fn with_moe_engine_media<T>").unwrap().1
            .split_once("    fn local_mtp_experts<").unwrap().0;
        let preweight = moe_start.find("SparkPreweight::probe(").expect("Spark budgets come from live samples");
        let per_rank = moe_start.find("for (rank, device) in devices.iter().enumerate() {")
            .expect("every RTX rank checks its own code");
        let rank_code = &moe_start[per_rank..];
        assert!(rank_code.contains("model.selected_programs(&plan.shape, &expert_programs, &core_programs, rank)"));
        assert!(rank_code.contains("programs[rank].contains(name)"));
        assert!(rank_code.contains("pending_code(&self.library, device.id, rank,"));
        assert_eq!(moe_start.matches("QwenMoe::new(").count(), 1);
        let admit = moe_start.find("recipe.admit()?").expect("one shared live-sample admission");
        assert!(preweight < admit && per_rank < admit);
        for retired in ["with_receipts", "PhysicalReceipts", "shared_local", "qwen4_moe_preweight_observation",
            "moe_measurement", "load_observation", "into_admission"] {
            assert!(!mod_src.contains(retired), "retired Qwen4 MoE receipt path {retired} is back");
        }
        let normal = &moe_start[admit..];
        assert!(normal.find("self.load_moe_owners(").expect("normal startup must use shared loader")
            < normal.find("new_placed_with_decode_rows_dmabuf(").expect("normal engine follows the shared loader"));
    }

    #[test]
    fn mtp_owner0_download_and_moe_mode_guards_fail_closed() -> Result<()> {
        let s0 = 0x1000usize as *mut c_void;
        let s1 = 0x2000usize as *mut c_void;
        validate_mtp_owner0(0, 0, 0, s0, s0, "mtp_step")?;
        assert!(validate_mtp_owner0(1, 0, 0, s0, s0, "mtp_step").is_err());
        assert!(validate_mtp_owner0(0, 1, 0, s0, s0, "mtp_step").is_err());
        assert!(validate_mtp_owner0(0, 0, 0, s1, s0, "mtp_step").is_err());

        validate_download_buffer(0, 0, 16, 64)?;
        validate_download_buffer(0, 0, 0, 0)?;
        assert!(validate_download_buffer(1, 0, 16, 64).is_err());
        assert!(validate_download_buffer(0, 0, 65, 64).is_err());

        validate_moe_mtp_mode(Qwen4Architecture::Moe, false, true, true)?;
        validate_moe_mtp_mode(Qwen4Architecture::Moe, false, false, false)?;
        assert!(validate_moe_mtp_mode(Qwen4Architecture::Moe, true, true, true).is_err());
        assert!(validate_moe_mtp_mode(Qwen4Architecture::Moe, false, true, false).is_err());
        assert!(validate_moe_mtp_mode(Qwen4Architecture::Moe, false, false, true).is_err());
        // FlashNext retains independent behavior.
        validate_moe_mtp_mode(Qwen4Architecture::FlashNext, true, false, true)?;
        Ok(())
    }
}

#[cfg(test)]
mod verify_invariance_tests {
    use super::*;
    use cuteafd_core::{
        coordinator_programs::AttentionReductionPlan, GqaRowServingLayout, PhysicalKvLayout,
    };
    use cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::ExpertArena;

    #[derive(Debug, PartialEq, Eq)]
    struct DecodeVerifyDispatch {
        decode_cap: &'static str,
        hc_pre: &'static str,
        hc_post_pre: &'static str,
        hc_post: &'static str,
        head: &'static str,
        shared: &'static str,
        router_scores: &'static str,
        index_expand: &'static str,
        add: &'static str,
        ple: Option<&'static str>,
        gdn: String,
        attn_projection: String,
        attn_post: String,
        index_topk: String,
        sparse_gqa: String,
        attn_o: String,
        attention_plan_rows: usize,
        fp8_head_span_count: usize,
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_decode_verify_dispatch(
        arch: Qwen4Architecture,
        decode_rows: usize,
        w8: bool,
        kv_format: GqaRowServingLayout,
        has_ple: bool,
        ple_fp8: bool,
        attention_plan: AttentionReductionPlan,
        live_rows: usize,
        _spec: bool,
    ) -> Result<DecodeVerifyDispatch> {
        let decode_rows = cuteafd_loader_qwen4::families::qwen4::decode_capacity(decode_rows);
        if kv_format.bms_layout().is_some() {
            ensure!(decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
                "{}", cuteafd_core::BmsError::DecodeRows(decode_rows));
        }
        ensure!(live_rows > 0 && live_rows <= decode_rows, "decode step of {live_rows} rows");
        let cap = decode_cap_for(decode_rows);
        let ple = if !has_ple {
            None
        } else if ple_fp8 {
            Some(FixedProgram::PleFp8.name(arch))
        } else {
            ensure!(arch == Qwen4Architecture::FlashNext, "Qwen4 MoE requires FP8 PLE");
            Some("qwen4_ple_bf16")
        };
        Ok(DecodeVerifyDispatch {
            decode_cap: cap,
            hc_pre: FixedProgram::HcPre.name(arch),
            hc_post_pre: FixedProgram::HcPostPre.name(arch),
            hc_post: FixedProgram::HcPost.name(arch),
            head: FixedProgram::Head.name(arch),
            shared: FixedProgram::Shared.name(arch),
            router_scores: FixedProgram::Scores.name(arch),
            index_expand: FixedProgram::IndexExpand.name(arch),
            add: FixedProgram::Add.name(arch),
            ple,
            gdn: layer_program_name(arch, w8, "gdn", cap),
            attn_projection: layer_program_name(arch, w8, "attn_projection", cap),
            attn_post: kv_program_name(arch, kv_format, "attn_post_c"),
            index_topk: format!("{}index_topk_{cap}", prefix(arch)),
            sparse_gqa: format!("{}_{cap}", kv_program_name(arch, kv_format, "sparse_gqa")),
            attn_o: layer_program_name(arch, w8, "attn_o", cap),
            attention_plan_rows: attention_plan.rows(),
            fp8_head_span_count: fp8_head_spans(live_rows).count(),
        })
    }

    #[test]
    fn decode_verify_program_and_capacity_selection_is_row_count_invariant() -> Result<()> {
        let test_rows = [1usize, 2, 4, 8, 16, 32, 64];
        for arch in [Qwen4Architecture::Moe, Qwen4Architecture::FlashNext] {
            let w8_modes: &[bool] = match arch {
                Qwen4Architecture::Moe => &[false],
                Qwen4Architecture::FlashNext => &[false, true],
            };
            let ple_modes: &[(bool, bool)] = match arch {
                Qwen4Architecture::Moe => &[(false, false), (true, true)],
                Qwen4Architecture::FlashNext => &[(false, false), (true, true), (true, false)],
            };
            for &w8 in w8_modes {
                for &kv_format in GqaRowServingLayout::ALL {
                    for &(has_ple, ple_fp8) in ple_modes {
                        let plan = AttentionReductionPlan::new(DECODE_ROWS, Some(4), None)?;
                        let baseline = resolve_decode_verify_dispatch(
                            arch, DECODE_ROWS, w8, kv_format, has_ple, ple_fp8, plan, 1, false,
                        )?;
                        assert_eq!(baseline.decode_cap, "m64");
                        assert_eq!(baseline.fp8_head_span_count, 1);
                        for &rows in &test_rows {
                            for spec in [false, true] {
                                let actual = resolve_decode_verify_dispatch(
                                    arch, DECODE_ROWS, w8, kv_format, has_ple, ple_fp8, plan, rows, spec,
                                )?;
                                assert_eq!(
                                    actual, baseline,
                                    "dispatch changed for arch={arch:?} w8={w8} kv={kv_format:?} rows={rows} spec={spec}"
                                );
                                // Single contiguous FP8 head launch for every width within DECODE_ROWS.
                                let spans: Vec<_> = fp8_head_spans(rows).collect();
                                assert_eq!(spans, vec![(0, rows)]);
                            }
                        }
                    }
                }
            }
        }

        // Exact verify row ceiling reflects kernel-level invariance boundaries.
        assert_eq!(exact_verify_rows(Qwen4Architecture::Moe, false), DECODE_ROWS);
        assert_eq!(exact_verify_rows(Qwen4Architecture::Moe, true), DECODE_ROWS);
        assert_eq!(exact_verify_rows(Qwen4Architecture::FlashNext, false), DECODE_ROWS);
        assert_eq!(exact_verify_rows(Qwen4Architecture::FlashNext, true), 24);

        // Qwen4 MoE routed experts bind one static program per phase across all live widths: the
        // decode program covers every decode/verify width, the prefill program every unit.
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let moe_cfg = Qwen4Config::from_moe_hf(&hf)?;
        let capacities = super::super::hybrid::moe_expert_bind_capacities(2048, DECODE_ROWS);
        assert_eq!(capacities, [64, 2048]);
        let bound_cap = capacities[0];
        assert_eq!(super::super::hybrid::moe_expert_bind_capacities(4096, 128), [128, 4096]);
        assert_eq!(super::super::hybrid::moe_expert_bind_capacities(4096, 16), [64, 4096]);
        assert_eq!(super::super::hybrid::moe_expert_bind_capacities(4096, 256), [4096]);
        assert_eq!(super::super::hybrid::moe_expert_bind_capacities(64, 64), [64]);
        for (gpus, expected_target_prog) in [(1usize, "qwen4moe_w8a8_h2048_i512_u4"), (2, "qwen4moe_w8a8_h2048_i512_u2")] {
            let arenas = ExpertArena::coordinator_assigned(&moe_cfg, gpus, 0, 0..14, true)?;
            assert_eq!(arenas.len(), 2);
            let target_programs: Vec<_> = arenas[0].layers.iter().map(|l| l.program()).collect();
            let mtp_program = arenas[1].layers[0].program();
            assert!(target_programs.iter().all(|&p| p == expected_target_prog));
            assert_eq!(mtp_program, "qwen4moe_w8a8_h2048_i512_u4");
            for &rows in &test_rows {
                assert!(rows <= bound_cap);
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_exported_core_manifest_guarantees_row_count_invariant_decode() -> Result<()> {
        let rows: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"
        ))?;
        let mut saw_gdn_m64 = false;
        let mut saw_gdn_m4096 = false;
        let mut saw_sparse_gqa_m64 = 0usize;
        let mut saw_router = false;
        for entry in &rows {
            let name = entry["name"].as_str().context("program name")?;
            let geom = &entry["geometry"];
            let cap = entry["capacity_rows"].as_u64().context("capacity_rows")? as usize;
            if name == "qwen4moe_gdn_m64" {
                saw_gdn_m64 = true;
                assert_eq!(cap, DECODE_ROWS);
                assert!(geom["chunked_min_rows"].is_null(), "qwen4moe_gdn_m64 must never switch to chunked recurrence");
                assert_eq!(geom["replay_rows"].as_u64(), Some(DECODE_ROWS as u64));
            } else if name == "qwen4moe_gdn_m4096" {
                saw_gdn_m4096 = true;
                assert_eq!(cap, 4096);
                assert_eq!(geom["chunked_min_rows"].as_u64(), Some(64), "qwen4moe_gdn_m4096 must enable chunked recurrence above 64 rows");
            } else if name.starts_with("qwen4moe_sparse_gqa") && name.ends_with("_m64") {
                saw_sparse_gqa_m64 += 1;
                assert_eq!(cap, DECODE_ROWS);
                assert_eq!(geom["reduction"].as_str(), Some("direct"), "{name} must use direct per-query reduction");
            } else if name == "qwen4moe_router_scores" {
                saw_router = true;
                assert!(cap >= DECODE_ROWS);
                assert_eq!(geom["logits_rounding"].as_str(), Some("bf16_before_fp32_softmax"));
            }
        }
        assert!(saw_gdn_m64 && saw_gdn_m4096 && saw_sparse_gqa_m64 == GqaRowServingLayout::ALL.len() && saw_router);
        Ok(())
    }

    /// The brace-delimited block (braces included) opened by the first `{` after `anchor` in `text`.
    fn block_after<'s>(text: &'s str, anchor: &str) -> &'s str {
        let at = text.find(anchor).unwrap_or_else(|| panic!("missing {anchor:?}")) + anchor.len();
        let open = at + text[at..].find('{').unwrap();
        let mut depth = 0usize;
        for (offset, byte) in text[open..].bytes().enumerate() {
            match byte {
                b'{' => depth += 1,
                b'}' => { depth -= 1; if depth == 0 { return &text[open..=open + offset]; } }
                _ => {}
            }
        }
        panic!("unbalanced block after {anchor:?}")
    }

    #[test]
    fn verify_device_runtime_dispatch_never_branches_on_batch_row_count() {
        let source = include_str!("engine.rs");
        let body = source.split("\n#[cfg(test)]\nmod gather_recovery_tests").next().unwrap();

        let verify_step = body.split_once("    fn verify_step(").unwrap().1
            .split_once("    /// Applies each sequence's accepted rows").unwrap().0;
        assert!(verify_step.contains("let mut tables = StepTables { decode: true, spec,"));
        assert!(verify_step.contains("ensure!(rows > 0 && rows <= self.decode_rows"));

        let step_inner = body.split_once("    fn step_inner(").unwrap().1
            .split_once("    fn stage_step_tables(").unwrap().0;
        assert!(step_inner.contains("let cap = if tables.decode { self.decode_cap() } else { \"m4096\" };"));

        let decode_graphed = body.split_once("    fn decode_graphed(").unwrap().1
            .split_once("    fn replay(").unwrap().0;
        assert!(decode_graphed.contains("self.gdn(w, index, layer, rows, self.decode_cap(), spec)?"));
        assert!(decode_graphed.contains("self.full(w, index, layer, rows, self.decode_cap(), tables, None)?"));
        // Resident whole-expert MoE blocks run inside fixed-row segments, exactly once per layer.
        assert!(decode_graphed.contains("let moe_inside = index < layers.len() && !key.live && self.moe_capturable(index);"));
        assert_eq!(decode_graphed.matches("self.moe_experts(w, index, t, rows, true)?;").count(), 2);
        assert!(decode_graphed.contains("if moe_inside {") && decode_graphed.contains("if index < layers.len() && !moe_inside {"));
        // #552 s5 reviews #1900/#1904: a deferred tail segment builds no key and runs no MoE-capture
        // or post-norm-fusion check per step; the tail replay's capture callback (decode_segment)
        // owns them. By brace span: in decode_graphed's body, each such call sits only inside the
        // `else` block of `if tail && index > 0`, which sits in the layer loop.
        let function = block_after(body, "    fn decode_graphed(");
        // The tail is taken only for exact-row steps the shared eligibility predicate admits.
        assert_eq!(function.matches("let tail = head && tables.header.is_none() && self.tail_graph_eligible();").count(), 1);
        let layer_loop = block_after(function, "for index in 0..=layers.len() ");
        let deferred = block_after(layer_loop, "if tail && index > 0 ");
        let (_, after_deferred) = layer_loop.split_at(layer_loop.find(deferred).unwrap() + deferred.len());
        assert!(after_deferred.starts_with(" else {"), "the non-tail branch must be the else of the tail test");
        let non_tail = block_after(after_deferred, " else ");
        for call in ["GraphKey::new(index", "self.moe_capturable(index)", "self.post_norm_fused(w, index"] {
            assert_eq!(deferred.matches(call).count(), 0, "{call} in the deferred tail branch");
            assert!(non_tail.matches(call).count() >= 1, "{call} missing from the non-tail branch");
            assert_eq!(function.matches(call).count(), non_tail.matches(call).count(),
                "{call} outside the non-tail branch of decode_graphed");
        }
        assert!(deferred.contains("tail_start.get_or_insert(start);"));
        let replay_tail = block_after(function, "if let Some(start) = tail_start ");
        assert!(replay_tail.contains("self.replay_layer(w, GraphKey::tail_for(1, t, tables), || (1..=layers.len())")
            && replay_tail.contains("self.decode_segment(w, tables, t, rows, index, start, head, gather)"));
        // The router select kernel follows the workspace phase, not the batch row count.
        let front = body.split_once("    fn moe_router(").unwrap().1
            .split_once("    fn shared(").unwrap().0;
        assert!(front.contains("if self.cfg.architecture == Qwen4Architecture::Moe && w.decode {"));
        assert_eq!(front.matches("router_fold_select_softmax(").count(), 1);
        assert_eq!(front.matches("router_select_softmax(").count(), 1);
        assert!(front.find("FixedProgram::RouterPartials").unwrap() < front.find("router_fold_select_softmax(").unwrap());
        for rows_branch in ["t <=", "t <", "t >", "rows <", "rows >", "DECODE_ROWS", "decode_rows"] {
            assert!(!front.contains(rows_branch), "moe_front must not branch on row count: {rows_branch}");
        }
        assert!(body.contains("ple_program, rows: t, decode, slot_rows: span,"));
        // c1: a layer's MoE output is posted and normed into the next site by topology and phase alone.
        assert!(decode_graphed.contains("let fused_in = index > 0 && index < layers.len() && self.post_norm_fused(w, index - 1, layers.len());"));
        assert!(decode_graphed.contains("let fused_out = index < layers.len() && self.post_norm_fused(w, index, layers.len());"));
        assert!(decode_graphed.contains("let next_start = start ^ usize::from(index == 0);"));
        assert_eq!(decode_graphed.matches("self.moe_experts_post_norm(w, index, t, rows, next_start, &layers[index + 1])?;").count(), 2);
        assert!(decode_graphed.contains("} else if fused_in {\n            self.enter_normed(w, &mut c, layer, index, rows)?;"));
        let fused = body.split_once("    fn post_norm_fused(").unwrap().1
            .split_once("    fn moe_experts_post_norm(").unwrap().0;
        for rows_branch in ["rows", " t ", "t <", "DECODE_ROWS", "decode_rows"] {
            assert!(!fused.contains(rows_branch), "post_norm_fused must not depend on row count: {rows_branch}");
        }
        // Review #1720: the fork programs allow in-place streams and `normed` at scratch + 0; the
        // engine uses neither. add_post_norm writes the other stream plane and the placement-owned
        // normed plane, and hc_normed reads that plane, never the step scratch.
        let post_norm = body.split_once("    fn moe_experts_post_norm(").unwrap().1
            .split_once("    /// The drafter's tap of layer").unwrap().0;
        assert!(post_norm.contains("(\"residual\", w.live(&w.streams[cur], HC * h * 2))"));
        assert!(post_norm.contains("(\"residual_out\", w.live(&w.streams[cur ^ 1], HC * h * 2))"));
        assert!(post_norm.contains("(\"normed\", w.live(normed, HC * h * 2))"));
        let entry = body.split_once("    fn enter_normed(").unwrap().1
            .split_once("    fn post_norm_fused(").unwrap().0;
        assert!(entry.contains("let normed = w.normed.as_ref()"));
        assert!(entry.contains("(\"normed\", w.live(normed, HC * self.cfg.hidden * 2))"));
        assert!(!post_norm.contains("scratch") && !entry.contains("(\"normed\", w.scratch"));
        let capturable = body.split_once("    pub(super) fn moe_capturable(").unwrap().1
            .split_once("    /// A decode step as captured segments").unwrap().0;
        assert!(capturable.contains("emulated_exchange_us() == 0") && capturable.contains("LocalRouted::Whole(_)"));

        let gdn = body.split_once("    fn gdn(").unwrap().1
            .split_once("    fn full(").unwrap().0;
        assert!(gdn.contains("let name = self.program(layer, \"gdn\", cap);"));
        assert!(gdn.contains("self.run(&name, &pointers, &[rows, Scalar::I32(i32::from(spec))])"));

        let ple = body.split_once("    fn ple(").unwrap().1
            .split_once("    /// Layers whose projections are held FP8-only").unwrap().0;
        assert!(ple.contains("&[rows, Scalar::I32(i32::from(spec))]"));

        let attend = body.split_once("    fn attend(").unwrap().1
            .split_once("    /// Router, shared expert and routed experts").unwrap().0;
        assert!(attend.contains("Scalar::I32(self.attention_plan.rows() as i32)"));

        let logits = body.split_once("    fn logits(").unwrap().1
            .split_once("    /// Greedy tokens of the first `rows` logits rows").unwrap().0;
        assert!(logits.contains("crate::shared::target_head::launch("));
    }

    #[test]
    fn bms_staging_and_split_prefill_invariants() {
        // 1. No BMS staging call site hardcodes owner 0 (prevents duplicate / cross-device uploads).
        let source = include_str!("engine.rs");
        let body = source.split("\n#[cfg(test)]\nmod gather_recovery_tests").next().unwrap();
        assert!(!body.contains("self.stage_bms_slots(0,"), "stage_bms_slots must never hardcode owner 0");

        // 2. Teacher-forced mid-page split slices each layer's [t, HC, hidden] buffer into [0..lead] and [lead..t].
        let row_bytes = 8usize;
        let forced_fn = |layer: usize| -> Option<Vec<u8>> {
            if layer != 3 { return None; }
            Some((0u8..40).collect()) // 5 rows * 8 bytes
        };
        let forced: Forced<'_> = Some(&forced_fn);
        assert_eq!(slice_forced_bytes(forced, 2, 0, 2, 5, row_bytes).unwrap(), None);
        assert_eq!(slice_forced_bytes(forced, 3, 0, 2, 5, row_bytes).unwrap(), Some((0u8..16).collect()));
        assert_eq!(slice_forced_bytes(forced, 3, 2, 5, 5, row_bytes).unwrap(), Some((16u8..40).collect()));
        // Wrong-sized teacher buffer passes through unchanged so `step` reports the length error.
        let short_fn = |_layer: usize| Some(vec![1u8, 2, 3]);
        assert_eq!(slice_forced_bytes(Some(&short_fn), 0, 0, 2, 5, row_bytes).unwrap(), Some(vec![1u8, 2, 3]));
        // Byte-size arithmetic overflow propagates an explicit error instead of silently returning None.
        assert!(slice_forced_bytes(Some(&short_fn), 0, 0, 2, usize::MAX, row_bytes).is_err());
        assert!(slice_forced_bytes(forced, 3, 0, 6, 5, row_bytes).is_err());

        // 3. Split head distribution across chunk 1 (0..lead) and chunk 2 (lead..total), including
        //    straddling `logit_rows > total - lead` on both device and scoring paths.
        assert_eq!(bms_split_head_rows(58, 100, 100), (58, 42, 58));
        assert_eq!(bms_split_head_rows(58, 100, 1), (0, 1, 0));
        assert_eq!(bms_split_head_rows(58, 100, 42), (0, 42, 0));
        assert_eq!(bms_split_head_rows(58, 100, 60), (18, 42, 18));
        assert_eq!(bms_split_head_rows(28, 30, 4), (2, 2, 2));
        // Pure split-head arithmetic invariant relied on by serving (`scheduler.rs:1373` passes
        // `logit_rows = 1`; multi-row scoring uses `prefill_scoring`): `logit_rows = 1` always
        // yields `first_head == 0` so `straddled_device` is false and `ensure_prefill_workspace_logits`
        // is not entered.
        for lead in 1..64usize {
            assert_eq!(bms_split_head_rows(lead, 64, 1), (0, 1, 0));
            assert_eq!(bms_split_head_rows(lead, 100, 1), (0, 1, 0));
        }

        // 4. DFlash2 tap-span split across chunk 1 (0..lead) and chunk 2 (lead..total) (#788):
        //    simulate `tap_entry` writes and assert every call row in `[total - min(total, TAP_ROWS), total)`
        //    lands in `tap[r - tail]` exactly once, with zero chunk-2 overwrites of chunk-1 rows.
        let tap_rows = crate::shared::speculation::dflash::TAP_ROWS;
        let check_split_taps = |total: usize, lead: usize| -> [Vec<(usize, usize, usize)>; 2] {
            let [s1, s2] = bms_split_tap_spans(total, lead);
            let tail_len = total.min(tap_rows);
            let tail_start = total - tail_len;
            let mut tap: Vec<Option<usize>> = vec![None; tap_rows];
            let mut write_counts = vec![0usize; tap_rows];
            for (chunk_start, chunk_len, spans) in [(0usize, lead, &s1), (lead, total - lead, &s2)] {
                for &(first, count, to) in spans {
                    assert!(first + count <= chunk_len,
                        "total={total} lead={lead} chunk_start={chunk_start}: span ({first},{count},{to}) exceeds chunk_len={chunk_len}");
                    for i in 0..count {
                        let dst = to + i;
                        assert_eq!(write_counts[dst], 0,
                            "total={total} lead={lead}: tap slot {dst} overwritten (chunk_start={chunk_start})");
                        tap[dst] = Some(chunk_start + first + i);
                        write_counts[dst] += 1;
                    }
                }
            }
            for dst in 0..tail_len {
                assert_eq!(tap[dst], Some(tail_start + dst),
                    "total={total} lead={lead}: tap[{dst}] must hold call row {}", tail_start + dst);
                assert_eq!(write_counts[dst], 1);
            }
            for dst in tail_len..tap_rows {
                assert_eq!(tap[dst], None, "total={total} lead={lead}: out-of-tail tap[{dst}] must stay untouched");
            }
            [s1, s2]
        };

        // Mid-page resume at pos=50 with a 100-token prefill -> lead=14 (0..14), tail=86 (14..100).
        // Old unspanned path overwrote tap[0..86] with chunk 2 (positions 64..150).
        let [s1_resume, s2_resume] = check_split_taps(100, 14);
        assert_eq!(s1_resume, vec![(0, 14, 0)]);
        assert_eq!(s2_resume, vec![(0, 86, 14)]);

        // Lead inside tail at t = TAP_ROWS (2048) and straddling tail at t = TAP_ROWS + 7 (2055).
        assert_eq!(check_split_taps(tap_rows, 14), [vec![(0, 14, 0)], vec![(0, tap_rows - 14, 14)]]);
        assert_eq!(check_split_taps(tap_rows + 7, 14), [vec![(7, 7, 0)], vec![(0, tap_rows - 7, 7)]]);

        // Full 4096-row prefill after mid-page resume (lead completely outside the 2048-row tail).
        for lead in [1usize, 14, 63] {
            let [s1_full, s2_full] = check_split_taps(4096, lead);
            assert!(s1_full.is_empty(), "lead={lead} outside tail must emit no chunk-1 tap span");
            assert_eq!(s2_full, vec![(tap_rows - lead, tap_rows, 0)]);
        }
        // General straddling lead on a 4096-row call (lead > tail = 2048).
        assert_eq!(check_split_taps(4096, tap_rows + 12), [vec![(tap_rows, 12, 0)], vec![(0, tap_rows - 12, 12)]]);

        // Ensure `prefill_device_split` calls `bms_split_tap_spans` and scopes `tap_spans` with
        // `ClearTapSpans` around BOTH `prefill_device_chunk` calls (so reverting either call site fails).
        let split_fn = body.split_once("    fn prefill_device_split(").unwrap().1
            .split_once("    fn prefill_device_chunk(").unwrap().0;
        assert!(split_fn.contains("bms_split_tap_spans(t, lead)"),
            "prefill_device_split must compute DFlash2 tap spans via bms_split_tap_spans");
        assert_eq!(split_fn.matches("ClearTapSpans(&self.tap_spans)").count(), 2,
            "prefill_device_split must scope tap_spans with ClearTapSpans around both chunks");
        assert_eq!(split_fn.matches("*self.tap_spans.borrow_mut() = Some(").count(), 2,
            "prefill_device_split must install tap_spans for both chunks");
    }

    #[test]
    fn install_hybrid_i4mr_guard_uses_spark_world_size_and_enforces_bounds() {
        use cuteafd_core::GqaRowServingLayout;

        for rtx in 1..=2 {
            for sparks in 0..=8 {
                validate_hybrid_i4mr(Qwen4Architecture::Moe, rtx, sparks, GqaRowServingLayout::I4mr)
                    .unwrap_or_else(|e| panic!("rtx={rtx} sparks={sparks} must pass: {e:#}"));
            }
        }
        for (label, arch, rtx, sparks) in [
            ("zero rtx", Qwen4Architecture::Moe, 0, 0),
            ("three rtx", Qwen4Architecture::Moe, 3, 0),
            ("nine sparks", Qwen4Architecture::Moe, 1, 9),
            ("two rtx nine sparks", Qwen4Architecture::Moe, 2, 9),
            ("flash_next", Qwen4Architecture::FlashNext, 1, 0),
        ] {
            assert!(
                validate_hybrid_i4mr(arch, rtx, sparks, GqaRowServingLayout::I4mr).is_err(),
                "{label} must be refused for i4mr",
            );
        }
        // Guard against reverting `experts.spark_world_size()` back to `experts.transport.len()`
        // in `install_hybrid` (Review #2823 NIT 1): one link can carry a multi-Spark world size > 8.
        let body = include_str!("engine.rs");
        let install_fn = body.split_once("\n    pub fn install_hybrid(").unwrap().1
            .split_once("\n    pub fn has_sparks(").unwrap().0;
        let i4mr_block = install_fn
            .split_once("if self.kv_format == cuteafd_core::GqaRowServingLayout::I4mr {")
            .unwrap().1
            .split_once("\n        }").unwrap().0;
        assert!(i4mr_block.contains("experts.spark_world_size()"),
            "install_hybrid i4mr guard must query experts.spark_world_size()");
        assert!(!i4mr_block.contains("experts.transport.len()"),
            "install_hybrid i4mr guard must not count links via experts.transport.len()");
    }
}
