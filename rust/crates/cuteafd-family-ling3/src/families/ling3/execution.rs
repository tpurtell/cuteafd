//! The device [`Execution`] of a Ling launch on one or two coordinator GPUs:
//! the scheduler adapter's hooks enqueue the static step plan ([`super::plan`])
//! on each rank's lane stream.
//!
//! Prefill units each own a wave-slot workspace (`ling3.r{g}.unit.{w}`) and run
//! on the lane streams in hook order, so unit `u + 1` attends layer `l` after
//! unit `u` wrote layer `l`'s KDA state and MLA records while a Spark wave of
//! unit `u` is still out; no hook waits on the host (a Spark landing and a peer
//! wait are device waits). Decode, verify and scoring run the whole plan at the
//! resolved `DECODE_ROWS` capacity on the decode workspace. A speculative
//! verify writes KDA replay records and leaves the recurrent state; `accept`
//! commits each sequence's kept rows (`ling3*_kda_commit_m*`).
//!
//! # Decode graphs
//!
//! A decode or verify step runs [`Plan::step`]: every section (a run of one
//! rank's local launches between host joins) replays through
//! [`super::graphs`], keyed by plan position, launch rows, the speculative
//! flag (sections holding a KDA core) and the page-table stride (sections
//! holding an MLA). Nothing else is baked:
//!
//! * the step tables give every row its own MLA batch entry (its sequence's
//!   pages, its own cache length), so the MLA launch scalars are the launch
//!   rows and the stride, and a row's result is independent of which rows
//!   share its step;
//! * every operand is a plane of the decode workspace, a state owner, a
//!   weight or (on a pair) the lane's receive slot, all fixed for the launch.
//!
//! Token ids, step tables and the step header are uploaded outside the
//! sections; the final norm and head share an exact-row section. With bucketed graphs
//! ([`super::live_rows`]) sections launch the `*_live` twins at the rung with
//! the workspace's `step_header` as `live_rows_ptr`, the tables padded with
//! masked rows; joins always move the live rows only.
//!
//! # Two coordinator GPUs
//!
//! Each rank holds its half of the KDA heads and FFN neurons and the MLA
//! layers it owns whole; [`super::plan`] documents the exchange. Rank 0 holds
//! the embedding and the Spark link, the last rank the head. Each prefill wave
//! slot and the decode step have their own lane of receive slots.
//!
//! Refused with a typed error: BMS MLA records (the BMS page writers).
//!
//! # Native NextN
//!
//! A mounted drafter ([`LingExecution::mount_mtp`], one GPU) runs on rank 0's lane
//! stream: each prefill unit's final-normed rows land in its capture plane at
//! `end_unit`; committed rows of a prefill call, a decode/scoring step or a verify's
//! keep update its cache; a draft round opens its own graph cycle.
use super::{
    experts::{RoutedExperts, Wave},
    mtp::{self, Catchup, LingMtp, MtpPages, Propose, Source},
    graphs::{self, JoinedGraphs},
    layers::{Ffn, KdaBatch, Kernels, Layer, MlaBatch, PeerView},
    live_rows,
    media::Positions,
    options::Resolved,
    plan::{self, Chunk, Join, Local, Op, Payload, Plan, Slot},
    programs,
    prefix::Placement,
    rope,
    scheduler::{Execution, Kept, Step, VerifyMode},
    state::{KdaBank, MlaBank},
    weights::RankWeights,
    workspace::{self, Workspace},
};
use crate::shared::speculation::nextn::Execution as NextnExecution;
use crate::shared::{
    decode_graph::{self, census::LaunchCoverage, device::Cycle, DecodeGraphState, GraphGeometry,
        LiveDecodeRequirements},
    memory::{device::{copy_device_ordered, Allocation, Stream}, Tag},
    peer_split::{PeerExchange, RankDevice},
    prefill_pipeline::{FfnRoute, ReplyOrigins, Unit},
    target_head::{self, TargetHead},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{
    programs::{Programs, VocabularyHead},
    projected_kda::{CommitBatch, ProjectedKdaCommit},
    CuteafdDeviceBuffer as Buffer, DecodeStepHeader, NativeLibrary,
};
use cuteafd_loader_ling3::{families::ling3::cache::KdaLayout, families::ling3::cache::PAGE_ROWS, families::ling3::workspace::peer_slots, families::ling3::workspace::Phase, families::ling3::workspace::RankStep, families::ling3::Ling3Attention, families::ling3::Ling3Config};
use cuteafd_loader_placement::{placement::graph_reserve, serving_capacity::decode_graph_key::decode_page_stride};
use cuteafd_transport::ExpertV2SourceKind;
use std::rc::Rc;
use std::sync::Arc;

const PAGE: usize = PAGE_ROWS as usize;

#[derive(Debug, thiserror::Error)]
pub enum ExecutionError {
    #[error("Ling MLA_KV_CACHE {0} (BMS) needs qualification of BMS page writers")]
    BmsWriters(MlaKvLayout),
    #[error(transparent)]
    Mtp(#[from] mtp::MtpError),
    #[error("Ling speculative verify needs KDA replay records, which only an admitted drafter allocates \
        (native MTP, L10a)")]
    NoReplay,
}

/// Refuse, before any owner is built, a launch this execution does not run yet.
pub fn check_launch(resolved: &Resolved) -> Result<(), ExecutionError> {
    if resolved.mtp > 0 { mtp::check_launch(resolved.ranks(), resolved.record)?; }
    if resolved.record.is_bms() { return Err(ExecutionError::BmsWriters(resolved.record)); }
    Ok(())
}

/// Everything the serve startup mounts for one coordinator rank.
pub struct Mount<'a> {
    pub programs: &'a Programs<'a>,
    pub weights: RankWeights<'a>,
    pub kda: Rc<KdaBank<'a>>,
    pub mla: Rc<MlaBank<'a>>,
    /// The lane stream every hook enqueues on; one of the KDA bank's prefix readers.
    pub stream: Rc<Stream<'a>>,
    /// The graph reserve the placement resolved for this rank, unchanged.
    pub graph_reserve: graph_reserve::Resolved,
}

/// One Spark wave in flight, sent for one unit slot.
pub struct Ticket {
    slot: usize,
    index: usize,
    origins: Option<Arc<ReplyOrigins>>,
    wave: Wave,
}

/// Keep the descriptor that matched the uploaded tables until commit. The
/// deferred Spark builders share one row map across layers of a packed unit.
#[derive(Clone)]
struct ActiveUnit {
    unit: Unit,
    scope: Scope,
    seals: Option<super::bms::Prefill>,
    origins: Option<Arc<ReplyOrigins>>,
}

impl ActiveUnit {
    fn new(unit: &Unit, scope: Scope) -> Result<Self> {
        Ok(Self { unit: unit.clone(), scope, seals: None, origins: unit.reply_origins()?.map(Arc::new) })
    }

    fn check(&self, unit: &Unit) -> Result<Scope> {
        ensure!(&self.unit == unit, "Ling unit {} changed after table upload", unit.index);
        Ok(self.scope)
    }

    fn check_reply(&self, index: usize, origins: Option<&Arc<ReplyOrigins>>) -> Result<()> {
        ensure!(self.unit.index == index,
            "Ling Spark reply for prefill unit {index} arrived while unit {} was active", self.unit.index);
        match (self.origins.as_ref(), origins) {
            (Some(active), Some(sent)) => ensure!(Arc::ptr_eq(active, sent),
                "Ling Spark reply for unit {index} has a stale row map"),
            (Some(_), None) => anyhow::bail!("Ling Spark reply for packed unit {index} is missing its row map"),
            (None, Some(_)) => anyhow::bail!("Ling Spark reply for singleton unit {index} has an unexpected row map"),
            (None, None) => {}
        }
        Ok(())
    }
}

/// The host tables of one step: per row and per MLA batch entry.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tables {
    pub kda_slots: Vec<i32>,
    pub kda_first: Vec<i32>,
    pub mla_slots: Vec<i64>,
    pub positions: Vec<i64>,
    /// `[batch, width]` page ids, zero-padded.
    pub page_table: Vec<i32>,
    pub width: usize,
    pub seqlens: Vec<i32>,
    pub cu_seqlens: Vec<i32>,
    /// Sequences whose state slot starts from zero (frontier 0).
    pub fresh: Vec<usize>,
    /// Only singleton prefill carries image features, indexed relative to this unit.
    pub(super) image: Option<Arc<cuteafd_engine::media::MediaChunk>>,
}

/// Physical row addressing is independent of the optional image M-RoPE map.
struct SequenceRows<'a> {
    slot: usize,
    start: usize,
    pages: &'a [u32],
    rows: usize,
    positions: Option<&'a Positions>,
}

impl<'a> SequenceRows<'a> {
    fn placed(p: &'a Placement, start: usize, rows: usize) -> Self {
        Self { slot: p.slot, start, pages: &p.pages, rows, positions: p.images.as_ref().map(|i| &i.positions) }
    }

    fn text(&(slot, start, pages, rows): &(usize, usize, &'a [u32], usize)) -> Self {
        Self { slot, start, pages, rows, positions: None }
    }
}

impl Tables {
    /// A prefill unit's tables: `sequences` (`(slot, frontier, pages, rows)`), rows packed in
    /// order, one MLA batch entry per sequence at its used page count.
    pub fn build(sequences: &[(usize, usize, &[u32], usize)]) -> Result<Self> {
        Self::prefill(sequences.iter().map(SequenceRows::text))
    }

    pub(super) fn for_unit(p: &Placement, offset: usize, rows: usize) -> Result<Self> {
        let start = p.len.checked_add(offset).context("Ling unit frontier overflow")?;
        let mut tables = Self::prefill(std::iter::once(SequenceRows::placed(p, start, rows)))?;
        if let Some(images) = &p.images {
            if images.media.needed(start, start + rows).next().is_some() {
                let mut chunk = cuteafd_engine::media::MediaChunk::default();
                images.media.write_chunk(start, start + rows, &mut chunk)?;
                tables.image = Some(Arc::new(chunk));
            }
        }
        Ok(tables)
    }

    fn prefill<'a>(sequences: impl Iterator<Item=SequenceRows<'a>>) -> Result<Self> {
        let mut t = Self::default();
        let mut tables = Vec::new();
        t.cu_seqlens.push(0);
        for sequence in sequences {
            let SequenceRows { start, pages, rows, .. } = sequence;
            let used = t.sequence(sequence)?;
            t.seqlens.push(i32::try_from(start + rows)?);
            t.cu_seqlens.push(i32::try_from(t.rows())?);
            tables.push(&pages[..used]);
            t.width = t.width.max(used);
        }
        for pages in tables { t.page_row(pages)?; }
        Ok(t)
    }

    /// The head uses unit-local segment offsets, while MLA consumes cumulative
    /// query offsets and absolute cache lengths. They must describe the same rows.
    pub(super) fn check_unit(&self, unit: &Unit) -> Result<()> {
        ensure!(self.rows() == unit.rows.len() && self.rows() > 0
            && self.batch() == unit.segments.len().max(1)
            && self.cu_seqlens.len() == self.batch() + 1
            && self.cu_seqlens.first() == Some(&0)
            && self.cu_seqlens.last() == Some(&i32::try_from(self.rows())?)
            && self.seqlens.iter().all(|&len| len > 0 && (len as usize).div_ceil(PAGE) <= self.width)
            && self.width.checked_mul(self.batch()) == Some(self.page_table.len()),
            "Ling prefill unit differs from its MLA tables");
        for (i, segment) in unit.segments.iter().enumerate() {
            ensure!(!segment.rows.is_empty() && segment.rows.len() == segment.tokens.len()
                && self.cu_seqlens[i] == i32::try_from(segment.rows.start)?
                && self.cu_seqlens[i + 1] == i32::try_from(segment.rows.end)?
                && self.seqlens[i] == i32::try_from(segment.tokens.end)?,
                "Ling prefill segment {i} differs from its MLA tables");
        }
        Ok(())
    }

    pub(super) fn for_verify(sequences: &[(&mut Placement, &[u32])], pool_pages: usize, table_pages: usize)
        -> Result<Self> {
        Self::decode_rows(sequences.iter().map(|(p, tokens)| SequenceRows::placed(p, p.len, tokens.len())),
            pool_pages, table_pages)
    }

    #[cfg(test)]
    fn decode(sequences: &[(usize, usize, &[u32], usize)], pool_pages: usize, table_pages: usize)
        -> Result<Self> {
        Self::decode_rows(sequences.iter().map(SequenceRows::text), pool_pages, table_pages)
    }

    /// A decode/verify step's tables: every row is its own MLA batch entry (its sequence's
    /// pages and its own cache length `position + 1`), at the power-of-two page stride of the
    /// longest row. A row's operands therefore never depend on the rows sharing its step.
    fn decode_rows<'a>(sequences: impl Iterator<Item=SequenceRows<'a>>, pool_pages: usize, table_pages: usize)
        -> Result<Self> {
        let mut t = Self::default();
        let mut entries = Vec::new();
        t.cu_seqlens.push(0);
        for sequence in sequences {
            let SequenceRows { start, pages, rows, .. } = sequence;
            t.sequence(sequence)?;
            for position in start..start + rows {
                let used = (position + 1).div_ceil(PAGE);
                t.seqlens.push(i32::try_from(position + 1)?);
                t.cu_seqlens.push(i32::try_from(t.seqlens.len())?);
                entries.push(&pages[..used]);
                t.width = t.width.max(used);
            }
        }
        let longest = t.width;
        t.width = decode_page_stride(longest, pool_pages, table_pages);
        ensure!(t.width >= longest, "Ling step of {longest} pages exceeds its {}-page table", t.width);
        for pages in entries { t.page_row(pages)?; }
        Ok(t)
    }

    /// The per-row KDA, record and position tables of one sequence; returns its used pages.
    fn sequence(&mut self, sequence: SequenceRows<'_>) -> Result<usize> {
        let SequenceRows { slot, start, pages, rows, positions } = sequence;
        ensure!(rows > 0, "Ling step sequence without rows");
        let end = start.checked_add(rows).context("Ling frontier overflow")?;
        let used = end.div_ceil(PAGE);
        ensure!(used <= pages.len(), "Ling rows {start}..{end} past the sequence's {} pages", pages.len());
        let first = self.rows();
        for position in start..end {
            self.kda_slots.push(i32::try_from(slot)?);
            self.kda_first.push(i32::try_from(first)?);
            self.mla_slots.push(i64::from(pages[position / PAGE]) * PAGE as i64 + (position % PAGE) as i64);
        }
        self.positions.extend(match positions {
            Some(map) => map.rows(start, rows)?,
            None => rope::text_positions(start, rows)?,
        });
        if start == 0 { self.fresh.push(slot); }
        Ok(used)
    }

    fn page_row(&mut self, pages: &[u32]) -> Result<()> {
        for &page in pages { self.page_table.push(i32::try_from(page)?); }
        self.page_table.extend(std::iter::repeat_n(0, self.width - pages.len()));
        Ok(())
    }

    /// A decode step's tables padded to `bucket` rows with masked rows: no KDA slot, no MLA
    /// record, an empty cache, its own one-row sequence.
    pub fn padded(&self, bucket: usize) -> Result<Self> {
        let width = self.width;
        decode_graph::padded_to(self, self.rows(), bucket, self.batch() == self.rows(), |_, _| (), |t, _, masked| {
            t.kda_slots.push(masked.state_slot);
            t.kda_first.push(masked.seq_first);
            t.mla_slots.push(masked.kv_slot);
            t.positions.extend([masked.position; 3]);
            t.page_table.extend(std::iter::repeat_n(0, width));
            t.seqlens.push(masked.cache_length);
            t.cu_seqlens.push(t.seqlens.len() as i32);
        })
    }

    /// Decode stages every live row, including speculative rows. A prefill
    /// stages only the resumed and final pages. Whole interior pages seal
    /// from this wave's launch rows. Packed BMS prefill remains unsupported.
    fn bms_slots(&self, slots: usize, live: usize, prefill_end: Option<usize>) -> Result<Vec<i32>> {
        ensure!(live > 0 && live <= self.rows(), "Ling BMS invalid live rows");
        let active = &self.kda_slots[..live];
        ensure!(active.iter().all(|&s| s >= 0 && (s as usize) < slots), "Ling BMS slot outside staging");
        if let Some(end) = prefill_end {
            ensure!(self.batch() == 1 && live == self.rows() && active.iter().all(|&s| s == active[0]),
                "Ling BMS needs a singleton prefill unit");
            let stop = usize::try_from(self.seqlens[0])?;
            let start = stop.checked_sub(live).context("Ling BMS prefill starts before zero")?;
            let unit = start..stop;
            cuteafd_core::prefill_seals(unit.clone(), end)?;
            return crate::shared::bms_kernels::mla_staging_slots([(active[0] as usize, unit, Some(end))]);
        }
        ensure!(self.batch() == self.rows(), "Ling BMS decode requires one frontier per row");
        for row in 1..live {
            ensure!(active[row] != active[row - 1] || (self.seqlens[row] - 1) as usize % PAGE != 0,
                "Ling BMS verify crosses an open page");
        }
        let mut ids = active.to_vec();
        ids.resize(self.rows(), -1);
        Ok(ids)
    }

    /// Check the unaligned plane extents before any rank queues a write.
    fn check_uploads(encoded: &[(&'static str, Vec<u8>)],
        mut capacity: impl FnMut(&'static str) -> Result<usize>) -> Result<()> {
        for &(name, ref bytes) in encoded {
            let available = capacity(name)?;
            ensure!(bytes.len() <= available, "Ling prefill {name} needs {} B, admitted {available} B", bytes.len());
        }
        Ok(())
    }

    /// Each table's workspace plane and its little-endian bytes.
    fn encoded(&self, packed_prefill: bool) -> [(&'static str, Vec<u8>); 7] {
        let i32s = |v: &[i32]| le_bytes(v, i32::to_le_bytes);
        let i64s = |v: &[i64]| le_bytes(v, i64::to_le_bytes);
        // Each packed prefill member launches as a separate sequence. Its first row
        // is zero relative to its own projected inputs, even for a restored slot.
        let first = if packed_prefill { vec![0; self.rows() * 4] } else { i32s(&self.kda_first) };
        [("kda.slots", i32s(&self.kda_slots)), ("kda.first", first), ("mla.slots", i64s(&self.mla_slots)),
            ("positions", i64s(&self.positions)), ("page_table", i32s(&self.page_table)), ("seqlens", i32s(&self.seqlens)),
            ("cu_seqlens", i32s(&self.cu_seqlens))]
    }

    pub(super) fn rows(&self) -> usize { self.kda_slots.len() }
    fn batch(&self) -> usize { self.seqlens.len() }
}

/// Little-endian bytes of `values`, encoded into one buffer.
fn le_bytes<T: Copy, const N: usize>(values: &[T], encode: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * N);
    for &value in values { out.extend_from_slice(&encode(value)); }
    out
}

/// The terminal lifecycle of the execution's teardown. `Drained` only after a completed
/// drain: a failed or interrupted teardown stays failed, so a later `shutdown` or the owner's
/// `Drop` reports it and takes the fatal fail-safe path instead of releasing storage a
/// blocked stream may still use.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Terminal {
    Live,
    Retiring,
    Drained,
    Failed(String),
}

impl Terminal {
    /// Begin retirement. `Some` carries the outcome of an earlier teardown.
    fn retire(&mut self) -> Option<Result<()>> {
        match self {
            Self::Live => {
                *self = Self::Retiring;
                None
            }
            Self::Drained => Some(Ok(())),
            Self::Retiring => Some(Err(anyhow::anyhow!("Ling terminal teardown did not complete"))),
            Self::Failed(error) => Some(Err(anyhow::anyhow!("Ling terminal teardown failed: {error}"))),
        }
    }

    fn finish(&mut self, result: Result<()>) -> Result<()> {
        *self = match &result {
            Ok(()) => Self::Drained,
            Err(error) => Self::Failed(format!("{error:#}")),
        };
        result
    }
}

/// One coordinator rank's read-only device side: weights, kernels, owners, workspaces.
struct Rank<'a> {
    stream: Rc<Stream<'a>>,
    weights: RankWeights<'a>,
    decode: Kernels<'a>,
    /// The `*_live` twins, bound when bucketed decode graphs resolved on.
    live: Option<Kernels<'a>>,
    prefill: Kernels<'a>,
    commit: Option<ProjectedKdaCommit<'a>>,
    seal: Option<cuteafd_ffi::ling3::LingMlaBmsSeal<'a>>,
    seal_from: Option<cuteafd_ffi::ling3::LingMlaBmsSealFromLaunchRows<'a>>,
    kda: Rc<KdaBank<'a>>,
    mla: Rc<MlaBank<'a>>,
    decode_ws: Workspace<'a>,
    units: Vec<Workspace<'a>>,
    kda_scratch: Allocation<'a>,
}

/// What one run of plan entries executes over: a prefill unit or the decode step.
#[derive(Debug, Clone, Copy)]
struct Scope {
    /// The prefill wave slot; `None`: the decode workspace.
    unit: Option<usize>,
    /// The lane of receive slots: the wave slot, or the decode lane after them.
    lane: usize,
    /// Launch rows inside sections: the live rows, or a bucketed step's rung.
    rows: usize,
    /// Rows the joins move.
    live: usize,
    /// Sequences of the step (the KDA core's host check; no launch scalar).
    sequences: usize,
    /// MLA batch entries: one per sequence in a unit, one per launch row in a decode step.
    batch: usize,
    width: usize,
    speculative: bool,
    /// Sections launch the `*_live` twins with the step header.
    bucketed: bool,
    kind: ExpertV2SourceKind,
}

impl Scope {
    /// The scheduler has already checked page ownership. Enforce the executor's
    /// separate member limit before uploading any table or clearing fresh KDA slots.
    fn packed(unit: &Unit, tables: &Tables, members: usize) -> Result<Self> {
        ensure!((2..=members).contains(&unit.segments.len()),
            "Ling packed prefill exceeds the executor's {members}-member limit");
        ensure!(unit.rows.len() <= cuteafd_loader_ling3::families::ling3::workspace::KDA_CHUNK_ROWS as usize,
            "Ling segmented KDA requires a single chunk");
        let scope = Self::prefill(unit, tables)?;
        for (i, segment) in unit.segments.iter().enumerate() {
            ensure!(segment.sequence == i && segment.head == segment.prompt_end && !segment.snapshot,
                "Ling packed segment {i} has inconsistent output ownership");
        }
        Ok(scope)
    }

    fn prefill(unit: &Unit, tables: &Tables) -> Result<Self> {
        tables.check_unit(unit)?;
        let rows = tables.rows();
        Ok(Self { unit: Some(unit.slot), lane: unit.slot, rows, live: rows,
            sequences: tables.batch(), batch: tables.batch(), width: tables.width,
            speculative: false, bucketed: false, kind: ExpertV2SourceKind::Prefill })
    }
}

struct Core<'a> {
    cfg: Ling3Config,
    resolved: Resolved,
    library: &'a NativeLibrary,
    ranks: Vec<Rank<'a>>,
    peer: Option<PeerExchange<'a>>,
    plan: Plan,
    head: VocabularyHead<'a>,
    _head_workspace: Allocation<'a>,
    logits: Allocation<'a>,
}

pub struct LingExecution<'a> {
    /// Declared first: executables are destroyed before the operands they captured.
    graphs: Option<JoinedGraphs<'a>>,
    /// Before `core`: RTX experts that failed to record their completion drain its rank streams on Drop.
    experts: RoutedExperts<'a>,
    core: Core<'a>,
    selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    scatter: Option<super::scatter::Scatter<'a>>,
    /// The native NextN drafter, when mounted.
    mtp: Option<LingMtp<'a>>,
    unit_scopes: Vec<Option<ActiveUnit>>,
    /// Rows of the last speculative verify awaiting `accept`.
    verified: Option<usize>,
    /// A decode/verify graph cycle is open until `complete`.
    graph_active: bool,
    terminal: Terminal,
}

fn ffn_route(cfg: &Ling3Config, experts: &RoutedExperts<'_>, layer: usize) -> Ffn {
    if layer < cfg.first_dense { Ffn::Dense }
    else if experts.onboarded(layer) { Ffn::Local } else { Ffn::Spark }
}

/// Short contexts first. A step can pack one row per decode slot or a
/// complete chain per verify slot; the head always needs every live width.
fn warm_steps(slots: usize, capacity: usize, drafts: usize, pool: usize, table: usize)
    -> Vec<(usize, VerifyMode, usize)> {
    let mut steps = Vec::new();
    let mut width = decode_page_stride(1, pool, table);
    while width > 0 {
        for rows in 1..=capacity.min(slots * (drafts + 1)) {
            if rows <= slots { steps.push((width, VerifyMode::Decode, rows)); }
            if drafts > 0 { steps.push((width, VerifyMode::Verify, rows)); }
        }
        if width == pool.min(table) { break; }
        width = decode_page_stride(width + 1, pool, table);
    }
    steps
}

impl<'a> LingExecution<'a> {
    pub fn new(cfg: &Ling3Config, resolved: &Resolved, mounts: Vec<Mount<'a>>, experts: RoutedExperts<'a>,
        selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>)
        -> Result<Self> {
        check_launch(resolved)?;
        let count = mounts.len();
        ensure!(count == resolved.ranks(), "Ling mounts {count} ranks of a {}-GPU launch", resolved.ranks());
        let plan = Plan::build(cfg, count, |layer| ffn_route(cfg, &experts, layer))?;
        experts.validate(cfg.routed_layers())?;
        let names = programs::programs(resolved, cfg)?;
        let library = mounts[0].stream.device.library;
        let decode_rows = resolved.decode_rows;
        let unit_rows = usize::try_from(resolved.prefill.unit_rows)?;
        let waves = usize::try_from(resolved.prefill.waves)?;
        let reserves: Vec<graph_reserve::Resolved> = mounts.iter().map(|mount| mount.graph_reserve).collect();
        let state = DecodeGraphState::effective(resolved.decode_graphs, reserves.iter().copied());
        let bucketed = live_rows::resolve(resolved.buckets, live_rows::QUALIFIED, state, decode_rows, || {
            let Some(live) = &names.live else { return LiveDecodeRequirements::ineligible("no live program names") };
            let mut missing: Vec<String> = mounts.iter().flat_map(|mount| live.all()
                .filter(|program| !mount.programs.contains(program.name())).map(|program| program.name().to_owned()))
                .collect();
            missing.sort();
            missing.dedup();
            LiveDecodeRequirements::checked(Vec::new(), missing)
        })?;
        let mut ranks = Vec::with_capacity(count);
        for (rank, mount) in mounts.into_iter().enumerate() {
            let Mount { programs, weights, kda, mla, stream, graph_reserve: _ } = mount;
            let device = stream.device;
            ensure!(kda.readers().iter().any(|reader| Rc::ptr_eq(reader, &stream)),
                "Ling rank {rank} lane stream is not one of its KDA bank's prefix readers");
            let owns_mla = mla.layout().owned_layers().next().is_some();
            let bind = |names: &programs::Phase, capacity, decode, live|
                Kernels::bind(programs, cfg, names, capacity, decode, live, count, owns_mla);
            let decode = bind(&names.decode, decode_rows, true, false)?;
            let live = match (&names.live, bucketed) {
                (Some(live), true) => Some(bind(live, decode_rows, true, true)?),
                _ => None,
            };
            let prefill = bind(&names.prefill, cuteafd_ffi::ling3::MAX_PREFILL_ROWS, false, false)?;
            let (seal, seal_from) = if mla.bms.is_some() {
                let writers = names.bms.as_ref().context("Ling BMS programs absent")?;
                (Some(cuteafd_ffi::ling3::LingMlaBmsSeal::bind(programs, writers.seal.name())?),
                    Some(cuteafd_ffi::ling3::LingMlaBmsSealFromLaunchRows::bind(programs, writers.seal_from.name())?))
            } else { (None, None) };
            let drafter = kda.commit_operands().is_ok();
            let commit = drafter.then(|| ProjectedKdaCommit::bind(programs, names.kda_commit.name())).transpose()?;
            let step = RankStep { cfg, kda: KdaLayout::new(cfg, count, resolved.kda_state)?, ranks: count as u64,
                mla: owns_mla, context: resolved.context as u64, drafter };
            let decode_ws = Workspace::allocate(device, rank, "decode", &step, Phase::Decode, decode_rows)?;
            let units = (0..waves).map(|wave|
                Workspace::allocate(device, rank, &format!("unit.{wave}"), &step, Phase::NATIVE_PREFILL, unit_rows))
                .collect::<Result<Vec<_>>>()?;
            for kernels in std::iter::once(&decode).chain(&live) {
                for (name, needed) in kernels.scratch_needs(cfg)? { decode_ws.require_scratch(&name, needed)?; }
            }
            for (name, needed) in prefill.scratch_needs(cfg)? {
                for unit in &units { unit.require_scratch(&name, needed)?; }
            }
            let kda_scratch = workspace::kda_scratch(device, rank, &step, decode_rows, decode.kda.layout.scratch)?;
            let inv_freq = le_bytes(&resolved.rope.inv_freq(cfg)?, f32::to_le_bytes);
            device.run(|| {
                if let Some(bank) = &mla.bms {
                    // SAFETY: all list uploads and launches share this rank stream.
                    unsafe { library.reserve_h2d_ordered(bank.bind(0, None)?.seal_list, stream.raw)? };
                    for wave in std::iter::once(None).chain((0..waves).map(Some)) {
                        // SAFETY: this wave's table lives in the rank bank and is only
                        // uploaded and read on the rank stream, including graph replay.
                        unsafe { library.reserve_h2d_ordered(bank.table(wave)?, stream.raw)? };
                    }
                }
                for ws in std::iter::once(&decode_ws).chain(&units) {
                    library.copy_h2d(ws.plane("inv_freq")?, &inv_freq)?;
                    // SAFETY: the lane stream is live and idle on this device.
                    unsafe { ws.reserve_uploads(library, stream.raw)? };
                }
                Ok(())
            })?;
            ranks.push(Rank { stream, weights, decode, live, prefill, commit, seal, seal_from, kda, mla, decode_ws, units, kda_scratch });
        }
        ensure!(ranks.iter().all(|rank| rank.commit.is_some()) || ranks.iter().all(|rank| rank.commit.is_none()),
            "Ling ranks disagree on the drafter's KDA replay owners");
        let peer = match ranks.as_slice() {
            [a, b] => {
                let side = |rank: &Rank<'a>| RankDevice { device: rank.stream.device.id, stream: rank.stream.raw };
                // One attention and one FFN receive slot per lane, each an F32 `[rows, hidden]`
                // partial of the widest step; exactly the placement's `peer.recv` charge.
                let slot = unit_rows.max(decode_rows) * cfg.hidden * 4;
                let slots = usize::try_from(peer_slots(waves as u64))?;
                Some(PeerExchange::new_abortable_sized(library, [side(a), side(b)], &vec![slot; slots],
                    decode_rows * cfg.hidden * 4)?)
            }
            _ => None,
        };
        let devices: Vec<_> = ranks.iter().map(|rank| rank.stream.device).collect();
        let streams: Vec<_> = ranks.iter().map(|rank| rank.stream.raw).collect();
        let mut graphs = (state == DecodeGraphState::Captured)
            .then(|| JoinedGraphs::new(&devices, &streams, reserves)).transpose()?;
        if bucketed {
            graphs.as_mut().context("Ling bucketed decode graphs without a graph cache")?
                .use_live_ladder(live_rows::ladder(decode_rows))?;
        }
        let device = *devices.last().context("Ling launch without a rank")?;
        let head_workspace = Allocation::new(device, cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE,
            Tag::workspace("ling3.head.blas"))?;
        // SAFETY: the workspace outlives the head (both owned by `Core`, the head declared first).
        let head = device.run(|| unsafe { library.vocabulary_head_rows(head_workspace.buffer.ptr, cfg.hidden as u32,
            decode_rows as u32, cfg.vocab as u32, TargetHead::configured().native_mode()) })?;
        let logits = Allocation::new(device, decode_rows * cfg.vocab * 4, Tag::workspace("ling3.head.logits"))?;
        let core = Core { cfg: cfg.clone(), resolved: resolved.clone(), library, ranks, peer, plan, head,
            _head_workspace: head_workspace, logits };
        Ok(Self { graphs, core, selector_owners, experts, scatter: None, mtp: None, unit_scopes: vec![None; waves], verified: None, graph_active: false,
            terminal: Terminal::Live })
    }

    pub(super) fn mount_scatter(&mut self, owner: &cuteafd_loader_placement::placement::planner::Allocation) -> Result<()> {
        super::scatter::check_mount(self.scatter.is_some(), self.core.resolved.mtp)?;
        let rank = &self.core.ranks[0];
        self.scatter = Some(super::scatter::Scatter::new(rank.stream.device, owner, self.core.cfg.hidden,
            rank.units[0].rows, rank.units.len())?);
        Ok(())
    }

    /// Mount the native NextN drafter over its arena and pages, on rank 0's lane stream with
    /// the target's decode programs. Refused on a pair, for BMS records, without the KDA replay
    /// owners a speculative verify needs, and without its routed experts on this GPU.
    pub fn mount_mtp(&mut self, programs: &'a Programs<'a>, weights: RankWeights<'a>, pages: Rc<MtpPages<'a>>)
        -> Result<()> {
        let core = &self.core;
        mtp::check_launch(core.ranks.len(), core.resolved.record)?;
        ensure!(self.scatter.is_none(), "Ling NextN cannot mount with image scatter");
        ensure!(self.mtp.is_none(), "Ling NextN drafter mounted twice");
        ensure!(core.ranks.iter().all(|rank| rank.commit.is_some()), ExecutionError::NoReplay);
        ensure!(self.experts.onboarded(core.cfg.mtp_layer()), super::experts::ExpertsError::Unowned(core.cfg.mtp_layer()));
        let rank = &core.ranks[0];
        ensure!(Rc::ptr_eq(pages.stream(), &rank.stream), "Ling NextN pages order on another stream than rank 0's lane");
        ensure!(pages.pages() == rank.mla.layout().pages(), "Ling NextN pool differs from the target's pages");
        let cfg = &core.cfg;
        let names = programs::programs(&core.resolved, cfg)?;
        let capture = usize::try_from(core.resolved.prefill.unit_rows * core.resolved.prefill.waves)?;
        let inv_freq = le_bytes(&core.resolved.rope.inv_freq(cfg)?, f32::to_le_bytes);
        self.mtp = Some(LingMtp::new(programs, cfg, &names.decode, &programs::mtp_programs(cfg, core.resolved.decode_rows)?, weights, pages,
            core.resolved.decode_rows, capture, core.resolved.context, core.resolved.rope.mscale()?, &inv_freq)?);
        Ok(())
    }

    fn check_unit_slot(&self, unit: &Unit, tokens: &[u32]) -> Result<()> {
        let capacity = self.core.ranks[0].units.get(unit.slot).context("Ling unit slot outside the admitted waves")?.rows;
        ensure!(tokens.len() == unit.rows.len() && !tokens.is_empty() && tokens.len() <= capacity,
            "Ling unit of {} tokens differs from {} rows or exceeds its {capacity}-row workspace", tokens.len(), unit.rows.len());
        ensure!(self.unit_scopes[unit.slot].is_none(), "Ling prefill slot {} is still in use", unit.slot);
        Ok(())
    }

    fn start_unit(&mut self, unit: &Unit, scope: Scope, tables: &Tables, tokens: &[u32],
        end: Option<usize>, seals: Option<super::bms::Prefill>) -> Result<()> {
        // Mark the slot busy before the first rank can enqueue a write.
        // On failure a rank may already have mutated device state. Leave
        // the slot busy. Submission must shut down and rebuild the execution.
        let mut active = ActiveUnit::new(unit, scope)?;
        active.seals = seals;
        self.unit_scopes[unit.slot] = Some(active);
        self.core.upload(scope, tables, end)?;
        self.core.embed(scope, tokens)?;
        if let Some(chunk) = &tables.image {
            let rank = &self.core.ranks[0];
            self.scatter.as_mut().context("Ling image staging absent")?
                .inject(&rank.stream, &rank.units[unit.slot], chunk, tokens.len())?;
        }
        self.hook(unit, 0, plan::Phase::Entry, &mut None)
    }

    fn unit_scope(&self, unit: &Unit) -> Result<Scope> {
        self.unit_scopes.get(unit.slot).and_then(Option::as_ref)
            .with_context(|| format!("Ling unit {} slot {} was not begun", unit.index, unit.slot))?
            .check(unit)
    }

    /// Run one prefill hook's entries eagerly, in the plan's host order.
    fn hook(&mut self, unit: &Unit, layer: usize, phase: plan::Phase, wave: &mut Option<Wave>) -> Result<()> {
        let scope = self.unit_scope(unit)?;
        let core = &self.core;
        for chunk in core.plan.hook(layer, phase) {
            for index in chunk.range.clone() {
                let entry = core.plan.ranks[chunk.rank][index];
                match entry.op {
                    Op::Local(Local::Kda) if !unit.segments.is_empty() => {
                        let step = core.layer(chunk.rank, scope, entry.layer)?;
                        core.ranks[chunk.rank].stream.device.run(|| step.kda(entry.layer, &unit.segments))?;
                    }
                    Op::Local(Local::Mla) if core.resolved.record.is_bms() => {
                        let rank = &core.ranks[chunk.rank];
                        let launch = super::bms::PrefillLaunch {
                            plan: self.unit_scopes[unit.slot].as_ref().and_then(|u| u.seals.as_ref())
                                .context("Ling prefill seal plan absent")?,
                            seal: rank.seal.as_ref().context("Ling staged seal absent")?,
                            seal_from: rank.seal_from.as_ref().context("Ling launch-row seal absent")?,
                        };
                        let step = core.layer(chunk.rank, scope, entry.layer)?;
                        rank.stream.device.run(|| step.mla(entry.layer, Some(launch)))?;
                    }
                    Op::Local(local) => core.local(chunk.rank, scope, entry.layer, local)?,
                    Op::Join(join) => core.join(&mut self.experts, wave, chunk.rank, scope, entry.layer, join,
                        self.unit_scopes[unit.slot].as_ref().and_then(|active| active.origins.as_ref()))?,
                }
            }
        }
        Ok(())
    }

    /// Record only local sections over their final persistent operands. No
    /// scratch requests, KDA writes, expert waves or peer publications.
    pub fn prewarm_graphs(&mut self) -> Result<()> {
        let Some(graphs) = self.graphs.as_ref().filter(|g| g.attached()) else { return Ok(()) };
        let Some(_startup) = decode_graph::sites::startup(graphs::spans()) else { return Ok(()) };
        let bucketed = graphs.live();
        let pool = self.core.ranks.iter().map(|rank| rank.mla.layout().pages()).min().unwrap_or(0);
        let resolved = &self.core.resolved;
        let slots = resolved.concurrency.min(pool);
        let steps = warm_steps(slots, resolved.decode_rows, self.drafter(), pool, resolved.context.div_ceil(PAGE));
        self.drain()?;
        for (width, mode, live) in steps {
            let graphs = self.graphs.as_mut().context("Ling graph owner absent")?;
            let rows = graphs.bucket_rows(live);
            let speculative = mode == VerifyMode::Verify;
            let cycle = mode.graph_cycle(true).context("Ling scoring step in startup ladder")?;
            // SAFETY: same permanent lanes as serving, before scheduler startup.
            unsafe { graphs.begin_warm(cycle)?; }
            self.graph_active = true;
            let scope = Scope { unit: None, lane: self.unit_scopes.len(), rows, live, sequences: live.min(slots),
                batch: rows, width, speculative, bucketed, kind: mode.source_kind() };
            self.step(scope)?;
            if let Some(mtp) = &self.mtp {
                let target = target(&self.core, self.graphs.as_ref())?;
                mtp.prewarm(&target, live, width, !speculative)?;
            }
            self.complete()?;
        }
        tracing::info!(captures = self.graphs.as_ref().map_or(0, JoinedGraphs::progress), "Ling graph prewarm complete");
        Ok(())
    }

    /// Run the whole decode/verify plan: sections through the graph cache, joins eagerly.
    fn step(&mut self, scope: Scope) -> Result<()> {
        let core = &self.core;
        let mut wave = None;
        let active = self.graphs.as_ref().filter(|_| self.graph_active);
        for chunk in &core.plan.step {
            let Chunk { rank, range, section } = chunk;
            let entries = &core.plan.ranks[*rank][range.clone()];
            if !section {
                if active.is_some_and(JoinedGraphs::warming) { continue; }
                let Op::Join(join) = entries[0].op else { anyhow::bail!("Ling plan join chunk holds a launch") };
                core.join(&mut self.experts, &mut wave, *rank, scope, entries[0].layer, join, None)?;
                continue;
            }
            // The head has no live-row ABI. Its independent exact-row
            // section never reads padding or bakes a bucket's live count.
            let (scope, tail) = section_scope(entries, scope);
            let mut section = |_: &mut ()| -> Result<()> {
                entries.iter().try_for_each(|entry| match entry.op {
                    Op::Local(local) => core.local(*rank, scope, entry.layer, local),
                    Op::Join(_) => anyhow::bail!("Ling plan section holds a host join"),
                })?;
                if tail { core.head(scope, 0..scope.live)?; }
                Ok(())
            };
            match active {
                None => section(&mut ())?,
                Some(graphs) => {
                    let key = section_key(entries, range.start, scope);
                    // SAFETY: a section holds only this rank's local launches (`plan`), whose
                    // operands are planes of the decode workspace, state owners, weights and
                    // the decode lane's receive slots, all owned by `Core` and fixed for the
                    // launch; their shapes and scalars are functions of `key`. The step's
                    // tables, tokens and header were uploaded outside, on this stream.
                    unsafe {
                        graphs.run(*rank, key, core.ranks[*rank].stream.raw, &mut (), |_| (), &mut section, |_, ()| ())?;
                    }
                }
            }
        }
        ensure!(wave.is_none(), "Ling step ends with a Spark wave out");
        Ok(())
    }

    /// Terminal teardown: release the peer and Spark wait words first, so a lane stream
    /// blocked on a wait whose producer never arrives (a partial submission) completes; then
    /// drain every lane stream and clear graph storage before any captured owner is released.
    fn terminal_teardown(&mut self) -> Result<()> {
        if let Some(graphs) = &mut self.graphs { graphs.abandon(); }
        self.graph_active = false;
        if let Some(peer) = &self.core.peer { peer.publish_abort()?; }
        let device = self.core.ranks[0].stream.device;
        if let Some(spark) = self.experts.spark.as_mut() { device.run(|| spark.link().terminal_quiesce())?; }
        self.drain()?;
        if let Some(spark) = self.experts.spark.as_mut() {
            let link = spark.link();
            device.run(|| {
                link.terminal_drain_copies()?;
                link.terminal_release()
            })?;
        }
        if let Some(graphs) = &mut self.graphs {
            // SAFETY: every lane stream and the Spark consumers drained above.
            unsafe { graphs.clear_drained()?; }
        }
        if let Some(peer) = &self.core.peer { peer.finish_terminal(true); }
        Ok(())
    }

    fn drain(&self) -> Result<()> { self.core.ranks.iter().try_for_each(|rank| rank.stream.drain()) }
}

fn section_scope(entries: &[plan::Entry], scope: Scope) -> (Scope, bool) {
    if entries.last().is_some_and(|entry| entry.phase == plan::Phase::Tail) {
        (Scope { rows: scope.live, bucketed: false, ..scope }, true)
    } else { (scope, false) }
}

/// What a section's capture bakes: its plan position and launch rows, the speculative flag
/// when it holds a KDA core and the page-table stride when it holds an MLA.
fn section_key(entries: &[plan::Entry], op: usize, scope: Scope) -> graphs::Key {
    let holds = |local: Local| entries.iter().any(|entry| entry.op == Op::Local(local));
    use graphs::Route;
    let route = if holds(Local::NormFinal) { Route::Head }
        else if !holds(Local::Kda) { Route::Shared }
        else if scope.speculative { Route::Verify } else { Route::Decode };
    graphs::Key { layer: entries[0].layer, op, rows: scope.rows, route,
        geometry: GraphGeometry::paged(scope.width, scope.width, holds(Local::Mla)) }
}

/// The first `live` of `buffer`'s `rows` rows.
fn live_rows_of(buffer: Buffer, rows: usize, live: usize) -> Result<Buffer> {
    ensure!(live <= rows && buffer.bytes % rows == 0, "Ling live rows outside their plane");
    crate::shared::prefix::view(buffer, 0, buffer.bytes / rows * live)
}

impl<'a> Core<'a> {
    fn workspace(&self, rank: usize, scope: Scope) -> Result<&Workspace<'a>> {
        let rank = &self.ranks[rank];
        match scope.unit {
            None => Ok(&rank.decode_ws),
            Some(slot) => rank.units.get(slot).context("Ling unit slot outside the admitted waves"),
        }
    }

    /// Upload `tables` (and a bucketed step's header) into every rank's workspace on its lane
    /// stream and zero fresh sequences' KDA slots.
    fn upload(&self, scope: Scope, tables: &Tables, prefill_end: Option<usize>) -> Result<()> {
        let staging = if self.resolved.record.is_bms() {
            ensure!(scope.unit.is_some() == prefill_end.is_some(), "Ling BMS requires the full prefill frontier");
            let ids = tables.bms_slots(self.resolved.concurrency, scope.live, prefill_end)?;
            Some(le_bytes(&ids, i32::to_le_bytes))
        } else { None };
        let lib = self.library;
        // Encoded once and shared by every rank's upload.
        let encoded = tables.encoded(scope.unit.is_some() && scope.sequences > 1);
        if scope.unit.is_some() {
            for index in 0..self.ranks.len() {
                let ws = self.workspace(index, scope)?;
                Tables::check_uploads(&encoded, |name| Ok(ws.plane(name)?.bytes))?;
            }
        }
        let header = scope.bucketed.then(|| DecodeStepHeader::new(scope.live, scope.rows, scope.speculative)).transpose()?;
        for (index, rank) in self.ranks.iter().enumerate() {
            let ws = self.workspace(index, scope)?;
            let s = rank.stream.raw;
            // SAFETY: the plane is this workspace's, ordered on the lane stream behind its readers.
            let put = |plane: &'static str, data: &[u8]| unsafe { ws.upload(lib, plane, data, s) };
            rank.stream.device.run(|| {
                if let (Some(bank), Some(bytes)) = (&rank.mla.bms, &staging) {
                    // SAFETY: reserved for this wave on this same rank stream at startup.
                    unsafe { lib.copy_h2d_reserved(bank.table(scope.unit)?, bytes, s)? };
                }
                for (plane, data) in &encoded { put(plane, data)?; }
                if let Some(header) = &header { put("step_header", header.as_bytes())?; }
                for &slot in &tables.fresh {
                    for layer in self.cfg.kda_layers() {
                        for view in rank.kda.slot(layer, slot)? {
                            // SAFETY: a fresh request's own slot, ordered on the lane stream.
                            unsafe { lib.cuda_zero_bytes_async(view, view.bytes, s)? };
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Embed `tokens` on rank 0 (the embedding's holder) into its `hidden` plane.
    fn embed(&self, scope: Scope, tokens: &[u32]) -> Result<()> {
        let rank = &self.ranks[0];
        let ws = self.workspace(0, scope)?;
        let embedding = rank.weights.embedding.as_ref().context("Ling rank 0 holds the embedding")?;
        let ids = ws.rows("tokens", 0, tokens.len(), 1, 4)?;
        let out = ws.rows("hidden", 0, tokens.len(), self.cfg.hidden, 2)?;
        rank.stream.device.run(|| embedding.embed(tokens, ids, 1, out, rank.stream.raw))
    }

    /// `rank`'s layer step over `scope`'s workspace.
    fn layer(&self, index: usize, scope: Scope, layer: usize) -> Result<Layer<'_, 'a>> {
        let rank = &self.ranks[index];
        let ws = self.workspace(index, scope)?;
        let decode = scope.unit.is_none();
        let (kda, mla) = match self.cfg.attention.get(layer) {
            Some(Ling3Attention::Kda) => {
                let state = rank.kda.layer(layer)?;
                // Decode writes the bank's replay records when a drafter allocated them (the
                // step workspace then charges none); prefill units always use their own plane.
                let replay = match (decode, state.replay) {
                    (true, Some(replay)) => replay,
                    (true, None) if scope.speculative => return Err(ExecutionError::NoReplay.into()),
                    _ => ws.plane("kda.replay")?,
                };
                let scratch = if decode { rank.kda_scratch.buffer } else { ws.plane("scratch")? };
                (Some(KdaBatch { state: state.state, conv: state.conv, replay, scratch, sequences: scope.sequences,
                    state_slots: rank.kda.layout().slots(), speculative: scope.speculative }), None)
            }
            Some(Ling3Attention::Mla) if rank.mla.layout().owns(layer) => (None, Some(MlaBatch {
                bms: self.resolved.record.is_bms().then(|| rank.mla.bms_binding(layer, scope.unit)).transpose()?,
                cache: rank.mla.layer(layer)?, cache_pages: rank.mla.layout().pages(), batch: scope.batch,
                page_table_width: scope.width, rope_mscale: self.resolved.rope.mscale()? })),
            // The other rank's whole MLA layer, or the final norm past the last layer.
            _ => (None, None),
        };
        let (k, live) = match (decode, scope.bucketed) {
            (true, true) => (rank.live.as_ref().context("Ling bucketed step without live kernels")?,
                ws.plane("step_header")?.ptr.cast_const().cast()),
            (true, false) => (&rank.decode, std::ptr::null()),
            (false, _) => (&rank.prefill, std::ptr::null()),
        };
        let peer = self.peer.as_ref().map(|peer| -> Result<PeerView> {
            Ok(PeerView { rank: index, attention: peer.recv_buffer(index, Slot::Attention.index(scope.lane))?,
                ffn: peer.recv_buffer(index, Slot::Ffn.index(scope.lane))? })
        }).transpose()?;
        Ok(Layer { cfg: &self.cfg, k, w: &rank.weights, ws, library: self.library, stream: rank.stream.raw,
            rows: scope.rows, live, kda, mla, peer })
    }

    fn local(&self, rank: usize, scope: Scope, layer: usize, local: Local) -> Result<()> {
        let step = self.layer(rank, scope, layer)?;
        self.ranks[rank].stream.device.run(|| step.run(layer, local))
    }

    /// One host join of `rank` at `layer`; joins move the live rows only.
    fn join(&self, experts: &mut RoutedExperts<'a>, wave: &mut Option<Wave>, rank: usize, scope: Scope, layer: usize,
        join: Join, origins: Option<&Arc<ReplyOrigins>>) -> Result<()> {
        let peer = || self.peer.as_ref().context("Ling peer join on one coordinator rank");
        let l = self.layer(rank, scope, layer)?;
        let live = |buffer: Result<Buffer>| live_rows_of(buffer?, scope.rows, scope.live);
        let device = self.ranks[rank].stream.device;
        match join {
            Join::Push(slot, payload) => {
                let h = self.cfg.hidden;
                let source = match payload {
                    Payload::Partial => l.ws.rows("partial", 0, scope.live, h, 4)?,
                    Payload::Hidden => l.ws.rows("hidden", 0, scope.live, h, 2)?,
                    Payload::Update => l.ws.rows("update", 0, scope.live, h, 2)?,
                    Payload::Delta => l.ws.rows("delta", 0, scope.live, h, 2)?,
                };
                peer()?.push(rank, slot.index(scope.lane), source.ptr.cast_const(), source.bytes)
            }
            Join::Signal(slot) => peer()?.signal(rank, slot.index(scope.lane)),
            Join::Wait(slot) => peer()?.wait(rank, slot.index(scope.lane)),
            Join::SparkSend => {
                ensure!(wave.is_none(), "Ling layer {layer} sends over a Spark wave still out");
                // SAFETY: the normalized rows and routes were written on this stream, which the
                // quantizer and staging copies follow; `delta` is free before `SparkLand` and the
                // workspace outlives the wave.
                *wave = Some(device.run(|| unsafe {
                    let (ids, weights) = l.routes()?;
                    experts.send(layer, scope.live, scope.kind, origins.cloned(), live(l.input())?, (live(Ok(ids))?, live(Ok(weights))?),
                        live(l.delta())?, l.stream)
                })?);
                Ok(())
            }
            Join::SparkLand => {
                let wave = wave.take().context("Ling Spark landing without its wave")?;
                ensure!(wave.layer == layer && wave.rows == scope.live, "Ling wave lands on another layer or step");
                // SAFETY: the shared output and delta are this workspace's planes on the landing stream.
                device.run(|| unsafe { experts.land(wave, live(l.shared_output())?, live(l.delta())?, l.stream) })
            }
            Join::LocalExperts => device.run(|| {
                let (ids, weights) = l.routes()?;
                let input = live(l.input())?;
                let shared = (self.ranks.len() == 1).then(|| live(l.shared_output())).transpose()?;
                // SAFETY: input, routes and (on TP1) the shared output were written on this stream;
                // `x` is free as the F32 narrowing target once the owner read its rows (stream order).
                unsafe { experts.local(rank, l.library, &l.k.add, layer, scope.live, input,
                    (live(Ok(ids))?, live(Ok(weights))?), shared, live(l.delta())?, input, l.cfg.hidden, l.stream) }
            }),
        }
    }

    /// The vocabulary head of the head rank's normalized rows `rows` of `scope`'s workspace.
    fn head(&self, scope: Scope, rows: std::ops::Range<usize>) -> Result<DeviceLogits> {
        ensure!(!rows.is_empty() && rows.len() <= self.resolved.decode_rows,
            "Ling head of {} rows exceeds DECODE_ROWS", rows.len());
        let index = self.ranks.len() - 1;
        let rank = &self.ranks[index];
        let x = self.workspace(index, scope)?.rows("x", rows.start, rows.len(), self.cfg.hidden, 2)?;
        let weight = rank.weights.head()?;
        // SAFETY: normalized rows, the arena head and the logits owner outlive the lane stream.
        rank.stream.device.run(|| unsafe { target_head::launch(TargetHead::configured(), &self.head, x.ptr, weight.ptr,
            self.logits.buffer.ptr.cast(), rows.len(), rank.stream.raw) })?;
        Ok(self.logits(rows.len()))
    }

    // Replaying the head skips its host closure. Its output descriptor is fixed.
    fn logits(&self, rows: usize) -> DeviceLogits {
        DeviceLogits { ptr: self.logits.buffer.ptr, rows, vocab: self.cfg.vocab, stride: self.cfg.vocab,
            stream: self.ranks[self.ranks.len() - 1].stream.raw, greedy: None }
    }
}

/// Unit-local (first, count) for both BF16 planes and the final RMSNorm launch.
/// NextN already normalized the whole unit in end_unit on the sole rank's stream.
pub(super) fn prefill_norm_rows(unit_rows: usize, rows: &std::ops::Range<usize>, nextn: bool) -> Result<Option<(usize, usize)>> {
    ensure!(!rows.is_empty() && rows.end <= unit_rows, "Ling head rows outside the unit");
    Ok((!nextn).then_some((rows.start, rows.len())))
}

impl<'a> NextnExecution<'a, Placement> for LingExecution<'a> {
    type Ticket = Ticket;

    fn library(&self) -> &'a NativeLibrary { self.core.library }

    fn require_live(&self) -> Result<()> {
        ensure!(self.terminal == Terminal::Live, "Ling engine retired");
        if let Some(peer) = &self.core.peer { peer.require_live()?; }
        if self.experts.spark.is_some() { crate::shared::spark_waves::healthy()?; }
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        if let Some(done) = self.terminal.retire() { return done; }
        let result = self.terminal_teardown();
        self.terminal.finish(result)
    }

    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()> {
        super::ready::selector_ready(selector, &self.core.resolved.devices, &self.selector_owners)
    }

    fn route(&self, layer: usize) -> FfnRoute {
        match ffn_route(&self.core.cfg, &self.experts, layer) {
            Ffn::Dense | Ffn::Local => FfnRoute::Local,
            Ffn::Spark => FfnRoute::Spark,
        }
    }

    // The scheduler packs live rows; a bucketed step pads to its rung inside `verify`.
    fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
    fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
    fn coverage(&self) -> Option<Rc<LaunchCoverage>> { self.graphs.as_ref().map(JoinedGraphs::coverage) }
    fn replayed(&self) -> u64 { self.graphs.as_ref().map_or(0, JoinedGraphs::replayed) }

    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        self.hook(unit, layer, plan::Phase::Attention, &mut None)
    }

    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        self.hook(unit, layer, plan::Phase::Ffn, &mut None)
    }

    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Ticket> {
        let mut wave = None;
        self.hook(unit, layer, plan::Phase::Send, &mut wave)?;
        let active = self.unit_scopes[unit.slot].as_ref().context("Ling prefill send without an active unit")?;
        Ok(Ticket { slot: unit.slot, index: unit.index, origins: active.origins.clone(),
            wave: wave.context("Ling send hook of a layer without a Spark wave")? })
    }

    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Ticket) -> Result<()> {
        ensure!(ticket.slot == unit.slot && ticket.wave.layer == layer, "Ling wave lands on another unit or layer");
        self.unit_scopes.get(unit.slot).and_then(Option::as_ref).context("Ling reply without an active unit")?
            .check_reply(ticket.index, ticket.origins.as_ref())?;
        let mut wave = Some(ticket.wave);
        self.hook(unit, layer, plan::Phase::Land, &mut wave)?;
        ensure!(wave.is_none(), "Ling land hook left its Spark wave out");
        Ok(())
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        let scope = self.unit_scope(unit)?;
        self.hook(unit, self.core.cfg.layers, plan::Phase::Exit, &mut None)?;
        let Some(mtp) = &self.mtp else { return Ok(()) };
        // The NextN input of every unit row: its final-normed hidden, kept for the call's catch-up.
        let core = &self.core;
        core.local(0, scope, core.cfg.layers, Local::NormFinal)?;
        let rank = &core.ranks[0];
        let x = self.core.workspace(0, scope)?.rows("x", 0, scope.rows, core.cfg.hidden, 2)?;
        ensure!(unit.rows.end <= mtp.capture_capacity()?, "Ling prefill call of {} rows exceeds the NextN capture",
            unit.rows.end);
        let capture = mtp.capture_rows(unit.rows.start, scope.rows)?;
        // SAFETY: the unit's rows and the capture plane are live owners of rank 0, ordered on its lane.
        rank.stream.device.run(|| unsafe { copy_device_ordered(core.library, capture, x, x.bytes, rank.stream.raw) })
    }

    fn head(&mut self, unit: &Unit, rows: std::ops::Range<usize>) -> Result<DeviceLogits> {
        let scope = self.unit_scope(unit)?;
        let core = &self.core;
        if let Some((first, count)) = prefill_norm_rows(scope.rows, &rows, self.mtp.is_some())? {
            let index = core.ranks.len() - 1;
            let norm = Scope { rows: count, live: count, ..scope };
            let step = core.layer(index, norm, core.cfg.layers)?;
            let slice = |plane| step.ws.rows(plane, first, count, core.cfg.hidden, 2);
            // Keep x at the unit offset consumed by the head on this same stream.
            core.ranks[index].stream.device.run(|| {
                step.norm_with(slice("hidden")?, step.w.final_norm()?, slice("x")?)
            })?;
        }
        self.core.head(scope, rows)
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        self.unit_scope(unit)?;
        self.unit_scopes[unit.slot] = None;
        Ok(())
    }

    fn accept(&mut self, kept: &[Kept]) -> Result<()> {
        let rows = self.verified.take().context("Ling accept without a speculative verify")?;
        let tables = commit_tables(kept, rows)?;
        if tables.is_empty() { return Ok(()); }
        let (sequences, data) = (tables.len() / 3, le_bytes(&tables, i32::to_le_bytes));
        let lib = self.core.library;
        for rank in &self.core.ranks {
            let commit = rank.commit.as_ref().ok_or(ExecutionError::NoReplay)?;
            let dst = crate::shared::prefix::view(rank.decode_ws.plane("kda.tables")?, 0, data.len())?;
            let [state, conv, replay] = rank.kda.commit_operands()?;
            let batch = CommitBatch { sequences, layers: self.core.cfg.kda_layers().len(),
                slots: rank.kda.layout().slots(), state, conv_state: conv, replay, tables: dst };
            let s = rank.stream.raw;
            rank.stream.device.run(|| {
                // SAFETY: the tables follow the verify on this stream; the pools are the bank's.
                unsafe {
                    rank.decode_ws.upload(lib, "kda.tables", &data, s)?;
                    commit.launch(batch, s)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn cancel(&mut self, _: &Placement) -> Result<()> {
        // Replay is per-step scratch: an unaccepted verify left the recurrent state unchanged.
        self.verified = None;
        Ok(())
    }

    fn complete(&mut self) -> Result<()> {
        ensure!(self.unit_scopes.iter().all(Option::is_none), "Ling step completes with a unit still open");
        if !self.graph_active { return Ok(()); }
        let graphs = self.graphs.as_mut().context("Ling graph owner absent")?;
        let warming = graphs.warming();
        // SAFETY: every rank submission of the round (accept or cancel included) is queued.
        unsafe { graphs.complete()?; }
        self.graph_active = false;
        if warming || (decode_graph::census::enabled() && graphs.needs_boundary()) {
            // Settle capture charges before admitting the next startup geometry.
            let started = std::time::Instant::now();
            self.drain()?;
            let graphs = self.graphs.as_mut().context("Ling graph owner absent")?;
            graphs.record_drain(started.elapsed());
            graphs.poll()?;
        }
        Ok(())
    }

    fn drafter(&self) -> usize { if self.mtp.is_some() { self.core.resolved.mtp } else { 0 } }

    fn mtp_draft(&mut self, proposals: &[Propose], select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>)
        -> Result<Vec<Vec<u32>>> {
        ensure!(!self.graph_active && self.verified.is_none(), "Ling NextN draft inside an open step");
        let mtp = self.mtp.as_ref().context("Ling has no admitted drafter")?;
        if self.graphs.as_ref().is_some_and(JoinedGraphs::attached) {
            // SAFETY: the lane streams and banks are live and this execution's alone.
            unsafe { self.graphs.as_mut().context("Ling graph owner absent")?.begin(Cycle::Decode)?; }
            self.graph_active = true;
        }
        let graphs = self.graphs.as_ref().filter(|_| self.graph_active);
        let drafted = target(&self.core, graphs).and_then(|target| self.core.ranks[0].stream.device.run(||
            mtp.draft(&target, &mut self.experts, proposals, select)));
        match drafted {
            Ok(drafts) => self.complete().map(|()| drafts),
            Err(error) => {
                // Terminal: `shutdown` releases wait words, then drains.
                if let Some(graphs) = &mut self.graphs { graphs.abandon(); }
                self.graph_active = false;
                Err(error)
            }
        }
    }

    fn mtp_discard(&mut self, slot: usize) -> Result<()> {
        match &self.mtp {
            Some(mtp) => mtp.pages.discard(slot),
            None => Ok(()),
        }
    }
}

impl<'a> Execution<'a> for LingExecution<'a> {
    fn seal_committed(&mut self, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        use crate::shared::prefix::view;
        ensure!(!self.graph_active && self.verified.is_none(), "Ling BMS seal before step completion");
        let pages = self.core.ranks.iter().map(|r| r.mla.layout().pages()).min().context("Ling rank absent")?;
        let data = super::bms::commit_list(seals, self.core.resolved.concurrency, pages)?;
        let column = seals.len() * 4;
        for rank in &self.core.ranks {
            if rank.mla.layout().owned_layers().next().is_none() { continue; }
            let seal = rank.seal.as_ref().context("Ling BMS seal program absent")?;
            let list = rank.mla.bms.as_ref().context("Ling BMS bank absent")?.bind(0, None)?.seal_list;
            let source_slots = view(list, 0, column)?;
            let page_ids = view(list, column, column)?;
            let stream = rank.stream.raw;
            rank.stream.device.run(|| {
                // SAFETY: startup reserved this list on the same stream as every reader.
                unsafe { self.core.library.copy_h2d_reserved(list, &data, stream)? };
                for layer in rank.mla.layout().owned_layers() {
                    let b = rank.mla.bms_binding(layer, None)?;
                    let batch = cuteafd_ffi::ling3::BmsSealBatch { count: seals.len(), num_pages: pages,
                        staging_slots_count: b.slots, staging_slot_stride: b.slot_stride, staging: b.staging,
                        cache: rank.mla.layer(layer)?, source_slots, page_ids };
                    // SAFETY: commit_list checked slots and page IDs against the admitted
                    // rank capacities. All buffers stay in the rank bank through drain.
                    unsafe { seal.launch(batch, stream)? };
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn discard_staged(&mut self, slot: usize, start: usize, rows: usize) -> Result<()> {
        for rank in &self.core.ranks {
            rank.stream.device.run(|| {
                for layer in rank.mla.layout().owned_layers() {
                    let tail = rank.mla.bms_binding(layer, None)?.rejected(slot, start, rows)?;
                    // SAFETY: only this slot's rejected rows, ordered after verify on its stream.
                    unsafe { self.core.library.cuda_zero_bytes_async(tail, tail.bytes, rank.stream.raw)? };
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn poll_idle(&mut self) -> Result<()> {
        // No next begin_persistent while parked. Leave any unfinished events pending.
        ensure!(!self.graph_active, "Ling scheduler idle inside a graph cycle");
        if let Some(graphs) = &mut self.graphs { graphs.poll()?; }
        Ok(())
    }

    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32], end: usize) -> Result<()> {
        self.check_unit_slot(unit, tokens)?;
        ensure!(unit.segments.is_empty(), "Ling singleton prefill cannot accept packed segments");
        // Check the entire call before the first wave can write KV. A restored
        // image needs no scatter, but still shifts every following text row.
        super::scatter::check_prefill(p, end, self.scatter.is_some(), self.mtp.is_some())?;
        let tables = Tables::for_unit(p, unit.rows.start, tokens.len())?;
        let seals = if self.core.resolved.record.is_bms() {
            let start = p.len.checked_add(unit.rows.start).context("Ling BMS unit frontier overflow")?;
            let stop = start.checked_add(tokens.len()).context("Ling BMS unit end overflow")?;
            let pool = self.core.ranks.iter().map(|r| r.mla.layout().pages()).min().context("Ling rank absent")?;
            Some(super::bms::Prefill::new(p.slot, &p.pages, start..stop, end,
                self.core.resolved.concurrency, pool)?)
        } else { None };
        self.start_unit(unit, Scope::prefill(unit, &tables)?, &tables, tokens, Some(end), seals)
    }

    fn begin_packed(&mut self, unit: &Unit, tables: &Tables, tokens: &[u32]) -> Result<()> {
        ensure!(tables.image.is_none(), "Ling packed prefill cannot contain images");
        ensure!(!self.core.resolved.record.is_bms(), "Ling BMS does not support packed prefill");
        self.check_unit_slot(unit, tokens)?;
        ensure!(self.mtp.is_none() && self.core.resolved.mtp == 0, "Ling packed prefill cannot capture NextN");
        let scope = Scope::packed(unit, tables, self.packed_members())?;
        self.start_unit(unit, scope, tables, tokens, None, None)
    }

    fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits> {
        let decode_rows = self.core.resolved.decode_rows;
        ensure!(step.capacity == decode_rows && step.rows <= step.capacity, "Ling verify capacity differs from DECODE_ROWS");
        ensure!(!self.graph_active, "Ling verify before the previous step completed");
        let speculative = step.mode == VerifyMode::Verify;
        ensure!(!speculative || self.core.ranks.iter().all(|rank| rank.commit.is_some()), ExecutionError::NoReplay);
        ensure!(sequences.iter().all(|(p, _)| p.images.as_ref().is_none_or(|i|
            self.mtp.is_none() && p.len >= i.media.prompt_len())), "Ling image decode requires a complete prompt without NextN");
        let pool = self.core.ranks.iter().map(|rank| rank.mla.layout().pages()).min().unwrap_or(0);
        let tables = Tables::for_verify(sequences, pool, self.core.resolved.context.div_ceil(PAGE))?;
        ensure!(tables.rows() == step.rows, "Ling verify rows differ from the step");
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect();
        let cycle = step.mode.graph_cycle(self.graphs.as_ref().is_some_and(JoinedGraphs::attached));
        let graphs = self.graphs.as_ref().filter(|_| cycle.is_some());
        let bucketed = graphs.is_some_and(JoinedGraphs::live);
        let launch = graphs.map_or(step.rows, |graphs| graphs.bucket_rows(step.rows));
        let tables = if bucketed { tables.padded(launch)? } else { tables };
        let scope = Scope { unit: None, lane: self.unit_scopes.len(), rows: launch, live: step.rows, sequences: sequences.len(),
            batch: tables.batch(),
            width: tables.width, speculative, bucketed, kind: step.mode.source_kind() };
        self.core.upload(scope, &tables, None)?;
        self.core.embed(scope, &tokens)?;
        if let Some(cycle) = cycle {
            // SAFETY: the lane streams and banks are live and this execution's alone.
            unsafe { self.graphs.as_mut().context("Ling graph owner absent")?.begin(cycle)?; }
            self.graph_active = true;
        }
        let result = self.step(scope).map(|()| self.core.logits(step.rows));
        if result.is_err() && self.graph_active {
            // Terminal: `shutdown` releases wait words, then drains.
            if let Some(graphs) = &mut self.graphs { graphs.abandon(); }
            self.graph_active = false;
        }
        self.verified = (speculative && result.is_ok()).then_some(step.rows);
        result
    }

    fn mtp_update(&mut self, source: Source, catchups: &[Catchup]) -> Result<()> {
        let mtp = self.mtp.as_ref().context("Ling has no admitted drafter")?;
        let graphs = self.graphs.as_ref().filter(|_| self.graph_active);
        let target = target(&self.core, graphs)?;
        self.core.ranks[0].stream.device.run(|| mtp.update(&target, source, catchups))
    }
}

/// What a NextN call borrows from the one coordinator rank.
fn target<'r, 'a>(core: &'r Core<'a>, graphs: Option<&'r JoinedGraphs<'a>>) -> Result<mtp::Target<'r, 'a>> {
    let rank = &core.ranks[0];
    Ok(mtp::Target { library: core.library,
        embedding: rank.weights.embedding.as_ref().context("Ling rank 0 holds the embedding")?, head: &core.head,
        head_weight: rank.weights.head()?, logits: core.logits.buffer, vocab: core.cfg.vocab,
        verify: rank.decode_ws.plane("x")?, graphs })
}

/// The commit's `[3, sequences]` I32 tables over the sequences a `rows`-row verify keeps: slots,
/// first rows, accepted rows. A sequence without a keep leaves its recurrent state alone.
pub(super) fn commit_tables(kept: &[Kept], rows: usize) -> Result<Vec<i32>> {
    let kept: Vec<(&Kept, usize)> = kept.iter().filter_map(|k| Some((k, k.kept?))).collect();
    ensure!(kept.iter().all(|(k, _)| k.first_row + k.rows <= rows), "Ling accept outside its verify rows");
    kept.iter().map(|(k, _)| k.slot).chain(kept.iter().map(|(k, _)| k.first_row))
        .chain(kept.iter().map(|&(_, accepted)| accepted)).map(|value| Ok(i32::try_from(value)?)).collect()
}

impl Drop for LingExecution<'_> {
    fn drop(&mut self) {
        decode_graph::fatal_drain(self.shutdown(), "Ling execution owner drop");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bms_writer_stages_resumed_and_call_final_pages_only() -> Result<()> {
        let pages = [4, 1, 3, 7];
        let unit = |start, rows| Tables::build(&[(2, start, &pages, rows)]);
        assert_eq!(unit(60, 4)?.bms_slots(3, 4, Some(192))?, [2; 4]);
        assert_eq!(unit(64, 64)?.bms_slots(3, 64, Some(192))?, [-1; 64]);
        assert_eq!(unit(128, 64)?.bms_slots(3, 64, Some(192))?, [2; 64]);
        let tail = unit(64, 67)?.bms_slots(3, 67, Some(131))?;
        assert_eq!(tail[..64], [-1; 64]);
        assert_eq!(tail[64..], [2; 3]);
        assert!(unit(60, 5)?.bms_slots(3, 5, Some(192)).is_err());
        assert!(unit(64, 63)?.bms_slots(3, 63, Some(192)).is_err());
        Ok(())
    }

    #[test]
    fn bms_writer_masks_graph_padding_and_bounds_verify() -> Result<()> {
        let pages = [4, 1];
        let verify = Tables::decode(&[(2, 62, &pages, 2), (1, 64, &[7, 5], 1)], 16, 8)?.padded(8)?;
        assert_eq!(verify.bms_slots(3, 3, None)?, [2, 2, 1, -1, -1, -1, -1, -1]);
        assert!(verify.bms_slots(2, 3, None).is_err());
        let crossing = Tables::decode(&[(2, 63, &pages, 2)], 16, 8)?;
        assert!(crossing.bms_slots(3, 2, None).is_err());
        Ok(())
    }

    #[test]
    fn prefill_norm_covers_only_the_scored_rows_once() -> Result<()> {
        let mut covered = Vec::new();
        for chunk in [3..7, 7..11, 11..13] {
            let (first, count) = prefill_norm_rows(13, &chunk, false)?.unwrap();
            covered.extend(first..first + count);
            assert_eq!(prefill_norm_rows(13, &chunk, true)?, None);
        }
        assert_eq!(covered, (3..13).collect::<Vec<_>>());
        assert_eq!(prefill_norm_rows(8192, &(8191..8192), false)?, Some((8191, 1)));
        assert_eq!(prefill_norm_rows(1, &(0..1), false)?, Some((0, 1)));
        for nextn in [false, true] {
            assert!(prefill_norm_rows(13, &(3..3), nextn).is_err());
            assert!(prefill_norm_rows(13, &(12..14), nextn).is_err());
        }
        Ok(())
    }

    #[test]
    fn packed_tables_fit_only_the_admitted_member_and_page_extents() -> Result<()> {
        let cfg = super::super::options::tests::config();
        let encoded = Tables::build(&[(2, 126, &[7, 9, 11], 3), (5, 0, &[3], 1)])?.encoded(true);
        for ranks in [1, 2] {
            let step = RankStep { cfg: &cfg, kda: KdaLayout::new(&cfg, ranks,
                cuteafd_loader_ling3::families::ling3::cache::KdaState::F32)?, ranks: ranks as u64,
                mla: true, context: 129, drafter: false };
            let check = |phase, context, short: &str| -> Result<()> {
                let layout = RankStep { context, ..step };
                let (planes, bytes) = workspace::carve(&layout, phase, 4)?;
                assert_eq!(bytes as u64, layout.total(phase, 4)?);
                Tables::check_uploads(&encoded, |name| {
                    let plane = planes.iter().find(|p| p.0 == name).context("missing upload")?;
                    Ok(plane.2 - usize::from(name == short))
                })
            };
            let packed = Phase::Prefill { members: 2 };
            check(packed, 129, "")?;
            assert!(check(Phase::NATIVE_PREFILL, 129, "").is_err());
            assert!(check(packed, 128, "").is_err());
            for name in ["page_table", "seqlens", "cu_seqlens"] {
                assert!(check(packed, 129, name).unwrap_err().to_string().contains(name));
            }
        }
        Ok(())
    }

    /// Per-row KDA slots and first rows, physical MLA record slots, M-RoPE positions,
    /// zero-padded page tables and cumulative query lengths of a two-sequence unit.
    #[test]
    fn unit_tables_address_rows_records_and_pages() -> Result<()> {
        let (a, b) = ([7u32, 9, 11], [3u32]);
        let t = Tables::build(&[(2, 126, &a, 3), (5, 0, &b, 1)])?;
        assert_eq!(t.kda_slots, [2, 2, 2, 5]);
        assert_eq!(t.kda_first, [0, 0, 0, 3]);
        // Rows 126, 127 on page 9 (logical 1), 128 on page 11 (logical 2); row 0 on page 3.
        assert_eq!(t.mla_slots, [9 * 64 + 62, 9 * 64 + 63, 11 * 64, 3 * 64]);
        assert_eq!(t.positions, [126, 126, 126, 127, 127, 127, 128, 128, 128, 0, 0, 0]);
        assert_eq!((t.width, t.page_table.as_slice()), (3, &[7, 9, 11, 3, 0, 0][..]));
        assert_eq!((t.seqlens.as_slice(), t.cu_seqlens.as_slice()), (&[129, 1][..], &[0, 3, 4][..]));
        assert_eq!(t.fresh, [5]);
        assert!(Tables::build(&[(0, 120, &a[..1], 10)]).is_err(), "rows past the admitted pages");
        assert!(Tables::build(&[(0, 0, &a, 0)]).is_err());
        Ok(())
    }

    #[test]
    fn prefill_scope_binds_mla_entries_to_member_rows_and_frontiers() -> Result<()> {
        use crate::shared::prefill_pipeline::UnitSegment;
        let mut unit = Unit::single(0..4, 1);
        unit.slot = 2;
        let segment = |sequence, rows, tokens| UnitSegment { sequence, rows, tokens,
            head: true, snapshot: false, prompt_end: true };
        unit.segments = vec![segment(0, 0..3, 126..129), segment(1, 3..4, 0..1)];
        let tables = Tables::build(&[(2, 126, &[7, 9, 11], 3), (5, 0, &[3], 1)])?;
        let scope = Scope::prefill(&unit, &tables)?;
        assert_eq!((scope.unit, scope.lane, scope.rows, scope.live), (Some(2), 2, 4, 4));
        assert_eq!((scope.batch, scope.sequences, scope.width), (2, 2, 3));

        let mut stale = tables.clone();
        stale.cu_seqlens[1] = 2;
        assert!(Scope::prefill(&unit, &stale).is_err());
        let mut short = tables.clone();
        short.page_table.pop();
        assert!(Scope::prefill(&unit, &short).is_err());
        short.width = 2;
        short.page_table.truncate(4);
        assert!(Scope::prefill(&unit, &short).is_err(), "member zero needs a third page");
        unit.segments[0].tokens = 125..128;
        assert!(Scope::prefill(&unit, &tables).is_err());
        unit.segments.clear();
        assert!(Scope::prefill(&unit, &tables).is_err());
        unit.rows = 64..68;
        let single = Tables::build(&[(2, 126, &[7, 9, 11], 4)])?;
        let scope = Scope::prefill(&unit, &single)?;
        assert_eq!((scope.batch, scope.sequences, scope.width), (1, 1, 3));
        Ok(())
    }

    #[test]
    fn spark_reply_stays_with_the_admitted_segments_across_slot_reuse() -> Result<()> {
        use crate::shared::prefill_pipeline::UnitSegment;
        let mut unit = Unit::single(0..3, 2);
        unit.segments = vec![
            UnitSegment { sequence: 0, rows: 0..2, tokens: 63..65, head: false, snapshot: false, prompt_end: false },
            UnitSegment { sequence: 1, rows: 2..3, tokens: 0..1, head: true, snapshot: false, prompt_end: true },
        ];
        let tables = Tables::build(&[(2, 63, &[7, 9], 2), (5, 0, &[3], 1)])?;
        let scope = Scope::packed(&unit, &tables, 2)?;
        let active = ActiveUnit::new(&unit, scope)?;
        let sent = active.origins.clone().context("missing packed origins")?;
        active.check_reply(unit.index, Some(&sent))?;
        assert!(active.check_reply(unit.index, None).unwrap_err().to_string().contains("missing its row map"));
        let next = ActiveUnit::new(&unit, scope)?;
        assert!(next.check_reply(unit.index, Some(&sent)).unwrap_err().to_string().contains("stale row map"));
        let mut changed = unit.clone();
        changed.segments[0].tokens = 62..64;
        assert!(active.check(&changed).is_err());
        changed = unit.clone();
        changed.segments[1].head = false;
        changed.segments[1].prompt_end = false;
        assert!(active.check(&changed).is_err());

        unit.segments.clear();
        let one = Tables::build(&[(2, 63, &[7, 9], 3)])?;
        let single = ActiveUnit::new(&unit, Scope::prefill(&unit, &one)?)?;
        assert!(single.origins.is_none());
        single.check_reply(unit.index, None)?;
        assert!(single.check_reply(unit.index, Some(&sent)).unwrap_err().to_string().contains("unexpected row map"));
        assert!(single.check_reply(unit.index + 1, None).unwrap_err().to_string().contains("arrived while unit"));
        Ok(())
    }

    #[test]
    fn packed_execution_checks_capacity_output_ownership_and_kda_chunk() -> Result<()> {
        use crate::shared::prefill_pipeline::UnitSegment;
        let mut unit = Unit::single(0..64, 1);
        unit.segments = vec![
            UnitSegment { sequence: 0, rows: 0..63, tokens: 63..126, head: false, snapshot: false, prompt_end: false },
            UnitSegment { sequence: 1, rows: 63..64, tokens: 0..1, head: true, snapshot: false, prompt_end: true },
        ];
        let tables = Tables::build(&[(2, 63, &[7, 9], 63), (5, 0, &[3], 1)])?;
        assert!(Scope::packed(&unit, &tables, 1).is_err());
        let scope = Scope::packed(&unit, &tables, 2)?;
        assert_eq!((scope.rows, scope.batch, scope.sequences, scope.width), (64, 2, 2, 2));
        assert_eq!(tables.fresh, [5]);
        let encoded = tables.encoded(true);
        assert_eq!(encoded[1].1, vec![0; 64 * 4]);
        assert_eq!(&encoded[0].1[63 * 4..], &5i32.to_le_bytes());
        assert_eq!(tables.kda_first[63], 63);
        unit.segments[0].head = true;
        assert!(Scope::packed(&unit, &tables, 2).is_err());
        unit.segments[0].head = false;
        unit.segments[1].sequence = 0;
        assert!(Scope::packed(&unit, &tables, 2).is_err());
        unit.segments[1].sequence = 1;
        unit.rows.end += 1;
        unit.segments[1].rows.end += 1;
        unit.segments[1].tokens.end += 1;
        let oversized = Tables::build(&[(2, 63, &[7, 9], 63), (5, 0, &[3], 2)])?;
        assert!(Scope::packed(&unit, &oversized, 2).is_err());
        Ok(())
    }

    /// A decode step gives every row its own MLA entry at the shared power-of-two stride, so
    /// a row's operands are the same whichever rows share its step (strict spec == decode).
    #[test]
    fn decode_tables_are_per_row_and_independent_of_the_batch() -> Result<()> {
        let (a, b) = ([7u32, 9, 11], [3u32]);
        let both = Tables::decode(&[(2, 126, &a, 3), (5, 0, &b, 1)], 2048, 4096)?;
        assert_eq!((both.rows(), both.batch(), both.width), (4, 4, 64));
        assert_eq!(both.seqlens, [127, 128, 129, 1]);
        assert_eq!(both.cu_seqlens, [0, 1, 2, 3, 4]);
        assert_eq!(both.kda_first, [0, 0, 0, 3]);
        let row = |t: &Tables, r: usize| (t.kda_slots[r], t.mla_slots[r], t.positions[3 * r..3 * r + 3].to_vec(),
            t.page_table[r * t.width..(r + 1) * t.width].to_vec(), t.seqlens[r]);
        // Row 126 sees pages [7, 9]; row 128 also page 11: the entry is the row's own prefix.
        assert_eq!(row(&both, 0).3[..3], [7, 9, 0]);
        assert_eq!(row(&both, 2).3[..3], [7, 9, 11]);
        // The same rows decoded alone, or as a speculative suffix, have the same operands.
        let alone = Tables::decode(&[(5, 0, &b, 1)], 2048, 4096)?;
        assert_eq!(row(&alone, 0), row(&both, 3));
        let last = Tables::decode(&[(2, 128, &a, 1)], 2048, 4096)?;
        assert_eq!(row(&last, 0), row(&both, 2));
        // The stride follows the longest row and the caps, never the row count.
        let long: Vec<u32> = (0..70).collect();
        assert_eq!(Tables::decode(&[(0, 64 * 64, &long, 1)], 2048, 4096)?.width, 128);
        assert_eq!(Tables::decode(&[(0, 64 * 64, &long, 1), (5, 0, &b, 1)], 2048, 4096)?.width, 128);
        assert!(Tables::decode(&[(0, 64 * 64, &long, 1)], 2048, 64).is_err(), "a row past the context table");
        Ok(())
    }

    #[test]
    fn kda_reset_follows_the_frontier_even_when_a_slot_is_reused() -> Result<()> {
        // Slot 5 has a restored prefix. Slot 2 starts cold and spans two units.
        let pages = [7, 9];
        let first = [(5, 4, &[3u32][..], 1), (2, 0, &pages[..], 64)];
        assert_eq!(Tables::build(&first)?.fresh, [2]);
        assert!(Tables::build(&[(2, 64, &pages, 1)])?.fresh.is_empty());
        // A fresh decode can reuse slot 5. Its verify rows share a single reset.
        let step = Tables::decode(&[(2, 65, &pages, 1), (5, 0, &[11], 3)], 2048, 4096)?;
        assert_eq!(step.padded(8)?.fresh, [5]);
        Ok(())
    }

    /// Bucket padding appends masked rows: no KDA slot, no MLA record, an empty cache.
    #[test]
    fn bucket_padding_appends_masked_rows() -> Result<()> {
        let (a, b) = ([7u32, 9, 11], [3u32]);
        let live = Tables::decode(&[(2, 126, &a, 3), (5, 0, &b, 1)], 2048, 4096)?;
        assert_eq!(live.padded(4)?, live);
        let padded = live.padded(8)?;
        assert_eq!((padded.rows(), padded.batch(), padded.width), (8, 8, 64));
        assert_eq!(padded.kda_slots[..4], live.kda_slots[..]);
        assert_eq!(padded.kda_slots[4..], [-1; 4]);
        assert_eq!(padded.kda_first[4..], [4, 5, 6, 7]);
        assert_eq!(padded.mla_slots[4..], [-1; 4]);
        assert_eq!(padded.seqlens[4..], [0; 4]);
        assert_eq!(padded.cu_seqlens, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(padded.page_table.len(), 8 * 64);
        assert_eq!(padded.positions.len(), 8 * 3);
        assert_eq!(padded.fresh, live.fresh);
        assert!(live.padded(2).is_err());
        // A packed prefill unit is never padded.
        assert!(Tables::build(&[(2, 126, &a, 3)])?.padded(8).is_err());
        Ok(())
    }

    #[test]
    fn startup_covers_live_heads_and_clamped_page_strides() {
        use VerifyMode::{Decode, Verify};
        assert_eq!(warm_steps(2, 64, 0, 32, 128), [(32, Decode, 1), (32, Decode, 2)]);
        let steps = warm_steps(2, 7, mtp::DRAFTS, 512, 193);
        assert_eq!(steps.len(), 3 * (2 + 7));
        for width in [64, 128, 193] {
            for rows in 1..=7 {
                assert_eq!(steps.contains(&(width, Decode, rows)), rows <= 2);
                assert!(steps.contains(&(width, Verify, rows)));
            }
        }
        assert!(warm_steps(2, 7, 3, 0, 193).is_empty());
    }

    #[test]
    fn bucketed_startup_and_serving_share_exact_live_tail_keys() -> Result<()> {
        let cfg = super::super::options::tests::config();
        let plan = Plan::build(&cfg, 1, |layer| if layer < cfg.first_dense { Ffn::Dense } else { Ffn::Spark })?;
        let ladder = live_rows::ladder(64);
        let mut heads = std::collections::HashSet::new();
        for (width, mode, live) in warm_steps(16, 64, mtp::DRAFTS, 512, 128) {
            let rows = graphs::bucket_rows(live, &ladder);
            let scope = Scope { unit: None, lane: 3, rows, live, sequences: live.min(16), batch: rows, width,
                speculative: mode == VerifyMode::Verify, bucketed: true, kind: mode.source_kind() };
            let mut count = 0;
            for chunk in plan.step.iter().filter(|c| c.section) {
                let entries = &plan.ranks[chunk.rank][chunk.range.clone()];
                let (launch, tail) = section_scope(entries, scope);
                let key = section_key(entries, chunk.range.start, launch);
                assert_eq!(tail, key.route == graphs::Route::Head);
                assert_eq!(launch.bucketed, !tail);
                assert_eq!(key.rows, if tail { live } else { rows });
                if tail {
                    count += 1;
                    heads.insert(key);
                }
            }
            assert_eq!(count, 1);
        }
        assert_eq!(heads.len(), 64, "one exact head per live width across strides and modes");
        Ok(())
    }

    /// A section's key holds what its capture bakes and nothing about the batch.
    #[test]
    fn section_keys_depend_on_rows_stride_and_speculation_only() {
        let cfg = super::super::options::tests::config();
        let plan = Plan::build(&cfg, 1, |layer| if layer < cfg.first_dense { Ffn::Dense } else { Ffn::Spark }).unwrap();
        let scope = |rows, batch, width, speculative| Scope { unit: None, lane: 0, rows, live: rows, sequences: batch, batch, width,
            speculative, bucketed: false, kind: ExpertV2SourceKind::Decode };
        let key = |chunk: &Chunk, scope| section_key(&plan.ranks[0][chunk.range.clone()], chunk.range.start, scope);
        let sections: Vec<&Chunk> = plan.step.iter().filter(|chunk| chunk.section).collect();
        let holds = |chunk: &Chunk, local| plan.ranks[0][chunk.range.clone()].iter().any(|e| e.op == Op::Local(local));
        let mut seen = std::collections::HashSet::new();
        for chunk in &sections {
            let base = key(chunk, scope(8, 8, 64, false));
            assert!(seen.insert(base), "section keys are unique");
            assert_eq!(key(chunk, scope(8, 3, 64, false)), base, "the batch is not in the key");
            assert_ne!(key(chunk, scope(16, 8, 64, false)), base);
            assert_eq!(key(chunk, scope(8, 8, 128, false)) != base, holds(chunk, Local::Mla));
            assert_eq!(key(chunk, scope(8, 8, 64, true)) != base, holds(chunk, Local::Kda));
        }
        assert!(sections.iter().any(|chunk| holds(chunk, Local::Mla)));
        assert!(sections.iter().any(|chunk| !holds(chunk, Local::Kda)));
    }

    /// The uploaded bytes: each table little-endian at its element width, in plane order.
    #[test]
    fn tables_encode_little_endian_per_plane() -> Result<()> {
        let (a, b) = ([7u32, 9, 11], [3u32]);
        let t = Tables::decode(&[(2, 126, &a, 2), (5, 0, &b, 1)], 2048, 4096)?;
        let encoded = t.encoded(false);
        assert_eq!(encoded.iter().map(|(plane, _)| *plane).collect::<Vec<_>>(),
            ["kda.slots", "kda.first", "mla.slots", "positions", "page_table", "seqlens", "cu_seqlens"]);
        assert_eq!(encoded[0].1, [2, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0]);
        assert_eq!(encoded[1].1, [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]);
        // Record slots 9 * 64 + 62 = 638 = 0x027e, 639 and 3 * 64 = 192, as I64.
        assert_eq!(encoded[2].1, [0x7e, 2, 0, 0, 0, 0, 0, 0, 0x7f, 2, 0, 0, 0, 0, 0, 0, 192, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(encoded[3].1.len(), 3 * 3 * 8);
        assert_eq!(encoded[3].1[..8], 126i64.to_le_bytes());
        assert_eq!((encoded[4].1.len(), &encoded[4].1[..12]), (3 * 64 * 4, &[7, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0][..]));
        assert_eq!(encoded[5].1, [127, 0, 0, 0, 128, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(encoded[6].1, [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        // Every cell is its element's own `to_le_bytes`, negatives (masked rows) included.
        let padded = t.padded(4)?;
        let cells: Vec<u8> = padded.mla_slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        assert_eq!(padded.encoded(false)[2].1, cells);
        assert_eq!(padded.encoded(false)[2].1[24..], [0xff; 8]);
        assert_eq!(le_bytes(&[1.5f32, -2.0], f32::to_le_bytes), [0, 0, 0xc0, 0x3f, 0, 0, 0, 0xc0]);
        Ok(())
    }

    /// A partial submission can leave a lane stream on a peer or Spark wait: every exit,
    /// Drop included, is the terminal teardown, which releases the wait words before any
    /// drain, and a teardown that failed or unwound never turns into a plain drain.
    #[test]
    fn drop_after_a_partial_submission_releases_waits_before_draining() {
        let mut terminal = Terminal::Live;
        assert!(terminal.retire().is_none(), "the first shutdown runs the teardown");
        assert!(terminal.finish(Err(anyhow::anyhow!("peer abort publication failed"))).is_err());
        for _ in 0..2 {
            let again = terminal.retire().expect("the teardown already ran");
            assert!(again.unwrap_err().to_string().contains("peer abort publication failed"));
        }
        let mut interrupted = Terminal::Live;
        assert!(interrupted.retire().is_none());
        assert!(interrupted.retire().unwrap().is_err(), "an unwound teardown is not drained");
        let mut clean = Terminal::Live;
        assert!(clean.retire().is_none() && clean.finish(Ok(())).is_ok());
        assert!(clean.retire().unwrap().is_ok());
        let source = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        // Drop has no drain of its own.
        let drop = source.split("impl Drop for LingExecution").nth(1).unwrap();
        assert!(drop.contains("fatal_drain(self.shutdown(), \"Ling execution owner drop\")") && !drop.contains(".drain"));
        assert!(!source.contains("drain_or_abort"));
        let teardown = source.split("fn terminal_teardown(&mut self)").nth(1).unwrap().split("\n    fn ").next().unwrap();
        let at = |needle: &str| teardown.find(needle).unwrap_or_else(|| panic!("teardown lacks {needle}"));
        assert!(at("publish_abort()") < at("self.drain()") && at("terminal_quiesce()") < at("self.drain()"));
        assert!(at("self.drain()") < at("clear_drained()") && at("clear_drained()") < at("finish_terminal(true)"));
        let shutdown = source.split("    fn shutdown(&mut self)").nth(1).unwrap().split("\n    fn ").next().unwrap();
        assert!(shutdown.contains("self.terminal.retire()") && shutdown.contains("self.terminal.finish(result)"));
    }

    #[test]
    fn experts_drop_before_the_rank_streams() {
        // An execution needs weights and kernels the CPU fixture has not: read its drop order.
        let fields = include_str!("execution.rs").split("pub struct LingExecution<").nth(1).unwrap().split("\n}").next().unwrap();
        let at = |field: &str| fields.find(field).unwrap_or_else(|| panic!("{field} in {fields}"));
        assert!(at("\n    graphs: ") < at("\n    experts: ") && at("\n    experts: ") < at("\n    core: "));
    }

    #[test]
    fn commit_tables_are_slot_first_row_and_kept_columns() -> Result<()> {
        let kept = [Kept { slot: 2, first_row: 0, rows: 4, kept: Some(3) }, Kept { slot: 5, first_row: 4, rows: 1,
            kept: None }, Kept { slot: 7, first_row: 5, rows: 2, kept: Some(1) }];
        assert_eq!(commit_tables(&kept, 7)?, [2, 7, 0, 5, 3, 1], "a sequence without a keep commits nothing");
        assert!(commit_tables(&kept, 6).is_err());
        assert!(commit_tables(&kept[1..2], 7)?.is_empty());
        Ok(())
    }

    #[test]
    fn refusals_name_what_is_missing() {
        let bms = ExecutionError::BmsWriters(MlaKvLayout::I4m).to_string();
        assert!(bms.contains("BMS page writers"));
        assert!(ExecutionError::NoReplay.to_string().contains("L10a"));
    }
}
