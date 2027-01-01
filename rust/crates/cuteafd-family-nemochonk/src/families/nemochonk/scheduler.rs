//! NemoChonk adapter over the shared request scheduler (`shared::qwen::scheduler::schedule`)
//! and shared prefill pipeline (`shared::prefill_pipeline::run_prefill_units`).
pub use super::prefix::Placement;
#[cfg(test)]
use crate::shared::decode_graph::census::LaunchCoverage;
use super::{
    mtp::{Catchup, MtpPages, Propose, Source},
    options::Resolved,
    prefix::NemoChonkPrefix,
    state::{DsaBank, GdpBank},
};
use crate::shared::{
    prefill_packing::{self, Limits, MemberOutcome, PackingMode, TableBudget},
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment},
    prefix::{HostCopyEngine, PrefixArgs, Reader},
    probe,
    qwen::{scheduler as common, Encoder},
    token_io::{DeviceLogits, SelectPlacement, TokenSelector},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaAdmission, MediaChunk, MediaKeys, RequestMedia},
    prefix::{PrefixCache, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_io::media::MistralSpanExpander;
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache,
    config::{CoreNumericsMode, NemoChonkConfig},
};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use std::{cell::RefCell, ops::Range, path::Path, rc::Rc, sync::Mutex};

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;
/// Prefix-cache message boundary for Mistral Tekken v15 chat templates.
const MESSAGE_STARTS: [&str; 1] = crate::shared::prefix::MISTRAL_MESSAGE_STARTS;

pub use crate::shared::speculation::nextn::{Kept, Step, VerifyMode};
use crate::shared::experts::cache::OnlineCacheTelemetry;
use crate::shared::speculation::nextn::Execution as NextnExecution;

/// One sequence segment inside a packed prefill unit, referencing its page table slice
/// staged in `decode_ws.plane("page_table")` before `run_prefill_units`.
#[derive(Clone, Copy, Debug)]
pub struct PackedSegmentRef<'p> {
    pub slot: usize,
    pub start: usize,
    pub pages: &'p [u32],
    pub rows: usize,
    pub page_table_offset: usize,
}

pub trait Execution<'a>: NextnExecution<'a, Placement> {
    fn prepare_packed_tables(&mut self, placements: &[(&Placement, usize)]) -> Result<Vec<usize>>;
    fn exact_row_graphs(&self) -> bool {
        false
    }
    fn begin_prefill_unit(
        &mut self,
        unit: &Unit,
        p: &Placement,
        call_end: usize,
        tokens: &[u32],
        media: &MediaChunk,
    ) -> Result<()>;
    fn begin_packed_unit(
        &mut self,
        unit: &Unit,
        segments: &[PackedSegmentRef<'_>],
        tokens: &[u32],
    ) -> Result<()>;
    fn head_retained(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits>;
    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        step: Step,
        media: &MediaChunk,
    ) -> Result<DeviceLogits>;
    fn mtp_update(&mut self, _: Source, _: &[Catchup], _: &[Option<RequestMedia>]) -> Result<()> {
        bail!("NemoChonk has no admitted MTP drafter")
    }
    fn mtp_draft_device(&mut self, _: &[Propose]) -> Result<Vec<Vec<u32>>> {
        bail!("NemoChonk has no admitted MTP drafter")
    }
    fn begin_online_expert_round(&mut self) {}
    fn pump_online_expert_transfers(&mut self) -> Result<()> {
        Ok(())
    }
    fn end_online_expert_round(&mut self) {}
    /// See [`OnlineStepDriver::enable_decode_share`](crate::shared::experts::cache::OnlineStepDriver::enable_decode_share).
    fn enable_decode_share(&mut self) -> Result<()> {
        Ok(())
    }
    /// Prefill-boundary step completion (`#1747` / `#1743` / `#1649`): preserves every
    /// non-paging step of [`NextnExecution::complete`] while landing already-ordered expert
    /// transfers (`land_transfers`) instead of running a full decode ordering tick.
    fn complete_prefill(&mut self) -> Result<()>;
    fn tick_online_expert_cache(&mut self) -> Result<()> {
        Ok(())
    }
    /// Runs the units of one prefill call as one step of the online expert map, when prefill may use card slots of
    /// partial layers: their slots and tables stay as they are until every unit has passed on the GPU.
    fn with_prefill_expert_step(&mut self, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()>
    where
        Self: Sized,
    {
        run(self)
    }
    /// Swap counters of `EXPERT_SWAP_BOUNDARY=on`; `None` without online swaps.
    fn online_expert_telemetry(&self) -> Option<OnlineCacheTelemetry> {
        None
    }
}

/// Per-request native MTP anchor state.
#[derive(Default, Debug, Clone, Copy)]
pub struct NemoChonkDraft {
    pub anchor: Option<u32>,
}

impl common::DraftState for NemoChonkDraft {
    fn pending_rows(&self) -> usize {
        usize::from(self.anchor.is_some())
    }
    fn close(&mut self, token: u32) {
        self.anchor = Some(token);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub unit_rows: usize,
    pub waves: usize,
    pub context: usize,
    pub slots: usize,
    pub decode_rows: usize,
    pub host_prefix_bytes: u64,
    pub core_mode: CoreNumericsMode,
    pub kv: NemoChonkKvFormats,
    pub mtp: usize,
    pub packing: PackingMode,
}

impl Shape {
    pub fn new(resolved: &Resolved, host_prefix_bytes: u64) -> Result<Self> {
        let shape = Self {
            unit_rows: usize::try_from(resolved.prefill.unit_rows)?,
            waves: usize::try_from(resolved.prefill.waves)?,
            context: resolved.context,
            slots: resolved.concurrency,
            decode_rows: resolved.decode_rows,
            host_prefix_bytes,
            core_mode: resolved.core_mode,
            kv: resolved.kv,
            mtp: resolved.mtp,
            packing: resolved.prefill_packing,
        };
        shape.validate()?;
        Ok(shape)
    }

    fn validate(self) -> Result<()> {
        ensure!(
            self.unit_rows > 0
                && self.unit_rows <= cuteafd_ffi::nemochonk::PREFILL_ROWS
                && self.unit_rows % PAGE_ROWS == 0
                && (1..=super::options::MAX_WAVES as usize).contains(&self.waves)
                && self.context > 0
                && (1..=64).contains(&self.slots)
                && matches!(self.decode_rows as u64, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS)
                && self.slots <= self.decode_rows,
            "NemoChonk runtime shape {self:?} outside admitted bounds"
        );
        Ok(())
    }

    pub(super) fn check_rank(
        self,
        gdp: &super::state::GdpStateLayout,
        dsa: &super::state::DsaPageLayout,
    ) -> Result<()> {
        ensure!(
            gdp.slots() == self.slots && gdp.decode_rows() == self.decode_rows,
            "NemoChonk GDP bank capacity differs from launch"
        );
        ensure!(
            dsa.dsa_kv() == self.kv.dsa && dsa.pages() >= self.context.div_ceil(PAGE_ROWS),
            "NemoChonk DSA page bank format or capacity differs from launch"
        );
        Ok(())
    }
}

fn validate_append(pool: &RefPagePool, p: &Placement, rows: usize) -> Result<()> {
    ensure!(
        !pool.is_parity() && pool.page_rows() == PAGE_ROWS,
        "NemoChonk expects uniform 64-row page pool"
    );
    let end = p
        .len
        .checked_add(rows)
        .context("NemoChonk append frontier overflow")?;
    let count = end.div_ceil(PAGE_ROWS);
    ensure!(count <= p.pages.len(), "NemoChonk placement lacks admitted pages");
    let limit = pool.capacity() + pool.reserved();
    let mut unique = std::collections::HashSet::new();
    for (index, &id) in p.pages[..count].iter().enumerate() {
        ensure!(
            (id as usize) >= pool.reserved() && (id as usize) < limit && unique.insert(id),
            "NemoChonk page ID outside live pool or aliased"
        );
        let refs = pool.refs(id);
        ensure!(
            refs > 0 && (index < p.len / PAGE_ROWS || refs == 1),
            "NemoChonk append lacks exclusive copy-on-write page at logical index {index}"
        );
    }
    Ok(())
}

fn catchups(sequences: &[(&mut Placement, &[u32])]) -> Vec<Catchup> {
    let mut first = 0;
    sequences
        .iter()
        .map(|(p, tokens)| {
            let c = Catchup {
                slot: p.slot,
                start: p.len,
                tokens: tokens.to_vec(),
                first,
            };
            first += tokens.len();
            c
        })
        .collect()
}

fn kept_rows(
    verified: &[common::Verified<'_, Placement, NemoChonkDraft, ()>],
    decode_rows: usize,
) -> Result<Vec<Kept>> {
    let mut first = 0usize;
    let mut slots = std::collections::BTreeSet::new();
    verified
        .iter()
        .map(|v| {
            let kept = v.kept.map(|(rows, _)| rows);
            ensure!(
                v.first_row == first
                    && !v.rows.is_empty()
                    && slots.insert(v.placement.slot)
                    && kept.is_none_or(|rows| (1..=v.rows.len()).contains(&rows)),
                "NemoChonk accept differs from verify"
            );
            first += v.rows.len();
            ensure!(first <= decode_rows, "NemoChonk accept exceeds DECODE_ROWS");
            Ok(Kept {
                slot: v.placement.slot,
                first_row: v.first_row,
                rows: v.rows.len(),
                kept,
            })
        })
        .collect()
}

/// NemoChonk attests no coordinator or MXFP4 expert packed-route cap, so `exact`
/// takes the shared fail-closed cap of zero rows: the common scheduler forms
/// singleton groups and each request prefills alone through `prefill_device`,
/// preserving strict `C1 == C4` bitwise invariance. `unrestricted` keeps the full
/// admitted multi-wave prefill span (`unit_rows * waves`).
pub(super) fn exact_packed_cap(mode: PackingMode) -> Option<usize> {
    mode.unattested_route_cap()
}

/// Fail-closed validation of packed prefill sequences before submitting GPU work:
/// distinct GDP slots, valid frontiers & exclusive COW write pages, no write-write or
/// read-write page aliasing across members (shared read-only prefix pages are allowed!),
/// and conformity with admitted row/context `limits`.
pub(super) fn validate_packed_sequences(
    sequences: &[common::PrefillSeq<'_, Placement, NemoChonkDraft>],
    pool: &RefPagePool,
    shape: Shape,
    limits: &Limits,
    drafted: bool,
) -> Result<Vec<prefill_packing::Segment>> {
    ensure!(
        !sequences.is_empty()
            && sequences.len() <= shape.slots
            && sequences.len() <= shape.decode_rows,
        "NemoChonk packed submission of {} sequences exceeds admitted slots ({})",
        sequences.len(),
        shape.slots
    );
    let mut unique_slots = std::collections::BTreeSet::new();
    let mut reads = std::collections::HashSet::new();
    let mut writes = std::collections::HashSet::new();
    let mut chunks = Vec::with_capacity(sequences.len());
    for s in sequences {
        let p = &*s.placement;
        ensure!(
            p.media_spans.is_empty(),
            "NemoChonk packed prefill supports text-only sequences"
        );
        ensure!(
            (drafted || !s.neural) && p.len == s.start,
            "NemoChonk packed submission frontier or neural state invalid"
        );
        let end = s
            .start
            .checked_add(s.tokens.len())
            .context("NemoChonk packed frontier overflow")?;
        ensure!(
            s.next.is_none() || end < limits.max_context,
            "NemoChonk packed continuation exceeds max context"
        );
        ensure!(
            p.slot < shape.slots && unique_slots.insert(p.slot),
            "NemoChonk packed members alias or exceed GDP slot {}",
            p.slot
        );
        validate_append(pool, p, s.tokens.len())?;
        let first_write = s.start / PAGE_ROWS;
        reads.extend(p.pages[..first_write].iter().copied());
        ensure!(
            p.pages[first_write..end.div_ceil(PAGE_ROWS)]
                .iter()
                .all(|id| writes.insert(*id)),
            "NemoChonk packed DSA writes share a physical page"
        );
        chunks.push((s.start, s.tokens.len()));
    }
    ensure!(
        reads.is_disjoint(&writes),
        "NemoChonk packed DSA writes alias another member's read prefix page"
    );
    prefill_packing::plan(&chunks, limits)
}

/// Slice a validated packed sequence layout into `1..=waves` multi-wave `Unit`s
/// (each with unique `unit.slot = unit.index` and contiguous `UnitSegment`s),
/// returning `(units, head_locations)` where each terminal member maps to its
/// retained `(unit_index, last_row_in_unit)` head coordinate.
pub(super) fn plan_packed_units(
    segments: &[prefill_packing::Segment],
    terminal: &[bool],
    unit_rows: usize,
    waves: usize,
    blocks: usize,
) -> Result<(Vec<Unit>, Vec<Option<(usize, usize)>>)> {
    ensure!(
        !segments.is_empty() && segments.len() == terminal.len(),
        "NemoChonk packed unit planner segment/terminal mismatch"
    );
    let total_rows = segments.last().context("empty packed plan")?.end_row();
    let max_span = unit_rows
        .checked_mul(waves)
        .context("NemoChonk packed span overflow")?;
    ensure!(
        total_rows > 0 && total_rows <= max_span,
        "NemoChonk packed rows {total_rows} exceed admitted span {max_span}"
    );
    let ranges = prefill_pipeline::prefill_units(total_rows, unit_rows, waves, PAGE_ROWS)?;
    ensure!(
        !ranges.is_empty() && ranges.len() <= waves,
        "NemoChonk packed units {} exceed admitted waves {waves}",
        ranges.len()
    );
    let mut head_locations = vec![None; segments.len()];
    let mut units = Vec::with_capacity(ranges.len());
    for (index, unit_range) in ranges.into_iter().enumerate() {
        let mut unit_segments = Vec::new();
        for (seq_idx, seg) in segments.iter().enumerate() {
            let seg_start = seg.first;
            let seg_end = seg.end_row();
            let ov_start = seg_start.max(unit_range.start);
            let ov_end = seg_end.min(unit_range.end);
            if ov_start >= ov_end {
                continue;
            }
            let local_offset = ov_start - seg_start;
            let local_rows = ov_end - ov_start;
            let tok_start = seg.start + local_offset;
            let tok_end = tok_start + local_rows;
            let is_final_piece = ov_end == seg_end;
            let prompt_end = is_final_piece && terminal[seq_idx];
            let row_start = ov_start - unit_range.start;
            let row_end = ov_end - unit_range.start;
            if prompt_end {
                ensure!(
                    head_locations[seq_idx].is_none(),
                    "duplicate terminal head for packed sequence {seq_idx}"
                );
                head_locations[seq_idx] = Some((index, row_end - 1));
            }
            unit_segments.push(UnitSegment {
                sequence: seq_idx,
                rows: row_start..row_end,
                tokens: tok_start..tok_end,
                prompt_end,
                snapshot: false,
                head: prompt_end,
            });
        }
        ensure!(
            !unit_segments.is_empty(),
            "NemoChonk packed unit {index} has no segments"
        );
        units.push(Unit {
            index,
            sequence: 0,
            segments: unit_segments,
            rows: unit_range,
            layers: 0..blocks,
            slot: index,
            barrier: false,
        });
    }
    for (i, &needs_head) in terminal.iter().enumerate() {
        ensure!(
            head_locations[i].is_some() == needs_head,
            "NemoChonk packed head location mismatch for sequence {i}"
        );
    }
    Ok((units, head_locations))
}

enum PrefillSink<'s> {
    Last,
    Scoring(probe::ScoringRows<'s>),
    Packed,
}

enum HooksInput<'p> {
    Single {
        placement: &'p Placement,
        tokens: &'p [u32],
    },
    Packed {
        placements: &'p [&'p Placement],
        page_offsets: &'p [usize],
        tokens: &'p [u32],
    },
}

struct Hooks<'a, 'e, 'p, 's, E: Execution<'a>> {
    execution: &'e mut E,
    input: HooksInput<'p>,
    slot_media: &'p [Option<RequestMedia>],
    unit_rows: usize,
    logit_rows: usize,
    head_rows: usize,
    sink: PrefillSink<'s>,
    logits: Option<DeviceLogits>,
    library: &'a NativeLibrary,
}

fn slot_media_chunk(
    slot_media: &[Option<RequestMedia>],
    slot: usize,
    start: usize,
    len: usize,
) -> Result<MediaChunk> {
    let mut chunk = MediaChunk::default();
    let Some(media) = slot_media.get(slot).and_then(Option::as_ref) else {
        return Ok(chunk);
    };
    if media.spans().is_empty() || start >= media.prompt_len() {
        return Ok(chunk);
    }
    let end = start.saturating_add(len).min(media.prompt_len());
    media.write_chunk(start, end, &mut chunk)?;
    Ok(chunk)
}

fn verify_media_chunk(
    sequences: &[(&mut Placement, &[u32])],
    slot_media: &[Option<RequestMedia>],
) -> Result<MediaChunk> {
    let mut out = MediaChunk::default();
    let mut offset = 0usize;
    for (p, tokens) in sequences {
        let chunk = slot_media_chunk(slot_media, p.slot, p.len, tokens.len())?;
        if !chunk.indices.is_empty() {
            let base = u32::try_from(offset)?;
            out.indices.extend(chunk.indices.into_iter().map(|i| base + i));
            out.features.extend_from_slice(&chunk.features);
        }
        offset += tokens.len();
    }
    Ok(out)
}

impl<'a, E: Execution<'a>> PrefillHooks for Hooks<'a, '_, '_, '_, E> {
    type Ticket = E::Ticket;
    fn route(&self, layer: usize) -> FfnRoute {
        self.execution.route(layer)
    }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        match &self.input {
            HooksInput::Single { placement, tokens } => {
                let start = placement.len + unit.rows.start;
                let chunk =
                    slot_media_chunk(self.slot_media, placement.slot, start, unit.rows.len())?;
                self.execution.begin_prefill_unit(
                    unit,
                    placement,
                    placement.len + tokens.len(),
                    &tokens[unit.rows.clone()],
                    &chunk,
                )
            }
            HooksInput::Packed {
                placements,
                page_offsets,
                tokens,
            } => {
                let segs: Vec<PackedSegmentRef<'_>> = unit
                    .segments
                    .iter()
                    .map(|seg| {
                        let p = placements[seg.sequence];
                        PackedSegmentRef {
                            slot: p.slot,
                            start: seg.tokens.start,
                            pages: &p.pages,
                            rows: seg.rows.len(),
                            page_table_offset: page_offsets[seg.sequence],
                        }
                    })
                    .collect();
                self.execution
                    .begin_packed_unit(unit, &segs, &tokens[unit.rows.clone()])
            }
        }
    }
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        self.execution.attention(layer, unit)
    }
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        self.execution.local_ffn(layer, unit)
    }
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Self::Ticket> {
        self.execution.send_experts(layer, unit)
    }
    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()> {
        self.execution.land_experts(layer, unit, ticket)
    }
    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        self.execution.end_unit(unit)?;
        let (placement, tokens) = match &self.input {
            HooksInput::Single { placement, tokens } => (*placement, *tokens),
            // Packed units retain all slots (`units.len() <= waves`) and run per-unit MTP
            // catch-up + terminal heads right after `run_prefill_units`, avoiding host syncs
            // while Spark waves are in flight.
            HooksInput::Packed { .. } => return Ok(()),
        };
        if self.execution.drafter() > 0 {
            self.execution.mtp_update(
                Source::Prefill,
                &[Catchup {
                    slot: placement.slot,
                    start: placement.len + unit.rows.start,
                    tokens: tokens[unit.rows.clone()].to_vec(),
                    first: unit.slot * self.unit_rows,
                }],
                self.slot_media,
            )?;
        }
        let first = (tokens.len() - self.logit_rows).max(unit.rows.start);
        let end = unit.rows.end;
        if first >= end {
            return Ok(());
        }
        let local = |at: usize| at - unit.rows.start;
        match &mut self.sink {
            PrefillSink::Scoring(scoring) => {
                for at in (first..end).step_by(self.head_rows) {
                    let tail = (at + self.head_rows).min(end);
                    let logits = self.execution.head(unit, local(at)..local(tail))?;
                    ensure!(logits.rows == tail - at, "NemoChonk scored head extent differs");
                    scoring.record(
                        self.library,
                        at - (tokens.len() - self.logit_rows),
                        &logits,
                    )?;
                }
            }
            PrefillSink::Last => {
                ensure!(
                    end - first == 1 && self.logits.is_none(),
                    "NemoChonk prefill produces one terminal row"
                );
                self.logits = Some(self.execution.head(unit, local(first)..local(end))?);
            }
            PrefillSink::Packed => unreachable!("singleton input never uses Packed sink"),
        }
        Ok(())
    }
    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        self.execution.commit_unit(unit)
    }
}

pub struct Owners<'a> {
    pub gdp: Vec<Rc<GdpBank<'a>>>,
    pub dsa: Vec<Rc<DsaBank<'a>>>,
    pub readers: Vec<Vec<Reader>>,
    pub mtp: Option<Rc<MtpPages<'a>>>,
}

pub struct Adapter<'r, 'a, E: Execution<'a>> {
    cfg: &'r NemoChonkConfig,
    owners: Owners<'a>,
    execution: RefCell<E>,
    library: &'a NativeLibrary,
    shape: Shape,
    vision: Option<MistralSpanExpander>,
    slot_media: RefCell<Vec<Option<RequestMedia>>>,
    profile: RefCell<[f64; 2]>,
    spark_kv_tier: RefCell<Option<crate::shared::prefix::SparkKvTierSpec>>,
    spark_kv_topology: String,
    planned_kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
}

impl<'r, 'a> Adapter<'r, 'a, super::execution::NemoChonkExecution<'a>> {
    /// Advance only transfers already ordered on the held golden map.
    pub(super) fn land_held_transfers(&self) -> Result<()> {
        self.submit(|e| {
            let online = e.online_experts()?;
            ensure!(online.is_map_pinned(), "map-prefill: settling without a pinned map");
            online.land_transfers()?;
            Ok(())
        })
    }
}

impl<'r, 'a, E: Execution<'a>> Adapter<'r, 'a, E> {
    pub fn new(
        cfg: &'r NemoChonkConfig,
        owners: Owners<'a>,
        execution: E,
        shape: Shape,
        vision: Option<MistralSpanExpander>,
    ) -> Result<Self> {
        shape.validate()?;
        ensure!(
            shape.mtp == execution.drafter() && owners.mtp.is_some() == (shape.mtp > 0),
            "NemoChonk MTP pages and execution must be admitted together"
        );
        let ranks = owners.gdp.len();
        ensure!(
            matches!(ranks, 1 | 2) && owners.dsa.len() == ranks && owners.readers.len() == ranks,
            "NemoChonk adapter requires 1 or 2 coordinator ranks (got {ranks})"
        );
        for (gdp, dsa) in owners.gdp.iter().zip(&owners.dsa) {
            shape.check_rank(gdp.layout(), dsa.layout())?;
        }
        prefill_packing::log_mode(
            shape.packing,
            exact_packed_cap(shape.packing).unwrap_or(shape.unit_rows * shape.waves),
        );
        let slot_media = (0..shape.slots).map(|_| None).collect();
        Ok(Self {
            cfg,
            owners,
            library: execution.library(),
            execution: RefCell::new(execution),
            shape,
            vision,
            slot_media: RefCell::new(slot_media),
            profile: RefCell::new([0.; 2]),
            spark_kv_tier: RefCell::new(None),
            spark_kv_topology: String::new(),
            planned_kv_tier_host: None,
        })
    }

    #[cfg(test)]
    pub(super) fn new_for_test(
        cfg: &'r NemoChonkConfig,
        execution: E,
        shape: Shape,
    ) -> Self {
        let slot_media = (0..shape.slots).map(|_| None).collect();
        Self {
            cfg,
            owners: Owners {
                gdp: vec![],
                dsa: vec![],
                readers: vec![],
                mtp: None,
            },
            library: execution.library(),
            execution: RefCell::new(execution),
            shape,
            vision: None,
            slot_media: RefCell::new(slot_media),
            profile: RefCell::new([0.; 2]),
            spark_kv_tier: RefCell::new(None),
            spark_kv_topology: String::new(),
            planned_kv_tier_host: None,
        }
    }

    /// Attaches the planner-admitted `#1623` `KV_TIER` host-vault sizing plan verified
    /// non-tautologically before runtime vault allocation.
    pub fn with_planned_kv_tier_host(
        mut self,
        plan: cuteafd_core::prefix::KvTierHostVaultPlan,
    ) -> Self {
        self.planned_kv_tier_host = Some(plan);
        self
    }

    /// Attaches the admitted `#1519` Spark KV-tiering spec for `KV_TIER=spark|spark-ddr5`.
    pub fn with_spark_kv_tier(
        mut self,
        spec: crate::shared::prefix::SparkKvTierSpec,
        topology: String,
    ) -> Self {
        self.spark_kv_tier = RefCell::new(Some(spec));
        self.spark_kv_topology = topology;
        self
    }

    pub(super) fn execution(&self) -> &RefCell<E> {
        &self.execution
    }
    pub(super) fn owners(&self) -> &Owners<'a> {
        &self.owners
    }
    pub(super) fn config(&self) -> &NemoChonkConfig {
        self.cfg
    }
    pub(super) fn shape(&self) -> Shape {
        self.shape
    }
    pub(super) fn replayed(&self) -> u64 {
        self.execution.borrow().replayed()
    }

    pub(super) fn admitted_cache(
        &self,
        args: &PrefixArgs,
        lanes: usize,
    ) -> Result<(NemoChonkPrefix<'a>, PrefixCache<HostCopyEngine<'a>, ()>)> {
        let spark_spec = self.spark_kv_tier.borrow_mut().take();
        NemoChonkPrefix::create_cache_with_spark(
            self.cfg,
            self.shape.core_mode,
            self.shape.kv,
            self.shape.context,
            self.owners.gdp.clone(),
            self.owners.dsa.clone(),
            self.owners.readers.clone(),
            self.owners.mtp.clone(),
            args,
            lanes,
            self.shape.host_prefix_bytes,
            spark_spec,
        )
    }

    fn submit<T>(&self, run: impl FnOnce(&mut E) -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(
            || self.execution.borrow().require_live(),
            || self.execution.borrow_mut().shutdown(),
            || run(&mut self.execution.borrow_mut()),
        )
    }

    fn prefill(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        waves: usize,
        logit_rows: usize,
        sink: PrefillSink<'_>,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            logit_rows <= tokens.len() && (!matches!(sink, PrefillSink::Last) || logit_rows <= 1),
            "NemoChonk prefill logit extent"
        );
        let end = p
            .len
            .checked_add(tokens.len())
            .context("NemoChonk prefill frontier overflow")?;
        ensure!(
            end <= self.shape.context && end.div_ceil(PAGE_ROWS) <= p.pages.len(),
            "NemoChonk prefill outside pages or context"
        );
        if tokens.is_empty() {
            return Ok(None);
        }
        ensure!(
            (1..=self.shape.waves).contains(&waves),
            "NemoChonk prefill waves {waves} outside 1..={}",
            self.shape.waves
        );
        // BMS shares one seal table per rank and one open page per request.
        // Keep a single slot through the call. Each barrier orders end/commit
        // before the next unit can overwrite either on the same rank stream.
        let bms = self.shape.kv.dsa.bms_layout().is_some();
        let waves = if bms { 1 } else { waves };
        let mut units = crate::shared::bms_seal::call_units(
            bms, p.len, tokens.len(), self.shape.unit_rows, waves, self.cfg.blocks.len(),
        )?;
        if bms {
            for unit in &mut units {
                unit.barrier = unit.index != 0;
                cuteafd_core::prefill_seals(p.len + unit.rows.start..p.len + unit.rows.end, end)?;
            }
        }
        let slot_media = self.slot_media.borrow();
        let logits = self.submit(|execution| {
            let mut logits = None;
            execution.with_prefill_expert_step(|execution| {
                let mut hooks = Hooks {
                    execution,
                    input: HooksInput::Single {
                        placement: p,
                        tokens,
                    },
                    slot_media: &slot_media,
                    unit_rows: self.shape.unit_rows,
                    logit_rows,
                    head_rows: self.shape.decode_rows,
                    sink,
                    logits: None,
                    library: self.library,
                };
                prefill_pipeline::run_prefill_units(&mut hooks, &units, waves)?;
                logits = hooks.logits.take();
                Ok(())
            })?;
            execution.complete_prefill()?;
            Ok(logits)
        })?;
        p.len = end;
        Ok(logits)
    }

    pub(super) fn prefill_last(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        validate_append(pool, p, tokens.len())?;
        self.prefill(p, tokens, self.shape.waves, 1.min(tokens.len()), PrefillSink::Last)
    }

    pub(super) fn verify_step(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        eager: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        if sequences.is_empty() {
            return Ok(None);
        }
        let mut rows = 0usize;
        for (p, tokens) in sequences.iter() {
            validate_append(pool, p, tokens.len())?;
            let end = p
                .len
                .checked_add(tokens.len())
                .context("NemoChonk verify frontier overflow")?;
            ensure!(
                !tokens.is_empty() && end <= self.shape.context,
                "NemoChonk verify rows outside context"
            );
            rows = rows
                .checked_add(tokens.len())
                .context("NemoChonk verify rows overflow")?;
        }
        ensure!(
            rows <= self.shape.decode_rows,
            "NemoChonk verify of {rows} rows exceeds DECODE_ROWS {}",
            self.shape.decode_rows
        );
        let mode = if eager {
            VerifyMode::Score
        } else if speculative {
            VerifyMode::Verify
        } else {
            VerifyMode::Decode
        };
        let step = Step {
            mode,
            rows,
            capacity: self.shape.decode_rows,
        };
        let slot_media = self.slot_media.borrow();
        let media = verify_media_chunk(sequences, &slot_media)?;
        let logits = self.submit(|e| {
            let logits = e.verify(sequences, step, &media)?;
            ensure!(logits.rows == rows, "NemoChonk verify head row count differs");
            if !speculative {
                if e.drafter() > 0 {
                    e.mtp_update(Source::Verify, &catchups(sequences), &slot_media)?;
                }
                if eager || self.shape.kv.dsa.bms_layout().is_none() {
                    e.complete()?;
                }
            }
            Ok(logits)
        })?;
        drop(slot_media);
        if !speculative {
            for (p, tokens) in sequences.iter_mut() {
                p.len += tokens.len();
            }
        }
        Ok(Some(logits))
    }

    pub(super) fn accept_raw(
        &self,
        kept: &[Kept],
        catchups: &[Catchup],
    ) -> Result<()> {
        let slot_media = self.slot_media.borrow();
        self.submit(|e| {
            if e.drafter() > 0 && !catchups.is_empty() {
                e.mtp_update(Source::Verify, catchups, &slot_media)?;
            }
            e.accept(kept)?;
            e.complete()
        })
    }

    /// For a server: a rule decides which residents the card computes in decode.
    pub(super) fn enable_decode_share(&self) -> Result<()> {
        self.submit(|e| e.enable_decode_share())
    }

    /// The step boundary of a round without a scheduler: commits ready swaps once the map is unpinned.
    pub(super) fn tick_experts(&self) -> Result<Option<OnlineCacheTelemetry>> {
        self.submit(|e| e.tick_online_expert_cache())?;
        Ok(self.execution.borrow().online_expert_telemetry())
    }

    pub(super) fn propose_device_raw(&self, proposals: &[Propose]) -> Result<Vec<Vec<u32>>> {
        self.submit(|e| e.mtp_draft_device(proposals))
    }

    pub(super) fn propose_raw(
        &self,
        proposals: &[Propose],
        select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        self.submit(|e| e.mtp_draft(proposals, select))
    }

    fn build_proposals(
        &self,
        sequences: &[common::DraftSeq<'_, Placement, NemoChonkDraft>],
    ) -> Result<Vec<Propose>> {
        let depth = self.execution.borrow().drafter();
        ensure!(depth > 0, "NemoChonk has no admitted drafter");
        sequences
            .iter()
            .map(|s| -> Result<Propose> {
                ensure!(
                    s.depth <= depth,
                    "NemoChonk MTP chain of {} exceeds admitted depth {depth}",
                    s.depth
                );
                Ok(Propose {
                    slot: s.placement.slot,
                    frontier: s.placement.len,
                    depth: s.depth,
                    anchor: if s.depth == 0 {
                        0
                    } else {
                        s.seq
                            .anchor
                            .context("NemoChonk MTP chain without anchor")?
                    },
                })
            })
            .collect()
    }

    fn propose_device(
        &self,
        sequences: &[common::DraftSeq<'_, Placement, NemoChonkDraft>],
    ) -> Result<Vec<Vec<u32>>> {
        let proposals = self.build_proposals(sequences)?;
        self.propose_device_raw(&proposals)
    }
}

impl<'r, 'a, E: Execution<'a>> common::Backend<'a> for Adapter<'r, 'a, E> {
    type Placement = Placement;
    type Draft = NemoChonkDraft;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = NemoChonkPrefix<'a>;

    fn geometry(&self) -> common::Geometry {
        common::Geometry {
            family: "nemochonk",
            vocab_size: self.cfg.vocab_size,
            max_context: self.shape.context,
            slots: self.shape.slots,
            prefill_rows: self.shape.unit_rows * self.shape.waves,
            decode_rows: self.shape.decode_rows,
        }
    }

    fn message_starts(&self) -> &[&str] {
        &MESSAGE_STARTS
    }

    fn user_header(&self) -> Option<(&str, &str)> {
        Some(crate::shared::prefix::MISTRAL_USER)
    }
    fn shared_start_by_default(&self) -> bool { true }
    fn unstable_tail(&self) -> &[&str] {
        &crate::shared::prefix::MISTRAL_THINK_OFF_TAIL
    }

    fn library(&self) -> &'a NativeLibrary {
        self.library
    }

    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }

    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        self.submit(|e| e.selector_ready(selector))
    }

    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        lanes: usize,
    ) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        self.admitted_cache(args, lanes)
    }

    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
    ) -> Result<Option<crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, Self::Meta>>> {
        let mode = args.kv_tier.into_mode();
        if !mode.uses_spark() {
            return crate::shared::kv_paging::build_shared_kv_tier_runtime_with_plan(
                args,
                family,
                cache,
                self.planned_kv_tier_host,
            );
        }
        ensure!(
            self.shape.host_prefix_bytes > 0,
            "NemoChonk KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota for vaulted GDP positional marks (#1521)",
            mode.label()
        );
        let (fallback_ddr5, mark_host_ddr5) = match mode {
            crate::shared::kv_paging::KvTierMode::SparkDdr5 => {
                // Single shared CudaCopyEngine registering BOTH DSA KV/indexer AND GDP/BMS mark arenas.
                let fb_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.library,
                    family.snapshot_owners(),
                )?;
                (Some((fb_cuda, self.shape.host_prefix_bytes)), None)
            }
            crate::shared::kv_paging::KvTierMode::Spark => {
                // Dedicated CudaCopyEngine registering ONLY GDP/BMS mark arenas (DSA KV stays on Spark).
                let mark_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.library,
                    family.mark_owners(),
                )?;
                (None, Some((mark_cuda, self.shape.host_prefix_bytes)))
            }
            _ => (None, None),
        };
        crate::shared::kv_paging::build_shared_kv_tier_runtime_with_spark(
            args,
            family,
            cache,
            crate::shared::kv_paging::SparkKvTierFactoryConfig {
                library: self.library,
                fallback_ddr5,
                mark_host_ddr5,
                explicit_host_budget: matches!(
                    args.host_cache_bytes,
                    crate::shared::prefix::budget::HostBudget::Bytes(_)
                ),
                reserved_vault_slots: 0,
                kv_min_tokens: 0,
                vault_limits: None,
                topology: self.spark_kv_topology.clone(),
                kv_format: self.shape.kv.dsa.label(),
                planned_host_vault: self.planned_kv_tier_host,
            },
        )
    }

    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(common::Prompt, RequestMedia, Vec<EncodeJob>)> {
        prepare_prompt(
            job,
            tokens,
            self.vision.as_ref(),
            self.cfg.vocab_size,
            self.cfg.dim,
            self.shape.context,
        )
    }

    fn probe_features(
        &self,
        prompt: &common::Prompt,
        _: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        ensure!(
            prompt.job.probe.as_ref().is_none_or(|p| !p.spec.feature_scoring()),
            "NemoChonk has no media feature scorer"
        );
        Ok(())
    }

    fn coordinates(&self, tokens: &[u32], _: &NativeRequest, media: &RequestMedia) -> Result<()> {
        ensure!(
            media.prompt_len() == tokens.len(),
            "NemoChonk media prompt length {} differs from {} tokens",
            media.prompt_len(),
            tokens.len()
        );
        Ok(())
    }

    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement {
            slot: slot as usize,
            pages,
            len: 0,
            media_spans: Vec::new(),
        }
    }

    fn bind_request(
        &self,
        p: &mut Placement,
        _: (),
        media: RequestMedia,
        tokens: &[u32],
        resume: usize,
    ) -> Result<()> {
        ensure!(
            p.len == resume
                && resume <= tokens.len()
                && media.prompt_len() == tokens.len()
                && p.slot < self.shape.slots,
            "NemoChonk prefix bind frontier or media mismatch"
        );
        p.media_spans = media.spans().to_vec();
        self.slot_media.borrow_mut()[p.slot] = (!media.spans().is_empty()).then_some(media);
        Ok(())
    }

    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> {
        self.execution.borrow().require_live()
    }
    fn log_table_stats(&self, _: &str) {}

    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        validate_append(pool, p, tokens.len())?;
        self.prefill(p, tokens, self.shape.waves, rows, PrefillSink::Last)
    }

    fn packed_limits(&self) -> Option<Limits> {
        if self.shape.slots < 2 {
            return None;
        }
        let span = self.shape.unit_rows * self.shape.waves;
        Some(Limits {
            rows: span,
            chunk_rows: span,
            max_context: self.shape.context,
            taps: None,
        })
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(exact_packed_cap(self.shape.packing))
    }
    fn packed_table_budget(&self) -> Option<TableBudget> {
        self.packed_limits()?;
        Some(TableBudget([
            self.shape.decode_rows * self.shape.context.div_ceil(PAGE_ROWS),
            0,
        ]))
    }
    fn packed_table_entries(&self, p: &Placement, _: usize) -> [usize; 2] {
        [p.pages.len().min(self.shape.context.div_ceil(PAGE_ROWS)), 0]
    }
    fn prefill_packed(
        &self,
        sequences: &mut [common::PrefillSeq<'_, Placement, NemoChonkDraft>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        // Capped limits: under `PREFILL_PACKING=exact`, `rows == 0` refuses every pack fail-closed.
        let limits = self
            .checked_packed_limits()?
            .context("NemoChonk packed prefill is not admitted")?;
        let budget = self
            .packed_table_budget()
            .context("NemoChonk packed tables are not admitted")?;
        ensure!(
            budget.fits(sequences.iter().map(|s| self.packed_table_entries(s.placement, s.start + s.tokens.len()))),
            "NemoChonk packed member count exceeds admitted table budget"
        );
        let drafter = self.execution.borrow().drafter();
        let segments = validate_packed_sequences(sequences, pool, self.shape, &limits, drafter > 0)?;
        let terminal: Vec<bool> = sequences.iter().map(|s| s.next.is_none()).collect();
        let (units, head_locations) = plan_packed_units(
            &segments,
            &terminal,
            self.shape.unit_rows,
            self.shape.waves,
            self.cfg.blocks.len(),
        )?;
        if self.shape.kv.dsa.bms_layout().is_some() {
            ensure!(units.len() == 1, "NemoChonk BMS packed prefill requires one unit");
            for s in sequences.iter() {
                let end = s.start + s.tokens.len();
                cuteafd_core::prefill_seals(s.start..end, end)?;
            }
        }
        let total_rows = segments.last().context("empty packed plan")?.end_row();
        let mut tokens = Vec::with_capacity(total_rows);
        for s in sequences.iter() {
            tokens.extend_from_slice(s.tokens);
        }
        let placements: Vec<&Placement> = sequences.iter().map(|s| &*s.placement).collect();
        let placements_with_ends: Vec<(&Placement, usize)> = sequences
            .iter()
            .map(|s| (&*s.placement, s.start + s.tokens.len()))
            .collect();

        let slot_media = self.slot_media.borrow();
        for s in sequences.iter() {
            ensure!(
                slot_media.get(s.placement.slot).and_then(Option::as_ref).is_none(),
                "NemoChonk packed prefill supports text-only sequences (slot {} carries media)",
                s.placement.slot
            );
        }
        let outcomes = self.submit(|execution| {
            let page_offsets = execution.prepare_packed_tables(&placements_with_ends)?;
            execution.with_prefill_expert_step(|execution| {
                let mut hooks = Hooks {
                    execution,
                    input: HooksInput::Packed {
                        placements: &placements,
                        page_offsets: &page_offsets,
                        tokens: &tokens,
                    },
                    slot_media: &slot_media,
                    unit_rows: self.shape.unit_rows,
                    logit_rows: 0,
                    head_rows: self.shape.decode_rows,
                    sink: PrefillSink::Packed,
                    logits: None,
                    library: self.library,
                };
                prefill_pipeline::run_prefill_units(&mut hooks, &units, self.shape.waves)
            })?;
            if execution.drafter() > 0 {
                // Run MTP catch-up per unit in ascending unit order: each unit has distinct
                // member slots and any sequence straddling unit k -> k+1 advances cleanly in order.
                for unit in &units {
                    let catchups: Vec<Catchup> = unit
                        .segments
                        .iter()
                        .map(|seg| Catchup {
                            slot: placements[seg.sequence].slot,
                            start: seg.tokens.start,
                            tokens: tokens[unit.rows.start + seg.rows.start
                                ..unit.rows.start + seg.rows.end]
                                .to_vec(),
                            first: unit.slot * self.shape.unit_rows + seg.rows.start,
                        })
                        .collect();
                    execution.mtp_update(Source::Prefill, &catchups, &slot_media)?;
                }
            }
            let outcomes = prefill_packing::finish_members_selected(
                sequences.len(),
                |i| head_locations[i].is_some(),
                |i| {
                    let (unit_idx, row) = head_locations[i]
                        .with_context(|| format!("missing packed head location for member {i}"))?;
                    execution.head_retained(&units[unit_idx], row..row + 1)
                },
                on_logits,
            )?;
            execution.complete_prefill()?;
            Ok(outcomes)
        })?;
        for s in sequences.iter_mut() {
            s.placement.len += s.tokens.len();
            if s.neural {
                s.draft.anchor = s.next;
            }
        }
        Ok(outcomes)
    }

    fn streamed_prefill_scoring(&self) -> bool {
        true
    }

    fn prefill_scoring(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        rows: usize,
        position: usize,
        probe: &probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        validate_append(pool, p, tokens.len())?;
        if rows > 1 {
            self.prefill(
                p,
                tokens,
                self.shape.waves,
                rows,
                PrefillSink::Scoring(probe::ScoringRows {
                    consumer: probe,
                    position,
                }),
            )?;
            Ok(Some(probe::ScoreLogits::Recorded))
        } else {
            Ok(self
                .prefill(p, tokens, self.shape.waves, rows, PrefillSink::Last)?
                .map(probe::ScoreLogits::Device))
        }
    }

    fn verify_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.verify_step(s, speculative, false, pool)
    }

    fn score_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.verify_step(s, false, true, pool)
    }

    // Shared scheduling clamps MTP proposals before drafting, splits eager
    // appends and checks packed units. Execution owns acceptance and seals
    // inside submit(), so never register a second scheduler sealer.
    fn bms_pages(&self) -> bool {
        self.shape.kv.dsa.bms_layout().is_some()
    }

    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        self.execution.borrow().verify_bucket_rows(rows)
    }

    fn verify_explore_bucket(&self, rows: usize) -> Option<usize> {
        self.execution.borrow().verify_explore_bucket(rows)
    }

    fn verify_row_shape(&self, rows: usize, anchors: usize) -> usize {
        if self.execution.borrow().exact_row_graphs() {
            common::exact_row_shape(rows, anchors)
        } else {
            rows
        }
    }

    fn verify_attention_trace(
        &self,
        contexts: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_owned();
        crate::shared::speculation_trace::Deferred::new(move || {
            serde_json::json!({"kind": "nemochonk_gdp_dsa", "rows": rows, "contexts": contexts})
        })
    }

    fn prefill_draft(
        &self,
        _: &Placement,
        _: usize,
        _: &[u32],
        next: Option<u32>,
        draft: &mut NemoChonkDraft,
    ) -> Result<()> {
        draft.anchor = next;
        Ok(())
    }

    fn draft(
        &self,
        sequences: &mut [common::DraftSeq<'_, Placement, NemoChonkDraft>],
        timing: &mut common::DraftTiming,
        _selector: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let begin = std::time::Instant::now();
        let drafts = self.propose_device(sequences)?;
        timing.steps += 1;
        timing.seconds += begin.elapsed().as_secs_f64();
        Ok(drafts)
    }

    fn accept(
        &self,
        verified: &mut [common::Verified<'_, Placement, NemoChonkDraft, ()>],
        speculative: bool,
    ) -> Result<()> {
        if speculative {
            let kept = kept_rows(verified, self.shape.decode_rows)?;
            let catchups: Vec<Catchup> = verified
                .iter()
                .filter_map(|v| {
                    v.kept.map(|(rows, _)| Catchup {
                        slot: v.placement.slot,
                        start: v.start,
                        tokens: v.rows[..rows].to_vec(),
                        first: v.first_row,
                    })
                })
                .collect();
            self.accept_raw(&kept, &catchups)?;
        } else if self.bms_pages() {
            // GDP and MTP already consumed the ordinary decode inputs.
            self.accept_raw(&kept_rows(verified, self.shape.decode_rows)?, &[])?;
        } else {
            // Non-speculative non-BMS rounds ran `e.complete()` inside `verify_step` while the
            // Option C3 round pin was active; now that the pin is released at `accept()`, publish
            // any ready swaps cleanly at the verified step boundary.
            self.submit(|e| e.tick_online_expert_cache())?;
        }
        for v in verified.iter_mut() {
            v.placement.len = v.start + v.kept.map_or(0, |(rows, _)| rows);
            if let Some((_, token)) = v.kept {
                v.seq.anchor = Some(token);
            }
        }
        Ok(())
    }

    fn begin_expert_round(&self) -> Result<()> {
        self.submit(|_| Ok(()))?;
        self.execution.borrow_mut().begin_online_expert_round();
        Ok(())
    }

    fn pump_expert_transfers(&self) -> Result<()> {
        self.submit(|e| e.pump_online_expert_transfers())
    }

    fn end_expert_round(&self) {
        self.execution.borrow_mut().end_online_expert_round();
    }

    fn cancel(&self, p: &Placement) -> Result<()> {
        if let Some(slot) = self.slot_media.borrow_mut().get_mut(p.slot) {
            *slot = None;
        }
        self.submit(|e| {
            e.cancel(p)?;
            e.mtp_discard(p.slot)
        })
    }
}

/// Expand Tekken `[IMG]` placeholders into Pixtral merged row spans (`[IMG]*w + [IMG_BREAK]/[IMG_END]`),
/// build exact media-bound prefix-cache keys, and emit encoder jobs.
pub(super) fn prepare_prompt(
    job: NativeRequest,
    tokens: Vec<u32>,
    vision: Option<&MistralSpanExpander>,
    vocab_size: usize,
    hidden: usize,
    max_context: usize,
) -> Result<(common::Prompt, RequestMedia, Vec<EncodeJob>)> {
    ensure!(job.audio.is_empty(), "NemoChonk has no bundled audio tower");
    ensure!(
        job.image_groups.is_empty(),
        "NemoChonk serves flat Pixtral images, not grouped crops"
    );
    let (tokens, spans) = match vision {
        Some(expander) => {
            let images: Vec<_> = job.media.iter().map(|img| img.as_ref().clone()).collect();
            if let Some(probe) = job
                .probe
                .as_ref()
                .filter(|p| p.spec.prompt_ids.is_some() && !images.is_empty())
            {
                let spans = probe::image_spans(
                    &probe.spec,
                    &tokens,
                    &images,
                    probe::ImageMarkers::Rows(probe::RowMarkers {
                        image: expander.image,
                        row_break: expander.row_break,
                        end: expander.end,
                        merge: expander.merge,
                        vocabulary: expander.vocabulary,
                    }),
                    max_context,
                )?;
                (tokens, spans)
            } else {
                let expanded = expander.expand(&tokens, &images, max_context)?;
                (expanded.tokens, expanded.media)
            }
        }
        None => {
            ensure!(
                job.media.is_empty(),
                "NemoChonk vision is off or checkpoint has no bundled Pixtral tower"
            );
            (tokens, Vec::new())
        }
    };
    probe::image_echo(&job, &spans)?;
    let keys = MediaKeys::new(&tokens, u32::try_from(vocab_size)?, &spans)?;
    let media = RequestMedia::new(spans, hidden, tokens.len())?;
    let jobs = job
        .media
        .iter()
        .map(|i| {
            EncodeJob::image_with_pixels(
                i.key,
                [i.grid.t, i.grid.h, i.grid.w],
                i.rgb8.clone(),
                i.pixels,
                i.tokens,
                hidden,
            )
        })
        .collect();
    Ok((common::Prompt { job, tokens, keys }, media, jobs))
}

impl<'a, E: Execution<'a>> Drop for Adapter<'_, 'a, E> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(
            self.execution.get_mut().shutdown(),
            "NemoChonk engine terminal teardown",
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn schedule<'a, E: Execution<'a>>(
    adapter: &Adapter<'_, 'a, E>,
    snapshot: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    max_sequences: usize,
    draft_length: crate::shared::draft::length::DraftLength,
    eos: Vec<u32>,
    prefix: &PrefixArgs,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: SelectPlacement,
    encoder: Encoder,
    media_cache_bytes: usize,
    gpu_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let coverage = adapter.execution.borrow().coverage();
    let _coverage_session = coverage.as_deref().map(|coverage| coverage.session());
    let mut media = MediaAdmission::new(EmbeddingCache::new(media_cache_bytes), encoder, max_sequences);
    let drafts = match adapter.execution.borrow().drafter() {
        0 => common::Drafts::None,
        depth => common::Drafts::Neural { depth },
    };
    common::schedule(
        adapter,
        snapshot,
        receive,
        stats,
        max_sequences,
        drafts,
        draft_length,
        eos,
        decode_share,
        prefix,
        loop_abort,
        select,
        &mut media,
        None,
        gpu_turn,
        initialized,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::speculation::nextn::{host as nextn_host, NextnPages};
    use common::Backend;
    use cuteafd_loader_nemochonk::families::nemochonk::config::CoreNumericsMode;
    use std::ptr::null_mut;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call {
        Accept(Vec<Kept>),
        PrepareTables(Vec<(usize, usize)>),
        BeginSingle { unit: usize, slot: usize, rows: Range<usize> },
        BeginPacked { unit: usize, slot: usize, segs: Vec<(usize, usize, usize, usize)> },
        Attention(usize, usize),
        Local(usize, usize),
        Send(usize, usize),
        Land(usize, usize),
        End(usize),
        Head(usize, Range<usize>),
        HeadRetained(usize, Range<usize>),
        Commit(usize),
        MtpUpdate(Source, Vec<(usize, usize, usize, usize)>),
        Complete,
        CompletePrefill,
        TickOnline,
    }

    struct HostMtp {
        pages: NextnPages,
        model: nextn_host::Model,
    }

    struct Recorder<'a> {
        library: &'a NativeLibrary,
        spark_from: usize,
        unit_rows: usize,
        calls: Vec<Call>,
        mtp: Option<HostMtp>,
        /// Captured `(slot, position)` rows in `capture[slot * unit_rows + local_row]`.
        capture: Vec<Option<(usize, usize)>>,
        /// Retained `(slot, position)` rows per unit slot (`units[slot].x`).
        unit_x: Vec<Vec<(usize, usize)>>,
        fail_on_attention: Option<(usize, usize)>,
        fail_on_complete_prefill: Option<String>,
        failed: Option<String>,
    }

    fn dummy_logits(rows: usize) -> DeviceLogits {
        DeviceLogits {
            ptr: null_mut(),
            rows,
            vocab: 128,
            stride: 128,
            stream: null_mut(),
            greedy: None,
        }
    }

    impl<'a> NextnExecution<'a, Placement> for Recorder<'a> {
        type Ticket = (usize, usize);
        fn library(&self) -> &'a NativeLibrary {
            self.library
        }
        fn require_live(&self) -> Result<()> {
            if let Some(reason) = &self.failed {
                bail!("recorder stopped: {reason}");
            }
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            self.failed = Some("shutdown".into());
            Ok(())
        }
        fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> {
            Ok(())
        }
        fn route(&self, block_idx: usize) -> FfnRoute {
            if block_idx >= self.spark_from {
                FfnRoute::Spark
            } else {
                FfnRoute::Local
            }
        }
        fn verify_bucket_rows(&self, rows: usize) -> usize {
            rows
        }
        fn verify_explore_bucket(&self, _: usize) -> Option<usize> {
            None
        }
        fn coverage(&self) -> Option<Rc<LaunchCoverage>> {
            None
        }
        fn attention(&mut self, block_idx: usize, unit: &Unit) -> Result<()> {
            if self.fail_on_attention == Some((block_idx, unit.index)) {
                bail!("injected attention error at block {block_idx} unit {}", unit.index);
            }
            self.calls.push(Call::Attention(block_idx, unit.index));
            Ok(())
        }
        fn local_ffn(&mut self, block_idx: usize, unit: &Unit) -> Result<()> {
            self.calls.push(Call::Local(block_idx, unit.index));
            Ok(())
        }
        fn send_experts(&mut self, block_idx: usize, unit: &Unit) -> Result<(usize, usize)> {
            let _ = unit.reply_origins()?;
            self.calls.push(Call::Send(block_idx, unit.index));
            Ok((block_idx, unit.index))
        }
        fn land_experts(
            &mut self,
            block_idx: usize,
            unit: &Unit,
            ticket: (usize, usize),
        ) -> Result<()> {
            ensure!(ticket == (block_idx, unit.index), "ticket mismatch");
            self.calls.push(Call::Land(block_idx, unit.index));
            Ok(())
        }
        fn end_unit(&mut self, unit: &Unit) -> Result<()> {
            self.calls.push(Call::End(unit.index));
            let base = unit.slot * self.unit_rows;
            if self.capture.len() < base + self.unit_rows {
                self.capture.resize(base + self.unit_rows, None);
            }
            for (j, &item) in self.unit_x[unit.slot].iter().enumerate() {
                self.capture[base + j] = Some(item);
            }
            Ok(())
        }
        fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
            self.calls.push(Call::Head(unit.index, rows.clone()));
            Ok(dummy_logits(rows.len()))
        }
        fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
            self.calls.push(Call::Commit(unit.index));
            Ok(())
        }
        fn accept(&mut self, kept: &[Kept]) -> Result<()> {
            self.calls.push(Call::Accept(kept.to_vec()));
            Ok(())
        }
        fn cancel(&mut self, _: &Placement) -> Result<()> {
            Ok(())
        }
        fn complete(&mut self) -> Result<()> {
            self.calls.push(Call::Complete);
            Ok(())
        }
        fn drafter(&self) -> usize {
            if self.mtp.is_some() {
                super::super::mtp::DRAFTS
            } else {
                0
            }
        }
        fn mtp_draft(
            &mut self,
            proposals: &[Propose],
            _: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
        ) -> Result<Vec<Vec<u32>>> {
            let HostMtp { pages, model } = self.mtp.as_mut().context("no drafter")?;
            proposals
                .iter()
                .map(|p| {
                    if p.depth == 0 {
                        Ok(vec![])
                    } else {
                        model.draft(pages, p.slot, p.frontier, p.anchor, p.depth)
                    }
                })
                .collect()
        }
        fn mtp_discard(&mut self, slot: usize) -> Result<()> {
            if let Some(HostMtp { pages, .. }) = self.mtp.as_mut() {
                pages.discard(slot)?;
            }
            Ok(())
        }
    }

    impl<'a> Execution<'a> for Recorder<'a> {
        fn prepare_packed_tables(&mut self, placements: &[(&Placement, usize)]) -> Result<Vec<usize>> {
            self.calls.push(Call::PrepareTables(
                placements.iter().map(|(p, end)| (p.slot, *end)).collect(),
            ));
            let mut offsets = Vec::with_capacity(placements.len());
            let mut off = 0usize;
            for &(_, end) in placements {
                offsets.push(off);
                off += end.div_ceil(PAGE_ROWS);
            }
            Ok(offsets)
        }
        fn begin_prefill_unit(
            &mut self,
            unit: &Unit,
            p: &Placement,
            call_end: usize,
            tokens: &[u32],
            _: &MediaChunk,
        ) -> Result<()> {
            assert!(p.len + unit.rows.end <= call_end);
            self.calls.push(Call::BeginSingle {
                unit: unit.index,
                slot: unit.slot,
                rows: unit.rows.clone(),
            });
            let rows: Vec<(usize, usize)> = (0..tokens.len())
                .map(|j| (p.slot, p.len + unit.rows.start + j))
                .collect();
            if self.unit_x.len() <= unit.slot {
                self.unit_x.resize_with(unit.slot + 1, Vec::new);
            }
            self.unit_x[unit.slot] = rows;
            Ok(())
        }
        fn begin_packed_unit(
            &mut self,
            unit: &Unit,
            segments: &[PackedSegmentRef<'_>],
            _tokens: &[u32],
        ) -> Result<()> {
            self.calls.push(Call::BeginPacked {
                unit: unit.index,
                slot: unit.slot,
                segs: segments
                    .iter()
                    .map(|s| (s.slot, s.start, s.rows, s.page_table_offset))
                    .collect(),
            });
            let mut rows = Vec::new();
            for s in segments {
                for j in 0..s.rows {
                    rows.push((s.slot, s.start + j));
                }
            }
            if self.unit_x.len() <= unit.slot {
                self.unit_x.resize_with(unit.slot + 1, Vec::new);
            }
            self.unit_x[unit.slot] = rows;
            Ok(())
        }
        fn head_retained(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
            self.calls.push(Call::HeadRetained(unit.index, rows.clone()));
            ensure!(
                rows.end <= self.unit_x[unit.slot].len(),
                "head_retained out of bounds"
            );
            Ok(dummy_logits(rows.len()))
        }
        fn verify(
            &mut self,
            _: &[(&mut Placement, &[u32])],
            step: Step,
            _: &MediaChunk,
        ) -> Result<DeviceLogits> {
            Ok(dummy_logits(step.rows))
        }
        fn mtp_update(
            &mut self,
            source: Source,
            catchups: &[Catchup],
            _: &[Option<RequestMedia>],
        ) -> Result<()> {
            self.calls.push(Call::MtpUpdate(
                source,
                catchups
                    .iter()
                    .map(|c| (c.slot, c.start, c.tokens.len(), c.first))
                    .collect(),
            ));
            let HostMtp { pages, model } = self.mtp.as_mut().context("no drafter")?;
            for c in catchups {
                if c.start == 0 {
                    pages.reset(c.slot)?;
                }
                for offset in (0..c.tokens.len()).step_by(pages.step_rows()) {
                    let end = (offset + pages.step_rows()).min(c.tokens.len());
                    let hidden = |n: usize| -> Result<nextn_host::Source> {
                        let (slot, pos) = self
                            .capture
                            .get(c.first + offset + n)
                            .copied()
                            .flatten()
                            .context("MTP catch-up row outside capture plane")?;
                        ensure!(
                            slot == c.slot,
                            "MTP catch-up for slot {} read slot {slot} at {}",
                            c.slot,
                            c.first + offset + n
                        );
                        Ok(nextn_host::Source::Target(pos))
                    };
                    model.update_from(
                        pages,
                        c.slot,
                        c.start + offset,
                        &c.tokens[offset..end],
                        hidden,
                    )?;
                }
            }
            Ok(())
        }
        fn complete_prefill(&mut self) -> Result<()> {
            self.calls.push(Call::CompletePrefill);
            if let Some(reason) = self.fail_on_complete_prefill.take() {
                bail!("{reason}");
            }
            Ok(())
        }
        fn tick_online_expert_cache(&mut self) -> Result<()> {
            self.calls.push(Call::TickOnline);
            Ok(())
        }
    }

    fn test_shape(unit_rows: usize, waves: usize, packing: PackingMode, mtp: usize) -> Shape {
        Shape {
            unit_rows,
            waves,
            context: 8192,
            slots: 16,
            decode_rows: 64,
            host_prefix_bytes: 0,
            mtp,
            kv: NemoChonkKvFormats::default(),
            core_mode: CoreNumericsMode::Bf16,
            packing,
        }
    }

    fn with_adapter(
        shape: Shape,
        blocks: usize,
        spark_from: usize,
        test: impl for<'r, 'a> FnOnce(&Adapter<'r, 'a, Recorder<'a>>) -> Result<()>,
    ) -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut cfg = super::super::options::tests::nano_config();
        cfg.blocks.truncate(blocks);
        shape.validate()?;
        let mtp = (shape.mtp > 0)
            .then(|| -> Result<HostMtp> {
                Ok(HostMtp {
                    pages: NextnPages::new(
                        256 * PAGE_ROWS,
                        shape.slots,
                        shape.context,
                        1,
                        super::super::mtp::DRAFTS,
                        shape.decode_rows,
                    )?,
                    model: Default::default(),
                })
            })
            .transpose()?;
        let adapter = Adapter {
            cfg: &cfg,
            owners: Owners {
                gdp: vec![],
                dsa: vec![],
                readers: vec![],
                mtp: None,
            },
            execution: RefCell::new(Recorder {
                library: &library,
                spark_from,
                unit_rows: shape.unit_rows,
                calls: vec![],
                mtp,
                capture: vec![],
                unit_x: vec![],
                fail_on_attention: None,
                fail_on_complete_prefill: None,
                failed: None,
            }),
            library: &library,
            shape,
            vision: None,
            slot_media: RefCell::new((0..shape.slots).map(|_| None).collect()),
            profile: RefCell::new([0.; 2]),
            spark_kv_tier: RefCell::new(None),
            spark_kv_topology: String::new(),
            planned_kv_tier_host: None,
        };
        test(&adapter)
    }

    fn alloc_placement(pool: &mut RefPagePool, slot: usize, pages: usize) -> Result<Placement> {
        Ok(Placement {
            slot,
            pages: pool.alloc(pages)?,
            len: 0,
            media_spans: vec![],
        })
    }

    #[test]
    fn bms_prefill_serializes_resumed_page_before_aligned_suffix() -> Result<()> {
        let mut shape = test_shape(256, 2, PackingMode::Exact, 0);
        shape.kv.dsa = cuteafd_core::GqaRowServingLayout::I4m;
        with_adapter(shape, 4, 2, |adapter| {
            let mut pool = RefPagePool::new(64, PAGE_ROWS);
            let mut p = alloc_placement(&mut pool, 0, 5)?;
            assert!(adapter.prefill_last(&mut p, &[7; 129], &pool)?.is_some());
            assert_eq!(p.len, 129);
            adapter.execution.borrow_mut().calls.clear();
            assert!(adapter.prefill_last(&mut p, &[7; 128], &pool)?.is_some());
            assert_eq!(p.len, 257);
            let calls: Vec<_> = adapter.execution.borrow().calls.iter()
                .filter(|c| matches!(c, Call::BeginSingle { .. } | Call::End(_) | Call::Commit(_)
                    | Call::Head(..) | Call::Complete | Call::CompletePrefill | Call::TickOnline | Call::Accept(_)))
                .cloned().collect();
            assert_eq!(calls, [
                Call::BeginSingle { unit: 0, slot: 0, rows: 0..63 },
                Call::End(0),
                Call::Commit(0),
                Call::BeginSingle { unit: 1, slot: 0, rows: 63..128 },
                Call::End(1),
                Call::Head(1, 64..65),
                Call::Commit(1),
                Call::CompletePrefill,
            ]);
            assert!(adapter.prefill_last(&mut p, &[7; 63], &pool)?.is_some());
            assert_eq!(p.len, 320);
            Ok(())
        })
    }

    #[test]
    fn bms_long_prefill_reuses_one_slot_and_heads_only_the_last_row() -> Result<()> {
        let mut shape = test_shape(256, 2, PackingMode::Exact, 0);
        shape.kv.dsa = cuteafd_core::GqaRowServingLayout::I8I4m;
        with_adapter(shape, 4, 2, |adapter| {
            let mut pool = RefPagePool::new(64, PAGE_ROWS);
            let mut p = alloc_placement(&mut pool, 0, 15)?;
            for (rows, ranges) in [
                (321, vec![0..256, 256..321]),
                (639, vec![0..63, 63..319, 319..575, 575..639]),
            ] {
                adapter.execution.borrow_mut().calls.clear();
                assert!(adapter.prefill_last(&mut p, &vec![7; rows], &pool)?.is_some());
                let calls: Vec<_> = adapter.execution.borrow().calls.iter()
                    .filter(|c| matches!(c, Call::BeginSingle { .. } | Call::End(_) | Call::Commit(_)
                        | Call::Head(..) | Call::Complete | Call::CompletePrefill | Call::TickOnline | Call::Accept(_)))
                    .cloned().collect();
                let mut expected = Vec::new();
                let last = ranges.len() - 1;
                for (unit, rows) in ranges.into_iter().enumerate() {
                    let len = rows.len();
                    expected.push(Call::BeginSingle { unit, slot: 0, rows });
                    expected.push(Call::End(unit));
                    if unit == last {
                        expected.push(Call::Head(unit, len - 1..len));
                    }
                    expected.push(Call::Commit(unit));
                }
                expected.push(Call::CompletePrefill);
                assert_eq!(calls, expected);
            }
            assert_eq!(p.len, 960);
            Ok(())
        })
    }

    #[test]
    fn prefill_uses_complete_prefill_while_decode_keeps_complete_and_errors_terminate() -> Result<()> {
        let shape = test_shape(256, 2, PackingMode::Unrestricted, 0);
        with_adapter(shape, 4, 2, |adapter| {
            let mut pool = RefPagePool::new(64, PAGE_ROWS);
            let mut p = alloc_placement(&mut pool, 0, 4)?;
            let completion_calls = |adapter: &Adapter<'_, '_, Recorder<'_>>| -> Vec<Call> {
                adapter
                    .execution
                    .borrow()
                    .calls
                    .iter()
                    .filter(|c| matches!(c, Call::Complete | Call::CompletePrefill | Call::TickOnline))
                    .cloned()
                    .collect()
            };

            // Prefill entry points (`prefill_last`, `prefill_device`, `prefill_packed`) use `CompletePrefill`.
            assert!(adapter.prefill_last(&mut p, &[7; 8], &pool)?.is_some());
            assert_eq!(completion_calls(adapter), [Call::CompletePrefill]);

            adapter.execution.borrow_mut().calls.clear();
            assert!(adapter.prefill_device(&mut p, &[7; 4], 1, &pool)?.is_some());
            assert_eq!(completion_calls(adapter), [Call::CompletePrefill]);

            adapter.execution.borrow_mut().calls.clear();
            let start = p.len;
            let mut draft = NemoChonkDraft::default();
            let mut seqs = [common::PrefillSeq {
                placement: &mut p,
                tokens: &[9; 4],
                start,
                next: None,
                draft: &mut draft,
                neural: false,
            }];
            let outcomes = adapter.prefill_packed(&mut seqs, &pool, &mut |_, _| Ok(Ok(())))?;
            assert_eq!(outcomes.len(), 1);
            outcomes.into_iter().next().unwrap()?;
            assert_eq!(completion_calls(adapter), [Call::CompletePrefill]);

            // Decode / score / accept paths remain on `Complete` / `TickOnline` unchanged.
            adapter.execution.borrow_mut().calls.clear();
            adapter.verify_device(&mut [(&mut p, &[1])], false, &pool)?;
            assert_eq!(completion_calls(adapter), [Call::Complete]);

            adapter.execution.borrow_mut().calls.clear();
            adapter.score_device(&mut [(&mut p, &[2])], &pool)?;
            assert_eq!(completion_calls(adapter), [Call::Complete]);

            adapter.execution.borrow_mut().calls.clear();
            adapter.accept_raw(&[Kept { slot: 0, first_row: 0, rows: 1, kept: None }], &[])?;
            assert_eq!(completion_calls(adapter), [Call::Complete]);

            adapter.execution.borrow_mut().calls.clear();
            let start = p.len;
            let mut draft = NemoChonkDraft::default();
            adapter.accept(
                &mut [common::Verified {
                    placement: &mut p,
                    seq: &mut draft,
                    start,
                    history: (),
                    rows: &[3],
                    first_row: 0,
                    kept: None,
                    finished: true,
                    neural: false,
                }],
                false,
            )?;
            assert_eq!(completion_calls(adapter), [Call::TickOnline]);
            Ok(())
        })?;

        // Errors from `complete_prefill()` propagate cleanly, mark the adapter terminal, and leave
        // `p.len` unchanged on both `prefill_device` and `prefill_packed`.
        for mode in ["device", "packed"] {
            with_adapter(shape, 4, 2, |adapter| {
                let mut pool = RefPagePool::new(64, PAGE_ROWS);
                let mut p = alloc_placement(&mut pool, 0, 4)?;
                let needle = format!("injected land failure in {mode}");
                adapter.execution.borrow_mut().fail_on_complete_prefill = Some(needle.clone());
                let err = if mode == "device" {
                    adapter
                        .prefill_device(&mut p, &[5; 4], 1, &pool)
                        .unwrap_err()
                } else {
                    let mut draft = NemoChonkDraft::default();
                    let mut seqs = [common::PrefillSeq {
                        placement: &mut p,
                        tokens: &[5; 4],
                        start: 0,
                        next: None,
                        draft: &mut draft,
                        neural: false,
                    }];
                    adapter
                        .prefill_packed(&mut seqs, &pool, &mut |_, _| Ok(Ok(())))
                        .unwrap_err()
                };
                assert!(
                    crate::shared::experts::rtx::pair::StepFailure::is_terminal(&err),
                    "{mode}: expected terminal error"
                );
                assert!(
                    format!("{err:#}").contains(&needle),
                    "{mode}: unexpected error {err:#}"
                );
                assert_eq!(p.len, 0, "{mode}: frontier must not advance on land error");
                assert!(
                    adapter.require_live().is_err(),
                    "{mode}: adapter must stop after land error"
                );
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn bms_suffix_failure_does_not_publish_a_partial_frontier() -> Result<()> {
        let mut shape = test_shape(64, 1, PackingMode::Exact, 0);
        shape.kv.dsa = cuteafd_core::GqaRowServingLayout::I4m;
        with_adapter(shape, 4, 2, |adapter| {
            let mut pool = RefPagePool::new(64, PAGE_ROWS);
            let mut p = alloc_placement(&mut pool, 0, 4)?;
            adapter.prefill_last(&mut p, &[7; 63], &pool)?;
            adapter.execution.borrow_mut().fail_on_attention = Some((0, 3));
            let error = adapter.prefill_last(&mut p, &[7; 130], &pool).err().unwrap();
            assert!(crate::shared::experts::rtx::pair::StepFailure::is_terminal(&error));
            assert!(format!("{error:#}").contains("injected attention error"));
            assert_eq!(p.len, 63);
            Ok(())
        })
    }

    #[test]
    fn bms_decode_scheduler_waits_for_acceptance_even_without_drafts() -> Result<()> {
        let mut shape = test_shape(256, 1, PackingMode::Exact, 0);
        shape.kv.dsa = cuteafd_core::GqaRowServingLayout::I8I4m;
        with_adapter(shape, 4, 2, |adapter| {
            assert!(adapter.bms_pages());
            assert!(adapter.bms_sealer().is_none());
            let mut pool = RefPagePool::new(64, PAGE_ROWS);
            let mut p = alloc_placement(&mut pool, 3, 1)?;
            p.len = 63;
            adapter.verify_device(&mut [(&mut p, &[7])], false, &pool)?;
            assert!(adapter.execution.borrow().calls.is_empty());
            let mut draft = NemoChonkDraft::default();
            adapter.accept(&mut [common::Verified {
                placement: &mut p,
                seq: &mut draft,
                start: 63,
                history: (),
                rows: &[7],
                first_row: 0,
                kept: None,
                finished: true,
                neural: false,
            }], false)?;
            assert_eq!(p.len, 63);
            assert_eq!(adapter.execution.borrow().calls, [
                Call::Accept(vec![Kept { slot: 3, first_row: 0, rows: 1, kept: None }]),
                Call::Complete,
            ]);
            Ok(())
        })
    }

    #[test]
    fn exact_mode_caps_packed_limits_to_zero_and_refuses_prefill_packed() -> Result<()> {
        let shape = test_shape(256, 3, PackingMode::Exact, 0);
        with_adapter(shape, 4, 2, |adapter| {
            let limits = adapter.checked_packed_limits()?.unwrap();
            assert_eq!(limits.rows, 0);
            assert_eq!(adapter.coordinator_packed_cap()?, Some(0));

            let mut pool = RefPagePool::new(64, PAGE_ROWS);
            let mut p0 = alloc_placement(&mut pool, 0, 2)?;
            let mut p1 = alloc_placement(&mut pool, 1, 2)?;
            let (mut d0, mut d1) = (NemoChonkDraft::default(), NemoChonkDraft::default());
            let (t0, t1) = (vec![1u32; 10], vec![2u32; 12]);
            let mut seqs = [
                common::PrefillSeq {
                    placement: &mut p0,
                    tokens: &t0,
                    start: 0,
                    next: None,
                    draft: &mut d0,
                    neural: false,
                },
                common::PrefillSeq {
                    placement: &mut p1,
                    tokens: &t1,
                    start: 0,
                    next: None,
                    draft: &mut d1,
                    neural: false,
                },
            ];
            assert!(
                adapter
                    .prefill_packed(&mut seqs, &pool, &mut |_, _| Ok(Ok(())))
                    .is_err(),
                "PREFILL_PACKING=exact must refuse prefill_packed fail-closed"
            );
            assert_eq!((p0.len, p1.len), (0, 0));

            // Singleton multi-wave prefill still runs cleanly under PREFILL_PACKING=exact!
            let big_tokens = vec![7u32; 600];
            let mut p_big = alloc_placement(&mut pool, 2, 12)?;
            assert!(adapter.prefill_last(&mut p_big, &big_tokens, &pool)?.is_some());
            assert_eq!(p_big.len, 600);
            Ok(())
        })
    }

    #[test]
    fn plan_packed_units_splits_straddling_sequences_with_valid_causal_schedule() -> Result<()> {
        // 3 sequences packed across unit_rows=256, waves=3 (total 640 rows -> 3 units: 256, 256, 128).
        // Seq 0 (0..100, terminal) sits inside Unit 0.
        // Seq 1 (100..520, non-terminal) straddles Unit 0 -> Unit 1 -> Unit 2!
        // Seq 2 (520..640, terminal) sits inside Unit 2.
        let limits = Limits {
            rows: 768,
            chunk_rows: 768,
            max_context: 8192,
            taps: None,
        };
        let segments = prefill_packing::plan(&[(0, 100), (64, 420), (0, 120)], &limits)?;
        let (units, heads) = plan_packed_units(&segments, &[true, false, true], 256, 3, 6)?;
        assert_eq!(units.len(), 3);
        assert_eq!(units[0].rows, 0..256);
        assert_eq!(units[1].rows, 256..512);
        assert_eq!(units[2].rows, 512..640);
        // Unit 0 has seq 0 (0..100) and seq 1 first part (100..256 -> tokens 64..220).
        assert_eq!(units[0].segments.len(), 2);
        assert_eq!(units[0].segments[0].sequence, 0);
        assert_eq!(units[0].segments[0].rows, 0..100);
        assert_eq!(units[0].segments[0].tokens, 0..100);
        assert_eq!(units[0].segments[1].sequence, 1);
        assert_eq!(units[0].segments[1].rows, 100..256);
        assert_eq!(units[0].segments[1].tokens, 64..220);
        // Unit 1 has seq 1 middle part (0..256 -> tokens 220..476).
        assert_eq!(units[1].segments.len(), 1);
        assert_eq!(units[1].segments[0].sequence, 1);
        assert_eq!(units[1].segments[0].tokens, 220..476);
        // Unit 2 has seq 1 tail (0..8 -> tokens 476..484) and seq 2 (8..128 -> tokens 0..120).
        assert_eq!(units[2].segments.len(), 2);
        assert_eq!(units[2].segments[0].sequence, 1);
        assert_eq!(units[2].segments[0].rows, 0..8);
        assert_eq!(units[2].segments[0].tokens, 476..484);
        assert_eq!(units[2].segments[1].sequence, 2);
        assert_eq!(units[2].segments[1].rows, 8..128);
        assert_eq!(units[2].segments[1].tokens, 0..120);

        // Head locations: seq 0 at (unit 0, row 99), seq 1 None (intermediate), seq 2 at (unit 2, row 127).
        assert_eq!(heads, vec![Some((0, 99)), None, Some((2, 127))]);

        // Verify shared prefill_schedule builds a valid causal schedule with Spark reply origins!
        let routes = vec![
            FfnRoute::Local,
            FfnRoute::Local,
            FfnRoute::Spark,
            FfnRoute::Spark,
            FfnRoute::Spark,
            FfnRoute::Local,
        ];
        let schedule = prefill_pipeline::prefill_schedule(&routes, &units, 3)?;
        assert!(!schedule.is_empty());
        for u in &units {
            assert_eq!(u.reply_origins()?.is_some(), u.segments.len() > 1);
        }
        Ok(())
    }

    #[test]
    fn packed_multi_wave_matches_singleton_mtp_and_isolates_shared_prefix_pages() -> Result<()> {
        let shape = test_shape(128, 3, PackingMode::Unrestricted, super::super::mtp::DRAFTS);
        with_adapter(shape, 4, 2, |adapter| {
            let mut pool = RefPagePool::new(128, PAGE_ROWS);

            // Reference: run each sequence via singleton prefill and record MTP draft chains.
            let tok0: Vec<u32> = (10..210).collect(); // 200 tokens starting at pos 64 (straddles unit 0 -> 1!)
            let tok1: Vec<u32> = (500..550).collect(); // 50 tokens starting at pos 0 (cold)
            let tok2: Vec<u32> = (800..870).collect(); // 70 tokens starting at pos 64 (shared prefix + straddles unit 1 -> 2!)

            let prefix_toks: Vec<u32> = (1..=64).collect();
            let mut singleton_drafts = Vec::new();
            for (idx, (start, suffix)) in [(64usize, &tok0), (0, &tok1), (64, &tok2)].iter().enumerate() {
                let mut p = alloc_placement(&mut pool, 8 + idx, 5)?;
                if *start > 0 {
                    // Populate slot MTP frontier to 64 via singleton prefill of prefix_toks.
                    let _ = adapter.prefill_last(&mut p, &prefix_toks, &pool)?;
                }
                let _ = adapter.prefill_last(&mut p, suffix, &pool)?;
                let drafts = adapter.propose_raw(
                    &[Propose {
                        slot: p.slot,
                        frontier: p.len,
                        anchor: 42 + idx as u32,
                        depth: super::super::mtp::DRAFTS,
                    }],
                    &mut |_, _| Ok(vec![]),
                )?;
                singleton_drafts.push(drafts[0].clone());
            }

            // Now run all 3 packed together across 3 waves (200 + 50 + 70 = 320 rows -> 3 units: 128, 128, 64)!
            // Seq 0 is intermediate (`next = Some(999)`), seq 1 and seq 2 are terminal (`next = None`).
            // Both seq 0 and seq 2 share ONE read-only prefix page (refcount == 2) at logical index 0!
            let shared_prefix_page = pool.alloc(1)?[0];
            let mut p0_pages = vec![shared_prefix_page];
            p0_pages.extend(pool.alloc(4)?);
            let mut p0 = Placement {
                slot: 0,
                pages: p0_pages,
                len: 0,
                media_spans: vec![],
            };
            // Populate seq 0's prefix (page 0 exclusively owned while writing, refcount == 1).
            let _ = adapter.prefill_last(&mut p0, &prefix_toks, &pool)?;

            let mut p1 = alloc_placement(&mut pool, 1, 4)?;

            // Populate seq 2's MTP state to frontier 64, then bind page 0 to `shared_prefix_page`
            // (refcount == 2), modeling `PrefixCache::admit` sharing the immutable prefix page!
            let mut p2 = alloc_placement(&mut pool, 2, 5)?;
            let _ = adapter.prefill_last(&mut p2, &prefix_toks, &pool)?;
            pool.release(&[p2.pages[0]]);
            pool.share(&[shared_prefix_page]);
            p2.pages[0] = shared_prefix_page;

            adapter.execution.borrow_mut().calls.clear();
            let (mut d0, mut d1, mut d2) = (
                NemoChonkDraft::default(),
                NemoChonkDraft::default(),
                NemoChonkDraft::default(),
            );
            let mut seqs = [
                common::PrefillSeq {
                    placement: &mut p0,
                    tokens: &tok0,
                    start: 64,
                    next: Some(999),
                    draft: &mut d0,
                    neural: true,
                },
                common::PrefillSeq {
                    placement: &mut p1,
                    tokens: &tok1,
                    start: 0,
                    next: None,
                    draft: &mut d1,
                    neural: true,
                },
                common::PrefillSeq {
                    placement: &mut p2,
                    tokens: &tok2,
                    start: 64,
                    next: None,
                    draft: &mut d2,
                    neural: true,
                },
            ];
            let mut head_seen = Vec::new();
            let outcomes = adapter.prefill_packed(&mut seqs, &pool, &mut |i, logits| {
                assert_eq!(logits.rows, 1);
                head_seen.push(i);
                if i == 1 {
                    // Inject a member-local error on member 1 — member 2 must still finish!
                    Ok(Err(anyhow::anyhow!("member 1 grammar mismatch")))
                } else {
                    Ok(Ok(()))
                }
            })?;
            assert_eq!(outcomes.len(), 3);
            assert!(outcomes[0].is_ok());
            assert!(outcomes[1].is_err());
            assert!(outcomes[2].is_ok());
            // Member 0 was intermediate (`next = Some(999)`), so head ran only for members 1 and 2!
            assert_eq!(head_seen, vec![1, 2]);
            assert_eq!((p0.len, p1.len, p2.len), (264, 50, 134));
            assert_eq!((d0.anchor, d1.anchor, d2.anchor), (Some(999), None, None));

            // Verify multi-wave execution happened (3 BeginPacked + Spark Send/Land + 3 per-unit MtpUpdate + 2 HeadRetained).
            let calls = std::mem::take(&mut adapter.execution.borrow_mut().calls);
            assert_eq!(
                calls.iter().filter(|c| matches!(c, Call::BeginPacked { .. })).count(),
                3
            );
            assert!(calls.iter().any(|c| matches!(c, Call::Send(2, _))));
            assert!(calls.iter().any(|c| matches!(c, Call::Land(2, _))));
            assert_eq!(
                calls.iter().filter(|c| matches!(c, Call::MtpUpdate(Source::Prefill, _))).count(),
                3
            );
            assert_eq!(
                calls.iter().filter(|c| matches!(c, Call::HeadRetained(_, _))).count(),
                2
            );

            // Prove packed MTP catch-up state matches singleton MTP draft chains BIT-FOR-BIT!
            for (idx, p) in [&p0, &p1, &p2].iter().enumerate() {
                let packed_draft = adapter.propose_raw(
                    &[Propose {
                        slot: p.slot,
                        frontier: p.len,
                        anchor: 42 + idx as u32,
                        depth: super::super::mtp::DRAFTS,
                    }],
                    &mut |_, _| Ok(vec![]),
                )?;
                assert_eq!(
                    packed_draft[0], singleton_drafts[idx],
                    "packed MTP draft chain diverged from singleton for member {idx}"
                );
            }
            Ok(())
        })
    }

    #[test]
    fn validate_packed_sequences_rejects_aliased_write_pages_and_outer_error_leaves_len_unchanged()
    -> Result<()> {
        let shape = test_shape(128, 2, PackingMode::Unrestricted, 0);
        with_adapter(shape, 2, 2, |adapter| {
            let mut pool = RefPagePool::new(32, PAGE_ROWS);
            let shared_write = pool.alloc(1)?[0];
            pool.share(&[shared_write]);

            // 1. Two members sharing a WRITE page (refcount == 2 on written page) -> refused!
            let mut p0 = Placement {
                slot: 0,
                pages: vec![shared_write],
                len: 0,
                media_spans: vec![],
            };
            let mut p1 = Placement {
                slot: 1,
                pages: vec![shared_write],
                len: 0,
                media_spans: vec![],
            };
            let (mut d0, mut d1) = (NemoChonkDraft::default(), NemoChonkDraft::default());
            let (t0, t1) = (vec![1u32; 8], vec![2u32; 8]);
            let mut seqs = [
                common::PrefillSeq {
                    placement: &mut p0,
                    tokens: &t0,
                    start: 0,
                    next: None,
                    draft: &mut d0,
                    neural: false,
                },
                common::PrefillSeq {
                    placement: &mut p1,
                    tokens: &t1,
                    start: 0,
                    next: None,
                    draft: &mut d1,
                    neural: false,
                },
            ];
            assert!(adapter
                .prefill_packed(&mut seqs, &pool, &mut |_, _| Ok(Ok(())))
                .is_err());

            // 2. Duplicate GDP slot -> refused!
            let mut q0 = alloc_placement(&mut pool, 3, 2)?;
            let mut q1 = alloc_placement(&mut pool, 3, 2)?;
            let mut seqs_dup = [
                common::PrefillSeq {
                    placement: &mut q0,
                    tokens: &t0,
                    start: 0,
                    next: None,
                    draft: &mut d0,
                    neural: false,
                },
                common::PrefillSeq {
                    placement: &mut q1,
                    tokens: &t1,
                    start: 0,
                    next: None,
                    draft: &mut d1,
                    neural: false,
                },
            ];
            assert!(adapter
                .prefill_packed(&mut seqs_dup, &pool, &mut |_, _| Ok(Ok(())))
                .is_err());

            // 3. Outer device error does NOT advance placement.len!
            let mut r0 = alloc_placement(&mut pool, 4, 2)?;
            let mut r1 = alloc_placement(&mut pool, 5, 2)?;
            adapter.execution.borrow_mut().fail_on_attention = Some((1, 0));
            let mut seqs_fail = [
                common::PrefillSeq {
                    placement: &mut r0,
                    tokens: &t0,
                    start: 0,
                    next: None,
                    draft: &mut d0,
                    neural: false,
                },
                common::PrefillSeq {
                    placement: &mut r1,
                    tokens: &t1,
                    start: 0,
                    next: None,
                    draft: &mut d1,
                    neural: false,
                },
            ];
            assert!(adapter
                .prefill_packed(&mut seqs_fail, &pool, &mut |_, _| Ok(Ok(())))
                .is_err());
            assert_eq!((r0.len, r1.len), (0, 0));
            Ok(())
        })
    }

    use cuteafd_loader_io::media::{EncoderId, ImageGrid, ImageKey, PreparedImage, PreprocessId};
    use std::sync::Arc;

    fn image_with_key(byte: u8) -> Arc<PreparedImage> {
        // 4x4 patches with merge=2 -> 2x2 merged rows -> 2 * (2 + 1) = 6 span tokens
        // (`[IMG, IMG, IMG_BREAK, IMG, IMG, IMG_END]`).
        Arc::new(PreparedImage {
            key: ImageKey([byte; 32]),
            encoder: EncoderId([1; 32]),
            processor: PreprocessId([2; 32]),
            grid: ImageGrid { t: 1, h: 4, w: 4 },
            rgb8: Arc::from(vec![byte; 4 * 4 * 14 * 14 * 3]),
            pixels: cuteafd_core::media::ImagePixels::full(56, 56),
            tokens: 6,
        })
    }

    fn request_with_media(media: Vec<Arc<PreparedImage>>) -> NativeRequest {
        NativeRequest {
            ignore_eos: false,
            min_tokens: 0,
            prefill_timing: None,
            image_groups: Vec::new(),
            prefix_cache_source: Default::default(),
            finish_detail: Default::default(),
            literal_spans: Vec::new(),
            prompt: String::new(),
            constraint: None,
            images: Vec::new(),
            media,
            audio: Vec::new(),
            max_tokens: 16,
            sampling: cuteafd_core::TargetSamplingParams::default(),
            stop_token_ids: Vec::new(),
            events: tokio::sync::mpsc::unbounded_channel().0,
            usage: None,
            probe: None,
        }
    }

    #[test]
    fn prepare_prompt_expands_pixtral_spans_and_binds_exact_media_prefix_keys() -> Result<()> {
        let expander = MistralSpanExpander {
            image: 10,
            row_break: 12,
            end: 13,
            merge: 2,
            vocabulary: 262_144,
        };
        let raw_tokens = vec![1, 3, 10, 1234, 4];
        let (p_a, media_a, jobs_a) = prepare_prompt(
            request_with_media(vec![image_with_key(0xAA)]),
            raw_tokens.clone(),
            Some(&expander),
            262_144,
            3072,
            1024,
        )?;
        assert_eq!(p_a.tokens, vec![1, 3, 10, 10, 12, 10, 10, 13, 1234, 4]);
        assert_eq!(jobs_a.len(), 1);
        assert_eq!(jobs_a[0].tokens, 6);
        assert_eq!(jobs_a[0].hidden_width, 3072);
        assert_eq!(media_a.spans().len(), 1);
        assert_eq!((media_a.spans()[0].start, media_a.spans()[0].len), (2, 6));

        // Identical image + identical text produces identical prefix-cache keys.
        let (p_a2, _, _) = prepare_prompt(
            request_with_media(vec![image_with_key(0xAA)]),
            raw_tokens.clone(),
            Some(&expander),
            262_144,
            3072,
            1024,
        )?;
        assert_eq!(p_a.keys.tokens(), p_a2.keys.tokens());

        // Different image + identical text diverges at the image span, preventing false prefix reuse!
        let (p_b, _, _) = prepare_prompt(
            request_with_media(vec![image_with_key(0xBB)]),
            raw_tokens.clone(),
            Some(&expander),
            262_144,
            3072,
            1024,
        )?;
        assert_eq!(p_a.tokens, p_b.tokens);
        assert_eq!(&p_a.keys.tokens()[..2], &p_b.keys.tokens()[..2]);
        assert_ne!(p_a.keys.tokens()[2], p_b.keys.tokens()[2]);

        // Disabled vision refuses multimodal requests fail-closed while admitting text-only.
        assert!(prepare_prompt(
            request_with_media(vec![image_with_key(0xAA)]),
            raw_tokens,
            None,
            262_144,
            3072,
            1024,
        )
        .is_err());
        let (text_only, text_media, text_jobs) = prepare_prompt(
            request_with_media(vec![]),
            vec![1, 3, 1234, 4],
            None,
            262_144,
            3072,
            1024,
        )?;
        assert_eq!(text_only.tokens, vec![1, 3, 1234, 4]);
        assert!(text_media.spans().is_empty() && text_jobs.is_empty());
        Ok(())
    }

    #[test]
    fn verify_media_chunk_combines_multisequence_slices() -> Result<()> {
        use cuteafd_core::{MediaKey, MediaSpan};
        let hidden = 4;
        let key = MediaKey::Image(ImageKey([3u8; 32]));
        let mut m0 = RequestMedia::new(
            vec![MediaSpan {
                start: 1,
                len: 2,
                key,
            }],
            hidden,
            5,
        )?;
        let feat: Vec<u8> = (10u8..26).collect();
        let mut cache = EmbeddingCache::new(4096);
        let _reserved = cache.reserve(key, feat.len())?;
        cache.complete(key, Arc::from(feat.clone()))?;
        let lease = cache.get(key).context("completed media lease")?;
        m0.attach(lease)?;
        let slot_media = vec![Some(m0), None];

        let mut p0 = Placement {
            slot: 0,
            pages: vec![0],
            len: 0,
            media_spans: vec![],
        };
        let mut p1 = Placement {
            slot: 1,
            pages: vec![1],
            len: 0,
            media_spans: vec![],
        };
        let t0 = [1u32, 10, 10];
        let t1 = [9u32, 8];
        let chunk = verify_media_chunk(&[(&mut p0, &t0[..]), (&mut p1, &t1[..])], &slot_media)?;
        assert_eq!(chunk.indices, vec![1, 2]);
        assert_eq!(chunk.features, feat);
        Ok(())
    }

    #[test]
    fn prefix_point_plan_preserves_thinking_on_and_reuses_thinking_off_turns_and_context_load() -> Result<()> {
        use clap::Parser;
        use cuteafd_api::openai::chat::mistral::{MistralEncoding, MistralPromptOptions};
        use cuteafd_loader_io::LoadedTokenizer;
        use serde_json::{json, Value};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            prefix: PrefixArgs,
        }

        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader-io/src/tokenizer/tekken_v15_prefix.json"
        ))?;
        let base_specials = fixture["config"]["default_num_special_tokens"].as_u64().unwrap() as usize;
        let mut names: Vec<_> = (0..base_specials).map(|id| format!("<SPECIAL_{id}>")).collect();
        for (name, rank) in fixture["controls"].as_object().unwrap() {
            names[rank.as_u64().unwrap() as usize] = name.clone();
        }
        let specials: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(rank, name)| json!({"rank": rank, "token_str": name}))
            .collect();
        let vocab: Vec<_> = fixture["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(rank, bytes)| json!({"rank": rank, "token_bytes": bytes}))
            .collect();
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("tekken.json"),
            serde_json::to_vec(&json!({
                "config": fixture["config"],
                "model_settings_builder": fixture["model_settings_builder"],
                "special_tokens": specials,
                "vocab": vocab
            }))?,
        )?;
        let encoding = MistralEncoding::from_snapshot(dir.path())?;
        let tokenizer = LoadedTokenizer::from_snapshot(dir.path())?;
        let starts = crate::shared::prefix::MessageStarts::load(
            dir.path(),
            &MESSAGE_STARTS,
            Some(crate::shared::prefix::MISTRAL_USER),
            true,
        )?
        .with_unstable_tail(dir.path(), &crate::shared::prefix::MISTRAL_THINK_OFF_TAIL)?;
        let baseline_starts = crate::shared::prefix::MessageStarts::load(
            dir.path(),
            &MESSAGE_STARTS,
            Some(crate::shared::prefix::MISTRAL_USER),
            true,
        )?;
        let prefix = Cli::parse_from(["serve"]).prefix;
        let opts = MistralPromptOptions {
            tool_names: vec![],
            response_format: None,
        };

        let encode = |body: Value| -> Result<Vec<u32>> {
            let prompt = encoding.render(&body, &opts).map_err(anyhow::Error::msg)?;
            tokenizer.encode_ids(&prompt)
        };

        // Long system text (> SHARED_START_MIN_TOKENS = 1024) mirrors real serving and context_load.
        let system = "Reference note for prefix reuse. ".repeat(60);

        // 1. Thinking-on prompts (single-turn and multi-turn) keep identical chunks and points.
        for body in [
            json!({
                "messages": [
                    {"role": "system", "content": &system},
                    {"role": "user", "content": "Explain prefix caching briefly."}
                ],
                "reasoning_effort": "low"
            }),
            json!({
                "messages": [
                    {"role": "system", "content": &system},
                    {"role": "user", "content": "Explain prefix caching briefly."},
                    {"role": "assistant", "reasoning_content": "Recall exact frontiers.", "content": "Exact frontiers."},
                    {"role": "user", "content": "And multi-turn?"}
                ],
                "reasoning_effort": "low"
            }),
        ] {
            let tokens = encode(body)?;
            assert!(
                !tokens.ends_with(&[34, 35]),
                "thinking-on prompt must not end with [THINK][/THINK]"
            );
            assert_eq!(
                prefix.plan(&starts, &tokens, 0, |_| 1024, Some(0), &[]),
                prefix.plan(&baseline_starts, &tokens, 0, |_| 1024, Some(0), &[]),
            );
        }

        // 2. Thinking-off multi-turn: Turn 1 places a snapshot right behind [/INST] (len - 2),
        // which is an exact prefix of Turn 2 while Turn 1's prompt end (len) is not.
        let turn1 = encode(json!({
            "messages": [
                {"role": "system", "content": &system},
                {"role": "user", "content": "Read the reference notes. Reply with the single word OK."}
            ],
            "thinking": {"type": "disabled"}
        }))?;
        assert!(turn1.ends_with(&[4, 34, 35]));
        let turn1_plan = prefix.plan(&starts, &turn1, 0, |_| 1024, Some(0), &[]);
        let tail_cut = turn1.len() - 2;
        assert!(
            turn1_plan.points.iter().any(|&(chunk, point)| point == tail_cut && turn1_plan.chunks[chunk] == tail_cut),
            "expected snapshot right behind [/INST] at {tail_cut}, got {turn1_plan:?}"
        );
        let turn2 = encode(json!({
            "messages": [
                {"role": "system", "content": &system},
                {"role": "user", "content": "Read the reference notes. Reply with the single word OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "Now summarize the notes."}
            ],
            "thinking": {"type": "disabled"}
        }))?;
        assert!(!turn2.starts_with(&turn1), "history must not repeat empty [THINK][/THINK]");
        assert_eq!(
            &turn2[..tail_cut],
            &turn1[..tail_cut],
            "Turn 2 must share an exact token prefix up to Turn 1's [/INST] snapshot"
        );

        // 3. context_load retained prewarm vs follow-up waves: even with a multi-token assistant
        // reply, prewarm resumes at Turn 1's tail_cut and places a snapshot at the last [INST]
        // (right after assistant</s>) so every follow-up wave reuses 100% of [system, user, assistant].
        let long_reply = "Acknowledged the reference notes in detail. ".repeat(12);
        let prewarm = encode(json!({
            "messages": [
                {"role": "system", "content": &system},
                {"role": "user", "content": "Read the reference notes. Reply with the single word OK."},
                {"role": "assistant", "content": &long_reply},
                {"role": "user", "content": "OK"}
            ],
            "thinking": {"type": "disabled"}
        }))?;
        let followup = encode(json!({
            "messages": [
                {"role": "system", "content": &system},
                {"role": "user", "content": "Read the reference notes. Reply with the single word OK."},
                {"role": "assistant", "content": &long_reply},
                {"role": "user", "content": "Ignore the notes. Write a Python LRU cache."}
            ],
            "thinking": {"type": "disabled"}
        }))?;
        assert_eq!(&prewarm[..tail_cut], &turn1[..tail_cut]);
        let prewarm_plan = prefix.plan(&starts, &prewarm, tail_cut, |_| 1024, Some(0), &[]);
        let last_inst = prewarm.iter().rposition(|&id| id == 3).context("missing last [INST]")?;
        assert!(last_inst > tail_cut, "assistant reply should advance last [INST] past {tail_cut}");
        assert!(
            prewarm_plan
                .points
                .iter()
                .any(|&(chunk, point)| point == last_inst && prewarm_plan.chunks[chunk] == last_inst),
            "expected prewarm snapshot at last [INST] ({last_inst}), got {prewarm_plan:?}"
        );
        assert!(
            prewarm_plan
                .points
                .iter()
                .any(|&(chunk, point)| point == prewarm.len() - 2 && prewarm_plan.chunks[chunk] == prewarm.len() - 2),
            "expected prewarm snapshot at tail_cut ({}), got {prewarm_plan:?}",
            prewarm.len() - 2
        );
        assert_eq!(
            &followup[..last_inst],
            &prewarm[..last_inst],
            "follow-up wave must share exact token prefix up to prewarm's last [INST] snapshot"
        );
        assert!(!followup.starts_with(&prewarm[..prewarm.len() - 2]));
        Ok(())
    }
}
