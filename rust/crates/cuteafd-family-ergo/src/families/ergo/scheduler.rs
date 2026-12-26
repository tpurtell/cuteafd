//! Family adapter over the common request scheduler, one lane, and the
//! admitted depth-three prefill pipeline. Native rank owners supply execution
//! hooks; the scheduler never chooses placements or duplicates request logic.
pub use super::prefix::Placement;
use super::{
    draft::{Drafter, TapPlane, draft_batch},
    prefix::{ErgoPrefix, RankCache},
};
use crate::shared::{
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit},
    prefix::{HostCopyEngine, PrefixArgs, Reader},
    probe,
    qwen::{Encoder, scheduler as common},
    speculation::{
        dflash::{ContextRow, DraftSeq, TargetHead},
        target::HiddenTap,
    },
    token_io::{DeviceLogits, SelectPlacement, TokenSelector},
};
use anyhow::{Context, Result, ensure};
use cuteafd_api::openai::{
    ModelEncoding, ModelProfile, NativeRequest,
    chat::ergo::{ErgoEncoding, TURN},
};
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaAdmission, MediaKeys, RequestMedia},
    prefix::{PrefixCache, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ergo::{families::ergo::ErgoConfig, families::ergo::cache::SWA_RING_STEP, families::ergo::lane::MAX_DECODE_ROWS};
use std::{
    cell::RefCell,
    ffi::c_void,
    ops::Range,
    path::Path,
    rc::Rc,
    sync::{Arc, Mutex},
};

/// The native executor owns rank-local weights, buffers, stream fences, the
/// peer exchange and graph banks. Each hook must enqueue a real operation on
/// those owners, without host wait inside a prefill unit. `verify` joins the
/// ranks before returning a selectable head; `complete` is the shared cache
/// observation boundary, not a per-layer or per-capture snapshot.
///
/// No alternate serving scheduler is admitted. This seam makes the shared
/// scheduler callable over both official MXFP4 and EXL3-MC rank execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    Decode,
    Verify,
    Score,
}
impl VerifyMode {
    pub fn source_kind(self) -> cuteafd_transport::ExpertV2SourceKind {
        use cuteafd_transport::ExpertV2SourceKind::*;
        match self {
            // Scored decode steps take the wire, format and kernels of live decode (#838).
            Self::Decode | Self::Score => Decode,
            Self::Verify => MtpVerify,
        }
    }
    pub fn eager(self) -> bool {
        self == Self::Score
    }
}
pub trait Execution<'a> {
    type Ticket;
    fn library(&self) -> &'a NativeLibrary;
    fn require_live(&self) -> Result<()>;
    fn shutdown(&mut self) -> Result<()>;
    fn cancel(&mut self, p: &Placement) -> Result<()>;
    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()>;
    fn route(&self, layer: usize) -> FfnRoute;
    fn verify_bucket_rows(&self, rows: usize) -> usize;
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize>;
    fn coverage(&self) -> Option<std::rc::Rc<crate::shared::decode_graph::census::LaunchCoverage>>;
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32], end: usize) -> Result<()>;
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()>;
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()>;
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Self::Ticket>;
    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()>;
    fn end_unit(&mut self, unit: &Unit) -> Result<()>;
    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits>;
    fn commit_unit(&mut self, unit: &Unit) -> Result<()>;
    fn packed_limits(&self) -> Limits;
    fn prefill_packed(
        &mut self,
        sequences: &mut [common::PrefillSeq<'_, Placement, DraftState>],
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>>;
    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        mode: VerifyMode,
    ) -> Result<DeviceLogits>;
    /// Verify writes future rows into admitted rollback storage. The committed
    /// frontier advances only after the shared LaneCommit accepts kept rows.
    fn accept(&mut self, verified: &[common::Verified<'_, Placement, DraftState, ()>]) -> Result<()>;
    fn complete(&mut self) -> Result<()>;
    /// The `LayerExit` taps `plane`'s last pass wrote, on the drafter's stream.
    fn draft_taps(&self, plane: TapPlane) -> Result<Vec<HiddenTap>>;
    /// Embed draft input `ids` into BF16 rows `dst` on the drafter's `stream`.
    fn draft_input(&self, ids: &[u32], dst: cuteafd_ffi::CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()>;
    /// Ergo's own vocabulary head over BF16 draft rows, in admitted head spans.
    fn draft_head(&self, hidden: *const c_void, logits: *mut f32, rows: usize, stream: *mut c_void) -> Result<()>;
}
/// A request's draft continuation: the next anchor and the confidence head's
/// scores of its current proposal. Without a drafter the anchor stays unset.
#[derive(Default)]
pub struct DraftState {
    anchor: Option<u32>,
    confidence: Vec<f32>,
}
impl common::DraftState for DraftState {
    fn pending_rows(&self) -> usize {
        usize::from(self.anchor.is_some())
    }
    fn close(&mut self, token: u32) {
        self.anchor = Some(token);
    }
    /// A restored frontier has no continuation until its next prefill or step.
    fn restored(&mut self, _: usize) {
        self.anchor = None;
        self.confidence.clear();
    }
}

/// Committed rows `[0, n)` of each verified sequence, `n` its kept count:
/// rejected rows' taps are dropped.
fn kept_rows(verified: &[common::Verified<'_, Placement, DraftState, ()>]) -> Vec<ContextRow> {
    verified
        .iter()
        .flat_map(|v| {
            let kept = v.kept.map_or(0, |(n, _)| n);
            (0..kept).map(move |offset| ContextRow {
                tap_row: v.first_row + offset,
                slot: v.placement.slot,
                position: v.start + offset,
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub unit_rows: usize,
    pub waves: usize,
    pub context: usize,
    pub slots: usize,
    pub decode_rows: usize,
    pub host_prefix_bytes: u64,
}
impl Shape {
    fn validate(self) -> Result<()> {
        ensure!(
            self.unit_rows > 0
                && self.unit_rows <= 4096
                && (1..=3).contains(&self.waves)
                && self.context > 0
                && (1..=64).contains(&self.slots)
                && (self.slots..=MAX_DECODE_ROWS).contains(&self.decode_rows),
            "Ergo runtime shape differs from admitted lane/head capacities"
        );
        Ok(())
    }
    fn units(self, bms: bool, start: usize, rows: usize, layers: usize) -> Result<Vec<Unit>> {
        // A resumed page owns its slot through its layer's seal and reader.
        // Only the aligned remainder may reuse that slot for the final page.
        crate::shared::bms_seal::call_units(bms, start, rows, self.unit_rows, self.waves, layers)
    }
}

fn validate_append(pool: &RefPagePool, p: &Placement, rows: usize) -> Result<()> {
    ensure!(
        !pool.is_parity() && pool.page_rows() == 64,
        "Ergo expects the shared uniform 64-row page pool"
    );
    let end = p
        .len
        .checked_add(rows)
        .context("Ergo append frontier overflow")?;
    let count = end.div_ceil(64);
    ensure!(
        count <= p.pages.len(),
        "Ergo placement lacks admitted pages"
    );
    let limit = pool.capacity() + pool.reserved();
    let mut unique = std::collections::HashSet::new();
    for (i, &id) in p.pages[..count].iter().enumerate() {
        ensure!(
            (id as usize) >= pool.reserved() && (id as usize) < limit && unique.insert(id),
            "Ergo page ID outside live uniform pool or aliased"
        );
        let refs = pool.refs(id);
        ensure!(
            refs > 0 && (i < p.len / 64 || refs == 1),
            "Ergo append lacks exclusive COW page at logical index {i}"
        );
    }
    Ok(())
}

fn validate_packed_sequences(
    sequences: &[common::PrefillSeq<'_, Placement, DraftState>],
    pool: &RefPagePool,
    slots: usize,
    limits: &Limits,
    drafted: bool,
) -> Result<Vec<prefill_packing::Segment>> {
    ensure!(
        !sequences.is_empty() && sequences.len() <= slots,
        "Ergo packed submission exceeds admitted slots"
    );
    let mut unique_slots = std::collections::BTreeSet::new();
    let mut chunks = Vec::with_capacity(sequences.len());
    for s in sequences {
        ensure!(
            (drafted || !s.neural) && s.start == s.placement.len,
            "Ergo packed submission frontier or neural state invalid"
        );
        ensure!(
            s.placement.slot < slots && unique_slots.insert(s.placement.slot),
            "Ergo packed members alias or exceed a request state slot"
        );
        validate_append(pool, s.placement, s.tokens.len())?;
        chunks.push((s.start, s.tokens.len()));
    }
    prefill_packing::plan(&chunks, limits)
}

enum PrefillSink<'s> {
    Last,
    Scoring(probe::ScoringRows<'s>),
    Slices(&'s mut dyn FnMut(usize, DeviceLogits) -> Result<()>),
}

struct Hooks<'a, 'e, 'p, 's, E: Execution<'a>> {
    execution: &'e mut E,
    drafter: Option<&'p (dyn Drafter + 'a)>,
    placement: &'p Placement,
    tokens: &'p [u32],
    logit_rows: usize,
    head_rows: usize,
    sink: PrefillSink<'s>,
    logits: Option<DeviceLogits>,
    library: &'a NativeLibrary,
}
impl<'a, E: Execution<'a>> PrefillHooks for Hooks<'a, '_, '_, '_, E> {
    type Ticket = E::Ticket;
    fn route(&self, layer: usize) -> FfnRoute {
        self.execution.route(layer)
    }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        self.execution
            .begin_prefill_unit(unit, self.placement, &self.tokens[unit.rows.clone()],
                self.placement.len.checked_add(self.tokens.len()).context("Ergo prefill end overflow")?)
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
        // The unit's taps follow its last tapped layer on the drafter's stream;
        // its wave's next unit is enqueued after this append (stream order).
        if let Some(drafter) = self.drafter {
            let taps = self.execution.draft_taps(TapPlane::Prefill(unit.slot))?;
            let start = self.placement.len + unit.rows.start;
            let rows: Vec<_> = (0..unit.rows.len())
                .map(|tap_row| ContextRow {
                    tap_row,
                    slot: self.placement.slot,
                    position: start + tap_row,
                })
                .collect();
            drafter.append(&taps, &rows)?;
        }
        // Score the requested suffix (not all context rows) while this unit's
        // hidden span is still live. The native head handles at most `decode_rows` rows.
        let first = (self.tokens.len() - self.logit_rows).max(unit.rows.start);
        let end = unit.rows.end;
        if first >= end {
            return Ok(());
        }
        match &mut self.sink {
            PrefillSink::Scoring(scoring) => {
                for at in (first..end).step_by(self.head_rows) {
                    let tail = (at + self.head_rows).min(end);
                    let logits = self
                        .execution
                        .head(unit, at - unit.rows.start..tail - unit.rows.start)?;
                    ensure!(logits.rows == tail - at, "Ergo scored head extent differs");
                    scoring.record(
                        self.library,
                        at - (self.tokens.len() - self.logit_rows),
                        &logits,
                    )?;
                }
            }
            PrefillSink::Slices(on_slice) => {
                for at in (first..end).step_by(self.head_rows) {
                    let tail = (at + self.head_rows).min(end);
                    let logits = self
                        .execution
                        .head(unit, at - unit.rows.start..tail - unit.rows.start)?;
                    ensure!(logits.rows == tail - at, "Ergo scored head extent differs");
                    on_slice(at, logits)?;
                }
            }
            PrefillSink::Last => {
                ensure!(
                    end - first == 1 && self.logits.is_none(),
                    "Ergo ordinary prefill produces exactly one terminal row"
                );
                self.logits = Some(
                    self.execution
                        .head(unit, first - unit.rows.start..end - unit.rows.start)?,
                );
            }
        }
        Ok(())
    }
    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        self.execution.commit_unit(unit)
    }
}

/// Ergo attests no coordinator or Spark expert packed-route cap, so `exact`
/// takes the shared fail-closed cap of zero rows: the common scheduler forms
/// singleton groups and each request prefills alone through `prefill_device`
/// and its own depth-three units, the path it takes at C1. `unrestricted`
/// keeps the admitted unit as the pack cap.
fn exact_packed_cap(mode: PackingMode) -> Option<usize> {
    (mode == PackingMode::Exact).then_some(0)
}

pub struct Adapter<'r, 'a, E: Execution<'a>> {
    /// Dropped before the execution: the drafter drains on the head rank's stream.
    drafter: Option<Rc<dyn Drafter + 'a>>,
    prefix_drafter: Option<super::prefix::PrefixDrafter<'a>>,
    cfg: &'r ErgoConfig,
    caches: &'r [RankCache<'a>],
    readers: Vec<Vec<Reader>>,
    execution: RefCell<E>,
    /// Copied out of the execution at construction. Shared-scheduler callbacks
    /// run inside `submit` while it holds `execution` mutably (a packed
    /// prefill's per-member `on_logits` reads head rows through `library()`),
    /// so `library()` must never borrow `execution`.
    library: &'a NativeLibrary,
    shape: Shape,
    packing: PackingMode,
    profile: RefCell<[f64; 2]>,
}
impl<'r, 'a, E: Execution<'a>> Adapter<'r, 'a, E> {
    pub fn new(
        cfg: &'r ErgoConfig,
        caches: &'r [RankCache<'a>],
        readers: Vec<Vec<Reader>>,
        execution: E,
        shape: Shape,
        packing: PackingMode,
        drafter: Option<(Rc<dyn Drafter + 'a>, super::prefix::PrefixDrafter<'a>)>,
    ) -> Result<Self> {
        shape.validate()?;
        let (drafter, prefix_drafter) = drafter.unzip();
        ensure!(
            (1..=2).contains(&caches.len()) && readers.len() == caches.len(),
            "Ergo adapter rank/stream owner geometry"
        );
        prefill_packing::log_mode(
            packing,
            exact_packed_cap(packing).unwrap_or(shape.unit_rows),
        );
        Ok(Self {
            drafter,
            prefix_drafter,
            cfg,
            caches,
            readers,
            library: execution.library(),
            execution: RefCell::new(execution),
            shape,
            packing,
            profile: RefCell::new([0.; 2]),
        })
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
        logit_rows: usize,
        scoring: Option<probe::ScoringRows<'_>>,
    ) -> Result<Option<DeviceLogits>> {
        let sink = scoring.map_or(PrefillSink::Last, PrefillSink::Scoring);
        self.prefill_with(p, tokens, logit_rows, sink)
    }
    pub(super) fn prefill_slices(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        pool: &RefPagePool,
        on_slice: &mut dyn FnMut(usize, DeviceLogits) -> Result<()>,
    ) -> Result<()> {
        validate_append(pool, p, tokens.len())?;
        let _ = self.prefill_with(p, tokens, logit_rows, PrefillSink::Slices(on_slice))?;
        Ok(())
    }
    fn prefill_with<'s>(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        sink: PrefillSink<'s>,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            logit_rows <= tokens.len()
                && (!matches!(sink, PrefillSink::Last) || logit_rows <= 1),
            "Ergo prefill logit extent"
        );
        let end = p
            .len
            .checked_add(tokens.len())
            .context("Ergo prefill frontier overflow")?;
        ensure!(
            end <= self.shape.context && end.div_ceil(64) <= p.pages.len(),
            "Ergo prefill outside allocated pages/context"
        );
        if tokens.is_empty() {
            return Ok(None);
        }
        let units = self.shape.units(common::Backend::bms_pages(self), p.len, tokens.len(), self.cfg.layers)?;
        let logits = self.submit(|execution| {
            let mut hooks = Hooks {
                execution,
                drafter: self.drafter.as_deref(),
                placement: p,
                tokens,
                logit_rows,
                head_rows: self.shape.decode_rows,
                sink,
                logits: None,
                library: self.library,
            };
            prefill_pipeline::run_prefill_units(&mut hooks, &units, self.shape.waves)?;
            let logits = hooks.logits.take();
            drop(hooks);
            execution.complete()?;
            Ok(logits)
        })?;
        p.len = end;
        Ok(logits)
    }
    pub(super) fn verify_step(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        eager: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        for (p, t) in s.iter() {
            validate_append(pool, p, t.len())?;
        }
        self.verify(s, false, eager)
    }
    fn verify(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        eager: bool,
    ) -> Result<Option<DeviceLogits>> {
        if sequences.is_empty() {
            return Ok(None);
        }
        let total = sequences
            .iter()
            .try_fold(0usize, |sum, (_, t)| sum.checked_add(t.len()))
            .context("Ergo verify rows overflow")?;
        ensure!(
            (1..=self.shape.decode_rows).contains(&total),
            "Ergo verify exceeds admission"
        );
        for (p, tokens) in sequences.iter() {
            let end = p
                .len
                .checked_add(tokens.len())
                .context("Ergo verify frontier overflow")?;
            ensure!(
                !tokens.is_empty()
                    && tokens.len() <= SWA_RING_STEP as usize
                    && end <= self.shape.context
                    && end.div_ceil(64) <= p.pages.len(),
                "Ergo verify exceeds sequence rollback/pages/context"
            );
        }
        // An eager append commits every row with no accept after it.
        let mut committed = Vec::new();
        if eager && self.drafter.is_some() {
            for (p, tokens) in sequences.iter() {
                let first = committed.len();
                committed.extend((0..tokens.len()).map(|offset| ContextRow {
                    tap_row: first + offset,
                    slot: p.slot,
                    position: p.len + offset,
                }));
            }
        }
        let logits = self.submit(|e| {
            let mode = if eager {
                VerifyMode::Score
            } else if speculative {
                VerifyMode::Verify
            } else {
                VerifyMode::Decode
            };
            let out = e.verify(sequences, mode)?;
            ensure!(out.rows == total, "Ergo verify head row count differs");
            if !speculative {
                e.complete()?;
            }
            if let Some(drafter) = self.drafter.as_deref().filter(|_| !committed.is_empty()) {
                drafter.append(&e.draft_taps(TapPlane::Decode)?, &committed)?;
            }
            Ok(out)
        })?;
        if !speculative {
            for (p, tokens) in sequences.iter_mut() {
                p.len += tokens.len();
            }
        }
        Ok(Some(logits))
    }
}
impl<'r, 'a, E: Execution<'a>> Adapter<'r, 'a, E> {
    /// The serving drafter (`ergo-golden --draft-oracle` drives it directly).
    pub(super) fn drafter(&self) -> Option<&(dyn Drafter + 'a)> {
        self.drafter.as_deref()
    }

    /// One draft step of at most the admitted draft batch over Ergo's
    /// embedding input and its own vocabulary head.
    pub(super) fn draft_once(&self, drafter: &(dyn Drafter + 'a), rows: &[DraftSeq])
        -> Result<Vec<crate::shared::speculation::dflash::Draft>> {
        ensure!(rows.len() <= draft_batch(self.shape.slots), "Ergo draft step of {} sequences exceeds the admitted \
            draft batch {}", rows.len(), draft_batch(self.shape.slots));
        self.submit(|e| {
            let e = &*e;
            drafter.draft(
                rows,
                &|ids, dst, stream| e.draft_input(ids, dst, stream),
                TargetHead::Launch(Box::new(|hidden, logits, rows, stream| {
                    e.draft_head(hidden, logits, rows, stream)
                })),
            )
        })
    }

    /// Draft steps chunked at the admitted draft batch `min(CONCURRENCY, 16)`,
    /// each over Ergo's embedding input and its own vocabulary head.
    fn draft_steps(
        &self,
        sequences: &mut [common::DraftSeq<'_, Placement, DraftState>],
        timing: &mut common::DraftTiming,
    ) -> Result<Vec<Vec<u32>>> {
        let drafter = self.drafter.as_deref().context("Ergo serves no drafter")?;
        let mut proposed = vec![Vec::new(); sequences.len()];
        for sequence in sequences.iter_mut() {
            sequence.seq.confidence.clear();
        }
        let selected: Vec<(usize, usize)> = sequences
            .iter()
            .enumerate()
            .filter(|(_, s)| s.depth > 0)
            .map(|(index, s)| (index, s.depth))
            .collect();
        if selected.is_empty() {
            return Ok(proposed);
        }
        let started = std::time::Instant::now();
        for chunk in selected.chunks(draft_batch(self.shape.slots)) {
            let rows = chunk
                .iter()
                .map(|&(index, _)| {
                    let s = &sequences[index];
                    Ok(DraftSeq {
                        slot: s.placement.slot,
                        anchor: s.seq.anchor.context("Ergo draft has no anchor")?,
                        position: s.placement.len,
                        valid_from: 0,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let drafts = self.draft_once(drafter, &rows)?;
            ensure!(drafts.len() == chunk.len(), "Ergo draft step returned {} of {} sequences",
                drafts.len(), chunk.len());
            for (&(index, depth), draft) in chunk.iter().zip(drafts) {
                proposed[index] = draft.tokens.into_iter().take(depth).collect();
                sequences[index].seq.confidence = draft.confidence;
            }
        }
        timing.steps += 1;
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(proposed)
    }
}
impl<'r, 'a, E: Execution<'a>> common::Backend<'a> for Adapter<'r, 'a, E> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = ErgoPrefix<'r, 'a>;
    fn geometry(&self) -> common::Geometry {
        common::Geometry {
            family: "ergo",
            vocab_size: self.cfg.vocab_size,
            max_context: self.shape.context,
            slots: self.shape.slots,
            prefill_rows: self.shape.unit_rows * self.shape.waves,
            decode_rows: self.shape.decode_rows,
        }
    }
    // The common scheduler also needs page boundaries for packed admission
    // and eager appends. Mounted owns the seals on its rank stream.
    fn bms_pages(&self) -> bool {
        self.caches.first().is_some_and(RankCache::bms_pages)
    }
    fn scoring_verify_capacity(&self) -> usize {
        self.shape.decode_rows.min(SWA_RING_STEP as usize)
    }
    fn max_verify_rows_per_sequence(&self) -> Option<usize> {
        Some(SWA_RING_STEP as usize)
    }
    fn message_starts(&self) -> &[&str] {
        &[TURN]
    }
    fn user_header(&self) -> Option<(&str, &str)> {
        Some(crate::shared::prefix::ERGO_USER)
    }
    fn library(&self) -> &'a NativeLibrary {
        self.library
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn selector_ready(&self, s: &mut TokenSelector<'a>) -> Result<()> {
        self.submit(|e| e.selector_ready(s))
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        lanes: usize,
    ) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ErgoPrefix::create_cache(
            self.cfg,
            self.caches,
            self.readers.clone(),
            args,
            lanes,
            self.shape.context,
            self.shape.host_prefix_bytes,
            self.prefix_drafter.clone(),
        )
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(common::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(
            job.media.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
            "Ergo accepts text only"
        );
        let keys = MediaKeys::new(&tokens, u32::try_from(self.cfg.vocab_size)?, &[])?;
        let media = RequestMedia::new(vec![], self.cfg.hidden, tokens.len())?;
        Ok((common::Prompt { job, tokens, keys }, media, vec![]))
    }
    fn probe_features(
        &self,
        prompt: &common::Prompt,
        _: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        ensure!(
            prompt
                .job
                .probe
                .as_ref()
                .is_none_or(|p| !p.spec.feature_scoring()),
            "Ergo does not have a media feature scorer"
        );
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, media: &RequestMedia) -> Result<()> {
        ensure!(
            media.spans().is_empty(),
            "Ergo text coordinates cannot contain media"
        );
        Ok(())
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement {
            slot: slot as usize,
            pages,
            len: 0,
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
            media.spans().is_empty() && p.len == resume && resume <= tokens.len(),
            "Ergo prefix bind frontier/media mismatch"
        );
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
        self.prefill(p, tokens, rows, None)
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
                rows,
                Some(probe::ScoringRows {
                    consumer: probe,
                    position,
                }),
            )?;
            Ok(Some(probe::ScoreLogits::Recorded))
        } else {
            Ok(self
                .prefill(p, tokens, rows, None)?
                .map(probe::ScoreLogits::Device))
        }
    }
    fn packed_limits(&self) -> Option<Limits> {
        Some(self.execution.borrow().packed_limits())
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(exact_packed_cap(self.packing))
    }
    fn prefill_packed(
        &self,
        sequences: &mut [common::PrefillSeq<'_, Self::Placement, Self::Draft>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        // The capped limits: under `exact` every pack refuses here (fail closed).
        let limits = self
            .checked_packed_limits()?
            .context("Ergo packed limits missing")?;
        let segments = validate_packed_sequences(
            sequences,
            pool,
            self.shape.slots,
            &limits,
            self.drafter.is_some(),
        )?;
        let outcomes = self.submit(|e| {
            let outcomes = e.prefill_packed(sequences, on_logits)?;
            if let Some(drafter) = self.drafter.as_deref() {
                // Each member's own rows and positions, from its packed segment.
                let rows: Vec<_> = sequences
                    .iter()
                    .zip(&segments)
                    .flat_map(|(s, segment)| {
                        (0..segment.rows).map(move |offset| ContextRow {
                            tap_row: segment.first + offset,
                            slot: s.placement.slot,
                            position: s.start + offset,
                        })
                    })
                    .collect();
                drafter.append(&e.draft_taps(TapPlane::Prefill(0))?, &rows)?;
            }
            Ok(outcomes)
        })?;
        for s in sequences.iter_mut().filter(|s| s.neural) {
            s.draft.anchor = s.next;
        }
        Ok(outcomes)
    }
    fn verify_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        spec: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        for (p, t) in s.iter() {
            validate_append(pool, p, t.len())?;
        }
        self.verify(s, spec, false)
    }
    fn score_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        for (p, t) in s.iter() {
            validate_append(pool, p, t.len())?;
        }
        self.verify(s, false, true)
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        self.execution.borrow().verify_bucket_rows(rows)
    }
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize> {
        self.execution.borrow().verify_explore_bucket(rows)
    }
    fn verify_attention_trace(
        &self,
        contexts: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_owned();
        crate::shared::speculation_trace::Deferred::new(
            move || serde_json::json!({"kind":"ergo_gqa_swa512_full","rows":rows,"contexts":contexts}),
        )
    }
    fn restore_draft(
        &self,
        p: &Placement,
        frontier: usize,
        _: &[u32],
        draft: &mut DraftState,
    ) -> Result<()> {
        ensure!(p.len == frontier, "Ergo draft restore frontier differs from the placement");
        common::DraftState::restored(draft, frontier);
        Ok(())
    }
    fn prefill_draft(
        &self,
        _: &Placement,
        _: usize,
        _: &[u32],
        next: Option<u32>,
        draft: &mut DraftState,
    ) -> Result<()> {
        ensure!(self.drafter.is_some(), "Ergo serves no drafter");
        draft.anchor = next;
        Ok(())
    }
    fn draft(
        &self,
        sequences: &mut [common::DraftSeq<'_, Placement, DraftState>],
        timing: &mut common::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        self.draft_steps(sequences, timing)
    }
    /// dSpark's trained confidence head (one sigmoid per drafted position).
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        if self.drafter.is_some() {
            cuteafd_core::HeadScore::Probability
        } else {
            cuteafd_core::HeadScore::None
        }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
        self.drafter.as_ref().map(|_| draft.confidence.as_slice())
    }
    fn accept(
        &self,
        verified: &mut [common::Verified<'_, Placement, DraftState, ()>],
        spec: bool,
    ) -> Result<()> {
        for v in verified.iter() {
            ensure!(
                v.kept.is_none_or(|(n, _)| n <= v.rows.len()),
                "Ergo keep extent differs from verify"
            );
        }
        // The kept rows reach the draft context first, then the rollback accept.
        if let Some(drafter) = self.drafter.as_deref() {
            let rows = kept_rows(verified);
            if !rows.is_empty() {
                self.submit(|e| drafter.append(&e.draft_taps(TapPlane::Decode)?, &rows))?;
            }
        }
        if spec {
            self.submit(|e| {
                e.accept(verified)?;
                e.complete()
            })?;
        }
        for v in verified.iter_mut() {
            v.placement.len = v.start + v.kept.map_or(0, |(n, _)| n);
            if self.drafter.is_some() {
                if let Some((_, token)) = v.kept {
                    v.seq.anchor = Some(token);
                }
            }
        }
        Ok(())
    }
    fn cancel(&self, p: &Placement) -> Result<()> {
        self.submit(|e| e.cancel(p))?;
        if let Some(drafter) = self.drafter.as_deref() {
            drafter.discard(p.slot)?;
        }
        Ok(())
    }
}

impl<'a, E: Execution<'a>> Drop for Adapter<'_, 'a, E> {
    fn drop(&mut self) {
        // SAFETY: the engine owns all live submissions. The terminal drain
        // is required before any cache/graph owner can be released.
        crate::shared::decode_graph::fatal_drain(
            self.execution.get_mut().shutdown(),
            "Ergo engine terminal teardown",
        );
    }
}

/// E3's exact installed tokenizer, shared API framing and tool/gateway policy.
/// No public serve command is installed until E4 runtime/device gates pass.
pub fn model_profile(
    snapshot: &Path,
    model: String,
) -> Result<(ModelProfile, Vec<u32>)> {
    let encoding = ModelEncoding::Ergo(Arc::new(ErgoEncoding::from_snapshot(snapshot)?));
    let eos = encoding.eos_token_ids();
    Ok((ModelProfile::new(model, encoding), eos))
}

/// Invoke the very same scheduler as the other hybrid families (`qwen::scheduler::schedule`).
/// It owns the LaneSet, output constraints, prefix store, joined first-request sample, and on
/// paired TP2 launches (`--split-device`) attaches to `gpu_turn::process_paired_turn()` via
/// `SchedulerMedia` (offering at complete-submission boundaries and releasing while idle).
#[allow(clippy::too_many_arguments)]
pub fn schedule<'a, E: Execution<'a>>(
    adapter: &Adapter<'_, 'a, E>,
    snapshot: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    max_sequences: usize,
    eos: Vec<u32>,
    prefix: &PrefixArgs,
    draft_length: crate::shared::draft::length::DraftLength,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: SelectPlacement,
    gpu_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let coverage = adapter.execution.borrow().coverage();
    let _coverage_session = coverage.as_deref().map(|coverage| coverage.session());
    let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, max_sequences);
    common::schedule(
        adapter,
        snapshot,
        receive,
        stats,
        max_sequences,
        match adapter.drafter.as_deref() {
            Some(drafter) => common::Drafts::Neural { depth: drafter.depth() },
            None => common::Drafts::None,
        },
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
    #[test]
    fn verify_mode_is_phase_static_and_scoring_eager() {
        use cuteafd_transport::ExpertV2SourceKind::*;
        assert_eq!(VerifyMode::Decode.source_kind(), Decode);
        assert_eq!(VerifyMode::Verify.source_kind(), MtpVerify);
        assert_eq!(VerifyMode::Score.source_kind(), Decode);
        assert!(VerifyMode::Score.eager());
        assert!(!VerifyMode::Decode.eager() && !VerifyMode::Verify.eager());
    }
    #[test]
    fn append_refuses_shared_touched_page_and_accepts_cow_tail() -> Result<()> {
        let mut pool = RefPagePool::new(16, 64);
        let pages = pool.alloc(3)?;
        let mut p = Placement {
            slot: 0,
            pages: pages.clone(),
            len: 80,
        };
        pool.share(&pages[..2]);
        assert!(validate_append(&pool, &p, 5).is_err());
        let replacement = pool.alloc(1)?[0];
        p.pages[1] = replacement;
        validate_append(&pool, &p, 53)?;
        p.pages[2] = p.pages[1];
        assert!(validate_append(&pool, &p, 53).is_err());
        Ok(())
    }
    #[test]
    fn depth_three_admitted_units_cover_prompt_without_alias() -> Result<()> {
        let shape = Shape {
            unit_rows: 2752,
            waves: 3,
            context: 1 << 20,
            slots: 16,
            decode_rows: 64,
            host_prefix_bytes: 0,
        };
        shape.validate()?;
        let units = shape.units(false, 0, 8257, 64)?;
        assert_eq!(
            units.iter().map(|u| u.rows.len()).collect::<Vec<_>>(),
            [2752, 2752, 2752, 1]
        );
        assert_eq!(
            units.iter().map(|u| u.slot).collect::<Vec<_>>(),
            [0, 1, 2, 0]
        );
        assert_eq!(units[3].rows.end, 8257);
        assert!(units.iter().all(|u| u.layers == (0..64)));
        Ok(())
    }

    #[test]
    fn bms_units_finish_a_resumed_page_before_reusing_its_slot() -> Result<()> {
        let shape = Shape { unit_rows: 128, waves: 3, context: 1024, slots: 4, decode_rows: 64, host_prefix_bytes: 0 };
        let units = shape.units(true, 63, 385, 8)?;
        assert_eq!(units.iter().map(|u| (u.slot, u.rows.clone())).collect::<Vec<_>>(),
            [(0, 0..1), (1, 1..129), (2, 129..257), (0, 257..385)]);
        for unit in units {
            let span = 63 + unit.rows.start..63 + unit.rows.end;
            let seals = cuteafd_core::prefill_seals(span.clone(), 448)?;
            assert_eq!(seals.after, (unit.index == 3).then_some(6));
            for pos in span.clone() {
                assert_eq!(cuteafd_core::prefill_stages(pos, &span, 448), pos == 63 || pos >= 384);
            }
        }
        assert_eq!(shape.units(false, 63, 65, 8)?[0].rows, 0..65);
        Ok(())
    }

    #[test]
    fn packed_prefill_validation_enforces_slots_frontiers_cow_and_row_cap() -> Result<()> {
        let mut pool = RefPagePool::new(32, 64);
        let pages_a = pool.alloc(3)?;
        let pages_b = pool.alloc(3)?;
        let p_a = Placement {
            slot: 0,
            pages: pages_a,
            len: 64,
        };
        let p_b = Placement {
            slot: 1,
            pages: pages_b,
            len: 10,
        };
        let limits = Limits {
            rows: 128,
            chunk_rows: 128,
            max_context: 1024,
            taps: None,
        };
        let mut d0 = DraftState::default();
        let mut d1 = DraftState::default();
        let t_a = vec![1u32; 40];
        let t_b = vec![2u32; 50];
        let mut seqs = [
            common::PrefillSeq {
                placement: &mut p_a.clone(),
                tokens: &t_a,
                start: 64,
                next: Some(9),
                draft: &mut d0,
                neural: false,
            },
            common::PrefillSeq {
                placement: &mut p_b.clone(),
                tokens: &t_b,
                start: 10,
                next: None,
                draft: &mut d1,
                neural: false,
            },
        ];
        let segs = validate_packed_sequences(&seqs, &pool, 4, &limits, false)?;
        assert_eq!(segs.len(), 2);
        assert_eq!((segs[0].first, segs[0].rows), (0, 40));
        assert_eq!((segs[1].first, segs[1].rows), (40, 50));

        // Reject empty, aliased slots, frontier mismatch, neural drafter, or exceeded row budget.
        assert!(validate_packed_sequences(&[], &pool, 4, &limits, false).is_err());
        seqs[1].placement.slot = 0;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits, false).is_err());
        seqs[1].placement.slot = 1;
        seqs[1].start = 11;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits, false).is_err());
        seqs[1].start = 10;
        seqs[1].neural = true;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits, false).is_err());
        // A drafted launch packs neural members; each keeps its own rows.
        assert_eq!(validate_packed_sequences(&seqs, &pool, 4, &limits, true)?.len(), 2);
        seqs[1].neural = false;
        let huge = vec![3u32; 90];
        seqs[1].tokens = &huge;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits, false).is_err());
        Ok(())
    }

    #[test]
    fn exact_packing_runs_each_request_alone_through_its_depth_three_units() -> Result<()> {
        let shape = Shape {
            unit_rows: 2752,
            waves: 3,
            context: 1 << 20,
            slots: 16,
            decode_rows: 64,
            host_prefix_bytes: 0,
        };
        // The execution's admitted pack limits, capped as the shared
        // `checked_packed_limits` caps them by `coordinator_packed_cap`.
        let admitted = Limits {
            rows: shape.unit_rows,
            chunk_rows: shape.unit_rows,
            max_context: shape.context,
            taps: None,
        };
        let capped = |mode| {
            let mut limits = admitted;
            if let Some(cap) = exact_packed_cap(mode) {
                limits.rows = limits.rows.min(cap);
            }
            limits
        };
        assert_eq!(exact_packed_cap(PackingMode::Unrestricted), None);
        assert_eq!(exact_packed_cap(PackingMode::Exact), Some(0));
        assert_eq!(capped(PackingMode::Unrestricted), admitted);
        // Four C4 prompts: short ones that unrestricted packs together, and
        // one longer than a unit that only ever runs alone.
        let chunks = [(0, 40), (0, 700), (128, 1), (0, 2752)];
        let groups = |mode| {
            prefill_packing::groups(chunks.len(), |range| {
                prefill_packing::plan(&chunks[range], &capped(mode)).is_ok()
            })
        };
        assert_eq!(groups(PackingMode::Unrestricted), [0..3, 3..4]);
        assert_eq!(groups(PackingMode::Exact), [0..1, 1..2, 2..3, 3..4]);
        // Exact admits no pack at all, even of one member: the scheduler
        // sends singletons to `prefill_device`, never to `prefill_packed`.
        for chunk in chunks {
            assert!(prefill_packing::plan(&[chunk], &capped(PackingMode::Exact)).is_err());
        }
        // A lone request keeps the default multi-wave depth-three units, the
        // same units at C1 and C4.
        let units = shape.units(false, 0, 8257, 64)?;
        assert_eq!(
            units
                .iter()
                .map(|u| (u.rows.clone(), u.slot))
                .collect::<Vec<_>>(),
            [
                (0..2752, 0),
                (2752..5504, 1),
                (5504..8256, 2),
                (8256..8257, 0)
            ]
        );
        Ok(())
    }

    #[test]
    fn exact_packed_submission_refuses_every_pack() -> Result<()> {
        let mut pool = RefPagePool::new(32, 64);
        let mut p_a = Placement {
            slot: 0,
            pages: pool.alloc(2)?,
            len: 0,
        };
        let mut p_b = Placement {
            slot: 1,
            pages: pool.alloc(2)?,
            len: 0,
        };
        let (mut d0, mut d1) = (DraftState::default(), DraftState::default());
        let (t_a, t_b) = (vec![1u32; 40], vec![2u32; 50]);
        let seqs = [
            common::PrefillSeq {
                placement: &mut p_a,
                tokens: &t_a,
                start: 0,
                next: None,
                draft: &mut d0,
                neural: false,
            },
            common::PrefillSeq {
                placement: &mut p_b,
                tokens: &t_b,
                start: 0,
                next: None,
                draft: &mut d1,
                neural: false,
            },
        ];
        let admitted = Limits {
            rows: 2752,
            chunk_rows: 2752,
            max_context: 1024,
            taps: None,
        };
        assert_eq!(
            validate_packed_sequences(&seqs, &pool, 4, &admitted, false)?.len(),
            2
        );
        let exact = Limits {
            rows: exact_packed_cap(PackingMode::Exact).unwrap(),
            ..admitted
        };
        assert!(validate_packed_sequences(&seqs, &pool, 4, &exact, false).is_err());
        assert!(validate_packed_sequences(&seqs[..1], &pool, 4, &exact, false).is_err());
        Ok(())
    }

    /// Stands in for the native ranks: its packed prefill hands each member's
    /// head to the shared scheduler's `on_logits` while `submit` holds it
    /// mutably, as `Mounted::prefill_packed` does.
    struct PackedHeads<'a> {
        library: &'a NativeLibrary,
        heads: usize,
        /// The wave kind and rows of every verify.
        verified: Vec<(cuteafd_transport::ExpertV2SourceKind, usize)>,
    }
    impl<'a> Execution<'a> for PackedHeads<'a> {
        type Ticket = ();
        fn library(&self) -> &'a NativeLibrary {
            self.library
        }
        fn require_live(&self) -> Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }
        fn cancel(&mut self, _: &Placement) -> Result<()> {
            unreachable!()
        }
        fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> {
            unreachable!()
        }
        fn route(&self, _: usize) -> FfnRoute {
            unreachable!()
        }
        fn verify_bucket_rows(&self, rows: usize) -> usize {
            rows
        }
        fn verify_explore_bucket(&self, _: usize) -> Option<usize> {
            None
        }
        fn coverage(
            &self,
        ) -> Option<std::rc::Rc<crate::shared::decode_graph::census::LaunchCoverage>> {
            None
        }
        fn begin_prefill_unit(&mut self, _: &Unit, _: &Placement, _: &[u32], _: usize) -> Result<()> {
            unreachable!()
        }
        fn attention(&mut self, _: usize, _: &Unit) -> Result<()> {
            unreachable!()
        }
        fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> {
            unreachable!()
        }
        fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> {
            unreachable!()
        }
        fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> {
            unreachable!()
        }
        fn end_unit(&mut self, _: &Unit) -> Result<()> {
            unreachable!()
        }
        fn head(&mut self, _: &Unit, _: Range<usize>) -> Result<DeviceLogits> {
            unreachable!()
        }
        fn commit_unit(&mut self, _: &Unit) -> Result<()> {
            unreachable!()
        }
        fn packed_limits(&self) -> Limits {
            Limits {
                rows: 128,
                chunk_rows: 128,
                max_context: 1024,
                taps: None,
            }
        }
        fn prefill_packed(
            &mut self,
            sequences: &mut [common::PrefillSeq<'_, Placement, DraftState>],
            on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
        ) -> Result<Vec<Result<()>>> {
            (0..sequences.len())
                .map(|member| {
                    self.heads += 1;
                    on_logits(
                        member,
                        DeviceLogits {
                            ptr: std::ptr::null(),
                            rows: 1,
                            vocab: 8,
                            stride: 8,
                            stream: std::ptr::null_mut(),
                            greedy: None,
                        },
                    )
                })
                .collect()
        }
        fn verify(
            &mut self,
            sequences: &[(&mut Placement, &[u32])],
            mode: VerifyMode,
        ) -> Result<DeviceLogits> {
            let rows = sequences.iter().map(|(_, tokens)| tokens.len()).sum();
            self.verified.push((mode.source_kind(), rows));
            Ok(DeviceLogits { ptr: std::ptr::null(), rows, vocab: 8, stride: 8, stream: std::ptr::null_mut(), greedy: None })
        }
        fn accept(&mut self, _: &[common::Verified<'_, Placement, DraftState, ()>]) -> Result<()> {
            unreachable!()
        }
        fn complete(&mut self) -> Result<()> {
            Ok(())
        }
        fn draft_taps(&self, _: TapPlane) -> Result<Vec<HiddenTap>> {
            unreachable!()
        }
        fn draft_input(&self, _: &[u32], _: cuteafd_ffi::CuteafdDeviceBuffer, _: *mut c_void) -> Result<()> {
            unreachable!()
        }
        fn draft_head(&self, _: *const c_void, _: *mut f32, _: usize, _: *mut c_void) -> Result<()> {
            unreachable!()
        }
    }

    /// At C>1 the shared scheduler packs concurrent prompts; each member's
    /// `on_logits` reads its head through `Backend::library()` (retained prompt
    /// row, first-token probe) while `submit` still holds the execution
    /// mutably. That read must not borrow the execution.
    #[test]
    fn packed_member_head_reads_library_while_submission_holds_execution() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let shape = Shape {
            unit_rows: 128,
            waves: 3,
            context: 1024,
            slots: 4,
            decode_rows: 64,
            host_prefix_bytes: 0,
        };
        shape.validate()?;
        let adapter = Adapter {
            drafter: None,
            prefix_drafter: None,
            cfg: &cfg,
            caches: &[],
            readers: vec![],
            execution: RefCell::new(PackedHeads {
                library: &library,
                heads: 0,
                verified: vec![],
            }),
            library: &library,
            shape,
            packing: PackingMode::Unrestricted,
            profile: RefCell::new([0.; 2]),
        };
        let mut pool = RefPagePool::new(32, 64);
        let mut p_a = Placement {
            slot: 0,
            pages: pool.alloc(1)?,
            len: 0,
        };
        let mut p_b = Placement {
            slot: 1,
            pages: pool.alloc(1)?,
            len: 0,
        };
        let (mut d0, mut d1) = (DraftState::default(), DraftState::default());
        let (t_a, t_b) = (vec![1u32; 40], vec![2u32; 50]);
        let mut seqs = [
            common::PrefillSeq {
                placement: &mut p_a,
                tokens: &t_a,
                start: 0,
                next: None,
                draft: &mut d0,
                neural: false,
            },
            common::PrefillSeq {
                placement: &mut p_b,
                tokens: &t_b,
                start: 0,
                next: None,
                draft: &mut d1,
                neural: false,
            },
        ];
        let mut read = 0;
        let outcomes = common::Backend::prefill_packed(&adapter, &mut seqs, &pool, &mut |_, _| {
            assert!(std::ptr::eq(common::Backend::library(&adapter), &library));
            read += 1;
            Ok(Ok(()))
        })?;
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes.iter().all(Result::is_ok));
        assert_eq!((read, adapter.execution.borrow().heads), (2, 2));
        Ok(())
    }

    /// #838: both sections of a fidelity run scored through prefill waves. The decode section
    /// sends decode waves of at most `DECODE_ROWS` rows, in the decode reply format.
    #[test]
    fn decode_scoring_sends_decode_waves_and_prefill_scoring_prefill_waves() -> Result<()> {
        use common::Backend;
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use cuteafd_core::{spark_reply::SparkReplyFormats, ErgoSparkExl3Mode, SparkReplyFormat::{Bf16, I8}};
        use cuteafd_loader_ergo::families::ergo::{replies::{ErgoPartialPolicy, PartialFormat, ReplyInputs}, NativeSparkFormat};
        use cuteafd_transport::ExpertV2SourceKind::{self, Decode, Prefill};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let shape = Shape { unit_rows: 128, waves: 3, context: 1024, slots: 4, decode_rows: 64, host_prefix_bytes: 0 };
        let adapter = Adapter {
            drafter: None, prefix_drafter: None, cfg: &cfg, caches: &[], readers: vec![],
            execution: RefCell::new(PackedHeads { library: &library, heads: 0, verified: vec![] }),
            library: &library, shape, packing: PackingMode::Unrestricted, profile: RefCell::new([0.; 2]),
        };
        let section = |path: &str| -> Result<Vec<(ExpertV2SourceKind, usize)>> {
            let mut pool = RefPagePool::new(32, 64);
            let mut placement = Placement { slot: 0, pages: pool.alloc(8)?, len: 0 };
            // No wanted position: nothing is read back from the fake's logits.
            let probe = Some(Probe::new(ProbeSpec { score_from: Some(100), score_path: Some(path.into()),
                score_positions: Some(Default::default()), ..Default::default() }));
            let scored = probe::score(&library, &probe, &[7; 400], 100, 384, adapter.scoring_verify_capacity(), None, true,
                false, &mut placement,
                |placement, chunk, _, _| {
                    placement.len += chunk.len();
                    // `Mounted` begins every prefill unit with this kind.
                    adapter.execution.borrow_mut().verified.push((Prefill, chunk.len()));
                    Ok(Some(probe::ScoreLogits::Recorded))
                },
                |placement, chunk| adapter.score_device(&mut [(placement, chunk)], &pool)?.context("logits"))?;
            assert_eq!(scored, 300);
            // Score is a committing append, including completed BMS pages.
            assert_eq!(placement.len, 399);
            Ok(std::mem::take(&mut adapter.execution.borrow_mut().verified))
        };
        let decode = section("decode")?;
        assert_eq!(decode, [(Prefill, 100), (Decode, 64), (Decode, 64), (Decode, 64), (Decode, 64), (Decode, 43)]);
        assert_eq!(section("prefill")?, [(Prefill, 100), (Prefill, 299)]);
        // What `Exchange::send` picks for each kind.
        let phases = ErgoPartialPolicy::resolve(ReplyInputs {
            formats: SparkReplyFormats { prefill: Some(I8), decode: Some(Bf16) }, transform: Default::default(),
            experts: NativeSparkFormat::Exl3, sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Absent, spark_exl3: ErgoSparkExl3Mode::Grouped })?;
        let format = |kind| phases.phase(kind == Prefill).format;
        assert_eq!((format(decode[0].0), format(decode[1].0)), (PartialFormat::I8, PartialFormat::Bf16));
        Ok(())
    }

    /// The drafter seen by the hooks: what it appended, from which tap owner.
    #[derive(Default)]
    struct Log {
        calls: RefCell<Vec<String>>,
        appended: RefCell<Vec<(usize, Vec<(usize, usize, usize)>)>>,
        drafted: RefCell<Vec<Vec<(usize, u32, usize)>>>,
    }
    struct Recorder(Rc<Log>);
    impl Drafter for Recorder {
        fn append(&self, taps: &[HiddenTap], rows: &[ContextRow]) -> Result<()> {
            self.0.calls.borrow_mut().push("append".into());
            self.0.appended.borrow_mut().push((taps[0].ptr as usize,
                rows.iter().map(|r| (r.tap_row, r.slot, r.position)).collect()));
            Ok(())
        }
        fn draft(&self, sequences: &[DraftSeq], _: &crate::shared::speculation::dflash::InputLaunch<'_>,
            _: TargetHead<'_>) -> Result<Vec<crate::shared::speculation::dflash::Draft>> {
            self.0.drafted.borrow_mut().push(sequences.iter().map(|s| (s.slot, s.anchor, s.position)).collect());
            Ok(sequences.iter().map(|s| crate::shared::speculation::dflash::Draft {
                tokens: (0..8).map(|i| s.anchor + i).collect(), features: Vec::new(), confidence: vec![0.5; 8] })
                .collect())
        }
        fn discard(&self, slot: usize) -> Result<()> {
            self.0.calls.borrow_mut().push(format!("discard {slot}"));
            Ok(())
        }
        fn depth(&self) -> usize {
            8
        }
        fn append_host(&self, taps: &[u8], rows: &[ContextRow]) -> Result<()> {
            self.0.calls.borrow_mut().push(format!("append_host {}", taps.len()));
            self.0.appended.borrow_mut().push((0, rows.iter().map(|r| (r.tap_row, r.slot, r.position)).collect()));
            Ok(())
        }
        fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
            Ok(vec![0; sequences * 8 * 2])
        }
    }
    /// Tap owners are told apart by pointer: 1 is decode, 100 + w prefill wave w.
    struct Drafted<'a> {
        library: &'a NativeLibrary,
        log: Rc<Log>,
    }
    impl<'a> Execution<'a> for Drafted<'a> {
        type Ticket = ();
        fn library(&self) -> &'a NativeLibrary { self.library }
        fn require_live(&self) -> Result<()> { Ok(()) }
        fn shutdown(&mut self) -> Result<()> { Ok(()) }
        fn cancel(&mut self, _: &Placement) -> Result<()> {
            self.log.calls.borrow_mut().push("cancel".into());
            Ok(())
        }
        fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> { unreachable!() }
        fn route(&self, _: usize) -> FfnRoute { unreachable!() }
        fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
        fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
        fn coverage(&self) -> Option<std::rc::Rc<crate::shared::decode_graph::census::LaunchCoverage>> { None }
        fn begin_prefill_unit(&mut self, _: &Unit, _: &Placement, _: &[u32], _: usize) -> Result<()> { unreachable!() }
        fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
        fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
        fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
        fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { unreachable!() }
        fn end_unit(&mut self, _: &Unit) -> Result<()> { unreachable!() }
        fn head(&mut self, _: &Unit, _: Range<usize>) -> Result<DeviceLogits> { unreachable!() }
        fn commit_unit(&mut self, _: &Unit) -> Result<()> { unreachable!() }
        fn packed_limits(&self) -> Limits {
            Limits { rows: 128, chunk_rows: 128, max_context: 1024, taps: None }
        }
        fn prefill_packed(
            &mut self,
            sequences: &mut [common::PrefillSeq<'_, Placement, DraftState>],
            _: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
        ) -> Result<Vec<Result<()>>> {
            self.log.calls.borrow_mut().push("packed".into());
            for s in sequences.iter_mut() {
                s.placement.len = s.start + s.tokens.len();
            }
            Ok(sequences.iter().map(|_| Ok(())).collect())
        }
        fn verify(&mut self, _: &[(&mut Placement, &[u32])], _: VerifyMode) -> Result<DeviceLogits> { unreachable!() }
        fn accept(&mut self, _: &[common::Verified<'_, Placement, DraftState, ()>]) -> Result<()> {
            self.log.calls.borrow_mut().push("accept".into());
            Ok(())
        }
        fn complete(&mut self) -> Result<()> {
            self.log.calls.borrow_mut().push("complete".into());
            Ok(())
        }
        fn draft_taps(&self, plane: TapPlane) -> Result<Vec<HiddenTap>> {
            let ptr = match plane { TapPlane::Decode => 1, TapPlane::Prefill(wave) => 100 + wave };
            Ok(super::super::draft::TAP_LAYERS.iter().map(|&layer| HiddenTap {
                site: cuteafd_core::TapSite::LayerExit(layer), ptr: ptr as *const c_void, rows: 128,
                hidden: 8192, stride: 8192, stream: std::ptr::null_mut() }).collect())
        }
        fn draft_input(&self, _: &[u32], _: cuteafd_ffi::CuteafdDeviceBuffer, _: *mut c_void) -> Result<()> { unreachable!() }
        fn draft_head(&self, _: *const c_void, _: *mut f32, _: usize, _: *mut c_void) -> Result<()> { unreachable!() }
    }

    fn with_drafted<T>(slots: usize, run: impl for<'l> FnOnce(&Adapter<'_, 'l, Drafted<'l>>, &Log) -> Result<T>)
        -> Result<T> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let shape = Shape { unit_rows: 128, waves: 3, context: 1024, slots, decode_rows: 64, host_prefix_bytes: 0 };
        let log = Rc::new(Log::default());
        let adapter = Adapter {
            drafter: Some(Rc::new(Recorder(log.clone()))),
            prefix_drafter: None,
            cfg: &cfg,
            caches: &[],
            readers: vec![],
            execution: RefCell::new(Drafted { library: &library, log: log.clone() }),
            library: &library,
            shape,
            packing: PackingMode::Unrestricted,
            profile: RefCell::new([0.; 2]),
        };
        run(&adapter, &log)
    }

    fn verified<'p>(p: &'p mut Placement, d: &'p mut DraftState, rows: &'p [u32], first_row: usize,
        kept: Option<(usize, u32)>) -> common::Verified<'p, Placement, DraftState, ()> {
        let start = p.len;
        common::Verified { placement: p, seq: d, start, history: (), rows, first_row, kept, finished: false,
            neural: true }
    }

    /// Accept appends exactly the kept rows (anchor plus 0..8 accepted drafts)
    /// from the decode taps, before the rollback accept, and moves the anchor.
    #[test]
    fn accept_appends_kept_rows_then_runs_the_rollback_accept() -> Result<()> {
        with_drafted(4, |adapter, log| {
            let rows = [11u32, 12, 13, 14, 15, 16, 17, 18, 19];
            for accepted in 0..=8 {
                log.calls.borrow_mut().clear();
                log.appended.borrow_mut().clear();
                let mut p = Placement { slot: 3, pages: vec![0], len: 40 };
                let mut d = DraftState { anchor: Some(7), confidence: vec![0.9; 8] };
                let kept = accepted + 1;
                let mut v = [verified(&mut p, &mut d, &rows, 5, Some((kept, 99)))];
                common::Backend::accept(adapter, &mut v, true)?;
                assert_eq!(*log.calls.borrow(), ["append", "accept", "complete"]);
                let expected: Vec<_> = (0..kept).map(|i| (5 + i, 3, 40 + i)).collect();
                assert_eq!(*log.appended.borrow(), [(1, expected)]);
                assert_eq!((p.len, d.anchor), (40 + kept, Some(99)));
            }
            Ok(())
        })
    }

    /// A rejected (poisoned) member keeps nothing: no rows reach the draft
    /// context and the draft frontier stays at the committed position.
    #[test]
    fn rejected_rows_never_reach_the_draft_context() -> Result<()> {
        with_drafted(4, |adapter, log| {
            let rows = [11u32, 12, 13];
            let (mut p, mut d) = (Placement { slot: 1, pages: vec![0], len: 64 }, DraftState::default());
            let (mut q, mut e) = (Placement { slot: 2, pages: vec![1], len: 10 }, DraftState::default());
            let mut v = [verified(&mut p, &mut d, &rows, 0, None), verified(&mut q, &mut e, &rows, 3, Some((2, 5)))];
            common::Backend::accept(adapter, &mut v, true)?;
            assert_eq!(*log.appended.borrow(), [(1, vec![(3, 2, 10), (4, 2, 11)])]);
            assert_eq!((p.len, d.anchor, q.len, e.anchor), (64, None, 12, Some(5)));
            // A plain (non-speculative) step appends its committed row without a rollback accept.
            log.calls.borrow_mut().clear();
            let mut v = [verified(&mut q, &mut e, &rows[..1], 0, Some((1, 6)))];
            common::Backend::accept(adapter, &mut v, false)?;
            assert_eq!(*log.calls.borrow(), ["append"]);
            assert_eq!((q.len, e.anchor), (13, Some(6)));
            Ok(())
        })
    }

    #[test]
    fn cancel_discards_the_draft_context_after_the_target() -> Result<()> {
        with_drafted(4, |adapter, log| {
            common::Backend::cancel(adapter, &Placement { slot: 2, pages: vec![], len: 9 })?;
            assert_eq!(*log.calls.borrow(), ["cancel", "discard 2"]);
            Ok(())
        })
    }

    /// Packed prefill appends each member's own rows and positions from the
    /// wave-0 prefill taps; neural members anchor on their next token.
    #[test]
    fn packed_members_append_their_own_rows() -> Result<()> {
        with_drafted(4, |adapter, log| {
            let mut pool = RefPagePool::new(32, 64);
            let mut p_a = Placement { slot: 0, pages: pool.alloc(2)?, len: 64 };
            let mut p_b = Placement { slot: 1, pages: pool.alloc(1)?, len: 0 };
            let (mut d0, mut d1) = (DraftState::default(), DraftState::default());
            let (t_a, t_b) = (vec![1u32; 3], vec![2u32; 2]);
            let mut seqs = [
                common::PrefillSeq { placement: &mut p_a, tokens: &t_a, start: 64, next: Some(9), draft: &mut d0, neural: true },
                common::PrefillSeq { placement: &mut p_b, tokens: &t_b, start: 0, next: None, draft: &mut d1, neural: false },
            ];
            let outcomes = common::Backend::prefill_packed(adapter, &mut seqs, &pool, &mut |_, _| Ok(Ok(())))?;
            assert_eq!(outcomes.len(), 2);
            assert_eq!(*log.calls.borrow(), ["packed", "append"]);
            assert_eq!(*log.appended.borrow(),
                [(100, vec![(0, 0, 64), (1, 0, 65), (2, 0, 66), (3, 1, 0), (4, 1, 1)])]);
            assert_eq!((d0.anchor, d1.anchor), (Some(9), None));
            Ok(())
        })
    }

    /// Draft steps chunk at `min(CONCURRENCY, 16)`, skip depth 0, and keep the
    /// proposal at the planned depth with its confidence head scores.
    #[test]
    fn draft_steps_chunk_at_the_admitted_batch() -> Result<()> {
        with_drafted(64, |adapter, log| {
            let mut placements: Vec<_> = (0..20).map(|slot| Placement { slot, pages: vec![], len: 100 + slot }).collect();
            let mut states: Vec<_> = (0..20).map(|slot| DraftState { anchor: Some(1000 + slot as u32), confidence: vec![] })
                .collect();
            let mut seqs: Vec<_> = placements.iter_mut().zip(states.iter_mut()).enumerate()
                .map(|(i, (p, d))| common::DraftSeq { placement: &*p, seq: d, depth: if i == 3 { 0 } else { 1 + i % 8 } })
                .collect();
            let mut timing = common::DraftTiming::default();
            let proposed = adapter.draft_steps(&mut seqs, &mut timing)?;
            let batches: Vec<_> = log.drafted.borrow().iter().map(Vec::len).collect();
            assert_eq!(batches, [16, 3]);
            assert_eq!(log.drafted.borrow()[0][0], (0, 1000, 100));
            assert!(proposed[3].is_empty() && seqs[3].seq.confidence.is_empty());
            assert_eq!(proposed[10], [1010, 1011, 1012]);
            assert_eq!(seqs[10].seq.confidence.len(), 8);
            assert_eq!(timing.steps, 1);
            Ok(())
        })
    }

    /// `ergo-golden --draft-oracle` drives the serving drafter through `draft_once`,
    /// which refuses more sequences than the admitted draft batch.
    #[test]
    fn draft_once_is_the_serving_step_and_keeps_the_admitted_batch() -> Result<()> {
        with_drafted(4, |adapter, log| {
            let drafter = adapter.drafter().context("drafted adapter")?;
            let seq = |slot| DraftSeq { slot, anchor: 7, position: 9, valid_from: 0 };
            let drafts = adapter.draft_once(drafter, &[seq(0), seq(1), seq(2), seq(3)])?;
            assert_eq!(drafts.len(), 4);
            assert_eq!(log.drafted.borrow().as_slice(), [vec![(0, 7, 9), (1, 7, 9), (2, 7, 9), (3, 7, 9)]]);
            assert!(adapter.draft_once(drafter, &[seq(0), seq(1), seq(2), seq(3), seq(4)]).is_err());
            drafter.append_host(&[0; 4], &[ContextRow { tap_row: 0, slot: 0, position: 0 }])?;
            assert_eq!(log.calls.borrow().last().map(String::as_str), Some("append_host 4"));
            Ok(())
        })
    }

    /// Finding 5 proof: `ergo::scheduler::schedule` delegates to `qwen::scheduler::schedule`,
    /// which attaches to `gpu_turn::process_paired_turn()` as the primary `SchedulerTurn` owner,
    /// holds the turn during startup/active steps (blocking a co-resident sidecar `GpuTurn::media()`),
    /// releases the turn while idle in `turn.receive(...)`, and closes it on clean shutdown.
    #[test]
    fn ergo_tp2_schedule_attaches_process_paired_gpu_turn_and_yields_when_idle() -> Result<()> {
        use crate::shared::gpu_turn::{GpuTurn, install_process_paired_turn};
        use crate::shared::memory::device::{Device, Stream};
        use cuteafd_loader_ergo::families::ergo::cache::{ErgoCacheLayout, ErgoKvFormats};
        use std::sync::mpsc;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 16 << 30)?;
        fixture.immediate_copies(&library)?;
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let layout = ErgoCacheLayout::with_formats(&cfg, 1, ErgoKvFormats::default().full, ErgoKvFormats::default().sliding)?;
        let shape = Shape {
            unit_rows: 128,
            waves: 1,
            context: 256,
            slots: 2,
            decode_rows: 4,
            host_prefix_bytes: 0,
        };
        struct IdleExec<'a>(&'a NativeLibrary);
        impl<'a> Execution<'a> for IdleExec<'a> {
            type Ticket = ();
            fn library(&self) -> &'a NativeLibrary { self.0 }
            fn require_live(&self) -> Result<()> { Ok(()) }
            fn shutdown(&mut self) -> Result<()> { Ok(()) }
            fn cancel(&mut self, _: &Placement) -> Result<()> { Ok(()) }
            fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> { Ok(()) }
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Local }
            fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
            fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
            fn coverage(&self) -> Option<std::rc::Rc<crate::shared::decode_graph::census::LaunchCoverage>> { None }
            fn begin_prefill_unit(&mut self, _: &Unit, _: &Placement, _: &[u32], _: usize) -> Result<()> { unreachable!() }
            fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { unreachable!() }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { unreachable!() }
            fn head(&mut self, _: &Unit, _: Range<usize>) -> Result<DeviceLogits> { unreachable!() }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { unreachable!() }
            fn packed_limits(&self) -> Limits { Limits { rows: 128, chunk_rows: 128, max_context: 256, taps: None } }
            fn prefill_packed(&mut self, _: &mut [common::PrefillSeq<'_, Placement, DraftState>], _: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome) -> Result<Vec<Result<()>>> { unreachable!() }
            fn verify(&mut self, _: &[(&mut Placement, &[u32])], _: VerifyMode) -> Result<DeviceLogits> { unreachable!() }
            fn accept(&mut self, _: &[common::Verified<'_, Placement, DraftState, ()>]) -> Result<()> { unreachable!() }
            fn complete(&mut self) -> Result<()> { Ok(()) }
            fn draft_taps(&self, _: TapPlane) -> Result<Vec<HiddenTap>> { unreachable!() }
            fn draft_input(&self, _: &[u32], _: cuteafd_ffi::CuteafdDeviceBuffer, _: *mut c_void) -> Result<()> { unreachable!() }
            fn draft_head(&self, _: *const c_void, _: *mut f32, _: usize, _: *mut c_void) -> Result<()> { unreachable!() }
        }

        // Write a tiny valid tokenizer.json, with a user message's role and control token, into a temp snapshot dir.
        let snap = tempfile::tempdir()?;
        let vocab: serde_json::Map<String, serde_json::Value> = (0..16)
            .map(|i| (if i == 1 { "User".into() } else { format!("t{i}") }, serde_json::Value::from(i)))
            .collect();
        std::fs::write(
            snap.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "added_tokens": [{ "id": 16, "content": TURN, "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": false, "special": true }],
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
            }).to_string(),
        )?;

        let turn = Arc::new(GpuTurn::new());
        let _guard = install_process_paired_turn(Arc::clone(&turn));
        let (req_tx, mut req_rx) = tokio::sync::mpsc::channel(4);
        let (init_tx, init_rx) = mpsc::channel();
        let (proceed_tx, proceed_rx) = mpsc::channel();
        let (sidecar_tx, sidecar_rx) = mpsc::channel();

        let stats = Mutex::new(serde_json::Value::Null);
        let mut prefix = PrefixArgs::sidecar_device_only(2);
        prefix.prefix_cache_entries = 0;

        std::thread::scope(|scope| {
            let proceed_tx = proceed_tx;
            let (library_ref, cfg_ref, layout_ref, snap_path, stats_ref, prefix_ref) =
                (&library, &cfg, &layout, snap.path(), &stats, &prefix);
            let sched_handle = scope.spawn(move || -> Result<()> {
                let device = Device { library: library_ref, id: 0 };
                let stream = Stream::new(device)?;
                let rank_cache = RankCache::allocate(device, cfg_ref, layout_ref, 2, 4)?;
                let caches = [rank_cache];
                let readers = vec![vec![Reader { device: 0, stream: stream.raw }]];
                let adapter = Adapter::new(
                    cfg_ref,
                    &caches,
                    readers,
                    IdleExec(library_ref),
                    shape,
                    PackingMode::Unrestricted,
                    None,
                )?;
                schedule(
                    &adapter,
                    snap_path,
                    &mut req_rx,
                    stats_ref,
                    2,
                    vec![],
                    prefix_ref,
                    crate::shared::draft::length::DraftLength::default(),
                    crate::shared::prefill_share::DecodeShareArgs { decode_share: 0.2 },
                    crate::shared::loop_abort::LoopAbortConfig::default(),
                    SelectPlacement::Host,
                    crate::shared::gpu_turn::primary_process_gpu_turn(true),
                    || {
                        init_tx.send(()).unwrap();
                        proceed_rx.recv().unwrap();
                        Ok(())
                    },
                )
            });

            // 1. Wait until Ergo reaches initialized(): it must already own SchedulerTurn.
            init_rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
            let sidecar_turn = Arc::clone(&turn);
            let sidecar_handle = scope.spawn(move || {
                let _media = sidecar_turn.media();
                sidecar_tx.send("acquired").unwrap();
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !turn.has_waiters() {
                assert!(
                    !sidecar_handle.is_finished() && std::time::Instant::now() < deadline,
                    "sidecar never queued behind the Ergo SchedulerTurn"
                );
                std::thread::yield_now();
            }
            assert!(
                sidecar_rx.try_recv().is_err(),
                "Ergo TP2 scheduler must block co-resident GpuTurn::media() while holding SchedulerTurn"
            );

            // 2. Release initialized(): Ergo enters the loop, offers/idles, and sidecar acquires!
            proceed_tx.send(()).unwrap();
            assert_eq!(
                sidecar_rx.recv_timeout(std::time::Duration::from_secs(10)),
                Ok("acquired"),
                "Ergo TP2 scheduler must yield GpuTurn while idle"
            );
            sidecar_handle.join().unwrap();

            // 3. Close request channel: Ergo exits cleanly and closes GpuTurn.
            drop(req_tx);
            sched_handle.join().unwrap().unwrap();
        });
        assert!(turn.is_closed(), "Ergo TP2 scheduler drop must close the paired GpuTurn");
        Ok(())
    }
}
