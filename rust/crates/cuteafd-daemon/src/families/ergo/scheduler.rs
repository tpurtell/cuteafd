//! Family adapter over the common request scheduler, one lane, and the
//! admitted depth-three prefill pipeline. Native rank owners supply execution
//! hooks; the scheduler never chooses placements or duplicates request logic.
pub(crate) use super::prefix::Placement;
use super::prefix::{ErgoPrefix, RankCache};
use crate::shared::{
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit},
    prefix::{CudaCopyEngine, PrefixArgs, Reader},
    probe,
    qwen::{Encoder, scheduler as common},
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
use cuteafd_loader::families::ergo::{ErgoConfig, cache::SWA_RING_STEP, lane::MAX_DECODE_ROWS};
use std::{
    cell::RefCell,
    ops::Range,
    path::Path,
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
pub(crate) enum VerifyMode {
    Decode,
    Verify,
    Score,
}
impl VerifyMode {
    pub(crate) fn source_kind(self) -> cuteafd_transport::ExpertV2SourceKind {
        use cuteafd_transport::ExpertV2SourceKind::*;
        match self {
            Self::Decode => Decode,
            Self::Verify => MtpVerify,
            Self::Score => Prefill,
        }
    }
    pub(crate) fn eager(self) -> bool {
        self == Self::Score
    }
}
pub(crate) trait Execution<'a> {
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
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32]) -> Result<()>;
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
        sequences: &mut [common::PrefillSeq<'_, Placement, NoDraft>],
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>>;
    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        mode: VerifyMode,
    ) -> Result<DeviceLogits>;
    /// Verify writes future rows into admitted rollback storage. The committed
    /// frontier advances only after the shared LaneCommit accepts kept rows.
    fn accept(&mut self, verified: &[common::Verified<'_, Placement, NoDraft, ()>]) -> Result<()>;
    fn complete(&mut self) -> Result<()>;
}
#[derive(Default)]
pub(crate) struct NoDraft;
impl common::DraftState for NoDraft {
    fn pending_rows(&self) -> usize {
        0
    }
    fn close(&mut self, _: u32) {}
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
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
    fn units(self, rows: usize, layers: usize) -> Result<Vec<Unit>> {
        Ok(
            prefill_pipeline::prefill_units(rows, self.unit_rows, self.waves, 64)?
                .into_iter()
                .enumerate()
                .map(|(index, rows)| Unit {
                    index,
                    sequence: 0,
                    segments: Vec::new(),
                    rows,
                    layers: 0..layers,
                    slot: index % self.waves,
                    barrier: false,
                })
                .collect(),
        )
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
    sequences: &[common::PrefillSeq<'_, Placement, NoDraft>],
    pool: &RefPagePool,
    slots: usize,
    limits: &Limits,
) -> Result<Vec<prefill_packing::Segment>> {
    ensure!(
        !sequences.is_empty() && sequences.len() <= slots,
        "Ergo packed submission exceeds admitted slots"
    );
    let mut unique_slots = std::collections::BTreeSet::new();
    let mut chunks = Vec::with_capacity(sequences.len());
    for s in sequences {
        ensure!(
            !s.neural && s.start == s.placement.len,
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
            .begin_prefill_unit(unit, self.placement, &self.tokens[unit.rows.clone()])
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
        // Score the requested suffix (not all context rows) while this unit's
        // hidden span is still live. The native head has at most 64 rows.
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

pub(crate) struct Adapter<'r, 'a, E: Execution<'a>> {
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
    pub(crate) fn new(
        cfg: &'r ErgoConfig,
        caches: &'r [RankCache<'a>],
        readers: Vec<Vec<Reader>>,
        execution: E,
        shape: Shape,
        packing: PackingMode,
    ) -> Result<Self> {
        shape.validate()?;
        ensure!(
            (1..=2).contains(&caches.len()) && readers.len() == caches.len(),
            "Ergo adapter rank/stream owner geometry"
        );
        prefill_packing::log_mode(
            packing,
            exact_packed_cap(packing).unwrap_or(shape.unit_rows),
        );
        Ok(Self {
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
        let units = self.shape.units(tokens.len(), self.cfg.layers)?;
        let logits = self.submit(|execution| {
            let mut hooks = Hooks {
                execution,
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
impl<'r, 'a, E: Execution<'a>> common::Backend<'a> for Adapter<'r, 'a, E> {
    type Placement = Placement;
    type Draft = NoDraft;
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
    fn scoring_verify_capacity(&self) -> usize {
        self.shape.decode_rows.min(SWA_RING_STEP as usize)
    }
    fn max_verify_rows_per_sequence(&self) -> Option<usize> {
        Some(SWA_RING_STEP as usize)
    }
    fn message_starts(&self) -> &[&str] {
        &[TURN]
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
    ) -> Result<(Self::Prefix, PrefixCache<CudaCopyEngine<'a>, ()>)> {
        ErgoPrefix::create_cache(
            self.cfg,
            self.caches,
            self.readers.clone(),
            args,
            lanes,
            self.shape.context,
            self.shape.host_prefix_bytes,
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
        validate_packed_sequences(sequences, pool, self.shape.slots, &limits)?;
        self.submit(|e| e.prefill_packed(sequences, on_logits))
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
    // No neural Ergo drafter is in the checkpoint contract. Refuse an
    // accidental neural scheduler call; this is not a silent draft fallback.
    fn prefill_draft(
        &self,
        _: &Placement,
        _: usize,
        _: &[u32],
        _: Option<u32>,
        _: &mut NoDraft,
    ) -> Result<()> {
        anyhow::bail!("Ergo has no admitted neural drafter")
    }
    fn draft(
        &self,
        _: &mut [common::DraftSeq<'_, Placement, NoDraft>],
        _: &mut common::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        anyhow::bail!("Ergo has no admitted neural drafter")
    }
    fn accept(
        &self,
        verified: &mut [common::Verified<'_, Placement, NoDraft, ()>],
        spec: bool,
    ) -> Result<()> {
        if spec {
            for v in verified.iter() {
                ensure!(
                    v.kept.is_none_or(|(n, _)| n <= v.rows.len()),
                    "Ergo keep extent differs from verify"
                );
            }
            self.submit(|e| {
                e.accept(verified)?;
                e.complete()
            })?;
        }
        for v in verified.iter_mut() {
            v.placement.len = v.start + v.kept.map_or(0, |(n, _)| n);
        }
        Ok(())
    }
    fn cancel(&self, p: &Placement) -> Result<()> {
        self.submit(|e| e.cancel(p))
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
pub(crate) fn model_profile(
    snapshot: &Path,
    model: String,
    args: &crate::shared::api::ApiPolicy,
) -> Result<(ModelProfile, Vec<u32>)> {
    let encoding = ModelEncoding::Ergo(Arc::new(ErgoEncoding::from_snapshot(snapshot)?));
    let eos = encoding.eos_token_ids();
    Ok((
        args.serve(ModelProfile::new(model, encoding), snapshot)?,
        eos,
    ))
}

/// Invoke the very same scheduler as the other hybrid families. It owns the
/// LaneSet, output constraints, prefix store and joined first-request sample.
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule<'a, E: Execution<'a>>(
    adapter: &Adapter<'_, 'a, E>,
    snapshot: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    max_sequences: usize,
    eos: Vec<u32>,
    prefix: &PrefixArgs,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: SelectPlacement,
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
        common::Drafts::None,
        crate::shared::draft::length::DraftLength::default(),
        eos,
        decode_share,
        prefix,
        loop_abort,
        select,
        &mut media,
        None,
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
        assert_eq!(VerifyMode::Score.source_kind(), Prefill);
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
        let units = shape.units(8257, 64)?;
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
        let mut d0 = NoDraft;
        let mut d1 = NoDraft;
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
        let segs = validate_packed_sequences(&seqs, &pool, 4, &limits)?;
        assert_eq!(segs.len(), 2);
        assert_eq!((segs[0].first, segs[0].rows), (0, 40));
        assert_eq!((segs[1].first, segs[1].rows), (40, 50));

        // Reject empty, aliased slots, frontier mismatch, neural drafter, or exceeded row budget.
        assert!(validate_packed_sequences(&[], &pool, 4, &limits).is_err());
        seqs[1].placement.slot = 0;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits).is_err());
        seqs[1].placement.slot = 1;
        seqs[1].start = 11;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits).is_err());
        seqs[1].start = 10;
        seqs[1].neural = true;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits).is_err());
        seqs[1].neural = false;
        let huge = vec![3u32; 90];
        seqs[1].tokens = &huge;
        assert!(validate_packed_sequences(&seqs, &pool, 4, &limits).is_err());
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
        let units = shape.units(8257, 64)?;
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
        let (mut d0, mut d1) = (NoDraft, NoDraft);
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
            validate_packed_sequences(&seqs, &pool, 4, &admitted)?.len(),
            2
        );
        let exact = Limits {
            rows: exact_packed_cap(PackingMode::Exact).unwrap(),
            ..admitted
        };
        assert!(validate_packed_sequences(&seqs, &pool, 4, &exact).is_err());
        assert!(validate_packed_sequences(&seqs[..1], &pool, 4, &exact).is_err());
        Ok(())
    }

    /// Stands in for the native ranks: its packed prefill hands each member's
    /// head to the shared scheduler's `on_logits` while `submit` holds it
    /// mutably, as `Mounted::prefill_packed` does.
    struct PackedHeads<'a> {
        library: &'a NativeLibrary,
        heads: usize,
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
        fn begin_prefill_unit(&mut self, _: &Unit, _: &Placement, _: &[u32]) -> Result<()> {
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
            sequences: &mut [common::PrefillSeq<'_, Placement, NoDraft>],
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
            _: &[(&mut Placement, &[u32])],
            _: VerifyMode,
        ) -> Result<DeviceLogits> {
            unreachable!()
        }
        fn accept(&mut self, _: &[common::Verified<'_, Placement, NoDraft, ()>]) -> Result<()> {
            unreachable!()
        }
        fn complete(&mut self) -> Result<()> {
            Ok(())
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
        let cfg = ErgoConfig::from_hf(&cuteafd_loader::plan::testing::ergo_config())?;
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
            cfg: &cfg,
            caches: &[],
            readers: vec![],
            execution: RefCell::new(PackedHeads {
                library: &library,
                heads: 0,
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
        let (mut d0, mut d1) = (NoDraft, NoDraft);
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
}
