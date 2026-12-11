//! Ling adapter over the shared request scheduler (`qwen::scheduler::schedule`)
//! and the shared multi-wave prefill pipeline, Ergo's seam: the family owns an
//! [`Execution`] (rank weights, KDA/MLA owners, streams, peer exchange, graph
//! banks) and [`Adapter`] implements `Backend` and `PrefillHooks` over it. The
//! adapter never chooses placements, programs or routes; it checks frontiers
//! and row bounds and orders the calls.
//!
//! Decode programs run at the resolved `DECODE_ROWS` capacity whatever the live
//! row count ([`Step::capacity`]), so a speculative verify is bitwise the
//! decode it replaces. Verify writes KDA replay records; [`Execution::accept`]
//! commits each sequence's kept rows into its recurrent state and conv tails,
//! and [`Execution::cancel`] drops a request's unaccepted replay.
//!
//! No drafter is admitted until native MTP (L10a): [`NoDraft`]. Packed
//! multi-request prefill is refused (the shared default): it needs per-segment
//! KDA state tables in the chunked core and per-segment MLA extend metadata,
//! neither of which the stage-2 execution has qualified; each request prefills
//! alone through its own multi-wave units.
pub(crate) use super::prefix::Placement;
use super::{options::Resolved, prefix::LingPrefix, state::{KdaBank, MlaBank}};
use crate::shared::{
    decode_graph::census::LaunchCoverage,
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit},
    prefix::{HostCopyEngine, PrefixArgs, Reader},
    probe,
    qwen::{scheduler as common, Encoder},
    token_io::{DeviceLogits, SelectPlacement, TokenSelector},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaAdmission, MediaKeys, RequestMedia},
    prefix::{PrefixCache, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::families::ling3::{cache, Ling3Config};
use std::{cell::RefCell, ops::Range, path::Path, rc::Rc, sync::Mutex};

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;
/// Prefix-cache message boundaries: the Ling chat template opens every turn with `<role>`.
const MESSAGE_STARTS: [&str; 1] = ["<role>"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifyMode {
    Decode,
    Verify,
    /// Teacher-forced scoring: eager, never a serving graph.
    Score,
}

impl VerifyMode {
    pub(crate) fn source_kind(self) -> cuteafd_transport::ExpertV2SourceKind {
        use cuteafd_transport::ExpertV2SourceKind::*;
        match self { Self::Decode => Decode, Self::Verify => MtpVerify, Self::Score => Prefill }
    }
    pub(crate) fn eager(self) -> bool { self == Self::Score }
}

/// One decode/verify step as the execution receives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub mode: VerifyMode,
    /// Live rows over every sequence.
    pub rows: usize,
    /// Program capacity: the resolved `DECODE_ROWS`, never `rows`.
    pub capacity: usize,
}

/// One verified sequence's KDA verify-by-replay commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Kept {
    pub slot: usize,
    /// The sequence's first row in the verify step.
    pub first_row: usize,
    /// Rows verified for it.
    pub rows: usize,
    /// Input rows to commit (`None`: discard the replay).
    pub kept: Option<usize>,
}

/// The native executor. Each hook enqueues real work on the rank owners and
/// returns without a host wait inside a prefill unit; `verify` joins the ranks
/// before returning a selectable head; `complete` is the shared cache's
/// observation boundary.
pub(crate) trait Execution<'a> {
    type Ticket;
    fn library(&self) -> &'a NativeLibrary;
    fn require_live(&self) -> Result<()>;
    fn shutdown(&mut self) -> Result<()>;
    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()>;
    /// `Local` for dense and RTX-onboarded routed layers, `Spark` for Spark-hosted ones.
    fn route(&self, layer: usize) -> FfnRoute;
    fn verify_bucket_rows(&self, rows: usize) -> usize;
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize>;
    fn coverage(&self) -> Option<Rc<LaunchCoverage>>;
    /// Embed `tokens` (the unit's rows) at positions from `p.len + unit.rows.start`.
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32]) -> Result<()>;
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()>;
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()>;
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Self::Ticket>;
    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()>;
    fn end_unit(&mut self, unit: &Unit) -> Result<()>;
    /// Final norm and LM head of `rows` (unit-local, at most `DECODE_ROWS`).
    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits>;
    fn commit_unit(&mut self, unit: &Unit) -> Result<()>;
    fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits>;
    /// Commit (or discard) each sequence's replay of the last speculative verify.
    fn accept(&mut self, kept: &[Kept]) -> Result<()>;
    /// Drop `p`'s unaccepted replay before its storage is released.
    fn cancel(&mut self, p: &Placement) -> Result<()>;
    fn complete(&mut self) -> Result<()>;
}

#[derive(Default)]
pub(crate) struct NoDraft;
impl common::DraftState for NoDraft {
    fn pending_rows(&self) -> usize { 0 }
    fn close(&mut self, _: u32) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub unit_rows: usize,
    pub waves: usize,
    pub context: usize,
    pub slots: usize,
    pub decode_rows: usize,
    pub host_prefix_bytes: u64,
    /// [`super::rope::Rope::identity`] of the launch, named in every snapshot identity.
    pub rope: Option<[u64; 2]>,
}

impl Shape {
    pub(crate) fn new(resolved: &Resolved, host_prefix_bytes: u64) -> Result<Self> {
        let shape = Self { unit_rows: usize::try_from(resolved.prefill.unit_rows)?,
            waves: usize::try_from(resolved.prefill.waves)?, context: resolved.context,
            slots: resolved.concurrency, decode_rows: resolved.decode_rows, host_prefix_bytes,
            rope: resolved.rope.identity()? };
        shape.validate()?;
        Ok(shape)
    }

    fn validate(self) -> Result<()> {
        ensure!(self.unit_rows > 0 && self.unit_rows <= cuteafd_ffi::ling3::MAX_PREFILL_ROWS
            && self.unit_rows % PAGE_ROWS == 0 && (1..=super::options::MAX_WAVES as usize).contains(&self.waves)
            && self.context > 0 && (1..=64).contains(&self.slots)
            && matches!(self.decode_rows as u64, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS)
            && self.slots <= self.decode_rows,
            "Ling runtime shape {self:?} differs from the admitted lane capacities");
        Ok(())
    }

    fn units(self, rows: usize, layers: usize) -> Result<Vec<Unit>> {
        Ok(prefill_pipeline::prefill_units(rows, self.unit_rows, self.waves, PAGE_ROWS)?.into_iter().enumerate()
            .map(|(index, rows)| Unit { index, sequence: 0, segments: Vec::new(), rows, layers: 0..layers,
                slot: index % self.waves, barrier: false })
            .collect())
    }
}

/// Rows `p` appends must land in admitted, exclusively owned (copy-on-write) pages.
fn validate_append(pool: &RefPagePool, p: &Placement, rows: usize) -> Result<()> {
    ensure!(!pool.is_parity() && pool.page_rows() == PAGE_ROWS, "Ling expects the shared uniform 64-row page pool");
    let end = p.len.checked_add(rows).context("Ling append frontier overflow")?;
    let count = end.div_ceil(PAGE_ROWS);
    ensure!(count <= p.pages.len(), "Ling placement lacks admitted pages");
    let limit = pool.capacity() + pool.reserved();
    let mut unique = std::collections::HashSet::new();
    for (index, &id) in p.pages[..count].iter().enumerate() {
        ensure!((id as usize) >= pool.reserved() && (id as usize) < limit && unique.insert(id),
            "Ling page ID outside the live pool or aliased");
        let refs = pool.refs(id);
        ensure!(refs > 0 && (index < p.len / PAGE_ROWS || refs == 1),
            "Ling append lacks an exclusive copy-on-write page at logical index {index}");
    }
    Ok(())
}

/// The kept rows of one speculative verify, checked before any native commit.
fn kept_rows(verified: &[common::Verified<'_, Placement, NoDraft, ()>], decode_rows: usize) -> Result<Vec<Kept>> {
    let mut first = 0usize;
    let mut slots = std::collections::BTreeSet::new();
    verified.iter().map(|v| {
        let kept = v.kept.map(|(rows, _)| rows);
        ensure!(v.first_row == first && !v.rows.is_empty() && slots.insert(v.placement.slot)
            && kept.is_none_or(|rows| (1..=v.rows.len()).contains(&rows)),
            "Ling accept differs from its verify (rows, keep extent or slot)");
        first += v.rows.len();
        ensure!(first <= decode_rows, "Ling accept exceeds DECODE_ROWS {decode_rows}");
        Ok(Kept { slot: v.placement.slot, first_row: v.first_row, rows: v.rows.len(), kept })
    }).collect()
}

enum PrefillSink<'s> {
    Last,
    Scoring(probe::ScoringRows<'s>),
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
    fn route(&self, layer: usize) -> FfnRoute { self.execution.route(layer) }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        self.execution.begin_prefill_unit(unit, self.placement, &self.tokens[unit.rows.clone()])
    }
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> { self.execution.attention(layer, unit) }
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> { self.execution.local_ffn(layer, unit) }
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Self::Ticket> {
        self.execution.send_experts(layer, unit)
    }
    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()> {
        self.execution.land_experts(layer, unit, ticket)
    }
    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        self.execution.end_unit(unit)?;
        // Score the requested suffix while this unit's hidden rows are live.
        let first = (self.tokens.len() - self.logit_rows).max(unit.rows.start);
        let end = unit.rows.end;
        if first >= end { return Ok(()); }
        let local = |at: usize| at - unit.rows.start;
        match &mut self.sink {
            PrefillSink::Scoring(scoring) => {
                for at in (first..end).step_by(self.head_rows) {
                    let tail = (at + self.head_rows).min(end);
                    let logits = self.execution.head(unit, local(at)..local(tail))?;
                    ensure!(logits.rows == tail - at, "Ling scored head extent differs");
                    scoring.record(self.library, at - (self.tokens.len() - self.logit_rows), &logits)?;
                }
            }
            PrefillSink::Last => {
                ensure!(end - first == 1 && self.logits.is_none(), "Ling prefill produces exactly one terminal row");
                self.logits = Some(self.execution.head(unit, local(first)..local(end))?);
            }
        }
        Ok(())
    }
    fn commit_unit(&mut self, unit: &Unit) -> Result<()> { self.execution.commit_unit(unit) }
}

/// The rank owners the shared prefix cache snapshots.
pub(crate) struct Owners<'a> {
    pub kda: Vec<Rc<KdaBank<'a>>>,
    pub mla: Vec<Rc<MlaBank<'a>>>,
    /// Per rank: the lane streams prefix copies are ordered against.
    pub readers: Vec<Vec<Reader>>,
}

pub(crate) struct Adapter<'r, 'a, E: Execution<'a>> {
    cfg: &'r Ling3Config,
    owners: Owners<'a>,
    execution: RefCell<E>,
    /// Copied out of the execution: shared-scheduler callbacks may read the
    /// library while a submission holds `execution` mutably.
    library: &'a NativeLibrary,
    shape: Shape,
    profile: RefCell<[f64; 2]>,
}

impl<'r, 'a, E: Execution<'a>> Adapter<'r, 'a, E> {
    pub(crate) fn new(cfg: &'r Ling3Config, owners: Owners<'a>, execution: E, shape: Shape) -> Result<Self> {
        shape.validate()?;
        let ranks = owners.kda.len();
        ensure!(matches!(ranks, 1 | 2) && owners.mla.len() == ranks && owners.readers.len() == ranks
            && owners.kda.iter().all(|bank| bank.layout().slots() == shape.slots
                && bank.layout().decode_rows() == shape.decode_rows),
            "Ling adapter rank owners differ from the runtime shape");
        Ok(Self { cfg, owners, library: execution.library(), execution: RefCell::new(execution), shape,
            profile: RefCell::new([0.; 2]) })
    }

    fn submit<T>(&self, run: impl FnOnce(&mut E) -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(
            || self.execution.borrow().require_live(),
            || self.execution.borrow_mut().shutdown(),
            || run(&mut self.execution.borrow_mut()),
        )
    }

    fn prefill(&self, p: &mut Placement, tokens: &[u32], logit_rows: usize, sink: PrefillSink<'_>)
        -> Result<Option<DeviceLogits>> {
        ensure!(logit_rows <= tokens.len() && (!matches!(sink, PrefillSink::Last) || logit_rows <= 1),
            "Ling prefill logit extent");
        let end = p.len.checked_add(tokens.len()).context("Ling prefill frontier overflow")?;
        ensure!(end <= self.shape.context && end.div_ceil(PAGE_ROWS) <= p.pages.len(),
            "Ling prefill outside its pages or context");
        if tokens.is_empty() { return Ok(None); }
        let units = self.shape.units(tokens.len(), self.cfg.layers)?;
        let logits = self.submit(|execution| {
            let mut hooks = Hooks { execution, placement: p, tokens, logit_rows, head_rows: self.shape.decode_rows,
                sink, logits: None, library: self.library };
            prefill_pipeline::run_prefill_units(&mut hooks, &units, self.shape.waves)?;
            let logits = hooks.logits.take();
            drop(hooks);
            execution.complete()?;
            Ok(logits)
        })?;
        p.len = end;
        Ok(logits)
    }

    fn verify(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool, eager: bool, pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        if sequences.is_empty() { return Ok(None); }
        let mut rows = 0usize;
        for (p, tokens) in sequences.iter() {
            validate_append(pool, p, tokens.len())?;
            let end = p.len.checked_add(tokens.len()).context("Ling verify frontier overflow")?;
            ensure!(!tokens.is_empty() && end <= self.shape.context, "Ling verify rows outside the context");
            rows = rows.checked_add(tokens.len()).context("Ling verify rows overflow")?;
        }
        ensure!(rows <= self.shape.decode_rows, "Ling verify of {rows} rows exceeds DECODE_ROWS {}",
            self.shape.decode_rows);
        let mode = if eager { VerifyMode::Score } else if speculative { VerifyMode::Verify } else { VerifyMode::Decode };
        let step = Step { mode, rows, capacity: self.shape.decode_rows };
        let logits = self.submit(|e| {
            let logits = e.verify(sequences, step)?;
            ensure!(logits.rows == rows, "Ling verify head row count differs");
            if !speculative { e.complete()?; }
            Ok(logits)
        })?;
        if !speculative {
            for (p, tokens) in sequences.iter_mut() { p.len += tokens.len(); }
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
    type Prefix = LingPrefix<'a>;
    fn geometry(&self) -> common::Geometry {
        common::Geometry { family: "ling3", vocab_size: self.cfg.vocab, max_context: self.shape.context,
            slots: self.shape.slots, prefill_rows: self.shape.unit_rows * self.shape.waves,
            decode_rows: self.shape.decode_rows }
    }
    fn message_starts(&self) -> &[&str] { &MESSAGE_STARTS }
    fn library(&self) -> &'a NativeLibrary { self.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        self.submit(|e| e.selector_ready(selector))
    }
    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        LingPrefix::create_cache(self.cfg, self.shape.context, self.shape.rope, self.owners.kda.clone(), self.owners.mla.clone(),
            self.owners.readers.clone(), args, lanes, self.shape.host_prefix_bytes)
    }
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(common::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(job.media.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
            "Ling serves text until its vision tower is wired");
        let keys = MediaKeys::new(&tokens, u32::try_from(self.cfg.vocab)?, &[])?;
        let media = RequestMedia::new(vec![], self.cfg.hidden, tokens.len())?;
        Ok((common::Prompt { job, tokens, keys }, media, vec![]))
    }
    fn probe_features(&self, prompt: &common::Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path)
        -> Result<()> {
        ensure!(prompt.job.probe.as_ref().is_none_or(|p| !p.spec.feature_scoring()),
            "Ling has no media feature scorer");
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, media: &RequestMedia) -> Result<()> {
        ensure!(media.spans().is_empty(), "Ling text coordinates cannot contain media");
        Ok(())
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement { slot: slot as usize, pages, len: 0, media_spans: Vec::new() }
    }
    fn bind_request(&self, p: &mut Placement, _: (), media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
        ensure!(media.spans().is_empty() && p.len == resume && resume <= tokens.len(),
            "Ling prefix bind frontier or media mismatch");
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> { self.execution.borrow().require_live() }
    fn log_table_stats(&self, _: &str) {}
    fn prefill_device(&self, p: &mut Placement, tokens: &[u32], rows: usize, pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        validate_append(pool, p, tokens.len())?;
        self.prefill(p, tokens, rows, PrefillSink::Last)
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, p: &mut Placement, tokens: &[u32], rows: usize, position: usize,
        probe: &probe::ProbeRef, pool: &RefPagePool) -> Result<Option<probe::ScoreLogits>> {
        validate_append(pool, p, tokens.len())?;
        if rows > 1 {
            self.prefill(p, tokens, rows, PrefillSink::Scoring(probe::ScoringRows { consumer: probe, position }))?;
            Ok(Some(probe::ScoreLogits::Recorded))
        } else {
            Ok(self.prefill(p, tokens, rows, PrefillSink::Last)?.map(probe::ScoreLogits::Device))
        }
    }
    fn verify_device(&self, s: &mut [(&mut Placement, &[u32])], speculative: bool, pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        self.verify(s, speculative, false, pool)
    }
    fn score_device(&self, s: &mut [(&mut Placement, &[u32])], pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        self.verify(s, false, true, pool)
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { self.execution.borrow().verify_bucket_rows(rows) }
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize> { self.execution.borrow().verify_explore_bucket(rows) }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_owned();
        crate::shared::speculation_trace::Deferred::new(move ||
            serde_json::json!({"kind": "ling3_kda_mla", "rows": rows, "contexts": contexts}))
    }
    // Native NextN MTP is L10a: refuse a neural scheduler call, never fall back silently.
    fn prefill_draft(&self, _: &Placement, _: usize, _: &[u32], _: Option<u32>, _: &mut NoDraft) -> Result<()> {
        bail!("Ling has no admitted drafter")
    }
    fn draft(&self, _: &mut [common::DraftSeq<'_, Placement, NoDraft>], _: &mut common::DraftTiming,
        _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        bail!("Ling has no admitted drafter")
    }
    fn accept(&self, verified: &mut [common::Verified<'_, Placement, NoDraft, ()>], speculative: bool) -> Result<()> {
        if speculative {
            let kept = kept_rows(verified, self.shape.decode_rows)?;
            self.submit(|e| {
                e.accept(&kept)?;
                e.complete()
            })?;
        }
        for v in verified.iter_mut() {
            v.placement.len = v.start + v.kept.map_or(0, |(rows, _)| rows);
        }
        Ok(())
    }
    fn cancel(&self, p: &Placement) -> Result<()> { self.submit(|e| e.cancel(p)) }
}

impl<'a, E: Execution<'a>> Drop for Adapter<'_, 'a, E> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.execution.get_mut().shutdown(), "Ling engine terminal teardown");
    }
}

/// The shared scheduler over `adapter`: lanes, commits, pacing, prefix and readiness.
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
    common::schedule(adapter, snapshot, receive, stats, max_sequences, common::Drafts::None,
        crate::shared::draft::length::DraftLength::default(), eos, decode_share, prefix, loop_abort, select,
        &mut media, None, initialized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::Backend;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call {
        Begin { unit: usize, rows: Range<usize>, start: usize, tokens: usize },
        Attention(usize, usize),
        Local(usize, usize),
        Send(usize, usize),
        Land(usize, usize),
        End(usize),
        Head(usize, Range<usize>),
        Commit(usize),
        Verify(Step, Vec<(usize, usize, usize)>),
        Accept(Vec<Kept>),
        Cancel(usize),
        Complete,
    }

    /// Records every call; dense layers are local, routed layers go to Sparks.
    struct Recorder<'a> {
        library: &'a NativeLibrary,
        dense: usize,
        calls: Vec<Call>,
    }

    fn logits(rows: usize) -> DeviceLogits {
        DeviceLogits { ptr: std::ptr::null(), rows, vocab: 8, stride: 8, stream: std::ptr::null_mut(), greedy: None }
    }

    impl<'a> Execution<'a> for Recorder<'a> {
        type Ticket = (usize, usize);
        fn library(&self) -> &'a NativeLibrary { self.library }
        fn require_live(&self) -> Result<()> { Ok(()) }
        fn shutdown(&mut self) -> Result<()> { Ok(()) }
        fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> { Ok(()) }
        fn route(&self, layer: usize) -> FfnRoute { if layer < self.dense { FfnRoute::Local } else { FfnRoute::Spark } }
        fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
        fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
        fn coverage(&self) -> Option<Rc<LaunchCoverage>> { None }
        fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32]) -> Result<()> {
            self.calls.push(Call::Begin { unit: unit.index, rows: unit.rows.clone(), start: p.len, tokens: tokens.len() });
            Ok(())
        }
        fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
            self.calls.push(Call::Attention(layer, unit.index));
            Ok(())
        }
        fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
            self.calls.push(Call::Local(layer, unit.index));
            Ok(())
        }
        fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<(usize, usize)> {
            self.calls.push(Call::Send(layer, unit.index));
            Ok((layer, unit.index))
        }
        fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: (usize, usize)) -> Result<()> {
            ensure!(ticket == (layer, unit.index), "ticket lands on its own layer and unit");
            self.calls.push(Call::Land(layer, unit.index));
            Ok(())
        }
        fn end_unit(&mut self, unit: &Unit) -> Result<()> {
            self.calls.push(Call::End(unit.index));
            Ok(())
        }
        fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
            self.calls.push(Call::Head(unit.index, rows.clone()));
            Ok(logits(rows.len()))
        }
        fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
            self.calls.push(Call::Commit(unit.index));
            Ok(())
        }
        fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits> {
            self.calls.push(Call::Verify(step, sequences.iter().map(|(p, t)| (p.slot, p.len, t.len())).collect()));
            Ok(logits(step.rows))
        }
        fn accept(&mut self, kept: &[Kept]) -> Result<()> {
            self.calls.push(Call::Accept(kept.to_vec()));
            Ok(())
        }
        fn cancel(&mut self, p: &Placement) -> Result<()> {
            self.calls.push(Call::Cancel(p.slot));
            Ok(())
        }
        fn complete(&mut self) -> Result<()> {
            self.calls.push(Call::Complete);
            Ok(())
        }
    }

    const SHAPE: Shape = Shape { unit_rows: 1024, waves: 3, context: 1 << 18, slots: 16, decode_rows: 64,
        host_prefix_bytes: 0, rope: None };

    fn with_adapter(layers: usize, dense: usize,
        test: impl for<'r, 'a> FnOnce(&Adapter<'r, 'a, Recorder<'a>>) -> Result<()>) -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut cfg = super::super::options::tests::config();
        cfg.layers = layers;
        SHAPE.validate()?;
        let adapter = Adapter { cfg: &cfg, owners: Owners { kda: vec![], mla: vec![], readers: vec![] },
            execution: RefCell::new(Recorder { library: &library, dense, calls: vec![] }), library: &library,
            shape: SHAPE, profile: RefCell::new([0.; 2]) };
        test(&adapter)
    }

    fn calls<'a>(adapter: &Adapter<'_, 'a, Recorder<'a>>) -> Vec<Call> {
        std::mem::take(&mut adapter.execution.borrow_mut().calls)
    }

    fn placement(pool: &mut RefPagePool, slot: usize, pages: usize) -> Result<Placement> {
        Ok(Placement { slot, pages: pool.alloc(pages)?, len: 0, media_spans: vec![] })
    }

    #[test]
    fn verify_mode_is_phase_static_and_scoring_eager() {
        use cuteafd_transport::ExpertV2SourceKind::*;
        assert_eq!(VerifyMode::Decode.source_kind(), Decode);
        assert_eq!(VerifyMode::Verify.source_kind(), MtpVerify);
        assert_eq!(VerifyMode::Score.source_kind(), Prefill);
        assert!(VerifyMode::Score.eager() && !VerifyMode::Decode.eager() && !VerifyMode::Verify.eager());
    }

    #[test]
    fn shape_comes_from_the_resolved_launch_and_refuses_unexported_widths() -> Result<()> {
        let resolved = super::super::options::resolve(&clap_args(&[]), &super::super::options::tests::config(), 6)?;
        let shape = Shape::new(&resolved, 7)?;
        assert_eq!((shape.unit_rows, shape.waves, shape.decode_rows, shape.slots, shape.context),
            (2752, 3, 64, 16, 262_144));
        for bad in [Shape { decode_rows: 96, ..SHAPE }, Shape { waves: 4, ..SHAPE }, Shape { unit_rows: 1000, ..SHAPE },
            Shape { slots: 65, decode_rows: 64, ..SHAPE }, Shape { unit_rows: 8192, ..SHAPE }] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        Ok(())
    }

    fn clap_args(flags: &[&str]) -> super::super::options::Args {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: super::super::options::Args,
        }
        Cli::try_parse_from(std::iter::once("ling3").chain(flags.iter().copied())).unwrap().args
    }

    /// Three waves over a 3000-row prompt: every unit begins with its own rows,
    /// attends every layer in order, sends and lands each Spark layer, ends and
    /// commits in unit order; only the last unit runs the head, on its last row.
    #[test]
    fn prefill_runs_multi_wave_units_in_order_with_one_terminal_head() -> Result<()> {
        with_adapter(6, 2, |adapter| {
            let mut pool = RefPagePool::new(128, 64);
            let mut p = placement(&mut pool, 3, 60)?;
            p.len = 0;
            let tokens = vec![7u32; 3000];
            let out = adapter.prefill_device(&mut p, &tokens, 1, &pool)?.context("terminal logits")?;
            assert_eq!((out.rows, p.len), (1, 3000));
            let calls = calls(adapter);
            assert_eq!(calls.last(), Some(&Call::Complete));
            assert_eq!(calls.iter().filter(|c| **c == Call::Complete).count(), 1);
            let rows = [0..1024, 1024..2048, 2048..3000];
            for (unit, rows) in rows.iter().enumerate() {
                let mine = calls.iter().filter(|call| match call {
                    Call::Begin { unit: u, .. } | Call::End(u) | Call::Commit(u) | Call::Head(u, _) => *u == unit,
                    Call::Attention(_, u) | Call::Local(_, u) | Call::Send(_, u) | Call::Land(_, u) => *u == unit,
                    _ => false,
                }).cloned().collect::<Vec<_>>();
                let mut expected = vec![Call::Begin { unit, rows: rows.clone(), start: 0, tokens: rows.len() }];
                for layer in 0..6 {
                    expected.push(Call::Attention(layer, unit));
                    if layer < 2 { expected.push(Call::Local(layer, unit)); }
                    else { expected.extend([Call::Send(layer, unit), Call::Land(layer, unit)]); }
                }
                expected.push(Call::End(unit));
                if unit == 2 { expected.push(Call::Head(2, 951..952)); }
                expected.push(Call::Commit(unit));
                assert_eq!(mine, expected, "unit {unit}");
            }
            let at = |wanted: &Call| calls.iter().position(|call| call == wanted).unwrap();
            // Waves overlap: the next units begin before the first one commits.
            assert!(at(&Call::Begin { unit: 2, rows: 2048..3000, start: 0, tokens: 952 }) < at(&Call::Commit(0)));
            assert!(at(&Call::Commit(0)) < at(&Call::Commit(1)) && at(&Call::Commit(1)) < at(&Call::Commit(2)));
            // Unit 1 attends a layer only after unit 0 attended it.
            for layer in 0..6 { assert!(at(&Call::Attention(layer, 0)) < at(&Call::Attention(layer, 1))); }
            Ok(())
        })
    }

    #[test]
    fn prefill_refuses_frontiers_outside_pages_context_or_terminal_row() -> Result<()> {
        with_adapter(4, 1, |adapter| {
            let mut pool = RefPagePool::new(32, 64);
            let mut p = placement(&mut pool, 0, 2)?;
            assert!(adapter.prefill_device(&mut p, &[1; 129], 1, &pool).is_err(), "past the admitted pages");
            assert!(adapter.prefill_device(&mut p, &[1; 100], 2, &pool).is_err(), "two terminal rows");
            let mut shared = placement(&mut pool, 1, 2)?;
            shared.len = 70;
            pool.share(&shared.pages[1..]);
            assert!(adapter.prefill_device(&mut shared, &[1; 5], 1, &pool).is_err(), "shared tail page");
            assert!(calls(adapter).is_empty(), "no refused submission reaches the execution");
            assert!(adapter.prefill_device(&mut p, &[], 0, &pool)?.is_none());
            Ok(())
        })
    }

    #[test]
    fn verify_runs_at_decode_rows_capacity_and_bounds_rows() -> Result<()> {
        with_adapter(4, 1, |adapter| {
            let mut pool = RefPagePool::new(64, 64);
            let mut a = placement(&mut pool, 0, 2)?;
            let mut b = placement(&mut pool, 5, 2)?;
            (a.len, b.len) = (10, 64);
            let out = adapter.verify_device(&mut [(&mut a, &[1][..]), (&mut b, &[2, 3][..])], false, &pool)?
                .context("decode logits")?;
            assert_eq!((out.rows, a.len, b.len), (3, 11, 66));
            let step = Step { mode: VerifyMode::Decode, rows: 3, capacity: 64 };
            assert_eq!(calls(adapter), [Call::Verify(step, vec![(0, 10, 1), (5, 64, 2)]), Call::Complete]);
            // Speculative: no frontier moves and no completion until accept.
            adapter.verify_device(&mut [(&mut a, &[4, 5, 6][..])], true, &pool)?;
            assert_eq!(a.len, 11);
            let step = Step { mode: VerifyMode::Verify, rows: 3, capacity: 64 };
            assert_eq!(calls(adapter), [Call::Verify(step, vec![(0, 11, 3)])]);
            adapter.score_device(&mut [(&mut a, &[7][..])], &pool)?;
            let step = Step { mode: VerifyMode::Score, rows: 1, capacity: 64 };
            assert_eq!(calls(adapter), [Call::Verify(step, vec![(0, 11, 1)]), Call::Complete]);
            // Refusals before any native call: over DECODE_ROWS, empty rows, past pages or context.
            let mut wide = placement(&mut pool, 2, 3)?;
            assert!(adapter.verify_device(&mut [(&mut wide, &[0; 65][..])], false, &pool).is_err());
            assert!(adapter.verify_device(&mut [(&mut a, &[][..])], false, &pool).is_err());
            a.len = 127;
            assert!(adapter.verify_device(&mut [(&mut a, &[1, 2][..])], false, &pool).is_err());
            assert!(calls(adapter).is_empty());
            assert!(adapter.verify_device(&mut [], false, &pool)?.is_none());
            Ok(())
        })
    }

    #[test]
    fn accept_hands_kept_rows_to_the_replay_commit_and_cancel_drops_replay() -> Result<()> {
        with_adapter(4, 1, |adapter| {
            let mut pool = RefPagePool::new(64, 64);
            let mut a = placement(&mut pool, 2, 2)?;
            let mut b = placement(&mut pool, 7, 2)?;
            (a.len, b.len) = (20, 30);
            let (ra, rb) = ([1, 2, 3, 4], [5, 6]);
            let (mut da, mut db) = (NoDraft, NoDraft);
            #[allow(clippy::too_many_arguments)]
            fn verified<'p>(a: &'p mut Placement, b: &'p mut Placement, da: &'p mut NoDraft, db: &'p mut NoDraft,
                ra: &'p [u32], rb: &'p [u32], ka: Option<usize>, kb: Option<usize>)
                -> [common::Verified<'p, Placement, NoDraft, ()>; 2] {
                [common::Verified { placement: a, seq: da, start: 20, history: (), rows: ra, first_row: 0,
                    kept: ka.map(|n| (n, 9)), finished: false, neural: false },
                 common::Verified { placement: b, seq: db, start: 30, history: (), rows: rb, first_row: 4,
                    kept: kb.map(|n| (n, 9)), finished: false, neural: false }]
            }
            let mut round = verified(&mut a, &mut b, &mut da, &mut db, &ra, &rb, Some(3), None);
            adapter.accept(&mut round, true)?;
            drop(round);
            assert_eq!((a.len, b.len), (23, 30));
            assert_eq!(calls(adapter), [Call::Accept(vec![
                Kept { slot: 2, first_row: 0, rows: 4, kept: Some(3) },
                Kept { slot: 7, first_row: 4, rows: 2, kept: None }]), Call::Complete]);
            // A keep outside its verified rows is refused before any commit.
            for (ka, kb) in [(Some(0), None), (Some(5), None), (Some(1), Some(3))] {
                let mut round = verified(&mut a, &mut b, &mut da, &mut db, &ra, &rb, ka, kb);
                assert!(adapter.accept(&mut round, true).is_err(), "{ka:?} {kb:?}");
            }
            let mut round = verified(&mut a, &mut b, &mut da, &mut db, &ra, &rb, Some(1), Some(1));
            round[1].first_row = 3;
            assert!(adapter.accept(&mut round, true).is_err(), "rows must tile the verify step");
            drop(round);
            assert!(calls(adapter).is_empty());
            adapter.cancel(&b)?;
            assert_eq!(calls(adapter), [Call::Cancel(7)]);
            Ok(())
        })
    }

    #[test]
    fn drafter_calls_are_refused_and_geometry_is_the_resolved_shape() -> Result<()> {
        with_adapter(4, 1, |adapter| {
            let g = adapter.geometry();
            assert_eq!((g.family, g.vocab_size, g.decode_rows, g.slots, g.prefill_rows, g.max_context),
                ("ling3", adapter.cfg.vocab, 64, 16, 3072, 1 << 18));
            assert_eq!(adapter.message_starts(), ["<role>"]);
            assert!(adapter.packed_limits().is_none(), "packed prefill stays refused");
            assert!(adapter.prefill_draft(&Placement::default(), 0, &[], None, &mut NoDraft).is_err());
            Ok(())
        })
    }
}
