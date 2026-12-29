//! Ling adapter over the shared request scheduler (`qwen::scheduler::schedule`)
//! and the shared multi-wave prefill pipeline, Ergo's seam: the family owns an
//! [`Execution`] (rank weights, KDA/MLA owners, streams, peer exchange, graph
//! banks) and [`Adapter`] implements `Backend` and `PrefillHooks` over it. The
//! adapter never chooses placements, programs or routes; it checks frontiers
//! and row bounds and orders the calls.
//!
//! Decode programs run at the resolved `DECODE_ROWS` capacity whatever the live
//! row count ([`Step::capacity`]), so a speculative verify is bitwise the
//! decode it replaces. Verify writes KDA replay records; [`NextnExecution::accept`]
//! commits each sequence's kept rows into its recurrent state and conv tails,
//! and [`NextnExecution::cancel`] drops a request's unaccepted replay.
//!
//! The native NextN drafter (L10a, [`super::mtp`]) is the one admitted drafter:
//! [`LingDraft`] holds each request's anchor; every target row it commits (prefill,
//! decode, scoring, the kept rows of a verify) updates the NextN cache canonically,
//! and each round's chains are rolled back before the verify. Packed
//! prefill requires an executor with per-segment MLA tables and KDA state.
//! The native executor admits one sequence per unit and stays on its exact path.
pub use super::prefix::Placement;
#[cfg(test)]
use crate::shared::decode_graph::census::LaunchCoverage;
#[cfg(test)]
use std::ops::Range;
use super::{mtp::{Catchup, MtpPages, Propose, Source}, options::Resolved, prefix::LingPrefix, state::{KdaBank, MlaBank}};
use crate::shared::{
    prefill_packing::{self, Limits, MemberOutcome, TableBudget},
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment},
    prefix::{HostCopyEngine, PrefixArgs, Reader},
    probe,
    qwen::{scheduler as common, Encoder},
    token_io::{DeviceLogits, RowSelect, SelectBatch, SelectPlacement, TokenSelector},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaAdmission, MediaKeys, RequestMedia},
    prefix::{PrefixCache, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ling3::{families::ling3::cache, families::ling3::Ling3Config};
use std::{cell::RefCell, path::Path, rc::Rc, sync::Mutex};

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;
/// Prefix-cache message boundaries: the Ling chat template opens every turn with `<role>`.
const MESSAGE_STARTS: [&str; 1] = ["<role>"];

pub use crate::shared::speculation::nextn::{Kept, Step, VerifyMode};
use crate::shared::speculation::nextn::Execution as NextnExecution;
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, SealSite};

/// The native executor. Each hook enqueues real work on the rank owners and
/// returns without a host wait inside a prefill unit; `verify` joins the ranks
/// before returning a selectable head; `complete` is the shared cache's
/// observation boundary.
pub trait Execution<'a>: NextnExecution<'a, Placement> {
    fn seal_committed(&mut self, _: &[BmsSeal]) -> Result<()> { anyhow::bail!("Ling BMS sealer absent") }
    fn discard_staged(&mut self, _: usize, _: usize, _: usize) -> Result<()> {
        anyhow::bail!("Ling BMS rollback absent")
    }
    fn poll_idle(&mut self) -> Result<()> { Ok(()) }
    /// Embed `tokens` at positions from `p.len + unit.rows.start`. `end` is
    /// the absolute frontier of the whole call, including subsequent waves.
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32], end: usize) -> Result<()>;
    /// Number of full-context MLA table rows admitted per unit for unrestricted
    /// packing. Only opt in with qualified per-segment KDA and MLA programs.
    fn packed_members(&self) -> usize { 1 }
    fn begin_packed(&mut self, _: &Unit, _: &super::execution::Tables, _: &[u32]) -> Result<()> {
        bail!("Ling execution does not support segmented prefill")
    }
    fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits>;
    /// The canonical NextN catch-up of committed target rows whose final-normed hidden rows
    /// are in `source` (the prefill capture, or the last verify's rows).
    fn mtp_update(&mut self, _: Source, _: &[Catchup]) -> Result<()> { bail!("Ling has no admitted drafter") }
}

/// A request's NextN state: the anchor, the token the next chain starts from (the
/// first sampled token after prefill, then each round's correction or bonus).
#[derive(Default)]
pub struct LingDraft {
    anchor: Option<u32>,
}
impl common::DraftState for LingDraft {
    fn pending_rows(&self) -> usize { usize::from(self.anchor.is_some()) }
    fn close(&mut self, token: u32) { self.anchor = Some(token); }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub unit_rows: usize,
    pub waves: usize,
    pub context: usize,
    pub slots: usize,
    pub decode_rows: usize,
    pub host_prefix_bytes: u64,
    pub record: cuteafd_core::MlaKvLayout,
    #[cfg(test)]
    pub(super) bms_restore: Option<super::golden::BmsRestore>,
    pub mtp: usize,
    pub kda_state: cache::KdaState,
    /// [`super::rope::Rope::identity`] of the launch, named in every snapshot identity.
    pub rope: Option<[u64; 2]>,
}

impl Shape {
    pub fn new(resolved: &Resolved, host_prefix_bytes: u64) -> Result<Self> {
        let shape = Self {
            #[cfg(test)]
            bms_restore: resolved.bms_restore,
            unit_rows: usize::try_from(resolved.prefill.unit_rows)?,
            waves: usize::try_from(resolved.prefill.waves)?, context: resolved.context,
            slots: resolved.concurrency, decode_rows: resolved.decode_rows, host_prefix_bytes,
            record: resolved.record, mtp: resolved.mtp, kda_state: resolved.kda_state, rope: resolved.rope.identity()? };
        shape.validate()?;
        Ok(shape)
    }

    fn validate(self) -> Result<()> {
        ensure!(!self.record.is_bms() || self.mtp == 0, "Ling BMS does not support NextN");
        #[cfg(test)]
        let qualifying = self.bms_restore.is_some() && self.decode_rows == PAGE_ROWS;
        #[cfg(not(test))]
        let qualifying = false;
        ensure!(!self.record.is_bms() || qualifying, "Ling BMS needs end-to-end qualification");
        ensure!(self.unit_rows > 0 && self.unit_rows <= cuteafd_ffi::ling3::MAX_PREFILL_ROWS
            && self.unit_rows % PAGE_ROWS == 0 && (1..=super::options::MAX_WAVES as usize).contains(&self.waves)
            && self.context > 0 && (1..=64).contains(&self.slots)
            && matches!(self.decode_rows as u64, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS)
            && self.slots <= self.decode_rows,
            "Ling runtime shape {self:?} differs from the admitted lane capacities");
        Ok(())
    }

    pub(super) fn check_rank(self, state: &super::state::StateLayout, mla: &super::state::PageLayout) -> Result<()> {
        ensure!(state.slots() == self.slots && state.decode_rows() == self.decode_rows
            && state.kda().state == self.kda_state, "Ling KDA rank capacity or precision differs from launch");
        ensure!(mla.record() == self.record && mla.pages() >= self.context.div_ceil(PAGE_ROWS),
            "Ling MLA rank format or capacity differs from launch");
        Ok(())
    }

    fn units(self, start: usize, rows: usize, layers: usize) -> Result<Vec<Unit>> {
        crate::shared::bms_seal::call_units(self.record.is_bms(), start, rows, self.unit_rows, self.waves, layers)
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

/// Every row of a non-speculative step as NextN catch-ups (rows packed in sequence order).
fn catchups(sequences: &[(&mut Placement, &[u32])]) -> Vec<Catchup> {
    let mut first = 0;
    sequences.iter().map(|(p, tokens)| {
        let catchup = Catchup { slot: p.slot, start: p.len, tokens: tokens.to_vec(), first };
        first += tokens.len();
        catchup
    }).collect()
}

/// The kept rows of one speculative verify, checked before any native commit.
fn kept_rows(verified: &[common::Verified<'_, Placement, LingDraft, ()>], decode_rows: usize) -> Result<Vec<Kept>> {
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

enum Input<'p> {
    Single(&'p Placement),
    Packed(&'p super::execution::Tables),
}

enum PrefillSink<'s> {
    Last,
    Scoring(probe::ScoringRows<'s>),
    Packed(&'s mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome, &'s mut Vec<Result<()>>),
}

struct Hooks<'a, 'e, 'p, 's, E: Execution<'a>> {
    execution: &'e mut E,
    input: Input<'p>,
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
        match self.input {
            Input::Single(p) => self.execution.begin_prefill_unit(unit, p, &self.tokens[unit.rows.clone()],
                p.len.checked_add(self.tokens.len()).context("Ling prefill frontier overflow")?),
            Input::Packed(tables) => self.execution.begin_packed(unit, tables, self.tokens),
        }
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
        let local = |at: usize| at - unit.rows.start;
        match &mut self.sink {
            PrefillSink::Packed(on_logits, outcomes) => {
                **outcomes = prefill_packing::finish_members_selected(unit.segments.len(),
                    |i| unit.segments[i].head, |i| {
                        let end = unit.segments[i].rows.end;
                        self.execution.head(unit, end - 1..end)
                    }, *on_logits)?;
            }
            _ if first >= end => return Ok(()),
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
pub struct Owners<'a> {
    pub kda: Vec<Rc<KdaBank<'a>>>,
    pub mla: Vec<Rc<MlaBank<'a>>>,
    /// Per rank: the lane streams prefix copies are ordered against.
    pub readers: Vec<Vec<Reader>>,
    /// The native NextN drafter's pages, snapshotted beside the target's.
    pub mtp: Option<Rc<MtpPages<'a>>>,
}

pub struct Adapter<'r, 'a, E: Execution<'a>> {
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
    pub fn new(cfg: &'r Ling3Config, owners: Owners<'a>, execution: E, shape: Shape) -> Result<Self> {
        shape.validate()?;
        ensure!(shape.mtp == execution.drafter() && owners.mtp.is_some() == (shape.mtp > 0),
            "Ling NextN pages and execution must be admitted together");
        let ranks = owners.kda.len();
        ensure!(matches!(ranks, 1 | 2) && owners.mla.len() == ranks && owners.readers.len() == ranks,
            "Ling adapter rank owners differ from the runtime shape");
        for (kda, mla) in owners.kda.iter().zip(&owners.mla) {
            shape.check_rank(kda.layout(), mla.layout())?;
        }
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

    /// `waves` units in flight: the launch's, or fewer for the golden.
    fn prefill(&self, p: &mut Placement, tokens: &[u32], waves: usize, logit_rows: usize, sink: PrefillSink<'_>)
        -> Result<Option<DeviceLogits>> {
        ensure!(logit_rows <= tokens.len() && (!matches!(sink, PrefillSink::Last) || logit_rows <= 1),
            "Ling prefill logit extent");
        let end = p.len.checked_add(tokens.len()).context("Ling prefill frontier overflow")?;
        ensure!(end <= self.shape.context && end.div_ceil(PAGE_ROWS) <= p.pages.len(),
            "Ling prefill outside its pages or context");
        if tokens.is_empty() { return Ok(None); }
        ensure!((1..=self.shape.waves).contains(&waves), "Ling prefill of {waves} units in flight, {} admitted",
            self.shape.waves);
        let units = Shape { waves, ..self.shape }.units(p.len, tokens.len(), self.cfg.layers)?;
        let logits = self.submit(|execution| {
            let mut hooks = Hooks { execution, input: Input::Single(p), tokens, logit_rows, head_rows: self.shape.decode_rows,
                sink, logits: None, library: self.library };
            prefill_pipeline::run_prefill_units(&mut hooks, &units, waves)?;
            let logits = hooks.logits.take();
            drop(hooks);
            if execution.drafter() > 0 {
                execution.mtp_update(Source::Prefill, &[Catchup { slot: p.slot, start: p.len, tokens: tokens.to_vec(),
                    first: 0 }])?;
            }
            execution.complete()?;
            Ok(logits)
        })?;
        p.len = end;
        Ok(logits)
    }

    /// The golden's prefill: `waves` units in flight, and the logits of the last `rows` rows
    /// handed to `consumer` at positions `0..rows`.
    pub(super) fn prefill_rows(&self, p: &mut Placement, tokens: &[u32], waves: usize, rows: usize,
        consumer: &dyn probe::RowConsumer, pool: &RefPagePool) -> Result<()> {
        validate_append(pool, p, tokens.len())?;
        self.prefill(p, tokens, waves, rows, PrefillSink::Scoring(probe::ScoringRows { consumer, position: 0 }))?;
        Ok(())
    }

    /// The cache owners, for the golden to read a sequence's state back.
    pub(super) fn owners(&self) -> &Owners<'a> { &self.owners }
    pub(super) fn replayed(&self) -> u64 { self.execution.borrow().replayed() }
    /// The prefix cache over these owners with at most `host_bytes` of host tier. The page pool
    /// and marks are the launch's own, so only one cache over them may live at a time.
    pub(super) fn cache_with_host(&self, args: &PrefixArgs, lanes: usize, host_bytes: u64)
        -> Result<(LingPrefix<'a>, PrefixCache<HostCopyEngine<'a>, ()>)> {
        LingPrefix::create_cache(self.cfg, self.shape.context, self.shape.rope, self.owners.kda.clone(), self.owners.mla.clone(),
            self.owners.readers.clone(), self.owners.mtp.clone(), args, lanes, host_bytes)
    }
    pub(super) fn host_prefix_bytes(&self) -> u64 { self.shape.host_prefix_bytes }
    pub(super) fn config(&self) -> &Ling3Config { self.cfg }

    /// Each sequence's NextN chain at its frontier from its anchor (`depth` 0: none).
    fn propose(&self, sequences: &[common::DraftSeq<'_, Placement, LingDraft>],
        select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>) -> Result<Vec<Vec<u32>>> {
        ensure!(!self.shape.record.is_bms(), "Ling BMS does not support NextN");
        let depth = self.execution.borrow().drafter();
        ensure!(depth > 0, "Ling has no admitted drafter");
        let proposals = sequences.iter().map(|s| -> Result<Propose> {
            ensure!(s.depth <= depth, "Ling NextN chain of {} drafts exceeds its {depth}-draft block", s.depth);
            Ok(Propose { slot: s.placement.slot, frontier: s.placement.len, depth: s.depth,
                anchor: if s.depth == 0 { 0 } else { s.seq.anchor.context("Ling NextN chain without an anchor")? } })
        }).collect::<Result<Vec<_>>>()?;
        self.submit(|e| e.mtp_draft(&proposals, select))
    }

    fn verify(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool, eager: bool, pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        if sequences.is_empty() { return Ok(None); }
        let mut rows = 0usize;
        for (index, (p, tokens)) in sequences.iter().enumerate() {
            validate_append(pool, p, tokens.len())?;
            let end = p.len.checked_add(tokens.len()).context("Ling verify frontier overflow")?;
            ensure!(!tokens.is_empty() && end <= self.shape.context, "Ling verify rows outside the context");
            if self.shape.record.is_bms() {
                ensure!(tokens.len() <= PAGE_ROWS - p.len % PAGE_ROWS, "Ling BMS verify crosses an open page");
                let page = p.pages[p.len / PAGE_ROWS];
                ensure!(p.slot < self.shape.slots && sequences[..index].iter().all(|(other, _)|
                    other.slot != p.slot && other.pages[other.len / PAGE_ROWS] != page),
                    "Ling BMS verify needs distinct staged slots and writable pages");
            }
            rows = rows.checked_add(tokens.len()).context("Ling verify rows overflow")?;
        }
        ensure!(rows <= self.shape.decode_rows, "Ling verify of {rows} rows exceeds DECODE_ROWS {}",
            self.shape.decode_rows);
        let mode = if eager { VerifyMode::Score } else if speculative { VerifyMode::Verify } else { VerifyMode::Decode };
        let step = Step { mode, rows, capacity: self.shape.decode_rows };
        let logits = self.submit(|e| {
            let logits = e.verify(sequences, step)?;
            ensure!(logits.rows == rows, "Ling verify head row count differs");
            if !speculative {
                // Every row of a decode or scoring step is committed: the NextN cache follows.
                if e.drafter() > 0 { e.mtp_update(Source::Verify, &catchups(sequences))?; }
                e.complete()?;
            }
            Ok(logits)
        })?;
        if !speculative {
            for (p, tokens) in sequences.iter_mut() { p.len += tokens.len(); }
        }
        Ok(Some(logits))
    }
}

impl<'r, 'a, E: Execution<'a>> BmsPageSealer for Adapter<'r, 'a, E> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(self.shape.record.is_bms() && site == SealSite::Commit, "Ling requires a BMS commit seal");
        self.submit(|e| e.seal_committed(seals))
    }
}

impl<'r, 'a, E: Execution<'a>> common::Backend<'a> for Adapter<'r, 'a, E> {
    // Also enables the shared proposal clamp and page-bounded eager scoring.
    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> {
        self.shape.record.is_bms().then_some(self)
    }

    type Placement = Placement;
    type Draft = LingDraft;
    type History = ();
    type Coordinates = super::media::Positions;
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = LingPrefix<'a>;
    fn geometry(&self) -> common::Geometry {
        common::Geometry { family: "ling3", vocab_size: self.cfg.vocab, max_context: self.shape.context,
            slots: self.shape.slots, prefill_rows: self.shape.unit_rows * self.shape.waves,
            decode_rows: self.shape.decode_rows }
    }
    fn message_starts(&self) -> &[&str] { &MESSAGE_STARTS }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::LING_USER) }
    fn library(&self) -> &'a NativeLibrary { self.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        self.submit(|e| e.selector_ready(selector))
    }
    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        self.cache_with_host(args, lanes, self.shape.host_prefix_bytes)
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
    fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<Self::Coordinates> {
        super::media::Positions::from_request(tokens, job, media)
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement { slot: slot as usize, pages, len: 0, images: None }
    }
    fn bind_request(&self, p: &mut Placement, positions: Self::Coordinates, media: RequestMedia,
        tokens: &[u32], resume: usize) -> Result<()> {
        ensure!(media.spans().is_empty() || self.shape.mtp == 0, "Ling NextN requires text positions");
        p.bind(positions, media, tokens.len(), resume)
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> { self.execution.borrow().require_live() }
    fn poll_idle(&self) -> Result<()> { self.execution.borrow_mut().poll_idle() }
    fn log_table_stats(&self, _: &str) {}
    fn prefill_device(&self, p: &mut Placement, tokens: &[u32], rows: usize, pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        validate_append(pool, p, tokens.len())?;
        self.prefill(p, tokens, self.shape.waves, rows, PrefillSink::Last)
    }
    fn packed_limits(&self) -> Option<Limits> {
        let execution = self.execution.borrow();
        if self.shape.slots < 2 || execution.packed_members() < 2 || execution.drafter() > 0
            || self.shape.mtp > 0 || self.owners.mtp.is_some() || self.shape.record.is_bms() { return None; }
        let rows = self.shape.unit_rows.min(
            cuteafd_loader_ling3::families::ling3::workspace::KDA_CHUNK_ROWS as usize);
        Some(Limits { rows, chunk_rows: rows, max_context: self.shape.context, taps: None })
    }
    fn packed_table_budget(&self) -> Option<TableBudget> {
        self.packed_limits()?;
        let members = self.shape.slots.min(self.execution.borrow().packed_members());
        Some(TableBudget([members * self.shape.context.div_ceil(PAGE_ROWS), 0]))
    }
    // Tables::build pads all members to the widest page row. Charge a full
    // row per member, even when members share physical prefix pages.
    fn packed_table_entries(&self, _: &Placement, _: usize) -> [usize; 2] { [self.shape.context.div_ceil(PAGE_ROWS), 0] }
    fn prefill_packed(&self, sequences: &mut [common::PrefillSeq<'_, Placement, LingDraft>], pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome) -> Result<Vec<Result<()>>> {
        ensure!(!self.shape.record.is_bms(), "Ling BMS does not support packed prefill");
        let limits = self.packed_limits().context("Ling packed prefill is not admitted")?;
        let budget = self.packed_table_budget().context("Ling packed tables are not admitted")?;
        ensure!(sequences.len() >= 2 && budget.fits(sequences.iter().map(|s| self.packed_table_entries(s.placement, s.start + s.tokens.len()))),
            "Ling packed member count exceeds admitted tables or slots");
        let chunks = sequences.iter().map(|s| (s.start, s.tokens.len())).collect::<Vec<_>>();
        let segments = prefill_packing::plan(&chunks, &limits)?;
        let mut slots = std::collections::HashSet::new();
        let mut writes = std::collections::HashSet::new();
        let mut reads = std::collections::HashSet::new();
        let mut rows = Vec::new();
        let mut tokens = Vec::new();
        let mut unit = Unit::single(0..segments.last().context("empty Ling packed unit")?.end_row(), self.cfg.layers);
        for (sequence, (s, segment)) in sequences.iter().zip(segments).enumerate() {
            let p = &*s.placement;
            let end = s.start + s.tokens.len();
            ensure!(p.len == s.start && (s.next.is_none() || end < limits.max_context),
                "Ling packed member has a stale frontier or continuation beyond context");
            ensure!(!s.neural && p.images.is_none(), "Ling packing requires text without a drafter");
            ensure!(p.slot < self.shape.slots && slots.insert(p.slot), "Ling packed KDA slot invalid or repeated");
            validate_append(pool, p, s.tokens.len())?;
            let first = s.start / PAGE_ROWS;
            reads.extend(p.pages[..first].iter().copied());
            ensure!(p.pages[first..end.div_ceil(PAGE_ROWS)].iter().all(|id| writes.insert(*id)),
                "Ling packed MLA writes share a page");
            rows.push((p.slot, s.start, p.pages.as_slice(), s.tokens.len()));
            tokens.extend_from_slice(s.tokens);
            let terminal = s.next.is_none();
            unit.segments.push(UnitSegment { sequence, rows: segment.first..segment.end_row(),
                tokens: s.start..end, prompt_end: terminal, snapshot: false, head: terminal });
        }
        ensure!(reads.is_disjoint(&writes), "Ling packed MLA writes alias another prefix");
        let tables = super::execution::Tables::build(&rows)?;
        tables.check_unit(&unit)?;
        let outcomes = self.submit(|execution| {
            let mut outcomes = Vec::new();
            let mut hooks = Hooks { execution, input: Input::Packed(&tables), tokens: &tokens, logit_rows: 0,
                head_rows: self.shape.decode_rows, sink: PrefillSink::Packed(on_logits, &mut outcomes),
                logits: None, library: self.library };
            prefill_pipeline::run_prefill_units(&mut hooks, &[unit], 1)?;
            execution.complete()?;
            Ok(outcomes)
        })?;
        for s in sequences {
            s.placement.len += s.tokens.len();
            s.draft.anchor = s.next;
        }
        Ok(outcomes)
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, p: &mut Placement, tokens: &[u32], rows: usize, position: usize,
        probe: &probe::ProbeRef, pool: &RefPagePool) -> Result<Option<probe::ScoreLogits>> {
        validate_append(pool, p, tokens.len())?;
        if rows > 1 {
            self.prefill(p, tokens, self.shape.waves, rows,
                PrefillSink::Scoring(probe::ScoringRows { consumer: probe, position }))?;
            Ok(Some(probe::ScoreLogits::Recorded))
        } else {
            Ok(self.prefill(p, tokens, self.shape.waves, rows, PrefillSink::Last)?.map(probe::ScoreLogits::Device))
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
    fn prefill_draft(&self, _: &Placement, _: usize, _: &[u32], next: Option<u32>, draft: &mut LingDraft) -> Result<()> {
        // The chunk's NextN catch-up ran with the target prefill; the next chain starts at `next`.
        draft.anchor = next;
        Ok(())
    }
    fn draft(&self, sequences: &mut [common::DraftSeq<'_, Placement, LingDraft>], timing: &mut common::DraftTiming,
        selector: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        let begin = std::time::Instant::now();
        // Greedy chains (the release's NextN is a greedy proposer); the target verify samples.
        let drafts = self.propose(sequences, &mut |logits, positions| {
            let batch = SelectBatch { rows: positions.iter().map(|&position| RowSelect {
                sampling: cuteafd_core::TargetSamplingParams::greedy(), position, mask: None, logprob: false }).collect() };
            selector.select(logits, &batch)?.into_iter().map(|row| Ok(row?.token)).collect()
        })?;
        timing.steps += 1;
        timing.seconds += begin.elapsed().as_secs_f64();
        Ok(drafts)
    }
    fn accept(&self, verified: &mut [common::Verified<'_, Placement, LingDraft, ()>], speculative: bool) -> Result<()> {
        if speculative {
            let kept = kept_rows(verified, self.shape.decode_rows)?;
            // Each sequence's kept rows (anchor and accepted drafts) are committed target rows.
            let catchups: Vec<Catchup> = verified.iter().filter_map(|v| v.kept.map(|(rows, _)| Catchup {
                slot: v.placement.slot, start: v.start, tokens: v.rows[..rows].to_vec(), first: v.first_row })).collect();
            self.submit(|e| {
                if e.drafter() > 0 && !catchups.is_empty() { e.mtp_update(Source::Verify, &catchups)?; }
                e.accept(&kept)?;
                if !self.shape.record.is_bms() { return e.complete(); }
                // The verify and KDA commit are queued. Attempt every rejected suffix
                // before closing the graph cycle, even if one discard fails. complete()
                // orders the step but need not drain it. Any error escapes submit, which
                // retires and drains the engine before we can publish lengths or anchors.
                let mut failures = Vec::new();
                for v in verified.iter() {
                    let accepted = v.kept.map_or(0, |(rows, _)| rows);
                    if accepted == v.rows.len() { continue; }
                    let slot = v.placement.slot;
                    if let Err(error) = e.discard_staged(slot, v.start + accepted, v.rows.len() - accepted) {
                        failures.push(format!("discard slot {slot} failed ({error:#})"));
                    }
                }
                if let Err(error) = e.complete() {
                    failures.push(format!("complete failed ({error:#})"));
                }
                ensure!(failures.is_empty(), "Ling BMS acceptance failed ({})", failures.join(", "));
                Ok(())
            })?;
        }
        for v in verified.iter_mut() {
            v.placement.len = v.start + v.kept.map_or(0, |(rows, _)| rows);
            if let Some((_, token)) = v.kept { v.seq.anchor = Some(token); }
        }
        Ok(())
    }
    fn cancel(&self, p: &Placement) -> Result<()> {
        self.submit(|e| {
            e.cancel(p)?;
            e.mtp_discard(p.slot)
        })
    }
}

impl<'a, E: Execution<'a>> Drop for Adapter<'_, 'a, E> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.execution.get_mut().shutdown(), "Ling engine terminal teardown");
    }
}

/// The shared scheduler over `adapter`: lanes, commits, pacing, prefix and readiness.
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
    gpu_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let coverage = adapter.execution.borrow().coverage();
    let _coverage_session = coverage.as_deref().map(|coverage| coverage.session());
    let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, max_sequences);
    let drafts = match adapter.execution.borrow().drafter() {
        0 => common::Drafts::None,
        depth => common::Drafts::Neural { depth },
    };
    common::schedule(adapter, snapshot, receive, stats, max_sequences, drafts, draft_length, eos, decode_share, prefix, loop_abort, select,
        &mut media, None, gpu_turn, initialized)
}

#[cfg(test)]
mod parity;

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
        Discard(usize, usize, usize),
        Shutdown,
        Seal(Vec<BmsSeal>),
        Cancel(usize),
        Complete,
        PollIdle,
        MtpUpdate(Source, Vec<Catchup>),
        MtpDraft(Vec<Propose>),
        MtpDiscard(usize),
    }

    /// A NextN cache on the host model: records name their inputs, so a test compares the
    /// cache the adapter's calls leave with the teacher-forced one.
    struct HostMtp {
        pages: crate::shared::speculation::nextn::NextnPages,
        model: crate::shared::speculation::nextn::host::Model,
    }

    /// Records every call; dense layers are local, routed layers go to Sparks.
    struct Recorder<'a> {
        library: &'a NativeLibrary,
        dense: usize,
        calls: Vec<Call>,
        fail_discard: Option<usize>,
        fail_complete: bool,
        retired: bool,
        mtp: Option<HostMtp>,
        /// What each row of the prefill capture and of the last verify's hidden plane holds:
        /// `(slot, position)` of the target row, as the device planes would.
        prefill_plane: Vec<Option<(usize, usize)>>,
        verify_plane: Vec<(usize, usize)>,
    }

    fn logits(rows: usize) -> DeviceLogits {
        DeviceLogits { ptr: std::ptr::null(), rows, vocab: 8, stride: 8, stream: std::ptr::null_mut(), greedy: None }
    }

    impl<'a> NextnExecution<'a, Placement> for Recorder<'a> {
        type Ticket = (usize, usize);
        fn library(&self) -> &'a NativeLibrary { self.library }
        fn require_live(&self) -> Result<()> {
            ensure!(!self.retired, "Ling recorder retired");
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            self.retired = true;
            self.calls.push(Call::Shutdown);
            Ok(())
        }
        fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> { Ok(()) }
        fn route(&self, layer: usize) -> FfnRoute { if layer < self.dense { FfnRoute::Local } else { FfnRoute::Spark } }
        fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
        fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
        fn coverage(&self) -> Option<Rc<LaunchCoverage>> { None }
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
            ensure!(!self.fail_complete, "injected completion error");
            Ok(())
        }
        fn drafter(&self) -> usize { if self.mtp.is_some() { super::super::mtp::DRAFTS } else { 0 } }
        fn mtp_draft(&mut self, proposals: &[Propose], _: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>)
            -> Result<Vec<Vec<u32>>> {
            self.calls.push(Call::MtpDraft(proposals.to_vec()));
            let HostMtp { pages, model } = self.mtp.as_mut().context("no drafter")?;
            proposals.iter().map(|p| if p.depth == 0 { Ok(vec![]) }
                else { model.draft(pages, p.slot, p.frontier, p.anchor, p.depth) }).collect()
        }
        fn mtp_discard(&mut self, slot: usize) -> Result<()> {
            if let Some(HostMtp { pages, .. }) = self.mtp.as_mut() {
                self.calls.push(Call::MtpDiscard(slot));
                pages.discard(slot)?;
            }
            Ok(())
        }
    }

    impl<'a> Execution<'a> for Recorder<'a> {
        fn seal_committed(&mut self, seals: &[BmsSeal]) -> Result<()> {
            self.calls.push(Call::Seal(seals.to_vec()));
            Ok(())
        }
        fn discard_staged(&mut self, slot: usize, start: usize, rows: usize) -> Result<()> {
            self.calls.push(Call::Discard(slot, start, rows));
            ensure!(self.fail_discard != Some(slot), "injected discard error");
            Ok(())
        }
        fn poll_idle(&mut self) -> Result<()> { self.calls.push(Call::PollIdle); Ok(()) }
        fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32], _: usize) -> Result<()> {
            self.calls.push(Call::Begin { unit: unit.index, rows: unit.rows.clone(), start: p.len, tokens: tokens.len() });
            if unit.index == 0 { self.prefill_plane.clear(); }
            self.prefill_plane.resize(self.prefill_plane.len().max(unit.rows.end), None);
            for row in unit.rows.clone() { self.prefill_plane[row] = Some((p.slot, p.len + row)); }
            Ok(())
        }
        fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits> {
            self.calls.push(Call::Verify(step, sequences.iter().map(|(p, t)| (p.slot, p.len, t.len())).collect()));
            self.verify_plane = sequences.iter().flat_map(|(p, t)| (0..t.len()).map(|j| (p.slot, p.len + j))).collect();
            Ok(logits(step.rows))
        }
        fn mtp_update(&mut self, source: Source, catchups: &[Catchup]) -> Result<()> {
            self.calls.push(Call::MtpUpdate(source, catchups.to_vec()));
            let HostMtp { pages, model } = self.mtp.as_mut().context("no drafter")?;
            let plane: Vec<Option<(usize, usize)>> = match source {
                Source::Prefill => self.prefill_plane.clone(),
                Source::Verify => self.verify_plane.iter().copied().map(Some).collect(),
            };
            for c in catchups {
                if c.start == 0 { pages.reset(c.slot)?; }
                for offset in (0..c.tokens.len()).step_by(pages.step_rows()) {
                    let end = (offset + pages.step_rows()).min(c.tokens.len());
                    // Read the hidden plane at the catch-up's own packed rows, as the device does.
                    let hidden = |n: usize| -> Result<nextn_host::Source> {
                        let (slot, position) = plane.get(c.first + offset + n).copied().flatten()
                            .context("catch-up row outside its hidden plane")?;
                        ensure!(slot == c.slot, "catch-up of slot {} reads slot {slot}'s hidden row", c.slot);
                        Ok(nextn_host::Source::Target(position))
                    };
                    model.update_from(pages, c.slot, c.start + offset, &c.tokens[offset..end], hidden)?;
                }
            }
            Ok(())
        }
    }

    const SHAPE: Shape = Shape { bms_restore: None, unit_rows: 1024, waves: 3, context: 1 << 18, slots: 16, decode_rows: 64,
        host_prefix_bytes: 0, mtp: 0, record: cuteafd_core::MlaKvLayout::Fp8, kda_state: cache::KdaState::F32, rope: None };

    #[test]
    fn bms_prefill_cuts_the_resumed_page_before_interleaving() -> Result<()> {
        let shape = Shape { record: cuteafd_core::MlaKvLayout::I4m, ..SHAPE };
        assert!(shape.validate().is_err(), "public BMS launches stay disabled");
        let units = shape.units(61, 2112, 72)?;
        assert_eq!(units.iter().map(|u| (u.rows.clone(), u.slot)).collect::<Vec<_>>(),
            [(0..3, 0), (3..1027, 1), (1027..2051, 2), (2051..2112, 0)]);
        assert_eq!(SHAPE.units(61, 2112, 72)?[0].rows, 0..1024);
        Ok(())
    }

    #[test]
    fn bms_verify_stops_at_page_and_rolls_back_before_seal() -> Result<()> {
        use crate::shared::bms_seal::{commit_seals, seal_commits};
        with_record(4, 1, false, cuteafd_core::MlaKvLayout::I4m, |adapter| {
            assert!(adapter.bms_pages());
            assert!(adapter.packed_limits().is_none());
            assert!(adapter.propose(&[], &mut |_, _| unreachable!()).unwrap_err().to_string().contains("NextN"));
            let mut pool = RefPagePool::new(64, 64);
            let mut p = placement(&mut pool, 2, 2)?;
            // The recorder bypasses Shape::validate at a chosen frontier to exercise
            // scheduling only. Public BMS launches remain refused and unqualified.
            p.len = 61;
            assert!(adapter.verify_device(&mut [(&mut p, &[1, 2, 3, 4])], true, &pool).is_err());
            let mut alias = placement(&mut pool, 2, 1)?;
            assert!(adapter.verify_device(&mut [(&mut p, &[1]), (&mut alias, &[2])], true, &pool).is_err());
            assert!(calls(adapter).is_empty());
            for (start, rows, kept) in [(61, &[1, 2, 3][..], None), (61, &[1, 2, 3], Some(2)), (63, &[5], Some(1))] {
                adapter.verify_device(&mut [(&mut p, rows)], true, &pool)?;
                adapter.accept(&mut [common::Verified { placement: &mut p, seq: &mut LingDraft::default(),
                    start, history: (), rows, first_row: 0, kept: kept.map(|n| (n, 9)), finished: false, neural: false }], true)?;
                let seals = commit_seals(2, &p.pages, PAGE_ROWS, start, p.len)?;
                seal_commits(adapter.bms_sealer().unwrap(), &seals)?;
                let events = calls(adapter);
                match kept {
                    None => assert_eq!(&events[2..], [Call::Discard(2, 61, 3), Call::Complete]),
                    Some(2) => assert_eq!(&events[2..], [Call::Discard(2, 63, 1), Call::Complete]),
                    _ => assert_eq!(&events[2..], [Call::Complete, Call::Seal(seals)]),
                }
            }
            assert_eq!(p.len, 64);
            Ok(())
        })
    }

    #[test]
    fn bms_discard_failure_finishes_cleanup_then_retires_without_publication() -> Result<()> {
        with_record(4, 1, false, cuteafd_core::MlaKvLayout::I4m, |adapter| {
            let mut pool = RefPagePool::new(64, 64);
            let mut a = placement(&mut pool, 2, 1)?;
            let mut b = placement(&mut pool, 7, 1)?;
            let (mut da, mut db) = (LingDraft::default(), LingDraft::default());
            adapter.verify_device(&mut [(&mut a, &[1, 2]), (&mut b, &[3])], true, &pool)?;
            {
                let mut recorder = adapter.execution.borrow_mut();
                recorder.fail_discard = Some(2);
                recorder.fail_complete = true;
            }
            let error = adapter.accept(&mut [
                common::Verified { placement: &mut a, seq: &mut da, start: 0, history: (), rows: &[1, 2],
                    first_row: 0, kept: Some((1, 9)), finished: false, neural: false },
                common::Verified { placement: &mut b, seq: &mut db, start: 0, history: (), rows: &[3],
                    first_row: 2, kept: None, finished: false, neural: false },
            ], true).unwrap_err();
            assert!(error.to_string().contains("discard slot 2 failed"));
            assert!(error.to_string().contains("injected completion error"));
            assert_eq!(&calls(adapter)[2..], [Call::Discard(2, 1, 1), Call::Discard(7, 0, 1),
                Call::Complete, Call::Shutdown]);
            assert_eq!((a.len, b.len, da.anchor, db.anchor), (0, 0, None, None));
            assert!(adapter.verify_device(&mut [(&mut a, &[4])], true, &pool).is_err());
            assert!(calls(adapter).is_empty());
            Ok(())
        })
    }

    #[test]
    fn idle_does_not_start_or_complete_a_step() -> Result<()> {
        with_adapter(4, 1, |adapter| {
            adapter.poll_idle()?;
            assert_eq!(adapter.execution.borrow().calls, [Call::PollIdle]);
            Ok(())
        })
    }

    fn with_adapter(layers: usize, dense: usize,
        test: impl for<'r, 'a> FnOnce(&Adapter<'r, 'a, Recorder<'a>>) -> Result<()>) -> Result<()> {
        with_drafter(layers, dense, false, test)
    }

    fn with_drafter(layers: usize, dense: usize, drafter: bool,
        test: impl for<'r, 'a> FnOnce(&Adapter<'r, 'a, Recorder<'a>>) -> Result<()>) -> Result<()> {
        with_record(layers, dense, drafter, SHAPE.record, test)
    }

    fn with_record(layers: usize, dense: usize, drafter: bool, record: cuteafd_core::MlaKvLayout,
        test: impl for<'r, 'a> FnOnce(&Adapter<'r, 'a, Recorder<'a>>) -> Result<()>) -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut cfg = super::super::options::tests::config();
        cfg.layers = layers;
        SHAPE.validate()?;
        let mtp = drafter.then(|| -> Result<HostMtp> {
            Ok(HostMtp { pages: crate::shared::speculation::nextn::NextnPages::new(256 * 64, SHAPE.slots, 16_384, 1,
                super::super::mtp::DRAFTS, SHAPE.decode_rows)?, model: Default::default() })
        }).transpose()?;
        let adapter = Adapter { cfg: &cfg, owners: Owners { kda: vec![], mla: vec![], readers: vec![], mtp: None },
            execution: RefCell::new(Recorder { library: &library, dense, calls: vec![], mtp, prefill_plane: vec![],
                verify_plane: vec![], fail_discard: None, fail_complete: false, retired: false }), library: &library,
            shape: Shape { record, ..SHAPE }, profile: RefCell::new([0.; 2]) };
        test(&adapter)
    }

    fn calls<'a>(adapter: &Adapter<'_, 'a, Recorder<'a>>) -> Vec<Call> {
        std::mem::take(&mut adapter.execution.borrow_mut().calls)
    }

    fn placement(pool: &mut RefPagePool, slot: usize, pages: usize) -> Result<Placement> {
        Ok(Placement { slot, pages: pool.alloc(pages)?, len: 0, images: None })
    }

    #[test]
    fn verify_mode_is_phase_static_and_scoring_eager() {
        use cuteafd_transport::ExpertV2SourceKind::*;
        assert_eq!(VerifyMode::Decode.source_kind(), Decode);
        assert_eq!(VerifyMode::Verify.source_kind(), MtpVerify);
        assert_eq!(VerifyMode::Score.source_kind(), Decode);
        use crate::shared::decode_graph::device::Cycle;
        for mode in [VerifyMode::Decode, VerifyMode::Verify, VerifyMode::Score] {
            assert_eq!(mode.graph_cycle(false), None);
        }
        assert_eq!(VerifyMode::Score.graph_cycle(true), None);
        assert_eq!(VerifyMode::Decode.graph_cycle(true), Some(Cycle::Decode));
        assert_eq!(VerifyMode::Verify.graph_cycle(true), Some(Cycle::Verify));
    }

    /// #838: both sections of a fidelity run scored through prefill waves. The decode section
    /// sends decode waves of at most `DECODE_ROWS` rows and the prefill section none.
    #[test]
    fn decode_scoring_sends_decode_waves_and_prefill_scoring_none() -> Result<()> {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use cuteafd_transport::ExpertV2SourceKind::Decode;
        with_adapter(4, 1, |adapter| {
            let section = |path: &str| -> Result<Vec<(cuteafd_transport::ExpertV2SourceKind, usize)>> {
                let mut pool = RefPagePool::new(64, 64);
                let mut p = placement(&mut pool, 0, 8)?;
                // No wanted position: nothing is read back from the recorder's logits.
                let probe = Some(Probe::new(ProbeSpec { score_from: Some(100), score_path: Some(path.into()),
                    score_positions: Some(vec![]), ..Default::default() }));
                let scored = probe::score(adapter.library, &probe, &[7; 400], 100, 3072, adapter.scoring_verify_capacity(),
                    None, true, false, &mut p,
                    |p, chunk, rows, position| adapter.prefill_scoring(p, chunk, rows, position, &probe, &pool),
                    |p, chunk| adapter.score_device(&mut [(p, chunk)], &pool)?.context("logits"))?;
                assert_eq!((scored, p.len), (300, 399));
                Ok(calls(adapter).into_iter().filter_map(|call| match call {
                    Call::Verify(step, _) => Some((step.mode.source_kind(), step.rows)),
                    _ => None,
                }).collect())
            };
            assert_eq!(section("decode")?, [(Decode, 64), (Decode, 64), (Decode, 64), (Decode, 64), (Decode, 43)]);
            assert_eq!(section("prefill")?, []);
            Ok(())
        })
    }

    #[test]
    fn shape_comes_from_the_resolved_launch_and_refuses_unexported_widths() -> Result<()> {
        let resolved = super::super::options::resolve(&clap_args(&[]), &super::super::options::tests::config(), 6)?;
        let shape = Shape::new(&resolved, 7)?;
        assert_eq!((shape.unit_rows, shape.waves, shape.decode_rows, shape.slots, shape.context),
            (2752, 3, 64, 16, 262_144), "Spark class banks take the wide prefill unit");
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

    /// The golden's prefill runs fewer units in flight than the launch, never more, and scores
    /// exactly the last rows at most `DECODE_ROWS` at a time.
    #[test]
    fn golden_prefill_takes_its_own_wave_count_and_scores_the_last_rows() -> Result<()> {
        struct Nothing;
        impl probe::RowConsumer for Nothing {
            fn wants(&self, position: usize) -> bool { assert!(position < 1100); false }
            fn row(&self, _: usize, _: &[f32]) -> Result<()> { unreachable!() }
        }
        with_adapter(3, 1, |adapter| {
            let mut pool = RefPagePool::new(128, 64);
            for waves in [1, 3] {
                let mut p = placement(&mut pool, 0, 47)?;
                adapter.prefill_rows(&mut p, &[7; 3000], waves, 1100, &Nothing, &pool)?;
                assert_eq!(p.len, 3000);
                let calls = calls(adapter);
                let second = calls.iter().position(|c| matches!(c, Call::Begin { unit: 1, .. })).unwrap();
                let first = calls.iter().position(|c| *c == Call::Commit(0)).unwrap();
                assert_eq!(first < second, waves == 1, "{waves} units in flight");
                let scored = calls.iter().filter_map(|c| match c { Call::Head(unit, rows) => Some((*unit, rows.clone())),
                    _ => None }).collect::<Vec<_>>();
                assert_eq!((scored.first(), scored.last()), (Some(&(1, 876..940)), Some(&(2, 896..952))));
                assert!(scored.iter().all(|(_, rows)| rows.len() <= 64));
                assert_eq!(scored.iter().map(|(_, rows)| rows.len()).sum::<usize>(), 1100);
            }
            let mut p = placement(&mut pool, 0, 2)?;
            for waves in [0, 4] { assert!(adapter.prefill_rows(&mut p, &[7; 64], waves, 1, &Nothing, &pool).is_err()); }
            assert!(calls(adapter).is_empty());
            Ok(())
        })
    }

    #[test]
    fn streamed_suffix_crosses_units_without_repeating_norm_or_losing_nextn_rows() -> Result<()> {
        use super::super::execution::prefill_norm_rows;
        for nextn in [false, true] {
            with_drafter(4, 1, nextn, |adapter| {
                let mut pool = RefPagePool::new(64, 64);
                let mut p = placement(&mut pool, 3, 35)?;
                let truth = nextn_host::tokens(2121);
                // Skip unit 0. Score 67 rows in unit 1 and 71 in unit 2.
                // No selected host reads: the recorder exposes no device pointers.
                let result = adapter.prefill_scoring(&mut p, &truth[..2119], 138, 1982, &None, &pool)?;
                assert!(matches!(result, Some(probe::ScoreLogits::Recorded)));
                let events = calls(adapter);
                let mut heads = Vec::new();
                let mut normalized = Vec::new();
                let mut open = None;
                for event in &events {
                    match event {
                        Call::End(unit) => open = Some(*unit),
                        Call::Head(unit, rows) => {
                            assert_eq!(open, Some(*unit));
                            heads.push((*unit, rows.clone()));
                            let base = unit * SHAPE.unit_rows;
                            let len = (p.len - base).min(SHAPE.unit_rows);
                            if let Some((first, count)) = prefill_norm_rows(len, rows, nextn)? {
                                normalized.extend(base + first..base + first + count);
                            }
                        }
                        Call::Commit(unit) => assert_eq!(open.take(), Some(*unit)),
                        Call::Verify(..) => panic!("scored prefill entered decode"),
                        _ => {}
                    }
                }
                assert_eq!(heads, [(1, 957..1021), (1, 1021..1024), (2, 0..64), (2, 64..71)]);
                assert_eq!(normalized, if nextn { vec![] } else { (1981..2119).collect::<Vec<usize>>() });
                assert_eq!(events.last(), Some(&Call::Complete));
                adapter.score_device(&mut [(&mut p, &truth[2119..2120])], &pool)?;
                let scored = calls(adapter);
                let Call::Verify(step, _) = &scored[0] else { panic!("missing scored step") };
                assert_eq!(step.mode.graph_cycle(true), None, "a warm one-row head must stay unused");
                if nextn {
                    assert_eq!(host_cache(adapter, 3)?, (nextn_host::cold(&truth[..2120]),
                        nextn_host::Source::Target(2119)));
                }
                Ok(())
            })?;
        }
        Ok(())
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
            let (mut da, mut db) = (LingDraft::default(), LingDraft::default());
            #[allow(clippy::too_many_arguments)]
            fn verified<'p>(a: &'p mut Placement, b: &'p mut Placement, da: &'p mut LingDraft, db: &'p mut LingDraft,
                ra: &'p [u32], rb: &'p [u32], ka: Option<usize>, kb: Option<usize>)
                -> [common::Verified<'p, Placement, LingDraft, ()>; 2] {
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

    /// One speculative round of `p` through the adapter: chain `depth` drafts from the anchor,
    /// verify the anchor and `depth` rows (the first `accepted` the true continuation), keep the
    /// anchor and the accepted rows with the true next token as the correction or bonus.
    #[allow(clippy::too_many_arguments)]
    fn round<'a>(adapter: &Adapter<'_, 'a, Recorder<'a>>, pool: &RefPagePool, p: &mut Placement, draft: &mut LingDraft,
        truth: &[u32], depth: usize, accepted: usize) -> Result<()> {
        let anchor = draft.anchor.context("anchor")?;
        let drafts = adapter.propose(&[common::DraftSeq { placement: &*p, seq: draft, depth }], &mut |_, _| unreachable!())?;
        assert_eq!(drafts[0].len(), depth, "the chain proposes its depth");
        let start = p.len;
        assert_eq!(truth[start], anchor);
        let rows: Vec<u32> = std::iter::once(anchor).chain((0..depth).map(|i|
            if i < accepted { truth[start + 1 + i] } else { u32::MAX - i as u32 })).collect();
        adapter.verify_device(&mut [(&mut *p, &rows[..])], true, pool)?;
        let mut verified = [common::Verified { placement: &mut *p, seq: &mut *draft, start, history: (), rows: &rows,
            first_row: 0, kept: Some((accepted + 1, truth[start + accepted + 1])), finished: false, neural: true }];
        adapter.accept(&mut verified, true)
    }

    fn host_cache<'a>(adapter: &Adapter<'_, 'a, Recorder<'a>>, slot: usize)
        -> Result<(Vec<(nextn_host::Source, u32, usize)>, nextn_host::Source)> {
        let e = adapter.execution.borrow();
        let HostMtp { pages, model } = e.mtp.as_ref().context("drafter")?;
        Ok((model.canonical(pages, slot)?, model.pending(pages, slot)?))
    }

    use crate::shared::speculation::nextn::host as nextn_host;

    /// The NextN cache follows every committed target row through the adapter: two prefill
    /// calls, rounds of k = 0, partial and full acceptance at every chain width, a plain
    /// decode and a scored step. It always equals the teacher-forced cold cache, with the
    /// last committed row pending; no rejected draft survives a round.
    #[test]
    fn nextn_cache_equals_the_teacher_forced_cache_after_any_acceptance() -> Result<()> {
        with_drafter(4, 1, true, |adapter| {
            let truth = nextn_host::tokens(600);
            let mut pool = RefPagePool::new(64, 64);
            let mut p = placement(&mut pool, 3, 9)?;
            let mut draft = LingDraft::default();
            adapter.prefill_device(&mut p, &truth[..100], 1, &pool)?;
            adapter.prefill_device(&mut p, &truth[100..130], 1, &pool)?;
            assert_eq!(calls(adapter).iter().filter_map(|c| match c {
                Call::MtpUpdate(source, catchups) => Some((*source, catchups[0].start, catchups[0].tokens.len())),
                _ => None }).collect::<Vec<_>>(), [(Source::Prefill, 0, 100), (Source::Prefill, 100, 30)]);
            adapter.prefill_draft(&p, 100, &truth[100..130], Some(truth[130]), &mut draft)?;
            assert_eq!(common::DraftState::pending_rows(&draft), 1);
            for (depth, accepted) in [(3, 0), (3, 2), (3, 3), (1, 0), (1, 1), (2, 1), (2, 2), (3, 1), (3, 3), (3, 0)] {
                round(adapter, &pool, &mut p, &mut draft, &truth, depth, accepted)
                    .with_context(|| format!("depth {depth} accepted {accepted}"))?;
                assert_eq!(draft.anchor, Some(truth[p.len]));
                assert_eq!(host_cache(adapter, 3)?, (nextn_host::cold(&truth[..p.len]), nextn_host::Source::Target(p.len - 1)),
                    "depth {depth} accepted {accepted}");
            }
            // A round's calls: chain, verify, then the kept rows' catch-up before the replay commit.
            let round_calls = calls(adapter);
            let tail = &round_calls[round_calls.len() - 5..];
            assert!(matches!(&tail[0], Call::MtpDraft(p) if p[0].depth == 3 && p[0].slot == 3));
            assert!(matches!(&tail[2], Call::MtpUpdate(Source::Verify, c) if c[0].tokens.len() == 1 && c[0].first == 0));
            assert!(matches!(tail[3], Call::Accept(_)) && tail[4] == Call::Complete);
            // A plain decode row and a scored row are committed rows too.
            let at = p.len;
            adapter.verify_device(&mut [(&mut p, &truth[at..at + 1])], false, &pool)?;
            adapter.score_device(&mut [(&mut p, &truth[at + 1..at + 2])], &pool)?;
            assert_eq!(host_cache(adapter, 3)?, (nextn_host::cold(&truth[..p.len]), nextn_host::Source::Target(p.len - 1)));
            let decode = calls(adapter);
            assert!(matches!(&decode[1], Call::MtpUpdate(Source::Verify, c) if c[0].start == at));
            assert_eq!(decode[2], Call::Complete, "the catch-up precedes the step's completion");
            adapter.cancel(&p)?;
            assert_eq!(calls(adapter), [Call::Cancel(3), Call::MtpDiscard(3)]);
            Ok(())
        })
    }

    /// Two sequences in one round: each catch-up reads its own packed verify rows (the second
    /// from row 3, not row 0); a finished sequence (no keep) leaves its cache untouched; a
    /// chain past the block is refused.
    #[test]
    fn batched_rounds_keep_each_sequence_on_its_own_rows() -> Result<()> {
        with_drafter(4, 1, true, |adapter| {
            let (ta, tb) = (nextn_host::tokens(300), nextn_host::tokens(300).into_iter().map(|t| t + 5).collect::<Vec<_>>());
            let mut pool = RefPagePool::new(64, 64);
            let mut a = placement(&mut pool, 1, 4)?;
            let mut b = placement(&mut pool, 6, 4)?;
            let (mut da, mut db) = (LingDraft::default(), LingDraft::default());
            adapter.prefill_device(&mut a, &ta[..70], 1, &pool)?;
            adapter.prefill_device(&mut b, &tb[..9], 1, &pool)?;
            adapter.prefill_draft(&a, 0, &ta[..70], Some(ta[70]), &mut da)?;
            adapter.prefill_draft(&b, 0, &tb[..9], Some(tb[9]), &mut db)?;
            let too_deep = adapter.propose(&[common::DraftSeq { placement: &a, seq: &mut da, depth: 4 }],
                &mut |_, _| unreachable!());
            assert!(too_deep.is_err());
            calls(adapter);
            let drafts = adapter.propose(&[common::DraftSeq { placement: &a, seq: &mut da, depth: 2 },
                common::DraftSeq { placement: &b, seq: &mut db, depth: 0 }], &mut |_, _| unreachable!())?;
            assert_eq!((drafts[0].len(), drafts[1].len()), (2, 0));
            let (ra, rb) = ([ta[70], ta[71], 0], [tb[9]]);
            let (sa, sb) = (a.len, b.len);
            adapter.verify_device(&mut [(&mut a, &ra[..]), (&mut b, &rb[..])], true, &pool)?;
            let mut verified = [
                common::Verified { placement: &mut a, seq: &mut da, start: sa, history: (), rows: &ra, first_row: 0,
                    kept: Some((2, ta[72])), finished: false, neural: true },
                common::Verified { placement: &mut b, seq: &mut db, start: sb, history: (), rows: &rb, first_row: 3,
                    kept: None, finished: true, neural: true }];
            adapter.accept(&mut verified, true)?;
            drop(verified);
            let updates: Vec<Vec<Catchup>> = calls(adapter).into_iter().filter_map(|c| match c {
                Call::MtpUpdate(Source::Verify, c) => Some(c), _ => None }).collect();
            assert_eq!(updates, [vec![Catchup { slot: 1, start: 70, tokens: vec![ta[70], ta[71]], first: 0 }]]);
            assert_eq!(host_cache(adapter, 1)?, (nextn_host::cold(&ta[..72]), nextn_host::Source::Target(71)));
            assert_eq!(host_cache(adapter, 6)?, (nextn_host::cold(&tb[..9]), nextn_host::Source::Target(8)));
            // Both kept: b's catch-up reads packed rows 3.. of the verify, after a's three rows.
            let drafts = adapter.propose(&[common::DraftSeq { placement: &a, seq: &mut da, depth: 2 },
                common::DraftSeq { placement: &b, seq: &mut db, depth: 1 }], &mut |_, _| unreachable!())?;
            assert_eq!((drafts[0].len(), drafts[1].len()), (2, 1));
            let (ra, rb) = ([ta[72], 0, 0], [tb[9], tb[10]]);
            let (sa, sb) = (a.len, b.len);
            adapter.verify_device(&mut [(&mut a, &ra[..]), (&mut b, &rb[..])], true, &pool)?;
            let mut verified = [
                common::Verified { placement: &mut a, seq: &mut da, start: sa, history: (), rows: &ra, first_row: 0,
                    kept: Some((1, ta[73])), finished: false, neural: true },
                common::Verified { placement: &mut b, seq: &mut db, start: sb, history: (), rows: &rb, first_row: 3,
                    kept: Some((2, tb[11])), finished: false, neural: true }];
            adapter.accept(&mut verified, true)?;
            drop(verified);
            let updates: Vec<Vec<Catchup>> = calls(adapter).into_iter().filter_map(|c| match c {
                Call::MtpUpdate(Source::Verify, c) => Some(c), _ => None }).collect();
            assert_eq!(updates, [vec![Catchup { slot: 1, start: 72, tokens: vec![ta[72]], first: 0 },
                Catchup { slot: 6, start: 9, tokens: vec![tb[9], tb[10]], first: 3 }]]);
            assert_eq!((a.len, b.len), (73, 11));
            assert_eq!(host_cache(adapter, 1)?, (nextn_host::cold(&ta[..73]), nextn_host::Source::Target(72)));
            assert_eq!(host_cache(adapter, 6)?, (nextn_host::cold(&tb[..11]), nextn_host::Source::Target(10)));
            Ok(())
        })
    }

    #[test]
    fn without_a_drafter_chains_are_refused_and_geometry_is_the_resolved_shape() -> Result<()> {
        with_adapter(4, 1, |adapter| {
            let g = adapter.geometry();
            assert_eq!((g.family, g.vocab_size, g.decode_rows, g.slots, g.prefill_rows, g.max_context),
                ("ling3", adapter.cfg.vocab, 64, 16, 3072, 1 << 18));
            assert_eq!(adapter.message_starts(), ["<role>"]);
            assert_eq!(adapter.user_header(), Some(("<role>", "HUMAN</role>")));
            assert!(adapter.packed_limits().is_none(), "packed prefill stays refused");
            let mut draft = LingDraft::default();
            adapter.prefill_draft(&Placement::default(), 0, &[], Some(4), &mut draft)?;
            let p = Placement::default();
            let chains = [common::DraftSeq { placement: &p, seq: &mut draft, depth: 1 }];
            assert!(adapter.propose(&chains, &mut |_, _| Ok(vec![])).is_err());
            assert!(calls(adapter).is_empty(), "no update or chain without a drafter");
            Ok(())
        })
    }
}
