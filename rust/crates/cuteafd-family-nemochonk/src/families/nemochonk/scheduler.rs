//! NemoChonk adapter over the shared request scheduler (`shared::qwen::scheduler::schedule`)
//! and shared prefill pipeline (`shared::prefill_pipeline::run_prefill_units`).
pub use super::prefix::Placement;
use super::{
    mtp::{Catchup, MtpPages, Propose, Source},
    options::Resolved,
    prefix::NemoChonkPrefix,
    state::{DsaBank, GdpBank},
};
use crate::shared::{
    decode_graph::census::LaunchCoverage,
    prefill_packing::{Limits, MemberOutcome, TableBudget},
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
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache,
    config::{CoreNumericsMode, NemoChonkConfig},
};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use std::{cell::RefCell, ops::Range, path::Path, rc::Rc, sync::Mutex};

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;
/// Prefix-cache message boundary for Mistral Tekken v15 chat templates.
const MESSAGE_STARTS: [&str; 1] = ["[INST]"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    Decode,
    Verify,
    Score,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub mode: VerifyMode,
    pub rows: usize,
    pub capacity: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept {
    pub slot: usize,
    pub first_row: usize,
    pub rows: usize,
    pub kept: Option<usize>,
}

pub trait Execution<'a> {
    type Ticket;
    fn library(&self) -> &'a NativeLibrary;
    fn require_live(&self) -> Result<()>;
    fn shutdown(&mut self) -> Result<()>;
    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()>;
    fn route(&self, block_idx: usize) -> FfnRoute;
    fn verify_bucket_rows(&self, rows: usize) -> usize;
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize>;
    fn coverage(&self) -> Option<Rc<LaunchCoverage>>;
    fn replayed(&self) -> u64 {
        0
    }
    fn exact_row_graphs(&self) -> bool {
        false
    }
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32]) -> Result<()>;
    fn attention(&mut self, block_idx: usize, unit: &Unit) -> Result<()>;
    fn local_ffn(&mut self, block_idx: usize, unit: &Unit) -> Result<()>;
    fn send_experts(&mut self, block_idx: usize, unit: &Unit) -> Result<Self::Ticket>;
    fn land_experts(&mut self, block_idx: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()>;
    fn end_unit(&mut self, unit: &Unit) -> Result<()>;
    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits>;
    fn commit_unit(&mut self, unit: &Unit) -> Result<()>;
    fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits>;
    fn accept(&mut self, kept: &[Kept]) -> Result<()>;
    fn cancel(&mut self, p: &Placement) -> Result<()>;
    fn complete(&mut self) -> Result<()>;
    fn drafter(&self) -> usize {
        0
    }
    fn mtp_update(&mut self, _: Source, _: &[Catchup]) -> Result<()> {
        bail!("NemoChonk has no admitted MTP drafter")
    }
    fn mtp_draft_device(&mut self, _: &[Propose]) -> Result<Vec<Vec<u32>>> {
        bail!("NemoChonk has no admitted MTP drafter")
    }
    fn mtp_draft(
        &mut self,
        _: &[Propose],
        _: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        bail!("NemoChonk has no admitted MTP drafter")
    }
    fn mtp_discard(&mut self, _: usize) -> Result<()> {
        Ok(())
    }
}

/// Per-request native MTP anchor state.
#[derive(Default)]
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

    fn units(self, rows: usize, blocks: usize) -> Result<Vec<Unit>> {
        Ok(
            prefill_pipeline::prefill_units(rows, self.unit_rows, self.waves, PAGE_ROWS)?
                .into_iter()
                .enumerate()
                .map(|(index, rows)| Unit {
                    index,
                    sequence: 0,
                    segments: Vec::new(),
                    rows,
                    layers: 0..blocks,
                    slot: index % self.waves,
                    barrier: false,
                })
                .collect(),
        )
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

enum PrefillSink<'s> {
    Last,
    Scoring(probe::ScoringRows<'s>),
}

struct Hooks<'a, 'e, 'p, 's, E: Execution<'a>> {
    execution: &'e mut E,
    placement: &'p Placement,
    tokens: &'p [u32],
    unit_rows: usize,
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
        if self.execution.drafter() > 0 {
            self.execution.mtp_update(
                Source::Prefill,
                &[Catchup {
                    slot: self.placement.slot,
                    start: self.placement.len + unit.rows.start,
                    tokens: self.tokens[unit.rows.clone()].to_vec(),
                    first: unit.slot * self.unit_rows,
                }],
            )?;
        }
        let first = (self.tokens.len() - self.logit_rows).max(unit.rows.start);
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
                        at - (self.tokens.len() - self.logit_rows),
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
    profile: RefCell<[f64; 2]>,
}

impl<'r, 'a, E: Execution<'a>> Adapter<'r, 'a, E> {
    pub fn new(
        cfg: &'r NemoChonkConfig,
        owners: Owners<'a>,
        execution: E,
        shape: Shape,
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
        Ok(Self {
            cfg,
            owners,
            library: execution.library(),
            execution: RefCell::new(execution),
            shape,
            profile: RefCell::new([0.; 2]),
        })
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

    pub(super) fn cache_with_host(
        &self,
        args: &PrefixArgs,
        lanes: usize,
        host_bytes: u64,
    ) -> Result<(NemoChonkPrefix<'a>, PrefixCache<HostCopyEngine<'a>, ()>)> {
        NemoChonkPrefix::create_cache(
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
            host_bytes,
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
        let units = Shape { waves, ..self.shape }.units(tokens.len(), self.cfg.blocks.len())?;
        let logits = self.submit(|execution| {
            let mut hooks = Hooks {
                execution,
                placement: p,
                tokens,
                unit_rows: self.shape.unit_rows,
                logit_rows,
                head_rows: self.shape.decode_rows,
                sink,
                logits: None,
                library: self.library,
            };
            prefill_pipeline::run_prefill_units(&mut hooks, &units, waves)?;
            let logits = hooks.logits.take();
            drop(hooks);
            execution.complete()?;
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
        let logits = self.submit(|e| {
            let logits = e.verify(sequences, step)?;
            ensure!(logits.rows == rows, "NemoChonk verify head row count differs");
            if !speculative {
                if e.drafter() > 0 {
                    e.mtp_update(Source::Verify, &catchups(sequences))?;
                }
                e.complete()?;
            }
            Ok(logits)
        })?;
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
        self.submit(|e| {
            if e.drafter() > 0 && !catchups.is_empty() {
                e.mtp_update(Source::Verify, catchups)?;
            }
            e.accept(kept)?;
            e.complete()
        })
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
        self.cache_with_host(args, lanes, self.shape.host_prefix_bytes)
    }

    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(common::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(
            job.media.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
            "NemoChonk serves text only (Pixtral 30L vision tower lands in M5-E)"
        );
        let keys = MediaKeys::new(&tokens, u32::try_from(self.cfg.vocab_size)?, &[])?;
        let media = RequestMedia::new(vec![], self.cfg.dim, tokens.len())?;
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
            prompt.job.probe.as_ref().is_none_or(|p| !p.spec.feature_scoring()),
            "NemoChonk has no media feature scorer"
        );
        Ok(())
    }

    fn coordinates(&self, _: &[u32], _: &NativeRequest, media: &RequestMedia) -> Result<()> {
        ensure!(
            media.spans().is_empty(),
            "NemoChonk text coordinates cannot contain media"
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
            media.spans().is_empty() && p.len == resume && resume <= tokens.len(),
            "NemoChonk prefix bind frontier or media mismatch"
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
        self.prefill(p, tokens, self.shape.waves, rows, PrefillSink::Last)
    }

    fn packed_limits(&self) -> Option<Limits> {
        None
    }
    fn packed_table_budget(&self) -> Option<TableBudget> {
        None
    }
    fn packed_table_entries(&self, _: &Placement) -> [usize; 2] {
        [0, 0]
    }
    fn prefill_packed(
        &self,
        _: &mut [common::PrefillSeq<'_, Placement, NemoChonkDraft>],
        _: &RefPagePool,
        _: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        bail!("NemoChonk executes single-sequence prefill units")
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
        }
        for v in verified.iter_mut() {
            v.placement.len = v.start + v.kept.map_or(0, |(rows, _)| rows);
            if let Some((_, token)) = v.kept {
                v.seq.anchor = Some(token);
            }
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
    initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let coverage = adapter.execution.borrow().coverage();
    let _coverage_session = coverage.as_deref().map(|coverage| coverage.session());
    let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, max_sequences);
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
        initialized,
    )
}
