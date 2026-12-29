//! Ordinary text-only resident execution for the shared continuous scheduler.
use super::super::cache::{Placement, TargetPrefix};
use super::{PairExecutor, startup};
use crate::shared::{
    decode_graph::device::{Cycle, EventCycles},
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    bms_seal::call_units,
    prefill_pipeline::{Unit, UnitSegment},
    prefix::{HostCopyEngine, PrefixArgs, Toggle},
    probe::{self, ProbeRef, ScoreLogits},
    qwen::scheduler::{self, Backend},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{Context, Result, ensure};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaKeys, RequestMedia},
    prefix::{PrefixCache, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::Fit;
use std::{cell::RefCell, path::Path};

use super::dspark::Request as DraftRequest;

enum Target<'e,'w,'a> {
    Pair(&'e mut PairExecutor<'w,'a>),
    Spark(&'e mut super::spark::SparkExecutor<'w,'a>),
}

impl<'w,'a> Target<'_,'w,'a> {
    fn ranks(&self) -> &[super::RankExecutor<'w,'a>] {
        match self { Self::Pair(pair) => &pair.ranks, Self::Spark(spark) => std::slice::from_ref(&spark.rank) }
    }
    fn selected_admission(&self) -> Option<(cuteafd_loader_placement::placement::SparkIntakeMode, bool)> {
        match self {
            Self::Pair(pair) => pair.remote.as_ref().and_then(|remote| remote.selected_admission()),
            Self::Spark(spark) => spark.selected_admission(),
        }
    }
    fn prefix(&self) -> Result<TargetPrefix<'a>> {
        match self { Self::Pair(pair) => Ok(pair.prefix()), Self::Spark(spark) => spark.prefix() }
    }
    fn require_live(&self) -> Result<()> {
        match self { Self::Pair(pair) => pair.require_live(), Self::Spark(spark) => spark.cancellation().check() }
    }
    unsafe fn prefill_members(&mut self, placements: &mut [&mut Placement], sources: &[&[u32]],
        heads: &[usize], units: &[Unit], pool: &RefPagePool, consume: &mut dyn FnMut(usize,DeviceLogits)->MemberOutcome)
        -> Result<Vec<Result<()>>> {
        match self {
            Self::Pair(pair) => unsafe { pair.prefill_members(placements,sources,heads,units,pool,consume) },
            Self::Spark(spark) => {
                let mut outcomes = super::pair_prefill::MemberResults::new(placements.len());
                unsafe { spark.prefill(placements,sources,heads,units,pool, |member, logits| {
                    outcomes.consume(member, || consume(member, logits));
                    Ok(())
                })?; }
                outcomes.finish()
            }
        }
    }
    unsafe fn prefill_direct(&mut self, p: &mut Placement, tokens: &[u32], rows: usize, units: &[Unit],
        pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(rows <= 1, "ERNIE direct prefill retains at most one head row");
        let mut result = None;
        for outcome in unsafe { self.prefill_members(&mut [p], &[tokens], &[rows], units, pool,
            &mut |_, head| { result = Some(head); Ok(Ok(())) })? } { outcome?; }
        Ok(result)
    }

    fn cancel(&mut self) -> Result<()> {
        match self { Self::Pair(pair) => pair.cancel(), Self::Spark(spark) => spark.cancel_verify() }
    }
}

pub struct TargetBackend<'e, 'w, 'a> {
    target: RefCell<Target<'e, 'w, 'a>>,
    fit: &'e Fit,
    preweight: cuteafd_ffi::memory_ledger::Snapshot,
    slabs: RefCell<Option<crate::shared::prefix::cuda_copy::StagedChunks>>,
    after_cache: RefCell<super::super::attribution::SelectorBaseline>,
    diagnostics: super::super::attribution::StartupAttribution,
    library: &'a NativeLibrary,
    profile: RefCell<[f64; 2]>,
    graph_cycles: RefCell<Option<EventCycles<'a>>>,
    /// The MLA records are BMS pages: commits seal through every rank ([`Backend::bms_sealer`]).
    bms: bool,
    packing: PackingMode,
}
impl<'e, 'w, 'a> TargetBackend<'e, 'w, 'a> {
    pub fn new(pair: &'e mut PairExecutor<'w, 'a>, fit: &'e Fit, owners: startup::StartupOwners, packing: PackingMode) -> Self {
        Self::from_target(Target::Pair(pair), fit, owners, packing)
    }
    pub fn for_spark(spark: &'e mut super::spark::SparkExecutor<'w,'a>, fit: &'e Fit, owners: startup::StartupOwners, packing: PackingMode) -> Self {
        Self::from_target(Target::Spark(spark), fit, owners, packing)
    }
    /// Initialization alone owns this drain, including the graph-disabled
    /// path. The scheduler has not admitted any API request at this point.
    pub fn settle_ready(&self) -> Result<()> {
        let target = self.target.borrow();
        for rank in target.ranks() {
            rank.stream.drain()?;
            rank.cache.drain()?;
        }
        Ok(())
    }
    pub fn admitted_fit(&self) -> &Fit { self.fit }
    fn from_target(target: Target<'e,'w,'a>, fit: &'e Fit, owners: startup::StartupOwners, packing: PackingMode) -> Self {
        let library = target.ranks()[0].stream.device.library;
        let bms = target.ranks()[0].cache.mla_format().is_bms();
        Self {
            bms,
            packing,
            target: RefCell::new(target),
            fit,
            preweight: owners.preweight,
            slabs: RefCell::new(owners.slabs),
            after_cache: RefCell::default(),
            diagnostics: owners.diagnostics,
            library,
            profile: RefCell::default(),
            graph_cycles: RefCell::new(None),
        }
    }
    /// A prefill unit's width: the selected-row plane when `scoring`, which is narrower than
    /// ordinary prefill staging, and never past the admitted dSpark taps (fit::draft_tap_rows).
    fn unit_width(&self, scoring: bool) -> usize {
        let pair = self.target.borrow();
        let limits = pair.ranks()[0].batch_limits();
        let width = if scoring { limits.head_rows } else { limits.rows };
        self.limits().taps.map_or(width, |taps| width.min(taps))
    }

    /// The units of a prefill call of `span` rows from `start`. A BMS call resuming mid-page
    /// first finishes that page (RFC #402 C4, [`crate::shared::bms_seal::call_units`]).
    fn units(&self, start: usize, span: usize, scoring: bool) -> Result<Vec<Unit>> {
        let pair = self.target.borrow();
        let rank = &pair.ranks()[0];
        let limits = rank.batch_limits();
        let width = self.unit_width(scoring);
        // The admitted waves, with or without the drafter: every ordinary slot holds a unit.
        let waves = rank.ordinary.len();
        if scoring && !width.is_multiple_of(64) {
            // Decode/head capacity may be as small as one row and need not
            // have the physical alignment of a prefill staging unit. BMS pages
            // never get here (`streamed_prefill_scoring`).
            ensure!(
                span > 0 && width > 0 && !self.bms,
                "ERNIE scoring requires nonempty units"
            );
            return Ok((0..span)
                .step_by(width)
                .enumerate()
                .map(|(index, start)| Unit {
                    index,
                    sequence: 0,
                    segments: Vec::new(),
                    rows: start..span.min(start + width),
                    layers: 0..limits.layers,
                    slot: index % waves,
                    barrier: false,
                })
                .collect());
        }
        call_units(self.bms, start, span, width, waves, limits.layers)
    }

    fn run_graphed<T>(
        &self,
        cycle: Cycle,
        body: impl FnOnce(&mut Target<'e, 'w, 'a>) -> Result<T>,
        on_boundary_err: impl FnOnce(&mut Target<'e, 'w, 'a>) -> Result<()>,
    ) -> Result<T> {
        let mut target = self.target.borrow_mut();
        let mut cycles = self.graph_cycles.borrow_mut();
        if let Some(cycles) = cycles.as_mut() {
            // SAFETY: this backend's one serialized lane owns the permanent
            // section buffers and provides the only bank visitor.
            unsafe {
                cycles.begin_persistent(|visit| {
                    for rank in target.ranks() {
                        rank.graphs.visit(visit)?;
                    }
                    Ok(())
                })?;
            }
            for rank in target.ranks() {
                rank.graphs.cycle(cycle);
            }
        }
        let result = body(&mut target);
        if let Some(cycles) = cycles.as_mut() {
            // Always return to eager outside the graphed step, even on error.
            for rank in target.ranks() {
                rank.graphs.cycle(Cycle::Other);
            }
            if result.is_err() {
                cycles.abandon();
            } else {
                let boundary = (|| -> Result<()> {
                    let first_touch = target.ranks().iter().any(|r| r.graphs.first_touch_pending());
                    for rank in target.ranks() {
                        rank.graphs.tick();
                    }
                    // SAFETY: all graph-bearing rank streams completed submission.
                    unsafe {
                        cycles.complete()?;
                    }
                    let census = crate::shared::decode_graph::census::enabled()
                        && target.ranks().iter().any(|rank| rank.graphs.needs_boundary());
                    if first_touch || census {
                        // Lazy native storage must be settled before a subsequent
                        // key capture. Opt-in census also settles each capture
                        // boundary (no performance claim from that arm).
                        let started = std::time::Instant::now();
                        for rank in target.ranks() {
                            rank.stream.drain()?;
                        }
                        cycles.record_drain(started.elapsed());
                        cycles.poll()?;
                        for rank in target.ranks() {
                            rank.graphs.observed();
                        }
                        if census {
                            for snapshot in crate::shared::decode_graph::device::snapshots() {
                                tracing::info!(
                                    device = snapshot.device,
                                    charged = snapshot.charged,
                                    completed = snapshot.epochs.completed[0],
                                    pending = snapshot.pending_capture,
                                    soft_margin = snapshot.soft.margin,
                                    "ERNIE graph census completed boundary"
                                );
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(error) = boundary {
                    cycles.abandon();
                    // Active step may already hold speculative staging. A graph-boundary
                    // failure must drain/cancel before returning.
                    if let Err(cancel) = on_boundary_err(&mut target) {
                        return Err(error.context(format!(
                            "ERNIE graph boundary cancellation failed: {cancel:#}"
                        )));
                    }
                    return Err(error);
                }
            }
        }
        result
    }
    fn limits(&self) -> Limits {
        let geometry = self.geometry();
        let taps = self.fit.draft_ranks.first().map(|draft| draft.tap_rows);
        let rows = geometry.prefill_rows.min(taps.unwrap_or(usize::MAX));
        Limits {
            rows,
            chunk_rows: rows,
            max_context: geometry.max_context,
            taps,
        }
    }
}
impl<'a> Backend<'a> for TargetBackend<'_, '_, 'a> {
    type Placement = Placement;
    type Draft = DraftRequest;
    type History = ();
    type Coordinates = ();
    type Meta = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Prefix = TargetPrefix<'a>;

    fn geometry(&self) -> scheduler::Geometry {
        let pair = self.target.borrow();
        let limits = pair.ranks()[0].batch_limits();
        scheduler::Geometry {
            family: "ernie55_flash",
            vocab_size: limits.vocab,
            max_context: limits.context,
            slots: limits.slots,
            decode_rows: limits.head_rows,
            prefill_rows: limits.rows,
        }
    }
    fn message_starts(&self) -> &[&str] { &["<|ernie:im_start|>"] }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::ERNIE_USER) }
    fn shared_start_by_default(&self) -> bool { true }
    fn library(&self) -> &'a NativeLibrary {
        self.library
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        let pair = self.target.borrow();
        let physical = pair.ranks().iter().map(|r| r.stream.device.id).collect::<Vec<_>>();
        startup::selector_ready(selector, &physical, &self.fit.selector)?;
        // The shared scheduler has constructed the sole selector, tokenizer
        // and request setup since the cache phase. This mixed interval gives
        // raw landing/staging costs, not a new measured owner.
        if let Some(before) = self.after_cache.borrow_mut().take() {
            self.diagnostics.finish_selector(before, &physical);
        }
        // Verify the retained mapping against its allocation-time measurement
        // before attaching the rank-local graph budgets.
        startup::physical_ready_receipt(self.fit,
            &pair.ranks().iter().map(|r| r.stream.device.id).collect::<Vec<_>>(),
            pair.selected_admission(), &self.preweight)?;
        if !self.fit.graph_reserve.is_empty() {
            let mut cycles = self.graph_cycles.borrow_mut();
            ensure!(cycles.is_none() && pair.ranks().len() == self.fit.graph_reserve.len(),
                "ERNIE graph owner startup rank count/reattach");
            for (rank, &policy) in pair.ranks().iter().zip(&self.fit.graph_reserve) {
                // The target, draft, peer/expert and selector owners are now
                // allocated. The shared ARC physical floor remains active.
                rank.stream.drain()?;
                let (free, total) = rank.stream.device.run(|| self.library.cuda_physical_memory_info())?;
                ensure!(policy.bytes <= free as u64,
                    "ERNIE graph budget {} exceeds post-owner physical free {} on device {}",
                    policy.bytes, free, rank.stream.device.id);
                tracing::info!(device = rank.stream.device.id, free, total, reserve = policy.bytes,
                    "ERNIE graph post-owner admission");
                rank.graphs.attach(policy)?;
            }
            let streams = pair.ranks().iter().map(|r| (r.stream.device.id, r.stream.raw)).collect::<Vec<_>>();
            *cycles = Some(EventCycles::new(self.library, &streams)?);
        }
        Ok(())
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        concurrency: usize,
    ) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "ERNIE needs exact prefix frontiers"
        );
        use super::super::attribution::Site;
        let family = self.target.borrow().prefix()?;
        let physical = self.target.borrow().ranks().iter().map(|r| r.stream.device.id).collect::<Vec<_>>();
        let (cache, after) = self.diagnostics.observe_capture(&physical, Site::RetainedPrefix, ||
            startup::serving_cache(self.library, &family, self.fit, args, concurrency, self.slabs.take()))?;
        self.after_cache.borrow_mut().record(after)?;
        Ok((family, cache))
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(
            job.media.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
            "ERNIE resident target accepts text only"
        );
        let cfg = self.target.borrow().ranks()[0].cfg;
        let keys = MediaKeys::new(&tokens, u32::try_from(cfg.vocab)?, &[])?;
        let media = RequestMedia::new(vec![], cfg.hidden, tokens.len())?;
        Ok((scheduler::Prompt { job, tokens, keys }, media, vec![]))
    }
    fn probe_features(
        &self,
        prompt: &scheduler::Prompt,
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
            "ERNIE text-only feature probe"
        );
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> {
        Ok(())
    }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Placement {
        Placement {
            units,
            slot: slot as usize,
            len: 0,
            state_len: 0,
            pending: false,
        }
    }
    fn bind_request(
        &self,
        p: &mut Placement,
        _: (),
        _: RequestMedia,
        _: &[u32],
        resume: usize,
    ) -> Result<()> {
        ensure!(
            p.state_len == resume && !p.pending,
            "ERNIE restored prefix frontier differs"
        );
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> {
        self.target.borrow().require_live()
    }
    fn log_table_stats(&self, _: &str) {}
    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        let units = self.units(p.len, tokens.len(), false)?;
        // SAFETY: scheduler owns admitted pages and passes its post-COW pool.
        unsafe {
            self.target
                .borrow_mut()
                .prefill_direct(p, tokens, rows, &units, pool)
        }
    }
    /// BMS pages need 64-aligned scoring units: a narrower unit would end mid-page.
    fn streamed_prefill_scoring(&self) -> bool {
        !self.bms || self.unit_width(true).is_multiple_of(64)
    }
    fn prefill_scoring(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        rows: usize,
        position: usize,
        probe: &ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<ScoreLogits>> {
        if rows <= 1 {
            return Ok(self
                .prefill_device(p, tokens, rows, pool)?
                .map(ScoreLogits::Device));
        }
        let units = self.units(p.len, tokens.len(), true)?;
        let library = self.library();
        let mut offset = 0;
        // SAFETY: scheduler owns the admitted placement. Each head is consumed on its rank stream.
        let outcomes = unsafe {
            self.target.borrow_mut().prefill_members(
                &mut [p],
                &[tokens],
                &[rows],
                &units,
                pool,
                &mut |_, head| {
                    let result = probe::ScoringRows {
                        consumer: probe,
                        position,
                    }
                    .record(library, offset, &head);
                    offset += head.rows;
                    Ok(result)
                },
            )?
        };
        for outcome in outcomes {
            outcome?;
        }
        ensure!(offset == rows, "ERNIE scoring coverage differs");
        Ok(Some(ScoreLogits::Recorded))
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packing.unattested_route_cap())
    }

    /// BMS pages never pack: a packed member resuming mid-page would straddle its page.
    fn packed_limits(&self) -> Option<Limits> {
        (!self.bms).then(|| self.limits())
    }
    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftRequest>],
        pool: &RefPagePool,
        consume: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let segments = prefill_packing::plan(
            &sequences
                .iter()
                .map(|s| (s.start, s.tokens.len()))
                .collect::<Vec<_>>(),
            &self.checked_packed_limits()?.context("ERNIE packing disabled")?,
        )?;
        let rows = segments
            .last()
            .context("empty ERNIE packed prefill")?
            .end_row();
        let mut unit = Unit {
            index: 0,
            sequence: 0,
            segments: Vec::new(),
            rows: 0..rows,
            layers: 0..self.target.borrow().ranks()[0].cfg.layers,
            slot: 0,
            barrier: false,
        };
        let mut placements = Vec::new();
        let mut sources = Vec::new();
        for (i, (seq, segment)) in sequences.iter_mut().zip(segments).enumerate() {
            ensure!(
                (!seq.neural || !self.fit.draft_ranks.is_empty()) && seq.placement.len == seq.start,
                "ERNIE packed ordinary frontier"
            );
            unit.segments.push(UnitSegment {
                sequence: i,
                rows: segment.first..segment.end_row(),
                tokens: seq.start..seq.start + seq.tokens.len(),
                prompt_end: true,
                snapshot: false,
                head: true,
            });
            sources.push(seq.tokens);
            placements.push(&mut *seq.placement);
        }
        let heads = vec![1; placements.len()];
        // SAFETY: scheduler supplies disjoint, bound placements after page admission/COW.
        let outcomes = unsafe { self.target.borrow_mut().prefill_members(&mut placements, &sources, &heads, &[unit], pool, consume)? };
        for (seq, outcome) in sequences.iter_mut().zip(&outcomes) {
            if seq.neural && outcome.is_ok() { self.prefill_draft(seq.placement, seq.start, seq.tokens, seq.next, seq.draft)?; }
        }
        Ok(outcomes)
    }
    fn verify_device(
        &self,
        seq: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        let enabled = !self.fit.draft_ranks.is_empty();
        ensure!(enabled || !speculative, "ERNIE target-only verify");
        let cycle = if speculative { Cycle::Verify } else { Cycle::Decode };
        self.run_graphed(
            cycle,
            |target| match target {
                Target::Pair(pair) if enabled => unsafe { pair.verify_draft(seq, pool).map(Some) },
                Target::Pair(pair) => unsafe { pair.verify_resident(seq, pool).map(Some) },
                Target::Spark(spark) if enabled => unsafe { spark.verify_draft(seq, pool).map(Some) },
                Target::Spark(spark) => {
                    let mut rows = Vec::new();
                    unsafe { spark.verify(seq, pool, |_, head| { rows.push(head); Ok(()) })?; }
                    super::joined_logits(&rows).map(Some)
                }
            },
            |target| target.cancel(),
        )
    }
    fn score_device(
        &self,
        seq: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        // SAFETY: scheduler owns the admitted placements through publication.
        match &mut *self.target.borrow_mut() {
            Target::Pair(pair) => unsafe { pair.score_resident(seq,pool).map(Some) },
            Target::Spark(spark) => {
                let mut rows = Vec::new();
                unsafe { spark.score(seq,pool, |_,head| { rows.push(head); Ok(()) })?; }
                super::joined_logits(&rows).map(Some)
            }
        }
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        self.target.borrow().ranks()[0].graphs.bucket_rows(rows)
    }
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize> {
        let target = self.target.borrow();
        let graphs = &target.ranks()[0].graphs;
        graphs.attached().then(|| graphs.bucket_rows(rows))
    }
    fn max_verify_rows_per_sequence(&self) -> Option<usize> {
        Some(super::super::request::SpecVerify::MAX_ROWS_PER_SEQ)
    }
    fn verify_attention_trace(
        &self,
        _: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        crate::shared::speculation_trace::Deferred::new(
            move || serde_json::json!({"kind":"ernie55_resident", "rows":rows}),
        )
    }
    fn restore_draft(&self, p: &Placement, frontier: usize, _: &[u32], state: &mut DraftRequest) -> Result<()> {
        ensure!(p.len == frontier && !p.pending, "ERNIE restore draft frontier");
        let pair = self.target.borrow();
        ensure!(!self.fit.draft_ranks.is_empty(), "ERNIE target-only draft restore");
        for lane in pair.ranks().iter().filter_map(|rank| rank.draft.as_ref()) {
            ensure!(lane.context.try_borrow()?.frontier(p.slot)?.unwrap_or(0) == u64::try_from(frontier)?, "ERNIE restored ring frontier");
        }
        state.advanced(frontier,None);
        Ok(())
    }
    fn plan_draft_context(&self, p: &Placement, end: usize, points: &[usize]) -> Result<()> {
        ensure!(end >= p.len && points.iter().all(|&pt| pt <= end), "ERNIE draft prefill frontier");
        Ok(())
    }
    fn prefill_draft(&self, p: &Placement, start: usize, chunk: &[u32], next: Option<u32>, state: &mut DraftRequest) -> Result<()> {
        ensure!(start.checked_add(chunk.len()) == Some(p.len) && !p.pending, "ERNIE provisional draft prefill");
        let pair = self.target.borrow();
        ensure!(!self.fit.draft_ranks.is_empty(), "ERNIE target-only draft prefill");
        for lane in pair.ranks().iter().filter_map(|rank| rank.draft.as_ref()) {
            ensure!(lane.context.try_borrow()?.frontier(p.slot)? == Some(p.len as u64), "ERNIE target tap prefill frontier");
        }
        state.advanced(p.len, next);
        Ok(())
    }
    fn draft(&self, seq: &mut [scheduler::DraftSeq<'_, Placement, DraftRequest>], timing: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        self.run_graphed(
            Cycle::Decode,
            |target| match target {
                Target::Pair(pair) => pair.propose_draft(seq, timing),
                Target::Spark(spark) => spark.propose_draft(seq, timing),
            },
            |target| {
                for rank in target.ranks() {
                    rank.stream.drain()?;
                }
                Ok(())
            },
        )
    }
    fn has_draft_block(&self, placement: &Placement) -> bool {
        self.target.borrow().ranks().iter().next().is_some_and(|rank| super::dspark::has_block(placement, rank.phases.mla.buffer.bytes / 256))
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        if self.fit.draft_ranks.is_empty() { cuteafd_core::HeadScore::None } else { cuteafd_core::HeadScore::Probability }
    }
    fn draft_head<'d>(&self, state: &'d DraftRequest) -> Option<&'d [f32]> { state.scores() }
    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, DraftRequest, ()>], speculative: bool) -> Result<()> {
        let enabled = !self.fit.draft_ranks.is_empty();
        ensure!(enabled || !speculative, "ERNIE target-only accept");
        match &mut *self.target.borrow_mut() {
            Target::Pair(pair) if enabled => pair.accept_draft(verified),
            Target::Pair(pair) => pair.accept(verified),
            Target::Spark(spark) if enabled => spark.accept_draft(verified),
            Target::Spark(spark) => spark.accept(verified),
        }
    }
    fn cancel(&self, _: &Placement) -> Result<()> {
        self.target.borrow_mut().cancel()
    }
    fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> {
        self.bms.then_some(self as &dyn crate::shared::bms_seal::BmsPageSealer)
    }
}

/// A commit's seals run on every rank, each over the layers and pages it holds
/// ([`PairExecutor::seal`](super::PairExecutor::seal) on two RTX).
impl crate::shared::bms_seal::BmsPageSealer for TargetBackend<'_, '_, '_> {
    fn seal(&self, site: crate::shared::bms_seal::SealSite, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        match &mut *self.target.borrow_mut() {
            Target::Pair(pair) => pair.seal(site, seals),
            Target::Spark(spark) => spark.rank.sealer().context("ERNIE BMS commit seal without a bound sealer")?.seal(site, seals),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::graphs::{Section, TargetGraphs};
    use crate::shared::{
        decode_graph::device::Cycle,
        memory::device::{Device, Stream},
    };
    use anyhow::Result;
    use std::rc::Rc;

    #[test]
    fn ernie_graphs_bucket_target_and_draft_rows_and_track_decode_cycles() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let graphs = TargetGraphs::new(stream, 0, 43, 64, 1, vec![1, 4, 8, 16, 32, 64])?;

        // Unattached graphs leave target and draft row counts unbucketed and stay inactive.
        assert!(!graphs.attached());
        assert!(!graphs.active());
        assert_eq!(graphs.bucket_rows(5), 5);
        assert_eq!(graphs.draft_bucket_rows(3), 3);

        // Once attached, both target verify/decode and dSpark draft rows snap to buckets.
        graphs.attach_for_test(-5502, 64 << 20)?;
        graphs.set_draft_buckets(vec![1, 2, 4, 6, 8, 16])?;
        assert!(graphs.attached());
        assert_eq!(graphs.bucket_rows(5), 8);
        assert_eq!(graphs.bucket_rows(17), 32);
        assert_eq!(graphs.draft_bucket_rows(3), 4);
        assert_eq!(graphs.draft_bucket_rows(5), 6);

        // Cycle::Other stays eager and does not mark first_touch_pending.
        graphs.cycle(Cycle::Other);
        assert!(!graphs.active());
        let mut ran = 0usize;
        unsafe {
            graphs.draft_run(0, graphs.draft_bucket_rows(3), Section::DraftOne, false, || {
                ran += 1;
                Ok(())
            })?;
        }
        assert_eq!(ran, 1);
        assert!(!graphs.first_touch_pending());

        // Cycle::Decode activates graph tracking for dSpark sections and clears at boundary.
        graphs.cycle(Cycle::Decode);
        assert!(graphs.active());
        unsafe {
            graphs.draft_run(0, graphs.draft_bucket_rows(3), Section::DraftOne, false, || {
                ran += 1;
                Ok(())
            })?;
        }
        assert_eq!(ran, 2);
        assert!(graphs.first_touch_pending());
        graphs.observed();
        assert!(!graphs.first_touch_pending());
        graphs.cycle(Cycle::Other);
        assert!(!graphs.active());
        graphs.drain()?;
        Ok(())
    }

    #[test]
    fn ernie_backend_keeps_first_touch_gate_removed_and_draft_graphed() {
        let compact = |src: &str| {
            src.split("#[cfg(test)]")
                .next()
                .unwrap_or(src)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect::<String>()
        };
        let graphs_prod = compact(include_str!("../graphs.rs"));
        assert!(!graphs_prod.contains("FirstTouchGate"));

        let backend_prod = compact(include_str!("backend.rs"));
        assert!(!backend_prod.contains("FirstTouchGate"));
        assert!(backend_prod.contains("fnverify_bucket_rows"));
        assert!(backend_prod.contains("fnverify_explore_bucket"));
        assert!(backend_prod.contains("fndraft("));
        assert!(backend_prod.contains("self.run_graphed(Cycle::Decode,"));
    }
}
