//! Shared scheduler adapter. The scheduler owns LaneSet, sampling and
//! acceptance. The only mutable model frontier is Placement::len.
pub(super) use super::startup::worker;
use super::{
    engine::{Engine, StepRow},
    graphs::Key,
    prefix::{Placement, Prefix},
};
use crate::shared::{
    bms_seal::{BmsPageSealer, BmsSeal, SealSite},
    decode_graph::device::Cycle,
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment},
    prefix::{HostCopyEngine, PrefixArgs, Toggle},
    qwen::{
        scheduler::{self, Backend},
        Encoder,
    },
    speculation::dflash::{ContextRow, DraftSeq as DflashSeq, TAP_ROWS},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use std::{cell::RefCell, path::Path};

/// Snapshot-specific prompt processing, before the scheduler starts the
/// shared image encoder or probes its embedding cache.
pub trait Media {
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        cfg: &cuteafd_loader_muse_glimmer::families::muse_glimmer::Config,
        context: usize,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)>;
    fn validate(&self, tokens: &[u32], media: &RequestMedia) -> Result<()>;
}

pub struct Glimmer<'a, M> {
    engine: RefCell<Engine<'a>>,
    profile: RefCell<[f64; 2]>,
    media: M,
    marks: usize,
    context: usize,
    prefill: usize,
    packing: PackingMode,
}

impl<'a, M> Glimmer<'a, M> {
    pub fn new(
        engine: Engine<'a>,
        media: M,
        marks: usize,
        context: usize,
        prefill: usize,
        packing: PackingMode,
    ) -> Self {
        Self {
            engine: RefCell::new(engine),
            media,
            marks,
            context,
            prefill,
            packing,
            profile: RefCell::default(),
        }
    }

    pub(super) fn finish_and_observe(&self) -> Result<()> {
        self.engine.borrow().finish()
    }

    pub(super) fn require_decode_graphs_resident(&self) -> Result<usize> {
        self.engine.borrow().require_decode_graphs_resident()
    }
    fn step(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        cycle: Cycle,
        pool: &RefPagePool,
        logit_rows: usize,
        segments: Vec<UnitSegment>,
        taps: &[(usize, usize, usize)],
    ) -> Result<Option<DeviceLogits>> {
        let mut engine = self.engine.borrow_mut();
        let vocab = engine.config().vocab_size;
        let prefill = matches!(cycle, Cycle::Prefill);
        if !prefill && engine.ranks()[0].kv.layout.open_page.is_some() {
            ensure!(
                sequences.iter().all(|(p, t)| p.len % 64 + t.len() <= 64),
                "Glimmer BMS verify crossed its open page"
            );
        }
        let mut rows = Vec::new();
        for (placement, tokens) in sequences.iter() {
            rows.extend(step_rows(
                placement,
                tokens,
                pool,
                engine.config().hidden_size,
            )?);
        }
        let count = rows.len();
        if prefill {
            ensure!(
                count <= self.prefill,
                "Glimmer scheduler must chunk prefill to Geometry::prefill_rows (got {count}, admitted {})",
                self.prefill
            );
        } else {
            ensure!(count <= engine.width(), "Glimmer decode exceeds lane width");
        }
        ensure!(
            count > 0 && logit_rows <= count.min(engine.width()),
            "invalid Glimmer step geometry"
        );
        if prefill {
            let mut unit = Unit::single(0..count, engine.layers());
            unit.segments = segments;
            let heads = if !unit.segments.is_empty() {
                ensure!(
                    logit_rows == unit.segments.len(),
                    "packed Glimmer head count"
                );
                unit.segments.iter().map(|s| s.rows.end - 1).collect()
            } else {
                (count - logit_rows..count).collect::<Vec<_>>()
            };
            let mut hooks = Prefill {
                engine: &mut engine,
                rows: &rows,
                heads: &heads,
                taps,
            };
            prefill_pipeline::run_prefill_units(&mut hooks, &[unit], 1)?;
        } else {
            // SAFETY: the scheduler reserved every page and slot. step_rows
            // checked write ownership, and prior copies join the lane stream.
            unsafe { engine.enqueue(&rows, cycle)? };
        }
        if !matches!(cycle, Cycle::Verify) {
            for (placement, tokens) in sequences {
                placement.len += tokens.len();
            }
        }
        Ok((logit_rows > 0).then(|| DeviceLogits {
            ptr: engine.logits().ptr.wrapping_byte_add(if prefill {
                0
            } else {
                (count - logit_rows) * vocab * 4
            }),
            rows: logit_rows,
            vocab,
            stride: vocab,
            stream: engine.ranks()[0].stream.raw,
            greedy: None,
        }))
    }
}

fn packed_segments(
    sequences: &[scheduler::PrefillSeq<'_, Placement, DraftState>],
    limits: &Limits,
    has_draft: bool,
) -> Result<(Vec<UnitSegment>, Vec<prefill_packing::Segment>)> {
    let mut slots = std::collections::BTreeSet::new();
    ensure!(
        sequences.iter().all(|s| (!s.neural || has_draft)
            && s.start == s.placement.len
            && slots.insert(s.placement.slot)),
        "invalid Glimmer packed frontier"
    );
    let chunks = sequences
        .iter()
        .map(|s| (s.start, s.tokens.len()))
        .collect::<Vec<_>>();
    let planned = prefill_packing::plan(&chunks, limits)?;
    let units = planned
        .iter()
        .enumerate()
        .map(|(sequence, segment)| UnitSegment {
            sequence,
            rows: segment.first..segment.end_row(),
            tokens: segment.start..segment.start + segment.rows,
            prompt_end: sequences[sequence].next.is_none(),
            snapshot: false,
            head: true,
        })
        .collect();
    Ok((units, planned))
}

fn step_rows<'p>(
    p: &'p Placement,
    tokens: &[u32],
    pool: &RefPagePool,
    hidden: usize,
) -> Result<Vec<StepRow<'p>>> {
    let mut rows = Vec::with_capacity(tokens.len());
    for (i, &token) in tokens.iter().enumerate() {
        let position = p.len.checked_add(i).context("Glimmer position overflow")?;
        let page = *p
            .pages
            .get(position / 64)
            .context("Glimmer append lacks a page")?;
        ensure!(
            (page as usize) < pool.capacity() && pool.refs(page) == 1,
            "Glimmer append requires a private tail page"
        );
        let mut feature = None;
        if let Some(m) = &p.media {
            for (j, span) in m.spans().iter().enumerate() {
                if position >= span.start
                    && position < span.checked_end().context("Glimmer media extent")?
                {
                    let at = (position - span.start) * 2 * hidden;
                    feature = Some(
                        m.span_features(j)
                            .and_then(|b| b.get(at..at + 2 * hidden))
                            .context("missing Glimmer media row")?,
                    );
                    break;
                }
            }
        }
        rows.push(StepRow {
            token,
            position,
            slot: p.slot,
            pages: &p.pages,
            media: feature,
        });
    }
    Ok(rows)
}

struct Prefill<'r, 'a> {
    heads: &'r [usize],
    taps: &'r [(usize, usize, usize)],
    engine: &'r mut Engine<'a>,
    rows: &'r [StepRow<'r>],
}
impl PrefillHooks for Prefill<'_, '_> {
    type Ticket = std::convert::Infallible;
    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }
    fn begin_unit(&mut self, u: &Unit) -> Result<()> {
        for r in self.engine.ranks() {
            r.upload(&self.rows[u.rows.clone()], u.rows.len())?;
        }
        Ok(())
    }
    fn attention(&mut self, l: usize, _: &Unit) -> Result<()> {
        self.engine.dispatch(
            Key::Attention(l),
            Cycle::Prefill,
            false,
            self.rows,
            self.heads,
            self.taps,
        )
    }
    fn local_ffn(&mut self, l: usize, _: &Unit) -> Result<()> {
        self.engine.dispatch(
            Key::FeedForward(l),
            Cycle::Prefill,
            false,
            self.rows,
            self.heads,
            self.taps,
        )
    }
    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<Self::Ticket> {
        anyhow::bail!("Glimmer has no routed layers")
    }
    fn land_experts(&mut self, _: usize, _: &Unit, t: Self::Ticket) -> Result<()> {
        match t {}
    }
    fn end_unit(&mut self, _: &Unit) -> Result<()> {
        if self.heads.is_empty() && !self.engine.taps_last_layer() {
            return Ok(());
        }
        self.engine.dispatch(
            Key::Head,
            Cycle::Prefill,
            false,
            self.rows,
            self.heads,
            self.taps,
        )
    }
    fn commit_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
pub struct DraftState {
    anchor: Option<u32>,
    ready: bool,
    valid_from: usize,
    confidence: Vec<f32>,
}
impl scheduler::DraftState for DraftState {
    fn pending_rows(&self) -> usize {
        usize::from(self.ready && self.anchor.is_some())
    }
    fn close(&mut self, token: u32) {
        self.anchor = Some(token);
    }
    /// A restored prefix has no drafter context: it starts cold at the frontier.
    fn restored(&mut self, frontier: usize) {
        self.ready = false;
        self.valid_from = frontier;
    }
}

impl<M> BmsPageSealer for Glimmer<'_, M> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(
            site == SealSite::Commit,
            "Glimmer prefill seals inside attention"
        );
        self.engine.borrow().seal_committed(seals)
    }
}

impl<'a, M: Media> Backend<'a> for Glimmer<'a, M> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = Prefix<'a>;

    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> {
        self.engine.borrow().ranks()[0]
            .kv
            .layout
            .open_page
            .map(|_| self as &dyn BmsPageSealer)
    }
    fn geometry(&self) -> scheduler::Geometry {
        let e = self.engine.borrow();
        scheduler::Geometry {
            family: "muse_glimmer",
            vocab_size: e.config().vocab_size,
            max_context: self.context,
            slots: e.ranks()[0].kv.slots,
            prefill_rows: self.prefill,
            decode_rows: e.width(),
        }
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        selector.reserve_sampler()
    }
    fn message_starts(&self) -> &[&str] {
        &[cuteafd_api::openai::chat::muse::START]
    }
    fn library(&self) -> &'a NativeLibrary {
        self.engine.borrow().ranks()[0].stream.device.library
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        lanes: usize,
    ) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "Glimmer requires exact prefix restores"
        );
        let family = Prefix::new(std::slice::from_ref(&*self.engine.borrow()), self.marks)?;
        let layout = family.layout();
        let host = args
            .resolve_host_config(layout, self.geometry().max_context, lanes)?
            .map(|config| {
                HostCopyEngine::registered_owned(self.library(), family.snapshot_owners())
                    .map(|copy| (config, copy))
            })
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(c, _)| c.bytes);
        let config = PrefixConfig {
            entries: args.prefix_cache_entries,
            mark_slots: self.marks,
            keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens,
        };
        let cache = PrefixCache::new(layout, config, host)?;
        let capacity = (layout.pages * layout.page_rows) as u64;
        cuteafd_bench::context::set_kv(
            capacity,
            Some(capacity),
            layout.pages as u64,
            &family.record_format().to_string(),
            host_bytes,
        );
        Ok((family, cache))
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.media
            .prepare(job, tokens, self.engine.borrow().config(), self.context)
    }
    fn probe_features(
        &self,
        prompt: &scheduler::Prompt,
        media: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        self.media.validate(&prompt.tokens, media)
    }
    fn coordinates(&self, tokens: &[u32], _: &NativeRequest, media: &RequestMedia) -> Result<()> {
        self.media.validate(tokens, media)
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement {
            slot: slot as usize,
            pages,
            ..Default::default()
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
        self.media.validate(tokens, &media)?;
        ensure!(
            resume <= tokens.len() && p.len == resume,
            "invalid Glimmer resume frontier"
        );
        p.media = Some(media);
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> {
        // Media handoffs can occur between scheduler loop checks.
        self.library().check_peer_wait_timeout()
    }
    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(logit_rows <= tokens.len(), "invalid Glimmer logits tail");
        if tokens.is_empty() {
            return Ok(None);
        }
        self.step(
            &mut [(p, tokens)],
            Cycle::Prefill,
            pool,
            logit_rows,
            Vec::new(),
            &[],
        )
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packing.unattested_route_cap())
    }
    fn packed_limits(&self) -> Option<Limits> {
        Some(Limits {
            rows: self.prefill,
            chunk_rows: self.prefill,
            max_context: self.context,
            taps: self.engine.borrow().draft().map(|_| TAP_ROWS),
        })
    }
    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let limits = self
            .checked_packed_limits()?
            .context("Glimmer packing disabled")?;
        let draft = self.engine.borrow().draft();
        let (segments, planned) = packed_segments(sequences, &limits, draft.is_some())?;
        let taps: Vec<(usize, usize, usize)> = if draft.is_some() {
            planned
                .iter()
                .filter(|seg| seg.tap_rows > 0)
                .map(|seg| (seg.end_row() - seg.tap_rows, seg.tap_rows, seg.tap_offset))
                .collect()
        } else {
            Vec::new()
        };
        let members = sequences.len();
        let mut inputs = sequences
            .iter_mut()
            .map(|s| (&mut *s.placement, s.tokens))
            .collect::<Vec<_>>();
        let logits = self
            .step(&mut inputs, Cycle::Prefill, pool, members, segments, &taps)?
            .context("missing Glimmer packed logits")?;
        if let Some(draft) = draft {
            commit_prefill_packed_draft(sequences, &planned, |rows| draft.update_batch(rows))?;
        }
        prefill_packing::finish_members(
            members,
            |i| {
                Ok(DeviceLogits {
                    ptr: logits.ptr.wrapping_byte_add(i * logits.stride * 4),
                    rows: 1,
                    ..logits
                })
            },
            on_logits,
        )
    }
    fn streamed_prefill_scoring(&self) -> bool {
        true
    }
    fn prefill_scoring(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        position: usize,
        probe: &crate::shared::probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        use crate::shared::probe::{ScoreLogits, ScoringRows};
        if logit_rows <= 1 {
            return Ok(self
                .prefill_device(p, tokens, logit_rows, pool)?
                .map(ScoreLogits::Device));
        }
        let from = tokens
            .len()
            .checked_sub(logit_rows)
            .context("Glimmer scoring extent")?;
        self.prefill_device(p, &tokens[..from], 0, pool)?;
        let width = self.engine.borrow().width().min(self.prefill);
        for (i, strip) in tokens[from..].chunks(width).enumerate() {
            let logits = self
                .step(
                    &mut [(p, strip)],
                    Cycle::Prefill,
                    pool,
                    strip.len(),
                    Vec::new(),
                    &[],
                )?
                .context("missing scoring rows")?;
            ScoringRows {
                consumer: probe,
                position,
            }
            .record(self.library(), i * width, &logits)?;
        }
        Ok(Some(ScoreLogits::Recorded))
    }
    fn verify_device(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            !speculative || self.engine.borrow().draft().is_some(),
            "Glimmer speculative verify without a drafter"
        );
        let rows = sequences.iter().map(|(_, t)| t.len()).sum();
        self.step(
            sequences,
            if speculative {
                Cycle::Verify
            } else {
                Cycle::Decode
            },
            pool,
            rows,
            Vec::new(),
            &[],
        )
    }
    fn score_device(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        let rows = sequences.iter().map(|(_, t)| t.len()).sum();
        self.step(sequences, Cycle::Other, pool, rows, Vec::new(), &[])
    }
    fn verify_bucket_rows(&self, _: usize, _: bool) -> usize {
        self.engine.borrow().width()
    }
    fn verify_attention_trace(
        &self,
        contexts: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(
            move || serde_json::json!({"kind":"glimmer_gqa_swa2048_full","rows":rows,"contexts":contexts}),
        )
    }
    fn prefill_draft(
        &self,
        placement: &Placement,
        start: usize,
        chunk: &[u32],
        next: Option<u32>,
        seq: &mut DraftState,
    ) -> Result<()> {
        let draft = self
            .engine
            .borrow()
            .draft()
            .context("Glimmer drafter was not admitted")?;
        ensure!(
            !chunk.is_empty() && placement.len == start + chunk.len(),
            "Glimmer draft prefill differs from the committed target frontier"
        );
        let rows = chunk.len().min(TAP_ROWS);
        draft.update(placement.slot, start + chunk.len() - rows, rows)?;
        if !seq.ready && seq.valid_from > start {
            seq.valid_from = start;
        }
        if start == 0 {
            seq.valid_from = 0;
        }
        seq.ready = true;
        seq.anchor = next;
        Ok(())
    }
    fn draft(
        &self,
        sequences: &mut [scheduler::DraftSeq<'_, Placement, DraftState>],
        timing: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let draft = self
            .engine
            .borrow()
            .draft()
            .context("Glimmer drafter was not admitted")?;
        let started = std::time::Instant::now();
        let mut output = vec![Vec::new(); sequences.len()];
        for seq in sequences.iter_mut() {
            seq.seq.confidence.clear();
        }
        let selected = sequences
            .iter()
            .enumerate()
            .filter(|(_, seq)| seq.depth > 0)
            .map(|(index, seq)| {
                ensure!(
                    seq.seq.ready && seq.depth < draft.block,
                    "Glimmer draft continuation is cold or too wide"
                );
                Ok((
                    index,
                    DflashSeq {
                        slot: seq.placement.slot,
                        anchor: seq.seq.anchor.context("Glimmer draft anchor absent")?,
                        position: seq.placement.len,
                        valid_from: seq.seq.valid_from,
                    },
                    seq.depth,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let engine = self.engine.borrow();
        for batch in selected.chunks(draft.drafter.max_batch_sequences()) {
            let rows: Vec<_> = batch.iter().map(|(_, seq, _)| *seq).collect();
            let depths: Vec<_> = batch.iter().map(|(_, _, depth)| *depth).collect();
            let proposals = draft.draft_depths(&engine, &rows, &depths)?;
            ensure!(
                proposals.len() == batch.len(),
                "Glimmer draft output count differs from its batch"
            );
            for ((index, _, depth), proposal) in batch.iter().zip(proposals) {
                ensure!(
                    proposal.tokens.len() == *depth,
                    "Glimmer draft token count {} differs from requested depth {depth}",
                    proposal.tokens.len()
                );
                sequences[*index].seq.confidence = proposal.confidence;
                output[*index] = proposal.tokens;
            }
            timing.steps += 1;
        }
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(output)
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.engine
            .borrow()
            .draft()
            .map_or(cuteafd_core::HeadScore::None, |d| d.drafter.score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(d) = self.engine.borrow().draft() {
            d.drafter.set_selector_readback(traced, scored);
        }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
        Some(&draft.confidence)
    }
    fn accept(
        &self,
        verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>],
        speculative: bool,
    ) -> Result<()> {
        let draft = self.engine.borrow().draft();
        commit_verified(verified, draft.is_some(), speculative, |rows| {
            draft
                .as_ref()
                .context("Glimmer drafter missing during accept")?
                .update_batch(rows)
        })?;
        // The scheduler has consumed the rank-zero selection after the final peer join.
        self.engine.borrow().observe()
    }
}

/// Commit all neural packed-prefill tap tails in ONE batched drafter context
/// update, advancing `valid_from`/`ready`/`anchor` only after the update succeeds.
fn commit_prefill_packed_draft(
    sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
    planned: &[prefill_packing::Segment],
    update_draft_batch: impl FnOnce(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    let mut context_rows = Vec::new();
    for (sequence, segment) in sequences.iter().zip(planned) {
        if sequence.neural && segment.tap_rows > 0 {
            ensure!(
                segment
                    .tap_offset
                    .checked_add(segment.tap_rows)
                    .is_some_and(|end| end <= TAP_ROWS),
                "Glimmer packed prefill tap rows beyond {TAP_ROWS}"
            );
            let first = segment.start + segment.rows - segment.tap_rows;
            context_rows.extend((0..segment.tap_rows).map(|r| ContextRow {
                tap_row: segment.tap_offset + r,
                slot: sequence.placement.slot,
                position: first + r,
            }));
        }
    }
    if !context_rows.is_empty() {
        update_draft_batch(&context_rows)?;
    }
    for (sequence, segment) in sequences.iter_mut().zip(planned) {
        if sequence.neural && segment.tap_rows > 0 {
            if !sequence.draft.ready && sequence.draft.valid_from > segment.start {
                sequence.draft.valid_from = segment.start;
            }
            if segment.start == 0 {
                sequence.draft.valid_from = 0;
            }
            sequence.draft.ready = true;
            sequence.draft.anchor = sequence.next;
        }
    }
    Ok(())
}

/// Commit accepted verify rows onto target placements and drafter state, rolling
/// back any rejected suffix so the next decode step overwrites those KV positions
/// and committing all accepted tap rows across sequences in ONE batched drafter
/// context update (avoiding per-sequence context projection & upload sync stalls).
fn commit_verified(
    verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>],
    has_draft: bool,
    speculative: bool,
    mut update_draft_batch: impl FnMut(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    ensure!(
        !speculative || has_draft,
        "Glimmer speculative accept without a drafter"
    );
    for seq in verified.iter() {
        let keep = seq.kept.map_or(0, |(n, _)| n);
        ensure!(
            keep <= seq.rows.len(),
            "Glimmer accept beyond proposed rows"
        );
        if has_draft {
            if let Some((neural_keep, _)) = seq.neural_kept() {
                ensure!(
                    neural_keep > 0 && neural_keep == keep,
                    "Glimmer draft accept differs from the committed target state"
                );
                ensure!(
                    seq.first_row
                        .checked_add(neural_keep)
                        .is_some_and(|end| end <= TAP_ROWS),
                    "Glimmer drafter tap rows beyond {TAP_ROWS}"
                );
            }
        }
    }
    for seq in verified.iter_mut() {
        let keep = seq.kept.map_or(0, |(n, _)| n);
        seq.placement.len = seq.start + keep;
    }
    if has_draft {
        let mut context_rows = Vec::new();
        let mut updates = Vec::new();
        for (index, seq) in verified.iter().enumerate() {
            let Some((keep, after)) = seq.neural_kept() else {
                continue;
            };
            let slot = seq.placement.slot;
            context_rows.extend((0..keep).map(|r| ContextRow {
                tap_row: seq.first_row + r,
                slot,
                position: seq.start + r,
            }));
            updates.push((index, after));
        }
        if !context_rows.is_empty() {
            update_draft_batch(&context_rows)?;
        }
        for (index, after) in updates {
            verified[index].seq.ready = true;
            verified[index].seq.anchor = Some(after);
        }
    }
    Ok(())
}

impl Media for super::vision::Binding {
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        cfg: &cuteafd_loader_muse_glimmer::families::muse_glimmer::Config,
        context: usize,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.prepare(job, tokens, cfg.vocab_size, cfg.hidden_size, context)
    }
    fn validate(&self, tokens: &[u32], media: &RequestMedia) -> Result<()> {
        self.coordinates(tokens, media)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_unit_tracks_restored_frontiers_and_terminal_rows() -> Result<()> {
        let limits = Limits {
            rows: 4096,
            chunk_rows: 4096,
            max_context: 8192,
            taps: None,
        };
        let mut first = Placement {
            slot: 1,
            len: 63,
            ..Default::default()
        };
        let mut second = Placement {
            slot: 0,
            len: 2048,
            ..Default::default()
        };
        let (mut a, mut b) = (DraftState::default(), DraftState::default());
        let seqs = [
            scheduler::PrefillSeq {
                placement: &mut first,
                tokens: &[1; 65],
                start: 63,
                next: Some(42),
                draft: &mut a,
                neural: false,
            },
            scheduler::PrefillSeq {
                placement: &mut second,
                tokens: &[2; 4031],
                start: 2048,
                next: None,
                draft: &mut b,
                neural: false,
            },
        ];
        let (spans, _) = packed_segments(&seqs, &limits, false)?;
        assert_eq!(spans[0].tokens, 63..128);
        assert_eq!(spans[1].tokens, 2048..6079);
        assert_eq!(spans[0].rows, 0..65);
        assert_eq!(spans[1].rows, 65..4096);
        assert!(!spans[0].prompt_end && spans[1].prompt_end);
        assert!(packed_segments(
            &seqs,
            &Limits {
                rows: 4095,
                ..limits
            },
            false,
        )
        .is_err());
        seqs[1].placement.slot = 1;
        assert!(packed_segments(&seqs, &limits, false).is_err());
        // With neural drafting enabled, tap slices fit within TAP_ROWS and reject neural=true when disabled.
        let mut first_n = Placement { slot: 0, len: 0, ..Default::default() };
        let mut second_n = Placement { slot: 1, len: 100, ..Default::default() };
        let (mut da, mut db) = (DraftState::default(), DraftState::default());
        let neural_seqs = [
            scheduler::PrefillSeq {
                placement: &mut first_n,
                tokens: &[1; 512],
                start: 0,
                next: None,
                draft: &mut da,
                neural: true,
            },
            scheduler::PrefillSeq {
                placement: &mut second_n,
                tokens: &[2; 1024],
                start: 100,
                next: None,
                draft: &mut db,
                neural: true,
            },
        ];
        let draft_limits = Limits { taps: Some(TAP_ROWS), ..limits };
        assert!(packed_segments(&neural_seqs, &draft_limits, false).is_err());
        let (n_spans, n_planned) = packed_segments(&neural_seqs, &draft_limits, true)?;
        assert_eq!(n_spans.len(), 2);
        assert_eq!(n_planned[0].tap_rows, 512);
        assert_eq!(n_planned[0].tap_offset, 0);
        assert_eq!(n_planned[1].tap_rows, 1024);
        assert_eq!(n_planned[1].tap_offset, 512);
        Ok(())
    }

    #[test]
    fn step_requires_writable_tail_and_preserves_full_shared_prefix() -> Result<()> {
        let mut pool = RefPagePool::new(4, 64);
        let pages = pool.alloc(2)?;
        let mut placement = Placement {
            slot: 0,
            pages: pages.clone(),
            len: 63,
            media: None,
        };
        let rows = step_rows(&placement, &[42, 7], &pool, 6656)?;
        assert_eq!(rows[1].position, 64);
        let _fork = pool.fork(&pages, 64, 2)?;
        assert!(step_rows(&placement, &[42], &pool, 6656).is_err());
        placement.len = 64;
        assert_eq!(step_rows(&placement, &[42], &pool, 6656)?[0].position, 64);
        Ok(())
    }

    #[test]
    fn rejected_draft_rolls_back_target_frontier_kv_ring_and_drafter_taps() -> Result<()> {
        use crate::shared::qwen::scheduler::DraftState as _;
        use cuteafd_core::prefix::AppendRing;

        // Allocate enough private pages to span position 2112 (SWA wrap at DECODE_ROWS=64).
        let mut pool = RefPagePool::new(40, 64);
        let p0_pages = pool.alloc(34)?; // 2176 token capacity
        let p1_pages = pool.alloc(2)?;  // 128 token capacity (crosses page 0 -> 1 at 64)
        let p2_pages = pool.alloc(2)?;

        let mut p0 = Placement {
            slot: 0,
            pages: p0_pages,
            len: 2108,
            media: None,
        };
        let mut p1 = Placement {
            slot: 1,
            pages: p1_pages,
            len: 62,
            media: None,
        };
        let mut p2 = Placement {
            slot: 2,
            pages: p2_pages,
            len: 100,
            media: None,
        };
        let mut d0 = DraftState {
            anchor: Some(10),
            ready: true,
            valid_from: 0,
            confidence: vec![0.9, 0.8, 0.2],
        };
        let mut d1 = DraftState {
            anchor: Some(20),
            ready: true,
            valid_from: 0,
            confidence: vec![0.3, 0.1, 0.1],
        };
        let mut d2 = DraftState {
            anchor: Some(30),
            ready: true,
            valid_from: 0,
            confidence: vec![0.5, 0.4],
        };

        // Verify proposal rows cover [anchor, d1, d2, d3] across ring/page boundaries.
        // Note: Cycle::Verify leaves placement.len unchanged until accept/commit_verified.
        let verify_rows_0 = step_rows(&p0, &[10, 11, 12, 13], &pool, 6656)?;
        assert_eq!(verify_rows_0.iter().map(|r| r.position).collect::<Vec<_>>(), vec![2108, 2109, 2110, 2111]);
        let verify_rows_1 = step_rows(&p1, &[20, 21, 22, 23], &pool, 6656)?;
        assert_eq!(verify_rows_1.iter().map(|r| r.position).collect::<Vec<_>>(), vec![62, 63, 64, 65]);

        let mut batches: Vec<Vec<ContextRow>> = Vec::new();
        {
            let mut batch = [
                // Partial rejection: keep 2 of 4 (anchor + d1 accepted; d2, d3 rejected -> gap at tap_rows 2..4).
                scheduler::Verified {
                    placement: &mut p0,
                    seq: &mut d0,
                    start: 2108,
                    history: (),
                    rows: &[10, 11, 12, 13],
                    first_row: 0,
                    kept: Some((2, 99)),
                    finished: false,
                    neural: true,
                },
                // Zero-kept / cancelled verification in the middle: rolls back completely to start (100) and creates gap at tap_rows 4..7.
                scheduler::Verified {
                    placement: &mut p2,
                    seq: &mut d2,
                    start: 100,
                    history: (),
                    rows: &[30, 31, 32],
                    first_row: 4,
                    kept: None,
                    finished: true,
                    neural: true,
                },
                // Full draft rejection after the cancelled request: only anchor accepted (1 of 4 at tap_row 7).
                scheduler::Verified {
                    placement: &mut p1,
                    seq: &mut d1,
                    start: 62,
                    history: (),
                    rows: &[20, 21, 22, 23],
                    first_row: 7,
                    kept: Some((1, 88)),
                    finished: false,
                    neural: true,
                },
            ];
            commit_verified(&mut batch, true, true, |rows| {
                batches.push(rows.to_vec());
                Ok(())
            })?;
        }

        // 1. Exact target frontier rollback: rejected rows (2110..2112, 63..66, 100..103) are excluded.
        assert_eq!(p0.len, 2110);
        assert_eq!(p1.len, 63);
        assert_eq!(p2.len, 100);

        // 2. Drafter KV ring commits ALL accepted tap rows in ONE batched call (preserving rejection
        //    and middle-cancellation tap gaps so update_with marks gaps as slot = -1).
        assert_eq!(batches.len(), 1, "accept must issue ONE batched drafter.update call");
        assert_eq!(
            batches[0],
            vec![
                ContextRow { tap_row: 0, slot: 0, position: 2108 },
                ContextRow { tap_row: 1, slot: 0, position: 2109 },
                ContextRow { tap_row: 7, slot: 1, position: 62 },
            ]
        );
        assert!(d0.ready && d0.anchor == Some(99) && d0.valid_from == 0);
        assert!(d1.ready && d1.anchor == Some(88) && d1.valid_from == 0);
        assert!(d2.ready && d2.anchor == Some(30));

        // 3. Next decode step overwrites the exact rolled-back KV positions, and SWA AppendRing
        //    visibility excludes every rejected slot past the committed frontier.
        let next_rows_0 = step_rows(&p0, &[99, 100], &pool, 6656)?;
        assert_eq!(next_rows_0.iter().map(|r| r.position).collect::<Vec<_>>(), vec![2110, 2111]);
        let next_rows_1 = step_rows(&p1, &[88, 89], &pool, 6656)?;
        assert_eq!(next_rows_1.iter().map(|r| r.position).collect::<Vec<_>>(), vec![63, 64]);

        let ring = AppendRing::new(2048, 64, 64).context("valid SWA append ring")?;
        let visible_slots: Vec<u64> = ring
            .visible(p0.len as u64)
            .into_iter()
            .flat_map(|run| run.slot..run.slot + run.rows)
            .collect();
        assert_eq!(visible_slots.len(), 2048);
        assert!(visible_slots.contains(&(2109 % ring.rows)));
        assert!(!visible_slots.contains(&(2110 % ring.rows)));
        assert!(!visible_slots.contains(&(2111 % ring.rows)));

        // 4. Prefix-cache restore marks drafter cold at the frontier until subsequent commit re-arms it.
        d0.restored(p0.len);
        assert!(!d0.ready && d0.valid_from == 2110 && d0.pending_rows() == 0);

        // 5. Atomic failure: if the single batched drafter update fails, NO sequence updates ready/anchor.
        let mut d1_before = DraftState {
            anchor: Some(77),
            ready: false,
            valid_from: 0,
            confidence: Vec::new(),
        };
        let mut fail_batch = [
            scheduler::Verified {
                placement: &mut p0,
                seq: &mut d0,
                start: 2110,
                history: (),
                rows: &[99, 100],
                first_row: 0,
                kept: Some((2, 101)),
                finished: false,
                neural: true,
            },
            scheduler::Verified {
                placement: &mut p1,
                seq: &mut d1_before,
                start: 63,
                history: (),
                rows: &[88, 89],
                first_row: 2,
                kept: Some((1, 90)),
                finished: false,
                neural: true,
            },
        ];
        let mut fail_calls = 0usize;
        assert!(commit_verified(&mut fail_batch, true, true, |_| {
            fail_calls += 1;
            anyhow::bail!("injected drafter update failure")
        })
        .is_err());
        assert_eq!(fail_calls, 1);
        assert!(!d0.ready && d0.anchor == Some(99));
        assert!(!d1_before.ready && d1_before.anchor == Some(77));

        // 6. Fail-closed guards: speculative without drafter, keep > rows.len(), and neural keep == 0.
        let mut over = [scheduler::Verified {
            placement: &mut p0,
            seq: &mut d0,
            start: 2110,
            history: (),
            rows: &[99, 100],
            first_row: 0,
            kept: Some((3, 101)),
            finished: false,
            neural: true,
        }];
        assert!(commit_verified(&mut over, false, true, |_| Ok(())).is_err());
        assert!(commit_verified(&mut over, true, true, |_| Ok(())).is_err());

        let mut zero_neural = [scheduler::Verified {
            placement: &mut p0,
            seq: &mut d0,
            start: 2110,
            history: (),
            rows: &[99, 100],
            first_row: 0,
            kept: Some((0, 101)),
            finished: false,
            neural: true,
        }];
        assert!(commit_verified(&mut zero_neural, true, true, |_| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn prefill_packed_batches_drafter_updates_and_rolls_back_atomically_on_error() -> Result<()> {
        let mut p0 = Placement { slot: 0, len: 0, ..Default::default() };
        let mut p1 = Placement { slot: 1, len: 50, ..Default::default() };
        let mut p2 = Placement { slot: 2, len: 100, ..Default::default() };
        let mut d0 = DraftState { anchor: None, ready: false, valid_from: 999, confidence: Vec::new() };
        let mut d1 = DraftState { anchor: Some(11), ready: false, valid_from: 50, confidence: Vec::new() };
        let mut d2 = DraftState { anchor: None, ready: false, valid_from: 200, confidence: Vec::new() };
        let planned = [
            prefill_packing::Segment { first: 0, rows: 3, start: 0, tap_offset: 0, tap_rows: 2 },
            prefill_packing::Segment { first: 3, rows: 4, start: 50, tap_offset: 2, tap_rows: 0 },
            prefill_packing::Segment { first: 7, rows: 5, start: 100, tap_offset: 6, tap_rows: 3 },
        ];
        let mut batches: Vec<Vec<ContextRow>> = Vec::new();
        {
            let mut seqs = [
                scheduler::PrefillSeq { placement: &mut p0, tokens: &[1; 3], start: 0, next: Some(41), draft: &mut d0, neural: true },
                scheduler::PrefillSeq { placement: &mut p1, tokens: &[2; 4], start: 50, next: Some(42), draft: &mut d1, neural: false },
                scheduler::PrefillSeq { placement: &mut p2, tokens: &[3; 5], start: 100, next: Some(43), draft: &mut d2, neural: true },
            ];
            commit_prefill_packed_draft(&mut seqs, &planned, |rows| {
                batches.push(rows.to_vec());
                Ok(())
            })?;
        }
        assert_eq!(batches.len(), 1, "packed prefill must issue ONE batched drafter.update call");
        assert_eq!(batches[0], vec![
            ContextRow { tap_row: 0, slot: 0, position: 1 },
            ContextRow { tap_row: 1, slot: 0, position: 2 },
            ContextRow { tap_row: 6, slot: 2, position: 102 },
            ContextRow { tap_row: 7, slot: 2, position: 103 },
            ContextRow { tap_row: 8, slot: 2, position: 104 },
        ]);
        assert!(d0.ready && d0.valid_from == 0 && d0.anchor == Some(41));
        assert!(!d1.ready && d1.valid_from == 50 && d1.anchor == Some(11));
        assert!(d2.ready && d2.valid_from == 100 && d2.anchor == Some(43));

        // Failure leaves no sequence's draft state mutated.
        d0.ready = false; d0.valid_from = 999; d0.anchor = None;
        d2.ready = false; d2.valid_from = 200; d2.anchor = None;
        let mut seqs = [
            scheduler::PrefillSeq { placement: &mut p0, tokens: &[1; 3], start: 0, next: Some(51), draft: &mut d0, neural: true },
            scheduler::PrefillSeq { placement: &mut p2, tokens: &[3; 5], start: 100, next: Some(53), draft: &mut d2, neural: true },
        ];
        assert!(commit_prefill_packed_draft(&mut seqs, &[planned[0], planned[2]], |_| {
            anyhow::bail!("injected packed prefill failure")
        })
        .is_err());
        assert!(!d0.ready && d0.valid_from == 999 && d0.anchor.is_none());
        assert!(!d2.ready && d2.valid_from == 200 && d2.anchor.is_none());
        Ok(())
    }
}
