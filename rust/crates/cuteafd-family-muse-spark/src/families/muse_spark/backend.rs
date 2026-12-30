//! Muse Spark on the shared scheduler (`qwen::scheduler::Backend`), text
//! only, with an optional DFlash2 drafter (`draft::MuseDraft`).
//!
//! - Prefill: one sequence's chunk as row units on the shared pipeline
//!   (`MusePrefill`, units interleaved per layer, each in its own slot), then
//!   the frontier advances by the chunk; logits for its last row.
//! - Decode/verify: one step over the batch (`forward::step`, the decode bank),
//!   every row scored (at most `HEAD_ROWS` per call: `decode_rows`).
//! - Accept: rows past the accepted frontier stay written but invisible: the
//!   sliding rings keep one 64-row rollback step beyond the window
//!   (`cache::swa_ring`) and full-layer records past the frontier are rewritten
//!   by the next step, so publication is the frontier alone.
//! - Drafter: every step taps the head rank's hidden rows after the tapped
//!   layers; prefill commits the call's tail (its last `TAP_ROWS` rows) as
//!   context, accept commits each sequence's kept rows, and a draft is one
//!   block per sequence from its anchor (`valid_from` bounds the context a
//!   restored prefix does not have).
use super::{engine::RankResources, experts::{SparkExperts, WaveSegment, WaveStep}, forward, prefill::{MusePrefill, PrefillCall},
    prefix::{MusePrefix, Placement}, step::{StepMetadata, StepSequence}};
use crate::shared::{prefix::{HostCopyEngine, PrefixArgs, Toggle},
    qwen::scheduler::{self, Backend}, token_io::{DeviceLogits, TokenEmbedding}};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{EncodeJob, EmbeddingCache, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool}};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_muse_spark::families::muse_spark::MuseSparkConfig;
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, SealSite};
use std::{cell::RefCell, ffi::c_void, path::Path};

/// Pack image/audio features with row offsets across the same sequence order as tokens.
fn step_media<'a>(groups: impl IntoIterator<Item = (Option<&'a RequestMedia>, usize, usize)>)
    -> Result<cuteafd_engine::media::MediaChunk> {
    let mut packed = cuteafd_engine::media::MediaChunk::default();
    let mut offset = 0u32;
    for (media, start, rows) in groups {
        let end = start.checked_add(rows).context("Muse media step extent overflow")?;
        if let Some(media) = media.filter(|media| media.needed(start, end).next().is_some()) {
            let mut chunk = cuteafd_engine::media::MediaChunk::default();
            media.write_chunk(start, end, &mut chunk)?;
            for index in chunk.indices {
                packed.indices.push(index.checked_add(offset).context("Muse media row overflow")?);
            }
            packed.features.extend(chunk.features);
        }
        offset = offset.checked_add(u32::try_from(rows)?).context("Muse packed step extent overflow")?;
    }
    Ok(packed)
}

/// The committed length after a verify step of `rows` from `len`: a plain
/// step commits every row (callers that never accept: probe scoring, cold
/// steps); a speculative one commits nothing until `accept`.
fn after_verify(len: usize, rows: usize, speculative: bool) -> usize { if speculative { len } else { len + rows } }

/// The length `accept` publishes: the step's start plus its kept rows (none
/// when a finished request keeps no state).
fn committed(start: usize, rows: usize, kept: Option<usize>) -> Result<usize> {
    let kept = kept.unwrap_or(0);
    ensure!(kept <= rows, "Muse accepted rows exceed the step");
    Ok(start + kept)
}

/// A drafted verify reaches the Sparks as MTP verify rows (each request's
/// rows stay under the BF16 cutoff: lossless); a plain step as decode.
pub(super) fn verify_kind(speculative: bool) -> cuteafd_transport::ExpertV2SourceKind {
    if speculative { cuteafd_transport::ExpertV2SourceKind::MtpVerify } else { cuteafd_transport::ExpertV2SourceKind::Decode }
}


/// A sequence's drafter state: the next block's anchor, whether its context
/// is current (prefilled or accepted through the frontier), and the first
/// position the drafter's context holds for it.
#[derive(Debug, Default)]
pub struct DraftState {
    anchor: Option<u32>,
    ready: bool,
    valid_from: usize,
    confidence: Vec<f32>,
}
impl scheduler::DraftState for DraftState {
    fn pending_rows(&self) -> usize { usize::from(self.ready && self.anchor.is_some()) }
    fn close(&mut self, token: u32) { self.anchor = Some(token); }
    /// A restored prefix has no drafter context: it starts cold at the frontier.
    fn restored(&mut self, frontier: usize) {
        self.ready = false;
        self.valid_from = frontier;
    }
}

pub struct MuseBackend<'r, 'a> {
    pub cfg: &'r MuseSparkConfig,
    pub ranks: &'r [RankResources<'a>],
    pub streams: Vec<*mut c_void>,
    table: &'r TokenEmbedding<'a>,
    experts: RefCell<&'r mut dyn SparkExperts>,
    peer: Option<&'r super::peer::MusePeer<'a>>,
    library: &'a NativeLibrary,
    profile: RefCell<[f64; 2]>,
    graphs: Vec<super::graphs::Graphs<'a>>,
    graph_enabled: std::cell::Cell<bool>,
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    graph_warming: std::cell::Cell<bool>,
    media_binding: super::media::Binding,
    /// Prefill units: rows and waves in flight; the sequence slots, context, pool pages.
    pub unit_rows: usize,
    packed_row_cap: Option<usize>,
    pub packed_fallback_reason: String,
    waves: usize,
    slots: usize,
    decode_rows: usize,
    context: usize,
    host_prefix_bytes: u64,
    pages: usize,
    ring_rows: usize,
    /// Each rank's onboarded experts (empty: every layer on the Sparks).
    local: RefCell<Vec<super::onboard::OnboardedExperts<'a>>>,
    /// The DFlash2 drafter on the head rank's stream (`--draft`).
    draft: Option<super::draft::MuseDraft<'a>>,
    /// Every rank's BMS page seal (BMS full pages only): the shared scheduler's commit seals.
    sealer: Option<crate::shared::bms_kernels::PreparedProgramSealer<'a>>,
}

/// Validate a scheduler commit without entering a device submission. The
/// verify clamp permits at most one closed page per admitted staging slot.
fn validate_prepared_commit(site: SealSite, seals: &[BmsSeal], admitted_slots: usize) -> Result<()> {
    use crate::shared::bms_seal::FROM_STAGING;
    ensure!(site == SealSite::Commit, "Muse prepared public sealer accepts only commit");
    let mut slots = std::collections::BTreeSet::new();
    ensure!(seals.iter().all(|seal| seal.start == FROM_STAGING && usize::try_from(seal.slot).is_ok_and(|slot| slot < admitted_slots)
        && slots.insert(seal.slot)), "Muse commit differs from admitted staging slots");
    Ok(())
}

impl BmsPageSealer for MuseBackend<'_, '_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        validate_prepared_commit(site, seals, self.slots)?;
        let sealer = self.sealer.as_ref().context("Muse commit without prepared sealer")?;
        let plan = sealer.plan_commit(seals)?;
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            let scope = sealer.issue(plan)?;
            scope.seal_commit()?;
            scope.finish()
        })
    }
}

impl<'r, 'a> MuseBackend<'r, 'a> {
    fn prefill_with(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize, scoring: Option<crate::shared::probe::ScoringRows<'_>>)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        ensure!(scoring.is_some() || logit_rows <= 1, "Muse multi-row prefill requires a row consumer");
        ensure!(logit_rows <= tokens.len(), "Muse prefill logit rows exceed tokens");
        let span = self.unit_rows.checked_mul(self.waves).context("Muse prefill span overflow")?;
        ensure!(!tokens.is_empty() && (!self.bms() || tokens.len() <= span)
            && placement.len.checked_add(tokens.len()).is_some_and(|end| end <= self.context), "Muse bounded prefill call");
        let units = super::prefill::call_units(placement.len, tokens.len(), self.unit_rows, self.waves, self.bms())?
            .into_iter().enumerate().map(|(index, rows)| crate::shared::prefill_pipeline::Unit { index, sequence: 0,
                segments: Vec::new(), rows, layers: 0..self.cfg.layers, slot: index % self.waves, barrier: false })
            .collect::<Vec<_>>();
        let call = PrefillCall { packed: Vec::new(), request: placement.slot as u64 + 1, slot: placement.slot, start: placement.len, tokens,
            pages: &placement.pages, ring_rows: self.ring_rows, slots: self.slots, media: placement.media.as_ref(), logit_rows, scoring };
        let inputs = super::prefill::prepare_inputs(&call, &units, self.unit_rows, span, self.bms())?;
        let planned = self.plan_prefill(&inputs)?;
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            let prepared = planned.map(|(sealer, plan)| sealer.issue(plan)).transpose()?;
            let mut ends = self.peer.map(|peer| (0..2).map(|rank| peer.rank(rank)).collect::<Vec<_>>()).unwrap_or_default();
            let peers = ends.iter_mut().map(|end| end as &mut dyn super::device::PeerExchange).collect();
            let mut experts = self.experts.borrow_mut();
            let mut local = self.local.borrow_mut();
            let mut hooks = MusePrefill::new(self.cfg, self.ranks, self.streams.clone(), self.table, &mut **experts, peers,
                call, &mut local, self.draft.as_ref(), inputs, prepared.as_ref())?;
            crate::shared::prefill_pipeline::run_prefill_units(&mut hooks, &units, self.waves)?;
            let logits = hooks.logits.take();
            drop(hooks);
            if let Some(prepared) = prepared { prepared.finish()?; }
            placement.len += tokens.len();
            if logit_rows == 0 { return Ok(None); }
            Ok(Some(if scoring.is_some() { crate::shared::probe::ScoreLogits::Recorded }
                else { crate::shared::probe::ScoreLogits::Device(self.logits(
                    logits.context("Muse prefill scored no rows")?, logit_rows)) }))
        })
    }

    fn plan_prefill(&self, inputs: &[super::prefill::UnitInput]) -> Result<Option<(&crate::shared::bms_kernels::PreparedProgramSealer<'a>, crate::shared::bms_kernels::PreparedPlan<'_, 'a>)>> {
        self.sealer.as_ref().map(|sealer| {
            let lists = inputs.iter().map(|input| input.seals.as_ref().context("Muse missing prefill seal plan"))
                .collect::<Result<Vec<_>>>()?;
            Ok((sealer, sealer.plan_prefill(&lists)?))
        }).transpose()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(cfg: &'r MuseSparkConfig, ranks: &'r [RankResources<'a>], streams: Vec<*mut c_void>,
        table: &'r TokenEmbedding<'a>, experts: &'r mut dyn SparkExperts, peer: Option<&'r super::peer::MusePeer<'a>>,
        unit_rows: usize, waves: usize, slots: usize, context: usize, pages: usize,
        local: Vec<super::onboard::OnboardedExperts<'a>>, draft: Option<super::draft::MuseDraft<'a>>,
        media_binding: super::media::Binding, packing: crate::shared::prefill_packing::PackingMode, host_prefix_bytes: u64,
        sealer: Option<crate::shared::bms_kernels::PreparedProgramSealer<'a>>) -> Result<Self> {
        ensure!(draft.as_ref().is_none_or(|draft| streams.last() == Some(&draft.stream)),
            "Muse drafter must run on the head rank's stream");
        ensure!(!ranks.is_empty() && streams.len() == ranks.len() && (ranks.len() == 1) == peer.is_none()
            && (local.is_empty() || local.len() == ranks.len()) && table.vocab() == cfg.vocab_size && table.hidden() == cfg.hidden,
            "Muse backend geometry differs from its ranks, embedding or layers");
        let decode_rows = ranks[0].decode_rows;
        ensure!(decode_rows > 0 && ranks.iter().all(|rank| rank.decode_rows == decode_rows),
            "Muse backend rank decode_rows differ");
        let ring_rows = usize::try_from(cuteafd_loader_muse_spark::placement::families::muse_spark::ring_rows(cfg)?)?;
        let (packed_row_cap, packed_fallback_reason) = if packing == crate::shared::prefill_packing::PackingMode::Exact {
            let mut cap = unit_rows;
            for rank in ranks { cap = cap.min(rank.programs.packed_cap()).min(rank.core.packed_cap()); }
            let mut reasons = Vec::new();
            if cap == 0 { reasons.push("coordinator program has no exact_row_cap attestation"); }
            // As in GLM, grouping/capacity does not attest native EXL3 arithmetic.
            if !local.is_empty() { reasons.push("onboarded EXL3 TP2/whole backend has no arithmetic-route attestation"); }
            reasons.push("Spark EXL3 backend has no arithmetic-route attestation");
            let reason = reasons.join("; ");
            tracing::info!(reason = %reason, "exact Muse packed prefill disabled; requests run alone");
            (Some(0), reason)
        } else { (None, String::new()) };
        let span = unit_rows.checked_mul(waves).context("Muse backend prefill span")?;
        ensure!(ranks.iter().all(|rank| rank.kv.bms.is_some() == sealer.is_some()
            && rank.kv.bms.as_ref().is_none_or(|bms| bms.plan.span_rows == span && bms.plan.staging.slots == slots)),
            "Muse prepared owner differs from admitted span/slots");
        // A packed member resuming mid-page would run past its page end in one unit (RFC #402
        // C4): BMS pages prefill every request alone, cut by `prefill::call_units`.
        let (packed_row_cap, packed_fallback_reason) = match &sealer {
            Some(_) => (Some(0), "BMS KV pages: a member resuming mid-page must end at that page's end".to_owned()),
            None => (packed_row_cap, packed_fallback_reason),
        };
        Ok(Self { cfg, ranks, streams, table, experts: RefCell::new(experts), peer, library: ranks[0].device.library,
            profile: RefCell::new([0.0; 2]), graphs: Vec::new(), graph_cycles: RefCell::new(None), graph_enabled: std::cell::Cell::new(false), graph_warming: std::cell::Cell::new(false), media_binding, unit_rows, packed_row_cap, packed_fallback_reason, waves, slots, decode_rows, context, host_prefix_bytes, pages, ring_rows,
            local: RefCell::new(local), draft, sealer })
    }

    /// Whether the full layers page BMS records (every rank seals).
    pub fn bms(&self) -> bool { self.sealer.is_some() }

    /// Attaches the rank graph banks and resolves `--decode-graph-buckets` (`buckets`)
    /// on this engine's bound programs (`live_rows::resolve_launch`); `charged` is the
    /// bucketed census admission charged on the same package (`live_rows::admitted_buckets`),
    /// the reserve every bank attaches with (`live_rows::check_charged`).
    pub fn configure_graphs(&mut self, enabled: bool, buckets: crate::shared::decode_graph::DecodeGraphBuckets,
        charged: bool, onboard_layers: usize) -> Result<()> {
        let ranks = self.ranks.len();
        let policies = (0..ranks).map(|rank|
            cuteafd_loader_muse_spark::serving_capacity::muse_graphs::policy(ranks, onboard_layers, rank, enabled, charged))
            .collect::<Result<Vec<_>, _>>()?;
        let state = crate::shared::decode_graph::DecodeGraphState::effective(enabled, policies);
        let mut probe = super::live_rows::Probe::default();
        for rank in self.ranks {
            probe.merge(super::live_rows::Probe { missing: rank.programs.missing_live(),
                program_edges: rank.programs.route_edges(self.decode_rows), core_edges: Vec::new() });
            probe.merge(super::live_rows::Probe { missing: rank.core.missing_live(self.decode_rows),
                program_edges: Vec::new(), core_edges: rank.core.route_edges(self.decode_rows)? });
        }
        let full = self.ranks[0].programs.full_format();
        let active = super::live_rows::resolve_launch(buckets, state, self.decode_rows, full, &probe)?;
        super::live_rows::check_charged(active, charged)?;
        if enabled {
            for ((local, rank), &stream) in self.local.borrow_mut().iter_mut().zip(self.ranks).zip(&self.streams) {
                rank.device.run(|| local.epilogue.initialize_identity(stream))?;
            }
            self.graphs = self.ranks.iter().enumerate().map(|(rank, resources)| {
                let bucketed = if active { Some((self.decode_rows, resources.step.header()?)) } else { None };
                super::graphs::Graphs::new(resources.device, rank, ranks, onboard_layers, charged, bucketed)
            }).collect::<Result<_>>()?;
        }
        if enabled {
            let streams = self.ranks.iter().zip(&self.streams).map(|(r, &s)| (r.device.id,s)).collect::<Vec<_>>();
            *self.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.library, &streams)?);
        }
        self.graph_enabled.set(enabled);
        if !enabled { return Ok(()); }
        // Every Muse segment is rank-local: `GRAPH_PREWARM=off` leaves them to
        // first-use capture (#2303).
        let Some(_startup) = crate::shared::decode_graph::sites::startup(
            super::graph_sites::spans("muse_spark.segment", false)) else { return Ok(()) };
        let layout = cuteafd_loader_muse_spark::serving_capacity::muse_graphs::layout(ranks, onboard_layers);
        let bases = (0..ranks).map(|rank|
            cuteafd_loader_muse_spark::serving_capacity::muse_graphs::policy(ranks, onboard_layers, rank, true, charged)
                .map(|policy| policy.base_bytes)).collect::<Result<Vec<_>, _>>()?;
        let traced = layout.map(|layout| cuteafd_loader_muse_spark::serving_capacity::muse_graphs::selected(layout, &bases)
            .into_iter().map(|entry| (entry.rows, entry.pin)).collect::<Vec<_>>());
        // Bucketed banks warm every ladder rung once (pinned where a traced width reaching
        // it is), plus the traced exact widths: the head (ExactRowOutsideGraph) and any
        // onboarded layer keep exact-row keys. Exact-row banks warm their trace's widths.
        let selected = match (self.graphs.first().and_then(super::graphs::Graphs::bucketed), traced) {
            (Some(width), traced) => {
                let traced = traced.unwrap_or_default();
                let key = |rows| super::live_rows::graph_rows(Some(width), rows);
                let mut selected: Vec<(usize, bool)> = super::live_rows::ladder(width).into_iter().map(|rung|
                    (rung, traced.iter().any(|&(rows, pin)| pin && rows <= width && key(rows) == rung))).collect();
                for &(rows, pin) in &traced {
                    match selected.iter_mut().find(|(seen, _)| *seen == rows) {
                        Some(entry) => entry.1 |= pin,
                        None => selected.push((rows, pin)),
                    }
                }
                selected
            }
            (None, Some(traced)) => traced,
            (None, None) => {
                tracing::warn!(ranks, onboard_layers, "Muse layout has no graph trace; bootstrap is empty and unpinned");
                return Ok(());
            }
        };
        // Before the scheduler exists, page 0 and ring slot 0 are scratch. No
        // prefix, request or drafter context owns them; live admission overwrites
        // every visible row before reading it. The table pitch is fixed already.
        self.graph_warming.set(true);
        let warmed = (|| -> Result<()> {
            for (rows, pin) in selected {
                if rows > self.unit_rows || rows > self.decode_rows { continue; }
                let tokens = vec![1; rows];
                let mut placement = Placement { slot: 0, pages: vec![0], len: 0, media: None };
                // Initialize shape-specific lazy native state before observing graph growth:
                // exact-row banks run the step without graphs; bucketed banks run their
                // sections eagerly at the rung with the live twins the capture records.
                let bucketed = self.graphs.iter().any(|bank| bank.bucketed().is_some());
                if bucketed { for bank in &self.graphs { bank.set_touch(true); } } else { self.graph_enabled.set(false); }
                let touched = self.step(&[(&mut placement, &tokens)], cuteafd_transport::ExpertV2SourceKind::Decode);
                if bucketed { for bank in &self.graphs { bank.set_touch(false); } } else { self.graph_enabled.set(true); }
                touched?;
                self.diagnostic_sync()?;
                for rank in self.ranks {
                    crate::shared::decode_graph::device::observe_device(self.library, rank.device.id)?;
                }
                // Pin the bucketed sections' rung and the exact-row keys' width.
                if pin { for bank in &self.graphs { bank.pin_rows(rows); bank.pin_rows(bank.graph_rows(rows)); } }
                self.step(&[(&mut placement, &tokens)], cuteafd_transport::ExpertV2SourceKind::Decode)?;
                self.diagnostic_sync()?;
            }
            Ok(())
        })();
        self.graph_warming.set(false);
        warmed
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        if !self.graph_enabled.get() { return Ok(()) }
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
            // SAFETY: rank graph operands are persistent engine storage.
            unsafe { cycles.begin_persistent(|visit| { for bank in &self.graphs { bank.visit(visit)?; } Ok(()) })?; }
        }
        Ok(())
    }

    fn graph_completed(&self) -> Result<()> {
        if !self.graph_enabled.get() { return Ok(()) }
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        for bank in &self.graphs { bank.tick(); }
        // SAFETY: all rank graph work for this step has been submitted.
        unsafe { cycles.complete()?; }
        if self.graph_warming.get() {
            // Startup captures must be measured before the next geometry.
            let wait = std::time::Instant::now();
            self.diagnostic_sync()?;
            cycles.record_drain(wait.elapsed());
            cycles.poll()?;
        }
        Ok(())
    }

    pub(super) fn diagnostic_graph_width(&self) -> Option<usize> {
        self.graph_enabled.get().then(|| self.draft.as_ref().map_or(0, |draft| draft.block - 1))
    }

    pub(super) fn diagnostic_require_graph_rows(&self, rows: usize) -> Result<()> {
        ensure!(self.graph_enabled.get() && !self.graphs.is_empty()
            && self.graphs.iter().all(|bank| bank.retains_rows(rows)),
            "Muse graph oracle requires retained {rows}-row graphs on every rank; increase GPU_GRAPH_RESERVE");
        Ok(())
    }

    fn head_rank(&self) -> usize { self.ranks.len() - 1 }

    pub(super) fn diagnostic_sync(&self) -> Result<()> {
        for (rank, &stream) in self.ranks.iter().zip(&self.streams) {
            // SAFETY: the backend retains these streams and all their producers.
            rank.device.run(|| unsafe { self.library.cuda_stream_synchronize(stream) })?;
        }
        Ok(())
    }

    fn shutdown(&self) -> Result<()> {
        let result = super::engine::shutdown(&mut **self.experts.borrow_mut(), self.peer, self.ranks, &self.streams);
        // This backend owns queued local/draft storage; failed drainage
        // cannot return and allow those fields to be destroyed.
        crate::shared::decode_graph::fatal_drain(result, "Muse backend terminal teardown");
        Ok(())
    }

    /// The served verify with graphs bypassed: probe scoring, and the eager
    /// control arm of the graph oracles. Serving never takes this path.
    pub(super) fn verify_eager(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool,
        kind: cuteafd_transport::ExpertV2SourceKind) -> Result<Option<DeviceLogits>> {
        ensure!(!speculative || self.draft.is_some(), "Muse speculative verify without a drafter");
        let enabled = self.graph_enabled.replace(false);
        let result = self.verify_rows(sequences, speculative, kind);
        self.graph_enabled.set(enabled);
        result
    }

    fn verify_rows(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool,
        kind: cuteafd_transport::ExpertV2SourceKind) -> Result<Option<DeviceLogits>> {
        let logits = self.step(sequences, kind)?;
        for (placement, tokens) in sequences.iter_mut() { placement.len = after_verify(placement.len, tokens.len(), speculative); }
        Ok(Some(logits))
    }

    fn logits(&self, buffer: cuteafd_ffi::CuteafdDeviceBuffer, rows: usize) -> DeviceLogits {
        DeviceLogits { ptr: buffer.ptr.cast_const(), rows, vocab: self.cfg.vocab_size, stride: self.cfg.vocab_size,
            stream: self.streams[self.head_rank()], greedy: None }
    }

    /// One decode/verify step over `sequences` (each from its committed length).
    fn step(&self, sequences: &[(&mut Placement, &[u32])], kind: cuteafd_transport::ExpertV2SourceKind)
        -> Result<DeviceLogits> {
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            let rows = sequences.iter().map(|(_, tokens)| tokens.len()).sum::<usize>();
            ensure!((1..=self.decode_rows).contains(&rows), "Muse decode step of {rows} rows (at most {})", self.decode_rows);
            let described = sequences.iter().map(|(placement, tokens)| StepSequence { slot: placement.slot,
                start: placement.len, rows: tokens.len(), pages: &placement.pages }).collect::<Vec<_>>();
            let mut meta = StepMetadata::build(&described, self.ring_rows, self.slots, self.unit_rows, false)?
                .with_stride(self.ranks[0].step.tables.stride)?;
            if self.bms() { meta = meta.with_bms_staging(&described, None)?; }
            let wave = WaveStep { segments: sequences.iter().map(|(placement, tokens)| WaveSegment {
                request: placement.slot as u64 + 1, rows: tokens.len() }).collect(), kind };
            let media = step_media(sequences.iter().map(|(placement, tokens)|
                (placement.media.as_ref(), placement.len, tokens.len())))?;
            let tokens = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect::<Vec<_>>();
            let mut ends = self.peer.map(|peer| (0..2).map(|rank| peer.rank(rank)).collect::<Vec<_>>()).unwrap_or_default();
            let peers = ends.iter_mut().map(|end| end as &mut dyn super::device::PeerExchange).collect();
            let mut experts = self.experts.borrow_mut();
            let cycle = if self.graph_warming.get() {
                crate::shared::decode_graph::device::Cycle::Other
            } else if kind == cuteafd_transport::ExpertV2SourceKind::MtpVerify {
                crate::shared::decode_graph::device::Cycle::Verify
            } else { crate::shared::decode_graph::device::Cycle::Decode };
            for bank in &self.graphs { bank.cycle(cycle); }
            self.begin_graph_cycle()?;
            let logits = forward::step(self.cfg, self.ranks, &self.streams, self.table, &tokens, &media, &meta, false, wave,
                &mut **experts, peers, &mut self.local.borrow_mut(), self.draft.as_ref(),
                0..rows,
                if self.graph_enabled.get() { &self.graphs } else { &[] })?;
            self.graph_completed()?;
            Ok(self.logits(logits, rows))
        })
    }
}

impl<'r, 'a> Backend<'a> for MuseBackend<'r, 'a> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = ();
    type Prefix = MusePrefix<'r, 'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry { family: "muse_spark", vocab_size: self.cfg.vocab_size, max_context: self.context,
            slots: self.slots, prefill_rows: self.unit_rows * self.waves, decode_rows: self.decode_rows }
    }
    fn scoring_verify_capacity(&self) -> usize {
        scoring_verify_capacity(self.decode_rows)
    }
    /// Every Muse message opens with `<|start|>` (turn boundaries for prefix marks).
    fn message_starts(&self) -> &[&str] { &[cuteafd_api::openai::chat::muse::START] }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::MUSE_USER) }
    fn library(&self) -> &'a NativeLibrary { self.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ensure!(args.prefix_partial == Toggle::Off, "Muse restores exact frontiers only");
        let family = MusePrefix::new(self.cfg, self.ranks, &self.streams, self.slots as u64, self.pages,
            args.mark_rule_with_host(lanes, self.host_prefix_bytes > 0).slots(super::prefix::mark_bytes_with_formats(self.cfg, self.ranks.len(),
                self.ranks[0].kv.full_format, self.ranks[0].kv.sliding_format)?))?;
        let layout = family.layout();
        // The host tier copies the registered record pools and mark arenas.
        let mut admitted = args.clone();
        admitted.host_cache_bytes = crate::shared::prefix::budget::HostBudget::Bytes(self.host_prefix_bytes);
        let host = admitted.resolve_host_config(layout, self.context, lanes)?.map(|config|
            HostCopyEngine::registered_owned(self.library, family.snapshot_owners()).map(|copy| (config, copy)))
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let config = PrefixConfig { entries: args.table_entries(&layout, family.slots()), mark_slots: family.slots(), keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens };
        let cache = PrefixCache::new(layout, config, host)?;
        cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, Some((layout.pages * layout.page_rows) as u64),
            layout.pages as u64, &family.record_format().to_string(), host_bytes);
        Ok((family, cache))
    }
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.media_binding.prepare(job, tokens, self.cfg.vocab_size, self.cfg.hidden, self.context)
    }
    fn probe_features(&self, prompt: &scheduler::Prompt, media: &mut RequestMedia, cache: &mut EmbeddingCache,
        snapshot: &Path) -> Result<()> {
        self.media_binding.coordinates(&prompt.tokens, media)?;
        super::media::probe_features(prompt, media, cache, snapshot)
    }
    fn coordinates(&self, tokens: &[u32], _job: &NativeRequest, media: &RequestMedia) -> Result<()> {
        self.media_binding.coordinates(tokens, media)
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement { slot: slot as usize, pages, len: 0, media: None }
    }
    fn bind_request(&self, placement: &mut Placement, _coordinates: (), media: RequestMedia, tokens: &[u32],
        resume: usize) -> Result<()> {
        self.media_binding.coordinates(tokens, &media)?;
        ensure!(resume <= tokens.len() && placement.len == resume, "Muse media bind frontier differs");
        placement.media = Some(media);
        Ok(())
    }
    fn history(&self, _placement: &Placement) {}
    fn require_live(&self) -> Result<()> {
        self.experts.borrow().require_live()?;
        self.peer.map_or(Ok(()), |peer| peer.exchange().require_live())
    }
    fn log_table_stats(&self, _phase: &str) {}

    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        Some(crate::shared::prefill_packing::Limits {
            // Exact mode is narrowed by the loaded coordinator/expert attestation.
            rows: self.unit_rows, chunk_rows: self.unit_rows, max_context: self.context,
            taps: self.draft.as_ref().map(|_| crate::shared::speculation::dflash::TAP_ROWS),
        })
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packed_row_cap)
    }
    fn prefill_packed(&self, sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
        _pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
        -> Result<Vec<Result<()>>> {
        use crate::shared::prefill_packing;
        // Over BMS pages each member is one unit of the launch: refuse an illegal one before
        // the submission, whose failure would stop the engine.
        let chunks = sequences.iter().map(|s| (s.placement.len, s.tokens.len())).collect::<Vec<_>>();
        ensure!(!self.bms() || crate::shared::bms_seal::packable(&chunks),
            "Muse packed BMS members {chunks:?} are not each one legal BMS unit");
        let limits = self.checked_packed_limits()?.context("Muse packing limits")?;
        let segments = prefill_packing::plan(&chunks, &limits)?;
        let mut tokens = Vec::new();
        let mut packed = Vec::new();
        for (sequence, &segment) in sequences.iter().zip(&segments) {
            ensure!(sequence.start == sequence.placement.len && sequence.placement.media.as_ref()
                .is_none_or(|media| media.spans().is_empty()), "Muse packed member frontier/media");
            tokens.extend_from_slice(sequence.tokens);
            packed.push((super::step::StepSequence { slot: sequence.placement.slot, start: segment.start,
                rows: segment.rows, pages: &sequence.placement.pages }, segment));
        }
        let units = vec![crate::shared::prefill_pipeline::Unit { index: 0, sequence: 0, segments: Vec::new(),
            rows: 0..tokens.len(), layers: 0..self.cfg.layers, slot: 0, barrier: false }];
        let call = PrefillCall { packed, request: 0, slot: 0, start: 0, tokens: &tokens, pages: &[],
            ring_rows: self.ring_rows, slots: self.slots, logit_rows: 0, media: None, scoring: None };
        let inputs = super::prefill::prepare_inputs(&call, &units, self.unit_rows, self.unit_rows, self.bms())?;
        let planned = self.plan_prefill(&inputs)?;
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            let prepared = planned.map(|(sealer, plan)| sealer.issue(plan)).transpose()?;
            let mut ends = self.peer.map(|peer| (0..2).map(|rank| peer.rank(rank)).collect::<Vec<_>>()).unwrap_or_default();
            let peers = ends.iter_mut().map(|end| end as &mut dyn super::device::PeerExchange).collect();
            let mut experts = self.experts.borrow_mut();
            let mut local = self.local.borrow_mut();
            let mut hooks = MusePrefill::new(self.cfg, self.ranks, self.streams.clone(), self.table, &mut **experts,
                peers, call, &mut local, self.draft.as_ref(), inputs, prepared.as_ref())?;
            // Eager launches only: changing segment geometry never captures a graph.
            crate::shared::prefill_pipeline::run_prefill_units(&mut hooks, &units, self.waves)?;
            drop(hooks);
            if let Some(prepared) = prepared { prepared.finish()?; }
            Ok(())
        })?;
        // The call's immutable page references have now been consumed. The
        // drafter/head phase has its own guard and cannot affect the closed
        // seal scope (the unit runner issued all consumers).
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            for (sequence, segment) in sequences.iter_mut().zip(&segments) {
                sequence.placement.len = segment.start + segment.rows;
            }
            if sequences.iter().any(|sequence| sequence.neural) {
                let draft = self.draft.as_ref().context("Muse packed drafter not admitted")?;
                commit_prefill_packed_draft(sequences, &segments, |rows| draft.update_batch(rows))?;
            }
            prefill_packing::finish_members(segments.len(), |i| {
                let rank = &self.ranks[self.head_rank()];
                let row = segments[i].end_row() - 1;
                let logits = rank.device.run(|| forward::head(self.cfg, rank, &rank.lane.views,
                    row..row + 1, self.streams[self.head_rank()]))?;
                Ok(self.logits(logits, 1))
            }, on_logits)
        })
    }
    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize, _pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        match self.prefill_with(placement, tokens, logit_rows, None)? {
            Some(crate::shared::probe::ScoreLogits::Device(logits)) => Ok(Some(logits)),
            None => Ok(None),
            Some(_) => unreachable!("ordinary Muse prefill returns device logits"),
        }
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        position: usize, probe: &crate::shared::probe::ProbeRef, _pool: &RefPagePool)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        self.prefill_with(placement, tokens, logit_rows,
            (logit_rows > 1).then_some(crate::shared::probe::ScoringRows { consumer: probe, position }))
    }

    /// Scores every row of every sequence (an anchor and its drafts) from its
    /// committed length. Speculative rows commit through `accept` (the kept
    /// rows); a plain step commits all of its rows here, as the shared
    /// contract requires of the non-accepting callers (probe scoring, cold steps).
    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool, _pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        ensure!(!speculative || self.draft.is_some(), "Muse speculative verify without a drafter");
        self.verify_rows(sequences, speculative, verify_kind(speculative))
    }
    /// Teacher-forced decode steps, eager, as a plain live step (#838).
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], _pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        self.verify_eager(sequences, false, verify_kind(false))
    }
    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize { rows }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move || serde_json::json!({"kind": "muse_gqa_swa2048_full", "rows": rows, "contexts": contexts}))
    }
    /// The chunk's tail was tapped during its prefill call: commit it as context.
    fn prefill_draft(&self, placement: &Placement, start: usize, chunk: &[u32], next: Option<u32>,
        seq: &mut DraftState) -> Result<()> {
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            let draft = self.draft.as_ref().context("Muse drafter was not admitted")?;
            ensure!(!chunk.is_empty() && placement.len == start + chunk.len(),
                "Muse draft prefill differs from the committed target frontier");
            let rows = chunk.len().min(crate::shared::speculation::dflash::TAP_ROWS);
            draft.update(placement.slot, start + chunk.len() - rows, rows)?;
            if !seq.ready && seq.valid_from > start { seq.valid_from = start; }
            if start == 0 { seq.valid_from = 0; }
            seq.ready = true;
            seq.anchor = next;
            Ok(())
        })
    }
    fn draft(&self, sequences: &mut [scheduler::DraftSeq<'_, Placement, DraftState>], timing: &mut scheduler::DraftTiming, _selector: &mut crate::shared::token_io::TokenSelector<'_>)
        -> Result<Vec<Vec<u32>>> {
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            let draft = self.draft.as_ref().context("Muse drafter was not admitted")?;
            let started = std::time::Instant::now();
            let mut output = vec![Vec::new(); sequences.len()];
            for seq in sequences.iter_mut() { seq.seq.confidence.clear(); }
            let selected = sequences.iter().enumerate().filter(|(_, seq)| seq.depth > 0).map(|(index, seq)| {
                ensure!(seq.seq.ready && seq.depth < draft.block, "Muse draft continuation is cold or too wide");
                Ok((index, crate::shared::speculation::dflash::DraftSeq { slot: seq.placement.slot,
                    anchor: seq.seq.anchor.context("Muse draft anchor absent")?, position: seq.placement.len,
                    valid_from: seq.seq.valid_from }, seq.depth))
            }).collect::<Result<Vec<_>>>()?;
            let last = self.ranks.len() - 1;
            for batch in selected.chunks(draft.drafter.max_batch_sequences()) {
                let rows = batch.iter().map(|(_, seq, _)| *seq).collect::<Vec<_>>();
                let depths = batch.iter().map(|(_, _, depth)| *depth).collect::<Vec<_>>();
                let proposals = draft.draft_depths(self.cfg, &self.ranks[last], self.table, &rows, &depths)?;
                ensure!(proposals.len() == batch.len(), "Muse draft output count differs from its batch");
                for ((index, _, depth), proposal) in batch.iter().zip(proposals) {
                    ensure!(proposal.tokens.len() == *depth,
                        "Muse draft token count {} differs from requested depth {depth}", proposal.tokens.len());
                    sequences[*index].seq.confidence = proposal.confidence;
                    output[*index] = proposal.tokens;
                }
                timing.steps += 1;
            }
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(output)
        })
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.draft.as_ref().map_or(cuteafd_core::HeadScore::None, |d| d.drafter.score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(d) = &self.draft { d.drafter.set_selector_readback(traced, scored); }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> { Some(&draft.confidence) }

    /// The frontier advances by the kept rows; a drafting sequence's kept rows
    /// (tapped by the verify step at its offset) become drafter context.
    /// The shared scheduler seals the pages a commit completes and clamps verify windows to the
    /// anchor's page through this (RFC #402 C4, C5); `None` leaves every non-BMS format as is.
    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> { self.sealer.as_ref().map(|_| self as &dyn BmsPageSealer) }

    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>], speculative: bool) -> Result<()> {
        crate::shared::experts::rtx::pair::submit(|| self.require_live(), || self.shutdown(), || {
            commit_verified(verified, self.draft.is_some(), speculative, |rows| {
                self.draft.as_ref().context("Muse drafter missing during accept")?.update_batch(rows)
            })
        })
    }
}

fn commit_prefill_packed_draft(
    sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
    segments: &[crate::shared::prefill_packing::Segment],
    update_draft_batch: impl FnOnce(&[crate::shared::speculation::dflash::ContextRow]) -> Result<()>,
) -> Result<()> {
    use crate::shared::speculation::dflash::{ContextRow, TAP_ROWS};
    let mut context_rows = Vec::new();
    for (sequence, segment) in sequences.iter().zip(segments) {
        if sequence.neural && segment.tap_rows > 0 {
            ensure!(segment.tap_offset.checked_add(segment.tap_rows).is_some_and(|end| end <= TAP_ROWS),
                "Muse packed prefill tap rows beyond {TAP_ROWS}");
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
    for (sequence, segment) in sequences.iter_mut().zip(segments) {
        if sequence.neural {
            if !sequence.draft.ready && sequence.draft.valid_from > segment.start { sequence.draft.valid_from = segment.start; }
            if segment.start == 0 { sequence.draft.valid_from = 0; }
            sequence.draft.ready = true;
            sequence.draft.anchor = sequence.next;
        }
    }
    Ok(())
}

fn commit_verified(
    verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>],
    has_draft: bool,
    speculative: bool,
    mut update_draft_batch: impl FnMut(&[crate::shared::speculation::dflash::ContextRow]) -> Result<()>,
) -> Result<()> {
    use crate::shared::speculation::dflash::{ContextRow, TAP_ROWS};
    ensure!(!speculative || has_draft, "Muse speculative accept without a drafter");
    for sequence in verified.iter() {
        let next_len = committed(sequence.start, sequence.rows.len(), sequence.kept.map(|(rows, _)| rows))?;
        if has_draft {
            if let Some((keep, _)) = sequence.neural_kept() {
                ensure!(keep > 0 && next_len == sequence.start + keep,
                    "Muse draft accept differs from the committed target state");
                ensure!(sequence.first_row.checked_add(keep).is_some_and(|end| end <= TAP_ROWS),
                    "Muse drafter tap rows beyond {TAP_ROWS}");
            }
        }
    }
    for sequence in verified.iter_mut() {
        sequence.placement.len = committed(sequence.start, sequence.rows.len(), sequence.kept.map(|(rows, _)| rows))?;
    }
    if has_draft {
        let mut context_rows = Vec::new();
        let mut updates = Vec::new();
        for (index, sequence) in verified.iter().enumerate() {
            let Some((keep, after)) = sequence.neural_kept() else { continue };
            let slot = sequence.placement.slot;
            context_rows.extend((0..keep).map(|r| ContextRow {
                tap_row: sequence.first_row + r,
                slot,
                position: sequence.start + r,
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

fn scoring_verify_capacity(decode_rows: usize) -> usize {
    decode_rows.min(cuteafd_loader_muse_spark::families::muse_spark::cache::SWA_RING_STEP as usize)
}

#[cfg(test)]
mod tests {
    #[test]
    fn wide_decode_rows_chunks_muse_scoring_within_swa_ring_step() -> anyhow::Result<()> {
        use crate::shared::probe::{score_plan, ScorePath};
        let capacity = super::scoring_verify_capacity(128);
        assert_eq!(capacity, 64);
        assert_eq!(super::scoring_verify_capacity(32), 32);

        let steps = score_plan(583, 64, 4096, capacity, None, ScorePath::Decode, false)?;
        let decode_steps: Vec<_> = steps.iter().filter(|step| step.path == ScorePath::Decode).collect();
        assert!(!decode_steps.is_empty());
        let pages: Vec<u32> = (0..16).collect();
        let ring_rows = 2048 + cuteafd_loader_muse_spark::families::muse_spark::cache::SWA_RING_STEP as usize;
        for step in decode_steps {
            assert!(step.tokens.len() <= 64, "Muse scoring chunk {} exceeds SWA_RING_STEP", step.tokens.len());
            super::StepMetadata::build(
                &[super::StepSequence { slot: 0, start: step.tokens.start, rows: step.tokens.len(), pages: &pages }],
                ring_rows,
                1,
                128,
                false,
            )?;
        }

        let err = score_plan(583, 64, 4096, capacity, Some(65), ScorePath::Decode, false).unwrap_err();
        assert!(err.to_string().contains("1..=64"), "{err:#}");
        let err = score_plan(583, 64, 4096, capacity, Some(128), ScorePath::Decode, false).unwrap_err();
        assert!(err.to_string().contains("1..=64"), "{err:#}");
        Ok(())
    }
    /// Prefix turn marks key on the checkpoint's `<|start|>` (not Qwen's
    /// `<|im_start|>`), resolved from the served snapshot when present.
    #[test]
    fn message_starts_are_the_checkpoints() {
        assert_eq!(cuteafd_api::openai::chat::muse::START, "<|start|>");
        let snapshots = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
            .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required"))
            .join("hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots");
        let snapshot = std::fs::read_dir(snapshots).expect("installed Muse snapshots")
            .next().expect("installed Muse snapshot").expect("read installed Muse snapshot");
        assert_eq!(crate::shared::prefix::marker_ids(&snapshot.path(), &["<|start|>"]).unwrap(), vec![200_022]);
    }

    use super::*;

    #[test]
    fn bms_prepared_commit_validation_and_verify_clamp() -> Result<()> {
        use crate::shared::{bms_seal::{commit_seals, FROM_STAGING}, draft::length::DraftLength};
        let mut seals = commit_seals(0, &[40, 41], 64, 63, 64)?;
        seals.extend(commit_seals(3, &[42, 43], 64, 127, 128)?);
        assert_eq!(seals, [BmsSeal { slot: 0, unit: 40, row: 0, start: FROM_STAGING },
            BmsSeal { slot: 3, unit: 43, row: 0, start: FROM_STAGING }]);
        validate_prepared_commit(SealSite::Commit, &seals, 4)?;
        let empty = commit_seals(0, &[40, 41], 64, 64, 70)?;
        assert!(empty.is_empty());
        validate_prepared_commit(SealSite::Commit, &empty, 4)?;
        assert!(validate_prepared_commit(SealSite::PrefillBefore { layer: 0 }, &seals, 4).is_err());
        assert!(validate_prepared_commit(SealSite::PrefillAfter { layer: 0 }, &empty, 4).is_err());
        for bad in [BmsSeal { slot: 0, ..seals[1] }, BmsSeal { slot: 4, ..seals[1] },
            BmsSeal { slot: -1, ..seals[1] }, BmsSeal { start: 0, ..seals[1] }] {
            assert!(validate_prepared_commit(SealSite::Commit, &[seals[0], bad], 4).is_err());
        }
        // Non-BMS formats retain the unclamped verify policy.
        assert_eq!(DraftLength::page_clamp(true, 130), 61);
        assert_eq!(DraftLength::page_clamp(false, 130), usize::MAX);
        Ok(())
    }

    /// CPU behavior tests above and shared prepared-commit fixture exercise
    /// validation and rank order. The structural check ties them to the real
    /// GPU entrypoints (which CPU tests cannot execute): all-rank plan precedes
    /// submission, issue precedes producer, finish follows producer. Ignore
    /// whitespace/indentation and bound each check by adjacent named methods.
    #[test]
    fn bms_prepared_guarded_call_and_commit_boundaries() {
        let src: String = include_str!("backend.rs").split_whitespace().collect();
        let section = |start: &str, end: &str| src.split_once(start).unwrap().1.split_once(end).unwrap().0;
        let ordinary = section("fnprefill_with(", "fnplan_prefill(");
        let packed = section("fnprefill_packed(", "fnprefill_device(");
        for route in [ordinary, packed] {
            assert!(route.find("self.plan_prefill(&inputs)").unwrap() < route.find("pair::submit(").unwrap());
            assert!(route.find("pair::submit(").unwrap() < route.find("sealer.issue(plan)").unwrap());
            assert!(route.find("sealer.issue(plan)").unwrap() < route.find("run_prefill_units(").unwrap());
            assert!(route.find("run_prefill_units(").unwrap() < route.find("prepared.finish()").unwrap());
        }
        let commit = section("implBmsPageSealerforMuseBackend", "impl<'r,'a>MuseBackend");
        assert!(commit.find("validate_prepared_commit(").unwrap() < commit.find("sealer.plan_commit(").unwrap());
        assert!(commit.find("sealer.plan_commit(").unwrap() < commit.find("pair::submit(").unwrap());
        assert!(commit.find("scope.seal_commit()").unwrap() < commit.find("scope.finish()").unwrap());
    }

    /// Spec == decode on BMS pages: every verify step (1..=64 rows, any anchor position) reads
    /// the decode attention program, never the prefill one, exactly like a plain decode row.
    #[test]
    fn bms_verify_steps_select_the_decode_attention_program() -> Result<()> {
        use super::super::{device::attention_route, programs::name_for_formats};
        use cuteafd_core::GqaRowServingLayout::{I4m, I8, I8I4m};
        let source = include_str!("backend.rs");
        let step = source.split_once("    fn step(&self").unwrap().1.split_once("\n    }\n").unwrap().0;
        // The served verify uploads per-query (decode) tables and runs the layers as a non-prefill step.
        assert!(step.contains("self.slots, self.unit_rows, false)?") && step.contains("&meta, false, wave"), "{step}");
        let pages: Vec<u32> = (0..64).collect();
        for full in [I4m, I8I4m] {
            for rows in 1..=64usize {
                for start in [0usize, 1, 63, 64, 1000 - rows] {
                    let sequence = StepSequence { slot: 2, start, rows, pages: &pages };
                    let meta = StepMetadata::build(std::slice::from_ref(&sequence), 2112, 4, 64, false)?
                        .with_bms_staging(std::slice::from_ref(&sequence), None)?;
                    assert!(meta.table_stride > 0 && meta.staging_slots.as_deref().unwrap().iter().all(|&slot| slot == 2));
                    let program = name_for_formats("muse2", &format!("attention_full_{}", attention_route(false)), full, I8);
                    assert_eq!(program, Some(format!("muse2_attention_full_decode{}", full.program_suffix())));
                }
            }
        }
        assert_eq!(attention_route(true), "prefill");
        Ok(())
    }

    #[test]
    fn packed_member_callback_failure_does_not_abort_its_partners() -> Result<()> {
        use crate::shared::{prefill_packing::finish_members, token_io::DeviceLogits};
        let mut consumed = Vec::new();
        let outcomes = finish_members(3, |_| Ok(DeviceLogits {
            ptr: std::ptr::null(), rows: 1, vocab: 1, stride: 1, stream: std::ptr::null_mut(), greedy: None,
        }), &mut |member, _| {
            consumed.push(member);
            Ok(if member == 1 { Err(anyhow::anyhow!("client cancelled")) } else { Ok(()) })
        })?;
        assert_eq!(consumed, [0, 1, 2]);
        assert!(outcomes[0].is_ok() && outcomes[1].is_err() && outcomes[2].is_ok());
        Ok(())
    }

    #[test]
    fn step_media_packs_partial_image_and_audio_spans_at_sequence_offsets() -> Result<()> {
        use cuteafd_core::{AudioKey, ImageKey, MediaKey, MediaSpan};
        fn ready(key: MediaKey, features: &[u8]) -> Result<RequestMedia> {
            let mut cache = EmbeddingCache::new(64);
            let _reservation = cache.reserve(key, features.len())?;
            let lease = cache.complete(key, std::sync::Arc::from(features))?;
            let mut media = RequestMedia::new(vec![MediaSpan { start: 2, len: 3, key }], 1, 8)?;
            media.attach(lease)?;
            Ok(media)
        }
        let image = ready(ImageKey([1; 32]).into(), &[10, 11, 20, 21, 30, 31])?;
        let audio = ready(AudioKey([1; 32]).into(), &[40, 41, 50, 51, 60, 61])?;
        let packed = step_media([(None, 0, 2), (Some(&image), 3, 3), (Some(&audio), 1, 4)])?;
        assert_eq!(packed.indices, [2, 3, 6, 7, 8]);
        assert_eq!(packed.features, [20, 21, 30, 31, 40, 41, 50, 51, 60, 61]);
        // A restored prefix may retain only span identities outside the current step.
        let cold = RequestMedia::new(image.spans().to_vec(), 1, 8)?;
        assert!(step_media([(Some(&cold), 5, 3)])?.indices.is_empty());
        assert!(step_media([(Some(&cold), 2, 1)]).is_err());
        assert!(step_media([(None, usize::MAX, 1)]).is_err());
        Ok(())
    }

    /// #838: scored decode steps were sent as prefill waves. Their replies were BF16 either way,
    /// since scored segments stay under the BF16 cutoff; the wave kind is what changed.
    #[test]
    fn decode_scoring_takes_the_plain_decode_wave_and_prefill_scoring_the_prefill_wave() {
        assert_eq!(verify_kind(false), cuteafd_transport::ExpertV2SourceKind::Decode);
        let score = include_str!("backend.rs").split_once("    fn score_device(").unwrap().1
            .split_once("    fn verify_bucket_rows(").unwrap().0;
        assert!(score.contains("self.verify_eager(sequences, false, verify_kind(false))") && !score.contains("Prefill"));
        assert!(include_str!("prefill.rs").contains("let wave = WaveStep { segments, kind: cuteafd_transport::ExpertV2SourceKind::Prefill };"));
    }

    /// The shared scheduler's decode round, on the host: a step of an anchor
    /// and its drafts is verified, the round walks the rows setting the length
    /// to each committed row and stops at the first mismatch, then accepts.
    /// Drafts longer than one row (the round DFlash2 drives) are not refused,
    /// commit exactly the kept rows, and a plain step's chunks (probe scoring,
    /// cold steps) advance the frontier with no accept between them.
    #[test]
    fn verify_and_accept_follow_the_shared_round() -> anyhow::Result<()> {
        for (drafted, agree) in [(0usize, 0usize), (3, 3), (7, 2), (7, 0)] {
            let start = 1000usize;
            let rows = drafted + 1;
            let speculative = rows > 1;
            assert_eq!(verify_kind(speculative), if speculative { cuteafd_transport::ExpertV2SourceKind::MtpVerify }
                else { cuteafd_transport::ExpertV2SourceKind::Decode });
            let mut len = after_verify(start, rows, speculative);
            assert_eq!(len, if speculative { start } else { start + rows });
            // `decode_round`: rows 0..=j commit; a draft the target disagrees with ends the walk.
            let mut kept = 0;
            for j in 0..rows {
                len = start + j + 1;
                kept = j + 1;
                if j >= agree { break; }
            }
            assert_eq!(committed(start, rows, Some(kept))?, len, "drafted {drafted} agree {agree}");
            assert_eq!(kept, (agree + 1).min(rows));
        }
        assert!(committed(0, 3, Some(4)).is_err());
        assert_eq!(committed(10, 3, None)?, 10);
        // Probe scoring: chunks of a teacher-forced tail, no accept between them.
        let (mut len, mut written) = (500usize, Vec::new());
        for chunk in [64usize, 64, 17] {
            written.push(len);
            len = after_verify(len, chunk, false);
        }
        assert_eq!(written, [500, 564, 628], "each chunk writes past the last");
        Ok(())
    }

    #[test]
    fn accept_batches_drafter_updates_across_rejection_gaps_cancellations_and_errors() -> Result<()> {
        use crate::shared::speculation::dflash::ContextRow;
        let mut p0 = Placement { slot: 0, pages: vec![0], len: 100, media: None };
        let mut p1 = Placement { slot: 1, pages: vec![1], len: 200, media: None };
        let mut p2 = Placement { slot: 2, pages: vec![2], len: 300, media: None };
        let mut p3 = Placement { slot: 3, pages: vec![3], len: 400, media: None };
        let mut d0 = DraftState { anchor: Some(1), ready: false, valid_from: 0, confidence: Vec::new() };
        let mut d1 = DraftState { anchor: Some(2), ready: false, valid_from: 0, confidence: Vec::new() };
        let mut d2 = DraftState { anchor: Some(3), ready: false, valid_from: 0, confidence: Vec::new() };
        let mut d3 = DraftState { anchor: Some(4), ready: false, valid_from: 0, confidence: Vec::new() };

        let mut batches: Vec<Vec<ContextRow>> = Vec::new();
        {
            let mut batch = [
                // Partial rejection: keep 2 of 4 -> gap at tap_rows 2..4.
                scheduler::Verified {
                    placement: &mut p0, seq: &mut d0, start: 100, history: (),
                    rows: &[10, 11, 12, 13], first_row: 0, kept: Some((2, 91)), finished: false, neural: true,
                },
                // Cancelled / zero-kept in the middle -> gap at tap_rows 4..7.
                scheduler::Verified {
                    placement: &mut p1, seq: &mut d1, start: 200, history: (),
                    rows: &[20, 21, 22], first_row: 4, kept: None, finished: true, neural: true,
                },
                // Non-neural request in the middle -> gap at tap_rows 7..9.
                scheduler::Verified {
                    placement: &mut p2, seq: &mut d2, start: 300, history: (),
                    rows: &[30, 31], first_row: 7, kept: Some((2, 93)), finished: false, neural: false,
                },
                // Kept 1 of 4 after gaps -> tap_row 9.
                scheduler::Verified {
                    placement: &mut p3, seq: &mut d3, start: 400, history: (),
                    rows: &[40, 41, 42, 43], first_row: 9, kept: Some((1, 94)), finished: false, neural: true,
                },
            ];
            commit_verified(&mut batch, true, true, |rows| {
                batches.push(rows.to_vec());
                Ok(())
            })?;
        }
        assert_eq!((p0.len, p1.len, p2.len, p3.len), (102, 200, 302, 401));
        assert_eq!(batches.len(), 1, "Muse accept must issue ONE batched drafter.update call");
        assert_eq!(batches[0], vec![
            ContextRow { tap_row: 0, slot: 0, position: 100 },
            ContextRow { tap_row: 1, slot: 0, position: 101 },
            ContextRow { tap_row: 9, slot: 3, position: 400 },
        ]);
        assert!(d0.ready && d0.anchor == Some(91));
        assert!(!d1.ready && d1.anchor == Some(2));
        assert!(!d2.ready && d2.anchor == Some(3));
        assert!(d3.ready && d3.anchor == Some(94));

        // Failure leaves no sequence's draft ready/anchor advanced.
        d0.ready = false; d0.anchor = Some(11);
        d3.ready = false; d3.anchor = Some(44);
        let mut fail_batch = [
            scheduler::Verified {
                placement: &mut p0, seq: &mut d0, start: 102, history: (),
                rows: &[91, 92], first_row: 0, kept: Some((2, 95)), finished: false, neural: true,
            },
            scheduler::Verified {
                placement: &mut p3, seq: &mut d3, start: 401, history: (),
                rows: &[94, 95], first_row: 2, kept: Some((1, 96)), finished: false, neural: true,
            },
        ];
        assert!(commit_verified(&mut fail_batch, true, true, |_| anyhow::bail!("injected failure")).is_err());
        assert!(!d0.ready && d0.anchor == Some(11));
        assert!(!d3.ready && d3.anchor == Some(44));
        Ok(())
    }

    #[test]
    fn prefill_packed_batches_drafter_updates_and_rolls_back_atomically_on_error() -> Result<()> {
        use crate::shared::{prefill_packing::Segment, speculation::dflash::ContextRow};
        let mut p0 = Placement { slot: 0, pages: vec![0], len: 3, media: None };
        let mut p1 = Placement { slot: 1, pages: vec![1], len: 54, media: None };
        let mut p2 = Placement { slot: 2, pages: vec![2], len: 105, media: None };
        let mut d0 = DraftState { anchor: None, ready: false, valid_from: 999, confidence: Vec::new() };
        let mut d1 = DraftState { anchor: Some(11), ready: false, valid_from: 50, confidence: Vec::new() };
        let mut d2 = DraftState { anchor: None, ready: false, valid_from: 200, confidence: Vec::new() };
        let segments = [
            Segment { first: 0, rows: 3, start: 0, tap_offset: 0, tap_rows: 2 },
            Segment { first: 3, rows: 4, start: 50, tap_offset: 2, tap_rows: 0 },
            Segment { first: 7, rows: 5, start: 100, tap_offset: 6, tap_rows: 3 },
        ];
        let mut batches: Vec<Vec<ContextRow>> = Vec::new();
        {
            let mut seqs = [
                scheduler::PrefillSeq { placement: &mut p0, tokens: &[1; 3], start: 0, next: Some(41), draft: &mut d0, neural: true },
                scheduler::PrefillSeq { placement: &mut p1, tokens: &[2; 4], start: 50, next: Some(42), draft: &mut d1, neural: false },
                scheduler::PrefillSeq { placement: &mut p2, tokens: &[3; 5], start: 100, next: Some(43), draft: &mut d2, neural: true },
            ];
            commit_prefill_packed_draft(&mut seqs, &segments, |rows| {
                batches.push(rows.to_vec());
                Ok(())
            })?;
        }
        assert_eq!(batches.len(), 1, "Muse packed prefill must issue ONE batched drafter.update call");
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

        d0.ready = false; d0.valid_from = 999; d0.anchor = None;
        d2.ready = false; d2.valid_from = 200; d2.anchor = None;
        let mut seqs = [
            scheduler::PrefillSeq { placement: &mut p0, tokens: &[1; 3], start: 0, next: Some(51), draft: &mut d0, neural: true },
            scheduler::PrefillSeq { placement: &mut p2, tokens: &[3; 5], start: 100, next: Some(53), draft: &mut d2, neural: true },
        ];
        assert!(commit_prefill_packed_draft(&mut seqs, &[segments[0], segments[2]], |_| {
            anyhow::bail!("injected packed prefill failure")
        }).is_err());
        assert!(!d0.ready && d0.valid_from == 999 && d0.anchor.is_none());
        assert!(!d2.ready && d2.valid_from == 200 && d2.anchor.is_none());
        Ok(())
    }
}

impl Drop for MuseBackend<'_, '_> {
    fn drop(&mut self) { let _ = self.shutdown(); }
}
