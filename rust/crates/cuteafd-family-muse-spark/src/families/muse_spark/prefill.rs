//! A Muse prefill call on the shared prefill pipeline (`run_prefill_units`):
//! one sequence's rows cut into units that run interleaved per layer, each
//! with its own in-flight slot. A unit carries its state across hooks only in
//! its slot: the lane's span planes (`LaneViews::slot`: residual stream,
//! routes, the expert wire) and its step-metadata bank. Every other plane is
//! written and read within one hook.
//!
//! Hooks: `begin_unit` uploads the unit's metadata into its slot bank and
//! embeds its tokens; `attention` + `send_experts` are the layer's front half
//! (`RankDevice::layer_front`, the Spark send on rank 0); `land_experts` is the
//! back half; `end_unit` scores the requested suffix on the head rank before
//! its unit slot is reused; `commit_unit` has nothing to publish (K|V records and ring
//! rows were written by the layers; the caller commits the frontier).
//! Onboarded layers (RTX experts, `FfnRoute::Local`) run whole in `local_ffn`.
use super::{device::{PeerExchange, StepPlanes}, engine::RankResources, experts::{SparkExperts, Wave, WaveSegment, WaveStep},
    lane::LaneViews, step::{StepMetadata, StepSequence}};
use crate::shared::prefill_pipeline::{FfnRoute, PrefillHooks, Unit};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::muse_spark::MuseSparkConfig;
use std::ffi::c_void;

/// One sequence's prefill call: its tokens from `start`, ring slot and pages.
pub struct PrefillCall<'c> {
    pub packed: Vec<(StepSequence<'c>, crate::shared::prefill_packing::Segment)>,
    pub request: u64,
    pub slot: usize,
    pub start: usize,
    pub tokens: &'c [u32],
    pub pages: &'c [u32],
    pub ring_rows: usize,
    pub slots: usize,
    pub logit_rows: usize,
    pub media: Option<&'c cuteafd_engine::media::RequestMedia>,
    pub scoring: Option<crate::shared::probe::ScoringRows<'c>>,
}

/// Head microbatches within a unit, paired with their output-suffix row offset.
fn score_chunks(total: usize, requested: usize, unit: std::ops::Range<usize>)
    -> Result<Vec<(std::ops::Range<usize>, usize)>> {
    ensure!(requested <= total && unit.start <= unit.end && unit.end <= total, "Muse prefill score range");
    let first = total - requested;
    let from = unit.start.max(first);
    Ok((from..unit.end).step_by(cuteafd_loader::families::muse_spark::lane::HEAD_ROWS).map(|start| {
        let end = (start + cuteafd_loader::families::muse_spark::lane::HEAD_ROWS).min(unit.end);
        (start - unit.start..end - unit.start, start - first)
    }).collect())
}

/// The units of a prefill call of `rows` rows from position `start`, relative to the call:
/// the shared wave cut (`prefill_units`). On BMS pages a call resuming mid-page first runs
/// the rest of that page alone ([`cuteafd_core::prefill_unit_end`]), so no unit straddles a
/// page it did not start and every unit but the last ends on a page boundary
/// ([`cuteafd_core::prefill_seals`]).
pub fn call_units(start: usize, rows: usize, unit_rows: usize, waves: usize, bms: bool)
    -> Result<Vec<std::ops::Range<usize>>> {
    let cut = |rows| crate::shared::prefill_pipeline::prefill_units(rows, unit_rows, waves, 64);
    if !bms || start % super::step::PAGE_ROWS == 0 { return cut(rows); }
    let head = cuteafd_core::prefill_unit_end(start, start + rows, unit_rows)? - start;
    let rest = if head < rows { cut(rows - head)? } else { Vec::new() };
    Ok(std::iter::once(0..head).chain(rest.into_iter().map(|unit| unit.start + head..unit.end + head)).collect())
}

/// One BMS prefill launch's page seals: each member's unit of its call (`ends[i]`), its rows
/// after the earlier members' in the launch.
pub fn unit_seals(sequences: &[StepSequence<'_>], ends: &[usize]) -> Result<crate::shared::bms_seal::PrefillSealer> {
    ensure!(sequences.len() == ends.len(), "Muse BMS seals: one call end per member");
    let mut seals = crate::shared::bms_seal::PrefillSealer::default();
    let mut first_row = 0;
    for (sequence, &end) in sequences.iter().zip(ends) {
        seals.member(i32::try_from(sequence.slot)?, sequence.pages, super::step::PAGE_ROWS,
            sequence.start..sequence.start + sequence.rows, end, first_row)?;
        first_row += sequence.rows;
    }
    Ok(seals)
}

/// Entire host input for one logical unit, validated before the guarded
/// submission. A packed unit has one combined seal list with row origins
/// relative to the actual packed writer, never one list per sequence.
pub struct UnitInput {
    meta: StepMetadata,
    pub seals: Option<crate::shared::bms_seal::PrefillSealer>,
    wave: WaveStep,
    media: cuteafd_engine::media::MediaChunk,
}

pub fn prepare_inputs(call: &PrefillCall<'_>, units: &[Unit], capacity: usize, span: usize, bms: bool)
    -> Result<Vec<UnitInput>> {
    let total = call.tokens.len();
    ensure!(total > 0 && (!bms || total <= span), "Muse BMS prefill exceeds admitted span");
    let mut first = 0;
    let mut inputs = Vec::with_capacity(units.len());
    for (index, unit) in units.iter().enumerate() {
        ensure!(unit.sequence == 0 && unit.index == index && unit.rows.start == first
            && unit.rows.end <= total && unit.rows.len() <= capacity && unit.segments.is_empty() && unit.layers.start == 0,
            "Muse prefill unit differs from its bounded call");
        let rows = unit.rows.len();
        let end = call.start.checked_add(total).context("Muse call end")?;
        let sequence = StepSequence { slot: call.slot, start: call.start.checked_add(unit.rows.start).context("Muse unit start")?, rows,
            pages: call.pages };
        let sequences = if call.packed.is_empty() { vec![sequence] }
            else { call.packed.iter().map(|(sequence, _)| sequence.clone()).collect() };
        ensure!(call.packed.is_empty() || (units.len() == 1 && rows == total), "Muse packed call is one unit");
        let mut meta = StepMetadata::build(&sequences, call.ring_rows, call.slots, capacity, true)?;
        ensure!(meta.positions.len() == rows, "Muse prefill input row extent");
        let seals = if bms {
            let ends = if call.packed.is_empty() { vec![end] }
                else { sequences.iter().map(|sequence| sequence.start.checked_add(sequence.rows).context("Muse packed member end"))
                    .collect::<Result<Vec<_>>>()? };
            meta = meta.with_bms_staging(&sequences, Some(&ends))?;
            Some(unit_seals(&sequences, &ends)?)
        } else { None };
        let segments = if call.packed.is_empty() { vec![WaveSegment { request: call.request, rows }] }
            else { sequences.iter().map(|s| WaveSegment { request: s.slot as u64 + 1, rows: s.rows }).collect() };
        let wave = WaveStep { segments, kind: cuteafd_transport::ExpertV2SourceKind::Prefill };
        let mut media = cuteafd_engine::media::MediaChunk::default();
        if let Some(request) = call.media {
            let start = call.start.checked_add(unit.rows.start).context("Muse media start")?;
            request.write_chunk(start, start + rows, &mut media)?;
        }
        inputs.push(UnitInput { meta, seals, wave, media });
        first = unit.rows.end;
    }
    ensure!(first == total, "Muse prefill units do not cover call");
    Ok(inputs)
}

/// A unit's per-rank state between hooks.
struct UnitState { lanes: Vec<LaneViews>, planes: Vec<StepPlanes>, wave: Option<Wave> }

pub struct MusePrefill<'h, 'r, 's, 'a> {
    pub cfg: &'h MuseSparkConfig,
    pub ranks: &'r [RankResources<'a>],
    pub streams: Vec<*mut c_void>,
    pub table: &'h crate::shared::token_io::TokenEmbedding<'a>,
    pub experts: &'h mut dyn SparkExperts,
    pub peers: Vec<&'h mut dyn PeerExchange>,
    pub call: PrefillCall<'h>,
    /// Each rank's onboarded experts (empty: every layer on the Sparks).
    pub local: &'h mut [super::onboard::OnboardedExperts<'a>],
    /// The drafter: units in the call's final `TAP_ROWS` rows tap their rows there.
    pub draft: Option<&'h super::draft::MuseDraft<'a>>,
    units: Vec<Option<UnitState>>,
    inputs: Vec<UnitInput>,
    prepared: Option<&'h crate::shared::bms_kernels::PreparedScope<'s, 'a>>,
    /// Contiguous requested logits, retained by the head rank (not a unit slot).
    pub logits: Option<Buffer>,
}

impl<'h, 'r, 's, 'a> MusePrefill<'h, 'r, 's, 'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(cfg: &'h MuseSparkConfig, ranks: &'r [RankResources<'a>], streams: Vec<*mut c_void>,
        table: &'h crate::shared::token_io::TokenEmbedding<'a>, experts: &'h mut dyn SparkExperts,
        peers: Vec<&'h mut dyn PeerExchange>, call: PrefillCall<'h>, local: &'h mut [super::onboard::OnboardedExperts<'a>],
        draft: Option<&'h super::draft::MuseDraft<'a>>, inputs: Vec<UnitInput>,
        prepared: Option<&'h crate::shared::bms_kernels::PreparedScope<'s, 'a>>) -> Result<Self> {
        ensure!(ranks.len() == streams.len() && (ranks.len() == 1 || peers.len() == 2)
            && (local.is_empty() || local.len() == ranks.len()), "Muse prefill geometry");
        Ok(Self { cfg, ranks, streams, table, experts, peers, call, local, draft, units: (0..inputs.len()).map(|_| None).collect(),
            inputs, prepared, logits: None })
    }

    fn state(&mut self, unit: &Unit) -> Result<&mut UnitState> {
        self.units.get_mut(unit.index).and_then(Option::as_mut).context("Muse prefill unit not begun")
    }

    /// Runs `body` on every rank in rank order with the unit's slot views, its
    /// metadata planes, the rank's peer end and (rank 0) the Spark path.
    fn each_rank(&mut self, unit: &Unit, mut body: impl FnMut(usize, &super::device::RankDevice<'a, '_>,
        &StepPlanes, Option<&mut (dyn PeerExchange + '_)>, Option<&mut (dyn SparkExperts + '_)>, &mut Option<Wave>)
        -> Result<()>) -> Result<()> {
        let (cfg, ranks) = (self.cfg, self.ranks);
        let state = self.units.get_mut(unit.index).and_then(Option::as_mut).context("Muse prefill unit not begun")?;
        let experts: &mut (dyn SparkExperts + '_) = &mut *self.experts;
        let mut experts = Some(experts);
        for (index, rank) in ranks.iter().enumerate() {
            let member = self.prepared.map(|scope| scope.rank_member(index, unit.index)).transpose()?;
            let mut device = rank.device_with(cfg, self.streams[index], &state.lanes[index]);
            device.sealer = member.as_ref().map(|sealer| sealer as &dyn crate::shared::bms_seal::BmsPageSealer);
            let peer: Option<&mut (dyn PeerExchange + '_)> = match self.peers.get_mut(index) {
                Some(end) => Some(&mut **end),
                None => None,
            };
            let path = if index == 0 { experts.take() } else { None };
            rank.device.run(|| body(index, &device, &state.planes[index], peer, path, &mut state.wave))?;
        }
        Ok(())
    }
}

impl MusePrefill<'_, '_, '_, '_> {
    /// The call's tapped window: its last `TAP_ROWS` rows.
    pub fn tap_window(&self) -> std::ops::Range<usize> {
        let rows = self.call.tokens.len();
        rows.saturating_sub(crate::shared::speculation::dflash::TAP_ROWS)..rows
    }

    /// After `layer` of `unit` on every rank: its rows inside the tap window,
    /// from the head rank's `hidden` (the unit's slot view), at their window offset.
    fn tap(&self, layer: usize, unit: &Unit) -> Result<()> {
        let Some(draft) = self.draft else { return Ok(()) };
        if !self.call.packed.is_empty() {
            let state = self.units[unit.index].as_ref().context("Muse packed unit not begun")?;
            let hidden = state.lanes[self.ranks.len() - 1].plane("hidden")?;
            for (_, segment) in &self.call.packed {
                draft.tap(layer, hidden, segment.end_row() - segment.tap_rows, segment.tap_rows, segment.tap_offset)?;
            }
            return Ok(());
        }
        let window = self.tap_window();
        let (from, to) = (unit.rows.start.max(window.start), unit.rows.end.min(window.end));
        if from >= to { return Ok(()); }
        let state = self.units[unit.index].as_ref().context("Muse prefill unit not begun")?;
        let hidden = state.lanes[self.ranks.len() - 1].plane("hidden")?;
        draft.tap(layer, hidden, from - unit.rows.start, to - from, from - window.start)
    }
}

impl PrefillHooks for MusePrefill<'_, '_, '_, '_> {
    type Ticket = ();

    fn route(&self, layer: usize) -> FfnRoute {
        if self.local.first().is_some_and(|local| local.holds(layer)) { FfnRoute::Local } else { FfnRoute::Spark }
    }

    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        let input = self.inputs.get(unit.index).context("Muse prefill without prepared input")?;
        let rows = unit.rows.len();
        let tokens = &self.call.tokens[unit.rows.clone()];
        let mut lanes = Vec::new();
        let mut planes = Vec::new();
        for (index, rank) in self.ranks.iter().enumerate() {
            let lane = rank.lane.views.slot(unit.slot)?;
            let stream = self.streams[index];
            let mut uploaded = rank.device.run(|| rank.step.upload(rank.device.library, unit.slot, &input.meta, true, input.wave.clone(), stream))?;
            uploaded.seals = input.seals.clone();
            planes.push(uploaded);
            super::forward::embed(self.cfg, rank, &lane, self.table, tokens, stream)?;
            super::forward::inject_media(self.cfg, rank, &lane, &input.media, rows, stream)?;
            lanes.push(lane);
        }
        self.units[unit.index] = Some(UnitState { lanes, planes, wave: None });
        Ok(())
    }

    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        // The front half runs whole in `send_experts` (attention and the frontend share
        // the hook's planes); a layer's attention hook only checks the unit's state.
        let _ = (layer, self.state(unit)?);
        Ok(())
    }

    /// An onboarded layer whole (`RankDevice::layer_local`) on every rank in
    /// rank order: its attention hook was a no-op like a Spark layer's.
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let (cfg, ranks) = (self.cfg, self.ranks);
        let state = self.units.get_mut(unit.index).and_then(Option::as_mut).context("Muse prefill unit not begun")?;
        for (index, rank) in ranks.iter().enumerate() {
            let member = self.prepared.map(|scope| scope.rank_member(index, unit.index)).transpose()?;
            let mut device = rank.device_with(cfg, self.streams[index], &state.lanes[index]);
            device.sealer = member.as_ref().map(|sealer| sealer as &dyn crate::shared::bms_seal::BmsPageSealer);
            let peer: Option<&mut (dyn PeerExchange + '_)> = match self.peers.get_mut(index) {
                Some(end) => Some(&mut **end),
                None => None,
            };
            let local = self.local.get_mut(index).context("Muse onboarded layer without the rank's experts")?;
            rank.device.run(|| device.layer_local(layer, &state.planes[index], local, peer))?;
        }
        self.tap(layer, unit)
    }

    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        self.each_rank(unit, |_, device, planes, peer, experts, wave| {
            let sent = device.layer_front(layer, planes, experts, peer)?;
            if sent.is_some() { *wave = sent; }
            Ok(())
        })
    }

    fn land_experts(&mut self, layer: usize, unit: &Unit, _: ()) -> Result<()> {
        self.each_rank(unit, |index, device, planes, peer, experts, wave| {
            let landed = if index == 0 { wave.take() } else { None };
            device.layer_back(layer, planes, landed, experts, peer)
        })?;
        self.tap(layer, unit)
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        let chunks = score_chunks(self.call.tokens.len(), self.call.logit_rows, unit.rows.clone())?;
        if chunks.is_empty() { return Ok(()); }
        let last = self.ranks.len() - 1;
        let state = self.units[unit.index].as_ref().context("Muse prefill unit not begun")?;
        let (rank, lane, stream) = (&self.ranks[last], &state.lanes[last], self.streams[last]);
        for (rows, offset) in chunks {
            let logits = rank.device.run(|| super::forward::head(self.cfg, rank, lane, rows, stream))?;
            if let Some(scoring) = self.call.scoring {
                let device_logits = crate::shared::token_io::DeviceLogits { ptr: logits.ptr.cast_const(),
                    rows: logits.bytes / (self.cfg.vocab_size * 4), vocab: self.cfg.vocab_size,
                    stride: self.cfg.vocab_size, stream, greedy: None };
                rank.device.run(|| scoring.record(rank.device.library, offset, &device_logits))?;
            } else {
                ensure!(self.call.logit_rows == 1, "Muse multi-row prefill requires a row consumer");
                self.logits = Some(logits);
            }
        }
        Ok(())
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        self.units[unit.index] = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::shared::prefill_pipeline::{prefill_schedule, sequence_units, FfnRoute, Step};

    #[test]
    fn streamed_head_is_consumed_before_unit_commit_without_full_buffer() {
        let source = include_str!("prefill.rs");
        let end = source.split_once("    fn end_unit(").unwrap().1
            .split_once("    fn commit_unit(").unwrap().0;
        let streamed = end.split_once("if let Some(scoring) = self.call.scoring {").unwrap().1
            .split_once("} else {").unwrap().0;
        assert!(streamed.contains("scoring.record(rank.device.library, offset, &device_logits)"));
        assert!(!streamed.contains("prefill_logits"));
        assert!(end.find("super::forward::head").unwrap() < end.find("scoring.record").unwrap());
    }

    #[test]
    fn bms_prepared_inputs_bound_actual_span_and_slot_reuse() -> anyhow::Result<()> {
        use super::*;
        // Actual six-Spark admission geometry (2752 rows × 3 live slots).
        // A mid-page resume creates a fourth logical unit without increasing
        // live slot capacity; seal bank groups follow unit identity, not slot.
        let prefill = cuteafd_loader::serving_capacity::prefill_waves::prefill_shape(6, Default::default(), Default::default())?;
        let (unit, waves, span) = (prefill.unit_rows as usize, prefill.waves as usize, prefill.span_rows as usize);
        assert_eq!((unit, waves, span), (2752, 3, 8256));
        let pages = (0..(63 + span).div_ceil(64) as u32).collect::<Vec<_>>();
        let tokens = (0..span as u32).collect::<Vec<_>>();
        let mut call = PrefillCall { packed: Vec::new(), request: 1, slot: 0, start: 63, tokens: &tokens,
            pages: &pages, ring_rows: 2112, slots: 1, logit_rows: 1, media: None, scoring: None };
        let units = call_units(call.start, span, unit, waves, true)?.into_iter().enumerate().map(|(index, rows)| Unit {
            index, sequence: 0, rows, layers: 0..32, slot: index % waves, segments: Vec::new(), barrier: false,
        }).collect::<Vec<_>>();
        assert!(units.len() > waves);
        let inputs = prepare_inputs(&call, &units, unit, span, true)?;
        let mut seen = std::collections::BTreeSet::new();
        for input in &inputs {
            for seal in input.seals.as_ref().unwrap().lists().into_iter().flatten() {
                assert!(seen.insert(seal.unit));
            }
        }
        let banks = cuteafd_core::BmsPreparedSealBanks::new(1, span)?;
        assert!(seen.len() as u64 * 8 <= banks.prefill_bytes);
        assert!(prepare_inputs(&call, &units, unit, span - 1, true).is_err());
        call.slot = 1;
        assert!(prepare_inputs(&call, &units, unit, span, true).is_err());
        call.slot = 0;
        call.pages = &pages[..pages.len() - 1];
        assert!(prepare_inputs(&call, &units, unit, span, true).is_err());
        call.pages = &pages;
        assert!(prepare_inputs(&call, &units, unit, span, true).is_ok(), "host refusal did not consume the plan");
        Ok(())
    }

    #[test]
    fn bms_prepared_packed_input_uses_one_writer_origin() -> anyhow::Result<()> {
        use super::*;
        use crate::shared::prefill_packing::{plan, Limits};
        let chunks = [(0, 65), (64, 65)];
        let segments = plan(&chunks, &Limits { rows: 256, chunk_rows: 256, max_context: 256, taps: None })?;
        let pages0 = [11, 12]; let pages1 = [21, 22, 23];
        let packed = [StepSequence { slot: 0, start: 0, rows: 65, pages: &pages0 },
            StepSequence { slot: 1, start: 64, rows: 65, pages: &pages1 }].into_iter().zip(segments).collect();
        let tokens = (0..130).collect::<Vec<u32>>();
        let mut call = PrefillCall { packed, request: 0, slot: 0, start: 0, tokens: &tokens,
            pages: &[], ring_rows: 2112, slots: 2, logit_rows: 0, media: None, scoring: None };
        let units = [Unit { index: 0, sequence: 0, rows: 0..130, layers: 0..32, slot: 0, segments: Vec::new(), barrier: false }];
        let inputs = prepare_inputs(&call, &units, 256, 256, true)?;
        assert_eq!(inputs.len(), 1);
        let [before, after] = inputs[0].seals.as_ref().unwrap().lists();
        assert!(after.is_empty());
        assert_eq!(before.iter().map(|s| s.start).collect::<Vec<_>>(), [0, 65]);
        call.packed[1].0.slot = 0;
        assert!(prepare_inputs(&call, &units, 256, 256, true).is_err());
        Ok(())
    }

    /// BMS calls cut units the seal rule accepts: every unit but the last ends on a page
    /// boundary, a call resuming mid-page first runs the rest of that page alone, and calls
    /// starting on a page keep the shared cut unchanged.
    #[test]
    fn bms_calls_cut_units_on_page_boundaries() -> anyhow::Result<()> {
        use crate::shared::prefill_pipeline::prefill_units;
        for start in [0usize, 1, 63, 64, 100, 4095, 8192] {
            for rows in [1usize, 27, 64, 65, 128, 700, 2048, 8192, 8257] {
                for (unit_rows, waves) in [(64usize, 1usize), (1024, 2), (2752, 3), (4096, 4)] {
                    let units = super::call_units(start, rows, unit_rows, waves, true)?;
                    let k1 = super::call_units(start, rows, unit_rows, waves, false)?;
                    assert_eq!(k1, prefill_units(rows, unit_rows, waves, 64)?);
                    if start % 64 == 0 { assert_eq!(units, k1); }
                    assert_eq!(units.first().unwrap().start, 0);
                    assert_eq!(units.last().unwrap().end, rows);
                    for pair in units.windows(2) { assert_eq!(pair[0].end, pair[1].start); }
                    for unit in &units {
                        assert!(unit.len() <= unit_rows);
                        cuteafd_core::prefill_seals(start + unit.start..start + unit.end, start + rows)
                            .unwrap_or_else(|error| panic!("start {start} rows {rows} unit {unit:?}: {error}"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Sealed attention through the family's prefill cut, unit seals and layer loop with a
    /// recording sealer: per BMS (full) layer, the unit's completed pages before its attention
    /// (from the launch's rows), the call's final page after it (from staging) when the call ends
    /// on a page boundary; sliding layers seal nothing; every page seals once per layer. Each
    /// row stages exactly when its page is read from staging.
    #[test]
    fn bms_prefill_seals_around_each_full_layers_attention() -> anyhow::Result<()> {
        use crate::shared::bms_seal::{RecordingSealer, SealSite, FROM_STAGING};
        use super::super::{device::sealed_attention, step::{StepMetadata, StepSequence}};
        let cfg = cuteafd_loader::families::muse_spark::MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        let full = cfg.attention.iter().enumerate().filter(|(_, kind)| **kind == cuteafd_loader::families::muse_spark::MuseAttention::Full)
            .map(|(layer, _)| layer).collect::<Vec<_>>();
        let pages: Vec<u32> = (0..200).map(|page| 1000 + page).collect();
        // (start, rows, unit rows) -> per BMS layer: (before pages and their launch rows, after page).
        for (start, rows, unit_rows) in [(0usize, 64usize, 2048usize), (0, 65, 2048), (0, 128, 2048), (0, 8192, 2048),
            (100, 300, 2048), (64, 64, 64)] {
            let end = start + rows;
            let sealer = RecordingSealer::default();
            let mut sealed = vec![Vec::new(); full.len()];
            for unit in super::call_units(start, rows, unit_rows, 1, true)? {
                let member = StepSequence { slot: 3, start: start + unit.start, rows: unit.len(), pages: &pages };
                let seals = super::unit_seals(std::slice::from_ref(&member), &[end])?;
                let staged = StepMetadata::build(std::slice::from_ref(&member), 2112, 4, 8192, true)?
                    .with_bms_staging(std::slice::from_ref(&member), Some(&[end]))?.staging_slots.unwrap();
                for (layer, kind) in cfg.attention.iter().enumerate() {
                    let Some(index) = full.iter().position(|&f| f == layer) else {
                        assert_eq!(*kind, cuteafd_loader::families::muse_spark::MuseAttention::Sliding);
                        continue;
                    };
                    let before = sealer.launches.borrow().len();
                    sealed_attention(Some((&seals, &sealer, index)), || {
                        // Attention reads after the unit's before-seals and before its after-seal.
                        let launches = sealer.launches.borrow();
                        for (site, _) in &launches[before..] { assert_eq!(*site, SealSite::PrefillBefore { layer: index }); }
                        Ok(())
                    })?;
                    for (site, list) in &sealer.launches.borrow()[before..] {
                        let after = matches!(site, SealSite::PrefillAfter { .. });
                        assert!(after || *site == SealSite::PrefillBefore { layer: index });
                        if after { assert_eq!(*site, SealSite::PrefillAfter { layer: index }); }
                        for seal in list {
                            let page = (seal.unit - 1000) as usize + seal.row as usize / 64;
                            assert_eq!((seal.slot, seal.row), (3, 0));
                            // Launch rows hold the page whole, unstaged; staging holds the rest.
                            let first = page * 64;
                            if seal.start == FROM_STAGING {
                                assert!(after || first < start + unit.start, "{start}+{rows}: page {page}");
                            } else {
                                assert_eq!(seal.start as usize, first - (start + unit.start));
                                assert!(staged[seal.start as usize..seal.start as usize + 64].iter().all(|&slot| slot == -1));
                            }
                            sealed[index].push((page, after));
                        }
                    }
                }
                // Rows stage exactly when the seal rule says (decode-style rows stage every row).
                for (row, &slot) in staged.iter().enumerate() {
                    let unit = start + unit.start..start + unit.end;
                    assert_eq!(slot, if cuteafd_core::prefill_stages(unit.start + row, &unit, end) { 3 } else { -1 });
                }
            }
            let expected = (start / 64..end / 64).map(|page| (page, end % 64 == 0 && page == end / 64 - 1)).collect::<Vec<_>>();
            for layer in sealed { assert_eq!(layer, expected, "start {start} rows {rows}"); }
        }
        // The worked examples (RFC C4): 64 after only, 65 before only, 128 both.
        let launches = |rows: usize| -> anyhow::Result<Vec<SealSite>> {
            let sealer = RecordingSealer::default();
            let member = StepSequence { slot: 0, start: 0, rows, pages: &pages };
            let seals = super::unit_seals(&[member], &[rows])?;
            sealed_attention(Some((&seals, &sealer, 0)), || Ok(()))?;
            Ok(sealer.launches.into_inner().into_iter().map(|(site, _)| site).collect())
        };
        assert_eq!(launches(64)?, [SealSite::PrefillAfter { layer: 0 }]);
        assert_eq!(launches(65)?, [SealSite::PrefillBefore { layer: 0 }]);
        assert_eq!(launches(128)?, [SealSite::PrefillBefore { layer: 0 }, SealSite::PrefillAfter { layer: 0 }]);
        assert!(launches(40)?.is_empty());
        Ok(())
    }

    /// N = 1 vs N (RFC #402 G10): a packed launch of N whole-call members at 64, 65, 128 and
    /// 8192 rows seals and stages every member exactly as that member alone: the same pages at
    /// the same sites from the same source, its launch-row seals offset only by the rows packed
    /// before it, and its rows' staging slots unchanged.
    #[test]
    fn packed_members_seal_and_stage_each_as_alone_at_64_65_128_and_8192() -> anyhow::Result<()> {
        use crate::shared::bms_seal::{packable, BmsSeal, RecordingSealer, SealSite, FROM_STAGING};
        use super::super::{device::sealed_attention, step::{StepMetadata, StepSequence}};
        type Launches = Vec<(SealSite, Vec<BmsSeal>)>;
        let record = |members: &[StepSequence<'_>], ends: &[usize]| -> anyhow::Result<(Launches, Vec<i32>)> {
            let sealer = RecordingSealer::default();
            let seals = super::unit_seals(members, ends)?;
            sealed_attention(Some((&seals, &sealer, 2)), || Ok(()))?;
            let staged = StepMetadata::build(members, 2112, 8, 4 * 8192, true)?
                .with_bms_staging(members, Some(ends))?.staging_slots.unwrap();
            Ok((sealer.launches.into_inner(), staged))
        };
        let pages: Vec<Vec<u32>> = (0..3u32).map(|member| (0..130).map(|page| 1000 * (member + 1) + page).collect()).collect();
        for rows in [64usize, 65, 128, 8192] {
            for n in [1usize, 2, 3] {
                let members = (0..n).map(|m| StepSequence { slot: m + 1, start: 0, rows, pages: &pages[m] }).collect::<Vec<_>>();
                assert!(packable(&members.iter().map(|member| (member.start, member.rows)).collect::<Vec<_>>()));
                let (packed, packed_staging) = record(&members, &vec![rows; n])?;
                let (mut before, mut after, mut staging) = (Vec::new(), Vec::new(), Vec::new());
                for (index, member) in members.iter().enumerate() {
                    let (alone, alone_staging) = record(std::slice::from_ref(member), &[rows])?;
                    let first = i32::try_from(index * rows)?;
                    for (site, list) in alone {
                        let list = list.into_iter().map(|seal| BmsSeal {
                            start: if seal.start == FROM_STAGING { FROM_STAGING } else { seal.start + first }, ..seal });
                        match site {
                            SealSite::PrefillBefore { layer: 2 } => before.extend(list),
                            SealSite::PrefillAfter { layer: 2 } => after.extend(list),
                            other => anyhow::bail!("unexpected seal site {other:?}"),
                        }
                    }
                    staging.extend(alone_staging);
                }
                let expected = [(SealSite::PrefillBefore { layer: 2 }, before), (SealSite::PrefillAfter { layer: 2 }, after)]
                    .into_iter().filter(|(_, list)| !list.is_empty()).collect::<Vec<_>>();
                assert_eq!(packed, expected, "{n} members of {rows} rows");
                assert_eq!(packed_staging, staging, "{n} members of {rows} rows");
                // Every member seals each of its completed pages exactly once.
                for (index, member) in members.iter().enumerate() {
                    let mut sealed = packed.iter().flat_map(|(_, list)| list).filter(|seal| seal.slot == index as i32 + 1)
                        .map(|seal| (seal.unit - 1000 * (index as u32 + 1)) as usize).collect::<Vec<_>>();
                    sealed.sort_unstable();
                    assert_eq!(sealed, (0..member.rows / 64).collect::<Vec<_>>(), "member {index} of {n}, {rows} rows");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn scored_suffix_tiles_units_and_head_microbatches() -> anyhow::Result<()> {
        use cuteafd_loader::families::muse_spark::lane::HEAD_ROWS;
        for total in [1usize, 63, 64, 65, 700, 2752, 8256, 8257] {
            for unit in [64usize, 1024, 2752, 4096] {
                for requested in [0, 1, total / 2, total] {
                    let mut covered = vec![0u8; requested];
                    let mut starts: Vec<_> = (0..total).step_by(unit).collect();
                    starts.reverse(); // Completion order cannot affect the output row offsets.
                    for start in starts {
                        let rows = start..(start + unit).min(total);
                        for (chunk, offset) in super::score_chunks(total, requested, rows.clone())? {
                            assert!(!chunk.is_empty() && chunk.len() <= HEAD_ROWS && chunk.end <= rows.len());
                            assert_eq!(start + chunk.start, total - requested + offset);
                            for row in &mut covered[offset..offset + chunk.len()] { *row += 1; }
                        }
                    }
                    assert!(covered.iter().all(|&n| n == 1), "total {total}, unit {unit}, requested {requested}");
                }
            }
        }
        assert!(super::score_chunks(64, 65, 0..64).is_err());
        assert!(super::score_chunks(64, 64, 0..65).is_err());
        Ok(())
    }

    /// The hooks run a layer's whole front half in `send_experts`: correct only
    /// if the shared schedule always follows a unit's attention step with that
    /// unit's send (or local) step of the same layer, no other unit between
    /// (the exchange model's per-hook order assumes it too).
    #[test]
    fn attention_is_always_followed_by_its_own_ffn_step() -> anyhow::Result<()> {
        for waves in 1..=3 {
            for units in 1..=6usize {
                for onboarded in [vec![], vec![0], vec![1, 2]] {
                    let routes: Vec<FfnRoute> = (0..4).map(|l| if onboarded.contains(&l) { FfnRoute::Local }
                        else { FfnRoute::Spark }).collect();
                    let call = sequence_units(units * 1024, 1024, waves, 4)?;
                    let steps = prefill_schedule(&routes, &call, waves)?;
                    for (i, step) in steps.iter().enumerate() {
                        if let Step::Attention { layer, unit } = *step {
                            assert!(matches!(steps[i + 1], Step::Send { layer: l, unit: u } | Step::Local { layer: l, unit: u }
                                if l == layer && u == unit), "waves {waves} units {units}: {:?} then {:?}", step, steps[i + 1]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The drafter's tap rows are the call's last `TAP_ROWS` rows: the units
    /// overlapping that window tap their overlap at its window offset, so the
    /// window is tiled exactly once whatever the unit cut; every layer's back
    /// half (Spark land or onboarded) taps after it runs.
    #[test]
    fn units_tile_the_draft_tap_window_once() -> anyhow::Result<()> {
        use crate::shared::speculation::dflash::TAP_ROWS;
        for rows in [1usize, 700, 2048, 2049, 5000, 8256] {
            for unit in [64usize, 1024, 2752, 4096] {
                let window = rows.saturating_sub(TAP_ROWS)..rows;
                let mut covered = vec![0u8; window.len()];
                for start in (0..rows).step_by(unit) {
                    let unit_rows = start..(start + unit).min(rows);
                    let (from, to) = (unit_rows.start.max(window.start), unit_rows.end.min(window.end));
                    if from >= to { continue; }
                    // (first row within the unit, rows, offset within the window), as `tap` computes it.
                    let (first, n, at) = (from - unit_rows.start, to - from, from - window.start);
                    assert!(first + n <= unit_rows.len() && at + n <= TAP_ROWS);
                    for row in &mut covered[at..at + n] { *row += 1; }
                }
                assert!(covered.iter().all(|&c| c == 1), "rows {rows} unit {unit}");
            }
        }
        Ok(())
    }
}
