//! Qwen4 MoE's external DFlash2 drafter on the shared executor (`DflashDrafter`),
//! beside the target's embedding and head on the first RTX coordinator and on its stream
//! (whole-layer 2 RTX splits keep both there).
//!
//! - Taps: after each tapped layer the engine copies the next layer's mixed input
//!   (its attention site's mix of the four HC streams) into the drafter's tap rows
//!   (`Qwen4Engine::tap_entry`), inside the captured decode segment when graphed;
//!   a prefill call keeps only its tail (`TAP_ROWS`, the drafter's sliding window).
//!   A layer on the second RTX writes its tap rows over peer access from its own stream;
//!   the step's exit hop orders them before the drafter reads them.
//! - Context: a prefill chunk's tapped tail and a decode step's kept rows are
//!   committed to the sequence's ring after the target has committed them.
//! - Input rows and head: the drafter has neither. It gathers its block's rows
//!   (anchor, then the mask token) from the target's embedding table and runs
//!   the target's resident BF16 vocabulary head.
//! - Verify and commit are the target's own speculative step, as for native MTP.
use super::engine::{Qwen4Engine, Qwen4Placement};
use super::speculate::{DraftSeq, DraftTiming, MtpSeq, Verified};
use super::weights::Qwen4Head;
use crate::shared::memory::{device::Device, weight_arena::{weight_allocation, DeviceWeightArena}};
use crate::shared::speculation::dflash::{self, ContextRow, DflashConfig, DflashDrafter, TargetHead, TargetProjection,
    TAP_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_loader_qwen4::{families::qwen4::draft_prefix::CommittedInterval, families::qwen4::draft_prefix::WarmAdmission, families::qwen4::draft_prefix::WarmDflashContext, families::qwen4::draft_prefix::WarmRingLayout};
use cuteafd_ffi::CuteafdDeviceBuffer;
use std::{cell::RefCell, ffi::c_void, path::Path};


pub struct Qwen4Dflash<'a> {
    drafter: DflashDrafter<'a>,
    /// Per bound state slot: cold deduplication and the independent certificate
    /// of contiguous, successfully written ring rows.
    committed: RefCell<Vec<SlotCommit>>,
    /// Immutable launch identity and exact combined owner witness.
    warm: Option<WarmAdmission>,
}

/// Preserve the existing cold-path chunk deduplication end independently of
/// the stronger warm certificate. An end alone is not proof of valid ring bytes.
#[derive(Debug, Clone, Copy, Default)]
struct SlotCommit {
    cold_end: usize,
    certified: Option<CommittedInterval>,
}

impl SlotCommit {
    fn bind(&mut self) { self.certified = None; }

    fn restore_cold(&mut self, frontier: usize) {
        self.cold_end = frontier;
        self.bind();
    }

    fn restore_warm(&mut self, frontier: usize, interval: CommittedInterval) -> Result<()> {
        self.bind();
        ensure!(interval.bounds().end == frontier, "invalid Qwen4 restored DFlash2 interval");
        self.cold_end = frontier;
        self.certified = Some(interval);
        Ok(())
    }

    /// Withdraw the certificate before any potentially partial write. Publish
    /// only after the stream-ordered context update has successfully queued.
    fn update(&mut self, first: usize, rows: usize, write: impl FnOnce() -> Result<()>) -> Result<()> {
        let previous = self.certified.take();
        let end = first.checked_add(rows).context("DFlash2 context frontier overflow")?;
        let certified = CommittedInterval::append(previous, first, rows)?;
        write()?;
        self.cold_end = end;
        self.certified = certified;
        Ok(())
    }
}

/// The drafter's own config against the target.
pub(super) fn check_config(config: &DflashConfig, hidden: usize, vocab: usize, layers: usize) -> Result<()> {
    cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::check_target(config, hidden, vocab, layers)
}

impl<'a> Qwen4Dflash<'a> {
    /// Loads `snapshot` on the engine's device and stream with one context ring
    /// per state slot; a draft step takes up to `sequences` blocks.
    pub(super) fn load(engine: &Qwen4Engine<'a>, snapshot: &Path, kv_cache: cuteafd_core::GqaPlaneKvLayout,
        parsed: &cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter, sequences: usize,
        warm: Option<WarmAdmission>) -> Result<Self> {
        parsed.require_snapshot(snapshot)?;
        let config = parsed.config();
        check_config(config, engine.cfg.hidden, engine.cfg.vocab_size, engine.cfg.layers)?;
        if let Some(warm) = warm {
            ensure!(WarmRingLayout::new(config, kv_cache)? == warm.layout(),
                "Qwen4 warm DFlash2 runtime layout differs from admitted identity");
            ensure!(parsed.warm_identity(&cuteafd_loader_io::default_hf_home(), warm.layout(), warm.identity.target())? == warm.identity,
                "Qwen4 warm DFlash2 checkpoint changed after admission");
        }
        let target_projection = match &engine.weights.head {
            Qwen4Head::Bf16(_) => TargetProjection::Bf16,
            // An MC split view's or native FITQ 2.0's trellis / block-FP8 head launches through
            // its own admitted draft scratch (`TargetHead::Launch`) and never invokes cuBLAS.
            Qwen4Head::Trellis(_) | Qwen4Head::BlockFp8 { .. } => {
                engine.compact_draft_head()?;
                TargetProjection::Native
            }
            Qwen4Head::Fp8 { .. } => anyhow::bail!(
                "Qwen4 DFlash2 drafts through the BF16, MC split, or FITQ 2.0 trellis target head"
            ),
        };
        let library = engine.library;
        let device = Device { library, id: library.cuda_get_device()? };
        let tag = || ArenaTag::drafter_weights("qwen4/dflash2");
        let requests = cuteafd_loader_plan::draft_physical::gqa_checkpoint_arena_requests_with_config(
            snapshot, config, cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::REPRESENTATION, 0, 1)?;
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::ARENA, requests)?;
        let arena = DeviceWeightArena::new(device, layout, tag())?;
        tracing::info!(arena = arena.layout().id(), bytes = arena.layout().bytes(), views = arena.layout().views().len(),
            "Qwen4 DFlash2 weight arena allocated");
        let mask = engine.embedding.host_rows(&[config.mask_token])?;
        let drafter = crate::shared::experts::rtx::push::load_alone(snapshot, &[device], || {
            let file = if crate::shared::experts::rtx::dense::is_recording() { Vec::new() } else {
                dflash::prefetch(snapshot).join().map_err(|_| anyhow::anyhow!("Qwen4 DFlash2 read panicked"))??
            };
            DflashDrafter::load_with_config(library, engine.programs, target_projection, snapshot, config, file, engine.stream,
                engine.slots, sequences, mask, true, cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::REPRESENTATION,
                crate::shared::fp8_linear::Fp8Scales::Amax, crate::shared::fp8_linear::Fp8Rows::W8a16, kv_cache,
                |id, name, bytes| {
                    ensure!(id == device.id, "Qwen4 DFlash2 weight {name} requested on GPU {id}, not {}", device.id);
                    weight_allocation(device, Some(&arena), name, bytes, tag())
                })
        })?;
        drafter.prepare_workspace()?;
        Ok(Self { drafter, committed: RefCell::new(vec![SlotCommit::default(); engine.slots]), warm })
    }

    pub(super) fn taps(&self, layer: usize) -> bool { self.drafter.tap_index(layer).is_some() }

    pub(super) fn tapped_layers(&self) -> impl Iterator<Item = usize> + '_ { self.drafter.cfg.taps.iter().copied() }

    /// Draft tokens of one proposal (the block without its anchor).
    pub fn drafts(&self) -> usize { self.drafter.cfg.block - 1 }

    pub fn score_source(&self) -> cuteafd_core::HeadScore { self.drafter.score_source() }

    pub fn set_score_readback(&self, traced: bool, scored: bool) {
        self.drafter.set_selector_readback(traced, scored);
    }

    /// Rows `[first, first + rows)` of `mixed` (`[*, hidden]` BF16: the next layer's mixed
    /// input after tapped `layer`) into tap rows `to..`, queued on the layer owner's `stream`.
    ///
    /// # Safety
    /// As [`DflashDrafter::tap_streams_on`]: on 2 RTX the owner-one stream writes over peer
    /// access after the step's cutover land, and the drafter reads only after its exit land.
    pub(super) unsafe fn tap(&self, layer: usize, mixed: *const c_void, first: usize, rows: usize, to: usize,
        stream: *mut c_void) -> Result<()> {
        if rows == 0 { return Ok(()); }
        // SAFETY: forwarded from the caller.
        unsafe { self.drafter.tap_streams_on(layer, mixed, 1, first, rows, to, stream) }
    }

    pub(super) fn warm_mark(&self) -> Option<WarmAdmission> { self.warm }

    /// Physical K/V planes in the immutable layout order. These are views of
    /// existing slot rings, never another retained allocation.
    pub(super) fn warm_planes(&self, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let warm = self.warm.context("Qwen4 DFlash2 warm ring is not enabled")?;
        let planes = self.drafter.gqa_window_planes(slot)?;
        ensure!(planes.len() == warm.layout().planes()
            && planes.iter().all(|p| p.bytes == warm.layout().plane_bytes()),
            "Qwen4 DFlash2 live ring planes differ from admitted warm mark");
        Ok(planes)
    }

    fn certified(&self, slot: usize, frontier: usize) -> Option<CommittedInterval> {
        self.committed.borrow().get(slot).and_then(|state| state.certified)
            .filter(|interval| interval.bounds().end == frontier)
    }

    pub(super) fn capture_warm(&self, slot: usize, frontier: usize) -> Option<WarmDflashContext> {
        let warm = self.warm?;
        WarmDflashContext::capture(warm.identity, self.certified(slot, frontier), frontier)
    }

    /// The certificate supplied by a device/host mark is consumed only when
    /// both immutable identity and exact target frontier match.
    pub(super) fn restored_interval(&self, saved: Option<WarmDflashContext>, frontier: usize) -> Option<CommittedInterval> {
        saved?.restore(self.warm?.identity, frontier)
    }

    /// Called only after the prefix stream has queued its landed join.
    pub(super) fn install_restored_interval(&self, slot: usize, frontier: usize, interval: CommittedInterval) -> Result<()> {
        ensure!(self.warm.is_some(), "Qwen4 DFlash2 warm ring is not enabled");
        self.committed.borrow_mut().get_mut(slot).context("Qwen4 DFlash2 state slot")?
            .restore_warm(frontier, interval)
    }

    fn clamp_warm_floor(&self, slot: usize, frontier: usize, seq: &mut MtpSeq) -> Result<()> {
        if self.warm.is_some() {
            let valid = self.certified(slot, frontier).context("Qwen4 DFlash2 ready without committed context")?;
            seq.block.valid_from = valid.bounds().start;
        }
        Ok(())
    }

    /// A new placement owns no certified bytes, even if another sequence left
    /// the same numeric frontier in the slot. This runs before prefix restore.
    pub(super) fn invalidate_binding(&self, slot: i32) {
        let mut committed = self.committed.borrow_mut();
        if let Some(state) = usize::try_from(slot).ok().and_then(|slot| committed.get_mut(slot)) {
            state.bind();
        }
    }

    /// Commits tap rows `tap_row..tap_row + rows` as positions `first..first + rows` of `slot`.
    fn commit(&self, slot: usize, tap_row: usize, first: usize, rows: usize) -> Result<()> {
        let mut committed = self.committed.borrow_mut();
        let state = committed.get_mut(slot).context("Qwen4 DFlash2 state slot")?;
        state.update(first, rows, || {
            ensure!(tap_row.checked_add(rows).is_some_and(|end| end <= TAP_ROWS),
                "Qwen4 DFlash2 tap rows beyond {TAP_ROWS}");
            if rows > 0 {
                self.drafter.update(&(0..rows).map(|r| ContextRow { tap_row: tap_row + r, slot, position: first + r })
                    .collect::<Vec<_>>())?;
            }
            Ok(())
        })
    }
}

fn drafter<'e, 'a>(engine: &'e Qwen4Engine<'a>) -> Result<&'e Qwen4Dflash<'a>> {
    engine.dflash().context("Qwen4 DFlash2 drafter was not loaded")
}

fn slot(placement: &Qwen4Placement) -> Result<usize> {
    Ok(usize::try_from(placement.slot)?)
}

fn restore_block(seq: &mut MtpSeq, frontier: usize, warm: bool, valid: Option<CommittedInterval>) {
    use crate::shared::qwen::scheduler::DraftState;
    seq.restored(frontier);
    if warm {
        // A mark never preserves a proposal, anchor or ready flag.
        seq.block.anchor = None;
        seq.block.scores.clear();
        if let Some(interval) = valid.filter(|v| v.bounds().end == frontier) {
            seq.block.valid_from = interval.bounds().start;
        }
    }
}

/// A restored prefix starts cold unless restore_with installed a successful
/// exact warm certificate at this frontier. A new slot never reuses old bytes.
pub fn restore(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement, frontier: usize, seq: &mut MtpSeq)
    -> Result<()> {
    let draft = drafter(engine)?;
    let slot = slot(placement)?;
    let valid = draft.warm.and_then(|_| draft.certified(slot, frontier));
    restore_block(seq, frontier, draft.warm.is_some(), valid);
    if valid.is_none() {
        draft.committed.borrow_mut().get_mut(slot).context("Qwen4 DFlash2 state slot")?.restore_cold(frontier);
    }
    Ok(())
}

fn chunk_ready(seq: &mut MtpSeq, start: usize, next: Option<u32>) {
    let block = &mut seq.block;
    if (!block.ready && block.valid_from > start) || start == 0 { block.valid_from = start; }
    block.ready = true;
    block.anchor = next;
}

/// True iff `prefill_chunk` needs to commit `tap[0..rows]` as `[end - rows, end)`.
/// Returns `false` when the slot's current binding already eagerly committed `[end - rows, end)`
/// (e.g., row-by-row or multi-piece BMS `score_rows` before `prefill_chunk`), including when
/// `start == 0`. Checking the binding-scoped `certified` interval on both warm and cold paths
/// prevents a reused slot's stale `cold_end` from skipping a fresh `start == 0` commit AND
/// prevents a multi-piece BMS `score_appended` at `start == 0` from overwriting earlier pieces
/// with only the final piece's `tap[0..]` rows (#788).
fn should_commit_prefill_chunk(state: Option<SlotCommit>, end: usize, rows: usize) -> bool {
    !state
        .and_then(|s| s.certified)
        .filter(|interval| interval.bounds().end == end)
        .is_some_and(|valid| valid.covers(end - rows, end))
}

/// After the prefill of `chunk` (tokens from position `start`), whose tail the
/// engine tapped into tap rows `0..`: commits that tail as context. A chunk an
/// eager append already committed row by row ([`score_rows`]) is left as it is.
pub fn prefill_chunk(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement, start: usize, chunk: &[u32],
    next: Option<u32>, seq: &mut MtpSeq) -> Result<()> {
    let draft = drafter(engine)?;
    let end = start + chunk.len();
    ensure!(!chunk.is_empty() && placement.len == end, "Qwen4 DFlash2 prefill differs from the committed target frontier");
    let slot = slot(placement)?;
    let rows = chunk.len().min(TAP_ROWS);
    if should_commit_prefill_chunk(draft.committed.borrow().get(slot).copied(), end, rows) {
        draft.commit(slot, 0, end - rows, rows)?;
    }
    chunk_ready(seq, start, next);
    draft.clamp_warm_floor(slot, end, seq)?;
    Ok(())
}

/// After a packed prefill: each drafting member's tail from its planned tap rows.
pub fn prefill_packed(engine: &Qwen4Engine<'_>,
    sequences: &mut [crate::shared::qwen::scheduler::PrefillSeq<'_, Qwen4Placement, MtpSeq>],
    segments: &[crate::shared::prefill_packing::Segment]) -> Result<()> {
    let draft = drafter(engine)?;
    for (s, segment) in sequences.iter_mut().zip(segments) {
        if !s.neural { continue; }
        draft.commit(slot(s.placement)?, segment.tap_offset, s.start + segment.rows - segment.tap_rows, segment.tap_rows)?;
        chunk_ready(s.draft, s.start, s.next);
        draft.clamp_warm_floor(slot(s.placement)?, s.placement.len, s.draft)?;
    }
    Ok(())
}

/// After an eager non-speculative append (probe scoring, a decode-shaped cold
/// replay): every row of each `(slot, first position, rows)`, in step order.
pub fn score_rows(engine: &Qwen4Engine<'_>, appended: &[(usize, usize, usize)]) -> Result<()> {
    let draft = drafter(engine)?;
    let mut tap_row = 0;
    for &(slot, first, rows) in appended {
        draft.commit(slot, tap_row, first, rows)?;
        tap_row += rows;
    }
    Ok(())
}

/// One block per drafting sequence, through the target's embedding and head.
pub fn draft(engine: &Qwen4Engine<'_>, seqs: &mut [DraftSeq<'_>], timing: &mut DraftTiming)
    -> Result<Vec<Vec<u32>>> {
    let draft = drafter(engine)?;
    // One head view per draft batch (a trellis head launches through its own draft scratch).
    let head = || -> Result<TargetHead<'_>> {
        match &engine.weights.head {
            Qwen4Head::Bf16(head) => Ok(TargetHead::Bf16Buffer(&head.buffer)),
            Qwen4Head::Trellis(_) | Qwen4Head::BlockFp8 { .. } => engine.compact_draft_head(),
            Qwen4Head::Fp8 { .. } => anyhow::bail!(
                "Qwen4 DFlash2 needs the BF16, MC split, or FITQ 2.0 trellis target head"
            ),
        }
    };
    head()?;
    let started = std::time::Instant::now();
    let mut output = vec![Vec::new(); seqs.len()];
    for s in seqs.iter_mut() { s.seq.block.scores.clear(); }
    let selected = seqs.iter().enumerate().filter(|(_, s)| s.depth > 0).map(|(index, s)| {
        ensure!(s.seq.block.ready && s.depth <= draft.drafts(), "Qwen4 DFlash2 continuation is cold or too deep");
        let slot = slot(s.placement)?;
        let valid_from = if draft.warm.is_some() {
            let interval = draft.certified(slot, s.placement.len).context("Qwen4 DFlash2 proposal lacks certified ring context")?;
            s.seq.block.valid_from.max(interval.bounds().start)
        } else { s.seq.block.valid_from };
        Ok((index, dflash::DraftSeq { slot,
            anchor: s.seq.block.anchor.context("Qwen4 DFlash2 anchor absent")?, position: s.placement.len,
            valid_from }))
    }).collect::<Result<Vec<_>>>()?;
    for batch in selected.chunks(draft.drafter.max_batch_sequences()) {
        let rows = batch.iter().map(|(_, seq)| *seq).collect::<Vec<_>>();
        let proposals = draft.drafter.draft_device(&rows, &engine.embedding, head()?)?;
        ensure!(proposals.len() == batch.len(), "Qwen4 DFlash2 output count differs from its batch");
        for ((index, _), proposal) in batch.iter().zip(proposals) {
            seqs[*index].seq.block.scores = proposal.confidence;
            output[*index] = proposal.tokens.into_iter().take(seqs[*index].depth).collect();
        }
        timing.steps += 1;
    }
    timing.seconds += started.elapsed().as_secs_f64();
    Ok(output)
}

/// After a verify step: commits each sequence's kept rows to the GDN and PLE
/// state and rewinds its placement (a speculative step), then commits a drafting
/// sequence's kept rows, tapped by the step at its row offset, as context.
pub fn accept(engine: &Qwen4Engine<'_>, verified: &mut [Verified<'_>], spec: bool) -> Result<()> {
    let draft = drafter(engine)?;
    let mut commits = Vec::new();
    for v in verified.iter_mut() {
        // None means no retained frontier (cancelled/failed emission).
        let Some((kept, _)) = v.kept else { continue };
        ensure!(kept >= 1 && kept <= v.rows.len(), "kept {kept} of {} rows", v.rows.len());
        if spec {
            commits.push((v.placement.slot, v.first_row, kept));
            engine.rewind(v.placement, v.start, v.history.clone(), &v.rows[..kept])?;
        } else {
            ensure!(kept == v.rows.len(), "a plain step keeps every row");
        }
    }
    engine.commit(&commits)?;
    for v in verified.iter_mut() {
        let Some((kept, after)) = v.neural_kept() else { continue };
        draft.commit(slot(v.placement)?, v.first_row, v.start, kept)?;
        v.seq.block.ready = true;
        v.seq.block.anchor = Some(after);
        draft.clamp_warm_floor(slot(v.placement)?, v.placement.len, v.seq)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(value: serde_json::Value) -> DflashConfig {
        DflashConfig::from_value(&value).unwrap()
    }

    /// RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55 (config.json fields the shared reader takes).
    fn radixark() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json")).unwrap()
    }

    #[test]
    fn dflash2_warm_full_hit_needs_new_anchor_and_committed_continuation() -> Result<()> {
        use crate::shared::qwen::scheduler::DraftState;
        let mut state = SlotCommit::default();
        let saved = CommittedInterval::append(None, 2040, 24)?.unwrap();
        state.restore_warm(2064, saved)?;
        let mut seq = MtpSeq::default();
        seq.block.ready = true;
        seq.block.anchor = Some(7);
        seq.block.scores.push(0.5);
        restore_block(&mut seq, 2064, true, state.certified);
        assert_eq!(seq.block.valid_from, 2040);
        assert!(!seq.block.ready);
        assert!(seq.block.scores.is_empty() && seq.block.anchor.is_none());
        DraftState::close(&mut seq, 9);
        assert_eq!(seq.block.anchor, Some(9));
        assert_eq!(seq.pending_rows(), 0, "full prompt hit needs actual newly committed anchor row");
        state.update(2064, 1, || Ok(()))?;
        assert_eq!(state.certified.unwrap().bounds(), 2040..2065);
        assert!(state.restore_warm(2066, saved).is_err());
        assert!(state.certified.is_none(), "mismatched restore withdraws certificate");
        restore_block(&mut seq, 2066, true, Some(saved));
        assert_eq!(seq.block.valid_from, 2066);
        assert_eq!(seq.pending_rows(), 0);
        Ok(())
    }

    #[test]
    fn dflash2_runtime_slot_certificate_is_bound_to_successful_committed_rows() -> Result<()> {
        let mut state = SlotCommit::default();
        let range = |state: SlotCommit| state.certified.map(CommittedInterval::bounds);
        state.restore_cold(20);
        assert_eq!((state.cold_end, range(state)), (20, None));
        state.update(20, 16, || Ok(()))?;
        state.update(36, 7, || Ok(()))?;
        assert_eq!((state.cold_end, range(state)), (43, Some(20..43)));
        assert!(state.certified.unwrap().covers(36, 43));
        // A partial write failure withdraws the whole prior certificate,
        // including apparently unaffected rows; the legacy end is unchanged.
        assert!(state.update(43, 8, || anyhow::bail!("failed update")).is_err());
        assert_eq!((state.cold_end, range(state)), (43, None));
        state.update(43, 3, || Ok(()))?;
        assert_eq!(range(state), Some(43..46));
        state.update(80, 2, || Ok(()))?;
        assert_eq!(range(state), Some(80..82));
        state.update(81, 2, || Ok(()))?;
        assert_eq!(range(state), Some(81..83));
        state.update(83, TAP_ROWS, || Ok(()))?;
        assert_eq!(range(state), Some(83..83 + TAP_ROWS));
        let end = state.cold_end;
        // New bind (also for non-neural requests) cannot reuse the prior slot
        // certificate, even if the new request has the same numeric end.
        state.bind();
        assert_eq!((state.cold_end, range(state)), (end, None));
        state.update(end, 0, || Ok(()))?;
        assert_eq!(range(state), None);
        state.update(end, 1, || Ok(()))?;
        state.restore_cold(end + 1);
        assert_eq!(range(state), None);
        assert!(state.update(usize::MAX, 1, || panic!("overflow must not call update")).is_err());
        Ok(())
    }

    #[test]
    fn radixark_drafter_pairs_with_the_moe_target_and_carries_its_causal_block() {
        let cfg = config(radixark());
        check_config(&cfg, 2048, 248_320, 40).unwrap();
        assert_eq!((cfg.block, cfg.taps.as_slice(), cfg.mask_token, cfg.causal),
            (8, &[19usize, 23, 27, 31, 35][..], 248_077, true));
    }

    #[test]
    fn mismatched_drafters_are_refused_by_name() {
        let cfg = config(radixark());
        for (hidden, vocab, layers, needle) in [(4096, 248_320, 40, "hidden"), (2048, 248_321, 40, "vocabulary"),
            (2048, 248_320, 36, "taps"), (2048, 200_000, 40, "vocabulary")] {
            let error = check_config(&cfg, hidden, vocab, layers).unwrap_err().to_string();
            assert!(error.contains(needle), "{error}");
        }
        // A tap at the last layer, or beyond any layer count, has no successor entry to read it.
        for tap in [39u64, u64::MAX] {
            let mut value = radixark();
            value["dflash_config"]["target_layer_ids"][4] = serde_json::json!(tap);
            let refused = DflashConfig::from_value(&value).and_then(|cfg| check_config(&cfg, 2048, 248_320, 40));
            assert!(refused.is_err(), "tap {tap} must be refused");
        }
        let mut value = radixark();
        value["dflash_config"]["mask_token_id"] = serde_json::json!(248_320);
        assert!(check_config(&config(value), 2048, 248_320, 40).unwrap_err().to_string().contains("mask token"));
    }

    #[test]
    fn a_restored_or_fresh_request_drafts_only_from_context_it_committed() {
        use crate::shared::qwen::scheduler::DraftState;
        let mut seq = MtpSeq::default();
        // Fresh prompt in two chunks: the context starts at 0 and the anchor is the first sampled token.
        chunk_ready(&mut seq, 0, Some(7));
        chunk_ready(&mut seq, 4096, None);
        assert_eq!((seq.block.valid_from, seq.block.anchor, seq.pending_rows()), (0, None, 0));
        DraftState::close(&mut seq, 11);
        assert_eq!((seq.block.anchor, seq.pending_rows()), (Some(11), 1));
        // A restored prefix is cold until its suffix (or a plain decode step) commits context.
        let mut seq = MtpSeq::default();
        seq.restored(900);
        DraftState::close(&mut seq, 3);
        assert_eq!((seq.block.ready, seq.block.valid_from, seq.pending_rows()), (false, 900, 0));
        chunk_ready(&mut seq, 900, None);
        assert_eq!((seq.block.ready, seq.block.valid_from), (true, 900));
        // A slot's next request starting below the old frontier resets it.
        seq.restored(40);
        chunk_ready(&mut seq, 40, Some(5));
        assert_eq!((seq.block.valid_from, seq.pending_rows()), (40, 1));
    }

    #[test]
    fn bms_multi_piece_eager_append_at_start_zero_is_not_clobbered_by_prefill_chunk() -> Result<()> {
        let mut state = SlotCommit::default();
        // A prior request on the same slot ended at 80; fresh bind clears certified
        // while leaving cold_end = 80, so a normal prefill at start=0 MUST commit.
        state.update(0, 80, || Ok(()))?;
        state.bind();
        assert!(should_commit_prefill_chunk(Some(state), 80, 80),
            "fresh bind must commit in prefill_chunk despite stale cold_end");
        // Multi-piece BMS score_appended starting at 0 (0..64, then 64..80) commits
        // via score_rows; prefill_chunk must NOT re-commit even though start == 0,
        // because tap[0..] only holds the last piece (64..80).
        state.update(0, 64, || Ok(()))?;
        state.update(64, 16, || Ok(()))?;
        assert!(!should_commit_prefill_chunk(Some(state), 80, 80),
            "multi-piece eager append at start == 0 must not be clobbered by prefill_chunk");
        // Normal second prefill chunk (80..160) has not been eagerly committed yet -> must commit.
        assert!(should_commit_prefill_chunk(Some(state), 160, 80));
        // A mid-page cold restore at 50 followed by BMS pieces 50..64 and 64..100 likewise.
        state.restore_cold(50);
        assert!(should_commit_prefill_chunk(Some(state), 100, 50));
        state.update(50, 14, || Ok(()))?;
        state.update(64, 36, || Ok(()))?;
        assert!(!should_commit_prefill_chunk(Some(state), 100, 50));
        // A failed eager write withdraws the certificate, so prefill_chunk commits.
        assert!(state.update(100, 8, || anyhow::bail!("failed write")).is_err());
        assert!(should_commit_prefill_chunk(Some(state), 100, 50));
        // Ensure `prefill_chunk` delegates its commit branch directly to `should_commit_prefill_chunk`
        // without reintroducing an unconditional `|| start == 0` override.
        let fn_body = include_str!("dflash.rs")
            .split_once("pub fn prefill_chunk(").unwrap().1
            .split_once("pub fn prefill_packed(").unwrap().0;
        assert!(fn_body.contains("if should_commit_prefill_chunk("),
            "prefill_chunk must delegate commit decision to should_commit_prefill_chunk");
        assert!(!fn_body.contains("|| start == 0"),
            "prefill_chunk must not reintroduce unconditional `|| start == 0`");
        Ok(())
    }

    /// #1093 / Review #4024 contract: `mod.rs` must derive `QwenMoe`'s `BlasHead` from
    /// `model.split_core().is_none()` so split/compact MC views (`Qwen4Head::Trellis` /
    /// `Qwen4Head::BlockFp8`) pass `BlasHead::Native` (matching `engine.rs`'s `bf16_lead_head`
    /// and `dflash.rs`'s `TargetProjection::Native`) instead of hardcoding `blas_head(true)`.
    #[test]
    fn qwen4_moe_runtime_blas_head_matches_split_core_and_target_projection() {
        let mod_src = include_str!("mod.rs");
        let moe_fn = mod_src
            .split("fn with_moe_engine_media_for<T>(")
            .nth(1)
            .expect("with_moe_engine_media_for")
            .split("fn load_moe_owners<'a>(")
            .next()
            .expect("with_moe_engine_media_for end");
        assert!(
            moe_fn.contains("TargetHead::configured().blas_head(model.split_core().is_none())"),
            "Qwen4 MoE startup must pass model.split_core().is_none() to TargetHead::blas_head"
        );
        assert!(
            !moe_fn.contains("TargetHead::configured().blas_head(true)"),
            "Qwen4 MoE startup must not hardcode blas_head(true) across compact/split core views"
        );

        let dflash_src = include_str!("dflash.rs");
        let match_head = dflash_src
            .split("let target_projection = match &engine.weights.head {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("target_projection match");
        assert!(
            match_head.contains("Qwen4Head::Bf16(_) => TargetProjection::Bf16")
                && match_head.contains("Qwen4Head::Trellis(_) | Qwen4Head::BlockFp8 { .. }")
                && match_head.contains("TargetProjection::Native"),
            "Qwen4Dflash::load must select TargetProjection::Bf16 only for Qwen4Head::Bf16 and Native for Trellis/BlockFp8"
        );
    }
}
