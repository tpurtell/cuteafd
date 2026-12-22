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
}

/// One sequence's tap-row span to commit into its drafter ring slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CommitSpan {
    slot: usize,
    tap_row: usize,
    first: usize,
    rows: usize,
}

/// Validate and commit all `spans` in ONE batched `write(&all_rows)` call while
/// preserving per-slot `SlotCommit` semantics atomically:
/// - Pre-validation errors fail before mutating any slot or calling `write`.
/// - Before calling `write` (when `all_rows` is non-empty), every touched slot's
///   certificate is withdrawn (`certified = None`) so a failed write cannot leave
///   a stale certificate behind.
/// - If `write` returns `Err`, NO slot advances `cold_end` or `certified`.
/// - Only when `write` returns `Ok(())` do all touched slots publish their new
///   `cold_end` and `certified` intervals.
fn commit_slots_batch(
    committed: &mut [SlotCommit],
    spans: &[CommitSpan],
    write: impl FnOnce(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    let mut next: std::collections::BTreeMap<usize, SlotCommit> = std::collections::BTreeMap::new();
    let mut rows = Vec::new();
    for &span in spans {
        let current = match next.get(&span.slot).copied() {
            Some(state) => state,
            None => *committed.get(span.slot).context("Qwen4 DFlash2 state slot")?,
        };
        ensure!(
            span.tap_row.checked_add(span.rows).is_some_and(|end| end <= TAP_ROWS),
            "Qwen4 DFlash2 tap rows beyond {TAP_ROWS}"
        );
        let end = span.first.checked_add(span.rows).context("DFlash2 context frontier overflow")?;
        let certified = CommittedInterval::append(current.certified, span.first, span.rows)?;
        next.insert(span.slot, SlotCommit { cold_end: end, certified });
        rows.extend((0..span.rows).map(|r| ContextRow {
            tap_row: span.tap_row + r,
            slot: span.slot,
            position: span.first + r,
        }));
    }
    if !rows.is_empty() {
        for &slot in next.keys() {
            committed[slot].certified = None;
        }
        write(&rows)?;
    }
    for (slot, state) in next {
        committed[slot] = state;
    }
    Ok(())
}

fn commit_verified_draft(
    committed: &mut [SlotCommit],
    verified: &mut [Verified<'_>],
    warm: bool,
    write: impl FnOnce(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    let mut spans = Vec::new();
    let mut updates = Vec::new();
    for (index, v) in verified.iter().enumerate() {
        let Some((kept, after)) = v.neural_kept() else { continue };
        let slot = slot(v.placement)?;
        spans.push(CommitSpan { slot, tap_row: v.first_row, first: v.start, rows: kept });
        updates.push((index, slot, after));
    }
    commit_slots_batch(committed, &spans, write)?;
    for (index, slot, after) in updates {
        let v = &mut verified[index];
        v.seq.block.ready = true;
        v.seq.block.anchor = Some(after);
        if warm {
            let valid = committed.get(slot)
                .and_then(|state| state.certified)
                .filter(|interval| interval.bounds().end == v.placement.len)
                .context("Qwen4 DFlash2 ready without committed context")?;
            v.seq.block.valid_from = valid.bounds().start;
        }
    }
    Ok(())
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
        self.commit_batch(&[CommitSpan { slot, tap_row, first, rows }])
    }

    /// Commits multiple sequences' tap-row spans in ONE batched `drafter.update` call
    /// while updating every touched slot's `CommittedInterval` atomically on success.
    fn commit_batch(&self, spans: &[CommitSpan]) -> Result<()> {
        let mut committed = self.committed.borrow_mut();
        commit_slots_batch(&mut committed, spans, |rows| self.drafter.update(rows))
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

fn commit_prefill_packed_draft(
    committed: &mut [SlotCommit],
    sequences: &mut [crate::shared::qwen::scheduler::PrefillSeq<'_, Qwen4Placement, MtpSeq>],
    segments: &[crate::shared::prefill_packing::Segment],
    warm: bool,
    write: impl FnOnce(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    let mut spans = Vec::new();
    let mut updates = Vec::new();
    for (index, (s, segment)) in sequences.iter().zip(segments).enumerate() {
        if !s.neural { continue; }
        let slot = slot(s.placement)?;
        spans.push(CommitSpan {
            slot,
            tap_row: segment.tap_offset,
            first: s.start + segment.rows - segment.tap_rows,
            rows: segment.tap_rows,
        });
        updates.push((index, slot));
    }
    commit_slots_batch(committed, &spans, write)?;
    for (index, slot) in updates {
        let s = &mut sequences[index];
        chunk_ready(s.draft, s.start, s.next);
        if warm {
            let valid = committed.get(slot)
                .and_then(|state| state.certified)
                .filter(|interval| interval.bounds().end == s.placement.len)
                .context("Qwen4 DFlash2 ready without committed context")?;
            s.draft.block.valid_from = valid.bounds().start;
        }
    }
    Ok(())
}

fn commit_score_rows(
    committed: &mut [SlotCommit],
    appended: &[(usize, usize, usize)],
    write: impl FnOnce(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    let mut tap_row = 0;
    let mut spans = Vec::with_capacity(appended.len());
    for &(slot, first, rows) in appended {
        spans.push(CommitSpan { slot, tap_row, first, rows });
        tap_row += rows;
    }
    commit_slots_batch(committed, &spans, write)
}

/// After a packed prefill: each drafting member's tail from its planned tap rows.
pub fn prefill_packed(engine: &Qwen4Engine<'_>,
    sequences: &mut [crate::shared::qwen::scheduler::PrefillSeq<'_, Qwen4Placement, MtpSeq>],
    segments: &[crate::shared::prefill_packing::Segment]) -> Result<()> {
    let draft = drafter(engine)?;
    let mut committed = draft.committed.borrow_mut();
    commit_prefill_packed_draft(&mut committed, sequences, segments, draft.warm.is_some(), |rows| draft.drafter.update(rows))
}

/// After an eager non-speculative append (probe scoring, a decode-shaped cold
/// replay): every row of each `(slot, first position, rows)`, in step order.
pub fn score_rows(engine: &Qwen4Engine<'_>, appended: &[(usize, usize, usize)]) -> Result<()> {
    let draft = drafter(engine)?;
    let mut committed = draft.committed.borrow_mut();
    commit_score_rows(&mut committed, appended, |rows| draft.drafter.update(rows))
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
            valid_from }, s.depth))
    }).collect::<Result<Vec<_>>>()?;
    for batch in selected.chunks(draft.drafter.max_batch_sequences()) {
        let rows = batch.iter().map(|(_, seq, _)| *seq).collect::<Vec<_>>();
        let depths = batch.iter().map(|(_, _, depth)| *depth).collect::<Vec<_>>();
        // Compact head/topk/select to only requested depths; Qwen4's BF16 (`launch_tensor_op`)
        // and trellis draft heads may vary at rounding ULP across head row counts, while
        // target verification guarantees verified outputs remain strictly unaffected.
        let proposals = draft.drafter.draft_device_depths(&rows, &depths, &engine.embedding, head()?)?;
        ensure!(proposals.len() == batch.len(), "Qwen4 DFlash2 output count differs from its batch");
        for ((index, _, depth), proposal) in batch.iter().zip(proposals) {
            ensure!(proposal.tokens.len() == *depth,
                "Qwen4 DFlash2 token count {} differs from requested depth {depth}", proposal.tokens.len());
            seqs[*index].seq.block.scores = proposal.confidence;
            output[*index] = proposal.tokens;
        }
        timing.steps += 1;
    }
    timing.seconds += started.elapsed().as_secs_f64();
    Ok(output)
}

/// After a verify step: commits each sequence's kept rows to the GDN and PLE
/// state and rewinds its placement (a speculative step), then commits all drafting
/// sequences' kept rows, tapped by the step at their row offsets, in ONE batched
/// drafter context update.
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
    let mut committed = draft.committed.borrow_mut();
    commit_verified_draft(&mut committed, verified, draft.warm.is_some(), |rows| draft.drafter.update(rows))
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

    fn commit_one(state: &mut SlotCommit, first: usize, rows: usize, write: impl FnOnce() -> Result<()>) -> Result<()> {
        let mut slots = [*state];
        let res = commit_slots_batch(&mut slots, &[CommitSpan { slot: 0, tap_row: 0, first, rows }], |_| write());
        *state = slots[0];
        res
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
        commit_one(&mut state, 2064, 1, || Ok(()))?;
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
        commit_one(&mut state, 20, 16, || Ok(()))?;
        commit_one(&mut state, 36, 7, || Ok(()))?;
        assert_eq!((state.cold_end, range(state)), (43, Some(20..43)));
        assert!(state.certified.unwrap().covers(36, 43));
        // A partial write failure withdraws the whole prior certificate,
        // including apparently unaffected rows; the legacy end is unchanged.
        assert!(commit_one(&mut state, 43, 8, || anyhow::bail!("failed update")).is_err());
        assert_eq!((state.cold_end, range(state)), (43, None));
        commit_one(&mut state, 43, 3, || Ok(()))?;
        assert_eq!(range(state), Some(43..46));
        commit_one(&mut state, 80, 2, || Ok(()))?;
        assert_eq!(range(state), Some(80..82));
        commit_one(&mut state, 81, 2, || Ok(()))?;
        assert_eq!(range(state), Some(81..83));
        commit_one(&mut state, 83, TAP_ROWS, || Ok(()))?;
        assert_eq!(range(state), Some(83..83 + TAP_ROWS));
        let end = state.cold_end;
        // New bind (also for non-neural requests) cannot reuse the prior slot
        // certificate, even if the new request has the same numeric end.
        state.bind();
        assert_eq!((state.cold_end, range(state)), (end, None));
        commit_one(&mut state, end, 0, || Ok(()))?;
        assert_eq!(range(state), None);
        commit_one(&mut state, end, 1, || Ok(()))?;
        state.restore_cold(end + 1);
        assert_eq!(range(state), None);
        assert!(commit_one(&mut state, usize::MAX, 1, || panic!("overflow must not call update")).is_err());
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
        commit_one(&mut state, 0, 80, || Ok(()))?;
        state.bind();
        assert!(should_commit_prefill_chunk(Some(state), 80, 80),
            "fresh bind must commit in prefill_chunk despite stale cold_end");
        // Multi-piece BMS score_appended starting at 0 (0..64, then 64..80) commits
        // via score_rows; prefill_chunk must NOT re-commit even though start == 0,
        // because tap[0..] only holds the last piece (64..80).
        commit_one(&mut state, 0, 64, || Ok(()))?;
        commit_one(&mut state, 64, 16, || Ok(()))?;
        assert!(!should_commit_prefill_chunk(Some(state), 80, 80),
            "multi-piece eager append at start == 0 must not be clobbered by prefill_chunk");
        // Normal second prefill chunk (80..160) has not been eagerly committed yet -> must commit.
        assert!(should_commit_prefill_chunk(Some(state), 160, 80));
        // A mid-page cold restore at 50 followed by BMS pieces 50..64 and 64..100 likewise.
        state.restore_cold(50);
        assert!(should_commit_prefill_chunk(Some(state), 100, 50));
        commit_one(&mut state, 50, 14, || Ok(()))?;
        commit_one(&mut state, 64, 36, || Ok(()))?;
        assert!(!should_commit_prefill_chunk(Some(state), 100, 50));
        // A failed eager write withdraws the certificate, so prefill_chunk commits.
        assert!(commit_one(&mut state, 100, 8, || anyhow::bail!("failed write")).is_err());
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

    #[test]
    fn batched_commit_preserves_gaps_cancellation_per_slot_certificates_and_atomic_rollback() -> Result<()> {
        let mut committed = vec![SlotCommit::default(); 4];
        commit_slots_batch(&mut committed, &[
            CommitSpan { slot: 0, tap_row: 0, first: 10, rows: 10 }, // 10..20
            CommitSpan { slot: 1, tap_row: 10, first: 30, rows: 10 }, // 30..40 (will be cancelled/untouched)
            CommitSpan { slot: 2, tap_row: 20, first: 50, rows: 10 }, // 50..60 (non-neural/untouched)
            CommitSpan { slot: 3, tap_row: 30, first: 70, rows: 10 }, // 70..80
        ], |_| Ok(()))?;

        let placement = |slot: i32, len: usize| Qwen4Placement {
            units: vec![slot as u32],
            pages: vec![slot],
            pool_pages: vec![slot],
            slot,
            len,
            state_len: len,
            mtp_frontier: std::cell::Cell::new(0),
            mtp_snapshot_pending: std::cell::Cell::new(false),
            history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
            rope: cuteafd_loader_qwen4::families::qwen4::RopePositions::default(),
            media: None,
        };
        let mut p0 = placement(0, 22);
        let mut p1 = placement(1, 40);
        let mut p2 = placement(2, 62);
        let mut p3 = placement(3, 81);
        let mut s0 = MtpSeq::default();
        let mut s1 = MtpSeq::default();
        let mut s2 = MtpSeq::default();
        let mut s3 = MtpSeq::default();

        let mut calls = Vec::new();
        {
            let mut verified = [
                // Partial rejection: kept 2 of 4 -> gap at tap_rows 2..4.
                Verified {
                    placement: &mut p0, seq: &mut s0, start: 20, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
                    rows: &[1, 2, 3, 4], first_row: 0, kept: Some((2, 91)), finished: false, neural: true,
                },
                // Cancelled / zero-kept in the middle -> gap at tap_rows 4..7; slot 1 untouched.
                Verified {
                    placement: &mut p1, seq: &mut s1, start: 40, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
                    rows: &[5, 6, 7], first_row: 4, kept: None, finished: true, neural: true,
                },
                // Non-neural in the middle -> gap at tap_rows 7..9; slot 2 untouched.
                Verified {
                    placement: &mut p2, seq: &mut s2, start: 60, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
                    rows: &[8, 9], first_row: 7, kept: Some((2, 92)), finished: false, neural: false,
                },
                // Kept 1 of 4 after gaps -> tap_row 9.
                Verified {
                    placement: &mut p3, seq: &mut s3, start: 80, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
                    rows: &[10, 11, 12, 13], first_row: 9, kept: Some((1, 93)), finished: false, neural: true,
                },
            ];
            commit_verified_draft(&mut committed, &mut verified, true, |rows| {
                calls.push(rows.to_vec());
                Ok(())
            })?;
        }

        // Single batched update containing ONLY kept neural rows with gaps intact.
        assert_eq!(calls.len(), 1, "Qwen4 accept must issue ONE batched drafter.update call");
        assert_eq!(calls[0], vec![
            ContextRow { tap_row: 0, slot: 0, position: 20 },
            ContextRow { tap_row: 1, slot: 0, position: 21 },
            ContextRow { tap_row: 9, slot: 3, position: 80 },
        ]);
        assert_eq!(committed[0].cold_end, 22);
        assert_eq!(committed[0].certified.unwrap().bounds(), 10..22);
        assert_eq!(committed[1].cold_end, 40);
        assert_eq!(committed[1].certified.unwrap().bounds(), 30..40);
        assert_eq!(committed[2].cold_end, 60);
        assert_eq!(committed[2].certified.unwrap().bounds(), 50..60);
        assert_eq!(committed[3].cold_end, 81);
        assert_eq!(committed[3].certified.unwrap().bounds(), 70..81);
        assert!(s0.block.ready && s0.block.anchor == Some(91) && s0.block.valid_from == 10);
        assert!(!s1.block.ready && s1.block.anchor.is_none());
        assert!(!s2.block.ready && s2.block.anchor.is_none());
        assert!(s3.block.ready && s3.block.anchor == Some(93) && s3.block.valid_from == 70);

        // Pre-validation failure (slot 3 overflow) must fail BEFORE mutating slot 0 or calling write.
        let mut called_on_invalid = false;
        let err = commit_slots_batch(
            &mut committed,
            &[
                CommitSpan { slot: 0, tap_row: 0, first: 22, rows: 2 },
                CommitSpan { slot: 3, tap_row: 2, first: usize::MAX, rows: 1 },
            ],
            |_| { called_on_invalid = true; Ok(()) },
        );
        assert!(err.is_err());
        assert!(!called_on_invalid, "pre-validation failure must not call drafter.update");
        assert_eq!(committed[0].cold_end, 22);
        assert_eq!(committed[0].certified.unwrap().bounds(), 10..22);
        assert_eq!(committed[3].cold_end, 81);
        assert_eq!(committed[3].certified.unwrap().bounds(), 70..81);

        // Runtime failure during batched `drafter.update`: NO slot advances `cold_end`,
        // touched slots withdraw their prior certificates (`certified = None`), untouched
        // slots retain theirs, and NO verified sequence updates `ready`/`anchor`.
        s0.block.ready = false; s0.block.anchor = Some(100);
        s3.block.ready = false; s3.block.anchor = Some(300);
        p0.len = 24;
        p3.len = 83;
        let mut fail_calls = 0usize;
        {
            let mut fail_verified = [
                Verified {
                    placement: &mut p0, seq: &mut s0, start: 22, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
                    rows: &[1, 2], first_row: 0, kept: Some((2, 101)), finished: false, neural: true,
                },
                Verified {
                    placement: &mut p3, seq: &mut s3, start: 81, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
                    rows: &[3, 4], first_row: 2, kept: Some((2, 301)), finished: false, neural: true,
                },
            ];
            let res = commit_verified_draft(&mut committed, &mut fail_verified, true, |_| {
                fail_calls += 1;
                anyhow::bail!("injected drafter update error")
            });
            assert!(res.is_err());
        }
        assert_eq!(fail_calls, 1);
        assert_eq!((committed[0].cold_end, committed[0].certified), (22, None));
        assert_eq!((committed[1].cold_end, committed[1].certified.map(CommittedInterval::bounds)), (40, Some(30..40)));
        assert_eq!((committed[2].cold_end, committed[2].certified.map(CommittedInterval::bounds)), (60, Some(50..60)));
        assert_eq!((committed[3].cold_end, committed[3].certified), (81, None));
        assert!(!s0.block.ready && s0.block.anchor == Some(100));
        assert!(!s3.block.ready && s3.block.anchor == Some(300));
        Ok(())
    }

    #[test]
    fn prefill_packed_and_score_rows_batch_updates_atomically() -> Result<()> {
        use crate::shared::{prefill_packing::Segment, qwen::scheduler::PrefillSeq};
        let placement = |slot: i32, len: usize| Qwen4Placement {
            units: vec![slot as u32],
            pages: vec![slot],
            pool_pages: vec![slot],
            slot,
            len,
            state_len: len,
            mtp_frontier: std::cell::Cell::new(0),
            mtp_snapshot_pending: std::cell::Cell::new(false),
            history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()),
            rope: cuteafd_loader_qwen4::families::qwen4::RopePositions::default(),
            media: None,
        };
        let mut committed = vec![SlotCommit::default(); 3];
        let mut p0 = placement(0, 3);
        let mut p1 = placement(1, 54);
        let mut p2 = placement(2, 105);
        let mut s0 = MtpSeq::default();
        let mut s1 = MtpSeq::default();
        let mut s2 = MtpSeq::default();
        let segments = [
            Segment { first: 0, rows: 3, start: 0, tap_offset: 0, tap_rows: 2 },
            Segment { first: 3, rows: 4, start: 50, tap_offset: 2, tap_rows: 0 },
            Segment { first: 7, rows: 5, start: 100, tap_offset: 6, tap_rows: 3 },
        ];
        let mut packed_calls = Vec::new();
        {
            let mut seqs = [
                PrefillSeq { placement: &mut p0, tokens: &[1; 3], start: 0, next: Some(41), draft: &mut s0, neural: true },
                PrefillSeq { placement: &mut p1, tokens: &[2; 4], start: 50, next: Some(42), draft: &mut s1, neural: false },
                PrefillSeq { placement: &mut p2, tokens: &[3; 5], start: 100, next: Some(43), draft: &mut s2, neural: true },
            ];
            commit_prefill_packed_draft(&mut committed, &mut seqs, &segments, true, |rows| {
                packed_calls.push(rows.to_vec());
                Ok(())
            })?;
        }
        assert_eq!(packed_calls.len(), 1, "Qwen4 packed prefill must issue ONE batched drafter.update call");
        assert_eq!(packed_calls[0], vec![
            ContextRow { tap_row: 0, slot: 0, position: 1 },
            ContextRow { tap_row: 1, slot: 0, position: 2 },
            ContextRow { tap_row: 6, slot: 2, position: 102 },
            ContextRow { tap_row: 7, slot: 2, position: 103 },
            ContextRow { tap_row: 8, slot: 2, position: 104 },
        ]);
        assert_eq!(committed[0].certified.unwrap().bounds(), 1..3);
        assert_eq!(committed[1].certified, None);
        assert_eq!(committed[2].certified.unwrap().bounds(), 102..105);
        assert!(s0.block.ready && s0.block.anchor == Some(41) && s0.block.valid_from == 1);
        assert!(!s1.block.ready && s1.block.anchor.is_none());
        assert!(s2.block.ready && s2.block.anchor == Some(43) && s2.block.valid_from == 102);

        // `score_rows` batches multiple sequences and repeated same-slot BMS pieces in ONE update.
        let mut score_calls = Vec::new();
        commit_score_rows(&mut committed, &[(0, 3, 2), (0, 5, 1), (2, 105, 2)], |rows| {
            score_calls.push(rows.to_vec());
            Ok(())
        })?;
        assert_eq!(score_calls.len(), 1, "Qwen4 score_rows must issue ONE batched drafter.update call");
        assert_eq!(score_calls[0], vec![
            ContextRow { tap_row: 0, slot: 0, position: 3 },
            ContextRow { tap_row: 1, slot: 0, position: 4 },
            ContextRow { tap_row: 2, slot: 0, position: 5 },
            ContextRow { tap_row: 3, slot: 2, position: 105 },
            ContextRow { tap_row: 4, slot: 2, position: 106 },
        ]);
        assert_eq!(committed[0].cold_end, 6);
        assert_eq!(committed[0].certified.unwrap().bounds(), 1..6);
        assert_eq!(committed[2].cold_end, 107);
        assert_eq!(committed[2].certified.unwrap().bounds(), 102..107);

        // Failure in `score_rows` leaves cold_end unchanged and withdraws touched certificates atomically.
        assert!(commit_score_rows(&mut committed, &[(0, 6, 1), (2, 107, 1)], |_| {
            anyhow::bail!("injected score_rows failure")
        }).is_err());
        assert_eq!((committed[0].cold_end, committed[0].certified), (6, None));
        assert_eq!((committed[2].cold_end, committed[2].certified), (107, None));
        Ok(())
    }
}
