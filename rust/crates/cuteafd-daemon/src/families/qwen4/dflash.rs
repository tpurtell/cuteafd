//! Qwen4 MoE's external DFlash2 drafter on the shared executor (`DflashDrafter`),
//! beside the target on the one RTX coordinator and on its stream.
//!
//! - Taps: after each tapped layer the engine copies the next layer's mixed input
//!   (its attention site's mix of the four HC streams) into the drafter's tap rows
//!   (`Qwen4Engine::tap_entry`), inside the captured decode segment when graphed;
//!   a prefill call keeps only its tail (`TAP_ROWS`, the drafter's sliding window).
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
use std::{cell::RefCell, ffi::c_void, path::Path};


pub(crate) struct Qwen4Dflash<'a> {
    drafter: DflashDrafter<'a>,
    /// Per state slot: the end of the positions committed to its context ring.
    committed: RefCell<Vec<usize>>,
}

/// The drafter's own config against the target.
pub(super) fn check_config(config: &DflashConfig, hidden: usize, vocab: usize, layers: usize) -> Result<()> {
    cuteafd_loader::placement::families::qwen4::moe_plan::MoeDrafter::check_target(config, hidden, vocab, layers)
}

impl<'a> Qwen4Dflash<'a> {
    /// Loads `snapshot` on the engine's device and stream with one context ring
    /// per state slot; a draft step takes up to `sequences` blocks.
    pub(super) fn load(engine: &Qwen4Engine<'a>, snapshot: &Path, kv_cache: cuteafd_core::GqaPlaneKvLayout,
        sequences: usize) -> Result<Self> {
        let config = DflashConfig::read(snapshot)?;
        check_config(&config, engine.cfg.hidden, engine.cfg.vocab_size, engine.cfg.layers)?;
        ensure!(matches!(engine.weights.head, Qwen4Head::Bf16(_)), "Qwen4 DFlash2 drafts through the BF16 target head");
        let library = engine.library;
        let device = Device { library, id: library.cuda_get_device()? };
        let tag = || ArenaTag::drafter_weights("qwen4/dflash2");
        let requests = DflashDrafter::arena_requests(snapshot, cuteafd_loader::placement::families::qwen4::moe_plan::MoeDrafter::REPRESENTATION, &[device.id], 0)?
            .remove(&device.id).context("Qwen4 DFlash2 arena lacks the coordinator device")?;
        let layout = cuteafd_loader::serving_capacity::WeightArenaLayout::new(
            cuteafd_loader::placement::families::qwen4::moe_plan::MoeDrafter::ARENA, requests)?;
        let arena = DeviceWeightArena::new(device, layout, tag())?;
        tracing::info!(arena = arena.layout().id(), bytes = arena.layout().bytes(), views = arena.layout().views().len(),
            "Qwen4 DFlash2 weight arena allocated");
        let mask = engine.embedding.host_rows(&[config.mask_token])?;
        let drafter = crate::shared::experts::rtx::push::load_alone(snapshot, &[device], || {
            let file = if crate::shared::experts::rtx::dense::is_recording() { Vec::new() } else {
                dflash::prefetch(snapshot).join().map_err(|_| anyhow::anyhow!("Qwen4 DFlash2 read panicked"))??
            };
            DflashDrafter::load_with(library, engine.programs, TargetProjection::Bf16, snapshot, file, engine.stream,
                engine.slots, sequences, mask, true, cuteafd_loader::placement::families::qwen4::moe_plan::MoeDrafter::REPRESENTATION,
                crate::shared::fp8_linear::Fp8Scales::Amax, crate::shared::fp8_linear::Fp8Rows::W8a16, kv_cache,
                |id, name, bytes| {
                    ensure!(id == device.id, "Qwen4 DFlash2 weight {name} requested on GPU {id}, not {}", device.id);
                    weight_allocation(device, Some(&arena), name, bytes, tag())
                })
        })?;
        drafter.prepare_workspace()?;
        Ok(Self { drafter, committed: RefCell::new(vec![0; engine.slots]) })
    }

    pub(super) fn taps(&self, layer: usize) -> bool { self.drafter.tap_index(layer).is_some() }

    pub(super) fn tapped_layers(&self) -> impl Iterator<Item = usize> + '_ { self.drafter.cfg.taps.iter().copied() }

    /// Draft tokens of one proposal (the block without its anchor).
    pub(crate) fn drafts(&self) -> usize { self.drafter.cfg.block - 1 }

    pub(crate) fn score_source(&self) -> cuteafd_core::HeadScore { self.drafter.score_source() }

    pub(crate) fn set_score_readback(&self, traced: bool, scored: bool) {
        self.drafter.set_selector_readback(traced, scored);
    }

    /// Rows `[first, first + rows)` of `mixed` (`[*, hidden]` BF16: the next layer's mixed
    /// input after tapped `layer`) into tap rows `to..`.
    pub(super) fn tap(&self, layer: usize, mixed: *const c_void, first: usize, rows: usize, to: usize) -> Result<()> {
        if rows == 0 { return Ok(()); }
        self.drafter.tap_streams_at(layer, mixed, 1, first, rows, to)
    }

    /// Commits tap rows `tap_row..tap_row + rows` as positions `first..first + rows` of `slot`.
    fn commit(&self, slot: usize, tap_row: usize, first: usize, rows: usize) -> Result<()> {
        ensure!(tap_row + rows <= TAP_ROWS, "Qwen4 DFlash2 tap rows beyond {TAP_ROWS}");
        if rows > 0 {
            self.drafter.update(&(0..rows).map(|r| ContextRow { tap_row: tap_row + r, slot, position: first + r })
                .collect::<Vec<_>>())?;
        }
        *self.committed.borrow_mut().get_mut(slot).context("Qwen4 DFlash2 state slot")? = first + rows;
        Ok(())
    }
}

fn drafter<'e, 'a>(engine: &'e Qwen4Engine<'a>) -> Result<&'e Qwen4Dflash<'a>> {
    engine.dflash().context("Qwen4 DFlash2 drafter was not loaded")
}

fn slot(placement: &Qwen4Placement) -> Result<usize> {
    Ok(usize::try_from(placement.slot)?)
}

/// A restored prefix carries no drafter context: the sequence starts cold at
/// `frontier`, whatever an earlier request left in its slot's ring.
pub(crate) fn restore(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement, frontier: usize, seq: &mut MtpSeq)
    -> Result<()> {
    use crate::shared::qwen::scheduler::DraftState;
    *drafter(engine)?.committed.borrow_mut().get_mut(slot(placement)?).context("Qwen4 DFlash2 state slot")? = frontier;
    seq.restored(frontier);
    Ok(())
}

fn chunk_ready(seq: &mut MtpSeq, start: usize, next: Option<u32>) {
    let block = &mut seq.block;
    if (!block.ready && block.valid_from > start) || start == 0 { block.valid_from = start; }
    block.ready = true;
    block.anchor = next;
}

/// After the prefill of `chunk` (tokens from position `start`), whose tail the
/// engine tapped into tap rows `0..`: commits that tail as context. A chunk an
/// eager append already committed row by row ([`score_rows`]) is left as it is.
pub(crate) fn prefill_chunk(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement, start: usize, chunk: &[u32],
    next: Option<u32>, seq: &mut MtpSeq) -> Result<()> {
    let draft = drafter(engine)?;
    let end = start + chunk.len();
    ensure!(!chunk.is_empty() && placement.len == end, "Qwen4 DFlash2 prefill differs from the committed target frontier");
    let slot = slot(placement)?;
    if draft.committed.borrow().get(slot).copied() != Some(end) || start == 0 {
        let rows = chunk.len().min(TAP_ROWS);
        draft.commit(slot, 0, end - rows, rows)?;
    }
    chunk_ready(seq, start, next);
    Ok(())
}

/// After a packed prefill: each drafting member's tail from its planned tap rows.
pub(crate) fn prefill_packed(engine: &Qwen4Engine<'_>,
    sequences: &mut [crate::shared::qwen::scheduler::PrefillSeq<'_, Qwen4Placement, MtpSeq>],
    segments: &[crate::shared::prefill_packing::Segment]) -> Result<()> {
    let draft = drafter(engine)?;
    for (s, segment) in sequences.iter_mut().zip(segments) {
        if !s.neural { continue; }
        draft.commit(slot(s.placement)?, segment.tap_offset, s.start + segment.rows - segment.tap_rows, segment.tap_rows)?;
        chunk_ready(s.draft, s.start, s.next);
    }
    Ok(())
}

/// After an eager non-speculative append (probe scoring, a decode-shaped cold
/// replay): every row of each `(slot, first position, rows)`, in step order.
pub(crate) fn score_rows(engine: &Qwen4Engine<'_>, appended: &[(usize, usize, usize)]) -> Result<()> {
    let draft = drafter(engine)?;
    let mut tap_row = 0;
    for &(slot, first, rows) in appended {
        draft.commit(slot, tap_row, first, rows)?;
        tap_row += rows;
    }
    Ok(())
}

/// One block per drafting sequence, through the target's embedding and head.
pub(crate) fn draft(engine: &Qwen4Engine<'_>, seqs: &mut [DraftSeq<'_>], timing: &mut DraftTiming)
    -> Result<Vec<Vec<u32>>> {
    let draft = drafter(engine)?;
    let Qwen4Head::Bf16(head) = &engine.weights.head else { anyhow::bail!("Qwen4 DFlash2 needs the BF16 target head") };
    let started = std::time::Instant::now();
    let mut output = vec![Vec::new(); seqs.len()];
    for s in seqs.iter_mut() { s.seq.block.scores.clear(); }
    let selected = seqs.iter().enumerate().filter(|(_, s)| s.depth > 0).map(|(index, s)| {
        ensure!(s.seq.block.ready && s.depth <= draft.drafts(), "Qwen4 DFlash2 continuation is cold or too deep");
        Ok((index, dflash::DraftSeq { slot: slot(s.placement)?,
            anchor: s.seq.block.anchor.context("Qwen4 DFlash2 anchor absent")?, position: s.placement.len,
            valid_from: s.seq.block.valid_from }))
    }).collect::<Result<Vec<_>>>()?;
    for batch in selected.chunks(draft.drafter.max_batch_sequences()) {
        let rows = batch.iter().map(|(_, seq)| *seq).collect::<Vec<_>>();
        let proposals = draft.drafter.draft_device(&rows, &engine.embedding, TargetHead::Bf16Buffer(&head.buffer))?;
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
pub(crate) fn accept(engine: &Qwen4Engine<'_>, verified: &mut [Verified<'_>], spec: bool) -> Result<()> {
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
}
