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
use crate::shared::speculation::dflash::{self, ContextRow, DflashConfig, DflashDrafter, RingSpan, TargetHead, TargetProjection,
    TAP_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use std::{ffi::c_void, path::Path};


pub struct Qwen4Dflash<'a> {
    drafter: DflashDrafter<'a>,
}

/// One sequence's tap-row span to commit into its drafter ring slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CommitSpan {
    slot: usize,
    tap_row: usize,
    first: usize,
    rows: usize,
}

/// The rows of `spans`, for one update of the drafter.
fn context_rows(spans: &[CommitSpan]) -> Result<Vec<ContextRow>> {
    for span in spans {
        ensure!(span.tap_row.checked_add(span.rows).is_some_and(|end| end <= TAP_ROWS),
            "Qwen4 DFlash2 tap rows beyond {TAP_ROWS}");
    }
    Ok(spans.iter().flat_map(|span| (0..span.rows).map(|r| ContextRow { tap_row: span.tap_row + r, slot: span.slot,
        position: span.first + r })).collect())
}

/// The drafter's own config against the target.
pub(super) fn check_config(config: &DflashConfig, hidden: usize, vocab: usize, layers: usize) -> Result<()> {
    cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::check_target(config, hidden, vocab, layers)
}

impl<'a> Qwen4Dflash<'a> {
    /// Loads `snapshot` on the engine's device and stream with one context ring
    /// per state slot; a draft step takes up to `sequences` blocks.
    pub(super) fn load(engine: &Qwen4Engine<'a>, snapshot: &Path, kv_cache: cuteafd_core::GqaPlaneKvLayout,
        parsed: &cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter, sequences: usize) -> Result<Self> {
        parsed.require_snapshot(snapshot)?;
        let config = parsed.config();
        check_config(config, engine.cfg.hidden, engine.cfg.vocab_size, engine.cfg.layers)?;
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
        Ok(Self { drafter })
    }

    pub(super) fn taps(&self, layer: usize) -> bool { self.drafter.tap_index(layer).is_some() }

    pub(super) fn tapped_layers(&self) -> impl Iterator<Item = usize> + '_ { self.drafter.cfg.taps.iter().copied() }

    /// Only the real step rows are consumed. A live graph can write up to its bucket
    /// width into the remaining tap scratch, which is never committed to the ring.
    pub(super) fn census_tap_rows(&self, rows: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        let cfg = &self.drafter.cfg;
        crate::shared::prefix::view(self.drafter.taps.buffer, 0, rows * cfg.taps.len() * cfg.hidden * 2)
    }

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

    /// The drafter whose rings a prefix mark can hold.
    pub(super) fn rings(&self) -> &DflashDrafter<'a> { &self.drafter }

    /// Slot `slot` belongs to another request now, which goes on at `frontier` without context.
    pub(super) fn reset(&self, slot: i32, frontier: usize) -> Result<()> {
        self.drafter.reset_context(usize::try_from(slot)?, frontier)
    }

    fn commit(&self, spans: &[CommitSpan]) -> Result<()> {
        let rows = context_rows(spans)?;
        if rows.is_empty() { return Ok(()); }
        self.drafter.update(&rows)
    }

    /// The first row that `slot`'s rings have of a sequence of `len` rows.
    fn context_start(&self, slot: usize, len: usize) -> Result<usize> {
        Ok(self.drafter.context_span(slot, len)?.context("Qwen4 DFlash2 is ready without its context")?.0)
    }
}

fn drafter<'e, 'a>(engine: &'e Qwen4Engine<'a>) -> Result<&'e Qwen4Dflash<'a>> {
    engine.dflash().context("Qwen4 DFlash2 drafter was not loaded")
}

fn slot(placement: &Qwen4Placement) -> Result<usize> {
    Ok(usize::try_from(placement.slot)?)
}

/// A request goes on at `frontier`: with the context that its snapshot kept, or without any. It drafts once a row of its
/// own has come in.
pub fn restore(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement, frontier: usize, seq: &mut MtpSeq)
    -> Result<()> {
    let draft = drafter(engine)?;
    let span = draft.drafter.context_span(slot(placement)?, frontier)?;
    if span.is_none() { draft.reset(placement.slot, frontier)?; }
    restore_block(seq, frontier, span);
    Ok(())
}

fn restore_block(seq: &mut MtpSeq, frontier: usize, span: RingSpan) {
    use crate::shared::qwen::scheduler::DraftState;
    seq.restored(frontier);
    // A snapshot never keeps a proposal.
    seq.block.anchor = None;
    seq.block.scores.clear();
    if let Some((first, _)) = span { seq.block.valid_from = first; }
}

/// A prefill has committed its tail; the rings start at `first`.
fn chunk_ready(seq: &mut MtpSeq, first: usize, next: Option<u32>) {
    let block = &mut seq.block;
    block.valid_from = first;
    block.ready = true;
    block.anchor = next;
}

/// Whether the rings have the rows from `first` on, so that a prefill does not commit them again: an eager append
/// committed them row by row ([`score_rows`]), and the tap rows only have its last piece (#788).
fn committed(span: RingSpan, first: usize) -> bool { span.is_some_and(|(start, _)| start <= first) }

/// After the prefill of `chunk` (tokens from position `start`), whose tail the
/// engine tapped into tap rows `0..`: commits that tail as context.
pub fn prefill_chunk(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement, start: usize, chunk: &[u32],
    next: Option<u32>, seq: &mut MtpSeq) -> Result<()> {
    let draft = drafter(engine)?;
    let end = start + chunk.len();
    ensure!(!chunk.is_empty() && placement.len == end, "Qwen4 DFlash2 prefill differs from the committed target frontier");
    let slot = slot(placement)?;
    let rows = chunk.len().min(TAP_ROWS);
    if !committed(draft.drafter.context_span(slot, end)?, end - rows) {
        draft.commit(&[CommitSpan { slot, tap_row: 0, first: end - rows, rows }])?;
    }
    chunk_ready(seq, draft.context_start(slot, end)?, next);
    Ok(())
}

/// After a packed prefill: each drafting member's tail from its planned tap rows.
pub fn prefill_packed(engine: &Qwen4Engine<'_>,
    sequences: &mut [crate::shared::qwen::scheduler::PrefillSeq<'_, Qwen4Placement, MtpSeq>],
    segments: &[crate::shared::prefill_packing::Segment]) -> Result<()> {
    let draft = drafter(engine)?;
    draft.commit(&packed_spans(sequences, segments)?)?;
    for s in sequences.iter_mut().filter(|s| s.neural) {
        let first = draft.context_start(slot(s.placement)?, s.placement.len)?;
        chunk_ready(s.draft, first, s.next);
    }
    Ok(())
}

fn packed_spans(sequences: &[crate::shared::qwen::scheduler::PrefillSeq<'_, Qwen4Placement, MtpSeq>],
    segments: &[crate::shared::prefill_packing::Segment]) -> Result<Vec<CommitSpan>> {
    sequences.iter().zip(segments).filter(|(s, _)| s.neural).map(|(s, segment)| Ok(CommitSpan { slot: slot(s.placement)?,
        tap_row: segment.tap_offset, first: s.start + segment.rows - segment.tap_rows, rows: segment.tap_rows })).collect()
}

/// After an eager non-speculative append (probe scoring, a decode-shaped cold
/// replay): every row of each `(slot, first position, rows)`, in step order.
pub fn score_rows(engine: &Qwen4Engine<'_>, appended: &[(usize, usize, usize)]) -> Result<()> {
    drafter(engine)?.commit(&appended_spans(appended))
}

fn appended_spans(appended: &[(usize, usize, usize)]) -> Vec<CommitSpan> {
    let mut tap_row = 0;
    appended.iter().map(|&(slot, first, rows)| {
        tap_row += rows;
        CommitSpan { slot, tap_row: tap_row - rows, first, rows }
    }).collect()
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
        Ok((index, dflash::DraftSeq { slot: slot(s.placement)?,
            anchor: s.seq.block.anchor.context("Qwen4 DFlash2 anchor absent")?, position: s.placement.len,
            valid_from: s.seq.block.valid_from }, s.depth))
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
    draft.commit(&kept_spans(verified)?)?;
    for v in verified.iter_mut() {
        let Some((_, after)) = v.neural_kept() else { continue };
        let first = draft.context_start(slot(v.placement)?, v.placement.len)?;
        chunk_ready(v.seq, first, Some(after));
    }
    Ok(())
}

/// The kept rows of the sequences that draft.
fn kept_spans(verified: &[Verified<'_>]) -> Result<Vec<CommitSpan>> {
    verified.iter().filter_map(|v| v.neural_kept().map(|(kept, _)| Ok(CommitSpan { slot: slot(v.placement)?,
        tap_row: v.first_row, first: v.start, rows: kept }))).collect()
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
    fn a_restored_request_drafts_with_its_snapshots_context_after_its_first_own_row() {
        use crate::shared::qwen::scheduler::DraftState;
        let mut seq = MtpSeq::default();
        (seq.block.ready, seq.block.anchor) = (true, Some(7));
        seq.block.scores.push(0.5);
        restore_block(&mut seq, 2064, Some((2040, 2064)));
        assert_eq!((seq.block.valid_from, seq.block.ready, seq.block.anchor), (2040, false, None));
        assert!(seq.block.scores.is_empty());
        DraftState::close(&mut seq, 9);
        assert_eq!((seq.block.anchor, seq.pending_rows()), (Some(9), 0));
        // Without any the context starts where the request goes on.
        restore_block(&mut seq, 2066, None);
        assert_eq!(seq.block.valid_from, 2066);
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
        // Fresh prompt in two chunks: the anchor is the first sampled token.
        chunk_ready(&mut seq, 0, Some(7));
        chunk_ready(&mut seq, 0, None);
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
    }

    #[test]
    fn a_prefill_leaves_rows_alone_that_an_eager_append_committed() {
        // 0..64 and 64..80 came in as pieces: the tap rows only have the last one.
        assert!(committed(Some((0, 80)), 0));
        assert!(!committed(None, 0) && !committed(Some((64, 80)), 0));
        // After a restore at 50 with and without the snapshot's rings.
        assert!(committed(Some((0, 100)), 50) && committed(Some((50, 100)), 50));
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

    fn placement(slot: i32, len: usize) -> Qwen4Placement {
        let mut placement = Qwen4Placement::new(vec![slot as u32], slot, cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()));
        (placement.len, placement.state_len) = (len, len);
        placement
    }

    fn rows(spans: &[CommitSpan]) -> Vec<(usize, usize, usize)> {
        context_rows(spans).unwrap().iter().map(|row| (row.tap_row, row.slot, row.position)).collect()
    }

    #[test]
    fn a_verify_commits_the_kept_rows_of_drafting_sequences_at_their_tap_rows() -> Result<()> {
        let mut places = [placement(0, 22), placement(1, 40), placement(2, 62), placement(3, 81)];
        let mut seqs: [MtpSeq; 4] = Default::default();
        // Two of four rows kept, a cancelled one, one that does not draft, one of four kept.
        let cases: [(usize, &[u32], usize, Option<(usize, u32)>, bool); 4] = [(20, &[1, 2, 3, 4], 0, Some((2, 91)), true),
            (40, &[5, 6, 7], 4, None, true), (60, &[8, 9], 7, Some((2, 92)), false), (80, &[10, 11, 12, 13], 9, Some((1, 93)), true)];
        let verified = places.iter_mut().zip(&mut seqs).zip(cases).map(|((placement, seq), (start, rows, first_row, kept, neural))|
            Verified { placement, seq, start, history: cuteafd_loader_qwen4::families::qwen4::NgramHistory(Vec::new()), rows,
                first_row, kept, finished: false, neural }).collect::<Vec<_>>();
        assert_eq!(rows(&kept_spans(&verified)?), [(0, 0, 20), (1, 0, 21), (9, 3, 80)]);
        Ok(())
    }

    #[test]
    fn packed_prefills_and_eager_appends_commit_each_sequence_at_its_tap_rows() -> Result<()> {
        use crate::shared::{prefill_packing::Segment, qwen::scheduler::PrefillSeq};
        let mut places = [placement(0, 3), placement(1, 54), placement(2, 105)];
        let mut seqs: [MtpSeq; 3] = Default::default();
        let segments = [Segment { first: 0, rows: 3, start: 0, tap_offset: 0, tap_rows: 2 },
            Segment { first: 3, rows: 4, start: 50, tap_offset: 2, tap_rows: 0 },
            Segment { first: 7, rows: 5, start: 100, tap_offset: 6, tap_rows: 3 }];
        let tokens = [1u32; 5];
        let packed = places.iter_mut().zip(&mut seqs).zip(&segments).enumerate().map(|(i, ((placement, draft), segment))|
            PrefillSeq { placement, tokens: &tokens[..segment.rows], start: segment.start, next: None, draft, neural: i != 1 })
            .collect::<Vec<_>>();
        assert_eq!(rows(&packed_spans(&packed, &segments)?), [(0, 0, 1), (1, 0, 2), (6, 2, 102), (7, 2, 103), (8, 2, 104)]);
        assert_eq!(rows(&appended_spans(&[(0, 3, 2), (0, 5, 1), (2, 105, 2)])),
            [(0, 0, 3), (1, 0, 4), (2, 0, 5), (3, 2, 105), (4, 2, 106)]);
        assert!(context_rows(&[CommitSpan { slot: 0, tap_row: TAP_ROWS - 1, first: 0, rows: 2 }]).is_err());
        Ok(())
    }
}
