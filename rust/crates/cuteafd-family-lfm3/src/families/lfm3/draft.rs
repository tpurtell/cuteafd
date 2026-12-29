//! The DFlash2 drafter beside the target on the one card, and what a decode step needs to take rows back.
//!
//! - Executor: the shared `DflashDrafter` on the target's own stream, so taps, context updates, drafts and target
//!   steps are ordered without events. It gathers its block's input rows from the target's embedding table and
//!   projects through the same table, the tied head; neither is copied.
//! - Taps: after each tapped layer the residual rows go to the drafter's tap rows. A decode step taps every row of
//!   its bucket at its own index; a prefill call keeps its last `TAP_ROWS` rows.
//! - Convolution state: with a drafter every decode step runs the recording convolution. It leaves the histories
//!   alone and keeps each row's gated input in a replay record. A plain step commits all of its rows before it
//!   returns; a speculative one commits what `accept` keeps. The rest of the target's state needs nothing: rejected
//!   attention rows lie past the frontier and the next step writes over them.
use super::{prefix::Placement, programs::{SpecPrograms, Twin}};
use crate::shared::{
    draft::{glm_drafter::GlmDrafter, state::DraftState},
    memory::{device::{Allocation, Stream}, weight_arena::DeviceWeightArena},
    prefix::view,
    qwen::scheduler,
    speculation::dflash::{self, ContextRow, DflashDrafter, Draft, TargetHead, TargetProjection, TAP_ROWS},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{ArenaTag, Tag};
use cuteafd_ffi::{programs::{Programs, Scalar}, CuteafdDeviceBuffer as B};
use cuteafd_loader_lfm3::families::lfm3::draft::{self as plan, Drafter};
use std::{cell::{Cell, RefCell}, ops::Range, rc::Rc};

/// Rows of a unit's `hidden` that go to the drafter's tap rows `to..`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapSpan {
    pub first: usize,
    pub rows: usize,
    pub to: usize,
}

/// What a prefill call of `call` rows taps from its unit of rows `unit`: the part within the call's last `TAP_ROWS`
/// rows, at its place among them. After the call's last unit the tap rows hold that tail in order.
pub fn prefill_tap(call: usize, unit: Range<usize>) -> Option<TapSpan> {
    let window = call.saturating_sub(TAP_ROWS);
    let from = unit.start.max(window);
    (from < unit.end && unit.end <= call).then(|| TapSpan { first: from - unit.start, rows: unit.end - from, to: from - window })
}

/// One sequence's rows of a recorded step: its convolution slot, its first step row and how many follow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Recorded {
    pub slot: usize,
    pub first: usize,
    pub rows: usize,
}

/// The segments a step of `step_rows` rows recorded, checked: each sequence once, in step order, within the step.
pub fn recorded(members: impl IntoIterator<Item = (usize, usize)>, step_rows: usize, slots: usize) -> Result<Vec<Recorded>> {
    let mut out: Vec<Recorded> = Vec::new();
    let mut first = 0usize;
    for (slot, rows) in members {
        ensure!(rows > 0 && slot < slots && out.iter().all(|seen| seen.slot != slot),
            "LFM3 step records slot {slot} twice, outside its {slots} slots, or with no rows");
        out.push(Recorded { slot, first, rows });
        first += rows;
    }
    ensure!(first <= step_rows, "LFM3 step records {first} rows of {step_rows}");
    Ok(out)
}

/// The sequences of a step by its tables: a row's conv slot (negative: padding) and the first row of its sequence.
pub fn step_members(state_slots: &[i32], first: &[i32]) -> Result<Vec<(usize, usize)>> {
    ensure!(state_slots.len() == first.len(), "LFM3 step tables differ in rows");
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut open = None;
    for (row, (&slot, &start)) in state_slots.iter().zip(first).enumerate() {
        if slot < 0 { open = None; continue; }
        if open == Some((slot, start)) {
            out.last_mut().context("LFM3 step member")?.1 += 1;
        } else {
            ensure!(start as usize == row, "LFM3 sequence of slot {slot} starts at row {row}, not at {start}");
            out.push((slot as usize, 1));
            open = Some((slot, start));
        }
    }
    Ok(out)
}

/// The commit program's table `[3, sequences]` (slot, first step row, rows kept) for the sequences that keep rows of
/// the step `recorded`. A destination slot has one segment in a commit, and that segment is one the step recorded:
/// the same first row, and no more rows than it ran. Anything else would shift another request's rows, or rows of an
/// older step, into a history.
pub fn commit_table(recorded: &[Recorded], kept: &[Recorded]) -> Result<Vec<i32>> {
    for (index, keep) in kept.iter().enumerate() {
        ensure!(kept[..index].iter().all(|other| other.slot != keep.slot),
            "LFM3 conv commit names slot {} twice", keep.slot);
        let ran = recorded.iter().find(|ran| ran.slot == keep.slot)
            .with_context(|| format!("LFM3 conv commit for slot {}, which the step did not record", keep.slot))?;
        ensure!(keep.first == ran.first && keep.rows > 0 && keep.rows <= ran.rows,
            "LFM3 conv commit keeps rows {}..{} of slot {}, and the step recorded {}..{}",
            keep.first, keep.first + keep.rows, keep.slot, ran.first, ran.first + ran.rows);
    }
    let column = |value: fn(&Recorded) -> usize| kept.iter().map(move |keep| i32::try_from(value(keep)));
    column(|keep| keep.slot).chain(column(|keep| keep.first)).chain(column(|keep| keep.rows))
        .collect::<std::result::Result<Vec<_>, _>>().context("LFM3 conv commit table")
}

/// The segments of the last recorded step that no commit has taken yet.
#[derive(Default)]
pub struct Pending(RefCell<Vec<Recorded>>);

impl Pending {
    /// A new step starts: what an unaccepted one left is gone.
    pub fn clear(&self) { self.0.borrow_mut().clear(); }
    pub fn set(&self, step: Vec<Recorded>) { *self.0.borrow_mut() = step; }
    /// A cancelled request's rows can no longer be committed.
    pub fn cancel(&self, slot: usize) { self.0.borrow_mut().retain(|ran| ran.slot != slot); }
    /// Ends the step: the checked table of `kept` (`None`: every row still recorded) and its sequence count. A step
    /// commits once; after it nothing is recorded.
    pub fn take(&self, kept: Option<&[Recorded]>) -> Result<(Vec<i32>, usize)> {
        let pending = std::mem::take(&mut *self.0.borrow_mut());
        let kept = kept.unwrap_or(&pending);
        Ok((commit_table(&pending, kept)?, kept.len()))
    }
}

/// What `accept` does with a verified step, apart from the launches: the rows each sequence keeps of the record
/// (when the step left its rows uncommitted), the kept rows that become drafter context, and each request's
/// continuation. `positions` ends the drafter's range: rows from there on are no context, and nothing drafts there.
pub struct Accepted {
    pub commits: Vec<Recorded>,
    pub context: Vec<ContextRow>,
}

pub fn accept(verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>], uncommitted: bool, positions: usize)
    -> Result<Accepted> {
    let mut out = Accepted { commits: Vec::new(), context: Vec::new() };
    for sequence in verified.iter() {
        ensure!(sequence.kept.is_none_or(|(keep, _)| keep > 0 && keep <= sequence.rows.len()),
            "LFM3 accept keeps {:?} of {} rows", sequence.kept, sequence.rows.len());
    }
    for sequence in verified.iter_mut() {
        // The target stands where the kept rows end; a request that keeps none is where it started.
        sequence.placement.len = sequence.start + sequence.kept.map_or(0, |(keep, _)| keep);
        let Some((keep, _)) = sequence.kept else { continue };
        if uncommitted {
            out.commits.push(Recorded { slot: sequence.placement.slot, first: sequence.first_row, rows: keep });
        }
        if sequence.neural {
            ensure!(sequence.first_row + keep <= TAP_ROWS, "LFM3 drafter tap rows beyond {TAP_ROWS}");
            out.context.extend((0..keep).filter(|r| sequence.start + r < positions).map(|r| ContextRow {
                tap_row: sequence.first_row + r, slot: sequence.placement.slot, position: sequence.start + r }));
        }
    }
    Ok(out)
}

/// The context rows of a prefill call of `rows` rows from `start`, after its units tapped ([`prefill_tap`]): its
/// last `TAP_ROWS` rows, those below `positions`.
pub fn prefill_context(slot: usize, start: usize, rows: usize, positions: usize) -> Vec<ContextRow> {
    let kept = rows.min(TAP_ROWS);
    let first = start + rows - kept;
    (0..kept).filter(|r| first + r < positions).map(|r| ContextRow { tap_row: r, slot, position: first + r }).collect()
}

/// The context rows of a packed prefill by its tap plan: per member (drafting, slot, segment).
pub fn packed_context(members: impl IntoIterator<Item = (bool, usize, crate::shared::prefill_packing::Segment)>,
    positions: usize) -> Vec<ContextRow> {
    members.into_iter().filter(|(neural, ..)| *neural).flat_map(|(_, slot, segment)| {
        let first = segment.start + segment.rows - segment.tap_rows;
        (0..segment.tap_rows).filter(move |r| first + r < positions)
            .map(move |r| ContextRow { tap_row: segment.tap_offset + r, slot, position: first + r })
    }).collect()
}

/// A request goes on at `frontier` with the rows of `kept` in its rings, or with none. The proposal of whoever wrote its
/// snapshot is not part of it.
pub fn restored(seq: &mut DraftState, frontier: usize, kept: dflash::RingSpan) {
    use scheduler::DraftState as _;
    seq.restored(frontier);
    if let Some((first, _)) = kept { seq.valid_from = first; }
}

/// After the launches of [`accept`] succeeded: every drafting request that kept rows continues from its next token.
pub fn continue_drafts(verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>]) {
    for sequence in verified.iter_mut() {
        if let Some((_, after)) = sequence.neural_kept() {
            (sequence.seq.ready, sequence.seq.anchor) = (true, Some(after));
        }
    }
}

/// Whether a whole block is left behind `placement` before the drafter's last position.
pub fn has_block(placement: &Placement, block: usize, positions: usize) -> bool {
    plan::drafts_at(placement.len, block, positions) > 0
}

/// The sequences of a draft round that get a block, by their place: asked for a draft, with a context, and with a
/// block ([`has_block`]).
pub fn drafting(sequences: &[scheduler::DraftSeq<'_, Placement, DraftState>], block: usize, positions: usize)
    -> Result<Vec<(usize, dflash::DraftSeq, usize)>> {
    sequences.iter().enumerate()
        .filter(|(_, seq)| seq.depth > 0 && has_block(seq.placement, block, positions))
        .map(|(index, seq)| {
            ensure!(seq.seq.ready && seq.depth < block, "LFM3 draft continuation is cold or deeper than its block");
            Ok((index, dflash::DraftSeq { slot: seq.placement.slot, anchor: seq.seq.anchor.context("LFM3 draft anchor absent")?,
                position: seq.placement.len, valid_from: seq.seq.valid_from }, seq.depth))
        }).collect()
}

/// The drafter and the recording convolution of the card.
pub struct Speculation<'a> {
    /// Shared with the prefix cache, which copies its rings ([`super::prefix::Prefix`]).
    pub drafter: Rc<GlmDrafter<'a>>,
    pub programs: SpecPrograms<Twin<'a>>,
    /// `[conv layers][rows][2048]` BF16.
    replay: Allocation<'a>,
    /// The commit table, `[3][slots]` i32.
    table: Allocation<'a>,
    /// A layer's place among the conv layers.
    conv: Vec<Option<usize>>,
    rows: usize,
    slots: usize,
    pub positions: usize,
    /// Set while a decode step runs: its convolutions record.
    recording: Cell<bool>,
    taps: RefCell<Vec<TapSpan>>,
    pending: Pending,
}

const ROW: usize = 4096;

impl<'a> Speculation<'a> {
    /// Loads the admitted drafter on `stream` and binds the recording pair. `conv`: which target layers convolve.
    /// `embed`: the target's BF16 table, whose pad row masks the block.
    #[allow(clippy::too_many_arguments)]
    pub fn load(programs: &'a Programs<'a>, stream: &Stream<'a>, admitted: &Drafter, embed: B, conv: &[bool],
        rows: usize, slots: usize, live: bool) -> Result<Self> {
        let device = stream.device;
        let library = device.library;
        let config = &admitted.config;
        ensure!(embed.device_id == device.id && embed.bytes == config.vocab * config.hidden * 2 && config.hidden * 2 == ROW,
            "the LFM3 drafter shares a BF16 table of {} x {} on its card", config.vocab, config.hidden);
        ensure!(admitted.capacity.context_slots == slots, "the drafter keeps {} contexts for {slots} slots",
            admitted.capacity.context_slots);
        let fp8_rows = crate::shared::fp8_linear::Fp8Rows::Wide;
        ensure!(fp8_rows.code() == i32::from(plan::FP8_ROWS),
            "the plan sized the LFM3 drafter's FP8 scratch for another mode than {fp8_rows:?}");
        let pair = SpecPrograms::load(programs, rows)?;
        if live { pair.bind_live(programs)?; }
        let file = if crate::shared::experts::rtx::dense::is_recording() { Vec::new() } else {
            dflash::prefetch(&admitted.snapshot).join().map_err(|_| anyhow::anyhow!("reading the LFM3 drafter panicked"))??
        };
        let layers = conv.iter().filter(|&&is| is).count();
        let replay_bytes = layers * rows * ROW;
        ensure!(layers > 0, "an LFM3 target without conv layers records nothing");
        stream.drain()?;
        device.run(|| {
            let mut mask = vec![0u8; ROW];
            library.copy_d2h_quiescent(&mut mask, view(embed, config.mask_token as usize * ROW, ROW)?)?;
            let arena = DeviceWeightArena::new(device,
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(plan::ARENA, admitted.weights.clone())?,
                ArenaTag::drafter_weights("lfm3/draft"))?;
            let drafter = DflashDrafter::load_with_config(library, programs, TargetProjection::Bf16, &admitted.snapshot, config,
                file, stream.raw, admitted.capacity.context_slots, admitted.capacity.max_batch_sequences, mask, false,
                admitted.representation, crate::shared::fp8_linear::Fp8Scales::Amax, fp8_rows,
                admitted.kv_cache, |id, name, bytes| {
                    ensure!(id == device.id, "the drafter's weights belong on device {}, not on {id}", device.id);
                    arena.view(name, bytes)
                })?;
            if !crate::shared::experts::rtx::dense::is_recording() { drafter.prepare_workspace()?; }
            let replay = Allocation::new(device, replay_bytes, Tag::workspace("lfm3/conv-replay"))?;
            let table = Allocation::new(device, plan::conv_commit_bytes(slots), Tag::workspace("lfm3/conv-commit"))?;
            // SAFETY: the table and this stream outlive every ordered upload; the reservation only allocates pinned staging.
            unsafe { library.reserve_h2d_ordered(table.buffer, stream.raw)? };
            let mut ordinal = 0;
            let conv = conv.iter().map(|&is| is.then(|| { ordinal += 1; ordinal - 1 })).collect();
            Ok(Self { drafter: Rc::new(GlmDrafter::Local(drafter)), programs: pair, replay, table, conv, rows, slots,
                positions: admitted.positions, recording: Cell::new(false), taps: RefCell::new(Vec::new()),
                pending: Pending::default() })
        })
    }

    /// The replay record and the commit table, under the names the plan counts them by.
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.replay.inventory(inventory, "lfm3.r0.conv-replay")?;
        self.table.inventory(inventory, "lfm3.r0.conv-commit")
    }

    /// What the drafter itself allocated, as the plan names it.
    pub fn receipts(&self, devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>)
        -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
        self.drafter.allocation_receipts(devices, "lfm3.draft")
    }

    /// Whether the unit that runs now records its convolutions.
    pub fn recording(&self) -> bool { self.recording.get() }

    /// The replay rows of conv layer `layer` for a step of `rows` rows.
    pub fn replay(&self, layer: usize, rows: usize) -> Result<B> {
        let ordinal = self.conv.get(layer).copied().flatten().with_context(|| format!("LFM3 layer {layer} does not convolve"))?;
        ensure!(rows > 0 && rows <= self.rows, "LFM3 step of {rows} rows beyond the replay record of {}", self.rows);
        view(self.replay.buffer, ordinal * self.rows * ROW, rows * ROW)
    }

    /// Runs `unit` with its taps set, recording its convolutions if it is a decode step. Nothing stays set after it.
    pub fn during<T>(&self, record: bool, taps: Vec<TapSpan>, unit: impl FnOnce() -> Result<T>) -> Result<T> {
        ensure!(!self.recording.get() && self.taps.borrow().is_empty(), "LFM3 units with taps do not nest");
        ensure!(taps.iter().all(|span| span.to + span.rows <= TAP_ROWS), "LFM3 taps beyond {TAP_ROWS} rows");
        if record { self.pending.clear(); }
        self.recording.set(record);
        *self.taps.borrow_mut() = taps;
        let result = unit();
        self.recording.set(false);
        self.taps.borrow_mut().clear();
        result
    }

    /// After the residual stream `hidden` holds the output of `layer`: its rows to the drafter, if it reads that layer.
    pub fn tap(&self, layer: usize, hidden: B) -> Result<()> {
        for span in self.taps.borrow().iter() {
            ensure!((span.first + span.rows) * ROW <= hidden.bytes, "LFM3 tap rows beyond the unit");
            self.drafter.tap_at(layer, hidden.ptr.cast_const(), span.first, span.rows, span.to)?;
        }
        Ok(())
    }

    /// The step that just ran recorded these segments; they wait for [`Self::commit`].
    pub fn record(&self, members: impl IntoIterator<Item = (usize, usize)>, step_rows: usize) -> Result<()> {
        self.pending.set(recorded(members, step_rows, self.slots)?);
        Ok(())
    }

    /// Shifts the rows `kept` names from the record into their histories, `history(layer)` being the conv state of a
    /// layer, and forgets the step. `kept: None` keeps every recorded row.
    pub fn commit(&self, stream: &Stream<'a>, kept: Option<&[Recorded]>, history: impl Fn(usize) -> Result<B>) -> Result<()> {
        let (table, sequences) = self.pending.take(kept)?;
        if sequences == 0 { return Ok(()); }
        let bytes: Vec<u8> = table.iter().flat_map(|n| n.to_le_bytes()).collect();
        let scalars = [Scalar::I32(i32::try_from(sequences)?), Scalar::I64(7 * (ROW / 2) as i64)];
        stream.device.run(|| {
            // SAFETY: the table was reserved on this stream at load; the upload precedes the launches that read it.
            unsafe { stream.device.library.copy_h2d_reserved(self.table.buffer, &bytes, stream.raw)? };
            for (layer, ordinal) in self.conv.iter().enumerate() {
                let Some(ordinal) = ordinal else { continue };
                let replay = view(self.replay.buffer, ordinal * self.rows * ROW, self.rows * ROW)?;
                let pointers = [history(layer)?.ptr, replay.ptr, self.table.buffer.ptr];
                // SAFETY: the history is this rank's retained conv state, the record and the table are owned here, and
                // the table names only slots and rows the step recorded (`commit_table`).
                unsafe { self.programs.commit.exact.launch(&pointers, &scalars, stream.raw)? };
            }
            Ok(())
        })
    }

    /// Drops what a cancelled request left of the last step.
    pub fn cancel(&self, slot: usize) { self.pending.cancel(slot); }

    /// The committed rows `rows` become context.
    pub fn update(&self, rows: &[ContextRow]) -> Result<()> {
        if rows.is_empty() { return Ok(()); }
        self.drafter.update(rows)
    }

    pub fn block(&self) -> usize { self.drafter.cfg.block }

    /// A block for each of `sequences`, cut to its depth, from the target's table `embed` as input rows and head.
    pub fn draft(&self, sequences: &[dflash::DraftSeq], depths: &[usize], embed: B) -> Result<Vec<Draft>> {
        self.drafter.draft_raw_table_depths(sequences, depths, embed, TargetHead::Bf16Buffer(&embed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ran(slot: usize, first: usize, rows: usize) -> Recorded { Recorded { slot, first, rows } }

    #[test]
    fn a_prefill_call_taps_its_last_rows_in_order_across_units() {
        // One unit shorter than the tap rows: all of it, from the start.
        assert_eq!(prefill_tap(700, 0..700), Some(TapSpan { first: 0, rows: 700, to: 0 }));
        // 5,000 rows in units of 4,096 and 904: the last 2,048 rows are 1,144 of the first and all of the second.
        assert_eq!(prefill_tap(5000, 0..4096), Some(TapSpan { first: 2952, rows: 1144, to: 0 }));
        assert_eq!(prefill_tap(5000, 4096..5000), Some(TapSpan { first: 0, rows: 904, to: 1144 }));
        // A unit wholly before the tail taps nothing.
        assert_eq!(prefill_tap(9000, 0..4096), None);
        assert_eq!(prefill_tap(9000, 4096..8192), Some(TapSpan { first: 2856, rows: 1240, to: 0 }));
        assert_eq!(prefill_tap(9000, 8192..9000), Some(TapSpan { first: 0, rows: 808, to: 1240 }));
        for call in [1, 2047, 2048, 2049, 4096, 9000] {
            let spans: Vec<_> = (0..call).step_by(4096).filter_map(|at| prefill_tap(call, at..(at + 4096).min(call))).collect();
            assert_eq!(spans.iter().map(|span| span.rows).sum::<usize>(), call.min(TAP_ROWS), "{call}");
            assert!(spans.windows(2).all(|pair| pair[0].to + pair[0].rows == pair[1].to) && spans[0].to == 0);
        }
    }

    #[test]
    fn prefill_context_is_the_tapped_tail_below_the_last_position() {
        use crate::shared::prefill_packing::Segment;
        assert_eq!(prefill_context(4, 10, 3, 128_000), [10, 11, 12].map(|position| ContextRow { tap_row: position - 10, slot: 4, position }));
        // 5,000 rows from 100: rows 3,052..5,100 at tap rows 0..2,048, as `prefill_tap` laid them.
        let rows = prefill_context(1, 100, 5000, 128_000);
        assert_eq!((rows.len(), rows[0], rows[2047]), (2048, ContextRow { tap_row: 0, slot: 1, position: 3052 },
            ContextRow { tap_row: 2047, slot: 1, position: 5099 }));
        // A call across the last position: only the rows below it.
        let rows = prefill_context(1, 127_000, 2000, 128_000);
        assert_eq!((rows.len(), rows[0].tap_row, rows.last().unwrap().position), (1000, 0, 127_999));
        assert!(prefill_context(1, 128_000, 50, 128_000).is_empty());
        // Packed: members one after another; a member that does not draft leaves its tap rows unused.
        let plan = [Segment { first: 0, rows: 3, start: 0, tap_offset: 0, tap_rows: 3 },
            Segment { first: 3, rows: 4, start: 50, tap_offset: 3, tap_rows: 4 },
            Segment { first: 7, rows: 2, start: 127_999, tap_offset: 7, tap_rows: 2 }];
        let rows = packed_context([(true, 5, plan[0]), (false, 6, plan[1]), (true, 7, plan[2])], 128_000);
        assert_eq!(rows, [ContextRow { tap_row: 0, slot: 5, position: 0 }, ContextRow { tap_row: 1, slot: 5, position: 1 },
            ContextRow { tap_row: 2, slot: 5, position: 2 }, ContextRow { tap_row: 7, slot: 7, position: 127_999 }]);
    }

    #[test]
    fn a_step_records_each_sequence_once_in_step_order() -> Result<()> {
        assert_eq!(recorded([(3, 16), (9, 16), (5, 1)], 64, 12)?, [ran(3, 0, 16), ran(9, 16, 16), ran(5, 32, 1)]);
        assert!(recorded([(3, 16), (3, 1)], 64, 12).is_err(), "one slot twice");
        assert!(recorded([(12, 1)], 64, 12).is_err(), "a slot outside the cache");
        assert!(recorded([(1, 0)], 64, 12).is_err(), "no rows");
        assert!(recorded([(1, 40), (2, 40)], 64, 12).is_err(), "more rows than the step");
        Ok(())
    }

    #[test]
    fn a_steps_sequences_are_read_from_its_tables() -> Result<()> {
        // Three sequences of 16, 16 and 1 rows in a 64-row bucket; the padding has no slot.
        let mut slots = [vec![3; 16], vec![9; 16], vec![5], vec![-1; 31]].concat();
        let mut first = [vec![0; 16], vec![16; 16], vec![32], (33..64).collect()].concat();
        assert_eq!(step_members(&slots, &first)?, [(3, 16), (9, 16), (5, 1)]);
        assert_eq!(recorded(step_members(&slots, &first)?, 64, 12)?, [ran(3, 0, 16), ran(9, 16, 16), ran(5, 32, 1)]);
        // One row per sequence, as without drafts.
        assert_eq!(step_members(&[4, 2, -1, -1], &[0, 1, 2, 3])?, [(4, 1), (2, 1)]);
        first[16] = 15;
        assert!(step_members(&slots, &first).is_err(), "a sequence that does not start at its first row");
        slots.pop();
        assert!(step_members(&slots, &first).is_err());
        Ok(())
    }

    #[test]
    fn a_commit_names_one_recorded_segment_per_slot_and_stays_within_it() -> Result<()> {
        let step = [ran(3, 0, 16), ran(9, 16, 16), ran(5, 32, 1)];
        // Every kept count of a 16-row segment, beside segments that keep other counts.
        for keep in 1..=16 {
            let kept = [ran(3, 0, keep), ran(9, 16, 17 - keep), ran(5, 32, 1)];
            assert_eq!(commit_table(&step, &kept)?, [3, 9, 5, 0, 16, 32, keep as i32, 17 - keep as i32, 1]);
        }
        // A sequence that keeps nothing is left out; so may all be.
        assert_eq!(commit_table(&step, &[ran(9, 16, 4)])?, [9, 16, 4]);
        assert!(commit_table(&step, &[])?.is_empty());
        let refused = |kept: &[Recorded]| commit_table(&step, kept).unwrap_err().to_string();
        assert!(refused(&[ran(3, 0, 2), ran(3, 0, 2)]).contains("slot 3 twice"));
        assert!(refused(&[ran(3, 0, 2), ran(9, 16, 2), ran(3, 0, 1)]).contains("slot 3 twice"));
        assert!(refused(&[ran(4, 0, 1)]).contains("did not record"));
        assert!(refused(&[ran(3, 0, 17)]).contains("recorded 0..16"), "more rows than the segment ran");
        assert!(refused(&[ran(5, 32, 2)]).contains("recorded 32..33"));
        assert!(refused(&[ran(9, 0, 4)]).contains("recorded 16..32"), "another segment's first row");
        assert!(refused(&[ran(9, 17, 4)]).contains("recorded 16..32"), "a first row inside the segment");
        assert!(refused(&[ran(3, 0, 0)]).contains("slot 3"), "an empty keep is left out, not named");
        // Nothing recorded, so nothing commits: a second accept of one step, or an accept after a cancel.
        assert!(commit_table(&[], &[ran(3, 0, 1)]).is_err());
        Ok(())
    }

    #[test]
    fn a_step_commits_once_and_a_cancelled_request_commits_nothing() -> Result<()> {
        let step = || recorded([(3, 16), (9, 16), (5, 1)], 64, 12);
        let pending = Pending::default();
        // A plain step keeps all its rows.
        pending.set(step()?);
        assert_eq!(pending.take(None)?, (vec![3, 9, 5, 0, 16, 32, 16, 16, 1], 3));
        // Nothing is left: a second accept of the same step is refused, a second plain commit is empty.
        assert!(pending.take(Some(&[ran(3, 0, 1)])).is_err());
        assert_eq!(pending.take(None)?, (vec![], 0));
        // A request cancelled between its step and the accept: the others commit, and its rows cannot.
        pending.set(step()?);
        pending.cancel(9);
        assert_eq!(pending.take(Some(&[ran(3, 0, 4), ran(5, 32, 1)]))?, (vec![3, 5, 0, 32, 4, 1], 2));
        pending.set(step()?);
        pending.cancel(9);
        assert!(pending.take(Some(&[ran(3, 0, 4), ran(9, 16, 2)])).unwrap_err().to_string().contains("did not record"));
        // A failed commit leaves nothing behind for the next step, and a new step forgets an unaccepted one.
        assert_eq!(pending.take(None)?, (vec![], 0));
        pending.set(step()?);
        pending.clear();
        assert!(pending.take(Some(&[ran(3, 0, 1)])).is_err());
        Ok(())
    }

    fn placement(slot: usize, len: usize) -> Placement { Placement { pages: Vec::new(), slot, len } }

    /// A verified round: per sequence (slot, start, rows verified, rows kept or none, drafting).
    fn round<T>(members: &[(usize, usize, usize, Option<usize>, bool)], uncommitted: bool, positions: usize,
        check: impl FnOnce(Result<Accepted>, &[DraftState]) -> T) -> T {
        let rows: Vec<Vec<u32>> = members.iter().map(|&(_, start, rows, ..)| (0..rows as u32).map(|r| start as u32 + r).collect()).collect();
        // The scheduler leaves each request at the last row it read.
        let mut placements: Vec<Placement> = members.iter().map(|&(slot, start, rows, ..)| placement(slot, start + rows)).collect();
        let mut states: Vec<DraftState> = members.iter().map(|_| DraftState::default()).collect();
        let mut first_row = 0;
        let mut verified: Vec<_> = placements.iter_mut().zip(states.iter_mut()).zip(&rows).zip(members)
            .map(|(((placement, seq), rows), &(_, start, _, kept, neural))| {
                let row = first_row;
                first_row += rows.len();
                scheduler::Verified { placement, seq, start, history: (), rows: rows.as_slice(), first_row: row,
                    kept: kept.map(|keep| (keep, 700 + keep as u32)), finished: kept.is_none(), neural }
            }).collect();
        let accepted = accept(&mut verified, uncommitted, positions);
        if accepted.is_ok() { continue_drafts(&mut verified); }
        drop(verified);
        if accepted.is_ok() {
            for (placement, &(_, start, _, kept, _)) in placements.iter().zip(members) {
                assert_eq!(placement.len, start + kept.unwrap_or(0), "the target stands where its kept rows end");
            }
        }
        check(accepted, &states)
    }

    #[test]
    fn every_accept_length_commits_its_rows_and_feeds_the_drafter() {
        for accepted_drafts in 0..=15usize {
            // Three requests at once: this one, one that keeps another length, one that verified its anchor alone.
            let other = 15 - accepted_drafts;
            let members = [(2, 100, 16, Some(accepted_drafts + 1), true), (7, 4000, 16, Some(other + 1), true),
                (4, 9, 1, Some(1), true)];
            round(&members, true, 128_000, |accepted, states| {
                let accepted = accepted.unwrap();
                assert_eq!(accepted.commits, [ran(2, 0, accepted_drafts + 1), ran(7, 16, other + 1), ran(4, 32, 1)]);
                commit_table(&recorded([(2, 16), (7, 16), (4, 1)], 64, 8).unwrap(), &accepted.commits).unwrap();
                let expected: Vec<ContextRow> = (0..=accepted_drafts).map(|r| ContextRow { tap_row: r, slot: 2, position: 100 + r })
                    .chain((0..=other).map(|r| ContextRow { tap_row: 16 + r, slot: 7, position: 4000 + r }))
                    .chain([ContextRow { tap_row: 32, slot: 4, position: 9 }]).collect();
                assert_eq!(accepted.context, expected);
                assert!(states.iter().all(|state| state.ready));
                assert_eq!(states[0].anchor, Some(701 + accepted_drafts as u32));
            });
        }
    }

    #[test]
    fn a_plain_step_commits_nothing_again_and_a_finished_request_leaves_nothing() {
        // A plain step committed its rows itself: accept only feeds the drafter.
        round(&[(1, 50, 1, Some(1), true)], false, 128_000, |accepted, states| {
            let accepted = accepted.unwrap();
            assert!(accepted.commits.is_empty());
            assert_eq!(accepted.context, [ContextRow { tap_row: 0, slot: 1, position: 50 }]);
            assert_eq!((states[0].ready, states[0].anchor), (true, Some(701)));
        });
        // Finished or cancelled without a snapshot: no commit, no context, no continuation. A request that does not
        // draft (a probe) commits its rows and feeds nothing.
        round(&[(1, 50, 16, None, true), (2, 60, 16, Some(3), false)], true, 128_000, |accepted, states| {
            let accepted = accepted.unwrap();
            assert_eq!(accepted.commits, [ran(2, 16, 3)]);
            assert!(accepted.context.is_empty() && states.iter().all(|state| !state.ready && state.anchor.is_none()));
        });
        // More rows than the step verified are refused before a launch, and the target stays where it was.
        let mut wrong = placement(1, 50 + 4);
        let mut state = DraftState::default();
        let rows = [0u32; 16];
        let mut verified = [scheduler::Verified { placement: &mut wrong, seq: &mut state, start: 50, history: (),
            rows: &rows, first_row: 0, kept: Some((17, 9)), finished: false, neural: true }];
        assert!(accept(&mut verified, true, 128_000).is_err());
        drop(verified);
        assert_eq!(wrong.len, 54);
    }

    #[test]
    fn rows_from_the_last_position_on_are_no_context_and_draft_nothing() -> Result<()> {
        // A step across position 128,000: the target keeps all its rows, the drafter takes those below.
        round(&[(0, 127_996, 8, Some(8), true)], true, 128_000, |accepted, _| {
            let accepted = accepted.unwrap();
            assert_eq!(accepted.commits, [ran(0, 0, 8)]);
            assert_eq!(accepted.context.iter().map(|row| row.position).collect::<Vec<_>>(), [127_996, 127_997, 127_998, 127_999]);
        });
        let draft = |len: usize, ready: bool, depth: usize| -> Result<Vec<usize>> {
            let placement = placement(3, len);
            let mut state = DraftState { anchor: Some(5), ready, valid_from: 0, confidence: Vec::new() };
            let sequences = [scheduler::DraftSeq { placement: &placement, seq: &mut state, depth }];
            Ok(drafting(&sequences, 16, 128_000)?.into_iter().map(|(index, seq, depth)| {
                assert_eq!((index, seq.slot, seq.position, seq.anchor), (0, 3, len, 5));
                depth
            }).collect())
        };
        // The anchor at 127,984 fills the last block; one row later nothing drafts, to the end of the 262,144 context.
        assert_eq!(draft(127_984, true, 15)?, [15]);
        assert_eq!(draft(127_984, true, 3)?, [3]);
        assert!(draft(127_985, true, 15)?.is_empty() && draft(128_000, true, 15)?.is_empty() && draft(262_143, true, 15)?.is_empty());
        // Not asked: nothing. Asked while cold or for more than a block: an error, not a silent draft.
        assert!(draft(100, true, 0)?.is_empty());
        assert!(draft(100, false, 4).is_err() && draft(100, true, 16).is_err());
        Ok(())
    }

    #[test]
    fn requests_past_the_last_block_take_no_turn_from_the_others() {
        use cuteafd_core::{DraftControl, DraftHistory, DrafterSpec};
        // 40 requests, 64 rows: 12 blocks. The 12 oldest are past the drafter's last block, the others at it or far before it.
        let lens: Vec<usize> = (0..40).map(|i| if i < 12 { 127_985 + 1000 * i } else { [127_984, 300][i % 2] }).collect();
        let placements: Vec<_> = lens.iter().enumerate().map(|(slot, &len)| placement(slot, len)).collect();
        let mut policy = DraftHistory::new(DrafterSpec { block: 15, head: cuteafd_core::HeadScore::CandidateProbability, copy: 0 }, DraftControl::History);
        let requests: Vec<_> = (0..40).map(|id| (id, 24)).collect();
        policy.plan_where(&requests[..12], 64, |i| has_block(&placements[i], 16, 128_000));
        let mut drafts = [0; 40];
        for _ in 0..28 {
            let depths = policy.plan_where(&requests, 64, |i| has_block(&placements[i], 16, 128_000));
            let mut states: Vec<_> = placements.iter().map(|_| DraftState { anchor: Some(5), ready: true, valid_from: 0, confidence: Vec::new() }).collect();
            let sequences: Vec<_> = placements.iter().zip(&mut states).zip(&depths)
                .map(|((placement, seq), &depth)| scheduler::DraftSeq { placement, seq, depth }).collect();
            // Every turn becomes a block.
            let selected = drafting(&sequences, 16, 128_000).unwrap();
            assert_eq!(selected.len(), 12);
            for (index, ..) in selected { drafts[index] += 1; }
        }
        assert_eq!(drafts[..12], [0; 12]);
        assert_eq!(drafts[12..], [12; 28]);
    }

    #[test]
    fn a_restored_request_starts_cold_at_its_frontier_and_drafts_after_its_first_kept_row() {
        // A prefix hit in the middle of a generation: the snapshot holds no drafter context.
        let mut state = DraftState { anchor: Some(4), ready: true, valid_from: 0, confidence: vec![0.5] };
        scheduler::DraftState::restored(&mut state, 1000);
        assert_eq!((scheduler::DraftState::pending_rows(&state), state.valid_from), (0, 1000));
        // Its first step verifies the anchor alone; accept feeds that row and opens the continuation from 1000.
        let mut resumed = placement(6, 1001);
        let rows = [77u32];
        let mut verified = [scheduler::Verified { placement: &mut resumed, seq: &mut state, start: 1000, history: (),
            rows: &rows, first_row: 0, kept: Some((1, 88)), finished: false, neural: true }];
        let accepted = accept(&mut verified, false, 128_000).unwrap();
        continue_drafts(&mut verified);
        assert_eq!(accepted.context, [ContextRow { tap_row: 0, slot: 6, position: 1000 }]);
        assert_eq!((state.ready, state.anchor, state.valid_from, scheduler::DraftState::pending_rows(&state)), (true, Some(88), 1000, 1));
    }
}
