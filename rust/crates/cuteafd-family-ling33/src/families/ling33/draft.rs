//! The dSpark drafter of Ling-3.3-flash on its card: loaded whole on GPU 0, or on GPU 1 behind the shared bridge, and
//! what the backend asks of it. It runs in the shared MLA drafter; the embedding and the head stay the target's.
//!
//! A row has a place in the sequence and a rotary position. Behind an image they differ, and only the place decides the
//! row of the drafter's ring: context rows get the positions the target used, block rows those of the rows they stand for.
use super::{
    engine::Engine,
    host::{Host, Rows, Taps},
    scheduler::{DraftState, Placement},
    weights::Loaded,
};
use crate::shared::{
    draft::{glm_drafter::GlmDrafter, home::{self, Far, Home, Target}},
    experts::rtx::dense::{is_recording, HostStaging},
    memory::weight_arena::DeviceWeightArena,
    prefill_packing::Segment,
    qwen::scheduler::{DraftSeq, DraftTiming, PrefillSeq, Verified},
    speculation::{dflash::{ling33_push_staging, ContextRow, DflashDrafter, DraftSeq as DflashSeq, Rotary, TargetHead, TAP_ROWS}, weights::Source},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{ArenaTag, Category};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_ling33::families::ling33::draft::{DraftHome, DraftTaps, Ling33Drafter, WEIGHTS};
use cuteafd_loader_placement::{
    placement::planner::{Allocation, CoordinatorDevices, Lifetime, Location, Phase, Receipt},
    serving_capacity::WeightArenaLayout,
};
use std::{cell::Cell, rc::Rc};

/// The plan's names of everything the drafter allocates begin with this.
const OWNERS: &str = "ling33.draft";
/// The plan's name for the bank that the library keeps for uploads.
const UPLOADS: &str = "host.sync_h2d";
/// What the plan calls the drafter's buffers.
const GROUP: &str = "the dSpark drafter";

/// The name that the drafter's layout, and with it the plan, has for the buffer that the shared drafter reports as
/// `name`, which says where the buffer hangs in its code.
fn planned(name: &str) -> String {
    if let Some(buffer) = name.strip_suffix(".upload") { return format!("host.ordered.{}", planned(buffer)); }
    match name {
        "context.slots" => "context_slots",
        "workspace.head" => "head_workspace",
        "workspace.landing" => "host.landing",
        "workspace.attention.scratch" => "native_scratch",
        "workspace.attention.slots" => "native_slots",
        "workspace.attention.positions" => "native_positions",
        _ => ["workspace.attention.", "workspace.", "step."].iter().find_map(|part| name.strip_prefix(part)).unwrap_or(name),
    }.into()
}

/// Rows of one request whose states lie in the drafter's staging from `tap_row` on: the rows `start..start + rows`.
struct Staged<'p> {
    placement: &'p Placement,
    tap_row: usize,
    start: usize,
    rows: usize,
}

pub struct Drafter<'a> {
    pub taps: DraftTaps,
    pub common: GlmDrafter<'a>,
    library: &'a NativeLibrary,
    /// Rows of the longest sequence the rings are laid out for.
    context: usize,
    /// The rows of the last prefill call of one sequence that are staged: its slot, the first row and how many.
    prefilled: Cell<Option<(usize, usize, usize)>>,
}

/// What a push of the drafter's weights stages in main memory, from its headers: for a plan, before anything is loaded.
pub fn push_staging(admitted: &Ling33Drafter) -> Result<HostStaging> {
    let source = Source::open_file(&admitted.snapshot.join(WEIGHTS))?;
    ling33_push_staging(&admitted.config, &admitted.layout, &|name, shape, dtype| source.native_rect(name, shape, dtype))
}

impl<'a> Drafter<'a> {
    /// The drafter of a loaded target, ready to draft. `land` runs the load it is given and returns when the weights are
    /// on the card.
    pub fn start(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &Ling33Drafter, engine: &Engine<'a>, host: &Host<'a>,
        land: impl FnOnce(Box<dyn FnOnce() -> Result<Self> + '_>) -> Result<Self>) -> Result<Self> {
        let lead = engine.lead();
        let bf16 = bf16_head(engine)?;
        let target = Target { embedding: lead.weights.embedding()?, bf16_head: bf16.is_some(),
            gpu0: lead.rank_device(), gpu1: engine.gpus.get(1).map(|gpu| gpu.rank_device()) };
        let drafter = land(Box::new(|| Self::load(library, programs, admitted, &target)))?;
        home::prepare(&drafter.common, lead.stream.device, &target, || target_head(host, engine, &bf16))?;
        Ok(drafter)
    }

    fn load(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &Ling33Drafter, target: &Target<'_, 'a>) -> Result<Self> {
        let config = &admitted.config;
        let far = (admitted.home == DraftHome::Gpu1)
            .then_some(Far { block_rows: admitted.capacity.block_rows, hidden: config.hidden, vocab: config.vocab_size });
        let home = Home::open(library, target, far)?;
        let (device, stream) = (home.device, home.stream);
        let source = Source::open_file(&admitted.snapshot.join(WEIGHTS))?;
        let common = device.own(|| {
            let arena = DeviceWeightArena::new(device,
                WeightArenaLayout::new(format!("ling33/draft/{}", device.id), admitted.weights.clone())?,
                ArenaTag::drafter_weights("ling33/draft"))?;
            let drafter = DflashDrafter::load_ling33_with(library, programs, home.projection(), config, stream, admitted.layout.clone(),
                &|name, shape, dtype| source.native_rect(name, shape, dtype), |id, name, bytes| {
                    ensure!(id == device.id, "the drafter's weights belong on device {}, not on {id}", device.id);
                    arena.view(name, bytes)
                })?;
            if !is_recording() { drafter.prepare_workspace()?; }
            Ok(drafter)
        })?.into_inner();
        let common = home.settle(common, &admitted.bridge)?;
        let context = admitted.layout.cache().layers.first().context("the drafter's layout has no rings")?.context();
        Ok(Self { taps: admitted.taps.clone(), common, library, context, prefilled: Cell::new(None) })
    }

    /// What the drafter and, on GPU 1, its bridge have allocated, under the plan's names, and the bank that the library
    /// keeps for synchronous uploads, as large as it is: the plan has the largest upload of a mounted load or of a push
    /// for it, and the comparison names a bank of another size. Nothing else of a launch uploads that way once the
    /// target's weights are on the cards.
    pub fn allocation_receipts(&self, devices: CoordinatorDevices<'_>) -> Result<Vec<Receipt>> {
        let mut receipts = self.common.allocation_receipts(devices, OWNERS)?;
        let bridge = format!("{OWNERS}.bridge.");
        for Receipt { allocation, .. } in receipts.iter_mut().filter(|receipt| receipt.allocation.view.is_none()) {
            let Some(name) = allocation.id.strip_prefix(OWNERS).and_then(|name| name.strip_prefix('.')) else { continue };
            if allocation.id.starts_with(&bridge) { continue; }
            allocation.id = format!("{OWNERS}.{}", planned(name));
            allocation.group = GROUP.into();
            if allocation.location == Location::PINNED { allocation.category = Category::Staging; }
        }
        if let Some(bank) = self.library.sync_h2d_staging_buffer()? {
            receipts.push(Receipt { allocation: Allocation::buffer(format!("{OWNERS}.{UPLOADS}"), Location::PINNED, bank.bytes as u64,
                Lifetime { first: Phase::DraftLoad, last: Phase::Growth }, Category::Staging, GROUP), address: bank.ptr as u64 });
        }
        Ok(receipts)
    }

    /// The rows of a prefill call for the sequence in `slot`, rows `start..start + rows`, that go to the drafter: the
    /// last ones its staging has room for. That is its whole window, so the rows before them are never read again.
    pub fn prefill_taps(&self, slot: usize, start: usize, rows: usize) -> Rows {
        let staged = rows.min(TAP_ROWS);
        self.prefilled.set(Some((slot, start + rows - staged, staged)));
        Rows { first: rows - staged, rows: staged, to: 0 }
    }

    /// The states of the prefill call that ended at the end of `placement` go into the context, and `draft` goes on
    /// from `next`. `start`: where the scheduler's chunk began.
    pub fn prefill(&self, placement: &Placement, start: usize, next: Option<u32>, draft: &mut DraftState) -> Result<()> {
        let (slot, first, rows) = self.prefilled.take().context("no prefill call has left states for the drafter")?;
        ensure!(slot == placement.slot && first + rows == placement.len && start < placement.len,
            "the drafter has the states of rows {first}..{} of slot {slot}, and slot {} ends at {}", first + rows, placement.slot, placement.len);
        self.context(&[Staged { placement, tap_row: 0, start: first, rows }])?;
        draft.extend(start, next);
        Ok(())
    }

    /// The rows of a packed unit that go to the drafter: of each member that drafts (`neural`), the rows of its segment
    /// that the unit's plan has staging for.
    pub fn packed_taps(segments: &[Segment], neural: impl Fn(usize) -> bool) -> Vec<Rows> {
        segments.iter().enumerate().filter(|&(n, segment)| neural(n) && segment.tap_rows > 0)
            .map(|(_, segment)| Rows { first: segment.end_row() - segment.tap_rows, rows: segment.tap_rows, to: segment.tap_offset }).collect()
    }

    /// As [`Self::prefill`], for the members of the packed unit that ran with [`Self::packed_taps`].
    pub fn prefill_packed(&self, segments: &[Segment], sequences: &mut [PrefillSeq<'_, Placement, DraftState>]) -> Result<()> {
        let members = || segments.iter().zip(sequences.iter()).filter(|(segment, seq)| seq.neural && segment.tap_rows > 0);
        self.context(&members().map(|(segment, seq)| Staged { placement: &*seq.placement, tap_row: segment.tap_offset,
            start: segment.start + segment.rows - segment.tap_rows, rows: segment.tap_rows }).collect::<Vec<_>>())?;
        for (segment, seq) in segments.iter().zip(sequences).filter(|(segment, seq)| seq.neural && segment.tap_rows > 0) {
            seq.draft.extend(segment.start, seq.next);
        }
        Ok(())
    }

    /// The rows that were kept of the last decode step, whose every row is staged at its place in the step, go into the
    /// context. Rows that were rejected leave it as it was.
    pub fn accept(&self, verified: &mut [Verified<'_, Placement, DraftState, ()>]) -> Result<()> {
        let kept = verified.iter().filter_map(|seq| {
            let (rows, _) = seq.neural_kept()?;
            Some(Staged { placement: &*seq.placement, tap_row: seq.first_row, start: seq.start, rows })
        }).collect::<Vec<_>>();
        self.context(&kept)?;
        for seq in verified {
            if let Some((_, next)) = seq.neural_kept() { (seq.seq.ready, seq.seq.anchor) = (true, Some(next)); }
        }
        Ok(())
    }

    /// Writes staged rows into the rings, each at its place in the sequence and with the position the target gave it.
    fn context(&self, staged: &[Staged<'_>]) -> Result<()> {
        let (mut rows, mut rotary) = (Vec::new(), Vec::<Rotary>::new());
        for run in staged {
            rows.extend((0..run.rows).map(|row| ContextRow { tap_row: run.tap_row + row, slot: run.placement.slot, position: run.start + row }));
            rotary.extend(run.placement.positions(run.start, run.rows)?.chunks_exact(3).map(|at| [at[0], at[1], at[2]]));
        }
        ensure!(rows.len() == rotary.len(), "{} positions for {} rows of the drafter's context", rotary.len(), rows.len());
        self.common.update_rotary(&rows, &rotary)
    }

    /// Whether a whole block is left behind `placement` before the end of the context.
    pub fn has_block(&self, placement: &Placement) -> bool { placement.len + self.common.cfg.block <= self.context }

    /// One block of proposals for every sequence that asks for some, cut to its depth. The drafter computes whole
    /// blocks only, so a sequence with less than a block's rows left before the end of the context gets none, whatever
    /// it asks for: the others' batch would be refused with it.
    pub fn draft(&self, engine: &Engine<'a>, host: &Host<'a>, sequences: &mut [DraftSeq<'_, Placement, DraftState>], timing: &mut DraftTiming)
        -> Result<Vec<Vec<u32>>> {
        let started = std::time::Instant::now();
        let (drafter, block) = (&self.common, self.common.cfg.block);
        let mut wanted = Vec::new();
        for (n, seq) in sequences.iter_mut().enumerate() {
            seq.seq.confidence.clear();
            if seq.depth == 0 || !self.has_block(seq.placement) { continue; }
            ensure!(seq.seq.ready, "Ling-3.3 drafts for slot {} without a context", seq.placement.slot);
            wanted.push((n, DflashSeq { slot: seq.placement.slot, anchor: seq.seq.anchor.context("no token to draft from")?,
                position: seq.placement.len, valid_from: seq.seq.valid_from }, block_shift(seq.placement, block)?));
        }
        let mut out = vec![Vec::new(); sequences.len()];
        let bf16 = bf16_head(engine)?;
        for batch in wanted.chunks(drafter.max_batch_sequences()) {
            let (blocks, shifts): (Vec<_>, Vec<_>) = batch.iter().map(|&(_, seq, shift)| (seq, shift)).unzip();
            let drafts = drafter.draft_device_rotary(&blocks, &shifts, engine.lead().weights.embedding()?, target_head(host, engine, &bf16))?;
            ensure!(drafts.len() == batch.len(), "{} drafts for {} sequences", drafts.len(), batch.len());
            for (&(n, ..), mut draft) in batch.iter().zip(drafts) {
                let depth = sequences[n].depth;
                ensure!(draft.tokens.len() >= depth, "a draft of {} tokens instead of {depth}", draft.tokens.len());
                draft.tokens.truncate(depth);
                draft.confidence.truncate(depth);
                (sequences[n].seq.confidence, out[n]) = (draft.confidence, draft.tokens);
            }
            timing.steps += 1;
        }
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(out)
    }
}

/// How far the rotary positions of the next `block` rows of `placement` stand from their places in the sequence. The
/// rows behind the last image are text: one distance for all of them, on all three axes.
fn block_shift(placement: &Placement, block: usize) -> Result<i64> {
    let positions = placement.positions(placement.len, block)?;
    let shift = positions.first().context("a block without rows")? - placement.len as i64;
    ensure!(positions.chunks_exact(3).enumerate().all(|(row, at)| at.iter().all(|&axis| axis == (placement.len + row) as i64 + shift)),
        "Ling-3.3 drafts for slot {} behind row {}, where the positions {positions:?} are not those of text", placement.slot, placement.len);
    Ok(shift)
}

/// The target's head if it is stored in BF16.
fn bf16_head(engine: &Engine<'_>) -> Result<Option<Buffer>> {
    Ok(match engine.lead().weights.head()? { Loaded::Bf16(weight) => Some(weight), Loaded::Encoded(_) | Loaded::Plain8Rot64(_) | Loaded::Fp8(_) => None })
}

/// The target's head for the drafter's rows. One in BF16 goes to the drafter as it is: the drafter's own head program
/// reads it once for any number of rows, where the target's reads it once for every 8, and proposals need not be the
/// target's logits to the last bit. An encoded head has only the target's launch.
fn target_head<'h, 'a>(host: &'h Host<'a>, engine: &'h Engine<'a>, bf16: &'h Option<Buffer>) -> TargetHead<'h> {
    if let Some(weight) = bf16 { return TargetHead::Bf16Buffer(weight); }
    let device_id = engine.lead().stream.device.id;
    TargetHead::Launch(Box::new(move |input, logits, rows, stream| {
        let buffer = |ptr, bytes| Buffer { ptr, bytes, device_id, flags: 0 };
        host.project(engine, buffer(input.cast_mut(), rows * engine.cfg.hidden * 2), buffer(logits.cast(), rows * engine.cfg.vocab * 4), rows, stream)
    }))
}

/// The stream before layer `boundary` goes to the drafter under the number of the layer it comes out of. The state at
/// the last boundary is the stream before the final norm.
impl Taps for Rc<Drafter<'_>> {
    fn tap(&self, boundary: usize, hidden: Buffer, _: Option<Buffer>, rows: Rows) -> Result<()> {
        let layer = self.taps.at(boundary).with_context(|| format!("the drafter reads the states at boundaries {:?}, not at {boundary}",
            self.taps.boundaries()))?;
        self.common.tap_at(layer, hidden.ptr, rows.first, rows.rows, rows.to)
    }
}

#[cfg(test)]
#[path = "draft_tests.rs"]
pub(super) mod tests;
