//! The drafter beside the small model on the CPU fixture. The drafter is the official one in every size, and its rings,
//! staged tables and copies are real. The small model's states are narrower than the rows the drafter reads, so its
//! launch list hands none over (the fixture copies none either): what is checked is where rows go, into
//! which ring rows and with which positions.
use super::*;
use crate::families::ling33::{
    prefix::Kept,
    scheduler::{fixture::{on_cards_drafting, Extra, Rig, Setup, MARKS, SLOTS}, RowPositions},
};
use crate::shared::{experts::rtx::dense::recording, prefix::PrefixArgs, qwen::scheduler::{Backend as _, PrefillSeq}, token_io::{SelectPlacement, TokenSelector}};
use cuteafd_core::MlaKvLayout;
use cuteafd_engine::prefix::{PrefixFamily, RefPagePool};
use cuteafd_loader_ling33::families::ling33::{testing::fixture, Ling33Config};
use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, formats::{dflash::MlaDraftRuntimeLayout, ling33_dspark::Ling33DsparkConfig},
    placement::draft::remote_dflash_bridge_demands};

/// The drafter's weights are gigabytes of address space, so only one test at a time has one.
static MEMORY: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Requests of up to this many rows.
const CONTEXT: usize = 8192;
/// Rows of a request's ring: the window, a block, and the rest of the last page.
const RING: usize = 2112;

/// The official drafter's config for a target of four layers and 256 tokens.
fn config() -> Result<Ling33DsparkConfig> {
    Ok(Ling33DsparkConfig { taps: vec![1, 2, 3], mask_token_id: 5, ..Ling33DsparkConfig::from_hf(&fixture("Ling-3.3-flash-dspark @"))? })
}

/// A file with the header of the drafter's weights and zeros behind it.
fn write_weights(dir: &std::path::Path, config: &Ling33DsparkConfig) {
    write_safetensors(&dir.join(WEIGHTS), &config.checkpoint_tensors().iter().map(|(name, dtype, shape)|
        t(name.clone(), if *dtype == cuteafd_core::DType::F32 { "F32" } else { "BF16" }, shape)).collect::<Vec<_>>());
}

/// The official drafter's snapshot in `dir`, as a launch names it.
pub(in crate::families::ling33) fn snapshot(dir: &std::path::Path) -> Result<()> {
    let raw = fixture("Ling-3.3-flash-dspark @");
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&raw)?)?;
    write_weights(dir, &Ling33DsparkConfig::from_hf(&raw)?);
    Ok(())
}

/// What a plan would have admitted for the small model on `gpus` cards, with a file that has the weights' header.
fn admitted(dir: &std::path::Path, target: &Ling33Config, gpus: usize, kv: MlaKvLayout, context: usize) -> Result<Ling33Drafter> {
    let config = config()?;
    write_weights(dir, &config);
    let capacity = GlmDraftCapacity::new(SLOTS, SLOTS, config.block_size)?;
    let layout = MlaDraftRuntimeLayout::ling33(&config, capacity, context, context, 188, kv)?;
    let home = DraftHome::of(gpus);
    let bridge = match home {
        DraftHome::Gpu0 => Vec::new(),
        DraftHome::Gpu1 => remote_dflash_bridge_demands(config.hidden as u64, config.vocab_size as u64, config.taps.len() as u64,
            capacity.block_rows as u64, 0)?.demands,
    };
    Ok(Ling33Drafter { snapshot: dir.into(), taps: DraftTaps::new(target, &config)?, home, capacity, kv_cache: kv, weights: layout.immutable_arena_requests(),
        layout, bridge, file_bytes: 0, config })
}

/// A launch with a drafter, and the side of its prefix cache that begins and ends a request's rings.
pub(in crate::families::ling33) struct Bench<'a> {
    pub rig: Rig<'a>,
    pub family: Kept<'a>,
    pub selector: TokenSelector<'a>,
}

/// The small model on `gpus` cards with records `kv`, and the drafter with rings `rings` on its home card.
pub(in crate::families::ling33) fn drafting(gpus: usize, kv: MlaKvLayout, rings: MlaKvLayout, run: impl for<'a> FnOnce(Bench<'a>) -> Result<()>) -> Result<()> {
    drafting_within(gpus, kv, rings, CONTEXT, run)
}

/// As [`drafting`], with rings laid out for sequences of `context` rows.
fn drafting_within(gpus: usize, kv: MlaKvLayout, rings: MlaKvLayout, context: usize, run: impl for<'a> FnOnce(Bench<'a>) -> Result<()>) -> Result<()> {
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    let extra = Extra { context: CONTEXT, programs: cuteafd_ffi::ling33_draft::manifest_entries(rings, 4096)?, memory: 32 << 30 };
    on_cards_drafting(Setup { gpus, waves: 1, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv }, extra, |mut rig| {
        let (_, library) = rig.fixture();
        let dir = tempfile::tempdir()?;
        let admitted = admitted(dir.path(), rig.cfg(), gpus, rings, context)?;
        assert_eq!(admitted.taps.boundaries(), [2, 3, 4]);
        // The file has no weights, so they are bound and not read.
        let drafter = Drafter::start(library, rig.programs, &admitted, rig.backend.engine(), &rig.backend.host(), |load| Ok(recording(load)?.0))?;
        assert_eq!(drafter.common.is_remote(), gpus == 2);
        rig.backend.attach_drafter(drafter);
        let (family, _cache, _marks) = rig.snapshots(&PrefixArgs { prefix_cache_entries: 0, ..crate::families::ling33::prefix::tests::served() }, MARKS, 0)?;
        let selector = TokenSelector::new(library, SelectPlacement::Host, rig.cfg().vocab, 64)?;
        run(Bench { rig, family, selector })
    })
}

impl<'a> Bench<'a> {
    fn backend(&self) -> &crate::families::ling33::scheduler::Backend<'a, crate::families::ling33::scheduler::RequestProcessor, crate::families::ling33::prefix::Keep> {
        &self.rig.backend
    }

    /// A new request in `slot`, as the prefix cache binds it.
    pub fn admit(&mut self, slot: usize, tokens: usize) -> Result<Placement> {
        let mut request = self.rig.request(slot, tokens)?;
        self.family.bind(&mut request).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(request)
    }

    /// Prefills `rows` rows in one call, as the scheduler does with a chunk.
    pub fn prefill(&self, pool: &RefPagePool, request: &mut Placement, draft: &mut DraftState, rows: usize) -> Result<()> {
        let (start, tokens) = (request.len, (0..rows as u32).map(|n| 9 + n % 100).collect::<Vec<_>>());
        self.backend().prefill_device(request, &tokens, 1, pool)?;
        self.backend().prefill_draft(request, start, &tokens, Some(9), draft)
    }

    /// The anchor and what the drafter proposes behind it, at most `rows` rows.
    pub fn propose(&mut self, request: &Placement, draft: &mut DraftState, rows: usize) -> Result<Vec<u32>> {
        let anchor = draft.anchor.context("no anchor")?;
        let drafted = self.rig.backend.draft(&mut [DraftSeq { placement: request, seq: draft, depth: rows - 1 }], &mut DraftTiming::default(), &mut self.selector)?;
        ensure!(drafted[0].len() == rows - 1 && draft.confidence.len() == rows - 1, "{} drafts and {} scores for {} rows", drafted[0].len(), draft.confidence.len(), rows - 1);
        Ok([vec![anchor], drafted[0].clone()].concat())
    }

    /// A round as the scheduler runs it: a draft, the step over the anchor and five proposals, and `kept` of the six rows.
    fn round(&mut self, request: &mut Placement, draft: &mut DraftState, kept: usize) -> Result<()> {
        let rows = self.propose(request, draft, 6)?;
        self.backend().verify_device(&mut [(&mut *request, &rows)], true, &self.rig.pages)?;
        let start = request.len;
        self.backend().accept(&mut [Verified { placement: request, seq: draft, start, history: (), rows: &rows, first_row: 0, kept: Some((kept, 7)),
            finished: false, neural: true }], true)
    }

    pub fn frontier(&self, slot: usize) -> Result<(usize, usize)> { self.backend().drafter()?.common.mla_frontier(slot) }

    /// The first `count` numbers of the drafter's buffer `name`.
    fn staged(&self, name: &str, count: usize) -> Result<Vec<i64>> {
        let drafter = &self.backend().drafter()?.common;
        self.backend().engine().drain()?;
        drafter.synchronize()?;
        let buffer = drafter.replay_write_ranges().into_iter().find(|(owner, _)| owner.trim_start_matches("drafter/").trim_start_matches("step/") == name)
            .with_context(|| format!("the drafter has no buffer {name}"))?.1;
        let (_, library) = self.rig.fixture();
        let mut bytes = vec![0u8; count * 8];
        let range = Buffer { bytes: count * 8, ..buffer };
        let mut read = || library.copy_d2h_quiescent(&mut bytes, range);
        match drafter.device() {
            Some(device) => device.run(|| Ok(read()?))?,
            None => read()?,
        }
        Ok(bytes.chunks_exact(8).map(|word| i64::from_le_bytes(word.try_into().unwrap())).collect())
    }
}

/// Test 4 of the plan: whatever a prefill leaves out and whatever a round rejects, the rings end where the sequence
/// does. Planted mistake: every row of a step goes into the context.
#[test]
fn the_rings_end_where_the_sequence_does() -> Result<()> {
    for gpus in [1, 2] {
        drafting(gpus, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |mut bench| {
            // 100 rows, all of them staged. 5,000 in one call, of which the drafter gets its window, as from a launch
            // whose prefill calls are longer than that.
            for (slot, rows) in [(0, 100), (1, 5000)] {
                let (mut request, mut draft) = (bench.admit(slot, rows + 64)?, DraftState::default());
                bench.prefill(&bench.rig.pages, &mut request, &mut draft, rows)?;
                assert_eq!((bench.frontier(slot)?, request.len), ((0, rows), rows), "{gpus} GPUs, {rows} rows");
                // Three of six rows are kept, none, all, and three again.
                for kept in [3, 0, 6, 3] {
                    let start = request.len;
                    bench.round(&mut request, &mut draft, kept)?;
                    assert_eq!((request.len, bench.frontier(slot)?), (start + kept, (0, start + kept)), "{gpus} GPUs, {kept} of 6 rows behind {start}");
                }
            }
            // Chunks as the scheduler cuts them: the second is longer than the window, so its first rows are left out.
            let (mut request, mut draft) = (bench.admit(2, 2600)?, DraftState::default());
            for rows in [300, 2100, 200] {
                bench.prefill(&bench.rig.pages, &mut request, &mut draft, rows)?;
                assert_eq!(bench.frontier(2)?, (0, request.len));
            }
            bench.round(&mut request, &mut draft, 2)?;
            assert_eq!(bench.frontier(2)?, (0, 2602));
            bench.backend().engine().drain()?;
            bench.backend().require_live()
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    Ok(())
}

/// A block that would cross the end of the context is not drafted: its request goes on without drafts, alone and beside
/// one that has room, which keeps its own. A block that ends with the context is drafted. Planted mistake: every
/// request that asks is in the batch, and the drafter refuses all of them.
#[test]
fn a_request_without_room_for_a_block_goes_on_without_drafts() -> Result<()> {
    // Half of the fixture's units, so that a request at the end of the context has another beside it.
    const END: usize = CONTEXT / 2;
    drafting_within(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8, END, |mut bench| {
        let ask = |bench: &mut Bench<'_>, members: &mut [(&Placement, &mut DraftState, usize)]| -> Result<Vec<usize>> {
            let mut seqs = members.iter_mut().map(|(placement, seq, depth)| DraftSeq { placement: *placement, seq: &mut **seq, depth: *depth }).collect::<Vec<_>>();
            let drafted = bench.rig.backend.draft(&mut seqs, &mut DraftTiming::default(), &mut bench.selector)?;
            ensure!(drafted.iter().zip(members.iter()).all(|(tokens, (_, seq, _))| tokens.len() == seq.confidence.len()), "scores without drafts");
            Ok(drafted.iter().map(Vec::len).collect())
        };
        let (mut roomy, mut roomy_draft) = (bench.admit(0, 300)?, DraftState::default());
        bench.prefill(&bench.rig.pages, &mut roomy, &mut roomy_draft, 100)?;
        // The scheduler asks for at most the rows that are left less one. A block that ends with the context first.
        let (mut last, mut draft) = (bench.admit(1, END)?, DraftState::default());
        for (left, drafts) in [(5, 4), (3, 0)] {
            let rows = END - left - last.len;
            bench.prefill(&bench.rig.pages, &mut last, &mut draft, rows)?;
            assert_eq!(ask(&mut bench, &mut [(&last, &mut draft, left - 1)])?, [drafts], "alone, {left} rows before the end");
            assert_eq!(ask(&mut bench, &mut [(&last, &mut draft, left - 1), (&roomy, &mut roomy_draft, 5)])?, [drafts, 5], "{left} rows before the end, beside another");
            assert_eq!(ask(&mut bench, &mut [(&roomy, &mut roomy_draft, 5), (&last, &mut draft, left - 1)])?, [5, drafts], "{left} rows before the end, behind another");
            assert_eq!(bench.frontier(1)?, (0, END - left));
        }
        Ok(())
    })
}

/// Prompts that run as one unit hand over each one's rows at its own place in the staging, and a member that does not
/// draft none. Planted mistake: the staging is read from its start for every member.
#[test]
fn packed_prompts_fill_their_own_rings() -> Result<()> {
    drafting(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |mut bench| {
        let tokens = (0..200u32).map(|n| 9 + n % 100).collect::<Vec<_>>();
        let mut requests = (0..3).map(|slot| bench.admit(slot, 300)).collect::<Result<Vec<_>>>()?;
        let mut drafts = (0..3).map(|_| DraftState::default()).collect::<Vec<_>>();
        let rows = [33, 120, 70];
        let mut members = requests.iter_mut().zip(&mut drafts).zip(rows).enumerate().map(|(n, ((placement, draft), rows))|
            PrefillSeq { placement, tokens: &tokens[..rows], start: 0, next: Some(9), draft, neural: n != 1 }).collect::<Vec<_>>();
        let outcomes = bench.rig.backend.prefill_packed(&mut members, &bench.rig.pages, &mut |_, _| Ok(Ok(())))?;
        assert!(outcomes.len() == 3 && outcomes.iter().all(Result::is_ok));
        assert_eq!([bench.frontier(0)?, bench.frontier(1)?, bench.frontier(2)?], [(0, 33), (0, 0), (0, 70)]);
        assert_eq!(drafts.iter().map(|draft| (draft.ready, draft.anchor)).collect::<Vec<_>>(), [(true, Some(9)), (false, None), (true, Some(9))]);
        // One update for both: slot 0's rows from the staging's start, slot 2's where the unit's plan has them, behind
        // the room of the member that does not draft, of which no row goes anywhere.
        let ring = |slot: usize, rows: usize| (0..rows).map(move |row| (slot * RING + row) as i64);
        assert_eq!(bench.staged("context_slots", 223)?, ring(0, 33).chain([-1; 120]).chain(ring(2, 70)).collect::<Vec<_>>());
        for slot in [0, 2] {
            let start = requests[slot].len;
            bench.round(&mut requests[slot], &mut drafts[slot], 2)?;
            assert_eq!(bench.frontier(slot)?, (0, start + 2));
        }
        Ok(())
    })
}

/// A request that goes on from a snapshot starts its rings at that row, since the snapshot has no part of them, and a
/// slot's next request at row 0. Planted mistakes: no reset in a restore; none in a bind.
#[test]
fn a_request_starts_its_rings_where_it_starts() -> Result<()> {
    use cuteafd_engine::prefix::MarkSlot;
    let boxed = |error: cuteafd_engine::prefix::BoxError| anyhow::anyhow!("{error}");
    drafting(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |mut bench| {
        let (mut first, mut draft) = (bench.admit(0, 600)?, DraftState::default());
        bench.prefill(&bench.rig.pages, &mut first, &mut draft, 256)?;
        bench.family.capture(MarkSlot(0), &first, 256).map_err(boxed)?;
        bench.prefill(&bench.rig.pages, &mut first, &mut draft, 44)?;
        // Slot 1 goes on from the mark, as the scheduler lets it: its rings are empty from row 256 on.
        let (mut second, mut draft) = (bench.admit(1, 600)?, DraftState::default());
        assert_eq!(bench.frontier(1)?, (0, 0));
        bench.family.restore(Some(MarkSlot(0)), &mut second, 256).map_err(boxed)?;
        bench.rig.backend.restore_draft(&second, 256, &[], &mut draft)?;
        assert_eq!((bench.frontier(1)?, bench.frontier(0)?), ((256, 256), (0, 300)));
        bench.prefill(&bench.rig.pages, &mut second, &mut draft, 100)?;
        bench.round(&mut second, &mut draft, 4)?;
        assert_eq!((bench.frontier(1)?, draft.valid_from), ((256, 360), 256));
        // The slot's next request, and its end.
        bench.family.bind(&mut second).map_err(boxed)?;
        assert_eq!(bench.frontier(1)?, (0, 0));
        bench.family.discard(&mut second).map_err(boxed)?;
        assert!(bench.frontier(1).is_err(), "a slot without a request has rings");
        Ok(())
    })
}

/// A request whose rows from 80 on stand 37 further on than their numbers say, behind an image in the rows 60..80.
struct Pictured;

const DELTA: i64 = 37;

impl RowPositions for Pictured {
    fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>> {
        Ok((start as i64..(start + rows) as i64).flat_map(|row| match row {
            ..60 => [row; 3],
            60..80 => [60, (row - 60) / 5, (row - 60) % 5],
            _ => [row + DELTA; 3],
        }).collect())
    }
}

/// Test 3 of the plan: behind an image the context rows have the positions the target gave them, the block rows those
/// of the rows they stand for on all three axes, and every one of them the ring row of its place in the sequence.
/// Planted mistakes: no shift for the block; the shift in the block's place.
#[test]
fn behind_an_image_rows_keep_their_ring_rows_and_take_its_positions() -> Result<()> {
    for gpus in [1, 2] {
        drafting(gpus, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |mut bench| {
            let (slot, rows) = (1, 100);
            let (mut request, mut draft) = (bench.admit(slot, 200)?, DraftState::default());
            request.positions = Some(Rc::new(Pictured));
            bench.prefill(&bench.rig.pages, &mut request, &mut draft, rows)?;
            let ring = |row: usize| (slot * RING + row) as i64;
            assert_eq!(bench.staged("context_positions", 3 * rows)?, Pictured.rows(0, rows)?, "{gpus} GPUs: the positions of the context");
            assert_eq!(bench.staged("context_slots", rows)?, (0..rows).map(ring).collect::<Vec<_>>(), "{gpus} GPUs: the ring rows of the context");
            for kept in [2, 6] {
                let start = request.len;
                bench.propose(&request, &mut draft, 6)?;
                let block = (start..start + 5).collect::<Vec<_>>();
                assert_eq!(bench.staged("native_positions", 15)?, block.iter().flat_map(|&row| [row as i64 + DELTA; 3]).collect::<Vec<_>>(),
                    "{gpus} GPUs: the positions of the block behind row {start}");
                assert_eq!(bench.staged("native_slots", 5)?, block.iter().map(|&row| ring(row)).collect::<Vec<_>>(), "{gpus} GPUs: the ring rows of the block");
                bench.round(&mut request, &mut draft, kept)?;
                assert_eq!(bench.frontier(slot)?, (0, start + kept));
                // The kept rows are the first of the step's, at the places behind the block's start.
                assert_eq!(bench.staged("context_positions", 3 * kept)?, Pictured.rows(start, kept)?);
                assert_eq!(bench.staged("context_slots", kept)?, (start..start + kept).map(ring).collect::<Vec<_>>());
            }
            // No block begins inside an image.
            let (mut inside, mut draft) = (bench.admit(2, 200)?, DraftState::default());
            inside.positions = Some(Rc::new(Pictured));
            bench.prefill(&bench.rig.pages, &mut inside, &mut draft, 78)?;
            let error = format!("{:#}", bench.propose(&inside, &mut draft, 6).err().context("a block inside an image")?);
            assert!(error.contains("not those of text"), "{error}");
            Ok(())
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    Ok(())
}

/// A boundary that the drafter reads goes to the copy, which this fixture refuses; every other one is refused before it.
#[test]
fn a_boundary_the_drafter_does_not_read_is_an_error() -> Result<()> {
    drafting(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |bench| {
        let host = bench.rig.backend.host();
        let taps = host.taps.as_ref().context("no taps")?;
        let hidden = bench.rig.backend.engine().logits()?;
        for boundary in [0, 1, 5] {
            let error = taps.tap(boundary, hidden, None, Rows { first: 0, rows: 1, to: 0 }).err().context("a tap nobody reads")?;
            assert!(error.to_string().contains(&format!("not at {boundary}")), "{error}");
        }
        for boundary in [2, 3, 4] {
            let error = format!("{:#}", taps.tap(boundary, hidden, None, Rows { first: 0, rows: 1, to: 0 }).err().context("the fixture copied states")?);
            assert!(error.contains("DFlash2 tap failed"), "{error}");
        }
        Ok(())
    })
}
