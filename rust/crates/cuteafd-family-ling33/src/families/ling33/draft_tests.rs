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
use cuteafd_engine::prefix::{PrefixCache, PrefixFamily, RefPagePool};
use cuteafd_loader_ling33::families::ling33::{testing::fixture, Ling33Config};
use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, formats::{dflash::{MlaDraftRuntimeLayout, WINDOW_MARK_HEADER}, ling33_dspark::Ling33DsparkConfig},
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
    drafting_within(gpus, kv, rings, CONTEXT, false, run)
}

/// As [`drafting`], with rings laid out for sequences of `context` rows, and with the core of the vendor's checkpoint if it is `official`.
fn drafting_within(gpus: usize, kv: MlaKvLayout, rings: MlaKvLayout, context: usize, official: bool, run: impl for<'a> FnOnce(Bench<'a>) -> Result<()>) -> Result<()> {
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    let extra = Extra { context: CONTEXT, programs: cuteafd_ffi::ling33_draft::manifest_entries(rings, 4096)?, memory: 32 << 30, official, ..Extra::default() };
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
    pub fn round(&mut self, request: &mut Placement, draft: &mut DraftState, kept: usize) -> Result<()> {
        let rows = self.propose(request, draft, 6)?;
        self.backend().verify_device(&mut [(&mut *request, &rows)], true, &self.rig.pages)?;
        let start = request.len;
        self.backend().accept(&mut [Verified { placement: request, seq: draft, start, history: (), rows: &rows, first_row: 0, kept: Some((kept, 7)),
            finished: false, neural: true }], true)
    }

    pub fn frontier(&self, slot: usize) -> Result<(usize, usize)> { self.backend().drafter()?.common.mla_frontier(slot) }

    /// The card of the drafter, as the engine counts its cards, and the rings of `slot` on it, layer by layer.
    fn ring_buffers(&self, slot: usize) -> Result<(usize, Vec<Buffer>)> {
        let drafter = &self.backend().drafter()?.common;
        Ok((usize::from(drafter.is_remote()), drafter.mla_window_buffers(slot)?))
    }

    /// The rings of `slot`, one layer behind the other, once everything queued has run.
    pub fn rings(&self, slot: usize) -> Result<Vec<u8>> {
        self.backend().engine().drain()?;
        self.backend().drafter()?.common.synchronize()?;
        let (gpu, buffers) = self.ring_buffers(slot)?;
        let mut out = Vec::new();
        for buffer in buffers {
            let at = out.len();
            out.resize(at + buffer.bytes, 0);
            self.backend().read(gpu, buffer, &mut out[at..])?;
        }
        Ok(out)
    }

    /// Writes bytes over the rings of `slot` that no other `salt` gives, as the kernels of a card would have written
    /// records, and returns them.
    pub fn fill_rings(&self, slot: usize, salt: usize) -> Result<Vec<u8>> {
        let (gpu, buffers) = self.ring_buffers(slot)?;
        let mut out = Vec::new();
        for (layer, buffer) in buffers.into_iter().enumerate() {
            let data = crate::families::ling33::prefix::tests::coded(salt, layer, buffer.bytes);
            crate::families::ling33::prefix::tests::write(&self.rig, gpu, buffer, &data)?;
            out.extend(data);
        }
        Ok(out)
    }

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

/// The head of the vendor's checkpoint is in BF16, so the drafter's own head program reads it, and not the target's launch. The program
/// takes it in the shape of the real model only, which is how the small one shows the way: the first draft with it ends there at the latest. The starts at real
/// size (`the_server_with_a_drafter_on_one_card_holds_what_its_plan_says`) have such a head too, as FITQ's are decoded to BF16.
#[test]
fn the_vendors_head_goes_to_the_drafters_own_program() {
    for gpus in [1, 2] {
        let error = drafting_within(gpus, MlaKvLayout::Fp8, MlaKvLayout::Fp8, CONTEXT, true, |mut bench| {
            let (mut request, mut draft) = (bench.admit(0, 164)?, DraftState::default());
            bench.prefill(&bench.rig.pages, &mut request, &mut draft, 100)?;
            bench.round(&mut request, &mut draft, 3)
        }).expect_err("the small head was taken");
        assert!(format!("{error:#}").contains("[157184, 4096]"), "{gpus} GPUs: {error:#}");
    }
}

/// A block that would cross the end of the context is not drafted: its request goes on without drafts, alone and beside
/// one that has room, which keeps its own. A block that ends with the context is drafted. Planted mistake: every
/// request that asks is in the batch, and the drafter refuses all of them.
#[test]
fn a_request_without_room_for_a_block_goes_on_without_drafts() -> Result<()> {
    // Half of the fixture's units, so that a request at the end of the context has another beside it.
    const END: usize = CONTEXT / 2;
    drafting_within(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8, END, false, |mut bench| {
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
            // The scheduler gives it no turn where the drafter would give it nothing.
            assert_eq!([&last, &roomy].map(|placement| bench.rig.backend.has_draft_block(placement)), [drafts > 0, true]);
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

fn boxed(error: cuteafd_engine::prefix::BoxError) -> anyhow::Error { anyhow::anyhow!("{error}") }

/// Test 5 of the plan: a snapshot has its request's rings. A request that goes on from it in another slot has them
/// byte for byte and ending where the snapshot does, drafts with a context that begins with the sequence, and is
/// then where the request is that went on by itself. Rings in every format, beside BMS records, on one card and on
/// two. Planted mistakes: a mark without the rings; the rings back into the slot they came from; the header's row
/// not compared.
#[test]
fn a_snapshot_carries_the_rings_into_another_slot() -> Result<()> {
    use cuteafd_engine::prefix::MarkSlot;
    for (gpus, kv, rings) in [(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8), (2, MlaKvLayout::Fp8, MlaKvLayout::Bf16), (2, MlaKvLayout::I4m, MlaKvLayout::I8)] {
        drafting(gpus, kv, rings, |mut bench| {
            let (mut first, mut draft) = (bench.admit(0, 600)?, DraftState::default());
            bench.prefill(&bench.rig.pages, &mut first, &mut draft, 256)?;
            let written = bench.fill_rings(0, 1)?;
            assert_eq!(written.len(), 3 * RING * rings.record_bytes());
            bench.family.capture(MarkSlot(1), &first, 256).map_err(boxed)?;
            // The first request goes on by itself.
            bench.prefill(&bench.rig.pages, &mut first, &mut draft, 44)?;
            bench.round(&mut first, &mut draft, 3)?;

            let (mut second, mut resumed) = (bench.admit(1, 600)?, DraftState::default());
            assert!(bench.fill_rings(1, 2)? != written);
            bench.family.restore(Some(MarkSlot(1)), &mut second, 256).map_err(boxed)?;
            bench.rig.backend.restore_draft(&second, 256, &[], &mut resumed)?;
            assert_eq!((bench.frontier(1)?, resumed.valid_from, resumed.ready), ((0, 256), 0, false));
            assert!(bench.rings(1)? == written, "the rings of the request that goes on are not the snapshot's");
            bench.prefill(&bench.rig.pages, &mut second, &mut resumed, 44)?;
            bench.round(&mut second, &mut resumed, 3)?;
            assert_eq!((bench.frontier(1)?, bench.frontier(0)?, second.len), ((0, 303), (0, 303), first.len));
            assert_eq!((resumed.valid_from, resumed.ready, resumed.anchor), (draft.valid_from, draft.ready, draft.anchor));
            assert!(bench.rings(1)? == bench.rings(0)?, "the two requests' rings differ");

            // A mark that says its rings end at another row, and not that it has none: they are not this request's.
            let (gpu, _) = bench.ring_buffers(2)?;
            crate::families::ling33::prefix::tests::write(&bench.rig, gpu, bench.family.draft_mark_row(MarkSlot(1))?, &255u64.to_le_bytes())?;
            let (mut third, mut cold) = (bench.admit(2, 600)?, DraftState::default());
            bench.fill_rings(2, 3)?;
            bench.family.restore(Some(MarkSlot(1)), &mut third, 256).map_err(boxed)?;
            bench.rig.backend.restore_draft(&third, 256, &[], &mut cold)?;
            assert_eq!((bench.frontier(2)?, cold.valid_from, cold.ready), ((256, 256), 256, false));
            assert!(bench.rings(2)? != written, "the rings of another row were copied into the slot");
            Ok(())
        }).with_context(|| format!("{gpus} GPUs, records {kv}, rings {rings}"))?;
    }
    Ok(())
}

/// A snapshot whose writer's rings do not hold the whole sequence is as good a snapshot of the target: the request
/// that goes on from it starts its rings empty at that row, and so does one that goes on from a snapshot of that
/// request, whose rings begin there. A mark that had rings before has none after such a capture. Then a slot's next
/// request, and its end. Planted mistakes: no reset in a restore; none in a bind; the header left as it was.
#[test]
fn a_snapshot_without_whole_rings_starts_them_empty() -> Result<()> {
    use cuteafd_engine::prefix::MarkSlot;
    drafting(1, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |mut bench| {
        // The mark has rings at first.
        let (mut drafted, mut draft) = (bench.admit(2, 300)?, DraftState::default());
        bench.prefill(&bench.rig.pages, &mut drafted, &mut draft, 256)?;
        bench.family.capture(MarkSlot(0), &drafted, 256).map_err(boxed)?;
        // A request that does not draft: its rows never reach the drafter.
        let mut first = bench.admit(0, 600)?;
        let tokens = (0..256u32).map(|n| 9 + n % 100).collect::<Vec<_>>();
        bench.backend().prefill_device(&mut first, &tokens, 1, &bench.rig.pages)?;
        assert_eq!(bench.frontier(0)?, (0, 0));
        bench.family.capture(MarkSlot(0), &first, 256).map_err(boxed)?;

        let (mut second, mut draft) = (bench.admit(1, 600)?, DraftState::default());
        bench.family.restore(Some(MarkSlot(0)), &mut second, 256).map_err(boxed)?;
        bench.rig.backend.restore_draft(&second, 256, &[], &mut draft)?;
        assert_eq!((bench.frontier(1)?, draft.valid_from, draft.ready), ((256, 256), 256, false));
        bench.prefill(&bench.rig.pages, &mut second, &mut draft, 100)?;
        assert_eq!((bench.frontier(1)?, draft.valid_from), ((256, 356), 256));
        // Its rings lack the rows before 256, so its own snapshot has none either.
        bench.family.capture(MarkSlot(2), &second, 356).map_err(boxed)?;
        bench.round(&mut second, &mut draft, 4)?;
        assert_eq!((bench.frontier(1)?, draft.valid_from), ((256, 360), 256));
        bench.family.discard(&mut drafted).map_err(boxed)?;
        let (mut third, mut draft) = (bench.admit(2, 600)?, DraftState::default());
        bench.family.restore(Some(MarkSlot(2)), &mut third, 356).map_err(boxed)?;
        bench.rig.backend.restore_draft(&third, 356, &[], &mut draft)?;
        assert_eq!((bench.frontier(2)?, draft.valid_from), ((356, 356), 356));

        // The slot's next request, and its end.
        bench.family.bind(&mut second).map_err(boxed)?;
        assert_eq!(bench.frontier(1)?, (0, 0));
        bench.family.discard(&mut second).map_err(boxed)?;
        assert!(bench.frontier(1).is_err(), "a slot without a request has rings");
        Ok(())
    })
}

/// The rings are part of the snapshot's copy in main memory: once the cards have given the snapshot up, a request
/// that repeats its prompt gets them back with the states. A mark is as long as the plan's.
#[test]
fn the_rings_come_back_from_main_memory() -> Result<()> {
    use crate::families::ling33::prefix::tests::{served, HOST};
    use crate::shared::prefix::budget::HostBudget;
    use cuteafd_engine::prefix::{After, SnapshotKind};
    use cuteafd_loader_ling33::families::ling33::cache::{host_cache_geometry, KdaState};
    for gpus in [1, 2] {
        drafting(gpus, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |bench| {
            let args = PrefixArgs { prefix_cache_entries: 8, host_cache_bytes: HostBudget::Bytes(HOST), ..served() };
            let (family, mut cache, _) = bench.rig.snapshots(&args, MARKS, HOST)?;
            let backend = bench.backend();
            let tokens = (0..1200u32).map(|n| 9 + n % 100).collect::<Vec<_>>();
            let admit = |cache: &mut _, tokens: &[u32], slot: usize| -> Result<_> {
                Ok(PrefixCache::admit(cache, &family, tokens, tokens.len() + 300, false, |units| backend.placement(units, slot as i32))?)
            };
            let (mut first, mut draft) = (admit(&mut cache, &tokens, 0)?.placement, DraftState::default());
            bench.prefill(cache.pool(), &mut first, &mut draft, 1000)?;
            let written = bench.fill_rings(0, 1)?;
            let mark = WINDOW_MARK_HEADER + written.len();
            assert_eq!(family.layout().host_geometry(), host_cache_geometry(&backend.engine().cfg, gpus, MlaKvLayout::Fp8, KdaState::F32, mark)?);
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens[..1000], &first, After::default())?);
            cache.release(&family, &first.pages)?;
            cache.clear(&family)?;
            assert_eq!(cache.arena().free(), MARKS);
            // Every mark on the cards gets another request's rings, and so does the slot of the next request.
            let (mut other, mut draft) = (admit(&mut cache, &[7; 300], 2)?.placement, DraftState::default());
            bench.prefill(cache.pool(), &mut other, &mut draft, 256)?;
            bench.fill_rings(2, 3)?;
            for mark in 0..MARKS as u32 { family.capture(cuteafd_engine::prefix::MarkSlot(mark), &other, 256).map_err(boxed)?; }
            bench.fill_rings(1, 2)?;

            let second = admit(&mut cache, &tokens, 1)?;
            assert_eq!((second.resume, cache.stats().host_promotions, bench.frontier(1)?), (1000, 1, (0, 1000)));
            assert!(bench.rings(1)? == written, "the rings from main memory are not the snapshot's");
            Ok(())
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    Ok(())
}

/// A pushed drafter is priced before anything is loaded. What its headers give is what its load then asks a push to
/// stage: the same steps, found on the drafter's card alone.
#[test]
fn a_push_of_the_drafter_is_priced_from_its_headers() -> Result<()> {
    use crate::shared::experts::rtx::dense::RankLayout;
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    for gpus in [1, 2] {
        let extra = Extra { context: CONTEXT, programs: cuteafd_ffi::ling33_draft::manifest_entries(MlaKvLayout::Fp8, 4096)?, memory: 32 << 30, ..Extra::default() };
        on_cards_drafting(Setup { gpus, waves: 1, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv: MlaKvLayout::Fp8 }, extra, |rig| {
            let (_, library) = rig.fixture();
            let dir = tempfile::tempdir()?;
            let admitted = admitted(dir.path(), rig.cfg(), gpus, MlaKvLayout::Fp8, CONTEXT)?;
            let found = std::cell::RefCell::new(None);
            library.release_sync_h2d_staging()?;
            let drafter = Drafter::start(library, rig.programs, &admitted, rig.backend.engine(), &rig.backend.host(), |load| {
                let (drafter, records) = recording(load)?;
                found.replace(Some(records));
                Ok(drafter)
            })?;
            // The library's upload bank after a push holds the rotary table and no window of a mounted load, and the
            // receipt has the bank as it is: the plan of a push prices exactly that.
            let devices = rig.backend.memory().devices.clone();
            let receipts = drafter.allocation_receipts(cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&devices)?)?;
            let bank = receipts.iter().find(|receipt| receipt.allocation.id == "ling33.draft.host.sync_h2d").context("no receipt of the upload bank")?;
            let real = library.sync_h2d_staging_buffer()?.context("no upload bank")?;
            assert_eq!((bank.allocation.bytes, bank.address), (real.bytes as u64, real.ptr as u64));
            assert_eq!((real.bytes, admitted.layout.ling33_upload_bytes(false)?), (admitted.layout.ling33_upload_bytes(true)?, 32 << 20), "{gpus} GPUs");
            let records = found.take().context("the load recorded nothing")?;
            let mut cards = records.steps.iter().map(|step| step.device).collect::<Vec<_>>();
            cards.dedup();
            ensure!(cards.len() == 1, "the drafter's steps are on the cards {cards:?}");
            let staged = RankLayout::new(records.operands, records.steps, cards[0])?.host_staging;
            let priced = push_staging(&admitted)?;
            assert_eq!((priced.staging_bytes, priced.largest_step, priced.table_bytes), (staged.staging_bytes, staged.largest_step, staged.table_bytes));
            assert!(priced.staging_bytes > 0 && priced.largest_step > 0);
            Ok(())
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    Ok(())
}

/// Test 7 of the plan: with a drafter the start makes the graphs of both kinds of steps, those whose rows are final
/// and those whose rows may be rejected, as many as the count says. Rounds of drafts then run graphs and make none.
/// Planted mistake: the graphs of rows that may be rejected are not made at the start.
#[test]
fn a_launch_that_drafts_has_the_graphs_of_both_kinds_of_steps() -> Result<()> {
    use crate::families::ling33::graphs::census;
    use crate::shared::decode_graph::sections::testing::GRAPHS;
    use cuteafd_loader_placement::placement::graph_reserve;
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    for gpus in [1, 2] {
        drafting(gpus, MlaKvLayout::Fp8, MlaKvLayout::Fp8, |mut bench| {
            let reserves = (0..gpus).map(|gpu| graph_reserve::current_envelope_bytes(gpu, 1 << 30)).collect::<Result<Vec<_>, _>>()?;
            bench.rig.backend.record_graphs(&reserves)?;
            let held = |bench: &Bench<'_>| -> Result<_> {
                let graphs = bench.backend().engine().graphs.as_ref().context("no graphs")?;
                Ok((graphs.held(), graphs.ran.get()))
            };
            let (made, before) = held(&bench)?;
            let counted = (0..gpus).map(|gpu| census(&bench.backend().engine().graphs.as_ref().unwrap().sections, gpu)).collect::<Vec<_>>();
            assert!(counted.iter().all(|census| census.spec_graphs > 0), "{counted:?}");
            assert_eq!(made, counted.iter().map(|census| 7 * (census.graphs + census.spec_graphs)).collect::<Vec<_>>(), "{counted:?}");

            let (mut request, mut draft) = (bench.admit(0, 600)?, DraftState::default());
            bench.prefill(&bench.rig.pages, &mut request, &mut draft, 100)?;
            for kept in [3, 0, 6] { bench.round(&mut request, &mut draft, kept)?; }
            bench.backend().engine().drain()?;
            let (after, ran) = held(&bench)?;
            // Sections that ran as a graph from before, as one recorded for them, and without one.
            assert_eq!((after, ran[1], ran[2]), (made, before[1], before[2]), "a round made graphs, or ran a section without its graph: {before:?} {ran:?}");
            assert!(ran[0] > before[0], "no round ran graphs: {ran:?}");
            Ok(())
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    Ok(())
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
