//! BMS records in the real engine on the fixture: its tables, addresses, seal lists and copies are the ones a card gets, and
//! [`Memory`] does to them what the four programs that touch such records would do, with bytes that say which row they are of.
//! So a page that is sealed too late, too early, from other rows or in another place is not the page the model has.
use super::*;
use crate::families::ling33::{
    engine::{ExpertCall, StepHost},
    prefix::tests::{served, setups, with, HOST},
    tables::text_positions,
};
use crate::shared::{prefix::{budget::HostBudget, PrefixArgs}, qwen::scheduler::seal_appends};
use cuteafd_core::{MlaBmsNames, MlaBmsProgram, MlaSealOwner};
use cuteafd_engine::prefix::{After, PrefixCache, SnapshotKind};
use std::{collections::hash_map::DefaultHasher, ffi::c_void, hash::{Hash, Hasher}};

const KINDS: [MlaKvLayout; 2] = [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8];
/// Bytes of a row in an open page: 512 values in BF16.
const ROW: usize = 1024;
/// Bytes at the end of a record that a seal leaves as they are, as the programs do with the rotary key.
const ROPE: usize = 64;
const HEADER: usize = 272;

fn hash(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// `count` bytes that follow from `seed`, none of them zero.
fn pattern(seed: u64, count: usize) -> Vec<u8> {
    (0..count.div_ceil(8) as u64).flat_map(|n| hash((seed, n)).to_le_bytes()).map(|byte| byte | 1).take(count).collect()
}

/// The open rows of MLA layer `n` for the token whose sequence so far has the number `text`.
fn row(n: usize, text: u64) -> Vec<u8> { pattern(hash(("row", n, text)), ROW) }

/// The records and headers of the first rows of a page: with zeros as headers while it is open, and once it is full from all of
/// its rows, 16 to a header.
fn page(kv: MlaKvLayout, n: usize, texts: &[u64], sealed: bool) -> (Vec<u8>, Vec<u8>) {
    let record = kv.record_bytes_for(512, 64);
    let rows = texts.iter().map(|&text| row(n, text)).collect::<Vec<_>>();
    let headers = if sealed { rows.chunks(16).flat_map(|rows| pattern(hash(rows), HEADER)).collect() } else { vec![0; 4 * HEADER] };
    let records = rows.iter().zip(texts).enumerate().flat_map(|(at, (row, &text))| {
        let mean = if sealed { hash(&rows[at / 16 * 16..][..16]) } else { 0 };
        [pattern(hash((row, mean)), record - ROPE), pattern(hash(("rope", n, text)), ROPE)].concat()
    }).collect();
    (records, headers)
}

/// A sequence's share of the step that runs: its slot and units, its rows, and where the call ends.
struct Share {
    slot: usize,
    units: Vec<u32>,
    rows: Range<usize>,
    end: usize,
}

/// What the kernels of BMS records leave on the cards.
struct Memory<'r, 'a> {
    rig: &'r Rig<'a>,
    kv: MlaKvLayout,
    /// By slot, for every token the number of the text up to it.
    texts: Vec<Vec<u64>>,
    step: Vec<Share>,
    names: [String; 3],
}

impl<'r, 'a> Memory<'r, 'a> {
    fn new(rig: &'r Rig<'a>) -> Self {
        let kv = rig.rank(0).kv;
        let names = MlaSealOwner::new(kv, true).unwrap().names("ling33", MlaBmsNames::Tag);
        Self { rig, kv, texts: vec![Vec::new(); SLOTS], step: Vec::new(), names }
    }

    /// Memory of GPU `gpu`, which the fixture has in main memory.
    #[allow(clippy::mut_from_ref)]
    fn at(&self, gpu: usize, address: usize, bytes: usize) -> Result<&mut [u8]> {
        let held = self.rig.fixture.device_extent(self.rig.library, address)?;
        ensure!(held.is_some_and(|(device, left)| device == gpu as i32 && bytes <= left), "{bytes} bytes at {address:#x} are not on GPU {gpu}: {held:?}");
        // SAFETY: a live allocation of the fixture has these bytes. One thread runs the test, and no two slices overlap in time.
        Ok(unsafe { std::slice::from_raw_parts_mut(address as *mut u8, bytes) })
    }

    fn numbers(&self, gpu: usize, address: usize, count: usize) -> Result<Vec<i32>> {
        Ok(self.at(gpu, address, count * 4)?.chunks(4).map(|entry| i32::from_le_bytes(entry.try_into().unwrap())).collect())
    }

    /// The GPU that has the `n`-th MLA layer, and the address of its records.
    fn bank(&self, n: usize) -> Result<(usize, usize)> {
        let gpu = Schedule::owner(n, self.rig.gpus());
        Ok((gpu, self.rig.address_on(gpu, 0, Buf::Records(n))?))
    }

    fn layer(&self, gpu: usize, records: usize) -> Result<usize> {
        (0..self.rig.cfg().mla_layers().len()).find(|&n| self.bank(n).is_ok_and(|bank| bank == (gpu, records))).context("records of no MLA layer")
    }

    /// Adds `tokens` to the text of `slot`.
    fn extend(&mut self, slot: usize, tokens: &[u32]) {
        for token in tokens {
            let next = hash((self.texts[slot].last(), token));
            self.texts[slot].push(next);
        }
    }

    /// The bytes of page `page` of a sequence with `rows` rows, in the `n`-th MLA layer.
    fn holds(&self, n: usize, share: &Share, page: usize, rows: usize, sealed: bool) -> Result<()> {
        let ((gpu, bank), stride) = (self.bank(n)?, self.kv.page_bytes(64, PAGE_ROWS));
        let texts = &self.texts[share.slot][page * PAGE_ROWS..rows.min((page + 1) * PAGE_ROWS)];
        let (records, headers) = self::page(self.kv, n, texts, sealed);
        let found = self.at(gpu, bank + pools::record_page(&share.units, page) as usize * stride, stride)?;
        let what = || format!("page {page} of slot {} in MLA layer {n}, {}", share.slot, if sealed { "which is full" } else { "which is open" });
        ensure!(found[..records.len()] == records, "the records of {}", what());
        ensure!(found[stride - headers.len()..] == headers, "the headers of {}", what());
        Ok(())
    }

    /// Does what `launch` does, if it is one of the programs that know BMS records.
    fn run(&self, launch: &Launched) -> Result<()> {
        let (gpu, pointers, scalars, stride) = (launch.gpu, &launch.pointers, &launch.scalars, self.kv.page_bytes(64, PAGE_ROWS));
        let record = self.kv.record_bytes_for(512, 64);
        let named = |kernel| [Route::Decode { capacity: DECODE }, Route::Prefill].into_iter().any(|route| name(self.rig.cfg(), kernel, route, self.rig.rank(gpu)) == launch.name);
        if named(Kernel::RankPack) {
            let (n, rows) = (self.layer(gpu, pointers[8])?, scalars[0] as usize);
            let texts = self.step.iter().flat_map(|share| self.texts[share.slot][share.rows.clone()].iter().copied()).collect::<Vec<_>>();
            ensure!(rows == texts.len(), "{rows} rows are written, and the step has {}", texts.len());
            let (places, open) = (self.at(gpu, pointers[4], 8 * rows)?, self.numbers(gpu, pointers[10], rows)?);
            for (at, (&text, &slot)) in texts.iter().zip(&open).enumerate() {
                let place = i64::from_le_bytes(places[8 * at..][..8].try_into()?) as usize;
                let (start, within) = (pointers[8] + place / PAGE_ROWS * stride, place % PAGE_ROWS);
                self.at(gpu, start + within * record, record)?.copy_from_slice(&page(self.kv, n, &[text], false).0);
                if within == 0 { self.at(gpu, start + PAGE_ROWS * record, 4 * HEADER)?.fill(0); }
                let row = row(n, text);
                if slot >= 0 { self.at(gpu, pointers[9] + slot as usize * scalars[1] as usize * 2 + within * ROW, ROW)?.copy_from_slice(&row); }
                if scalars[2] > 0 { self.at(gpu, pointers[11] + at * scalars[2] as usize * 2, ROW)?.copy_from_slice(&row); }
            }
        } else if let Some(which) = self.names.iter().position(|name| *name == launch.name) {
            let staged = MlaBmsProgram::ALL[which] == MlaBmsProgram::Seal;
            let (step, pages, count) = if staged { (scalars[0] as usize * 2, scalars[1], scalars[2] as usize) } else { (ROW, scalars[0], scalars[1] as usize) };
            for (from, to) in self.numbers(gpu, pointers[2], count)?.into_iter().zip(self.numbers(gpu, pointers[3], count)?) {
                ensure!(from >= 0 && (0..pages as i64).contains(&i64::from(to)), "a seal from {from} into page {to} of {pages}");
                let rows = self.at(gpu, pointers[0] + from as usize * step, PAGE_ROWS * ROW)?.to_vec();
                let rows = rows.chunks(ROW).map(<[u8]>::to_vec).collect::<Vec<_>>();
                let page = self.at(gpu, pointers[1] + to as usize * stride, stride)?;
                for (at, row) in rows.iter().enumerate() {
                    page[at * record..][..record - ROPE].copy_from_slice(&pattern(hash((row, hash(&rows[at / 16 * 16..][..16]))), record - ROPE));
                }
                for (block, rows) in rows.chunks(16).enumerate() { page[PAGE_ROWS * record + block * HEADER..][..HEADER].copy_from_slice(&pattern(hash(rows), HEADER)); }
            }
        } else if named(Kernel::Attention) {
            // A step reads the last page of its sequence open, even if it is full, and every other one sealed.
            let n = self.layer(gpu, pointers[1])?;
            for share in &self.step {
                for page in 0..share.rows.end.div_ceil(PAGE_ROWS) {
                    self.holds(n, share, page, share.rows.end, page < (share.end - 1) / PAGE_ROWS).context("the attention reads")?;
                }
            }
        }
        Ok(())
    }

    fn run_all(&self) -> Result<()> {
        for launch in self.rig.all_launched()? { self.run(&launch)?; }
        self.rig.record()
    }

    /// Prefills `parts` in one call, as the backend does, launch by launch: a seal's list lies where the next one's will.
    fn prefill(&mut self, parts: &mut [(&mut Placement, &[u32])]) -> Result<()> {
        for (request, tokens) in parts.iter() {
            self.texts[request.slot].truncate(request.len);
            self.extend(request.slot, tokens);
        }
        let positions = parts.iter().map(|(request, tokens)| text_positions(request.len, tokens.len())).collect::<Vec<_>>();
        let spans = parts.iter().zip(&positions).map(|((request, tokens), positions)| Span { slot: request.slot, units: &request.pages, start: request.len,
            rows: tokens.len(), positions }).collect::<Vec<_>>();
        let (list, limits) = (&self.rig.backend.engine.list, self.rig.backend.sizes.prefill);
        self.rig.record()?;
        prefill::run(&mut *self, list, &spans, &limits, 1)?;
        for (request, tokens) in parts { request.len += tokens.len(); }
        Ok(())
    }

    /// A step over `parts` in units of `pool`, of which each sequence keeps the first rows, and what the scheduler does behind it.
    fn step(&mut self, pool: &RefPagePool, parts: &mut [(&mut Placement, &[u32], usize)], spec: bool) -> Result<()> {
        self.rig.backend.host().taps = spec.then(|| Box::new(NoTaps) as Box<dyn Taps>);
        self.stepped(pool, parts, spec, |rig, parts|
            rig.accept_all(&mut parts.iter_mut().map(|(request, tokens, kept)| (&mut **request, *tokens, Some(*kept), false)).collect::<Vec<_>>(), spec))?;
        Ok(())
    }

    /// [`Self::step`] with the host's taps as they are. `accept` tells the backend what became of the rows. Returns how
    /// many seals were launched behind it.
    fn stepped(&mut self, pool: &RefPagePool, parts: &mut [(&mut Placement, &[u32], usize)], spec: bool,
        accept: impl FnOnce(&Rig<'a>, &mut [(&mut Placement, &[u32], usize)]) -> Result<()>) -> Result<usize> {
        self.step.clear();
        for (request, tokens, _) in parts.iter() {
            let end = request.len + tokens.len();
            self.texts[request.slot].truncate(request.len);
            self.extend(request.slot, tokens);
            self.step.push(Share { slot: request.slot, units: request.pages.clone(), rows: request.len..end, end });
        }
        self.rig.record()?;
        self.rig.step_in(pool, &parts.iter_mut().map(|(request, tokens, _)| (&mut **request, *tokens)).collect::<Vec<_>>(), spec)?;
        self.run_all()?;
        let starts = parts.iter().map(|(request, ..)| request.len).collect::<Vec<_>>();
        accept(self.rig, parts)?;
        // As the scheduler does: the rows that were kept, behind where the step began.
        seal_appends(&self.rig.backend, UNIT_ROWS, parts.iter().zip(starts).map(|((request, _, kept), start)| (&**request, start..start + kept)))?;
        let seals = self.rig.all_launched()?.iter().filter(|launch| self.names.contains(&launch.name)).count();
        self.run_all()?;
        for (request, ..) in parts { self.texts[request.slot].truncate(request.len); }
        Ok(seals)
    }

    /// All that `request` goes on from is the model's: its full pages sealed, and the open one with its rows in BF16.
    fn check(&self, request: &Placement) -> Result<()> {
        self.rig.backend.engine.drain()?;
        let (rows, slot) = (request.len, request.slot);
        ensure!(self.texts[slot].len() == rows, "the text of slot {slot} has {} tokens, the request {rows}", self.texts[slot].len());
        let share = Share { slot, units: request.pages.clone(), rows: 0..rows, end: rows };
        for n in 0..self.rig.cfg().mla_layers().len() {
            for page in 0..rows.div_ceil(PAGE_ROWS) { self.holds(n, &share, page, rows, page < rows / PAGE_ROWS)?; }
            let (gpu, _) = self.bank(n)?;
            let cache = &self.rig.backend.engine.gpus[gpu].cache;
            let open = cache.open.as_ref().context("no open pages")?.slot(slot)?;
            let wanted = self.texts[slot][rows / PAGE_ROWS * PAGE_ROWS..].iter().flat_map(|&text| row(n, text)).collect::<Vec<_>>();
            let local = cache.layout.local_bank(n).context("no bank")?;
            ensure!(self.at(gpu, open.ptr as usize + local * PAGE_ROWS * ROW, wanted.len())? == wanted, "the open rows of slot {slot} in MLA layer {n}");
        }
        Ok(())
    }
}

/// Nothing that these launches need is the host's.
struct Nobody;

impl StepHost for Nobody {
    fn embed(&mut self, _: Buffer, _: usize, _: usize, _: *mut c_void) -> Result<()> { bail!("not here") }
    fn send(&mut self, _: ExpertCall, _: *mut c_void) -> Result<()> { bail!("not here") }
    fn on_card(&self, _: usize) -> bool { true }
    fn land(&mut self, _: ExpertCall, _: *mut c_void) -> Result<()> { bail!("not here") }
    fn tap(&mut self, _: usize, _: Buffer, _: Option<Buffer>, _: usize, _: *mut c_void) -> Result<()> { bail!("not here") }
    fn head(&mut self, _: Buffer, _: usize, _: *mut c_void) -> Result<()> { bail!("not here") }
}

impl Runner for Memory<'_, '_> {
    type Frame = Frame;
    fn route(&self, _: usize) -> FfnRoute { FfnRoute::Local }
    fn begin(&mut self, unit: &Unit, spans: &[Span<'_>], ends: &[usize]) -> Result<Frame> {
        self.step = spans.iter().zip(ends).map(|(span, &end)| Share { slot: span.slot, units: span.units.to_vec(), rows: span.start..span.start + span.rows, end }).collect();
        self.rig.backend.engine.begin_prefill(unit.slot, &self.rig.backend.table.borrow(), spans, ends)
    }
    fn run(&mut self, _: &Unit, frame: &mut Frame, ops: Range<usize>) -> Result<()> {
        for at in ops {
            if !matches!(self.rig.backend.engine.list.ops[at], Op::Program { kernel: Kernel::RankPack | Kernel::Attention, .. } | Op::Seal { .. }) { continue; }
            self.rig.backend.engine.run(frame, at..at + 1, &mut Nobody)?;
            self.run_all()?;
        }
        Ok(())
    }
    fn finish(&mut self, _: &Unit, _: Frame) -> Result<()> { Ok(()) }
}

fn prompt(tokens: usize, salt: u32) -> Vec<u32> { (0..tokens as u32).map(|n| 3 + (n * 7 + salt * 31) % 200).collect() }

/// Prefill calls that begin and end anywhere, a packed one, and decode steps with proposed rows of which some are kept.
fn runs(rig: &mut Rig<'_>) -> Result<()> {
    let tokens = prompt(1000, 1);
    let mut requests = (0..3).map(|slot| rig.request(slot, 1000)).collect::<Result<Vec<_>>>()?;
    let pool = std::mem::replace(&mut rig.pages, RefPagePool::new(1, UNIT_ROWS));
    let mut memory = Memory::new(rig);
    let [first, second, third] = &mut requests[..] else { unreachable!() };
    // Exactly a page; over two units into a page; inside it; from there over its end; and on to the end of a unit.
    for rows in [64, 300, 5, 200, 199] {
        let start = first.len;
        memory.prefill(&mut [(&mut *first, &tokens[start..start + rows])]).with_context(|| format!("{rows} rows behind {start}"))?;
        memory.check(first).with_context(|| format!("{} rows of the first request", first.len))?;
    }
    assert_eq!(first.len, 3 * UNIT_ROWS);
    let (short, long) = (prompt(33, 2), prompt(192, 3));
    memory.prefill(&mut [(&mut *second, &short), (&mut *third, &long)]).context("two prompts in a unit")?;
    for request in [&*second, &*third] { memory.check(request).with_context(|| format!("the packed prompt of slot {}", request.slot))?; }

    // Rows that a rejection takes back, over the page's last row too, then those that fill the page up. A step that ends in
    // the middle of a page, at its end, and a full page of rows in one step.
    let steps: [[(usize, usize); 3]; 7] = [[(9, 3), (31, 30), (20, 0)], [(1, 1), (1, 0), (12, 12)], [(5, 0), (1, 1), (4, 4)], [(6, 6), (40, 7), (1, 1)],
        [(20, 20), (30, 30), (13, 12)], [(34, 34), (1, 1), (1, 1)], [(1, 1), (26, 26), (34, 33)]];
    for (n, step) in steps.into_iter().enumerate() {
        let text = prompt(64, 10 + n as u32);
        let mut parts = [&mut *first, &mut *second, &mut *third].into_iter().zip(step).map(|(request, (rows, kept))| (request, &text[..rows], kept)).collect::<Vec<_>>();
        memory.step(&pool, &mut parts, true).with_context(|| format!("step {n}"))?;
        for request in [&*first, &*second, &*third] { memory.check(request).with_context(|| format!("slot {} after step {n}", request.slot))?; }
    }
    assert_eq!([first.len, second.len, third.len], [768 + 65, 33 + 95, 192 + 63]);
    // Final rows, as a server without a drafter has them: the last one of a page, then a whole page.
    memory.step(&pool, &mut [(&mut *third, &[9], 1)], false)?;
    memory.check(third)?;
    memory.step(&pool, &mut [(&mut *second, &tokens[..64], 64)], false)?;
    memory.check(second)?;
    // No step goes on behind the end of a page.
    let error = format!("{:#}", rig.step_in(&pool, &[(&mut *first, &tokens[..64])], false).err().context("a step over two pages")?);
    ensure!(error.contains("past the end of a page"), "{error}");
    Ok(())
}

/// Test 5 of the plan: BMS records beside the drafter's FP8 rings. Rows that are kept go into both, a page is sealed
/// when kept rows fill it, and a draft that is rejected seals nothing and leaves the rings as they were, even where
/// its rows reach the end of a page. Planted mistake: every row of a step counts as kept.
#[test]
fn a_rejected_draft_seals_no_page_beside_the_drafters_rings() -> Result<()> {
    use crate::families::ling33::draft::tests::{drafting, Bench};
    use crate::shared::qwen::scheduler::{Backend as _, DraftSeq, DraftTiming};
    for gpus in [1, 2] {
        drafting(gpus, MlaKvLayout::I4m, MlaKvLayout::Fp8, |mut bench| {
            let mut request = bench.admit(0, 1000)?;
            let Bench { mut rig, mut selector, .. } = bench;
            let pool = std::mem::replace(&mut rig.pages, RefPagePool::new(1, UNIT_ROWS));
            let (rig, mut draft) = (&rig, DraftState::default());
            let (mut memory, drafter) = (Memory::new(rig), rig.backend.drafter()?);
            // Six rows short of the end of the first page, with the drafter's part of a prefill call.
            let tokens = prompt(58, 1);
            drafter.prefill_taps(0, 0, tokens.len());
            memory.prefill(&mut [(&mut request, &tokens)])?;
            drafter.prefill(&request, 0, Some(9), &mut draft)?;
            memory.check(&request)?;
            // A draft up to the page's end that is rejected, one of which three rows are kept, the three rows that
            // fill the page, a rejected one behind it and one that is kept whole.
            for (depth, kept, sealed) in [(5, 0, false), (5, 3, false), (2, 3, true), (5, 0, false), (5, 6, false)] {
                let (start, anchor) = (request.len, draft.anchor.context("no anchor")?);
                let drafted = rig.backend.draft(&mut [DraftSeq { placement: &request, seq: &mut draft, depth }], &mut DraftTiming::default(), &mut selector)?;
                let rows = [vec![anchor], drafted[0].clone()].concat();
                let seals = memory.stepped(&pool, &mut [(&mut request, &rows, kept)], true, |rig, parts| {
                    let (request, rows, kept) = &mut parts[0];
                    rig.backend.accept(&mut [Verified { placement: &mut **request, seq: &mut draft, start, history: (), rows, first_row: 0,
                        kept: Some((*kept, 7)), finished: false, neural: true }], true)
                }).with_context(|| format!("{kept} of {} rows behind {start}", depth + 1))?;
                assert_eq!(seals > 0, sealed, "{gpus} GPUs: {seals} seals for {kept} of {} rows behind {start}", depth + 1);
                memory.check(&request).with_context(|| format!("{kept} of {} rows behind {start}", depth + 1))?;
                assert_eq!((request.len, drafter.common.mla_frontier(0)?), (start + kept, (0, start + kept)), "{gpus} GPUs: the rings behind row {start}");
            }
            Ok(())
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    Ok(())
}

#[test]
fn every_page_is_sealed_from_its_own_rows_before_it_is_read_again() -> Result<()> {
    for (gpus, kv) in setups().filter(|(_, kv)| kv.is_bms()) {
        on_cards(with(gpus, kv), |mut rig| runs(&mut rig)).with_context(|| format!("{kv} on {gpus} GPUs"))?;
    }
    Ok(())
}

/// Why the self-test gates no prompt in two calls with BMS records, not even one that is cut where a unit ends: a call of 512 rows
/// and one that goes on run rows 256 to 511 as the same unit, but only the one that goes on seals the last page before the
/// attention. The other one reads it from its open rows, and seals it behind (`seals_lie_around_the_attention...`).
#[test]
fn a_call_that_ends_with_a_unit_reads_its_last_page_open() -> Result<()> {
    use crate::{families::ling33::bms, shared::bms_seal::{BmsSeal, FROM_STAGING}};
    let (pages, limits) = ([11, 4, 7], prefill::Limits { rows: 256, waves: 1, logit_rows: 64 });
    let last = |rows: usize| -> Result<_> {
        let positions = text_positions(0, rows);
        let units = prefill::units(&[Span { slot: 2, units: &pages, start: 0, rows, positions: &positions }], &limits, 1, 1, true)?;
        assert_eq!(units[1].rows, 256..512, "a call of {rows} rows");
        bms::unit(&[Span { slot: 2, units: &pages, start: 256, rows: 256, positions: &positions[3 * 256..3 * 512] }], &[rows])
    };
    // The unit's pages: the first three from the rows of the launch, on either way.
    let page = |n: u32, start: i32| BmsSeal { slot: 2, unit: 4, row: 64 * n, start };
    let first = [page(0, 0), page(1, 64), page(2, 128)];
    let ((ends, ending), (goes_on, going)) = (last(512)?, last(768)?);
    assert_eq!(ending.lists(), [&first[..], &[page(3, FROM_STAGING)]]);
    assert_eq!(going.lists(), [&[&first[..], &[page(3, 192)]].concat()[..], &[]]);
    // And only the call that ends has the page's rows in the open page.
    assert_eq!((ends, goes_on), ([vec![-1; 192], vec![2; 64]].concat(), vec![-1; 256]));
    Ok(())
}

/// What `--dump-decode` runs row by row, over the end of a page, leaves the bytes that a served request has: every attention
/// reads the full pages sealed ([`Memory::run`]), and the pages of both are the same in the end.
#[test]
fn a_dump_seals_the_pages_that_its_rows_complete() -> Result<()> {
    use crate::shared::qwen::scheduler::score_appended;
    for (gpus, kv) in setups().filter(|(_, kv)| kv.is_bms()) {
        on_cards(with(gpus, kv), |mut rig| {
            let tokens = prompt(132, 6);
            let (mut served, mut dumped) = (rig.request(0, 132)?, rig.request(1, 132)?);
            let pool = std::mem::replace(&mut rig.pages, RefPagePool::new(1, UNIT_ROWS));
            let mut memory = Memory::new(&rig);
            for request in [&mut served, &mut dumped] { memory.prefill(&mut [(request, &tokens[..124])])?; }
            for (at, token) in tokens.chunks(1).enumerate().skip(124) {
                memory.step(&pool, &mut [(&mut served, token, 1)], false)?;
                memory.extend(1, token);
                memory.step = vec![Share { slot: 1, units: dumped.pages.clone(), rows: at..at + 1, end: at + 1 }];
                rig.record()?;
                score_appended(&rig.backend, &mut dumped, token, &pool)?.context("no logits")?;
                memory.run_all().with_context(|| format!("row {at} of the dump"))?;
                memory.check(&dumped).with_context(|| format!("the dump behind row {at}"))?;
            }
            memory.check(&served)?;
            let stride = kv.page_bytes(64, PAGE_ROWS);
            for n in 0..2 {
                let (gpu, bank) = memory.bank(n)?;
                let read = |request: &Placement, page: usize, bytes: usize| -> Result<Vec<u8>> {
                    Ok(memory.at(gpu, bank + pools::record_page(&request.pages, page) as usize * stride, bytes)?.to_vec())
                };
                for (page, bytes) in [(0, stride), (1, stride), (2, 4 * kv.record_bytes_for(512, 64))] {
                    ensure!(read(&served, page, bytes)? == read(&dumped, page, bytes)?, "page {page} of MLA layer {n}");
                }
            }
            Ok(())
        }).with_context(|| format!("{kv} on {gpus} GPUs"))?;
    }
    Ok(())
}

/// Each seal of the list, and each layer's place for its open rows, is missed when it is wrong.
#[test]
fn a_list_with_a_mistake_is_noticed() -> Result<()> {
    let altered = |gpus: usize, alter: &dyn Fn(&mut Vec<Op>)| on_cards(with(gpus, MlaKvLayout::I4m), |mut rig| {
        alter(&mut rig.backend.engine.list.ops);
        runs(&mut rig)
    });
    let mut seals = Vec::new();
    altered(1, &|ops| assert_eq!(ops.iter().filter(|op| matches!(op, Op::Seal { .. })).count(), 4))?;
    for n in 0..2 { for after in [false, true] { seals.push(Op::Seal { n, after }); } }
    for seal in &seals {
        // The one of the other layer twice, so that the list stays as long as it is.
        let Op::Seal { n, after } = *seal else { unreachable!() };
        assert!(altered(1, &|ops| ops.iter_mut().filter(|op| *op == seal).for_each(|op| *op = Op::Seal { n: 1 - n, after })).is_err(), "nobody misses {seal:?}");
    }
    // The page with which a call ends is sealed before the attention reads its rows.
    let early = altered(1, &|ops| {
        let at = ops.iter().position(|op| *op == Op::Seal { n: 0, after: true }).unwrap();
        ops.swap(at - 1, at);
    });
    assert!(format!("{:#}", early.unwrap_err()).contains("the attention reads: the records of page 0"));
    let shared = altered(1, &|ops| for op in ops {
        let Op::Program { kernel: Kernel::RankPack, pointers, .. } = op else { continue };
        for (_, buf) in pointers { if *buf == Buf::OpenRows(1) { *buf = Buf::OpenRows(0); } }
    });
    assert!(shared.is_err(), "two layers write their open rows in one place");
    Ok(())
}

/// A snapshot at any row, on the cards and from main memory: the request that goes on from it has the same bytes as the one
/// that computed them, and goes on over the end of the open page, as the first one does in its own.
#[test]
fn a_restored_request_goes_on_inside_a_page_like_the_first_one() -> Result<()> {
    for (gpus, kv, host) in [(1, KINDS[0], false), (1, KINDS[1], true), (2, KINDS[0], true), (2, KINDS[1], false)] {
        on_cards(with(gpus, kv), |rig| {
            let args = PrefixArgs { prefix_cache_entries: 8, prefix_cache_min_tokens: 1, host_cache_bytes: HostBudget::Bytes(if host { HOST } else { 0 }), ..served() };
            let (family, mut cache, _) = rig.snapshots(&args, MARKS, if host { HOST } else { 0 })?;
            let mut memory = Memory::new(&rig);
            // Inside the first page; one row before a page's end, at its end and behind it; and at the end of a unit.
            for (salt, at) in [30, 127, 128, 129, 256, 300].into_iter().enumerate() {
                goes_on(&rig, &mut memory, &family, &mut cache, at, 20 + salt as u32, host).with_context(|| format!("{kv} on {gpus} GPUs, a snapshot of {at} rows, main memory: {host}"))?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn goes_on<'a>(rig: &Rig<'a>, memory: &mut Memory<'_, 'a>, family: &Kept<'a>, cache: &mut PrefixCache<HostCopyEngine<'a>, ()>, at: usize, salt: u32, host: bool)
    -> Result<()> {
    let tokens = prompt(at + 120, salt);
    let admit = |cache: &mut PrefixCache<HostCopyEngine<'a>, ()>, tokens: &[u32], slot: i32| cache.admit(family, tokens, tokens.len() + 100, false, |units|
        scheduler::Backend::placement(&rig.backend, units, slot));
    let mut first = admit(cache, &tokens[..at], 0)?.placement;
    memory.prefill(&mut [(&mut first, &tokens[..at])])?;
    // Rows of a page behind the snapshot are not in it.
    for _ in 0..2 {
        ensure!(cache.capture(family, SnapshotKind::Prompt, &tokens[..at], &first, After::default())?, "no snapshot");
        if host {
            // The cards give the snapshot up.
            cache.clear(family)?;
            ensure!(cache.arena().free() == MARKS);
        }
        let promoted = cache.stats().host_promotions;
        let restored = admit(cache, &tokens, 2)?;
        ensure!(restored.resume == at && (cache.stats().host_promotions > promoted) == host, "restored at {}", restored.resume);
        let mut second = restored.placement;
        family.drain().map_err(|error| anyhow::anyhow!("{error}"))?;
        memory.texts[2] = memory.texts[0].clone();
        memory.check(&second).context("the restored request")?;

        // Both go on, each with rows of its own: the restored one in a prefill call, and then in a step that ends with the page.
        let other = prompt(120, salt + 100);
        memory.prefill(&mut [(&mut second, &other[..40])]).context("the restored request goes on")?;
        let rows = PAGE_ROWS - second.len % PAGE_ROWS;
        memory.step(cache.pool(), &mut [(&mut second, &other[40..40 + rows], rows)], true).context("the restored request decodes")?;
        memory.check(&second).context("the restored request has gone on")?;
        memory.check(&first).context("the first request, after the other one has gone on")?;
        cache.release(family, &second.pages)?;
    }
    let rows = 64 - first.len % 64;
    memory.step(cache.pool(), &mut [(&mut first, &tokens[at..at + rows], rows)], true)?;
    memory.check(&first).context("the first request has gone on")?;
    cache.release(family, &first.pages)?;
    Ok(())
}

/// The mark keeps the rows of the open page up to the snapshot's end and nothing behind them, though a rejected row lies there.
#[test]
fn a_mark_has_the_open_rows_and_zeros_behind_them() -> Result<()> {
    for (gpus, kv) in setups().filter(|(_, kv)| kv.is_bms()) {
        on_cards(with(gpus, kv), |mut rig| {
            let mut request = rig.request(1, 200)?;
            let mut memory = Memory::new(&rig);
            memory.prefill(&mut [(&mut request, &prompt(70, 4))])?;
            memory.step(&rig.pages, &mut [(&mut request, &prompt(9, 5), 3)], true)?;
            let kept = crate::families::ling33::prefix::Cards::new(&rig.backend.engine, MARKS)?;
            kept.capture(cuteafd_engine::prefix::MarkSlot(2), 1, request.len)?;
            kept.drain()?;
            let segments = kept.mark_segments(cuteafd_engine::prefix::MarkSlot(2))?;
            for n in 0..2 {
                let (gpu, layout) = (Schedule::owner(n, gpus), &rig.backend.engine.gpus[Schedule::owner(n, gpus)].states.layout);
                let (rows, local) = (layout.mark_parts(2).bms_rows, rig.backend.engine.gpus[gpu].cache.layout.local_bank(n).context("no bank")?);
                let first = segments[gpu].addr as usize + (rows.start - layout.mark(2).start) + local * PAGE_ROWS * ROW;
                let wanted = memory.texts[1][64..73].iter().flat_map(|&text| row(n, text)).chain(std::iter::repeat_n(0, 55 * ROW)).collect::<Vec<_>>();
                ensure!(memory.at(gpu, first, PAGE_ROWS * ROW)? == wanted, "the open rows of MLA layer {n}");
            }
            Ok(())
        }).with_context(|| format!("{kv} on {gpus} GPUs"))?;
    }
    Ok(())
}

/// What the backend prefills runs the list's programs with the seals around each attention, and a decode step seals only once
/// its rows are accepted, in all layers at once.
#[test]
fn seals_lie_around_the_attention_and_behind_the_acceptance() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with(gpus, MlaKvLayout::I4m), |mut rig| {
            let mut request = rig.request(0, 400)?;
            let short = |launched: Vec<Launched>, gpu: usize| launched.into_iter().filter(|launch| launch.gpu == gpu)
                .filter_map(|launch| ["rank_norm_pack", "seal_from", "bms_seal", "sparse_mla"].into_iter().find(|part| launch.name.contains(part))
                    .map(|part| (part, launch.scalars[if part == "bms_seal" { 2 } else { usize::from(part == "seal_from") }]))).collect::<Vec<_>>();
            rig.record()?;
            // A page and 36 rows, then 92 that fill the open page and one more, with which the call ends.
            rig.prefill(&mut request, &prompt(100, 1))?;
            let layers = 2 / gpus;
            for gpu in 0..gpus {
                assert_eq!(short(rig.all_launched()?, gpu), [("rank_norm_pack", 100), ("seal_from", 1), ("sparse_mla", 100)].repeat(layers), "GPU {gpu}");
            }
            rig.record()?;
            rig.prefill(&mut request, &prompt(92, 2))?;
            for gpu in 0..gpus {
                let units = |rows: &[&[(&'static str, u64)]]| rows.iter().flat_map(|unit| unit.repeat(layers)).collect::<Vec<_>>();
                let found = short(rig.all_launched()?, gpu);
                assert_eq!(found, units(&[&[("rank_norm_pack", 28), ("bms_seal", 1), ("sparse_mla", 28)], &[("rank_norm_pack", 64), ("sparse_mla", 64), ("bms_seal", 1)]]), "GPU {gpu}");
            }
            rig.backend.host().taps = Some(Box::new(NoTaps));
            for (rows, kept, seals) in [(64, 63, 0), (1, 1, 1)] {
                rig.record()?;
                let tokens = prompt(rows, 3);
                rig.step(&mut request, &tokens, true)?;
                for gpu in 0..gpus {
                    assert_eq!(short(rig.all_launched()?, gpu), [("rank_norm_pack", rows as u64), ("sparse_mla", rows as u64)].repeat(layers), "GPU {gpu}");
                }
                let start = request.len;
                rig.accept(&mut request, start, &tokens, Some(kept), false, true)?;
                rig.record()?;
                seal_appends(&rig.backend, UNIT_ROWS, [(&request, start..start + kept)])?;
                for gpu in 0..gpus { assert_eq!(short(rig.all_launched()?, gpu), [("bms_seal", 1)].repeat(layers * seals), "GPU {gpu}"); }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Each GPU has the open pages, tables and seal lists under the plan's names, with its bytes for the layers that it has.
#[test]
fn the_owners_are_those_of_the_plan() -> Result<()> {
    use cuteafd_loader_placement::placement::bms::BmsCharges;
    for (gpus, kv) in setups() {
        on_cards(with(gpus, kv), |rig| {
            rig.backend.first_step()?;
            let mut found = rig.backend.owners()?.into_iter().filter(|owner| owner.id.contains(".bms.")).map(|owner| (owner.id, owner.card, owner.bytes)).collect::<Vec<_>>();
            found.sort();
            let mut wanted = Vec::new();
            for gpu in 0..if kv.is_bms() { gpus } else { 0 } {
                let charges = BmsCharges::new(2 / gpus as u64, SLOTS as u64, DECODE as u64, UNIT as u64).map_err(|error| anyhow::anyhow!("{error:?}"))?;
                for (name, bytes) in charges.owners().map_err(|error| anyhow::anyhow!("{error:?}"))? {
                    let list = name == cuteafd_core::KV_BMS_SEAL_LIST_OWNER;
                    let id = format!("ling33.bms.{gpu}.{}", if list { "seal.history".to_owned() } else { name.replace(' ', "_") });
                    if list { wanted.push((format!("{id}.upload"), None, bytes as u64)); }
                    wanted.push((id, Some(gpu as i32), bytes as u64));
                }
                for (table, rows) in [("decode", DECODE), ("prefill", UNIT)] { wanted.push((format!("ling33.bms.{gpu}.slots.{table}.upload"), None, 4 * rows as u64)); }
            }
            wanted.sort();
            assert_eq!(found, wanted, "{kv} on {gpus} GPUs");
            Ok(())
        })?;
    }
    Ok(())
}
