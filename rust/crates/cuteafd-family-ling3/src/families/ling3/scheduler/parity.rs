//! Greedy output with the NextN drafter equals output without it, over a host model of Ling's
//! state owners. The adapter, the prefix cache, the step tables and their bucket padding, the
//! replay commit's tables and the drafter's catch-up and chain loops are the serving code; only
//! the kernels are stand-ins, each reading exactly the operands its program reads:
//!
//! * the KDA core starts a sequence's first row from its state slot and each later row from the
//!   row before it, convolves the row with three saved taps, and in a speculative step writes
//!   replay records instead of the slot;
//! * the replay commit moves a slot to its last accepted row and slides the taps over them;
//! * MLA writes every row's record first, then reads each row's cache length through the page table;
//! * a token depends on the state, the taps, every visible record and the RoPE position.
use super::{*, common::Backend};
use super::super::{execution::{self, Tables}, graphs, live_rows, mtp::{self, Input}};
use crate::shared::speculation::nextn::{NextnCache, NextnPages, PageOrder};
use cuteafd_engine::prefix::{After, BoxError, DraftPageAttachment, FamilyLayout, MarkSlot, MarkStore, PrefixConfig,
    PrefixFamily, ReuseRule, SnapshotKind, TailCopy};
use cuteafd_hostcache::copy::{DeviceRange, StubCopyEngine};
use std::collections::BTreeMap;

const PAGES: usize = 2048;
const SLOTS: usize = 16;
const MARKS: usize = 256;
const NEW: usize = 90;
const SHAPE: Shape = Shape { bms_restore: None, unit_rows: 64, waves: 3, context: 4096, slots: SLOTS, decode_rows: 64,
    host_prefix_bytes: 0, mtp: 0, record: cuteafd_core::MlaKvLayout::Fp8, kda_state: cache::KdaState::F32, rope: None };

fn mix(a: u64, b: u64) -> u64 {
    let mut x = (a ^ b.rotate_left(32)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn token(x: u64) -> u32 { (x % 50_000) as u32 }

/// One KDA slot: the recurrent state and the convolution's saved taps, oldest first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct State { recurrent: u64, taps: [u32; 3] }

impl State {
    fn step(self, input: u32) -> Self {
        let [a, b, c] = self.taps;
        let convolved = [a, b, c, input].into_iter().fold(0, |h, v| mix(h, u64::from(v)));
        Self { recurrent: mix(self.recurrent, convolved), taps: [b, c, input] }
    }
}

fn record(state: State, position: i64) -> u64 { mix(state.recurrent, position as u64) }
fn output(state: State, records: u64, position: i64) -> u64 { mix(mix(state.recurrent, records), position as u64) }

/// The teacher-forced outputs of `tokens`, written without any of the serving structures.
fn cold(tokens: &[u32]) -> Vec<u64> {
    let (mut state, mut digest) = (State::default(), 0);
    tokens.iter().enumerate().map(|(position, &input)| {
        state = state.step(input);
        digest = mix(digest, record(state, position as i64));
        output(state, digest, position as i64)
    }).collect()
}

/// `prompt` and its greedy continuation of `new` tokens.
fn greedy(prompt: &[u32], new: usize) -> Vec<u32> {
    let mut tokens = prompt.to_vec();
    for _ in 0..new { tokens.push(token(*cold(&tokens).last().unwrap())); }
    tokens
}

/// One NextN record's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Drafted { hidden: u64, token: u32, position: usize, canonical: bool }

/// The drafter's device pool: records by physical row, a pending hidden per page.
#[derive(Default)]
struct DraftPool(RefCell<(BTreeMap<i64, Drafted>, BTreeMap<u32, u64>)>);

impl PageOrder for DraftPool {
    fn enqueue(&self, copies: &[TailCopy]) -> Result<()> {
        let (records, sidecars) = &mut *self.0.borrow_mut();
        for copy in copies {
            for row in 0..copy.rows as i64 {
                if let Some(record) = records.get(&(i64::from(copy.from) * 64 + row)).copied() {
                    records.insert(i64::from(copy.to) * 64 + row, record);
                }
            }
            if let Some(hidden) = sidecars.get(&copy.from).copied() { sidecars.insert(copy.to, hidden); }
        }
        Ok(())
    }
    fn drain(&self) -> Result<()> { Ok(()) }
}

type Drafter = NextnCache<DraftPool>;

/// The target's device owners.
#[derive(Default)]
struct Banks { slots: Vec<State>, marks: BTreeMap<u32, State>, records: BTreeMap<i64, u64> }

struct HostLing<'a> {
    library: &'a NativeLibrary,
    banks: Rc<RefCell<Banks>>,
    drafter: Option<Rc<Drafter>>,
    /// Pad every decode and verify step to its graph bucket.
    graphs: bool,
    units: [Vec<u64>; 3],
    /// The decode workspace's final hidden rows, and the replay of the last speculative verify.
    x: Vec<u64>,
    replay: Vec<(State, u32)>,
    verified: Option<usize>,
    capture: Vec<u64>,
    /// Each slot's true sequence, and how many of its next drafts to propose right.
    truth: BTreeMap<usize, (Vec<u32>, usize)>,
}

impl HostLing<'_> {
    /// One step's rows through the stand-in kernels; a masked row yields nothing.
    fn run(&mut self, t: &Tables, tokens: &[u32], speculative: bool) -> Vec<u64> {
        let banks = &mut *self.banks.borrow_mut();
        for &slot in &t.fresh { banks.slots[slot] = State::default(); }
        let mut rows: Vec<(State, u32)> = Vec::new();
        for row in 0..t.rows() {
            if t.kda_slots[row] < 0 {
                assert!(row >= tokens.len() && t.mla_slots[row] < 0, "a live row is masked");
                continue;
            }
            let slot = t.kda_slots[row] as usize;
            let before = if t.kda_first[row] as usize == row { banks.slots[slot] } else { rows[row - 1].0 };
            let state = before.step(tokens[row]);
            rows.push((state, tokens[row]));
            banks.records.insert(t.mla_slots[row], record(state, t.positions[3 * row]));
            if !speculative && t.kda_first.get(row + 1).is_none_or(|&first| first as usize == row + 1) {
                banks.slots[slot] = state;
            }
        }
        let mut out = Vec::new();
        for entry in 0..t.seqlens.len() {
            let (first, end) = (t.cu_seqlens[entry] as usize, t.cu_seqlens[entry + 1] as usize);
            for row in (first..end).filter(|&row| row < rows.len()) {
                let visible = t.seqlens[entry] as usize - (end - 1 - row);
                let digest = (0..visible).fold(0, |digest, position| {
                    let page = i64::from(t.page_table[entry * t.width + position / 64]);
                    mix(digest, banks.records[&(page * 64 + (position % 64) as i64)])
                });
                out.push(output(rows[row].0, digest, t.positions[3 * row]));
            }
        }
        if speculative { self.replay = rows; }
        out
    }
}

fn logits(rows: usize) -> DeviceLogits {
    DeviceLogits { ptr: std::ptr::null(), rows, vocab: 8, stride: 8, stream: std::ptr::null_mut(), greedy: None }
}

impl<'a> NextnExecution<'a, Placement> for HostLing<'a> {
    type Ticket = ();
    fn library(&self) -> &'a NativeLibrary { self.library }
    fn require_live(&self) -> Result<()> { Ok(()) }
    fn shutdown(&mut self) -> Result<()> { Ok(()) }
    fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> { Ok(()) }
    fn route(&self, _: usize) -> FfnRoute { FfnRoute::Local }
    fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
    fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
    fn coverage(&self) -> Option<Rc<LaunchCoverage>> { None }
    fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
    fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
    fn land_experts(&mut self, _: usize, _: &Unit, (): ()) -> Result<()> { Ok(()) }
    fn end_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
        self.x = self.units[unit.slot][rows.clone()].to_vec();
        Ok(logits(rows.len()))
    }
    fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
    fn accept(&mut self, kept: &[Kept]) -> Result<()> {
        let rows = self.verified.take().context("accept without a speculative verify")?;
        let tables = execution::commit_tables(kept, rows)?;
        let n = tables.len() / 3;
        for k in 0..n {
            let [slot, first, accepted] = [tables[k], tables[n + k], tables[2 * n + k]].map(|v| v as usize);
            let slot = &mut self.banks.borrow_mut().slots[slot];
            for (state, input) in &self.replay[first..first + accepted] {
                let [_, b, c] = slot.taps;
                *slot = State { recurrent: state.recurrent, taps: [b, c, *input] };
            }
        }
        Ok(())
    }
    fn cancel(&mut self, _: &Placement) -> Result<()> { self.verified = None; Ok(()) }
    fn complete(&mut self) -> Result<()> { Ok(()) }
    fn drafter(&self) -> usize { if self.drafter.is_some() { mtp::DRAFTS } else { 0 } }
    fn mtp_draft(&mut self, proposals: &[Propose], _: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>)
        -> Result<Vec<Vec<u32>>> {
        let cache = self.drafter.as_ref().context("drafter")?;
        let frontiers: BTreeMap<usize, usize> = proposals.iter().map(|p| (p.slot, p.frontier)).collect();
        // Each chain's row in the previous step: a feedback input must read that one.
        let mut previous: BTreeMap<usize, usize> = BTreeMap::new();
        mtp::draft_chains(cache, proposals, &mut |rows, inputs| {
            let (records, sidecars) = &mut *cache.order().0.borrow_mut();
            let step = std::mem::replace(&mut previous,
                rows.iter().enumerate().map(|(index, (row, _))| (row.slot, index)).collect());
            rows.iter().zip(inputs).map(|((row, pages), input)| {
                let (hidden, canonical) = match *input {
                    Input::Sidecar(page) => (sidecars[&page], true),
                    Input::Feedback(n) => {
                        assert_eq!(step.get(&row.slot), Some(&n), "slot {} feeds back another chain's row", row.slot);
                        (n as u64, false)
                    }
                    Input::Source(_) => unreachable!(),
                };
                records.insert(row.destination, Drafted { hidden, token: row.token, position: row.position, canonical });
                // The row attends its own sequence's records, the committed ones canonical.
                let (truth, right) = &self.truth[&row.slot];
                let frontier = frontiers[&row.slot];
                for position in 0..=row.position {
                    let at = records[&(i64::from(pages[position / 64]) * 64 + (position % 64) as i64)];
                    assert_eq!((at.position, at.canonical), (position, position < frontier), "slot {}", row.slot);
                    if position < frontier { assert_eq!(at.token, truth[position + 1], "slot {}", row.slot); }
                }
                let next = truth[row.position + 2];
                Ok(if row.position + 1 - frontier < *right { next } else { next ^ 1 })
            }).collect()
        })
    }
    fn mtp_discard(&mut self, slot: usize) -> Result<()> {
        self.drafter.as_ref().map_or(Ok(()), |cache| cache.discard(slot))
    }
}

impl<'a> Execution<'a> for HostLing<'a> {
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32], _: usize) -> Result<()> {
        let tables = Tables::for_unit(p, unit.rows.start, tokens.len())?;
        let x = self.run(&tables, tokens, false);
        self.capture.resize(self.capture.len().max(unit.rows.end), 0);
        self.capture[unit.rows.clone()].copy_from_slice(&x);
        self.units[unit.slot] = x;
        Ok(())
    }
    fn packed_members(&self) -> usize { SLOTS }
    fn begin_packed(&mut self, unit: &Unit, tables: &Tables, tokens: &[u32]) -> Result<()> {
        self.units[unit.slot] = self.run(tables, tokens, false);
        Ok(())
    }
    fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits> {
        let mut tables = Tables::for_verify(sequences, PAGES, SHAPE.context.div_ceil(64))?;
        if self.graphs { tables = tables.padded(graphs::bucket_rows(step.rows, &live_rows::ladder(step.capacity)))?; }
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect();
        let speculative = step.mode == VerifyMode::Verify;
        self.x = self.run(&tables, &tokens, speculative);
        self.verified = speculative.then_some(step.rows);
        Ok(logits(step.rows))
    }
    fn mtp_update(&mut self, source: Source, catchups: &[Catchup]) -> Result<()> {
        let cache = self.drafter.as_ref().context("drafter")?;
        let plane = match source { Source::Prefill => &self.capture, Source::Verify => &self.x };
        mtp::catch_up(cache, catchups, SHAPE.decode_rows, &mut |rows, inputs, pending| {
            let (records, sidecars) = &mut *cache.order().0.borrow_mut();
            for ((row, _), input) in rows.iter().zip(inputs) {
                let hidden = match *input {
                    Input::Sidecar(page) => sidecars[&page],
                    Input::Source(n) => plane[n],
                    Input::Feedback(_) => unreachable!(),
                };
                records.insert(row.destination, Drafted { hidden, token: row.token, position: row.position,
                    canonical: true });
            }
            for &(page, row) in pending { sidecars.insert(page, plane[row]); }
            Ok(())
        })
    }
}

/// [`LingPrefix`]'s owners and order on the host banks.
struct HostPrefix { banks: Rc<RefCell<Banks>>, drafter: Option<Rc<Drafter>> }

impl HostPrefix {
    fn drafter(&self) -> Result<&Drafter, BoxError> { Ok(self.drafter.as_deref().ok_or("no drafter")?) }
}

impl PrefixFamily for HostPrefix {
    type Placement = Placement;
    fn layout(&self) -> FamilyLayout {
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: PAGES,
            page_bytes: 64, mark_bytes: 8, draft_bytes: 0, draft_page_bytes: if self.drafter.is_some() { 8 } else { 0 },
            rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: Default::default() }
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::test_only("ling3_parity_test", 64, true, false, self.drafter.is_some())
    }
    fn draft_demand(&self, p: &Placement) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.drafter.as_ref()?.table().reservation(p.slot)
    }
    fn admit_draft_pages(&self, p: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        if let Some(cache) = &self.drafter { cache.table().admit(p.slot, capacity)?; }
        Ok(())
    }
    fn draft_pages_valid(&self, saved: &DraftPageAttachment) -> bool {
        self.drafter.as_ref().is_some_and(|cache| cache.table().valid(saved))
    }
    fn draft_pages_revocable(&self, saved: &DraftPageAttachment) -> bool {
        self.drafter.as_ref().is_some_and(|cache| cache.table().revocable(saved))
    }
    fn retain_draft_pages(&self, saved: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.drafter()?.table().retain(saved)?)
    }
    fn capture_draft_pages(&self, p: &Placement, len: usize) -> Result<Option<DraftPageAttachment>, BoxError> {
        Ok(self.drafter.as_ref().map(|cache| cache.capture(p.slot, len)).transpose()?)
    }
    fn release_draft_pages(&self, saved: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.drafter()?.release(saved)?)
    }
    fn restore_draft_pages(&self, saved: Option<&DraftPageAttachment>, p: &mut Placement, frontier: usize)
        -> Result<(), BoxError> {
        match (&self.drafter, saved) {
            (Some(cache), Some(saved)) => cache.restore(p.slot, saved, frontier)?,
            (Some(cache), None) if frontier == 0 => cache.reset(p.slot)?,
            (None, None) => {}
            _ => return Err("NextN attachment differs from the drafter".into()),
        }
        Ok(())
    }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] { &p.pages }
    fn commit_point(&self, p: &Placement) -> usize { p.len }
    fn placement_slot(&self, p: &Placement) -> Option<usize> { Some(p.slot) }
    fn bind(&self, p: &mut Placement) -> Result<(), BoxError> {
        self.banks.borrow_mut().slots[p.slot] = State::default();
        if let Some(cache) = &self.drafter { cache.reset(p.slot)?; }
        p.len = 0;
        Ok(())
    }
    fn discard(&self, p: &mut Placement) -> Result<(), BoxError> {
        if let Some(cache) = &self.drafter { cache.discard(p.slot)?; }
        p.len = 0;
        Ok(())
    }
    fn capture(&self, mark: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        if len != p.len { return Err("capture off the committed frontier".into()); }
        let banks = &mut *self.banks.borrow_mut();
        banks.marks.insert(mark.0, banks.slots[p.slot]);
        Ok(())
    }
    fn restore(&self, mark: Option<MarkSlot>, p: &mut Placement, len: usize) -> Result<(), BoxError> {
        let banks = &mut *self.banks.borrow_mut();
        if let Some(mark) = mark { banks.slots[p.slot] = banks.marks[&mark.0]; }
        p.len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let records = &mut self.banks.borrow_mut().records;
        for row in 0..copy.rows as i64 {
            let value = records[&(i64::from(copy.from) * 64 + row)];
            records.insert(i64::from(copy.to) * 64 + row, value);
        }
        Ok(())
    }
    fn drain(&self) -> Result<(), BoxError> { Ok(()) }
    fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
    fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
}

/// How many of a round's drafts the target agrees with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Accept { Off, None, Some, All }

#[derive(Debug, Clone, Copy)]
struct Case { accept: Accept, graphs: bool, prefix: bool, sequences: usize }

type Cache = PrefixCache<StubCopyEngine>;

/// A serving lane over the adapter: admission, prefill, rounds, snapshots and release, in the
/// shared scheduler's order.
struct Lane<'r, 'a> {
    adapter: &'r Adapter<'r, 'a, HostLing<'a>>,
    family: HostPrefix,
    cache: Cache,
    free: Vec<usize>,
    case: Case,
    /// Speculative rounds by accepted drafts.
    accepted: [usize; mtp::DRAFTS + 1],
}

impl Lane<'_, '_> {
    /// Serve `prompts` together for `NEW` tokens each; returns the sequences and where each resumed.
    fn serve(&mut self, prompts: &[Vec<u32>]) -> Result<(Vec<Vec<u32>>, Vec<usize>)> {
        let mut live = Vec::new();
        let mut resumed = Vec::new();
        for prompt in prompts {
            let slot = self.free.pop().context("a free slot")?;
            let admitted = self.cache.admit(&self.family, prompt, prompt.len() + NEW + mtp::DRAFTS, false,
                |pages| Placement { slot, pages, ..Default::default() })?;
            let (mut p, resume) = (admitted.placement, admitted.resume);
            resumed.push(resume);
            let mut draft = LingDraft::default();
            let truth = greedy(prompt, NEW + mtp::DRAFTS + 2);
            self.adapter.execution.borrow_mut().truth.insert(slot, (truth, 0));
            // Two calls, so that the second starts inside a page.
            let middle = resume + (prompt.len() - resume) / 2;
            for (start, end) in [(resume, middle), (middle, prompt.len())] {
                if start == end { continue; }
                self.adapter.prefill_device(&mut p, &prompt[start..end], 1, self.cache.pool())?;
                let next = prompt.get(end).copied();
                if self.case.accept != Accept::Off {
                    self.adapter.prefill_draft(&p, start, &prompt[start..end], next, &mut draft)?;
                }
            }
            let first = token(self.adapter.execution.borrow().x[0]);
            draft.anchor = Some(first);
            self.cache.capture(&self.family, SnapshotKind::Prompt, prompt, &p,
                After { greedy: Some(first), logits: None })?;
            let mut tokens = prompt.clone();
            tokens.push(first);
            live.push((p, draft, tokens, prompt.len() + NEW));
        }
        let mut round = 0;
        while live.iter().any(|(_, _, tokens, end)| tokens.len() < *end) {
            self.round(&mut live, round)?;
            round += 1;
        }
        let mut out = Vec::new();
        for (p, _, tokens, _) in live {
            self.check(&p, &tokens)?;
            self.cache.capture(&self.family, SnapshotKind::Turn, &tokens[..p.len], &p,
                After { greedy: tokens.last().copied(), logits: None })?;
            self.adapter.cancel(&p)?;
            self.cache.release(&self.family, &p.pages)?;
            self.free.insert(0, p.slot);
            out.push(tokens);
        }
        Ok((out, resumed))
    }

    fn round(&mut self, live: &mut [(Placement, LingDraft, Vec<u32>, usize)], round: usize) -> Result<()> {
        let mut running: Vec<_> = live.iter_mut().filter(|(_, _, tokens, end)| tokens.len() < *end).collect();
        let depths: Vec<usize> = running.iter().map(|(_, _, tokens, end)|
            if self.case.accept == Accept::Off { 0 } else { mtp::DRAFTS.min(end - tokens.len() - 1) }).collect();
        for (index, (p, ..)) in running.iter().enumerate() {
            let right = match self.case.accept { Accept::Off | Accept::None => 0, Accept::Some => (round + index) % 4,
                Accept::All => mtp::DRAFTS };
            self.adapter.execution.borrow_mut().truth.get_mut(&p.slot).context("truth")?.1 = right;
        }
        let speculative = depths.iter().any(|&depth| depth > 0);
        let drafts = if speculative {
            let sequences: Vec<_> = running.iter_mut().zip(&depths).map(|((p, draft, ..), &depth)|
                common::DraftSeq { placement: &*p, seq: draft, depth }).collect();
            self.adapter.propose(&sequences, &mut |_, _| unreachable!())?
        } else { vec![Vec::new(); running.len()] };
        let rows: Vec<Vec<u32>> = running.iter().zip(&drafts).map(|((_, _, tokens, _), drafts)|
            tokens.last().copied().into_iter().chain(drafts.iter().copied()).collect()).collect();
        let starts: Vec<usize> = running.iter().map(|(p, ..)| p.len).collect();
        let mut sequences: Vec<(&mut Placement, &[u32])> = running.iter_mut().zip(&rows)
            .map(|((p, ..), rows)| (p, rows.as_slice())).collect();
        self.adapter.verify_device(&mut sequences, speculative, self.cache.pool())?;
        let x: Vec<u32> = self.adapter.execution.borrow().x.iter().copied().map(token).collect();
        assert_eq!(x.len(), rows.iter().map(Vec::len).sum::<usize>());
        let mut first_row = 0;
        let mut verified = Vec::new();
        for (index, (p, draft, tokens, _)) in running.iter_mut().enumerate() {
            let mine = &x[first_row..first_row + rows[index].len()];
            let accepted = drafts[index].iter().zip(mine).take_while(|(draft, target)| draft == target).count();
            if depths[index] > 0 { self.accepted[accepted] += 1; }
            tokens.extend_from_slice(&mine[..=accepted]);
            verified.push(common::Verified { placement: p, seq: draft, start: starts[index], history: (),
                rows: &rows[index], first_row, kept: Some((accepted + 1, mine[accepted])), finished: false,
                neural: depths[index] > 0 });
            first_row += rows[index].len();
        }
        self.adapter.accept(&mut verified, speculative)
    }

    /// The owners a round leaves are the teacher-forced ones at the committed frontier.
    fn check(&self, p: &Placement, tokens: &[u32]) -> Result<()> {
        let committed = &tokens[..p.len];
        assert_eq!(p.len + 1, tokens.len(), "the last token is the next round's input");
        let banks = self.family.banks.borrow();
        let state = committed.iter().fold(State::default(), |state, &input| state.step(input));
        assert_eq!(banks.slots[p.slot], state, "KDA state and convolution taps");
        let Some(cache) = &self.family.drafter else { return Ok(()) };
        let hidden = cold(committed);
        let pages = cache.table().committed_pages(p.slot)?;
        let (records, sidecars) = &*cache.order().0.borrow();
        for position in 0..p.len - 1 {
            assert_eq!(records[&(i64::from(pages[position / 64]) * 64 + (position % 64) as i64)],
                Drafted { hidden: hidden[position], token: tokens[position + 1], position, canonical: true });
        }
        assert_eq!(sidecars[&(pages[(p.len - 1) / 64] as u32)], hidden[p.len - 1], "pending hidden");
        Ok(())
    }
}

/// Prompts whose ends and continuations fall on both sides of page boundaries.
fn prompts(sequences: usize) -> Vec<Vec<u32>> {
    [63, 64, 65, 130, 7, 128, 191, 100, 1, 61, 62, 127, 129, 200, 33, 126].into_iter().take(sequences).enumerate()
        .map(|(index, rows)| (0..rows).map(|row| token(mix(index as u64 + 1, row))).collect()).collect()
}

#[test]
fn packed_continuations_use_member_state_and_refuse_invalid_groups_before_writes() -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let mut cfg = super::super::options::tests::config();
    cfg.layers = 1;
    let banks = Rc::new(RefCell::new(Banks { slots: vec![State::default(); SLOTS], ..Default::default() }));
    let execution = HostLing { library: &library, banks: Rc::clone(&banks), drafter: None,
        graphs: false, units: Default::default(), x: vec![], replay: vec![], verified: None, capture: vec![],
        truth: BTreeMap::new() };
    let mut adapter = Adapter { cfg: &cfg, owners: Owners { kda: vec![], mla: vec![], readers: vec![], mtp: None },
        execution: RefCell::new(execution), library: &library, shape: Shape { unit_rows: 1024, ..SHAPE },
        profile: RefCell::new([0.; 2]) };
    let limits = adapter.checked_packed_limits()?.unwrap();
    assert_eq!((limits.rows, limits.chunk_rows), (64, 64));
    let budget = adapter.packed_table_budget().unwrap();
    let mut pool = RefPagePool::new(PAGES, 64);
    let (mut a, mut b) = (adapter.placement(pool.alloc(2)?, 4), adapter.placement(pool.alloc(2)?, 9));
    let entries = adapter.packed_table_entries(&a, SHAPE.context);
    assert_eq!(entries, [SHAPE.context.div_ceil(PAGE_ROWS), 0]);
    assert!(budget.fits([entries; SLOTS]));
    assert!(!budget.fits([entries; SLOTS + 1]));
    let (mut da, mut db) = (LingDraft::default(), LingDraft::default());
    let inputs = prompts(4);
    let (x, y) = (&inputs[2], &inputs[3]);
    adapter.prefill_device(&mut a, &x[..63], 0, &pool)?;
    adapter.prefill_device(&mut b, &y[..3], 0, &pool)?;
    let mut pair = [
        common::PrefillSeq { placement: &mut a, tokens: &x[63..], start: 63, next: None, draft: &mut da, neural: false },
        common::PrefillSeq { placement: &mut b, tokens: &y[3..66], start: 3, next: Some(y[66]), draft: &mut db, neural: false },
    ];
    fn refused<'a>(adapter: &Adapter<'_, 'a, HostLing<'a>>, pair: &mut [common::PrefillSeq<'_, Placement, LingDraft>],
        pool: &RefPagePool) {
        assert!(adapter.prefill_packed(pair, pool, &mut |_, _| unreachable!()).is_err());
        assert_eq!((pair[0].placement.len, pair[1].placement.len), (63, 3));
        assert_eq!(adapter.execution.borrow().banks.borrow().records.len(), 66);
    }
    refused(&adapter, &mut pair, &pool); // 65 rows in a wide singleton unit.
    pair[1].tokens = &y[3..65];
    pair[1].next = Some(y[65]);
    pair[1].placement.slot = 4;
    refused(&adapter, &mut pair, &pool);
    pair[1].placement.slot = 9;
    let page = pair[1].placement.pages[1];
    pair[1].placement.pages[1] = pair[0].placement.pages[1];
    refused(&adapter, &mut pair, &pool);
    pair[1].placement.pages[1] = page;
    pair[1].neural = true;
    refused(&adapter, &mut pair, &pool);
    pair[1].neural = false;
    adapter.shape.context = 65;
    refused(&adapter, &mut pair, &pool);
    adapter.shape.context = SHAPE.context;
    adapter.shape.record = cuteafd_core::MlaKvLayout::I4m;
    refused(&adapter, &mut pair, &pool);
    adapter.shape.record = SHAPE.record;
    adapter.shape.mtp = 1;
    refused(&adapter, &mut pair, &pool);
    adapter.shape.mtp = 0;
    let mut heads = Vec::new();
    let outcomes = adapter.prefill_packed(&mut pair, &pool, &mut |i, logits| {
        heads.push((i, logits.rows));
        Ok(Err(anyhow::anyhow!("member disconnected")))
    })?;
    assert_eq!(heads, [(0, 1)]);
    assert!(outcomes[0].is_err() && outcomes[1].is_ok());
    assert_eq!((a.len, b.len, db.anchor), (65, 65, Some(y[65])));
    assert_eq!(adapter.execution.borrow().units[0], [&cold(x)[63..], &cold(&y[..65])[3..]].concat());
    adapter.prefill_device(&mut b, &y[65..100], 1, &pool)?;
    assert_eq!(adapter.execution.borrow().x, cold(&y[..100])[99..]);
    Ok(())
}

/// Three turns: the prompts, each conversation continued, and each first prompt branched again.
fn check(case: Case) -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let mut cfg = super::super::options::tests::config();
    cfg.layers = 1;
    let banks = Rc::new(RefCell::new(Banks { slots: vec![State { recurrent: 7, taps: [7; 3] }; SLOTS],
        ..Default::default() }));
    let drafter = (case.accept != Accept::Off).then(|| -> Result<_> {
        Ok(Rc::new(NextnCache::new(NextnPages::new(PAGES * 64, SLOTS, SHAPE.context, 1, mtp::DRAFTS, SHAPE.decode_rows)?,
            DraftPool::default())))
    }).transpose()?;
    let execution = HostLing { library: &library, banks: Rc::clone(&banks), drafter: drafter.clone(),
        graphs: case.graphs, units: Default::default(), x: vec![], replay: vec![], verified: None, capture: vec![],
        truth: BTreeMap::new() };
    let adapter = Adapter { cfg: &cfg, owners: Owners { kda: vec![], mla: vec![], readers: vec![], mtp: None },
        execution: RefCell::new(execution), library: &library, shape: SHAPE, profile: RefCell::new([0.; 2]) };
    if drafter.is_some() { assert!(adapter.packed_limits().is_none()); }
    let family = HostPrefix { banks, drafter };
    let entries = if case.prefix { MARKS } else { 0 };
    let cache = Cache::new(family.layout(), PrefixConfig { entries, mark_slots: entries, keep_logits: false,
        min_tokens: 0 }, None)?;
    let mut lane = Lane { adapter: &adapter, family, cache, free: (0..SLOTS).collect(), case,
        accepted: Default::default() };

    let first = prompts(case.sequences);
    let expected = |prompts: &[Vec<u32>]| prompts.iter().map(|prompt| greedy(prompt, NEW)).collect::<Vec<_>>();
    let (turn, _) = lane.serve(&first)?;
    assert_eq!(turn, expected(&first), "{case:?}: first turn");
    let follow = |sequences: &[Vec<u32>], seed| sequences.iter().map(|tokens| tokens.iter().copied()
        .chain((0..40).map(|row| token(mix(seed, row)))).collect::<Vec<_>>()).collect::<Vec<_>>();
    let second = follow(&turn, 91);
    let (turn, resumed) = lane.serve(&second)?;
    assert_eq!(turn, expected(&second), "{case:?}: second turn");
    let branch = follow(&first, 92);
    let (turn, branched) = lane.serve(&branch)?;
    assert_eq!(turn, expected(&branch), "{case:?}: branched prompt");
    for (index, prompt) in first.iter().enumerate() {
        // A turn's snapshot holds every committed row; a prompt's, the prompt.
        let reused = if case.prefix { (prompt.len() + NEW - 1, prompt.len()) } else { (0, 0) };
        assert_eq!((resumed[index], branched[index]), reused, "{case:?}: sequence {index}");
    }
    match case.accept {
        Accept::Off => assert_eq!(lane.accepted, [0; 4]),
        Accept::None => assert!(lane.accepted[0] > 0 && lane.accepted[1..] == [0; 3]),
        Accept::Some => assert!(lane.accepted.iter().all(|&rounds| rounds > 0), "{:?}", lane.accepted),
        Accept::All => assert!(lane.accepted[3] > lane.accepted[..3].iter().sum::<usize>()),
    }
    Ok(())
}

fn cases(accept: Accept) -> Result<()> {
    for sequences in [1, 8, 16] {
        for graphs in [false, true] {
            for prefix in [false, true] { check(Case { accept, graphs, prefix, sequences })?; }
        }
    }
    Ok(())
}

#[test]
fn plain_greedy_output_is_the_teacher_forced_one() -> Result<()> { cases(Accept::Off) }

#[test]
fn rejecting_every_draft_leaves_greedy_output_unchanged() -> Result<()> { cases(Accept::None) }

#[test]
fn accepting_some_drafts_leaves_greedy_output_unchanged() -> Result<()> { cases(Accept::Some) }

#[test]
fn accepting_every_draft_leaves_greedy_output_unchanged() -> Result<()> { cases(Accept::All) }
