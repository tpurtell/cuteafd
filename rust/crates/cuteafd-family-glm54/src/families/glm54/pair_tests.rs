//! Two GPUs. Each is a queue of its own, and the machine lets either one run ahead as far as the waits allow. So a wait
//! that is missing, or a buffer that is written before the other GPU has read it, gives wrong rows. For the pages, where
//! wrong timing need not give wrong rows, each GPU also keeps track of what the other one has certainly done.
use super::*;
use crate::families::glm54::tables::Gathered;
use cuteafd_loader_glm54::families::glm54::CacheLayout;
use std::{collections::VecDeque, rc::Rc};

const STAGING: usize = 16;

/// Stands for an op that is left out.
const NOTHING: Op = Op::PackRows { target: Buf::RankRows, columns: 0..0 };

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Flag { Direct, Swap(Swap, usize), Join(usize) }

#[derive(Debug, Clone)]
enum Step {
    Op(Op),
    /// `Share` and `Join`, taken apart as the engine queues them.
    Share,
    JoinPush(usize, Buf),
    Wait(Flag),
    JoinSum(usize, Join, Buf, Buf),
    /// A part ends: other units use the shared buffers now.
    End,
    /// The unit with this number is done.
    Finish(usize),
    /// A copy brings pages back.
    Restore,
}

/// The tables of a step on one GPU.
#[derive(Default)]
struct Uploads { tables: StepTables, gathered: Option<Gathered>, tokens: Vec<u64>, sparks: bool }

/// The receive buffers of one of the two places of an attention exchange.
#[derive(Default)]
struct Received {
    queries: [Vec<u64>; 2],
    picks: [Vec<Vec<(u64, usize)>>; 2],
    heads: Vec<u64>,
}

#[derive(Default)]
struct Gpu {
    queue: VecDeque<(usize, Rc<Uploads>, Step)>,
    banks: Banks,
    /// By flight slot, 0 for decode.
    planes: HashMap<usize, Planes>,
    received: [Received; 2],
    joins: [Vec<u64>; 2],
    /// Sent to this GPU, and waited for here.
    sent: HashMap<Flag, usize>,
    seen: HashMap<Flag, usize>,
    /// How many of its own steps, and how many of the other GPU's, are certainly done; and what each flag on its way here says.
    known: [u64; 2],
    carried: HashMap<Flag, VecDeque<[u64; 2]>>,
    /// By row of this GPU's pages (keys or records, bank, slot): this GPU's last step that wrote it, and the other's last that read it.
    wrote: HashMap<(bool, usize, i64), u64>,
    read: HashMap<(bool, usize, i64), u64>,
    turns: Turns,
    /// This GPU's best positions, and its parts for both halves of the heads.
    picks: Vec<Vec<(u64, usize)>>,
    parts: HashMap<Heads, Vec<u64>>,
    restore: Option<Banks>,
}

/// A mistake in how the engine queues a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mistake { OneJoinBuffer, NoMeeting, WholeTail }

/// What a unit leaves on GPU 0.
fn result(planes: &Planes) -> Vec<Out> { (0..planes.logits.len()).map(|row| planes.row(row)).collect() }

#[derive(Default)]
struct Machine { gpus: [Gpu; 2], done: BTreeMap<usize, Vec<Out>>, mistake: Option<Mistake> }

impl Machine {
    fn queue(&mut self, unit: usize, uploads: &[Rc<Uploads>; 2], ops: &[Op], ends: &[Step]) {
        for op in ops {
            for (n, gpu) in self.gpus.iter_mut().enumerate() {
                if n == 1 && op.lead_only() || *op == NOTHING { continue; }
                let steps = match *op {
                    Op::Share if self.mistake == Some(Mistake::NoMeeting) && n == 0 => vec![Step::Share],
                    Op::Share => vec![Step::Share, Step::Wait(Flag::Direct)],
                    Op::Join { join, output } => {
                        let turn = if self.mistake == Some(Mistake::OneJoinBuffer) { 0 } else { gpu.turns.next() };
                        let own = if n == 1 && uploads[n].sparks && matches!(join, Join::Experts { .. }) { Buf::Shared } else { Buf::Half };
                        vec![Step::JoinPush(turn, own), Step::Wait(Flag::Join(turn)), Step::JoinSum(turn, join, own, output)]
                    }
                    Op::Wait { swap, slot } => vec![Step::Wait(Flag::Swap(swap, slot))],
                    ref op => vec![Step::Op(op.clone())],
                };
                gpu.queue.extend(steps.into_iter().map(|step| (unit, uploads[n].clone(), step)));
            }
        }
        for (gpu, uploads) in self.gpus.iter_mut().zip(uploads) { gpu.queue.extend(ends.iter().map(|step| (unit, uploads.clone(), step.clone()))); }
    }

    /// Runs everything that is queued, with GPU `ahead` as far in front of the other one as it can be.
    fn drain(&mut self, ahead: usize) -> Result<()> {
        loop {
            while self.step(ahead)? {}
            if !self.step(1 - ahead)? {
                ensure!(self.gpus.iter().all(|gpu| gpu.queue.is_empty()), "both GPUs wait for each other");
                return Ok(());
            }
        }
    }

    /// Runs the next step of GPU `n`, unless it has none or waits.
    fn step(&mut self, n: usize) -> Result<bool> {
        let Some((_, _, step)) = self.gpus[n].queue.front() else { return Ok(false) };
        if let Step::Wait(flag) = step {
            let flag = *flag;
            let gpu = &mut self.gpus[n];
            let (sent, seen) = (gpu.sent.get(&flag).copied().unwrap_or(0), gpu.seen.entry(flag).or_default());
            if sent <= *seen { return Ok(false); }
            *seen += 1;
            let known = gpu.carried.get_mut(&flag).and_then(VecDeque::pop_front).context("a flag that nobody sent")?;
            for (own, other) in gpu.known.iter_mut().zip(known) { *own = (*own).max(other); }
            gpu.queue.pop_front();
            return Ok(true);
        }
        let (unit, uploads, step) = self.gpus[n].queue.pop_front().expect("a step");
        self.gpus[n].known[n] += 1;
        let mut planes = self.gpus[n].planes.remove(&unit).unwrap_or(Planes { gpu: Some(n), ..Default::default() });
        self.execute(n, &mut planes, &uploads, &step).with_context(|| format!("GPU {n}, unit {unit}: {step:?}"))?;
        if let (Step::Finish(number), 0) = (&step, n) { self.done.insert(*number, result(&planes)); }
        // The buffers keep what is in them for the next unit.
        self.gpus[n].planes.insert(unit, planes);
        Ok(true)
    }

    fn send(&mut self, to: usize, flag: Flag) {
        let known = self.gpus[1 - to].known;
        *self.gpus[to].sent.entry(flag).or_default() += 1;
        self.gpus[to].carried.entry(flag).or_default().push_back(known);
    }

    /// GPU `n` reads a row of `owner`'s pages. However fast either is, the owner must have written it before.
    fn reads(&mut self, n: usize, owner: usize, row: (bool, usize, i64)) -> Result<()> {
        if n == owner { return Ok(()); }
        let known = self.gpus[n].known;
        let wrote = self.gpus[owner].wrote.get(&row).copied().unwrap_or(0);
        ensure!(wrote <= known[owner], "GPU {owner} may still be writing {row:?}");
        self.gpus[owner].read.insert(row, known[n]);
        Ok(())
    }

    /// GPU `n` writes a row of its own pages. The other one must be done with reading it.
    fn writes(&mut self, n: usize, row: (bool, usize, i64)) -> Result<()> {
        let known = self.gpus[n].known;
        ensure!(self.gpus[n].read.get(&row).copied().unwrap_or(0) <= known[1 - n], "GPU {} may still be reading {row:?}", 1 - n);
        self.gpus[n].wrote.insert(row, known[n]);
        Ok(())
    }

    fn execute(&mut self, n: usize, planes: &mut Planes, uploads: &Uploads, step: &Step) -> Result<()> {
        let tables = &uploads.tables;
        let op = match step {
            Step::Op(op) => op,
            Step::Share => {
                if n == 0 {
                    let unit = self.gpus[0].queue.front().map(|(unit, ..)| *unit).context("a unit")?;
                    let hidden = planes.get(Buf::Hidden)?.clone();
                    self.gpus[1].planes.entry(unit).or_insert(Planes { gpu: Some(1), ..Default::default() }).rows.insert(Buf::Hidden, hidden);
                }
                self.send(1 - n, Flag::Direct);
                return Ok(());
            }
            &Step::JoinPush(turn, own) => {
                self.gpus[1 - n].joins[turn] = planes.get(own)?.clone();
                self.send(1 - n, Flag::Join(turn));
                return Ok(());
            }
            &Step::JoinSum(turn, join, own, output) => {
                let sum = planes.get(own)?.iter().zip(&self.gpus[n].joins[turn]).map(|(a, b)| a.wrapping_add(*b));
                let out = match join { Join::Experts { .. } => sum.collect(), Join::Matrix { layer, matrix } => sum.map(|x| egress(layer, matrix, x)).collect() };
                planes.rows.insert(output, out);
                // Encoded O reuses the dead attention plane for its FP32 sum.
                if matches!(join, Join::Matrix { matrix: Matrix::O, .. }) { planes.rows.remove(&Buf::Attention); }
                // Both halves of the next join come from a launch of its own.
                planes.rows.remove(&own);
                return Ok(());
            }
            Step::End => { planes.overwritten(); return Ok(()); }
            Step::Restore => {
                let banks = self.gpus[n].restore.take().context("nothing to restore")?;
                for &(bank, row) in banks.records.keys() { self.writes(n, (false, bank, row))?; }
                for &(bank, row) in banks.keys.keys() { self.writes(n, (true, bank, row))?; }
                self.gpus[n].banks = banks;
                return Ok(());
            }
            Step::Finish(_) => return Ok(()),
            Step::Wait(_) => unreachable!("handled by the caller"),
        };
        match *op {
            Op::ProjectHalf { layer, matrix, input, output } => planes.map(output, &[input], |x| project(Some(n), layer, matrix, x[0])),
            Op::LandExperts { logical, physical } => {
                let (l, p, sent) = planes.out.take().context("no expert call is out")?;
                ensure!((l, p) == (logical, physical), "experts of layer {l} land in layer {logical}");
                // On the cards every GPU computes a part from its own rows and routes; Sparks answer GPU 0.
                if n == 1 && uploads.sparks { return Ok(()); }
                let part = |x: u64| mix(("part", x));
                let out = sent.iter().zip(planes.get(Buf::Shared)?).map(|(&all, &shared)| shared.wrapping_add(match (n, uploads.sparks) {
                    (_, true) => all, (0, false) => all.wrapping_sub(part(all)), _ => part(all) })).collect();
                planes.rows.insert(Buf::Half, out);
                Ok(())
            }
            Op::Push { swap, slot } => {
                match swap {
                    Swap::Queries => self.gpus[1 - n].received[slot].queries[n] = self.gpus[n].received[slot].queries[n].clone(),
                    Swap::Candidates => for to in 0..2 { self.gpus[to].received[slot].picks[n] = self.gpus[n].picks.clone(); },
                    Swap::Heads => self.gpus[1 - n].received[slot].heads = self.gpus[n].parts.get(&Heads::Peer).context("no part")?.clone(),
                }
                self.send(1 - n, Flag::Swap(swap, slot));
                Ok(())
            }
            Op::Gather { bank, keys, second } => {
                let gathered = uploads.gathered.as_ref().context("a gather outside of prefill")?;
                for owner in 0..2 {
                    let mut pages = gathered.history[owner][..gathered.pages(owner, second)].iter().enumerate()
                        .map(|(at, &id)| (id, 2 * at + owner, PAGE_ROWS)).collect::<Vec<_>>();
                    if second { pages.extend(gathered.window[owner].iter().enumerate().map(|(at, &id)| (id, gathered.window_place(owner) + 2 * at, PAGE_ROWS))); }
                    // In rows, as the engine copies it in bytes.
                    let rows = CacheLayout { history_pages: 0, window_pages: 0, page_bytes: PAGE_ROWS, index_page_bytes: 5 * PAGE_ROWS, banks: 0, index_banks: 0, looped: 0..0 };
                    for (_, block) in gathered.tails(if second { 3 } else { 0 }, &rows).filter(|&(of, _)| of == owner) {
                        ensure!(block.from % PAGE_ROWS == 0 && block.to % PAGE_ROWS == 0);
                        let count = if self.mistake == Some(Mistake::WholeTail) { PAGE_ROWS } else { block.bytes };
                        pages.push(((block.from / PAGE_ROWS) as i32, block.to / PAGE_ROWS, count));
                    }
                    for (id, place, rows) in pages {
                        for row in 0..rows as i64 {
                            let (from, to) = (i64::from(id) * 64 + row, place as i64 * 64 + row);
                            // What nobody wrote is no longer what another layer left there.
                            self.reads(n, owner, (false, bank, from))?;
                            let found = self.gpus[owner].banks.records.get(&(bank, from)).copied();
                            let staged = &mut self.gpus[n].banks;
                            match found { Some(x) => { staged.records.insert((STAGED, to), x); } None => { staged.records.remove(&(STAGED, to)); } }
                            let Some(keys) = keys else { continue };
                            self.reads(n, owner, (true, keys, from))?;
                            let found = self.gpus[owner].banks.keys.get(&(keys, from)).copied();
                            let staged = &mut self.gpus[n].banks;
                            match found { Some(x) => { staged.keys.insert((STAGED, to), x); } None => { staged.keys.remove(&(STAGED, to)); } }
                        }
                    }
                }
                Ok(())
            }
            Op::Store { bank, keys, second } => {
                let gathered = uploads.gathered.as_ref().context("a store outside of prefill")?;
                for store in if second { &gathered.store_window[n] } else { &gathered.store_history[n] } {
                    for row in store.first..store.first + store.rows {
                        let (from, to) = ((store.from * 64 + row) as i64, (store.to * 64 + row) as i64);
                        self.writes(n, (false, bank, to))?;
                        if let Some(keys) = keys { self.writes(n, (true, keys, to))?; }
                        let banks = &mut self.gpus[n].banks;
                        let record = *banks.records.get(&(STAGED, from)).context("a staged record nobody wrote")?;
                        banks.records.insert((bank, to), record);
                        if let Some(keys) = keys {
                            let key = *banks.keys.get(&(STAGED, from)).context("a staged key nobody wrote")?;
                            banks.keys.insert((keys, to), key);
                        }
                    }
                }
                Ok(())
            }
            Op::Program { kernel, ref pointers, ref scalars } => {
                let at = |name: &str| pointers.iter().find(|(n, _)| *n == name).map(|&(_, buf)| buf).with_context(|| format!("{kernel:?} has no operand {name}"));
                let gpu = &mut self.gpus[n];
                match kernel {
                    // The queries go right into this GPU's half of the common rows.
                    Kernel::Absorb | Kernel::QueryRope if pointers.iter().any(|(_, buf)| matches!(buf, Buf::OwnQueries { .. })) => {
                        let mut slot = 0;
                        let op = Op::Program { kernel, scalars: scalars.clone(), pointers: pointers.iter().map(|&(name, buf)|
                            (name, if let Buf::OwnQueries { slot: s } = buf { slot = s; Buf::Query } else { buf })).collect() };
                        if kernel == Kernel::QueryRope { planes.rows.insert(Buf::Query, gpu.received[slot].queries[n].clone()); }
                        planes.launch(&mut gpu.banks, &op, tables, &uploads.tokens)?;
                        gpu.received[slot].queries[n] = planes.rows.remove(&Buf::Query).context("no queries")?;
                        Ok(())
                    }
                    Kernel::ScoredTopk => {
                        ensure!(at("table")? == Buf::PageTable && at("lengths")? == Buf::CacheLengths && scalars[3..5] == [Value::Fixed(2), Value::Gpu]);
                        let (bank, stride) = (keys(at("cache")?), tables.sequences[0].history.stride);
                        gpu.picks = (0..tables.rows).map(|row| {
                            let (q, w) = (planes.get(at("q")?)?[row], planes.get(at("weights")?)?[row]);
                            let mut all = (0..tables.cache_lengths[row] as usize).map(|own| {
                                let slot = i64::from(tables.page_table[row * stride + own / 64]) * 64 + (own % 64) as i64;
                                let key = *gpu.banks.keys.get(&(bank, slot)).context("a key nobody wrote")?;
                                Ok((score(q, w, key), (2 * (own / 64) + n) * 64 + own % 64))
                            }).collect::<Result<Vec<_>>>()?;
                            all.sort_unstable();
                            all.truncate(TOPK);
                            Ok(all)
                        }).collect::<Result<_>>()?;
                        Ok(())
                    }
                    Kernel::Merge => {
                        let (Buf::AllScores { slot }, Buf::AllPicks { slot: other }) = (at("scores")?, at("indices")?) else { panic!("a merge of other rows") };
                        ensure!(slot == other && at("table")? == Buf::PageTable && scalars[2] == Value::Gpu);
                        let [first, second] = &gpu.received[slot].picks;
                        ensure!(first.len() == tables.rows && second.len() == tables.rows, "candidates of {} and {} rows", first.len(), second.len());
                        let stride = tables.sequences[0].history.stride;
                        let (mut lists, mut lengths) = (Vec::new(), Vec::new());
                        for (row, (first, second)) in first.iter().zip(second).enumerate() {
                            let mut all = [&first[..], second].concat();
                            all.sort_unstable();
                            let mut own = all.into_iter().take(TOPK).filter(|&(_, p)| p / 64 % 2 == n)
                                .map(|(_, p)| i64::from(tables.page_table[row * stride + p / 128]) * 64 + (p % 64) as i64).collect::<Vec<_>>();
                            lengths.push(own.len() as i32);
                            own.resize(TOPK, -1);
                            lists.push(own);
                        }
                        planes.lists.insert(at("local_slots")?, lists);
                        planes.lengths.insert(at("local_lengths")?, lengths);
                        Ok(())
                    }
                    Kernel::Partial(heads) | Kernel::LoopPartial(heads) => {
                        let Buf::Queries { slot } = at("q")? else { panic!("a part of other queries") };
                        ensure!(at("out")? == Buf::HeadPart(heads) && at("lse")? == Buf::HeadMass(heads));
                        ensure!(matches!(at("indices")?, Buf::LoopRows(_)) == matches!(kernel, Kernel::LoopPartial(_)), "rows of the other width");
                        let of = if heads == Heads::Own { n } else { 1 - n };
                        let (lists, lengths) = (planes.lists.get(&at("indices")?).context("no index rows")?, planes.lengths.get(&at("lengths")?).context("no lengths")?);
                        let (bank, q) = (records(at("cache")?), &gpu.received[slot].queries[of]);
                        ensure!(q.len() == tables.rows, "queries of {} rows", q.len());
                        let part = (0..tables.rows).map(|row| lists[row][..lengths[row] as usize].iter().filter(|&&slot| slot >= 0).try_fold(0u64, |sum, &slot| {
                            let record = gpu.banks.records.get(&(bank, slot)).with_context(|| format!("record {slot} of bank {bank} nobody wrote"))?;
                            Ok(sum.wrapping_add(mix(("read", q[row], record))))
                        })).collect::<Result<_>>()?;
                        gpu.parts.insert(heads, part);
                        Ok(())
                    }
                    Kernel::Combine => {
                        let part = |name: &str, mass: &str, wanted: usize| {
                            let (Buf::PartOf { gpu: of, slot }, Buf::MassOf { gpu: other, slot: place }) = (at(name)?, at(mass)?) else { panic!("a sum of other parts") };
                            ensure!((of, other, slot) == (wanted, wanted, place), "parts in another order");
                            Ok(if of == n { gpu.parts.get(&Heads::Own).context("no part")? } else { &gpu.received[slot].heads })
                        };
                        let sum = part("o0", "l0", 0)?.iter().zip(part("o1", "l1", 1)?).map(|(a, b)| a.wrapping_add(*b)).collect::<Vec<_>>();
                        ensure!(sum.len() == tables.rows, "parts of {} rows", sum.len());
                        planes.rows.insert(at("out")?, sum);
                        gpu.parts.remove(&Heads::Own);
                        Ok(())
                    }
                    _ => planes.launch(&mut gpu.banks, op, tables, &uploads.tokens),
                }
            }
            ref op => planes.launch(&mut self.gpus[n].banks, op, tables, &uploads.tokens),
        }
    }
}

/// Requests on two GPUs.
struct Pair {
    layout: Layout,
    pool: WindowPool,
    machine: Machine,
    ahead: usize,
    sparks: bool,
    texts: Vec<Vec<u64>>,
    models: Vec<Reference>,
    units: usize,
}

struct Units<'m> { ops: &'m [Op], machine: &'m mut Machine, layout: Layout, tokens: Vec<u64>, sparks: bool, units: usize }

impl Runner for Units<'_> {
    type Frame = (usize, [Rc<Uploads>; 2]);
    fn route(&self, _: usize) -> FfnRoute { if self.sparks { FfnRoute::Spark } else { FfnRoute::Local } }
    fn begin(&mut self, unit: &Unit, window: &WindowPool, spans: &[Span<'_>], _: &[usize]) -> Result<Self::Frame> {
        let windows = 2 * window.geometry().pool_pages(spans.len(), 128);
        let gathered = Gathered::new(&self.layout, window, spans, STAGING..STAGING + windows)?;
        let uploads = Rc::new(Uploads { tables: gathered.tables.clone(), gathered: Some(gathered), tokens: self.tokens[unit.rows.clone()].to_vec(), sparks: self.sparks });
        Ok((unit.index, [uploads.clone(), uploads]))
    }
    fn run(&mut self, unit: &Unit, (_, uploads): &mut Self::Frame, ops: std::ops::Range<usize>) -> Result<()> {
        self.machine.queue(1 + unit.slot, uploads, &self.ops[ops], &[Step::End]);
        Ok(())
    }
    fn finish(&mut self, unit: &Unit, (number, uploads): Self::Frame) -> Result<()> {
        self.machine.queue(1 + unit.slot, &uploads, &[], &[Step::Finish(self.units + number)]);
        Ok(())
    }
}

fn list(phase: Phase) -> Schedule { Schedule::pair(&cfg(), &LayerPlan::new(&cfg()), &TAPS, phase) }

#[test]
fn saved_selections_share_a_local_graph_with_peer_attention() {
    use crate::families::glm54::graphs;
    let schedule = list(Phase::Decode);
    let sections = graphs::sections(&schedule);
    let mut saved = 0;
    for (at, op) in schedule.ops.iter().enumerate() {
        if !matches!(op, Op::Program { kernel: Kernel::LoopIndices, .. }) { continue; }
        saved += 1;
        let section = sections.iter().find(|s| s.ops.contains(&at)).expect("saved selection outside a graph");
        assert!(section.reads_table);
        assert_eq!(section.ops, at - 1..at + 2);
        assert!(matches!(&schedule.ops[at - 3..=at + 2], [
            Op::Wait { swap: Swap::Candidates, slot: candidates },
            Op::Wait { swap: Swap::Queries, slot: queries },
            Op::Program { kernel: Kernel::Merge, .. }, _,
            Op::Program { kernel: Kernel::Partial(Heads::Peer), .. },
            Op::Push { swap: Swap::Heads, slot: heads },
        ] if candidates == queries && queries == heads));
    }
    assert_eq!(saved, 7);
}

impl Pair {
    fn new(slots: usize, ahead: usize, sparks: bool) -> Self {
        let geometry = WindowPages::new(&cfg(), 2);
        let layout = Layout { history_pages: 8 * slots, context: 1024, topk: TOPK, decode_rows: 128 };
        let pool = WindowPool::new(geometry, slots, layout.first_window_page(), geometry.pool_pages(slots, 256)).unwrap();
        let model = Reference { pair: true, ..Default::default() };
        Self { layout, pool, machine: Machine::default(), ahead, sparks, texts: vec![Vec::new(); slots], models: vec![model; slots], units: 0 }
    }

    /// Ids of the shared pool: page `n` has an id of `n`'s parity.
    fn pages(&self, slot: usize) -> Vec<u32> { (0..16).map(|n| (2 * (n / 2 * self.texts.len() + slot) + n % 2) as u32).collect() }

    fn commit(&mut self, slot: usize, tokens: &[u64]) -> Result<()> {
        for &token in tokens {
            self.models[slot].row(token, [self.texts[slot].len() as i32; 3]);
            self.texts[slot].push(token);
        }
        self.pool.commit(slot, self.texts[slot].len())
    }

    fn step(&mut self, ops: &[Op], parts: &[(usize, Vec<u64>)], bucket: usize) -> Result<Vec<Out>> {
        for (slot, tokens) in parts { self.pool.reserve(*slot, self.texts[*slot].len(), tokens.len())?; }
        let (pages, rope) = (parts.iter().map(|&(slot, _)| self.pages(slot)).collect::<Vec<_>>(), RopePositions::default());
        let spans = parts.iter().zip(&pages).map(|((slot, tokens), pages)| Span { slot: *slot, pages, start: self.texts[*slot].len(),
            rows: tokens.len(), rope: &rope }).collect::<Vec<_>>();
        let tokens = parts.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect::<Vec<_>>();
        let uploads = [0, 1].map(|gpu| Rc::new(Uploads { gathered: None, tokens: tokens.clone(), sparks: self.sparks,
            tables: StepTables::decode(&self.layout, &self.pool, &spans, bucket, gpu).unwrap() }));
        self.units += 1;
        self.machine.queue(0, &uploads, ops, &[Step::End, Step::Finish(self.units)]);
        self.machine.drain(self.ahead)?;
        self.machine.done.remove(&self.units).context("the step has no result")
    }

    fn prefill(&mut self, schedule: &Schedule, slot: usize, tokens: &[u64]) -> Result<Vec<Out>> {
        self.packed(schedule, &[(slot, tokens)])
    }

    fn packed(&mut self, schedule: &Schedule, parts: &[(usize, &[u64])]) -> Result<Vec<Out>> {
        let pages = parts.iter().map(|&(slot, _)| self.pages(slot)).collect::<Vec<_>>();
        let rope = RopePositions::default();
        let spans = parts.iter().zip(&pages).map(|(&(slot, tokens), pages)| Span { slot, pages,
            start: self.texts[slot].len(), rows: tokens.len(), rope: &rope }).collect::<Vec<_>>();
        let tokens = parts.iter().flat_map(|&(_, tokens)| tokens.iter().copied()).collect();
        self.units += 1;
        let mut units = Units { ops: &schedule.ops, machine: &mut self.machine, layout: self.layout, tokens, sparks: self.sparks,
            units: self.units };
        prefill::run(&mut units, schedule, &mut self.pool, &spans, &Limits { rows: 128, waves: 2, logit_rows: 128 }, 1)?;
        self.units += 100;
        self.machine.drain(self.ahead)?;
        let done = std::mem::take(&mut self.machine.done);
        for &(slot, tokens) in parts { self.commit(slot, tokens)?; }
        Ok(done.into_values().flatten().collect())
    }
}

/// Drafts with rejected rows for three sequences on both sides of every page border.
#[test]
fn decode_on_two_gpus_is_the_model() {
    let schedule = list(Phase::Decode);
    for (ahead, sparks) in [(0, true), (1, false)] {
        let (mut pair, mut random) = (Pair::new(3, ahead, sparks), Random(7));
        for step in 0..16u64 {
            let parts = (0..3).map(|slot| (slot, (0..1 + random.below(40) as u64).map(|n| step * 1000 + n).collect::<Vec<_>>())).collect::<Vec<_>>();
            let planes = pair.step(&schedule.ops, &parts, 128).unwrap();
            let mut row = 0;
            for (slot, tokens) in &parts {
                let (start, kept) = (pair.texts[*slot].len(), random.below(tokens.len() + 1));
                pair.commit(*slot, &tokens[..kept]).unwrap();
                for n in 0..kept { assert_eq!(planes[row + n], pair.models[*slot].out[start + n], "step {step} slot {slot}"); }
                row += tokens.len();
            }
        }
    }
}

/// Prefill in overlapping units from anywhere in a page, decode after it, and prefill after that.
fn prefill_and_decode(pair: &mut Pair, prefill: &Schedule, decode: &Schedule) -> Result<()> {
    for (n, rows) in [345, 1, 300].into_iter().enumerate() {
        for slot in 0..2 {
            let start = pair.texts[slot].len();
            let tokens = (0..rows as u64).map(|p| p * 3 + (n + slot) as u64).collect::<Vec<_>>();
            let out = pair.prefill(prefill, slot, &tokens)?;
            ensure!(out == pair.models[slot].out[start..], "prefill {n} of slot {slot}");
        }
        for step in 0..3 {
            let parts = [(0, vec![step, 5, 6]), (1, vec![step + 9])];
            let planes = pair.step(&decode.ops, &parts, 64)?;
            // The last draft of slot 0 is rejected.
            for (slot, kept, row) in [(0, 2, 0), (1, 1, 3)] {
                let start = pair.texts[slot].len();
                pair.commit(slot, &parts[slot].1[..kept])?;
                for n in 0..kept { ensure!(planes[row + n] == pair.models[slot].out[start + n], "decode after prefill {n}"); }
            }
        }
    }
    Ok(())
}

#[test]
fn packed_prefill_after_restore_then_decode() -> Result<()> {
    let (prefill, decode) = (list(Phase::Prefill), list(Phase::Decode));
    for (ahead, sparks) in [(0, true), (1, true), (0, false), (1, false)] {
        let mut pair = Pair::new(4, ahead, sparks);
        for (slot, len) in [(0, 65), (1, 127), (2, 63)] {
            pair.prefill(&prefill, slot, &(0..len as u64).collect::<Vec<_>>())?;
            // One live page per owner, so restoring the map reuses the snapshot bytes in place.
            let saved = pair.pool.pages(slot)?.collect::<Vec<_>>();
            pair.pool.restore(slot, len)?;
            assert_eq!(pair.pool.pages(slot)?.collect::<Vec<_>>(), saved);
        }
        let parts: [(usize, &[u64]); 4] = [(2, &[9, 8]), (1, &[7; 69]), (3, &[55]), (0, &[2; 43])];
        let out = pair.packed(&prefill, &parts)?;
        let mut first = 0;
        for (slot, tokens) in parts {
            let end = pair.texts[slot].len();
            assert_eq!(out[first..first + tokens.len()], pair.models[slot].out[end - tokens.len()..]);
            first += tokens.len();
        }
        let next = [(0, vec![1]), (3, vec![2]), (1, vec![3]), (2, vec![4])];
        let out = pair.step(&decode.ops, &next, 64)?;
        for (row, (slot, tokens)) in next.iter().enumerate() {
            pair.commit(*slot, tokens)?;
            assert_eq!(&out[row], pair.models[*slot].out.last().unwrap());
        }
    }
    Ok(())
}

#[test]
fn packed_prefill_with_rolled_windows_in_both_orders() -> Result<()> {
    let (prefill, decode) = (list(Phase::Prefill), list(Phase::Decode));
    for ahead in [0, 1] {
        let mut pair = Pair::new(2, ahead, true);
        // The two windows start on different owners. Neither starts at logical page zero.
        for (slot, len) in [(0, 319), (1, 383)] {
            let tokens = (0..len).map(|n| n + 1000 * slot as u64).collect::<Vec<_>>();
            pair.prefill(&prefill, slot, &tokens)?;
        }
        for parts in [[(0, &[3; 67][..]), (1, &[4; 5][..])], [(1, &[5; 61]), (0, &[6; 1])]] {
            let out = pair.packed(&prefill, &parts)?;
            let mut first = 0;
            for (slot, tokens) in parts {
                let end = pair.texts[slot].len();
                assert_eq!(out[first..first + tokens.len()], pair.models[slot].out[end - tokens.len()..]);
                first += tokens.len();
            }
        }
        let next = [(1, vec![8]), (0, vec![9])];
        let out = pair.step(&decode.ops, &next, 64)?;
        for (row, (slot, tokens)) in next.iter().enumerate() {
            pair.commit(*slot, tokens)?;
            assert_eq!(&out[row], pair.models[*slot].out.last().unwrap());
        }
    }
    Ok(())
}

#[test]
fn prefill_on_two_gpus_is_the_model() {
    let (prefill, decode) = (list(Phase::Prefill), list(Phase::Decode));
    for (ahead, sparks) in [(0, true), (1, true), (0, false), (1, false)] {
        prefill_and_decode(&mut Pair::new(2, ahead, sparks), &prefill, &decode).unwrap();
    }
}

/// Every kind of launch and exchange, in the first layers, around the borders of the cycles and at the end.
#[test]
fn a_missing_step_is_noticed_on_two_gpus() {
    let right = |phase, ops: &[Op]| (0..2).all(|ahead| [true, false].into_iter().all(|sparks| {
        let mut pair = Pair::new(1, ahead, sparks);
        let start = (0..150).collect::<Vec<u64>>();
        let same = |pair: &mut Pair, out: Result<Vec<Out>>| { let at = pair.models[0].out.len(); out.is_ok_and(|out| !out.is_empty() && out == pair.models[0].out[at - out.len()..]) };
        match phase {
            Phase::Prefill => {
                let schedule = Schedule { ops: ops.to_vec(), ..list(phase) };
                let out = pair.prefill(&schedule, 0, &start);
                same(&mut pair, out) && { let out = pair.prefill(&schedule, 0, &start); same(&mut pair, out) }
            }
            Phase::Decode => [&start[..100], &start[100..]].into_iter().all(|tokens| {
                let out = pair.step(ops, &[(0, tokens.to_vec())], 128).map(|mut out| { out.truncate(tokens.len()); out });
                pair.commit(0, tokens).unwrap();
                same(&mut pair, out)
            }),
        }
    }));
    for phase in [Phase::Decode, Phase::Prefill] {
        let schedule = list(phase);
        assert!(right(phase, &schedule.ops));
        let parts = [0, 3, 26, 27, 54, 55, 82, 105].map(|n| schedule.layers[n].front.start..schedule.layers[n].land.end.max(schedule.layers[n].front.end));
        let mut unnoticed = Vec::new();
        for skip in parts.into_iter().flatten().chain(schedule.entry.clone()).chain(schedule.exit.clone()) {
            let mut ops = schedule.ops.clone();
            // The places in the list stay the same.
            ops[skip] = NOTHING;
            if right(phase, &ops) { unnoticed.push((skip, &schedule.ops[skip])); }
        }
        assert!(unnoticed.is_empty(), "{phase:?}: nobody misses {unnoticed:?}");
    }
}

/// Mistakes that only show when one GPU is ahead.
#[test]
fn wrong_order_between_the_gpus_is_noticed() {
    let (prefill, decode) = (list(Phase::Prefill), list(Phase::Decode));
    let noticed = |mistake, prefill: &Schedule| (0..2).any(|ahead| {
        let mut pair = Pair::new(2, ahead, true);
        pair.machine.mistake = mistake;
        prefill_and_decode(&mut pair, prefill, &decode).is_err()
    });
    assert!(!noticed(None, &prefill));
    assert!(noticed(Some(Mistake::OneJoinBuffer), &prefill), "one buffer for all joins");
    assert!(noticed(Some(Mistake::WholeTail), &prefill), "a page is read while its owner stores rows into it");
}

/// A restored request whose length ends inside of a page: the copies of its rows are queued on the owner's GPU, behind all that
/// is queued there and in front of what comes next, as `PrefixCopies` orders them. The unit after them reads these rows on
/// both GPUs. What makes GPU 0 wait is only that the GPUs meet at the start of a unit.
#[test]
fn a_unit_waits_for_a_restore_on_the_other_gpu() {
    let prefill = list(Phase::Prefill);
    for (length, rows) in [(65, 1), (100, 1), (127, 1), (127, 3), (200, 3), (30, 1)] {
        for ahead in 0..2 {
            let restored = |mistake| {
                let mut pair = Pair::new(1, ahead, true);
                pair.prefill(&prefill, 0, &(0..length).collect::<Vec<_>>()).unwrap();
                for gpu in &mut pair.machine.gpus {
                    gpu.restore = Some(std::mem::take(&mut gpu.banks));
                    gpu.queue.push_back((0, Rc::default(), Step::Restore));
                }
                pair.machine.mistake = mistake;
                let start = pair.texts[0].len();
                let out = pair.prefill(&prefill, 0, &(0..rows).collect::<Vec<_>>())?;
                ensure!(out == pair.models[0].out[start..], "other rows");
                Ok(())
            };
            restored(None).unwrap();
            // GPU 1 has rows from the second page on. If it is ahead, all rows are right by chance, and only the order is wrong.
            let error = restored(Some(Mistake::NoMeeting)).err().map(|error| format!("{error:#}"));
            assert_eq!(error.is_some(), length > 64, "{length} rows, GPU {ahead} ahead: {error:?}");
            assert!(ahead == 0 || error.is_none_or(|error| error.contains("GPU 1 may still be writing")), "{length} rows");
        }
    }
}

/// Both GPUs have the whole residual stream, with the same bits, up to the last norm. Only GPU 0 runs that, and it adds what the
/// last layer gives. So after a whole step the two streams differ by just that.
#[test]
fn only_the_last_norm_makes_the_residual_streams_differ() {
    let same = |pair: &Pair, unit: usize| {
        let of = |gpu: usize, buf| pair.machine.gpus[gpu].planes[&unit].rows[&buf].clone();
        let (delta, streams) = (of(0, Buf::Delta), [of(0, Buf::Hidden), of(1, Buf::Hidden)]);
        assert_eq!(delta, of(1, Buf::Delta));
        assert_ne!(streams[0], streams[1]);
        assert_eq!(streams[0], streams[1].iter().zip(&delta).map(|(row, delta)| row.wrapping_add(*delta)).collect::<Vec<_>>());
    };
    for ahead in 0..2 {
        let mut pair = Pair::new(1, ahead, false);
        pair.prefill(&list(Phase::Prefill), 0, &(0..100).collect::<Vec<_>>()).unwrap();
        same(&pair, 1);
        pair.step(&list(Phase::Decode).ops, &[(0, vec![7, 8, 9])], 128).unwrap();
        same(&pair, 0);
    }
}
