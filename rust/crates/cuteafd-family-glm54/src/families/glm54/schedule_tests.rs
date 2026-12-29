//! The launch list on a machine of hashes, against a model written from the reference and not from the list. A row
//! plane holds one number per row, a record one number per slot. Every operand a launch reads goes into what it
//! writes, so a wrong operand, order or slot changes the logits, and reading what nobody wrote is an error.
use super::*;
use crate::families::glm54::{prefill::{self, Limits, Runner}, tables::{Layout, Span, StepTables}, window::WindowPool};
use crate::shared::prefill_pipeline::{FfnRoute, Unit};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::{testing, window::PAGE_ROWS, WindowPages};
use cuteafd_loader_io::media::rope::{ImageSpan, RopePositions};
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

const TAPS: [usize; 5] = [82, 88, 94, 100, 106];
/// Small, so that the indexers have something to choose even in short texts.
const TOPK: usize = 3;

fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&testing::config()).unwrap() }

fn schedule() -> Schedule {
    let cfg = cfg();
    Schedule::new(&cfg, &LayerPlan::new(&cfg), &TAPS)
}

fn mix(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn norm(weight: Weight, x: u64) -> u64 { mix(("norm", weight, x)) }
/// On two GPUs, `gpu` has a half of its own of the matrices that belong to heads and MLPs.
fn project(gpu: Option<usize>, layer: usize, matrix: Matrix, x: u64) -> u64 {
    let gpu = gpu.filter(|_| matches!(matrix, Matrix::QB | Matrix::O | Matrix::Gate | Matrix::Up | Matrix::Down));
    mix(("project", gpu, layer, matrix, x))
}
/// The output transform after the sum of two halves.
fn egress(layer: usize, matrix: Matrix, x: u64) -> u64 { mix(("egress", layer, matrix, x)) }
fn rope(position: [i32; 3]) -> u64 { mix(("rope", position)) }
fn score(q: u64, weights: u64, key: u64) -> u64 { mix(("score", q, weights, key)) }

/// What a row leaves behind: the logits and the states a drafter reads.
type Out = (u64, BTreeMap<usize, u64>);

/// The model row by row, by position and with every key and value kept, as the reference computes it.
#[derive(Default, Clone)]
struct Reference {
    /// The model computed in two halves.
    pair: bool,
    /// By logical layer, then position.
    records: Vec<Vec<u64>>,
    keys: Vec<Vec<u64>>,
    out: Vec<Out>,
}

impl Reference {
    fn row(&mut self, token: u64, rope_position: [i32; 3]) {
        let gpus = if self.pair { vec![Some(0), Some(1)] } else { vec![None] };
        let whole = |f, matrix, sum| if self.pair { egress(f, matrix, sum) } else { sum };
        let p = self.out.len();
        self.records.resize(106, Vec::new());
        self.keys.resize(106, Vec::new());
        let angle = rope(rope_position);
        let mut h = mix(("embed", token));
        let mut lists: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let (mut entry, mut beta) = (0, 0);
        let mut taps = BTreeMap::new();
        for logical in 0..106 {
            let f = match logical { 0..=53 => logical, 54..=81 => logical - 28, _ => logical - 28 };
            if logical == 54 || logical == 82 { h = mix(("blend", entry, beta, h)); }
            if logical == 26 || logical == 54 {
                let cycle = usize::from(logical == 54);
                (entry, beta) = (h, mix(("gate", Weight::LoopGate(cycle), Weight::LoopGateBias(cycle), h)));
            }
            if TAPS.contains(&logical) { taps.insert(logical, h); }
            let x = norm(Weight::InputNorm(f), h);
            let (qa, kva) = (project(None, f, Matrix::QA, x), project(None, f, Matrix::KvA, x));
            let residual = mix(("q_resid", qa, Weight::QNorm(f)));
            self.records[logical].push(mix(("record", kva, Weight::KvNorm(f), angle)));
            let second = (54..82).contains(&logical);
            if !second && (f < 3 || f % 4 == 2) {
                let kw = project(None, f, Matrix::IndexKw, x);
                self.keys[logical].push(mix(("key", kw, Weight::IndexNorm(f), Weight::IndexNormBias(f), angle)));
                let (iq, weights) = (mix(("iq", project(None, f, Matrix::IndexQ, residual), angle)), mix(("weights", kw)));
                let mut all = (0..=p).map(|at| (score(iq, weights, self.keys[logical][at]), at)).collect::<Vec<_>>();
                all.sort_unstable();
                lists.insert(logical, all.into_iter().take(TOPK).map(|(_, at)| at).collect());
            }
            let attend = |gpu| {
                let q = project(gpu, f, Matrix::QB, residual);
                let query = mix(("query", mix(("absorb", q, Weight::KeyUp(f))), q, angle));
                let read = |record: u64| mix(("read", query, record));
                let attended = if second {
                    // The first cycle's choice for this layer from the first cycle's keys, and the window from its own.
                    let list = lists.range(..=logical - 28).next_back().unwrap().1;
                    let first = list.iter().map(|&at| read(self.records[logical - 28][at]));
                    let own = ((p + 1).saturating_sub(128)..=p).map(|at| read(self.records[logical][at]));
                    first.chain(own).fold(0, u64::wrapping_add)
                } else {
                    lists.range(..=logical).next_back().unwrap().1.iter()
                        .fold(0, |sum: u64, &at| sum.wrapping_add(read(self.records[logical][at])))
                };
                project(gpu, f, Matrix::O, mix(("values", attended, Weight::ValueUp(f))))
            };
            h = h.wrapping_add(whole(f, Matrix::O, gpus.iter().map(|&gpu| attend(gpu)).fold(0, u64::wrapping_add)));
            let x = norm(Weight::PostNorm(f), h);
            let mlp = |shared: bool| gpus.iter().map(|&gpu| project(gpu, f, Matrix::Down,
                mix(("swiglu", shared, project(gpu, f, Matrix::Gate, x), project(gpu, f, Matrix::Up, x))))).fold(0, u64::wrapping_add);
            h = h.wrapping_add(if f < 3 { whole(f, Matrix::Down, mlp(false)) } else {
                let routes = mix(("routes", mix(("router", x, Weight::Router(f)))));
                mix(("experts", f, mix(("fp8", x)), routes)).wrapping_add(mlp(true))
            });
        }
        taps.insert(106, h);
        self.out.push((mix(("head", norm(Weight::FinalNorm, h))), taps));
    }
}

/// The row planes of the decode workspace or of one prefill slot.
#[derive(Default)]
struct Planes {
    /// Of two.
    gpu: Option<usize>,
    rows: HashMap<Buf, Vec<u64>>,
    /// The halves of `RankRows`.
    ranks: [Vec<u64>; 2],
    /// The halves of `IndexKw` when `indexer.wk` is encoded separately from `weights_proj`.
    index_kw_halves: [Vec<u64>; 2],
    lists: HashMap<Buf, Vec<Vec<i64>>>,
    lengths: HashMap<Buf, Vec<i32>>,
    /// The expert call that is out.
    out: Option<(usize, usize, Vec<u64>)>,
    taps: BTreeMap<usize, Vec<u64>>,
    logits: Vec<u64>,
}

/// The staging buffer of a GPU, among its banks.
const STAGED: usize = usize::MAX;

fn records(buf: Buf) -> usize { match buf { Buf::Records(bank) => bank, Buf::StagedRecords => STAGED, _ => panic!("{buf:?} has no records") } }
fn keys(buf: Buf) -> usize { match buf { Buf::IndexKeys(bank) => bank, Buf::StagedKeys => STAGED, _ => panic!("{buf:?} has no keys") } }

/// Keys and values, by bank and row slot.
#[derive(Default)]
struct Banks {
    records: HashMap<(usize, i64), u64>,
    keys: HashMap<(usize, i64), u64>,
    /// Only with BMS records.
    open: Option<bms::Open>,
}

impl Planes {
    fn get(&self, buf: Buf) -> Result<&Vec<u64>> { self.rows.get(&buf).with_context(|| format!("{buf:?} was never written")) }

    fn map(&mut self, output: Buf, inputs: &[Buf], f: impl Fn(&[u64]) -> u64) -> Result<()> {
        let inputs = inputs.iter().map(|&buf| self.get(buf)).collect::<Result<Vec<_>>>()?;
        let out = (0..inputs[0].len()).map(|row| f(&inputs.iter().map(|plane| plane[row]).collect::<Vec<_>>())).collect();
        self.rows.insert(output, out);
        Ok(())
    }

    fn launch(&mut self, banks: &mut Banks, op: &Op, tables: &StepTables, tokens: &[u64]) -> Result<()> {
        let (kernel, pointers, scalars) = match op {
            Op::Program { kernel, pointers, scalars } => (*kernel, pointers, scalars),
            Op::Embed => {
                self.rows.insert(Buf::Hidden, (0..tables.rows).map(|r| mix(("embed", tokens.get(r).copied().unwrap_or(0)))).collect());
                return Ok(());
            }
            &Op::Project { layer, matrix, input, output } => {
                let gpu = self.gpu;
                return self.map(output, &[input], |x| project(gpu, layer, matrix, x[0]));
            }
            &Op::ProjectPair { layer, matrices, input, outputs } => {
                let gpu = self.gpu;
                for n in 0..2 { self.map(outputs[n], &[input], |x| project(gpu, layer, matrices[n], x[0]))?; }
                return Ok(());
            }
            Op::PackRows { target, columns } => {
                let slot = usize::from(columns.start > 0);
                let src = self.get(Buf::Stage)?.clone();
                match target {
                    Buf::RankRows => self.ranks[slot] = src,
                    Buf::IndexKw => {
                        self.index_kw_halves[slot] = src;
                        if slot == 1 {
                            let joined = self.index_kw_halves[0]
                                .iter()
                                .zip(&self.index_kw_halves[1])
                                .map(|(k, w)| mix(("kw_pack", k, w)))
                                .collect();
                            self.rows.insert(Buf::IndexKw, joined);
                        }
                    }
                    other => anyhow::bail!("unexpected PackRows target {other:?}"),
                }
                return Ok(());
            }
            Op::SelectRoutes { .. } => return self.map(Buf::RouteIds, &[Buf::RouterLogits], |x| mix(("routes", x[0]))),
            &Op::SendExperts { logical, physical } => {
                ensure!(self.out.is_none(), "two expert calls are out");
                let (x, routes) = (self.get(Buf::Wire)?, self.get(Buf::RouteIds)?);
                let sent = x.iter().zip(routes).map(|(x, routes)| mix(("experts", physical, x, routes))).collect();
                self.out = Some((logical, physical, sent));
                return Ok(());
            }
            &Op::LandExperts { logical, physical } => {
                let (l, p, sent) = self.out.take().context("no expert call is out")?;
                ensure!((l, p) == (logical, physical), "experts of layer {l} land in layer {logical}");
                let shared = self.get(Buf::Shared)?;
                let sum = sent.iter().zip(shared).map(|(a, b)| a.wrapping_add(*b)).collect();
                self.rows.insert(Buf::Delta, sum);
                return Ok(());
            }
            &Op::Tap { boundary } => { self.taps.insert(boundary, self.get(Buf::Hidden)?.clone()); return Ok(()); }
            Op::Head => { self.logits = self.get(Buf::Input)?.iter().map(|&x| mix(("head", x))).collect(); return Ok(()); }
            &Op::Seal { bank, second, after } => return banks.seal_unit(bank, second, after),
            other => anyhow::bail!("{other:?} takes two GPUs"),
        };
        let at = |name: &str| pointers.iter().find(|(n, _)| *n == name).map(|&(_, buf)| buf)
            .with_context(|| format!("{kernel:?} has no operand {name}"));
        let weight = |name: &str| at(name).map(|buf| match buf { Buf::Weight(w) => w, _ => panic!("{name} is no weight") });
        let slots = |name: &str| at(name).map(|buf| match buf {
            Buf::HistorySlots => &tables.history_slots,
            Buf::WindowSlots => &tables.window_slots,
            other => panic!("{other:?} are no slots"),
        });
        let fixed = |n: usize| match scalars[n] { Value::Fixed(value) => value, other => panic!("{other:?} is not fixed") };
        match kernel {
            Kernel::RopeRows => {
                ensure!(at("cos_sin")? == Buf::CosSin && at("axes")? == Buf::Axes && at("rope_positions")? == Buf::RopePositions);
                let rows = tables.rope_positions.chunks_exact(3).map(|p| rope([p[0], p[1], p[2]])).collect();
                self.rows.insert(at("cos_sin_rows")?, rows);
            }
            Kernel::Norm => {
                let (residual, w) = (at("residual")?, weight("weight")?);
                if fixed(1) == 1 { self.map(residual, &[residual, at("delta0")?], |x| x[0].wrapping_add(x[1]))?; }
                self.map(at("out")?, &[residual], |x| norm(w, x[0]))?;
            }
            Kernel::LoopBoundary => {
                let (h, entry, beta) = (at("residual")?, at("cycle_input")?, at("beta")?);
                if fixed(1) == 1 { self.map(h, &[h, at("delta0")?], |x| x[0].wrapping_add(x[1]))?; }
                if fixed(2) > 0 { self.map(h, &[entry, beta, h], |x| mix(("blend", x[0], x[1], x[2])))?; }
                if fixed(2) < 2 {
                    self.map(entry, &[h], |x| x[0])?;
                    let (w, b) = (weight("gate_w")?, weight("gate_b")?);
                    self.map(beta, &[h], |x| mix(("gate", w, b, x[0])))?;
                }
            }
            Kernel::RankPack => {
                let angle = self.angles(&at)?;
                let bank = records(at("cache")?);
                let (q, kv) = (weight("q_norm")?, weight("kv_norm")?);
                ensure!(self.ranks.iter().all(|half| half.len() == tables.rows), "half of RankRows was never written");
                for (row, &slot) in slots("slots")?.iter().enumerate() {
                    banks.records.insert((bank, slot), mix(("record", self.ranks[1][row], kv, angle[row])));
                }
                if banks.open.is_some() { banks.write_open(bank, at("staging")?, slots("slots")?)?; }
                let out = self.ranks[0].iter().map(|&x| mix(("q_resid", x, q))).collect();
                self.rows.insert(at("q_resid")?, out);
            }
            Kernel::Absorb => { let w = weight("w")?; self.map(at("out")?, &[at("a")?], |x| mix(("absorb", x[0], w)))?; }
            Kernel::QueryRope => {
                self.rows.insert(Buf::RowIndex, self.angles(&at)?);
                let query = at("query")?;
                self.map(query, &[query, at("q")?, Buf::RowIndex], |x| mix(("query", x[0], x[1], x[2])))?;
                self.rows.remove(&Buf::RowIndex);
            }
            Kernel::IndexPost => {
                let angle = self.angles(&at)?;
                let bank = keys(at("cache")?);
                let (kw, iq) = (self.get(at("kw")?)?.clone(), self.get(at("iq")?)?.clone());
                for (row, &slot) in slots("slots")?.iter().enumerate() {
                    banks.keys.insert((bank, slot), mix(("key", kw[row], weight("k_weight")?, weight("k_bias")?, angle[row])));
                }
                self.rows.insert(at("q_fp8")?, iq.iter().zip(&angle).map(|(q, a)| mix(("iq", q, a))).collect());
                self.rows.insert(at("head_weights")?, kw.iter().map(|x| mix(("weights", x))).collect());
            }
            Kernel::IndexTopk => {
                ensure!(at("page_table")? == Buf::PageTable && at("cache_lengths")? == Buf::CacheLengths);
                let bank = keys(at("index_k_cache")?);
                let mut lists = vec![Vec::new(); tables.rows];
                for shape in &tables.sequences {
                    for row in shape.first..shape.first + shape.rows {
                        let table = &tables.page_table[shape.history.offset + (row - shape.first) * shape.history.stride..];
                        let (q, w) = (self.get(at("q_fp8")?)?[row], self.get(at("weights")?)?[row]);
                        let mut all = Vec::new();
                        for position in 0..tables.cache_lengths[row] as usize {
                            ensure!(position / PAGE_ROWS < shape.history.width, "position {position} past the table");
                            let slot = i64::from(table[position / PAGE_ROWS]) * 64 + (position % PAGE_ROWS) as i64;
                            all.push((score(q, w, *banks.keys.get(&(bank, slot)).context("a key nobody wrote")?), slot));
                        }
                        all.sort_unstable();
                        lists[row] = all.into_iter().take(TOPK).map(|(_, slot)| slot).collect();
                        lists[row].resize(TOPK, -1);
                    }
                }
                self.lists.insert(at("output_indices")?, lists);
            }
            Kernel::LoopIndices => {
                ensure!(at("positions")? == Buf::Positions && at("window_pages")? == Buf::WindowTable && at("topk_lengths")? == Buf::TopkLengths);
                let topk = self.lists.get(&at("topk")?).context("no selection")?;
                let topk_lengths = self.lengths.get(&Buf::TopkLengths).unwrap_or(&tables.topk_lengths);
                let (mut lists, mut lengths) = (Vec::new(), Vec::new());
                for shape in &tables.sequences {
                    for row in shape.first..shape.first + shape.rows {
                        let table = &tables.window_table[shape.window.offset + (row - shape.first) * shape.window.stride..];
                        let p = tables.positions[row] as usize;
                        let mut list = topk[row][..topk_lengths[row] as usize].to_vec();
                        for position in (p + 1).saturating_sub(128)..=p {
                            let page = i64::from(table[position / PAGE_ROWS % shape.window.width]);
                            list.push(if page < 0 { -1 } else { page * 64 + (position % PAGE_ROWS) as i64 });
                        }
                        lengths.push(list.len() as i32);
                        lists.push(list);
                    }
                }
                self.lists.insert(at("indices")?, lists);
                self.lengths.insert(at("lengths")?, lengths);
            }
            Kernel::Attention | Kernel::LoopAttention => {
                let bank = records(at("kv_cache")?);
                let (lists, lengths) = (self.lists.get(&at("indices")?).context("no index rows")?, at("lengths")?);
                let lengths = if lengths == Buf::TopkLengths { &tables.topk_lengths }
                    else { self.lengths.get(&lengths).context("no lengths")? };
                let wide = matches!(at("indices")?, Buf::LoopRows(_));
                ensure!(wide == (kernel == Kernel::LoopAttention), "{kernel:?} reads rows of the other width");
                let q = self.get(at("q")?)?;
                let mut out = Vec::new();
                for row in 0..tables.rows {
                    let mut sum = 0u64;
                    for &slot in lists[row][..lengths[row] as usize].iter().filter(|&&slot| slot >= 0) {
                        if let Some(open) = &banks.open { open.check(bank, slot)?; }
                        let record = banks.records.get(&(bank, slot)).with_context(|| format!("record {slot} of bank {bank} nobody wrote"))?;
                        sum = sum.wrapping_add(mix(("read", q[row], record)));
                    }
                    out.push(sum);
                }
                self.rows.insert(at("out")?, out);
            }
            Kernel::Values => { let w = weight("w")?; self.map(at("out")?, &[at("a")?], |x| mix(("values", x[0], w)))?; }
            Kernel::SwigluDense | Kernel::SwigluShared => {
                let shared = kernel == Kernel::SwigluShared;
                self.map(at("hidden")?, &[at("gate")?, at("up")?], |x| mix(("swiglu", shared, x[0], x[1])))?;
            }
            Kernel::ExpertInput => {
                ensure!(at("scale_rows_ptr")? == Buf::WireScales, "the exponents belong behind the values");
                self.map(at("values_ptr")?, &[at("source_ptr")?], |x| mix(("fp8", x[0])))?;
            }
            Kernel::RouterScores => { let w = weight("w")?; self.map(at("logits")?, &[at("x")?], |x| mix(("router", x[0], w)))?; }
            Kernel::ScoredTopk | Kernel::Merge | Kernel::Partial(_) | Kernel::LoopPartial(_) | Kernel::Combine =>
                anyhow::bail!("{kernel:?} takes two GPUs"),
        }
        Ok(())
    }

    /// Another unit has run: the buffers that all units share hold its rows now.
    fn overwritten(&mut self) {
        self.rows.retain(|buf, _| buf.outlives_part());
        self.lists.retain(|buf, _| buf.outlives_part());
        self.lengths.retain(|buf, _| buf.outlives_part());
        self.ranks = Default::default();
    }

    /// What the RoPE programs read: row `n` of the rotated table at position `n`.
    fn angles(&self, at: &dyn Fn(&str) -> Result<Buf>) -> Result<Vec<u64>> {
        ensure!(at("positions")? == Buf::RowIndex && at("cos_sin")? == Buf::CosSinRows, "RoPE of rows by position");
        Ok(self.get(Buf::CosSinRows)?.clone())
    }

    fn row(&self, row: usize) -> Out { (self.logits[row], self.taps.iter().map(|(&b, plane)| (b, plane[row])).collect()) }
}

/// Requests on the machine. Slot `n` has the history pages `n, n + slots, ...`.
struct Host {
    layout: Layout,
    pool: WindowPool,
    banks: Banks,
    texts: Vec<Vec<u64>>,
    models: Vec<Reference>,
    /// Slot 1 has the image of [`at_image`], the others are text.
    rope: Vec<RopePositions>,
}

/// Written out here so that the positions of a step are checked too.
fn at_image(position: usize) -> [i32; 3] {
    // An image of 5 x 7 tokens from position 40 on; later rows are pulled back by the positions it saves.
    let p = position as i32;
    match position { 0..40 => [p; 3], 40..75 => [40, 40 + (p - 40) / 7, 40 + (p - 40) % 7], _ => [p - 28; 3] }
}

impl Host {
    fn new(slots: usize, rows: usize) -> Self { Self::with(slots, rows, WindowPages::new(&cfg(), 1)) }

    fn with(slots: usize, rows: usize, geometry: WindowPages) -> Self {
        let layout = Layout { history_pages: 16 * slots, context: 1024, topk: TOPK, decode_rows: 128 };
        let pool = WindowPool::new(geometry, slots, layout.first_window_page(), geometry.pool_pages(slots, rows)).unwrap();
        let ids = (0..400).map(|p| u32::from((40..75).contains(&p))).collect::<Vec<_>>();
        let image = RopePositions::new(&ids, &[ImageSpan { start: 40, grid: [1, 10, 14] }], 1, 2).unwrap();
        let rope = (0..slots).map(|slot| if slot == 1 { image.clone() } else { RopePositions::default() }).collect();
        Self { layout, pool, banks: Banks::default(), texts: vec![Vec::new(); slots], models: vec![Reference::default(); slots], rope }
    }

    fn pages(&self, slot: usize) -> Vec<u32> { (0..16).map(|n| (slot + n * self.texts.len()) as u32).collect() }

    fn spans<R>(&self, parts: &[(usize, usize)], f: impl FnOnce(&[Span<'_>]) -> R) -> R {
        let pages = parts.iter().map(|&(slot, _)| self.pages(slot)).collect::<Vec<_>>();
        f(&parts.iter().zip(&pages).map(|(&(slot, rows), pages)| Span { slot, pages, start: self.texts[slot].len(), rows,
            rope: &self.rope[slot] }).collect::<Vec<_>>())
    }

    /// Runs the step `parts` = (slot, tokens) and returns its planes. Commits nothing.
    fn step(&mut self, ops: &[Op], parts: &[(usize, Vec<u64>)], bucket: usize) -> Result<Planes> {
        for (slot, tokens) in parts { self.pool.reserve(*slot, self.texts[*slot].len(), tokens.len())?; }
        let sizes = parts.iter().map(|(slot, tokens)| (*slot, tokens.len())).collect::<Vec<_>>();
        let tables = self.spans(&sizes, |spans| StepTables::decode(&self.layout, &self.pool, spans, bucket, 0))?;
        let tokens = parts.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect::<Vec<_>>();
        if self.banks.open.is_some() { self.begin_open(&sizes)?; }
        let mut planes = Planes::default();
        for op in ops { planes.launch(&mut self.banks, op, &tables, &tokens)?; }
        Ok(planes)
    }

    /// Keeps `tokens` for a slot; the model runs along.
    fn commit(&mut self, slot: usize, tokens: &[u64]) -> Result<()> {
        let before = self.texts[slot].len();
        self.keep(slot, tokens)?;
        if self.banks.open.is_some() { self.seal_committed(slot, before)?; }
        Ok(())
    }

    fn keep(&mut self, slot: usize, tokens: &[u64]) -> Result<()> {
        for &token in tokens {
            let p = self.texts[slot].len();
            self.models[slot].row(token, if slot == 1 { at_image(p) } else { [p as i32; 3] });
            self.texts[slot].push(token);
        }
        self.pool.commit(slot, self.texts[slot].len())
    }

    fn clear(&mut self, slot: usize) {
        self.pool.release(slot).unwrap();
        (self.texts[slot], self.models[slot]) = (Vec::new(), Reference::default());
    }
}

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

#[path = "bms_tests.rs"]
mod bms;
#[path = "pair_tests.rs"]
mod pair;

#[test]
fn plain_decode_is_the_model() {
    let (schedule, mut host) = (schedule(), Host::new(2, 2));
    for p in 0..270u64 {
        let planes = host.step(&schedule.ops, &[(0, vec![p]), (1, vec![p + 1000])], 2 + p as usize % 3).unwrap();
        host.commit(0, &[p]).unwrap();
        host.commit(1, &[p + 1000]).unwrap();
        for slot in 0..2 { assert_eq!(planes.row(slot), host.models[slot].out[p as usize], "row {p} of slot {slot}"); }
    }
}

/// Drafts of every length, right up to some row and wrong from there on. Whatever is kept is what one row at a time
/// gives, at every row count up to 128.
#[test]
fn speculation_keeps_exactly_the_plain_rows() {
    let schedule = schedule();
    for decode in [3, 64, 128] {
        let (mut host, mut random) = (Host::new(3, decode), Random(decode as u64));
        for step in 0..24u64 {
            let mut left = decode;
            let mut parts = Vec::new();
            for slot in 0..3 {
                let rows = if random.below(3) == 0 { left } else { random.below(left + 1) }.min(400 - host.texts[slot].len());
                if rows > 0 { parts.push((slot, (0..rows as u64).map(|n| step * 1000 + n).collect::<Vec<_>>())); }
                left -= rows;
            }
            if parts.is_empty() { continue; }
            let planes = host.step(&schedule.ops, &parts, decode).unwrap();
            let mut row = 0;
            for (slot, tokens) in &parts {
                let (start, kept) = (host.texts[*slot].len(), random.below(tokens.len() + 1));
                host.commit(*slot, &tokens[..kept]).unwrap();
                for n in 0..kept { assert_eq!(planes.row(row + n), host.models[*slot].out[start + n], "step {step} slot {slot}"); }
                row += tokens.len();
            }
        }
    }
}

/// The units of a prefill call on the machine.
struct Units<'h> {
    ops: &'h [Op],
    layout: Layout,
    banks: &'h mut Banks,
    /// The call's tokens.
    tokens: Vec<u64>,
    /// Experts on Sparks, so units overlap.
    sparks: bool,
    /// Launches until the call breaks off.
    left: usize,
    out: Vec<Out>,
    most: usize,
    flying: usize,
}

impl Runner for Units<'_> {
    type Frame = (StepTables, Planes);
    fn route(&self, _: usize) -> FfnRoute { if self.sparks { FfnRoute::Spark } else { FfnRoute::Local } }
    fn begin(&mut self, _: &Unit, window: &WindowPool, spans: &[Span<'_>], ends: &[usize]) -> Result<Self::Frame> {
        if let Some(open) = &mut self.banks.open { open.begin_unit(window, spans, ends)?; }
        self.flying += 1;
        self.most = self.most.max(self.flying);
        Ok((StepTables::prefill(&self.layout, window, spans)?, Planes::default()))
    }
    fn run(&mut self, unit: &Unit, (tables, planes): &mut Self::Frame, ops: std::ops::Range<usize>) -> Result<()> {
        for op in &self.ops[ops] {
            self.left = self.left.checked_sub(1).context("broken off")?;
            planes.launch(self.banks, op, tables, &self.tokens[unit.rows.clone()])?;
        }
        planes.overwritten();
        Ok(())
    }
    fn finish(&mut self, unit: &Unit, (_, planes): Self::Frame) -> Result<()> {
        self.flying -= 1;
        assert_eq!(self.out.len(), unit.rows.start, "units end in order");
        self.out.extend((0..unit.rows.len()).map(|row| planes.row(row)));
        Ok(())
    }
}

impl Host {
    /// Prefills `parts` = (slot, tokens) in units of 128 rows and breaks off after `launches`. Gives what every row
    /// got, and the most units in flight.
    fn prefill(&mut self, schedule: &Schedule, parts: &[(usize, Vec<u64>)], sparks: bool, launches: usize) -> Result<(Vec<Out>, usize)> {
        let pages = parts.iter().map(|&(slot, _)| self.pages(slot)).collect::<Vec<_>>();
        let spans = parts.iter().zip(&pages).map(|((slot, tokens), pages)| Span { slot: *slot, pages, start: self.texts[*slot].len(),
            rows: tokens.len(), rope: &self.rope[*slot] }).collect::<Vec<_>>();
        let limits = Limits { rows: 128, waves: if self.banks.open.is_some() { 1 } else { 2 }, logit_rows: 128 };
        let mut units = Units { ops: &schedule.ops, layout: self.layout, banks: &mut self.banks, sparks, left: launches, out: Vec::new(), most: 0, flying: 0,
            tokens: parts.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect() };
        prefill::run(&mut units, schedule, &mut self.pool, &spans, &limits, 1)?;
        let out = (units.out, units.most);
        for (slot, tokens) in parts { self.keep(*slot, tokens)?; }
        Ok(out)
    }
}

/// Long prompts in several units, with the experts on the card and on Sparks, and short ones in one unit; then a
/// decode step that goes on with all of them.
#[test]
fn prefill_units_are_the_model() {
    let schedule = schedule();
    for sparks in [false, true] {
        let mut host = Host::new(3, 128);
        // The second call starts inside a page.
        for tokens in [(0..345u64).collect::<Vec<_>>(), (0..300u64).map(|p| p * 3).collect()] {
            let start = host.texts[0].len();
            let (out, most) = host.prefill(&schedule, &[(0, tokens)], sparks, usize::MAX).unwrap();
            assert_eq!(most, 2, "two units in flight");
            assert_eq!(out, host.models[0].out[start..]);
        }
        // Slot 1 has the image.
        let (out, _) = host.prefill(&schedule, &[(1, (0..90).collect()), (2, vec![5; 33])], sparks, usize::MAX).unwrap();
        assert_eq!(out, [&host.models[1].out[..], &host.models[2].out[..]].concat());
        let next = (0..3).map(|slot| (slot, vec![77 + slot as u64])).collect::<Vec<_>>();
        let planes = host.step(&schedule.ops, &next, 4).unwrap();
        for (slot, tokens) in &next {
            host.commit(*slot, tokens).unwrap();
            assert_eq!(planes.row(*slot), *host.models[*slot].out.last().unwrap());
        }
    }
}

/// A prefill call breaks off with units in flight. Its slot takes a new request, and the other request goes on.
#[test]
fn a_prefill_call_may_stop_after_any_launch() {
    let schedule = schedule();
    let mut host = Host::new(2, 128);
    let free = host.pool.free();
    host.prefill(&schedule, &[(1, (0..150).collect())], true, usize::MAX).unwrap();
    let held = host.pool.free();
    let all = 3 * schedule.ops.len();
    for stop in (0..all).step_by(211).chain([all - 1]) {
        assert!(host.prefill(&schedule, &[(0, (0..300).collect())], true, stop).is_err(), "stop {stop}");
        host.clear(0);
        assert_eq!(host.pool.free(), held, "stop {stop} loses pages");
        let (out, _) = host.prefill(&schedule, &[(0, vec![stop as u64; 70])], true, usize::MAX).unwrap();
        assert_eq!(out, host.models[0].out, "stop {stop}");
        let token = vec![stop as u64];
        let planes = host.step(&schedule.ops, &[(1, token.clone())], 4).unwrap();
        host.commit(1, &token).unwrap();
        assert_eq!(planes.row(0), *host.models[1].out.last().unwrap(), "stop {stop}");
        host.clear(0);
    }
    host.clear(1);
    assert_eq!(host.pool.free(), free);
}

/// A step stops after any launch. One request is cancelled and its slot taken by another; the other one goes on.
#[test]
fn a_step_may_stop_after_any_launch() {
    let schedule = schedule();
    let mut host = Host::new(2, 4);
    let start = (0..4u64).collect::<Vec<_>>();
    host.step(&schedule.ops, &[(1, start.clone())], 4).unwrap();
    host.commit(1, &start).unwrap();
    for stop in 0..=schedule.ops.len() {
        host.step(&schedule.ops[..stop], &[(0, vec![900, 901]), (1, vec![800, 801])], 4).unwrap();
        host.clear(0);
        host.pool.commit(1, 4).unwrap();
        // Checking every layer takes a whole step; most stops are told apart by the cheap test of the pool above.
        if stop % 97 != 0 && stop != schedule.ops.len() { continue; }
        let planes = host.step(&schedule.ops, &[(0, vec![stop as u64]), (1, vec![7, 8])], 4).unwrap();
        host.commit(0, &[stop as u64]).unwrap();
        let mut model = host.models[1].clone();
        for (p, token) in [(4, 7), (5, 8)] { model.row(token, at_image(p)); }
        assert_eq!(planes.row(0), host.models[0].out[0], "stop {stop}");
        assert_eq!((planes.row(1), planes.row(2)), (model.out[4].clone(), model.out[5].clone()), "stop {stop}");
        host.clear(0);
        host.pool.commit(1, 4).unwrap();
    }
}

/// Five rows, then three. More rows than an indexer selects: below that a wrong selection is no different.
fn is_the_model(ops: &[Op]) -> bool {
    let mut host = Host::new(1, 5);
    for tokens in [vec![1, 2, 3, 4, 5], vec![6, 7, 8]] {
        let start = host.texts[0].len();
        let Ok(planes) = host.step(ops, &[(0, tokens.clone())], 5) else { return false };
        host.commit(0, &tokens).unwrap();
        if planes.logits.is_empty() || (0..tokens.len()).any(|n| planes.row(n) != host.models[0].out[start + n]) { return false; }
    }
    true
}

#[test]
fn a_missing_launch_is_noticed() {
    let ops = schedule().ops;
    assert!(is_the_model(&ops));
    let mut unnoticed = Vec::new();
    for skip in 0..ops.len() {
        let without = [&ops[..skip], &ops[skip + 1..]].concat();
        if is_the_model(&without) { unnoticed.push((skip, &ops[skip])); }
    }
    assert!(unnoticed.is_empty(), "nobody misses {unnoticed:?}");
}

#[test]
fn planted_mistakes_are_noticed() {
    let schedule = schedule();
    let at = |logical: usize| schedule.layers[logical].front.clone();
    let find = |logical: usize, wanted: Kernel| at(logical).find(|&n| matches!(&schedule.ops[n], Op::Program { kernel, .. } if *kernel == wanted)).unwrap();
    let operand = |n: usize, name: &str, buf: Buf| {
        let mut ops = schedule.ops.clone();
        let Op::Program { pointers, .. } = &mut ops[n] else { unreachable!() };
        pointers.iter_mut().find(|(n, _)| *n == name).unwrap().1 = buf;
        ops
    };
    let scalar = |n: usize, which: usize, value: i32| {
        let mut ops = schedule.ops.clone();
        let Op::Program { scalars, .. } = &mut ops[n] else { unreachable!() };
        scalars[which] = Value::Fixed(value);
        ops
    };
    let tap = at(82).find(|&n| schedule.ops[n] == Op::Tap { boundary: 82 }).unwrap();
    let mut early = schedule.ops.clone();
    // The output of layer 81, before its MLP is added and before the blend.
    let op = early.remove(tap);
    early.insert(at(82).start, op);
    let mut wrong_experts = schedule.ops.clone();
    for op in &mut wrong_experts {
        if let Op::SendExperts { logical: 54, physical } | Op::LandExperts { logical: 54, physical } = op { *physical = 54; }
    }
    for (what, ops) in [
        ("tap before the blend", early),
        ("experts by logical layer", wrong_experts),
        ("the last delta added twice", scalar(find(26, Kernel::Norm), 1, 1)),
        ("no blend after the first cycle", scalar(find(54, Kernel::LoopBoundary), 2, 0)),
        ("no blend after the second cycle", scalar(find(82, Kernel::LoopBoundary), 2, 0)),
        ("the first gate again", operand(find(54, Kernel::LoopBoundary), "gate_w", Buf::Weight(Weight::LoopGate(0)))),
        ("the wrong selection", operand(find(58, Kernel::LoopAttention), "indices", Buf::LoopRows(0))),
        ("window rows over history", operand(find(54, Kernel::RankPack), "slots", Buf::HistorySlots)),
        ("the first cycle's rows only", operand(find(54, Kernel::LoopAttention), "lengths", Buf::TopkLengths)),
    ] {
        assert!(!is_the_model(&ops), "not noticed: {what}");
    }
}

/// Pages that are given back 64 positions too early: a later request writes on them while they are still read.
#[test]
fn a_window_that_is_too_short_is_noticed() {
    let schedule = schedule();
    let mut short = WindowPages::new(&cfg(), 1);
    short.window = 64;
    let mut host = Host::with(1, 64, short);
    let wrong = (0..4u64).any(|n| {
        let tokens = (n * 64..(n + 1) * 64).collect::<Vec<_>>();
        let Ok(planes) = host.step(&schedule.ops, &[(0, tokens.clone())], 64) else { return true };
        host.commit(0, &tokens).unwrap();
        (0..64).any(|row| planes.row(row) != host.models[0].out[(n * 64) as usize + row])
    });
    assert!(wrong);
}

#[test]
fn the_list_has_the_order_of_the_contract() {
    let schedule = schedule();
    let count = |wanted: Kernel| schedule.ops.iter().filter(|op| matches!(op, Op::Program { kernel, .. } if *kernel == wanted)).count();
    assert_eq!([Kernel::LoopBoundary, Kernel::IndexTopk, Kernel::LoopIndices, Kernel::Attention, Kernel::LoopAttention,
        Kernel::RankPack, Kernel::Norm].map(count), [3, 21, 7, 78, 28, 106, 213]);
    let boundaries = schedule.layers.iter().filter_map(|layer| match &schedule.ops[layer.front.start] {
        Op::Program { kernel: Kernel::LoopBoundary, scalars, .. } => Some((layer.logical, scalars.clone())), _ => None }).collect::<Vec<_>>();
    let scalars = |phase| vec![Value::Rows, Value::Fixed(1), Value::Fixed(phase)];
    assert_eq!(boundaries, [(26, scalars(0)), (54, scalars(1)), (82, scalars(2))]);
    let taps = schedule.ops.iter().filter_map(|op| match op { Op::Tap { boundary } => Some(*boundary), _ => None }).collect::<Vec<_>>();
    assert_eq!(taps, TAPS);
}

/// Experts belong to a physical layer and are called once per logical one; what follows depends on the logical one.
#[test]
fn expert_calls_and_prefetches_go_by_logical_layer() {
    let schedule = schedule();
    let calls = |wanted: usize| schedule.ops.iter().filter_map(|op| match *op {
        Op::SendExperts { logical, physical } if physical == wanted => Some(logical), _ => None }).collect::<Vec<_>>();
    assert_eq!((calls(2), calls(25), calls(26), calls(53), calls(54)), (vec![], vec![25], vec![26, 54], vec![53, 81], vec![82]));
    let norm = |logical: usize| schedule.reads_after(logical).into_iter()
        .find_map(|read| match read { Read::Weight(Weight::InputNorm(physical)) => Some(physical), _ => None });
    // Physical layer 53 both times.
    assert_eq!((norm(53), norm(81), norm(54), norm(105)), (Some(26), Some(54), Some(27), None));
    assert_eq!(schedule.reads_after(53)[..2], [Read::Weight(Weight::LoopGate(1)), Read::Weight(Weight::LoopGateBias(1))]);
    assert_eq!(schedule.reads_after(105), [Read::Weight(Weight::FinalNorm), Read::Head]);
}

#[test]
fn sections_hold_every_launch_between_joins() {
    let schedule = schedule();
    let sections = schedule.sections();
    assert!(sections.iter().all(|range| schedule.ops[range.clone()].iter().all(|op| !op.joins())));
    assert_eq!(sections.iter().map(|range| range.len()).sum::<usize>(), schedule.ops.iter().filter(|op| !op.joins()).count());
}

/// A decode graph holds the distance between the page tables of two rows. With the distance of the narrowest table, 64 pages, in a
/// step with one of 128, every second row reads its pages where no page is, and its results are others.
#[test]
fn rows_past_the_narrowest_page_table_need_the_wider_one() -> Result<()> {
    let layout = Layout { history_pages: 130, context: 8192, topk: TOPK, decode_rows: 64 };
    let geometry = WindowPages::new(&cfg(), 1);
    let mut pool = WindowPool::new(geometry, 1, layout.first_window_page(), geometry.pool_pages(1, 64))?;
    let start = 64 * PAGE_ROWS - 4;
    pool.restore(0, start)?;
    pool.reserve(0, start, 8)?;
    let (pages, rope) = ((0..130).collect::<Vec<u32>>(), RopePositions::default());
    let tables = |stride: Option<usize>| -> Result<StepTables> {
        let mut tables = StepTables::decode(&layout, &pool, &[Span { slot: 0, pages: &pages, start, rows: 8, rope: &rope }], 8, 0)?;
        ensure!(tables.sequences[0].history.stride == 128 && StepTables::stride(&layout, 1, start.div_ceil(PAGE_ROWS)) == 64);
        if let Some(stride) = stride { tables.sequences[0].history.stride = stride; }
        Ok(tables)
    };
    let schedule = schedule();
    let step = |stride: Option<usize>| -> Result<Planes> {
        // Every place has a value, also those that no row has written, as memory does.
        let mut banks = Banks::default();
        let places = (layout.first_window_page() + geometry.pool_pages(1, 64)) * PAGE_ROWS;
        for (bank, slot) in (0..106).flat_map(|bank| (0..places as i64).map(move |slot| (bank, slot))) {
            banks.records.insert((bank, slot), mix(("a record", bank, slot)));
            banks.keys.insert((bank, slot), mix(("a key", bank, slot)));
        }
        let (tables, mut planes) = (tables(stride)?, Planes::default());
        for op in &schedule.ops { planes.launch(&mut banks, op, &tables, &[5, 6, 7, 8, 9, 10, 11, 12])?; }
        Ok(planes)
    };
    let (right, wrong) = (step(None)?, step(Some(64))?);
    let again = step(Some(128))?;
    ensure!((0..8).all(|row| right.row(row) == again.row(row)));
    // Rows 0, 2, 4 ... find the first 64 pages of another row of the same sequence, which are the same ones.
    let same = (0..8).map(|row| right.row(row) == wrong.row(row)).collect::<Vec<_>>();
    ensure!(same[0] && [1, 3, 5, 7].iter().all(|&row| !same[row]), "the same results by row: {same:?}");
    Ok(())
}

/// Looped-region layers with native FITQ `indexer.wk` project `wk` (`[rows, 128]`) and standalone
/// BF16 `weights_proj` (`[rows, 32]`) through `Buf::Stage` and pack them into `Buf::IndexKw`,
/// while BF16 `indexer.wk` layers keep the single joined `Matrix::IndexKw` projection.
#[test]
fn encoded_index_k_projects_wk_and_weights_proj_into_index_kw_with_pack_rows() {
    let c = cfg();
    let plan = LayerPlan::new(&c);
    let encoded = std::collections::BTreeSet::from([26usize, 30, 34, 38, 42, 46, 50]);
    for sched in [
        Schedule::new_with_encoded_index_k(&c, &plan, &TAPS, &encoded),
        Schedule::prefill_with_encoded_index_k(&c, &plan, &TAPS, &encoded),
        Schedule::pair_with_encoded_index_k(&c, &plan, &TAPS, Phase::Decode, &encoded),
        Schedule::pair_with_encoded_index_k(&c, &plan, &TAPS, Phase::Prefill, &encoded),
    ] {
        let has = |op: Op| sched.ops.iter().any(|candidate| *candidate == op);
        // Layer 0 (BF16 wk): single joined IndexKw projection, no IndexK/IndexWeights split.
        assert!(has(Op::Project { layer: 0, matrix: Matrix::IndexKw, input: Buf::Input, output: Buf::IndexKw }));
        assert!(!has(Op::Project { layer: 0, matrix: Matrix::IndexK, input: Buf::Input, output: Buf::Stage }));
        // Layer 26 (encoded wk): split IndexK + IndexWeights packed into columns 0..128 and 128..160 of IndexKw.
        assert!(!has(Op::Project { layer: 26, matrix: Matrix::IndexKw, input: Buf::Input, output: Buf::IndexKw }));
        let idx = sched.ops.iter().position(|op| {
            *op == Op::Project { layer: 26, matrix: Matrix::IndexK, input: Buf::Input, output: Buf::Stage }
        }).expect("layer 26 IndexK project");
        assert_eq!(sched.ops[idx + 1], Op::PackRows { target: Buf::IndexKw, columns: 0..128 });
        assert_eq!(sched.ops[idx + 2], Op::Project { layer: 26, matrix: Matrix::IndexWeights, input: Buf::Input, output: Buf::Stage });
        assert_eq!(sched.ops[idx + 3], Op::PackRows { target: Buf::IndexKw, columns: 128..160 });
    }
}
