//! The real engine writes lists that a stand-in for the selecting programs has left on the card, by their contract. What it
//! writes must be the tokens that were selected, each in the file of its layer and pass.
use super::*;
use crate::families::glm54::{engine::{Engine, ExpertCall, StepHost}, fixture_tests::{on_fixture, Deployment, GRAPHS}, tables::{Layout as Planned, Span}, window::WindowPool};
use crate::shared::{prefix::view, selection_dump::{i32s, read_layer}};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_glm54::families::glm54::{testing, GlmLoopConfig, WindowPages};
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_loader_placement::placement::graph_reserve;
use cuteafd_loader_plan::plan::MediaMode;
use std::{collections::BTreeSet, ffi::{c_void, OsStr}, path::Path};

const TOPK: usize = 2048;
/// The lists of the small model: the logical layer that attends, and the one that has selected. Layers 2 to 5 run again as 6 to 9.
const LISTS: [(usize, usize); 9] = [(0, 0), (1, 1), (3, 3), (5, 5), (11, 11), (6, 1), (7, 3), (8, 3), (9, 5)];

/// Nothing outside of the engine matters here.
struct Nobody;

impl StepHost for Nobody {
    fn embed(&mut self, _: Buffer, _: usize, _: usize, _: *mut c_void) -> Result<()> { Ok(()) }
    fn send(&mut self, _: ExpertCall, _: *mut c_void) -> Result<()> { Ok(()) }
    fn on_card(&self, _: usize) -> bool { true }
    fn land(&mut self, _: ExpertCall, _: *mut c_void) -> Result<()> { Ok(()) }
    fn tap(&mut self, _: usize, _: Buffer, _: usize, _: *mut c_void) -> Result<()> { Ok(()) }
    fn head(&mut self, _: Buffer, _: usize, _: *mut c_void) -> Result<()> { Ok(()) }
}

/// What layer `source` selects for a row: all tokens up to it, or 2,048 that differ from layer to layer and row to row.
fn selected(sequence: usize, source: usize, position: usize) -> Vec<usize> {
    let mut all = (0..=position).collect::<Vec<_>>();
    let row = ((sequence * 1009 + source * 31 + position) as u64).wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
    let order = |token: usize| (token as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15 ^ row) >> 20;
    all.sort_unstable_by_key(|&token| (order(token), token));
    all.truncate(TOPK);
    all
}

/// A mistake of the programs.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mistake { None, LastRow, LastToken, ShortWindow, OwnPage, OthersPage }

/// Rows of the sequences in a step: request slot, first position, rows.
type Rows = [(usize, usize, usize)];

/// By file: the source in its header, and position and list of every row, in order.
type Expected = BTreeMap<usize, (usize, Vec<(u64, Vec<i32>)>)>;

struct Run<'e, 'a> { engine: &'e Engine<'a>, window: WindowPool, expected: Expected, mistake: Mistake }

impl<'e, 'a> Run<'e, 'a> {
    fn new(engine: &'e Engine<'a>) -> Result<Self> {
        let expected = LISTS.iter().map(|&(logical, source)| (logical, (source, Vec::new()))).collect();
        Ok(Self { engine, window: engine.window_pool(4)?, expected, mistake: Mistake::None })
    }

    fn step(&mut self, rows: &Rows, decode: bool) -> Result<()> {
        let engine = self.engine;
        let rope = RopePositions::default();
        // Pages of every sequence apart from the others', of the right parity for two GPUs, and not in order.
        let pages = |slot: usize| (0..64).map(|n: usize| (((n / 2 * 5) % 32 * 3 + slot) * 2 + n % 2) as u32).collect::<Vec<u32>>();
        let pages = rows.iter().map(|&(slot, ..)| pages(slot)).collect::<Vec<_>>();
        for &(slot, start, count) in rows {
            for at in (self.window.len(slot)?..start).step_by(64) {
                self.window.reserve(slot, at, 64.min(start - at))?;
                self.window.commit(slot, start.min(at + 64))?;
            }
            // Rejected drafts are taken back.
            if self.window.len(slot)? > start { self.window.commit(slot, start)?; }
            self.window.reserve(slot, start, count)?;
        }
        let spans = rows.iter().zip(&pages).map(|(&(slot, start, rows), pages)| Span { slot, pages, start, rows, rope: &rope }).collect::<Vec<_>>();
        let frame = if decode { engine.begin_decode(&self.window, &spans)? } else { engine.begin_prefill(0, &self.window, &spans, &spans.iter().map(|span| span.start + span.rows).collect::<Vec<_>>())? };
        for at in 0..engine.list(&frame).ops.len() {
            engine.run(&frame, at..at + 1, &mut Nobody)?;
            self.program(&frame, at, rows)?;
        }
        engine.drain()?;
        for (&logical, (source, lists)) in &mut self.expected {
            for (slot, position) in rows.iter().flat_map(|&(slot, start, rows)| (start..start + rows).map(move |position| (slot, position))) {
                let tokens = selected(slot, *source, position).into_iter();
                let mut list = if (6..10).contains(&logical) {
                    tokens.map(|token| 2 * token as i32).chain(((position + 1).saturating_sub(128)..=position).map(|token| 2 * token as i32 + 1)).collect()
                } else { tokens.map(|token| token as i32).collect::<Vec<_>>() };
                list.sort_unstable();
                lists.push((position as u64, list));
            }
        }
        Ok(())
    }

    /// What launch `at` writes, if it is one that selects or joins a list with the window, after the contract of the kernels.
    fn program(&self, frame: &super::super::engine::Frame, at: usize, rows: &Rows) -> Result<()> {
        let engine = self.engine;
        let Op::Program { kernel, pointers, .. } = &engine.list(frame).ops[at] else { return Ok(()) };
        if !matches!(kernel, Kernel::IndexTopk | Kernel::Merge | Kernel::LoopIndices) { return Ok(()); }
        let buf = |name| pointers.iter().find(|(operand, _)| *operand == name).map(|&(_, buf)| buf).context(name);
        let logical = engine.list(frame).layers.iter().find(|layer| layer.front.contains(&at)).context("no layer")?.logical;
        let places = rows.iter().enumerate().flat_map(|(n, &(slot, start, rows))| (start..start + rows).map(move |position| (n, slot, position))).collect::<Vec<_>>();
        engine.drain()?;
        for (n, gpu) in engine.gpus.iter().enumerate() {
            let tables = engine.tables(frame, n);
            let copy = |buf, values: usize| Ok::<_, anyhow::Error>(view(engine.buffer(n, engine.wave(frame), buf)?, 0, values * 4)?);
            let write = |buf, values: &[i32]| {
                let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
                gpu.stream.device.run(|| gpu.stream.device.library.copy_h2d(copy(buf, values.len())?, &bytes))
            };
            let read = |buf, values: usize| {
                let mut bytes = vec![0; values * 4];
                gpu.stream.copy_d2h(&mut bytes, copy(buf, values)?)?;
                Ok::<_, anyhow::Error>(i32s(&bytes))
            };
            // Two GPUs keep their own part of a list in decode, and both keep all of it in prefill.
            let part = |page: usize| match kernel { Kernel::Merge if page % 2 != n => None, Kernel::Merge => Some(page / 2), _ => Some(page) };
            if *kernel != Kernel::LoopIndices {
                // Rows that fill a step up hold anything.
                let (mut slots, mut lengths) = (vec![77; tables.rows * TOPK], vec![77; tables.rows]);
                for (row, &(sequence, slot, position)) in places.iter().enumerate() {
                    let of = match self.mistake { Mistake::LastRow => position - 1, _ => position };
                    let shape = if tables.sequences.len() == 1 { tables.sequences[0] } else { tables.sequences[sequence] };
                    let table = &tables.page_table[shape.history.offset + (row - shape.first) * shape.history.stride..][..shape.history.width];
                    let own = selected(slot, logical, of).into_iter()
                        .map(|token| if self.mistake == Mistake::LastToken { token.checked_sub(1).unwrap_or(position) } else { token })
                        .collect::<BTreeSet<_>>().into_iter().rev()
                        .filter_map(|token| part(token / PAGE_ROWS).map(|page| table[page] * PAGE_ROWS as i32 + (token % PAGE_ROWS) as i32)).collect::<Vec<_>>();
                    slots[row * TOPK..][..TOPK].fill(-1);
                    slots[row * TOPK..][..own.len()].copy_from_slice(&own);
                    lengths[row] = own.len() as i32;
                }
                write(buf(if *kernel == Kernel::Merge { "local_slots" } else { "output_indices" })?, &slots)?;
                if *kernel == Kernel::Merge { write(buf("local_lengths")?, &lengths)?; }
                continue;
            }
            let (topk, counts) = (read(buf("topk")?, tables.rows * TOPK)?, read(buf("topk_lengths")?, tables.rows)?);
            let (mut slots, mut lengths) = (vec![77; tables.rows * (TOPK + 128)], vec![77; tables.rows]);
            for (row, &(sequence, _, position)) in places.iter().enumerate() {
                let shape = if tables.sequences.len() == 1 { tables.sequences[0] } else { tables.sequences[sequence] };
                let table = &tables.window_table[shape.window.offset + (row - shape.first) * shape.window.stride..][..shape.window.width];
                let first = (position + 1).saturating_sub(if self.mistake == Mistake::ShortWindow { 127 } else { 128 });
                // A row on the other GPU's page keeps its place and is empty.
                let mut window = (first..=position).map(|token| match table[token / PAGE_ROWS % table.len()] {
                    page if page < 0 => -1,
                    page => page * PAGE_ROWS as i32 + (token % PAGE_ROWS) as i32,
                }).collect::<Vec<_>>();
                match self.mistake {
                    Mistake::OwnPage => *window.iter_mut().rev().find(|slot| **slot >= 0).context("no page here")? = -1,
                    Mistake::OthersPage => if let Some(slot) = window.iter_mut().find(|slot| **slot < 0) { *slot = topk[row * TOPK]; },
                    _ => {}
                }
                let list = topk[row * TOPK..][..counts[row] as usize].iter().copied().chain(window).collect::<Vec<_>>();
                let out = &mut slots[row * (TOPK + 128)..][..TOPK + 128];
                out.fill(-1);
                out[..list.len()].copy_from_slice(&list);
                lengths[row] = list.len() as i32;
            }
            write(buf("indices")?, &slots)?;
            write(buf("lengths")?, &lengths)?;
        }
        Ok(())
    }

    /// Whether the files of `dir` hold what was selected.
    fn check(&self, dir: &Path) -> Result<()> {
        let files = std::fs::read_dir(dir)?.map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned())).collect::<Result<BTreeSet<_>>>()?;
        let wanted = self.expected.keys().map(|logical| format!("layer-{logical:03}.bin")).chain(["manifest.jsonl".into()]).collect::<BTreeSet<_>>();
        ensure!(files == wanted, "the files are {files:?}, not {wanted:?}");
        for (&logical, (source, lists)) in &self.expected {
            let (layer, layout, rows) = read_layer(&dir.join(format!("layer-{logical:03}.bin")))?;
            let second = (6..10).contains(&logical);
            ensure!((layer as usize, layout.source, layout.heads, layout.width) == (logical, *source, if second { 2 } else { 1 }, if second { 2176 } else { 2048 }), "layer {logical}: {layout:?}");
            ensure!(rows.len() == lists.len(), "layer {logical}: {} rows, not {}", rows.len(), lists.len());
            for ((_, row), (position, list)) in rows.iter().zip(lists) {
                ensure!((row.position, row.frontier) == (*position, *position as i32 + 1), "layer {logical}: position {} instead of {position}", row.position);
                ensure!(row.ids == *list, "layer {logical}, position {position}: other tokens");
            }
        }
        Ok(())
    }
}

/// By number of cards, and the KV they run with. i4m has launches of its own between the others, and its rows lie in two places.
const CARDS: [(usize, &str); 3] = [(1, "fp8"), (1, "i4m"), (2, "fp8")];

fn deployment(gpus: usize, kv: &str) -> Result<Deployment> { Deployment::with(gpus, MediaMode::Off, |_| false, &["--mla-kv-cache", kv]) }

fn dump(dir: &Path, from: usize) -> Result<Arc<SelectionDump>> {
    SelectionDump::from_env_vars("glm54", Some(dir.as_os_str()), Some(OsStr::new(&from.to_string())))?.context("no dump")
}

/// Steps with one sequence and with several, over the edge of a page, past 2,048 tokens and below, and drafts that are taken back.
fn steps(run: &mut Run<'_, '_>, gpus: usize) -> Result<()> {
    // On one card a unit can hold several prompts. With i4m a unit that starts inside a page ends with it.
    if run.engine.cfg.kv_cache.is_bms() {
        for unit in [&[(0, 2500, 60)][..], &[(0, 2560, 10)], &[(1, 0, 40), (2, 2300, 4)], &[(2, 2304, 26)]] { run.step(unit, false)?; }
    } else {
        run.step(&[(0, 2500, 70)], false)?;
        if gpus == 1 { run.step(&[(1, 0, 40), (2, 2300, 30)], false)?; } else { run.step(&[(1, 0, 40)], false)?; run.step(&[(2, 2300, 30)], false)?; }
    }
    run.step(&[(0, 2570, 1)], true)?;
    // Of these eight rows of a verify step the last five are run again.
    run.step(&[(0, 2571, 8), (1, 40, 3), (2, 2330, 1)], true)?;
    run.step(&[(0, 2574, 5)], true)
}

/// Every list is that of its layer, pass and position, in decode and in prefill, on one card and on two.
#[test]
fn the_files_hold_what_was_selected() -> Result<()> {
    for (gpus, kv) in CARDS {
        on_fixture(&deployment(gpus, kv)?, true, |_, _, mut engine, _| {
            let temp = tempfile::tempdir()?;
            engine.attach_selection_dump(dump(temp.path(), 0)?)?;
            let mut run = Run::new(&engine)?;
            steps(&mut run, gpus)?;
            run.check(temp.path()).with_context(|| format!("{gpus} GPUs, {kv}"))
        })?;
    }
    Ok(())
}

/// Each of these mistakes, in the engine, in its list or in a program, shows in the files.
#[test]
fn planted_mistakes_show_in_the_files() -> Result<()> {
    type Plant = fn(&mut Engine<'_>);
    fn points(engine: &mut Engine<'_>, change: impl Fn(&mut BTreeMap<usize, Point>)) {
        let selections = engine.selections.as_mut().unwrap();
        for points in [&mut selections.decode, &mut selections.prefill] { change(points); }
    }
    /// Logical layer 7 reads what layer 5 has left, not its own first pass, layer 3.
    fn other_list(engine: &mut Engine<'_>) {
        for list in [&mut engine.lists.decode, &mut engine.lists.prefill] {
            for op in &mut list.ops[list.layers[7].front.clone()] {
                let Op::Program { pointers, .. } = op else { continue };
                for (_, buf) in pointers { match buf { Buf::LoopRows(n) => *n = 2, Buf::LoopLengths(n) => *n = 2, _ => {} } }
            }
        }
        let dump = engine.selections.take().unwrap().dump;
        engine.attach_selection_dump(dump).unwrap();
    }
    let plants: [(&str, Plant, Mistake, &str); 9] = [
        ("the passes are swapped", |engine| points(engine, |points| for point in points.values_mut() {
            point.logical = match point.logical { 3 => 7, 7 => 3, 5 => 9, 9 => 5, other => other };
        }), Mistake::None, "layer 3"),
        ("a layer of the second pass is missing", |engine| points(engine, |points| points.retain(|_, point| point.logical != 8)), Mistake::None, "the files are"),
        ("an indexer is missing", |engine| points(engine, |points| points.retain(|_, point| point.logical != 5)), Mistake::None, "the files are"),
        ("the second pass takes another layer's list", other_list, Mistake::None, "layer 7"),
        ("every row has the list of the one before", |_| {}, Mistake::LastRow, "layer 0"),
        ("every token is one too low", |_| {}, Mistake::LastToken, "layer 0"),
        ("the window is a row short", |_| {}, Mistake::ShortWindow, "layer 6"),
        ("a row of the window is empty although its page is here", |_| {}, Mistake::OwnPage, "empty slot"),
        ("a row of the window on the other GPU's page is not empty", |_| {}, Mistake::OthersPage, "whose page is on the other GPU"),
    ];
    for (gpus, kv) in CARDS {
        on_fixture(&deployment(gpus, kv)?, true, |_, _, mut engine, _| {
            let lists = [engine.lists.decode.clone(), engine.lists.prefill.clone()];
            for ((what, plant, mistake, message), decode) in plants.into_iter().flat_map(|plant| [(plant, false), (plant, true)]) {
                // Only decode on two GPUs splits the pages.
                if mistake == Mistake::OthersPage && (gpus == 1 || !decode) { continue; }
                [engine.lists.decode, engine.lists.prefill] = lists.clone();
                let temp = tempfile::tempdir()?;
                engine.attach_selection_dump(dump(temp.path(), 0)?)?;
                plant(&mut engine);
                let mut run = Run { mistake, ..Run::new(&engine)? };
                // The engine refuses some of them itself.
                let error = format!("{:#}", run.step(&[(0, 2500, 4)], decode).and_then(|()| run.check(temp.path())).err().with_context(|| format!("{gpus} GPUs, {kv}, decode {decode}: nobody notices that {what}"))?);
                ensure!(error.contains(message), "{gpus} GPUs, {kv}, {what}: {error}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Without a dump nothing is read back and nothing is allocated, and neither for rows in front of the first one wanted.
#[test]
fn nothing_is_read_back_unless_it_is_wanted() -> Result<()> {
    for (gpus, kv) in CARDS {
        // The expert usage worker can add a snapshot copy and event to either trace once a second.
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, &["--mla-kv-cache", kv, "--expert-usage=false"])?;
        on_fixture(&deployment, true, |fixture, _, mut engine, _| {
            let mut events = Vec::new();
            // The first steps load programs. Then without a dump, with one that starts behind the rows, and with one that takes them.
            for from in [None, None, Some(3000), Some(2500)] {
                let temp = tempfile::tempdir()?;
                engine.selections = None;
                if let Some(from) = from { engine.attach_selection_dump(dump(temp.path(), from)?)?; }
                let mut run = Run::new(&engine)?;
                let before = fixture.events()?.len();
                for decode in [false, true] { run.step(&[(0, 2500 + 3 * usize::from(decode), 3)], decode)?; }
                events.push(fixture.events()?[before..].to_owned());
                ensure!((std::fs::read_dir(temp.path())?.count() > 0) == (from == Some(2500)), "from {from:?}");
            }
            ensure!(events[1] == events[2] && events[3].len() > events[1].len(), "{gpus} GPUs, {kv}: {events:?}");
            let allocated = |events: &str| events.matches(['D', 'A']).count();
            ensure!(allocated(&events[3]) == allocated(&events[1]), "{gpus} GPUs, {kv}: a dump allocates buffers");
            Ok(())
        })?;
    }
    Ok(())
}

/// Lists inside of a graph can't be read, so neither comes after the other.
#[test]
fn a_dump_and_graphs_refuse_each_other() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    let _lazy = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
    let temp = tempfile::tempdir()?;
    for dump_first in [false, true] {
        on_fixture(&Deployment::new(1, MediaMode::Off)?, true, |_, _, mut engine, _| {
            let reserves = [graph_reserve::current_envelope_bytes(0, 1 << 30)?];
            let error = if dump_first {
                engine.attach_selection_dump(dump(temp.path(), 0)?)?;
                engine.record_graphs(&reserves, None)
            } else {
                engine.record_graphs(&reserves, None)?;
                engine.attach_selection_dump(dump(temp.path(), 0)?)
            }.err().context("both together")?;
            ensure!(error.to_string().contains("DECODE_GRAPHS=off"), "{error}");
            ensure!(engine.graphs.is_some() != engine.selections.is_some());
            Ok(())
        })?;
    }
    Ok(())
}

/// The full model: 21 lists of indexers and 28 of the second pass, on one card and on two.
#[test]
fn the_full_model_has_49_lists() {
    let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let plan = LayerPlan::new(&cfg);
    let indexers = (0..3).chain((6..=74).step_by(4)).map(|physical| if physical < 54 { physical } else { physical + 28 });
    let wanted = indexers.map(|logical| (logical, logical)).chain((54..82).map(|logical| (logical, (logical - 28 - 2) / 4 * 4 + 2))).collect::<BTreeMap<_, _>>();
    assert_eq!(wanted.len(), 49);
    use crate::families::glm54::schedule::Phase;
    let bms = cfg.clone().with_kv_cache(cuteafd_core::MlaKvLayout::I4m);
    for list in [Schedule::new(&cfg, &plan, &[]), Schedule::pair(&cfg, &plan, &[], Phase::Decode), Schedule::pair(&cfg, &plan, &[], Phase::Prefill),
        Schedule::new(&bms, &plan, &[]), Schedule::prefill(&bms, &plan, &[])] {
        let points = points(&plan, &list).unwrap();
        assert_eq!(points.values().map(|point| (point.logical, point.source)).collect::<BTreeMap<_, _>>(), wanted);
        // The seven lists of the first pass, each in a buffer of its own.
        let kept = points.values().filter(|point| point.second).map(|point| (point.source, point.indices)).collect::<BTreeSet<_>>();
        assert_eq!(kept, (0..7).map(|n| (26 + 4 * n, Buf::LoopRows(n))).collect());
        assert!(points.values().all(|point| point.second == (54..82).contains(&point.logical)));
    }
}

/// Lists that name what is not there are refused, not written down.
#[test]
fn impossible_lists_are_refused() {
    let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let mut window = WindowPool::new(WindowPages::new(&cfg, 1), 1, 11, 8).unwrap();
    window.reserve(0, 0, 100).unwrap();
    let layout = Planned { history_pages: 10, context: 640, topk: TOPK, decode_rows: 64 };
    let rope = RopePositions::default();
    let tables = [StepTables::prefill(&layout, &window, &[Span { slot: 0, pages: &[4, 2], start: 0, rows: 100, rope: &rope }]).unwrap()];
    let slots = Slots { width: 4, first_window: 11, window: 128, shared: false };
    let of = |list: [i32; 4], length: i32, second| {
        let read = [Read { indices: list.repeat(100), lengths: vec![length; 100] }];
        rows(&tables, &read, slots, second, |position| position == 70).map(|rows| rows[0].ids.clone()).map_err(|error| format!("{error:#}"))
    };
    // Rows 3 and 69 of the first pass, and row 66 of the window, whose pages are 11 and 12.
    assert_eq!(of([4 * 64 + 3, 2 * 64 + 5, 12 * 64 + 2, -1], 3, true), Ok(vec![6, 138, 133]));
    for (list, length, second, message) in [([4 * 64, -1, -1, -1], 2, true, "empty slot"), ([4 * 64, 12 * 64, -1, -1], 2, false, "window"),
        ([3 * 64, -1, -1, -1], 1, true, "page table"), ([13 * 64, -1, -1, -1], 1, true, "page table"), ([0; 4], 5, true, "5 entries"), ([0; 4], -1, true, "-1 entries")] {
        let error = of(list, length, second).unwrap_err();
        assert!(error.contains(message) && error.contains("position 70 on GPU 0"), "{error}");
    }
    // Two GPUs that have to agree do not.
    let read = |slot: i32| Read { indices: vec![slot; 400], lengths: vec![1; 100] };
    let both = [tables[0].clone(), tables[0].clone()];
    assert!(rows(&both, &[read(4 * 64), read(4 * 64)], slots, false, |_| true).is_ok());
    let error = rows(&both, &[read(4 * 64), read(4 * 64 + 1)], slots, false, |_| true).unwrap_err().to_string();
    assert!(error.contains("different tokens for position 0"), "{error}");
}

/// In a decode step two GPUs have the pages in turn, and each leaves the rows of the other one's window pages empty. Exactly those may
/// be, and together the lists have to name the whole window.
#[test]
fn two_gpus_leave_only_the_others_window_pages_empty() {
    let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let rope = RopePositions::default();
    let layout = Planned { history_pages: 10, context: 640, topk: TOPK, decode_rows: 64 };
    // Inside of a page and at both of its ends, a window that is not full yet, and one that begins inside of page 0.
    for position in [30usize, 63, 64, 130, 191, 192, 200] {
        let mut window = WindowPool::new(WindowPages::new(&cfg, 2), 1, 11, 8).unwrap();
        for at in (0..position).step_by(64) {
            window.reserve(0, at, 64.min(position - at)).unwrap();
            window.commit(0, position.min(at + 64)).unwrap();
        }
        window.reserve(0, position, 1).unwrap();
        let spans = [Span { slot: 0, pages: &[4, 7, 2, 9], start: position, rows: 1, rope: &rope }];
        let tables = [0, 1].map(|rank| StepTables::decode(&layout, &window, &spans, 1, rank).unwrap());
        let chosen = [3, position / 2, position].into_iter().collect::<BTreeSet<_>>();
        let first = (position + 1).saturating_sub(128);
        let lists = [0usize, 1].map(|gpu| {
            let shape = tables[gpu].sequences[0];
            let place = |page: i32, token: usize| page * PAGE_ROWS as i32 + (token % PAGE_ROWS) as i32;
            let history = &table_row(shape.history, &tables[gpu].page_table, 0);
            let ring = table_row(shape.window, &tables[gpu].window_table, 0);
            let mut list = chosen.iter().filter(|&&token| token / PAGE_ROWS % 2 == gpu).map(|&token| place(history[token / PAGE_ROWS / 2], token)).collect::<Vec<_>>();
            let head = list.len();
            list.extend((first..=position).map(|token| match ring[token / PAGE_ROWS % ring.len()] { page if page < 0 => -1, page => place(page, token) }));
            (head, list)
        });
        let of = |tables: &[StepTables], lists: &[(usize, Vec<i32>)]| {
            let read = lists.iter().map(|(_, list)| Read { lengths: vec![list.len() as i32], indices: [&list[..], &[-1; 8]].concat() }).collect::<Vec<_>>();
            // Both lists have the same width here, so that of the longer one with some empty entries.
            let width = read.iter().map(|read| read.indices.len()).max().unwrap();
            let read = read.into_iter().map(|mut read| { read.indices.resize(width, -1); read }).collect::<Vec<_>>();
            rows(tables, &read, Slots { width, first_window: 11, window: 128, shared: true }, true, |_| true)
                .map(|rows| rows[0].ids.iter().copied().collect::<BTreeSet<_>>()).map_err(|error| format!("{error:#}"))
        };
        let wanted = chosen.iter().map(|&token| 2 * token as i32).chain((first..=position).map(|token| 2 * token as i32 + 1)).collect::<BTreeSet<_>>();
        assert_eq!(of(&tables, &lists), Ok(wanted), "position {position}");
        let refused = |tables: &[StepTables], lists: &[(usize, Vec<i32>)], message: &str| {
            let error = of(tables, lists).unwrap_err();
            assert!(error.contains(message), "position {position}: {error}");
        };
        // The row's own page is on GPU `owner`, and its entry there is empty; the other GPU has an entry for it.
        let owner = position / PAGE_ROWS % 2;
        let mut wrong = lists.clone();
        *wrong[owner].1.last_mut().unwrap() = -1;
        refused(&tables, &wrong, "whose page is on this GPU");
        let mut wrong = lists.clone();
        *wrong[1 - owner].1.last_mut().unwrap() = 11 * 64;
        refused(&tables, &wrong, "whose page is on the other GPU");
        // Neither GPU has the page, and both leave it empty as they should.
        let (mut bare, mut wrong) = (tables.clone(), lists.clone());
        let shape = bare[owner].sequences[0].window;
        bare[owner].window_table[shape.offset + position / PAGE_ROWS % shape.width] = -1;
        let page = first.max(position / PAGE_ROWS * PAGE_ROWS);
        let count = wrong[owner].1.len();
        wrong[owner].1[count - (position + 1 - page)..].fill(-1);
        refused(&bare, &wrong, "the GPUs together read");
        // A selected token may never be empty.
        let mut wrong = lists.clone();
        let gpu = usize::from(wrong[0].0 == 0);
        wrong[gpu].1[0] = -1;
        refused(&tables, &wrong, "an empty slot among the first");
    }
}
