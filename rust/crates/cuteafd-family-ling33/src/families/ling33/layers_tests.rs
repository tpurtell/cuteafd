use super::*;
use crate::families::ling33::memory::{field, row_bytes};
use cuteafd_loader_ling33::families::ling33::testing::official_config;
use std::collections::{BTreeMap, BTreeSet};

fn cfg() -> Ling33Config { Ling33Config::from_hf(&official_config()).unwrap() }

fn count(schedule: &Schedule, wanted: Kernel) -> usize {
    schedule.ops.iter().filter(|op| matches!(op, Op::Program { kernel, .. } if *kernel == wanted)).count()
}

#[test]
fn every_layer_has_its_attention_and_its_feed_forward() {
    let schedule = Schedule::new(&cfg(), 1, &[]);
    assert_eq!(schedule.layers.len(), 72);
    assert_eq!(count(&schedule, Kernel::Kda), 63);
    for kernel in [Kernel::RankPack, Kernel::Absorb, Kernel::IndexProducer, Kernel::IndexTopk, Kernel::IndexExpand, Kernel::Attention,
        Kernel::GateValues] {
        assert_eq!(count(&schedule, kernel), 9, "{kernel:?}");
    }
    // Two norms a layer and the last one.
    assert_eq!(count(&schedule, Kernel::Norm), 145);
    assert_eq!((count(&schedule, Kernel::SwigluDense), count(&schedule, Kernel::SwigluShared), count(&schedule, Kernel::SwigluClamped)), (4, 60, 8));
    assert_eq!(count(&schedule, Kernel::RouterScores), 68);
    // The shared experts that clamp are those of the last 8 layers.
    let clamped = schedule.layers.iter().filter(|layer| schedule.ops[layer.shared.clone()].iter()
        .any(|op| matches!(op, Op::Program { kernel: Kernel::SwigluClamped, .. }))).map(|layer| layer.layer).collect::<Vec<_>>();
    assert_eq!(clamped, (64..72).collect::<Vec<_>>());
}

#[test]
fn the_parts_of_the_layers_tile_the_list() {
    for gpus in [1, 2] {
        let schedule = Schedule::new(&cfg(), gpus, &[55, 63, 71]);
        let mut at = schedule.entry.end;
        for layer in &schedule.layers {
            assert_eq!(layer.front.start, at, "layer {}", layer.layer);
            assert_eq!(layer.routed, layer.layer >= 4);
            if layer.routed {
                assert!(matches!(schedule.ops[layer.front.end], Op::SendExperts { layer: sent } if sent == layer.layer));
                assert_eq!((layer.shared.start, layer.land.start), (layer.front.end + 1, layer.shared.end));
                assert!(matches!(schedule.ops[layer.land.start], Op::LandExperts { .. }));
            }
            at = layer.land.end;
        }
        assert_eq!((at, schedule.exit.end), (schedule.exit.start, schedule.ops.len()));
        assert!(matches!(schedule.ops.last(), Some(Op::Head)));
        assert_eq!(schedule.ops.iter().filter(|op| matches!(op, Op::Tap { .. })).count(), 3);
    }
}

#[test]
fn state_is_numbered_by_kind_of_layer() {
    let schedule = Schedule::new(&cfg(), 1, &[]);
    let mut states = Vec::new();
    let mut tails = Vec::new();
    for op in &schedule.ops {
        let Op::Program { pointers, .. } = op else { continue };
        for &(name, buf) in pointers {
            match buf {
                Buf::KdaState(n) => states.push(n),
                Buf::Tails(n) => { assert_eq!(name, "tails"); tails.push(n) }
                _ => {}
            }
        }
    }
    assert_eq!(states, (0..63).collect::<Vec<_>>());
    assert_eq!(tails, (0..9).collect::<Vec<_>>());
}

/// Before its rows are accepted, a step changes nothing that outlives it: exactly the KDA core and the index producer take the
/// flag, and they are the only writers of state.
#[test]
fn only_the_writers_of_state_know_of_rows_that_may_be_rejected() {
    let schedule = Schedule::new(&cfg(), 1, &[]);
    for op in &schedule.ops {
        let Op::Program { kernel, pointers, .. } = op else { continue };
        let writes = pointers.iter().any(|&(_, buf)| matches!(buf, Buf::KdaState(_) | Buf::KdaConv(_) | Buf::Tails(_)));
        assert_eq!(op.speculates(), writes, "{kernel:?}");
        assert_eq!(writes, matches!(kernel, Kernel::Kda | Kernel::IndexProducer), "{kernel:?}");
    }
}

#[test]
fn two_gpus_take_the_mla_layers_by_turns_or_as_the_plan_says() {
    assert_eq!(Schedule::new(&cfg(), 2, &[]), Schedule::over(&cfg(), 2, MlaOwners::ByTurns, &[], MlaKvLayout::Fp8));
    for (layout, wanted) in [(MlaOwners::ByTurns, [0, 1, 0, 1, 0, 1, 0, 1, 0]), (MlaOwners::MostOnFirst, [0, 1, 0, 0, 0, 1, 0, 0, 0])] {
        take_the_mla_layers(layout, wanted);
    }
    assert!(Schedule::new(&cfg(), 1, &[]).ops.iter().all(|op| !matches!(op, Op::Join { .. } | Op::Hand { .. } | Op::Share | Op::ProjectHalf { .. })));
}

fn take_the_mla_layers(layout: MlaOwners, wanted: [usize; 9]) {
    let schedule = Schedule::over(&cfg(), 2, layout, &[], MlaKvLayout::Fp8);
    let mut owners = Vec::new();
    for (at, op) in schedule.ops.iter().enumerate() {
        match op {
            Op::Program { kernel: Kernel::Attention, pointers, .. } => {
                let n = pointers.iter().find_map(|&(_, buf)| match buf { Buf::Records(n) => Some(n), _ => None }).unwrap();
                let owner = wanted[n];
                assert!(schedule.runs_on(at, owner) && !schedule.runs_on(at, 1 - owner));
                owners.push(owner);
            }
            // Both split a KDA layer and every MLP.
            Op::Program { kernel: Kernel::Kda | Kernel::SwigluShared | Kernel::RouterScores, .. } | Op::Hand { .. } | Op::Join { .. } =>
                assert!(schedule.runs_on(at, 0) && schedule.runs_on(at, 1)),
            Op::Embed | Op::Head => assert!(!schedule.runs_on(at, 1)),
            _ => {}
        }
    }
    assert_eq!(owners, wanted);
    let hands = schedule.ops.iter().filter_map(|op| match op { Op::Hand { owner } => Some(*owner), _ => None }).collect::<Vec<_>>();
    assert_eq!(hands, owners);
    // `o_proj`, a dense `down_proj`, and the experts with the shared one.
    assert_eq!(schedule.ops.iter().filter(|op| matches!(op, Op::Join { .. })).count(), 63 + 4 + 68);
}

/// By GPU, how many sections have more than two launches, and how many launches lie outside those: the joins not counted.
fn cut(gpus: usize, on_cards: &BTreeSet<usize>) -> Vec<[usize; 2]> {
    let schedule = Schedule::new(&cfg(), gpus, &[]);
    let sections = schedule.sections(on_cards);
    for section in &sections {
        for at in section.clone() {
            let op = &schedule.ops[at];
            assert!(!op.reads_widths() && (!op.joins() || schedule.sends_nothing(at, on_cards)), "launch {at} in a graph: {op:?}");
        }
    }
    (0..gpus).map(|gpu| {
        let launches = |ops: Range<usize>| ops.filter(|&at| schedule.runs_on(at, gpu) && !schedule.ops[at].joins()).count();
        let graphs = sections.iter().filter(|section| launches((*section).clone()) > 2).collect::<Vec<_>>();
        let held = graphs.iter().map(|section| launches((*section).clone())).sum::<usize>();
        [graphs.len(), launches(0..schedule.ops.len()) - held]
    }).collect()
}

#[test]
fn a_graph_holds_what_lies_between_two_joins() {
    let (all, none) = ((4..72).collect::<BTreeSet<_>>(), BTreeSet::new());
    // One GPU with its experts: the dense layers with the first routed one, then a layer each, and an MLA layer in two parts around
    // the two launches that take the widths of the tables. Outside: those 18, and the last norm.
    assert_eq!(cut(1, &all), [[1 + 67 + 9, 19]]);
    // Experts on the Sparks: their start ends a graph, and the shared expert is one of its own.
    assert_eq!(cut(1, &none), [[1 + 67 + 9 + 68, 19]]);
    assert_eq!(cut(2, &all), [[145, 15], [143, 13]]);
    assert_eq!(cut(2, &none), [[213, 15], [211, 13]]);
    // Every send is a cut, and each pair of launches that take the widths.
    let schedule = Schedule::new(&cfg(), 1, &[]);
    assert_eq!(schedule.sections(&none).len(), 1 + 2 * 68 + 9);
}

#[test]
fn a_prefetch_learns_what_follows_the_experts() {
    let schedule = Schedule::new(&cfg(), 1, &[]);
    let after = schedule.reads_after(6);
    assert_eq!(after[0], Read::Weight(Weight::InputNorm(7)));
    assert!(after.contains(&Read::Matrix(7, Matrix::KvA)) && after.contains(&Read::Weight(Weight::IndexKw(7))));
    assert!(!after.contains(&Read::Matrix(7, Matrix::Q)));
    assert_eq!(schedule.reads_after(71), [Read::Weight(Weight::FinalNorm), Read::Head]);
}

#[test]
fn a_table_that_the_kernels_would_misread_is_refused() {
    let check = |offset, width, stride, rows, entries| Table { offset, width, stride }.check("page", rows, entries).map_err(|error| error.to_string());
    for (table, rows, entries) in [((0, 4, 4), 64, 256), ((7, 5, 0), 2752, 12), ((0, 4, 6), 2, 10)] {
        check(table.0, table.1, table.2, rows, entries).unwrap();
        assert!(check(table.0, table.1, table.2, rows, entries - 1).unwrap_err().contains("ends at entry"), "{table:?}");
    }
    assert!(check(0, 0, 0, 1, 9).unwrap_err().contains("no columns"));
    assert!(check(0, 4, 3, 2, 99).unwrap_err().contains("apart"));
}

/// Every row plane and table of the list has a size or is a table, by one name.
#[test]
fn every_buffer_of_the_list_has_a_name_or_an_owner() {
    let cfg = cfg();
    for gpus in [1, 2] {
        let schedule = Schedule::new(&cfg, gpus, &[]);
        let mut names = BTreeMap::new();
        let mut buffers = BTreeSet::new();
        for op in &schedule.ops {
            match op {
                Op::Program { pointers, .. } => buffers.extend(pointers.iter().map(|&(_, buf)| buf)),
                Op::Project { input, output, .. } | Op::ProjectHalf { input, output, .. } => buffers.extend([*input, *output]),
                Op::ProjectStack { input, outputs, .. } => { buffers.insert(*input); buffers.extend(outputs) }
                Op::Join { output, .. } => { buffers.insert(*output); }
                _ => {}
            }
        }
        for buf in buffers {
            let owned = matches!(buf, Buf::PoolLogical | Buf::WireScales | Buf::Scratch | Buf::TopkScratch | Buf::KdaState(_) | Buf::KdaConv(_)
                | Buf::KdaReplay(_) | Buf::Tails(_) | Buf::IndexReplay(_) | Buf::Records(_) | Buf::IndexKeys(_) | Buf::Weight(_));
            assert_eq!(field(buf).is_none(), owned, "{buf:?}");
            if let Some(name) = field(buf) {
                assert!(names.insert(name, buf).is_none(), "{name} twice");
                assert_eq!(row_bytes(&cfg, buf, gpus).is_none(), matches!(buf, Buf::PageTable | Buf::PoolTable), "{buf:?}");
            }
        }
    }
    assert_eq!(row_bytes(&cfg, Buf::Query, 1), Some(64 * 576 * 2));
    assert_eq!((row_bytes(&cfg, Buf::KdaQ, 1), row_bytes(&cfg, Buf::KdaQ, 2), row_bytes(&cfg, Buf::KdaBeta, 2)), (Some(16384), Some(8192), Some(64)));
    assert_eq!(row_bytes(&cfg, Buf::Wire, 1), Some(4096 + 128));
}

/// With BMS records the writer has the open pages of its own layer, 64 rows of 512 numbers for every MLA layer of its GPU in a slot,
/// and each attention lies between its layer's two seals, on the GPU that has the layer. Nothing else of the list changes.
#[test]
fn bms_records_add_open_rows_and_seals() {
    let cfg = cfg();
    for (gpus, owners, layers) in [(1, MlaOwners::ByTurns, [9, 9]), (2, MlaOwners::ByTurns, [5, 4]), (2, MlaOwners::MostOnFirst, [7, 2])] {
        let (plain, bms) = (Schedule::over(&cfg, gpus, owners, &[63], MlaKvLayout::Fp8), Schedule::over(&cfg, gpus, owners, &[63], MlaKvLayout::I4m));
        assert!(!plain.bms() && bms.bms());
        let mut writers = 0;
        for (at, op) in bms.ops.iter().enumerate() {
            match op {
                Op::Program { kernel: Kernel::RankPack, pointers, scalars, .. } => {
                    let owner = owners.card(writers, gpus);
                    assert_eq!(pointers[8..], [("kv_cache", Buf::Records(writers)), ("staging", Buf::OpenRows(writers)), ("staging_slots", Buf::OpenSlots), ("launch_rows", Buf::LaunchRows)]);
                    assert_eq!(*scalars, [Value::Rows, Value::OpenStride(layers[owner] * 64 * 512), Value::LaunchStride, Value::RopeScale]);
                    assert!(bms.runs_on(at, owner) && (gpus == 1 || !bms.runs_on(at, 1 - owner)));
                    writers += 1;
                }
                Op::Program { kernel: Kernel::Attention, pointers, .. } => {
                    let n = writers - 1;
                    assert!(pointers.contains(&("kv_cache", Buf::Records(n))));
                    assert_eq!([&bms.ops[at - 1], &bms.ops[at + 1]], [&Op::Seal { n, after: false }, &Op::Seal { n, after: true }]);
                    for at in [at - 1, at + 1] { assert!((0..gpus).all(|gpu| bms.runs_on(at, gpu) == (gpu == owners.card(n, gpus)))); }
                }
                _ => {}
            }
        }
        assert_eq!((writers, bms.ops.len()), (9, plain.ops.len() + 18));
        let rest = |list: &Schedule| list.ops.iter().filter(|op| !matches!(op, Op::Seal { .. } | Op::Program { kernel: Kernel::RankPack, .. })).cloned().collect::<Vec<_>>();
        assert_eq!(rest(&plain), rest(&bms));
        assert_eq!(bms.layers.last().unwrap().land.end, bms.exit.start);
    }
}
