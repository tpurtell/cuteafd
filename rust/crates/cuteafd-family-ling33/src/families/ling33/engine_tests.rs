use super::*;
use crate::families::ling33::memory::row_bytes;
use cuteafd_loader_ling33::families::ling33::{step::StepShape, testing::official_config};
use std::collections::{BTreeMap, BTreeSet};

/// Tables the loader's plan does not have yet (#1394, second milestone). When it has them this list is empty.
const NOT_PLANNED: [&str; 2] = ["pool_table", "pool_lengths"];

fn operands(schedule: &Schedule, gpu: usize) -> BTreeSet<Buf> {
    let mut bufs = BTreeSet::new();
    for (_, op) in schedule.ops.iter().enumerate().filter(|&(at, _)| schedule.runs_on(at, gpu)) {
        match op {
            Op::Program { pointers, .. } => bufs.extend(pointers.iter().map(|&(_, buf)| buf)),
            &(Op::Project { input, output, .. } | Op::ProjectHalf { input, output, .. }) => bufs.extend([input, output]),
            Op::ProjectStack { input, outputs, .. } => bufs.extend(outputs.iter().copied().chain([*input])),
            &Op::Join { output, .. } => bufs.extend([Buf::Half, output]),
            Op::SelectRoutes { .. } => bufs.extend([Buf::RouterLogits, Buf::RouteIds, Buf::RouteWeights]),
            Op::Embed | Op::Head | Op::Tap { .. } | Op::Share => bufs.extend([Buf::Hidden, Buf::Input]),
            Op::Hand { .. } => { bufs.insert(Buf::Delta); }
            Op::SendExperts { .. } | Op::LandExperts { .. } => bufs.extend([Buf::Wire, Buf::Shared, Buf::Delta]),
        }
    }
    bufs
}

/// The planner's buffers are as long as the rows that the engine puts into them.
#[test]
fn the_planned_buffers_hold_what_the_launches_use() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    for (gpus, gpu) in [(1, 0), (2, 0), (2, 1)] {
        let shape = StepShape { gpus, gpu, decode_rows: 128, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 };
        let layout = shape.layout(&cfg).unwrap();
        let bufs = operands(&Schedule::new(&cfg, gpus, &[]), gpu);
        for (n, (_, wave)) in layout.waves.iter().enumerate() {
            let rows = if n == 0 { 128 } else { 2752 };
            // Several operands may share a buffer: the last one ends it.
            let mut ends = BTreeMap::<&str, (usize, usize)>::new();
            for &buf in &bufs {
                let Some((arena, name)) = place(buf) else { continue };
                let (found, rows) = match arena { Arena::Wave => (wave.view(name), rows), Arena::Step => (layout.step.view(name), 2752) };
                if NOT_PLANNED.contains(&name) {
                    assert!(found.is_none(), "the plan has {name} now");
                    continue;
                }
                let found = found.unwrap_or_else(|| panic!("the plan has no {name} on GPU {gpu} of {gpus}")).bytes();
                let Some(row) = row_bytes(&cfg, buf, gpus) else { continue };
                let end = ends.entry(name).or_default();
                *end = (found, end.1.max(inner(&cfg, buf, gpus, 2752) + rows * row));
            }
            for (name, (found, needed)) in ends { assert_eq!(found, needed, "{name} on GPU {gpu} of {gpus}"); }
            // One table per row in decode; per sequence in prefill, at most 16 of them.
            let tables = if n == 0 { 128 } else { 16 };
            assert!(wave.view("page_table").unwrap().bytes() >= tables * 16384 * 4, "{gpus} GPUs");
            if n == 0 { assert!(wave.view("tables").unwrap().bytes() >= 3 * 16 * 4); }
        }
        if gpus == 2 { assert!(layout.step.view("reduction").unwrap().bytes() >= 2752 * cfg.hidden * 4); }
        if gpu == 0 { assert!(layout.step.view("logits").is_some()); }
    }
}

/// States and open blocks are found by the number of a layer among its kind, on the GPU that has it.
#[test]
fn every_gpu_finds_the_states_of_its_own_layers() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    for gpus in [1, 2] {
        let schedule = Schedule::new(&cfg, gpus, &[]);
        for gpu in 0..gpus {
            let cache = CacheLayout::new(&cfg, gpus, gpu, cuteafd_core::MlaKvLayout::Fp8, 64, 4).unwrap();
            let states = StateLayout::new(&cfg, gpus, gpu, cuteafd_core::MlaKvLayout::Fp8, KdaState::F32, 4, 0, 64).unwrap();
            let mla = cfg.mla_layers();
            for buf in operands(&schedule, gpu) {
                match buf {
                    Buf::Records(n) | Buf::IndexKeys(n) => assert!(cache.local_bank(n).is_some(), "MLA layer {n} on GPU {gpu} of {gpus}"),
                    Buf::Tails(n) | Buf::IndexReplay(n) => assert!(states.owned_mla_layers.contains(&mla[n]), "MLA layer {n} on GPU {gpu} of {gpus}"),
                    Buf::KdaState(n) | Buf::KdaConv(n) | Buf::KdaReplay(n) => assert!(n < states.kda.layers),
                    _ => {}
                }
            }
            assert_eq!(states.tail(states.mla_layers - 1, 3).end, states.tails_bytes().unwrap());
        }
    }
}
