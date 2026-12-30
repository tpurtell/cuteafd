//! Two GPUs on the fixture, with the encoded core of the 2 bpw package: which GPU runs what, on whose memory, and what the
//! two exchange. The first real start is this deployment.
use super::*;
use crate::families::ling33::{layers::{Join, Matrix}, projections::matrix_shape};
use crate::shared::{dense_trellis::projections::Loaded, peer_split::order::{self, Step, MAIN_STREAM}};
use std::collections::VecDeque;

const TWO: Setup = Setup { gpus: 2, waves: 1, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv: cuteafd_core::MlaKvLayout::Fp8 };

/// The GPU whose memory holds `address`.
fn home(rig: &Rig<'_>, address: usize) -> Result<Option<usize>> {
    let (fixture, library) = rig.fixture();
    Ok(fixture.device_extent(library, address)?.map(|(device, _)| device as usize))
}

/// Each GPU runs its part of the list in order, a sparse MLA layer whole on one of them in turn, and no launch has an
/// operand in the other one's memory.
#[test]
fn each_gpu_runs_its_part_of_the_list_on_its_own_memory() -> Result<()> {
    on_cards(TWO, |mut rig| {
        let mut request = rig.request(0, 600)?;
        for decode in [false, true] {
            rig.record()?;
            let route = if decode {
                rig.step(&mut request, &[7], false)?;
                Route::decode(DECODE)?
            } else {
                rig.prefill(&mut request, &text(100))?;
                Route::Prefill
            };
            let launched = rig.all_launched()?;
            for gpu in 0..2 {
                let own = rig.own(gpu)?;
                let ran = launched.iter().filter(|launch| launch.gpu == gpu && own.contains(&launch.name)).map(|launch| launch.name.clone()).collect::<Vec<_>>();
                assert_eq!(ran, rig.listed_on(route, gpu), "GPU {gpu}, decode {decode}");
                // The matrices as well: more launches than the step's own programs.
                let all = launched.iter().filter(|launch| launch.gpu == gpu).collect::<Vec<_>>();
                assert!(all.len() > ran.len());
                for launch in all {
                    for &pointer in launch.pointers.iter().filter(|&&pointer| pointer != 0) {
                        assert_eq!(home(&rig, pointer)?, Some(gpu), "{} on GPU {gpu}", launch.name);
                    }
                }
            }
            // The layers 2 and 3 have the sparse MLA: the first of them on GPU 0, the second on GPU 1.
            for (n, owner) in [(0, 0), (1, 1)] {
                let records = rig.address_on(owner, 0, Buf::Records(n))?;
                assert_eq!(home(&rig, records)?, Some(owner));
                assert!(rig.address_on(1 - owner, 0, Buf::Records(n)).is_err() && rig.address_on(1 - owner, 0, Buf::Tails(n)).is_err());
                let with = |gpu| launched.iter().filter(|launch| launch.gpu == gpu && launch.pointers.contains(&records)).count();
                assert!(with(owner) > 0 && with(1 - owner) == 0, "the records of MLA layer {n}");
            }
        }
        // A KDA layer runs on both, each with its half of the heads and its own state.
        let kda = name(rig.cfg(), Kernel::Kda, Route::Prefill, rank(2, 0));
        assert_eq!(name(rig.cfg(), Kernel::Kda, Route::Prefill, rank(2, 1)), kda);
        assert!(kda.starts_with("ling332_"), "{kda}");
        assert_ne!(rig.address_on(0, 0, Buf::KdaState(0))?, rig.address_on(1, 0, Buf::KdaState(0))?);
        Ok(())
    })
}

/// What one GPU sends the other, in the order of the list: the embedded rows from GPU 0, the output of an MLA layer from the
/// GPU that has it, and for a matrix shared by its inputs each one's half.
#[test]
fn the_gpus_exchange_rows_in_the_order_of_the_list() -> Result<()> {
    for sparks in [&[][..], &[2]] {
        on_cards(Setup { sparks, ..TWO }, |rig| check_exchange(rig, false, &[0, 1]))?;
        on_cards_drafting(Setup { sparks, ..TWO }, Extra { owners: MlaOwners::MostOnFirst, ..Extra::default() }, |rig| check_exchange(rig, false, &[0, 1, 0, 0]))?;
    }
    Ok(())
}

/// The halves of FP8 matrices go over in FP32, from where the launch has left them. The experts' parts stay in BF16, and for a layer on
/// the Sparks GPU 1 sends its shared expert as it is.
#[test]
fn halves_of_fp8_matrices_go_over_in_fp32() -> Result<()> {
    [&[][..], &[2]].into_iter().try_for_each(|sparks| on_official_cards(Setup { sparks, ..TWO }, |rig| check_exchange(rig, true, &[0, 1])))?;
    // As beside a drafter without Sparks: most MLA layers on the first card.
    on_cards_drafting(TWO, Extra { official: true, owners: MlaOwners::MostOnFirst, ..Extra::default() }, |rig| check_exchange(rig, true, &[0, 1, 0, 0]))
}

/// `wanted`: the GPU that hands over the output of each MLA layer.
fn check_exchange(mut rig: Rig<'_>, fp8: bool, wanted: &[usize]) -> Result<()> {
    let (fixture, library) = rig.fixture();
    let mut request = rig.request(0, 600)?;
    rig.backend.engine.drain()?;
    fixture.forget_peer_operations(library)?;
    rig.record()?;
    rig.prefill(&mut request, &text(100))?;
    rig.backend.engine.drain()?;
    let bytes = 100 * rig.cfg().hidden * 2;
    // Where the launches of the FP8 parts have written, one place on each GPU.
    let written = rig.all_launched()?.into_iter().filter(|launch| launch.name.starts_with("native_attention_") && launch.name.contains("_f32")).map(|launch| (launch.gpu, launch.pointers[3]))
        .collect::<BTreeSet<_>>();
    assert_eq!(written.iter().map(|&(gpu, _)| gpu).collect::<Vec<_>>(), if fp8 { vec![0, 1] } else { vec![] });
    let sum = |gpu: usize| written.iter().find(|&&(of, _)| of == gpu).expect("a part on each GPU").1;
    // A copy has bytes; the signal behind it and the other GPU's wait have none.
    let pushed = fixture.peer_operations(library)?.into_iter().filter(|op| op.bytes > 0).collect::<Vec<_>>();
    let list = &rig.backend.engine.list;
    let mut expected = Vec::new();
    for (at, op) in list.ops.iter().enumerate() {
        for gpu in (0..2).filter(|&gpu| list.runs_on(at, gpu)) {
            match *op {
                Op::Share if gpu == 0 => expected.push((rig.address_on(0, 1, Buf::Hidden)?, Some(rig.address_on(1, 1, Buf::Hidden)?), bytes)),
                Op::Hand { owner } if gpu == owner =>
                    expected.push((rig.address_on(owner, 1, Buf::Delta)?, Some(rig.address_on(1 - owner, 1, Buf::Delta)?), bytes)),
                // A half goes into the exchange's own memory on the other GPU.
                Op::Join { join: Join::Matrix { .. }, .. } if fp8 => expected.push((sum(gpu), None, 2 * bytes)),
                Op::Join { join: Join::Experts { layer }, .. } if gpu == 1 && !rig.backend.host().on_card(layer) =>
                    expected.push((rig.address_on(gpu, 1, Buf::Shared)?, None, bytes)),
                Op::Join { .. } => expected.push((rig.address_on(gpu, 1, Buf::Half)?, None, bytes)),
                _ => {}
            }
        }
    }
    assert_eq!(pushed.len(), expected.len(), "{pushed:?}");
    for (op, (from, to, bytes)) in pushed.iter().zip(&expected) {
        assert_eq!((op.src, op.bytes), (*from, *bytes), "{op:?}");
        let sender = home(&rig, op.src)?.context("a row that is on no GPU")?;
        assert_eq!(home(&rig, op.dst)?, Some(1 - sender), "{op:?}");
        if let Some(to) = to { assert_eq!(op.dst, *to); }
    }
    // The owners hand over. Halves are those of matrices and of the experts' sums.
    let hands = list.ops.iter().filter_map(|op| match op { Op::Hand { owner } => Some(*owner), _ => None }).collect::<Vec<_>>();
    assert_eq!(hands, wanted);
    let joins = |matrix: bool| list.ops.iter().filter(|op| matches!(op, Op::Join { join, .. } if matches!(join, Join::Matrix { .. }) == matrix)).count();
    assert!(joins(true) > 0 && joins(false) > 0);
    assert_eq!(expected.len(), 1 + hands.len() + 2 * (joins(true) + joins(false)));
    Ok(())
}

/// Every FP8 matrix of the list in its order: the program of its shape on this card, one for every unit and the counted one
/// for decode, with the weights and scales of that matrix.
#[test]
fn every_fp8_matrix_runs_its_program_on_its_weights_and_scales() -> Result<()> {
    for gpus in [1, 2] {
        // `o` of two KDA layers, `down` of the dense layer and of three shared experts come in parts.
        on_official_cards(Setup { gpus, ..TWO }, |rig|
            check_fp8_matrices(rig, gpus, |_, matrix| matches!(matrix, Matrix::Beta | Matrix::HeadGate), if gpus == 2 { 2 + 1 + 3 } else { 0 }))?;
    }
    Ok(())
}

/// A package with `f_proj` and `g_proj` in FP8 runs these two, and only these, with the same programs, beside a core in 16 bits
/// or INT8. What two cards exchange stays in BF16.
#[test]
fn fp8_gates_of_a_package_run_the_programs_of_the_official_checkpoint() -> Result<()> {
    let bf16 = |layer: usize, matrix: Matrix| !matches!((layer, matrix), (0 | 1, Matrix::OutGate) | (0, Matrix::Decay));
    for policy in [Policy::Exact, Policy::Int8] {
        for gpus in [1, 2] { on_gated_cards(Setup { gpus, ..TWO }, policy, |rig| check_fp8_matrices(rig, gpus, bf16, 0))?; }
    }
    on_gated_cards(TWO, Policy::Exact, |rig| check_exchange(rig, false, &[0, 1]))
}

/// `other`: the matrices that are not in FP8. `wanted`: how many on each card give a part of their product.
fn check_fp8_matrices(mut rig: Rig<'_>, gpus: usize, other: impl Fn(usize, Matrix) -> bool, wanted: usize) -> Result<()> {
    let mut request = rig.request(0, 600)?;
    for decode in [false, true] {
        rig.record()?;
        let rows = if decode { rig.step(&mut request, &[7], false)?; 1 } else { rig.prefill(&mut request, &text(100))?; 100 };
        let launched = rig.all_launched()?;
        let engine = &rig.backend.engine;
        for (n, gpu) in engine.gpus.iter().enumerate() {
            let own = launched.iter().filter(|launch| launch.gpu == n && launch.name.starts_with("native_attention_")).collect::<Vec<_>>();
            // All parts go to one place, which is no buffer of the list.
            let sum = own.iter().find(|launch| launch.name.contains("_f32")).map(|launch| launch.pointers[3]);
            let mut expected = Vec::new();
            let address = |buf| rig.address_on(n, usize::from(!decode), buf);
            let mut parts = 0;
            for (at, op) in engine.list.ops.iter().enumerate().filter(|&(at, _)| engine.list.runs_on(at, n)) {
                let (layer, matrices) = match *op {
                    Op::Project { layer, matrix, input, output } | Op::ProjectHalf { layer, matrix, input, output } => (layer, vec![(matrix, input, output)]),
                    Op::ProjectStack { layer, ref matrices, input, ref outputs } =>
                        (layer, matrices.iter().zip(outputs).map(|(&matrix, &output)| (matrix, input, output)).collect()),
                    _ => continue,
                };
                for (matrix, input, output) in matrices {
                    let Loaded::Fp8(weights) = gpu.weights.matrix(layer, matrix)? else {
                        assert!(other(layer, matrix), "{matrix:?} of layer {layer} is not in FP8");
                        continue;
                    };
                    let [inputs, outputs] = matrix_shape(&engine.cfg, layer, matrix, gpus);
                    let part = weights.output == ProjectionOutput::F32;
                    let name = format!("native_attention_n{outputs}_k{inputs}_m{}{}{}", if decode { DECODE } else { 4096 }, if part { "_f32" } else { "" },
                        if decode { "_live" } else { "_static" });
                    // A part of the sum lands in FP32, and a half stays there until the join, which comes next on this GPU.
                    if part { parts += 1; }
                    if matches!(op, Op::ProjectHalf { .. }) {
                        assert!(part);
                        let next = (at + 1..engine.list.ops.len()).find(|&at| engine.list.runs_on(at, n)).unwrap();
                        assert!(matches!(engine.list.ops[next], Op::Join { join: Join::Matrix { layer: of, matrix: which }, .. } if (of, which) == (layer, matrix)));
                    }
                    let (output, sum) = (address(output)?, sum.unwrap_or_default());
                    assert!(!part || sum != output);
                    expected.push((name, vec![address(input)?, weights.weight.ptr as usize, weights.scales.ptr as usize, if part { sum } else { output }]));
                }
            }
            let found = own.iter().map(|launch| (launch.name.clone(), launch.pointers[..4].to_vec())).collect::<Vec<_>>();
            assert_eq!(found, expected, "GPU {n} of {gpus}, decode {decode}");
            let scratch = own.iter().map(|launch| (launch.pointers[4], launch.scalars[0] as usize)).collect::<BTreeSet<_>>();
            assert_eq!(scratch.len(), 1, "one scratch and all rows: {scratch:?}");
            if !decode { assert_eq!(scratch.first().unwrap().1, rows); }
            assert_eq!(parts, wanted);
        }
    }
    Ok(())
}

/// The weights on each GPU are those of its own card: its half of what the two share, and the MLA layers it has.
#[test]
fn each_gpu_holds_the_weights_of_its_own_card() -> Result<()> {
    hold_their_weights(MlaOwners::ByTurns, [1, 1])?;
    hold_their_weights(MlaOwners::MostOnFirst, [3, 1])
}

/// `layers`: how many MLA layers each GPU has.
fn hold_their_weights(owners: MlaOwners, layers: [usize; 2]) -> Result<()> {
    on_cards_drafting(TWO, Extra { owners, ..Extra::default() }, |rig| {
        let mut differ = 0;
        for gpu in 0..2 {
            let (own, other) = (&rig.mounted[gpu], &rig.mounted[1 - gpu]);
            assert_eq!(own.layout().views().keys().filter(|name| name.ends_with(".w_kc_t")).count(), layers[gpu], "GPU {gpu}");
            let backing = rig.backend.engine.gpus[gpu].weights.backing()?.buffer;
            for (name, region) in own.layout().views() {
                let mut on_card = vec![0; region.bytes()];
                rig.backend.read(gpu, view(backing, region.offset(), region.bytes())?, &mut on_card)?;
                assert!(on_card == own.view_bytes(name)?, "{name} on GPU {gpu}");
                differ += usize::from(other.view_bytes(name).is_ok_and(|theirs| theirs != on_card));
            }
        }
        // Without halves that differ the comparison above would say nothing.
        assert!(differ > 16, "{differ} regions differ between the cards");
        Ok(())
    })
}

/// A plan whose buffers are not the engine's is refused before anything is allocated for the step.
#[test]
fn the_engine_refuses_a_plan_with_other_buffers() {
    let swapped: fn(usize, StepLayout) -> StepLayout = |gpu, mut planned| {
        if gpu == 1 {
            let fields = planned.step.views().iter().map(|(name, region)| (match name.as_str() { "gate" => "kda_gate", "kda_gate" => "gate", name => name }.to_owned(),
                region.bytes())).collect::<Vec<_>>();
            planned.step = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(planned.step.id().to_owned(), fields).unwrap();
        }
        planned
    };
    let error = on_cards(Setup { plan: swapped, ..TWO }, |_| Ok(())).expect_err("the MLP's gate as the KDA layer's").to_string();
    assert!(error.contains("ling33.step.1: gate has ") || error.contains("ling33.step.1: kda_gate has "), "{error}");
}

/// What the fixture took since [`Recorded::start`], by GPU in the order it was queued: a launch reads each of its operands,
/// a copy writes the other GPU's rows. That a launch may write its operand changes nothing against the other GPU's copy.
#[derive(Default)]
struct Recorded {
    queued: [Vec<Step>; 2],
    pushes: order::Schedule,
    events: usize,
}

impl Recorded {
    fn start(&mut self, rig: &Rig<'_>) -> Result<()> {
        let (fixture, library) = rig.fixture();
        rig.backend.engine.drain()?;
        fixture.forget_peer_operations(library)?;
        rig.record()?;
        self.events = fixture.events()?.len();
        Ok(())
    }

    fn take(&mut self, rig: &Rig<'_>) -> Result<()> {
        let (fixture, library) = rig.fixture();
        let launched = rig.all_launched()?;
        // The fixture keeps no more of them.
        assert!(launched.len() < 2048);
        let (mut launched, mut exchanged) = (launched.into_iter(), fixture.peer_operations(library)?.into_iter());
        let gpus = &rig.backend.engine.gpus;
        for event in fixture.events()?[self.events..].chars() {
            if event == 'k' {
                let launch = launched.next().context("an event without its launch")?;
                self.queued[launch.gpu].extend(launch.pointers.iter().filter(|&&pointer| pointer != 0).map(|&pointer|
                    Step::Read { gpu: launch.gpu, stream: MAIN_STREAM, plane: pointer..pointer + 1, what: launch.name.clone() }));
            } else if matches!(event, 'p' | 'w' | 'c') {
                let op = exchanged.next().context("an event without its operation")?;
                let gpu = gpus.iter().position(|gpu| gpu.stream.raw as usize == op.stream).context("a stream of no GPU")?;
                let steps = &mut self.queued[gpu];
                if op.bytes > 0 {
                    steps.push(Step::Read { gpu, stream: MAIN_STREAM, plane: op.src..op.src + op.bytes, what: "a copy".into() });
                    steps.push(Step::Write { gpu, stream: MAIN_STREAM, plane: op.dst..op.dst + op.bytes, what: format!("a copy from GPU {gpu}") });
                }
                match event {
                    'p' => {
                        steps.push(Step::Signal { gpu, stream: MAIN_STREAM, flag: op.flag });
                        self.pushes.push(gpu, "ling33", op.flag, "push");
                    }
                    'w' => {
                        steps.push(Step::Wait { gpu, stream: MAIN_STREAM, flag: op.flag });
                        self.pushes.wait(gpu, "ling33", op.flag, "wait");
                    }
                    _ => {}
                }
            }
        }
        assert!(launched.next().is_none() && exchanged.next().is_none(), "the events are not those of the launches and copies");
        Ok(())
    }

    /// The steps in an order in which they can run. GPU `ahead` goes on for as long as it can; the other one is late, and
    /// takes a step only when the first has to wait for it.
    fn run(&self, ahead: usize) -> Result<Vec<Step>> {
        let mut queued = self.queued.clone().map(VecDeque::from);
        let mut signals = BTreeMap::<usize, usize>::new();
        let mut out = Vec::new();
        loop {
            let ready = |gpu: usize| match queued[gpu].front() {
                Some(Step::Wait { flag, .. }) => signals.get(flag).is_some_and(|&open| open > 0),
                step => step.is_some(),
            };
            let Some(gpu) = [ahead, 1 - ahead].into_iter().find(|&gpu| ready(gpu)) else { break };
            let step = queued[gpu].pop_front().expect("ready");
            match step {
                Step::Signal { flag, .. } => *signals.entry(flag).or_default() += 1,
                Step::Wait { flag, .. } => *signals.get_mut(&flag).expect("ready") -= 1,
                _ => {}
            }
            out.push(step);
        }
        ensure!(queued.iter().all(VecDeque::is_empty), "the GPUs wait for each other at {:?} and {:?}", queued[0].front(), queued[1].front());
        Ok(out)
    }
}

/// No copy lands on rows that the other GPU still reads or writes, however late that one is: over a prompt of three units with
/// two in flight, of which the third takes the buffers of the first, and over two decode steps in the same ones.
#[test]
fn a_copy_waits_for_the_other_gpu_to_be_done_with_its_rows() -> Result<()> { on_cards(Setup { waves: 2, ..TWO }, check_copies) }

#[test]
fn a_copy_of_fp32_halves_waits_as_well() -> Result<()> { on_official_cards(Setup { waves: 2, ..TWO }, check_copies) }

fn check_copies(mut rig: Rig<'_>) -> Result<()> {
    let (fixture, library) = rig.fixture();
    fixture.trace_program_launches(library)?;
    let mut request = rig.request(0, 700)?;
    let mut recorded = Recorded::default();
    recorded.start(&rig)?;
    rig.prefill(&mut request, &text(600))?;
    recorded.take(&rig)?;
    recorded.start(&rig)?;
    rig.step(&mut request, &[5], false)?;
    rig.accept(&mut request, 600, &[5], Some(1), false, false)?;
    rig.step(&mut request, &[6], false)?;
    recorded.take(&rig)?;

    assert_eq!(order::check(&recorded.pushes), Ok(()));
    for ahead in 0..2 {
        let steps = recorded.run(ahead)?;
        // Every unit and step hands over the output of an MLA layer in both directions, and the model sees who reads it.
        for gpu in 0..2 {
            for wave in 0..3 {
                let delta = rig.address_on(gpu, wave, Buf::Delta)?;
                let written = steps.iter().filter(|step| matches!(step, Step::Write { gpu: by, plane, .. } if *by != gpu && plane.start == delta)).count();
                assert_eq!(written, [2, 2, 1][wave], "GPU {gpu}, wave {wave}");
                assert!(steps.iter().any(|step| matches!(step, Step::Read { gpu: by, plane, .. } if *by == gpu && plane.start == delta)));
            }
        }
        order::check_reuse(&steps).map_err(|error| anyhow::anyhow!("with GPU {ahead} ahead: {error}"))?;
    }
    Ok(())
}

/// The stand-in keeps every operation that two GPUs exchange in a list of 65,536 (`PEER_MODEL_OPS` in the fixture's
/// source) until a test forgets them. When the list is full, the next push fails with status 1, whatever its rows are: a
/// long test on two GPUs that ends in "peer push of ... bytes failed with CUDA error 1" has filled the list.
#[test]
fn the_stand_in_refuses_a_push_when_its_list_of_exchanges_is_full() -> Result<()> {
    const LIST: usize = 65536;
    on_cards(TWO, |mut rig| {
        let (fixture, library) = rig.fixture();
        let tokens = text(CONTEXT);
        let mut requests = [rig.request(0, CONTEXT)?, rig.request(1, CONTEXT)?];
        rig.backend.engine.drain()?;
        fixture.forget_peer_operations(library)?;
        // Four rows at a time, inside units and across their ends, in two requests: about 36 operations a call.
        let mut calls = 0;
        let error = 'full: {
            for request in &mut requests {
                for rows in tokens.chunks(4) {
                    if let Err(error) = rig.prefill(request, rows).and_then(|()| rig.backend.engine.drain()) { break 'full format!("{error:#}"); }
                    calls += 1;
                }
            }
            panic!("{calls} calls left {} operations and the list of {LIST} has room", fixture.peer_operations(library)?.len());
        };
        eprintln!("{calls} calls of 4 rows went through, then: {error}");
        assert!(error.contains("peer push of") && error.contains("failed with CUDA error 1"), "{error}");
        // The list takes an operation or returns 1, so the push that failed found it exactly full.
        assert_eq!(fixture.peer_operations(library)?.len(), LIST, "{error}");
        Ok(())
    })
}

/// The experts of the vendor's checkpoint on the cards, mounted and launched by their own owners: they read the rows of the
/// call's own unit in BF16 as the norm left them, never the FP8 rows of the Sparks, and add their sum to the shared expert's.
/// Priming runs every size of launch once.
#[test]
fn fp8_experts_run_on_the_rows_of_the_norm() -> Result<()> {
    use crate::families::ling33::experts::{fp8, OnCards};
    use cuteafd_loader_ling33::families::ling33::{routed::ActivationClass, routed_fp8::Fp8Bank};
    if let Err(set) = cuteafd_core::set_expert_geometry(cuteafd_loader_ling33::families::ling33::routed::GEOMETRY) {
        ensure!(set == cuteafd_loader_ling33::families::ling33::routed::GEOMETRY, "geometry {set:?}");
    }
    for gpus in [1, 2] {
        let package = official_of(small(gpus, [128, 1], MlaOwners::ByTurns));
        let build = tempfile::tempdir()?;
        let modules = fp8::tests::install(build.path(), &package.cfg, gpus)?;
        let bank = Fp8Bank::open(&package.view, package.official.as_ref().context("official")?, &build.path().join("PROGRAMS.json"), gpus, 0, UNIT)?;
        on_official_cards(Setup { gpus, waves: 2, ..TWO }, |mut rig| {
            let (_, library) = rig.fixture();
            let devices = (0..gpus).map(|id| Device { library, id: id as i32 }).collect::<Vec<_>>();
            let ids = devices.iter().map(|device| device.id).collect::<Vec<_>>();
            let layers = package.cfg.routed_layers();
            let checked = fp8::check(&package.cfg, &bank, &layers, &ids, &vec![4 << 30; gpus])?;
            let owners = fp8::mount(&devices, &bank, checked)?;
            assert_eq!(owners.len(), gpus);
            assert!(owners.iter().all(|owner| !owner.uses_fp8_input() && owner.layers() == layers));
            let module = modules.iter().find(|module| module.class == ActivationClass::Unclamped).context("no module")?;
            rig.backend.host().put_experts(&rig.backend.engine, OnCards::Fp8(owners))?;
            assert_eq!(module.fixture.last_fp8_launch(&module.library)?, (2752, UNIT as i32), "{gpus} GPUs, priming");

            // What they hold has the names and sizes of the plan, which a start compares: one arena, a scratch and an output.
            let held = crate::families::ling33::owners::experts(&ids, layers.len(), |inventory| rig.backend.host().card_receipts(inventory))?;
            let workspace = bank.card_workspace(&[ActivationClass::Unclamped])?;
            for gpu in 0..gpus {
                let mut found = held.iter().filter(|owner| owner.card == Some(gpu as i32) && !owner.id.contains(".routes."))
                    .map(|owner| (owner.id.clone(), owner.bytes)).collect::<Vec<_>>();
                found.sort();
                let regions = layers.iter().map(|&layer| bank.regions(layer, gpus, gpu)).collect::<Result<Vec<_>>>()?;
                let arena = Fp8Bank::arena(gpu as i32, &regions)?;
                let mut planned = vec![(arena.id().to_owned(), arena.bytes() as u64), (format!("ling33.experts.{gpu}.scratch.{}", layers.len()), workspace[0]),
                    (format!("ling33.experts.{gpu}.output.{}", layers.len()), workspace[1])];
                planned.sort();
                assert_eq!(found, planned, "GPU {gpu} of {gpus}");
            }

            let mut request = rig.request(0, 700)?;
            for (decode, rows) in [(false, 100usize), (true, 1)] {
                if decode { rig.step(&mut request, &[7], false)?; } else { rig.prefill(&mut request, &text(rows))?; }
                rig.backend.engine.drain()?;
                // The last launch of the step: the last layer's, on the last GPU.
                let pointers = module.fixture.last_fp8_launch_pointers(&module.library)?;
                let (gpu, wave) = (gpus - 1, usize::from(!decode));
                for (n, buf) in [(0, Buf::Input), (1, Buf::RouteIds), (2, Buf::RouteWeights)] {
                    assert_eq!(pointers[n], rig.address_on(gpu, wave, buf)?, "{gpus} GPUs, decode {decode}: {buf:?}");
                }
                assert_ne!(pointers[0], rig.address_on(gpu, wave, Buf::Wire)?);
                assert_eq!(module.fixture.last_fp8_launch(&module.library)?, (if decode { 1 } else { 128 }, rows as i32), "{gpus} GPUs, decode {decode}");
            }
            Ok(())
        })?;
    }
    Ok(())
}
