//! Two GPUs on the fixture, with the encoded core of the 2 bpw package: which GPU runs what, on whose memory, and what the
//! two exchange. The first real start is this deployment.
use super::*;
use crate::families::ling33::layers::Join;

const TWO: Setup = Setup { gpus: 2, waves: 1, plan: |_, planned| planned };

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
    on_cards(TWO, |mut rig| {
        let (fixture, library) = rig.fixture();
        let mut request = rig.request(0, 600)?;
        rig.backend.engine.drain()?;
        fixture.forget_peer_operations(library)?;
        rig.prefill(&mut request, &text(100))?;
        rig.backend.engine.drain()?;
        let bytes = 100 * rig.cfg().hidden * 2;
        // A copy has bytes; the signal behind it and the other GPU's wait have none.
        let pushed = fixture.peer_operations(library)?.into_iter().filter(|op| op.bytes > 0).collect::<Vec<_>>();
        let list = &rig.backend.engine.list;
        let mut expected = Vec::new();
        for (at, op) in list.ops.iter().enumerate() {
            for gpu in (0..2).filter(|&gpu| list.runs_on(at, gpu)) {
                match *op {
                    Op::Share if gpu == 0 => expected.push((rig.address_on(0, 1, Buf::Hidden)?, Some(rig.address_on(1, 1, Buf::Hidden)?))),
                    Op::Hand { owner } if gpu == owner =>
                        expected.push((rig.address_on(owner, 1, Buf::Delta)?, Some(rig.address_on(1 - owner, 1, Buf::Delta)?))),
                    // A half goes into the exchange's own memory on the other GPU.
                    Op::Join { .. } => expected.push((rig.address_on(gpu, 1, Buf::Half)?, None)),
                    _ => {}
                }
            }
        }
        assert_eq!(pushed.len(), expected.len(), "{pushed:?}");
        for (op, (from, to)) in pushed.iter().zip(&expected) {
            assert_eq!((op.src, op.bytes), (*from, bytes), "{op:?}");
            let sender = home(&rig, op.src)?.context("a row that is on no GPU")?;
            assert_eq!(home(&rig, op.dst)?, Some(1 - sender), "{op:?}");
            if let Some(to) = to { assert_eq!(op.dst, *to); }
        }
        // Both hand over, as the MLA layers alternate. Halves are those of matrices and of the experts' sums.
        let hands = list.ops.iter().filter_map(|op| match op { Op::Hand { owner } => Some(*owner), _ => None }).collect::<Vec<_>>();
        assert_eq!(hands, [0, 1]);
        let joins = |matrix: bool| list.ops.iter().filter(|op| matches!(op, Op::Join { join, .. } if matches!(join, Join::Matrix { .. }) == matrix)).count();
        assert!(joins(true) > 0 && joins(false) > 0);
        assert_eq!(expected.len(), 1 + hands.len() + 2 * (joins(true) + joins(false)));
        Ok(())
    })
}

/// The weights on each GPU are those of its own card: its half of what the two share, and the MLA layers it has.
#[test]
fn each_gpu_holds_the_weights_of_its_own_card() -> Result<()> {
    on_cards(TWO, |rig| {
        let mut differ = 0;
        for gpu in 0..2 {
            let (own, other) = (&rig.mounted[gpu], &rig.mounted[1 - gpu]);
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
    let error = on_cards(Setup { gpus: 2, waves: 1, plan: swapped }, |_| Ok(())).expect_err("the MLP's gate as the KDA layer's").to_string();
    assert!(error.contains("ling33.step.1: gate has ") || error.contains("ling33.step.1: kda_gate has "), "{error}");
}
