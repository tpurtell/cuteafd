//! Experts with the Sparks, on the fixture: which calls the host sends, when their replies land, and what each GPU does
//! with one. No Spark and no link is there: [`Recorded`] notes what a link would have been asked. The replies' numbers,
//! their landing and the sum on the card need a card.
use super::*;
use crate::families::ling33::{engine::{ExpertCall, StepHost}, host::{Call, Exchange, Job}};

/// The experts of layer 1 are on the GPUs, those of 2 and 3 with the Sparks.
const REMOTE: &[usize] = &[2, 3];

fn with_sparks(gpus: usize, waves: usize) -> Setup { Setup { gpus, waves, plan: |_, planned| planned, marks: MARKS, sparks: REMOTE, kv: cuteafd_core::MlaKvLayout::Fp8 } }

/// What the link was asked since the last time.
fn exchanged(rig: &Rig<'_>) -> Vec<Exchange> {
    rig.backend.host().recorded.as_ref().map(|recorded| std::mem::take(&mut *recorded.borrow_mut())).unwrap_or_default()
}

/// A call and its reply.
fn round(layer: usize, rows: usize, decode: bool, packed: bool) -> [Exchange; 2] {
    [false, true].map(|landed| Exchange { landed, layer, rows, decode, packed })
}

fn rounds(units: &[usize], decode: bool, packed: bool) -> Vec<Exchange> {
    units.iter().flat_map(|&rows| REMOTE.iter().flat_map(move |&layer| round(layer, rows, decode, packed))).collect()
}

/// On one GPU and on two, the first of which talks to the Sparks: every unit and every step sends each remote layer's rows
/// once, and has the reply before it sends the next layer's. The layer on the GPUs never goes out.
#[test]
fn every_remote_layer_is_sent_once_and_lands_before_the_next() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with_sparks(gpus, 1), |mut rig| {
            {
                let host = rig.backend.host();
                assert!(host.on_card(1) && REMOTE.iter().all(|&layer| !host.on_card(layer)));
            }
            let mut request = rig.request(0, 700)?;
            rig.prefill(&mut request, &text(600))?;
            assert_eq!(exchanged(&rig), rounds(&[256, 256, 88], false, false), "{gpus} GPUs, a prompt of three units");
            rig.step(&mut request, &[7], false)?;
            assert_eq!(exchanged(&rig), rounds(&[1], true, false), "{gpus} GPUs, a step of one row");
            rig.accept(&mut request, 600, &[7], Some(1), false, false)?;

            // Several requests in one step are one call of all their rows.
            let mut other = rig.request(1, 100)?;
            rig.prefill(&mut other, &text(40))?;
            exchanged(&rig);
            rig.step_in(&rig.pages, &[(&mut request, &[8, 9][..]), (&mut other, &[5, 6, 7][..])], true)?;
            assert_eq!(exchanged(&rig), rounds(&[5], true, false), "{gpus} GPUs, a step of two requests");
            Ok(())
        })?;
    }
    Ok(())
}

/// Prompts that share a unit go out as one call, marked as rows of several requests.
#[test]
fn prompts_in_one_unit_are_one_call_of_several_requests() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with_sparks(gpus, 1), |mut rig| {
            let lengths = [30, 70, 37];
            let prompts = lengths.map(text);
            let mut requests = (0..3).map(|slot| rig.request(slot, lengths[slot])).collect::<Result<Vec<_>>>()?;
            let mut sequences = requests.iter_mut().zip(&prompts).map(|(request, prompt)| (request, &prompt[..])).collect::<Vec<_>>();
            rig.backend.prefill(&mut sequences, 1, Vec::new(), &rig.pages)?;
            assert_eq!(exchanged(&rig), rounds(&[137], false, true), "{gpus} GPUs");
            Ok(())
        })?;
    }
    Ok(())
}

/// With two units in flight a second call may be out before the first reply is in, and never a third: the link has as
/// many return slots as the launch has units in flight. Replies land in the order of their calls.
#[test]
fn units_in_flight_have_as_many_calls_out_as_the_link_has_slots() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with_sparks(gpus, 2), |mut rig| {
            let mut request = rig.request(0, 700)?;
            rig.prefill(&mut request, &text(600))?;
            let log = exchanged(&rig);
            let mut sorted = log.clone();
            sorted.sort_by_key(|exchange| (exchange.layer, exchange.landed));
            let mut expected = rounds(&[256, 256, 88], false, false);
            expected.sort_by_key(|exchange| (exchange.layer, exchange.landed));
            assert_eq!(sorted.iter().map(|e| (e.layer, e.landed)).collect::<Vec<_>>(), expected.iter().map(|e| (e.layer, e.landed)).collect::<Vec<_>>());
            let (mut out, mut most) = (std::collections::VecDeque::new(), 0);
            for exchange in &log {
                if exchange.landed {
                    assert_eq!(out.pop_front(), Some((exchange.layer, exchange.rows)), "{gpus} GPUs: a reply out of turn in {log:?}");
                } else {
                    out.push_back((exchange.layer, exchange.rows));
                    most = most.max(out.len());
                }
            }
            assert!(out.is_empty() && most == 2, "{gpus} GPUs: {most} calls out at once in {log:?}");

            // The self-test's run of one unit after the other has one call out at a time in the same launch.
            let mut other = rig.request(1, 700)?;
            rig.backend.prefill_alone(&mut other, &text(600), &rig.pages)?;
            assert_eq!((other.len, exchanged(&rig)), (600, rounds(&[256, 256, 88], false, false)), "{gpus} GPUs, one unit after the other");
            Ok(())
        })?;
    }
    Ok(())
}

/// What the host refuses: a second call while one is out, a reply of other rows than the call's, and a reply to nothing.
/// The second GPU sends nothing and takes its part of the shared expert as its sum, which the first adds the reply to.
#[test]
fn the_host_keeps_one_call_per_step_and_the_second_gpu_copies_its_part() -> Result<()> {
    on_cards(with_sparks(2, 1), |rig| {
        let engine = &rig.backend.engine;
        let call = |gpu: usize, layer: usize, rows: usize| -> Result<ExpertCall> {
            let buffer = |buf| engine.buffer(gpu, 0, buf);
            Ok(ExpertCall { gpu, wave: 0, layer, rows, input: buffer(Buf::Wire)?, route_ids: buffer(Buf::RouteIds)?, route_weights: buffer(Buf::RouteWeights)?,
                scratch: buffer(Buf::RouterLogits)?, shared: buffer(Buf::Shared)?, out: buffer(Buf::Half)? })
        };
        let streams = [0, 1].map(|gpu| engine.gpus[gpu].stream.raw);
        let mut job = Job { decode: true, warm_up: true, ..Default::default() };
        {
            let mut host = rig.backend.host();
            let mut step = Call { engine, host: &mut *host, job: &mut job };
            let refused = |result: Result<()>, message: &str| {
                let error = result.expect_err(message).to_string();
                assert!(error.contains(message), "{error}");
            };
            refused(step.land(call(0, 2, 4)?, streams[0]), "no Ling-3.3 experts were sent");
            step.send(call(0, 2, 4)?, streams[0])?;
            refused(step.send(call(0, 3, 4)?, streams[0]), "already waits for experts");
            refused(step.land(call(0, 2, 5)?, streams[0]), "experts of 4 rows land in a step of 5");
            // The layer on the GPUs is no call, and the second GPU's side of a remote one is none either.
            step.send(call(0, 1, 4)?, streams[0])?;
            step.send(call(1, 2, 4)?, streams[1])?;
        }
        assert_eq!(exchanged(&rig), [Exchange { landed: false, layer: 2, rows: 4, decode: true, packed: false }]);

        let second = call(1, 2, 4)?;
        let bytes = 4 * rig.cfg().hidden * 2;
        let part = (0..bytes).map(|n| (n % 251) as u8).collect::<Vec<_>>();
        let (_, library) = rig.fixture();
        engine.gpus[1].stream.device.run(|| {
            library.copy_h2d(view(second.shared, 0, bytes)?, &part)?;
            Ok(library.copy_h2d(view(second.out, 0, bytes)?, &vec![0; bytes])?)
        })?;
        {
            let mut host = rig.backend.host();
            Call { engine, host: &mut *host, job: &mut job }.land(second, streams[1])?;
        }
        let mut sum = vec![0u8; bytes];
        rig.backend.read(1, view(second.out, 0, bytes)?, &mut sum)?;
        assert!(sum == part, "the second GPU's sum is not its part of the shared expert");
        assert!(exchanged(&rig).is_empty());
        Ok(())
    })
}
