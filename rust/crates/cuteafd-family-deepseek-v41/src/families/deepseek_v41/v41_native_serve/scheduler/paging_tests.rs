//! The scheduler's and the probes' side of expert paging (#1580): real passes on the CPU fixture, see `expert_paging_pass_tests`.
use super::super::{expert_paging_pass_tests::{on_pass, on_pass_with, PassRig, With, ROWS}, prefill, prefill_target::{PrefillSlots, PrefillTarget}, score, speculative::{anchor_fallback_tests::break_drafter, DraftRuntime}, PrefillShape};
use super::*;
use crate::families::deepseek_v41::v41_target_pass::{test_faults, TargetPass};
use cuteafd_api::openai::probe::{Probe, ProbeColdStep, ProbeSpec};

/// The two ways to run a decode round. With one lane, as expert paging has it, `serve` takes the first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rounds { OneLane, LaneLoop }

/// Decodes `tokens` tokens and returns the number of rounds.
fn decode(rig: &mut PassRig<'_, '_>, way: Rounds, slot: usize, tokens: usize) -> Result<usize> {
    let id = slot as u64 + 1;
    let (mut request, _output, _) = round_failure::tests::active_fixture(id, 0);
    request.lease = rig.admit(slot, id)?;
    request.job.max_tokens = tokens;
    // Rows for a probe are selected on the host.
    request.job.probe = Some(Probe::new(ProbeSpec { record_rows: tokens + 1, ..Default::default() }));
    let before = pins(rig).1;
    let mut active = [Some(request), None];
    let (_submit, receive) = mpsc::channel(1);
    let (first, transport, members) = (&mut rig.pass, &mut rig.lane.wave, [vec![0], Vec::new()]);
    if way == Rounds::LaneLoop {
        independent::run(&rig.runtime, first, None, &mut rig.requests, transport, None, &mut active, rig.draft.as_mut(), &mut rig.prefixes,
            &receive, Wake::default())?;
        ensure!(active[0].is_none(), "the request did not finish");
        rig.release_all()?;
        return Ok((pins(rig).1 - before) as usize);
    }
    let mut rounds = 0;
    while !active[0].as_ref().unwrap().finished {
        match rig.draft.as_mut() {
            None => TargetPass::decode_round(rig.library, &rig.runtime, first, None, &mut rig.requests, transport, None, &mut active,
                &members, None, &mut rig.prefixes, &receive, Wake::default())?,
            draft => layout::one_card_round(rig.library, &rig.runtime, first, None, &mut rig.requests, transport, None, &mut active,
                &members, draft, &mut rig.prefixes, &receive, Wake::default())?,
        }
        rounds += 1;
    }
    let request = active[0].take().unwrap();
    ensure!(!request.failed && request.generated == tokens, "{} of {tokens} tokens", request.generated);
    rig.release_all()?;
    Ok(rounds)
}

/// Pins on the expert map now, rounds pinned and rounds released.
fn pins(rig: &PassRig<'_, '_>) -> (usize, u64, u64) {
    let telemetry = rig.lane.wave.partial_telemetry().unwrap();
    (telemetry.active_map_pins, telemetry.pinned_rounds_started, telemetry.pinned_rounds_released)
}

/// Decodes until the card holds every expert that the fixture's rows ask for: six in each of two layers, of which it starts with two.
/// Every round holds the map from its transfers to the end of its pass.
fn rounds_hold_the_map(rig: &mut PassRig<'_, '_>, way: Rounds) -> Result<()> {
    const TOKENS: usize = 24;
    let end = Instant::now() + Duration::from_secs(120);
    let (mut rounds, before) = (0, rig.lane.wave.partial_map_state(false)?.unwrap().steps);
    rig.lane.wave.take_pins_seen();
    loop {
        let (_, started, _) = pins(rig);
        let ran = decode(rig, way, 0, TOKENS)?;
        // Two of five drafts are right: three tokens a round, once there is a context to draft from.
        assert_eq!(ran, if rig.draft.is_some() { 10 } else { TOKENS }, "{way:?}: rounds");
        assert_eq!(pins(rig), (0, started + ran as u64, started + ran as u64), "{way:?}: one pin for each of {ran} rounds");
        // Transfers after the draft, start and end of the pass.
        let seen = rig.lane.wave.take_pins_seen();
        assert_eq!(seen.len(), 3 * ran, "{way:?}");
        for round in seen.chunks(3) { assert_eq!(round, [(1, round[0].1); 3], "{way:?}: pins and swaps within a round"); }
        rounds += ran;
        let telemetry = rig.lane.wave.partial_telemetry().unwrap();
        if telemetry.swaps_committed == 2 * (6 - 2) { break; }
        ensure!(Instant::now() < end, "{way:?}: not every swap in {rounds} rounds: {telemetry:?}");
    }
    let state = rig.lane.wave.partial_map_state(true)?.unwrap();
    assert_eq!(((state.steps - before) as usize, &state.host), (rounds, &state.card), "{way:?}");
    Ok(())
}

#[test]
fn an_ordinary_request_swaps_experts_between_its_rounds_and_never_within_one() -> Result<()> {
    [Rounds::OneLane, Rounds::LaneLoop].into_iter().try_for_each(|way| on_pass_with(With::Swaps, |rig| rounds_hold_the_map(rig, way)))
}

#[test]
fn a_drafted_request_swaps_experts_between_its_rounds_and_never_within_one() -> Result<()> {
    [Rounds::OneLane, Rounds::LaneLoop].into_iter().try_for_each(|way| on_pass_with(With::Drafter, |rig| rounds_hold_the_map(rig, way)))
}

#[test]
fn a_failed_round_lets_the_map_go_and_the_next_rounds_swap() -> Result<()> {
    [Rounds::OneLane, Rounds::LaneLoop].into_iter().try_for_each(|way| on_pass_with(With::Drafter, |rig| {
        // The first pass fails, before any swap, and then the fourth one of a request, which verifies drafts.
        for pass in [0, 3] {
            let (_, started, _) = pins(rig);
            test_faults::plan(&[("pass", pass)]);
            let error = decode(rig, way, 0, 24).unwrap_err();
            assert_eq!((format!("{error:#}").as_str(), error.is::<lanes::UnprovenDrain>()), ("injected pass failure", false), "{way:?}");
            let rounds = started + pass as u64 + 1;
            assert_eq!(pins(rig), (0, rounds, rounds), "{way:?}: a failed pass keeps its pin");
            rig.release_all()?;
        }
        rounds_hold_the_map(rig, way)?;
        // No pass either: the drafter fails for good, in the third round.
        break_drafter(rig.draft.as_mut().unwrap());
        let (_, started, _) = pins(rig);
        assert!(decode(rig, way, 0, 24).is_err());
        assert_eq!(pins(rig), (0, started + 3, started + 3), "{way:?}: a failed draft keeps its pin");
        assert_eq!(rig.lane.wave.take_pins_seen().len(), 2 * 3, "{way:?}: a pass without a draft");
        rig.release_all()
    }))
}

/// One step in `slot`: a decode round, one of the lane loop, or a decode step of a cold replay or of a scoring probe.
fn step<'w, 'a>(rig: &mut PassRig<'w, 'a>, slots: &mut PrefillSlots<'a, TargetPass<'w, 'a>>, slot: usize, kind: &str) -> Result<()> {
    if let Some(way) = match kind { "round" => Some(Rounds::OneLane), "loop" => Some(Rounds::LaneLoop), _ => None } {
        return decode(rig, way, slot, 1).map(drop);
    }
    let (request, _output, _) = round_failure::tests::active_fixture(9, 0);
    let mut job = request.job;
    let cold_steps = [(4, false), (5, true), (6, false)].map(|(end, decode)| ProbeColdStep { end, decode }).to_vec();
    job.probe = Some(Probe::new(if kind == "replay" { ProbeSpec { cold: true, no_speculation: true, cold_steps, ..Default::default() } }
        else { ProbeSpec { score_from: Some(4), score_path: Some("decode".into()), ..Default::default() } }));
    let lease = rig.admit(slot, slot as u64 + 1)?;
    let lane = (&mut rig.pass, &mut rig.lane.wave);
    let (tokens, shape) = ([0, 1, 2, 3, 4, 5], PrefillShape { rows: ROWS, waves: 1 });
    let result = if kind == "replay" {
        prefill(rig.library, &rig.runtime, &mut rig.requests, slots, Some(lane), lease, &tokens, shape, &job,
            None::<&mut DraftRuntime>, &mut || Ok(()), None).map(drop)
    } else {
        let first = RetainedScores::new(VOCAB, vec![0; VOCAB * 4])?;
        match score(rig.library, &rig.runtime, &mut rig.requests, lane, slots, lease, &tokens, 4, Some(first), shape, &job,
            None::<&mut DraftRuntime>, &mut || Ok(()), None) {
            Err(error) if error.is::<super::super::ScoringDone>() => Ok(()),
            other => other,
        }
    };
    let released = rig.release_all();
    result.and(released)
}

/// The prefill slot of `rig`, whose pass and link it takes.
pub(super) fn prefill_slots<'w, 'a>(rig: &mut PassRig<'w, 'a>) -> Result<PrefillSlots<'a, TargetPass<'w, 'a>>> {
    let (library, pass) = (rig.library, rig.prefill.take().unwrap());
    let wave = std::mem::replace(&mut rig.slot.wave, NativeTp4Wave::unlinked(library, ROWS as u32)?);
    Ok(PrefillSlots { packed_suffix: pass.new_packed_storage(library, ROWS, 1)?,
        prompt_suffixes: vec![pass.new_prompt_storage(library)?], slots: vec![(pass, wave)] })
}

#[test]
fn a_failed_step_boundary_ends_the_engine_wherever_a_step_ends() -> Result<()> {
    // The library is closed after the fatal error of a replay or a scoring: each of them has its own.
    // They are fatal by the failed boundary itself: nothing is discarded after it, whether a discard would work or fail.
    for cases in [&[("round", "tick", false), ("round", "pump", false), ("loop", "tick", false), ("loop", "pump", false)][..], &[("replay", "tick", false)], &[("replay", "tick", true)],
        &[("score", "tick", false)], &[("score", "tick", true)]] {
        on_pass(|rig| {
            let mut slots = prefill_slots(rig)?;
            for &(kind, fails, discard_fails) in cases {
                step(rig, &mut slots, 0, kind).with_context(|| format!("a {kind} without a failure"))?;
                rig.lane.wave.fail_next(fails);
                if discard_fails { test_faults::plan(&[("discard", 0)]); }
                let error = step(rig, &mut slots, 1, kind).unwrap_err();
                assert_eq!(test_faults::left(), usize::from(discard_fails), "{kind}: a discard after the failed {fails}");
                test_faults::plan(&[]);
                assert!(!format!("{error:#}").contains("cleanup failed"), "{kind}: {error:#}");
                assert!(format!("{error:#}").contains(&format!("injected {fails} failure")), "{kind}: {error:#}");
                // What `serve` ends on; any other error fails the request alone.
                assert!(error.is::<lanes::UnprovenDrain>(), "{kind}: {error:#}");
                assert_eq!(pins(rig).0, 0, "{kind}");
                if matches!(kind, "round" | "loop") { rig.release_all()?; }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn a_failed_pass_of_a_probe_ends_the_engine_only_if_its_discard_fails_too() -> Result<()> {
    for (kind, passes) in [("replay", 4), ("score", 1)] {
        // Every pass fails once and is discarded: the request's error alone, and the next one works.
        on_pass(|rig| {
            let mut slots = prefill_slots(rig)?;
            for pass in 0..passes {
                test_faults::plan(&[("pass", pass)]);
                let error = step(rig, &mut slots, 0, kind).unwrap_err();
                assert_eq!((format!("{error:#}").as_str(), error.is::<lanes::UnprovenDrain>()), ("injected pass failure", false), "{kind}, pass {pass}");
            }
            test_faults::plan(&[("pass", passes)]);
            step(rig, &mut slots, 0, kind).with_context(|| format!("a {kind} after {passes} failures"))?;
            assert_eq!(test_faults::left(), 1, "a {kind} has more than {passes} passes");
            test_faults::plan(&[]);
            Ok(())
        })?;
        for pass in 0..passes {
            on_pass(|rig| {
                let mut slots = prefill_slots(rig)?;
                test_faults::plan(&[("pass", pass), ("discard", 0)]);
                let error = step(rig, &mut slots, 0, kind).unwrap_err();
                assert!(error.is::<lanes::UnprovenDrain>(), "{kind}, pass {pass}: {error:#}");
                assert_eq!(error.root_cause().to_string(), "injected pass failure", "{kind}, pass {pass}");
                assert!(format!("{error:#}").contains("injected discard failure"), "{kind}, pass {pass}: {error:#}");
                Ok(())
            })?;
        }
    }
    Ok(())
}
