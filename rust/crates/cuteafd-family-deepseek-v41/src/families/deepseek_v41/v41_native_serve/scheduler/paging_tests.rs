//! The scheduler's and the probes' side of expert paging (#1580): real passes on the CPU fixture, see `expert_paging_pass_tests`.
use super::super::{expert_paging_pass_tests::{on_pass, PassRig, ROWS}, prefill, prefill_target::{PrefillSlots, PrefillTarget}, score, speculative::DraftRuntime, PrefillShape};
use super::*;
use crate::families::deepseek_v41::v41_target_pass::{test_faults, TargetPass};
use cuteafd_api::openai::probe::{Probe, ProbeColdStep, ProbeSpec};

/// Decodes `tokens` tokens in the lane loop, one round each.
fn decode(rig: &mut PassRig<'_, '_>, slot: usize, tokens: usize) -> Result<()> {
    let id = slot as u64 + 1;
    let (mut request, _output, _) = round_failure::tests::active_fixture(id, 0);
    request.lease = rig.admit(slot, id)?;
    request.job.max_tokens = tokens;
    // Rows for a probe are selected on the host.
    request.job.probe = Some(Probe::new(ProbeSpec { record_rows: tokens + 1, ..Default::default() }));
    let mut active = [Some(request), None];
    let (_submit, receive) = mpsc::channel(1);
    independent::run(&rig.runtime, &mut rig.pass, None, &mut rig.requests, &mut rig.lane.wave, None, &mut active,
        None::<&mut DraftRuntime>, &mut rig.prefixes, &receive, Wake::default())?;
    ensure!(active.iter().all(Option::is_none), "the request did not finish");
    Ok(())
}

/// Pins on the expert map now, rounds pinned and rounds released.
fn pins(rig: &PassRig<'_, '_>) -> (usize, u64, u64) {
    let telemetry = rig.lane.wave.partial_telemetry().unwrap();
    (telemetry.active_map_pins, telemetry.pinned_rounds_started, telemetry.pinned_rounds_released)
}

#[test]
fn a_round_pins_the_expert_map_from_draft_to_commit_and_releases_it_on_errors() -> Result<()> {
    on_pass(|rig| {
        decode(rig, 0, 10)?;
        assert_eq!(pins(rig), (0, 10, 10));
        // Transfers after the draft, start and end of the pass: always under the round's pin.
        assert_eq!(rig.lane.wave.take_pins_seen(), [1; 30]);
        assert_eq!(rig.lane.wave.partial_map_state(true)?.unwrap().steps, 10);
        // An error between the draft and the pass.
        rig.lane.wave.fail_next("pump");
        assert!(decode(rig, 1, 1).is_err());
        assert_eq!(pins(rig), (0, 11, 11), "a failed round keeps its pin");
        rig.release_all()?;
        decode(rig, 1, 1)?;
        assert_eq!(pins(rig), (0, 12, 12));
        Ok(())
    })
}

/// One step in `slot`: a round of the lanes, or a decode step of a cold replay or of a scoring probe.
fn step<'w, 'a>(rig: &mut PassRig<'w, 'a>, slots: &mut PrefillSlots<'a, TargetPass<'w, 'a>>, slot: usize, kind: &str) -> Result<()> {
    if kind == "round" { return decode(rig, slot, 1); }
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
fn prefill_slots<'w, 'a>(rig: &mut PassRig<'w, 'a>) -> Result<PrefillSlots<'a, TargetPass<'w, 'a>>> {
    let (library, pass) = (rig.library, rig.prefill.take().unwrap());
    let wave = std::mem::replace(&mut rig.slot.wave, NativeTp4Wave::unlinked(library, ROWS as u32)?);
    Ok(PrefillSlots { packed_suffix: pass.new_packed_storage(library, ROWS, 1)?,
        prompt_suffixes: vec![pass.new_prompt_storage(library)?], slots: vec![(pass, wave)] })
}

#[test]
fn a_failed_step_boundary_ends_the_engine_wherever_a_step_ends() -> Result<()> {
    // The library is closed after the fatal error of a replay or a scoring: each of them has its own.
    // They are fatal by the failed boundary itself: nothing is discarded after it, whether a discard would work or fail.
    for cases in [&[("round", "tick", false), ("round", "pump", false)][..], &[("replay", "tick", false)], &[("replay", "tick", true)],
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
                if kind == "round" { rig.release_all()?; }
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
