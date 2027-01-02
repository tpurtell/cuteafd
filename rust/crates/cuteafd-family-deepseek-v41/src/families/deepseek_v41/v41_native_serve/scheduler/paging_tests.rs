//! The scheduler's and the probes' side of expert paging (#1580): real passes on the CPU fixture, see `expert_paging_pass_tests`.
use super::super::{expert_paging_pass_tests::{no_prefixes, on_pass, on_pass_with, PassRig, With, ROWS}, prefill, prefill_target::{PrefillSlots, PrefillTarget}, score, speculative::{anchor_fallback_tests::break_drafter, DraftRuntime}, PrefillShape};
use super::*;
use crate::families::deepseek_v41::v41_target_pass::{test_faults, TargetPass};
use cuteafd_api::openai::probe::{Probe, ProbeColdStep, ProbeSpec};

/// The two ways to run a decode round. With one lane, as expert paging has it, `serve` takes the first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rounds { OneLane, LaneLoop }

/// Decodes `tokens` tokens and returns the number of rounds.
fn decode(rig: &mut PassRig<'_, '_>, way: Rounds, slot: usize, tokens: usize) -> Result<usize> { decode_together(rig, way, &[slot], tokens) }

/// [`decode`] for a request in each of `slots`, in the same rounds.
fn decode_together(rig: &mut PassRig<'_, '_>, way: Rounds, slots: &[usize], tokens: usize) -> Result<usize> {
    let (mut active, mut outputs) = (Vec::new(), Vec::new());
    for &slot in slots {
        let id = slot as u64 + 1;
        let (mut request, output, _) = round_failure::tests::active_fixture(id, 0);
        request.lease = rig.admit(slot, id)?;
        request.job.max_tokens = tokens;
        // Rows for a probe are selected on the host.
        request.job.probe = Some(Probe::new(ProbeSpec { record_rows: tokens + 1, ..Default::default() }));
        active.push(Some(request));
        outputs.push(output);
    }
    active.push(None);
    let before = pins(rig).1;
    let (_submit, receive) = mpsc::channel(1);
    let (first, transport, members) = (&mut rig.pass, &mut rig.lane.wave, [(0..slots.len()).collect::<Vec<_>>(), Vec::new()]);
    if way == Rounds::LaneLoop {
        independent::run(&rig.runtime, first, None, &mut rig.requests, transport, None, &mut active, rig.draft.as_mut(), &mut rig.prefixes,
            &receive, Wake::default())?;
        ensure!(active.iter().all(Option::is_none), "a request did not finish");
        rig.release_all()?;
        return Ok((pins(rig).1 - before) as usize);
    }
    let (mut rounds, end) = (0, Instant::now() + Duration::from_secs(120));
    while !active.iter().flatten().all(|request| request.finished) {
        match rig.draft.as_mut() {
            None => TargetPass::decode_round(rig.library, &rig.runtime, first, None, &mut rig.requests, transport, None, &mut active,
                &members, None, &mut rig.prefixes, &receive, Wake::default())?,
            draft => layout::one_card_round(rig.library, &rig.runtime, first, None, &mut rig.requests, transport, None, &mut active,
                &members, draft, &mut rig.prefixes, &receive, Wake::default())?,
        }
        rounds += 1;
        ensure!(Instant::now() < end, "{way:?}: a request did not finish in {rounds} rounds");
    }
    for request in active.iter().flatten() { ensure!(!request.failed && request.generated == tokens, "{} of {tokens} tokens", request.generated); }
    drop(active);
    rig.release_all()?;
    Ok(rounds)
}

/// Pins on the expert map now, rounds pinned and rounds released.
fn pins(rig: &PassRig<'_, '_>) -> (usize, u64, u64) {
    let telemetry = rig.lane.wave.partial_telemetry().unwrap();
    (telemetry.active_map_pins, telemetry.pinned_rounds_started, telemetry.pinned_rounds_released)
}

/// The expert map after one more step, which computes nothing. The card gets its tables at the start of a step, so what the end of
/// the last round committed is not there yet.
fn map_on_card(rig: &mut PassRig<'_, '_>) -> Result<crate::shared::experts::cache::ExpertMapState> {
    // SAFETY: the step is ended at once, and the rig outlives the work on its stream.
    unsafe {
        let step = rig.lane.wave.begin_online_step()?;
        rig.lane.wave.end_online_step(step)?;
    }
    rig.lane.wave.partial_map_state(true)?.context("no online map")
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
    let state = map_on_card(rig)?;
    rig.lane.wave.take_pins_seen();
    assert_eq!(((state.steps - before) as usize, &state.host), (rounds + 1, &state.card), "{way:?}");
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

/// Two requests whose rounds run together, and the decode steps of the probes. The rule is asked at the boundary behind the step.
#[test]
fn every_decode_step_tells_the_rule_its_requests() -> Result<()> {
    for with in [With::Nothing, With::Drafter] {
        on_pass_with(with, |rig| {
            rig.lane.wave.enable_decode_share()?;
            assert_eq!(rig.lane.wave.take_requests_seen(), [0; 0], "{with:?}: no decode step yet");
            for way in [Rounds::OneLane, Rounds::LaneLoop] {
                for slots in [&[0][..], &[0, 1]] {
                    let rounds = decode_together(rig, way, slots, 9)?;
                    assert_eq!(rig.lane.wave.take_requests_seen(), vec![slots.len(); rounds], "{with:?}, {way:?}, {} requests", slots.len());
                }
            }
            Ok(())
        })?;
    }
    for kind in ["replay", "score"] {
        on_pass(|rig| {
            let mut slots = prefill_slots(rig)?;
            step(rig, &mut slots, 0, kind)?;
            assert_eq!(rig.lane.wave.take_requests_seen(), [1], "{kind}: one decode step of one request, and nothing for prefill");
            Ok(())
        })?;
    }
    Ok(())
}

/// Whether the Sparks got a route to an expert that the card holds, in the waves since the last call.
fn residents_on_sparks(rig: &PassRig<'_, '_>) -> bool {
    // Of the experts 0, 1, 10, 11, 300 and 301 the card holds 0 and 1 of layer 1, and 10 and 11 of layer 2. Nothing swaps here.
    rig.lane.wave.mock_take_captured().iter().any(|wave| match (wave.header.layer_id, &wave.route_masks) {
        (1, Some(masks)) => masks.iter().any(|mask| mask & 0b00_0011 != 0),
        (2, Some(masks)) => masks.iter().any(|mask| mask & 0b00_1100 != 0),
        _ => false,
    })
}

/// Sets its flag at the end of its scope, after a panic too: a thread that runs until then is always joined.
struct StopOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) { self.0.store(true, std::sync::atomic::Ordering::Relaxed); }
}

/// The card is told to be last in every wave: with the rule on, the next decision of a layer leaves its residents to the Sparks. That
/// happens at a boundary between two rounds, and no round sees two maps.
#[test]
fn the_rule_changes_what_the_card_computes_between_rounds_and_never_within_one() -> Result<()> {
    use crate::shared::experts::{cache::finish::{Finished, Told}, pull::now_ns};
    use cuteafd_core::expert_balance::{Finish, Observation};
    for (with, way) in [(With::Nothing, Rounds::OneLane), (With::Nothing, Rounds::LaneLoop), (With::Drafter, Rounds::OneLane), (With::Drafter, Rounds::LaneLoop)] {
        on_pass_with(with, |rig| {
            let observer = rig.lane.wave.online_experts()?.observer();
            rig.lane.wave.enable_decode_share()?;
            // Almost all the time passes in the pump: a decision falls due within a round, and has to wait for its end.
            rig.lane.wave.pause_pumps(Duration::from_millis(200));
            let stop = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|scope| {
                let _stop = StopOnDrop(&stop);
                // The queue of finish times is full again at once after every boundary, so the mock Sparks' own times find no room.
                scope.spawn(|| while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for layer in [0, 1] {
                        observer.finished(&Finished { now_ns: now_ns(), sequence: 0, told: Told::Measured, wave: Observation {
                            layer, rows: 1, card_experts: 2, spark_experts: 4, finish: Finish::Both { card_ns: 1_000_000, spark_ns: 100_000 } } });
                    }
                    std::thread::sleep(Duration::from_micros(100));
                });
                let (end, mut sets) = (Instant::now() + Duration::from_secs(120), 0);
                while sets == 0 {
                    ensure!(Instant::now() < end, "{with:?}, {way:?}: the rule never changed a set");
                    rig.lane.wave.take_pins_seen();
                    rig.lane.wave.take_sets_seen();
                    if with == With::Nothing { assert!(!residents_on_sparks(rig), "{way:?}: the Sparks got a resident's route before the rule changed a set"); }
                    let rounds = decode(rig, way, 0, 9)?;
                    let seen = rig.lane.wave.take_pins_seen();
                    assert_eq!(seen.len(), 3 * rounds);
                    for round in seen.chunks(3) { assert_eq!(round, [(1, round[0].1); 3], "{with:?}, {way:?}: pins and map within a round"); }
                    let decided = rig.lane.wave.take_sets_seen();
                    assert_eq!(decided.len(), seen.len());
                    for round in decided.chunks(3) { assert_eq!(round, [round[0]; 3], "{with:?}, {way:?}: the rule decided within a round"); }
                    sets = rig.lane.wave.online_experts()?.decode_share().unwrap().1;
                }
                rig.lane.wave.pause_pumps(Duration::ZERO);
                decode(rig, way, 0, 9)?;
                if with == With::Nothing {
                    // The mock Sparks note a wave a little after the pass is done with it.
                    while !residents_on_sparks(rig) { ensure!(Instant::now() < end, "{way:?}: the set did not reach the waves"); std::thread::yield_now(); }
                }
                let state = map_on_card(rig)?;
                assert_eq!(state.host, state.card, "{with:?}, {way:?}");
                Ok(())
            })
        })?;
    }
    Ok(())
}

/// A server from its start to its end, with one request: `on` lets the rule decide, `static` has no rule, and both answer the same.
#[test]
fn a_server_lets_the_rule_decide_with_swaps_and_has_none_with_a_fixed_map() -> Result<()> {
    let [on, fixed] = [With::Nothing, With::Fixed].map(|with| -> Result<Vec<String>> {
        let mut answer = Vec::new();
        on_pass_with(with, |rig| {
            let mut slots = prefill_slots(rig)?;
            let directory = tempfile::tempdir()?;
            std::fs::write(directory.path().join("tokenizer.json"),
                r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"?":0,"end":1},"unk_token":"?"}}"#)?;
            let argv = ["cuteafd", "serve-native", "--snapshot", directory.path().to_str().unwrap(), "--native-lib", "/native.so",
                "--concurrency", "2", "--decode-lanes", "1", "--max-context-tokens", "512"];
            let crate::cli::Commands::ServeNative(args) = <crate::cli::Cli as clap::Parser>::try_parse_from(argv)?.command else { unreachable!() };
            let (request, mut output, _) = round_failure::tests::active_fixture(1, 0);
            let mut job = request.job;
            job.max_tokens = 5;
            job.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![0, 2, 3, 4, 5]), cold: true, record_rows: 6, ..Default::default() }));
            let (submit, mut receive) = mpsc::channel(1);
            submit.try_send(job).map_err(|_| anyhow::anyhow!("full queue"))?;
            // The server ends after this request.
            drop(submit);
            let prefixes = std::mem::replace(&mut rig.prefixes, no_prefixes()?);
            serve(rig.library, &args, &rig.runtime, &mut receive, &mut rig.pass, None, &mut rig.requests, &mut rig.lane.wave, None,
                &mut slots, None, &mut crate::families::deepseek_v41::v41_vision_encoder::Encoder::Off, Default::default(), prefixes, || Ok(()))?;
            while let Ok(chunk) = output.try_recv() { answer.push(format!("{:?}", chunk.map_err(|error| anyhow::anyhow!("{error:?}"))?)); }
            let (seen, online) = (rig.lane.wave.take_requests_seen(), rig.lane.wave.online_experts());
            if with == With::Fixed {
                assert!(online.is_err() && seen.is_empty(), "a server with a fixed map told a rule {seen:?}");
            } else {
                assert!(online?.decode_share().is_some(), "a server with swaps did not turn the rule on");
                // The first of the five tokens comes from the prefill.
                assert_eq!(seen, [1; 4], "the requests of the server's decode steps");
            }
            Ok(())
        })?;
        Ok(answer)
    });
    let (on, fixed) = (on?, fixed?);
    assert!(!on.is_empty());
    assert_eq!(on, fixed);
    Ok(())
}

/// [`decode_together`] in the lane loop of two cards, over a whole two-card pass.
fn decode_on_two_cards(rig: &mut super::super::expert_paging_tp2_pass_tests::Pass<'_, '_, '_, '_>, slots: &[usize], tokens: usize) -> Result<usize> {
    let (mut active, mut outputs, mut leases) = (Vec::new(), Vec::new(), Vec::new());
    for &slot in slots {
        let id = slot as u64 + 1;
        let (mut request, output, _) = round_failure::tests::active_fixture(id, 0);
        request.lease = rig.requests.admit(slot, id)?;
        leases.push(request.lease);
        ensure!(rig.prefixes.extend(&mut rig.requests, None::<&mut DraftRuntime<'_, '_, super::super::speculative::anchor_fallback_tests::FailingChain>>, request.lease, 512)?, "no pages");
        request.job.max_tokens = tokens;
        request.job.probe = Some(Probe::new(ProbeSpec { record_rows: tokens + 1, ..Default::default() }));
        active.push(Some(request));
        outputs.push(output);
    }
    active.push(None);
    let telemetry = rig.rig.lane.get().partial_telemetry().context("no expert map")?;
    let (_submit, receive) = mpsc::channel(1);
    independent::run(&rig.rig.runtime, &mut rig.pass, None, &mut rig.requests, &mut rig.rig.lane, None, &mut active,
        None::<&mut DraftRuntime<'_, '_, super::super::speculative::anchor_fallback_tests::FailingChain>>, &mut rig.prefixes, &receive, Wake::default())?;
    ensure!(active.iter().all(Option::is_none), "a request did not finish");
    for lease in leases { rig.requests.release_if_present(lease)?; }
    Ok((rig.rig.lane.get().partial_telemetry().context("no expert map")?.pinned_rounds_started - telemetry.pinned_rounds_started) as usize)
}

/// On two cards: every round tells the rule its requests once, the rule changes sets only between rounds, both cards then hold the
/// same tables, and the layers of both owners leave residents to the Sparks.
#[test]
fn two_cards_follow_the_rule_between_rounds_with_the_same_sets() -> Result<()> {
    use super::super::expert_paging_tp2_pass_tests::{on_pass as on_two, SHAPE};
    use crate::shared::experts::{cache::finish::{Finished, Told}, pull::now_ns};
    use cuteafd_core::{expert_balance::{Finish, Observation}, expert_cache::ExpertSwapBoundary};
    on_two(super::super::expert_paging_tp2_tests::Start { boundary: ExpertSwapBoundary::On, ..SHAPE }, false, |rig| {
        <crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::enable_online_decode_share(&mut rig.rig.lane)?;
        for slots in [&[1][..], &[1, 2]] {
            rig.rig.lane.get_mut().take_requests_seen();
            let rounds = decode_on_two_cards(rig, slots, 9)?;
            assert_eq!(rig.rig.lane.get_mut().take_requests_seen(), vec![slots.len(); rounds], "{} requests", slots.len());
        }
        let observer = rig.rig.lane.get_mut().online_experts()?.observer();
        rig.rig.lane.get_mut().pause_pumps(Duration::from_millis(200));
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let _stop = StopOnDrop(&stop);
            scope.spawn(|| while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                for layer in [0, 1] {
                    observer.finished(&Finished { now_ns: now_ns(), sequence: 0, told: Told::Measured, wave: Observation {
                        layer, rows: 1, card_experts: 2, spark_experts: 4, finish: Finish::Both { card_ns: 1_000_000, spark_ns: 100_000 } } });
                }
                std::thread::sleep(Duration::from_micros(100));
            });
            let end = Instant::now() + Duration::from_secs(240);
            // Of the experts 0, 1, 10, 11, 300 and 301 the cards hold 0, 1, 10 and 11 of layer 1, and 10 and 11 of layer 30.
            let mut left = [false; 2];
            while left != [true; 2] {
                ensure!(Instant::now() < end, "residents left to the Sparks: {left:?}");
                let lane = rig.rig.lane.get_mut();
                lane.take_pins_seen();
                lane.take_sets_seen();
                let rounds = decode_on_two_cards(rig, &[1], 9)?;
                let lane = rig.rig.lane.get_mut();
                let (seen, decided) = (lane.take_pins_seen(), lane.take_sets_seen());
                assert_eq!((seen.len(), decided.len()), (3 * rounds, 3 * rounds));
                for round in seen.chunks(3) { assert_eq!(round, [(1, round[0].1); 3], "pins and map within a round"); }
                for round in decided.chunks(3) { assert_eq!(round, [round[0]; 3], "the rule decided within a round"); }
                // Waits for both cards, and fails if their tables differ.
                rig.rig.lane.get().partial_map_state(true)?.context("no online map")?;
                for wave in rig.rig.lane.get().mock_take_captured() {
                    let Some(masks) = &wave.route_masks else { continue };
                    left[0] |= wave.header.layer_id == 1 && masks.iter().any(|mask| mask & 0b00_1111 != 0);
                    left[1] |= wave.header.layer_id == 30 && masks.iter().any(|mask| mask & 0b00_1100 != 0);
                }
            }
            rig.rig.lane.get_mut().pause_pumps(Duration::ZERO);
            Ok(())
        })
    })
}
