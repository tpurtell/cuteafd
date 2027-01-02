//! An idle V4.1 server moves experts (#1801): the real `serve` on the CPU fixtures of one card and of two, over Sparks that hand out
//! their experts. What a boundary does is tested in the shared crate. Here: that this loop runs it, sleeps, wakes, and lets requests go first.
//! Every wait for the server has a limit that fails the test.
use super::{paging_tests::{prefill_slots, server_args, server_request}, *};
use super::super::{
    expert_paging_pass_tests::{no_prefixes, on_pass_with, With},
    expert_paging_tp2_pass_tests::{on_pass, SHAPE, SWAPS},
    prefill_target::PrefillSlots,
};
use crate::shared::experts::cache::{control::{ControllerHandle, Goal, Mode, ReportedMode}, Boundary, OnlineStepDriver};
use std::{collections::{BTreeMap, BTreeSet}, sync::mpsc::{Receiver, RecvTimeoutError}};

const LIMIT: Duration = Duration::from_secs(60);
/// What the fixture's rows ask for, in every layer.
const HOT: [usize; 6] = [0, 1, 10, 11, 300, 301];

/// The server behind one half of an idle boundary.
#[derive(Debug, Clone)]
struct Seen {
    at: Boundary,
    /// Decode steps of the server so far.
    steps: usize,
    /// Only a request ends the wait, and not a ring nor a timer.
    sleeps_for_a_request: bool,
    again: Option<Duration>,
    requested: u64,
    committed: u64,
    under_way: usize,
    mode: Option<ReportedMode>,
    residents: BTreeMap<usize, BTreeSet<usize>>,
}

impl Seen {
    fn now(at: Boundary, map: Option<&OnlineStepDriver<'_>>, next: &crate::shared::experts::cache::Next, steps: usize) -> Self {
        let (telemetry, status) = (map.map(OnlineStepDriver::telemetry).unwrap_or_default(), map.map(|map| map.controller().status()));
        let of = |layer: usize| Some((layer, map?.resident_experts(layer)?.into_iter().collect()));
        Self { at, steps, sleeps_for_a_request: next.is_empty(), again: next.again, requested: telemetry.swaps_requested, committed: telemetry.swaps_committed,
            under_way: telemetry.active_staging_slots + telemetry.ready_commits_pending, mode: status.filter(|status| !status.pending_request).map(|status| status.reported_mode),
            residents: [1, 2, 30].into_iter().filter_map(of).collect() }
    }
    /// Nothing is left that could ring or falls due.
    fn is_done(&self) -> bool { self.at == Boundary::Order && self.again.is_none() && self.under_way == 0 }
    fn has_all_hot(&self) -> bool { self.residents.len() == 2 && self.residents.values().all(|residents| HOT.iter().all(|expert| residents.contains(expert))) }
}

/// What a test does within a half of the boundary, behind its work: with the map, and a way to send a request.
type During = Box<dyn FnMut(&Seen, Option<&OnlineStepDriver<'_>>, &mpsc::WeakSender<NativeRequest>) + Send>;
fn nothing() -> During { Box::new(|_, _, _| {}) }

/// The other side of a server. It ends once this is dropped, also by a failed assertion.
struct Client { submit: mpsc::Sender<NativeRequest>, seen: Receiver<Seen>, control: Option<ControllerHandle> }

impl Client {
    #[track_caller]
    fn next(&self) -> Seen { self.seen.recv_timeout(LIMIT).expect("nothing wakes the server") }

    /// The boundaries up to the first one that is `what`.
    #[track_caller]
    fn until(&self, what: impl Fn(&Seen) -> bool) -> Vec<Seen> {
        let mut seen = vec![self.next()];
        while !what(seen.last().unwrap()) {
            assert!(seen.len() < 2_000, "no end: {:?}", seen.last());
            seen.push(self.next());
        }
        seen
    }

    /// The boundaries until the server, `steps` decode steps old, has nothing left to do and sleeps.
    #[track_caller]
    fn asleep(&self, steps: usize) -> Vec<Seen> {
        let mut seen = self.until(|seen| seen.is_done() && seen.steps == steps);
        // A ring may come behind the work it is about.
        while let Ok(more) = self.seen.recv_timeout(Duration::from_millis(200)) {
            seen.push(more);
            assert!(seen.len() < 2_000, "the server doesn't sleep: {:?}", seen.last());
        }
        assert!(seen.last().unwrap().is_done(), "{:?}", seen.last());
        seen
    }

    /// The first boundary that is `what`, and then the server asleep.
    #[track_caller]
    fn reaches(&self, what: impl Fn(&Seen) -> bool) -> Seen {
        let seen = self.until(what).pop().unwrap();
        if !seen.is_done() { self.asleep(seen.steps); }
        seen
    }

    /// Sends a request and waits for its answer.
    #[track_caller]
    fn request(&self, tokens: usize) {
        let (job, mut output) = server_request(tokens);
        self.submit.try_send(job).map_err(|_| "no server").unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        loop {
            match runtime.block_on(async { tokio::time::timeout(LIMIT, output.recv()).await }).expect("no answer") {
                Some(Ok(InferenceChunk::Finish { .. })) => return,
                Some(Ok(_)) => {}
                end => panic!("no whole answer: {end:?}"),
            }
        }
    }

    /// Waits until the server has ended by itself.
    fn ended(self) -> Vec<Seen> {
        let mut seen = Vec::new();
        loop {
            match self.seen.recv_timeout(LIMIT) {
                Ok(more) => seen.push(more),
                Err(RecvTimeoutError::Disconnected) => return seen,
                Err(RecvTimeoutError::Timeout) => panic!("the server doesn't end: {seen:?}"),
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Start {
    cards: usize,
    /// Online swaps; otherwise the map is `static`.
    swaps: bool,
    /// The half of the first idle boundary that fails.
    fails: Option<&'static str>,
    /// One request, and then no sender any more, before the server starts.
    closed: bool,
}
const fn swaps(cards: usize) -> Start { Start { cards, swaps: true, fails: None, closed: false } }

/// Runs a server on this thread and `client` on another one. What the server ended with.
fn server(start: Start, during: During, client: impl FnOnce(Client) + Send) -> Result<()> {
    let mut ended = None;
    let result = match start.cards {
        1 => on_pass_with(if start.swaps { With::Swaps } else { With::Fixed }, |rig| {
            let mut slots = prefill_slots(rig)?;
            let prefixes = std::mem::replace(&mut rig.prefixes, no_prefixes()?);
            ended = Some(run(start, rig.library, &rig.runtime, &mut rig.requests, &mut rig.pass, &mut rig.lane.wave, &mut slots, prefixes, during, client)?);
            Ok(())
        }),
        _ => on_pass(if start.swaps { SWAPS } else { SHAPE }, true, |pass| {
            // Its drafter has another type than a server's.
            let (mut slots, _) = pass.drafting.take().context("no prefill slot")?;
            pass.requests.release_if_present(pass.lease)?;
            let prefixes = std::mem::replace(&mut pass.prefixes, no_prefixes()?);
            ended = Some(run(start, pass.rig.library, &pass.rig.runtime, &mut pass.requests, &mut pass.pass, &mut pass.rig.lane, &mut slots, prefixes, during, client)?);
            Ok(())
        }),
    };
    result?;
    ended.expect("the server ran")
}

#[allow(clippy::too_many_arguments)]
fn run<'w, 'a: 'w, P: ServingTarget<'w, 'a>>(start: Start, library: &'a NativeLibrary, runtime: &tokio::runtime::Runtime, requests: &mut Requests<'a>, pass: &mut P,
    lane: &mut P::Transport, slots: &mut PrefillSlots<'a, P>, prefixes: PrefixCache<'a>, mut during: During, client: impl FnOnce(Client) + Send) -> Result<Result<()>> {
    let directory = tempfile::tempdir()?;
    let args = server_args(directory.path())?;
    let (submit, mut receive) = mpsc::channel(4);
    let (tell, seen) = std::sync::mpsc::channel();
    let weak = submit.downgrade();
    let experts = P::experts(lane);
    if let Some(half) = start.fails { experts.fail_next(half); }
    let control = experts.online_experts().ok().map(|map| map.controller());
    experts.watch_idle(Some(Box::new(move |at, map, next, steps| {
        let seen = Seen::now(at, map, next, steps);
        during(&seen, map, &weak);
        let _ = tell.send(seen);
    })));
    // Its answer is kept, as a request without a reader is not served.
    let (job, _answer) = server_request(2);
    let mut client_has = Some(submit);
    if start.closed {
        client_has.take().unwrap().try_send(job).map_err(|_| anyhow::anyhow!("full queue"))?;
    }
    std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            let submit = client_has.unwrap_or_else(|| mpsc::channel(1).0);
            client(Client { submit, seen, control });
        });
        let served = serve(library, &args, runtime, &mut receive, pass, None, requests, lane, None, slots, None,
            &mut crate::families::deepseek_v41::v41_vision_encoder::Encoder::Off, Default::default(), prefixes, || Ok(()));
        P::experts(lane).watch_idle(None);
        if let Err(panic) = other.join() { std::panic::resume_unwind(panic); }
        Ok(served)
    })
}

/// One decode step asks for experts that the cards don't hold, and no request follows. The server lands what that step ordered, orders the
/// rest, commits everything, and sleeps. The next request finds its experts on the cards.
#[test]
fn an_idle_server_moves_what_its_last_step_asked_for_and_sleeps() -> Result<()> {
    for cards in [1, 2] {
        server(swaps(cards), nothing(), |client| {
            let before = client.asleep(0);
            assert_eq!(before.len(), 2, "{cards} cards: a server that has served nobody has nothing to do: {before:?}");
            client.request(2);
            let idle = client.asleep(1);
            let (first, last) = (&idle[0], idle.last().unwrap());
            assert!(idle.iter().all(|seen| seen.steps == 1), "{cards} cards: a step without a request");
            assert!(first.at == Boundary::Idle && !first.has_all_hot() && first.requested < last.requested, "{cards} cards, orders while idle: {first:?}, {last:?}");
            assert!(last.has_all_hot() && last.committed == last.requested, "{cards} cards: {last:?}");
            client.request(5);
            let end = client.asleep(5).pop().unwrap();
            assert_eq!((end.steps, end.requested, end.committed, &end.residents), (5, last.requested, last.committed, &last.residents), "{cards} cards: nothing is left to move");
        })?;
    }
    Ok(())
}

/// A mode and a goal take effect without a request. Under `hold` an idle server orders nothing.
#[test]
fn an_idle_server_follows_the_controller() -> Result<()> {
    for cards in [1, 2] {
        server(swaps(cards), nothing(), |client| {
            let control = client.control.clone().unwrap();
            client.asleep(0);
            control.set_mode(Mode::Hold);
            client.reaches(|seen| seen.mode == Some(ReportedMode::Hold));
            client.request(2);
            let held = client.asleep(1);
            assert!(held.iter().all(|seen| seen.requested == 0), "{cards} cards: `hold` orders nothing");
            control.set_mode(Mode::Run);
            let moved = client.asleep(1).pop().unwrap();
            assert!(moved.has_all_hot() && moved.steps == 1, "{cards} cards, `run` without a request: {moved:?}");

            // Back to an expert of the same width that nobody uses, in both layers.
            let mut wanted = moved.residents.clone();
            for (&layer, residents) in &mut wanted {
                assert!(residents.remove(&300) && residents.insert(if layer == 1 { 100 } else { 200 }));
            }
            control.set_goal(Goal::from_resident_maps(wanted.clone()), Mode::Locked).unwrap();
            let reached = client.reaches(|seen| seen.mode == Some(ReportedMode::Locked));
            assert_eq!((reached.residents, reached.requested, reached.steps), (wanted.clone(), moved.requested + 2, 1), "{cards} cards");
            client.request(5);
            let locked = client.asleep(5).pop().unwrap();
            assert_eq!((locked.residents, locked.requested), (wanted, moved.requested + 2), "{cards} cards: a locked map changed");
        })?;
    }
    Ok(())
}

/// The controller is asked between the last look at the map and the sleep. That ring is the only one there is, and it isn't lost.
#[test]
fn a_ring_between_the_look_and_the_sleep_wakes_the_server() -> Result<()> {
    for cards in [1, 2] {
        let mut asked = false;
        let during = move |seen: &Seen, map: Option<&OnlineStepDriver<'_>>, _: &mpsc::WeakSender<NativeRequest>| {
            if seen.steps == 1 && seen.is_done() && !std::mem::replace(&mut asked, true) { map.unwrap().controller().set_mode(Mode::Locked); }
        };
        server(swaps(cards), Box::new(during), |client| {
            client.asleep(0);
            client.request(2);
            client.until(|seen| seen.mode == Some(ReportedMode::Locked));
        })?;
    }
    Ok(())
}

/// A request that comes during the first half keeps the second from ordering, and one that comes during the second goes before the next
/// boundary, although the map rings.
#[test]
fn a_waiting_request_goes_before_the_next_half() -> Result<()> {
    for cards in [1, 2] {
        let (mut sent, mut answers) = (0, Vec::new());
        let during = move |seen: &Seen, map: Option<&OnlineStepDriver<'_>>, submit: &mpsc::WeakSender<NativeRequest>| {
            if [(Boundary::Idle, 1), (Boundary::Order, 2)].get(sent) != Some(&(seen.at, seen.steps)) { return; }
            sent += 1;
            map.unwrap().wake().notify_one();
            let (job, answer) = server_request(2);
            submit.upgrade().unwrap().try_send(job).map_err(|_| "full queue").unwrap();
            answers.push(answer);
        };
        server(swaps(cards), Box::new(during), |client| {
            client.asleep(0);
            client.request(2);
            let order: Vec<_> = client.until(|seen| (seen.at, seen.steps) == (Boundary::Order, 3)).iter().map(|seen| (seen.at, seen.steps)).collect();
            use Boundary::{Idle, Order};
            assert_eq!(order, [(Idle, 1), (Idle, 2), (Order, 2), (Idle, 3), (Order, 3)], "{cards} cards: halves and the steps before them");
        })?;
    }
    Ok(())
}

/// An error at either half ends the server as one behind a step does. In a program of its own: the process remembers it.
#[test]
fn an_error_at_an_idle_boundary_ends_the_server() -> Result<()> {
    const CHILD: &str = "CUTEAFD_V41_IDLE_ERROR_CHILD";
    let cases = [(1, "idle"), (1, "order"), (2, "idle"), (2, "order")];
    let Some(case) = std::env::var_os(CHILD) else {
        let name = module_path!().split_once("::").unwrap().1.to_owned() + "::an_error_at_an_idle_boundary_ends_the_server";
        for case in 0..cases.len() {
            let output = std::process::Command::new(std::env::current_exe()?).args(["--exact", &name, "--nocapture"]).env(CHILD, case.to_string()).output()?;
            let text = String::from_utf8_lossy(&output.stdout);
            ensure!(output.status.success() && text.contains("1 passed"), "{:?}: {}\n{text}\n{}", cases[case], output.status, String::from_utf8_lossy(&output.stderr));
        }
        return Ok(());
    };
    let (cards, half) = cases[case.to_str().unwrap().parse::<usize>()?];
    let error = server(Start { fails: Some(half), ..swaps(cards) }, nothing(), |client| {
        assert_eq!(client.ended().len(), usize::from(half == "order"), "a boundary behind the failed one");
    }).unwrap_err();
    assert!(format!("{error:#}").contains(&format!("injected {half} failure")), "{error:#}");
    assert!(error.is::<lanes::UnprovenDrain>(), "{error:#}");
    Ok(())
}

/// A server whose senders are gone finishes its request and ends. An idle boundary, which would fail here, would make a failure of that.
#[test]
fn a_closed_server_meets_no_idle_boundary() -> Result<()> {
    for cards in [1, 2] {
        server(Start { fails: Some("idle"), closed: true, ..swaps(cards) }, nothing(), |client| assert_eq!(client.ended().len(), 0, "{cards} cards"))?;
    }
    Ok(())
}

/// With a fixed map a server sleeps until the next request, without a ring or a timer, as without paging.
#[test]
fn a_server_with_a_fixed_map_waits_for_a_request_alone() -> Result<()> {
    for cards in [1, 2] {
        server(Start { swaps: false, ..swaps(cards) }, nothing(), |client| {
            for tokens in [None, Some(2), Some(5)] {
                if let Some(tokens) = tokens { client.request(tokens); }
                let seen = client.asleep(0);
                assert!(seen.len() == 2 && seen.iter().all(|seen| seen.sleeps_for_a_request), "{cards} cards, {tokens:?}: {seen:?}");
            }
        })?;
    }
    Ok(())
}
