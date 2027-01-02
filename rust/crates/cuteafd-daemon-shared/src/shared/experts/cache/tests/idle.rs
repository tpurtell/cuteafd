//! What an idle server orders, when it stops, and that a pause is no time for the policy.
use super::{
    controlled::{rung, with_rig, LetGo, Rig, MS, S},
    *,
};
use crate::shared::experts::cache::control::Mode;
use std::time::Duration;

const HOUR: u64 = 3_600 * S;
/// (layer, [(expert, waves)])
type Uses<'u> = &'u [(usize, &'u [(usize, u64)])];

/// A coordinator and its clock, with Sparks and cards that do what a test tells them.
struct Server {
    coord: OnlineSwapCoordinator<MockPullClient, MockRepack>,
    now: u64,
    /// The last step still runs on the card.
    step_open: bool,
}

impl Server {
    /// Every layer has the first `residents - spare` experts on the card.
    fn start(slots: usize, layers: &[usize], experts: usize, residents: usize) -> Result<Self> {
        Ok(Self { coord: make_coordinator_of(1, slots, layers, experts, residents)?, now: S, step_open: false })
    }

    fn boundary(&mut self, behind: Behind, order: Order<'_>, uses: Uses<'_>) -> Result<TickSummary> {
        let deltas = RouteDeltaBatch { layers: uses.iter().map(|&(layer, uses)| (layer, 1, uses.to_vec())).collect(), ..Default::default() };
        let open = self.step_open;
        self.coord.tick_inner(self.now, Some(&deltas), |_| Ok(!open), Doing { commit: true, share: true, behind, order })
    }

    /// A decode step that used these experts, 13 ms after the last one, whose tick orders if it `orders`.
    fn decode(&mut self, orders: bool, uses: Uses<'_>) -> Result<TickSummary> {
        self.now += 13 * MS;
        self.boundary(Behind::Decode, if orders { Order::Policy } else { Order::Nothing }, uses)
    }

    /// Both halves of an idle boundary. When to come back without a ring.
    fn idle(&mut self) -> Result<Option<Duration>> {
        self.boundary(Behind::Pause, Order::Nothing, &[])?;
        let summary = self.boundary(Behind::Pause, Order::Policy, &[])?;
        Ok(self.coord.come_back(self.now, Order::Policy, &summary))
    }

    /// An idle boundary, and whether anything wakes the server after it: a timer, or the end of a transfer. Work that is left without
    /// either would wait for the next request.
    fn wakes(&mut self) -> Result<Option<Duration>> {
        let again = self.idle()?;
        let ring = (!self.under_way().is_empty()).then_some(MS).map(Duration::from_nanos);
        let wakes = again.into_iter().chain(ring).min();
        let t = self.coord.telemetry();
        ensure!(wakes.is_some() || t.active_staging_slots + t.ready_commits_pending == 0, "nothing wakes the server for the rest: {t:?}");
        Ok(wakes)
    }

    fn end_all(&self, state: State) {
        for (ticket, _) in self.under_way() { self.coord.pull_client().unwrap().set_state(ticket, state); }
    }

    fn end_repacks(&mut self) { for ready in self.coord.repack_mut().ready.values_mut() { *ready = Ok(true); } }

    fn under_way(&self) -> Vec<(Ticket, ExpertKey)> {
        let pulls = self.coord.pull_client().unwrap().inner.borrow();
        pulls.tickets.iter().filter(|ticket| ticket.state == State::Queued).map(|ticket| (ticket.ticket, ticket.key)).collect()
    }

    fn ordered(&self) -> Vec<(usize, usize)> {
        self.coord.pull_client().unwrap().inner.borrow().request_log.iter().map(|(key, _)| (key.layer as usize, key.expert as usize)).collect()
    }

    fn uses(&self) -> Vec<f64> {
        let mut uses = Vec::new();
        for &layer in self.coord.residents().keys() { self.coord.policy().uses(layer, &mut uses); }
        uses
    }

    /// The experts on the card once no pair passes the threshold: the best of the Sparks against the worst of the card, pair by pair.
    fn wanted(&self) -> BTreeMap<usize, BTreeSet<usize>> {
        self.coord.residents().into_iter().map(|(layer, mut residents)| {
            let score = |expert: &usize| self.coord.policy().expert_score(layer, *expert).unwrap();
            let count = self.coord.master().layer(layer).unwrap().layout.experts;
            let mut cold: Vec<_> = (0..count).filter(|expert| !residents.contains(expert)).collect();
            let mut worst: Vec<_> = residents.iter().copied().collect();
            cold.sort_by(|a, b| score(b).total_cmp(&score(a)));
            worst.sort_by(|a, b| score(a).total_cmp(&score(b)));
            for (promote, evict) in cold.into_iter().zip(worst) {
                if score(&promote) <= score(&evict) * self.coord.policy().effective_hysteresis() { break; }
                residents.remove(&evict);
                residents.insert(promote);
            }
            (layer, residents)
        }).collect()
    }
}

/// An idle server moves exactly what the use so far asks for, each expert once at most, and then orders nothing more, however often it is
/// woken and however long the pause is. One slot or four, and with every move taking ten minutes of the pause. The time between two
/// decisions while serving doesn't bind it.
#[test]
fn an_idle_server_works_off_what_the_policy_wants_and_is_silent() -> Result<()> {
    for (round, slots) in [1usize, 4, 4, 2, 4, 3].into_iter().enumerate() {
        let mut server = Server::start(slots, &[3, 4, 9], 24, 12)?;
        server.coord.policy_mut().set_decide_every_ns(1_000 * HOUR);
        // No two experts of a layer are used equally often.
        let counts = |layer: usize| -> Vec<(usize, u64)> {
            (0..24).map(|expert| (expert, 1 + ((expert * [5, 7, 11][layer % 3] + 3 * round + layer) % 24) as u64 * 3)).collect()
        };
        let (a, b, c) = (counts(3), counts(4), counts(9));
        server.decode(false, &[(3, &a), (4, &b), (9, &c)])?;
        let (before, wanted, uses) = (server.coord.residents(), server.wanted(), server.uses());
        let moves: usize = wanted.iter().map(|(layer, set)| set.difference(&before[layer]).count()).sum();
        assert!(moves > 6, "too little to do: {moves}");
        server.now += MS;
        for _ in 0..1_000 {
            if server.wakes()?.is_none() { break; }
            server.now += 600 * S;
            server.end_all(State::Complete);
            server.end_repacks();
        }
        assert_eq!(server.coord.residents(), wanted, "round {round}");
        let (ordered, t) = (server.ordered(), server.coord.telemetry());
        assert_eq!((ordered.len(), ordered.iter().collect::<BTreeSet<_>>().len()), (moves, moves), "each move once: {ordered:?}");
        assert_eq!((t.swaps_committed, t.swaps_matured), (moves as u64, 0));
        for _ in 0..5 {
            server.now += HOUR;
            assert_eq!(server.idle()?, None, "a wake without cause");
        }
        assert_eq!((server.ordered().len(), server.uses()), (moves, uses), "nothing is ordered, and no use fades");
    }
    Ok(())
}

/// Serving that is interrupted by pauses of an hour decides at every step what it decides without them: fading, the hold, the watch of a
/// swap's worth and the throttle go on where they stopped.
#[test]
fn an_hour_without_a_request_is_no_time_for_the_policy() -> Result<()> {
    let run = |pauses: bool| -> Result<(Vec<String>, usize)> {
        let (mut server, mut log, mut paused) = (Server::start(2, &[3, 4], 12, 6)?, Vec::new(), 0);
        for step in 0..3_000usize {
            // What is used changes every 3.9 s.
            let hot = step / 300;
            let uses: Vec<_> = (0..3).map(|i| ((hot * 5 + i * (1 + step % 2)) % 12, 1)).collect::<BTreeMap<_, _>>().into_iter().collect();
            server.decode(true, &[(3, &uses), (4, &uses)])?;
            log.push(format!("{step} {:?} {:?} {:?} {:?}", server.ordered(), server.coord.telemetry(), server.uses(), server.coord.residents()));
            server.end_all(State::Complete);
            server.end_repacks();
            // In the watch of a swap, in the hold of an expert, and just before a change of what is used. A server that only lands (`hold`)
            // doesn't add moves of its own.
            let t = server.coord.telemetry();
            if step % 50 == 49 && server.coord.staging().active_count() == 0 && t.ready_commits_pending == 0 {
                paused += 1;
                if pauses {
                    // The next step ends 13 ms after this one by the policy's clock.
                    server.now += 13 * MS;
                    for _ in 0..3 {
                        server.boundary(Behind::Pause, Order::Nothing, &[])?;
                        server.now += HOUR;
                    }
                    server.now -= 13 * MS;
                }
            }
        }
        let t = server.coord.telemetry();
        assert!(t.swaps_matured > 4 && t.swaps_committed > 6, "nothing to compare: {t:?}");
        Ok((log, paused))
    };
    let ((with, pauses), (without, _)) = (run(true)?, run(false)?);
    assert!(pauses > 20, "{pauses}");
    for (with, without) in with.iter().zip(&without) { assert_eq!(with, without); }
    Ok(())
}

/// Expert 5 of a layer is worth a move, and nothing else.
const ONE: &[(usize, u64)] = &[(0, 100), (1, 100), (2, 1), (5, 9)];

/// A transfer that failed before the pause is waited for in real time, by one timer, and then tried. One that fails in the pause is not
/// tried again in it: the server is silent until it has served again.
#[test]
fn a_wait_from_before_the_pause_ends_in_it_and_a_failure_in_the_pause_is_final_for_it() -> Result<()> {
    let mut server = Server::start(4, &[3], 8, 4)?;
    server.decode(true, &[(3, ONE)])?;
    assert_eq!(server.ordered(), [(3, 5)]);
    server.end_all(State::Failed(Failure::Starved));
    server.decode(true, &[])?;
    let cooled = server.now + 5 * S;
    for before in [5 * S - MS, 3 * S, 2 * MS] {
        server.now = cooled - before;
        assert_eq!(server.idle()?, Some(Duration::from_nanos(before)), "the end of the wait and nothing earlier");
        assert_eq!(server.ordered().len(), 1);
    }
    server.now = cooled;
    assert_eq!(server.idle()?, None, "the end of a transfer rings");
    assert_eq!(server.ordered(), [(3, 5), (3, 5)], "tried once it may be");

    server.end_all(State::Failed(Failure::Starved));
    for _ in 0..4 {
        assert_eq!(server.idle()?, None, "no timer for what is not tried again");
        server.now += HOUR;
    }
    assert_eq!(server.ordered().len(), 2, "once per pause");
    server.decode(true, &[])?;
    assert_eq!(server.ordered().len(), 3, "the next decode step tries it");
    Ok(())
}

/// The last step may still read the slot that the next move needs. That is no end: the server looks again until the step has ended.
#[test]
fn a_slot_the_last_step_may_read_is_waited_for() -> Result<()> {
    let mut server = Server::start(4, &[3], 8, 4)?;
    server.decode(true, &[(3, &[(0, 100), (1, 1), (2, 1), (5, 9), (6, 8)])])?;
    assert_eq!(server.ordered(), [(3, 5)], "one per pool");
    let (epoch, _) = server.coord.begin_all_lanes_step(server.coord.global_epoch())?;
    server.coord.end_all_lanes_step(epoch, 1)?;
    server.step_open = true;
    server.end_all(State::Complete);
    assert_eq!(server.idle()?, Some(REPACK_LOOK), "the repack");
    server.end_repacks();
    for _ in 0..3 {
        server.now += MS;
        assert_eq!(server.idle()?, Some(REPACK_LOOK), "the step");
        let t = server.coord.telemetry();
        assert_eq!((t.swaps_committed, t.retiring_bundles, server.ordered().len()), (1, 1, 1));
    }
    server.step_open = false;
    assert_eq!(server.idle()?, None);
    assert_eq!(server.ordered(), [(3, 5), (3, 6)]);
    Ok(())
}

/// A transfer that is being given up holds its slot until it has ended, or for its quarantine in real time. In the first case the server goes
/// on. In the second one the slot is lost, and nothing is ordered from those Sparks in this pause.
#[test]
fn a_cancelled_transfer_is_waited_for_until_its_quarantine() -> Result<()> {
    for ends in [true, false] {
        let mut server = Server::start(if ends { 1 } else { 2 }, &[3], 8, 4)?;
        server.decode(true, &[(3, ONE)])?;
        server.coord.cancel_slot(0, server.now)?;
        let (since, orders) = (server.now, server.ordered().len());
        for after in [MS, 2 * S, 5 * S] {
            server.now = since + after;
            assert_eq!(server.idle()?, Some(Duration::from_nanos(DEFAULT_CANCELLING_QUARANTINE_NS - after)));
            assert_eq!(server.ordered().len(), orders, "its expert is still on the way");
        }
        if ends {
            let ticket = server.coord.pull_client().unwrap().last_ticket();
            server.coord.pull_client().unwrap().set_state(ticket, State::Cancelled);
            assert_eq!(server.idle()?, None);
            assert_eq!(server.ordered(), [(3, 5), (3, 5)], "the slot is free, and the expert is still wanted");
        } else {
            server.now = since + DEFAULT_CANCELLING_QUARANTINE_NS;
            for _ in 0..3 {
                assert_eq!(server.idle()?, None);
                server.now += HOUR;
            }
            assert_eq!((server.ordered().len(), server.coord.telemetry().slots_quarantined), (1, 1));
        }
    }
    Ok(())
}

/// Sparks that leave a transfer unfinished get no further order in the pause, whatever else is wanted from them: every try could take a
/// second. Those of another group go on, and so does everything with the next decode step.
#[test]
fn silent_sparks_get_no_row_of_further_orders() -> Result<()> {
    // Experts 4 to 7 are on the first group's Sparks, 8 to 15 on the second one's.
    let used: Vec<_> = (0..16).map(|expert| (expert, if expert < 4 { 1 } else { 10 + (expert as u64 * 7) % 16 })).collect();
    for (groups, failure) in [(1, Failure::Stalled), (1, Failure::Link), (2, Failure::Starved)] {
        let mut server = Server::start(4, &[3, 4, 5], 16, 4)?;
        if groups == 2 {
            server.coord = server.coord.with_routed_tp(1)?;
            let codes = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
            let mut pulls = server.coord.pull_client().unwrap().inner.borrow_mut();
            (pulls.groups, pulls.share_bytes) = (2, fitq2_spark_share_bytes(TEST_H, TEST_I, 1, true, codes)? as u32);
        }
        server.decode(false, &[(3, &used), (4, &used), (5, &used)])?;
        let group = |expert: usize| usize::from(groups == 2 && expert >= 8);
        assert_eq!(server.idle()?, None);
        let first = server.under_way();
        assert_eq!(first.len(), 3, "one per pool");
        let silent = group(first[0].1.expert as usize);
        // From now on every transfer of this group stays unfinished.
        for rounds in 0.. {
            assert!(rounds < 200, "no end: {:?}", server.coord.telemetry());
            for (ticket, key) in server.under_way() {
                let state = if group(key.expert as usize) == silent { State::Failed(failure) } else { State::Complete };
                server.coord.pull_client().unwrap().set_state(ticket, state);
            }
            server.end_repacks();
            server.now += S;
            if server.wakes()?.is_none() { break; }
        }
        let later = &server.ordered()[3..];
        assert!(later.iter().all(|&(_, expert)| group(expert) != silent), "{groups} groups: {later:?}");
        assert_eq!(later.is_empty(), groups == 1, "the other group goes on");
        assert_eq!((server.idle()?, server.coord.telemetry().active_staging_slots), (None, 0));
        let orders = server.ordered().len();
        server.decode(true, &[])?;
        assert!(server.ordered()[orders..].iter().any(|&(_, expert)| group(expert) == silent), "serving tries it again");
    }
    Ok(())
}

/// Experts refused before a transfer begins ring for nobody. The server looks at those behind them, each once, and is silent then.
#[test]
fn refused_experts_neither_end_the_work_nor_repeat() -> Result<()> {
    let mut server = Server::start(4, &[3, 4], 16, 4)?;
    let used: Vec<_> = (0..16).map(|expert| (expert, if expert < 4 { 1 } else { 10 + expert as u64 })).collect();
    server.decode(false, &[(3, &used), (4, &used)])?;
    server.coord.pull_client().unwrap().set_share_override(Some(vec![Share { rank: 0, bytes: 1 }]));
    let mut boundaries = 0;
    while let Some(again) = server.idle()? {
        assert_eq!(again, REPACK_LOOK);
        boundaries += 1;
        assert!(boundaries < 100, "no end: {:?}", server.coord.telemetry());
        server.now += MS;
    }
    for _ in 0..3 {
        server.now += HOUR;
        assert_eq!(server.idle()?, None);
    }
    // Experts 3 (the spare slot's) and 0 to 2 are used too little to be worth a move.
    assert_eq!((server.coord.telemetry().pull_failed_mismatch, server.ordered().len()), (24, 0), "each of the 12 experts per layer once");
    Ok(())
}

/// A measurement paces the orders. An idle server comes back for the next one when it is allowed, by one timer, though nothing rings then.
#[test]
fn paced_orders_go_on_when_the_pace_allows() -> Result<()> {
    let mut server = Server::start(4, &[3, 4, 9], 8, 4)?;
    server.coord.set_controls(trace::Controls::parse("run 1").unwrap());
    server.decode(false, &[(3, ONE), (4, ONE), (9, ONE)])?;
    let (begin, mut ordered_at, mut boundaries) = (server.now, Vec::new(), 0);
    while let Some(wakes) = server.wakes()? {
        if server.ordered().len() > ordered_at.len() { ordered_at.push(server.now - begin); }
        boundaries += 1;
        assert!(boundaries < 30, "a timer that is too short: {:?}", server.coord.telemetry());
        server.now += wakes.as_nanos() as u64;
        server.end_all(State::Complete);
        server.end_repacks();
    }
    assert_eq!(ordered_at, [0, S, 2 * S]);
    assert_eq!((server.ordered().len(), server.coord.telemetry().swaps_committed), (3, 3));
    server.now += HOUR;
    assert_eq!(server.wakes()?, None);
    Ok(())
}

/// A lost transport ends the work: no order, no timer, no second try, and the map stays.
#[test]
fn a_lost_transport_is_asked_once() -> Result<()> {
    let mut server = Server::start(4, &[3, 4], 8, 4)?;
    server.decode(false, &[(3, ONE), (4, ONE)])?;
    let before = server.coord.residents();
    server.coord.pull_client().unwrap().set_down(true);
    for _ in 0..4 {
        assert_eq!(server.idle()?, None);
        server.now += HOUR;
    }
    let t = server.coord.telemetry();
    assert_eq!((t.transport_down, t.transport_down_events, server.ordered().len()), (true, 1, 0));
    assert_eq!(server.coord.residents(), before);
    Ok(())
}

/// A request ends the pause, but nothing is ordered for it before its first decode step has ended: neither behind its prefill nor by the
/// pump of its first round. Later rounds pump as ever.
#[test]
fn a_request_gets_its_first_step_before_anything_is_ordered() -> Result<()> {
    let mut server = Server::start(1, &[3, 4], 8, 4)?;
    server.decode(false, &[(3, ONE), (4, ONE)])?;
    server.idle()?;
    assert_eq!(server.ordered().len(), 1);
    server.end_all(State::Complete);
    for _ in 0..5 {
        server.now += S;
        server.boundary(Behind::Prefill, Order::Nothing, &[])?;
        server.end_repacks();
    }
    assert_eq!((server.ordered().len(), server.coord.telemetry().swaps_committed), (1, 1));
    server.coord.pump_transfers(server.now, None, |_| Ok(true))?;
    assert_eq!(server.ordered().len(), 1, "the pump of the first round");
    server.decode(true, &[])?;
    assert_eq!(server.ordered().len(), 2);
    server.end_all(State::Complete);
    let used = RouteDeltaBatch { layers: vec![(3, 9, vec![(6, 900)])], ..Default::default() };
    for _ in 0..3 {
        server.now += S;
        server.coord.pump_transfers(server.now, Some(&used), |_| Ok(true))?;
        server.end_repacks();
    }
    assert_eq!(server.ordered().len(), 3, "the pump of a later round");
    Ok(())
}

/// Used experts that `hold` kept from the card, and then `run` on the idle server.
fn held_back(rig: &mut Rig<'_>) -> Result<()> {
    rig.control.set_mode(Mode::Hold);
    rig.decode(300, 1, 2, true)?;
    rig.idle()?;
    assert_eq!(rig.driver.telemetry().swaps_requested, 0, "`hold` orders nothing, idle or not");
    Ok(())
}

/// One card and two: with `hold` an idle server orders nothing, and `run` makes it move what was used, once. The pause asks nothing of the
/// decode share, and the new expert is watched from the first decode step on.
#[test]
fn an_idle_server_moves_what_was_used_and_leaves_the_decode_share_alone() -> Result<()> {
    for cards in [1, 2] {
        with_rig(cards, true, |rig, _| {
            held_back(rig)?;
            let (rule, share) = (rig.rule(), rig.driver.decode_share());
            rig.control.set_mode(Mode::Run);
            rig.driver.idle_at(rig.now)?;
            assert_eq!(rig.driver.telemetry().swaps_requested, 0, "the half before the scheduler asks for a request again");
            rig.idle()?;
            for _ in 0..3 {
                rig.now += HOUR;
                assert_eq!(rig.idle()?, 1, "silence");
            }
            let t = rig.driver.telemetry();
            assert_eq!((rig.driver.resident_experts(rig.layer), t.swaps_requested, t.swaps_committed), (Some(vec![2]), 1, 1));
            assert_eq!((rig.rule(), rig.driver.decode_share()), (rule, share), "the share, its costs and its clock");
            assert_eq!(rig.see()?.residents, [2], "the cards hold it");
            rig.decode(290, 1, 2, true)?;
            assert_eq!(rig.driver.telemetry().swaps_matured, 0, "3.8 s of serving, and hours of the pause");
            rig.decode(40, 1, 2, true)?;
            assert_eq!((rig.driver.telemetry().swaps_matured, rig.driver.telemetry().swap_hits_lost), (1, 0));
            Ok(())
        })?;
    }
    Ok(())
}

/// A landing that only the first half could report is not lost: with a repack under way and nothing to order, both halves name the same ring
/// and the same time, and a server that follows the second one alone commits the swap. One card and two.
#[test]
fn the_half_that_orders_says_all_that_an_idle_server_waits_for() -> Result<()> {
    for cards in [1, 2] {
        with_rig(cards, false, |rig, fixture| {
            rig.order(3)?;
            rig.transfers_end();
            let let_go = LetGo(fixture, rig.library);
            for card in 0..cards { fixture.hold_device_events(rig.library, card as i32, true)?; }
            for _ in 0..3 {
                let (lands, orders) = (rig.driver.idle_at(rig.now)?, rig.driver.order_at(rig.now)?);
                assert_eq!((lands.again, orders.again), (Some(REPACK_LOOK), Some(REPACK_LOOK)), "{cards} cards: the cards still repack");
                assert!(Arc::ptr_eq(&lands.wake.unwrap(), &orders.wake.unwrap()), "one ring for both");
                let t = rig.driver.telemetry();
                assert_eq!((t.swaps_requested, t.swaps_committed), (1, 0), "nothing to order");
                rig.now += MS;
            }
            drop(let_go);
            rig.idle()?;
            let t = rig.driver.telemetry();
            assert_eq!((rig.see()?.residents, t.swaps_requested, t.swaps_committed), (vec![3], 1, 1));
            Ok(())
        })?;
    }
    Ok(())
}

/// A goal that is reached without a request stays although the policy may go on behind it (`run`): the use from before is no reason to
/// leave it. Also a goal that needs no move, with use that no boundary has counted yet. New use is a reason.
#[test]
fn a_goal_reached_in_a_pause_stays_until_there_is_new_use() -> Result<()> {
    for resident in [3, 0] {
        with_rig(1, false, |rig, _| {
            rig.control.set_mode(Mode::Hold);
            rig.decode(300, 1, 2, false)?;
            rig.wave(1, 2, false);
            rig.control.set_goal(rig.goal(resident, true), Mode::Run)?;
            rig.idle()?;
            for _ in 0..3 {
                rig.now += HOUR;
                rig.idle()?;
            }
            let moves = u64::from(resident != 0);
            assert_eq!((rig.driver.resident_experts(rig.layer), rig.driver.telemetry().swaps_requested), (Some(vec![resident]), moves));
            rig.decode(200, 1, 2, false)?;
            assert_eq!(rig.driver.telemetry().swaps_requested, moves + 1, "the policy goes on with the next use");
            Ok(())
        })?;
    }
    Ok(())
}

/// A goal that the map has already, and a swap under way that takes it away: the idle server moves back once. Its ring for that doesn't keep
/// it awake, and the policy, which may go on behind the goal (`run`), leaves it alone.
#[test]
fn a_goal_that_a_swap_left_is_gone_back_to_once_and_then_stays() -> Result<()> {
    for cards in [1, 2] {
        with_rig(cards, false, |rig, _| {
            rig.order(3)?;
            rig.wave(1, 3, false);
            rig.control.set_goal(rig.goal(0, true), Mode::Run)?;
            rig.transfers_end();
            let mut looks = 0;
            while rig.driver.telemetry().swaps_requested < 2 {
                let again = rig.at(Boundary::Idle)?.again;
                looks += 1;
                assert!(looks < 2_000, "nobody goes back: {:?}", rig.driver.telemetry());
                if let Some(again) = again { rig.now += again.as_nanos() as u64; } else {
                    assert!(rung(rig) || rig.driver.telemetry().swaps_requested == 2, "nothing wakes the server for the move back");
                }
            }
            rig.transfers_end();
            rig.idle()?;
            let mut rings = 0;
            while rung(rig) {
                rig.idle()?;
                rings += 1;
                assert!(rings < 3, "the ring keeps the server awake");
            }
            for _ in 0..3 {
                rig.now += HOUR;
                assert_eq!((rig.idle()?, rung(rig)), (1, false), "silence");
            }
            let t = rig.driver.telemetry();
            assert_eq!((rig.see()?.residents, t.swaps_requested, t.swaps_committed), (vec![0], 2, 2), "{cards} cards");
            assert!(!rig.control.status().has_goal, "the goal is over, and the policy may go on");
            rig.decode(200, 1, 3, false)?;
            assert_eq!(rig.driver.telemetry().swaps_requested, 3, "with the next use it does");
            Ok(())
        })?;
    }
    Ok(())
}
