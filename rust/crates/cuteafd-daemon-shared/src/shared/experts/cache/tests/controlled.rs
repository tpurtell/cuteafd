use super::*;
use crate::shared::{
    experts::cache::{
        control::{BoundarySnapshot, Controller, ControllerHandle, Goal, GoalLayout, LayerGoal, Mode, ReportedMode},
        test_pull_harness::build_held_single_card_driver,
    },
    memory::{
        device::{Allocation, Device, Stream},
        Tag,
    },
};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

pub(super) const MS: u64 = 1_000_000;
pub(super) const S: u64 = 1_000 * MS;

/// A driver on one card or two whose layer has four experts of one kind, one of them on the card and one free slot, with a table
/// for decode and one for prefill.
pub(super) struct Rig<'a> {
    pub(super) library: &'a Arc<NativeLibrary>,
    pub(super) driver: OnlineStepDriver<'a>,
    pub(super) bitsets: Vec<Allocation<'a>>,
    pub(super) streams: Vec<Stream<'a>>,
    pub(super) prefill: PrefillShare,
    pub(super) control: ControllerHandle,
    pub(super) layer: usize,
    pub(super) now: u64,
    /// While it is set no transfer ends. One card only.
    pub(super) held: Arc<AtomicBool>,
}

/// What a comparison of two maps sees.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Seen {
    pub(super) map: ExpertMapState,
    /// Per card the experts computed in decode and in prefill.
    pub(super) tables: Vec<[u64; 2]>,
    pub(super) residents: Vec<usize>,
}

pub(super) fn with_rig(cards: usize, share: bool, test: impl FnOnce(&mut Rig<'_>, &Fixture) -> Result<()>) -> Result<()> {
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..cards { fixture.configure_memory(&library, card as i32, 1 << 30)?; }
    fixture.immediate_copies(&library)?;
    let snapshot = tempfile::tempdir()?;
    let mut rig = Rig::start(&library, snapshot.path(), cards, share)?;
    test(&mut rig, &fixture)?;
    rig.driver.drain_repack_shutdown()
}

impl<'a> Rig<'a> {
    pub(super) fn start(library: &'a Arc<NativeLibrary>, snapshot: &std::path::Path, cards: usize, share: bool) -> Result<Self> {
        let held: Arc<AtomicBool> = Arc::default();
        let (mut driver, bitsets, streams) = if cards == 1 {
            let (driver, stream, _) = build_held_single_card_driver(library, snapshot, "control", Arc::clone(&held))?;
            (driver, vec![Allocation::new(Device { library, id: 0 }, 256, Tag::workspace("test/control-sets"))?], vec![stream])
        } else {
            let (driver, bs0, bs1, s0, s1, _) = build_dual_card_live_driver_harness(library, snapshot)?;
            (driver, vec![bs0, bs1], vec![s0, s1])
        };
        let layer = driver.observer().layer_ids()[0];
        let mut host = vec![0u8; bitsets[0].buffer.bytes];
        host[..8].copy_from_slice(&driver.placement(layer).unwrap().resident[0].to_le_bytes());
        let prefill = PrefillShare::all(&mut host, 8, 1, [(layer, 0, true)])?;
        for set in &bitsets { set.device.run(|| library.copy_h2d(set.buffer, &host))?; }
        driver.enable_prefill_share(&prefill)?;
        if share { driver.enable_decode_share()?; }
        assert_eq!(driver.resident_experts(layer), Some(vec![0]));
        let control = driver.controller();
        Ok(Self { library, driver, bitsets, streams, prefill, control, layer, now: 0, held })
    }

    pub(super) fn at(&mut self, at: Boundary) -> Result<Next> {
        match at {
            Boundary::Hold => { self.driver.begin_spec_round(); }
            Boundary::Pump => { self.driver.tick_at(self.now, false)?; }
            Boundary::Land => { self.driver.land_transfers_at(self.now)?; }
            Boundary::Tick => { self.driver.tick_at(self.now, true)?; }
            // Both halves, as the scheduler runs them without a request.
            Boundary::Idle => {
                self.driver.idle_at(self.now)?;
                return self.driver.order_at(self.now);
            }
            Boundary::Order => return self.driver.order_at(self.now),
        }
        Ok(Next::default())
    }

    /// A decode step: a wave of `expert`, in which the card is far later than the Sparks. Its finish times reach the share if they are
    /// `told`. The numbers of experts vary, so that the costs become known.
    pub(super) fn wave(&mut self, requests: usize, expert: usize, told: bool) {
        self.now += 13 * MS;
        self.driver.decoding(requests);
        let observer = self.driver.observer();
        let cold = !self.driver.resident_experts(self.layer).unwrap().contains(&expert);
        let route = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: expert as u32, gate_weight: 1.0 }];
        let mut wave = observer.record_masked_wave(self.layer, 1, &route, &[u32::from(cold)]).unwrap();
        let step = (self.now / (13 * MS)) as usize;
        (wave.card_experts, wave.spark_experts) = (1 + step % 2, 1 + step / 2 % 2);
        if told { tell_finish(&observer, self.now, wave, 1.0); }
    }

    /// Decodes with `expert` until the policy orders it.
    pub(super) fn order(&mut self, expert: usize) -> Result<()> {
        let ordered = self.driver.telemetry().swaps_requested;
        for _ in 0..1_000 {
            self.decode(1, 1, expert, true)?;
            if self.driver.telemetry().swaps_requested > ordered { return Ok(()); }
        }
        anyhow::bail!("expert {expert} is not ordered: {:?}", self.driver.telemetry())
    }

    pub(super) fn decode(&mut self, steps: usize, requests: usize, expert: usize, told: bool) -> Result<()> {
        for _ in 0..steps {
            self.wave(requests, expert, told);
            self.at(Boundary::Tick)?;
        }
        Ok(())
    }

    /// Until every transfer ordered so far has ended, so that the next boundary finds the same in every run.
    pub(super) fn transfers_end(&self) {
        let ordered = self.driver.telemetry().swaps_requested * self.driver.card_count() as u64;
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.driver.pulls_ended() < ordered {
            assert!(Instant::now() < deadline, "a transfer doesn't end: {:?}", self.driver.telemetry());
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// One step, and then the map on the cards, which must be the one the driver has.
    pub(super) fn see(&mut self) -> Result<Seen> {
        let bases: Vec<_> = self.bitsets.iter().map(|set| set.buffer.ptr).collect();
        let streams: Vec<_> = self.streams.iter().map(|stream| stream.raw).collect();
        // SAFETY: the bitset buffers hold both tables, and the streams are drained before anything is dropped.
        unsafe {
            let token = self.driver.begin_step_multi_with_prefill(&bases, Some(&mut self.prefill), &streams)?;
            self.driver.end_step_multi(token, &streams)?;
        }
        for stream in &self.streams { stream.drain()?; }
        let map = self.driver.map_state_multi(&self.bitsets.iter().collect::<Vec<_>>(), Some(&self.prefill), true)?;
        assert_eq!(map.host, map.card, "the cards hold what the driver says");
        let mut tables = Vec::new();
        for set in &self.bitsets {
            let mut host = vec![0u8; set.buffer.bytes];
            set.device.run(|| self.library.copy_d2h_quiescent(&mut host, set.buffer))?;
            tables.push([0, 8].map(|at| u64::from_le_bytes(host[at..at + 8].try_into().unwrap())));
        }
        assert!(tables.iter().all(|table| *table == tables[0]), "the cards differ: {tables:?}");
        Ok(Seen { map: ExpertMapState { steps: 0, ..map }, tables, residents: self.driver.resident_experts(self.layer).unwrap() })
    }

    pub(super) fn rule(&self) -> String { format!("{:?}", self.driver.decode_share_rule()) }

    /// A goal of this one resident, computed on the card in decode if `on_card`.
    pub(super) fn goal(&self, resident: usize, on_card: bool) -> Goal {
        let set = BTreeSet::from([resident]);
        Goal::new(BTreeMap::from([(self.layer, LayerGoal::new(set.clone(), (!on_card).then(BTreeSet::new)))]))
    }

    /// Without a request: every boundary that [`Next`] asks for, on the test's clock, until nothing is left to wait for. How many.
    pub(super) fn idle(&mut self) -> Result<usize> {
        for boundaries in 1..200 {
            let next = self.at(Boundary::Idle)?;
            let status = self.control.status();
            assert!(status.reported_mode != ReportedMode::Locked || (status.in_flight, status.ready_to_commit) == (0, 0));
            match next.again {
                Some(again) => self.now += again.as_nanos() as u64,
                None if self.driver.telemetry().active_staging_slots > 0 => assert!(self.rings(), "a transfer ends without a ring"),
                None => return Ok(boundaries),
            }
        }
        anyhow::bail!("an idle server finds no rest: {:?}", self.control.status())
    }

    /// Whether the driver's ring comes, or has come.
    pub(super) fn rings(&self) -> bool {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let wake = self.driver.wake();
        runtime.block_on(async { tokio::time::timeout(Duration::from_secs(10), wake.notified()).await.is_ok() })
    }
}

/// A failed test must not leave the cards waiting.
pub(super) struct LetGo<'a>(pub(super) &'a Fixture, pub(super) &'a NativeLibrary);

impl Drop for LetGo<'_> {
    fn drop(&mut self) { for card in 0..2 { let _ = self.0.hold_device_events(self.1, card, false); } }
}

/// Without a request the controller changes nothing: the same boundaries order and commit the same swaps in the same order, and let the
/// share decide the same, as the same calls without it.
#[test]
fn a_controller_nobody_asks_changes_nothing() -> Result<()> {
    for (cards, share) in [(1, false), (1, true), (2, false), (2, true)] {
        let run = |controlled: bool| -> Result<Vec<String>> {
            let mut log = Vec::new();
            with_rig(cards, share, |rig, _| {
                for step in 0..1_200usize {
                    // What is used changes every 3.9 s, longer than an expert is held.
                    rig.wave([1, 8, 16][step / 200 % 3], [0, 3, 2, 0][step / 300], true);
                    let boundaries: &[Boundary] = match step % 50 {
                        49 => &[Boundary::Land, Boundary::Idle, Boundary::Order],
                        48 => &[Boundary::Land],
                        at if at % 5 == 0 => &[Boundary::Hold, Boundary::Pump, Boundary::Land, Boundary::Tick, Boundary::Tick],
                        _ => &[Boundary::Tick],
                    };
                    for (index, &at) in boundaries.iter().enumerate() {
                        let told = match controlled {
                            true if at == Boundary::Idle => format!("{:?}", rig.driver.idle_at(rig.now)?.again),
                            true => format!("{:?}", rig.at(at)?.again),
                            false => format!("{:?}", rig.driver.uncontrolled_at(rig.now, at)?.again),
                        };
                        if at == Boundary::Tick && index == 3 { rig.driver.end_spec_round()?; }
                        rig.transfers_end();
                        // Without the two figures that the whole process counts.
                        let t = OnlineCacheTelemetry { split_waves: Default::default(), sparks_last: Default::default(), ..rig.driver.telemetry() };
                        log.push(format!("{step} {at:?} {told} {t:?} {:?} {}", rig.driver.resident_experts(rig.layer), rig.rule()));
                    }
                    if step % 97 == 96 {
                        if controlled { rig.driver.take_decode_sets_at(rig.now)?; } else { rig.driver.uncontrolled_sets_at(rig.now)?; }
                    }
                    if step % 211 == 210 { rig.prefill.set_wanted(rig.layer, &[[0b1001, 0][step / 211 % 2]])?; }
                    if !share && step % 131 == 130 { rig.driver.set_decode_on_card(rig.layer, &[[0, u64::MAX][step / 131 % 2]])?; }
                    log.push(format!("{step} {:?}", rig.see()?));
                }
                let t = rig.driver.telemetry();
                assert!(t.swaps_committed >= 2 && t.decode_shares_committed >= 2 && t.swaps_deferred_by_pin > 0, "nothing to compare: {t:?}");
                let status = rig.control.status();
                assert_eq!((status.reported_mode, status.has_goal, status.settled_epoch), (ReportedMode::Run, false, None));
                Ok(())
            })?;
            Ok(log)
        };
        let (with, without) = (run(true)?, run(false)?);
        assert_eq!(with.len(), without.len());
        for (with, without) in with.iter().zip(&without) { assert_eq!(with, without, "{cards} cards, share {share}"); }
    }
    Ok(())
}

/// `locked` is reported once the swap under way has changed the map, whether it is still being written into its slot or was held back
/// complete by a round. From then on everything that moves the map, the decode share and the
/// prefill set leaves them as they are, on one card and on two. The same script without it changes all three.
#[test]
fn a_locked_map_keeps_its_experts_its_share_and_its_prefill_set() -> Result<()> {
    for (cards, lock, ready) in [(1, true, false), (2, true, false), (1, true, true), (2, true, true), (1, false, false), (2, false, false)] {
        with_rig(cards, true, |rig, fixture| {
            // The share has learned to leave resident 0 to the Sparks, and expert 3 is on its way.
            rig.decode(120, 1, 0, true)?;
            assert_eq!(rig.see()?.tables[0], [0, 1]);
            let _let_go = LetGo(fixture, rig.library);
            fixture.hold_device_events(rig.library, 0, !ready)?;
            rig.at(Boundary::Hold)?;
            rig.order(3)?;
            if ready {
                rig.transfers_end();
                for _ in 0..2 { rig.at(Boundary::Tick)?; }
                assert_eq!(rig.driver.ready_commit_count(), 1);
            }
            if lock { rig.control.set_mode(Mode::Locked); }
            rig.at(Boundary::Tick)?;
            assert_eq!((rig.control.status().reported_mode, rig.control.status().pending_request), (ReportedMode::Run, lock), "a round holds the map");
            rig.driver.end_spec_round()?;
            let mut locking = 0;
            for _ in 0..100 {
                rig.at(Boundary::Tick)?;
                let (status, t) = (rig.control.status(), rig.driver.telemetry());
                let under_way = (t.active_staging_slots, t.ready_commits_pending);
                assert_eq!((status.in_flight, status.ready_to_commit), under_way);
                if under_way == (0, 0) { break; }
                assert_eq!((status.reported_mode, status.settled_epoch), (if lock { ReportedMode::Locking } else { ReportedMode::Run }, None));
                locking += 1;
                rig.transfers_end();
                if locking == 3 { fixture.hold_device_events(rig.library, 0, false)?; }
            }
            assert!(ready || locking > 0, "nothing was under way");
            let (status, before) = (rig.control.status(), rig.see()?);
            assert_eq!(before.residents, [3], "the swap under way still changes the map");
            if lock { assert_eq!((status.reported_mode, status.settled_epoch), (ReportedMode::Locked, Some(before.map.epoch))); }
            let (waves, share, rule) = (rig.driver.telemetry().observed_waves, rig.driver.decode_share(), rig.rule());

            for (requests, expert) in [(1, 3), (8, 3), (16, 2), (1, 2)] {
                rig.decode(100, requests, expert, true)?;
                rig.transfers_end();
                rig.driver.take_decode_sets_at(rig.now)?;
                rig.see()?;
            }
            // No finish times for 11 s, and then landings, an idle server and a round.
            rig.now += 11 * S;
            for at in [Boundary::Tick, Boundary::Land, Boundary::Idle, Boundary::Hold, Boundary::Pump, Boundary::Land] { rig.at(at)?; }
            rig.driver.end_spec_round()?;
            rig.prefill.set_wanted(rig.layer, &[0])?;
            rig.decode(60, 1, 2, true)?;
            rig.transfers_end();
            rig.decode(60, 1, 2, true)?;

            let (after, status) = (rig.see()?, rig.control.status());
            assert!(rig.driver.telemetry().observed_waves > waves + 400, "use counts in every mode");
            if lock {
                assert_eq!(after, before);
                assert_eq!(rig.rule(), rule, "the share's clock and its groups stand still, too");
                assert_eq!((rig.driver.decode_share(), status.reported_mode, status.settled_epoch), (share, ReportedMode::Locked, Some(before.map.epoch)));
                assert!(status.prefill_sets_wait && !status.decode_sets_wait);
            } else {
                assert_ne!(rig.driver.decode_share(), share, "the share has learned");
                assert_ne!(after.residents, before.residents, "the swaps went on");
                assert_eq!((after.tables[0][1], before.tables[0][1]), (0, 0b1000), "the prefill set");
                assert!(!status.prefill_sets_wait);
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Finish times of the locked time count for nothing afterwards: the share goes on as if none had been measured.
#[test]
fn finish_times_of_a_locked_map_never_reach_the_share() -> Result<()> {
    let run = |told: bool, lock: bool| -> Result<(String, Seen)> {
        let mut end = None;
        with_rig(2, true, |rig, _| {
            rig.decode(120, 1, 0, true)?;
            if lock { rig.control.set_mode(Mode::Locked); }
            rig.decode(120, 1, 0, told)?;
            // Measured behind the last locked boundary.
            rig.wave(1, 0, told);
            rig.control.set_mode(Mode::Run);
            rig.at(Boundary::Tick)?;
            rig.decode(40, 1, 0, true)?;
            end = Some((rig.rule(), rig.see()?));
            Ok(())
        })?;
        Ok(end.unwrap())
    };
    assert_eq!(run(true, true)?, run(false, true)?);
    assert_ne!(run(true, false)?.0, run(false, false)?.0, "without the lock they count");
    Ok(())
}

/// Sets asked for while the map is locked wait, and the status says so. No boundary takes them over, and behind the lock the latest one
/// takes effect, once.
#[test]
fn sets_asked_for_under_a_lock_wait_and_the_latest_counts_once() -> Result<()> {
    for cards in [1, 2] {
        with_rig(cards, false, |rig, _| {
            rig.control.set_mode(Mode::Locked);
            rig.at(Boundary::Tick)?;
            let before = rig.see()?;
            assert_eq!(before.tables[0], [1, 1]);
            for (decode, prefill) in [(0, 0b10), (1, 1), (0, 0)] {
                rig.driver.set_decode_on_card(rig.layer, &[decode])?;
                rig.prefill.set_wanted(rig.layer, &[prefill])?;
                for at in [Boundary::Tick, Boundary::Pump, Boundary::Land, Boundary::Idle] {
                    rig.at(at)?;
                    assert_eq!(rig.see()?, before, "{at:?}");
                    let status = rig.control.status();
                    assert!(status.decode_sets_wait, "{at:?}: {status:?}");
                    assert_eq!((status.prefill_sets_wait, status.settled_epoch), (true, Some(before.map.epoch)));
                }
                rig.driver.take_decode_sets_at(rig.now)?;
                assert_eq!(rig.see()?, before, "a boundary for the sets alone");
            }
            rig.control.set_mode(Mode::Run);
            rig.at(Boundary::Tick)?;
            let after = rig.see()?;
            assert_eq!((&after.tables[0], after.map.epoch), (&[0, 0], before.map.epoch + 1), "the latest, in one change");
            assert_eq!(rig.driver.telemetry().decode_shares_committed, 1);
            let status = rig.control.status();
            assert_eq!((status.decode_sets_wait, status.prefill_sets_wait), (false, false));
            rig.at(Boundary::Tick)?;
            assert_eq!(rig.see()?, after, "only once");
            Ok(())
        })?;
    }
    Ok(())
}

/// The status is true while the server is idle, too, where no step begins: from the request of a set on, until the map is unlocked or the
/// request taken back.
#[test]
fn an_idle_server_tells_which_sets_wait() -> Result<()> {
    with_rig(1, false, |rig, _| {
        let waits = |rig: &Rig<'_>| (rig.control.status().decode_sets_wait, rig.control.status().prefill_sets_wait);
        // Asked for before the lock, and taken over by no step.
        rig.prefill.set_wanted(rig.layer, &[0])?;
        rig.driver.set_decode_on_card(rig.layer, &[u64::MAX])?;
        assert_eq!(waits(rig), (false, false), "nothing keeps them from the next step");
        rig.at(Boundary::Idle)?;
        rig.control.set_mode(Mode::Locked);
        rig.at(Boundary::Idle)?;
        assert_eq!(waits(rig), (false, true));
        rig.prefill.set_wanted(rig.layer, &[u64::MAX])?;
        assert_eq!(waits(rig), (false, false), "what is in force");
        rig.driver.set_decode_on_card(rig.layer, &[0])?;
        assert_eq!(waits(rig), (true, false), "without a boundary");
        rig.prefill.set_wanted(rig.layer, &[0])?;
        for _ in 0..2 {
            assert_eq!(waits(rig), (true, true));
            rig.at(Boundary::Idle)?;
        }
        rig.control.set_mode(Mode::Run);
        assert_eq!(waits(rig), (true, true), "still locked");
        rig.at(Boundary::Idle)?;
        assert_eq!(waits(rig), (false, false));
        rig.see()?;
        rig.control.set_mode(Mode::Locked);
        rig.at(Boundary::Idle)?;
        assert_eq!((waits(rig), rig.see()?.tables[0]), ((false, false), [0, 0]), "both were taken over");
        Ok(())
    })
}

/// Of a goal and a decode set asked for by hand the later one counts, also if the goal names no set, which means all its residents. A set
/// asked for behind a goal that ends in a lock waits for the end of the lock.
#[test]
fn of_a_goal_and_a_decode_set_the_later_one_counts() -> Result<()> {
    // The goal's resident, whether it is computed on the card, what is asked for by hand, and what that makes of the goal's map: an expert
    // that comes later is computed on the card.
    for (resident, on_card, by_hand, kept) in [(0, true, 0, 0), (0, false, u64::MAX, 1), (3, false, 0, 0b1000)] {
        for after in [Mode::Run, Mode::Hold, Mode::Locked] {
            for (boundaries, goal_is_later) in [(0, false), (1, false), (0, true)] {
                with_rig(2, false, |rig, _| {
                    let case = format!("goal {resident} {on_card}, then {after:?}, {boundaries} boundaries, goal later: {goal_is_later}");
                    let of_goal = u64::from(on_card) << resident;
                    rig.control.set_mode(Mode::Locked);
                    rig.at(Boundary::Idle)?;
                    // A goal before, which a later one replaces together with what was asked for behind it.
                    if goal_is_later { rig.control.set_goal(rig.goal(2, true), Mode::Run)?; }
                    if !goal_is_later { rig.control.set_goal(rig.goal(resident, on_card), after)?; }
                    for _ in 0..boundaries { rig.at(Boundary::Idle)?; }
                    // A goal without moves is reached at once, and what is asked for then is later in any case.
                    rig.driver.set_decode_on_card(rig.layer, &[by_hand])?;
                    if goal_is_later { rig.control.set_goal(rig.goal(resident, on_card), after)?; }
                    rig.idle()?;
                    rig.at(Boundary::Tick)?;

                    let (seen, status) = (rig.see()?, rig.control.status());
                    let waits = after == Mode::Locked && !goal_is_later;
                    assert_eq!((seen.residents, status.goal_remaining_moves), (vec![resident], 0), "{case}");
                    assert_eq!(seen.tables[0][0], if goal_is_later || waits { of_goal } else { kept }, "{case}");
                    assert_eq!((status.decode_sets_wait, status.reported_mode == ReportedMode::Locked), (waits, after == Mode::Locked), "{case}");
                    rig.control.set_mode(Mode::Hold);
                    rig.at(Boundary::Tick)?;
                    assert_eq!(rig.see()?.tables[0][0], if goal_is_later { of_goal } else { kept }, "{case}, without a lock");
                    assert!(!rig.control.status().decode_sets_wait, "{case}");
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

/// `hold` orders nothing more and finishes what is under way. The share goes on deciding.
#[test]
fn hold_finishes_swaps_orders_none_and_lets_the_share_decide() -> Result<()> {
    for cards in [1, 2] {
        with_rig(cards, true, |rig, _| {
            rig.order(3)?;
            rig.control.set_mode(Mode::Hold);
            rig.at(Boundary::Tick)?;
            rig.transfers_end();
            rig.decode(3, 1, 3, true)?;
            let (status, t) = (rig.control.status(), rig.driver.telemetry());
            assert_eq!((status.reported_mode, status.settled_epoch, t.swaps_committed), (ReportedMode::Hold, Some(t.current_epoch), 1));
            rig.decode(300, 1, 2, true)?;
            assert_eq!(rig.driver.telemetry().swaps_requested, 1, "nothing new, however much expert 2 is used");
            assert!(rig.driver.decode_share().unwrap().1 > 0 && rig.see()?.tables[0][0] == 0, "{:?}", rig.driver.decode_share());
            rig.control.set_mode(Mode::Run);
            rig.decode(3, 1, 2, true)?;
            assert_eq!(rig.driver.telemetry().swaps_requested, 2);
            Ok(())
        })?;
    }
    Ok(())
}

/// A goal is reached by exactly the moves it needs, though nobody uses its experts, and its decode set comes with it. While the server
/// decodes, and while it is idle.
#[test]
fn a_goal_is_reached_with_its_decode_set_and_stays_under_a_lock() -> Result<()> {
    for (cards, idle) in [(1, false), (2, false), (1, true), (2, true)] {
        with_rig(cards, true, |rig, _| {
            for (swaps, (resident, on_card)) in [(3, true), (2, false), (2, true)].into_iter().enumerate() {
                let ordered = rig.driver.telemetry().swaps_requested;
                rig.control.set_goal(rig.goal(resident, on_card), Mode::Locked)?;
                for _ in 0..2 { rig.at(Boundary::Land)?; }
                assert_eq!(rig.driver.telemetry().swaps_requested, ordered, "prefill orders nothing");
                if idle {
                    rig.idle()?;
                } else {
                    for _ in 0..8 {
                        rig.decode(1, 1, 0, true)?;
                        rig.transfers_end();
                    }
                }
                let (seen, status) = (rig.see()?, rig.control.status());
                assert_eq!((status.reported_mode, status.goal_remaining_moves, status.settled_epoch), (ReportedMode::Locked, 0, Some(seen.map.epoch)));
                assert_eq!((seen.residents, seen.tables[0][0]), (vec![resident], u64::from(on_card) << resident));
                assert_eq!(rig.driver.telemetry().swaps_requested, 1 + swaps.min(1) as u64);
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The decode set of a goal counts while the map is locked. Where the share decides, in `run`, in `hold` and behind a lock, it goes on from
/// its own set, also when its next decision would change nothing.
#[test]
fn a_share_that_decides_again_takes_its_own_set_back() -> Result<()> {
    for after in [Mode::Run, Mode::Hold, Mode::Locked] {
        with_rig(2, true, |rig, _| {
            rig.decode(120, 1, 0, true)?;
            assert_eq!(rig.see()?.tables[0][0], 0, "the share leaves resident 0 to the Sparks");
            let share = rig.driver.decode_share();
            rig.control.set_goal(rig.goal(0, true), after)?;
            rig.decode(3, 1, 0, false)?;
            if after == Mode::Locked {
                assert_eq!((rig.see()?.tables[0][0], rig.control.status().reported_mode), (1, ReportedMode::Locked));
                rig.control.set_mode(Mode::Run);
                rig.decode(3, 1, 0, false)?;
            }
            assert_eq!((rig.see()?.tables[0][0], rig.driver.decode_share()), (0, share), "{after:?}");
            let committed = rig.driver.telemetry().decode_shares_committed;
            rig.decode(3, 1, 0, false)?;
            assert_eq!(rig.driver.telemetry().decode_shares_committed, committed, "{after:?}: once");
            Ok(())
        })?;
    }
    Ok(())
}

/// A move whose transfer fails is tried again only after the wait that the policy keeps too, 5 s of real time, though the server is idle and
/// whatever rings. Until then the goal is not settled, and nothing wakes the server but the end of the wait.
#[test]
fn an_idle_server_waits_before_it_tries_a_failed_move_again() -> Result<()> {
    with_rig(1, false, |rig, _| {
        rig.held.store(true, Ordering::Release);
        rig.control.set_goal(rig.goal(3, true), Mode::Locked)?;
        for failed in 1..=2u64 {
            assert_eq!(rig.at(Boundary::Idle)?.again, None, "the end of a transfer rings");
            assert_eq!(rig.driver.telemetry().swaps_requested, failed);
            // The transport gives up after a second without data.
            while rig.driver.pulls_ended() < failed { assert!(rig.rings(), "a failed transfer rings, too"); }
            let failed_ns = rig.now + S;
            for (now, again) in [(failed_ns, 5 * S), (failed_ns + 2 * S, 3 * S), (failed_ns + 5 * S - 2 * MS, 2 * MS)] {
                rig.now = now;
                assert_eq!(rig.at(Boundary::Idle)?.again, Some(Duration::from_nanos(again)));
                let (status, t) = (rig.control.status(), rig.driver.telemetry());
                assert_eq!((t.swaps_requested, t.pull_failed_stalled, t.active_staging_slots), (failed, failed, 0));
                assert_eq!((status.reported_mode, status.settled_epoch, status.goal_remaining_moves), (ReportedMode::Locking, None, 1));
            }
            rig.now = failed_ns + 5 * S;
        }
        rig.held.store(false, Ordering::Release);
        rig.idle()?;
        let (status, t) = (rig.control.status(), rig.driver.telemetry());
        assert_eq!((status.reported_mode, t.swaps_requested, t.swaps_committed), (ReportedMode::Locked, 3, 1));
        assert_eq!(rig.at(Boundary::Idle)?.again, None, "and then silence");
        Ok(())
    })
}

/// The last step may still read the slot that the next move needs. Its end doesn't ring, so an idle server looks again until it has come.
#[test]
fn an_idle_server_waits_for_the_slots_the_last_step_reads() -> Result<()> {
    with_rig(2, false, |rig, fixture| {
        rig.control.set_goal(rig.goal(3, true), Mode::Hold)?;
        // Complete in its slot, and held back by a round.
        rig.at(Boundary::Idle)?;
        rig.transfers_end();
        rig.at(Boundary::Hold)?;
        for _ in 0..2 { rig.at(Boundary::Idle)?; }
        assert_eq!(rig.driver.ready_commit_count(), 1);
        // A step on the old map that one card has not ended.
        let _let_go = LetGo(fixture, rig.library);
        fixture.hold_device_events(rig.library, 1, true)?;
        let bases: Vec<_> = rig.bitsets.iter().map(|set| set.buffer.ptr).collect();
        let streams: Vec<_> = rig.streams.iter().map(|stream| stream.raw).collect();
        // SAFETY: as in `Rig::see`; the fixture copies at once.
        unsafe {
            let token = rig.driver.begin_step_multi_with_prefill(&bases, Some(&mut rig.prefill), &streams)?;
            rig.driver.end_step_multi(token, &streams)?;
        }
        rig.driver.end_spec_round()?;
        rig.control.set_goal(rig.goal(2, true), Mode::Hold)?;
        for _ in 0..3 {
            assert_eq!(rig.at(Boundary::Idle)?.again, Some(Duration::from_millis(1)));
            let t = rig.driver.telemetry();
            assert_eq!((t.swaps_committed, t.swaps_requested, t.retiring_bundles), (1, 1, 1));
        }
        fixture.hold_device_events(rig.library, 1, false)?;
        rig.idle()?;
        assert_eq!((rig.driver.resident_experts(rig.layer), rig.control.status().goal_remaining_moves), (Some(vec![2]), 0));
        Ok(())
    })
}

/// Goal moves at the coordinator, where several layers and slots take part.
mod goal_moves {
    use super::*;
    type Coordinator = OnlineSwapCoordinator<MockPullClient, MockRepack>;

    fn start(spare: usize, slots: usize, goal: &[(usize, &[usize])]) -> Result<(Coordinator, Controller)> {
        let coord = make_coordinator_of(spare, slots, &[3, 4], 8, 4)?;
        let controller = Controller::new(GoalLayout::from_policy_specs(&coord.master().policy_specs())?, 0);
        controller.set_goal(Goal::from_resident_maps(goal.iter().map(|&(layer, set)| (layer, set.iter().copied().collect())).collect()), Mode::Hold)?;
        Ok((coord, controller))
    }

    fn boundary(coord: &mut Coordinator, controller: &mut Controller, now: u64, decode: bool, used: Option<&RouteDeltaBatch>) -> Result<Vec<(u32, u32)>> {
        let residents = coord.residents();
        controller.apply_boundary(BoundarySnapshot {
            epoch: coord.global_epoch().0, pinned: false, in_flight: coord.staging().active_count(),
            ready_to_commit: coord.ready_commit_count(), current_residents: Some(&residents),
        })?;
        let before = coord.pull_client().unwrap().request_count();
        let behind = if decode { Behind::Decode } else { Behind::Pause };
        coord.tick_inner(now, used, |_| Ok(true), Doing { commit: true, share: true, behind, order: Order::by(controller) })?;
        let pulls = coord.pull_client().unwrap().inner.borrow();
        Ok(pulls.request_log[before..].iter().map(|(key, _)| (key.layer, key.expert)).collect())
    }

    fn end(coord: &mut Coordinator, expert: ExpertKey, state: State) {
        let ticket = coord.pull_client().unwrap().inner.borrow().tickets.iter().rfind(|ticket| ticket.key == expert).unwrap().ticket;
        coord.pull_client().unwrap().set_state(ticket, state);
    }

    /// One expert's transfer fails: it waits 5 s, in decode as in idle, and the other moves go on.
    #[test]
    fn a_failed_move_waits_and_the_others_go_on() -> Result<()> {
        for decode in [true, false] {
            // With one spare slot per layer its experts 0 to 2 are on the card.
            let (mut coord, mut controller) = start(1, 4, &[(3, &[0, 1, 5]), (4, &[0, 5, 6])])?;
            assert_eq!(boundary(&mut coord, &mut controller, MS, decode, None)?, [(3, 5), (4, 5)], "one per pool");
            end(&mut coord, ExpertKey { layer: 3, expert: 5 }, State::Failed(Failure::Link));
            end(&mut coord, ExpertKey { layer: 4, expert: 5 }, State::Complete);
            assert_eq!(boundary(&mut coord, &mut controller, S, decode, None)?, [], "the other layer's slot is in use");
            for ready in coord.repack_mut().ready.values_mut() { *ready = Ok(true); }
            assert_eq!(boundary(&mut coord, &mut controller, S + MS, decode, None)?, [(4, 6)], "the other layer goes on");
            end(&mut coord, ExpertKey { layer: 4, expert: 6 }, State::Complete);
            for now in [2 * S, 3 * S, 6 * S - 1] {
                assert_eq!(boundary(&mut coord, &mut controller, now, decode, None)?, [], "{now}");
                for ready in coord.repack_mut().ready.values_mut() { *ready = Ok(true); }
            }
            assert_eq!(coord.order_again(6 * S - 1, Order::by(&controller)), Some(REPACK_LOOK));
            assert_eq!(boundary(&mut coord, &mut controller, 6 * S, decode, None)?, [(3, 5)]);
            assert_eq!(coord.master().layer(4).unwrap().resident_experts(), [0, 5, 6]);
        }
        Ok(())
    }

    /// A measurement paces the orders: an idle server comes back when the next one is allowed, though nothing rings then.
    #[test]
    fn a_paced_goal_goes_on_when_the_pace_allows() -> Result<()> {
        let (mut coord, mut controller) = start(1, 4, &[(3, &[0, 1, 5]), (4, &[0, 1, 5])])?;
        coord.set_controls(trace::Controls::parse("run 1").unwrap());
        assert_eq!(boundary(&mut coord, &mut controller, S, false, None)?, [(3, 5)]);
        end(&mut coord, ExpertKey { layer: 3, expert: 5 }, State::Complete);
        assert_eq!(boundary(&mut coord, &mut controller, S + MS, false, None)?, []);
        for ready in coord.repack_mut().ready.values_mut() { *ready = Ok(true); }
        assert_eq!(boundary(&mut coord, &mut controller, S + 2 * MS, false, None)?, []);
        assert_eq!((coord.staging().active_count(), coord.master().retiring_count()), (0, 0), "nothing else is left to wait for");
        assert_eq!(coord.order_again(S + 2 * MS, Order::by(&controller)), Some(Duration::from_millis(998)));
        assert_eq!(boundary(&mut coord, &mut controller, 2 * S, false, None)?, [(4, 5)]);
        Ok(())
    }

    /// A layer with many moves takes one slot for each of its free places and leaves the others to the other layers.
    #[test]
    fn many_moves_of_one_layer_leave_slots_for_the_others() -> Result<()> {
        let (mut coord, mut controller) = start(1, 2, &[(3, &[5, 6, 7]), (4, &[0, 1, 7])])?;
        assert_eq!(boundary(&mut coord, &mut controller, MS, false, None)?, [(3, 5), (4, 7)]);
        Ok(())
    }

    /// Moves are chosen from the map as it will be: the second slot of a pool gets the other move, though by now it is the more wanted one
    /// and would be paired with the expert that is leaving already.
    #[test]
    fn a_move_under_way_is_neither_ordered_again_nor_in_the_way() -> Result<()> {
        // With two spare slots per layer its experts 0 and 1 are on the card.
        let (mut coord, mut controller) = start(2, 4, &[(3, &[5, 6]), (4, &[0, 1])])?;
        assert_eq!(boundary(&mut coord, &mut controller, MS, true, None)?, [(3, 5)]);
        let used = RouteDeltaBatch { layers: vec![(3, 9, vec![(6, 9)])], ..Default::default() };
        assert_eq!(boundary(&mut coord, &mut controller, S, true, Some(&used))?, [(3, 6)]);
        assert_eq!(boundary(&mut coord, &mut controller, 2 * S, true, None)?, []);
        Ok(())
    }
}

/// A server without a request, until nothing wakes it any more.
fn rest(rig: &mut Rig<'_>) -> Result<()> {
    for _ in 0..20 {
        rig.idle()?;
        if !rung(rig) { return Ok(()); }
    }
    anyhow::bail!("the ring keeps the server awake: {:?}", rig.control.status())
}

/// Whether somebody has rung since the last look.
pub(super) fn rung(rig: &Rig<'_>) -> bool {
    let (wake, runtime) = (rig.driver.wake(), tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap());
    runtime.block_on(async { tokio::time::timeout(Duration::ZERO, wake.notified()).await.is_ok() })
}

/// A goal that the map has already, until a swap under way takes it away: an idle server comes back for the move, though nothing else rings.
#[test]
fn an_idle_server_goes_back_to_a_goal_that_a_swap_left() -> Result<()> {
    with_rig(1, false, |rig, _| {
        rig.order(3)?;
        rig.control.set_goal(rig.goal(0, true), Mode::Locked)?;
        rig.transfers_end();
        assert!(rung(rig));
        rest(rig)?;
        let (status, t) = (rig.control.status(), rig.driver.telemetry());
        assert_eq!((status.reported_mode, t.swaps_requested, rig.see()?.residents), (ReportedMode::Locked, 2, vec![0]));
        Ok(())
    })
}

/// The same controller through the admin routes (#1800).
mod steered;
