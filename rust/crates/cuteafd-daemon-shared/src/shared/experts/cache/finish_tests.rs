use super::*;
use std::cell::Cell;

const US: u64 = 1_000;

fn wave(card_experts: usize, spark_experts: usize) -> DecodeWave {
    DecodeWave { layer: 3, rows: 8, card_experts, spark_experts, cards: 1 }
}

/// A worker that looks at the given times, for a card that is done at `card` and a landing at `landed`, both counted
/// from the start of the wave at 1 ms.
fn play(wave: DecodeWave, card: u64, landed: u64, looks: impl IntoIterator<Item = u64>) -> Vec<Finished> {
    let (start, mut clock) = (1_000 * US, FinishClock::default());
    clock.posted(wave, 0, 7, start);
    let mut waiting = true;
    for at in looks {
        if waiting && at >= landed {
            clock.landed_at(7, start + at);
            waiting = false;
        }
        clock.look_at(|| start + at, |slot, sequence, cards| {
            assert_eq!((slot, sequence, cards), (0, 7, 1));
            at >= card
        });
    }
    clock.ready
}

fn finish(closed: &[Finished]) -> Finish {
    let [closed] = closed else { panic!("one observation per wave: {closed:?}") };
    assert_eq!((closed.sequence, closed.wave.layer, closed.wave.rows), (7, 3, 8));
    closed.wave.finish
}

#[test]
fn either_side_can_be_last_and_both_times_count_from_the_start() {
    let every_us = || (0..2_000).map(|at| at * US);
    let seen = finish(&play(wave(5, 9), 300 * US, 700 * US, every_us()));
    assert_eq!(seen, Finish::Both { card_ns: 300 * US, spark_ns: 700 * US });
    let seen = finish(&play(wave(5, 9), 700 * US, 300 * US, every_us()));
    assert_eq!(seen, Finish::Both { card_ns: 700 * US, spark_ns: 300 * US });
}

/// The two ways in which stamps were read late in #1648: the worker was off its core while both happened, and it
/// slept through the card's finish because nothing was queued.
#[test]
fn a_time_the_worker_slept_through_is_missing() {
    let stalled = [100 * US, 200 * US, 17_000 * US, 17_001 * US];
    assert_eq!(finish(&play(wave(5, 9), 400 * US, 600 * US, stalled)), Finish::Missing, "the order is unknown");
    let short_stall = [100 * US, 598 * US, 604 * US];
    assert_eq!(finish(&play(wave(5, 9), 601 * US, 600 * US, short_stall)), Finish::Missing, "even in a short gap");
    let blocked = [100 * US, 600 * US, 630 * US, 4_000 * US];
    assert_eq!(finish(&play(wave(5, 9), 700 * US, 600 * US, blocked)), Finish::Missing, "card last, but when?");
    let short_nap = [100 * US, 600 * US, 690 * US, 710 * US];
    assert_eq!(finish(&play(wave(5, 9), 700 * US, 600 * US, short_nap)), Finish::Both { card_ns: 710 * US, spark_ns: 600 * US });
}

#[test]
fn a_wave_without_a_spark_route_never_takes_its_landing_for_a_time() {
    for landed in [31 * US, 900 * US] {
        let seen = finish(&play(wave(5, 0), 200 * US, landed, (0..2_000).map(|at| at * US)));
        assert_eq!(seen, Finish::NoSparkRoute { card_ns: 200 * US });
    }
    let slept = finish(&play(wave(5, 0), 200 * US, 31 * US, [31 * US, 61 * US, 900 * US]));
    assert_eq!(slept, Finish::Missing);
}

#[test]
fn a_word_that_never_comes_ends_as_missing_and_overdue() {
    let looks = (0..).map(|at| at * 10 * US).take_while(|at| *at < 100 + 100 * US + LATEST_NS + 20 * US);
    let closed = play(wave(5, 9), u64::MAX, 100 * US, looks);
    assert_eq!((finish(&closed), closed[0].overdue), (Finish::Missing, true));

    let mut clock = FinishClock::default();
    clock.posted(wave(5, 9), 1, 6, 0);
    clock.posted(wave(5, 9), 0, 7, 0);
    clock.posted(wave(5, 9), 1, 8, 10);
    let closed: Vec<_> = clock.ready.drain(..).map(|closed| (closed.sequence, closed.wave.finish, closed.overdue)).collect();
    assert_eq!(closed, [(6, Finish::Missing, false)], "the slot has a new wave; the other slot keeps its own");
    clock.stop();
    assert_eq!(clock.ready.iter().map(|closed| (closed.sequence, closed.wave.finish)).collect::<Vec<_>>(),
        [(7, Finish::Missing), (8, Finish::Missing)]);
    assert_eq!(clock.nap(), None, "nothing is left to look for");
}

/// A lost time must not depend on which side was last (at 1 request the card is last in almost every last layer).
#[test]
fn neither_side_loses_its_waves_more_often() {
    for (busy, wake) in [(true, 0), (false, 0), (false, 15 * US)] {
        let mut lost = [0; 2];
        for card in (100..400).map(|at| at * US + 500) {
            let landed = 250 * US;
            let now = Cell::new(0);
            // Every microsecond while a wave is out or another one is queued, then with naps after 30 us.
            let looks = std::iter::from_fn(|| {
                let napping = !busy && now.get() > landed + 30 * US;
                now.set(now.get() + if napping { LOOK_EVERY.as_nanos() as u64 + wake } else { US });
                (now.get() < 1_000 * US).then_some(now.get())
            });
            match finish(&play(wave(5, 9), card, landed, looks)) {
                Finish::Both { card_ns, spark_ns } => assert_eq!(card_ns > spark_ns, card > landed),
                other => { assert_eq!(other, Finish::Missing); lost[usize::from(card > landed)] += 1; }
            }
        }
        assert!(lost[0] <= 2 && lost[1] <= 2, "busy {busy}, wake {wake}: lost {lost:?}");
    }
}

#[test]
fn the_stats_count_every_case_and_stay_as_they_were_without_finish_times() {
    let stats = super::super::route_observer::CacheStats::new();
    stats.record(2, &[0b01], false);
    assert!(stats.snapshot().get("finish").is_none(), "`static`");
    let closed = |finish, overdue| Finished { now_ns: 1, sequence: 1, overdue,
        wave: Observation { layer: 0, rows: 1, card_experts: 1, spark_experts: 1, finish } };
    stats.finished(&closed(Finish::Both { card_ns: 1, spark_ns: 2 }, false));
    stats.finished(&closed(Finish::Both { card_ns: 2, spark_ns: 1 }, false));
    stats.finished(&closed(Finish::NoSparkRoute { card_ns: 1 }, false));
    stats.finished(&closed(Finish::Missing, false));
    stats.finished(&closed(Finish::Missing, true));
    assert_eq!(stats.snapshot()["finish"],
        serde_json::json!({"both": 2, "sparks_last": 1, "no_spark_route": 1, "missing": 2, "overdue": 1}));
}

/// Whoever reads the finish times too slowly loses some; the worker goes on.
#[test]
fn a_full_reader_loses_times_and_blocks_nobody() {
    let observer = super::super::WaveRouteObserver::new(vec![4], 8).unwrap();
    let closed = |sequence| Finished { now_ns: u64::from(sequence), sequence, overdue: false,
        wave: Observation { layer: 0, rows: 1, card_experts: 1, spark_experts: 0, finish: Finish::Missing } };
    observer.finished(&closed(1));
    let finishes = observer.finish_times(2).unwrap();
    for sequence in 2..=5 { observer.finished(&closed(sequence)); }
    assert_eq!(finishes.try_iter().map(|(now_ns, _)| now_ns).collect::<Vec<_>>(), [2, 3]);
    drop(finishes);
    observer.finished(&closed(6));

    assert!(super::super::WaveRouteObserver::new(vec![4], 8).unwrap().with_cards(3).is_err());
    let observer = super::super::WaveRouteObserver::new(vec![4, 6], 8).unwrap().with_cards(2).unwrap();
    let route = |expert_id| cuteafd_transport::ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 0.5 };
    // Experts 2 and 7 are on the card, 5 is not.
    let seen = observer.record_masked_wave(6, 2, &[route(2), route(5), route(2), route(7)], &[0b10, 0b00]);
    assert_eq!(seen, Some(DecodeWave { layer: 1, rows: 2, card_experts: 2, spark_experts: 1, cards: 2 }));
    assert_eq!(observer.record_masked_wave(5, 2, &[route(2), route(5)], &[0b10]), None, "not balanced");
}
