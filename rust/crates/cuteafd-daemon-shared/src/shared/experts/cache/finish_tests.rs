use super::*;

const US: u64 = 1_000;

fn wave(card_experts: usize, spark_experts: usize) -> DecodeWave {
    DecodeWave { layer: 3, rows: 8, card_experts, spark_experts, cards: 1 }
}

/// From a look to the question for the replies in the same pass.
const POLL: u64 = 100;

/// A worker whose passes start at the given times, for a card that is done at `card` and replies that are there at
/// `replied`, both counted from the start of the wave at 1 ms.
fn play(wave: DecodeWave, card: u64, replied: u64, passes: impl IntoIterator<Item = u64>) -> Vec<Finished> {
    play_slow(wave, card, replied, 0, passes)
}

/// The same with a worker that is off its core for `slow` around the publication of the landing.
fn play_slow(wave: DecodeWave, card: u64, replied: u64, slow: u64, passes: impl IntoIterator<Item = u64>) -> Vec<Finished> {
    let (start, mut clock) = (1_000 * US, FinishClock::default());
    clock.posted(wave, 0, 7, start);
    let mut waiting = true;
    for at in passes {
        clock.look_at(|| start + at, |slot, sequence, cards| {
            assert_eq!((slot, sequence, cards), (0, 7, 1));
            at >= card
        });
        if waiting && at + POLL >= replied {
            clock.landed_at(7, start + at + POLL, start + at + POLL + slow);
            waiting = false;
        } else if waiting {
            clock.unanswered(7);
        }
    }
    clock.ready
}

fn told(closed: &[Finished]) -> (Finish, Told) {
    let [closed] = closed else { panic!("one observation per wave: {closed:?}") };
    assert_eq!((closed.sequence, closed.wave.layer, closed.wave.rows), (7, 3, 8));
    (closed.wave.finish, closed.told)
}

fn both(card_us: u64, landed_us: u64) -> Finish {
    Finish::Both { card_ns: card_us * US, spark_ns: landed_us * US + POLL }
}

#[test]
fn either_side_can_be_last_and_both_times_count_from_the_start() {
    let every_us = || (0..2_000).map(|at| at * US);
    assert_eq!(told(&play(wave(5, 9), 300 * US, 700 * US, every_us())), (both(300, 700), Told::Measured));
    assert_eq!(told(&play(wave(5, 9), 700 * US, 300 * US, every_us())), (both(700, 300), Told::Measured));
}

/// The worker comes late or is off its core. What it knows of the order it says, with too small a distance.
#[test]
fn a_certain_order_is_told_even_when_the_worker_came_late() {
    // (card, replies, passes, what is told)
    let cases: [(u64, u64, &[u64], _); 7] = [
        (0, 90, &[40, 60, 90], (both(40, 90), Told::Bounded)), // done before the wave was posted
        (120, 700, &[10, 600, 650, 700], (both(600, 700), Told::Bounded)), // paused, then the replies are still out
        (700, 600, &[100, 600, 630, 4_000], (both(630, 600), Told::Bounded)), // card last, asleep over its word
        (700, 600, &[100, 600, 690, 710], (both(710, 600), Told::Measured)),
        (400, 600, &[100, 200, 17_000, 17_001], (Finish::Missing, Told::Unordered)),
        (400, 600, &[17_000, 17_001], (Finish::Missing, Told::Unordered)), // paused right after the post
        (17_010, 600, &[100, 17_000, 34_000], (Finish::Missing, Told::Unordered)), // no look between landing and word
    ];
    for (card, replied, passes, expected) in cases {
        let seen = told(&play(wave(5, 9), card * US, replied * US, passes.iter().map(|at| at * US)));
        assert_eq!(seen, expected, "card {card}, replies {replied}, passes {passes:?}");
    }
}

/// The card can see the landing before the worker reads the clock again.
#[test]
fn a_slow_publication_never_lengthens_the_sparks_part_or_turns_the_order() {
    let passes = |slow: u64| (0..=700).chain(701 + slow..6_000 + slow).map(|at| at * US);
    let play = |card: u64, slow: u64| told(&play_slow(wave(5, 9), card * US, 700 * US, slow * US, passes(slow)));
    // The card's word was seen before: Sparks last, at the latest known moment before the landing.
    assert_eq!(play(300, 10), (both(300, 700), Told::Measured));
    assert_eq!(play(300, 900), (both(300, 700), Told::Bounded));
    // The card finished during the publication, before or after the landing.
    assert_eq!(play(750, 100), (Finish::Both { card_ns: 800 * US + POLL, spark_ns: 800 * US + POLL }, Told::Tied));
    assert_eq!(play(750, 900), (Finish::Missing, Told::Unordered));
    // The card was still out after it: card last, counted from the end of the publication.
    assert_eq!(play(2_000, 900), (both(1_999, 1_600), Told::Bounded));
    assert_eq!(play(5_000, 900), (both(5_000, 1_600), Told::Measured));
}

#[test]
fn what_is_too_close_to_tell_apart_gets_equal_times() {
    for (card, replied, landed) in [(601, 600, 604), (600, 601, 604), (599, 598, 598)] {
        let seen = told(&play(wave(5, 9), card * US, replied * US, [100 * US, 598 * US, 604 * US]));
        assert_eq!(seen, (Finish::Both { card_ns: landed * US + POLL, spark_ns: landed * US + POLL }, Told::Tied), "{card} {replied}");
    }
}

#[test]
fn a_wave_without_a_spark_route_never_takes_its_landing_for_a_time() {
    for landed in [31 * US, 900 * US] {
        let seen = told(&play(wave(5, 0), 200 * US, landed, (0..2_000).map(|at| at * US)));
        assert_eq!(seen, (Finish::NoSparkRoute { card_ns: 200 * US }, Told::Measured));
    }
    let slept = told(&play(wave(5, 0), 200 * US, 31 * US, [31 * US, 61 * US, 900 * US]));
    assert_eq!(slept, (Finish::Missing, Told::Lost));
}

#[test]
fn a_word_that_never_comes_ends_as_missing_and_overdue() {
    let looks = (0..).map(|at| at * 10 * US).take_while(|at| *at < 100 + 100 * US + LATEST_NS + 20 * US);
    let closed = play(wave(5, 9), u64::MAX, 100 * US, looks);
    assert_eq!(told(&closed), (Finish::Missing, Told::Overdue));

    let mut clock = FinishClock::default();
    clock.posted(wave(5, 9), 1, 6, 0);
    clock.posted(wave(5, 9), 0, 7, 0);
    clock.posted(wave(5, 9), 1, 8, 10);
    let closed: Vec<_> = clock.ready.drain(..).map(|closed| (closed.sequence, closed.wave.finish, closed.told)).collect();
    assert_eq!(closed, [(6, Finish::Missing, Told::Lost)], "the slot has a new wave; the other slot keeps its own");
    assert_eq!((clock.linger(), clock.nap()), (LINGER, Some(LOOK_EVERY)));
    clock.stop();
    assert_eq!(clock.ready.iter().map(|closed| (closed.sequence, closed.wave.finish)).collect::<Vec<_>>(),
        [(7, Finish::Missing), (8, Finish::Missing)]);
    assert_eq!((clock.linger(), clock.nap()), (Duration::ZERO, None), "nothing is left to look for");
}

/// A lost time must not depend on which side was last (at 1 request the card is last in almost every last layer), and
/// what is told is never on the wrong side, whenever the worker is off its core.
#[test]
fn neither_side_loses_its_waves_more_often() {
    let replied = 400 * US;
    for (busy, wake, pause) in [(true, 0, 0), (false, 0, 0), (false, 15 * US, 0), (true, 0, 90 * US), (true, 0, 300 * US)] {
        let (mut lost, mut all) = ([0u32; 2], 0);
        for card in (100..700).step_by(3).map(|at| at * US + 500) {
            for paused in (0..=if pause > 0 { 900 } else { 0 }).step_by(30).map(|at| at * US) {
                let (mut now, mut to_come) = (0, pause);
                // Every microsecond while a wave is out or another one is queued, else with sleeps after a while.
                let passes = std::iter::from_fn(|| {
                    let napping = !busy && now > replied + LINGER.as_nanos() as u64;
                    now += if napping { LOOK_EVERY.as_nanos() as u64 + wake } else { US };
                    if now >= paused { now += std::mem::take(&mut to_come); }
                    (now < 2_000 * US).then_some(now)
                });
                all += 1;
                match told(&play(wave(5, 9), card, replied, passes)) {
                    (Finish::Both { card_ns, spark_ns }, told) if card_ns != spark_ns => {
                        assert_eq!(card_ns > spark_ns, card > replied, "{told:?}");
                        let distance = card_ns.abs_diff(spark_ns);
                        assert!(told != Told::Bounded || distance <= card.abs_diff(replied) + pause + 2 * US);
                    }
                    (Finish::Both { .. }, told) => assert_eq!(told, Told::Tied),
                    (finish, told) => {
                        assert_eq!((finish, told), (Finish::Missing, Told::Unordered));
                        lost[usize::from(card > replied)] += 1;
                    }
                }
            }
        }
        let [sparks, card] = lost;
        assert!(pause > 0 || lost == [0, 0], "busy {busy}, wake {wake}: lost {lost:?}");
        assert!(sparks.abs_diff(card) * 50 <= all, "pause {pause}: lost {lost:?} of {all}");
    }
}

#[test]
fn the_stats_count_every_case_and_stay_as_they_were_without_finish_times() {
    let stats = super::super::route_observer::CacheStats::new();
    stats.record(2, &[0b01], false);
    assert!(stats.snapshot().get("finish").is_none(), "`static`");
    let closed = |finish, told| Finished { now_ns: 1, sequence: 1, told,
        wave: Observation { layer: 0, rows: 1, card_experts: 1, spark_experts: 1, finish } };
    for (finish, told) in [
        (Finish::Both { card_ns: 1, spark_ns: 2 }, Told::Measured),
        (Finish::Both { card_ns: 2, spark_ns: 1 }, Told::Bounded),
        (Finish::Both { card_ns: 1, spark_ns: 2 }, Told::Bounded),
        (Finish::Both { card_ns: 2, spark_ns: 2 }, Told::Tied),
        (Finish::NoSparkRoute { card_ns: 1 }, Told::Measured),
        (Finish::Missing, Told::Unordered),
        (Finish::Missing, Told::Overdue),
        (Finish::Missing, Told::Lost),
    ] {
        stats.finished(&closed(finish, told));
    }
    assert_eq!(stats.snapshot()["finish"], serde_json::json!({"both": 4, "sparks_last": 2, "tied": 1, "bounded": 2,
        "no_spark_route": 1, "missing": 3, "unordered": 1, "overdue": 1}));
}

/// Whoever reads the finish times too slowly loses some; the worker goes on.
#[test]
fn a_full_reader_loses_times_and_blocks_nobody() {
    let observer = super::super::WaveRouteObserver::new(vec![4], 8).unwrap();
    let closed = |sequence| Finished { now_ns: u64::from(sequence), sequence, told: Told::Lost,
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
