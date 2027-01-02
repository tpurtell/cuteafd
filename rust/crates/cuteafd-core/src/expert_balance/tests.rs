use super::machine::{routes, run, set_share, used_in, Outcome, Phase, Run, Sharing, Step, PORT_NS};
use super::*;
use std::sync::OnceLock;

const MS: u64 = SECOND_NS / 1000;
const ALL: [u64; 1] = [u64::MAX];

fn set(experts: impl IntoIterator<Item = usize>) -> Vec<u64> {
    let mut set = vec![0];
    experts.into_iter().for_each(|expert| set[0] |= 1 << expert);
    set
}

// ---- Share, one layer of 64 experts. Residents are 0..32, their use falls with the number.

struct Bench {
    share: Share,
    window: UseWindow,
    resident: Vec<u64>,
    on_sparks: Vec<u64>,
    now: u64,
}

impl Bench {
    fn new() -> Self {
        let mut window = UseWindow::new(1, 64);
        window.observe(0, 1, &(0..32).map(|e| (e, 40 - e as u64)).collect::<Vec<_>>());
        let mut bench =
            Self { share: Share::new(1, 64), window, resident: set(0..32), on_sparks: ALL.to_vec(), now: SECOND_NS };
        bench.step(8);
        bench
    }

    fn step(&mut self, requests: usize) -> bool {
        let placement = [Placement { resident: &self.resident, on_sparks: &self.on_sparks }];
        !self.share.step(self.now, requests, &placement, used_in(&self.window)).is_empty()
    }

    fn set_share(&mut self, want: f64) {
        let placement = [Placement { resident: &self.resident, on_sparks: &self.on_sparks }];
        set_share(&mut self.share, want, &self.window, &placement);
    }

    fn observe(&mut self, count: usize, card_us: u64, spark_us: Option<u64>) {
        let card_ns = card_us * 1000;
        let finish =
            spark_us.map_or(Finish::NoSparkRoute { card_ns }, |us| Finish::Both { card_ns, spark_ns: us * 1000 });
        let spark_experts = if spark_us.is_some() { 10 } else { 0 };
        for _ in 0..count {
            self.share.observe(self.now, &Observation { layer: 0, rows: 8, card_experts: 20, spark_experts, finish });
        }
    }

    /// Lets the next decision fall due and takes it.
    fn decide(&mut self) -> bool {
        self.now += 600 * MS;
        self.step(8)
    }

    /// Waves of known cost: `card` and `sparks` us per expert, on top of 100 and 50.
    fn learn(&mut self, card: u64, sparks: u64) {
        for wave in 0..60 {
            let (card_experts, spark_experts) = (10 + wave % 7, 5 + wave % 5);
            let finish = Finish::Both {
                card_ns: (100 + card * card_experts as u64) * 1000,
                spark_ns: (50 + sparks * spark_experts as u64) * 1000,
            };
            self.share.observe(self.now, &Observation { layer: 0, rows: 8, card_experts, spark_experts, finish });
        }
        self.share.layers[0].waves.clear();
    }

    fn on_card(&self) -> Vec<u64> {
        let placement = Placement { resident: &self.resident, on_sparks: &self.on_sparks };
        self.share.decode_on_card(0, &placement)
    }
}

#[test]
fn share_starts_with_every_resident_and_moves_the_most_used_away_first() {
    let mut bench = Bench::new();
    assert_eq!(bench.on_card(), bench.resident);
    assert!(!bench.decide(), "nothing measured yet");
    bench.observe(20, 200, Some(150));
    assert!(bench.decide(), "the card is always last");
    let sent = bench.resident[0] & !bench.on_card()[0];
    assert!(sent != 0 && sent != bench.resident[0]);
    assert_eq!(sent & (sent + 1), 0, "a run of the most used, from expert 0 on: {sent:b}");
}

#[test]
fn share_diagnostics_distinguish_sparse_windows_from_sparks_finishing_last() {
    let mut bench = Bench::new();
    assert!(bench.share.diagnostics().is_none());
    bench.share.enable_diagnostics();
    bench.observe(7, 100, Some(150));
    assert!(!bench.decide());
    let stats = &bench.share.diagnostics().unwrap()[0];
    assert_eq!((stats.valid, stats.peak_window, stats.too_few), (7, 7, 1));
    assert_eq!(stats.min_slack_us, None);
    bench.observe(1, 100, Some(150));
    assert!(!bench.decide());
    let stats = &bench.share.diagnostics().unwrap()[0];
    assert_eq!((stats.valid, stats.decisions, stats.positive_slack_at_full_share), (8, 1, 1));
    assert_eq!(stats.last_kept_use, Some(1.0));
    assert_eq!(stats.min_slack_us, Some(50.0));
    bench.observe(2, 100, None);
    assert!(!bench.step(1));
    let stats = &bench.share.diagnostics().unwrap()[0];
    assert_eq!((stats.no_spark_route, stats.cleared_on_group_change), (2, 2));
}

#[test]
fn share_aims_at_the_ratio_of_measured_costs() {
    for (card, sparks, target) in [(2, 6, 0.25), (3, 3, 0.5), (9, 3, 0.5), (1, 200, 0.02)] {
        let mut bench = Bench::new();
        bench.decide();
        assert_eq!(bench.share.target, 0.3, "unknown costs");
        bench.learn(card, sparks);
        bench.decide();
        assert!((bench.share.target - target).abs() < 1e-6, "{card} {sparks}: {}", bench.share.target);
    }
}

#[test]
fn cost_separates_rows_from_experts() {
    let mut cost = share::Cost::default();
    for wave in 0..200u32 {
        let (rows, extra) = (f64::from(1 + wave % 16), f64::from(wave % 5));
        let experts = 3.0 * rows + extra;
        cost.add(experts, rows, 40.0 + 7.0 * experts + 2.0 * rows);
    }
    let (per_expert, per_row) = cost.slopes().unwrap();
    assert!((per_expert - 7.0).abs() < 1e-6 && (per_row - 2.0).abs() < 1e-6, "{per_expert} {per_row}");
    assert!((cost.trip_us(4.0).unwrap() - 55.0).abs() < 1e-6);
}

#[test]
fn share_moves_only_from_two_standard_errors_on() {
    // Target 0.3, 20 waves: two standard errors are 0.205.
    for (late, moves) in [(4, false), (1, true), (10, false), (11, true)] {
        let mut bench = Bench::new();
        bench.set_share(0.5);
        bench.observe(late, 200, Some(260));
        bench.observe(20 - late, 200, Some(140));
        assert_eq!(bench.decide(), moves, "{late} late of 20");
    }
}

#[test]
fn share_needs_eight_waves_none_older_than_ten_seconds() {
    for (count, age_ms, moves) in [(7, 600, false), (8, 600, true), (30, 9_900, true), (30, 10_100, false)] {
        let mut bench = Bench::new();
        bench.set_share(0.5);
        bench.observe(count, 200, Some(300));
        bench.now += age_ms * MS;
        assert_eq!(bench.step(8), moves, "{count} waves, {age_ms} ms old");
    }
}

#[test]
fn share_starts_a_trip_only_if_it_would_end_before_the_card() {
    let mut bench = Bench::new();
    bench.observe(30, 200, None);
    assert!(!bench.decide(), "length of a trip unknown");
    bench.learn(2, 6); // A trip of one expert takes 56 us.
    bench.observe(30, 50, None);
    assert!(!bench.decide(), "the trip would end last");
    bench.share.layers[0].waves.clear();
    bench.observe(30, 200, None);
    assert!(bench.decide(), "the trip would end first");
}

/// The part of the residents' use that the card keeps.
fn kept_use(bench: &Bench) -> f64 {
    let uses = &bench.window.layers[0].uses;
    let sum = |set: &[u64]| members(set).map(|expert| uses[expert]).sum::<f64>();
    sum(&bench.on_card()) / sum(&bench.resident)
}

/// Waves of 8 rows in which the Sparks are last.
fn sparks_last(bench: &mut Bench, count: usize, card_experts: usize, card_us: u64, spark_us: u64) {
    let finish = Finish::Both { card_ns: card_us * 1000, spark_ns: spark_us * 1000 };
    for _ in 0..count {
        bench.share.observe(bench.now, &Observation { layer: 0, rows: 8, card_experts, spark_experts: 10, finish });
    }
}

#[test]
fn a_layer_that_hardly_uses_the_card_keeps_every_resident_while_the_sparks_are_last() {
    // Seen on Ling-3.3 (#1791): a fifth of an expert per wave on the card, 33 us there and 120 on the Sparks. The share
    // fell to 0.23 and stayed there.
    let mut bench = Bench::new();
    for _ in 0..20 {
        sparks_last(&mut bench, 20, 0, 33, 120);
        assert!(!bench.decide());
        assert_eq!((bench.on_card(), bench.share.kept()), (bench.resident.clone(), 1.0));
    }
    // With residents already sent away it comes back from where it is.
    bench.set_share(0.5);
    let most = bench.window.layers[0].uses[0] / bench.window.layers[0].uses.iter().sum::<f64>();
    let mut steps = 0;
    while bench.share.kept() < 1.0 {
        let before = kept_use(&bench);
        sparks_last(&mut bench, 20, 0, 33, 120);
        bench.decide();
        assert!(kept_use(&bench) > before - most, "{before} then {}", kept_use(&bench));
        steps += 1;
        assert!(steps <= 4, "2 s: {}", kept_use(&bench));
    }
    assert_eq!(bench.on_card(), bench.resident);
}

#[test]
fn share_never_falls_by_more_than_an_expert_while_the_sparks_are_last() {
    let mut rng = machine::Rng(1791);
    let (mut moved, mut whole) = (0, 0);
    for _ in 0..2000 {
        let mut bench = Bench::new();
        bench.set_share(rng.unit());
        let most = bench.window.layers[0].uses[0] / bench.window.layers[0].uses.iter().sum::<f64>();
        for _ in 0..3 {
            let (before, set) = (kept_use(&bench), bench.on_card());
            let (card_experts, card_us) = (rng.below(30), 20 + rng.below(400) as u64);
            sparks_last(&mut bench, 30, card_experts, card_us, card_us + 1 + rng.below(600) as u64);
            let changed = bench.decide();
            let after = kept_use(&bench);
            assert!(after > before - most, "{before} then {after}, {card_experts} experts on the card");
            assert_eq!(changed, set != bench.on_card());
            if set == bench.resident {
                assert_eq!((bench.on_card(), bench.share.kept()), (bench.resident.clone(), 1.0), "nothing was missing");
                whole += 1;
            }
            moved += usize::from(changed);
        }
    }
    assert!(moved > 1000 && whole > 1000, "{moved} {whole}");
}

#[test]
fn share_is_whole_again_once_nothing_that_is_used_is_missing() {
    let mut bench = Bench::new();
    bench.set_share(0.9);
    let sent = bench.resident[0] & !bench.on_card()[0];
    assert!(sent != 0 && bench.share.kept() == 0.9);
    // What was sent is no longer used.
    members(&[sent]).for_each(|expert| bench.window.layers[0].uses[expert] = 0.0);
    sparks_last(&mut bench, 20, 20, 100, 200);
    assert!(bench.decide());
    assert_eq!((bench.on_card(), bench.share.kept()), (bench.resident.clone(), 1.0));
    sparks_last(&mut bench, 20, 20, 100, 200);
    assert!(!bench.decide(), "no change without one");
}

#[test]
fn a_layer_whose_residents_were_never_used_stays_whole_while_the_sparks_are_last() {
    let mut bench = Bench::new();
    bench.window.layers[0].uses.fill(0.0);
    sparks_last(&mut bench, 20, 0, 33, 120);
    assert!(!bench.decide());
    assert_eq!((bench.on_card(), bench.share.kept()), (bench.resident.clone(), 1.0));
}

/// A check starts the rule with part of the residents on the card. It knows that, and decides on from there.
#[test]
fn share_that_starts_smaller_takes_back_or_gives_away() {
    // Expert 1 lies on no Spark.
    for (card_us, spark_us) in [(50, 400), (400, 50)] {
        let mut bench = Bench::new();
        (bench.share, bench.on_sparks) = (Share::new(1, 64), vec![!0b10]);
        let placement = Placement { resident: &bench.resident, on_sparks: &bench.on_sparks };
        let mut uses = Vec::new();
        used_in(&bench.window)(0, &mut uses);
        bench.share.start_with(0, |word| word & 0x5555_5555_5555_5555, &placement, &uses);
        let start = set((0..32).step_by(2).chain([1]));
        assert_eq!(bench.share.decode_on_card(0, &placement), start);
        let used = |of: &[u64]| members(of).map(|expert| uses[expert]).sum::<f64>();
        assert!((bench.share.kept() - used(&start) / used(&bench.resident)).abs() < 1e-9, "{}", bench.share.kept());

        assert!(!bench.step(8), "the first step leaves it as it began");
        bench.observe(20, card_us, Some(spark_us));
        assert!(bench.decide());
        let (now, began) = (used(&bench.on_card()), used(&start));
        assert!(if card_us < spark_us { now > began } else { now < began }, "{card_us} and {spark_us} us: {began} to {now}");
    }
}

/// Waves that need no Spark say nothing about the length of a trip, and a few that do are not enough.
#[test]
fn trip_is_known_from_waves_with_the_sparks() {
    let mut bench = Bench::new();
    bench.observe(200, 100, None);
    assert!(!bench.share.trip_known());
    bench.observe(10, 100, Some(50));
    assert!(!bench.share.trip_known());
    bench.learn(6, 17);
    assert!(bench.share.trip_known());
}

#[test]
fn share_is_remembered_per_group_of_request_counts() {
    let mut bench = Bench::new();
    bench.observe(20, 200, Some(150));
    assert!(bench.decide());
    let found = bench.on_card();
    assert!(bench.step(1), "a load not seen before starts with all");
    assert_eq!(bench.on_card(), bench.resident);
    assert!(bench.step(5), "5 to 8 requests are one group");
    assert_eq!(bench.on_card(), found);
    assert!(!bench.step(7));
    assert!(bench.step(9));
    // Waves of the old load say nothing about the new one.
    bench.observe(20, 200, Some(150));
    bench.step(1);
    bench.now += 600 * MS;
    assert!(!bench.step(1));
}

#[test]
fn a_remembered_set_without_the_experts_that_left_is_no_change() {
    let mut bench = Bench::new();
    bench.set_share(0.5);
    assert!(bench.step(1), "another load, every resident on the card");
    // What the Sparks computed before is swapped out in the meantime.
    bench.share.step(bench.now, 8, &[Placement { resident: &bench.resident, on_sparks: &bench.on_sparks }], |_, _| ());
    let kept = bench.on_card();
    assert_ne!(kept, bench.resident);
    bench.step(1);
    bench.resident = kept;
    assert!(!bench.step(8), "the card computes the same as before");
    assert_eq!(bench.on_card(), bench.resident);
}

#[test]
fn share_without_finish_times_returns_to_all_after_ten_running_seconds() {
    let mut bench = Bench::new();
    bench.learn(2, 6);
    bench.set_share(0.5);
    bench.decide();
    assert!((bench.share.target - 0.25).abs() < 1e-6);
    bench.now += 3600 * SECOND_NS;
    assert!(!bench.step(8), "idle time doesn't count");
    let mut steps = 0;
    while !bench.step(8) {
        bench.now += 100 * MS;
        bench.share.observe(
            bench.now,
            &Observation { layer: 0, rows: 8, card_experts: 20, spark_experts: 10, finish: Finish::Missing },
        );
        steps += 1;
        assert!(steps < 200, "still waiting");
    }
    assert!((95..=100).contains(&steps), "{steps} steps of 100 ms");
    assert_eq!(bench.on_card(), bench.resident);
    bench.decide();
    assert_eq!(bench.share.target, 0.3, "the costs are measured afresh");
}

#[test]
fn share_leaves_layers_without_spark_experts_alone() {
    let mut bench = Bench::new();
    bench.resident = ALL.to_vec();
    bench.learn(2, 6);
    bench.observe(30, 200, None);
    assert!(!bench.decide());
    assert_eq!(bench.on_card(), ALL);
}

#[test]
fn share_never_moves_an_expert_the_sparks_do_not_hold() {
    let mut bench = Bench::new();
    bench.on_sparks = set((4..8).chain(32..64));
    for _ in 0..5 {
        bench.observe(20, 900, Some(100));
        bench.decide();
    }
    assert_eq!(bench.resident[0] & !bench.on_card()[0], set(4..8)[0], "only what both sides hold");
    bench.on_sparks = set(6..64);
    assert_eq!(bench.resident[0] & !bench.on_card()[0], set(6..8)[0], "dropped by the Sparks before the next step");
}

#[test]
fn share_starts_newcomers_on_the_card() {
    let mut bench = Bench::new();
    bench.observe(20, 200, Some(150));
    assert!(bench.decide());
    assert!(!contains(&bench.on_card(), 0));
    bench.resident = set((1..32).chain([40]));
    bench.step(8);
    assert!(contains(&bench.on_card(), 40));
    bench.resident = set(0..32);
    bench.step(8);
    assert!(contains(&bench.on_card(), 0), "back after an absence");
}

#[test]
fn an_expert_that_came_back_under_another_load_starts_on_the_card() {
    let mut bench = Bench::new();
    bench.set_share(0.5);
    let sent = bench.on_card();
    assert!(!contains(&sent, 0) && !contains(&sent, 1));
    // The Sparks compute both with 8 requests. With one, the first is swapped out and in again.
    bench.step(1);
    bench.resident = set(1..32);
    bench.step(1);
    bench.resident = set(0..32);
    bench.step(1);
    assert!(bench.step(8), "the set of 8 requests comes back");
    assert!(contains(&bench.on_card(), 0) && !contains(&bench.on_card(), 1), "without the newcomer");
}

#[test]
fn layers_take_turns_and_all_follow_the_number_of_requests_at_once() {
    const LAYERS: usize = 36;
    let mut window = UseWindow::new(LAYERS, 64);
    (0..LAYERS).for_each(|layer| window.observe(layer, 1, &(0..32).map(|e| (e, 40 - e as u64)).collect::<Vec<_>>()));
    let resident = set(0..32);
    let layers = [Placement { resident: &resident, on_sparks: &ALL }; LAYERS];
    let mut share = Share::new(LAYERS, 64);
    // The card is last by far in every wave.
    let finish = Finish::Both { card_ns: 200_000, spark_ns: 150_000 };
    let mut step = |now: u64, requests: usize, waves: usize| {
        for layer in (0..LAYERS).cycle().take(waves * LAYERS) {
            share.observe(now, &Observation { layer, rows: 8, card_experts: 20, spark_experts: 10, finish });
        }
        let changed = share.step(now, requests, &layers, used_in(&window));
        let all = |layer: &usize| share.decode_on_card(*layer, &layers[*layer]) == resident;
        (changed, (0..LAYERS).filter(all).count())
    };
    let mut turns = [0; LAYERS];
    let mut now = SECOND_NS;
    assert_eq!(step(now, 8, 10).0, (0..8).collect::<Vec<_>>(), "after a pause eight layers at most");
    for _ in 0..25 {
        now += 20 * MS;
        let (changed, _) = step(now, 8, 10);
        assert!(changed.len() <= 2, "36 turns in half a second, 20 ms a step: {changed:?}");
        changed.iter().for_each(|&layer| turns[layer] += 1);
    }
    assert_eq!(turns, [1; LAYERS], "every layer once in half a second");
    // A pause is not made up for.
    now += 5 * SECOND_NS;
    assert!(step(now, 8, 10).0.len() <= 8);
    assert!(step(now + MS, 8, 10).0.len() <= 1);
    // Another number of requests: every resident on the card, in this step. And back: the sets found before.
    now += 20 * MS;
    let (_, before) = step(now, 8, 0);
    assert!(before < LAYERS / 2, "{before}");
    let (changed, all) = step(now + MS, 1, 0);
    assert_eq!((changed.len(), all), (LAYERS - before, LAYERS));
    let (changed, all) = step(now + 2 * MS, 8, 0);
    assert_eq!((changed.len(), all), (LAYERS - before, before));
}

#[test]
fn an_observation_older_than_the_last_step_adds_no_running_time() {
    let mut bench = Bench::new();
    bench.set_share(0.5);
    // Steps every 100 ms; a wave without times, 50 ms old, comes with each.
    let start = bench.now;
    while !bench.step(8) {
        bench.now += 100 * MS;
        let wave = Observation { layer: 0, rows: 8, card_experts: 20, spark_experts: 10, finish: Finish::Missing };
        bench.share.observe(bench.now - 150 * MS, &wave);
        assert!(bench.now < start + 20 * SECOND_NS);
    }
    assert!(bench.now - start > 9 * SECOND_NS, "back to all after 10 s, not after {} ms", (bench.now - start) / MS);
}

// ---- Residency, one layer of 64 experts, residents 0..32.

fn residency(pool: impl Fn(usize) -> usize, bytes: u64) -> Residency {
    Residency::new(vec![(0..64).map(|expert| Expert { pool: pool(expert), bytes }).collect()])
}

fn plan(residency: &mut Residency, now: u64, on_sparks: &[u64]) -> Vec<(usize, usize)> {
    let resident = set(0..32);
    residency.plan(now, &[Placement { resident: &resident, on_sparks }]);
    residency.planned.iter().map(|swap| (swap.admit, swap.evict)).collect()
}

/// `waves` waves, residents used in a tenth of them, `newcomers` in each.
fn use_of(residency: &mut Residency, waves: u64, newcomers: &[usize]) {
    let counts = (1..32).map(|e| (e, waves / 10)).chain(newcomers.iter().map(|&e| (e, waves)));
    residency.observe(0, waves, &counts.collect::<Vec<_>>());
}

#[test]
fn use_fades_with_waves() {
    let mut window = UseWindow::new(1, 64);
    window.observe(0, 0, &[(3, 100)]);
    window.observe(0, 250, &[]);
    assert!((window.layers[0].uses[3] - 100.0 * (-1f64).exp()).abs() < 1e-9);
}

#[test]
fn residency_plans_every_two_seconds_and_swaps_the_most_for_the_least_used() {
    let mut residency = residency(|_| 0, 1);
    use_of(&mut residency, 60, &[40]);
    assert!(plan(&mut residency, 0, &ALL).is_empty());
    assert!(plan(&mut residency, 1_999 * MS, &ALL).is_empty());
    assert_eq!(plan(&mut residency, 2_000 * MS, &ALL)[0], (40, 0));
    residency.planned.clear();
    assert!(plan(&mut residency, 3_999 * MS, &ALL).is_empty());
    assert_eq!(plan(&mut residency, 4_000 * MS, &ALL)[0], (40, 0));
}

#[test]
fn residency_asks_for_three_measured_standard_deviations() {
    // Against an unused resident: 3 * sqrt(spread * (lead + 1)), so 10 and 37 uses are the limits.
    for (lead, spread, swaps) in [(9, 1.0, 0), (10, 1.0, 1), (10, 4.0, 0), (36, 4.0, 0), (38, 4.0, 1)] {
        let mut residency = residency(|_| 0, 1);
        residency.observe(0, 0, &[(40, lead)]);
        residency.window.layers[0].waves = 1e6;
        residency.spread = spread;
        plan(&mut residency, 0, &ALL);
        assert_eq!(plan(&mut residency, 2_000 * MS, &ALL).len(), swaps, "{lead} uses, spread {spread}");
    }
}

#[test]
fn spread_is_measured_from_rates_and_joins_short_plans() {
    let steady = |waves: &[u64]| {
        let mut residency = residency(|_| 0, 1);
        plan(&mut residency, 0, &ALL);
        for (index, &waves) in waves.iter().enumerate() {
            use_of(&mut residency, waves, &[]);
            plan(&mut residency, (index as u64 + 1) * 2 * SECOND_NS, &ALL);
        }
        residency
    };
    assert_eq!(steady(&[40, 400, 40, 400]).spread, 1.0, "unequal numbers of waves are no change in use");
    let joined = steady(&[40, 10, 8]);
    assert_eq!((joined.layers[0].waves, joined.layers[0].before.as_ref().unwrap().0), (18, 40));
    assert_eq!(steady(&[40, 10, 8, 6]).layers[0].before.as_ref().unwrap().0, 24);
    let mut changing = residency(|_| 0, 1);
    for plan_number in 0..8 {
        changing.observe(0, 50, &[(1 + plan_number % 2, 50)]);
        plan(&mut changing, plan_number as u64 * 2 * SECOND_NS, &ALL);
    }
    assert!(changing.spread > 4.0, "{}", changing.spread);
}

#[test]
fn residency_swaps_within_a_pool_and_keeps_experts_the_sparks_do_not_hold() {
    let mut residency = residency(|expert| usize::from(expert == 0 || expert == 41), 1);
    use_of(&mut residency, 200, &[40, 41, 42]);
    let on_sparks = set((0..5).chain(6..64));
    residency.observe(0, 0, &(1..32).map(|e| (e, e as u64)).collect::<Vec<_>>());
    plan(&mut residency, 0, &on_sparks);
    let mut swaps = plan(&mut residency, 2 * SECOND_NS, &on_sparks);
    swaps.sort_unstable();
    assert_eq!(swaps, [(40, 1), (41, 0), (42, 2)]);
    let on_sparks = set((3..5).chain(6..64));
    let mut swaps = plan(&mut residency, 4 * SECOND_NS, &on_sparks);
    swaps.sort_unstable();
    assert_eq!(swaps, [(40, 3), (42, 4)], "0 to 2 have no copy on the Sparks");
    let on_sparks = set((3..5).chain(6..40).chain(41..64));
    assert_eq!(plan(&mut residency, 6 * SECOND_NS, &on_sparks), [(42, 3)], "40 is nowhere, so it has no source");
}

#[test]
fn residency_does_not_plan_a_moving_expert_twice() {
    let mut residency = residency(|_| 0, 1);
    use_of(&mut residency, 200, &[40]);
    plan(&mut residency, 0, &ALL);
    assert_eq!(plan(&mut residency, 2 * SECOND_NS, &ALL), [(40, 0)]);
    assert_eq!(residency.take(2 * SECOND_NS, 2 * SECOND_NS + 1).len(), 1);
    use_of(&mut residency, 200, &[40, 41]);
    let swaps = plan(&mut residency, 4 * SECOND_NS, &ALL);
    assert_eq!(swaps.len(), 1);
    assert!(swaps[0].0 == 41 && swaps[0].1 != 0);
    residency.finished(0, 40);
    assert_eq!(plan(&mut residency, 6 * SECOND_NS, &ALL).len(), 2, "a failed transfer may be tried again");
}

#[test]
fn transfers_keep_the_pace_in_bytes_and_save_up_one_at_most() {
    // 12 MB take 10 ms.
    for (bytes, transfer) in [(12_000_000, 10 * MS), (60_000_000, 50 * MS)] {
        let mut residency = residency(|_| 0, bytes);
        use_of(&mut residency, 200, &(32..60).collect::<Vec<_>>());
        plan(&mut residency, 0, &ALL);
        let start = 100 * SECOND_NS;
        let planned = plan(&mut residency, start, &ALL).len() as u64;
        assert!(planned >= 20);
        // Visits every 3 transfers, after a long idle time.
        let mut starts = Vec::new();
        for visit in 0..4 {
            let now = start + visit * 3 * transfer;
            starts.extend(residency.take(now, now + 3 * transfer).iter().map(|swap| swap.start_ns));
        }
        assert_eq!(starts, (0..13).map(|n| start + n * transfer - transfer).collect::<Vec<_>>());
        // A pause within a plan isn't made up for either.
        let late = start + 60 * transfer;
        assert_eq!(residency.take(late, late + transfer).len(), 2);
    }
}

// ---- Against the replay the rules were found with (`two4.py` of #1648, a small input).

#[derive(serde::Deserialize)]
struct Replay {
    experts: usize,
    /// Time, rows, used experts per layer.
    steps: Vec<(u64, usize, Vec<String>)>,
    /// Step, layer, rows, experts on the card and on the Sparks, finish of the card and of the Sparks (0: no route).
    observations: Vec<(usize, usize, usize, usize, usize, u64, u64)>,
    /// Changes, each at the end of a step: residents, experts computed on the card with the wanted share, target.
    resident: Vec<(usize, usize, String)>,
    card: Vec<(usize, usize, String, f64)>,
    targets: Vec<(usize, f64)>,
    plans: Vec<ReplayPlan>,
}

#[derive(serde::Deserialize)]
struct ReplayPlan {
    step: usize,
    spread: f64,
    resident: Vec<String>,
    /// Layer, admitted, evicted, lead.
    swaps: Vec<(usize, usize, usize, f64)>,
}

#[test]
fn both_rules_decide_like_the_replay() {
    let replay: Replay = serde_json::from_str(include_str!("../../tests/fixtures/expert-balance-two4.json")).unwrap();
    let words = |hex: &String| vec![u64::from_str_radix(hex, 16).unwrap()];
    let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let layers = replay.steps[0].2.len();
    let mut residency = Residency::new(vec![vec![Expert { pool: 0, bytes: 1 }; replay.experts]; layers]);
    let mut share = Share::new(layers, replay.experts);
    let mut resident = vec![vec![0]; layers];
    let mut card = vec![(vec![0], 1.0); layers];
    let mut target = 0.3;
    residency.plan(0, &[]);
    let (mut plans, mut shares) = (replay.plans.iter().peekable(), 0);
    let (mut requests, mut decide_ns) = (0, 0);
    for (step, (now, rows, used)) in replay.steps.iter().enumerate() {
        for (layer, used) in used.iter().enumerate() {
            residency.observe(layer, 1, &members(&words(used)).map(|e| (e, 1)).collect::<Vec<_>>());
        }
        if let Some(plan) = plans.next_if(|plan| plan.step == step) {
            let before: Vec<_> = plan.resident.iter().map(words).collect();
            let placements: Vec<_> = before.iter().map(|r| Placement { resident: r, on_sparks: &ALL }).collect();
            residency.plan_ns = Some(*now);
            residency.plan(*now, &placements);
            assert!(near(residency.spread, plan.spread), "step {step}: {} {}", residency.spread, plan.spread);
            let planned: Vec<_> = residency.planned.iter().map(|s| (s.layer, s.admit, s.evict)).collect();
            assert_eq!(planned, plan.swaps.iter().map(|s| (s.0, s.1, s.2)).collect::<Vec<_>>(), "step {step}");
        }
        for (_, layer, now) in replay.resident.iter().filter(|change| change.0 == step) {
            resident[*layer] = words(now);
        }
        for (_, layer, now, want) in replay.card.iter().filter(|change| change.0 == step) {
            card[*layer] = (words(now), *want);
        }
        target = replay.targets.iter().find(|change| change.0 == step).map_or(target, |change| change.1);
        let placements: Vec<_> = resident.iter().map(|r| Placement { resident: r, on_sparks: &ALL }).collect();
        // The replay drops the waves of the old load before it takes in those that arrive with the new one.
        let new_load = *rows != std::mem::replace(&mut requests, *rows);
        // It decides on all layers at once, every half second.
        let decides = !new_load && *now >= decide_ns;
        if new_load || decides {
            decide_ns = now + SECOND_NS / 2;
        }
        (share.turn, share.turn_ns) = (0, if decides { 0 } else { u64::MAX });
        if new_load {
            shares += share.step(*now, *rows, &placements, used_in(residency.window())).len();
            // It also chooses the experts for a share it knows afresh, and not at the next turn.
            for (index, layer) in share.layers.iter_mut().enumerate() {
                layer.apply(&residency.window().layers[index].uses, &placements[index]);
            }
        }
        for &(_, layer, rows, card_experts, spark_experts, card_ns, spark_ns) in
            replay.observations.iter().filter(|wave| wave.0 == step)
        {
            let finish =
                if spark_ns == 0 { Finish::NoSparkRoute { card_ns } } else { Finish::Both { card_ns, spark_ns } };
            share.observe(*now, &Observation { layer, rows, card_experts, spark_experts, finish });
        }
        if !new_load {
            shares += share.step(*now, *rows, &placements, used_in(residency.window())).len();
        }
        assert!(near(share.target, target), "step {step}: {} {target}", share.target);
        for (layer, (card, want)) in card.iter().enumerate() {
            assert!(
                near(share.layers[layer].want, *want),
                "step {step} layer {layer}: {} {want}",
                share.layers[layer].want
            );
            assert_eq!(&share.decode_on_card(layer, &placements[layer]), card, "step {step} layer {layer}");
        }
    }
    assert!(plans.next().is_none() && shares > 20, "{shares}");
}

// ---- On recorded waves of two cards whose Sparks are last.

#[derive(serde::Deserialize)]
struct Recorded {
    /// Layer, rows, experts on the cards and on the Sparks, finish of the later card and of the Sparks (0: no route).
    waves: Vec<(usize, usize, usize, usize, u64, u64)>,
}

#[test]
fn share_stays_whole_on_two_cards_whose_sparks_are_last() {
    const LAYERS: usize = 40;
    const EXPERTS: usize = 384;
    const STEP_NS: u64 = 40 * MS;
    let recorded: Recorded =
        serde_json::from_str(include_str!("../../tests/fixtures/expert-balance-sparks-last.json")).unwrap();
    let mut waves = vec![Vec::new(); LAYERS];
    recorded.waves.iter().for_each(|wave| waves[wave.0].push(*wave));
    let (resident, held) = ([u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0, 0], [u64::MAX; EXPERTS / 64]);
    let layers = vec![Placement { resident: &resident, on_sparks: &held }; LAYERS];
    let used: Vec<f64> = (0..EXPERTS).map(|expert| 1.0 / (expert as f64 + 15.0)).collect();
    let sum = |set: &[u64]| members(set).map(|expert| used[expert]).sum::<f64>();
    let mut share = Share::new(LAYERS, EXPERTS);
    let (mut now, mut step) = (SECOND_NS, 0);
    // `part`: of the Sparks' recorded times, in percent. What the rule sends away leaves the cards' waves and comes on top of
    // the Sparks', 2 and 9 us each (assumed). Returns the sets changed.
    let mut run = |share: &mut Share, steps: usize, part: u64| {
        let mut changed = 0;
        for _ in 0..steps {
            for waves in &waves {
                let (layer, rows, card_experts, spark_experts, card_ns, spark_ns) = waves[step % waves.len()];
                let kept = sum(&share.decode_on_card(layer, &layers[layer])) / sum(&resident);
                let sent = (card_experts as f64 * (1.0 - kept)).round() as usize;
                let card_ns = card_ns.saturating_sub(2000 * sent as u64);
                let finish = match spark_ns * part / 100 + 9000 * sent as u64 {
                    0 => Finish::NoSparkRoute { card_ns },
                    spark_ns => Finish::Both { card_ns, spark_ns },
                };
                let (card_experts, spark_experts) = (card_experts - sent, spark_experts + sent);
                share.observe(now, &Observation { layer, rows, card_experts, spark_experts, finish });
            }
            (now, step) = (now + STEP_NS, step + 1);
            changed += share.step(now, 8, &layers, |_, out| out.extend(&used)).len();
        }
        changed
    };
    assert_eq!((run(&mut share, 1000, 100), share.kept()), (0, 1.0), "40 s with the recorded times");
    // The cards last for 2 s: the same waves do move the share.
    assert!(run(&mut share, 50, 30) > LAYERS && share.kept() < 0.9, "{}", share.kept());
    run(&mut share, 50, 100);
    assert_eq!(share.kept(), 1.0, "2 s after the Sparks are last again");
    assert!((0..LAYERS).all(|layer| share.decode_on_card(layer, &layers[layer]) == resident));
    assert_eq!(run(&mut share, 1000, 100), 0);
}

// ---- On the simulated machine.

const PHASES: [Phase; 6] = [
    Phase { requests: 8, topic: 1, seconds: 20.0 },
    Phase { requests: 16, topic: 1, seconds: 10.0 },
    Phase { requests: 1, topic: 1, seconds: 12.0 },
    Phase { requests: 8, topic: 1, seconds: 8.0 },
    Phase { requests: 8, topic: 2, seconds: 16.0 },
    Phase { requests: 8, topic: 1, seconds: 16.0 },
];

/// Changes of load and topic.
fn mixed_load() -> &'static [Step] {
    static STEPS: OnceLock<Vec<Step>> = OnceLock::new();
    STEPS.get_or_init(|| routes(&PHASES, 1))
}

/// 40 s with 8 requests.
fn steady_load() -> &'static [Step] {
    static STEPS: OnceLock<Vec<Step>> = OnceLock::new();
    STEPS.get_or_init(|| routes(&[Phase { requests: 8, topic: 1, seconds: 40.0 }], 2))
}

/// The last 5 s of every phase.
fn settled(of: &Outcome) -> Vec<f64> {
    let ends = PHASES.iter().scan(0.0, |end, phase| {
        *end += phase.seconds;
        Some(*end)
    });
    ends.map(|end| of.time(end - 5.0, end)).collect()
}

/// On every machine the loop is never slower than "all on the card", close to the best share found by trying
/// them all, and quiet once settled.
fn holds_on_machines_with(cards: usize) {
    for (sparks, mixer) in [1, 2, 4, 8].into_iter().flat_map(|sparks| [(sparks, true), (sparks, false)]) {
        let name = format!("{cards} cards, {sparks} Sparks, mixer {mixer}");
        let arm = |share| run(&Run::new(cards, sparks, mixer).with(share), mixed_load());
        let (all, balanced) = (arm(Sharing::All), arm(Sharing::Loop));
        let fixed = [0.9, 0.7, 0.5, 0.3, 0.1].map(|share| settled(&arm(Sharing::Fixed(share))));
        for (phase, (time, all)) in settled(&balanced).into_iter().zip(settled(&all)).enumerate() {
            let best = fixed.iter().map(|arm| arm[phase]).fold(all, f64::min);
            println!("{name}, phase {phase}: {:.3} of all, {:.3} of the best share", time / all, time / best);
            assert!(time <= 1.005 * all, "{name}, phase {phase}: {time} us, all on the card {all}");
            assert!(time <= 1.05 * best, "{name}, phase {phase}: {time} us, best share {best}");
        }
        let (time, before) = (balanced.time(0.0, 82.0), all.time(0.0, 82.0));
        println!("{name}: {:.3} of all overall, {:.1} changes/s", time / before, balanced.changes(15.0, 20.0));
        assert!(time <= 1.001 * before, "{name}: settling included");
        if sparks >= 4 {
            assert!(time < 0.96 * before, "{name}: {time} us, all on the card {before}");
        }
        let (first, second) = (balanced.on_card(10.0, 15.0), balanced.on_card(15.0, 20.0));
        assert!((first - second).abs() < 0.05, "{name}: steady load, share {first} then {second}");
        assert!(balanced.changes(15.0, 20.0) < 12.0, "{name}: a layer changes every 3 s at most");
        // The first two seconds of an entirely new topic, when its experts are still arriving.
        let (time, all) = (balanced.time(50.0, 52.0), all.time(50.0, 52.0));
        println!("{name}: {:.3} of all right after the change of topic", time / all);
        assert!(time < 1.1 * all, "{name}: {time} us right after a change of topic, all on the card {all}");
    }
}

#[test]
fn loop_holds_on_one_card() {
    holds_on_machines_with(1);
}

#[test]
fn loop_holds_on_two_cards() {
    holds_on_machines_with(2);
}

#[test]
fn loop_follows_1_16_and_1_requests_without_swinging() {
    // The second half of each stretch comes after a prompt that holds decode up for 1.5 s.
    let phases = [1, 16, 1, 16].map(|requests| Phase { requests, topic: 1, seconds: 12.0 });
    let unbroken = routes(&phases, 3);
    let steps: Vec<Step> = routes(&phases, 3)
        .into_iter()
        .map(|step| {
            let prompts = (step.at_ns + 6 * SECOND_NS) / (12 * SECOND_NS);
            Step { at_ns: step.at_ns + prompts * 3 * SECOND_NS / 2, ..step }
        })
        .collect();
    for (cards, sparks) in [(1, 2), (1, 4), (2, 4)] {
        let arm = |share| run(&Run::new(cards, sparks, true).with(share), &steps);
        let (all, balanced) = (arm(Sharing::All), arm(Sharing::Loop));
        let plain = run(&Run::new(cards, sparks, true).with(Sharing::Loop), &unbroken);
        for (index, phase) in phases.iter().enumerate() {
            let name = format!("{cards} cards, {sparks} Sparks, stretch {index}");
            let start = index as f64 * 13.5;
            // 3 s to settle, then the prompt from 6 to 7.5 s.
            let (time, before) = (balanced.time(start + 3.0, start + 13.5), all.time(start + 3.0, start + 13.5));
            println!("{name}: {:.3} of all, share {:.2}", time / before, balanced.on_card(start + 3.0, start + 13.5));
            assert!(time <= 1.003 * before, "{name}: {time} us, all on the card {before}");
            if phase.requests == 1 && sparks > 1 {
                assert!(time < 0.95 * before, "{name}: {time} us, all on the card {before}");
            }
            // The prompt changes nothing: the share is what it is without one.
            for second in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
                let at = index as f64 * 12.0 + second as f64;
                let prompts = index as f64 + f64::from(u8::from(second >= 6));
                let (with, without) = (balanced.on_card(at + prompts * 1.5, at + prompts * 1.5 + 1.0), plain.on_card(at, at + 1.0));
                assert!((with - without).abs() < 0.03, "{name}, second {second}: {with} with a prompt, {without} without");
            }
            // It does not swing: from 3 s on no second is slower than the one before by more than 5 %.
            let times: Vec<f64> = [3.0, 4.0, 5.0, 8.0, 9.0, 10.0, 11.0].map(|at| balanced.time(start + at, start + at + 1.0)).to_vec();
            println!("{name}: {times:.0?}");
            assert!(times.windows(2).all(|pair| pair[1] < 1.05 * pair[0]), "{name}: {times:.0?}");
            // The second time the share is known.
            if index >= 2 {
                let (first, settled) = (balanced.time(start + 0.3, start + 1.3), balanced.time(start + 3.0, start + 6.0));
                assert!(first < 1.05 * settled, "{name}: {first} us at first, then {settled}");
            }
        }
    }
}

#[test]
fn loop_starts_from_a_wrong_map() {
    let cold = |share| run(&Run { start: 2, ..Run::new(1, 4, true).with(share) }, steady_load());
    let (warm, cold, all) = (run(&Run::new(1, 4, true), steady_load()), cold(Sharing::Loop), cold(Sharing::All));
    assert!(cold.on_card(0.0, 1.0) < 0.55 && all.on_card(30.0, 40.0) > 0.85, "the swaps mend the map");
    assert!(cold.time(30.0, 40.0) < 1.02 * warm.time(30.0, 40.0));
    assert!(cold.time(0.0, 5.0) < all.time(0.0, 5.0));
}

#[test]
fn loop_follows_the_speed_of_both_sides() {
    // The Sparks 5 times slower from 20 s on; the card's clock 30 % lower for 10 of every 20 s.
    let sparks_slow = |at: f64| (1.0, if at > 20.0 { 5.0 } else { 1.0 });
    let clock = |at: f64| (if at % 20.0 > 10.0 { 1.3 } else { 1.0 }, 1.0);
    for cards in [1, 2] {
        let arm = |share, slow| run(&Run { slow, ..Run::new(cards, 4, true).with(share) }, steady_load());
        let (all, balanced) = (arm(Sharing::All, &sparks_slow), arm(Sharing::Loop, &sparks_slow));
        assert!(balanced.time(24.0, 40.0) < 1.01 * all.time(24.0, 40.0), "{cards} cards: back to all within 4 s");
        let (all, balanced) = (arm(Sharing::All, &clock), arm(Sharing::Loop, &clock));
        assert!(balanced.time(5.0, 40.0) < 0.95 * all.time(5.0, 40.0), "{cards} cards: changing clock");
    }
}

#[test]
fn loop_survives_missing_times() {
    // No times from 10 to 30 s, and the Sparks 5 times slower from 15 s on.
    let slow = |at: f64| (1.0, if at > 15.0 { 5.0 } else { 1.0 });
    let timed = |at: f64| !(10.0..30.0).contains(&at);
    let arm = |share| run(&Run { slow: &slow, timed: &timed, ..Run::new(1, 4, true).with(share) }, steady_load());
    let (all, balanced) = (arm(Sharing::All), arm(Sharing::Loop));
    assert!(balanced.time(15.0, 20.0) > 1.1 * all.time(15.0, 20.0), "the case is worth a rule");
    assert!(balanced.time(21.0, 40.0) < 1.01 * all.time(21.0, 40.0), "all on the card after 10 s without times");
}

#[test]
fn loop_recovers_from_stalls() {
    let quiet = run(&Run::new(1, 4, true), steady_load());
    // The Sparks hang completely for 3 s.
    let hang = |at: f64| (1.0, if (15.0..18.0).contains(&at) { 100.0 } else { 1.0 });
    let after = run(&Run { slow: &hang, ..Run::new(1, 4, true) }, steady_load());
    assert!(after.time(26.0, 40.0) < 1.03 * quiet.time(26.0, 40.0), "back within 8 s");
    for cards in [1, 2] {
        let arm = |share| run(&Run { stalls: 0.001, ..Run::new(cards, 4, true).with(share) }, steady_load());
        let (all, balanced) = (arm(Sharing::All), arm(Sharing::Loop));
        assert!(balanced.time(5.0, 40.0) < 1.003 * all.time(5.0, 40.0), "{cards} cards, 0.1 % of the waves hang");
    }
}

#[test]
fn loop_keeps_what_it_knows_over_idle_time() {
    // 3 s of load, 4 s of pause, and one pause of 10 minutes.
    let bursts: Vec<Step> = steady_load()
        .iter()
        .map(|step| {
            let pauses = step.at_ns / (3 * SECOND_NS);
            let at_ns = step.at_ns + pauses * 4 * SECOND_NS + if pauses >= 7 { 600 * SECOND_NS } else { 0 };
            Step { at_ns, used: step.used.clone(), ..*step }
        })
        .collect();
    let (steady, bursts) = (run(&Run::new(1, 4, true), steady_load()), run(&Run::new(1, 4, true), &bursts));
    let (time, before) = (bursts.time(600.0, 700.0), steady.time(21.0, 40.0));
    assert!(time < 1.03 * before, "{time} us in bursts, {before} without pauses");
    assert!(bursts.spread < 1.5 * steady.spread, "{} {}", bursts.spread, steady.spread);
    assert!(bursts.swaps.len() as f64 > 0.7 * steady.swaps.len() as f64);
    let planned: Vec<u64> = bursts.swaps.iter().map(|swap| swap.start_ns).collect();
    for starts in [&planned, &bursts.starts] {
        assert!(starts.windows(2).all(|pair| pair[1] >= pair[0] + PORT_NS), "one transfer after another");
    }
}

#[test]
#[ignore = "dev-tier: prints the cost of one decision; run with --release --nocapture"]
fn cost_of_a_decision() {
    const LAYERS: usize = 60;
    let mut residency = Residency::new(vec![vec![Expert { pool: 0, bytes: 1 }; 512]; LAYERS]);
    let mut share = Share::new(LAYERS, 512);
    let (resident, held) = ([0x5555_5555_5555_5555; 8], [u64::MAX; 8]);
    let layers = [Placement { resident: &resident, on_sparks: &held }; LAYERS];
    let mut rng = machine::Rng(1);
    // Sets of six other loads to keep up to date.
    [1, 2, 4, 16, 32, 64].map(|requests| share.step(0, requests, &layers, |_, _| ()));
    let mut spent = [(0.0, 0.0); 4];
    for round in 1..=50 {
        let now = round * 2 * SECOND_NS;
        for layer in 0..LAYERS {
            let counts: Vec<(usize, u64)> = (0..400).map(|expert| (expert, rng.below(100) as u64)).collect();
            residency.observe(layer, 100, &counts);
            for _ in 0..125 {
                let finish = Finish::Both { card_ns: 400_000 + rng.below(9000) as u64, spark_ns: 200_000 };
                share.observe(now, &Observation { layer, rows: 8, card_experts: 40, spark_experts: 20, finish });
            }
        }
        let mut timed = |slot: usize, work: &mut dyn FnMut()| {
            let start = std::time::Instant::now();
            work();
            let us = start.elapsed().as_secs_f64() * 1e6;
            spent[slot] = (spent[slot].0 + us / 50.0, f64::max(spent[slot].1, us));
        };
        timed(0, &mut || residency.plan(now, &layers));
        // Eight layers at most, and none.
        timed(1, &mut || drop(share.step(now, 8, &layers, used_in(residency.window()))));
        timed(2, &mut || drop(share.step(now + 1, 8, &layers, used_in(residency.window()))));
        timed(3, &mut || residency.plan(now + 1, &layers));
    }
    println!("{LAYERS} layers of 512, us (mean, longest): plan {:.0?}, share {:.0?}, step without a decision: share {:.1?}, plan {:.2?}", spent[0], spent[1], spent[2], spent[3]);
}
