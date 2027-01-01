//! Simulated machine for the tests: the times of one decode wave on 1 or 2 cards and 1 to 8 Sparks, with routes
//! drawn from a skewed distribution. The times and their spread are those measured for #1648 on one card with two
//! Sparks. Other numbers of Sparks and two cards are scaled from them (assumed, not measured).

use super::*;

pub const EXPERTS: usize = 512;
pub const LAYERS: usize = 36;
const TOPK: usize = 10;

/// Five percent steps of the measured deviation from the mean, in us, at 1, 8 and 16 rows.
const CARD_ERROR: [[i32; 10]; 3] = [
    [-7, -3, 1, 5, 9, 11, 14, 18, 22, 27],
    [-26, -18, -12, -6, 0, 5, 9, 14, 20, 32],
    [-30, -21, -15, -7, 0, 6, 14, 20, 25, 36],
];
const SPARK_ERROR: [[i32; 10]; 3] = [
    [-13, -12, -11, -10, -8, -6, -4, -2, 0, 12],
    [-24, -15, -11, -8, -5, -1, 3, 7, 14, 40],
    [-35, -22, -17, -11, -7, -2, 4, 9, 18, 45],
];

pub struct Rng(pub u64);

impl Rng {
    /// Uniform in 0..1 (splitmix64).
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
}

#[derive(Clone, Copy)]
pub struct Machine {
    pub cards: usize,
    pub sparks: usize,
    /// Mixer beside the wave: the card's fixed time.
    pub mixer: bool,
}

impl Machine {
    /// Finish times of card and Sparks in ns; `card_slow` and `sparks_slow` stretch each side.
    pub fn wave(
        &self,
        rows: usize,
        on_card: usize,
        on_sparks: usize,
        (card_slow, sparks_slow): (f64, f64),
        rng: &mut Rng,
    ) -> (u64, Option<u64>) {
        let load = if rows == 1 {
            0
        } else if rows <= 8 {
            1
        } else {
            2
        };
        let (r, card, sparks) = (rows as f64, on_card as f64, on_sparks as f64);
        let fixed = if self.mixer { 187.1 } else { 30.0 };
        let mut card_us = card_slow * (fixed + 3.06 * r + 4.79 * card);
        let mut error = || f64::from(CARD_ERROR[load][rng.below(10)]);
        if self.cards == 1 {
            card_us += error();
        } else {
            // Half the work each, the later of the two, and the exchange between them.
            card_us = 0.5 * (card_us + error().max(error())) + 10.0 + 0.15 * r;
        }
        let each = sparks_slow * 2.0 / self.sparks as f64;
        let sparks_us = 47.3 + each * (2.60 * r + 15.96 * sparks) + f64::from(SPARK_ERROR[load][rng.below(10)]);
        let ns = |us: f64| (us.max(5.0) * 1e3) as u64;
        (ns(card_us), (on_sparks > 0).then(|| ns(sparks_us)))
    }
}

/// One stretch of steady load.
#[derive(Clone, Copy)]
pub struct Phase {
    pub requests: usize,
    pub topic: u64,
    pub seconds: f64,
}

pub struct Step {
    pub at_ns: u64,
    pub phase: usize,
    pub requests: usize,
    /// Distinct experts per layer.
    pub used: Vec<[u64; EXPERTS / 64]>,
}

/// Experts of a layer by popularity in a topic.
pub fn ranking(topic: u64, layer: usize) -> Vec<usize> {
    let mut rng = Rng(topic * 1000 + layer as u64);
    let mut experts: Vec<usize> = (0..EXPERTS).collect();
    for last in (1..EXPERTS).rev() {
        experts.swap(last, rng.below(last + 1));
    }
    experts
}

/// The routes of a run. Every request prefers its own experts within the topic and is replaced after a few
/// hundred steps, so use varies more than pure counting would.
pub fn routes(phases: &[Phase], seed: u64) -> Vec<Step> {
    let mut rng = Rng(seed);
    let mut steps: Vec<Step> = Vec::new();
    let (mut at, mut end) = (0.0, 0.0);
    for (phase, &Phase { requests, topic, seconds }) in phases.iter().enumerate() {
        end += seconds;
        let rankings: Vec<Vec<usize>> = (0..LAYERS).map(|layer| ranking(topic, layer)).collect();
        let new_request = |rng: &mut Rng| -> Vec<Vec<f64>> {
            let layer = |_| {
                let mut sum = 0.0;
                let taste = |rank: usize| {
                    let rank = rank as f64;
                    // A factor of 0.1 to 10 on the topic's popularity.
                    sum += (-rank / 150.0).exp() / (rank + 15.0) * 10f64.powf(2.0 * rng.unit() - 1.0);
                    sum
                };
                (0..EXPERTS).map(taste).collect()
            };
            (0..LAYERS).map(layer).collect()
        };
        let mut running: Vec<_> = (0..requests).map(|_| new_request(&mut rng)).collect();
        let step_seconds = 0.012 + 0.001 * requests as f64;
        while at < end {
            if rng.unit() < requests as f64 / 100.0 {
                let slot = rng.below(requests);
                running[slot] = new_request(&mut rng);
            }
            let mut used = vec![[0u64; EXPERTS / 64]; LAYERS];
            for request in &running {
                for (layer, sums) in request.iter().enumerate() {
                    for _ in 0..TOPK {
                        let point = rng.unit() * sums[EXPERTS - 1];
                        let expert = rankings[layer][sums.partition_point(|&sum| sum < point).min(EXPERTS - 1)];
                        used[layer][expert / 64] |= 1 << (expert % 64);
                    }
                }
            }
            steps.push(Step { at_ns: (at * 1e9) as u64, phase, requests, used });
            at += step_seconds;
        }
    }
    steps
}

/// How a run differs from the plain loop.
pub struct Run<'a> {
    pub machine: Machine,
    /// Slots per layer, filled with `start`'s most used experts.
    pub slots: usize,
    pub start: u64,
    pub share: Sharing,
    /// Factors on the time of card and Sparks.
    pub slow: &'a dyn Fn(f64) -> (f64, f64),
    /// Whether finish times arrive.
    pub timed: &'a dyn Fn(f64) -> bool,
    /// Part of the waves in which the Sparks hang for 20 ms.
    pub stalls: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Sharing {
    /// Every resident on the card.
    All,
    /// The same share in every layer, chosen beforehand.
    Fixed(f64),
    Loop,
}

impl Run<'_> {
    pub fn new(cards: usize, sparks: usize, mixer: bool) -> Run<'static> {
        Run {
            machine: Machine { cards, sparks, mixer },
            slots: 206 * cards,
            start: 1,
            share: Sharing::Loop,
            slow: &|_| (1.0, 1.0),
            timed: &|_| true,
            stalls: 0.0,
        }
    }

    pub fn with(self, share: Sharing) -> Self {
        Self { share, ..self }
    }
}

pub struct Outcome {
    /// Per step: seconds, phase, wave time of all layers in us, share of the used experts on the card, layers
    /// whose share changed.
    pub steps: Vec<(f64, usize, f64, f64, usize)>,
    /// As handed out, and when each transfer really started.
    pub swaps: Vec<Swap>,
    pub starts: Vec<u64>,
    pub spread: f64,
}

impl Outcome {
    fn mean(&self, of: impl Fn(&(f64, usize, f64, f64, usize)) -> f64, from: f64, to: f64) -> f64 {
        let picked: Vec<f64> = self.steps.iter().filter(|s| (from..to).contains(&s.0)).map(of).collect();
        picked.iter().sum::<f64>() / picked.len() as f64
    }

    /// Mean wave time per step between two times, in us.
    pub fn time(&self, from: f64, to: f64) -> f64 {
        self.mean(|step| step.2, from, to)
    }

    pub fn on_card(&self, from: f64, to: f64) -> f64 {
        self.mean(|step| step.3, from, to)
    }

    /// Changed layers per second.
    pub fn changes(&self, from: f64, to: f64) -> f64 {
        self.steps.iter().filter(|s| (from..to).contains(&s.0)).map(|s| s.4).sum::<usize>() as f64 / (to - from)
    }
}

/// The same share in every layer.
pub fn set_share(share: &mut Share, want: f64, window: &UseWindow, layers: &[Placement]) {
    for (index, layer) in share.layers.iter_mut().enumerate() {
        layer.want = want;
        layer.apply(&window.layers[index].uses, &layers[index]);
    }
}

/// The use of a window as [`Share::step`] asks for it.
pub fn used_in(window: &UseWindow) -> impl FnMut(usize, &mut Vec<f64>) + '_ {
    |layer, out| out.extend(&window.layers[layer].uses)
}

/// Times arrive this many steps late, for every fourth step of a layer.
const DELAY_STEPS: usize = 5;
const MEASURED_EVERY: usize = 4;
const TRANSFER_NS: u64 = SECOND_NS / 20;
const EXPERT_BYTES: u64 = 7_500_000;
/// Time of one expert on the port, the least between two starts.
pub const PORT_NS: u64 = EXPERT_BYTES * SECOND_NS / residency::PACE;

pub fn run(run: &Run, routes: &[Step]) -> Outcome {
    let mut rng = Rng(99);
    let mut residency = Residency::new(vec![vec![Expert { pool: 0, bytes: EXPERT_BYTES }; EXPERTS]; LAYERS]);
    let mut share = Share::new(LAYERS, EXPERTS);
    let held = [u64::MAX; EXPERTS / 64];
    let mut resident: Vec<Vec<u64>> = (0..LAYERS)
        .map(|layer| {
            let mut set = vec![0; EXPERTS / 64];
            ranking(run.start, layer)[..run.slots].iter().for_each(|e| set[e / 64] |= 1 << (e % 64));
            set
        })
        .collect();
    let mut late: std::collections::VecDeque<(usize, Observation)> = Default::default();
    let mut moving: Vec<Swap> = Vec::new();
    let mut outcome = Outcome { steps: Vec::new(), swaps: Vec::new(), starts: Vec::new(), spread: 0.0 };
    for (index, step) in routes.iter().enumerate() {
        let (now, seconds) = (step.at_ns, step.at_ns as f64 * 1e-9);
        let (mut total, mut all, mut card) = (0.0, 0, 0);
        for layer in 0..LAYERS {
            let used = &step.used[layer];
            let on_card = share.decode_on_card(layer, &Placement { resident: &resident[layer], on_sparks: &held });
            let distinct = used.iter().map(|word| word.count_ones() as usize).sum::<usize>();
            let hot = used.iter().zip(&on_card).map(|(a, b)| (a & b).count_ones() as usize).sum::<usize>();
            (all, card) = (all + distinct, card + hot);
            let (card_ns, mut spark_ns) =
                run.machine.wave(step.requests, hot, distinct - hot, (run.slow)(seconds), &mut rng);
            if rng.unit() < run.stalls {
                spark_ns = spark_ns.map(|ns| ns + SECOND_NS / 50);
            }
            total += card_ns.max(spark_ns.unwrap_or(0)) as f64 * 1e-3;
            if (index + layer) % MEASURED_EVERY == 0 {
                let finish = match spark_ns {
                    _ if !(run.timed)(seconds) => Finish::Missing,
                    Some(spark_ns) => Finish::Both { card_ns, spark_ns },
                    None => Finish::NoSparkRoute { card_ns },
                };
                let (rows, spark_experts) = (step.requests, distinct - hot);
                late.push_back((index, Observation { layer, rows, card_experts: hot, spark_experts, finish }));
            }
            let counts: Vec<(usize, u64)> = members(used).map(|expert| (expert, 1)).collect();
            residency.observe(layer, 1, &counts);
        }
        while late.front().is_some_and(|(measured, _)| measured + DELAY_STEPS <= index) {
            share.observe(now, &late.pop_front().unwrap().1);
        }
        moving.retain(|swap| {
            let done = swap.start_ns + TRANSFER_NS <= now;
            if done {
                let set = &mut resident[swap.layer];
                set[swap.evict / 64] &= !(1 << (swap.evict % 64));
                set[swap.admit / 64] |= 1 << (swap.admit % 64);
                residency.finished(swap.layer, swap.admit);
            }
            !done
        });
        let layers: Vec<Placement> = resident.iter().map(|resident| Placement { resident, on_sparks: &held }).collect();
        residency.plan(now, &layers);
        let next = routes.get(index + 1).map_or(now, |next| next.at_ns);
        let started = residency.take(now, next);
        outcome.swaps.extend(&started);
        for swap in started {
            // Not before it is handed out, whatever credit the port has, and not before the port is free.
            let free = outcome.starts.last().map_or(0, |last| last + PORT_NS);
            let start_ns = swap.start_ns.max(now).max(free);
            outcome.starts.push(start_ns);
            moving.push(Swap { start_ns, ..swap });
        }
        let changed = match run.share {
            Sharing::All => 0,
            Sharing::Loop => share.step(now, step.requests, &layers, used_in(residency.window())).len(),
            Sharing::Fixed(want) => {
                if index % 25 == 0 {
                    set_share(&mut share, want, residency.window(), &layers);
                }
                0
            }
        };
        outcome.steps.push((seconds, step.phase, total, card as f64 / all as f64, changed));
    }
    outcome.spread = residency.spread;
    outcome
}
