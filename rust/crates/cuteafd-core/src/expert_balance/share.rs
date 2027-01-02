//! Which residents the card computes in decode. Changing it moves no bytes, so it can follow load, clocks and
//! topic within seconds.

use super::{contains, members, Placement, SECOND_NS};
use std::collections::BTreeMap;

mod check;

/// Time between two decisions on a layer: a few of its waves at any speed, and 10 to 100 times longer than a step. The
/// layers take turns, so that a step pays for a few of them only.
const DECIDE_EVERY_NS: u64 = SECOND_NS / 2;
/// Most layers a step decides on. A limit on the host's work in one step, not part of the rule: it is reached after a pause.
const LAYERS_PER_STEP: usize = 8;
/// Standard errors between the counted and the wanted share of late waves before a layer moves. Pure statistics.
const STANDARD_ERRORS: f64 = 2.0;
/// Fewest waves of a layer to decide on; below that the standard error of a count means little.
const FEWEST_WAVES: usize = 8;
/// Oldest wave to decide on. Clocks and load change within seconds on every machine.
const OLDEST_NS: u64 = 10 * SECOND_NS;
/// Running time without a finish time after which a share counts as unfounded; as long as a time stays usable.
const UNTIMED_NS: u64 = OLDEST_NS;
/// A share from here on is "every resident": the rest is less than an expert.
const ALL: f64 = 0.999;
/// Longest gap between two steps that counts as running; a decode step is shorter, so the rest is idle or prefill.
const LONGEST_STEP_NS: u64 = SECOND_NS / 5;
/// Target until both sides' costs are known: between a fast (0.5) and a slow (0.2) Spark side, soon replaced.
const FIRST_TARGET: f64 = 0.3;
/// Bounds of the target against nonsense estimates; 0.5 is equal cost on both sides.
const TARGET_BOUNDS: (f64, f64) = (0.02, 0.5);
/// Fading per measured wave of the cost estimates, so they rest on about the last 500. A wave is one sample
/// whatever the model: 500 are plenty for two slopes, and one or two seconds of any load, so a machine that
/// changed its speed is soon no longer judged by a mix of old and new times. 100 to 1,000 waves do the same.
const COST_FADE: f64 = 0.998;
/// Fewest waves for a cost estimate; a slope from fewer is mostly noise.
const FEWEST_COST_WAVES: f64 = 50.0;
const _: () = assert!(FEWEST_COST_WAVES * (1.0 - COST_FADE) < 0.5, "the fading sums must reach it");

/// When card and Sparks were done with one decode wave of one layer, both counted from the same instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// With two cards, `card_ns` is the later one.
    Both { card_ns: u64, spark_ns: u64 },
    /// The card computed every expert. A valid observation.
    NoSparkRoute { card_ns: u64 },
    /// A time is missing, or the order of the two is unknown.
    Missing,
}

/// One decode wave of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Observation {
    pub layer: usize,
    pub rows: usize,
    /// Distinct experts the card and the Sparks computed.
    pub card_experts: usize,
    pub spark_experts: usize,
    pub finish: Finish,
}

#[derive(Debug)]
pub(super) struct Wave {
    at_ns: u64,
    rows: f64,
    card_experts: f64,
    spark_experts: f64,
    card_us: f64,
    /// `None` without a Spark route.
    spark_us: Option<f64>,
}

#[derive(Debug)]
pub(super) struct Layer {
    /// Wanted part of the residents' use that the card computes.
    pub(super) want: f64,
    /// Residents the Sparks compute.
    to_sparks: Vec<u64>,
    pub(super) waves: Vec<Wave>,
    /// Running time at the last wave with a finish time.
    timed_ns: u64,
}

/// One layer since diagnostics were enabled. Counts observations once, even when several
/// turns consider the same window. Positive slack means the Sparks finish later.
#[derive(Debug, Default, Clone)]
pub struct ShareDiagnostics {
    pub valid: u64,
    pub no_spark_route: u64,
    pub cleared_on_group_change: u64,
    pub fully_resident_turns: u64,
    pub peak_window: usize,
    pub too_few: u64,
    pub within_error: u64,
    pub decisions: u64,
    pub positive_slack_at_full_share: u64,
    pub min_slack_us: Option<f64>,
    pub max_slack_us: Option<f64>,
    pub last_kept_use: Option<f64>,
}

/// Decides per layer which residents the card computes. Starts with all of them.
#[derive(Debug)]
pub struct Share {
    diagnostics: Option<Vec<ShareDiagnostics>>,
    experts: usize,
    pub(super) layers: Vec<Layer>,
    card: Cost,
    sparks: Cost,
    /// Wanted share of a layer's waves in which the Sparks are last.
    pub(super) target: f64,
    /// Group of request counts now running, and for the others `want` and `to_sparks` of every layer as they were found.
    group: Option<u32>,
    remembered: BTreeMap<u32, Vec<(f64, Vec<u64>)>>,
    running_ns: u64,
    stepped_ns: u64,
    /// The layer whose turn is next, and when.
    pub(super) turn: usize,
    pub(super) turn_ns: u64,
    /// Use of the experts of the layer that is worked on.
    uses: Vec<f64>,
}

impl Share {
    pub fn new(layers: usize, experts: usize) -> Self {
        let layer = || Layer { want: 1.0, to_sparks: vec![0; experts.div_ceil(64)], waves: Vec::new(), timed_ns: 0 };
        Self {
            diagnostics: None,
            experts,
            layers: (0..layers).map(|_| layer()).collect(),
            card: Cost::default(),
            sparks: Cost::default(),
            target: FIRST_TARGET,
            group: None,
            remembered: BTreeMap::new(),
            running_ns: 0,
            stepped_ns: 0,
            turn: 0,
            turn_ns: 0,
            uses: Vec::with_capacity(experts),
        }
    }

    /// Optional counters for qualification. Serving leaves them disabled.
    pub fn enable_diagnostics(&mut self) {
        self.diagnostics = Some(vec![ShareDiagnostics::default(); self.layers.len()]);
    }

    pub fn diagnostics(&self) -> Option<&[ShareDiagnostics]> {
        self.diagnostics.as_deref()
    }

    fn run_until(&mut self, now_ns: u64) {
        // An observation may be older than the step before it.
        self.running_ns += now_ns.saturating_sub(self.stepped_ns).min(LONGEST_STEP_NS);
        self.stepped_ns = self.stepped_ns.max(now_ns);
    }

    pub fn observe(&mut self, now_ns: u64, wave: &Observation) {
        self.run_until(now_ns);
        let (card_ns, spark_ns) = match wave.finish {
            Finish::Both { card_ns, spark_ns } => (card_ns, Some(spark_ns)),
            Finish::NoSparkRoute { card_ns } => (card_ns, None),
            Finish::Missing => return,
        };
        let us = |ns: u64| ns as f64 * 1e-3;
        let sample = Wave {
            at_ns: now_ns,
            rows: wave.rows as f64,
            card_experts: wave.card_experts as f64,
            spark_experts: wave.spark_experts as f64,
            card_us: us(card_ns),
            spark_us: spark_ns.map(us),
        };
        if let Some(spark_us) = sample.spark_us {
            self.card.add(sample.card_experts, sample.rows, sample.card_us);
            self.sparks.add(sample.spark_experts, sample.rows, spark_us);
        }
        if let Some(stats) = &mut self.diagnostics {
            stats[wave.layer].valid += 1;
            stats[wave.layer].no_spark_route += u64::from(spark_ns.is_none());
        }
        let layer = &mut self.layers[wave.layer];
        layer.timed_ns = self.running_ns;
        // Waves from before the last swap or change of share count too: in the simulation it was no better to drop
        // those of an old share, and up to 10 % slower to start afresh with every swap, as swaps come all the time.
        layer.waves.push(sample);
    }

    /// Once per decode step, after its observations. `uses(layer, out)` appends to `out` how much each expert is used, in
    /// any unit; it is asked only for layers that get another set. Returns the layers whose [`Self::decode_on_card`]
    /// changed for another reason than a new placement.
    pub fn step(
        &mut self,
        now_ns: u64,
        requests: usize,
        layers: &[Placement],
        mut uses: impl FnMut(usize, &mut Vec<f64>),
    ) -> Vec<usize> {
        self.run_until(now_ns);
        let mut changed = Vec::new();
        // 1, 2, 3-4, 5-8, 9-16, ...
        let group = requests.max(1).next_power_of_two().trailing_zeros();
        let left = self.group.replace(group).filter(|left| *left != group);
        // The sets come back as they were, so that all layers change in this step. Their turns bring them up to date.
        if let Some(left) = left {
            let found = self.layers.iter().map(|layer| (layer.want, layer.to_sparks.clone())).collect();
            self.remembered.insert(left, found);
        }
        // An expert that leaves the card leaves every set, so that it starts on the card if it comes back.
        let forget = |sent: &mut Vec<u64>, placement: &Placement| {
            let movable = placement.resident.iter().zip(placement.on_sparks).map(|(card, sparks)| card & sparks);
            sent.iter_mut().zip(movable).for_each(|(sent, movable)| *sent &= movable);
        };
        for sets in self.remembered.values_mut() {
            sets.iter_mut().zip(layers).for_each(|((_, sent), placement)| forget(sent, placement));
        }
        let known = left.map(|_| self.remembered.get(&group));
        for (index, (layer, placement)) in self.layers.iter_mut().zip(layers).enumerate() {
            forget(&mut layer.to_sparks, placement);
            let untimed = layer.want < 1.0 && self.running_ns - layer.timed_ns > UNTIMED_NS;
            let (want, sent) = match known.map(|known| known.map(|sets| &sets[index])) {
                Some(Some(set)) if !untimed => set.clone(),
                None if !untimed => continue,
                _ => (1.0, vec![0; layer.to_sparks.len()]),
            };
            if let Some(stats) = &mut self.diagnostics {
                if left.is_some() {
                    stats[index].cleared_on_group_change += layer.waves.len() as u64;
                }
            }
            // Waves from before say nothing about this set.
            layer.waves.clear();
            layer.want = want;
            if sent != layer.to_sparks {
                layer.to_sparks = sent;
                changed.push(index);
            }
            if untimed {
                (self.card, self.sparks, self.target) = (Cost::default(), Cost::default(), FIRST_TARGET);
            }
        }
        if self.layers.is_empty() {
            return changed;
        }

        let every_ns = DECIDE_EVERY_NS / self.layers.len() as u64;
        let most = LAYERS_PER_STEP.min(self.layers.len()) as u64;
        // Turns missed in a pause are not made up for.
        self.turn_ns = self.turn_ns.max(now_ns.saturating_sub((most - 1) * every_ns));
        if now_ns >= self.turn_ns {
            if let (Some(card), Some(sparks)) = (self.card.slopes(), self.sparks.slopes()) {
                if card.0 > 0.0 && sparks.0 > 0.0 {
                    // One more expert costs the card `card.0` in the waves it is last, the Sparks `sparks.0` in
                    // the others; at this share of late waves the two are equal.
                    self.target = (card.0 / (card.0 + sparks.0)).clamp(TARGET_BOUNDS.0, TARGET_BOUNDS.1);
                }
            }
        }
        while now_ns >= self.turn_ns {
            let (index, layer) = (self.turn, &mut self.layers[self.turn]);
            self.turn = (self.turn + 1) % layers.len();
            self.turn_ns += every_ns;
            let stats = self.diagnostics.as_mut().map(|all| &mut all[index]);
            // A layer that is on the card completely needs no Spark at all.
            if members(layers[index].resident).count() == self.experts {
                if let Some(stats) = stats {
                    stats.fully_resident_turns += 1;
                }
                layer.waves.clear();
            } else if layer.decide(now_ns, self.target, &self.sparks, &layers[index], stats, || {
                self.uses.clear();
                uses(index, &mut self.uses);
                &self.uses
            }) {
                changed.push(index);
            }
        }
        changed.sort_unstable();
        changed
    }

    /// What the card is meant to keep of the residents' use, as the mean of the layers. Whole experts go, so it is not
    /// quite what it keeps.
    pub fn kept(&self) -> f64 {
        self.layers.iter().map(|layer| layer.want).sum::<f64>() / self.layers.len().max(1) as f64
    }

    /// Wanted part of a layer's waves in which the Sparks are last.
    pub fn target(&self) -> f64 {
        self.target
    }

    /// The residents the card computes: all but those sent to the Sparks. A newcomer is computed on the card.
    pub fn decode_on_card(&self, layer: usize, placement: &Placement) -> Vec<u64> {
        let sparks = self.layers[layer].to_sparks.iter().zip(placement.on_sparks).map(|(sent, held)| sent & held);
        placement.resident.iter().zip(sparks).map(|(resident, sparks)| resident & !sparks).collect()
    }
}

impl Layer {
    fn decide<'a>(
        &mut self,
        now_ns: u64,
        target: f64,
        sparks: &Cost,
        placement: &Placement,
        mut stats: Option<&mut ShareDiagnostics>,
        uses: impl FnOnce() -> &'a Vec<f64>,
    ) -> bool {
        self.waves.retain(|wave| wave.at_ns + OLDEST_NS > now_ns);
        let waves = self.waves.len() as f64;
        if let Some(stats) = stats.as_deref_mut() {
            stats.peak_window = stats.peak_window.max(self.waves.len());
        }
        if self.waves.len() < FEWEST_WAVES {
            if let Some(stats) = stats {
                stats.too_few += 1;
            }
            return false;
        }
        // Without a Spark route, moving an expert away starts a whole trip, so the end of that trip is what
        // counts. While its length is unknown it ends after the card, and nothing moves.
        let spark_us = |wave: &Wave| wave.spark_us.or_else(|| sparks.trip_us(wave.rows)).unwrap_or(wave.card_us + 1.0);
        let mut slack: Vec<f64> = self.waves.iter().map(|wave| spark_us(wave) - wave.card_us).collect();
        let late = slack.iter().filter(|slack| **slack > 0.0).count() as f64 / waves;
        if (late - target).abs() < STANDARD_ERRORS * (target * (1.0 - target) / waves).sqrt() {
            if let Some(stats) = stats {
                stats.within_error += 1;
            }
            return false;
        }
        let mean = |of: &dyn Fn(&Wave) -> f64| self.waves.iter().map(of).sum::<f64>() / waves;
        let (card_us, sparks_us) = (mean(&|wave| wave.card_us), mean(&spark_us));
        let (on_card, on_sparks) = (mean(&|wave| wave.card_experts), mean(&|wave| wave.spark_experts));
        self.waves.clear();
        // Closing this slack makes the Sparks last in the wanted share of the waves.
        let quantile = (((1.0 - target) * waves) as usize).min(slack.len() - 1);
        let slack = *slack.select_nth_unstable_by(quantile, f64::total_cmp).1;

        let uses = uses();
        let all: f64 = members(placement.resident).map(|expert| uses[expert]).sum();
        let sent: f64 = members(&self.to_sparks).map(|expert| uses[expert]).sum();
        let kept = all - sent;
        // While the Sparks are last, the card's part only grows, but for the rounding to whole experts.
        let sparks_last = slack > 0.0;
        let whole = kept >= ALL * all;
        // If these waves used next to nothing on the card, its part is 0, whatever the residents were used for before.
        let now = if all == 0.0 || (on_card < 0.25 && !sparks_last) { 0.0 } else { kept / all };
        if let Some(stats) = stats {
            stats.decisions += 1;
            stats.min_slack_us = Some(stats.min_slack_us.map_or(slack, |old| old.min(slack)));
            stats.max_slack_us = Some(stats.max_slack_us.map_or(slack, |old| old.max(slack)));
            stats.last_kept_use = Some(now);
            stats.positive_slack_at_full_share += u64::from(sparks_last && whole);
        }
        if sparks_last && whole {
            self.want = 1.0;
            let changed = self.to_sparks.iter().any(|sent| *sent != 0);
            self.to_sparks.fill(0);
            return changed;
        }
        // Experts a wave would have on the card with every resident computed there.
        let full = if on_card < 0.25 { on_sparks } else { on_card / now.max(0.02) };
        // Times per expert with the fixed parts in them, so a step is rather too short than too long.
        let per_expert_us = card_us / on_card.max(1.0) + sparks_us / on_sparks.max(1.0);
        self.want = (now + slack / per_expert_us / full).clamp(0.0, 1.0);
        self.apply(uses, placement)
    }

    /// Send the most used residents to the Sparks until the card keeps `want` of the use. They are the experts
    /// with the most rows, where the Sparks lose least; newcomers and rarely used ones stay on the card, so a
    /// change of topic doesn't fall to the Sparks.
    pub(super) fn apply(&mut self, uses: &[f64], placement: &Placement) -> bool {
        let mut sent = vec![0; self.to_sparks.len()];
        if self.want < ALL {
            let mut kept: f64 = members(placement.resident).map(|expert| uses[expert]).sum();
            let mut order: Vec<usize> =
                members(placement.resident).filter(|&expert| contains(placement.on_sparks, expert)).collect();
            order.sort_unstable_by(|&a, &b| uses[b].total_cmp(&uses[a]).then(a.cmp(&b)));
            let goal = self.want * kept;
            for expert in order {
                if kept <= goal {
                    break;
                }
                sent[expert / 64] |= 1 << (expert % 64);
                kept -= uses[expert];
            }
        }
        let changed = sent != self.to_sparks;
        self.to_sparks = sent;
        changed
    }
}

/// Least squares of one side's time on its experts and the wave's rows, as fading sums.
#[derive(Debug, Default)]
pub(super) struct Cost {
    waves: f64,
    experts: f64,
    rows: f64,
    us: f64,
    experts_experts: f64,
    experts_rows: f64,
    rows_rows: f64,
    experts_us: f64,
    rows_us: f64,
}

impl Cost {
    pub(super) fn add(&mut self, experts: f64, rows: f64, us: f64) {
        for (sum, value) in [
            (&mut self.waves, 1.0),
            (&mut self.experts, experts),
            (&mut self.rows, rows),
            (&mut self.us, us),
            (&mut self.experts_experts, experts * experts),
            (&mut self.experts_rows, experts * rows),
            (&mut self.rows_rows, rows * rows),
            (&mut self.experts_us, experts * us),
            (&mut self.rows_us, rows * us),
        ] {
            *sum = *sum * COST_FADE + value;
        }
    }

    /// Time of one more expert and of one more row. Rows count only where they vary, and not where they rise
    /// and fall with the experts.
    pub(super) fn slopes(&self) -> Option<(f64, f64)> {
        let n = self.waves;
        if n < FEWEST_COST_WAVES {
            return None;
        }
        let experts = self.experts_experts - self.experts * self.experts / n;
        let both = self.experts_rows - self.experts * self.rows / n;
        let rows = self.rows_rows - self.rows * self.rows / n;
        let experts_us = self.experts_us - self.experts * self.us / n;
        let rows_us = self.rows_us - self.rows * self.us / n;
        let determinant = experts * rows - both * both;
        let rows_vary = rows > n * 0.25;
        let per_expert = if rows_vary && determinant > 1e-3 * experts * rows {
            (experts_us * rows - rows_us * both) / determinant
        } else if experts > 0.0 {
            experts_us / experts
        } else {
            return None;
        };
        Some((per_expert, if rows_vary { (rows_us - per_expert * both) / rows } else { 0.0 }))
    }

    /// Time of a wave of `rows` with a single expert.
    pub(super) fn trip_us(&self, rows: f64) -> Option<f64> {
        let n = self.waves;
        let us = match self.slopes()? {
            (per_expert, per_row) if per_expert > 0.0 => {
                (self.us - per_expert * self.experts - per_row * self.rows) / n + per_expert + per_row * rows
            }
            _ => self.us / n,
        };
        (us > 0.0).then_some(us)
    }
}
