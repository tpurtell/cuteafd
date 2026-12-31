//! Which experts lie on the card. Every change moves bytes, so it takes a clear lead in use, and one pace holds
//! for all of it.

use super::{contains, Placement, UseWindow, SECOND_NS};
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Time between two plans: many times a transfer, and short against the seconds a new topic needs to show.
const PLAN_EVERY_NS: u64 = 2 * SECOND_NS;
/// Standard deviations a newcomer has to lead by. Pure statistics; their size is measured.
const LEAD: f64 = 3.0;
/// Fewest waves whose use can be compared with the plan before; a plan with fewer is joined to the next.
const FEWEST_WAVES: u64 = 20;
/// Weight of the newest plan in the spread: averages over the last few plans.
const SPREAD_GAIN: f64 = 0.3;
/// Bytes per second on one port: about a tenth of a 100 Gb/s port, so routes and replies keep the rest. In
/// bytes, so it holds for experts of every size.
pub(super) const PACE: u64 = 1_200_000_000;
/// How long an expert whose transfer failed stays out of the plans: the cause may last, and others are waiting.
const RETRY_AFTER_NS: u64 = 5 * SECOND_NS;

/// Where one expert can lie, and what it costs to move there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Expert {
    /// Experts of one pool fit into each other's slots.
    pub pool: usize,
    /// Bytes through one port: the whole expert with one card, its half with two.
    pub bytes: u64,
}

/// One expert replaces another of the same layer and pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    pub layer: usize,
    pub admit: usize,
    pub evict: usize,
    /// Earliest start of the transfer.
    pub start_ns: u64,
}

pub(super) struct Layer {
    experts: Vec<Expert>,
    /// Waves since the last plan, and in how many of them each expert was used.
    pub(super) waves: u64,
    counts: Vec<u64>,
    /// The same for the plan before.
    pub(super) before: Option<(u64, Vec<u64>)>,
}

/// Decides which experts lie on the card, from their use in decode.
pub struct Residency {
    pub(super) window: UseWindow,
    pub(super) layers: Vec<Layer>,
    /// Variance of the use from plan to plan at the same load, relative to pure counting.
    pub(super) spread: f64,
    pub(super) plan_ns: Option<u64>,
    pub(super) planned: VecDeque<Swap>,
    moving: Vec<Swap>,
    /// Layer and expert of failed transfers, and when they may be planned again.
    paused: Vec<(usize, usize, u64)>,
    /// When the port is done with everything handed out.
    port_free_ns: u64,
}

impl Residency {
    /// `experts` per layer; every layer has the same number.
    pub fn new(experts: Vec<Vec<Expert>>) -> Self {
        let layers: Vec<Layer> = experts
            .into_iter()
            .map(|experts| Layer { waves: 0, counts: vec![0; experts.len()], before: None, experts })
            .collect();
        Self {
            window: UseWindow::new(layers.len(), layers.first().map_or(0, |layer| layer.experts.len())),
            layers,
            spread: 1.0,
            plan_ns: None,
            planned: VecDeque::new(),
            moving: Vec::new(),
            paused: Vec::new(),
            port_free_ns: 0,
        }
    }

    pub fn window(&self) -> &UseWindow {
        &self.window
    }

    /// `waves` decode waves of a layer since the last call, and in how many of them each expert was used.
    pub fn observe(&mut self, layer: usize, waves: u64, counts: &[(usize, u64)]) {
        self.window.observe(layer, waves, counts);
        let layer = &mut self.layers[layer];
        layer.waves += waves;
        for &(expert, count) in counts {
            layer.counts[expert] += count;
        }
    }

    /// Whether [`Self::plan`] makes a new plan now. The first question starts the clock.
    pub fn due(&mut self, now_ns: u64) -> bool {
        now_ns >= *self.plan_ns.get_or_insert(now_ns + PLAN_EVERY_NS)
    }

    /// Once per decode step. Every [`PLAN_EVERY_NS`] a new list of swaps replaces what is left of the last one.
    pub fn plan(&mut self, now_ns: u64, layers: &[Placement]) {
        if !self.due(now_ns) {
            return;
        }
        self.paused.retain(|&(_, _, until_ns)| until_ns > now_ns);
        self.plan_ns = Some(now_ns + PLAN_EVERY_NS);
        self.measure_spread();
        let mut swaps = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let window = &self.window.layers[index];
            let moving =
                |expert| self.moving.iter().any(|s| s.layer == index && (s.admit == expert || s.evict == expert));
            let (mut residents, mut newcomers): (Vec<usize>, Vec<usize>) = (0..layer.experts.len())
                .filter(|&expert| !moving(expert))
                .partition(|&expert| contains(layers[index].resident, expert));
            residents.retain(|&expert| contains(layers[index].on_sparks, expert));
            let by_use = |a: usize, b: usize| window.uses[a].total_cmp(&window.uses[b]);
            let by_pool = |a: usize, b: usize| layer.experts[a].pool.cmp(&layer.experts[b].pool);
            residents.sort_by(|&a, &b| by_pool(a, b).then(by_use(a, b)));
            // Without a copy on the Sparks there is nothing to transfer from.
            newcomers.retain(|&expert| window.uses[expert] > 0.0 && contains(layers[index].on_sparks, expert));
            newcomers.retain(|&expert| !self.paused.iter().any(|&(layer, paused, _)| (layer, paused) == (index, expert)));
            newcomers.sort_by(|&a, &b| by_pool(a, b).then(by_use(b, a)));
            // Variance of a count over the window, at least that of a single use.
            let variance = |uses: f64| (uses * (1.0 - (uses / window.waves).min(1.0))).max(1.0);
            let same_pool = |a: &usize, b: &usize| by_pool(*a, *b) == Ordering::Equal;
            for newcomers in newcomers.chunk_by(same_pool) {
                let pool = layer.experts[newcomers[0]].pool;
                let residents = residents.iter().filter(|&&expert| layer.experts[expert].pool == pool);
                for (&admit, &evict) in newcomers.iter().zip(residents) {
                    let (new, old) = (window.uses[admit], window.uses[evict]);
                    if new - old <= LEAD * (self.spread * (variance(new) + variance(old))).sqrt() {
                        break;
                    }
                    swaps.push((new - old, Swap { layer: index, admit, evict, start_ns: 0 }));
                }
            }
        }
        swaps.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.planned = swaps.into_iter().map(|(_, swap)| swap).collect();
    }

    /// Compares rates per wave, so that plans with unequal numbers of waves don't look like a change in use, and at the
    /// same load ([`load_change`]), so that more or fewer rows don't either.
    fn measure_spread(&mut self) {
        let (mut seen, mut counting) = (0.0, 0.0);
        for layer in self.layers.iter_mut().filter(|layer| layer.waves >= FEWEST_WAVES) {
            let experts = layer.counts.len();
            let counts = std::mem::replace(&mut layer.counts, vec![0; experts]);
            let waves = std::mem::take(&mut layer.waves);
            if let Some((waves_before, before)) = &layer.before {
                let (n, m) = (waves as f64, *waves_before as f64);
                if let Some(change) = load_change((n, &counts), (m, before)) {
                    for (&now, &before) in counts.iter().zip(before) {
                        let (now, (before, error)) = (now as f64 / n, at_load(before as f64, m, change));
                        seen += (now - before).powi(2);
                        counting += now / n + error;
                    }
                }
            }
            layer.before = Some((waves, counts));
        }
        if counting > 0.0 {
            self.spread += SPREAD_GAIN * ((seen / counting).max(1.0) - self.spread);
        }
    }

    /// The next swap, if its transfer may start before `until_ns`, when the caller comes back; asked again and again,
    /// it hands out all of them. The port is used one transfer after another at [`PACE`]; of the time it stood idle, at
    /// most one transfer is made up for, whatever its size. A swap that `can_start` refuses keeps its place and
    /// doesn't hold up those behind it.
    pub fn next(&mut self, now_ns: u64, until_ns: u64, can_start: impl FnMut(&Swap) -> bool) -> Option<Swap> {
        if self.port_free_ns >= until_ns {
            return None;
        }
        let at = self.planned.iter().position(can_start)?;
        let mut swap = self.planned[at];
        let transfer_ns = self.layers[swap.layer].experts[swap.admit].bytes * SECOND_NS / PACE;
        swap.start_ns = self.port_free_ns.max(now_ns.saturating_sub(transfer_ns));
        self.port_free_ns = swap.start_ns + transfer_ns;
        self.planned.remove(at);
        self.moving.push(swap);
        Some(swap)
    }

    /// Everything [`Self::next`] hands out until then.
    pub fn take(&mut self, now_ns: u64, until_ns: u64) -> Vec<Swap> {
        std::iter::from_fn(|| self.next(now_ns, until_ns, |_| true)).collect()
    }

    /// Swaps of the last plan that haven't been handed out yet.
    pub fn waiting(&self) -> usize {
        self.planned.len()
    }

    /// Variance of the use from plan to plan, relative to pure counting.
    pub fn spread(&self) -> f64 {
        self.spread
    }

    /// The swap that admits this expert is in the map now, or was given up.
    pub fn finished(&mut self, layer: usize, admit: usize) {
        self.moving.retain(|swap| swap.layer != layer || swap.admit != admit);
    }

    /// Its transfer failed: the expert isn't planned again before [`RETRY_AFTER_NS`] have passed.
    pub fn failed(&mut self, now_ns: u64, layer: usize, admit: usize) {
        self.finished(layer, admit);
        self.paused.push((layer, admit, now_ns + RETRY_AFTER_NS));
    }
}

/// How the load changed between two plans: by which factor `k` the rows of a wave grew, taken from the use itself.
///
/// More rows use every expert in more waves, but in each wave once at most. Of an expert used in a part `p` of the
/// waves a load `k` times as high makes `1 - (1 - p)^k`. `k` is the one with which both plans have the same uses per
/// wave. `None` if there is none: nothing used in one of them, or too few experts used before to compare.
pub(super) fn load_change(now: (f64, &[u64]), before: (f64, &[u64])) -> Option<f64> {
    let per_wave = |(waves, counts): (f64, &[u64])| counts.iter().sum::<u64>() as f64 / waves;
    let (want, had) = (per_wave(now), per_wave(before));
    if want <= 0.0 || had <= 0.0 {
        return None;
    }
    if (want - had).abs() <= 1e-9 * want {
        return Some(1.0);
    }
    let unused: Vec<f64> = before.1.iter().filter(|&&count| count > 0).map(|&count| ln_unused(count as f64, before.0)).collect();
    if want >= unused.len() as f64 {
        return None;
    }
    // Newton's method. The uses per wave grow ever slower with `k`, so from below the root no step passes it; from above
    // a step may, even below zero, and half the way is enough then.
    let mut k = 1.0f64;
    for _ in 0..64 {
        let (uses, slope) = unused.iter().fold((0.0, 0.0), |(uses, slope), &ln| {
            let rest = (k * ln).exp();
            (uses + 1.0 - rest, slope - ln * rest)
        });
        let next = (k + (want - uses) / slope).max(k / 2.0);
        if (next - k).abs() <= 1e-6 * k {
            return Some(next);
        }
        k = next;
    }
    None
}

/// Logarithm of the part of `waves` waves that did not use an expert. One used in all of them counts as missing half a
/// wave, as does one with more uses than waves, which a wave read halfway leaves.
fn ln_unused(count: f64, waves: f64) -> f64 {
    (-(count / waves).min(1.0 - 0.5 / waves)).ln_1p()
}

/// The part of the waves in which an expert would be used that was used `count` times in `waves` waves, at a load `k`
/// times as high, and the variance of that number from counting alone.
fn at_load(count: f64, waves: f64, k: f64) -> (f64, f64) {
    if k == 1.0 || count == 0.0 {
        return (count / waves, count / waves / waves);
    }
    let ln = ln_unused(count, waves);
    let slope = k * ((k - 1.0) * ln).exp();
    (-(k * ln).exp_m1(), slope * slope * -ln.exp_m1() / waves)
}
