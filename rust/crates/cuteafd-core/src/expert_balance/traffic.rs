//! Routes for tests of the balancing loop, drawn from a skewed distribution. Without anything of this crate, so that
//! the tests of the engine's expert cache include this file too.

pub const EXPERTS: usize = 512;
pub const LAYERS: usize = 36;
const TOPK: usize = 10;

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
