//! Rules of the expert balancing loop (#1649), without I/O: which experts lie on the card ([`Residency`]),
//! and which of those the card computes in decode while the Sparks compute the rest ([`Share`]).
//!
//! A layer is done when the card and the Sparks both are, so the most used experts on the card can make the
//! card the slower side. Both rules learn from the running waves only; nothing here knows a model, a quant or
//! the number of cards and Sparks. The caller passes in every time and carries out what comes back. "Layer"
//! is an index into the layers of the loop, and expert sets are the words of
//! [`crate::expert_cache::build_resident_bitset`].

mod residency;
mod share;

pub use residency::{Expert, Residency, Swap};
pub use share::{Finish, Observation, Share};

#[cfg(test)]
mod machine;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod traffic;

/// Where the experts of one layer lie now.
#[derive(Debug, Clone, Copy)]
pub struct Placement<'a> {
    /// On the card.
    pub resident: &'a [u64],
    /// On the Sparks; today all of them. A resident that isn't is always computed on the card and never evicted:
    /// this version plans no way back to the Sparks.
    pub on_sparks: &'a [u64],
}

impl Placement<'_> {
    /// What the card computes if it shall compute `wanted`: the residents among them, and always those that no
    /// Spark holds.
    pub fn on_card(&self, wanted: &[u64]) -> Vec<u64> {
        let words = self.resident.iter().zip(self.on_sparks).zip(wanted);
        words.map(|((resident, on_sparks), wanted)| resident & (wanted | !on_sparks)).collect()
    }
}

const SECOND_NS: u64 = 1_000_000_000;

/// Decode waves the use of an expert is averaged over. In waves, so that prefill and idle time erase nothing;
/// 250 waves are a few hundred tokens of every request, about as long as a text keeps its topic.
const WINDOW_WAVES: f64 = 250.0;

/// In how many of the last decode waves each expert was used, fading over [`WINDOW_WAVES`].
#[derive(Clone)]
pub struct UseWindow {
    layers: Vec<LayerUse>,
}

#[derive(Clone)]
struct LayerUse {
    waves: f64,
    uses: Vec<f64>,
}

impl UseWindow {
    fn new(layers: usize, experts: usize) -> Self {
        Self { layers: (0..layers).map(|_| LayerUse { waves: 0.0, uses: vec![0.0; experts] }).collect() }
    }

    /// Waves read together count as if they had come one by one, each with an equal part of `counts`: how often the
    /// counters are read changes nothing.
    /// The use of every expert of a layer.
    pub fn uses(&self, layer: usize) -> &[f64] {
        &self.layers[layer].uses
    }

    fn observe(&mut self, layer: usize, waves: u64, counts: &[(usize, u64)]) {
        let layer = &mut self.layers[layer];
        let (fade, one) = ((-(waves as f64) / WINDOW_WAVES).exp(), (-1.0 / WINDOW_WAVES).exp());
        // Mean of `one`, `one`^2, ..., `one`^waves; exactly `one` for a single wave.
        let new = if waves == 0 { 1.0 } else { one * ((1.0 - fade) / (waves as f64 * (1.0 - one))) };
        layer.uses.iter_mut().for_each(|uses| *uses *= fade);
        for &(expert, count) in counts {
            layer.uses[expert] += count as f64 * new;
        }
        layer.waves = layer.waves * fade + waves as f64 * new;
    }
}

fn contains(set: &[u64], expert: usize) -> bool {
    set[expert / 64] >> (expert % 64) & 1 != 0
}

fn members(set: &[u64]) -> impl Iterator<Item = usize> + '_ {
    set.iter().enumerate().flat_map(|(index, &word)| {
        let rest = |word: &u64| Some(word & (word - 1)).filter(|&rest| rest != 0);
        std::iter::successors(Some(word).filter(|&word| word != 0), rest)
            .map(move |word| index * 64 + word.trailing_zeros() as usize)
    })
}
