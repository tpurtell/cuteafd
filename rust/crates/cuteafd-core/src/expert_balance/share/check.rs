//! For a check of the sets the rule chooses (`--map-lossless`): a start that leaves it something to decide, and what it
//! knows. No server calls any of this, and no decision depends on it.

use super::{members, Placement, Share};

impl Share {
    /// Before the first step: of every word of the residents of `layer` the card computes only `on_card`. As with any share,
    /// those that no Spark holds stay with it. `uses` is the use of every expert, as in [`Self::step`].
    pub fn start_with(&mut self, layer: usize, on_card: impl Fn(u64) -> u64, placement: &Placement, uses: &[f64]) {
        assert!(self.group.is_none(), "the rule has already begun");
        let on_card = placement.on_card(&placement.resident.iter().map(|&word| on_card(word)).collect::<Vec<_>>());
        let used = |experts: &[u64]| members(experts).map(|expert| uses[expert]).sum::<f64>();
        let all = used(placement.resident);
        let layer = &mut self.layers[layer];
        layer.want = if all > 0.0 { used(&on_card) / all } else { 1.0 };
        layer.to_sparks = placement.resident.iter().zip(&on_card).map(|(resident, on_card)| resident & !on_card).collect();
    }

    /// Whether the rule knows how long the Sparks take for a single expert. Until then a wave without a Spark route
    /// moves nothing.
    pub fn trip_known(&self) -> bool {
        self.sparks.trip_us(1.0).is_some()
    }
}
