//! Expert slots as the planner solves them, in any weight format (#1774).
//!
//! The planner fills [`SolvedSlots`] from the pool sizes. Whoever builds the pools checks them against the real layouts and
//! takes them or refuses; it neither parses options nor changes a count.

use std::collections::BTreeMap;

/// One expert's slot on one TP rank.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotShape {
    /// From one slot to the next, a multiple of `alignment`. Without guards and padding that the arena has only once.
    pub bytes: u64,
    pub alignment: u64,
    /// Everything else that two slots must share to take each other's experts, in an order the format fixes: a tag of the
    /// format, packing, shard widths, projections, offsets of scales and other metadata. In full, never a hash.
    pub layout: Vec<u64>,
}

/// Experts of one class can take each other's place, on the cards and on the Sparks.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotClass {
    /// By TP rank of the cards. Their slots may be padded where those of the Sparks are not.
    pub cards: Vec<SlotShape>,
    /// By TP rank within a group of Sparks.
    pub sparks: Vec<SlotShape>,
}

/// Slots that can stand in for each other.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotPool {
    /// As the family counts the layers it pages.
    pub layer: usize,
    /// The group of Sparks (EP rank) whose experts these are, also if the Sparks hold every expert; 0 if there is one or none.
    pub group: usize,
    pub class: SlotClass,
}

/// How many experts a pool has and where there is room for them. All TP ranks of a side hold the same experts, each its
/// shard, so one number stands for all of them.
///
/// If the Sparks hold every expert, the cards' slots may serve any group while the server runs. Then only the sum of `cards`
/// over the groups is fixed, and the same goes for `free_on_cards`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotCounts {
    pub experts: usize,
    /// Residents on the cards.
    pub cards: usize,
    /// Residents on the Sparks.
    pub sparks: usize,
    /// Slots kept free beyond `cards`, for experts on their way to the cards.
    pub free_on_cards: usize,
    /// Slots kept free beyond `sparks`, for experts on their way back.
    pub free_on_sparks: usize,
}

impl SlotCounts {
    /// Experts without a place. Free slots do not count: an expert on its way needs the place it leaves until it has arrived.
    pub fn missing(&self) -> usize { self.experts.saturating_sub(self.cards.saturating_add(self.sparks)) }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SolvedSlots {
    pub pools: BTreeMap<SlotPool, SlotCounts>,
    /// By Spark: workspace for bringing experts back into its own packing, one after the other. No part of any slot.
    pub repack_bytes: Vec<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(bytes: u64, layout: &[u64]) -> SlotShape { SlotShape { bytes, alignment: 256, layout: layout.to_vec() } }

    #[test]
    fn only_slots_alike_on_both_sides_share_a_pool() {
        let class = |card: &[u64], spark: &[u64]| SlotClass { cards: vec![shape(4096, card)], sparks: vec![shape(2048, spark); 2] };
        let pool = |group, class| SlotPool { layer: 3, group, class };
        let keys = [
            pool(0, class(&[1, 8], &[1, 8])),
            // The same bytes in another layout, on either side; another group.
            pool(0, class(&[1, 8], &[1, 6])),
            pool(0, class(&[1, 6], &[1, 8])),
            pool(1, class(&[1, 8], &[1, 8])),
        ];
        let mut solved = SolvedSlots::default();
        for (experts, key) in keys.iter().enumerate() {
            assert!(solved.pools.insert(key.clone(), SlotCounts { experts, ..Default::default() }).is_none());
        }
        for (experts, key) in keys.iter().enumerate() { assert_eq!(solved.pools[key].experts, experts); }
    }

    #[test]
    fn free_slots_are_no_place() {
        let missing = |cards, sparks| SlotCounts { experts: 64, cards, sparks, free_on_cards: 2, free_on_sparks: 1 }.missing();
        assert_eq!((missing(64, 0), missing(0, 64), missing(16, 64), missing(16, 48)), (0, 0, 0, 0));
        assert_eq!((missing(16, 47), missing(0, 0), missing(usize::MAX, 1)), (1, 64, 0));
    }
}
