//! Every allocation that the engine and its host side really made, under its name in the memory plan, so that a start
//! can compare plan and reality.
use crate::shared::memory::{owners::{arena_roots, Names}, receipts::Inventory};
use anyhow::Result;
use cuteafd_loader_ling33::families::ling33::placement::route_check;
use cuteafd_loader_placement::placement::planner::{Receipt, ResolvedPlan};

pub use crate::shared::memory::owners::Owner;

/// Owners that are checked where they are made, and whose allocations this list cannot see:
/// - `selector.`: the scheduler's token selector (`Backend::selector_ready`).
/// - `host.prefix.`: the pinned host copies of the prefix cache, bounded by the plan.
/// - `ling33.vision.`: the vision tower, checked against its admitted bytes when it loads.
/// - `ling33.spark.`: what the Spark workers allocate, checked when the link to them is made.
/// - `expert-usage.history`: a bounded ring on the host heap.
const NAMES: Names = Names {
    family: "Ling-3.3",
    id: "ling33",
    external: &["selector.", "host.prefix.", "ling33.vision.", "ling33.spark.", "expert-usage.history"],
    route_check: Some(route_check),
};

/// The experts on the cards, which hold `layers` layers, from what `list` finds. The two packages of a card share their
/// scratch and their output.
pub fn experts(devices: &[i32], layers: usize, list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
    NAMES.experts(devices, layers, list)
}

/// Compares `owners` and what the drafter has allocated (`draft`) on `devices` with `plan`, which has the arena of the
/// drafter's weights as one owner.
pub fn check(owners: Vec<Owner>, draft: Vec<Receipt>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
    NAMES.check(owners, || arena_roots(draft), plan, devices)
}

#[cfg(test)]
pub(super) fn is_external(owner: &cuteafd_loader_placement::placement::planner::Allocation) -> bool {
    NAMES.is_external(owner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Location};

    #[test]
    fn only_the_listed_owners_get_a_stand_in() {
        let alloc = |id: &str| Allocation::buffer(id, Location::coordinator(0), 256, Lifetime::RESIDENT, Category::Workspace, "test");
        for external in ["selector.output", "host.prefix.0", "ling33.spark.0.experts.0", "expert-usage.history"] {
            assert!(NAMES.is_external(&alloc(external)), "{external}");
        }
        for owned in ["ling33.r0.kda.state", "ling33.cache.0.kv", "ling33.scratch.0", "ling33.step.0", "ling33/draft/0", "expert-usage.gpu0.counters",
            "expert-usage.history.extra"] {
            assert!(!NAMES.is_external(&alloc(owned)), "{owned}");
        }
    }
}
