//! Every allocation that the engine and its host side really made, under its name in the memory plan, so that a start
//! can compare plan and reality.
use anyhow::{bail, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_placement::placement::planner::{self, Allocation, CoordinatorDevices, Location, Phase, Receipt, ResolvedPlan};
use std::collections::BTreeMap;

/// Owners that are checked where they are made, and whose allocations this list cannot see:
/// - `selector.`: the scheduler's token selector (`Backend::selector_ready`).
/// - `host.prefix.`: the pinned host copies of the prefix cache, bounded by the plan.
/// - `ling33/vision.`: the vision tower, checked against its admitted bytes when it loads.
/// - `ling33.spark.`: what the Spark workers allocate, checked when the link to them is made.
/// - `expert-usage.history`: a bounded ring on the host heap.
const EXTERNAL_OWNER_PREFIXES: [&str; 5] = ["selector.", "host.prefix.", "ling33/vision.", "ling33.spark.", "expert-usage.history"];

fn is_external_owner(allocation: &Allocation) -> bool {
    EXTERNAL_OWNER_PREFIXES.iter().any(|prefix| if prefix.ends_with('.') { allocation.id.starts_with(prefix) } else { allocation.id == *prefix })
}

/// One allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Owner {
    /// As the plan calls it.
    pub id: String,
    /// The card that it is really on, as CUDA counts them. None for pinned host memory.
    pub card: Option<i32>,
    pub address: u64,
    pub bytes: u64,
}

impl Owner {
    pub fn device(id: impl Into<String>, buffer: Buffer) -> Self {
        Self { id: id.into(), card: Some(buffer.device_id), address: buffer.ptr as u64, bytes: buffer.bytes as u64 }
    }
}

/// Compares `owners` and the receipts of `others` (drafter, prefix marks) on `devices` with `plan`: nothing is missing or too
/// much, and every size, location, lifetime, category, group and address is the planned one.
///
/// Buffers that take turns while loading are freed by now. They count in the plan's peak, but no list of what is in use
/// can show them, and the shared comparison would call them missing.
pub fn check(owners: Vec<Owner>, others: Vec<Receipt>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
    // The names of the experts' weights have the device in them, and the plan counts the cards from 0.
    let devices = CoordinatorDevices::new(devices)?;
    let mut plan = devices.remap_plan_weight_arenas(plan)?;
    let order = plan.facts.phase_order;
    plan.facts.sequential.retain(|group| group.members.iter().any(|member| order.at_or_before(Phase::Ready, member.lifetime.last)));
    let plan = &plan;
    let mut all = receipts(owners, plan, devices)?;
    all.extend(others);
    all.extend(external_standins(plan));
    planner::reconcile(plan, Phase::Ready, &all).context("Ling-3.3's memory differs from its plan")
}

/// Stand-ins for the owners of [`EXTERNAL_OWNER_PREFIXES`] alone.
fn external_standins(plan: &ResolvedPlan) -> Vec<Receipt> {
    let live = plan.facts.allocations.iter().filter(|allocation| allocation.lifetime.contains(Phase::Ready, plan.facts.phase_order));
    let (views, backings) = live.filter(|allocation| is_external_owner(allocation)).partition::<Vec<_>, _>(|allocation| allocation.view.is_some());
    // Far above every real address and apart from each other.
    let mut out = backings.into_iter().enumerate().map(|(n, allocation)| Receipt { allocation: allocation.clone(), address: (n as u64 + 1) << 48 })
        .collect::<Vec<_>>();
    // A view lies inside of its allocation.
    let views = views.into_iter().filter_map(|allocation| {
        let view = allocation.view.as_ref()?;
        let backing = out.iter().find(|backing| backing.allocation.id == view.backing)?;
        Some(Receipt { allocation: allocation.clone(), address: backing.address + view.offset })
    }).collect::<Vec<_>>();
    out.extend(views);
    out
}

/// `owners` as the shared comparison with `plan` takes them. Refuses an allocation that the plan does not know.
fn receipts(owners: Vec<Owner>, plan: &ResolvedPlan, devices: CoordinatorDevices<'_>) -> Result<Vec<Receipt>> {
    let planned = plan.facts.allocations.iter().map(|allocation| (allocation.id.as_str(), allocation)).collect::<BTreeMap<_, _>>();
    let unknown = owners.iter().filter(|owner| !planned.contains_key(owner.id.as_str())).map(|owner| owner.id.as_str()).collect::<Vec<_>>();
    if !unknown.is_empty() { bail!("Ling-3.3's memory plan has no {}", unknown.join(", ")); }
    owners.into_iter().map(|owner| {
        let mut allocation = planned[owner.id.as_str()].clone();
        (allocation.location, allocation.bytes) = (owner.card.map_or(Ok(Location::PINNED), |card| devices.location(card))?, owner.bytes);
        Ok(Receipt { allocation, address: owner.address })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::Lifetime;

    #[test]
    fn only_the_listed_owners_get_a_stand_in() {
        let alloc = |id: &str| Allocation::buffer(id, Location::coordinator(0), 256, Lifetime::RESIDENT, Category::Workspace, "test");
        for external in ["selector.output", "host.prefix.0", "ling33/vision.candidate0.copy0", "ling33.spark.0.experts.0", "expert-usage.history"] {
            assert!(is_external_owner(&alloc(external)), "{external}");
        }
        for owned in ["ling33.r0.kda.state", "ling33.cache.0.kv", "ling33.scratch.0", "ling33.step.0", "ling33/draft/0", "expert-usage.gpu0.counters",
            "expert-usage.history.extra"] {
            assert!(!is_external_owner(&alloc(owned)), "{owned}");
        }
    }
}
