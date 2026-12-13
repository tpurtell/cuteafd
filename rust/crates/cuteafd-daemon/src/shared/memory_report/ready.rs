//! Readiness checks shared by families using the allocating planner and target selector.
use crate::shared::inventory::RuntimeInventory;
use anyhow::{Result, ensure};
use cuteafd_loader::placement::planner::{Allocation, Location, Receipt};

pub(crate) fn hash_file(path: &std::path::Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn selector_receipt_key(id: &str) -> Result<String> {
    use anyhow::Context;
    if let Some(key) = id.strip_prefix("selector.sampler.") {
        return Ok(format!(
            "selector.next.sampler.{}",
            cuteafd_core::target_sampler_receipt_key(key)
                .with_context(|| format!("unknown target sampler owner {key}"))?
        ));
    }
    let leaf = id
        .strip_prefix("selector.")
        .context("planned selector owner prefix")?;
    ensure!(
        matches!(leaf, "output" | "landing"),
        "unclassified selector owner {id}"
    );
    Ok(format!("selector.next.{leaf}"))
}

/// Reconcile the shared selector after every lazy owner is reserved, before
/// publishing readiness. It must be allocated on the true vocabulary rank.
pub(crate) fn selector_ready(
    selector: &mut crate::shared::token_io::TokenSelector<'_>,
    physical: &[i32],
    planned: &[cuteafd_loader::placement::planner::Allocation],
) -> Result<()> {
    use crate::shared::memory::receipts::Inventory;
    use cuteafd_loader::placement::planner::{CoordinatorDevices, serving::ServingOwners};
    ensure!(!planned.is_empty(), "selector missing from allocating plan");
    selector.reserve_sampler()?;
    let mut inventory = Inventory::new(
        CoordinatorDevices::new(physical)?,
        "selector",
        ServingOwners::LIFETIME,
        cuteafd_core::memory_layout::Category::Workspace,
        "selector",
    );
    selector.allocation_receipts(&mut inventory, "next")?;
    check_selector(planned, &inventory.receipts)
}

fn check_selector(planned: &[Allocation], receipts: &[Receipt]) -> Result<()> {
    use anyhow::Context;
    let mut actual = std::collections::BTreeMap::new();
    for receipt in receipts
        .iter()
        .filter(|r| r.allocation.location != Location::HOST)
    {
        ensure!(
            actual
                .insert(receipt.allocation.id.as_str(), receipt)
                .is_none(),
            "duplicate selector receipt {}",
            receipt.allocation.id
        );
    }
    for owner in planned
        .iter()
        .filter(|owner| owner.location != Location::HOST)
    {
        let id = selector_receipt_key(&owner.id)?;
        let r = actual
            .remove(id.as_str())
            .with_context(|| format!("missing selector owner {id}"))?;
        ensure!(
            r.address != 0
                && r.allocation.location == owner.location
                && r.allocation.bytes == owner.bytes
                && r.allocation.lifetime == owner.lifetime,
            "selector physical owner differs for {id}"
        );
    }
    ensure!(actual.is_empty(), "unexpected selector owners");
    Ok(())
}

pub(crate) fn check_sample_bounds(
    plan: &cuteafd_loader::placement::planner::ResolvedPlan,
    rank: usize,
    device: i32,
    observed: u64,
    tracked: u64,
) -> Result<()> {
    use cuteafd_loader::placement::planner::{Phase, reconcile_usage};
    let budget = format!("rtx{rank}");
    reconcile_usage(plan, &budget, Phase::Ready, observed)?;
    let charge = plan
        .phases
        .iter()
        .find(|p| p.budget == budget && p.phase == Phase::Ready)
        .ok_or_else(|| anyhow::anyhow!("allocating Ready phase missing"))?;
    let bound = charge
        .owned
        .checked_add(charge.opaque)
        .ok_or_else(|| anyhow::anyhow!("Ready bound overflow"))?;
    ensure!(
        tracked <= bound,
        "Ready device ledger tracked {tracked} B exceeds allocating bound {bound} B on {budget} (gpu {device})"
    );
    tracing::info!(
        rank,
        device,
        observed,
        owned = charge.owned,
        opaque = charge.opaque,
        tracked,
        "measured Ready usage bounded by allocating fit"
    );
    Ok(())
}

/// A real post-load CUDA sample bounds actual occupied bytes and tracked device
/// allocations against the same sampled-baseline allocating fit before
/// signaling readiness, failing closed on any capacity overrun. The allocation
/// ledger also retains every named owner (and shared Ready/First reports emit
/// diagnostic reconciliation provenance). Not a GPU numerical or latency check.
pub(crate) fn check_usage(
    library: &cuteafd_ffi::NativeLibrary,
    physical: &[i32],
    plan: &cuteafd_loader::placement::planner::ResolvedPlan,
) -> Result<()> {
    use crate::shared::inventory::InventoryPhase;
    use cuteafd_ffi::memory_ledger::{self, Space};
    let measured =
        RuntimeInventory::measure(library, physical, InventoryPhase::PostLoad, |_| Ok(()))?;
    let ledger = memory_ledger::snapshot();
    for (rank, gpu) in measured.gpus.iter().enumerate() {
        let observed = gpu
            .total_bytes
            .checked_sub(gpu.free_bytes)
            .ok_or_else(|| anyhow::anyhow!("invalid Ready physical sample"))?;
        let tracked = u64::try_from(ledger.total(Space::Device, gpu.device))?;
        check_sample_bounds(plan, rank, gpu.device, observed, tracked)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::placement::planner::serving::{SelectorOwners, ServingOwners};

    #[test]
    fn selector_checks_every_physical_receipt() -> Result<()> {
        let owners = SelectorOwners {
            location: Location::coordinator(0),
            capacity: 64,
            vocab: 262144,
            device_sampling: true,
        }
        .allocations("selector", ServingOwners::LIFETIME)?;
        let mut actual = owners
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, mut allocation)| {
                allocation.id = selector_receipt_key(&allocation.id)?;
                Ok(Receipt {
                    allocation,
                    address: (i as u64 + 1) << 32,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        check_selector(&owners, &actual)?;
        let index = actual
            .iter()
            .position(|r| r.allocation.id == "selector.next.output")
            .unwrap();
        actual[index].allocation.location = Location::coordinator(1);
        assert!(check_selector(&owners, &actual).is_err());
        actual[index].allocation.location = Location::coordinator(0);
        actual[index].allocation.bytes += 1;
        assert!(check_selector(&owners, &actual).is_err());
        actual.remove(index);
        assert!(check_selector(&owners, &actual).is_err());
        Ok(())
    }

    #[test]
    fn selector_keys_follow_generic_allocating_recipe_not_family_private_prefix() -> Result<()> {
        for (rank, rows) in [(0, 16), (1, 64)] {
            let owners = SelectorOwners {
                location: Location::coordinator(rank),
                capacity: rows,
                vocab: 262144,
                device_sampling: true,
            }
            .allocations("selector", ServingOwners::LIFETIME)?;
            let keys = owners
                .iter()
                .map(|owner| selector_receipt_key(&owner.id))
                .collect::<Result<std::collections::BTreeSet<_>>>()?;
            assert_eq!(keys.len(), owners.len());
            assert!(
                keys.contains("selector.next.output") && keys.contains("selector.next.landing")
            );
            assert!(
                keys.iter()
                    .filter(|s| s.starts_with("selector.next.sampler."))
                    .count()
                    > 1
            );
            assert!(owners.iter().all(|o| o.lifetime == ServingOwners::LIFETIME));
            assert!(selector_receipt_key("selector.next.output").is_err());
        }
        Ok(())
    }
}
