//! Every allocation that a launch really made, under its name in the memory plan, so that a start can compare plan and
//! reality. A family gives its names ([`Names`]) and lists its owners; the comparison is the same for all.
use super::receipts::Inventory;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_placement::placement::planner::{self, Allocation, CoordinatorDevices, Device, Domain, Lifetime, Location, Phase, Receipt, ResolvedPlan};
use std::collections::BTreeMap;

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

/// Stands for the address of several allocations that the plan counts as one: far above every real one.
const SCATTERED: u64 = 1 << 62;

/// Validates weight-arena views inside `receipts` against their backing arena root and strips only those views, because the
/// plan models the draft weight arena as one root allocation while retaining every standalone draft, workspace, upload,
/// host, and remote-bridge allocation as an exact physical receipt.
pub fn arena_roots(receipts: Vec<Receipt>) -> Result<Vec<Receipt>> {
    let (views, roots): (Vec<_>, Vec<_>) = receipts.into_iter().partition(|receipt| receipt.allocation.view.is_some());
    let backings: BTreeMap<&str, &Receipt> = roots.iter()
        .filter(|receipt| receipt.allocation.group == "weight arena")
        .map(|receipt| (receipt.allocation.id.as_str(), receipt))
        .collect();
    for view in views {
        let info = view.allocation.view.as_ref().expect("partitioned views");
        let backing = backings.get(info.backing.as_str())
            .with_context(|| format!("draft view {} references unknown weight arena {}", view.allocation.id, info.backing))?;
        ensure!(view.allocation.location == backing.allocation.location
            && view.allocation.lifetime == backing.allocation.lifetime
            && backing.address.checked_add(info.offset) == Some(view.address)
            && info.offset.checked_add(view.allocation.bytes).is_some_and(|end| end <= backing.allocation.bytes),
            "draft view {} lies outside weight arena {}", view.allocation.id, info.backing);
    }
    Ok(roots)
}

/// How a family's plan names things.
pub struct Names {
    /// The family, as errors call it.
    pub family: &'static str,
    /// The first part of its owners' names.
    pub id: &'static str,
    /// Owners that are checked where they are made, and whose allocations no list of the family can see. One that ends in
    /// a dot is the beginning of a name, any other a whole name.
    pub external: &'static [&'static str],
    /// The plan's name of a route check on GPU, slot, layer and call, if the family's cards keep them.
    pub route_check: Option<fn(usize, usize, usize, usize) -> String>,
}

impl Names {
    pub fn is_external(&self, allocation: &Allocation) -> bool {
        self.external.iter().any(|prefix| if prefix.ends_with('.') { allocation.id.starts_with(prefix) } else { allocation.id == *prefix })
    }

    /// The experts on the cards, which hold `layers` layers, from what `list` finds. Their programs keep many small buffers,
    /// of which the plan has the sum. A card may run several packages: they share scratch buffers and the output, which
    /// each of them lists and which count once.
    pub fn experts(&self, devices: &[i32], layers: usize, list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
        let family = self.id;
        let mut inventory = Inventory::new(CoordinatorDevices::new(devices)?, "experts", Lifetime::RESIDENT, Category::Workspace, "experts");
        list(&mut inventory)?;
        let (mut out, mut scratch, mut seen) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
        for Receipt { allocation, address } in inventory.receipts {
            if allocation.view.is_some() || allocation.location == Location::HOST { continue; }
            let id = &allocation.id;
            let gpu = match allocation.location { Location { device: Device::Coordinator(gpu), domain: Domain::Device } => Some(usize::from(gpu)), _ => None };
            let owner = |id: String| Owner { id, card: gpu.map(|gpu| devices[gpu]), address, bytes: allocation.bytes };
            if allocation.group == "weight arena" { out.push(owner(id.clone())); continue; }
            if let Some((_, check)) = id.split_once(".checks.") {
                let name = self.route_check.with_context(|| format!("{}'s plan has no route checks, and its cards have {id}", self.family))?;
                // The slot, the layer, from the second call on its number, and the GPU.
                let numbers = check.split('.').filter(|part| *part != "call").map(str::parse).collect::<Result<Vec<usize>, _>>()
                    .with_context(|| format!("{id} is no route check"))?;
                out.push(owner(match numbers[..] {
                    [slot, layer, gpu] => name(gpu, slot, layer, 0),
                    [slot, layer, call, gpu] => name(gpu, slot, layer, call),
                    _ => bail!("{id} is no route check"),
                }));
                continue;
            }
            let Some(gpu) = gpu else { bail!("{id} is on no card") };
            // The names below are made from the card, so a wrong one has to be found here.
            let rank = id.split_once(".rank.").and_then(|(_, rest)| rest.split('.').next()).with_context(|| format!("{id} names no GPU"))?;
            ensure!(rank == gpu.to_string(), "{id} is on GPU {gpu}");
            // None for scratch, of which the plan has the sum.
            let name = match id.split_once(".peer.") {
                Some((_, name)) => Some(format!("{family}.routes.{gpu}.{name}.{layers}")),
                None if id.ends_with(".output") => Some(format!("{family}.experts.{gpu}.output.{layers}")),
                None => None,
            };
            // Another package's receipt for the same buffer has to have its size and its use.
            if let Some((first, bytes, used_as)) = seen.get(&(gpu, address)) {
                ensure!((*bytes, used_as) == (allocation.bytes, &name),
                    "{first} ({bytes} bytes) and {id} ({} bytes) are one buffer on GPU {gpu}, with another size or use", allocation.bytes);
                continue;
            }
            seen.insert((gpu, address), (id.clone(), allocation.bytes, name.clone()));
            match name {
                Some(name) => out.push(owner(name)),
                None => *scratch.entry(gpu).or_insert(0) += allocation.bytes,
            }
        }
        out.extend(scratch.into_iter().map(|(gpu, bytes)| Owner { id: format!("{family}.experts.{gpu}.scratch.{layers}"), card: Some(devices[gpu]), address: SCATTERED, bytes }));
        Ok(out)
    }

    /// Compares `owners` and the receipts that `others` gives, once the owners all have a name in the plan, on `devices` with `plan`: nothing is missing or too much, and every
    /// size, location, lifetime, category, group and address is the planned one. Only the external owners get a stand-in.
    ///
    /// Buffers that take turns while loading are freed by now. They count in the plan's peak, but no list of what is in use
    /// can show them, and the comparison would call them missing.
    pub fn check(&self, owners: Vec<Owner>, others: impl FnOnce() -> Result<Vec<Receipt>>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
        // The names of the experts' and drafter's weights have the device in them, and the plan counts the cards from 0.
        let devices = CoordinatorDevices::new(devices)?;
        let mut plan = devices.remap_plan_weight_arenas(plan)?;
        let order = plan.facts.phase_order;
        plan.facts.sequential.retain(|group| group.members.iter().any(|member| order.at_or_before(Phase::Ready, member.lifetime.last)));
        let plan = &plan;
        let mut all = self.receipts(owners, plan, devices)?;
        all.extend(others()?);
        all.extend(self.external_standins(plan));
        planner::reconcile(plan, Phase::Ready, &all).with_context(|| format!("{}'s memory differs from its plan", self.family))
    }

    /// Stand-ins for the external owners alone.
    fn external_standins(&self, plan: &ResolvedPlan) -> Vec<Receipt> {
        let live = plan.facts.allocations.iter().filter(|allocation| allocation.lifetime.contains(Phase::Ready, plan.facts.phase_order));
        let (views, backings) = live.filter(|allocation| self.is_external(allocation)).partition::<Vec<_>, _>(|allocation| allocation.view.is_some());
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

    /// `owners` as the comparison with `plan` takes them. Refuses an allocation that the plan does not know.
    fn receipts(&self, owners: Vec<Owner>, plan: &ResolvedPlan, devices: CoordinatorDevices<'_>) -> Result<Vec<Receipt>> {
        let planned = plan.facts.allocations.iter().map(|allocation| (allocation.id.as_str(), allocation)).collect::<BTreeMap<_, _>>();
        let unknown = owners.iter().filter(|owner| !planned.contains_key(owner.id.as_str())).map(|owner| owner.id.as_str()).collect::<Vec<_>>();
        if !unknown.is_empty() { bail!("{}'s memory plan has no {}", self.family, unknown.join(", ")); }
        owners.into_iter().map(|owner| {
            let mut allocation = planned[owner.id.as_str()].clone();
            (allocation.location, allocation.bytes) = (owner.card.map_or(Ok(Location::PINNED), |card| devices.location(card))?, owner.bytes);
            Ok(Receipt { allocation, address: owner.address })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: Names = Names { family: "Test", id: "test", external: &["selector.", "expert-usage.history"], route_check: None };

    fn on_card(inventory: &mut Inventory<'_>, name: &str, address: usize, bytes: usize) -> Result<()> {
        inventory.device(name, Buffer { ptr: address as *mut _, bytes, device_id: 7, flags: 0 })
    }

    /// Two packages on one card list the scratch and the output they share; the plan has each once.
    #[test]
    fn what_two_packages_share_on_a_card_counts_once() -> Result<()> {
        let owners = NAMES.experts(&[7], 3, |inventory| {
            for package in ["plain", "clamp10"] {
                on_card(inventory, &format!("{package}.rank.0.shared.scratch"), 0x1000, 640)?;
                on_card(inventory, &format!("{package}.rank.0.output"), 0x4000, 512)?;
            }
            on_card(inventory, "plain.rank.0.storage.0", 0x2000, 48)?;
            on_card(inventory, "clamp10.rank.0.storage.0", 0x3000, 64)
        })?;
        let found = owners.iter().map(|owner| (owner.id.as_str(), owner.card, owner.bytes)).collect::<Vec<_>>();
        assert_eq!(found, [("test.experts.0.output.3", Some(7), 512), ("test.experts.0.scratch.3", Some(7), 640 + 48 + 64)]);
        Ok(())
    }

    /// One address with two sizes or two uses is no shared buffer: counting it once would hide what the plan lacks.
    #[test]
    fn a_shared_buffer_has_one_size_and_one_use() {
        for (second, bytes) in [("clamp10.rank.0.output", 256), ("clamp10.rank.0.storage.0", 512), ("clamp10.rank.0.peer.ids", 512)] {
            let error = NAMES.experts(&[7], 3, |inventory| {
                on_card(inventory, "plain.rank.0.output", 0x4000, 512)?;
                on_card(inventory, second, 0x4000, bytes)
            }).unwrap_err().to_string();
            assert!(error.contains("plain.rank.0.output (512 bytes)") && error.contains(&format!("{second} ({bytes} bytes)")), "{error}");
        }
    }

    #[test]
    fn owners_that_fit_no_name_are_refused() {
        let wrong_gpu = NAMES.experts(&[7], 1, |inventory| on_card(inventory, "plain.rank.1.storage.0", 0x1000, 8)).unwrap_err();
        assert!(wrong_gpu.to_string().contains("is on GPU 0"), "{wrong_gpu:#}");
        let check = NAMES.experts(&[7], 1, |inventory| on_card(inventory, "plain.checks.0.4.0", 0x1000, 8)).unwrap_err();
        assert!(check.to_string().contains("Test's plan has no route checks"), "{check:#}");
    }

    #[test]
    fn a_whole_name_and_the_beginning_of_one_are_external() {
        let alloc = |id: &str| Allocation::buffer(id, Location::coordinator(0), 256, Lifetime::RESIDENT, Category::Workspace, "test");
        for external in ["selector.output", "expert-usage.history"] { assert!(NAMES.is_external(&alloc(external)), "{external}"); }
        for owned in ["selector", "expert-usage.history.extra", "test.scratch.0"] { assert!(!NAMES.is_external(&alloc(owned)), "{owned}"); }
    }
}
