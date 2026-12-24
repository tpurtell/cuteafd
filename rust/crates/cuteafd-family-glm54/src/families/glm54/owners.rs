//! Every allocation that the engine, its host side and the prefix cache really made, under its name in the memory plan, so
//! that a start can compare plan and reality. The Sparks' link, the drafter, the token selector and the vision tower report
//! theirs themselves.
use crate::shared::memory::receipts::Inventory;
use anyhow::{bail, Context, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_glm54::families::glm54::placement::route_check;
use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Device, Domain, Lifetime, Location, Receipt, ResolvedPlan};
use std::collections::BTreeMap;

/// One allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Owner {
    /// As the plan calls it.
    pub id: String,
    /// None for pinned host memory.
    pub gpu: Option<usize>,
    pub address: u64,
    pub bytes: u64,
}

impl Owner {
    pub fn device(id: impl Into<String>, gpu: usize, buffer: Buffer) -> Self {
        Self { id: id.into(), gpu: Some(gpu), address: buffer.ptr as u64, bytes: buffer.bytes as u64 }
    }

    fn location(&self) -> Location { self.gpu.map_or(Location::PINNED, |gpu| Location::coordinator(gpu as u8)) }
}

/// The experts on the cards, which hold `layers` layers, from what `list` finds.
pub fn experts(devices: &[i32], layers: usize, list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
    let mut inventory = Inventory::new(CoordinatorDevices::new(devices)?, "experts", Lifetime::RESIDENT, Category::Workspace, "experts");
    list(&mut inventory)?;
    let mut out = Vec::new();
    for Receipt { allocation, address } in inventory.receipts {
        if allocation.view.is_some() || allocation.location == Location::HOST { continue; }
        let id = &allocation.id;
        let gpu = match allocation.location { Location { device: Device::Coordinator(gpu), domain: Domain::Device } => Some(usize::from(gpu)), _ => None };
        let owner = |id: String| Owner { id, gpu, address, bytes: allocation.bytes };
        if allocation.group == "weight arena" { out.push(owner(id.clone())); continue; }
        if let Some((_, check)) = id.split_once(".checks.") {
            // The slot, the layer, from the second call on its number, and the GPU.
            let numbers = check.split('.').filter(|part| *part != "call").map(str::parse).collect::<Result<Vec<usize>, _>>()
                .with_context(|| format!("{id} is no route check"))?;
            out.push(owner(match numbers[..] {
                [slot, layer, gpu] => route_check(gpu, slot, layer, 0),
                [slot, layer, call, gpu] => route_check(gpu, slot, layer, call),
                _ => bail!("{id} is no route check"),
            }));
            continue;
        }
        let Some(gpu) = gpu else { bail!("{id} is on no card") };
        out.push(owner(match id.split_once(".peer.") {
            Some((_, name)) => format!("glm54.routes.{gpu}.{name}.{layers}"),
            None if id.ends_with(".output") => format!("glm54.experts.{gpu}.output.{layers}"),
            None => format!("glm54.experts.{gpu}.scratch.{layers}"),
        }));
    }
    Ok(out)
}

/// `owners` as the shared comparison with `plan` takes them. Refuses an allocation that the plan does not know.
pub fn receipts(owners: Vec<Owner>, plan: &ResolvedPlan) -> Result<Vec<Receipt>> {
    let planned = plan.facts.allocations.iter().map(|allocation| (allocation.id.as_str(), allocation)).collect::<BTreeMap<_, _>>();
    let unknown = owners.iter().filter(|owner| !planned.contains_key(owner.id.as_str())).map(|owner| owner.id.as_str()).collect::<Vec<_>>();
    if !unknown.is_empty() { bail!("GLM-5.4's memory plan has no {}", unknown.join(", ")); }
    Ok(owners.into_iter().map(|owner| {
        let mut allocation = planned[owner.id.as_str()].clone();
        (allocation.location, allocation.bytes) = (owner.location(), owner.bytes);
        Receipt { allocation, address: owner.address }
    }).collect())
}
