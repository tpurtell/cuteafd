//! Every allocation that the engine, its host side and the prefix cache really made, under its name in the memory plan, so
//! that a start can compare plan and reality.
use crate::shared::memory::receipts::Inventory;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_glm54::families::glm54::placement::route_check;
use cuteafd_loader_placement::placement::planner::{self, CoordinatorDevices, Device, Domain, Lifetime, Location, Phase, Receipt, ResolvedPlan};
use std::collections::BTreeMap;

/// Parts of GLM-5.4's plan whose allocations nobody lists here. Neither are the ones that other parts of the server plan, for
/// example the vision tower and the token selector.
const ELSEWHERE: [&str; 4] = ["glm54.draft.", "glm54.spark", "glm54.mount", "glm54.graphs"];

/// The counters of the routes, which are listed here. Their history on the host is no single allocation.
const USAGE: &str = "expert-usage.gpu";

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

/// The experts on the cards, which hold `layers` layers, from what `list` finds. Their programs keep many small buffers, of
/// which the plan has the sum.
pub fn experts(devices: &[i32], layers: usize, list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
    let mut inventory = Inventory::new(CoordinatorDevices::new(devices)?, "experts", Lifetime::RESIDENT, Category::Workspace, "experts");
    list(&mut inventory)?;
    let (mut out, mut scratch) = (Vec::new(), BTreeMap::new());
    for Receipt { allocation, address } in inventory.receipts {
        if allocation.view.is_some() || allocation.location == Location::HOST { continue; }
        let id = &allocation.id;
        let gpu = match allocation.location { Location { device: Device::Coordinator(gpu), domain: Domain::Device } => Some(usize::from(gpu)), _ => None };
        let owner = |id: String| Owner { id, card: gpu.map(|gpu| devices[gpu]), address, bytes: allocation.bytes };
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
        // The names below are made from the card, so a wrong one has to be found here.
        let rank = id.split_once(".rank.").and_then(|(_, rest)| rest.split('.').next()).with_context(|| format!("{id} names no GPU"))?;
        ensure!(rank == gpu.to_string(), "{id} is on GPU {gpu}");
        out.push(owner(match id.split_once(".peer.") {
            Some((_, name)) => format!("glm54.routes.{gpu}.{name}.{layers}"),
            None if id.ends_with(".output") => format!("glm54.experts.{gpu}.output.{layers}"),
            None => {
                *scratch.entry(gpu).or_insert(0) += allocation.bytes;
                continue;
            }
        }));
    }
    out.extend(scratch.into_iter().map(|(gpu, bytes)| Owner { id: format!("glm54.experts.{gpu}.scratch.{layers}"), card: Some(devices[gpu]), address: SCATTERED, bytes }));
    Ok(out)
}

/// Compares `owners`, all that the engine, its host side and the prefix cache have allocated on `devices`, with `plan`:
/// nothing is missing or too much, and every size and place is the planned one. What is not listed here counts as planned.
///
/// Buffers that take turns while loading, like the sources of the FP8 drafter, are freed by now. They count in the plan's
/// peak, but no list of what is in use can show them, and the shared comparison would call them missing.
pub fn check(owners: Vec<Owner>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
    // The names of the experts' weights have the device in them, and the plan counts the cards from 0.
    let devices = CoordinatorDevices::new(devices)?;
    let mut plan = devices.remap_plan_weight_arenas(plan)?;
    let order = plan.facts.phase_order;
    plan.facts.sequential.retain(|group| group.members.iter().any(|member| order.at_or_before(Phase::Ready, member.lifetime.last)));
    let plan = &plan;
    let mut all = receipts(owners, plan, devices)?;
    all.extend(others(plan));
    planner::reconcile(plan, Phase::Ready, &all).context("GLM-5.4's memory differs from its plan")
}

/// Stand-ins for the rest of `plan`, as planned.
fn others(plan: &ResolvedPlan) -> Vec<Receipt> {
    let live = plan.facts.allocations.iter().filter(|allocation| allocation.lifetime.contains(Phase::Ready, plan.facts.phase_order));
    let (views, backings) = live.filter(|allocation| !allocation.id.starts_with("glm54.") || ELSEWHERE.iter().any(|name| allocation.id.starts_with(name)))
        .filter(|allocation| allocation.category != Category::Experts || matches!(allocation.location.device, Device::Spark(_)))
        .filter(|allocation| !allocation.id.starts_with(USAGE))
        .partition::<Vec<_>, _>(|allocation| allocation.view.is_some());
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
    if !unknown.is_empty() { bail!("GLM-5.4's memory plan has no {}", unknown.join(", ")); }
    owners.into_iter().map(|owner| {
        let mut allocation = planned[owner.id.as_str()].clone();
        (allocation.location, allocation.bytes) = (owner.card.map_or(Ok(Location::PINNED), |card| devices.location(card))?, owner.bytes);
        Ok(Receipt { allocation, address: owner.address })
    }).collect()
}
