//! Every allocation that the engine, its host side, the drafter and the prefix cache really made, under its name in the
//! memory plan, so that a start can compare plan and reality.
use crate::shared::memory::receipts::Inventory;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_glm54::families::glm54::placement::route_check;
use cuteafd_loader_placement::placement::planner::{self, Allocation, CoordinatorDevices, Device, Domain, Lifetime, Location, Phase, Receipt, ResolvedPlan};
use std::collections::BTreeMap;

/// Explicit boundary for separately verified external owners whose allocations live outside [`Backend`]'s local inventory:
/// - `selector.`: the scheduler's `TokenSelector`, verified by `Backend::selector_ready` (`shared::memory_report::ready::selector_ready`).
/// - `host.prefix.`: the scheduler's `PrefixCache` / `HostCopyEngine` lazy pinned host cache, bounded by `planned.prefix()`.
/// - `glm54/vision.`: the independent still-vision tower (`shared::vision::still::Ready` / `EncoderService`), whose C++
///   `NativeVision` owner (or remote Spark worker) does not expose raw device receipts and is verified at load against
///   `placement.admitted_bytes()`, plus its host `EmbeddingCache` budget.
/// - `glm54.spark.`: remote Spark worker allocations (`Device::Spark(_)`, admitted via `experts::admit_sparks`) and the
///   coordinator-side `SparkLink` intake/transport storage, verified at construction/bootstrap by `PreparedSparkLink::check_owners`.
/// - `expert-usage.history`: the bounded Rust host-heap history ring of [`cuteafd_ffi::expert_usage::ExpertUsage`] (no
///   single device/pinned allocation; its actual device/pinned owners `expert-usage.gpu0.{counters,snapshot,pinned}`
///   reconcile from `Host::owners`).
///
/// Everything else live at `Phase::Ready` — engine, dense weights, KV/index caches, prefix marks, card experts, route checks,
/// expert-usage counters/snapshot/pinned buffers (`expert-usage.gpu*`), drafter weight arena (`glm54/draft/*`), draft
/// workspaces/rings/uploads (`glm54.draft.*`), and remote draft bridge + bridge exchange (`glm54.draft.bridge.*`) — must
/// come from actual runtime receipts.
const EXTERNAL_OWNER_PREFIXES: [&str; 5] = [
    "selector.",
    "host.prefix.",
    "glm54/vision.",
    "glm54.spark.",
    "expert-usage.history",
];

fn is_external_owner(allocation: &Allocation) -> bool {
    EXTERNAL_OWNER_PREFIXES.iter().any(|prefix| {
        if prefix.ends_with('.') {
            allocation.id.starts_with(prefix)
        } else {
            allocation.id == *prefix
        }
    })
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

/// Validates weight-arena views inside `receipts` against their backing arena root and strips only those views, because the
/// plan models the draft weight arena as one root allocation while retaining every standalone draft, workspace, upload,
/// host, and remote-bridge allocation as an exact physical receipt.
pub fn draft(receipts: Vec<Receipt>) -> Result<Vec<Receipt>> {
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

/// Compares `owners` (engine, host, experts, prefix marks) and `draft_receipts` (actual drafter + remote bridge receipts)
/// on `devices` with `plan`: nothing is missing or too much, and every size, location, lifetime, category, group and address
/// is the planned one. Only explicitly bounded separately-verified external owners use stand-ins.
///
/// Buffers that take turns while loading, like the sources of the FP8 drafter, are freed by now. They count in the plan's
/// peak, but no list of what is in use can show them, and the shared comparison would call them missing.
pub fn check(owners: Vec<Owner>, draft_receipts: Vec<Receipt>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
    // The names of the experts' and drafter's weights have the device in them, and the plan counts the cards from 0.
    let devices = CoordinatorDevices::new(devices)?;
    let mut plan = devices.remap_plan_weight_arenas(plan)?;
    let order = plan.facts.phase_order;
    plan.facts.sequential.retain(|group| group.members.iter().any(|member| order.at_or_before(Phase::Ready, member.lifetime.last)));
    let plan = &plan;
    let mut all = receipts(owners, plan, devices)?;
    all.extend(draft(draft_receipts)?);
    all.extend(external_standins(plan));
    planner::reconcile(plan, Phase::Ready, &all).context("GLM-5.4's memory differs from its plan")
}

/// Stand-ins strictly for the separately-verified external owners listed in [`EXTERNAL_OWNER_PREFIXES`].
fn external_standins(plan: &ResolvedPlan) -> Vec<Receipt> {
    let live = plan.facts.allocations.iter().filter(|allocation| allocation.lifetime.contains(Phase::Ready, plan.facts.phase_order));
    let (views, backings) = live.filter(|allocation| is_external_owner(allocation))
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

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::placement::planner::View;

    #[test]
    fn external_owner_boundary_never_fabricates_draft_bridge_or_unknown_owners() {
        let alloc = |id: &str| Allocation::buffer(id, Location::coordinator(0), 256, Lifetime::RESIDENT, Category::Drafter, "test");
        for external in ["selector.output", "host.prefix.0", "glm54/vision.candidate0.copy0", "glm54.spark.0.experts.0",
            "glm54.spark.intake.rank.0.storage", "expert-usage.history"] {
            assert!(is_external_owner(&alloc(external)), "{external} must be bounded as external");
        }
        for owned in ["glm54/draft/0", "glm54/draft/1", "glm/draft/0", "glm54.draft.workspace.h", "glm54.draft.bridge.taps",
            "glm54.draft.bridge.exchange.0.recv.0", "glm54.mount.source", "glm54.weights.0", "experts.exl3.gpu.0.abc",
            "expert-usage.gpu0.counters", "expert-usage.gpu0.snapshot", "expert-usage.gpu0.pinned", "expert-usage.history.extra"] {
            assert!(!is_external_owner(&alloc(owned)), "{owned} must never be fabricated");
        }
    }

    #[test]
    fn draft_view_validation_rejects_missing_backing_offset_mismatch_and_wrong_device() -> Result<()> {
        let arena = Receipt {
            allocation: Allocation::buffer("glm54/draft/0", Location::coordinator(0), 4096, Lifetime::RESIDENT, Category::Drafter, "weight arena"),
            address: 0x10000,
        };
        let mut view = Receipt {
            allocation: Allocation::buffer("glm54.draft.weight.fc.values", Location::coordinator(0), 1024, Lifetime::RESIDENT, Category::Drafter, "draft owners"),
            address: 0x10100,
        };
        view.allocation.view = Some(View { backing: "glm54/draft/0".into(), offset: 256 });
        let ws = Receipt {
            allocation: Allocation::buffer("glm54.draft.workspace.h", Location::coordinator(0), 512, Lifetime { first: Phase::DraftLoad, last: Phase::Growth }, Category::Drafter, "draft owners"),
            address: 0x20000,
        };
        let roots = draft(vec![arena.clone(), view.clone(), ws.clone()])?;
        assert_eq!(roots.len(), 2);
        assert_eq!((&roots[0].allocation, roots[0].address), (&arena.allocation, arena.address));
        assert_eq!((&roots[1].allocation, roots[1].address), (&ws.allocation, ws.address));

        // Missing arena backing.
        assert!(draft(vec![view.clone(), ws.clone()]).is_err());
        // Wrong address relative to backing + offset.
        let mut bad_addr = view.clone();
        bad_addr.address += 16;
        assert!(draft(vec![arena.clone(), bad_addr, ws.clone()]).is_err());
        // View extends past arena end.
        let mut past_end = view.clone();
        past_end.allocation.bytes = 4096;
        assert!(draft(vec![arena.clone(), past_end, ws.clone()]).is_err());
        // View on wrong card.
        let mut wrong_card = view.clone();
        wrong_card.allocation.location = Location::coordinator(1);
        assert!(draft(vec![arena, wrong_card, ws]).is_err());
        Ok(())
    }
}
