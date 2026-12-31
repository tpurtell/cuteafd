//! Every allocation that the engine, its host side, the drafter and the prefix cache really made, under its name in the
//! memory plan, so that a start can compare plan and reality.
use crate::shared::memory::{owners::{arena_roots, Names}, receipts::Inventory};
use anyhow::Result;
use cuteafd_loader_glm54::families::glm54::placement::route_check;
use cuteafd_loader_placement::placement::planner::{Receipt, ResolvedPlan};

pub use crate::shared::memory::owners::Owner;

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
/// - `glm54.expert_cache.0.pull_area` & `glm54.expert_cache.0.pull_words`: `#1518` `PullTransport` DMA-buf staging area and
///   registered host status words owned inside `pull_attach::attach` (verified at attachment time and omitted cleanly when
///   pull attach falls back to static residency). Every other expert-cache owner (`glm54.expert_cache.0.{bitsets,
///   split_rtx_ids,split_cold_masks,split_hot_shared,prefill_*,lane_meta_stage}`, unified weight arena, and workspace) reconciles
///   from actual runtime receipts in `Host::owners`.
///
/// Everything else live at `Phase::Ready` — engine, dense weights, KV/index caches, prefix marks, card experts, route checks,
/// expert-usage counters/snapshot/pinned buffers (`expert-usage.gpu*`), partial expert cache bitsets/split buffers/staging
/// (`glm54.expert_cache.0.{bitsets,split_*,prefill_*,lane_meta_stage}`), drafter weight arena (`glm54/draft/*`), draft
/// workspaces/rings/uploads (`glm54.draft.*`), and remote draft bridge + bridge exchange (`glm54.draft.bridge.*`) — must
/// come from actual runtime receipts.
const NAMES: Names = Names {
    family: "GLM-5.4",
    id: "glm54",
    external: &[
        "selector.",
        "host.prefix.",
        "glm54/vision.",
        "glm54.spark.",
        "expert-usage.history",
        "glm54.expert_cache.0.pull_area",
        "glm54.expert_cache.0.pull_words",
    ],
    route_check: Some(route_check),
};

/// The experts on the cards, which hold `layers` layers, from what `list` finds.
pub fn experts(devices: &[i32], layers: usize, list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
    NAMES.experts(devices, layers, list)
}

/// The target already uses the aggregate scratch address on each card. Keep the draft's
/// physical roots, including each shared workspace backing only once across capacities.
pub fn mtp_experts(devices: &[i32], list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Device, Domain, Lifetime, Location};

    let devices = CoordinatorDevices::new(devices)?;
    let mut inventory = Inventory::new(devices, "glm54.mtp", Lifetime::TARGET, Category::Workspace, "native MTP expert execution");
    list(&mut inventory)?;
    inventory.receipts.into_iter().filter(|r| r.allocation.view.is_none()).map(|r| {
        let Location { device: Device::Coordinator(rank), domain: Domain::Device } = r.allocation.location else {
            anyhow::bail!("native MTP expert owner {} is not on a card", r.allocation.id);
        };
        Ok(Owner { id: r.allocation.id, card: Some(devices.physical_device(rank)?), address: r.address, bytes: r.allocation.bytes })
    }).collect()
}

/// Compares `owners` (engine, host, experts, prefix marks) and `draft_receipts` (actual drafter + remote bridge receipts)
/// on `devices` with `plan`. Only explicitly bounded separately-verified external owners use stand-ins.
pub fn check(owners: Vec<Owner>, draft_receipts: Vec<Receipt>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
    NAMES.check(owners, || arena_roots(draft_receipts), plan, devices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Location, Phase, View};

    #[test]
    fn native_mtp_keeps_real_scratch_addresses_beside_onboard_experts() -> Result<()> {
        let buffer = |address: usize, bytes| cuteafd_ffi::CuteafdDeviceBuffer { ptr: address as *mut _, bytes, device_id: 7, flags: 0 };
        let target = experts(&[7], 20, |inventory| inventory.device("rank.0.execution.0.storage.0", buffer(0x1000, 256)))?;
        let shared = buffer(0x2000, 512);
        let private = buffer(0x3000, 256);
        let draft = mtp_experts(&[7], |inventory| {
            for capacity in [0, 1] {
                inventory.backed_device(&format!("0.execution.{capacity}.shared.wire"), shared, shared)?;
            }
            inventory.device("0.execution.1.storage.0", private)
        })?;
        assert_eq!(draft, [
            Owner::device("glm54.mtp.0.execution.0.shared.wire.backing", shared),
            Owner::device("glm54.mtp.0.execution.1.storage.0", private),
        ]);
        assert_eq!(target[0].id, "glm54.experts.0.scratch.20");
        assert!(draft.iter().all(|owner| owner.address != target[0].address));
        Ok(())
    }

    #[test]
    fn external_owner_boundary_never_fabricates_draft_bridge_or_unknown_owners() {
        let alloc = |id: &str| Allocation::buffer(id, Location::coordinator(0), 256, Lifetime::RESIDENT, Category::Drafter, "test");
        for external in ["selector.output", "host.prefix.0", "glm54/vision.candidate0.copy0", "glm54.spark.0.experts.0",
            "glm54.spark.intake.rank.0.storage", "expert-usage.history",
            "glm54.expert_cache.0.pull_area", "glm54.expert_cache.0.pull_words"] {
            assert!(NAMES.is_external(&alloc(external)), "{external} must be bounded as external");
        }
        for owned in ["glm54/draft/0", "glm54/draft/1", "glm/draft/0", "glm54.draft.workspace.h", "glm54.draft.bridge.taps",
            "glm54.draft.bridge.exchange.0.recv.0", "glm54.mount.source", "glm54.weights.0", "experts.exl3.gpu.0.abc",
            "expert-usage.gpu0.counters", "expert-usage.gpu0.snapshot", "expert-usage.gpu0.pinned", "expert-usage.history.extra",
            "glm54.expert_cache.0.bitsets", "glm54.expert_cache.0.split_rtx_ids",
            "glm54.expert_cache.0.split_cold_masks", "glm54.expert_cache.0.split_hot_shared",
            "glm54.expert_cache.0.prefill_rtx_ids", "glm54.expert_cache.0.prefill_cold_masks", "glm54.expert_cache.0.prefill_hot",
            "glm54.expert_cache.0.lane_meta_stage"] {
            assert!(!NAMES.is_external(&alloc(owned)), "{owned} must never be fabricated");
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
        let roots = arena_roots(vec![arena.clone(), view.clone(), ws.clone()])?;
        assert_eq!(roots.len(), 2);
        assert_eq!((&roots[0].allocation, roots[0].address), (&arena.allocation, arena.address));
        assert_eq!((&roots[1].allocation, roots[1].address), (&ws.allocation, ws.address));

        // Missing arena backing.
        assert!(arena_roots(vec![view.clone(), ws.clone()]).is_err());
        // Wrong address relative to backing + offset.
        let mut bad_addr = view.clone();
        bad_addr.address += 16;
        assert!(arena_roots(vec![arena.clone(), bad_addr, ws.clone()]).is_err());
        // View extends past arena end.
        let mut past_end = view.clone();
        past_end.allocation.bytes = 4096;
        assert!(arena_roots(vec![arena.clone(), past_end, ws.clone()]).is_err());
        // View on wrong card.
        let mut wrong_card = view.clone();
        wrong_card.allocation.location = Location::coordinator(1);
        assert!(arena_roots(vec![arena, wrong_card, ws]).is_err());
        Ok(())
    }
}
