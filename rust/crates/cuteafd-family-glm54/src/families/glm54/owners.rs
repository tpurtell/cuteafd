//! Every allocation that the engine, its host side, the drafter and the prefix cache really made, under its name in the
//! memory plan, so that a start can compare plan and reality.
use crate::shared::memory::{owners::Names, receipts::Inventory};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::placement::route_check;
use cuteafd_loader_placement::placement::planner::{Receipt, ResolvedPlan};
use std::collections::BTreeMap;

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
///
/// Everything else live at `Phase::Ready` — engine, dense weights, KV/index caches, prefix marks, card experts, route checks,
/// expert-usage counters/snapshot/pinned buffers (`expert-usage.gpu*`), drafter weight arena (`glm54/draft/*`), draft
/// workspaces/rings/uploads (`glm54.draft.*`), and remote draft bridge + bridge exchange (`glm54.draft.bridge.*`) — must
/// come from actual runtime receipts.
const NAMES: Names = Names {
    family: "GLM-5.4",
    id: "glm54",
    external: &["selector.", "host.prefix.", "glm54/vision.", "glm54.spark.", "expert-usage.history"],
    route_check: Some(route_check),
};

/// The experts on the cards, which hold `layers` layers, from what `list` finds.
pub fn experts(devices: &[i32], layers: usize, list: impl FnOnce(&mut Inventory<'_>) -> Result<()>) -> Result<Vec<Owner>> {
    NAMES.experts(devices, layers, list)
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
/// on `devices` with `plan`. Only explicitly bounded separately-verified external owners use stand-ins.
pub fn check(owners: Vec<Owner>, draft_receipts: Vec<Receipt>, plan: &ResolvedPlan, devices: &[i32]) -> Result<()> {
    NAMES.check(owners, || draft(draft_receipts), plan, devices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Location, Phase, View};

    #[test]
    fn external_owner_boundary_never_fabricates_draft_bridge_or_unknown_owners() {
        let alloc = |id: &str| Allocation::buffer(id, Location::coordinator(0), 256, Lifetime::RESIDENT, Category::Drafter, "test");
        for external in ["selector.output", "host.prefix.0", "glm54/vision.candidate0.copy0", "glm54.spark.0.experts.0",
            "glm54.spark.intake.rank.0.storage", "expert-usage.history"] {
            assert!(NAMES.is_external(&alloc(external)), "{external} must be bounded as external");
        }
        for owned in ["glm54/draft/0", "glm54/draft/1", "glm/draft/0", "glm54.draft.workspace.h", "glm54.draft.bridge.taps",
            "glm54.draft.bridge.exchange.0.recv.0", "glm54.mount.source", "glm54.weights.0", "experts.exl3.gpu.0.abc",
            "expert-usage.gpu0.counters", "expert-usage.gpu0.snapshot", "expert-usage.gpu0.pinned", "expert-usage.history.extra"] {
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
