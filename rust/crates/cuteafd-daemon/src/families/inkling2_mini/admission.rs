//! Runtime allocation reconciliation against solved `MiniInputs` admission.
use anyhow::{ensure, Context as _, Result};
use cuteafd_loader::placement::{
    families::inkling2_mini::MiniInputs,
    planner::{ComponentKind, Location, Receipt, Recipe, ResolvedPlan},
};
use std::collections::BTreeMap;

pub(crate) fn reconcile_requests(plan: &ResolvedPlan, inputs: &MiniInputs, receipts: &[Receipt]) -> Result<()> {
    let contract = inputs.prepare(&plan.request)?;
    let selected = |id: &str| {
        id.starts_with("inkling2_mini.cache.")
            || id.starts_with("inkling2_mini.kv.")
            || id.starts_with("inkling2_mini.decode.")
            || id.starts_with("inkling2_mini.unit.")
            || id.starts_with("inkling2_mini.head.")
    };
    let planned: BTreeMap<_, _> = plan
        .facts
        .allocations
        .iter()
        .filter(|a| a.view.is_none() && selected(&a.id))
        .map(|a| (a.id.as_str(), a))
        .collect();
    let actual: BTreeMap<_, _> = receipts
        .iter()
        .filter(|r| r.allocation.view.is_none() && r.allocation.location != Location::HOST)
        .map(|r| {
            let id = r.allocation.id.strip_prefix("retained.").unwrap_or(&r.allocation.id);
            (id, r)
        })
        .collect();
    ensure!(
        actual.len()
            == receipts
                .iter()
                .filter(|r| r.allocation.view.is_none() && r.allocation.location != Location::HOST)
                .count(),
        "Inkling 2 Mini duplicate request backing receipt"
    );
    ensure!(
        actual.len() == planned.len(),
        "Inkling 2 Mini request owner count differs: missing {:?}, extra {:?}",
        planned.keys().filter(|id| !actual.contains_key(*id)).collect::<Vec<_>>(),
        actual.keys().filter(|id| !planned.contains_key(*id)).collect::<Vec<_>>()
    );
    let pages = plan.pool_tokens.div_ceil(plan.pool_page_rows);
    for (id, receipt) in actual {
        let owner = planned
            .get(id)
            .with_context(|| format!("Mini unadmitted request owner {id}"))?;
        let curves: Vec<_> = contract
            .components
            .iter()
            .filter(|c| matches!(&c.kind, ComponentKind::Allocation { template, .. } if template.id == id))
            .map(|c| &c.bytes)
            .collect();
        let curve = curves.first().context("Mini request owner has no component curve")?;
        ensure!(
            curves.iter().all(|other| *other == *curve),
            "Mini request owner has ambiguous curves"
        );
        let piece = curve
            .0
            .iter()
            .find(|p| (p.first..=p.last).contains(&pages))
            .context("Mini request owner curve does not cover admitted pool")?;
        let payload = pages
            .checked_sub(piece.first)
            .and_then(|p| piece.bytes_per_page.checked_mul(p))
            .and_then(|b| piece.bytes_at_first.checked_add(b))
            .context("Mini request payload overflow")?;
        ensure!(
            piece.backings == 1
                && receipt.address != 0
                && receipt.allocation.bytes == payload
                && receipt.allocation.location == owner.location
                && curve.at(pages)? == owner.bytes,
            "Inkling 2 Mini request owner {id} differs from admission: actual {}, requested {payload}, charged {}",
            receipt.allocation.bytes,
            owner.bytes
        );
    }
    Ok(())
}

/// Private qualification receipt; not public Ready or HTTP reconciliation.
/// Addresses are retained so the harness can verify retirement after drain.
pub(super) struct PrivateRuntimeReceipt {
    pub backings: Vec<Receipt>,
    pub typed_owners: Vec<serde_json::Value>,
    pub breakdown: cuteafd_core::memory_policy::DeviceBreakdown,
}

/// The candidate has already been substituted into the *one-page* recipe
/// and solved. Reconcile its final raw payloads against the accepted plan,
/// never rebuild ordinary inputs or apply the multi-page candidate as a curve.
pub(super) fn reconcile_private_runtime(
    witness: &cuteafd_loader::families::inkling2::bms_plan::SolvedMini,
    execution: &super::engine::Execution<'_>,
    target: Vec<Receipt>,
    requests: Vec<Receipt>,
    selector: Vec<Receipt>,
    preweight: &[cuteafd_ffi::memory_ledger::AllocationRecord],
) -> Result<PrivateRuntimeReceipt> {
    use crate::shared::memory::{receipts::Inventory, BmsOwner};
    use cuteafd_core::{memory_layout::Category, memory_policy::DeviceKind};
    use cuteafd_ffi::memory_ledger::{self, Space};
    use cuteafd_loader::placement::{families::inkling2_mini::LocalPackage,
        planner::{CoordinatorDevices, Domain, Lifetime, Phase, sm120_request_backing},
        reserve};
    use std::collections::BTreeSet;
    let plan = witness.solved();
    let candidate = witness.candidate();
    candidate.validate_solved(plan)?;
    let physical = [execution.requests.decode.stream.device.id];
    let devices = CoordinatorDevices::new(&physical)?;
    let LocalPackage::Installed { backings } = &witness.inputs().local else {
        anyhow::bail!("private Mini expert backing absent");
    };
    let mut expected_arenas = BTreeSet::from([witness.inputs().target.execution_arena()?.id().to_owned()]);
    let mut covered = BTreeSet::new();
    let mut all = target;
    all.extend(requests.into_iter().map(|mut r| {
        if let Some(id) = r.allocation.id.strip_prefix("retained.") {
            r.allocation.id = id.to_owned();
        }
        if let Some(view) = &mut r.allocation.view {
            if let Some(id) = view.backing.strip_prefix("retained.") {
                view.backing = id.to_owned();
            }
        }
        r
    }));
    all.extend(selector);
    for (group, backing) in backings.iter().enumerate() {
        ensure!(backing.gpu == 0 && !backing.layers.is_empty()
            && expected_arenas.insert(backing.arena.id().to_owned()), "private Mini duplicate expert group");
        let mut representative: Option<Vec<Receipt>> = None;
        for &layer in &backing.layers {
            ensure!(covered.insert(layer), "private Mini duplicate expert layer");
            let mut inventory = Inventory::new(devices, "inkling2_mini.expert_workspace.0",
                Lifetime::RESIDENT, Category::Workspace, "Mini homogeneous expert group");
            execution.local.get(layer).context("private Mini expert layer missing")?
                .inventory(&mut inventory, &group.to_string())?;
            inventory.receipts.sort_by(|a,b| a.allocation.id.cmp(&b.allocation.id));
            if let Some(first) = &representative {
                ensure!(first.len() == inventory.receipts.len()
                    && first.iter().zip(&inventory.receipts).all(|(a,b)| a.address == b.address && a.allocation == b.allocation),
                    "private Mini layer {layer} does not share the admitted native backing");
            } else {
                representative = Some(inventory.receipts);
            }
        }
        let receipts = representative.context("empty Mini native expert group")?;
        ensure!(receipts.iter().any(|r| r.allocation.view.is_none() && r.allocation.id == backing.arena.id()),
            "private Mini canonical expert arena absent");
        all.extend(receipts);
    }
    ensure!(covered.iter().copied().eq(0..execution.cfg.text.layers), "private Mini expert layers differ");

    let selected = |id: &str| expected_arenas.contains(id) || [
        "inkling2_mini.cache.", "inkling2_mini.kv.", "inkling2_mini.decode.",
        "inkling2_mini.unit.", "inkling2_mini.head.", "inkling2_mini.expert_workspace.", "selector.",
    ].iter().any(|prefix| id.starts_with(prefix));
    let expected: BTreeMap<_, _> = plan.facts.allocations.iter()
        .filter(|a| a.view.is_none() && a.location != Location::HOST && selected(&a.id))
        .map(|a| (a.id.as_str(),a)).collect();
    let actual: BTreeMap<_, _> = all.iter().filter(|r| r.allocation.view.is_none() && r.allocation.location != Location::HOST)
        .map(|r| (r.allocation.id.as_str(),r)).collect();
    ensure!(actual.len() == all.iter().filter(|r| r.allocation.view.is_none() && r.allocation.location != Location::HOST).count()
        && actual.keys().eq(expected.keys()),
        "private Mini runtime owners differ: missing {:?}, extra {:?}",
        expected.keys().filter(|k| !actual.contains_key(*k)).collect::<Vec<_>>(),
        actual.keys().filter(|k| !expected.contains_key(*k)).collect::<Vec<_>>());

    let rank = &candidate.ranks[0];
    let changed: BTreeMap<_, _> = rank.owners.iter().map(|o| (o.after.id.as_str(), &o.after)).collect();
    let pages: BTreeSet<_> = cuteafd_loader::families::inkling2::bms_admission::GLOBAL_VISITS.iter()
        .map(|v| format!("inkling2_mini.kv.{v}.0.records")).collect();
    let mut candidate_receipts = Vec::new();
    let mut ranges: BTreeMap<Location, Vec<std::ops::Range<u64>>> = BTreeMap::new();
    for (&id, receipt) in &actual {
        let planned = expected[id];
        let a = &receipt.allocation;
        ensure!(receipt.address != 0 && a.location == planned.location, "private Mini owner location/address differs {id}");
        if let Some(raw) = changed.get(id) {
            ensure!(a.bytes == raw.bytes, "private Mini candidate payload differs {id}");
            candidate_receipts.push((*receipt).clone());
        }
        let charged = if pages.contains(id) { sm120_request_backing(a.bytes)? } else { a.bytes };
        ensure!(charged == planned.bytes, "private Mini owner {id} requested {}, charged {} != {}", a.bytes, charged, planned.bytes);
        ranges.entry(a.location).or_default().push(receipt.address..receipt.address.checked_add(a.bytes).context("Mini owner address overflow")?);
    }
    candidate.reconcile(&candidate_receipts)?;
    for range in ranges.values_mut() {
        range.sort_by_key(|r| r.start);
        ensure!(range.windows(2).all(|r| r[0].end <= r[1].start), "private Mini independent runtime backings overlap");
    }
    for view in all.iter().filter(|r| r.allocation.view.is_some() && r.allocation.location != Location::HOST) {
        let v = view.allocation.view.as_ref().unwrap();
        let owner = actual.get(v.backing.as_str()).context("private Mini view backing absent")?;
        ensure!(view.allocation.location == owner.allocation.location
            && owner.address.checked_add(v.offset) == Some(view.address)
            && v.offset.checked_add(view.allocation.bytes).is_some_and(|end| end <= owner.allocation.bytes),
            "private Mini view differs from actual arena");
    }

    let ledger = memory_ledger::allocations();
    for (&id,receipt) in &actual {
        let domain=receipt.allocation.location.domain;
        let expected_space=match domain {
            Domain::Device=>Space::Device, Domain::Pinned=>Space::Pinned,
            Domain::Managed=>Space::Managed, Domain::Host=>Space::Host,
        };
        let matching=ledger.iter().filter(|r|r.address==receipt.address as usize).collect::<Vec<_>>();
        ensure!(matching.len()==1 && matching[0].key.space==expected_space
            && matching[0].bytes as u64==receipt.allocation.bytes
            && (expected_space!=Space::Device || matching[0].key.device==physical[0]),
            "private Mini owner missing exact measured ledger backing {id}");
    }

    for (id, owner) in rank.bms_owner_ids().iter().zip([BmsOwner::OpenPages, BmsOwner::LaunchRows, BmsOwner::SealList]) {
        let receipt = actual[id.as_str()];
        let matches: Vec<_> = ledger.iter().filter(|r| r.address == receipt.address as usize).collect();
        ensure!(matches.len() == 1 && matches[0].key.owner == Some(owner.name()) && matches[0].key.space == Space::Device
            && matches[0].key.device == physical[0] && matches[0].bytes as u64 == receipt.allocation.bytes
            && ledger.iter().filter(|r| r.key.owner == Some(owner.name())).count() == 1,
            "private Mini typed owner ledger differs {id}");
    }
    ensure!(!ledger.iter().any(|r| r.key.owner == Some(BmsOwner::StagingSlots.name())), "private Mini metadata has a second staging owner");
    // The actual preweight baseline owns preloaded code/state separately.
    // No new tracked device/pinned backing may be absent from the receipts.
    for record in ledger.iter().filter(|r| matches!(r.key.space, Space::Device | Space::Pinned | Space::Managed | Space::Carveout)) {
        if preweight.contains(record) { continue; }
        ensure!(actual.values().any(|a| a.address as usize == record.address && a.allocation.bytes == record.bytes as u64),
            "private Mini unaccounted ledger backing {:?}, {} B", record.key, record.bytes);
    }
    let location = Location::coordinator(0);
    let budget = plan.budgets.iter().find(|b| b.locations.contains(&location)).context("private Mini coordinator budget absent")?;
    let items = plan.items_at(location, Phase::Growth)?;
    let breakdown = reserve::breakdown(budget.id.clone(), DeviceKind::Gpu, budget.physical_bytes.min(budget.logical_bytes), budget.headroom, &items);
    ensure!(breakdown.other_bytes == 0, "private Mini unclassified admitted bytes {}", breakdown.other_bytes);
    let typed_owners = crate::shared::memory_report::reconcile::ledger_owner_rows(&ledger, physical[0]);
    let backings = actual.values().map(|r| (**r).clone()).collect();
    Ok(PrivateRuntimeReceipt { backings, typed_owners, breakdown })
}
