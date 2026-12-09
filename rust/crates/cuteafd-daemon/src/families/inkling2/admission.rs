//! Cold partial-golden contract uses shared phase/arena/tail admission.
use super::weights::execution_arena;
use anyhow::{Context as _, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};
use cuteafd_loader::{families::inkling2::{execution::UnitLayout, weight_layout::CoordinatorWeights, Inkling2Config},
    placement::planner::*, plan::Checkpoint};

fn cold_contract(facts: Facts, rows: usize) -> Contract {
    let mut contract = Contract::fixed(64, 1, 1, facts);
    contract.variables = vec![Variable::Prefill(vec![PrefillShape {
        rows: rows.next_multiple_of(64) as u64, waves: 1 }]), Variable::Lanes(vec![1])];
    contract
}

pub(crate) fn admit(checkpoint: &Checkpoint, cfg: &Inkling2Config, target: &CoordinatorWeights,
    expert_arena: &cuteafd_loader::serving_capacity::WeightArenaLayout, expert_scratch: &[(String, usize)],
    expert_mount: cuteafd_loader::shared::dense_read::MountLoad, unit: &UnitLayout, head_rows: usize, fp8_bytes: usize,
    free: u64, total: u64, host: (u64, u64)) -> Result<ResolvedPlan> {
    let empty = Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT, resident_weights: vec![], allocations: vec![],
        deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![],
        driver_page_tables: vec![], allocation_granularity: vec![] };
    let mut contract = cold_contract(empty, unit.rows);
    contract.components.extend(weight_arena_components(&execution_arena(target)?, Location::coordinator(0),
        Lifetime::RESIDENT, 1, MemoryKind::Weights)?);
    contract.components.extend(weight_arena_components(expert_arena, Location::coordinator(0),
        Lifetime::RESIDENT, 1, MemoryKind::Experts)?);
    let mut buffers = unit.buffers.iter().map(|(name, bytes)| (format!("unit.{name}"), Location::coordinator(0),
        *bytes as u64, Lifetime::TARGET, Category::Workspace)).collect::<Vec<_>>();
    for (name, bytes) in [("head.tokens", head_rows*4), ("head.normalized", head_rows*cfg.hidden*2),
        ("head.logits", head_rows*cfg.unpadded_vocab_size*4)]
        .into_iter().chain(expert_scratch.iter().map(|(name, bytes)| (name.as_str(), *bytes))) {
        buffers.push((name.into(), Location::coordinator(0), bytes as u64, Lifetime::TARGET, Category::Workspace));
    }
    if target.stored_head().is_none() {
        buffers.push(("head.workspace".into(), Location::coordinator(0),
            cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64, Lifetime::TARGET, Category::Workspace));
    }
    let trellis = target.trellis_scratch(unit.rows, head_rows.min(64))?
        .map(|scratch| scratch.packed_bytes()).transpose()?.unwrap_or(0);
    for (name, bytes) in [("target.trellis", trellis), ("target.fp8", fp8_bytes),
        ("head.compact_logits", head_rows.min(64)*target.stored_head().unwrap_or(0)*4)] {
        if bytes > 0 { buffers.push((name.into(), Location::coordinator(0), bytes as u64, Lifetime::TARGET, Category::Workspace)); }
    }
    if !target.core.is_empty() {
        contract.components.push(cuteafd_loader::shared::dense_read::trellis_device_staging(0, 1));
    }
    let mut mount = target.mount_load(checkpoint)?;
    mount.merge(expert_mount);
    for (name, bytes, location) in [("source", mount.pinned_source, Location::PINNED),
        ("rows", mount.full_row_cache, Location::HOST), ("tables", mount.pinned_tables, Location::PINNED)] {
        if bytes>0 { buffers.push((format!("mount.{name}"), location, bytes, Lifetime::RESIDENT, Category::Staging)); }
    }
    let sync = mount.pinned_source.max(1024*64*2);
    buffers.push(("sync-h2d".into(), Location::PINNED, sync, Lifetime::RESIDENT, Category::Staging));
    buffers.push(("relative.transpose.source".into(), Location::HOST, 16*1024*2,
        Lifetime { first: Phase::Load, last: Phase::Load }, Category::Staging));
    buffers.push(("relative.transpose.padded".into(), Location::HOST, 1024*64*2,
        Lifetime { first: Phase::Load, last: Phase::Load }, Category::Staging));
    for name in ["head.download", "head.host-logits"] {
        buffers.push((name.into(), Location::HOST, (head_rows*cfg.unpadded_vocab_size*4) as u64,
            Lifetime::TARGET, Category::Workspace));
    }
    for (name, location, bytes, lifetime, category) in buffers {
        contract.components.push(Component::allocation(Allocation::buffer(name, location, bytes, lifetime,
            category, "Inkling cold native forward owner"), ByteCurve::fixed(bytes, 1), false, 1));
    }
    contract.components.push(Component { activation: Activation::always(),
        bytes: ByteCurve::fixed(cuda_stream_slab_bytes(1)?, 1),
        kind: ComponentKind::Allowance(Allowance { location: Location::coordinator(0),
            bytes: cuda_stream_slab_bytes(1)?, lifetime: Lifetime::RESIDENT,
            source: "driver.stream-slabs: one ordered cold golden stream".into(), assumed: false }) });
    let head = crate::shared::target_head::TargetHead::configured().blas_head(target.stored_head().is_none());
    contract.components.extend(serving::blas_components("sm_120", &[serving::BlasOwners {
        name: "inkling2/head".into(), process: "coordinator".into(), thread: "golden".into(),
        location: Location::coordinator(0), gemm: head.gemm(), lt: head.lt(), lifetime: Lifetime::TARGET,
        activation: Activation::always() }], 1, PhaseOrder::TARGET_THEN_DRAFT)?);
    fixed_request_tails(&mut contract.components, 1, &[])?;
    contract.add_driver_page_tables();
    let facts = contract.facts(&[0, 0], 1)?;
    let host = cuteafd_loader::placement::families::qwen4::host::HostMemory { total: host.0, available: host.1 };
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let budgets = vec![Budget { id: "rtx0".into(), locations: vec![Location::coordinator(0)], physical_bytes: total,
        logical_bytes: policy.gpu_cap_bytes(total), baseline: Baseline::Sampled { free, phase: Phase::Load,
            source: "Inkling pre-weight sample after native module load".into() }, headroom: 0 }, host.budget("Inkling golden")?];
    let phases = evaluate(&facts, &budgets)?;
    tracing::info!(record = %serde_json::json!({"facts":facts,"budgets":budgets,"phases":phases}),
        "Inkling cold native forward admission");
    let shape = PrefillShape { rows: unit.rows.next_multiple_of(64) as u64, waves: 1 };
    Ok(ResolvedPlan { pool_policy: None, encoder_diagnostics: vec![],
        request: Request { context: Context::pinned(64), pool: Pin::Exact(64), onboard: Pin::Exact(0),
            prefill: Pin::Exact(shape), operation: Operation::Scoring, resident_weight_limit: None,
            spark_reply_formats: Default::default() },
        decisions: Decisions { attention: vec![], onboard_layers: vec![], expert_homes: Default::default(),
            embedding: None, draft_home: None, draft_traffic_bytes_per_cycle: 0, head_home: Some(0), intake_home: None, encoder: None,
            prefill: shape, lanes: 1, spark_reply_formats: None },
        pool_tokens: 64, pool_page_rows: 64, budgets, facts, phases })
}

/// Project only independently retained native device backings; loading pools
/// and host scoring temporaries keep their own phase accounting. Tensor aliases
/// remain Inventory views, and never become a second residency charge.
pub(crate) fn reconcile_native(plan: &ResolvedPlan, devices: CoordinatorDevices<'_>,
    receipts: &[Receipt]) -> Result<()> {
    let mut projected = devices.remap_plan_weight_arenas(plan)?;
    projected.facts.allocations.retain(|a| a.view.is_none() && a.location == Location::coordinator(0)
        && a.lifetime.contains(Phase::PostTargetKv, PhaseOrder::TARGET_THEN_DRAFT));
    // Project the overhead with its backing: pinned mappings and the
    // load-only trellis request are still charged by the original plan.
    let retained = |id: &str| projected.facts.allocations.iter().any(|owner| owner.id == id);
    projected.facts.driver_page_tables.retain(|table| retained(&table.backing));
    projected.facts.allocation_granularity.retain_mut(|owner| {
        owner.backings.retain(|backing| retained(&backing.backing));
        !owner.backings.is_empty()
    });
    projected.facts.allowances.retain(|owner| owner.location == Location::coordinator(0));
    projected.facts.reservations.clear();
    projected.facts.sequential.clear();
    projected.facts.deferred.clear();
    let expected = projected.facts.allocations.iter().map(|a| (a.id.clone(), a.clone())).collect::<std::collections::BTreeMap<_, _>>();
    let mut actual = Vec::new();
    for receipt in receipts.iter().filter(|r| r.allocation.view.is_none()) {
        let id = if receipt.allocation.group == "weight arena" { receipt.allocation.id.as_str() }
            else { receipt.allocation.id.strip_prefix("inkling2.").unwrap_or(&receipt.allocation.id) };
        let id = if id == "experts.scratch" { "expert.scratch" } else { id };
        let spec = expected.get(id).with_context(|| format!("Inkling unadmitted retained owner {id}"))?;
        anyhow::ensure!(receipt.allocation.bytes == spec.bytes && receipt.allocation.location == spec.location
            && receipt.allocation.lifetime == spec.lifetime && receipt.allocation.category == spec.category,
            "Inkling retained owner {id} bytes/location differ: actual{}/admitted{}", receipt.allocation.bytes, spec.bytes);
        // Metadata comes from the canonical pre-allocation contract after the
        // measured payload/location check, never from observed bytes.
        actual.push(Receipt { allocation: spec.clone(), address: receipt.address });
    }
    // Alias records are independently checked against admitted arena geometry
    // by Inventory; preserve them for shared address/backing validation without
    // inventing a second physical residency charge.
    for receipt in receipts.iter().filter(|r| r.allocation.view.is_some()) {
        let view = receipt.allocation.view.as_ref().unwrap();
        let backing = expected.get(view.backing.as_str()).context("Inkling alias backing not admitted")?;
        anyhow::ensure!(receipt.allocation.location == backing.location
            && view.offset.checked_add(receipt.allocation.bytes).is_some_and(|end| end <= backing.bytes),
            "Inkling alias outside admitted backing");
        projected.facts.allocations.push(receipt.allocation.clone());
        actual.push(receipt.clone());
    }
    projected.budgets.retain(|budget| budget.locations.contains(&Location::coordinator(0)));
    projected.phases = evaluate(&projected.facts, &projected.budgets)?;
    cuteafd_loader::placement::planner::reconcile(&projected, Phase::PostTargetKv, &actual)?;
    Ok(())
}

/// Compare retained mutable serving requests against the solved recipe's raw
/// physical payloads. Rounded KV curves already charge their allocation tail;
/// that tail must not be mistaken for bytes requested from cudaMalloc.
pub(crate) fn reconcile_requests(plan: &ResolvedPlan, inputs: &impl Recipe,
    private_swa_contract: Option<&Contract>, receipts: &[Receipt]) -> Result<()> {
    use std::collections::BTreeMap;
    let public_contract;
    let contract = match private_swa_contract {
        Some(contract) => contract,
        None => { public_contract = inputs.prepare(&plan.request)?; &public_contract }
    };
    let selected = |id: &str| id.starts_with("inkling2.cache.") || id.starts_with("inkling2.kv.")
        || id.starts_with("inkling2.decode.") || id.starts_with("inkling2.unit.") || id.starts_with("inkling2.attention.")
        || id.starts_with("inkling2.target.") || id.starts_with("inkling2.head.");
    let planned = plan.facts.allocations.iter().filter(|allocation| allocation.view.is_none() && selected(&allocation.id))
        .map(|allocation| (allocation.id.as_str(), allocation)).collect::<BTreeMap<_, _>>();
    let actual = receipts.iter().filter(|receipt| receipt.allocation.view.is_none()
        && receipt.allocation.location != Location::HOST).map(|receipt| {
            let id = receipt.allocation.id.strip_prefix("retained.").unwrap_or(&receipt.allocation.id);
            (id, receipt)
        }).collect::<BTreeMap<_, _>>();
    anyhow::ensure!(actual.len() == receipts.iter().filter(|receipt| receipt.allocation.view.is_none()
        && receipt.allocation.location != Location::HOST).count(), "Inkling duplicate request backing receipt");
    anyhow::ensure!(actual.len() == planned.len(), "Inkling request owner count differs: missing {:?}, extra {:?}",
        planned.keys().filter(|id| !actual.contains_key(*id)).collect::<Vec<_>>(),
        actual.keys().filter(|id| !planned.contains_key(*id)).collect::<Vec<_>>());
    let pages = plan.pool_tokens.div_ceil(plan.pool_page_rows);
    for (id, receipt) in actual {
        let owner = planned.get(id).with_context(|| format!("Inkling unadmitted request owner {id}"))?;
        let curves = contract.components.iter().filter(|component| matches!(&component.kind,
            ComponentKind::Allocation { template, .. } if template.id == id)).map(|component| &component.bytes)
            .collect::<Vec<_>>();
        let curve = curves.first().context("Inkling request owner has no component curve")?;
        anyhow::ensure!(curves.iter().all(|other| *other == *curve), "Inkling request owner has ambiguous curves");
        let piece = curve.0.iter().find(|piece| (piece.first..=piece.last).contains(&pages))
            .context("Inkling request owner curve does not cover admitted pool")?;
        let payload = pages.checked_sub(piece.first).and_then(|pages| piece.bytes_per_page.checked_mul(pages))
            .and_then(|bytes| piece.bytes_at_first.checked_add(bytes)).context("Inkling request payload overflow")?;
        anyhow::ensure!(piece.backings == 1 && receipt.address != 0 && receipt.allocation.bytes == payload
            && receipt.allocation.location == owner.location && curve.at(pages)? == owner.bytes,
            "Inkling request owner {id} differs from admission: actual {}, requested {payload}, charged {}",
            receipt.allocation.bytes, owner.bytes);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    fn fixture() -> ResolvedPlan {
        let owner = Allocation::buffer("unit.partial", Location::coordinator(0), 4096,
            Lifetime::TARGET, Category::Workspace, "Inkling cold native forward owner");
        let facts = Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT, resident_weights: vec![], allocations: vec![owner],
            deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![Allowance {
                location: Location::coordinator(0), bytes: 1024, lifetime: Lifetime::RESIDENT,
                source: "driver.stream-slabs".into(), assumed: false }], driver_page_tables: vec![], allocation_granularity: vec![] };
        let budgets = vec![Budget { id: "rtx0".into(), locations: vec![Location::coordinator(0)],
            physical_bytes: 1<<30, logical_bytes: 1<<30, headroom: 0,
            baseline: Baseline::Sampled { free: 1<<30, phase: Phase::Load, source: "CPU fixture".into() } }];
        let shape = PrefillShape { rows: 64, waves: 1 };
        ResolvedPlan { pool_policy: None, encoder_diagnostics: vec![], request: Request { context: Context::pinned(64), pool: Pin::Exact(64),
            onboard: Pin::Exact(0), prefill: Pin::Exact(shape), operation: Operation::Scoring, resident_weight_limit: None,
            spark_reply_formats: Default::default() }, decisions: Decisions { attention: vec![], onboard_layers: vec![],
            expert_homes: Default::default(), embedding: None, draft_home: None, draft_traffic_bytes_per_cycle: 0, head_home: Some(0), intake_home: None,
            encoder: None, prefill: shape, lanes: 1, spark_reply_formats: None }, pool_tokens: 64, pool_page_rows: 64,
            phases: evaluate(&facts, &budgets).unwrap(), facts, budgets }
    }
    // Use the actual compiled FP8 reader's record extent to exercise the
    // physical reconciliation boundary. Full generated-checkpoint owner
    // curves and public refusal are independently exercised in loader tests.
    pub(crate) struct PublicSwaRecipe(pub &'static str);
    impl Recipe for PublicSwaRecipe {
        fn prepare(&self, _: &Request) -> std::result::Result<Contract, Refusal> {
            use cuteafd_core::GqaRowServingLayout as L;
            cuteafd_core::require_p3d_row_serving(self.0,L::I8,Some(L::Fp8))
                .map_err(|e| Refusal::InvalidFact(e.to_string()))?;
            unreachable!("public FP8 SWA must refuse")
        }
    }

    pub(crate) fn assert_private_swa_reconcile(family: &str,
        run: impl Fn(&ResolvedPlan, Option<&Contract>, &[Receipt]) -> Result<()>) -> Result<()> {
        let manifest: serde_json::Value=serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/inkling2_fp8_swa_records.json"))?;
        let name=format!("{family}_local_attention_decode_fp8_v2_m64");
        let record=manifest["programs"].as_array().unwrap().iter().find(|p|p["name"]==name).unwrap();
        let geometry=&record["geometry"];
        let bytes=geometry["record_bytes"].as_u64().unwrap()*geometry["ring_rows"].as_u64().unwrap();
        let owner=Allocation::buffer(format!("{family}.cache.0.active"),Location::coordinator(0),
            bytes,Lifetime::TARGET,Category::Kv,"actual FP8 ring extent fixture");
        let mut plan=fixture();
        plan.facts.allocations=vec![owner.clone()];
        let contract=cold_contract(plan.facts.clone(),64);
        let receipt=Receipt {allocation:owner,address:0x1000};
        assert!(run(&plan,None,&[receipt.clone()]).unwrap_err().to_string().contains("Inkling SWA"));
        run(&plan,Some(&contract),&[receipt.clone()])?;
        assert!(run(&plan,Some(&contract),&[]).is_err());
        assert!(run(&plan,Some(&contract),&[receipt.clone(),receipt.clone()]).is_err());
        for bad in [
            Receipt {allocation:Allocation {bytes:bytes-1,..receipt.allocation.clone()},..receipt.clone()},
            Receipt {allocation:Allocation {location:Location::coordinator(1),..receipt.allocation.clone()},..receipt.clone()},
            Receipt {allocation:Allocation {id:format!("{family}.cache.0.unadmitted"),..receipt.allocation.clone()},..receipt.clone()},
            Receipt {address:0,..receipt.clone()},
        ] {
            assert!(run(&plan,Some(&contract),&[bad]).is_err());
        }
        let mut wrong=contract.clone();
        wrong.components.iter_mut().find(|c|matches!(&c.kind,ComponentKind::Allocation {template,..}
            if template.id==receipt.allocation.id)).unwrap().bytes=ByteCurve::fixed(bytes-1,1);
        assert!(run(&plan,Some(&wrong),&[receipt]).is_err());
        Ok(())
    }

    #[test]
    fn fp8_swa_private_reconciliation_uses_captured_small_contract() -> Result<()> {
        assert_private_swa_reconcile("inkling2",|plan,contract,receipts|
            reconcile_requests(plan,&PublicSwaRecipe("inkling2"),contract,receipts))
    }

    #[test]
    fn retained_reconciliation_omits_load_only_trellis_granularity() {
        let mut plan = fixture();
        let receipt = Receipt { allocation: plan.facts.allocations[0].clone(), address: 0x1000 };
        let mut contract = cold_contract(plan.facts.clone(), 64);
        contract.components.push(cuteafd_loader::shared::dense_read::trellis_device_staging(0, 1));
        fixed_request_tails(&mut contract.components, 1, &[]).unwrap();
        plan.facts = contract.facts(&[0, 0], 1).unwrap();
        // The aligned request still gets a tail record, which must follow its backing.
        let [tail] = plan.facts.allocation_granularity.as_slice() else { panic!("one staging tail") };
        assert_eq!(tail.requests(), [32 << 20]);
        assert_eq!(tail.bytes().unwrap(), 0);
        let phases = evaluate(&plan.facts, &plan.budgets).unwrap();
        for (before, after) in plan.phases.iter().zip(&phases) {
            assert_eq!(after.owned - before.owned, if before.phase == Phase::Load { 32 << 20 } else { 0 });
            assert_eq!(after.opaque, before.opaque);
        }
        plan.phases = phases;
        let devices = CoordinatorDevices::new(&[0]).unwrap();
        reconcile_native(&plan, devices, &[receipt]).unwrap();
    }

    #[test]
    fn shared_reconcile_rejects_missing_extra_duplicate_and_wrong_extent() {
        let plan = fixture();
        let physical = [1];
        let devices = CoordinatorDevices::new(&physical).unwrap();
        let receipt = Receipt { allocation: Allocation::buffer("inkling2.unit.partial", Location::coordinator(0),
            4096, Lifetime::TARGET, Category::Workspace, "retained"), address: 0x1000 };
        reconcile_native(&plan, devices, &[receipt.clone()]).unwrap();
        let mut mapped = plan.clone();
        mapped.facts.allocations.push(Allocation::buffer("mount.source", Location::PINNED, 1<<20,
            Lifetime::RESIDENT, Category::Staging, "mount"));
        mapped.facts.driver_page_tables.push(DriverPageTable { model: DriverPageTableModel::Sm120Portable,
            location: Location::coordinator(0), lifetime: Lifetime::RESIDENT,
            backing: "mount.source".into(), mapped_bytes: 1<<20 });
        mapped.budgets.push(Budget { id: "host".into(), locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: 1<<30, logical_bytes: 1<<30, headroom: 0,
            baseline: Baseline::Sampled { free: 1<<30, phase: Phase::Load, source: "host fixture".into() } });
        mapped.phases = evaluate(&mapped.facts, &mapped.budgets).unwrap();
        reconcile_native(&mapped, devices, &[receipt.clone()]).unwrap();
        assert!(reconcile_native(&plan, devices, &[]).is_err());
        assert!(reconcile_native(&plan, devices, &[receipt.clone(), receipt.clone()]).is_err());
        let mut wrong = receipt.clone(); wrong.allocation.bytes = 4095;
        assert!(reconcile_native(&plan, devices, &[wrong]).is_err());
        let mut wrong = receipt.clone(); wrong.allocation.id = "inkling2.unit.unadmitted".into();
        assert!(reconcile_native(&plan, devices, &[wrong]).is_err());
        let mut wrong = receipt.clone(); wrong.allocation.location = Location::coordinator(1);
        assert!(reconcile_native(&plan, devices, &[wrong]).is_err());
        let mut wrong = receipt.clone(); wrong.allocation.category = Category::Weights;
        assert!(reconcile_native(&plan, devices, &[wrong]).is_err());
        let mut wrong = receipt.clone(); wrong.allocation.lifetime = Lifetime::RESIDENT;
        assert!(reconcile_native(&plan, devices, &[wrong]).is_err());
        let mut alias = receipt.clone();
        alias.allocation.id = "inkling2.unit.partial.alias".into();
        alias.allocation.bytes = 64; alias.allocation.shape = vec![64];
        alias.allocation.view = Some(View { backing: "unit.partial".into(), offset: 128 });
        alias.address = 0x1080;
        reconcile_native(&plan, devices, &[receipt.clone(), alias.clone()]).unwrap();
        alias.address = 0x1090;
        assert!(reconcile_native(&plan, devices, &[receipt.clone(), alias.clone()]).is_err());
        alias.address = 0x1080;
        alias.allocation.view.as_mut().unwrap().offset = 4090;
        assert!(reconcile_native(&plan, devices, &[receipt, alias]).is_err());
    }
}

#[cfg(test)]
mod cold_domain_tests {
    use super::*;
    #[test]
    fn cold_contract_materializes_fixed_prefill_and_lane_domains() {
        for rows in [1, 32, 64, 2752, 4096] {
            let empty = Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT, resident_weights: vec![], allocations: vec![],
                deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![],
                driver_page_tables: vec![], allocation_granularity: vec![] };
            let contract = cold_contract(empty, rows);
            let facts = contract.facts(&[0, 0], 1).unwrap();
            assert!(facts.allocations.is_empty());
            let selected = contract.decisions(&[0, 0]).unwrap();
            assert_eq!(selected.prefill, PrefillShape { rows: rows.next_multiple_of(64) as u64, waves: 1 });
            assert_eq!(selected.lanes, 1);
        }
    }
}
