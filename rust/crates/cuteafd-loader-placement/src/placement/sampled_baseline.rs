//! Already-held physical occupancy moved from a sampled budget into a named owner.
//! Reserve overrides must preserve these bytes rather than treating them as headroom.
use super::planner::{Activation, Allowance, Baseline, Budget, ByteCurve, Component, ComponentKind,
    Contract, CoordinatorDevices, Device, Domain, Lifetime, Pin, Recipe, Refusal, Request, ResolvedPlan};
use cuteafd_core::memory_layout::{Basis, Category, Item, ItemLifetime};
use std::sync::OnceLock;

const SOURCE: &str = "sampled baseline: ";

pub fn source(family_detail: &str) -> String { format!("{SOURCE}{family_detail}") }
pub fn is_source(source: &str) -> bool { source.starts_with(SOURCE) }

/// A static sidecar can still grow its own graph arena after the primary samples
/// CUDA. Keep this separate from both the sample and the primary graph controller.
pub const SIDECAR_GRAPH_GROWTH: &str = "static sidecar graph growth";
static SIDECAR_GROWTH_BY_RANK: OnceLock<Vec<u64>> = OnceLock::new();

/// Translate physical sidecar ordinals once at coordinator startup. Sidecars
/// on devices outside the primary ranks do not consume any primary budget.
pub fn install_sidecar_graph_growth(devices: &[i32], owners: impl Iterator<Item = (i32, u64)>)
    -> Result<(), Refusal> {
    let ranks = CoordinatorDevices::new(devices)?;
    let mut per_rank = vec![0u64; devices.len()];
    for (device, bytes) in owners {
        if let Ok(rank) = ranks.logical_rank(device) {
            let total = &mut per_rank[usize::from(rank)];
            *total = total.checked_add(bytes).ok_or(Refusal::Overflow(SIDECAR_GRAPH_GROWTH))?;
        }
    }
    if let Err(requested) = SIDECAR_GROWTH_BY_RANK.set(per_rank) {
        if SIDECAR_GROWTH_BY_RANK.get() != Some(&requested) {
            return Err(Refusal::InvalidFact("conflicting static sidecar graph growth".into()));
        }
    }
    Ok(())
}

/// Named runtime items for an allocating layout with a live coordinator sample.
pub fn items(rank: usize, occupied: u64, detail: &str) -> impl Iterator<Item = Item> {
    let sample = Item::new(Category::Runtime, "sampled baseline", detail, occupied, Basis::Exact);
    let growth = SIDECAR_GROWTH_BY_RANK.get().and_then(|ranks| ranks.get(rank)).copied().unwrap_or(0);
    std::iter::once(sample).chain((growth > 0).then(|| {
        Item::new(Category::Runtime, SIDECAR_GRAPH_GROWTH, "", growth, Basis::Exact)
            .with_lifetime(ItemLifetime::PostReadyReserve)
    }))
}

/// Match named live samples, including recipes which convert their own sample.
/// A replay of already solved facts can contain this allowance as well.
pub(super) fn charge_sidecar_graph_growth(contract: &mut Contract) {
    let Some(ranks) = SIDECAR_GROWTH_BY_RANK.get() else { return };
    for (rank, &bytes) in ranks.iter().enumerate() {
        if bytes == 0 { continue; }
        let location = super::planner::Location::coordinator(rank as u8);
        let mut sampled = false;
        let mut charged = false;
        for component in &contract.components {
            if let ComponentKind::Allowance(owner) | ComponentKind::PhysicalAllowance(owner) = &component.kind {
                if owner.location == location {
                    sampled |= is_source(&owner.source);
                    charged |= owner.source == SIDECAR_GRAPH_GROWTH;
                }
            }
        }
        if sampled && !charged {
            contract.components.push(Component { activation: Activation::always(),
                bytes: ByteCurve::fixed(bytes, contract.maximum_pages),
                kind: ComponentKind::PhysicalAllowance(Allowance { location, bytes,
                    lifetime: Lifetime::RESIDENT, assumed: false, source: SIDECAR_GRAPH_GROWTH.into() }) });
        }
    }
}

/// Charge each coordinator GPU's pre-weight sample exactly once. Every
/// single-location coordinator device budget whose baseline is
/// `Baseline::Sampled` becomes `Forecast { occupied: 0 }` at its unchanged
/// physical capacity, and its sampled occupancy becomes one named resident
/// `sampled baseline` allowance in `contract`. Host, pinned and Spark budgets
/// keep their samples: that occupancy belongs to other processes.
pub fn charge_once(budgets: &mut [Budget], contract: &mut Contract, family: &str) -> Result<(), Refusal> {
    for budget in budgets {
        let [location] = budget.locations.as_slice() else { continue; };
        if !matches!(location.device, Device::Coordinator(_)) || location.domain != Domain::Device {
            continue;
        }
        let location = *location;
        let Baseline::Sampled { free, source: sample, .. } = &budget.baseline else { continue; };
        let occupied = budget.physical_bytes.checked_sub(*free).ok_or_else(||
            Refusal::InvalidFact(format!("{} sample exceeds physical capacity", budget.id)))?;
        if occupied > 0 {
            contract.components.push(Component { activation: Activation::always(),
                bytes: ByteCurve::fixed(occupied, contract.maximum_pages),
                kind: ComponentKind::Allowance(Allowance { location, bytes: occupied,
                    lifetime: Lifetime::RESIDENT, assumed: false,
                    source: source(&format!("{family} context and selected modules; {occupied} B \
                        occupied at the {free} B free sample of {} B; {sample}", budget.physical_bytes)) }) });
        }
        budget.baseline = Baseline::Forecast { occupied: 0, assumed: false,
            source: "physical capacity; pre-weight occupancy charged once in recipe".into() };
    }
    Ok(())
}

/// Whether a plan admitted through [`charge_once`] charged coordinator `location`'s pre-weight
/// sample (`total_bytes - free_bytes` occupied) exactly once: its budget is no longer
/// `Sampled` but `Forecast { occupied: 0 }`, and one named sampled-baseline owner carries
/// the occupancy (none when the sample is empty). Startup checks call this after admission.
pub fn charged_once(plan: &ResolvedPlan, location: super::planner::Location, total_bytes: u64, free_bytes: u64) -> bool {
    let Some(occupied) = total_bytes.checked_sub(free_bytes) else { return false; };
    let converted = plan.budgets.iter().find(|budget| budget.locations.contains(&location))
        .is_some_and(|budget| matches!(budget.baseline, Baseline::Forecast { occupied: 0, .. }));
    let named = plan.facts.allowances.iter().filter(|owner| owner.location == location && is_source(&owner.source))
        .collect::<Vec<_>>();
    converted && (occupied == 0 && named.is_empty() || named.len() == 1 && named[0].bytes == occupied)
}

/// Admit `recipe` with each coordinator GPU's pre-weight sample charged once.
/// The contract is prepared from the request `solve_prepared` itself prepares
/// with, so the solver sees the same contract plus the named owners.
pub fn solve_prepared(mut request: Request, mut budgets: Vec<Budget>, recipe: &impl Recipe,
    pool: &crate::placement::PoolPolicy, family: &str) -> Result<ResolvedPlan, Refusal> {
    request.pool = pool.requested().map_or(Pin::Auto, Pin::Exact);
    let mut contract = recipe.prepare(&request)?;
    charge_once(&mut budgets, &mut contract, family)?;
    struct Prepared(Contract);
    impl Recipe for Prepared {
        fn prepare(&self, _: &Request) -> Result<Contract, Refusal> { Ok(self.0.clone()) }
    }
    super::planner::solve_prepared(request, budgets, &Prepared(contract), pool)
}

/// A named sampled-baseline owner and a still-sampled budget at the same
/// location would subtract the same physical bytes twice.
pub fn refuse_double_charge(contract: &Contract, budgets: &[Budget]) -> Result<(), Refusal> {
    for component in &contract.components {
        let (ComponentKind::Allowance(owner) | ComponentKind::PhysicalAllowance(owner)) = &component.kind
            else { continue; };
        if !is_source(&owner.source) { continue; }
        // Every budget covering the owner, not only the first.
        let sampled = budgets.iter().find(|budget| budget.locations.contains(&owner.location)
            && matches!(budget.baseline, Baseline::Sampled { free, .. } if free < budget.physical_bytes));
        if let Some(budget) = sampled {
            return Err(Refusal::InvalidFact(format!(
                "{} sampled baseline is charged twice: still Baseline::Sampled and owned by {:?}; \
                use sampled_baseline::charge_once", budget.id, owner.source)));
        }
    }
    Ok(())
}

/// A coordinator GPU's live pre-weight sample is one named owner (`charge_once`),
/// never budget-side occupancy the ledgers cannot name: every family charges it
/// the same way, once.
pub fn refuse_unconverted(budgets: &[Budget]) -> Result<(), Refusal> {
    for budget in budgets {
        let coordinator = budget.locations.iter().any(|location|
            matches!(location.device, Device::Coordinator(_)) && location.domain == Domain::Device);
        if coordinator && matches!(budget.baseline, Baseline::Sampled { free, .. } if free < budget.physical_bytes) {
            return Err(Refusal::InvalidFact(format!(
                "{} pre-weight sample is still Baseline::Sampled; charge it once as a named owner \
                with sampled_baseline::charge_once", budget.id)));
        }
    }
    Ok(())
}

/// Family tests: the same facts admitted with each coordinator's pre-weight
/// occupancy as a budget-side forecast and as a live sample.
#[cfg(any(test, feature = "test-support"))]
pub mod testing {
    use super::*;
    use crate::placement::planner::Location;

    /// `forecast`'s coordinator budgets each carry `Forecast { occupied }`;
    /// the returned budgets hold the same bytes as a `Phase::Load` sample.
    pub fn sampled(forecast: &[Budget]) -> (Vec<Budget>, Vec<(Location, u64)>) {
        let mut samples = Vec::new();
        let budgets = forecast.iter().cloned().map(|mut budget| {
            if let ([location], Baseline::Forecast { occupied, .. }) = (budget.locations.as_slice(), &budget.baseline) {
                if matches!(location.device, Device::Coordinator(_)) && location.domain == Domain::Device {
                    samples.push((*location, *occupied));
                    budget.baseline = Baseline::Sampled { free: budget.physical_bytes - occupied,
                        phase: super::super::planner::Phase::Load, source: "fixture pre-weight sample".into() };
                }
            }
            budget
        }).collect();
        assert!(!samples.is_empty() && samples.iter().all(|(_, bytes)| *bytes > 0), "{samples:?}");
        (budgets, samples)
    }

    /// The same budgets with each coordinator's sampled occupancy left budget-side as an
    /// equal forecast: the reference a once-charged owner must leave capacity-neutral.
    pub fn budget_side(budgets: &[Budget]) -> Vec<Budget> {
        budgets.iter().cloned().map(|mut budget| {
            if let ([location], Baseline::Sampled { free, source, .. }) = (budget.locations.as_slice(), &budget.baseline) {
                if matches!(location.device, Device::Coordinator(_)) && location.domain == Domain::Device {
                    budget.baseline = Baseline::Forecast { occupied: budget.physical_bytes - free,
                        source: format!("budget-side reference of {source}"), assumed: false };
                }
            }
            budget
        }).collect()
    }

    /// The sample is one named resident owner per coordinator rank, and
    /// every admitted fact, decision and pool is identical to the forecast.
    pub fn assert_charged_once(forecast: &ResolvedPlan, sampled: &ResolvedPlan, samples: &[(Location, u64)]) {
        let owners = |plan: &ResolvedPlan| plan.facts.allowances.iter()
            .filter(|owner| is_source(&owner.source)).cloned().collect::<Vec<_>>();
        assert!(owners(forecast).is_empty());
        let charged = owners(sampled);
        assert_eq!(charged.len(), samples.len(), "{charged:?}");
        for &(location, bytes) in samples {
            let owner = charged.iter().filter(|owner| owner.location == location).collect::<Vec<_>>();
            assert_eq!(owner.len(), 1, "{location:?}");
            assert_eq!((owner[0].bytes, owner[0].lifetime, owner[0].assumed), (bytes, Lifetime::RESIDENT, false));
            let budget = sampled.budgets.iter().find(|budget| budget.locations == [location]).unwrap();
            assert!(matches!(budget.baseline, Baseline::Forecast { occupied: 0, assumed: false, .. }), "{budget:?}");
        }
        let mut facts = sampled.facts.clone();
        facts.allowances.retain(|owner| !is_source(&owner.source));
        assert_eq!(facts, forecast.facts);
        assert_eq!((&sampled.decisions, sampled.pool_tokens, sampled.served_context(), &sampled.pool_policy),
            (&forecast.decisions, forecast.pool_tokens, forecast.served_context(), &forecast.pool_policy));
        // Remaining room per budget and phase is unchanged: the bytes moved, never doubled.
        let room = |plan: &ResolvedPlan| plan.phases.iter().map(|phase|
            (phase.budget.clone(), phase.phase, phase.available.checked_sub(phase.owned + phase.opaque)))
            .collect::<Vec<_>>();
        assert_eq!(room(sampled), room(forecast));
    }

    /// Per-rank placement ledgers: the sample adds exactly one named row of
    /// its bytes to its rank, and every other row is unchanged.
    pub fn assert_ledger_gains_owner(forecast: &[Vec<cuteafd_core::memory_layout::Item>],
        sampled: &[Vec<cuteafd_core::memory_layout::Item>], samples: &[(Location, u64)]) {
        assert_eq!(sampled.len(), forecast.len());
        for (rank, (sampled, forecast)) in sampled.iter().zip(forecast).enumerate() {
            let (owners, rest): (Vec<_>, Vec<_>) = sampled.iter().cloned().partition(|item| is_source(&item.group));
            let bytes = samples.iter().find(|(location, _)| *location == Location::coordinator(rank as u8))
                .map(|(_, bytes)| *bytes);
            assert_eq!(owners.iter().map(|item| item.bytes).collect::<Vec<_>>(), Vec::from_iter(bytes), "rank {rank}");
            assert_eq!(&rest, forecast, "rank {rank}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::planner::{Location, Phase};

    #[test]
    fn source_identity_does_not_match_anonymous_allowances() {
        assert!(super::is_source(&super::source("Dense Qwen context and selected modules")));
        assert!(!super::is_source("sampled baseline estimate"));
        assert!(!super::is_source("estimated runtime growth"));
    }

    fn sampled(id: &str, locations: Vec<Location>, physical: u64, free: u64) -> Budget {
        Budget { id: id.into(), locations, physical_bytes: physical, logical_bytes: physical, headroom: 0,
            baseline: Baseline::Sampled { free, phase: Phase::Load, source: "fixture sample".into() } }
    }

    fn no_facts() -> crate::placement::planner::Facts {
        crate::placement::planner::Facts { phase_order: crate::placement::planner::PhaseOrder::TARGET_THEN_DRAFT,
            allocations: vec![], resident_weights: vec![], deferred: vec![], sequential: vec![],
            reservations: vec![], allowances: vec![], driver_page_tables: vec![], allocation_granularity: vec![] }
    }

    fn sampled_owners(contract: &Contract) -> Vec<(Location, u64)> {
        contract.components.iter().filter_map(|component| match &component.kind {
            ComponentKind::Allowance(owner) if is_source(&owner.source) => Some((owner.location, owner.bytes)),
            _ => None,
        }).collect()
    }

    #[test]
    fn charge_once_moves_each_gpu_sample_into_one_owner_and_keeps_host_samples() {
        let host = vec![Location::HOST, Location::PINNED];
        let mut budgets = vec![sampled("rtx0", vec![Location::coordinator(0)], 1000, 700),
            sampled("rtx1", vec![Location::coordinator(1)], 1000, 1000),
            sampled("host", host.clone(), 4000, 3000)];
        let mut contract = Contract::fixed(64, 8, 1, no_facts());
        charge_once(&mut budgets, &mut contract, "Fixture").unwrap();
        // rtx1 held nothing at its sample: no zero-byte owner.
        assert_eq!(sampled_owners(&contract), [(Location::coordinator(0), 300)]);
        for budget in &budgets[..2] {
            assert!(matches!(budget.baseline, Baseline::Forecast { occupied: 0, assumed: false, .. }));
            assert_eq!(budget.available().unwrap(), 1000);
        }
        assert_eq!(budgets[2].baseline, sampled("host", host, 4000, 3000).baseline);
        // A second pass finds nothing left to charge.
        charge_once(&mut budgets, &mut contract, "Fixture").unwrap();
        assert_eq!(sampled_owners(&contract).len(), 1);
        refuse_double_charge(&contract, &budgets).unwrap();
    }

    #[test]
    fn charge_once_refuses_a_sample_above_physical_capacity() {
        let mut budgets = vec![sampled("rtx0", vec![Location::coordinator(0)], 1000, 1001)];
        let mut contract = Contract::fixed(64, 8, 1, no_facts());
        assert!(charge_once(&mut budgets, &mut contract, "Fixture").is_err());
    }

    #[test]
    fn owner_beside_a_still_sampled_budget_is_a_double_charge() {
        let mut budgets = vec![sampled("rtx0", vec![Location::coordinator(0)], 1000, 700)];
        let mut contract = Contract::fixed(64, 8, 1, no_facts());
        charge_once(&mut budgets, &mut contract, "Fixture").unwrap();
        let unconverted = vec![sampled("rtx0", vec![Location::coordinator(0)], 1000, 700)];
        assert!(matches!(refuse_double_charge(&contract, &unconverted),
            Err(Refusal::InvalidFact(detail)) if detail.contains("charged twice")));
        // A sample that saw nothing held is not a second charge.
        let empty = vec![sampled("rtx0", vec![Location::coordinator(0)], 1000, 1000)];
        refuse_double_charge(&contract, &empty).unwrap();
    }

    #[test]
    fn double_charge_is_found_behind_an_earlier_converted_budget_at_the_same_location() {
        let mut budgets = vec![sampled("rtx0", vec![Location::coordinator(0)], 1000, 700)];
        let mut contract = Contract::fixed(64, 8, 1, no_facts());
        charge_once(&mut budgets, &mut contract, "Fixture").unwrap();
        let converted = budgets.remove(0);
        assert!(matches!(converted.baseline, Baseline::Forecast { occupied: 0, .. }));
        let shadowed = vec![converted, sampled("rtx0-shadow", vec![Location::coordinator(0)], 1000, 700)];
        assert!(matches!(refuse_double_charge(&contract, &shadowed),
            Err(Refusal::InvalidFact(detail)) if detail.contains("rtx0-shadow") && detail.contains("charged twice")));
    }

    /// The global guard: no family reaches the planner with a coordinator sample left in its
    /// budget, so none can charge it twice or leave it unnamed in the ledgers.
    #[test]
    fn planner_refuses_an_unconverted_coordinator_sample_and_admits_once_charged() {
        let host = vec![Location::HOST, Location::PINNED];
        let budgets = vec![sampled("rtx0", vec![Location::coordinator(0)], 1 << 30, 700 << 20),
            sampled("host", host.clone(), 4 << 30, 3 << 30),
            sampled("spark0", vec![Location { device: Device::Spark(0), domain: Domain::Managed }], 1 << 30, 900 << 20)];
        assert!(matches!(refuse_unconverted(&budgets),
            Err(Refusal::InvalidFact(detail)) if detail.contains("rtx0") && detail.contains("charge_once")));
        // Host, pinned and Spark samples stay budget-side; an empty coordinator sample is no charge.
        refuse_unconverted(&budgets[1..]).unwrap();
        refuse_unconverted(&[sampled("rtx0", vec![Location::coordinator(0)], 1 << 30, 1 << 30)]).unwrap();
        // The planner itself refuses the unconverted sample, and passes it once charged.
        struct Fixed(Contract);
        impl Recipe for Fixed {
            fn prepare(&self, _: &Request) -> Result<Contract, Refusal> { Ok(self.0.clone()) }
        }
        let request = Request { context: (64).into(), pool: Pin::Auto, onboard: Pin::Auto, prefill: Pin::Auto,
            spark_reply_formats: Default::default(), operation: crate::placement::planner::Operation::Serving,
            resident_weight_limit: None };
        let unconverted = |result: &Result<ResolvedPlan, Refusal>|
            matches!(result, Err(Refusal::InvalidFact(detail)) if detail.contains("charge_once"));
        let mut contract = Contract::fixed(64, 8, 1, no_facts());
        contract.variables = vec![crate::placement::planner::Variable::Prefill(vec![
            crate::placement::planner::PrefillShape { rows: 64, waves: 1 }]),
            crate::placement::planner::Variable::Lanes(vec![1])];
        let budgets = budgets[..2].to_vec();
        let refused = super::super::planner::solve(request.clone(), budgets.clone(), &Fixed(contract.clone()));
        assert!(unconverted(&refused), "{:?}", refused.err());
        let (mut charged, mut contract) = (budgets, contract);
        charge_once(&mut charged, &mut contract, "Fixture").unwrap();
        let admitted = super::super::planner::solve(request, charged, &Fixed(contract));
        assert!(admitted.is_ok(), "{:?}", admitted.err());
    }
}
