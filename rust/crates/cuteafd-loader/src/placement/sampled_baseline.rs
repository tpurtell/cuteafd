//! Already-held physical occupancy moved from a sampled budget into a named owner.
//! Reserve overrides must preserve these bytes rather than treating them as headroom.
use super::planner::{Activation, Allowance, Baseline, Budget, ByteCurve, Component, ComponentKind,
    Contract, Device, Domain, Lifetime, Refusal};

const SOURCE: &str = "sampled baseline: ";

pub fn source(family_detail: &str) -> String { format!("{SOURCE}{family_detail}") }
pub fn is_source(source: &str) -> bool { source.starts_with(SOURCE) }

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

/// A named sampled-baseline owner and a still-sampled budget at the same
/// location would subtract the same physical bytes twice.
pub(crate) fn refuse_double_charge(contract: &Contract, budgets: &[Budget]) -> Result<(), Refusal> {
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
}
