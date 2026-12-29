//! Propagate finite domains, price surviving assignments, materialize one winner.
use super::*;

#[derive(Debug, Clone, Copy, Default)]
struct Cost {
    owned: u64,
    opaque: u64,
    owned_slope: u64,
    opaque_slope: u64,
}
impl Cost {
    fn add(&mut self, other: Self) -> Result<(), Refusal> {
        self.owned = self
            .owned
            .checked_add(other.owned)
            .ok_or(Refusal::Overflow("owned cost"))?;
        self.opaque = self
            .opaque
            .checked_add(other.opaque)
            .ok_or(Refusal::Overflow("opaque cost"))?;
        self.owned_slope = self
            .owned_slope
            .checked_add(other.owned_slope)
            .ok_or(Refusal::Overflow("owned slope"))?;
        self.opaque_slope = self
            .opaque_slope
            .checked_add(other.opaque_slope)
            .ok_or(Refusal::Overflow("opaque slope"))?;
        Ok(())
    }
    fn required(self) -> Result<u64, Refusal> {
        self.owned
            .checked_add(self.opaque)
            .ok_or(Refusal::Overflow("phase cost"))
    }
    fn slope(self) -> Result<u64, Refusal> {
        self.owned_slope
            .checked_add(self.opaque_slope)
            .ok_or(Refusal::Overflow("phase slope"))
    }
    fn at(self, delta: u64) -> Result<Self, Refusal> {
        Ok(Self {
            owned: self
                .owned_slope
                .checked_mul(delta)
                .and_then(|n| self.owned.checked_add(n))
                .ok_or(Refusal::Overflow("owned curve"))?,
            opaque: self
                .opaque_slope
                .checked_mul(delta)
                .and_then(|n| self.opaque.checked_add(n))
                .ok_or(Refusal::Overflow("opaque curve"))?,
            ..self
        })
    }
}
struct Group {
    activation: Activation,
    /// [piece][budget x phase], precomputed once, without allocation metadata.
    costs: Vec<Vec<Cost>>,
}
struct Mapping {
    location: Location,
    model: DriverPageTableModel,
    activation: Activation,
    rows: Vec<usize>,
    bytes: ByteCurve,
}
struct Rounded {
    activation: Activation,
    rows: Vec<usize>,
    opaque: bool,
    bytes: ByteCurve,
}
enum SmallPoolSourceKind {
    /// Pre-summed fixed sub-MiB requests of one `IndependentLarge` granularity owner.
    Fixed { bytes: u64 },
    /// One coordinator device backing that contributes when no active
    /// `AllocationGranularity` backs its id and its per-backing request is `<= SMALL`.
    Allocation {
        granularity_activations: Vec<Activation>,
        bytes: ByteCurve,
    },
}
struct SmallPoolSource {
    activation: Activation,
    phases: std::ops::RangeInclusive<usize>,
    kind: SmallPoolSourceKind,
}
struct SmallPool {
    activation: Activation,
    budget: usize,
    sources: Vec<SmallPoolSource>,
}
pub(super) struct Compiled {
    starts: Vec<u64>,
    mappings: Vec<Mapping>,
    rounded: Vec<Rounded>,
    small_pools: Vec<SmallPool>,
    pool_page_multiple: u64,
    phase_order: PhaseOrder,
    groups: Vec<Group>,
    rows: usize,
    memory_rows: usize,
    resident_weight_limit: Option<ResidentWeights>,
}
impl Compiled {
    pub(super) fn new(contract: &Contract, budgets: &[Budget]) -> Result<Self, Refusal> {
        let mut starts = BTreeSet::from([1, contract.maximum_pages + 1]);
        for component in &contract.components {
            for piece in &component.bytes.0 {
                starts.insert(piece.first);
            }
        }
        let starts: Vec<_> = starts.into_iter().collect();
        let memory_rows = budgets.len() * contract.phase_order.phases().len();
        let rows = memory_rows + contract.gpus;
        let mut groups = BTreeMap::<Activation, Vec<Vec<Cost>>>::new();
        let mut mappings = Vec::new();
        let mut rounded = Vec::new();
        let mut small_pools = Vec::new();
        let phase_range = |lifetime: Lifetime| -> Option<std::ops::RangeInclusive<usize>> {
            let mut first = None;
            let mut last = 0usize;
            for (index, &phase) in contract.phase_order.phases().iter().enumerate() {
                if lifetime.contains(phase, contract.phase_order) {
                    first.get_or_insert(index);
                    last = index;
                }
            }
            first.map(|start| start..=last)
        };
        let always = Activation::always();
        for component in &contract.components {
            let ComponentKind::SmallRequestPool { location } = &component.kind else { continue };
            let budget = budgets.iter().position(|b| b.locations.contains(location))
                .ok_or_else(|| Refusal::InvalidFact("small-request pool has no physical budget".into()))?;
            let mut backed_by_id = BTreeMap::<&str, Vec<Activation>>::new();
            let mut sources = Vec::new();
            for other in &contract.components {
                let ComponentKind::AllocationGranularity(owner) = &other.kind else { continue };
                if owner.location != *location { continue; }
                for backing in &owner.backings {
                    backed_by_id.entry(backing.backing.as_str()).or_default().push(other.activation.clone());
                }
                let (count, bytes) = super::granularity::small_pool_independent_large(owner)?;
                if count > 0 {
                    if let Some(phases) = phase_range(owner.lifetime) {
                        sources.push(SmallPoolSource {
                            activation: other.activation.clone(),
                            phases,
                            kind: SmallPoolSourceKind::Fixed { bytes },
                        });
                    }
                }
            }
            for other in &contract.components {
                let ComponentKind::Allocation { template, offset: None, deferred: false, .. } = &other.kind
                    else { continue };
                if !super::granularity::small_pool_allocation_eligible(template, *location) {
                    continue;
                }
                let granularity_activations = backed_by_id.get(template.id.as_str()).cloned().unwrap_or_default();
                if granularity_activations.iter().any(|act| act == &always) {
                    continue;
                }
                if !super::granularity::small_pool_curve_possible(&other.bytes)? {
                    continue;
                }
                if let Some(phases) = phase_range(template.lifetime) {
                    sources.push(SmallPoolSource {
                        activation: other.activation.clone(),
                        phases,
                        kind: SmallPoolSourceKind::Allocation {
                            granularity_activations,
                            bytes: other.bytes.clone(),
                        },
                    });
                }
            }
            small_pools.push(SmallPool {
                activation: component.activation.clone(),
                budget,
                sources,
            });
        }
        for component in &contract.components {
            let (charged_rows, opaque) = if let ComponentKind::ResidentWeight(owner) = &component.kind {
                let Device::Coordinator(gpu) = owner.location.device else { continue };
                (vec![memory_rows + usize::from(gpu)], false)
            } else if let Some((location, lifetime, opaque)) = component.charge() {
                let budget = budgets.iter().position(|b| b.locations.contains(&location))
                    .ok_or_else(|| Refusal::InvalidFact("component has no physical budget".into()))?;
                let charged = contract.phase_order.phases().iter().enumerate()
                    .filter(|(_, at)| lifetime.contains(**at, contract.phase_order))
                    .map(|(phase, _)| budget * contract.phase_order.phases().len() + phase)
                    .collect();
                (charged, opaque)
            } else {
                continue;
            };
            let driver = match component.kind {
                ComponentKind::DriverPageTables { model, location, .. } => Some((model, location)),
                _ => None,
            };
            // Even fixed portable backings share a staircase with variable
            // ones. Keep their raw costs as lower bounds for pruning.
            if let Some((model, location)) = driver.filter(|(model, _)| *model == DriverPageTableModel::Sm120Portable
                || component.bytes.0.iter()
                .any(|piece| piece.bytes_per_page % model.quantum() != 0 || piece.granularity != 1)) {
                mappings.push(Mapping { location, model, activation: component.activation.clone(), rows: charged_rows,
                    bytes: component.bytes.clone() });
                continue;
            }
            if component.bytes.0.iter().any(|piece| piece.granularity != 1) {
                rounded.push(Rounded { activation: component.activation.clone(), rows: charged_rows.clone(),
                    opaque, bytes: component.bytes.clone() });
            }
            let costs = groups
                .entry(component.activation.clone())
                .or_insert_with(|| vec![vec![Cost::default(); rows]; starts.len() - 1]);
            for (index, &first) in starts[..starts.len() - 1].iter().enumerate() {
                let piece = component.bytes.piece(first)?;
                // Raw affine costs are a lower bound; each backing's exact
                // round-up is applied separately when pricing a complete choice.
                let bytes = piece.raw_at(first)?;
                let (bytes, slope) = if let Some((model, _)) = driver {
                    (model.bytes(bytes), piece.bytes_per_page / model.quantum() * model.bytes_per_quantum())
                } else { (bytes, piece.bytes_per_page) };
                let cost = if opaque {
                    Cost { opaque: bytes, opaque_slope: slope, ..Cost::default() }
                } else {
                    Cost { owned: bytes, owned_slope: slope, ..Cost::default() }
                };
                for &row in &charged_rows {
                    costs[index][row].add(cost)?;
                }
            }
        }
        Ok(Self {
            starts,
            mappings,
            rounded,
            small_pools,
            pool_page_multiple: contract.pool_page_multiple,
            phase_order: contract.phase_order,
            rows,
            memory_rows,
            resident_weight_limit: contract.resident_weight_limit,
            groups: groups
                .into_iter()
                .map(|(activation, costs)| Group { activation, costs })
                .collect(),
        })
    }
    fn available(&self, row: usize, budgets: &[Budget]) -> Result<u64, Refusal> {
        if row < self.memory_rows {
            budgets[row / self.phase_order.phases().len()].available()
        } else {
            Ok(self.resident_weight_limit.map_or(u64::MAX, |limit| limit.0))
        }
    }
    fn capacity(&self, rows: &[u64], budgets: &[Budget]) -> Result<(), Refusal> {
        for (row, &required) in rows.iter().enumerate() {
            let available = self.available(row, budgets)?;
            if required <= available { continue; }
            return Err(if row < self.memory_rows {
                Refusal::Capacity {
                    budget: budgets[row / self.phase_order.phases().len()].id.clone(),
                    phase: self.phase_order.phases()[row % self.phase_order.phases().len()],
                    required, available, owners: vec![],
                }
            } else {
                Refusal::ResidentWeightLimit {
                    gpu: (row - self.memory_rows) as u8, required, limit: available,
                }
            });
        }
        Ok(())
    }
    fn costs(&self, selected: &[usize], piece: usize) -> Result<Vec<Cost>, Refusal> {
        let mut costs = vec![Cost::default(); self.rows];
        for group in &self.groups {
            if group.activation.active(selected) {
                for (sum, &cost) in costs.iter_mut().zip(&group.costs[piece]) {
                    sum.add(cost)?;
                }
            }
        }
        Ok(costs)
    }
    fn piece(&self, pages: u64) -> usize {
        self.starts.partition_point(|&start| start <= pages) - 1
    }
    fn exact_costs(&self, selected: &[usize], pages: u64) -> Result<Vec<Cost>, Refusal> {
        let index = self.piece(pages);
        let mut costs = self.costs(selected, index)?.into_iter()
            .map(|cost| cost.at(pages - self.starts[index])).collect::<Result<Vec<_>, _>>()?;
        for rounded in self.rounded.iter().filter(|owner| owner.activation.active(selected)) {
            let piece = rounded.bytes.piece(pages)?;
            let tail = piece.at(pages)? - piece.raw_at(pages)?;
            for &row in &rounded.rows {
                costs[row].add(if rounded.opaque { Cost { opaque: tail, ..Cost::default() } }
                    else { Cost { owned: tail, ..Cost::default() } })?;
            }
        }
        self.add_mapping_costs(selected, pages, &mut costs)?;
        self.add_small_pool_costs(selected, pages, &mut costs)?;
        Ok(costs)
    }
    fn add_mapping_costs(&self, selected: &[usize], pages: u64, costs: &mut [Cost]) -> Result<(), Refusal> {
        // A budget can span several GPUs. Each live (GPU, phase) has
        // its own block tail, even when their budget row is shared.
        let mut portable = BTreeMap::<_, u64>::new();
        for mapping in self.mappings.iter().filter(|mapping| mapping.activation.active(selected)) {
            let bytes = mapping.model.bytes(mapping.bytes.at(pages)?);
            for &row in &mapping.rows {
                if mapping.model == DriverPageTableModel::Sm120Portable {
                    let total = portable.entry((mapping.location, row)).or_default();
                    *total = total.checked_add(bytes).ok_or(Refusal::Overflow("portable page tables"))?;
                } else {
                    costs[row].add(Cost { opaque: bytes, ..Cost::default() })?;
                }
            }
        }
        for ((_, row), total) in portable {
            costs[row].add(Cost { opaque: portable_table_bytes(total)?, ..Cost::default() })?;
        }
        Ok(())
    }
    fn add_small_pool_costs(&self, selected: &[usize], pages: u64, costs: &mut [Cost]) -> Result<(), Refusal> {
        if self.small_pools.is_empty() {
            return Ok(());
        }
        let phase_count = self.phase_order.phases().len();
        let mut requested = vec![0u64; phase_count];
        for pool in self.small_pools.iter().filter(|pool| pool.activation.active(selected)) {
            requested.fill(0);
            for source in &pool.sources {
                if !source.activation.active(selected) { continue; }
                let bytes = match &source.kind {
                    SmallPoolSourceKind::Fixed { bytes } => *bytes,
                    SmallPoolSourceKind::Allocation { granularity_activations, bytes } => {
                        if granularity_activations.iter().any(|act| act.active(selected)) {
                            continue;
                        }
                        let Some((_, bytes)) = super::granularity::small_pool_curve_bytes(bytes, pages)? else {
                            continue;
                        };
                        bytes
                    }
                };
                for phase in source.phases.clone() {
                    requested[phase] = requested[phase].checked_add(bytes)
                        .ok_or(Refusal::Overflow("small cudaMalloc requests"))?;
                }
            }
            for (phase, &sum) in requested.iter().enumerate() {
                if sum == 0 { continue; }
                let tail = super::granularity::small_pool_tail_bytes(sum)?;
                if tail > 0 {
                    let row = pool.budget * phase_count + phase;
                    costs[row].add(Cost { opaque: tail, ..Cost::default() })?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn phases(
        &self,
        budgets: &[Budget],
        selected: &[usize],
        pages: u64,
    ) -> Result<Vec<PhaseBudget>, Refusal> {
        self.exact_costs(selected, pages)?.into_iter().take(self.memory_rows).enumerate()
            .map(|(row, cost)| {
                let budget = &budgets[row / self.phase_order.phases().len()];
                Ok(PhaseBudget {
                    budget: budget.id.clone(),
                    phase: self.phase_order.phases()[row % self.phase_order.phases().len()],
                    owned: cost.owned,
                    opaque: cost.opaque,
                    available: budget.available()?,
                })
            }).collect()
    }
    fn weights(&self, selected: &[usize], pages: u64) -> Result<Vec<ResidentWeights>, Refusal> {
        self.exact_costs(selected, pages)?.into_iter().skip(self.memory_rows)
            .map(|cost| Ok(ResidentWeights(cost.required()?))).collect()
    }
    pub(super) fn limit(
        &self,
        budgets: &[Budget],
        selected: &[usize],
        lower: u64,
        upper: u64,
    ) -> Result<Option<u64>, Refusal> {
        let mut answer = None;
        for piece in 0..self.starts.len() - 1 {
            let first = self.starts[piece].max(lower).div_ceil(self.pool_page_multiple)
                .checked_mul(self.pool_page_multiple).ok_or(Refusal::Overflow("pool page alignment"))?;
            let mut last = (self.starts[piece + 1] - 1).min(upper);
            if first > last {
                continue;
            }
            // Fixed prefix chunks should not force binary search over the
            // entire KV domain. Their aggregate is constant within a piece.
            let mut costs = self.costs(selected, piece)?;
            let mapping_varies = self.mappings.iter().any(|mapping| mapping.activation.active(selected)
                && mapping.bytes.piece(first).is_ok_and(|curve| curve.bytes_per_page != 0));
            if !mapping_varies {
                self.add_mapping_costs(selected, first, &mut costs)?;
            }
            let small_pool_varies = self.small_pools.iter().any(|pool| {
                pool.activation.active(selected) && pool.sources.iter().any(|source| {
                    source.activation.active(selected) && match &source.kind {
                        SmallPoolSourceKind::Fixed { .. } => false,
                        SmallPoolSourceKind::Allocation { granularity_activations, bytes } => {
                            !granularity_activations.iter().any(|act| act.active(selected))
                                && bytes.piece(first).is_ok_and(|curve| {
                                    super::granularity::small_pool_piece_varies(curve, first).unwrap_or(true)
                                })
                        }
                    }
                })
            });
            if !small_pool_varies {
                self.add_small_pool_costs(selected, first, &mut costs)?;
            }
            let mut refine = mapping_varies || small_pool_varies;
            for (row, cost) in costs.into_iter().enumerate() {
                let cost = cost.at(first - self.starts[piece])?;
                let available = self.available(row, budgets)?;
                let required = cost.required()?;
                if required > available {
                    last = 0;
                    break;
                }
                let slope = cost.slope()?;
                if slope != 0 {
                    last = last.min(first.saturating_add((available - required) / slope));
                }
                let mut rounded = self.rounded.iter()
                    .filter(|owner| owner.activation.active(selected) && owner.rows.contains(&row));
                if let Some(owner) = rounded.next() {
                    let curve = owner.bytes.piece(first)?;
                    if rounded.next().is_none() && slope == curve.bytes_per_page
                        && curve.splits_exactly()
                    {
                        // A single rounded request plus fixed owners has an
                        // exact O(1) inverse, independent of the page domain.
                        let fixed = required - curve.raw_at(first)?;
                        last = curve.last_affordable(available - fixed)?.map_or(0, |n| last.min(n));
                    } else {
                        refine = true;
                    }
                }
            }
            last = last / self.pool_page_multiple * self.pool_page_multiple;
            if first <= last && refine {
                // Exact per-backing rounding is a monotone staircase, not a
                // page-rounded affine slope. Refine only the analytical bound.
                let fits = |pages| -> Result<bool, Refusal> {
                    Ok(self.exact_costs(selected, pages)?.into_iter().enumerate()
                        .map(|(row, cost)| Ok(cost.required()? <= self.available(row, budgets)?))
                        .collect::<Result<Vec<_>, Refusal>>()?.into_iter().all(|fits| fits))
                };
                if !fits(first)? { continue; }
                let mut low = first / self.pool_page_multiple;
                let mut high = last / self.pool_page_multiple;
                while low < high {
                    let middle = low + (high - low).div_ceil(2);
                    if fits(middle * self.pool_page_multiple)? { low = middle; }
                    else { high = middle - 1; }
                }
                last = low * self.pool_page_multiple;
            }
            if first <= last {
                answer = Some(last);
            }
        }
        Ok(answer)
    }
    /// Independent intercept/slope minima underprice every surviving assignment.
    /// Their closed-form limit is therefore a true upper bound, even when the
    /// cheapest intercept and slope come from different options.
    fn upper_bound(
        &self,
        budgets: &[Budget],
        domains: &[Vec<usize>],
        lower: u64,
        upper: u64,
    ) -> Result<Option<u64>, Refusal> {
        let mut answer = None;
        for piece in 0..self.starts.len() - 1 {
            let first = self.starts[piece].max(lower).div_ceil(self.pool_page_multiple)
                .checked_mul(self.pool_page_multiple).ok_or(Refusal::Overflow("pool page alignment"))?;
            let mut last = (self.starts[piece + 1] - 1).min(upper);
            if first > last {
                continue;
            }
            let mut result = vec![Cost::default(); self.rows];
            let mut local = BTreeMap::<usize, Vec<Vec<Cost>>>::new();
            for group in &self.groups {
                if group.activation.guaranteed(domains) {
                    for (sum, &cost) in result.iter_mut().zip(&group.costs[piece]) {
                        sum.add(cost.at(first - self.starts[piece])?)?;
                    }
                } else if let Some(variable) = group.activation.local_variable() {
                    let values = local.entry(variable).or_insert_with(|| {
                        vec![vec![Cost::default(); self.rows]; domains[variable].len()]
                    });
                    for (&option, costs) in domains[variable].iter().zip(values) {
                        if group
                            .activation
                            .clauses
                            .iter()
                            .any(|c| c[0].option == option)
                        {
                            for (sum, &cost) in costs.iter_mut().zip(&group.costs[piece]) {
                                sum.add(cost.at(first - self.starts[piece])?)?;
                            }
                        }
                    }
                }
            }
            for values in local.into_values() {
                for (row, sum) in result.iter_mut().enumerate() {
                    let mut bytes = u64::MAX;
                    let mut slope = u64::MAX;
                    for option in &values {
                        bytes = bytes.min(option[row].required()?);
                        slope = slope.min(option[row].slope()?);
                    }
                    sum.add(Cost {
                        owned: bytes,
                        owned_slope: slope,
                        ..Cost::default()
                    })?;
                }
            }
            for (row, cost) in result.into_iter().enumerate() {
                let available = self.available(row, budgets)?;
                let required = cost.required()?;
                if required > available {
                    last = 0;
                    break;
                }
                let slope = cost.slope()?;
                if slope != 0 {
                    last = last.min(first.saturating_add((available - required) / slope));
                }
            }
            last = last / self.pool_page_multiple * self.pool_page_multiple;
            if first <= last {
                answer = Some(last);
            }
        }
        Ok(answer)
    }
    fn group_minimum(&self, group: &Group, lower: u64, upper: u64) -> Result<Vec<u64>, Refusal> {
        let mut result = vec![u64::MAX; self.rows];
        for piece in 0..self.starts.len() - 1 {
            let first = self.starts[piece].max(lower);
            if first > upper || first >= self.starts[piece + 1] {
                continue;
            }
            for (value, &cost) in result.iter_mut().zip(&group.costs[piece]) {
                *value = (*value).min(cost.at(first - self.starts[piece])?.required()?);
            }
        }
        Ok(result)
    }
    fn lower_bound(
        &self,
        domains: &[Vec<usize>],
        lower: u64,
        upper: u64,
    ) -> Result<Vec<u64>, Refusal> {
        if lower == upper && domains.iter().all(|domain| domain.len() == 1) {
            return self.exact_costs(&selected(domains), lower)?.into_iter()
                .map(Cost::required).collect();
        }
        let mut result = vec![0u64; self.rows];
        let mut local = BTreeMap::<usize, Vec<Vec<u64>>>::new();
        for group in &self.groups {
            let minimum = self.group_minimum(group, lower, upper)?;
            if group.activation.guaranteed(domains) {
                add_bytes(&mut result, &minimum)?;
            } else if let Some(variable) = group.activation.local_variable() {
                let values = local
                    .entry(variable)
                    .or_insert_with(|| vec![vec![0; self.rows]; domains[variable].len()]);
                for (&option, costs) in domains[variable].iter().zip(values) {
                    if group
                        .activation
                        .clauses
                        .iter()
                        .any(|c| c[0].option == option)
                    {
                        add_bytes(costs, &minimum)?;
                    }
                }
            }
        }
        for mapping in &self.mappings {
            let mut minimum = u64::MAX;
            for piece in &mapping.bytes.0 {
                let first = lower.max(piece.first);
                if first <= upper.min(piece.last) {
                    minimum = minimum.min(mapping.model.bytes(mapping.bytes.at(first)?));
                }
            }
            let mut bytes = vec![0; self.rows];
            for &row in &mapping.rows { bytes[row] = minimum; }
            if mapping.activation.guaranteed(domains) {
                add_bytes(&mut result, &bytes)?;
            } else if let Some(variable) = mapping.activation.local_variable() {
                let values = local.entry(variable)
                    .or_insert_with(|| vec![vec![0; self.rows]; domains[variable].len()]);
                for (&option, costs) in domains[variable].iter().zip(values) {
                    if mapping.activation.clauses.iter().any(|clause| clause[0].option == option) {
                        add_bytes(costs, &bytes)?;
                    }
                }
            }
        }
        for values in local.into_values() {
            let minimum: Vec<_> = (0..self.rows)
                .map(|row| values.iter().map(|v| v[row]).min().unwrap_or(0))
                .collect();
            add_bytes(&mut result, &minimum)?;
        }
        Ok(result)
    }
}
fn add_bytes(destination: &mut [u64], bytes: &[u64]) -> Result<(), Refusal> {
    for (sum, &n) in destination.iter_mut().zip(bytes) {
        *sum = sum
            .checked_add(n)
            .ok_or(Refusal::Overflow("cost lower bound"))?;
    }
    Ok(())
}
fn compatible(contract: &Contract, domains: &[Vec<usize>]) -> bool {
    contract.requires.iter().all(|r| {
        domains[r.when.variable] != [r.when.option]
            || r.any_of
                .iter()
                .any(|c| domains[c.variable].contains(&c.option))
    })
}
fn logical(contract: &Contract, domains: &mut [Vec<usize>], exact: Option<u64>) -> bool {
    loop {
        let before = domains.to_vec();
        for constraint in &contract.requires {
            let available: Vec<_> = constraint
                .any_of
                .iter()
                .filter(|c| domains[c.variable].contains(&c.option))
                .copied()
                .collect();
            if available.is_empty() {
                domains[constraint.when.variable].retain(|&o| o != constraint.when.option);
            } else if domains[constraint.when.variable] == [constraint.when.option]
                && available.len() == 1
            {
                domains[available[0].variable].retain(|&o| o == available[0].option);
            }
        }
        if domains.iter().any(Vec::is_empty) {
            return false;
        }
        // Different destination profiles may describe the same routed layers;
        // only their selected prefixes must be disjoint. Retain an option only
        // when every other profile still has a non-overlapping support.
        for variable in 0..domains.len() {
            let retained: Vec<_> = domains[variable]
                .iter()
                .copied()
                .filter(|&option| {
                    let layers = contract.variables[variable].onboard_layers(option);
                    layers.is_empty()
                        || domains.iter().enumerate().all(|(other, domain)| {
                            variable == other
                                || domain.iter().any(|&candidate| {
                                    contract.variables[other]
                                        .onboard_layers(candidate)
                                        .iter()
                                        .all(|layer| !layers.contains(layer))
                                })
                        })
                })
                .collect();
            domains[variable] = retained;
        }
        if domains.iter().any(Vec::is_empty) {
            return false;
        }
        if let Some(exact) = exact {
            let ranges: Vec<_> = contract
                .variables
                .iter()
                .zip(domains.iter())
                .map(|(v, d)| {
                    let counts: Vec<_> = d.iter().map(|&o| v.onboard(o)).collect();
                    (*counts.iter().min().unwrap(), *counts.iter().max().unwrap())
                })
                .collect();
            let minimum: u64 = ranges.iter().map(|r| r.0).sum();
            let maximum: u64 = ranges.iter().map(|r| r.1).sum();
            if exact < minimum || exact > maximum {
                return false;
            }
            for (index, domain) in domains.iter_mut().enumerate() {
                domain.retain(|&o| {
                    let count = contract.variables[index].onboard(o);
                    minimum - ranges[index].0 + count <= exact
                        && maximum - ranges[index].1 + count >= exact
                });
            }
        }
        if domains.iter().any(Vec::is_empty) {
            return false;
        }
        if before == domains {
            return compatible(contract, domains);
        }
    }
}
fn propagate(
    contract: &Contract,
    costs: &Compiled,
    budgets: &[Budget],
    domains: &mut [Vec<usize>],
    lower: u64,
    upper: u64,
    exact: Option<u64>,
) -> Result<(), Refusal> {
    loop {
        if !logical(contract, domains, exact) {
            return Err(Refusal::PinConflict);
        }
        costs.capacity(&costs.lower_bound(domains, lower, upper)?, budgets)?;
        let before = domains.to_vec();
        for variable in 0..domains.len() {
            if domains[variable].len() == 1 { continue; }
            let mut retained = Vec::new();
            let mut capacity_failure = None;
            for &option in &domains[variable] {
                let mut forced = domains.to_vec();
                forced[variable] = vec![option];
                if logical(contract, &mut forced, exact) {
                    match costs.capacity(&costs.lower_bound(&forced, lower, upper)?, budgets) {
                        Ok(()) => retained.push(option),
                        Err(error @ (Refusal::Capacity { .. } | Refusal::ResidentWeightLimit { .. })) => {
                            capacity_failure.get_or_insert(error);
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            domains[variable] = retained;
            if domains[variable].is_empty() {
                return Err(capacity_failure.unwrap_or(Refusal::PinConflict));
            }
        }
        if before == domains {
            return Ok(());
        }
    }
}
/// Coordinator GPUs whose budgets differ by at most this much count as equal
/// when free memory chooses the GPU of a vision tower. A few MB in another
/// process then never move it away from its place in the plan for equal cards.
const EQUAL_GPU_BYTES: u64 = 256 << 20;

/// Bytes added to each coordinator GPU's free memory for that choice: what it
/// lacks to the largest one if all are equal by `EQUAL_GPU_BYTES`, else nothing.
fn gpu_differences(budgets: &[Budget]) -> Result<BTreeMap<&str, u64>, Refusal> {
    let gpus = budgets.iter()
        .filter(|budget| budget.locations.iter().any(|l| matches!(l.device, Device::Coordinator(_))))
        .map(|budget| Ok((budget.id.as_str(), budget.available()?))).collect::<Result<Vec<_>, Refusal>>()?;
    let largest = gpus.iter().map(|gpu| gpu.1).max().unwrap_or(0);
    let equal = gpus.iter().all(|gpu| largest - gpu.1 <= EQUAL_GPU_BYTES);
    Ok(gpus.into_iter().map(|(id, bytes)| (id, if equal { largest - bytes } else { 0 })).collect())
}

fn remaining(phases: &[PhaseBudget]) -> u64 {
    phases
        .iter()
        .map(|p| p.available - p.owned - p.opaque)
        .min()
        .unwrap_or(0)
}

/// The smallest free amount on a coordinator GPU while serving, with the
/// `differences` between the GPUs added.
fn coordinator_slack(phases: &[PhaseBudget], budgets: &[Budget], differences: Option<&BTreeMap<&str, u64>>) -> u64 {
    phases
        .iter()
        .filter(|phase| {
            matches!(phase.phase, Phase::Warmup | Phase::Ready | Phase::Growth)
                && budgets.iter().any(|budget| budget.id == phase.budget
                    && budget.locations.iter().any(|l| matches!(l.device, Device::Coordinator(_))))
        })
        .map(|p| p.available - p.owned - p.opaque
            + differences.and_then(|bytes| bytes.get(p.budget.as_str())).copied().unwrap_or(0))
        .min()
        .unwrap_or(0)
}

fn branch(contract: &Contract, domains: &[Vec<usize>]) -> Option<usize> {
    // Executor choices precede the small destination-count tuple. No ordinary
    // optional layer becomes an independent binary decision.
    (0..domains.len())
        .filter(|&i| domains[i].len() > 1)
        .min_by_key(|&i| {
            (
                matches!(contract.variables[i], Variable::Onboard { .. }),
                domains[i].len(),
                i,
            )
        })
}
fn selected(domains: &[Vec<usize>]) -> Vec<usize> {
    domains.iter().map(|d| d[0]).collect()
}
fn infeasible(error: &Refusal) -> bool {
    matches!(error, Refusal::Capacity { .. } | Refusal::ResidentWeightLimit { .. } | Refusal::PinConflict)
}

struct Search<'a> {
    contract: &'a Contract,
    costs: &'a Compiled,
    budgets: &'a [Budget],
    exact: Option<u64>,
    gpu_differences: BTreeMap<&'a str, u64>,
    assignments: u64,
    last: Refusal,
}
impl Search<'_> {
    fn restrict(
        &mut self,
        domains: &mut [Vec<usize>],
        lower: u64,
        upper: u64,
    ) -> Result<bool, Refusal> {
        match propagate(
            self.contract,
            self.costs,
            self.budgets,
            domains,
            lower,
            upper,
            self.exact,
        ) {
            Ok(()) => Ok(true),
            Err(error) if infeasible(&error) => {
                // Preserve a typed resource failure across later logical dead ends.
                if matches!(error, Refusal::Capacity { .. } | Refusal::ResidentWeightLimit { .. })
                    || !matches!(self.last, Refusal::Capacity { .. } | Refusal::ResidentWeightLimit { .. })
                {
                    self.last = error;
                }
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }
    fn count_assignment(&mut self) -> Result<(), Refusal> {
        self.assignments = self
            .assignments
            .checked_add(1)
            .ok_or(Refusal::Overflow("assignment count"))?;
        Ok(())
    }
    fn feasible(&mut self, mut domains: Vec<Vec<usize>>, pages: u64) -> Result<bool, Refusal> {
        if !self.restrict(&mut domains, pages, pages)? {
            return Ok(false);
        }
        let Some(variable) = branch(self.contract, &domains) else {
            self.count_assignment()?;
            return Ok(true);
        };
        for option in domains[variable].clone() {
            let mut child = domains.clone();
            child[variable] = vec![option];
            if self.feasible(child, pages)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
    /// What keeps every assignment of `domains` out at `pages`: the budget that would make room for one with the fewest
    /// more bytes, and that number, found with this search's own feasibility rule. Without a number if no budget alone would.
    fn missing(&self, domains: &[Vec<usize>], pages: u64) -> Result<(String, u64), Refusal> {
        const UNBOUNDED: u64 = 1 << 60;
        let mut least: Option<(u64, &str)> = None;
        for (index, budget) in self.budgets.iter().enumerate() {
            let fits_with = |more: u64| -> Result<bool, Refusal> {
                let mut budgets = self.budgets.to_vec();
                let grown = &mut budgets[index];
                grown.physical_bytes += more;
                grown.logical_bytes += more;
                if let Baseline::Sampled { free, .. } = &mut grown.baseline { *free += more; }
                Search { contract: self.contract, costs: self.costs, budgets: &budgets, exact: self.exact,
                    gpu_differences: BTreeMap::new(), assignments: 0, last: Refusal::Unsupported }
                    .feasible(domains.to_vec(), pages)
            };
            let (mut short, mut enough) = (0, least.map_or(UNBOUNDED, |(bytes, _)| bytes));
            if !fits_with(enough)? { continue; }
            while enough - short > 1 {
                let middle = short + (enough - short) / 2;
                if fits_with(middle)? { enough = middle } else { short = middle }
            }
            if least.is_none_or(|(bytes, _)| enough < bytes) { least = Some((enough, &budget.id)); }
        }
        Ok(least.map_or_else(|| ("more memory on one device alone is not enough".into(), 0),
            |(bytes, budget)| (format!("{bytes} bytes missing on {budget}"), bytes)))
    }
    fn maximum(
        &mut self,
        mut domains: Vec<Vec<usize>>,
        lower: u64,
        upper: u64,
        best: &mut Option<u64>,
    ) -> Result<(), Refusal> {
        if best.is_some_and(|p| p >= upper) || !self.restrict(&mut domains, lower, upper)? {
            return Ok(());
        }
        let Some(bound) = self
            .costs
            .upper_bound(self.budgets, &domains, lower, upper)?
        else {
            return Ok(());
        };
        if best.is_some_and(|p| p >= bound) {
            return Ok(());
        }
        // Bind the analytical upper bound first. If correlations make it
        // unattainable, refine finite assignments, never decrement pool pages.
        if self.feasible(domains.clone(), bound)? {
            *best = Some(bound);
            return Ok(());
        }
        let Some(variable) = branch(self.contract, &domains) else {
            let assignment = selected(&domains);
            if let Some(pages) = self.costs.limit(self.budgets, &assignment, lower, bound)? {
                if best.is_none_or(|old| pages > old) {
                    *best = Some(pages);
                }
            }
            return Ok(());
        };
        for option in domains[variable].clone() {
            let mut child = domains.clone();
            child[variable] = vec![option];
            self.maximum(child, lower, bound, best)?;
        }
        Ok(())
    }
    fn complete(
        &mut self,
        mut domains: Vec<Vec<usize>>,
        pages: u64,
        best: &mut Option<((u64, std::cmp::Reverse<u64>, std::cmp::Reverse<usize>, u64, std::cmp::Reverse<usize>, u64), Vec<usize>)>,
    ) -> Result<(), Refusal> {
        if !self.restrict(&mut domains, pages, pages)? {
            return Ok(());
        }
        let maximum: u64 = self
            .contract
            .variables
            .iter()
            .zip(&domains)
            .map(|(v, d)| d.iter().map(|&o| v.onboard(o)).max().unwrap())
            .sum();
        if best.as_ref().is_some_and(|(score, _)| maximum < score.0) {
            return Ok(());
        }
        if let Some(variable) = branch(self.contract, &domains) {
            // High counts find a useful incumbent early; canonical final ties
            // are explicit and independent of this exploration order.
            let mut options = domains[variable].clone();
            options.sort_by_key(|&o| {
                (
                    std::cmp::Reverse(self.contract.variables[variable].onboard(o)),
                    o,
                )
            });
            for option in options {
                let mut child = domains.clone();
                child[variable] = vec![option];
                self.complete(child, pages, best)?;
            }
            return Ok(());
        }
        self.count_assignment()?;
        let assignment = selected(&domains);
        let layers = self
            .contract
            .variables
            .iter()
            .zip(&assignment)
            .map(|(v, &o)| v.onboard(o))
            .sum();
        let phases = self.costs.phases(self.budgets, &assignment, pages)?;
        // Only a tower that can also run on another GPU sets their differences aside.
        let (encoder_preference, encoder_option, gpu_choice) = self.contract.variables.iter().zip(&assignment)
            .find_map(|(variable, &option)| if let Variable::Encoder(values) = variable {
                let preference = values[option].preference;
                Some((preference, option, values.iter().filter(|value| value.preference == preference).count() > 1))
            } else { None }).unwrap_or((0, 0, false));
        let draft_traffic = self.contract.variables.iter().zip(&assignment).try_fold(0u64,|sum,(variable,&option)|
            sum.checked_add(variable.draft_traffic(option)).ok_or(Refusal::Overflow("drafter traffic objective")))?;
        let score = (
            layers,
            std::cmp::Reverse(draft_traffic),
            std::cmp::Reverse(encoder_preference),
            coordinator_slack(&phases, self.budgets, gpu_choice.then_some(&self.gpu_differences)),
            // The GPU order settles a tie before the real bytes below can.
            std::cmp::Reverse(encoder_option),
            remaining(&phases),
        );
        if best
            .as_ref()
            .is_none_or(|(old, choices)| score > *old || (score == *old && assignment < *choices))
        {
            *best = Some((score, assignment));
        }
        Ok(())
    }
}

/// `GPU_RESERVE` / `SPARK_RESERVE` replace policy reserves with explicit headroom.
/// Keep fixed occupancy (planned context, pending code and BLAS), sampled
/// occupancy, driver costs and graph owners charged in their original phases.
pub fn apply_reserve_override(contract: &mut Contract, budgets: &mut [Budget]) {
    use cuteafd_core::memory_policy::{DeviceKind, MemoryPolicy};
    let policy = MemoryPolicy::current();
    let kind = |device: Device| match device {
        Device::Coordinator(_) => Some(DeviceKind::Gpu),
        Device::Spark(_) => Some(DeviceKind::Spark),
        _ => None,
    };
    let overridden = |location: &Location| kind(location.device)
        .is_some_and(|kind| policy.reserve_override(kind).is_some());
    contract.components.retain(|component| {
        let reserve = match &component.kind {
            ComponentKind::Allowance(allowance) if crate::placement::graph_reserve::is_source(&allowance.source)
                || crate::placement::sampled_baseline::is_source(&allowance.source) => None,
            ComponentKind::Allowance(allowance) => Some(allowance.location),
            // Explicit reserve replaces anonymous reserve owners, not physical driver costs.
            ComponentKind::PhysicalAllowance(_) | ComponentKind::DriverPageTables { .. } => None,
            ComponentKind::Allocation { template, replaceable: true, .. } => Some(template.location),
            _ => None,
        };
        !reserve.is_some_and(|location| overridden(&location))
    });
    for budget in budgets.iter_mut() {
        let Some(kind) = budget.locations.first().and_then(|location| kind(location.device)) else { continue };
        if let Some(bytes) = policy.reserve_override(kind) {
            // A plan's card baseline is physical occupancy, like a server's sample: the override keeps it.
            let baseline = if kind == DeviceKind::Gpu && policy.unsampled_cards { budget.headroom.saturating_sub(bytes) } else { 0 };
            budget.headroom = bytes + baseline;
        }
    }
}

pub fn solve(
    request: Request,
    budgets: Vec<Budget>,
    recipe: &impl Recipe,
) -> Result<ResolvedPlan, Refusal> {
    let requested = match request.pool { Pin::Auto => None, Pin::Exact(tokens) => Some(tokens) };
    // Generic solver fixtures declare their exact finite curve domain. Shipping
    // family paths prepare their memory-bounded policy before building curves.
    let contract = recipe.prepare(&request)?;
    if contract.page_rows == 0 {
        return Err(Refusal::InvalidFact("zero contract page rows".into()));
    }
    if let Some(tokens) = requested {
        if tokens % contract.page_rows != 0 {
            return Err(Refusal::MisalignedPool { tokens, page_rows: contract.page_rows });
        }
    }
    let mut facts = crate::placement::PoolFacts::new(request.context, requested, contract.page_rows);
    facts.encoding_limit = contract.maximum_pages.checked_mul(contract.page_rows);
    let pool = crate::placement::prepare_pool(facts)
        .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
    struct Prepared(Contract);
    impl Recipe for Prepared {
        fn prepare(&self, _: &Request) -> Result<Contract, Refusal> { Ok(self.0.clone()) }
    }
    solve_prepared(request, budgets, &Prepared(contract), &pool)
}

/// Admit a recipe using the same immutable policy that prepared its domain.
/// No policy is re-read after preparation, including through a scoped plan.
pub fn solve_prepared(
    mut request: Request,
    budgets: Vec<Budget>,
    recipe: &impl Recipe,
    pool: &crate::placement::PoolPolicy,
) -> Result<ResolvedPlan, Refusal> {
    if matches!(request.pool, Pin::Exact(0)) {
        return Err(Refusal::PoolBelowContext { tokens: 0, context: request.context.required() });
    }
    let requested = match request.pool { Pin::Auto => None, Pin::Exact(tokens) => Some(tokens) };
    if pool.context() != request.context || requested != pool.raw_requested() && requested != pool.requested() {
        return Err(Refusal::InvalidFact("prepared pool differs from placement request".into()));
    }
    request.pool = pool.requested().map_or(Pin::Auto, Pin::Exact);
    let started = std::time::Instant::now();
    let mut contract = recipe.prepare(&request)?;
    contract.add_driver_page_tables();
    contract.resident_weight_limit = request.resident_weight_limit;
    let mut budgets = budgets;
    apply_reserve_override(&mut contract, &mut budgets);
    crate::placement::sampled_baseline::charge_sidecar_graph_growth(&mut contract);
    let requested = request.spark_reply_formats;
    let resolved = contract.spark_reply_formats;
    if [(requested.prefill, resolved.and_then(|formats| formats.prefill)),
        (requested.decode, resolved.and_then(|formats| formats.decode))]
        .into_iter().any(|(requested, resolved)| requested.is_some() && requested != resolved)
    {
        return Err(Refusal::PinConflict);
    }
    contract.validate()?;
    contract.validate_home_budgets(&budgets)?;
    crate::placement::sampled_baseline::refuse_double_charge(&contract, &budgets)?;
    crate::placement::sampled_baseline::refuse_unconverted(&budgets)?;
    // Validate physical budgets independently of conditional allocation choices.
    validate(
        &Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
            phase_order: contract.phase_order,
            allocations: vec![],
            deferred: vec![],
            sequential: vec![],
            reservations: vec![], allowances: vec![],
        },
        &budgets,
    )?;
    if request.context.maximum == 0 {
        return Err(Refusal::InvalidFact("zero context".into()));
    }
    if request.context.required() > request.context.maximum {
        return Err(Refusal::InvalidFact("pinned context exceeds model/workspace maximum".into()));
    }
    let page = contract.page_rows;
    let multiple = contract.pool_page_multiple;
    let pool_rows = page.checked_mul(multiple).ok_or(Refusal::Overflow("pool row alignment"))?;
    if let Pin::Exact(tokens) = request.pool {
        if tokens % pool_rows != 0 {
            return Err(Refusal::MisalignedPool {
                tokens,
                page_rows: pool_rows,
            });
        }
        if tokens < request.context.required() {
            return Err(Refusal::PoolBelowContext {
                tokens,
                context: request.context.required(),
            });
        }
    }
    if matches!(request.prefill, Pin::Exact(s) if s.rows == 0 || s.waves == 0) {
        return Err(Refusal::InvalidPin("zero prefill shape"));
    }
    // KV target, min and max (`cuteafd_core::memory_policy`). The layout is
    // searched at the target; an automatic pool then grows to the max.
    // The target is uniform, including 5090 simulations on PRO.
    // The prepared policy is the only source of target/min/max semantics.
    let aligned = |tokens: u64| tokens.div_ceil(page).div_ceil(multiple).checked_mul(multiple)
        .ok_or(Refusal::Overflow("target pool pages"));
    let floor = request.context.required().max(if matches!(request.pool, Pin::Auto) { pool.floor() } else { 0 });
    let requirement = if request.context.required() == floor {
        ContextRequirement::Pinned
    } else if pool.floor_configured {
        ContextRequirement::ConfiguredKvMin
    } else {
        ContextRequirement::DefaultKvMin
    };
    let minimum = aligned(floor)?;
    let compiled = contract.maximum_pages.min(pool.ceiling() / page) / multiple * multiple;
    let target = aligned(pool.target().max(request.context.required()))?;
    let ceiling = aligned(pool.max().unwrap_or(compiled.saturating_mul(page)).max(pool.target()).max(request.context.required()))?.min(compiled);
    let wanted = match request.pool {
        Pin::Auto => target.min(compiled),
        Pin::Exact(n) => n / page,
    };
    if wanted < minimum && matches!(request.pool, Pin::Auto) {
        return Err(Refusal::FullContextShortfall { context: floor, requirement,
            tokens: compiled.checked_mul(page).ok_or(Refusal::Overflow("pool domain tokens"))?,
            limiting: Box::new(Refusal::InvalidFact("memory-derived pool domain is below the required floor".into())) });
    }
    if wanted > compiled {
        return Err(Refusal::PoolExceedsMemoryBound {
            requested: pool.requested().expect("only exact pools can exceed the domain"),
            bound: compiled.checked_mul(page).ok_or(Refusal::Overflow("pool domain tokens"))?,
        });
    }
    if wanted < minimum {
        return Err(Refusal::PoolBelowContext { tokens: wanted * page, context: floor });
    }
    let exact = match request.onboard {
        Pin::Auto => None,
        Pin::Exact(n) => Some(n),
    };
    let mut domains: Vec<Vec<usize>> = contract
        .variables
        .iter()
        .map(|v| (0..v.len()).collect())
        .collect();
    for (variable, domain) in contract.variables.iter().zip(&mut domains) {
        if let (Variable::Prefill(values), Pin::Exact(shape)) = (variable, request.prefill) {
            domain.retain(|&o| values[o] == shape);
        }
    }
    if domains.iter().any(Vec::is_empty) {
        return Err(Refusal::PinConflict);
    }
    // Logical pins do not depend on the pool. Target-specific capacity pruning
    // must not escape into the automatic below-target search.
    if !logical(&contract, &mut domains, exact) {
        return Err(Refusal::PinConflict);
    }
    let costs = Compiled::new(&contract, &budgets)?;
    let mut search = Search {
        contract: &contract,
        costs: &costs,
        budgets: &budgets,
        exact,
        gpu_differences: gpu_differences(&budgets)?,
        assignments: 0,
        last: Refusal::Unsupported,
    };
    // Automatic vision is decided at the minimum viable pool (or the exact
    // pin). Once enabled, choose its placement and maximize the pool normally.
    // Explicit modes have no competing on/off candidates.
    let mut encoder_diagnostics = Vec::new();
    if let Some((variable, Variable::Encoder(candidates))) = contract.variables.iter().enumerate()
        .find(|(_, variable)| matches!(variable, Variable::Encoder(_)))
    {
        let domain = &domains[variable];
        if domain.iter().any(|&option| candidates[option].vision_on)
            && domain.iter().any(|&option| !candidates[option].vision_on)
        {
            let mut preferred = domains.clone();
            preferred[variable].retain(|&option| candidates[option].vision_on);
            let floor = if matches!(request.pool, Pin::Exact(_)) { wanted } else { minimum.max(multiple) };
            if search.feasible(preferred.clone(), floor)? {
                domains = preferred;
            } else {
                encoder_diagnostics.push(search.missing(&preferred, floor)?);
                domains[variable].retain(|&option| !candidates[option].vision_on);
            }
        }
    }
    let pages = if search.feasible(domains.clone(), wanted)? {
        wanted
    } else if matches!(request.pool, Pin::Exact(_)) {
        return Err(search.last);
    } else {
        let mut maximum = None;
        if wanted > multiple {
            search.maximum(domains.clone(), multiple, wanted - multiple, &mut maximum)?;
        }
        maximum.unwrap_or(0)
    };
    if pages < minimum {
        // Reuse this search's validated facts and domains; never publish a
        // reduced-context plan or rebuild the family recipe with another context.
        if pages > 0 {
            let mut best = None;
            search.complete(domains.clone(), pages, &mut best)?;
            let (_, assignment) = best.ok_or_else(|| search.last.clone())?;
            // A pruning failure can describe a rejected alternative. Reprice
            // the best feasible layout at its first infeasible pool page.
            let next = pages + multiple;
            let facts = contract.facts(&assignment, next)?;
            search.last = match evaluate(&facts, &budgets) {
                Err(error) => error,
                Ok(_) => {
                    let fixed: Vec<_> = assignment.into_iter().map(|option| vec![option]).collect();
                    costs.capacity(&costs.lower_bound(&fixed, next, next)?, &budgets)
                        .err().ok_or_else(|| Refusal::InvalidFact("pool above maximum is feasible".into()))?
                }
            };
        } else {
            search.feasible(domains.clone(), pages + multiple)?;
        }
        if !matches!(search.last, Refusal::Capacity { .. }) {
            return Err(search.last);
        }
        return Err(Refusal::FullContextShortfall { context: floor, requirement,
            tokens: pages.checked_mul(page).ok_or(Refusal::Overflow("feasible pool tokens"))?,
            limiting: Box::new(search.last) });
    }
    let mut best = None;
    search.complete(domains, pages, &mut best)?;
    tracing::trace!(target: "cuteafd::planner", surviving_assignments = search.assignments,
        components = contract.components.len(), preparation_search_us = started.elapsed().as_micros() as u64,
        "priced propagated contract assignments");
    let (_, selected) = best.ok_or(search.last)?;
    // The layout is fixed; an automatic pool grows into what it leaves.
    let pages = if matches!(request.pool, Pin::Auto) && ceiling > pages {
        costs.limit(&budgets, &selected, pages, ceiling)?.unwrap_or(pages).max(pages)
    } else { pages };
    let decisions = contract.decisions(&selected)?;
    let facts = contract.facts(&selected, pages)?;
    let phases = evaluate(&facts, &budgets)?;
    let weights = resident_weight_totals(&facts, contract.gpus)?;
    if weights != costs.weights(&selected, pages)? {
        return Err(Refusal::InvalidFact("component resource vectors differ from named resident weights".into()));
    }
    if let Some(limit) = request.resident_weight_limit {
        for (gpu, required) in weights.iter().enumerate() {
            if required.0 > limit.0 {
                return Err(Refusal::ResidentWeightLimit { gpu: gpu as u8, required: required.0, limit: limit.0 });
            }
        }
    }
    if phases != costs.phases(&budgets, &selected, pages)? {
        return Err(Refusal::InvalidFact(
            "component cost vectors differ from exact phase evaluator".into(),
        ));
    }
    // Diagnose the other alternatives with the selected topology. Rejected vision was
    // decided over every topology at the admission floor, and diagnosed there.
    for (variable, domain) in contract.variables.iter().enumerate() {
        if !matches!(domain, Variable::Encoder(_)) || !encoder_diagnostics.is_empty() { continue; }
        for option in 0..selected[variable] {
            let mut alternative = selected.clone();
            alternative[variable] = option;
            if contract.requires.iter().any(|rule| alternative[rule.when.variable] == rule.when.option
                && !rule.any_of.iter().any(|choice| alternative[choice.variable] == choice.option)) {
                encoder_diagnostics.push((format!("encoder candidate {option}: no active Spark worker at the admitted onboarding"), 0));
                continue;
            }
            let alternate_facts = contract.facts(&alternative, pages)?;
            let mut refusal = evaluate(&alternate_facts, &budgets).err();
            if refusal.is_none() {
                if let Some(limit) = request.resident_weight_limit {
                    refusal = costs.weights(&alternative, pages)?.iter().enumerate().find_map(|(gpu, required)|
                        (required.0 > limit.0).then_some(Refusal::ResidentWeightLimit {
                            gpu: gpu as u8, required: required.0, limit: limit.0 }));
                }
            }
            if let Some(refusal) = refusal {
                let missing = match &refusal {
                    Refusal::Capacity { required, available, .. } => required.saturating_sub(*available),
                    Refusal::ResidentWeightLimit { required, limit, .. } => required.saturating_sub(*limit),
                    _ => 0,
                };
                encoder_diagnostics.push((format!("encoder candidate {option}: {refusal}; short by {missing} bytes"), missing));
            }
        }
    }
    Ok(ResolvedPlan { pool_policy: Some(*pool),
        pool_page_rows: page,
        encoder_diagnostics,
        request,
        decisions,
        pool_tokens: pages
            .checked_mul(page)
            .ok_or(Refusal::Overflow("pool tokens"))?,
        budgets,
        facts,
        phases,
    })
}
