//! Direct cudaMalloc backing on SM120, CUDA 13.2 LAZY. Requested payload stays
//! with its allocation; this opaque owner charges only additional backing pages.
use super::*;

pub const ALLOCATION_GRANULARITY_GROUP: &str = "allocation granularity";
pub const SM120_ALLOCATION_GRANULARITY_BYTES: u64 = 2 << 20;
const PAGE: u64 = SM120_ALLOCATION_GRANULARITY_BYTES;
/// Requests at or below this share driver blocks instead of backing one
/// rounding block each (#1454 sizes-only forecast).
pub const SM120_SHARED_REQUEST_BYTES: u64 = 1 << 20;
const SMALL: u64 = SM120_SHARED_REQUEST_BYTES;

/// SM120, driver/runtime 13020, LAZY: stream slots grow in retained 2 MiB
/// slabs at live-stream counts 2, 6, 10, ... . Destroyed streams reuse slots;
/// count the context's peak live streams, never cumulative creations. Qualified
/// on both raptor GPUs, 2026-11-08 (#1511); not qualified for GB10/SM121.
pub fn cuda_stream_slab_bytes(peak_live: u64) -> Result<u64, Refusal> {
    let slabs = peak_live / 4 + u64::from(peak_live % 4 >= 2);
    slabs.checked_mul(PAGE).ok_or(Refusal::Overflow("CUDA stream slabs"))
}

/// Explicit physical requests behind one logical owner, not its tensor views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GranularityBacking {
    pub backing: String,
    pub requests: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GranularityEvidence {
    /// Large allocations round independently; small requests share driver blocks.
    /// This is not a packing guarantee (e.g. repeated 576 KiB requests fragment).
    Forecast,
    /// One logical owner whose physical request list is exact: only its requests
    /// above one MiB are attributed here, because sub-MiB requests share driver
    /// blocks across owners. Same physical model as [`Forecast`], narrower
    /// attribution.
    ///
    /// [`Forecast`]: Self::Forecast
    IndependentLarge,
}

/// Qualified only for discrete SM120 direct cudaMalloc, driver/runtime 13020,
/// CUDA_MODULE_LOADING=LAZY. Never apply this physical model to GB10/SM121.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationGranularity {
    pub id: String,
    pub location: Location,
    pub lifetime: Lifetime,
    pub backings: Vec<GranularityBacking>,
    pub evidence: GranularityEvidence,
}

fn sum_requests(requests: impl IntoIterator<Item = u64>) -> Result<u64, Refusal> {
    requests.into_iter().try_fold(0u64, |sum, bytes| {
        if bytes == 0 { return Err(Refusal::InvalidFact("empty cudaMalloc request".into())); }
        sum.checked_add(bytes).ok_or(Refusal::Overflow("cudaMalloc requests"))
    })
}

fn round(bytes: u64) -> Result<u64, Refusal> {
    bytes.div_ceil(PAGE).checked_mul(PAGE).ok_or(Refusal::Overflow("cudaMalloc backing"))
}

/// Requests above this size take their own driver block and round
/// independently; smaller ones share blocks, so they are summed first.
pub fn independent_request(bytes: u64) -> bool { bytes > SMALL }

/// Smallest page count whose affine request (`pages * stride + page`) becomes
/// an independent driver block. Callers price curves below it exactly and
/// round above it, so the search never charges a block a request cannot take.
pub fn first_independent_pages(stride: u64, page: u64) -> Result<u64, Refusal> {
    let first = stride.checked_add(page).ok_or(Refusal::Overflow("cudaMalloc request"))?;
    if independent_request(first) { return Ok(1); }
    if stride == 0 {
        return Err(Refusal::InvalidFact("flat cudaMalloc request has no independent pages".into()));
    }
    Ok(SMALL.saturating_sub(page) / stride + 1)
}

/// Physical bytes one device request of `bytes` commits on SM120: requests at
/// or below the shared-block threshold cost their own bytes, larger ones each
/// back their own 2 MiB-granular block (#1454 sizes-only forecast).
pub fn sm120_request_backing(bytes: u64) -> Result<u64, Refusal> {
    if bytes <= SMALL { Ok(bytes) } else { round(bytes) }
}

/// Sizes-only forecast, calibrated against Kimi's 3,935 core requests:
/// 1,244,796,544 B forecast vs 1,242,699,392 B physical slack (+0.16876%).
/// #1454, 2026-11-08. No multiplier, residual or safety margin.
pub fn allocation_granularity_forecast(requests: &[u64]) -> Result<u64, Refusal> {
    let requested = sum_requests(requests.iter().copied())?;
    let (mut large, mut small) = (0u64, 0u64);
    for &bytes in requests {
        if independent_request(bytes) {
            large = large.checked_add(round(bytes)?).ok_or(Refusal::Overflow("large cudaMalloc backing"))?;
        } else {
            small = small.checked_add(bytes).ok_or(Refusal::Overflow("small cudaMalloc backing"))?;
        }
    }
    large.checked_add(round(small)?).and_then(|bytes| bytes.checked_sub(requested))
        .ok_or(Refusal::Overflow("cudaMalloc granularity"))
}

/// Physical slack of the independently rounded backings in `requests`: one
/// SM120 block round-up per request above 1 MiB. Sub-MiB requests share driver
/// blocks across owners, so their shared remainder is attributable to no single
/// owner and stays outside this charge.
pub fn independent_backing_slack(requests: impl IntoIterator<Item = u64>) -> Result<u64, Refusal> {
    let large = requests.into_iter().filter(|&bytes| bytes > SMALL).collect::<Vec<_>>();
    allocation_granularity_forecast(&large)
}

impl AllocationGranularity {
    pub fn requests(&self) -> Vec<u64> {
        self.backings.iter().flat_map(|owner| owner.requests.iter().copied()).collect()
    }

    pub fn bytes(&self) -> Result<u64, Refusal> {
        if self.id.is_empty() || self.backings.is_empty()
            || !matches!(self.location, Location { device: Device::Coordinator(_), domain: Domain::Device }) {
            return Err(Refusal::InvalidFact("SM120 cudaMalloc granularity requires a named coordinator owner".into()));
        }
        match self.evidence {
            GranularityEvidence::Forecast => allocation_granularity_forecast(&self.requests()),
            GranularityEvidence::IndependentLarge => independent_backing_slack(self.requests()),
        }
    }

    pub fn basis(&self) -> Basis { Basis::Estimated }

    pub fn source(&self) -> String {
        let model = match self.evidence {
            GranularityEvidence::Forecast => "sizes-only forecast",
            GranularityEvidence::IndependentLarge => "exact request list, large requests only",
        };
        format!("{} (SM120 direct cudaMalloc, driver/runtime13020 LAZY, #1454 2026-11-08, {model})", self.id)
    }

    pub(super) fn validate_backings(&self, facts: &Facts, seen: &mut BTreeSet<String>) -> Result<(), Refusal> {
        self.bytes()?;
        for backing in &self.backings {
            let owner = facts.allocations.iter().chain(&facts.deferred).find(|owner| owner.id == backing.backing);
            let duplicate = !backing.backing.is_empty() && !seen.insert(backing.backing.clone());
            if backing.backing.is_empty() || duplicate
                || !owner.is_some_and(|owner| owner.view.is_none() && owner.location == self.location
                    && owner.lifetime == self.lifetime && sum_requests(backing.requests.iter().copied()) == Ok(owner.bytes)) {
                let listed = sum_requests(backing.requests.iter().copied()).ok();
                return Err(Refusal::InvalidFact(match owner {
                    _ if backing.backing.is_empty() => "cudaMalloc granularity backing has no owner id".into(),
                    None => format!("cudaMalloc granularity backing {} names no device owner", backing.backing),
                    Some(_) if duplicate =>
                        format!("cudaMalloc granularity backing {} is charged twice", backing.backing),
                    Some(owner) if owner.view.is_some() || owner.location != self.location
                        || owner.lifetime != self.lifetime => format!(
                        "cudaMalloc granularity backing {} names an owner with another view, location or lifetime",
                        backing.backing),
                    Some(owner) => format!(
                        "cudaMalloc granularity backing {}: requests total {listed:?} bytes, owner extent {}",
                        backing.backing, owner.bytes),
                }));
            }
        }
        Ok(())
    }
}

/// Fixed request inventory, activated with the same finite placement profile as
/// its payload. A logical aggregate alone is never sufficient to call this.
pub fn allocation_granularity_component(owner: AllocationGranularity, maximum: u64) -> Result<Component, Refusal> {
    let bytes = owner.bytes()?;
    Ok(Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::AllocationGranularity(owner) })
}

/// One logical owner whose physical request list is exact. Charges the SM120
/// rounding of its requests above one MiB and nothing for sub-MiB requests,
/// which share driver blocks across owners. `requests` must be the engine's
/// real list (every device allocation the owner makes), never an even split of
/// an aggregate; `backing` is the payload owner whose bytes the list describes.
pub fn exact_owner_tail(id: String, backing: String, location: Location, lifetime: Lifetime,
    requests: Vec<u64>, maximum: u64) -> Result<Option<Component>, Refusal> {
    let owner = AllocationGranularity { id, location, lifetime,
        backings: vec![GranularityBacking { backing, requests }],
        evidence: GranularityEvidence::IndependentLarge };
    if owner.bytes()? == 0 { return Ok(None); }
    allocation_granularity_component(owner, maximum).map(Some)
}

/// [`exact_owner_tail`] for an owner whose request list also feeds the
/// device's pooled sub-MiB rounding ([`pooled_small_request_tails`]): a
/// multi-request owner with sub-MiB pieces keeps its list even at zero slack
/// (block-aligned large requests), so those pieces reach the pool. `id` is
/// the payload owner; the tail is named `{id}.tail`.
pub fn request_list_tail(id: &str, location: Location, lifetime: Lifetime, requests: Vec<u64>,
    maximum: u64) -> Result<Option<Component>, Refusal> {
    if requests.iter().all(|&bytes| bytes == 0) {
        return Ok(None);
    }
    let pooled = requests.len() > 1 && requests.iter().any(|&bytes| bytes <= SMALL);
    let owner = AllocationGranularity {
        id: format!("{id}.tail"),
        location,
        lifetime,
        backings: vec![GranularityBacking { backing: id.into(), requests }],
        evidence: GranularityEvidence::IndependentLarge,
    };
    if owner.bytes()? == 0 && !pooled {
        return Ok(None);
    }
    allocation_granularity_component(owner, maximum).map(Some)
}

/// Append one named tail for every fixed device owner that is exactly one
/// driver request of its own bytes. The tail is the rounding the SM120 driver
/// adds on top of the payload; the payload allocation keeps its exact admitted
/// bytes, so runtime plan-versus-demand checks are unchanged.
///
/// Owners already covered by a tail (packed arenas), owner groups in `skip`,
/// requests at or below one MiB (they share driver blocks) and page-scaled
/// owners (one request per page count, charged by their own curve granularity)
/// are never charged here.
pub fn fixed_request_tails(components: &mut Vec<Component>, maximum: u64, skip: &[&str])
    -> Result<(), Refusal> {
    let mut backed = std::collections::BTreeSet::new();
    for component in components.iter() {
        if let ComponentKind::AllocationGranularity(owner) = &component.kind {
            backed.extend(owner.backings.iter().map(|backing| backing.backing.clone()));
        }
    }
    let mut tails = Vec::new();
    for component in components.iter() {
        let ComponentKind::Allocation { template, offset: None, deferred: false, .. } = &component.kind
            else { continue };
        if template.view.is_some() || skip.contains(&template.group.as_str())
            || backed.contains(&template.id)
            || !matches!(template.location, Location { device: Device::Coordinator(_), domain: Domain::Device }) {
            continue;
        }
        let [piece] = &component.bytes.0[..] else { continue };
        if piece.bytes_per_page != 0 || piece.granularity != 1 || piece.bytes_at_first <= SMALL {
            continue;
        }
        let bytes = piece.bytes_at_first;
        let tail = allocation_granularity_component(AllocationGranularity {
            id: format!("{}.tail", template.id), location: template.location, lifetime: template.lifetime,
            backings: vec![GranularityBacking { backing: template.id.clone(), requests: vec![bytes] }],
            evidence: GranularityEvidence::Forecast,
        }, maximum)?;
        tails.push(Component { activation: component.activation.clone(), ..tail });
    }
    components.extend(tails);
    Ok(())
}

/// The sub-MiB request group's shared-block rounding on every coordinator GPU.
///
/// Requests at or below one MiB share driver blocks across owners, so a
/// device's live small requests `S` commit one rounding, `round(S) - S`: the
/// allocation ledger's `Granularity::pooled_small_tail`, which the Ready check
/// measures. [`GranularityEvidence::IndependentLarge`] owners leave their small
/// requests to this charge; a [`GranularityEvidence::Forecast`] owner already
/// rounds its own. An owner no tail backs counts when it is one fixed request
/// at or below one MiB. `components` must be one complete placement selection
/// (every component that selection activates), because the rounding is not
/// additive across owner groups. Returns one allowance per device and phase,
/// each live in exactly that phase.
pub fn pooled_small_request_tails(components: &[&Component], order: PhaseOrder, maximum: u64)
    -> Result<Vec<Component>, Refusal> {
    let mut backed = BTreeSet::new();
    let mut small = Vec::<(Location, Lifetime, u64)>::new();
    for component in components {
        let ComponentKind::AllocationGranularity(owner) = &component.kind else { continue };
        backed.extend(owner.backings.iter().map(|backing| backing.backing.clone()));
        if owner.evidence == GranularityEvidence::IndependentLarge {
            small.extend(owner.requests().into_iter().filter(|&bytes| bytes <= SMALL)
                .map(|bytes| (owner.location, owner.lifetime, bytes)));
        }
    }
    for component in components {
        let ComponentKind::Allocation { template, offset: None, deferred: false, .. } = &component.kind
            else { continue };
        if template.view.is_some() || backed.contains(&template.id)
            || !matches!(template.location, Location { device: Device::Coordinator(_), domain: Domain::Device }) {
            continue;
        }
        let [piece] = &component.bytes.0[..] else { continue };
        if piece.bytes_per_page == 0 && piece.granularity == 1 && (1..=SMALL).contains(&piece.bytes_at_first) {
            small.push((template.location, template.lifetime, piece.bytes_at_first));
        }
    }
    let locations = small.iter().map(|&(location, ..)| location).collect::<BTreeSet<_>>();
    let mut tails = Vec::new();
    for location in locations {
        for &phase in order.phases() {
            let live = small.iter().filter(|&&(at, lifetime, _)| at == location && lifetime.contains(phase, order))
                .map(|&(.., bytes)| bytes).collect::<Vec<_>>();
            let requested = sum_requests(live.iter().copied())?;
            let bytes = round(requested)? - requested;
            if bytes == 0 { continue; }
            let Device::Coordinator(gpu) = location.device else { unreachable!("filtered to coordinator devices") };
            tails.push(Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(bytes, maximum),
                kind: ComponentKind::Allowance(Allowance {
                    location,
                    bytes,
                    lifetime: Lifetime { first: phase, last: phase },
                    source: format!("{SUB_MIB_POOL_GROUP}/gpu{gpu} ({} requests, {requested} B; \
                        SM120 driver/runtime13020 LAZY, #1454 2026-11-08)", live.len()),
                    assumed: false,
                }),
            });
        }
    }
    Ok(tails)
}

/// Most selections [`pooled_small_request_selections`] enumerates.
pub const MAX_POOLED_SELECTIONS: usize = 4096;

/// [`pooled_small_request_tails`] for every placement selection one contract
/// can make: each combination of options of the multi-option variables its
/// component activations name. Each selection's allowances activate on exactly
/// that selection, so the solve charges the rounding of the selection it picks.
/// Refuses past [`MAX_POOLED_SELECTIONS`] selections.
pub fn pooled_small_request_selections(components: &[Component], variables: &[Variable], order: PhaseOrder,
    maximum: u64) -> Result<Vec<Component>, Refusal> {
    let mut named = BTreeSet::new();
    for component in components {
        for clause in &component.activation.clauses {
            for choice in clause {
                if choice.variable >= variables.len() {
                    return Err(Refusal::InvalidFact(format!("activation names variable {}", choice.variable)));
                }
                if variables[choice.variable].len() > 1 { named.insert(choice.variable); }
            }
        }
    }
    let named = named.into_iter().collect::<Vec<_>>();
    let count = named.iter().try_fold(1usize, |count, &variable| count.checked_mul(variables[variable].len())
        .filter(|&count| count <= MAX_POOLED_SELECTIONS))
        .ok_or(Refusal::Overflow("pooled sub-MiB selections"))?;
    let mut tails = Vec::new();
    for index in 0..count {
        let mut selected = vec![0; variables.len()];
        let mut rest = index;
        for &variable in &named {
            selected[variable] = rest % variables[variable].len();
            rest /= variables[variable].len();
        }
        let selection = components.iter().filter(|component| component.activation.active(&selected))
            .collect::<Vec<_>>();
        let clause = named.iter().map(|&variable| Choice { variable, option: selected[variable] }).collect::<Vec<_>>();
        for tail in pooled_small_request_tails(&selection, order, maximum)? {
            tails.push(Component { activation: Activation { clauses: vec![clause.clone()] }, ..tail });
        }
    }
    Ok(tails)
}

/// Source prefix of [`pooled_small_request_tails`] allowances.
pub const SUB_MIB_POOL_GROUP: &str = "sub-MiB request pool rounding";

/// One immutable SM120 arena request, its resident-weight claim and its single
/// separately named backing tail. Replaces payload/padding/old request forecasts;
/// callers must not retain those charges or apply this model to Spark storage.
/// Apply a finite-profile activation to every returned component together.
pub fn weight_arena_components(
    layout: &crate::serving_capacity::WeightArenaLayout,
    location: Location,
    lifetime: Lifetime,
    maximum: u64,
    kind: MemoryKind,
) -> Result<Vec<Component>, Refusal> {
    let bytes = u64::try_from(layout.bytes()).map_err(|_| Refusal::Overflow("weight arena extent"))?;
    weight_arena_extent_components(layout.id(), bytes, location, lifetime, maximum, kind)
}

/// Extent-only counterpart for facts carrying the shared recipe's exact ID/B.
/// `bytes` includes inter-view padding, never the driver tail or a payload sum.
pub fn weight_arena_extent_components(
    id: &str,
    bytes: u64,
    location: Location,
    lifetime: Lifetime,
    maximum: u64,
    kind: MemoryKind,
) -> Result<Vec<Component>, Refusal> {
    if kind.behaviour() != Behaviour::Immutable || id.is_empty() || bytes == 0 || maximum == 0
        || !matches!(location, Location { device: Device::Coordinator(_), domain: Domain::Device }) {
        return Err(Refusal::InvalidFact("weight arena requires a named positive SM120 device extent and page domain".into()));
    }
    let root = Allocation::buffer(id, location, bytes, lifetime, kind.category(), "weight arena");
    let curve = ByteCurve::fixed(bytes, maximum);
    let resident = ResidentWeight::from_allocation(&root, ResidentWeights(bytes));
    let tail = allocation_granularity_component(AllocationGranularity {
        id: format!("{id}.tail"), location, lifetime,
        backings: vec![GranularityBacking { backing: id.into(), requests: vec![bytes] }],
        evidence: GranularityEvidence::Forecast,
    }, maximum)?;
    Ok(vec![Component::allocation(root, curve.clone(), false, maximum),
        Component::resident_weight(resident, curve), tail])
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// Ledger proof for the named tails on one coordinator. Against the same
    /// facts without them, every phase of that coordinator's budget inside a
    /// tail's lifetime grows by exactly the active tails' bytes and every other
    /// row is unchanged; a budget equal to the peak admits, one byte less
    /// refuses, and the payload-only facts would still admit that tight
    /// budget. Returns the tails' bytes.
    pub(crate) fn assert_tails_bind(plan: &ResolvedPlan, tails: &[&str], location: Location) -> u64 {
        let owners = plan.facts.allocation_granularity.iter()
            .filter(|owner| tails.contains(&owner.id.as_str())).collect::<Vec<_>>();
        assert_eq!(owners.len(), tails.len(), "every named tail is charged once");
        assert!(owners.iter().all(|owner| owner.location == location));
        let mut payload = plan.facts.clone();
        payload.allocation_granularity.retain(|owner| !tails.contains(&owner.id.as_str()));
        let with = evaluate(&plan.facts, &plan.budgets).unwrap();
        let without = evaluate(&payload, &plan.budgets).unwrap();
        let index = plan.budgets.iter().position(|budget| budget.locations.contains(&location)).unwrap();
        let id = &plan.budgets[index].id;
        for (after, before) in with.iter().zip(&without) {
            assert_eq!((&after.budget, after.phase, after.owned), (&before.budget, before.phase, before.owned));
            let active = if after.budget == *id {
                owners.iter().filter(|owner| owner.lifetime.contains(after.phase, plan.facts.phase_order))
                    .map(|owner| owner.bytes().unwrap()).sum()
            } else { 0 };
            assert_eq!(after.opaque - before.opaque, active, "{} {:?}", after.budget, after.phase);
        }
        let rows = with.iter().filter(|row| row.budget == *id).collect::<Vec<_>>();
        let peak = rows.iter().map(|row| row.owned + row.opaque).max().unwrap();
        let at = |less: u64| {
            let mut budgets = plan.budgets.clone();
            budgets[index].headroom += rows[0].available - peak + less;
            budgets
        };
        evaluate(&plan.facts, &at(0)).expect("a budget equal to the peak admits");
        assert!(matches!(evaluate(&plan.facts, &at(1)), Err(Refusal::Capacity { budget, .. }) if budget == *id),
            "one byte below the peak refuses on {id}");
        evaluate(&payload, &at(1)).expect("the tails bind: the payload-only plan admits one byte less");
        owners.iter().map(|owner| owner.bytes().unwrap()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_slabs_follow_peak_live_slots_not_cumulative_creations() -> Result<(), Refusal> {
        for peak in 0..=34 {
            assert_eq!(cuda_stream_slab_bytes(peak)?, (peak + 2) / 4 * PAGE);
        }
        // Two retained cache/lane streams plus sequential rotary streams.
        assert_eq!(cuda_stream_slab_bytes(3)?, PAGE);
        // Dense load plus four copies coexist with cache/lane streams.
        assert_eq!(cuda_stream_slab_bytes(7)?, 2 * PAGE);
        assert!(cuda_stream_slab_bytes(u64::MAX).is_err());
        Ok(())
    }

    /// Ergo witness r8 rtx1 at Ready (2026-12-06): IndependentLarge owners
    /// leave 187,648 B of sub-MiB requests (MXFP4 row identity 11,008 + TP2
    /// control 176,640), and the head GPU's selector and sampler add 731,904 B
    /// of sub-MiB planes (their two 2 MiB masks are block-exact). The ledger
    /// measured exactly round(919,552) - 919,552 = 1,177,600 B beyond the
    /// tracked owners, large tails, stream slabs and sampled baseline.
    #[test]
    fn pooled_small_tail_rounds_each_phase_live_group_once() -> Result<(), Refusal> {
        let gpu = Location::coordinator(1);
        let serving = Lifetime { first: Phase::Warmup, last: Phase::Growth };
        let owner = |id: &str, bytes: u64, lifetime: Lifetime| Component::allocation(
            Allocation::buffer(id, gpu, bytes, lifetime, Category::Workspace, "test"),
            ByteCurve::fixed(bytes, 8), false, 8);
        let tailed = |id: &str, requests: Vec<u64>| exact_owner_tail(format!("{id}.tail"), id.into(), gpu,
            Lifetime::RESIDENT, requests, 8).map(Option::unwrap);
        let workspace = [11_008, 36_115_792];
        let exchange = [32 << 20, 176_640 - 256, 256, 3 << 19];
        let components = vec![
            owner("workspace", workspace.iter().sum(), Lifetime::RESIDENT), tailed("workspace", workspace.into())?,
            owner("exchange", exchange.iter().sum(), Lifetime::RESIDENT), tailed("exchange", exchange.into())?,
            owner("selector.output", 768, serving),
            owner("selector.sampler.mask_device", 2 << 20, serving),
            owner("selector.sampler.planes", 731_136, serving),
            // A forecast owner rounds its own small requests; never pooled again.
            owner("arena", 4096, Lifetime::RESIDENT),
            allocation_granularity_component(AllocationGranularity { id: "arena.tail".into(), location: gpu,
                lifetime: Lifetime::RESIDENT, evidence: GranularityEvidence::Forecast,
                backings: vec![GranularityBacking { backing: "arena".into(), requests: vec![4096] }] }, 8)?,
            // Other devices and pinned staging never enter this device's pool.
            Component::allocation(Allocation::buffer("pinned", Location::PINNED, 4096, Lifetime::RESIDENT,
                Category::Staging, "test"), ByteCurve::fixed(4096, 8), false, 8),
        ];
        let tails = pooled_small_request_tails(&components.iter().collect::<Vec<_>>(),
            PhaseOrder::TARGET_THEN_DRAFT, 8)?;
        let charged = tails.iter().map(|tail| match &tail.kind {
            ComponentKind::Allowance(a) => {
                assert_eq!((a.location, a.lifetime.first), (gpu, a.lifetime.last));
                assert!(a.source.starts_with(SUB_MIB_POOL_GROUP) && a.source.contains("/gpu1 ("), "{}", a.source);
                assert_eq!(tail.bytes, ByteCurve::fixed(a.bytes, 8));
                (a.lifetime.first, a.bytes)
            }
            other => panic!("{other:?}"),
        }).collect::<Vec<_>>();
        let load = (2 << 20) - 187_648;
        assert_eq!(charged, [(Phase::Load, load), (Phase::PostTargetKv, load), (Phase::DraftLoad, load),
            (Phase::Warmup, 1_177_600), (Phase::Ready, 1_177_600), (Phase::Growth, 1_177_600)]);
        Ok(())
    }

    /// Each selection pools only the small requests it activates, and its
    /// allowances activate on exactly that selection; a zero-slack request list
    /// with sub-MiB pieces still reaches the pool.
    #[test]
    fn pooled_selections_round_each_selection_once() -> Result<(), Refusal> {
        let gpu = Location::coordinator(0);
        let owner = |id: &str, bytes: u64| Component::allocation(
            Allocation::buffer(id, gpu, bytes, Lifetime::RESIDENT, Category::Workspace, "test"),
            ByteCurve::fixed(bytes, 8), false, 8);
        let step = [2 << 20, 1 << 19];
        let list = request_list_tail("step", gpu, Lifetime::RESIDENT, step.into(), 8)?.expect("small pieces kept");
        let ComponentKind::AllocationGranularity(kept) = &list.kind else { panic!("tail") };
        assert_eq!(kept.bytes()?, 0);
        assert!(request_list_tail("one", gpu, Lifetime::RESIDENT, vec![1 << 19], 8)?.is_none());
        let mut optional = owner("optional", 1 << 18);
        optional.activation = Activation::choice(1, 1);
        let components = vec![owner("step", step.iter().sum()), list, optional];
        let variables = [Variable::Lanes(vec![1]), Variable::Encoder(vec![false, true])];
        let tails = pooled_small_request_selections(&components, &variables, PhaseOrder::TARGET_THEN_DRAFT, 8)?;
        assert_eq!(tails.len(), 12, "two selections x six phases");
        for tail in &tails {
            let [clause] = &tail.activation.clauses[..] else { panic!("one clause") };
            let [Choice { variable: 1, option }] = clause[..] else { panic!("{clause:?}") };
            let small = if option == 1 { (1 << 19) + (1 << 18) } else { 1 << 19 };
            assert_eq!(tail.bytes, ByteCurve::fixed((2 << 20) - small, 8));
        }
        let too_many = vec![Variable::Lanes((0..65).collect()); 2];
        let mut wide = owner("wide", 1);
        wide.activation = Activation { clauses: vec![vec![Choice { variable: 0, option: 0 },
            Choice { variable: 1, option: 0 }]] };
        assert!(pooled_small_request_selections(&[wide], &too_many, PhaseOrder::TARGET_THEN_DRAFT, 8).is_err());
        Ok(())
    }

    #[test]
    fn arena_extent_replaces_payload_and_prices_one_physical_request() -> Result<(), Refusal> {
        let layout = crate::serving_capacity::WeightArenaLayout::new("target.rank0",
            [("a".into(), (3 << 20) + 1), ("b".into(), 17)])
            .map_err(|e| Refusal::InvalidFact(e.to_string()))?;
        assert_eq!(layout.padding_bytes(), 255);
        let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        let components = weight_arena_components(&layout, Location::coordinator(0), lifetime, 32, cuteafd_core::memory_layout::MemoryKind::Weights)?;
        assert_eq!(components.len(), 3);
        let ComponentKind::Allocation { template: root, deferred, .. } = &components[0].kind else { panic!("missing root") };
        assert_eq!(root.id, layout.id());
        assert_eq!(root.bytes, layout.bytes() as u64);
        assert_eq!(root.lifetime, lifetime);
        assert_eq!(root.group, "weight arena");
        assert!(root.view.is_none() && !deferred);
        let ComponentKind::ResidentWeight(resident) = &components[1].kind else { panic!("missing residency") };
        assert_eq!(resident.id, root.id);
        assert_eq!(resident.weights, ResidentWeights(root.bytes));
        let ComponentKind::AllocationGranularity(tail) = &components[2].kind else { panic!("missing tail") };
        assert_eq!(tail.id, "target.rank0.tail");
        assert_eq!(tail.lifetime, lifetime);
        assert_eq!(tail.requests(), [root.bytes]);
        assert_eq!(tail.backings[0].backing, root.id);
        assert_eq!(root.bytes + tail.bytes()?, 4 << 20);
        assert_ne!(root.bytes, layout.payload_bytes() as u64);
        assert!(weight_arena_extent_components("", 1, Location::coordinator(0), lifetime, 32, cuteafd_core::memory_layout::MemoryKind::Weights).is_err());
        assert!(weight_arena_extent_components("x", 0, Location::coordinator(0), lifetime, 32, cuteafd_core::memory_layout::MemoryKind::Weights).is_err());
        assert!(weight_arena_extent_components("x", 1, Location::coordinator(0), lifetime, 0, cuteafd_core::memory_layout::MemoryKind::Weights).is_err());
        assert!(weight_arena_extent_components("x", 1, Location::PINNED, lifetime, 32, cuteafd_core::memory_layout::MemoryKind::Weights).is_err());
        assert!(weight_arena_extent_components("x", 1, Location { device: Device::Spark(0), domain: Domain::Device }, lifetime, 32, cuteafd_core::memory_layout::MemoryKind::Weights).is_err());
        Ok(())
    }

    #[test]
    fn arena_root_kind_is_immutable_and_never_guessed_from_id() -> Result<(), Refusal> {
        for kind in MemoryKind::ALL {
            let components = weight_arena_extent_components("neutral", 3 << 20,
                Location::coordinator(0), Lifetime::RESIDENT, 1, kind);
            if kind.behaviour() == Behaviour::Immutable {
                let components = components?;
                let ComponentKind::Allocation { template, .. } = &components[0].kind else { panic!("root") };
                assert_eq!(template.category, kind.category());
                let ComponentKind::AllocationGranularity(tail) = &components[2].kind else { panic!("tail") };
                assert_eq!(tail.bytes()?, 1 << 20);
                assert_eq!(tail.backings[0].backing, template.id);
            } else {
                assert!(components.is_err(), "nonimmutable {kind:?} accepted by weight arena");
            }
        }
        Ok(())
    }

    #[test]
    fn retained_kimi_requests_match_physical_slack_within_one_block() {
        let histogram = [(384,69),(512,69),(1024,24),(1280,24),(3072,72),(3584,92),(7168,276),
            (12288,276),(14336,1087),(24576,393),(28672,186),(36864,24),(49152,69),(589824,69),
            (3145728,69),(3211264,69),(3440640,24),(8257536,24),(12582912,48),(12845056,92),
            (19267584,184),(21233664,24),(33030144,276),(66060288,393),(484442112,1),(968884224,1)];
        let requests = histogram.into_iter().flat_map(|(bytes, count)| std::iter::repeat_n(bytes, count)).collect::<Vec<_>>();
        assert_eq!(requests.len(), 3935);
        assert_eq!(sum_requests(requests.iter().copied()).unwrap(), 43_172_882_816);
        let forecast = allocation_granularity_forecast(&requests).unwrap();
        assert_eq!(forecast, 1_244_796_544);
        assert_eq!(forecast - 1_242_699_392, PAGE);
        assert!(forecast - 1_242_699_392 < 1_242_699_392 / 100);
    }

    #[test]
    fn fixed_owners_get_one_named_tail_and_small_owners_get_none() -> Result<(), Refusal> {
        let location = Location::coordinator(0);
        let lifetime = Lifetime::RESIDENT;
        let mut components = weight_arena_extent_components("arena", 3 << 20, location, lifetime,
            8, cuteafd_core::memory_layout::MemoryKind::Weights)?;
        let fixed = |id: &str, bytes: u64, group: &str| Component::allocation(
            Allocation::buffer(id, location, bytes, lifetime,
                cuteafd_core::memory_layout::Category::Kv, group),
            ByteCurve::fixed(bytes, 8), false, 8);
        components.push(fixed("records.0.0", 3 << 20, "records"));
        components.push(fixed("records.small", 64 << 10, "records"));
        components.push(fixed("graph reserve", 5 << 20, "graph"));
        fixed_request_tails(&mut components, 8, &["graph"])?;
        let tails = components.iter().filter_map(|component| match &component.kind {
            ComponentKind::AllocationGranularity(tail) => Some(tail.clone()), _ => None }).collect::<Vec<_>>();
        assert_eq!(tails.len(), 2, "the arena tail and the large fixed owner only");
        let records = tails.iter().find(|tail| tail.id == "records.0.0.tail").expect("fixed owner tail");
        assert_eq!(records.backings[0].backing, "records.0.0");
        assert_eq!(records.requests(), [3 << 20]);
        assert_eq!(records.bytes()?, 1 << 20);
        assert!(tails.iter().all(|tail| tail.id != "records.small.tail" && tail.id != "graph reserve.tail"));
        // A second pass must not stack a tail on its own tail.
        fixed_request_tails(&mut components, 8, &["graph"])?;
        assert_eq!(components.iter().filter(|component| matches!(&component.kind,
            ComponentKind::AllocationGranularity(_))).count(), 2);
        Ok(())
    }

    #[test]
    fn small_requests_share_blocks_and_large_requests_round_independently() {
        assert_eq!(allocation_granularity_forecast(&[]).unwrap(), 0);
        for (requests, physical) in [(vec![SMALL; 2], PAGE), (vec![SMALL + 1; 2], 2 * PAGE),
            (vec![63 << 20, 14 << 10, 24 << 10], 66 << 20)] {
            assert_eq!(allocation_granularity_forecast(&requests).unwrap() + requests.iter().sum::<u64>(), physical);
        }
        assert!(allocation_granularity_forecast(&[0]).is_err());
        assert!(allocation_granularity_forecast(&[u64::MAX]).is_err());
    }

    #[test]
    fn page_threshold_matches_the_shared_block_boundary() {
        for (stride, page) in [(41_984, 41_984), (33_792, 33_792), (8_448, 8_448), (4_096, 4_096)] {
            let first = first_independent_pages(stride, page).unwrap();
            let at = |pages: u64| pages * stride + page;
            assert!(at(first) > SMALL, "{stride}/{page}");
            assert!(first == 1 || at(first - 1) <= SMALL, "{stride}/{page}");
        }
        assert_eq!(first_independent_pages(0, 1 << 21).unwrap(), 1);
        assert_eq!(first_independent_pages(1 << 21, 0).unwrap(), 1);
        assert!(first_independent_pages(0, 0).is_err());
        assert!(first_independent_pages(u64::MAX, 1).is_err());
    }
}
