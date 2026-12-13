//! V4.1 physical component composition and the shared plan/serve assembler.
//!
//! Offline `cuteafd plan --layout` and live serving admission prepare these
//! facts once and admit a single typed request. Loading provenance never
//! changes an owner's charge or its activation; the executor consumes the
//! admitted owners and never samples free memory again.
use super::{DraftInventory, ExpertCost};
use crate::placement::{AttentionPlacement, Demand, FfnMode, ItemLifetime, LayerMode, MovableId,
    ResidentWeights, planner::*};
use cuteafd_core::memory_layout::{Basis, Category, MemoryKind};
use cuteafd_core::spark_reply::SparkReplyFormats;
use std::collections::{BTreeMap, BTreeSet};

/// A condition names a domain value, never a solver variable index. Conditions
/// in one case are conjunctive; membership in a count interval is disjunctive.
#[derive(Debug, Clone)]
pub enum When {
    Prefill(PrefillShape),
    Lanes(u64),
    Onboard { first: usize, last: usize },
}

#[derive(Debug, Clone)]
pub struct Case<T> {
    pub when: Vec<When>,
    pub value: T,
}

/// One physical owner as the loader/executor allocates it. `bytes` is the
/// allocation charge, `resident` the retained-weight ledger; a deferred owner
/// is reserved after the target KV and never touches the load phases.
#[derive(Debug, Clone)]
pub struct Owner {
    pub location: Location,
    pub category: Category,
    pub group: String,
    pub bytes: u64,
    pub resident: u64,
    pub deferred: bool,
    pub lifetime: Lifetime,
    /// An immutable weight arena: `bytes` and `resident` are its physical
    /// extent B, charged once with its single SM120 tail (no per-tensor payload).
    pub arena: Option<(crate::serving_capacity::WeightArenaLayout, MemoryKind)>,
}

impl Owner {
    /// Retained weights: the allocation and its resident-weight ledger agree.
    pub fn weights(gpu: u8, category: Category, group: impl Into<String>, bytes: u64) -> Self {
        Self { resident: bytes, ..Self::charged(gpu, category, group, bytes) }
    }

    /// One preplanned weight arena on `gpu`, live from Load for the whole run.
    pub fn arena(gpu: u8, layout: crate::serving_capacity::WeightArenaLayout, kind: MemoryKind) -> Self {
        let bytes = layout.bytes() as u64;
        Self { arena: Some((layout, kind)), ..Self::weights(gpu, kind.category(), "weight arena", bytes) }
    }

    /// A transient allocation that is not retained checkpoint weights.
    pub fn charged(gpu: u8, category: Category, group: impl Into<String>, bytes: u64) -> Self {
        Self {
            location: Location::coordinator(gpu),
            category,
            group: group.into(),
            bytes,
            resident: 0,
            deferred: false,
            lifetime: Lifetime::RESIDENT,
            arena: None,
        }
    }

    /// An owner already resident in the serving sample: ledger only.
    pub fn loaded(gpu: u8, category: Category, group: impl Into<String>, resident: u64) -> Self {
        Self { resident, ..Self::charged(gpu, category, group, 0) }
    }

    pub fn host(category: Category, group: impl Into<String>, bytes: u64) -> Self {
        Self { location: Location::HOST, ..Self::charged(0, category, group, bytes) }
    }

    pub fn at(mut self, location: Location) -> Self {
        self.location = location;
        self
    }

    pub fn with_lifetime(mut self, lifetime: Lifetime) -> Self {
        self.lifetime = lifetime;
        self
    }

    /// A reserve for bytes a later stage allocates; no phase before ready pays it.
    pub fn deferred(mut self) -> Self {
        self.deferred = true;
        self.lifetime = Lifetime { first: Phase::Ready, last: Phase::Growth };
        self
    }

    /// The legacy shared ledger's `Demand` as an exact owner. A post-ready
    /// reserve is a deferred owner of the same physical bytes.
    pub fn from_demand(demand: &Demand) -> Self {
        Self {
            location: Location::coordinator(demand.gpu),
            category: demand.category,
            group: demand.group.clone(),
            bytes: demand.bytes,
            resident: demand.resident_weights.0,
            deferred: demand.lifetime == ItemLifetime::PostReadyReserve,
            lifetime: match demand.lifetime {
                ItemLifetime::ReadyResident => Lifetime::RESIDENT,
                ItemLifetime::PostReadyReserve => Lifetime { first: Phase::Ready, last: Phase::Growth },
            },
            arena: None,
        }
    }
}

/// An opaque declared reserve: bytes this engine budgets for a documented
/// envelope it cannot name as one allocator receipt. Never a second ledger.
#[derive(Debug, Clone)]
pub struct Opaque {
    pub location: Location,
    pub bytes: u64,
    pub basis: Basis,
    pub lifetime: Lifetime,
    pub source: String,
}

/// The bounded graph arena, one owner per coordinator GPU. Admission charges
/// the whole configured reserve once before KV sizing; the daemon's device
/// cache reports its measured high-water against it. Scaled by `lanes` through
/// the shared `resolve_working_set` / `current_working_set` rule (`W1` per lane
/// x `lanes` + shared, plus shared step and single-capture headroom).
/// `GPU_GRAPH_RESERVE` overrides it per device and never splits across ranks.
/// `buckets` is the requested `DECODE_GRAPH_BUCKETS` mode; the engine's rules
/// resolve it (`v41_buckets`) to the bucketed or exact-row working set.
/// Nothing here is live at Ready, so it prices only the post-ready phases.
pub fn graph_allowance(ranks: usize, rank: usize, lanes: u8, decode_rows: u32, decode_graphs: bool,
    buckets: crate::serving_capacity::decode_graph_buckets::BucketsMode) -> Result<Opaque, Refusal> {
    use crate::placement::graph_reserve::{v41_buckets, v41_current};
    let buckets = v41_buckets(buckets, decode_graphs, decode_rows).map_err(Refusal::InvalidFact)?;
    let resolved = v41_current(ranks, rank, lanes, decode_rows, decode_graphs, buckets)
        .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
    Ok(Opaque {
        location: Location::coordinator(rank as u8),
        bytes: resolved.bytes,
        // A configured budget, not a census estimate: it is never "assumed".
        basis: Basis::Calibrated,
        lifetime: Lifetime { first: Phase::Ready, last: Phase::Growth },
        source: crate::placement::graph_reserve::source(&format!("v41.graphs.{rank}")),
    })
}

/// Component identities used by calibrated/offline reconciliation. Live startup
/// represents the entire pre-weight base as one protected sampled allowance.
pub const CONTEXT_OWNER: &str = "CUDA context";
pub const MODULE_OWNER: &str = "module images";
pub const RUNTIME_OWNERS: [&str; 2] = [CONTEXT_OWNER, MODULE_OWNER];

/// Whether GPU_RESERVE replaces optional runtime-growth owners. Sampled
/// physical occupancy remains protected in every reserve mode.
pub fn whole_gpu_reserve() -> bool {
    cuteafd_core::memory_policy::MemoryPolicy::current()
        .reserve_override(cuteafd_core::memory_policy::DeviceKind::Gpu)
        .is_some()
}

/// The predicted runtime base and the device's measured occupancy at Ready:
/// `(predicted, measured)`. `measured` is what the device holds once every
/// other Ready-resident owner (weights, workspaces, KV, transports, BLAS
/// handles, page tables and arena tails) is priced, so
/// `measured - predicted` is the prediction-only residual this plan carries.
/// Post-Ready reserves are not occupancy and are not subtracted.
pub fn runtime_base_check(facts: &Facts, gpu: u8, used: u64)
    -> Result<(u64, u64), Refusal> {
    let location = Location::coordinator(gpu);
    let (mut predicted, mut others) = (0u64, 0u64);
    for allocation in &facts.allocations {
        if allocation.location != location || allocation.view.is_some()
            || !allocation.lifetime.contains(Phase::Ready, facts.phase_order) {
            continue;
        }
        let bucket = if RUNTIME_OWNERS.contains(&allocation.group.as_str()) { &mut predicted } else { &mut others };
        *bucket = bucket.checked_add(allocation.bytes).ok_or(Refusal::Overflow("V4.1 runtime base check"))?;
    }
    for owner in facts.allowances.iter().filter(|owner| owner.location == location
        && owner.lifetime.contains(Phase::Ready, facts.phase_order)
        && crate::placement::sampled_baseline::is_source(&owner.source)) {
        predicted = predicted.checked_add(owner.bytes).ok_or(Refusal::Overflow("V4.1 sampled base check"))?;
    }
    for mapping in facts.driver_page_tables.iter().filter(|mapping| mapping.location == location) {
        others = others.checked_add(mapping.bytes()).ok_or(Refusal::Overflow("V4.1 page-table check"))?;
    }
    for owner in facts.allocation_granularity.iter().filter(|owner| owner.location == location) {
        others = others.checked_add(owner.bytes()?).ok_or(Refusal::Overflow("V4.1 arena-tail check"))?;
    }
    Ok((predicted, used.saturating_sub(others)))
}

/// The Ready-resident device owners no allocator ledger row can see: the
/// sampled runtime base (or its offline components), the SM120 library owners that
/// `serving::blas_occupancy` charges as occupancy, and the driver's page
/// tables and arena tails. A pre-pool measurement subtracts these named bytes
/// before it calls the rest unattributed (#1634).
///
/// KV is excluded: the pre-pool measurement runs before the cache exists, so
/// its owners are planned but not yet on the device. Every other Ready-active
/// owner has been created by then (the predicted base before the weights, the
/// loading owners as they load).
pub fn untracked_ready_owners(facts: &Facts, gpu: u8) -> Result<u64, Refusal> {
    let location = Location::coordinator(gpu);
    let mut total = 0u64;
    for allocation in &facts.allocations {
        if allocation.location != location || allocation.view.is_some()
            || allocation.category == Category::Kv
            || !allocation.lifetime.contains(Phase::Ready, facts.phase_order)
            || !(RUNTIME_OWNERS.contains(&allocation.group.as_str())
                || allocation.group.starts_with(serving::CUBLAS_HANDLE_OWNER)
                || allocation.group.starts_with(serving::BLAS_INITIALIZATION_OWNER))
        {
            continue;
        }
        total = total.checked_add(allocation.bytes).ok_or(Refusal::Overflow("V4.1 untracked owners"))?;
    }
    for owner in facts.allowances.iter().filter(|owner| owner.location == location
        && owner.lifetime.contains(Phase::Ready, facts.phase_order)
        && crate::placement::sampled_baseline::is_source(&owner.source)) {
        total = total.checked_add(owner.bytes).ok_or(Refusal::Overflow("V4.1 sampled untracked owners"))?;
    }
    for mapping in facts.driver_page_tables.iter().filter(|mapping| mapping.location == location) {
        total = total.checked_add(mapping.bytes()).ok_or(Refusal::Overflow("V4.1 untracked page tables"))?;
    }
    for owner in facts.allocation_granularity.iter().filter(|owner| owner.location == location) {
        total = total.checked_add(owner.bytes()?).ok_or(Refusal::Overflow("V4.1 untracked arena tail"))?;
    }
    Ok(total)
}

/// The charged runtime base `runtime_base_check` sums into `predicted`. Live
/// samples include modules in context_bytes; offline component allocations
/// remain separate. Ready reports compare these bytes with measured occupancy.
pub fn runtime_base_components(facts: &Facts, gpu: u8) -> RuntimeBaseComponents {
    let location = Location::coordinator(gpu);
    let mut components = RuntimeBaseComponents::default();
    for allocation in &facts.allocations {
        if allocation.location != location || allocation.view.is_some()
            || !allocation.lifetime.contains(Phase::Ready, facts.phase_order) {
            continue;
        }
        let slot = match allocation.group.as_str() {
            CONTEXT_OWNER => &mut components.context_bytes,
            MODULE_OWNER => &mut components.module_bytes,
            _ => continue,
        };
        *slot = slot.saturating_add(allocation.bytes);
    }
    components.context_bytes = components.context_bytes.saturating_add(facts.allowances.iter()
        .filter(|owner| owner.location == location
            && owner.lifetime.contains(Phase::Ready, facts.phase_order)
            && crate::placement::sampled_baseline::is_source(&owner.source))
        .map(|owner| owner.bytes).sum::<u64>());
    components
}

/// One GPU's runtime base; live context_bytes includes its selected modules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeBaseComponents {
    pub context_bytes: u64,
    pub module_bytes: u64,
}

impl RuntimeBaseComponents {
    pub fn total(&self) -> u64 { self.context_bytes.saturating_add(self.module_bytes) }
}

fn byte_component(template: Allocation, curve: ByteCurve, maximum: u64) -> Result<Component, Refusal> {
    let mut component = Component::allocation(template, curve.clone(), false, maximum);
    component.byte_extent(curve)?;
    Ok(component)
}

fn owner_components(prefix: &str, owners: &[Owner], maximum: u64) -> Result<Vec<Component>, Refusal> {
    let mut out = Vec::new();
    for (index, owner) in owners.iter().enumerate() {
        if let Some((layout, kind)) = &owner.arena {
            // Root B, its resident claim and one separate tail; the shared
            // helper replaces any payload, padding or per-tensor forecast.
            if owner.bytes != layout.bytes() as u64 || owner.resident != owner.bytes || owner.deferred {
                return Err(invalid("weight arena owner differs from its layout"));
            }
            // The resident-weight budget keeps counting logical payload P, not
            // the physical extent; the root and tail carry the physical charge.
            let mut components = weight_arena_components(layout, owner.location, owner.lifetime, maximum, *kind)?;
            components.retain(|component| !matches!(component.kind, ComponentKind::ResidentWeight(_)));
            let payload = u64::try_from(layout.payload_bytes()).map_err(|_| Refusal::Overflow("V4.1 arena payload"))?;
            let root = Allocation::buffer(layout.id(), owner.location, owner.bytes, owner.lifetime,
                kind.category(), "weight arena");
            out.extend(components);
            out.push(Component::resident_weight(ResidentWeight::from_allocation(&root, ResidentWeights(payload)),
                ByteCurve::fixed(payload, maximum)));
            continue;
        }
        let id = format!("v41.{prefix}.{index}");
        if owner.bytes > 0 {
            let allocation = Allocation::buffer(
                id.clone(),
                owner.location,
                owner.bytes,
                owner.lifetime,
                owner.category,
                owner.group.clone(),
            );
            let component = Component::allocation(
                allocation,
                ByteCurve::fixed(owner.bytes, maximum),
                owner.deferred,
                maximum,
            );
            out.push(component);
        }
        if owner.resident > 0 {
            let backing = Allocation::buffer(
                id,
                owner.location,
                owner.resident,
                owner.lifetime,
                owner.category,
                owner.group.clone(),
            );
            out.push(Component::resident_weight(
                ResidentWeight::from_allocation(&backing, ResidentWeights(owner.resident)),
                ByteCurve::fixed(owner.resident, maximum),
            ));
        }
    }
    Ok(out)
}

fn opaque_components(opaques: &[Opaque], maximum: u64) -> Vec<Component> {
    opaques
        .iter()
        .filter(|opaque| opaque.bytes > 0)
        .map(|opaque| Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(opaque.bytes, maximum),
            kind: ComponentKind::Allowance(Allowance {
                location: opaque.location,
                bytes: opaque.bytes,
                lifetime: opaque.lifetime,
                source: opaque.source.clone(),
                assumed: matches!(opaque.basis, Basis::Estimated),
            }),
        })
        .collect()
}

/// Expert arena residency for one ordered prefix: the prefill slots' shared
/// workspace, each loaded layer's resident planes and the largest staging.
/// TP2 names the same layers on both GPUs but counts each routed layer once.
pub fn arena(
    count: usize,
    gpus: usize,
    experts: &[ExpertCost],
    workspace: u64,
) -> Result<([u64; 2], [u64; 2]), Refusal> {
    let mut peak = [0u64; 2];
    let mut resident = [0u64; 2];
    if count == 0 {
        return Ok((peak, resident));
    }
    if count > experts.len() || !(1..=2).contains(&gpus) {
        return Err(invalid("expert prefix exceeds the routed inventory"));
    }
    if gpus == 1 {
        let mut used = workspace;
        let mut staging = 0;
        for cost in &experts[..count] {
            used = used
                .checked_add(cost.whole.resident)
                .ok_or(Refusal::Overflow("V4.1 expert arena"))?;
            staging = staging.max(cost.whole.staging);
            peak[0] = peak[0].max(
                used.checked_add(staging)
                    .ok_or(Refusal::Overflow("V4.1 expert arena peak"))?,
            );
            resident[0] = used - workspace;
        }
    } else {
        for gpu in 0..2 {
            let mut used = workspace;
            let mut staging = 0;
            for cost in &experts[..count] {
                used = used
                    .checked_add(cost.half[gpu].resident)
                    .ok_or(Refusal::Overflow("V4.1 TP2 expert arena"))?;
                staging = staging.max(cost.half[gpu].staging);
                resident[gpu] = used - workspace;
            }
            peak[gpu] = used
                .checked_add(staging)
                .ok_or(Refusal::Overflow("V4.1 TP2 expert arena peak"))?;
        }
    }
    Ok((peak, resident))
}

/// Exact routed-expert cache ownership: private COW tails, one record unit per
/// pool page, source tables bounded by the compiled 4096-row extent, and the
/// fixed window/header/carry extent. Tails are charged once, so the allocator's
/// `groups = pages + tails` total is reproduced exactly.
pub fn cache_owners(
    config: &serde_json::Value,
    ranks: usize,
    slots: u64,
    tails: u64,
    replicated: bool,
    maximum: u64,
) -> Result<Vec<Vec<Component>>, Refusal> {
    let geometry = crate::serving_capacity::deepseek_v41_cache_geometry(config, ranks)
        .map_err(|error| invalid(&error.to_string()))?;
    if tails > 4096 || (replicated && ranks != 2) {
        return Err(invalid("invalid V4.1 cache admission shape"));
    }
    let mut units = geometry
        .ranks
        .iter()
        .map(|rank| rank.persistent_unit_bytes)
        .collect::<Vec<_>>();
    if replicated {
        units[0] += 2 * 256 * 288;
        units[1] += 3 * 256 * 288;
    }
    // At one group each source table is still linear; subtracting its entries
    // from the allocator total isolates fixed windows and compressor carry.
    let first = crate::serving_capacity::deepseek_v41_cache_bytes(config, ranks, slots, 1, replicated)
        .map_err(|error| invalid(&error.to_string()))?;
    let mut out = vec![Vec::new(); ranks];
    let sources = if ranks == 1 { vec![(3u64, 1u64)] } else { vec![(3, 0), (0, 1)] };
    for (gpu, &(c2, c1)) in sources.iter().enumerate() {
        let replica = if replicated {
            if gpu == 0 { (0, 1) } else { (3, 0) }
        } else {
            (0, 0)
        };
        let mut entries = 0u64;
        for (count, ratio) in [(c2 + replica.0, 1u64), (c1 + replica.1, 2)] {
            if count == 0 {
                continue;
            }
            let per_unit = count
                .checked_mul(slots)
                .and_then(|n| n.checked_mul(ratio))
                .and_then(|n| n.checked_mul(4))
                .ok_or(Refusal::Overflow("V4.1 source page table"))?;
            entries = entries
                .checked_add(per_unit)
                .ok_or(Refusal::Overflow("V4.1 source page table"))?;
            let cap = (4096 / ratio).min(maximum.saturating_add(tails));
            let owner = Allocation::buffer(
                format!("v41.kv.tables.{gpu}.{count}x{ratio}"),
                Location::coordinator(gpu as u8),
                per_unit,
                Lifetime::TARGET,
                Category::Kv,
                "source page tables",
            );
            let curve = bounded_curve(per_unit, tails, cap.max(1), maximum)?;
            out[gpu].push(byte_component(owner, curve, maximum)?);
        }
        let fixed = first[gpu]
            .checked_sub(units[gpu])
            .and_then(|n| n.checked_sub(entries))
            .ok_or_else(|| invalid("V4.1 fixed cache extent underflow"))?;
        let records = Allocation::buffer(
            format!("v41.kv.records.{gpu}"),
            Location::coordinator(gpu as u8),
            units[gpu],
            Lifetime::TARGET,
            Category::Kv,
            "records",
        );
        out[gpu].push(byte_component(
            records,
            ByteCurve::linear(units[gpu], units[gpu], maximum),
            maximum,
        )?);
        let fixed_owner = Allocation::buffer(
            format!("v41.kv.fixed.{gpu}"),
            Location::coordinator(gpu as u8),
            fixed,
            Lifetime::TARGET,
            Category::Kv,
            "window state, table headers and compressor carry",
        );
        out[gpu].push(byte_component(
            fixed_owner,
            ByteCurve::fixed(fixed, maximum),
            maximum,
        )?);
        let tail = units[gpu]
            .checked_mul(tails)
            .ok_or(Refusal::Overflow("V4.1 tail extent"))?;
        if tail > 0 {
            let owner = Allocation::buffer(
                format!("v41.kv.tails.{gpu}"),
                Location::coordinator(gpu as u8),
                tail,
                Lifetime::TARGET,
                Category::Kv,
                "active and retained COW tails",
            );
            out[gpu].push(byte_component(
                owner,
                ByteCurve::fixed(tail, maximum),
                maximum,
            )?);
        }
    }
    Ok(out)
}

/// One coordinator GPU's measured pre-pool device state that no allocator
/// ledger row and no named owner prices (#1634).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeasuredOccupancy {
    pub gpu: u8,
    /// The driver's 2 MiB backing beyond the live requests' own bytes
    /// (`memory_ledger::Granularity::tail`).
    pub backing: u64,
    /// Device bytes beyond both the ledger and every named owner.
    pub unattributed: u64,
}

/// The pool after adopting a measurement: its page count, the allocator's
/// group total (`pages + tails`) and each GPU's exact KV bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdoptedPool {
    pub pages: u64,
    pub groups: u64,
    pub bytes: Vec<u64>,
}

/// The two owners a measurement is charged as. Names, not ids: the Ready
/// report and the plan ledger print them, so the bytes are never opaque.
pub const BACKING_OWNER: &str = "SM120 allocation backing";
pub const UNATTRIBUTED_OWNER: &str = "unattributed runtime, measured";

/// Adopt the pre-pool device measurement into a solved plan (#1634).
///
/// The solve sizes the KV pool from a sample taken before the family loads its
/// weights, so the driver backing that weight, workspace and exchange
/// allocations add, and the device state no owner names, are not in it. Both
/// are measurable between the solve and the pool's creation: the ledger counts
/// every request it made and its own rounding, the plan counts every owner it
/// named, and the device holds the rest. This charges them as Ready-activated
/// occupancy owners — the same activation the memory is live on — and then
/// re-fits the pool to the largest page count whose exact facts still fit
/// every budget, using the same `evaluate` the solver used. A boot with room
/// to spare keeps its pool; a budget-bound one gives up KV instead of
/// discovering the bytes at Ready.
pub fn adopt_measured(
    config: &serde_json::Value,
    gpus: usize,
    slots: u64,
    retained_turns: u64,
    replicated: bool,
    maximum_pool_tokens: u64,
    plan: &mut ResolvedPlan,
    measured: &[MeasuredOccupancy],
) -> Result<AdoptedPool, Refusal> {
    let tails = slots
        .checked_add(retained_turns.checked_mul(2).ok_or(Refusal::Overflow("V4.1 retained turns"))?)
        .ok_or(Refusal::Overflow("V4.1 private tails"))?;
    let maximum = maximum_pool_tokens.div_ceil(plan.pool_page_rows);
    // Zero is a measurement too: an owner with no bytes is not a charge.
    for occupant in measured {
        let location = Location::coordinator(occupant.gpu);
        for (index, (group, bytes)) in [(BACKING_OWNER, occupant.backing),
            (UNATTRIBUTED_OWNER, occupant.unattributed)].into_iter().enumerate() {
            if bytes == 0 { continue; }
            plan.facts.allocations.push(Allocation::buffer(
                format!("v41.measured.{}.{index}", occupant.gpu),
                location, bytes, Lifetime { first: Phase::Ready, last: Phase::Growth },
                Category::Runtime, group));
        }
    }
    let owners = cache_owners(config, gpus, slots, tails, replicated, maximum)?;
    refit_pool(plan, &owners, tails)
}

/// Charge `owners` (one KV component list per GPU) in place of the solved
/// pool's facts and return the largest page count that still fits every
/// budget. Only the KV components depend on the page count, so the rest of the
/// plan is re-priced untouched.
fn refit_pool(plan: &mut ResolvedPlan, owners: &[Vec<Component>], tails: u64) -> Result<AdoptedPool, Refusal> {
    let page_rows = plan.pool_page_rows;
    let solved = plan.pool_tokens.div_ceil(page_rows);
    let floor = if matches!(plan.request.pool, Pin::Exact(_)) {
        solved
    } else {
        plan.request.context.required().div_ceil(page_rows).max(1)
    }.min(solved);
    let (mut low, mut high) = (floor, solved);
    let mut best: Option<AdoptedPool> = None;
    while low <= high {
        let pages = low + (high - low) / 2;
        let bytes = install_pool_facts(plan, owners, pages)?;
        match evaluate(&plan.facts, &plan.budgets) {
            Ok(_) => {
                best = Some(AdoptedPool { pages, groups: pages.saturating_add(tails), bytes });
                low = pages.saturating_add(1);
            }
            Err(Refusal::Capacity { .. }) if pages > 0 => high = pages - 1,
            Err(_) => break,
        }
    }
    let adopted = match best {
        Some(best) => best,
        None => {
            // No probe fit. The floor is the smallest legal pool: adopt it
            // when it fits (a degenerate solved pool can leave the search
            // empty) and otherwise report why it does not.
            let bytes = install_pool_facts(plan, owners, floor)?;
            evaluate(&plan.facts, &plan.budgets)?;
            AdoptedPool { pages: floor, groups: floor.saturating_add(tails), bytes }
        }
    };
    // The search's last probe may be the rejected one just above `best`; the
    // plan's facts must end at the adopted page count, not at that probe.
    let bytes = install_pool_facts(plan, owners, adopted.pages)?;
    debug_assert_eq!(bytes, adopted.bytes);
    plan.pool_tokens = adopted.pages.checked_mul(page_rows).ok_or(Refusal::Overflow("pool tokens"))?;
    plan.phases = evaluate(&plan.facts, &plan.budgets)?;
    Ok(adopted)
}

/// Replace every coordinator KV owner with the component list at `pages` and
/// return each GPU's exact total. The components are the ones `prepare` priced
/// the solve with, so the pool's facts and the runtime's allocator agree.
fn install_pool_facts(plan: &mut ResolvedPlan, owners: &[Vec<Component>], pages: u64)
    -> Result<Vec<u64>, Refusal> {
    let mut totals = Vec::with_capacity(owners.len());
    for (gpu, components) in owners.iter().enumerate() {
        let location = Location::coordinator(gpu as u8);
        plan.facts.allocations.retain(|owner| !(owner.location == location && owner.category == Category::Kv));
        let mut total = 0u64;
        for component in components {
            let ComponentKind::Allocation { template, shape, offset, deferred } = &component.kind else {
                return Err(Refusal::InvalidFact("V4.1 KV component is not an allocation".into()));
            };
            if template.location != location || template.category != Category::Kv
                || template.lifetime != Lifetime::TARGET || *deferred {
                return Err(Refusal::InvalidFact(format!(
                    "V4.1 KV owner {} differs from its cache geometry", template.id)));
            }
            let mut allocation = template.clone();
            allocation.bytes = component.bytes.at(pages)?;
            allocation.shape = shape.iter().map(|curve| curve.at(pages)).collect::<Result<_, _>>()?;
            if let (Some(view), Some(offset)) = (&mut allocation.view, offset) {
                view.offset = offset.at(pages)?;
            }
            total = total.checked_add(allocation.bytes).ok_or(Refusal::Overflow("V4.1 KV pool"))?;
            plan.facts.allocations.push(allocation);
        }
        totals.push(total);
    }
    Ok(totals)
}

/// `min(pages + tails, cap) * per_page`, contiguous over the whole pool.
fn bounded_curve(per_page: u64, tails: u64, cap: u64, maximum: u64) -> Result<ByteCurve, Refusal> {
    let linear = |pages: u64| -> Result<u64, Refusal> {
        pages
            .checked_add(tails)
            .unwrap_or(u64::MAX)
            .min(cap)
            .checked_mul(per_page)
            .ok_or(Refusal::Overflow("V4.1 bounded table"))
    };
    let knee = cap.saturating_sub(tails);
    if knee == 0 {
        return Ok(ByteCurve(vec![BytePiece { granularity: 1,
            first: 1,
            last: maximum,
            bytes_at_first: linear(1)?,
            bytes_per_page: 0, backings: 1,
        }]));
    }
    if knee >= maximum {
        return Ok(ByteCurve::linear(linear(1)?, per_page, maximum));
    }
    Ok(ByteCurve(vec![
        BytePiece { granularity: 1, first: 1, last: knee, bytes_at_first: linear(1)?, bytes_per_page: per_page, backings: 1, },
        BytePiece { granularity: 1,
            first: knee + 1,
            last: maximum,
            bytes_at_first: cap
                .checked_mul(per_page)
                .ok_or(Refusal::Overflow("V4.1 bounded table"))?,
            bytes_per_page: 0, backings: 1,
        },
    ]))
}

fn invalid(detail: &str) -> Refusal {
    Refusal::InvalidFact(format!("V4.1 component contract: {detail}"))
}

/// Header-derived host owners shared by offline planning and the live executor.
#[derive(Debug, Clone)]
pub struct HostFacts {
    pub engram_shape: crate::EngramStagingShape,
    /// Packed `[weight|scale]` Engram row width in bytes (`264` FP8 / StridedPLE or `144` NVFP4).
    pub engram_row_bytes: usize,
    pub owners: Vec<Owner>,
    pub estimates: Vec<Opaque>,
    /// Coordinator-local pinned HostCache quota in bytes (`0` when HostCache is disabled or placed
    /// on Sparks via `HOST_CACHE_PLACEMENT=spark`).
    pub prefix_bytes: u64,
    pub mapped: crate::formats::mapped_preload::MappedPlacement,
    pub engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
    /// Single resolved `ENGRAM_PLACEMENT` decision consumed by BOTH host admission accounting
    /// (`spark_engram_active`, RowCache/scratch owners, preload suppression) AND `EngramPipeline`
    /// so admission and runtime placement can never disagree.
    pub engram_decision: cuteafd_core::remote_arena::EngramPlacementDecision,
    pub spark_engram_active: bool,
    /// Spark RemoteArena admission plan when Spark ranks and per-rank leftover capacities were
    /// supplied to startup admission. Reserves `remote-arena/kv` FIRST (Decision #163 A2) ONLY
    /// when `HOST_CACHE_PLACEMENT` resolves to `spark`; when `HOST_CACHE_PLACEMENT` resolves to
    /// `local` (including `auto -> local`), `kv` requests/grants `0` bytes so 100% of Spark
    /// leftover RAM remains available for `remote-arena/engram`.
    pub spark_remote_arena_plan: Option<cuteafd_core::remote_arena::SparkRemoteArenaPlan>,
}

/// Resolves which storage tier `HOST_CACHE_PLACEMENT` targets for V4.1 admission.
///
/// `auto` preserves coordinator-local pinned RAM until hardware G2-G6 qualification completes,
/// so only `spark` deducts `remote-arena/kv` from Spark leftover RAM (Item #568).
pub const fn resolve_v41_host_cache_target(
    requested: cuteafd_core::remote_arena::HostCachePlacementMode,
) -> cuteafd_core::remote_arena::ResolvedHostCachePlacement {
    match requested {
        cuteafd_core::remote_arena::HostCachePlacementMode::Local
        | cuteafd_core::remote_arena::HostCachePlacementMode::Auto => {
            cuteafd_core::remote_arena::ResolvedHostCachePlacement::Local
        }
        cuteafd_core::remote_arena::HostCachePlacementMode::Spark => {
            cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark
        }
    }
}

/// Pure planner outcome for Spark-resident `remote-arena/engram` grant (RFC #425 R2 §2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparkEngramGrantOutcome {
    Granted {
        grant: cuteafd_core::remote_arena::RemoteArenaGrant,
        per_rank_accounting: cuteafd_core::remote_arena::RemoteArenaAccounting,
        per_rank_remaining_bytes: Vec<u64>,
    },
    Insufficient {
        rank: usize,
        required_bytes: u64,
        leftover_bytes: u64,
    },
}

/// Pure all-or-nothing Spark RemoteArena planner grant for V4.1 Engram (`remote-arena/engram`,
/// `MemoryKind::Tables` + `remote-arena/registration`, `MemoryKind::Transport`, `other_bytes == 0`,
/// RFC #425 R2 §2) with zero prior HostCache deduction.
///
/// For combined Spark RAM admission, callers MUST use [`plan_spark_remote_arenas`] so
/// `remote-arena/kv` (Host Prefix Cache) is reserved FIRST and `remote-arena/engram` SECOND
/// (Decision #163 A2).
pub fn plan_spark_engram_arena(
    per_rank_leftover_bytes: &[u64],
    column_map: &cuteafd_core::remote_arena::EngramColumnMap,
    base_page_bytes: u64,
) -> anyhow::Result<SparkEngramGrantOutcome> {
    let plan = plan_spark_remote_arenas(per_rank_leftover_bytes, 0, column_map, base_page_bytes)?;
    Ok(match plan.engram {
        cuteafd_core::remote_arena::SparkEngramPlan::Granted {
            grant,
            per_rank_accounting,
            per_rank_remaining_bytes,
        } => SparkEngramGrantOutcome::Granted {
            grant,
            per_rank_accounting,
            per_rank_remaining_bytes,
        },
        cuteafd_core::remote_arena::SparkEngramPlan::Insufficient {
            rank,
            required_bytes,
            remaining_after_kv_bytes,
        } => SparkEngramGrantOutcome::Insufficient {
            rank,
            required_bytes,
            leftover_bytes: remaining_after_kv_bytes,
        },
    })
}

/// Resolves the bounded V4.1 Host Prefix Cache (`HOST_CACHE_BYTES`) quota shared by coordinator
/// host admission and HostCache-first Spark RAM admission (Decision #163 A2):
/// - `prefix_enabled == false` -> `0`
/// - explicit `HOST_CACHE_BYTES` -> exact requested bytes
/// - `auto` -> `min(required_bytes(context, concurrency + 4, chunk), min(host_total / 4, 32 GiB))`
///   rounded down to whole chunks.
#[allow(clippy::too_many_arguments)]
pub fn resolve_v41_host_cache_quota(
    config: &serde_json::Value,
    gpus: usize,
    draft: bool,
    explicit_prefix: Option<u64>,
    prefix_enabled: bool,
    context: u64,
    concurrency: u64,
    host_total: u64,
    chunk: u64,
) -> anyhow::Result<u64> {
    use anyhow::{Context, ensure};
    ensure!(chunk > 0, "V4.1 host cache chunk must be positive");
    if !prefix_enabled {
        return Ok(0);
    }
    let cache = crate::serving_capacity::deepseek_v41_cache_geometry(config, gpus)?;
    let geometry = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: cache.logical_unit_rows,
        page_bytes: cache.ranks.iter().map(|r| r.persistent_unit_bytes).sum(),
        mark_bytes: cache.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>()
            + if draft { 3 * 128 * 528 } else { 0 },
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    geometry
        .resolve(explicit_prefix, context, concurrency, host_total, chunk)
        .context("invalid V4.1 host prefix quota")
}

/// HostCache-first Spark RAM admission for DeepSeek V4.1 (Decision #163 A2):
/// 1. Reserves `remote-arena/kv` (Host Prefix Cache) FIRST up to `kv_quota_bytes` (including exact
///    2 MiB THP `remote-arena/registration` overhead).
/// 2. Reserves `remote-arena/engram` SECOND all-or-nothing (`189 GiB` FP8 / `103 GiB` NVFP4 across
///    ranks + exact registration overhead) strictly from the remaining Spark RAM.
///
/// If remaining Spark RAM after HostCache is insufficient for the full Engram grant, HostCache
/// keeps its full grant and `plan.engram` returns `SparkEngramPlan::Insufficient`.
pub fn plan_spark_remote_arenas(
    per_rank_leftover_bytes: &[u64],
    kv_quota_bytes: u64,
    column_map: &cuteafd_core::remote_arena::EngramColumnMap,
    base_page_bytes: u64,
) -> anyhow::Result<cuteafd_core::remote_arena::SparkRemoteArenaPlan> {
    anyhow::ensure!(
        !per_rank_leftover_bytes.is_empty() && per_rank_leftover_bytes.len() == column_map.num_ranks(),
        "Spark RemoteArena grant rank count {} differs from column map ranks {}",
        per_rank_leftover_bytes.len(),
        column_map.num_ranks()
    );
    Ok(cuteafd_core::remote_arena::plan_spark_remote_arenas(
        per_rank_leftover_bytes,
        kv_quota_bytes,
        column_map,
        base_page_bytes,
    )?)
}

/// Resolves `ENGRAM_PLACEMENT=auto|local|spark` against a HostCache-first [`SparkRemoteArenaPlan`]
/// and optional two-phase cluster commit decision for `remote-arena/engram` (Decision #163 A2).
///
/// Precedence of `unavailable_reason`:
/// - When `spark_plan.engram` is `SparkEngramPlan::Granted` (Spark RAM capacity fits after
///   HostCache), `unavailable_reason` is forwarded to [`resolve_engram_placement`] and used when
///   `engram_commit` is `None`.
/// - When `spark_plan.engram` is `SparkEngramPlan::Insufficient`,
///   `spark_plan.engram_unavailable_reason()` always takes precedence (ignoring `unavailable_reason`
///   and any stale `engram_commit`) so the HostCache-shortfall diagnosis is always surfaced:
///   - HostCache retains its full grant in `spark_plan.kv`.
///   - `ENGRAM_PLACEMENT=auto` falls back cleanly to `local` with the HostCache-shortfall reason.
///   - `ENGRAM_PLACEMENT=spark` refuses startup fail-closed with a clear error naming the short rank
///     and remaining bytes after HostCache.
pub fn resolve_engram_placement_for_spark_plan(
    requested: cuteafd_core::remote_arena::EngramPlacementMode,
    engram_warm: bool,
    mapped: &crate::formats::mapped_preload::MappedPlacement,
    spark_plan: &cuteafd_core::remote_arena::SparkRemoteArenaPlan,
    engram_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> anyhow::Result<cuteafd_core::remote_arena::EngramPlacementDecision> {
    let spark_ranks = spark_plan.per_rank_remaining_bytes.len();
    match &spark_plan.engram {
        cuteafd_core::remote_arena::SparkEngramPlan::Granted { .. } => resolve_engram_placement(
            requested,
            engram_warm,
            mapped,
            spark_ranks,
            engram_commit,
            unavailable_reason,
        ),
        cuteafd_core::remote_arena::SparkEngramPlan::Insufficient { .. } => {
            let reason = spark_plan.engram_unavailable_reason();
            // Never admit Engram on Spark when remaining RAM after HostCache is insufficient,
            // even if a caller passes a stale commit decision.
            resolve_engram_placement(
                requested,
                engram_warm,
                mapped,
                spark_ranks,
                None,
                reason.as_deref(),
            )
        }
    }
}

/// Resolves `ENGRAM_PLACEMENT=auto|local|spark` according to RFC #425 R2 §§ 2 & 5:
/// - `local` always stays local.
/// - `spark` refuses `ENGRAM_WARM=on`, requires `spark_ranks > 0`, and requires every Spark rank to
///   commit (`RemoteArenaDecision::Commit`), failing closed otherwise.
/// - `auto` resolves to `local` whenever `HostFacts::mapped_placement` preloads all Engram bytes
///   (preserving existing V4.1 behavior unchanged!), and resolves to `spark` ONLY when Engram bytes
///   remain un-preloaded locally AND every Spark rank commits; otherwise `local` with one clear
///   reason string.
pub fn resolve_engram_placement(
    requested: cuteafd_core::remote_arena::EngramPlacementMode,
    engram_warm: bool,
    mapped: &crate::formats::mapped_preload::MappedPlacement,
    spark_ranks: usize,
    spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> anyhow::Result<cuteafd_core::remote_arena::EngramPlacementDecision> {
    use cuteafd_core::remote_arena::{
        EngramPlacementDecision, EngramPlacementMode, RemoteArenaDecision, ResolvedEngramPlacement,
    };
    let decision = match requested {
        EngramPlacementMode::Local => EngramPlacementDecision {
            requested,
            resolved: ResolvedEngramPlacement::Local,
            reason: "explicit ENGRAM_PLACEMENT=local".into(),
        },
        EngramPlacementMode::Spark => {
            anyhow::ensure!(
                !engram_warm,
                "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
            );
            anyhow::ensure!(
                spark_ranks > 0,
                "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
            );
            match spark_commit {
                Some(RemoteArenaDecision::Commit) => EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Spark,
                    reason: format!(
                        "explicit ENGRAM_PLACEMENT=spark committed across all {spark_ranks} Spark ranks"
                    ),
                },
                Some(RemoteArenaDecision::Abort {
                    failed_ranks,
                    missing_ranks,
                    duplicate_ranks,
                    mismatched_ranks,
                }) => {
                    anyhow::bail!(
                        "ENGRAM_PLACEMENT=spark refused: two-phase Spark arena admission aborted (failed={}, missing={:?}, duplicate={:?}, mismatched={:?})",
                        failed_ranks.len(),
                        missing_ranks,
                        duplicate_ranks,
                        mismatched_ranks
                    );
                }
                None => {
                    anyhow::bail!(
                        "ENGRAM_PLACEMENT=spark refused: {}",
                        unavailable_reason.unwrap_or("Spark RemoteArena Engram grant unavailable")
                    );
                }
            }
        }
        EngramPlacementMode::Auto => {
            if mapped.tables_preloaded() {
                EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Local,
                    reason: "all Engram table bytes preloaded in coordinator host RAM".into(),
                }
            } else if engram_warm {
                EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Local,
                    reason: "ENGRAM_WARM=on requests local page-cache warming".into(),
                }
            } else if spark_ranks == 0 {
                EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Local,
                    reason: "no Spark ranks available".into(),
                }
            } else {
                match spark_commit {
                    Some(RemoteArenaDecision::Commit) => EngramPlacementDecision {
                        requested,
                        resolved: ResolvedEngramPlacement::Spark,
                        reason: format!(
                            "local preload left Engram bytes un-preloaded and all {spark_ranks} Spark ranks committed"
                        ),
                    },
                    Some(RemoteArenaDecision::Abort {
                        failed_ranks,
                        missing_ranks,
                        ..
                    }) => EngramPlacementDecision {
                        requested,
                        resolved: ResolvedEngramPlacement::Local,
                        reason: format!(
                            "Spark RemoteArena Engram two-phase admission aborted (failed={}, missing={:?}); staying local",
                            failed_ranks.len(),
                            missing_ranks
                        ),
                    },
                    None => EngramPlacementDecision {
                        requested,
                        resolved: ResolvedEngramPlacement::Local,
                        reason: unavailable_reason
                            .unwrap_or("Spark RemoteArena Engram grant not committed; staying local")
                            .into(),
                    },
                }
            }
        }
    };
    tracing::info!(
        requested = %decision.requested,
        resolved = %decision.resolved,
        reason = %decision.reason,
        spark_ranks,
        tables_preloaded = mapped.tables_preloaded(),
        "V4.1 Engram placement resolved"
    );
    Ok(decision)
}

/// Exact `(rtx_ranks, spark_ranks)` topologies promoted for default `ENGRAM_PLACEMENT=auto`
/// Spark RemoteArena offload (Item #570 PR 2, RFC `#425` G1–G6, Reviews `#1714` & `#1715`).
///
/// Only exact cells with sealed G1–G6 qualification receipts are promoted under `auto`:
/// - Cell 1: `1x RTX + 4x Spark`, FP8 / StridedPLE (`264 B/row`, non-NVFP4, non-EXL3).
///
/// All unqualified topologies (`2x RTX + 4x Spark`, `1x/2x RTX + 6x Spark`, `3x Spark`,
/// `0x Spark`) and encodings (`NVFP4`, `EXL3`) stay `Local` under `ENGRAM_PLACEMENT=auto`
/// with an explicit typed reason until separately hardware-qualified.
pub const QUALIFIED_AUTO_ENGRAM_TOPOLOGIES: &[(usize, usize)] = &[(1, 4)];

/// Single shared candidate-eligibility decision for `ENGRAM_PLACEMENT=auto|local|spark`,
/// called verbatim by BOTH offline `cuteafd plan` (`plan/layout/v41.rs`) and live daemon
/// startup admission (`v41_native_serve/admission.rs`) so planner and server never diverge
/// (Item #570 PR 2, Reviews `#1714 (4)-(5)` & `#1715`).
pub fn evaluate_spark_engram_candidate(
    mode: cuteafd_core::remote_arena::EngramPlacementMode,
    engram_row_bytes: usize,
    catalog_nvfp4: bool,
    catalog_exl3: bool,
    rtx_ranks: usize,
    spark_ranks: usize,
) -> (
    Option<cuteafd_core::remote_arena::RemoteArenaDecision>,
    Option<String>,
) {
    use cuteafd_core::remote_arena::{
        EngramPlacementMode, RemoteArenaDecision, ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
    };
    match mode {
        EngramPlacementMode::Local => (None, None),
        EngramPlacementMode::Spark => (Some(RemoteArenaDecision::Commit), None),
        EngramPlacementMode::Auto => {
            if spark_ranks == 0 {
                return (None, None);
            }
            if catalog_nvfp4 || engram_row_bytes == ENGRAM_NVFP4_ROW_BYTES {
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: NVFP4 checkpoint ({engram_row_bytes} B/row Engram) is not yet hardware-qualified"
                    )),
                );
            }
            if catalog_exl3 {
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: EXL3 checkpoint ({engram_row_bytes} B/row Engram) is not yet hardware-qualified"
                    )),
                );
            }
            if engram_row_bytes != ENGRAM_FP8_ROW_BYTES {
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: unqualified Engram encoding ({engram_row_bytes} B/row) is not yet hardware-qualified"
                    )),
                );
            }
            if !QUALIFIED_AUTO_ENGRAM_TOPOLOGIES.contains(&(rtx_ranks, spark_ranks)) {
                let qualified = QUALIFIED_AUTO_ENGRAM_TOPOLOGIES
                    .iter()
                    .map(|(rtx, sparks)| format!("{rtx}xRTX+{sparks}xSpark"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: {rtx_ranks}xRTX+{spark_ranks}xSpark topology is not yet hardware-qualified (qualified topologies: {qualified})"
                    )),
                );
            }
            (Some(RemoteArenaDecision::Commit), None)
        }
    }
}

/// Typed refusal when explicit `ENGRAM_PLACEMENT=spark` is combined with a nonzero
/// `MAPPED_SCALE_PRELOAD_GIB` cap (Item #570 / `#1712 I5`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "ENGRAM_PLACEMENT=spark cannot be combined with nonzero MAPPED_SCALE_PRELOAD_GIB \
     (requested {preload_cap_bytes} bytes); set MAPPED_SCALE_PRELOAD_GIB=0"
)]
pub struct SparkEngramPreloadConflict {
    pub preload_cap_bytes: u64,
}

/// Exact per-rank Spark vision tower footprint (`vision_layout_from_headers(headers)?.bytes() +
/// vision_scratch_bytes() + V41_SPARK_CUDA_OVERHEAD_BYTES`), shared between daemon startup
/// admission and offline `cuteafd plan`.
pub fn v41_spark_vision_bytes_from_headers<'a>(
    headers: impl IntoIterator<Item = &'a crate::SafetensorsTensorMetadata>,
) -> anyhow::Result<u64> {
    let layout = super::weight_layout::vision_layout_from_headers(headers)?;
    let weights = u64::try_from(layout.bytes())
        .map_err(|_| anyhow::anyhow!("V4.1 Spark vision arena bytes overflow"))?;
    weights
        .checked_add(super::resident::vision_scratch_bytes())
        .and_then(|n| n.checked_add(crate::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES))
        .ok_or_else(|| anyhow::anyhow!("V4.1 Spark vision footprint overflow"))
}

/// Maps comma-separated `vision_peers` endpoints onto physical expert Spark ranks in
/// `expert_peers` by normalized host/IP identity (`spark_memory::normalize_host_identity`).
///
/// An idle non-expert vision Spark outside `expert_peers` matches no rank and charges `0` on
/// expert ranks. Duplicate endpoints referring to the same physical host count once per rank.
pub fn map_vision_peers_to_spark_ranks(
    expert_peers: &[String],
    vision_peers: Option<&str>,
) -> anyhow::Result<Vec<usize>> {
    use anyhow::ensure;
    let Some(raw) = vision_peers else {
        return Ok(Vec::new());
    };
    let mut vision_hosts = std::collections::BTreeSet::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        ensure!(!trimmed.is_empty(), "empty entry in --vision-peers {raw:?}");
        vision_hosts.insert(crate::serving_capacity::spark_memory::normalize_host_identity(trimmed)?);
    }
    let mut ranks = Vec::new();
    for (rank, peer) in expert_peers.iter().enumerate() {
        let host = crate::serving_capacity::spark_memory::normalize_host_identity(peer)?;
        if vision_hosts.contains(&host) {
            ranks.push(rank);
        }
    }
    Ok(ranks)
}

/// Exact per-rank Spark I/O ring bytes for V4.1 (`decode_lanes` decode links at
/// `decode_rows.min(prefill_rows)` + 1 prefill link at `prefill_rows`), shared between offline
/// `cuteafd plan` and daemon startup admission.
pub fn v41_spark_io_bytes(
    catalog: &crate::OfficialV41Catalog,
    prefill_rows: u32,
    decode_lanes: u8,
    decode_rows: u32,
    rings: cuteafd_core::SparkRings,
) -> anyhow::Result<u64> {
    use anyhow::Context;
    let geometry = catalog.routed_experts().geometry()?;
    let ingress = if catalog.nvfp4().is_some() {
        cuteafd_core::SparkIngress::Bf16
    } else {
        cuteafd_core::SparkIngress::Fp8K32
    };
    let decode_link = cuteafd_core::SparkEndpoint {
        ring_depth: None,
        capacity: decode_rows.min(prefill_rows),
        ingress,
        partial_reply_bytes: None,
    };
    let prefill_link = cuteafd_core::SparkEndpoint {
        ring_depth: None,
        capacity: prefill_rows,
        ingress,
        partial_reply_bytes: None,
    };
    let decode_bytes = decode_link
        .ring_bytes(geometry, rings)
        .context("V4.1 Spark decode endpoint ring bytes")? as u64;
    let prefill_bytes = prefill_link
        .ring_bytes(geometry, rings)
        .context("V4.1 Spark prefill endpoint ring bytes")? as u64;
    decode_bytes
        .checked_mul(u64::from(decode_lanes))
        .and_then(|n| n.checked_add(prefill_bytes))
        .context("V4.1 Spark I/O ring bytes overflow")
}

/// Computes per-rank leftover Spark RAM available for RemoteArena admission
/// (`remote-arena/kv` FIRST when `HOST_CACHE_PLACEMENT=spark`, `remote-arena/engram` SECOND)
/// from idle pre-vision `(MemAvailable, carveout)` capacity parts:
///
/// `leftover_r = available_r - max(0, resident_r - carveout_r) - runtime_reserve_r - SPARK_RESERVE - io_r - vision_r`
///
/// - `carveout_credit_r = min(resident_r, carveout_r)`: GB10 display carveout backs ONLY routed
///   expert arenas, so empty selections (`resident_r == 0`) or partial residency
///   (`resident_r < carveout_r`) never inflate `ThpHostArena`-usable `MemAvailable`.
/// - Under explicit `SPARK_MEMORY_CAP` or `--spark-carveout off`, callers supply `carveout_r = 0`
///   so explicit caps are never double-credited.
/// - `vision_per_rank_bytes` deducts the exact Spark vision tower footprint on hosting ranks
///   (`0` on non-vision ranks; empty slice means zero vision deduction on every rank).
pub fn v41_spark_leftover_bytes(
    catalog: &crate::OfficialV41Catalog,
    spark_capacity_parts: &[(u64, u64)],
    spark_layers: &[usize],
    prefill_lanes: u64,
    io_per_rank_bytes: u64,
    vision_per_rank_bytes: &[u64],
) -> anyhow::Result<Vec<u64>> {
    use anyhow::{Context, ensure};
    let world = spark_capacity_parts.len();
    if world == 0 {
        ensure!(
            vision_per_rank_bytes.is_empty(),
            "Spark vision deductions ({}) supplied for 0 Spark ranks",
            vision_per_rank_bytes.len()
        );
        return Ok(Vec::new());
    }
    ensure!(
        vision_per_rank_bytes.is_empty() || vision_per_rank_bytes.len() == world,
        "Spark vision deduction length {} differs from Spark world {world}",
        vision_per_rank_bytes.len()
    );
    let shape = catalog.routed_experts();
    let spark_reserve = crate::placement::reserve::spark();
    let working = crate::placement::SparkWorkingSet {
        rtx_layers: Vec::new(),
        spark_layers: spark_layers.to_vec(),
        spark_ranks: world,
        prefill_lanes,
    };
    let mut leftovers = Vec::with_capacity(world);
    for (rank, &(available_bytes, carveout_bytes)) in spark_capacity_parts.iter().enumerate() {
        let resident_bytes = if spark_layers.is_empty() {
            0
        } else {
            let layout = if catalog.exl3().is_some() {
                crate::placement::SparkResidentLayout::Exl3 { world, rank }
            } else if catalog.nvfp4().is_some() {
                let width = shape.intermediate.div_ceil(world).div_ceil(128) * 128;
                crate::placement::SparkResidentLayout::Nvfp4 {
                    world,
                    rank,
                    stored_width: width,
                }
            } else {
                crate::placement::SparkResidentLayout::Native { world, rank }
            };
            crate::placement::SparkAssignment::resident_from_catalog(
                catalog, &working, rank, layout,
            )
            .with_context(|| format!("V4.1 Spark rank {rank} routed expert residency"))?
            .resident_bytes
        };
        let carveout_credit = resident_bytes.min(carveout_bytes);
        let resident_from_available = resident_bytes - carveout_credit;
        let runtime_reserve = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(resident_bytes)
            .context("V4.1 Spark runtime reserve overflow")?;
        let vision_bytes = vision_per_rank_bytes.get(rank).copied().unwrap_or(0);
        let used_from_available = resident_from_available
            .saturating_add(runtime_reserve)
            .saturating_add(spark_reserve)
            .saturating_add(io_per_rank_bytes)
            .saturating_add(vision_bytes);
        leftovers.push(available_bytes.saturating_sub(used_from_available));
    }
    Ok(leftovers)
}

/// Extracts the packed Engram `[weight|scale]` row width in bytes (`264` FP8 or `144` NVFP4)
/// from V4.1 checkpoint tensor headers.
pub fn engram_row_bytes_from_headers(
    headers: &[&crate::SafetensorsTensorMetadata],
) -> anyhow::Result<usize> {
    use anyhow::{Context, ensure};
    let table_headers = headers
        .iter()
        .copied()
        .filter(|h| h.name.contains(".engram.embed.") && h.shape.len() == 2)
        .collect::<Vec<_>>();
    let first = table_headers
        .first()
        .context("V4.1 host contract requires Engram headers")?;
    let stem = first.name.split_once(".engram.embed.").unwrap().0;
    let row_bytes = if first.name.contains(".engram.embed.strided_") {
        first.shape[1]
    } else {
        table_headers
            .iter()
            .filter(|h| h.name.starts_with(&format!("{stem}.engram.embed.")))
            .map(|h| h.shape[1])
            .sum::<usize>()
    };
    ensure!(row_bytes > 0, "V4.1 Engram row width is zero");
    Ok(row_bytes)
}

impl HostFacts {
    pub fn mapped_placement(headers: &[&crate::SafetensorsTensorMetadata],
        shape: crate::EngramStagingShape, host_budget: u64, preload_cap: u64)
        -> anyhow::Result<crate::formats::mapped_preload::MappedPlacement> {
        let row_bytes = engram_row_bytes_from_headers(headers)?;
        let table_headers = headers.iter().copied().filter(|h| h.name.contains(".engram.embed.")
            && h.shape.len() == 2).collect::<Vec<_>>();
        let scales = table_headers.iter().filter(|h| h.name.ends_with(".scale")).count();
        let scale_bytes = table_headers.iter().filter(|h| h.name.ends_with(".scale")).map(|h| h.byte_length).sum();
        let table_bytes = table_headers.iter().map(|h| h.byte_length).sum();
        Ok(crate::formats::mapped_preload::MappedPlacement::resolve(table_headers.len(), scales,
            scale_bytes, preload_cap, shape.preload_budget(host_budget, row_bytes))
            .admit_tables(table_bytes))
    }

    pub fn prepare(config: &serde_json::Value, headers: &[&crate::SafetensorsTensorMetadata],
        prefill: PrefillShape, decode_lanes: u8, gpus: usize, sparks: usize, context: u64, concurrency: u64,
        draft: bool, prefix: Option<u64>, prefix_enabled: bool, chunk: u64,
        host: (u64, u64), preload_cap: u64, preload_budget: Option<u64>) -> anyhow::Result<Self> {
        Self::prepare_with_engram_placement(
            config,
            headers,
            prefill,
            decode_lanes,
            gpus,
            sparks,
            context,
            concurrency,
            draft,
            prefix,
            prefix_enabled,
            chunk,
            host,
            preload_cap,
            preload_budget,
            cuteafd_core::remote_arena::EngramPlacementMode::Auto,
            false,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_engram_placement(config: &serde_json::Value, headers: &[&crate::SafetensorsTensorMetadata],
        prefill: PrefillShape, decode_lanes: u8, gpus: usize, sparks: usize, context: u64, concurrency: u64,
        draft: bool, prefix: Option<u64>, prefix_enabled: bool, chunk: u64,
        host: (u64, u64), preload_cap: u64, preload_budget: Option<u64>,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
        engram_warm: bool,
        spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
        unavailable_reason: Option<&str>) -> anyhow::Result<Self> {
        Self::prepare_with_spark_plan(
            config,
            headers,
            prefill,
            decode_lanes,
            gpus,
            sparks,
            context,
            concurrency,
            draft,
            prefix,
            prefix_enabled,
            chunk,
            host,
            preload_cap,
            preload_budget,
            cuteafd_core::remote_arena::HostCachePlacementMode::Auto,
            engram_placement,
            engram_warm,
            None,
            spark_commit,
            unavailable_reason,
        )
    }

    /// Prepares V4.1 host facts jointly with Spark RemoteArena admission.
    ///
    /// - When `host_cache_placement` resolves to `spark`, `remote-arena/kv` is reserved FIRST from
    ///   Spark leftover RAM up to bounded `HOST_CACHE_BYTES` and `remote-arena/engram` SECOND
    ///   all-or-nothing from remaining Spark RAM (Decision #163 A2), while coordinator host RAM
    ///   charges `0` for local HostCache (`prefix_bytes = 0`, zero double-charge).
    /// - When `host_cache_placement` resolves to `local` (including `auto -> local`), `0` bytes are
    ///   deducted for `remote-arena/kv` on Sparks so 100% of Spark leftover RAM remains available
    ///   for `remote-arena/engram`, while coordinator host RAM retains the full local HostCache
    ///   quota (`prefix_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_spark_plan(
        config: &serde_json::Value,
        headers: &[&crate::SafetensorsTensorMetadata],
        prefill: PrefillShape,
        decode_lanes: u8,
        gpus: usize,
        sparks: usize,
        context: u64,
        concurrency: u64,
        draft: bool,
        prefix: Option<u64>,
        prefix_enabled: bool,
        chunk: u64,
        host: (u64, u64),
        preload_cap: u64,
        preload_budget: Option<u64>,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
        engram_warm: bool,
        spark_leftover_bytes: Option<&[u64]>,
        spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
        unavailable_reason: Option<&str>,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, ResolvedEngramPlacement,
            ResolvedHostCachePlacement, REMOTE_ARENA_DMABUF_ALIGN,
        };
        let host_cache_target = resolve_v41_host_cache_target(host_cache_placement);
        anyhow::ensure!(
            host_cache_target != ResolvedHostCachePlacement::Spark
                || (sparks > 0 && spark_leftover_bytes.is_some_and(|l| !l.is_empty())),
            "HOST_CACHE_PLACEMENT=spark requires a Spark RemoteArena plan across live Spark peers"
        );
        let shape = crate::EngramStagingShape::new(prefill.rows as usize, prefill.waves as usize, decode_lanes)?;
        let row_bytes = engram_row_bytes_from_headers(headers)?;
        if engram_placement == EngramPlacementMode::Spark && preload_cap > 0 {
            return Err(SparkEngramPreloadConflict {
                preload_cap_bytes: preload_cap,
            }
            .into());
        }
        let mut mapped = Self::mapped_placement(
            headers,
            shape,
            preload_budget.unwrap_or_else(|| host.1.saturating_sub(host.0 / 10)),
            preload_cap,
        )?;
        let resolved_prefix_bytes = resolve_v41_host_cache_quota(
            config,
            gpus,
            draft,
            prefix,
            prefix_enabled,
            context,
            concurrency,
            host.0,
            chunk,
        )?;
        let (prefix_bytes, spark_kv_quota_bytes) = match host_cache_target {
            ResolvedHostCachePlacement::Local => (resolved_prefix_bytes, 0),
            ResolvedHostCachePlacement::Spark => (0, resolved_prefix_bytes),
        };
        let (spark_remote_arena_plan, engram_decision) = match spark_leftover_bytes {
            Some(leftovers) if !leftovers.is_empty() => {
                anyhow::ensure!(
                    leftovers.len() == sparks,
                    "Spark leftover rank count {} differs from spark_ranks {sparks}",
                    leftovers.len()
                );
                let column_map = EngramColumnMap::for_v41(row_bytes, sparks)?;
                let plan = plan_spark_remote_arenas(
                    leftovers,
                    spark_kv_quota_bytes,
                    &column_map,
                    REMOTE_ARENA_DMABUF_ALIGN as u64,
                )?;
                let decision = resolve_engram_placement_for_spark_plan(
                    engram_placement,
                    engram_warm,
                    &mapped,
                    &plan,
                    spark_commit,
                    unavailable_reason,
                )?;
                (Some(plan), decision)
            }
            _ => {
                let decision = resolve_engram_placement(
                    engram_placement,
                    engram_warm,
                    &mapped,
                    sparks,
                    spark_commit,
                    unavailable_reason,
                )?;
                (None, decision)
            }
        };
        let spark_engram_active = engram_decision.resolved == ResolvedEngramPlacement::Spark;
        if spark_engram_active {
            if engram_placement == EngramPlacementMode::Auto && mapped.preloaded_bytes > 0 {
                tracing::info!(
                    suppressed_preloaded_bytes = mapped.preloaded_bytes,
                    preload_cap_bytes = preload_cap,
                    "ENGRAM_PLACEMENT=auto selected Spark offload; suppressing coordinator local preload to 0"
                );
            }
            mapped.suppress_preload("suppressed by ENGRAM_PLACEMENT=spark");
        }
        let mut owners = Vec::new();
        let mut add = |name: &str, bytes: u64, pinned: bool, category| {
            if bytes > 0 { owners.push(Owner::host(category, name, bytes)
                .at(if pinned { Location::PINNED } else { Location::HOST })); }
        };
        add("v41/engram-prefill", shape.host_resident_bytes() as u64, true, Category::Staging);
        add("v41/engram-decode", shape.decode_host_resident_bytes() as u64, true, Category::Staging);
        add("v41/engram-prefill-worker", shape.host_workspace_bytes() as u64, false, Category::Workspace);
        add("v41/engram-decode-worker", shape.decode_host_workspace_bytes() as u64, false, Category::Workspace);
        if spark_engram_active {
            // RFC #425 R2 §2 & I6: Spark Remote Engram charges pinned THP RowCache (data + metadata)
            // plus per-lane registered Uncached scratch (17.4 MB FP8 per layer).
            let [prefill_share, decode_share] = shape.cache_shares();
            let cache_bytes = shape.spark_cache_bytes(row_bytes, prefill_share + decode_share)?;
            add(
                cuteafd_core::remote_arena::OWNER_V41_ENGRAM_ROW_CACHE,
                cache_bytes as u64,
                true,
                Category::Workspace,
            );
            add(
                cuteafd_core::remote_arena::OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
                shape.total_uncached_scratch_bytes(row_bytes) as u64,
                true,
                Category::Staging,
            );
        } else {
            add(
                cuteafd_core::remote_arena::OWNER_V41_ENGRAM_ROW_CACHE,
                shape.cache_bytes(row_bytes) as u64,
                false,
                Category::Workspace,
            );
        }
        add("mapped-tables/preloaded (coordinator local)", mapped.preloaded_bytes, false, Category::Tables);
        add("workspace/table-read-reactor", crate::formats::mapped_table::table_reactor_workspace_bytes(mapped.mapped) as u64,
            false, Category::Workspace);
        add("host prefix cache", prefix_bytes / chunk.max(1) * chunk, true, Category::Prefix);
        let rows = prefill.rows * prefill.waves;
        let vocab = config.get("text_config").unwrap_or(config)["vocab_size"].as_u64().context("missing V4.1 vocab")?;
        add("scoring/full-logits", cuteafd_core::memory_layout::host_logits_bytes(rows.max(256), rows, vocab)
            .context("host logits overflow")?, false, Category::Workspace);
        // Estimated upper bounds from the live wire/row metadata allocators, not a measured census.
        let mut estimates = Vec::new();
        let mut estimate = |name: &str, bytes: u64, pinned: bool| {
            estimates.push(Opaque { location: if pinned { Location::PINNED } else { Location::HOST }, bytes,
                basis: Basis::Estimated, lifetime: Lifetime::RESIDENT, source: format!("{name} (estimated allocator upper bound)") });
        };
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        if sparks > 0 {
            let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
            let mut ring_bytes = 0;
            for capacity in [prefill.rows.min(256), prefill.rows.min(256), prefill.rows] {
                let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: capacity as u32,
                    ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None };
                ring_bytes += endpoint.ring_bytes(geometry, rings).context("host transport overflow")? as u64 * sparks as u64;
            }
            add("transport/rdma-rings", ring_bytes, true, Category::Transport);
            let request = geometry.compact_wire_bytes(prefill.rows as u32, false).context("host egress overflow")?.0 as u64;
            add("transport/egress", request * (prefill.waves + 2), true, Category::Transport);
            estimate("spark-intake", rows * 5120 * 4 * sparks as u64 * 3, true);
        }
        estimate("workspace/router", (prefill.rows + 64) * (5120 * 2 + 8 * 8), false);
        estimate("staging/tables-and-sync", (prefill.rows + 64) * 5120 * 8 + (2 << 20), true);
        Ok(Self {
            engram_shape: shape,
            engram_row_bytes: row_bytes,
            owners,
            estimates,
            prefix_bytes,
            mapped,
            engram_placement,
            engram_decision,
            spark_engram_active,
            spark_remote_arena_plan,
        })
    }
}

/// Projects the admitted shared host budget directly from a [`ResolvedPlan`].
pub fn host_ledger_from_solved(
    solved: &ResolvedPlan,
    quota: u64,
) -> Result<cuteafd_core::memory_layout::HostLayout, Refusal> {
    use cuteafd_core::memory_layout::{HostLayout, Item, ItemLifetime};
    let budget = solved
        .budgets
        .iter()
        .find(|b| b.locations.contains(&Location::HOST))
        .ok_or_else(|| invalid("missing host budget"))?;
    let available = budget.available()?;
    let peak = solved
        .phases
        .iter()
        .filter(|p| p.budget == budget.id)
        .map(|p| p.owned + p.opaque)
        .max()
        .unwrap_or(0);
    let mut items = solved.items(Location::HOST)?;
    items.extend(solved.items(Location::PINNED)?);
    items.retain(|item| item.group != "host prefix cache");
    let ready = items.iter().map(|i| i.bytes).sum::<u64>() + quota;
    if peak > ready {
        items.push(
            Item::new(
                Category::Staging,
                "load phase above retained host owners",
                "",
                peak - ready,
                Basis::Exact,
            )
            .with_lifetime(ItemLifetime::ReadyResident),
        );
    }
    Ok(HostLayout {
        total_bytes: budget.physical_bytes,
        available_bytes: available,
        reserve_bytes: budget.headroom,
        host_budget_bytes: quota,
        resident_bytes: peak.saturating_sub(quota),
        deferred_bytes: 0,
        headroom_bytes: available.saturating_sub(peak),
        shortfall_bytes: peak.saturating_sub(available),
        items,
    })
}

/// Re-emits the V4.1 mapped-only local host owner plan and `HostLayout` (`host_ledger`) after a
/// confirmed recoverable pre-ready `ENGRAM_PLACEMENT=auto` Spark refusal at fixed accepted
/// GPU/expert/KV grants (RFC #425 R2, Item #570 `#1712 I2` & `#1713 I1`).
///
/// - Keeps `host.mapped.preloaded_bytes == 0` (mapped-only; never restores uncharged 5.72/11.44 GiB
///   scale preload after `adopt_measured_pool` fixed grants) and records `decline_reason` in
///   `host.mapped.reason`.
/// - Sets `host.spark_engram_active = false` and updates `host.engram_decision` to `Local`.
/// - Drops pinned `v41/engram-uncached-scratch`, replaces pinned THP `v41/engram-row-cache`
///   (`spark_cache_bytes`) with unpinned local `v41/engram-row-cache` (`cache_bytes <=
///   spark_cache_bytes`), removes their `Sm120Portable` driver page-table entries, re-evaluates
///   `solved.phases`, and returns the updated `HostLayout` (`other_bytes == 0`, GPU/expert/KV
///   grants unchanged).
pub fn apply_engram_auto_local_fallback(
    host: &mut HostFacts,
    solved: &mut ResolvedPlan,
    decline_reason: &str,
) -> anyhow::Result<cuteafd_core::memory_layout::HostLayout> {
    use anyhow::ensure;
    use cuteafd_core::remote_arena::{
        EngramPlacementDecision, EngramPlacementMode, ResolvedEngramPlacement,
        OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
    };

    ensure!(
        host.engram_placement == EngramPlacementMode::Auto,
        "live Engram local fallback is allowed only under ENGRAM_PLACEMENT=auto (got {})",
        host.engram_placement
    );
    ensure!(
        host.spark_engram_active
            && host.engram_decision.resolved == ResolvedEngramPlacement::Spark,
        "live Engram local fallback invoked when Spark Engram was not active"
    );

    let [prefill_share, decode_share] = host.engram_shape.cache_shares();
    let spark_cache_bytes = host
        .engram_shape
        .spark_cache_bytes(host.engram_row_bytes, prefill_share + decode_share)?
        as u64;
    let local_cache_bytes = host.engram_shape.cache_bytes(host.engram_row_bytes) as u64;
    ensure!(
        local_cache_bytes <= spark_cache_bytes,
        "local RowCache bytes ({local_cache_bytes}) exceed Spark THP RowCache bytes ({spark_cache_bytes})"
    );

    let mapped_reason = format!(
        "mapped-only local fallback after ENGRAM_PLACEMENT=auto Spark refusal: {decline_reason}"
    );
    host.mapped.suppress_preload(&mapped_reason);
    ensure!(
        host.mapped.preloaded == 0 && host.mapped.preloaded_bytes == 0,
        "live ENGRAM_PLACEMENT=auto fallback must remain mapped-only (preloaded_bytes=0)"
    );
    host.spark_engram_active = false;
    host.engram_decision = EngramPlacementDecision {
        requested: EngramPlacementMode::Auto,
        resolved: ResolvedEngramPlacement::Local,
        reason: format!(
            "ENGRAM_PLACEMENT=auto fell back to mapped-only local after Spark refusal: {decline_reason}"
        ),
    };

    // Update `host.owners`: drop pinned `v41/engram-uncached-scratch` and convert pinned THP
    // `v41/engram-row-cache` to unpinned local `v41/engram-row-cache`.
    let owners_before = host.owners.len();
    host.owners
        .retain(|owner| owner.group != OWNER_V41_ENGRAM_UNCACHED_SCRATCH);
    ensure!(
        host.owners.len() < owners_before,
        "Spark Engram host owners missing {OWNER_V41_ENGRAM_UNCACHED_SCRATCH}"
    );
    let mut updated_owner = false;
    for owner in &mut host.owners {
        if owner.group == OWNER_V41_ENGRAM_ROW_CACHE {
            ensure!(
                owner.location == Location::PINNED && owner.bytes == spark_cache_bytes,
                "Spark Engram {OWNER_V41_ENGRAM_ROW_CACHE} owner mismatch: {:?} {} B (expected PINNED {} B)",
                owner.location,
                owner.bytes,
                spark_cache_bytes
            );
            owner.location = Location::HOST;
            owner.bytes = local_cache_bytes;
            updated_owner = true;
        }
    }
    ensure!(
        updated_owner,
        "Spark Engram host owners missing {OWNER_V41_ENGRAM_ROW_CACHE}"
    );

    // Update `solved.facts.allocations` and drop the removed/unpinned `Sm120Portable` driver
    // page-table backings in lockstep, keeping every GPU/expert/KV/prefix grant untouched.
    let mut removed_pinned_ids: Vec<String> = Vec::new();
    let mut removed_scratch = false;
    let mut updated_cache = false;
    solved.facts.allocations.retain_mut(|alloc| {
        if alloc.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH && alloc.location == Location::PINNED {
            removed_pinned_ids.push(alloc.id.clone());
            removed_scratch = true;
            return false;
        }
        if alloc.group == OWNER_V41_ENGRAM_ROW_CACHE && alloc.location == Location::PINNED {
            removed_pinned_ids.push(alloc.id.clone());
            alloc.location = Location::HOST;
            alloc.bytes = local_cache_bytes;
            alloc.shape = vec![local_cache_bytes];
            updated_cache = true;
        }
        true
    });
    ensure!(
        removed_scratch && updated_cache,
        "solved V4.1 facts missing Spark Engram host owners (scratch={removed_scratch}, cache={updated_cache})"
    );
    solved
        .facts
        .driver_page_tables
        .retain(|mapping| !removed_pinned_ids.iter().any(|id| id == &mapping.backing));
    for owner in &mut solved.facts.allocation_granularity {
        owner
            .backings
            .retain(|b| !removed_pinned_ids.iter().any(|id| id == &b.backing));
    }
    solved
        .facts
        .allocation_granularity
        .retain(|owner| !owner.backings.is_empty());

    solved.phases = evaluate(&solved.facts, &solved.budgets)?;
    Ok(host_ledger_from_solved(solved, host.prefix_bytes)?)
}

impl AdmittedV41 {
    /// A projection of the admitted shared host budget, never another admission.
    pub fn host_ledger(&self, quota: u64) -> Result<cuteafd_core::memory_layout::HostLayout, Refusal> {
        host_ledger_from_solved(&self.solved, quota)
    }
}

/// Physical capacity and the operator ceiling are independent inputs. The
/// offline baseline is a forecast: the recipe charges every owner itself.
pub fn production_budgets(
    cards: &[(u64, u64)],
    headroom: u64,
    host: Option<(u64, u64)>,
    host_headroom: u64,
    spark_bytes: &[u64],
) -> Result<Vec<Budget>, Refusal> {
    if !(1..=2).contains(&cards.len()) || cards.iter().any(|&(physical, logical)| logical > physical) {
        return Err(invalid("invalid production physical capacities"));
    }
    let forecast = || Baseline::Forecast {
        occupied: 0,
        source: "physical capacity; all V4.1 owners charged in the recipe".into(),
        assumed: false,
    };
    let mut budgets = cards
        .iter()
        .enumerate()
        .map(|(rank, &(physical, logical))| Budget {
            id: format!("rtx{rank}"),
            locations: vec![Location::coordinator(rank as u8)],
            physical_bytes: physical,
            logical_bytes: logical,
            baseline: forecast(),
            headroom,
        })
        .collect::<Vec<_>>();
    if let Some(host) = host {
        if host.1 > host.0 || host.0 == 0 {
            return Err(invalid("invalid host physical capacity"));
        }
        budgets.push(Budget {
            id: "coordinator host RAM".into(),
            locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: host.0,
            logical_bytes: host.0,
            baseline: Baseline::Sampled {
                free: host.1,
                phase: Phase::Load,
                source: "host MemAvailable normalized to external occupancy before whole-process recipe".into(),
            },
            headroom: host_headroom,
        });
    }
    budgets.extend(spark_bytes.iter().enumerate().map(|(rank, &bytes)| Budget {
        id: format!("spark{rank}"),
        locations: vec![Location {
            device: Device::Spark(rank as u8),
            domain: Domain::Managed,
        }],
        physical_bytes: bytes,
        logical_bytes: bytes,
        baseline: forecast(),
        headroom: 0,
    }));
    Ok(budgets)
}

/// Live admission: each card's measured free bytes witness the occupied part of
/// its physical capacity, and the operator ceiling stays a separate logical cap.
pub fn live_budgets(
    cards: &[(u64, u64, u64)],
    spark_bytes: &[u64],
) -> Result<Vec<Budget>, Refusal> {
    if !(1..=2).contains(&cards.len())
        || cards.iter().any(|&(total, ceiling, free)| total == 0 || ceiling > total || free > total)
    {
        return Err(invalid("invalid live memory samples"));
    }
    let mut budgets = cards
        .iter()
        .enumerate()
        .map(|(rank, &(total, ceiling, free))| Budget {
            id: format!("rtx{rank}"),
            locations: vec![Location::coordinator(rank as u8)],
            physical_bytes: total,
            logical_bytes: ceiling,
            baseline: Baseline::Sampled {
                free,
                phase: Phase::Load,
                source: "measured free bytes before the whole-process recipe".into(),
            },
            headroom: crate::placement::reserve::gpu("deepseek_v41"),
        })
        .collect::<Vec<_>>();
    budgets.extend(spark_bytes.iter().enumerate().map(|(rank, &bytes)| Budget {
        id: format!("spark{rank}"),
        locations: vec![Location {
            device: Device::Spark(rank as u8),
            domain: Domain::Managed,
        }],
        physical_bytes: bytes,
        logical_bytes: bytes,
        baseline: Baseline::Forecast {
            occupied: 0,
            source: "Spark physical capacity; native expert charges applied at placement".into(),
            assumed: false,
        },
        headroom: 0,
    }));
    Ok(budgets)
}

pub fn production_request(
    context: impl Into<crate::placement::planner::Context>,
    pool: Option<u64>,
    onboard: crate::placement::Onboard,
    prefill: PrefillShape,
    operation: Operation,
    resident_weight_limit: u64,
    spark_reply_formats: SparkReplyFormats,
) -> Request {
    Request {
        context: context.into(),
        pool: crate::placement::PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard {
            crate::placement::Onboard::Auto => Pin::Auto,
            crate::placement::Onboard::Layers(n) => Pin::Exact(n as u64),
        },
        prefill: Pin::Exact(prefill),
        operation,
        resident_weight_limit: Some(ResidentWeights(resident_weight_limit)),
        spark_reply_formats,
    }
}

/// Physical subrecipes prepared from headers and program tables. This builder
/// selects neither the pool nor an expert prefix; the shared planner does.
pub struct V41Recipe<'a> {
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub config: &'a serde_json::Value,
    pub context: u64,
    pub page_tokens: u64,
    pub maximum_pages: u64,
    /// The executor's fixed CED ownership, unchanged by this port.
    pub attention: Vec<LayerMode>,
    pub gpus: usize,
    pub spark_ranks: usize,
    pub prefill: PrefillShape,
    pub counts: Vec<usize>,
    /// Routed layers 0..40 in canonical order (the exact executor prefix).
    pub layers: Vec<usize>,
    pub arena_peak: Vec<[u64; 2]>,
    pub arena_resident: Vec<[u64; 2]>,
    pub encoders: Vec<crate::plan::encoder::EncoderPlacement>,
    /// The bundled tower's exact arena (`weight_layout::vision_layout_from_headers`),
    /// charged wherever an encoder option places it (Managed has no SM120 tail).
    pub vision_arena: Option<crate::serving_capacity::WeightArenaLayout>,
    pub media_cache_bytes: u64,
    pub concurrency: u64,
    pub tails: u64,
    pub replicated: bool,
    pub draft: Option<DraftInventory>,
    pub blas: Vec<serving::BlasOwners>,
    /// Every always-active physical owner except KV and the routed-expert arena.
    pub owners: Vec<Case<Vec<Component>>>,
    pub opaques: Vec<Opaque>,
}

impl V41Recipe<'_> {
    fn destination(&self) -> Vec<u8> {
        (0..self.gpus as u8).collect()
    }

    /// Mechanical executor output from the admitted decisions.
    pub fn execution(
        &self,
        solved: &ResolvedPlan,
    ) -> Result<(crate::placement::Placement, crate::placement::SparkWorkingSet), Refusal> {
        use crate::placement::{AttentionClass, ExpertHome, ExpertRange, LayerAssignment, Placement,
            PoolLimits, Tp2Range, plan_hops, residual_homes};
        let modes = &solved.decisions.attention;
        if !(1..=2).contains(&self.gpus)
            || *modes != self.attention
            || self.attention.len() != self.layers.len()
            || solved.decisions.onboard_layers.len() != self.gpus
            || solved.decisions.prefill != self.prefill
            || solved.decisions.lanes != 1
        {
            return Err(invalid("resolved execution differs from prepared geometry"));
        }
        let attention = if self.gpus == 1 {
            AttentionPlacement::Heads
        } else {
            AttentionPlacement::Layers
        };
        let mut local = Vec::new();
        let mut remote = Vec::new();
        let mut local_by_rank = vec![Vec::new(); self.gpus];
        let mut ranks = None;
        let mut assignments = Vec::with_capacity(modes.len());
        for (layer, &mode) in modes.iter().enumerate() {
            let experts = match solved.decisions.expert_homes.get(&layer) {
                None => return Err(invalid("resolved routed layer has no expert home")),
                Some(ExpertDestination::Coordinator { gpus }) => {
                    if *gpus != self.destination() {
                        return Err(invalid("resolved local home differs from prepared destination"));
                    }
                    let home = match gpus.as_slice() {
                        [0, 1] if self.gpus == 2 => ExpertHome::RtxTp2,
                        [gpu] if usize::from(*gpu) < self.gpus => ExpertHome::RtxWhole { gpu: *gpu },
                        _ => return Err(invalid("executor cannot bind resolved local expert home")),
                    };
                    for &gpu in gpus {
                        local_by_rank[usize::from(gpu)].push(layer);
                    }
                    local.push(layer);
                    home
                }
                Some(ExpertDestination::Sparks { ranks: selected }) => {
                    if selected.is_empty()
                        || selected.len() > 8
                        || selected
                            .iter()
                            .enumerate()
                            .any(|(rank, &value)| usize::from(value) != rank)
                    {
                        return Err(invalid(
                            "V4.1 requires a Spark rank prefix starting at logical rank 0",
                        ));
                    }
                    if selected.len() != self.spark_ranks
                        || ranks.as_ref().is_some_and(|ranks| ranks != selected)
                    {
                        return Err(invalid(
                            "resolved Spark layers do not share the prepared rank set",
                        ));
                    }
                    ranks = Some(selected.clone());
                    remote.push(layer);
                    ExpertHome::Spark
                }
            };
            assignments.push(LayerAssignment { mode, experts });
        }
        if solved
            .decisions
            .expert_homes
            .keys()
            .any(|&layer| layer >= modes.len())
            || local_by_rank != solved.decisions.onboard_layers
            || !self.counts.contains(&local.len())
        {
            return Err(invalid("resolved onboarding is not the declared ordered prefix"));
        }
        let count = local.len();
        let peak = self.arena_peak[count];
        let whole = local
            .iter()
            .any(|&layer| matches!(assignments[layer].experts, ExpertHome::RtxWhole { .. }));
        let tp2 = if count > 0 && !whole {
            Some(Tp2Range { first: 0, layers: count, peak_bytes: peak })
        } else {
            None
        };
        let ranges = (0..self.gpus)
            .map(|rank| {
                if tp2.is_some() || count == 0 {
                    ExpertRange { first: 0, layers: 0, peak_bytes: 0 }
                } else {
                    ExpertRange { first: 0, layers: count, peak_bytes: peak[rank] }
                }
            })
            .collect();
        let spec = super::execution_hops(self.gpus);
        let residual = residual_homes(modes, &spec).map_err(|error| invalid(&error.to_string()))?;
        let hops = if self.gpus == 2 {
            plan_hops(modes, &spec).map_err(|error| invalid(&error.to_string()))?
        } else {
            Vec::new()
        };
        let movables = match self.draft {
            Some(_) => vec![(
                MovableId::Drafter,
                u8::try_from(self.gpus - 1).map_err(|_| invalid("draft home"))?,
            )],
            None => Vec::new(),
        };
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            attention_by_kind: vec![(AttentionClass::Csa, attention)],
            peer_row_bytes: 0,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers: assignments,
            movables,
            expert_ranges: ranges,
            residual,
            hops,
            tp2,
            draft_experts: None,
            items: (0..self.gpus)
                .map(|rank| solved.items(Location::coordinator(rank as u8)))
                .collect::<Result<_, _>>()?,
        };
        super::super::DEEPSEEK_V41
            .check(&placement)
            .map_err(|error| invalid(&error.to_string()))?;
        let working = crate::placement::SparkWorkingSet {
            rtx_layers: local,
            spark_layers: remote,
            spark_ranks: ranks.map_or(0, |ranks| ranks.len()),
            prefill_lanes: solved.decisions.prefill.waves,
        };
        Ok((placement, working))
    }
}

pub struct ProductionInput<'a> {
    pub expert_usage: bool,
    pub config: &'a serde_json::Value,
    pub gpus: usize,
    /// Smallest pool the layout admits, in page tokens.
    pub context: u64,
    /// One shared policy prepared before describing owners.
    pub pool: crate::placement::PoolPolicy,
    pub prefill: PrefillShape,
    /// Concurrent sequences whose private source tables and tails are charged.
    pub concurrency: u64,
    pub retained_turns: u64,
    pub replicated: bool,
    pub spark_ranks: usize,
    /// Automatic admission keeps at least this many routed layers local.
    pub onboard_minimum: usize,
    pub onboard_counts: Option<Vec<usize>>,
    pub experts: Vec<ExpertCost>,
    pub workspace: u64,
    /// Every retained physical owner except KV and the routed-expert arena.
    pub owners: Vec<Owner>,
    /// Weight arenas (target ranks, serving vision tower). Each replaces the one
    /// `owners::arena_demand` owner naming its ID, which carries the same extent
    /// B, with the shared root, a logical-payload claim and the tail.
    pub weight_arenas: Vec<crate::serving_capacity::WeightArenaLayout>,
    /// Sequential load peaks in absolute bytes above the availability sample.
    /// Each is charged as the part above the owners already live at load, and
    /// the peaks never coexist.
    pub startup: Vec<Owner>,
    /// Post-ready reserves that are not allocator receipts.
    pub allowances: Vec<Opaque>,
    pub draft: Option<DraftInventory>,
    /// Future native borrowers above the sample, including a local media thread.
    pub blas: Vec<serving::BlasOwners>,
    pub encoders: Vec<crate::plan::encoder::EncoderPlacement>,
    pub media_cache_bytes: u64,
    pub resident_weight_limit: u64,
    pub spark_reply_formats: SparkReplyFormats,
    pub operation: Operation,
    pub budgets: Vec<Budget>,
}

pub struct PreparedV41<'a> {
    pub pool: crate::placement::PoolPolicy,
    pub recipe: V41Recipe<'a>,
    budgets: Vec<Budget>,
    /// Compulsory local routed layers; a smaller solved prefix is refused.
    minimum: usize,
}

pub struct AdmittedV41 {
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub placement: crate::placement::Placement,
    pub spark: crate::placement::SparkWorkingSet,
    pub solved: ResolvedPlan,
}

/// The backbone router emits full top-k on its attention owner, not on TP peers.
pub fn expert_usage_geometry(config: &serde_json::Value) -> Result<cuteafd_core::expert_usage::Geometry, Refusal> {
    let config = config.get("text_config").unwrap_or(config);
    let field = |key| config.get(key).and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok()).ok_or_else(|| invalid("missing expert usage geometry"));
    let layers = field("num_hidden_layers")?;
    let geometry = cuteafd_core::expert_usage::Geometry {
        layers, experts: field("n_routed_experts")?, topk: field("num_experts_per_tok")?,
        routed_layers: (0..layers).collect(),
    };
    if !geometry.validate() || layers != 40 { return Err(invalid("invalid V4.1 expert usage geometry")); }
    Ok(geometry)
}

impl<'a> ProductionInput<'a> {
    pub fn prepare(mut self) -> Result<PreparedV41<'a>, Refusal> {
        self.owners.extend(super::owners::packed_head_load_owners(&self.weight_arenas)
            .map_err(|error| invalid(&error.to_string()))?);
        for budget in &mut self.budgets {
            let [Location { device: Device::Coordinator(_), .. }] = budget.locations.as_slice() else { continue; };
            let Baseline::Sampled { free, source, .. } = &budget.baseline else { continue; };
            let bytes = budget.physical_bytes.checked_sub(*free)
                .ok_or_else(|| invalid("context sample exceeds physical capacity"))?;
            if bytes > 0 {
                self.allowances.push(Opaque { location: budget.locations[0], bytes,
                    basis: Basis::Exact, lifetime: Lifetime::RESIDENT,
                    source: crate::placement::sampled_baseline::source(&format!(
                        "V4.1 context and selected modules: {source}")) });
            }
            budget.baseline = Baseline::Forecast { occupied: 0, assumed: false,
                source: "physical capacity; sampled V4.1 context and selected modules charged once in recipe".into() };
        }
        let routed = self.experts.len();
        if !(1..=2).contains(&self.gpus)
            || routed != 40
            || self.context == 0
            || self.pool.maximum_tokens() < self.context
            || self.spark_ranks > 8
            || !(1..=cuteafd_core::V41_MAX_REQUESTS as u64).contains(&self.concurrency)
            || self.retained_turns > 128
            || self
                .budgets
                .iter()
                .filter(|budget| {
                    budget
                        .locations
                        .iter()
                        .any(|location| matches!(location.device, Device::Coordinator(_)))
                })
                .count()
                != self.gpus
            || self.replicated && self.gpus != 2
            || self.onboard_minimum > routed
        {
            return Err(invalid("incomplete production geometry"));
        }
        let tails = self
            .concurrency
            .checked_add(
                2u64.checked_mul(self.retained_turns)
                    .ok_or(Refusal::Overflow("V4.1 retained turns"))?,
            )
            .ok_or(Refusal::Overflow("V4.1 private tails"))?;
        let maximum_pages = self.pool.maximum_tokens().div_ceil(512);
        if maximum_pages == 0 || self.context.div_ceil(512) > maximum_pages {
            return Err(Refusal::PoolBelowContext {
                tokens: self.pool.maximum_tokens(),
                context: self.context,
            });
        }
        let attention = (0..routed)
            .map(|layer| LayerMode::Whole {
                gpu: u8::from(self.gpus == 2 && layer >= 20),
                ffn: FfnMode::Owner,
            })
            .collect::<Vec<_>>();
        let counts = match &self.onboard_counts {
            Some(counts) => counts.clone(),
            None if self.spark_ranks == 0 => vec![routed],
            None => (self.onboard_minimum..=routed).collect(),
        };
        if counts.is_empty()
            || counts.windows(2).any(|pair| pair[0] >= pair[1])
            || counts.iter().any(|&count| count > routed || count < self.onboard_minimum)
        {
            return Err(invalid("invalid local expert prefix profile"));
        }
        let mut arenas = Vec::with_capacity(routed + 1);
        for count in 0..=routed {
            arenas.push(arena(count, self.gpus, &self.experts, self.workspace)?);
        }
        let expert_usage = self.expert_usage.then(|| expert_usage_geometry(self.config)).transpose()?;
        let mut recipe = V41Recipe {
            expert_usage,
            config: self.config,
            context: self.context,
            page_tokens: 512,
            maximum_pages,
            attention,
            gpus: self.gpus,
            spark_ranks: self.spark_ranks,
            prefill: self.prefill,
            counts,
            layers: (0..routed).collect(),
            arena_peak: arenas.iter().map(|(peak, _)| *peak).collect(),
            arena_resident: arenas.iter().map(|(_, resident)| *resident).collect(),
            encoders: self.encoders,
            vision_arena: None,
            media_cache_bytes: self.media_cache_bytes,
            concurrency: self.concurrency,
            tails,
            replicated: self.replicated,
            draft: self.draft,
            blas: self.blas,
            owners: Vec::new(),
            opaques: self.allowances,
        };
        // Every arena replaces its one same-ID, same-extent owner exactly once.
        let mut arenas = BTreeMap::new();
        for layout in &self.weight_arenas {
            if arenas.insert(layout.id().to_string(), Some(layout)).is_some() {
                return Err(invalid("duplicate weight arena layout"));
            }
        }
        let mut owners = Vec::with_capacity(self.owners.len());
        for owner in &self.owners {
            let Some(id) = owner.group.strip_prefix(super::owners::WEIGHT_ARENA_PREFIX) else {
                owners.push(owner.clone());
                continue;
            };
            if owner.arena.is_some() || !matches!(owner.location.device, Device::Coordinator(_)) {
                return Err(invalid("weight arena owner is not an unbound coordinator owner"));
            }
            let layout = arenas.get_mut(id).and_then(Option::take)
                .ok_or_else(|| invalid("weight arena owner has no layout or appears twice"))?;
            if layout.bytes() as u64 != owner.bytes || owner.resident != owner.bytes {
                return Err(invalid("weight arena owner differs from its layout"));
            }
            owners.push(Owner { arena: Some((layout.clone(), MemoryKind::Weights)), ..owner.clone() });
        }
        if arenas.values().any(Option::is_some) { return Err(invalid("weight arena layout without an owner")); }
        recipe.owners.push(Case {
            when: Vec::new(),
            value: owner_components("owner", &owners, maximum_pages)?,
        });
        let draft_demands = recipe.draft.as_ref().map(|draft| draft_owners(draft, self.gpus))
            .transpose()?;
        if let Some(owners) = &draft_demands {
            recipe.owners.push(Case {
                when: Vec::new(),
                value: owner_components("draft", owners, maximum_pages)?,
            });
        }
        // Sequential load peaks are absolute above the sample; charge each as
        // the part not already covered by the owners that are live at load,
        // including the drafter's retained weights the peak already contains.
        // The sampled runtime base is an allowance, not an allocation owner
        // in these peaks.
        let mut base = vec![0u64; self.gpus];
        for owner in self.owners.iter().chain(draft_demands.iter().flatten()) {
            if let Device::Coordinator(rank) = owner.location.device {
                if !owner.deferred && owner.lifetime.first == Phase::Load {
                    base[usize::from(rank)] = base[usize::from(rank)]
                        .checked_add(owner.bytes)
                        .ok_or(Refusal::Overflow("V4.1 load base"))?;
                }
            }
        }
        let mut startup = vec![Vec::new(); self.gpus];
        for (index, phase) in self.startup.iter().enumerate() {
            let Device::Coordinator(rank) = phase.location.device else {
                return Err(invalid("startup peaks are device owners"));
            };
            let delta = phase.bytes.saturating_sub(base[usize::from(rank)]);
            if delta == 0 {
                continue;
            }
            startup[usize::from(rank)].push(Allocation::buffer(
                format!("v41.startup.{rank}.{index}"),
                phase.location,
                delta,
                Lifetime { first: Phase::Load, last: Phase::Load },
                phase.category,
                phase.group.clone(),
            ));
        }
        for members in startup.into_iter().filter(|members| !members.is_empty()) {
            let peak = members.iter().map(|member| member.bytes).max().unwrap_or(0);
            recipe.owners.push(Case {
                when: Vec::new(),
                value: vec![Component {
                    activation: Activation::always(),
                    bytes: ByteCurve::fixed(peak, maximum_pages),
                    kind: ComponentKind::Sequential(Sequential {
                        id: members[0].id.clone(),
                        members,
                    }),
                }],
            });
        }
        let minimum = self.onboard_minimum;
        Ok(PreparedV41 { pool: self.pool, recipe, budgets: self.budgets, minimum })
    }
}

/// dSpark drafter owners: retained weights and request lanes at the head, the
/// optional peer expert half on GPU0, and marks; load staging is not retained.
pub fn draft_owners(draft: &DraftInventory, gpus: usize) -> Result<Vec<Owner>, Refusal> {
    if !(1..=2).contains(&gpus)
        || draft.runtime.iter().any(|owner| usize::from(owner.gpu) >= gpus)
    {
        return Err(invalid("dSpark owner is outside the topology"));
    }
    let home = (gpus - 1) as u8;
    let mut owners = Vec::new();
    let mut experts = draft.resident;
    if let Some(dense) = &draft.dense {
        // The dense arena is part of `resident`; the rest is routed experts.
        experts = experts.checked_sub(dense.bytes() as u64)
            .ok_or_else(|| invalid("dSpark dense arena exceeds its retained weights"))?;
        owners.push(Owner::arena(home, dense.clone(), MemoryKind::DrafterWeights));
    }
    if experts > 0 { owners.push(Owner::weights(home, Category::Drafter, "dSpark experts", experts)); }
    if draft.marks > 0 {
        owners.push(Owner::charged(home, Category::Prefix, "dSpark marks", draft.marks));
    }
    if draft.peer_half > 0 {
        owners.push(Owner::weights(
            0,
            Category::Drafter,
            "dSpark TP2 expert half",
            draft.peer_half,
        ));
    }
    owners.extend(draft.runtime.iter().map(Owner::from_demand));
    Ok(owners)
}

impl PreparedV41<'_> {
    pub fn admit(self, request: Request) -> Result<AdmittedV41, Refusal> {
        let solved = crate::placement::planner::solve_prepared(request, self.budgets, &self.recipe, &self.pool)?;
        let count = solved
            .decisions
            .onboard_layers
            .iter()
            .flatten()
            .collect::<BTreeSet<_>>()
            .len();
        if count < self.minimum {
            return Err(invalid("mandatory V4.1 expert prefix does not fit"));
        }
        let (placement, spark) = self.recipe.execution(&solved)?;
        Ok(AdmittedV41 { expert_usage: self.recipe.expert_usage, placement, spark, solved })
    }
}

struct Domains<'a> {
    prefill: (usize, &'a [PrefillShape]),
    lanes: (usize, &'a [u64]),
    onboard: (usize, &'a [usize]),
}

impl Domains<'_> {
    fn activation(&self, conditions: &[When]) -> Result<Activation, Refusal> {
        let mut domains = BTreeMap::<usize, BTreeSet<usize>>::new();
        for condition in conditions {
            let (variable, options): (usize, Vec<usize>) = match condition {
                When::Prefill(shape) => (
                    self.prefill.0,
                    self.prefill
                        .1
                        .iter()
                        .enumerate()
                        .filter_map(|(index, value)| (value == shape).then_some(index))
                        .collect(),
                ),
                When::Lanes(lanes) => (
                    self.lanes.0,
                    self.lanes
                        .1
                        .iter()
                        .enumerate()
                        .filter_map(|(index, value)| (value == lanes).then_some(index))
                        .collect(),
                ),
                When::Onboard { first, last } => {
                    let (first, last) = (*first, *last);
                    if first > last {
                        return Err(invalid("invalid onboarding interval"));
                    }
                    (
                        self.onboard.0,
                        self.onboard
                            .1
                            .iter()
                            .enumerate()
                            .filter_map(|(index, &count)| {
                                (first <= count && count <= last).then_some(index)
                            })
                            .collect(),
                    )
                }
            };
            if options.is_empty() {
                return Err(invalid("condition has no domain value"));
            }
            let options: BTreeSet<_> = options.into_iter().collect();
            if let Some(existing) = domains.get_mut(&variable) {
                existing.retain(|option| options.contains(option));
                if existing.is_empty() {
                    return Err(invalid("contradictory component conditions"));
                }
            } else {
                domains.insert(variable, options);
            }
        }
        let mut clauses = vec![Vec::new()];
        for (variable, options) in domains {
            clauses = clauses
                .into_iter()
                .flat_map(|clause| {
                    options.iter().map(move |&option| {
                        let mut clause = clause.clone();
                        clause.push(Choice { variable, option });
                        clause
                    })
                })
                .collect();
        }
        Ok(Activation { clauses })
    }

    fn append(
        &self,
        contract: &mut Contract,
        conditions: &[When],
        components: Vec<Component>,
    ) -> Result<(), Refusal> {
        let activation = self.activation(conditions)?;
        for mut component in components {
            // Subrecipes cannot smuggle private variable indexes into the family contract.
            if component.activation != Activation::always() {
                return Err(invalid("subrecipe supplied a private activation"));
            }
            component.activation = activation.clone();
            contract.components.push(component);
        }
        Ok(())
    }
}

impl Recipe for V41Recipe<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        if !(1..=2).contains(&self.gpus)
            || self.context == 0
            || request.context.maximum != self.context
            || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX
            || self.page_tokens != 512
            || self.attention.len() != 40
            || self.counts.is_empty()
            || self.layers != (0..40).collect::<Vec<_>>()
            || self.tails > 4096
            || self.counts.iter().any(|&count| count > self.layers.len())
        {
            return Err(invalid("invalid extent or empty domain"));
        }
        self.page_tokens
            .checked_mul(self.maximum_pages)
            .ok_or(Refusal::Overflow("V4.1 pool extent"))?;
        let mut contract = Contract {
            resident_weight_limit: request.resident_weight_limit,
            phase_order: PhaseOrder::DRAFT_THEN_TARGET,
            spark_reply_formats: (self.spark_ranks > 0).then(|| SparkReplyFormats {
                prefill: Some(
                    request
                        .spark_reply_formats
                        .prefill(cuteafd_core::ExpertGeometry::DEEPSEEK_V41.partial_replies()),
                ),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            page_rows: self.page_tokens,
            pool_page_multiple: 1,
            maximum_pages: self.maximum_pages,
            gpus: self.gpus,
            variables: Vec::new(),
            requires: Vec::new(),
            components: Vec::new(),
        };
        for (layer, &mode) in self.attention.iter().enumerate() {
            contract
                .variables
                .push(Variable::Attention { layer, values: vec![mode] });
        }
        if self.draft.is_some() { contract.variables.push(Variable::DraftHome(vec![(self.gpus - 1) as u8])); }
        let prefill = contract.variables.len();
        contract.variables.push(Variable::Prefill(vec![self.prefill]));
        let lanes = contract.variables.len();
        contract.variables.push(Variable::Lanes(vec![1]));
        let onboard = contract.variables.len();
        contract.variables.push(Variable::Onboard {
            layers: self.layers.clone(),
            destination: (0..self.gpus as u8).collect(),
            counts: self.counts.clone(),
        });
        if self.spark_ranks > 0 {
            contract.variables.push(Variable::ExpertHome {
                layers: self.layers.clone(),
                rank_sets: vec![(0..self.spark_ranks as u8).collect()],
            });
        }
        let domains = Domains {
            prefill: (prefill, std::slice::from_ref(&self.prefill)),
            lanes: (lanes, &[1]),
            onboard: (onboard, &self.counts),
        };
        for case in &self.owners {
            domains.append(&mut contract, &case.when, case.value.clone())?;
        }
        if let Some(geometry) = &self.expert_usage {
            contract.components.extend(crate::placement::expert_usage::components(
                geometry, &(0..self.gpus as u8).collect::<Vec<_>>(), self.maximum_pages)?);
        }
        // Opaque reserves are unconditional and price only the post-ready phases.
        contract
            .components
            .extend(opaque_components(&self.opaques, self.maximum_pages));
        // Routed-expert arena residency per ordered prefix.
        for (option, &count) in self.counts.iter().enumerate() {
            let mut components = Vec::new();
            for rank in 0..self.gpus {
                let peak = self.arena_peak[count][rank];
                let resident = self.arena_resident[count][rank];
                let id = format!("v41.experts.{option}.{rank}");
                if peak > 0 {
                    let allocation = Allocation::buffer(
                        id.clone(),
                        Location::coordinator(rank as u8),
                        peak,
                        Lifetime::RESIDENT,
                        Category::Experts,
                        "routed experts",
                    );
                    components.push(Component::allocation(
                        allocation,
                        ByteCurve::fixed(peak, self.maximum_pages),
                        false,
                        self.maximum_pages,
                    ));
                }
                if resident > 0 {
                    let backing = Allocation::buffer(
                        id,
                        Location::coordinator(rank as u8),
                        resident,
                        Lifetime::RESIDENT,
                        Category::Experts,
                        "routed experts",
                    );
                    components.push(Component::resident_weight(
                        ResidentWeight::from_allocation(&backing, ResidentWeights(resident)),
                        ByteCurve::fixed(resident, self.maximum_pages),
                    ));
                }
            }
            if components.is_empty() {
                continue;
            }
            contract.components.extend(components.into_iter().map(|mut component| {
                component.activation = Activation::choice(onboard, option);
                component
            }));
        }
        let mut blas = self.blas.clone();
        // Encoder candidates are finite; the shared solve picks the first that
        // fits every phase and never runs again to choose a topology.
        if !self.encoders.is_empty() {
            use crate::plan::encoder::EncoderKind;
            let variable = contract.variables.len();
            contract
                .variables
                .push(Variable::Encoder(self.encoders.iter().map(crate::plan::encoder::EncoderPlacement::vision_on).collect()));
            for (option, encoder) in self.encoders.iter().enumerate() {
                let when = Choice { variable, option };
                let locations = match &encoder.kind {
                    EncoderKind::Off => Vec::new(),
                    EncoderKind::Rtx { gpu } if *gpu < self.gpus => {
                        vec![Location::coordinator(*gpu as u8)]
                    }
                    EncoderKind::Spark { .. } => {
                        encoder
                            .spark_ranks()
                            .into_iter()
                            .map(|rank| Location {
                                device: Device::Spark(rank as u8),
                                domain: Domain::Managed,
                            })
                            .collect()
                    }
                    _ => return Err(invalid("encoder device absent from the executable topology")),
                };
                let mut components = Vec::new();
                for (copy, location) in locations.iter().copied().enumerate() {
                    // Spark media BLAS is already in V41_SPARK_CUDA_OVERHEAD_BYTES (#1568).
                    if matches!(location.device, Device::Coordinator(_)) {
                        blas.push(serving::BlasOwners { name: format!("V4.1 vision candidate {option} copy {copy}"),
                            process: "coordinator".into(), thread: "v41/blas/media".into(), location,
                            gemm: true, lt: false, lifetime: Lifetime::RESIDENT,
                            activation: Activation::choice(variable, option) });
                    }
                    for (part, bytes, category) in [
                        ("weights", encoder.weights, Category::Weights),
                        ("scratch", encoder.scratch, Category::Workspace),
                    ] {
                        if bytes == 0 {
                            continue;
                        }
                        // Every tower owns B, budgeted at logical payload P. Only
                        // coordinator device arenas have the SM120 allocation tail.
                        if part == "weights" {
                            let layout = self.vision_arena.as_ref()
                                .ok_or_else(|| invalid("vision tower lacks its arena layout"))?;
                            let payload = u64::try_from(layout.payload_bytes())
                                .map_err(|_| Refusal::Overflow("V4.1 vision payload"))?;
                            if payload != bytes {
                                return Err(invalid("vision arena payload differs from the tower source"));
                            }
                            let id = format!("v41.encoder.{option}.{copy}.weights");
                            let extent = u64::try_from(layout.bytes()).map_err(|_| Refusal::Overflow("V4.1 vision arena"))?;
                            let root = Allocation::buffer(&id, location, extent, Lifetime::RESIDENT,
                                MemoryKind::Weights.category(), "weight arena");
                            if matches!(location.device, Device::Coordinator(_)) {
                                let mut arena = weight_arena_extent_components(&id, extent, location,
                                    Lifetime::RESIDENT, self.maximum_pages, cuteafd_core::memory_layout::MemoryKind::Weights)?;
                                arena.retain(|component| !matches!(component.kind, ComponentKind::ResidentWeight(_)));
                                components.extend(arena);
                            } else {
                                components.push(Component::allocation(root.clone(),
                                    ByteCurve::fixed(extent, self.maximum_pages), false, self.maximum_pages));
                            }
                            components.push(Component::resident_weight(
                                ResidentWeight::from_allocation(&root, ResidentWeights(payload)),
                                ByteCurve::fixed(payload, self.maximum_pages),
                            ));
                            continue;
                        }
                        let owner = Allocation::buffer(
                            format!("v41.encoder.{option}.{copy}.{part}"),
                            location,
                            bytes,
                            Lifetime::RESIDENT,
                            category,
                            match part {
                                "weights" => crate::media::still_tower::vision_weight_arena_label().to_string(),
                                _ => "vision scratch".to_string(),
                            },
                        );
                        if part == "weights" {
                            components.push(Component::resident_weight(
                                ResidentWeight::from_allocation(&owner, ResidentWeights(bytes)),
                                ByteCurve::fixed(bytes, self.maximum_pages),
                            ));
                        }
                        components.push(Component::allocation(
                            owner,
                            ByteCurve::fixed(bytes, self.maximum_pages),
                            false,
                            self.maximum_pages,
                        ));
                    }
                }
                if !locations.is_empty() && self.media_cache_bytes > 0 {
                    let owner = Allocation::buffer(
                        "v41.media.cache",
                        Location::HOST,
                        self.media_cache_bytes,
                        Lifetime::TARGET,
                        Category::Embedding,
                        "media embedding cache",
                    );
                    components.push(Component::allocation(
                        owner,
                        ByteCurve::fixed(self.media_cache_bytes, self.maximum_pages),
                        false,
                        self.maximum_pages,
                    ));
                }
                for mut component in components {
                    component.activation = Activation::choice(variable, option);
                    contract.components.push(component);
                }
            }
        }
        for (arch, coordinator) in [("sm_120", true), ("sm_121", false)] {
            let borrowers = blas.iter().filter(|owner| matches!(owner.location.device,
                Device::Coordinator(_)) == coordinator).cloned().collect::<Vec<_>>();
            let components = serving::blas_components(arch, &borrowers,
                self.maximum_pages, contract.phase_order)?;
            // The RTX coordinator's cuBLAS handles and shared BLAS
            // initialization exist by Ready, so charge them as occupancy: the
            // Ready check compares named owners against the device, and a
            // reserve it cannot see leaves that memory unattributed (#1635).
            let components = if arch == "sm_120" { serving::blas_occupancy(components) }
                else { components };
            contract.components.extend(components);
        }
        for components in cache_owners(
            self.config,
            self.gpus,
            self.concurrency,
            self.tails,
            self.replicated,
            self.maximum_pages,
        )? {
            contract.components.extend(components);
        }
        Ok(contract)
    }
}

#[cfg(test)]
mod explicit_budget_tests {
    use crate::serving_capacity::decode_graph_buckets::BucketsMode;

    #[test]
    fn graph_reserve_prices_only_the_named_arena() {
        for lanes in [1u8, 2] {
            let owner = super::graph_allowance(1, 0, lanes, 64, true, BucketsMode::Off).unwrap();
            let measured = crate::placement::graph_reserve::v41_working_set(1, 0, lanes, 64, false).unwrap();
            assert_eq!(owner.bytes, crate::placement::graph_reserve::resolve_working_set(None, None, None, 0, measured).unwrap().bytes);
            assert_eq!(owner.source, "graph reserve: v41.graphs.0");
            // The old lazy envelope and runtime growth owner are gone, not renamed.
            assert!(!owner.source.contains("runtime"));
        }
        assert!(super::graph_allowance(1, 0, 2, 64, true, BucketsMode::Off).unwrap().bytes
            > super::graph_allowance(1, 0, 1, 64, true, BucketsMode::Off).unwrap().bytes);
    }

    /// The owner charges the working set of the bucket mode the engine will
    /// run: `off` the exact-row figures, `auto`/`on` the bucketed census.
    #[test]
    fn graph_reserve_follows_the_requested_bucket_mode() {
        use crate::placement::graph_reserve::{resolve_working_set, v41_working_set};
        for (ranks, lanes, rows) in [(1usize, 1u8, 128u32), (1, 1, 64), (2, 2, 64), (2, 2, 128), (2, 1, 256)] {
            for rank in 0..ranks {
                let charge = |buckets| resolve_working_set(None, None, None, rank,
                    v41_working_set(ranks, rank, lanes, rows, buckets).unwrap()).unwrap().bytes;
                let owner = |mode| super::graph_allowance(ranks, rank, lanes, rows, true, mode).unwrap().bytes;
                assert_eq!(owner(BucketsMode::Off), charge(false));
                assert_eq!(owner(BucketsMode::Auto), charge(rows <= 160));
                if rows <= 160 {
                    assert_eq!(owner(BucketsMode::On), owner(BucketsMode::Auto));
                } else {
                    // `on` refuses a straddled ladder, as engine startup does.
                    let error = super::graph_allowance(ranks, rank, lanes, rows, true, BucketsMode::On).unwrap_err();
                    assert!(format!("{error:?}").contains("DECODE_GRAPH_BUCKETS=on"), "{error:?}");
                }
                for mode in [BucketsMode::Off, BucketsMode::Auto] {
                    assert_eq!(super::graph_allowance(ranks, rank, lanes, rows, false, mode).unwrap().bytes, 0);
                }
                // `on` needs decode graphs: planning refuses it instead of budgeting zero.
                let error = super::graph_allowance(ranks, rank, lanes, rows, false, BucketsMode::On).unwrap_err();
                assert!(format!("{error:?}").contains("requires DECODE_GRAPHS=on"), "{error:?}");
            }
        }
        assert!(super::graph_allowance(1, 0, 1, 128, true, BucketsMode::Auto).unwrap().bytes
            < super::graph_allowance(1, 0, 1, 128, true, BucketsMode::Off).unwrap().bytes);
    }
}

#[cfg(test)]
mod runtime_base_tests {
    use super::*;
    use crate::placement::planner::{DriverPageTable, DriverPageTableModel, PhaseOrder, View};

    fn facts(allocations: Vec<Allocation>) -> Facts {
        Facts {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            resident_weights: Vec::new(),
            allocations,
            deferred: Vec::new(),
            sequential: Vec::new(),
            reservations: Vec::new(),
            allowances: Vec::new(),
            driver_page_tables: Vec::new(),
            allocation_granularity: Vec::new(),
        }
    }

    fn ready(id: &str, gpu: u8, bytes: u64, category: Category, group: &str) -> Allocation {
        Allocation::buffer(id, Location::coordinator(gpu), bytes, Lifetime::RESIDENT, category, group)
    }

    #[test]
    fn sampled_base_is_named_in_ready_and_pre_pool_reconciliation() {
        let sample = 691_273_728;
        let mut facts = facts(vec![ready("v41.arena", 0, 6 << 30, Category::Weights, "weight arena")]);
        facts.allowances.push(Allowance { location: Location::coordinator(0), bytes: sample,
            lifetime: Lifetime::RESIDENT, assumed: false,
            source: crate::placement::sampled_baseline::source("V4.1 context and selected modules") });
        assert_eq!(runtime_base_check(&facts, 0, (6 << 30) + sample + 1234).unwrap(),
            (sample, sample + 1234));
        assert_eq!(runtime_base_components(&facts, 0), RuntimeBaseComponents {
            context_bytes: sample, module_bytes: 0 });
        assert_eq!(untracked_ready_owners(&facts, 0).unwrap(), sample);
        assert_eq!(runtime_base_components(&facts, 1), RuntimeBaseComponents::default());
        assert_eq!(untracked_ready_owners(&facts, 1).unwrap(), 0);
    }

    #[test]
    fn ready_check_prices_every_other_ready_owner_before_measuring_the_base() {
        let arch = crate::placement::ArchContext::coordinator(
            crate::placement::inventory::PRO_TOTAL_BYTES, None);
        let mut allocations = vec![
            ready("v41.arena", 0, 6 << 30, Category::Weights, "weight arena"),
            // A view lives inside its arena, never a second allocation.
            Allocation { view: Some(View { backing: "v41.arena".into(), offset: 0 }),
                ..ready("v41.view", 0, 1 << 20, Category::Weights, "weight arena") },
        ];
        allocations.push(ready("v41.context", 0, arch.context_bytes, Category::Runtime, CONTEXT_OWNER));
        allocations.push(ready("v41.modules", 0, 40 << 20, Category::Runtime, MODULE_OWNER));
        let mut facts = facts(allocations);
        // A post-ready reserve is headroom the operator keeps free, never occupancy
        // at Ready: it rides in facts.reservations, which the check ignores.
        facts.reservations.push(Reservation {
            id: "v41.reserve".into(),
            location: Location::coordinator(0),
            bytes: 1 << 30,
            lifetime: Lifetime { first: Phase::Ready, last: Phase::Growth },
            source: "lazy graphs".into(),
        });
        facts.driver_page_tables.push(DriverPageTable {
            model: DriverPageTableModel::Sm120Portable,
            location: Location::coordinator(0),
            lifetime: Lifetime::RESIDENT,
            backing: "v41.arena".into(),
            mapped_bytes: 6 << 30,
        });
        let tables = DriverPageTableModel::Sm120Portable.bytes(6 << 30);
        let used = (6 << 30) + arch.context_bytes + (40 << 20) + tables + 1234;
        let (predicted, measured) = runtime_base_check(&facts, 0, used).unwrap();
        assert_eq!(predicted, arch.context_bytes + (40 << 20));
        assert_eq!(measured, arch.context_bytes + (40 << 20) + 1234);
        // The Ready report names exactly the owners the check sums, so its
        // components add up to the prediction it is compared against.
        let components = runtime_base_components(&facts, 0);
        assert_eq!(components, RuntimeBaseComponents {
            context_bytes: arch.context_bytes, module_bytes: 40 << 20 });
        assert_eq!(components.total(), predicted);
        assert_eq!(runtime_base_components(&facts, 1), RuntimeBaseComponents::default(),
            "another GPU's owners are never reported as this one's");
    }
}

#[cfg(test)]
mod measured_adoption_tests {
    use super::*;
    use crate::placement::planner::{DriverPageTable, DriverPageTableModel, PhaseOrder};

    fn facts(allocations: Vec<Allocation>) -> Facts {
        Facts {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            resident_weights: Vec::new(),
            allocations,
            deferred: Vec::new(),
            sequential: Vec::new(),
            reservations: Vec::new(),
            allowances: Vec::new(),
            driver_page_tables: Vec::new(),
            allocation_granularity: Vec::new(),
        }
    }

    fn ready(id: &str, bytes: u64, category: Category, group: &str) -> Allocation {
        Allocation::buffer(id, Location::coordinator(0), bytes, Lifetime::RESIDENT, category, group)
    }

    #[test]
    fn untracked_owners_are_every_ready_owner_the_ledger_cannot_see() {
        let arch = crate::placement::ArchContext::coordinator(
            crate::placement::inventory::PRO_TOTAL_BYTES, None);
        let mut facts = facts(vec![
            ready("v41.arena", 6 << 30, Category::Weights, "weight arena"),
            ready("v41.context", arch.context_bytes, Category::Runtime, CONTEXT_OWNER),
            ready("v41.modules", 40 << 20, Category::Runtime, MODULE_OWNER),
            ready("v41.blas", 64 << 20, Category::Runtime, serving::CUBLAS_HANDLE_OWNER),
            ready("v41.blas.init", 2 << 20, Category::Runtime, serving::BLAS_INITIALIZATION_OWNER),
            // Planned for Ready but not created until the pool is (the
            // measurement runs before it), so it must not be subtracted.
            ready("v41.kv.records.0", 40 << 30, Category::Kv, "records"),
        ]);
        facts.driver_page_tables.push(DriverPageTable {
            model: DriverPageTableModel::Sm120Portable,
            location: Location::coordinator(0),
            lifetime: Lifetime::RESIDENT,
            backing: "v41.arena".into(),
            mapped_bytes: 6 << 30,
        });
        let tables = DriverPageTableModel::Sm120Portable.bytes(6 << 30);
        assert_eq!(untracked_ready_owners(&facts, 0).unwrap(),
            arch.context_bytes + (40 << 20) + (64 << 20) + (2 << 20) + tables);
        assert_eq!(untracked_ready_owners(&facts, 1).unwrap(), 0,
            "another GPU's owners are never subtracted from this one's device");
    }

    /// One linear 1 MiB owner per page, priced at `solved` pages inside a
    /// budget that also holds a fixed 4 MiB weight arena.
    fn plan(solved: u64, budget_bytes: u64) -> (ResolvedPlan, Vec<Vec<Component>>, u64) {
        const UNIT: u64 = 1 << 20;
        let maximum = 16;
        let component = Component::allocation(
            Allocation::buffer("v41.kv.records.0", Location::coordinator(0), UNIT,
                Lifetime::TARGET, Category::Kv, "records"),
            ByteCurve::linear(UNIT, UNIT, maximum), false, maximum);
        let mut facts = facts(vec![
            ready("v41.arena", 4 * UNIT, Category::Weights, "weight arena"),
        ]);
        facts.allocations.push(Allocation::buffer("v41.kv.records.0", Location::coordinator(0),
            UNIT * solved, Lifetime::TARGET, Category::Kv, "records"));
        let budgets = vec![Budget {
            id: "gpu".into(),
            locations: vec![Location::coordinator(0)],
            physical_bytes: budget_bytes,
            logical_bytes: budget_bytes,
            baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false },
            headroom: 0,
        }];
        let plan = ResolvedPlan { pool_policy: None,
            encoder_diagnostics: Vec::new(),
            request: production_request(1024u64, None, crate::placement::Onboard::Auto,
                PrefillShape { rows: 1, waves: 1 }, Operation::Serving, 0,
                SparkReplyFormats::default()),
            decisions: Decisions {
                attention: Vec::new(), onboard_layers: vec![Vec::new()],
                expert_homes: BTreeMap::new(), embedding: None, draft_home: None, draft_traffic_bytes_per_cycle: 0,
                head_home: None, intake_home: None, encoder: None,
                prefill: PrefillShape { rows: 1, waves: 1 }, lanes: 1,
                spark_reply_formats: None,
            },
            pool_tokens: solved * 512,
            pool_page_rows: 512,
            budgets,
            facts,
            phases: Vec::new(),
        };
        (plan, vec![vec![component]], UNIT)
    }

    #[test]
    fn a_measured_charge_shrinks_a_budget_bound_pool_and_keeps_a_free_one() {
        // 16 MiB available, 4 MiB fixed and 12 MiB of KV: the solved pool fills it.
        let (mut bound, owners, unit) = plan(12, 16 * (1 << 20));
        let adopted = refit_pool(&mut bound, &owners, 0).unwrap();
        assert_eq!(adopted.pages, 12, "an uncharged pool is not re-fitted");
        assert_eq!(adopted.groups, 12);
        assert_eq!(adopted.bytes, vec![12 * unit]);

        // A 3 MiB charge only fits if the pool gives up three pages.
        let (mut bound, owners, unit) = plan(12, 16 * (1 << 20));
        bound.facts.allocations.push(Allocation::buffer("v41.measured.0.0",
            Location::coordinator(0), 2 * unit, Lifetime { first: Phase::Ready, last: Phase::Growth },
            Category::Runtime, BACKING_OWNER));
        bound.facts.allocations.push(Allocation::buffer("v41.measured.0.1",
            Location::coordinator(0), unit, Lifetime { first: Phase::Ready, last: Phase::Growth },
            Category::Runtime, UNATTRIBUTED_OWNER));
        let adopted = refit_pool(&mut bound, &owners, 0).unwrap();
        assert_eq!((adopted.pages, adopted.groups, adopted.bytes), (9, 9, vec![9 * unit]));
        assert_eq!(bound.pool_tokens, 9 * 512);
        // The pool's facts are the components at the adopted page count, so the
        // runtime allocator and the plan still charge the same bytes.
        let kv = bound.facts.allocations.iter()
            .filter(|owner| owner.category == Category::Kv).map(|owner| owner.bytes).sum::<u64>();
        assert_eq!(kv, 9 * unit);
        assert!(bound.phases.iter().all(|row| row.owned + row.opaque <= row.available),
            "{:?}", bound.phases);

        // A search whose final probe is the rejected page count still ends its
        // facts at the adopted count (15 MiB: 8 pages fit, 9 do not).
        let (mut tight, owners, unit) = plan(12, 15 * (1 << 20));
        tight.facts.allocations.push(Allocation::buffer("v41.measured.0.0",
            Location::coordinator(0), 2 * unit, Lifetime { first: Phase::Ready, last: Phase::Growth },
            Category::Runtime, BACKING_OWNER));
        tight.facts.allocations.push(Allocation::buffer("v41.measured.0.1",
            Location::coordinator(0), unit, Lifetime { first: Phase::Ready, last: Phase::Growth },
            Category::Runtime, UNATTRIBUTED_OWNER));
        let adopted = refit_pool(&mut tight, &owners, 0).unwrap();
        assert_eq!((adopted.pages, adopted.bytes), (8, vec![8 * unit]));
        let kv = tight.facts.allocations.iter()
            .filter(|owner| owner.category == Category::Kv).map(|owner| owner.bytes).sum::<u64>();
        assert_eq!(kv, 8 * unit, "facts end at the adopted page count, not the last probe");

        // A pool with room to spare keeps every page.
        let (mut slack, owners, _) = plan(12, 24 * (1 << 20));
        assert_eq!(refit_pool(&mut slack, &owners, 0).unwrap().pages, 12);
    }

    #[test]
    fn engram_placement_resolution_honors_auto_local_spark_and_preload_rules() {
        use crate::formats::mapped_preload::MappedPlacement;
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, RemoteArenaDecision, RemoteArenaRefusal, ResolvedEngramPlacement,
        };

        let full_preload = MappedPlacement::resolve(4, 2, 6 << 30, 200 << 30, 200 << 30)
            .admit_tables(189 << 30);
        assert!(full_preload.tables_preloaded());

        let unpreloaded = MappedPlacement::resolve(4, 2, 6 << 30, 0, 100 << 30)
            .admit_tables(189 << 30);
        assert!(!unpreloaded.tables_preloaded());

        // Constraint #5: ENGRAM_PLACEMENT=auto MUST stay local whenever mapped_placement preloads
        // all Engram bytes, even if every Spark rank commits!
        let auto_preloaded = resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            &full_preload,
            6,
            Some(&RemoteArenaDecision::Commit),
            None,
        )
        .unwrap();
        assert_eq!(auto_preloaded.resolved, ResolvedEngramPlacement::Local);
        assert!(auto_preloaded.reason.contains("preloaded"));

        // auto resolves to spark ONLY when un-preloaded AND every Spark commits.
        let auto_spark = resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            &unpreloaded,
            6,
            Some(&RemoteArenaDecision::Commit),
            None,
        )
        .unwrap();
        assert_eq!(auto_spark.resolved, ResolvedEngramPlacement::Spark);

        // auto falls back to local with reason on two-phase abort.
        let abort = RemoteArenaDecision::Abort {
            failed_ranks: vec![(
                5,
                RemoteArenaRefusal::ThpUnavailable {
                    detail: "never".into(),
                },
            )],
            missing_ranks: vec![],
            duplicate_ranks: vec![],
            mismatched_ranks: vec![],
        };
        let auto_abort = resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            &unpreloaded,
            6,
            Some(&abort),
            None,
        )
        .unwrap();
        assert_eq!(auto_abort.resolved, ResolvedEngramPlacement::Local);
        assert!(auto_abort.reason.contains("aborted"));

        // auto with ENGRAM_WARM=on stays local.
        let auto_warm = resolve_engram_placement(
            EngramPlacementMode::Auto,
            true,
            &unpreloaded,
            6,
            Some(&RemoteArenaDecision::Commit),
            None,
        )
        .unwrap();
        assert_eq!(auto_warm.resolved, ResolvedEngramPlacement::Local);

        // Explicit local always stays local.
        let explicit_local = resolve_engram_placement(
            EngramPlacementMode::Local,
            false,
            &unpreloaded,
            6,
            Some(&RemoteArenaDecision::Commit),
            None,
        )
        .unwrap();
        assert_eq!(explicit_local.resolved, ResolvedEngramPlacement::Local);

        // Explicit spark refuses ENGRAM_WARM=on fail-closed.
        let warm_err = resolve_engram_placement(
            EngramPlacementMode::Spark,
            true,
            &unpreloaded,
            6,
            Some(&RemoteArenaDecision::Commit),
            None,
        )
        .unwrap_err();
        assert!(warm_err.to_string().contains("ENGRAM_WARM=on"));

        // Explicit spark refuses 0 Spark ranks fail-closed.
        assert!(resolve_engram_placement(
            EngramPlacementMode::Spark,
            false,
            &unpreloaded,
            0,
            None,
            None,
        )
        .is_err());

        // Explicit spark refuses two-phase abort fail-closed.
        assert!(resolve_engram_placement(
            EngramPlacementMode::Spark,
            false,
            &unpreloaded,
            6,
            Some(&abort),
            None,
        )
        .is_err());

        // Explicit spark succeeds when all ranks commit.
        let explicit_spark = resolve_engram_placement(
            EngramPlacementMode::Spark,
            false,
            &unpreloaded,
            6,
            Some(&RemoteArenaDecision::Commit),
            None,
        )
        .unwrap();
        assert_eq!(explicit_spark.resolved, ResolvedEngramPlacement::Spark);
    }

    #[test]
    fn spark_engram_host_and_spark_named_owners_have_zero_other_bytes() {
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
            OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION, OWNER_V41_ENGRAM_ROW_CACHE,
            OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };

        // Verify Spark grant planning and zero other_bytes for both FP8 and NVFP4.
        for row_bytes in [ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES] {
            let map = EngramColumnMap::for_v41(row_bytes, 6).unwrap();
            let acc = map.per_rank_accounting(4096).unwrap();
            assert_eq!(acc.other_bytes(), 0);
            let names: Vec<&str> = acc.named_entries().into_iter().map(|(n, _, _)| n).collect();
            assert_eq!(names, vec![OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION]);

            // All 6 ranks have 40 GiB leftover -> granted all-or-nothing.
            let leftovers = [40u64 << 30; 6];
            match plan_spark_engram_arena(&leftovers, &map, 4096).unwrap() {
                SparkEngramGrantOutcome::Granted {
                    grant,
                    per_rank_accounting,
                    per_rank_remaining_bytes,
                } => {
                    assert_eq!(grant.bytes, map.per_rank_arena_bytes());
                    assert_eq!(per_rank_accounting.other_bytes(), 0);
                    assert_eq!(per_rank_remaining_bytes.len(), 6);
                    for &rem in &per_rank_remaining_bytes {
                        assert_eq!(rem + per_rank_accounting.total_bytes(), 40u64 << 30);
                    }
                }
                other => panic!("expected Granted, got {other:?}"),
            }

            // One rank 1 byte short -> all-or-nothing Insufficient.
            let mut short = [40u64 << 30; 6];
            short[4] = acc.total_bytes() - 1;
            match plan_spark_engram_arena(&short, &map, 4096).unwrap() {
                SparkEngramGrantOutcome::Insufficient { rank, .. } => assert_eq!(rank, 4),
                other => panic!("expected Insufficient on rank 4, got {other:?}"),
            }
        }

        // Verify HostFacts under ENGRAM_PLACEMENT=spark suppresses preload and charges pinned
        // `v41/engram-row-cache` (data + metadata) and `v41/engram-uncached-scratch` (17.4 MB/layer/lane FP8).
        let ratios: Vec<u64> = (0..40)
            .map(|l| if l < 2 { 0 } else if l < 20 { 2 } else { 1 })
            .collect();
        let config = serde_json::json!({
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "num_attention_heads": 64,
            "head_dim": 512,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "sliding_window": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "compress_ratios": ratios,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "v_head_dim": 128,
            "qk_nope_head_dim": 128,
        });
        let headers_owned = vec![
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 256,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 8,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 256,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 8,
            },
        ];
        let header_refs: Vec<&crate::SafetensorsTensorMetadata> = headers_owned.iter().collect();
        let prefill = PrefillShape { rows: 2752, waves: 3 };
        let commit = cuteafd_core::remote_arena::RemoteArenaDecision::Commit;
        // Explicit ENGRAM_PLACEMENT=spark with nonzero MAPPED_SCALE_PRELOAD_GIB refuses with typed error (#1712 I5).
        let preload_conflict = HostFacts::prepare_with_engram_placement(
            &config,
            &header_refs,
            prefill,
            1,
            1,
            6,
            262144,
            16,
            false,
            None,
            false,
            256 << 20,
            (512u64 << 30, 480u64 << 30),
            256u64 << 30,
            None,
            EngramPlacementMode::Spark,
            false,
            Some(&commit),
            None,
        )
        .unwrap_err();
        assert_eq!(
            preload_conflict.downcast_ref::<SparkEngramPreloadConflict>(),
            Some(&SparkEngramPreloadConflict {
                preload_cap_bytes: 256u64 << 30,
            })
        );
        let host_facts = HostFacts::prepare_with_engram_placement(
            &config,
            &header_refs,
            prefill,
            1,
            1,
            6,
            262144,
            16,
            false,
            None,
            false,
            256 << 20,
            (512u64 << 30, 480u64 << 30),
            0,
            None,
            EngramPlacementMode::Spark,
            false,
            Some(&commit),
            None,
        )
        .unwrap();
        assert_eq!(host_facts.mapped.preloaded_bytes, 0, "spark must keep local preload at 0");
        assert!(host_facts.spark_engram_active);
        assert_eq!(
            host_facts.engram_decision.resolved,
            cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark
        );
        let row_cache = host_facts
            .owners
            .iter()
            .find(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE)
            .expect("v41/engram-row-cache owner");
        assert_eq!(row_cache.location, Location::PINNED);
        let shares = host_facts.engram_shape.cache_shares();
        assert_eq!(
            row_cache.bytes,
            host_facts
                .engram_shape
                .spark_cache_bytes(264, shares[0] + shares[1])
                .unwrap() as u64
        );
        let scratch = host_facts
            .owners
            .iter()
            .find(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH)
            .expect("v41/engram-uncached-scratch owner");
        assert_eq!(scratch.location, Location::PINNED);
        assert_eq!(
            host_facts.engram_shape.uncached_scratch_per_layer_lane(264),
            2752 * 24 * 264 // 17,436,672 B (~17.4 MB FP8 per layer per lane)
        );
        assert_eq!(
            scratch.bytes,
            host_facts.engram_shape.total_uncached_scratch_bytes(264) as u64
        );

        // Regression checks for Review #1233 [IMPORTANT #4]:
        // 1) Spark requested without a committed Spark grant MUST fail closed inside HostFacts.
        assert!(
            HostFacts::prepare_with_engram_placement(
                &config, &header_refs, prefill, 1, 1, 6, 262144, 16, false, None, false, 256 << 20,
                (512u64 << 30, 480u64 << 30), 0, None, EngramPlacementMode::Spark, false, None,
                Some("control plane not committed"),
            )
            .is_err(),
            "ENGRAM_PLACEMENT=spark without Commit must fail closed in HostFacts"
        );
        // 2) Auto with ENGRAM_WARM=on resolves to Local and keeps spark_engram_active == false
        //    (no pinned THP RowCache or Uncached scratch) even when Spark commits!
        let auto_warm = HostFacts::prepare_with_engram_placement(
            &config, &header_refs, prefill, 1, 1, 6, 262144, 16, false, None, false, 256 << 20,
            (512u64 << 30, 480u64 << 30), 0, None, EngramPlacementMode::Auto, true, Some(&commit), None,
        )
        .unwrap();
        assert!(!auto_warm.spark_engram_active);
        assert_eq!(
            auto_warm.engram_decision.resolved,
            cuteafd_core::remote_arena::ResolvedEngramPlacement::Local
        );
        assert!(auto_warm.owners.iter().all(|o| o.group != OWNER_V41_ENGRAM_UNCACHED_SCRATCH));
        assert_eq!(
            auto_warm.owners.iter().find(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE).unwrap().location,
            Location::HOST
        );
        // 3) Auto with partial scale preload (un-preloaded weights) + Commit resolves to Spark,
        //    unifies spark_engram_active == true, suppresses scale preload, and charges pinned caches.
        let auto_spark = HostFacts::prepare_with_engram_placement(
            &config, &header_refs, prefill, 1, 1, 6, 262144, 16, false, None, false, 256 << 20,
            (512u64 << 30, 480u64 << 30), 8u64 << 30, None, EngramPlacementMode::Auto, false, Some(&commit), None,
        )
        .unwrap();
        assert!(auto_spark.spark_engram_active);
        assert_eq!(
            auto_spark.engram_decision.resolved,
            cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark
        );
        assert_eq!(auto_spark.mapped.preloaded_bytes, 0);
        assert!(auto_spark.owners.iter().any(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH));
    }

    /// Decision #163 A2: Spark RAM admission reserves `remote-arena/kv` (Host Prefix Cache) FIRST
    /// up to its bounded `HOST_CACHE_BYTES` quota, and reserves `remote-arena/engram` SECOND
    /// all-or-nothing from remaining Spark RAM.
    #[test]
    fn v41_hostcache_first_spark_admission_orders_kv_before_engram_with_auto_fallback_and_spark_refusal() {
        use crate::formats::mapped_preload::MappedPlacement;
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, RemoteArenaDecision, RemoteArenaOwner,
            ResolvedEngramPlacement, SparkEngramPlan, ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
            OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
        };

        let ratios: Vec<u64> = (0..40)
            .map(|l| if l < 2 { 0 } else if l < 20 { 2 } else { 1 })
            .collect();
        let config = serde_json::json!({
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "num_attention_heads": 64,
            "head_dim": 512,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "sliding_window": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "compress_ratios": ratios,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "v_head_dim": 128,
            "qk_nope_head_dim": 128,
        });
        let chunk = 256u64 << 20;
        let host_total = 512u64 << 30;
        let auto_kv_quota = resolve_v41_host_cache_quota(
            &config,
            1,
            false,
            None,
            true,
            262_144,
            16,
            host_total,
            chunk,
        )
        .unwrap();
        // Auto quota is bounded by min(required(context, concurrency + 4, 256 MiB), min(host_total/4, 32 GiB)).
        assert!(auto_kv_quota > 0 && auto_kv_quota <= (32u64 << 30));
        assert_eq!(auto_kv_quota % chunk, 0);

        let unpreloaded = MappedPlacement::resolve(4, 2, 6 << 30, 0, 100 << 30)
            .admit_tables(189 << 30);
        let commit = RemoteArenaDecision::Commit;

        // Case 1: Both KV and Engram fit (FP8 & NVFP4) -> both granted, KV accounted first, other_bytes == 0.
        for row_bytes in [ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES] {
            let map = EngramColumnMap::for_v41(row_bytes, 6).unwrap();
            let spacious = [40u64 << 30; 6];
            let plan = plan_spark_remote_arenas(&spacious, auto_kv_quota, &map, 4096).unwrap();
            assert!(plan.kv.per_rank_grant.is_some());
            assert!(plan.engram_granted());
            let grants = plan.two_phase_grants();
            assert_eq!(grants.len(), 2);
            assert_eq!(grants[0].owner, RemoteArenaOwner::Kv);
            assert_eq!(grants[1].owner, RemoteArenaOwner::Engram);
            assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);
            let names: Vec<&str> = plan
                .total_per_rank_accounting
                .named_entries()
                .into_iter()
                .map(|(n, _, _)| n)
                .collect();
            assert_eq!(
                names,
                vec![
                    OWNER_REMOTE_ARENA_KV,
                    OWNER_REMOTE_ARENA_ENGRAM,
                    OWNER_REMOTE_ARENA_REGISTRATION,
                ]
            );
            let auto = resolve_engram_placement_for_spark_plan(
                EngramPlacementMode::Auto,
                false,
                &unpreloaded,
                &plan,
                Some(&commit),
                None,
            )
            .unwrap();
            assert_eq!(auto.resolved, ResolvedEngramPlacement::Spark);
            let explicit = resolve_engram_placement_for_spark_plan(
                EngramPlacementMode::Spark,
                false,
                &unpreloaded,
                &plan,
                Some(&commit),
                None,
            )
            .unwrap();
            assert_eq!(explicit.resolved, ResolvedEngramPlacement::Spark);
        }

        // Case 2: Tight Spark RAM where KV fits and FP8 Engram would fit ONLY if KV were starved.
        // HostCache keeps its full grant; `auto` falls back to `local`; `spark` refuses startup!
        let fp8_map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 6).unwrap();
        let fp8_req = fp8_map.per_rank_accounting(4096).unwrap().total_bytes();
        // Pick a leftover per rank strictly between `fp8_req` and `fp8_req + kv_per_rank_cost`.
        let tight_leftover = fp8_req + (1u64 << 30);
        let tight = [tight_leftover; 6];
        // Use explicit 32 GiB KV quota (~5.334 GiB/rank > 1 GiB slack) so HostCache squeezes Engram out.
        let kv_32g = resolve_v41_host_cache_quota(
            &config,
            1,
            false,
            Some(32u64 << 30),
            true,
            262_144,
            16,
            host_total,
            chunk,
        )
        .unwrap();
        let tight_plan = plan_spark_remote_arenas(&tight, kv_32g, &fp8_map, 4096).unwrap();
        let stripe_set = 6 * cuteafd_core::remote_arena::REMOTE_ARENA_STRIPE_BYTES as u64;
        let expected_kv_32g = (kv_32g / stripe_set) * stripe_set;
        assert!(tight_plan.kv.granted_cluster_bytes <= kv_32g, "HostCache must not exceed quota");
        assert_eq!(tight_plan.kv.granted_cluster_bytes, expected_kv_32g, "HostCache must keep full floored grant");
        assert!(matches!(tight_plan.engram, SparkEngramPlan::Insufficient { .. }));
        assert_eq!(tight_plan.total_per_rank_accounting.other_bytes(), 0);
        assert_eq!(tight_plan.total_per_rank_accounting.engram_bytes, 0);

        let auto_fallback = resolve_engram_placement_for_spark_plan(
            EngramPlacementMode::Auto,
            false,
            &unpreloaded,
            &tight_plan,
            // Even a stale Commit must be ignored because HostCache-first admission left Engram short.
            Some(&commit),
            None,
        )
        .unwrap();
        assert_eq!(auto_fallback.resolved, ResolvedEngramPlacement::Local);
        assert!(auto_fallback.reason.contains("HostCache"), "{}", auto_fallback.reason);

        let spark_refused = resolve_engram_placement_for_spark_plan(
            EngramPlacementMode::Spark,
            false,
            &unpreloaded,
            &tight_plan,
            Some(&commit),
            None,
        )
        .unwrap_err();
        let msg = format!("{spark_refused:#}");
        assert!(
            msg.contains("ENGRAM_PLACEMENT=spark refused") && msg.contains("HostCache"),
            "{msg}"
        );

        // Case 3: Zero KV requested -> exact same tight Spark RAM grants Engram cleanly.
        let zero_kv_quota = resolve_v41_host_cache_quota(
            &config,
            1,
            false,
            None,
            false,
            262_144,
            16,
            host_total,
            chunk,
        )
        .unwrap();
        assert_eq!(zero_kv_quota, 0);
        let zero_kv_plan = plan_spark_remote_arenas(&tight, zero_kv_quota, &fp8_map, 4096).unwrap();
        assert_eq!(zero_kv_plan.kv.per_rank_grant, None);
        assert!(zero_kv_plan.engram_granted());
        assert_eq!(zero_kv_plan.total_per_rank_accounting.other_bytes(), 0);
        let zero_kv_decision = resolve_engram_placement_for_spark_plan(
            EngramPlacementMode::Spark,
            false,
            &unpreloaded,
            &zero_kv_plan,
            Some(&commit),
            None,
        )
        .unwrap();
        assert_eq!(zero_kv_decision.resolved, ResolvedEngramPlacement::Spark);
    }

    /// Item #568: `HostFacts::prepare_with_spark_plan` MUST NOT deduct coordinator-local HostCache
    /// quota (`HOST_CACHE_PLACEMENT=auto` -> `local`, or explicit `local`) from Spark leftover RAM
    /// when planning Spark `remote-arena/engram`, while preserving Decision #163 A2 (`remote-arena/kv`
    /// FIRST, `remote-arena/engram` SECOND) with zero coordinator double-charge under explicit
    /// `HOST_CACHE_PLACEMENT=spark`.
    #[test]
    fn host_facts_prepare_with_spark_plan_does_not_deduct_local_host_cache_from_spark_leftovers() {
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, HostCachePlacementMode, RemoteArenaAccounting,
            RemoteArenaDecision, RemoteArenaOwner, ResolvedEngramPlacement, SparkEngramPlan,
            ENGRAM_FP8_ROW_BYTES,
        };

        let ratios: Vec<u64> = (0..40)
            .map(|l| if l < 2 { 0 } else if l < 20 { 2 } else { 1 })
            .collect();
        let config = serde_json::json!({
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "num_attention_heads": 64,
            "head_dim": 512,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "sliding_window": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "compress_ratios": ratios,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "v_head_dim": 128,
            "qk_nope_head_dim": 128,
        });
        let headers_owned = vec![
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 256,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 8,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 256,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 8,
            },
        ];
        let header_refs: Vec<&crate::SafetensorsTensorMetadata> = headers_owned.iter().collect();
        let prefill = PrefillShape { rows: 2752, waves: 2 };
        let chunk = 256u64 << 20;
        let host_128g = (128u64 << 30, 120u64 << 30);
        let commit = RemoteArenaDecision::Commit;
        // 4 Sparks with 49 GiB/Spark leftover: fits FP8 Engram (~47.25 GiB/Spark) cleanly,
        // yet CANNOT fit Engram if 32 GiB (8 GiB/Spark) HostCache is deducted first (~41 GiB < 47.25 GiB).
        let fp8_4_map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 4).unwrap();
        let engram_per_rank = fp8_4_map.per_rank_accounting(4096).unwrap().total_bytes();
        let tight_4_leftovers = [49u64 << 30; 4];
        assert!(tight_4_leftovers[0] > engram_per_rank);
        assert!(tight_4_leftovers[0] - (8u64 << 30) < engram_per_rank);

        let expected_auto_kv = resolve_v41_host_cache_quota(
            &config, 1, false, None, true, 1_048_576, 64, host_128g.0, chunk,
        )
        .unwrap();
        assert_eq!(expected_auto_kv, 32u64 << 30);

        // 1. HOST_CACHE_PLACEMENT=auto (-> local) and explicit local with HOST_CACHE_BYTES=auto (32 GiB):
        //    ZERO Spark KV deduction, Engram granted on 4 Sparks, AND full 32 GiB local HostCache intact!
        for hc_mode in [HostCachePlacementMode::Auto, HostCachePlacementMode::Local] {
            for engram_mode in [EngramPlacementMode::Auto, EngramPlacementMode::Spark] {
                let facts = HostFacts::prepare_with_spark_plan(
                    &config,
                    &header_refs,
                    prefill,
                    1,
                    1,
                    4,
                    1_048_576,
                    64,
                    false,
                    None,
                    true,
                    chunk,
                    host_128g,
                    0,
                    None,
                    hc_mode,
                    engram_mode,
                    false,
                    Some(&tight_4_leftovers),
                    Some(&commit),
                    None,
                )
                .unwrap();
                assert_eq!(facts.prefix_bytes, 32u64 << 30);
                assert_eq!(
                    facts
                        .owners
                        .iter()
                        .find(|o| o.group == "host prefix cache")
                        .expect("local host prefix cache owner")
                        .bytes,
                    32u64 << 30
                );
                assert_eq!(facts.engram_decision.resolved, ResolvedEngramPlacement::Spark);
                assert!(facts.spark_engram_active);
                let plan = facts.spark_remote_arena_plan.as_ref().unwrap();
                assert_eq!(plan.kv.requested_cluster_bytes, 0);
                assert_eq!(plan.kv.granted_cluster_bytes, 0);
                assert_eq!(plan.kv.per_rank_grant, None);
                assert_eq!(plan.kv.per_rank_accounting, RemoteArenaAccounting::default());
                assert_eq!(plan.kv.per_rank_remaining_bytes, tight_4_leftovers.to_vec());
                assert!(plan.engram_granted());
                let grants = plan.two_phase_grants();
                assert_eq!(grants.len(), 1);
                assert_eq!(grants[0].owner, RemoteArenaOwner::Engram);
                assert_eq!(plan.total_per_rank_accounting.kv_bytes, 0);
                assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);
            }
        }

        // 2. HOST_CACHE_PLACEMENT=spark + HOST_CACHE_BYTES=auto (32 GiB = 8 GiB/Spark):
        //    Decision #163 A2 preserved (KV FIRST, leaving ~41 GiB < 47.25 GiB for Engram),
        //    AND coordinator host RAM is NOT double-charged (prefix_bytes == 0, no host owner).
        let spark_auto = HostFacts::prepare_with_spark_plan(
            &config,
            &header_refs,
            prefill,
            1,
            1,
            4,
            1_048_576,
            64,
            false,
            None,
            true,
            chunk,
            host_128g,
            0,
            None,
            HostCachePlacementMode::Spark,
            EngramPlacementMode::Auto,
            false,
            Some(&tight_4_leftovers),
            Some(&commit),
            None,
        )
        .unwrap();
        assert_eq!(spark_auto.prefix_bytes, 0, "HOST_CACHE_PLACEMENT=spark must not double-charge coordinator RAM");
        assert!(spark_auto.owners.iter().all(|o| o.group != "host prefix cache"));
        assert_eq!(spark_auto.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(!spark_auto.spark_engram_active);
        assert!(
            spark_auto.engram_decision.reason.contains("HostCache"),
            "{}",
            spark_auto.engram_decision.reason
        );
        let spark_plan = spark_auto.spark_remote_arena_plan.as_ref().unwrap();
        assert_eq!(spark_plan.kv.requested_cluster_bytes, 32u64 << 30);
        assert_eq!(spark_plan.kv.granted_cluster_bytes, 32u64 << 30);
        assert_eq!(spark_plan.kv.per_rank_grant.unwrap().bytes, 8usize << 30);
        assert!(matches!(spark_plan.engram, SparkEngramPlan::Insufficient { .. }));
        assert_eq!(spark_plan.two_phase_grants(), vec![spark_plan.kv.per_rank_grant.unwrap()]);

        let spark_err = HostFacts::prepare_with_spark_plan(
            &config,
            &header_refs,
            prefill,
            1,
            1,
            4,
            1_048_576,
            64,
            false,
            None,
            true,
            chunk,
            host_128g,
            0,
            None,
            HostCachePlacementMode::Spark,
            EngramPlacementMode::Spark,
            false,
            Some(&tight_4_leftovers),
            Some(&commit),
            None,
        )
        .unwrap_err();
        let err_msg = format!("{spark_err:#}");
        assert!(
            err_msg.contains("ENGRAM_PLACEMENT=spark refused") && err_msg.contains("HostCache"),
            "{err_msg}"
        );

        // 3. HOST_CACHE_PLACEMENT=auto with >= 256 GiB coordinator RAM (full local Engram preload):
        //    ENGRAM_PLACEMENT=auto stays local while local HostCache remains 32 GiB and Spark KV == 0.
        let preloaded = HostFacts::prepare_with_spark_plan(
            &config,
            &header_refs,
            prefill,
            1,
            1,
            4,
            1_048_576,
            64,
            false,
            None,
            true,
            chunk,
            (512u64 << 30, 480u64 << 30),
            256u64 << 30,
            None,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&tight_4_leftovers),
            Some(&commit),
            None,
        )
        .unwrap();
        assert_eq!(preloaded.prefix_bytes, 32u64 << 30);
        assert_eq!(preloaded.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(!preloaded.spark_engram_active);
        assert!(preloaded.engram_decision.reason.contains("preloaded"));
        let preloaded_plan = preloaded.spark_remote_arena_plan.as_ref().unwrap();
        assert_eq!(preloaded_plan.kv.granted_cluster_bytes, 0);
        assert!(preloaded_plan.engram_granted());

        // 4. Direct HOST_CACHE_PLACEMENT=spark without Spark leftover capacities fails closed.
        assert!(
            HostFacts::prepare_with_spark_plan(
                &config,
                &header_refs,
                prefill,
                1,
                1,
                0,
                1_048_576,
                64,
                false,
                None,
                true,
                chunk,
                host_128g,
                0,
                None,
                HostCachePlacementMode::Spark,
                EngramPlacementMode::Local,
                false,
                None,
                None,
                None,
            )
            .is_err()
        );
    }

    /// RFC #425 R2 §6 G3 & N4: deterministic CPU-only n-gram replay verifying `RowCache`
    /// capacity curve accounting (TOTAL OVER BOTH LAYERS, row data + index/slot metadata)
    /// across both FP8 (264 B) and NVFP4 (144 B).
    #[test]
    fn row_cache_capacity_curve_ngram_replay_accounts_both_layers_and_improves_monotonically() {
        use crate::formats::mapped_table::row_cache::{Lookup, RowCache, RowClass};
        use crate::formats::mapped_table::TableStats;
        use cuteafd_core::remote_arena::{ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES};
        use cuteafd_core::EngramHistory;
        use std::sync::Arc;

        // Build a deterministic Zipf-like multi-turn token corpus (shared system prefix +
        // recurring power-law n-grams across turns) hashed through real `EngramHistory`.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let system_prefix: Vec<Option<u32>> = (0..24).map(|i| Some(100 + i)).collect();
        let mut turns: Vec<Vec<Option<u32>>> = Vec::new();
        for _turn in 0..8 {
            let mut toks = system_prefix.clone();
            for _ in 0..32 {
                // Skewed vocabulary (hot head + medium tail) mimics real n-gram locality.
                let r = next_u64() % 100;
                let id = if r < 60 {
                    (next_u64() % 16) as u32
                } else if r < 90 {
                    16 + (next_u64() % 48) as u32
                } else {
                    64 + (next_u64() % 256) as u32
                };
                toks.push(Some(id));
            }
            turns.push(toks);
        }

        // Precompute real layer-1 and layer-14 distinct row batches per turn.
        let mut turn_layer_rows: Vec<[Vec<u64>; 2]> = Vec::new();
        for turn in &turns {
            let history = EngramHistory::new(2).unwrap();
            let batch = history.prepare(0, turn, turn.len()).unwrap();
            let mut l0 = batch.prefetch_rows(0).unwrap();
            let mut l1 = batch.prefetch_rows(1).unwrap();
            l0.sort_unstable();
            l0.dedup();
            l1.sort_unstable();
            l1.dedup();
            turn_layer_rows.push([l0, l1]);
        }

        let per_slot_meta = std::mem::size_of::<[u64; 4]>() + 4 + 2 * 17; // Slot(32)+4+34 = 70 B
        let shares = [128usize, 64usize]; // min capacity per layer = 192

        for row_bytes in [ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES] {
            let bytes_per_slot = row_bytes + per_slot_meta;
            // Four total-over-both-layers budgets from tight (just above shares) to spacious.
            let total_budgets: [usize; 4] = [
                2 * 256 * bytes_per_slot,
                2 * 512 * bytes_per_slot,
                2 * 1536 * bytes_per_slot,
                2 * 8192 * bytes_per_slot,
            ];
            let mut prev_hit_rate = -1.0f64;
            let mut prev_evictions = u64::MAX;
            let mut first_hit_rate = 0.0f64;
            let mut last_hit_rate = 0.0f64;

            for (idx, &total_budget) in total_budgets.iter().enumerate() {
                let per_layer_budget = total_budget / 2;
                let per_layer_slots = per_layer_budget / bytes_per_slot;
                assert!(per_layer_slots >= shares[0] + shares[1]);
                // Exact total-over-both-layers accounting (data + metadata).
                let total_accounted = 2 * RowCache::host_bytes_for_capacity(row_bytes, per_layer_slots);
                assert!(total_accounted <= total_budget);
                assert_eq!(total_accounted, 2 * per_layer_slots * bytes_per_slot);

                let stats = [Arc::new(TableStats::default()), Arc::new(TableStats::default())];
                let caches = [
                    RowCache::with_capacity(row_bytes, per_layer_slots, shares, Arc::clone(&stats[0])).unwrap(),
                    RowCache::with_capacity(row_bytes, per_layer_slots, shares, Arc::clone(&stats[1])).unwrap(),
                ];
                let dummy = vec![0x5Au8; row_bytes];
                for layer_rows in &turn_layer_rows {
                    for layer in 0..2 {
                        // Replay in chunks fitting `shares[0]` (prefill share) just like lookahead/gather.
                        for chunk in layer_rows[layer].chunks(shares[0]) {
                            let (mut pins, lookups) = caches[layer].acquire_demand(chunk, RowClass::Prefill);
                            for lookup in lookups {
                                if let Lookup::Fill(slot) = lookup {
                                    pins.publish(slot, &[&dummy]).unwrap();
                                }
                            }
                        }
                    }
                }
                let snaps = [stats[0].snapshot(), stats[1].snapshot()];
                let demand_rows = snaps[0].demand_rows + snaps[1].demand_rows;
                let demand_hits = snaps[0].demand_hit_rows + snaps[1].demand_hit_rows;
                let evictions = snaps[0].cache_evictions + snaps[1].cache_evictions;
                assert!(demand_rows > 0 && demand_hits <= demand_rows);
                let hit_rate = demand_hits as f64 / demand_rows as f64;
                assert!(
                    hit_rate + 1e-12 >= prev_hit_rate,
                    "row_bytes={row_bytes}: hit_rate decreased from {prev_hit_rate} to {hit_rate}"
                );
                assert!(
                    evictions <= prev_evictions,
                    "row_bytes={row_bytes}: evictions increased from {prev_evictions} to {evictions}"
                );
                if idx == 0 {
                    first_hit_rate = hit_rate;
                }
                last_hit_rate = hit_rate;
                prev_hit_rate = hit_rate;
                prev_evictions = evictions;
            }
            assert!(
                last_hit_rate > first_hit_rate,
                "row_bytes={row_bytes}: larger RowCache must strictly improve hit rate ({first_hit_rate:.3} -> {last_hit_rate:.3})"
            );
        }
    }

    #[test]
    fn v41_spark_leftover_caps_carveout_to_expert_residency() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_v41_snapshot(dir.path());
        let catalog = crate::read_expert_catalog(dir.path())?;
        let spark_reserve = crate::placement::reserve::spark();
        let avail = 120u64 << 30;
        let carveout = 2_143_289_344u64;
        let io = 512u64 << 20;

        // 1. Empty selection (resident == 0): carveout credit MUST be 0 (never inflate leftover),
        //    while the fixed base Spark runtime reserve (`spark_runtime_reserve_bytes(0)`) still applies.
        let empty = v41_spark_leftover_bytes(
            &catalog,
            &[(avail, carveout); 4],
            &[],
            2,
            io,
            &[],
        )?;
        let base_runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
            .ok_or_else(|| anyhow::anyhow!("base runtime reserve overflow"))?;
        let expected_empty = avail - base_runtime - spark_reserve - io;
        assert_eq!(empty, vec![expected_empty; 4]);
        // Also explicitly check empty selection with carveout == 0 gives identical leftover (0 carveout credit).
        let empty_zero_carveout = v41_spark_leftover_bytes(
            &catalog,
            &[(avail, 0); 4],
            &[],
            2,
            io,
            &[],
        )?;
        assert_eq!(empty, empty_zero_carveout);

        // 2. Partial residency (resident < carveout): carveout credit is capped at resident, so
        //    surplus carveout NEVER inflates ThpHostArena-usable leftover.
        let one_layer_layers = [0usize];
        let one_layer_working = crate::placement::SparkWorkingSet {
            rtx_layers: Vec::new(),
            spark_layers: one_layer_layers.to_vec(),
            spark_ranks: 4,
            prefill_lanes: 2,
        };
        let one_layer_resident = crate::placement::SparkAssignment::resident_from_catalog(
            &catalog,
            &one_layer_working,
            0,
            crate::placement::SparkResidentLayout::Native { world: 4, rank: 0 },
        )?
        .resident_bytes;
        assert!(one_layer_resident > 0);
        let huge_carveout = one_layer_resident + (4u64 << 30);
        let one_layer_runtime =
            cuteafd_core::memory_layout::spark_runtime_reserve_bytes(one_layer_resident)
                .ok_or_else(|| anyhow::anyhow!("runtime reserve overflow"))?;
        let partial = v41_spark_leftover_bytes(
            &catalog,
            &[(avail, huge_carveout); 4],
            &one_layer_layers,
            2,
            io,
            &[],
        )?;
        // With carveout >= resident, resident_from_available == 0 (never negative / never inflating avail).
        let expected_partial = avail - one_layer_runtime - spark_reserve - io;
        assert_eq!(partial[0], expected_partial);

        // 3. Full residency (resident > carveout): carveout credit equals full carveout.
        let all_layers: Vec<usize> = (0..40).collect();
        let full_with_carveout = v41_spark_leftover_bytes(
            &catalog,
            &[(avail, carveout); 4],
            &all_layers,
            2,
            io,
            &[],
        )?;
        let full_no_carveout = v41_spark_leftover_bytes(
            &catalog,
            &[(avail, 0); 4],
            &all_layers,
            2,
            io,
            &[],
        )?;
        for rank in 0..4 {
            assert_eq!(full_with_carveout[rank] - full_no_carveout[rank], carveout);
        }
        Ok(())
    }

    #[test]
    fn v41_spark_leftover_zeroes_carveout_on_explicit_cap_or_carveout_off() -> anyhow::Result<()> {
        use crate::plan::layout::LayoutOptions;

        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_v41_snapshot(dir.path());
        let catalog = crate::read_expert_catalog(dir.path())?;
        let all_layers: Vec<usize> = (0..40).collect();

        // Default LayoutOptions carries separate (MemAvailable, carveout) from the serving census.
        let default_opts = LayoutOptions::default();
        let default_parts = default_opts.spark_capacity_parts(4);
        assert_eq!(default_parts.len(), 4);
        assert!(default_parts[1].1 > 0, "dodo census carveout should be nonzero");

        // Explicit spark_allocation_budget_bytes (SPARK_MEMORY_CAP) zeroes carveout (no double credit).
        let cap = 110u64 << 30;
        let capped_opts = LayoutOptions {
            spark_allocation_budget_bytes: Some(cap),
            ..Default::default()
        };
        assert_eq!(capped_opts.spark_capacity_parts(4), vec![(cap, 0); 4]);

        // Explicit spark_bytes override zeroes carveout.
        let legacy_capped = LayoutOptions {
            spark_bytes: cap,
            ..Default::default()
        };
        assert_eq!(legacy_capped.spark_capacity_parts(4), vec![(cap, 0); 4]);

        // Direct spark_rank_bytes override without matching spark_rank_parts zeroes carveout.
        let direct_override = LayoutOptions {
            spark_rank_bytes: vec![cap; 4],
            ..Default::default()
        };
        assert_eq!(direct_override.spark_capacity_parts(4), vec![(cap, 0); 4]);

        // Carveout-off parts ((avail, 0)) reduce leftover by exactly carveout compared to (avail, carveout).
        let carveout_off_parts: Vec<(u64, u64)> =
            default_parts.iter().map(|&(avail, _)| (avail, 0)).collect();
        let with_carveout = v41_spark_leftover_bytes(&catalog, &default_parts, &all_layers, 2, 0, &[])?;
        let without_carveout =
            v41_spark_leftover_bytes(&catalog, &carveout_off_parts, &all_layers, 2, 0, &[])?;
        for rank in 0..4 {
            assert_eq!(with_carveout[rank] - without_carveout[rank], default_parts[rank].1);
        }
        Ok(())
    }

    #[test]
    fn v41_spark_leftover_deducts_vision_by_physical_host_identity() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_v41_snapshot(dir.path());
        let catalog = crate::read_expert_catalog(dir.path())?;
        let headers: Vec<&crate::SafetensorsTensorMetadata> =
            catalog.tensors().iter().map(|t| &t.metadata).collect();
        let expected_vision =
            crate::placement::families::deepseek_v41::weight_layout::vision_layout_from_headers(
                headers.iter().copied(),
            )?
            .bytes() as u64
            + crate::placement::families::deepseek_v41::resident::vision_scratch_bytes()
            + crate::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES;
        let vision_bytes = v41_spark_vision_bytes_from_headers(headers.iter().copied())?;
        assert_eq!(vision_bytes, expected_vision);
        assert!(vision_bytes > (2u64 << 30));

        let expert_peers: Vec<String> = [
            "10.55.0.1:19441",
            "10.55.0.2:19441",
            "10.55.0.3:19441",
            "10.55.0.4:19441",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        // Lane A expert peer matches Lane B vision peer and hostname vision peer.
        assert_eq!(
            map_vision_peers_to_spark_ranks(&expert_peers, Some("10.55.1.1:19541"))?,
            vec![0]
        );
        assert_eq!(
            map_vision_peers_to_spark_ranks(&expert_peers, Some("OSTRICH:19541"))?,
            vec![0]
        );
        // Multi-replica deduplicated across Lane B + hostname.
        assert_eq!(
            map_vision_peers_to_spark_ranks(
                &expert_peers,
                Some("10.55.1.1:19541,dodo:19541,ostrich:19541")
            )?,
            vec![0, 1]
        );
        // Idle non-expert Spark (rhea / 10.55.1.5) outside the 4-Spark expert pool deducts 0 from ranks 0..4.
        assert_eq!(
            map_vision_peers_to_spark_ranks(&expert_peers, Some("rhea:19541,10.55.1.5:19541"))?,
            Vec::<usize>::new()
        );
        // None returns no ranks; empty or malformed explicit --vision-peers fails closed.
        assert_eq!(map_vision_peers_to_spark_ranks(&expert_peers, None)?, Vec::<usize>::new());
        assert!(map_vision_peers_to_spark_ranks(&expert_peers, Some("")).is_err());
        assert!(map_vision_peers_to_spark_ranks(&expert_peers, Some(":19541")).is_err());

        // Leftover deduction applies ONLY to matched vision-hosting ranks.
        let parts = vec![(120u64 << 30, 0); 4];
        let all_layers: Vec<usize> = (0..40).collect();
        let baseline = v41_spark_leftover_bytes(&catalog, &parts, &all_layers, 2, 0, &[])?;
        let with_vision = v41_spark_leftover_bytes(
            &catalog,
            &parts,
            &all_layers,
            2,
            0,
            &[vision_bytes, 0, vision_bytes, 0],
        )?;
        assert_eq!(baseline[0] - with_vision[0], vision_bytes);
        assert_eq!(baseline[1], with_vision[1]);
        assert_eq!(baseline[2] - with_vision[2], vision_bytes);
        assert_eq!(baseline[3], with_vision[3]);
        Ok(())
    }

    #[test]
    fn explicit_spark_refuses_nonzero_mapped_scale_preload_gib() -> anyhow::Result<()> {
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, HostCachePlacementMode, RemoteArenaDecision,
            ResolvedEngramPlacement,
        };

        let ratios: Vec<u64> = (0..40)
            .map(|l| if l < 2 { 0 } else if l < 20 { 2 } else { 1 })
            .collect();
        let config = serde_json::json!({
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "num_attention_heads": 64,
            "head_dim": 512,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "sliding_window": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "compress_ratios": ratios,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "v_head_dim": 128,
            "qk_nope_head_dim": 128,
        });
        let non_strided = vec![
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 256,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 8,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 256,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 8,
            },
        ];
        let strided = vec![
            crate::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.strided_0".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 264],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 264,
            },
            crate::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.strided_0".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 264],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 264,
            },
        ];
        let non_strided_refs: Vec<&crate::SafetensorsTensorMetadata> = non_strided.iter().collect();
        let strided_refs: Vec<&crate::SafetensorsTensorMetadata> = strided.iter().collect();
        let prefill = PrefillShape { rows: 2752, waves: 2 };
        let host_512g = (512u64 << 30, 480u64 << 30);
        let leftovers = [50u64 << 30; 6];
        let commit = RemoteArenaDecision::Commit;

        // 1. Explicit ENGRAM_PLACEMENT=spark with any nonzero MAPPED_SCALE_PRELOAD_GIB refuses with typed error.
        for cap in [1u64, 6u64 << 30, 189u64 << 30] {
            let err = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
                256 << 20, host_512g, cap, None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Spark, false, Some(&leftovers), Some(&commit), None,
            )
            .unwrap_err();
            assert_eq!(
                err.downcast_ref::<SparkEngramPreloadConflict>(),
                Some(&SparkEngramPreloadConflict { preload_cap_bytes: cap }),
                "cap={cap}"
            );
        }

        // 2. Local non-strided checkpoint honors scale-only (6 GiB) and full-table (200 GiB) preload.
        let local_scales = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, 6u64 << 30, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert!(local_scales.mapped.preloaded_bytes > 0);
        assert!(!local_scales.mapped.tables_preloaded());
        let local_full = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, 200u64 << 30, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert!(local_full.mapped.tables_preloaded());

        // 3. Local strided checkpoint (#16840 contract): scale-only cap stays 0; >= 189 GiB preloads full tables.
        let strided_scales = HostFacts::prepare_with_spark_plan(
            &config, &strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, 6u64 << 30, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert_eq!(strided_scales.mapped.preloaded_bytes, 0);
        assert!(!strided_scales.mapped.tables_preloaded());
        let strided_full = HostFacts::prepare_with_spark_plan(
            &config, &strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, 200u64 << 30, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert!(strided_full.mapped.tables_preloaded());
        assert!(strided_full.mapped.preloaded_bytes >= (185u64 << 30));

        // 4. ENGRAM_PLACEMENT=auto selecting Spark offload (when tables are un-preloaded) logs suppression
        //    to preloaded_bytes = 0 instead of refusing, while full-table preload stays Local.
        let auto_spark = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, 6u64 << 30, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, Some(&leftovers), Some(&commit), None,
        )?;
        assert_eq!(auto_spark.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(auto_spark.mapped.preloaded_bytes, 0);
        assert!(
            auto_spark.mapped.reason.contains("suppressed by ENGRAM_PLACEMENT=spark"),
            "{}",
            auto_spark.mapped.reason
        );

        let auto_preloaded = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, prefill, 1, 1, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, 200u64 << 30, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, Some(&leftovers), Some(&commit), None,
        )?;
        assert_eq!(auto_preloaded.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(auto_preloaded.mapped.tables_preloaded());
        Ok(())
    }

    #[test]
    fn evaluate_spark_engram_candidate_promotes_only_qualified_cell1() {
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, RemoteArenaDecision, ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
        };

        assert_eq!(QUALIFIED_AUTO_ENGRAM_TOPOLOGIES, &[(1, 4)]);

        // Qualified Cell 1: 1xRTX + 4xSpark, FP8 / StridedPLE (264 B/row, non-NVFP4, non-EXL3).
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Auto,
                ENGRAM_FP8_ROW_BYTES,
                false,
                false,
                1,
                4,
            ),
            (Some(RemoteArenaDecision::Commit), None)
        );

        // Unqualified topologies stay Local with explicit typed reason.
        for (rtx, sparks) in [(2, 4), (1, 6), (2, 6), (1, 3), (2, 3), (1, 2)] {
            let (decision, reason) = evaluate_spark_engram_candidate(
                EngramPlacementMode::Auto,
                ENGRAM_FP8_ROW_BYTES,
                false,
                false,
                rtx,
                sparks,
            );
            assert!(decision.is_none(), "{rtx}xRTX+{sparks}xSpark must stay Local");
            let reason = reason.expect("unqualified topology must provide explicit reason");
            assert!(
                reason.contains(&format!("{rtx}xRTX+{sparks}xSpark"))
                    && reason.contains("not yet hardware-qualified")
                    && reason.contains("1xRTX+4xSpark"),
                "unexpected reason for {rtx}xRTX+{sparks}xSpark: {reason}"
            );
        }

        // Unqualified encodings stay Local with explicit typed reason, even on 1xRTX + 4xSpark.
        let (nvfp4_dec, nvfp4_reason) = evaluate_spark_engram_candidate(
            EngramPlacementMode::Auto,
            ENGRAM_NVFP4_ROW_BYTES,
            true,
            false,
            1,
            4,
        );
        assert!(nvfp4_dec.is_none());
        assert!(nvfp4_reason.unwrap().contains("NVFP4"));

        let (exl3_dec, exl3_reason) = evaluate_spark_engram_candidate(
            EngramPlacementMode::Auto,
            ENGRAM_FP8_ROW_BYTES,
            false,
            true,
            1,
            4,
        );
        assert!(exl3_dec.is_none());
        assert!(exl3_reason.unwrap().contains("EXL3"));

        let (odd_dec, odd_reason) = evaluate_spark_engram_candidate(
            EngramPlacementMode::Auto,
            512,
            false,
            false,
            1,
            4,
        );
        assert!(odd_dec.is_none());
        assert!(odd_reason.unwrap().contains("unqualified Engram encoding (512 B/row)"));

        // 0 Sparks defers cleanly to resolve_engram_placement's "no Spark ranks available".
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Auto,
                ENGRAM_FP8_ROW_BYTES,
                false,
                false,
                1,
                0,
            ),
            (None, None)
        );

        // Explicit Spark/Local override regardless of cell qualification.
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Spark,
                ENGRAM_NVFP4_ROW_BYTES,
                true,
                false,
                2,
                6,
            ),
            (Some(RemoteArenaDecision::Commit), None)
        );
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Local,
                ENGRAM_FP8_ROW_BYTES,
                false,
                false,
                1,
                4,
            ),
            (None, None)
        );
    }
}
