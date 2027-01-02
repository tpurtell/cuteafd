//! V4.1 physical component composition and the shared plan/serve assembler.
//!
//! Offline `cuteafd plan --layout` and live serving admission prepare these
//! facts once and admit a single typed request. Loading provenance never
//! changes an owner's charge or its activation; the executor consumes the
//! admitted owners and never samples free memory again.
use super::{DraftInventory, ExpertCost};
use cuteafd_core::memory_layout::ItemLifetime;
use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Demand, placement::FfnMode, placement::LayerMode, placement::MovableId, placement::ResidentWeights, placement::planner::*};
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
    pub arena: Option<(cuteafd_loader_placement::serving_capacity::WeightArenaLayout, MemoryKind)>,
    /// Every device allocation behind `bytes`, so the plan charges the driver's rounding of each; empty when the
    /// owner is not listed.
    pub requests: Vec<u64>,
}

impl Owner {
    /// Retained weights: the allocation and its resident-weight ledger agree.
    pub fn weights(gpu: u8, category: Category, group: impl Into<String>, bytes: u64) -> Self {
        Self { resident: bytes, ..Self::charged(gpu, category, group, bytes) }
    }

    /// One preplanned weight arena on `gpu`, live from Load for the whole run.
    pub fn arena(gpu: u8, layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout, kind: MemoryKind) -> Self {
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
            requests: Vec::new(),
        }
    }

    /// `count` equal device allocations make up this owner.
    pub fn split(self, count: u64) -> Self {
        assert!(count > 0 && self.bytes % count == 0, "{}: {} B in {count} equal allocations", self.group, self.bytes);
        Self { requests: vec![self.bytes / count; count as usize], ..self }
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
            requests: demand.requests.clone(),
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
    /// True for named physical driver occupancy (context, loaded modules) that
    /// persists under a policy reserve override.
    pub physical: bool,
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
    buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode) -> Result<Opaque, Refusal> {
    Ok(graph_allowance_for_layout(ranks, rank, lanes, decode_rows, decode_graphs, buckets, false)?.0)
}

/// V4.1 keeps the 20/20 encoder-decoder source assignment when splitting heads.
pub fn graph_allowance_for_layout(ranks: usize, rank: usize, lanes: u8, decode_rows: u32, decode_graphs: bool,
    buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode, dual_attention: bool)
    -> Result<(Opaque, Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>), Refusal> {
    use cuteafd_loader_placement::placement::graph_reserve::v41_buckets;
    let buckets = v41_buckets(buckets, decode_graphs, decode_rows).map_err(Refusal::InvalidFact)?;
    let layout = crate::serving_capacity::V41GraphLayout { ranks, lanes, dual: dual_attention.then_some((20, 20)) };
    let resolved = layout.reserve(rank, decode_rows, decode_graphs, buckets)
        .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
    let warning = layout.dual_warning(rank, decode_rows, &resolved);
    Ok((graph_owner(rank, resolved), warning))
}

/// Keep the same arena owner when the native route has additional measured captures.
pub fn graph_owner(rank: usize, resolved: cuteafd_loader_placement::placement::graph_reserve::Resolved) -> Opaque {
    Opaque {
        location: Location::coordinator(rank as u8),
        bytes: resolved.bytes,
        // A configured budget, not a census estimate: it is never "assumed".
        basis: Basis::Calibrated,
        lifetime: Lifetime { first: Phase::Ready, last: Phase::Growth },
        source: cuteafd_loader_placement::placement::graph_reserve::source(&format!("v41.graphs.{rank}")),
        physical: false,
    }
}

/// [`graph_allowance`] is a census of FP8 graphs. An EXL3 layer captures more launches (`wo_a` 41 instead of 2).
/// The peaks are from the first starts of the two 1214 quants with one request at a time (#887).
pub fn exl3_graphs_measured_serially(catalog: &cuteafd_loader_placement::OfficialV41Catalog, ranks: usize,
    decode_graphs: bool) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    let detail = if ranks == 1 {
        "EXL3 decode graphs peaked at 936 MiB with one request at a time; parallel requests are not measured and may need more"
    } else {
        "EXL3 decode graphs peaked at 864 MiB on RTX 0 and 878 MiB on RTX 1 with one request at a time and 32K context; \
         parallel requests are not measured and may need more"
    };
    (decode_graphs && !catalog.exl3_core().is_empty()).then(|| cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "graph_reserve", "deepseek_v41", format!("{ranks}xRTX EXL3"), detail))
}

/// Component identities used by calibrated/offline reconciliation. Live startup
/// represents the entire pre-weight base as one protected sampled allowance.
pub const CONTEXT_OWNER: &str = "CUDA context";
pub const MODULE_OWNER: &str = "module images";
pub const RUNTIME_OWNERS: [&str; 2] = [CONTEXT_OWNER, MODULE_OWNER];
/// What the native library's modules take on each SM120 card before any weight loads. Over 150 V4.1 samples from
/// 13 to 16 December 2026 all had exactly this, on one and two RTX, for MXFP4 and EXL3, with and without the drafter (#899).
pub const MODULE_BYTES: u64 = 82 << 20;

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
/// handles, stream slabs, page tables and arena tails) is priced, so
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
        && owner.lifetime.contains(Phase::Ready, facts.phase_order)) {
        if cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source) {
            predicted = predicted.checked_add(owner.bytes).ok_or(Refusal::Overflow("V4.1 sampled base check"))?;
        } else if owner.source.starts_with(super::streams::STREAM_SLABS)
            || owner.source.starts_with(super::streams::LATE_STREAM_SLABS) {
            // Measured plans have already removed the driver and any staged prefix slabs.
            // The late namespace includes both the replica bank and its producer passes.
            others = others.checked_add(owner.bytes).ok_or(Refusal::Overflow("V4.1 Ready stream slabs"))?;
        }
    }
    others = others.checked_add(facts.table_bytes_at(location, Phase::Ready)?)
        .ok_or(Refusal::Overflow("V4.1 Ready page tables"))?;
    for owner in facts.allocation_granularity.iter().filter(|owner| owner.location == location) {
        others = others.checked_add(owner.bytes()?).ok_or(Refusal::Overflow("V4.1 arena-tail check"))?;
    }
    Ok((predicted, used.saturating_sub(others)))
}

const RDMA_RINGS: &str = "transport/rdma-rings";

/// Match planner::validate_owners precedence. A physical owner can shadow a
/// group or allowance of the same name. Only defer an entire shared backing
/// when every member belongs to the rings.
fn is_ring_backing(facts: &Facts, id: &str) -> bool {
    let ring = |a: &Allocation| a.location == Location::PINNED && a.group == RDMA_RINGS && a.view.is_none();
    if let Some(owner) = facts.allocations.iter().chain(&facts.deferred)
        .chain(facts.sequential.iter().flat_map(|group| &group.members))
        .find(|a| a.id == id && a.view.is_none())
    {
        return ring(owner);
    }
    if let Some(group) = facts.sequential.iter().find(|group| group.id == id) {
        return !group.members.is_empty() && group.members.iter().all(ring);
    }
    id == RDMA_RINGS && facts.allowances.iter().any(|a| a.location == Location::PINNED && a.source == id)
}

/// When the coordinator samples device use relative to Spark endpoint creation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparkBootstrap {
    Pending,
    Complete,
}

/// The Ready-resident device owners no allocator ledger row can see: the
/// sampled runtime base (or its offline components), the SM120 library owners that
/// `serving::blas_occupancy` charges as occupancy, and the driver's page
/// tables and arena tails. A pre-pool measurement subtracts these named bytes
/// before it calls the rest unattributed (#1634).
///
/// KV comes after this measurement. Single RTX also bootstraps Spark links
/// later, whereas TP2 has already opened them on the second device. Subtract
/// only page tables present in the sample, leaving the Ready plan intact.
pub fn untracked_ready_owners(facts: &Facts, gpu: u8, bootstrap: SparkBootstrap) -> Result<u64, Refusal> {
    let location = Location::coordinator(gpu);
    let mut total = 0u64;
    for allocation in &facts.allocations {
        if allocation.location != location || allocation.view.is_some()
            || allocation.category == Category::Kv
            || !allocation.lifetime.contains(Phase::Ready, facts.phase_order)
            || !(RUNTIME_OWNERS.contains(&allocation.group.as_str())
                || allocation.group == PREFIX_MAPPING
                || allocation.group.starts_with(serving::CUBLAS_HANDLE_OWNER)
                || allocation.group.starts_with(serving::BLAS_INITIALIZATION_OWNER))
        {
            continue;
        }
        total = total.checked_add(allocation.bytes).ok_or(Refusal::Overflow("V4.1 untracked owners"))?;
    }
    for owner in facts.allowances.iter().filter(|owner| owner.location == location
        && owner.lifetime.contains(Phase::Ready, facts.phase_order)
        && cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)) {
        total = total.checked_add(owner.bytes).ok_or(Refusal::Overflow("V4.1 sampled untracked owners"))?;
    }
    let tables = match bootstrap {
        SparkBootstrap::Complete => facts.table_bytes_at(location, Phase::Ready)?,
        SparkBootstrap::Pending => facts.table_bytes_matching(location, Phase::Ready,
            |mapping| !is_ring_backing(facts, &mapping.backing))?,
    };
    total = total.checked_add(tables).ok_or(Refusal::Overflow("V4.1 pre-pool page tables"))?;
    total.checked_add(pre_pool_tails(facts, gpu)?).ok_or(Refusal::Overflow("V4.1 untracked arena tail"))
}

/// The planned driver rounding of one GPU's allocations that exist before the KV pool does.
pub fn pre_pool_tails(facts: &Facts, gpu: u8) -> Result<u64, Refusal> {
    facts.allocation_granularity.iter().filter(|tail| tail.location == Location::coordinator(gpu)
        && tail.lifetime.contains(Phase::Ready, facts.phase_order) && !tail.id.starts_with(KV_OWNERS))
        .try_fold(0u64, |sum, tail| sum.checked_add(tail.bytes()?).ok_or(Refusal::Overflow("V4.1 planned tails")))
}

/// Ids of the pool's own owners and tails.
const KV_OWNERS: &str = "v41.kv.";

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
            && cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source))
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
            out.extend(request_list_tail(&id, owner.location, owner.lifetime, owner.requests.clone(), maximum)?);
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
        .map(|opaque| {
            let allowance = Allowance {
                location: opaque.location,
                bytes: opaque.bytes,
                lifetime: opaque.lifetime,
                source: opaque.source.clone(),
                assumed: matches!(opaque.basis, Basis::Estimated),
            };
            Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(opaque.bytes, maximum),
                kind: if opaque.physical {
                    ComponentKind::PhysicalAllowance(allowance)
                } else {
                    ComponentKind::Allowance(allowance)
                },
            }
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
    crate::serving_capacity::deepseek_v41_cache_requests(geometry.ranks.len(), slots, replicated).into_iter()
        .enumerate().map(|(gpu, requests)| {
            let location = Location::coordinator(gpu as u8);
            let owner = |id: String, bytes, group: &str|
                Allocation::buffer(id, location, bytes, Lifetime::TARGET, Category::Kv, group);
            let fixed = requests.iter().filter(|request| request.pages.is_none())
                .flat_map(|request| vec![request.bytes; request.count as usize]).collect::<Vec<_>>();
            let bytes = fixed.iter().sum();
            let id = format!("v41.kv.fixed.{gpu}");
            let mut out = vec![byte_component(owner(id.clone(), bytes,
                "window state, table headers and compressor carry"), ByteCurve::fixed(bytes, maximum), maximum)?];
            out.extend(request_list_tail(&id, location, Lifetime::TARGET, fixed, maximum)?);
            // Each page table and record plane is one allocation over the pool and the private tails.
            for (index, request) in requests.iter().enumerate() {
                let Some((ratio, most)) = request.pages else { continue };
                let per_group = request.count.checked_mul(request.bytes).and_then(|n| n.checked_mul(ratio))
                    .ok_or(Refusal::Overflow("V4.1 cache group"))?;
                let cap = (most / ratio).min(maximum.saturating_add(tails)).max(1);
                let mut curve = bounded_curve(per_group, tails, cap, maximum)?;
                for piece in &mut curve.0 {
                    piece.granularity = SM120_ALLOCATION_GRANULARITY_BYTES;
                    piece.backings = request.count;
                }
                out.push(byte_component(owner(format!("v41.kv.paged.{gpu}.{index}"), per_group,
                    if most == u64::MAX { "records with active and retained tails" } else { "source page tables" }),
                    curve, maximum)?);
            }
            Ok(out)
        }).collect()
}

pub const KV_PLANE_ALIGNMENT: &str = "dmabuf KV plane alignment";
pub const PREFIX_MAPPING: &str = "pinned host prefix mapping";

/// Replace only the portable tables of the retained prefix slabs. The rest
/// must round together again, not lose a proportion of the shared tail.
pub fn adopt_prefix_mapping(facts: &mut Facts, payload: u64, charges: &[u64]) -> Result<(), Refusal> {
    let mut slabs = facts.allocations.iter().filter(|a| a.location == Location::PINNED
        && a.group == "host prefix cache" && a.category == Category::Prefix);
    let slab = slabs.next().ok_or_else(|| invalid("missing V4.1 prefix slabs"))?;
    if slabs.next().is_some() || payload == 0 || slab.bytes != payload || slab.view.is_some()
        || !(1..=2).contains(&charges.len()) {
        return Err(invalid("V4.1 prefix mapping differs from admitted slabs"));
    }
    let id = slab.id.clone();
    let slab_lifetime = slab.lifetime;
    let tables = facts.driver_page_tables.iter().filter(|m| m.backing == id).collect::<Vec<_>>();
    if tables.len() != charges.len() || !(0..charges.len()).all(|gpu| tables.iter().any(|table|
        table.location == Location::coordinator(gpu as u8) && table.mapped_bytes == payload
        && table.lifetime == slab_lifetime && table.model == DriverPageTableModel::Sm120Portable)) {
        return Err(invalid("V4.1 prefix mapping rank or extent mismatch"));
    }
    // Slabs are staged after Load. Splitting a shared page-table block
    // can increase the charge, but cannot change the completed Load peak.
    facts.driver_page_tables.retain(|m| m.backing != id);
    for (gpu, &charge) in charges.iter().enumerate() {
        if charge == 0 { continue; }
        facts.allocations.push(Allocation::buffer(format!("v41.prefix.mapping.{gpu}"),
            Location::coordinator(gpu as u8), charge, Lifetime::TARGET, Category::Runtime, PREFIX_MAPPING));
    }
    Ok(())
}

/// One coordinator GPU's measured pre-pool device state that no allocator
/// ledger row and no named owner prices (#1634).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeasuredOccupancy {
    pub gpu: u8,
    /// Extra SM120 backing for the live and pending requests after excluding
    /// independently charged arena tails.
    pub backing: u64,
    /// Raw KV requests, including any source export alignment.
    pub cache_raw: u64,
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
    measured: impl Fn(u64) -> Result<Vec<MeasuredOccupancy>, Refusal>,
) -> Result<AdoptedPool, Refusal> {
    let tails = slots
        .checked_add(retained_turns.checked_mul(2).ok_or(Refusal::Overflow("V4.1 retained turns"))?)
        .ok_or(Refusal::Overflow("V4.1 private tails"))?;
    let maximum = maximum_pool_tokens.div_ceil(plan.pool_page_rows);
    // The measurement prices every cache request itself, so the owners return to their requested bytes.
    let mut owners = cache_owners(config, gpus, slots, tails, replicated, maximum)?;
    for components in &mut owners {
        components.retain(|component| !matches!(component.kind, ComponentKind::AllocationGranularity(_)));
        for piece in components.iter_mut().flat_map(|component| &mut component.bytes.0) { piece.granularity = 1; }
    }
    let limits = plan.facts.allocations.iter().filter(|a| a.group == KV_PLANE_ALIGNMENT)
        .map(|a| (a.location, a.bytes)).collect::<Vec<_>>();
    refit_pool(plan, &owners, tails, |facts, groups, logical| {
        let records = measured(groups)?;
        if records.len() != gpus || records.iter().enumerate().any(|(gpu, r)| r.gpu as usize != gpu) {
            return Err(invalid("V4.1 measurement rank mismatch"));
        }
        // A fixed maximum alignment plus page-dependent raw backing would
        // count some padding twice and could make the search nonmonotonic.
        for (record, &bytes) in records.iter().zip(logical) {
            let location = Location::coordinator(record.gpu);
            let pad = record.cache_raw.checked_sub(bytes).ok_or_else(|| invalid("V4.1 cache request shortfall"))?;
            let mut matching = limits.iter().filter(|(loc, _)| *loc == location);
            let Some(&(_, limit)) = matching.next() else {
                if pad != 0 { return Err(invalid("unadmitted V4.1 cache alignment")); }
                continue;
            };
            if matching.next().is_some() || pad == 0 || pad > limit {
                return Err(invalid("invalid V4.1 cache alignment"));
            }
            let owner = facts.allocations.iter_mut().find(|a| a.location == location
                && a.group == KV_PLANE_ALIGNMENT).ok_or_else(|| invalid("missing V4.1 cache alignment"))?;
            owner.bytes = pad;
            owner.shape = vec![pad];
        }
        install_measurements(facts, &records);
        Ok(())
    })
}

fn install_measurements(facts: &mut Facts, measured: &[MeasuredOccupancy]) {
    facts.allocations.retain(|a| !a.id.starts_with("v41.measured."));
    // The measured backing rounds the live small requests and the cache's own together.
    // Its unattributed part holds the driver's slabs of every stream open by then.
    facts.allowances.retain(|a| !a.source.starts_with(SUB_MIB_POOL_GROUP) && !a.source.starts_with(super::streams::STREAM_SLABS));
    facts.allocation_granularity.retain(|a| !a.id.starts_with(KV_OWNERS));
    // Zero is a measurement too: an owner with no bytes is not a charge.
    for occupant in measured {
        let location = Location::coordinator(occupant.gpu);
        for (index, (group, bytes)) in [(BACKING_OWNER, occupant.backing),
            (UNATTRIBUTED_OWNER, occupant.unattributed)].into_iter().enumerate() {
            if bytes == 0 { continue; }
            facts.allocations.push(Allocation::buffer(
                format!("v41.measured.{}.{index}", occupant.gpu),
                location, bytes, Lifetime { first: Phase::Ready, last: Phase::Growth },
                Category::Runtime, group));
        }
    }
}

/// Charge `owners` (one KV component list per GPU) in place of the solved
/// pool's facts and return the largest page count that still fits every
/// budget. Recompute request backing on every probe, including final publication.
fn refit_pool(plan: &mut ResolvedPlan, owners: &[Vec<Component>], tails: u64,
    price: impl Fn(&mut Facts, u64, &[u64]) -> Result<(), Refusal>) -> Result<AdoptedPool, Refusal> {
    let install = |plan: &mut ResolvedPlan, pages: u64| {
        let logical = install_pool_facts(plan, owners, pages)?;
        price(&mut plan.facts, pages.checked_add(tails).ok_or(Refusal::Overflow("V4.1 groups"))?, &logical)?;
        Ok::<_, Refusal>(logical)
    };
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
        let bytes = install(plan, pages)?;
        match evaluate(&plan.facts, &plan.budgets) {
            Ok(_) => {
                best = Some(AdoptedPool { pages, groups: pages.saturating_add(tails), bytes });
                low = pages.saturating_add(1);
            }
            Err(Refusal::Capacity { .. }) if pages > 0 => high = pages - 1,
            Err(error) => return Err(error),
        }
    }
    let adopted = match best {
        Some(best) => best,
        None => {
            // No probe fit. The floor is the smallest legal pool: adopt it
            // when it fits (a degenerate solved pool can leave the search
            // empty) and otherwise report why it does not.
            let bytes = install(plan, floor)?;
            evaluate(&plan.facts, &plan.budgets)?;
            AdoptedPool { pages: floor, groups: floor.saturating_add(tails), bytes }
        }
    };
    // The search's last probe may be the rejected one just above `best`; the
    // plan's facts must end at the adopted page count, not at that probe.
    let bytes = install(plan, adopted.pages)?;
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
            let ComponentKind::Allocation { template, shape, offset, deferred, .. } = &component.kind else {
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
    pub engram_shape: cuteafd_loader_placement::families::deepseek_v41::engram_gather::EngramStagingShape,
    /// Packed `[weight|scale]` Engram row width in bytes (`264` FP8 / StridedPLE or `144` NVFP4).
    pub engram_row_bytes: usize,
    pub owners: Vec<Owner>,
    pub estimates: Vec<Opaque>,
    /// Coordinator-local pinned HostCache quota in bytes (`0` when HostCache is disabled or placed
    /// on Sparks via `HOST_CACHE_PLACEMENT=spark` or `HOST_CACHE_PLACEMENT=auto -> spark`).
    pub prefix_bytes: u64,
    pub mapped: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    pub host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
    /// Single resolved `HOST_CACHE_PLACEMENT` decision consumed by BOTH offline `cuteafd plan`
    /// and live V4.1 serving startup admission so planner and server can never disagree.
    pub host_cache_decision: cuteafd_core::remote_arena::HostCachePlacementDecision,
    /// Coordinator host budget numbers observed when resolving `HOST_CACHE_PLACEMENT` (shared
    /// verbatim with the admission solver's `"coordinator host RAM"` budget).
    pub host_budget: V41HostBudgetSummary,
    pub spark_host_cache_active: bool,
    /// Structured `[UNQUALIFIED_WORK]` warning payload attached on every
    /// `HOST_CACHE_PLACEMENT=auto -> spark` promotion (`None` on local resolution or explicit
    /// `spark`/`local` placement). Emitted only by the final caller (`prepare_prefix_cache` on
    /// live Spark attach, or CLI `cuteafd plan` on the final admitted `PlanReport`), never inside
    /// speculative admission/planning loops.
    pub host_cache_unqualified_warning: Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    pub engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
    /// Single resolved `ENGRAM_PLACEMENT` decision consumed by BOTH host admission accounting
    /// (`spark_engram_active`, RowCache/scratch owners, preload suppression) AND `EngramPipeline`
    /// so admission and runtime placement can never disagree.
    pub engram_decision: cuteafd_core::remote_arena::EngramPlacementDecision,
    pub spark_engram_active: bool,
    /// Structured `[UNQUALIFIED_WORK]` warning payload when `ENGRAM_PLACEMENT=auto` promoted to
    /// Spark RemoteArena on a feasible but not-yet-hardware-verified cell (`None` on verified
    /// cells, local resolution, or explicit `spark`/`local` placement — zero allocation on
    /// verified paths). Emitted only by the final caller (`resolve_live_spark_engram_outcome` on
    /// live `Attached`, or CLI `cuteafd plan` on the final admitted `PlanReport`), never inside
    /// speculative admission/planning loops.
    pub engram_unqualified_warning: Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    /// Spark RemoteArena admission plan when Spark ranks and per-rank leftover capacities were
    /// supplied to startup admission. Reserves `remote-arena/kv` FIRST (Decision #163 A2) when
    /// `HOST_CACHE_PLACEMENT` resolves to `spark` (with explicit `spark` strictly KV-first and
    /// `auto` promoting to `spark` only when Spark attic fits without starving
    /// `ENGRAM_PLACEMENT=auto`); when `HOST_CACHE_PLACEMENT` resolves to `local`, `kv` grants `0`
    /// bytes so 100% of Spark leftover RAM remains available for `remote-arena/engram`.
    pub spark_remote_arena_plan: Option<cuteafd_core::remote_arena::SparkRemoteArenaPlan>,
}

/// Coordinator host budget summary shared between `HOST_CACHE_PLACEMENT=auto`'s fit check, the
/// admission solver, and the single final resolution log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct V41HostBudgetSummary {
    pub available: u64,
    pub fixed_owners: u64,
    pub headroom: u64,
    pub quota: u64,
}

impl V41HostBudgetSummary {
    /// Returns `true` iff local coordinator host admission accepts `quota` (`quota <= headroom`).
    pub const fn fits_local(self) -> bool {
        self.quota <= self.headroom
    }
}

/// Whether the V4.1 device prefix mark arenas reserve the host-off slot count:
/// true when `HOST_CACHE_PLACEMENT=auto` promoted to `Spark` (or already fell back to `Off`),
/// so live Spark KV setup/attach fallback to `Off` retains full host-off GPU prefix snapshots
/// instead of evicting at snapshot 3.
pub fn uses_host_off_prefix_marks(
    decision: &cuteafd_core::remote_arena::HostCachePlacementDecision,
) -> bool {
    decision.requested == cuteafd_core::remote_arena::HostCachePlacementMode::Auto
        && matches!(
            decision.resolved,
            cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark
                | cuteafd_core::remote_arena::ResolvedHostCachePlacement::Off
        )
}

/// Resolves the V4.1 device prefix mark slot count for a `HOST_CACHE_PLACEMENT` decision.
///
/// - `entries == 0` always yields `0`.
/// - When the host tier is disabled (`!host_enabled`), yields the plain host-off slot count
///   (`mark_slots_with_host(..., false)`).
/// - Explicit `local`/`spark` and `auto -> local` keep the host-tier staging count
///   (`HOST_MARK_STAGING_SLOTS = 2`).
/// - `auto -> spark` (and `auto -> off` after live Spark KV attach fallback) reserves the
///   host-off slot count clamped to at least the host-enabled base staging count (`2`), so
///   admission, planner, runtime arenas, and `PrefixCache` stay identical even at tiny
///   `PREFIX_CACHE_MARK_MIB` budgets (`<= 5` MiB) and never starve the active Spark host tier
///   of its 2 staging slots.
pub fn prefix_mark_slots_for_decision(
    lanes: u64,
    entries: u64,
    mark_bytes: u64,
    budget_bytes: u64,
    host_enabled: bool,
    decision: &cuteafd_core::remote_arena::HostCachePlacementDecision,
) -> u64 {
    let base = cuteafd_core::prefix::mark_slots_with_host(
        lanes,
        entries,
        mark_bytes,
        budget_bytes,
        host_enabled,
    );
    if host_enabled && uses_host_off_prefix_marks(decision) {
        let host_off = cuteafd_core::prefix::mark_slots_with_host(
            lanes,
            entries,
            mark_bytes,
            budget_bytes,
            false,
        );
        host_off.max(base)
    } else {
        base
    }
}

/// Upgrades ready-resident target snapshot arena (`GPU0`), TP2 dSpark load-phase coexistence
/// (`GPU0` `"dSpark TP2 load phase"`), and optional `DraftInventory.marks` (`GPU ranks - 1`) from
/// `base_slots` to `target_slots` when `target_slots > base_slots`.
pub fn upgrade_prefix_mark_owners(
    owners: &mut Vec<Owner>,
    startup: &mut [Owner],
    draft: Option<&mut super::DraftInventory>,
    ranks: usize,
    base_slots: u64,
    target_slots: u64,
) -> anyhow::Result<()> {
    if target_slots <= base_slots {
        return Ok(());
    }
    let base_target = super::resident::prefix_arena_bytes(base_slots, false, ranks)?[0];
    let target_bytes = super::resident::prefix_arena_bytes(target_slots, false, ranks)?[0];
    let delta_target = target_bytes.saturating_sub(base_target);
    if let Some(existing) = owners.iter_mut().find(|owner| {
        owner.location == Location::coordinator(0)
            && owner.category == Category::Prefix
            && owner.group == "target snapshot arenas"
    }) {
        existing.bytes = target_bytes;
        existing.requests = vec![target_bytes];
    } else if delta_target > 0 {
        owners.push(Owner::charged(
            0,
            Category::Prefix,
            "target snapshot arenas",
            delta_target,
        ).split(1));
    }
    if ranks == 2 && delta_target > 0 {
        for phase in startup.iter_mut() {
            if phase.location == Location::coordinator(0)
                && phase.group == "dSpark TP2 load phase"
            {
                phase.bytes = phase
                    .bytes
                    .checked_add(delta_target)
                    .ok_or_else(|| anyhow::anyhow!("V4.1 dSpark TP2 load phase overflow"))?;
            }
        }
    }
    if let Some(draft) = draft {
        draft.marks = super::resident::draft_prefix_arena_bytes(target_slots)?;
    }
    Ok(())
}

/// Host + pinned coordinator RAM bytes charged by `crate::placement::expert_usage::components`
/// when V4.1 expert-usage telemetry is enabled, so `HOST_CACHE_PLACEMENT=auto`'s host-fit check
/// accounts for the exact same fixed host owners as the admission solver.
pub fn v41_expert_usage_host_bytes(
    config: &serde_json::Value,
    gpus: usize,
    enabled: bool,
) -> anyhow::Result<u64> {
    if !enabled {
        return Ok(0);
    }
    let geometry = expert_usage_geometry(config)?;
    let table = u64::try_from(
        geometry
            .table_bytes()
            .ok_or_else(|| anyhow::anyhow!("V4.1 expert usage table bytes overflow"))?,
    )?;
    let history = u64::try_from(
        geometry
            .host_bytes(gpus)
            .ok_or_else(|| anyhow::anyhow!("V4.1 expert usage host bytes overflow"))?,
    )?;
    table
        .checked_mul(gpus as u64)
        .and_then(|pinned| pinned.checked_add(history))
        .ok_or_else(|| anyhow::anyhow!("V4.1 expert usage total host bytes overflow"))
}

/// Standard detail message attached to `[UNQUALIFIED_WORK]` warnings when
/// `HOST_CACHE_PLACEMENT=auto` promotes to Spark `remote-arena/kv`.
///
/// `auto` prefers coordinator-local pinned RAM whenever host admission fits the quota because
/// local pinned RAM needs no network/RDMA traffic while matching Spark restore bandwidth (and
/// Spark KV restores are not yet proven stall-free: earlier `1×6` runs restored 5 MiB at
/// `21–23 GB/s`, while `#17665` observed a 124 ms stall on a 25 MiB `2×6` transfer, tracked
/// separately). Every `auto -> spark` overflow promotion emits this warning until a layout
/// completes full hardware qualification.
pub const UNVERIFIED_AUTO_HOST_CACHE_DETAIL: &str =
    "HOST_CACHE_PLACEMENT=auto promoted to Spark remote-arena/kv on an unverified topology/cell; hardware verification pending";

/// Formats the canonical `[UNQUALIFIED_WORK]` cell label for V4.1 Spark HostCache promotion.
pub fn v41_host_cache_cell_label(
    rtx_ranks: usize,
    min_rtx_bytes: u64,
    spark_ranks: usize,
) -> String {
    match v41_rtx_card_class(min_rtx_bytes) {
        "96gb" => format!("{rtx_ranks}xRTX+{spark_ranks}xSpark/spark-kv"),
        "32gb" => format!("{rtx_ranks}xRTX-32gb+{spark_ranks}xSpark/spark-kv"),
        _ => {
            let card_gib = min_rtx_bytes.div_ceil(1 << 30);
            format!("{rtx_ranks}xRTX-{card_gib}gb+{spark_ranks}xSpark/spark-kv")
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
    mapped: &cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    spark_plan: &cuteafd_core::remote_arena::SparkRemoteArenaPlan,
    engram_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> anyhow::Result<cuteafd_core::remote_arena::EngramPlacementDecision> {
    cuteafd_loader_placement::placement::resolve_engram_placement_for_spark_plan(
        requested,
        engram_warm,
        mapped.tables_preloaded(),
        spark_plan,
        engram_commit,
        unavailable_reason,
    )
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
    mapped: &cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    spark_ranks: usize,
    spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> anyhow::Result<cuteafd_core::remote_arena::EngramPlacementDecision> {
    cuteafd_loader_placement::placement::resolve_engram_placement(
        requested,
        engram_warm,
        mapped.tables_preloaded(),
        spark_ranks,
        spark_commit,
        unavailable_reason,
    )
}

/// Minimum per-GPU VRAM (90 GiB, matching CUDA-reported 94.97 GiB on 96 GB RTX PRO 6000 while
/// excluding 32 GB / 48 GB / 64 GB / 80 GB card classes) required for a hardware-verified `"96gb"`
/// cell in [`VERIFIED_AUTO_ENGRAM_CELLS`].
pub const VERIFIED_AUTO_ENGRAM_96GB_MIN_BYTES: u64 = 90 << 30;

/// Classifies coordinator GPU VRAM into the card-class key used by [`VERIFIED_AUTO_ENGRAM_CELLS`].
pub fn v41_rtx_card_class(min_rtx_bytes: u64) -> &'static str {
    if min_rtx_bytes >= VERIFIED_AUTO_ENGRAM_96GB_MIN_BYTES {
        "96gb"
    } else if min_rtx_bytes <= 34 << 30 {
        "32gb"
    } else {
        "other"
    }
}

/// Formats the canonical `[UNQUALIFIED_WORK]` cell label for V4.1 Spark Remote Engram promotion.
///
/// 96 GB RTX PRO 6000 cells use `{rtx}xRTX+{sparks}xSpark/{encoding}`; smaller/other card classes
/// include the VRAM class suffix (`{rtx}xRTX-32gb+{sparks}xSpark/{encoding}`) so bots can
/// distinguish unverified 32 GB cards on `(1, 4)` from hardware-verified 96 GB Cell 1.
pub fn v41_engram_cell_label(
    rtx_ranks: usize,
    min_rtx_bytes: u64,
    spark_ranks: usize,
    encoding: &str,
) -> String {
    match v41_rtx_card_class(min_rtx_bytes) {
        "96gb" => format!("{rtx_ranks}xRTX+{spark_ranks}xSpark/{encoding}"),
        "32gb" => format!("{rtx_ranks}xRTX-32gb+{spark_ranks}xSpark/{encoding}"),
        _ => {
            let card_gib = min_rtx_bytes.div_ceil(1 << 30);
            format!("{rtx_ranks}xRTX-{card_gib}gb+{spark_ranks}xSpark/{encoding}")
        }
    }
}

/// Hardware-verified `(rtx_ranks, spark_ranks, encoding, card_class)` cells for default
/// `ENGRAM_PLACEMENT=auto` Spark RemoteArena offload (Item #570 PR 2, RFC `#425` G1–G6).
///
/// Cells listed here have sealed G1–G6 hardware qualification receipts and promote silently under
/// `ENGRAM_PLACEMENT=auto`. All other feasible topologies, card classes, and ABI-supported
/// encodings ALSO promote under `ENGRAM_PLACEMENT=auto` whenever Spark RAM fits after
/// `remote-arena/kv` and every Spark commits, recording a structured `[UNQUALIFIED_WORK]` warning
/// emitted once by the final caller instead of blocking (Item `#810`).
pub const VERIFIED_AUTO_ENGRAM_CELLS: &[(usize, usize, &str, &str)] = &[
    (1, 4, "fp8", "96gb"),
    (1, 4, "strided-ple", "96gb"),
];

/// Standard detail message attached to `[UNQUALIFIED_WORK]` warnings when `ENGRAM_PLACEMENT=auto`
/// promotes to Spark on an unverified cell.
pub const UNVERIFIED_AUTO_ENGRAM_DETAIL: &str =
    "ENGRAM_PLACEMENT=auto promoted to Spark on an unverified topology/cell; hardware verification pending";

/// Returns `true` iff `(rtx_ranks, spark_ranks, encoding, card_class)` is a hardware-verified
/// `ENGRAM_PLACEMENT=auto` Spark RemoteArena cell (zero-allocation check).
pub fn is_verified_auto_engram_cell(
    rtx_ranks: usize,
    spark_ranks: usize,
    encoding: &str,
    min_rtx_bytes: u64,
) -> bool {
    let card_class = v41_rtx_card_class(min_rtx_bytes);
    VERIFIED_AUTO_ENGRAM_CELLS.iter().any(|&(rtx, sparks, enc, class)| {
        rtx == rtx_ranks && sparks == spark_ranks && enc == encoding && class == card_class
    })
}

/// Classifies the V4.1 checkpoint + Engram table encoding label used in `[UNQUALIFIED_WORK]`
/// cell identifiers (`{rtx}xRTX+{sparks}xSpark/{encoding}`).
pub fn v41_engram_cell_encoding(
    config: &serde_json::Value,
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
    row_bytes: usize,
) -> &'static str {
    if config
        .get("quantization_config")
        .is_some_and(cuteafd_loader_placement::is_v41_nvfp4_publication)
    {
        return "nvfp4";
    }
    if row_bytes == cuteafd_core::remote_arena::ENGRAM_NVFP4_ROW_BYTES {
        return "nvfp4-engram";
    }
    if row_bytes == cuteafd_core::remote_arena::ENGRAM_INT8ROW_ROW_BYTES {
        return "fitq2-int8row";
    }
    if row_bytes == cuteafd_core::remote_arena::ENGRAM_FQ6_ROW_BYTES {
        return "fitq2-fq6";
    }
    if row_bytes != cuteafd_core::remote_arena::ENGRAM_FP8_ROW_BYTES {
        return "unknown";
    }
    let is_strided = config.get("engram_storage").is_some()
        || headers
            .iter()
            .any(|h| h.name.contains(".engram.embed.strided_"));
    if is_strided {
        "strided-ple"
    } else {
        "fp8"
    }
}

/// Single shared candidate-eligibility decision for `ENGRAM_PLACEMENT=auto|local|spark`,
/// called verbatim by BOTH offline `cuteafd plan` (`plan/layout/v41.rs`) and live daemon
/// startup admission (`v41_native_serve/admission.rs`) so planner and server never diverge
/// (Item #570 PR 2, Item `#810`).
///
/// Under `ENGRAM_PLACEMENT=auto`, ALL topologies with `spark_ranks > 0` and ABI-supported
/// V4.1 Engram tables (`264 B/row` FP8 / StridedPLE, `258 B/row` FITQ 2.0 `int8row`, and
/// `194 B/row` FITQ 2.0 `packedrow (fq6)`, including ModelOpt NVFP4 routed-expert checkpoints,
/// which keep standard paired FP8 `264 B/row` Engram tables) are eligible and proceed whenever
/// physical Spark RAM fits after `remote-arena/kv`. Hard local fallbacks remain strictly for
/// genuine ABI/format incompatibilities:
/// - `catalog_exl3`: `read_official_v41_role_catalog` / `read_official_v41_engram_catalog` refuses
///   EXL3 for DeepSeek V4.1 Flash.
/// - `144 B/row` NVFP4 Engram tables (`ENGRAM_NVFP4_ROW_BYTES`): not yet wired in
///   `OfficialV41Catalog::map_engram` (`v41_catalog.rs`) or `expected_tensors()`.
/// - Any other unknown row width.
pub fn evaluate_spark_engram_candidate(
    mode: cuteafd_core::remote_arena::EngramPlacementMode,
    engram_row_bytes: usize,
    catalog_exl3: bool,
    spark_ranks: usize,
) -> (
    Option<cuteafd_core::remote_arena::RemoteArenaDecision>,
    Option<String>,
) {
    use cuteafd_core::remote_arena::{
        EngramPlacementMode, RemoteArenaDecision, ENGRAM_FP8_ROW_BYTES, ENGRAM_FQ6_ROW_BYTES,
        ENGRAM_INT8ROW_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
    };
    match mode {
        EngramPlacementMode::Local => (None, None),
        EngramPlacementMode::Spark => (Some(RemoteArenaDecision::Commit), None),
        EngramPlacementMode::Auto => {
            if spark_ranks == 0 {
                return (None, None);
            }
            if catalog_exl3 {
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: EXL3 V4.1 checkpoints ({engram_row_bytes} B/row Engram) are unsupported by the V4.1 Remote Engram loader"
                    )),
                );
            }
            if engram_row_bytes == ENGRAM_NVFP4_ROW_BYTES {
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: NVFP4 Engram table encoding ({engram_row_bytes} B/row) is not yet wired in OfficialV41Catalog::map_engram"
                    )),
                );
            }
            if !matches!(
                engram_row_bytes,
                ENGRAM_FP8_ROW_BYTES | ENGRAM_INT8ROW_ROW_BYTES | ENGRAM_FQ6_ROW_BYTES
            ) {
                return (
                    None,
                    Some(format!(
                        "ENGRAM_PLACEMENT=auto stays local: unsupported Engram table encoding ({engram_row_bytes} B/row; supported: {ENGRAM_FP8_ROW_BYTES} B/row FP8, {ENGRAM_INT8ROW_ROW_BYTES} B/row FITQ2 int8row, {ENGRAM_FQ6_ROW_BYTES} B/row FITQ2 fq6)"
                    )),
                );
            }
            (Some(RemoteArenaDecision::Commit), None)
        }
    }
}

/// Typed refusal when explicit `ENGRAM_PLACEMENT=spark` is combined with an explicit nonzero
/// `MAPPED_SCALE_PRELOAD_GIB` cap (Item #570 / `#1712 I5`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "ENGRAM_PLACEMENT=spark cannot be combined with nonzero MAPPED_SCALE_PRELOAD_GIB \
     (requested {preload_cap_bytes} bytes); set MAPPED_SCALE_PRELOAD_GIB=0 or auto"
)]
pub struct SparkEngramPreloadConflict {
    pub preload_cap_bytes: u64,
}

/// Exact per-rank Spark vision tower footprint (`vision_layout_from_headers(headers)?.bytes() +
/// vision_scratch_bytes() + V41_SPARK_CUDA_OVERHEAD_BYTES`), shared between daemon startup
/// admission and offline `cuteafd plan`.
pub fn v41_spark_vision_bytes_from_headers<'a>(
    headers: impl IntoIterator<Item = &'a cuteafd_loader_io::SafetensorsTensorMetadata>,
) -> anyhow::Result<u64> {
    let layout = super::weight_layout::vision_layout_from_headers(headers)?;
    let weights = u64::try_from(layout.bytes())
        .map_err(|_| anyhow::anyhow!("V4.1 Spark vision arena bytes overflow"))?;
    weights
        .checked_add(super::resident::vision_scratch_bytes())
        .and_then(|n| n.checked_add(cuteafd_loader_plan::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES))
        .ok_or_else(|| anyhow::anyhow!("V4.1 Spark vision footprint overflow"))
}

/// Catalog-aware per-rank Spark vision tower footprint: exact BF16 tower for official/EXL3
/// checkpoints, or native `#1405` packed `fq6` tower + shared `fq6` scratch for FITQ 2.0.
pub fn v41_spark_vision_bytes_from_catalog(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> anyhow::Result<u64> {
    let layout = super::weight_layout::vision_layout_from_catalog(catalog)?;
    let weights = u64::try_from(layout.bytes())
        .map_err(|_| anyhow::anyhow!("V4.1 Spark vision arena bytes overflow"))?;
    let scratch = super::resident::vision_scratch_bytes_for_catalog(catalog)?;
    weights
        .checked_add(scratch)
        .and_then(|n| n.checked_add(cuteafd_loader_plan::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES))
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
        vision_hosts.insert(cuteafd_loader_placement::serving_capacity::spark_memory::normalize_host_identity(trimmed)?);
    }
    let mut ranks = Vec::new();
    for (rank, peer) in expert_peers.iter().enumerate() {
        let host = cuteafd_loader_placement::serving_capacity::spark_memory::normalize_host_identity(peer)?;
        if vision_hosts.contains(&host) {
            ranks.push(rank);
        }
    }
    Ok(ranks)
}

/// V4.1 puts an ordered prefix of routed layers on RTX. RemoteArena and
/// vision peers can remain connected even when the expert suffix is empty.
pub fn spark_expert_layers(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    onboard_layers: usize,
) -> std::ops::Range<usize> {
    onboard_layers..catalog.routed_experts().layers
}

/// The admitted ingress and decode links used by the host, Spark worker and RemoteArena.
#[derive(Clone, Copy, Debug)]
pub struct V41SparkLinks {
    /// Tower or RemoteArena-only peers have no routed expert endpoints.
    pub active: bool,
    pub decode_lanes: u8,
    pub decode_rows: u32,
    pub bf16: bool,
}

impl V41SparkLinks {
    pub fn for_placement(
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        onboard_layers: usize,
        decode_lanes: u8,
        decode_rows: u32,
    ) -> Self {
        Self {
            active: !spark_expert_layers(catalog, onboard_layers).is_empty(),
            decode_lanes,
            decode_rows,
            bf16: catalog.nvfp4().is_some(),
        }
    }

    pub fn endpoints(self, prefill_rows: u32) -> Vec<cuteafd_core::SparkEndpoint> {
        use cuteafd_core::{SparkEndpoint, SparkIngress};
        let prefill = SparkEndpoint { ring_depth: None, capacity: prefill_rows, partial_reply_bytes: None,
            ingress: if self.bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 } };
        let mut links = vec![SparkEndpoint { capacity: self.decode_rows.min(prefill_rows), ..prefill };
            usize::from(self.decode_lanes)];
        links.push(prefill);
        links
    }

    pub fn ring_bytes(self, prefill_rows: u32, rings: cuteafd_core::SparkRings) -> anyhow::Result<u64> {
        use anyhow::Context;
        self.endpoints(prefill_rows).into_iter().try_fold(0u64, |total, link| {
            let bytes = link.ring_bytes(cuteafd_core::ExpertGeometry::DEEPSEEK_V41, rings)
                .context("V4.1 Spark endpoint ring bytes")?;
            total.checked_add(bytes as u64).context("V4.1 Spark I/O ring bytes overflow")
        })
    }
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
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    spark_capacity_parts: &[(u64, u64)],
    spark_layers: &[usize],
    prefill_lanes: u64,
    io_per_rank_bytes: u64,
    vision_per_rank_bytes: &[u64],
) -> anyhow::Result<Vec<u64>> {
    v41_spark_leftover_bytes_with_export(
        catalog,
        spark_capacity_parts,
        spark_layers,
        prefill_lanes,
        io_per_rank_bytes,
        vision_per_rank_bytes,
        0,
    )
}

/// Like [`v41_spark_leftover_bytes`], deducting an additional `export_per_rank_bytes`
/// (`spark_expert_export_bytes().0 + .1` when `EXPERT_SWAP_BOUNDARY=on` has active online
/// expert swapping) strictly from `available_bytes` (never from GB10 display carveout) before
/// RemoteArena (`remote-arena/kv` and `remote-arena/engram`) admission carves Spark RAM.
pub fn v41_spark_leftover_bytes_with_export(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    spark_capacity_parts: &[(u64, u64)],
    spark_layers: &[usize],
    prefill_lanes: u64,
    io_per_rank_bytes: u64,
    vision_per_rank_bytes: &[u64],
    export_per_rank_bytes: u64,
) -> anyhow::Result<Vec<u64>> {
    v41_spark_leftover_bytes_inner(
        catalog,
        spark_capacity_parts,
        spark_layers,
        prefill_lanes,
        io_per_rank_bytes,
        vision_per_rank_bytes,
        export_per_rank_bytes,
        false,
    )
}

/// Checked variant of [`v41_spark_leftover_bytes_with_export`] that returns a typed Spark
/// [`Refusal::Capacity`] shortfall whenever any Spark rank cannot fit its routed expert residency,
/// reserves, I/O rings, vision tower, and online expert-export allocations within `available_bytes`.
pub fn v41_spark_leftover_bytes_checked_with_export(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    spark_capacity_parts: &[(u64, u64)],
    spark_layers: &[usize],
    prefill_lanes: u64,
    io_per_rank_bytes: u64,
    vision_per_rank_bytes: &[u64],
    export_per_rank_bytes: u64,
) -> anyhow::Result<Vec<u64>> {
    v41_spark_leftover_bytes_inner(
        catalog,
        spark_capacity_parts,
        spark_layers,
        prefill_lanes,
        io_per_rank_bytes,
        vision_per_rank_bytes,
        export_per_rank_bytes,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn v41_spark_leftover_bytes_inner(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    spark_capacity_parts: &[(u64, u64)],
    spark_layers: &[usize],
    prefill_lanes: u64,
    io_per_rank_bytes: u64,
    vision_per_rank_bytes: &[u64],
    export_per_rank_bytes: u64,
    fail_on_shortfall: bool,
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
    let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        rtx_layers: Vec::new(),
        spark_layers: spark_layers.to_vec(),
        spark_ranks: world,
        prefill_lanes,
    };
    let mut leftovers = Vec::with_capacity(world);
    for (rank, &(available_bytes, carveout_bytes)) in spark_capacity_parts.iter().enumerate() {
        let resident_bytes = if spark_layers.is_empty() {
            0
        } else if catalog.fitq2().is_some() {
            catalog.fitq2_spark_arena_bytes(spark_layers, world, rank)?
        } else {
            let layout = if catalog.exl3().is_some() {
                cuteafd_loader_placement::placement::SparkResidentLayout::Exl3 { world, rank }
            } else if catalog.nvfp4().is_some() {
                let width = shape.intermediate.div_ceil(world).div_ceil(128) * 128;
                cuteafd_loader_placement::placement::SparkResidentLayout::Nvfp4 {
                    world,
                    rank,
                    stored_width: width,
                }
            } else {
                cuteafd_loader_placement::placement::SparkResidentLayout::Native { world, rank }
            };
            cuteafd_loader_placement::placement::SparkAssignment::resident_from_catalog(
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
            .saturating_add(vision_bytes)
            .saturating_add(export_per_rank_bytes);
        if fail_on_shortfall && used_from_available > available_bytes {
            return Err(anyhow::Error::new(Refusal::Capacity {
                budget: format!("spark{rank}"),
                phase: Phase::Ready,
                required: used_from_available,
                available: available_bytes,
                owners: Vec::new(),
            }));
        }
        leftovers.push(available_bytes.saturating_sub(used_from_available));
    }
    Ok(leftovers)
}

/// Extracts the packed Engram `[weight|scale]` row width in bytes (`264` FP8 / StridedPLE,
/// `258` FITQ 2.0 `int8row`, `194` FITQ 2.0 `packedrow fq6`, or `144` NVFP4) from V4.1
/// checkpoint tensor headers.
pub fn engram_row_bytes_from_headers(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
) -> anyhow::Result<usize> {
    cuteafd_loader_placement::placement::shared_helpers::engram_row_bytes_from_headers(headers)
}

/// Extracts the packed Engram `[weight|scale]` row width (`258` `int8row` or `194` `packedrow fq6`)
/// directly from a validated FITQ 2.0 manifest.
pub fn engram_row_bytes_from_fitq2_manifest(
    manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
) -> anyhow::Result<usize> {
    cuteafd_loader_placement::placement::shared_helpers::engram_row_bytes_from_fitq2_manifest(manifest)
}

/// Resolves the packed Engram `[weight|scale]` row width using a validated FITQ 2.0 manifest when
/// present (independent of physical safetensors part names), falling back to checkpoint headers
/// only for non-FITQ checkpoints.
pub fn engram_row_bytes_for_checkpoint(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
    fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
) -> anyhow::Result<usize> {
    cuteafd_loader_placement::placement::shared_helpers::engram_row_bytes_for_checkpoint(
        headers,
        fitq2_manifest,
    )
}

impl HostFacts {
    pub fn mapped_placement(
        headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        shape: cuteafd_loader_placement::families::deepseek_v41::engram_gather::EngramStagingShape,
        host_budget: u64,
        host_total: u64,
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
    ) -> anyhow::Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
        Self::mapped_placement_for_checkpoint(headers, None, shape, host_budget, host_total, preload_policy)
    }

    pub fn mapped_placement_for_checkpoint(
        headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        shape: cuteafd_loader_placement::families::deepseek_v41::engram_gather::EngramStagingShape,
        host_budget: u64,
        host_total: u64,
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
    ) -> anyhow::Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
        cuteafd_loader_placement::placement::shared_helpers::engram_mapped_placement_for_checkpoint(
            headers,
            fitq2_manifest,
            shape,
            host_budget,
            host_total,
            preload_policy,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn prepare_with_engram_placement(config: &serde_json::Value, headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        prefill: PrefillShape, decode_lanes: u8, gpus: usize, sparks: usize, context: u64, concurrency: u64,
        draft: bool, prefix: Option<u64>, prefix_enabled: bool, chunk: u64,
        host: (u64, u64), preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy, preload_budget: Option<u64>,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
        engram_warm: bool,
        spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
        unavailable_reason: Option<&str>) -> anyhow::Result<Self> {
        Self::prepare_with_spark_plan(
            config,
            headers,
            None,
            prefill,
            V41SparkLinks { active: true, decode_lanes, decode_rows: cuteafd_core::V41_VERIFY_ROWS as u32, bf16: false },
            gpus,
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            sparks,
            context,
            concurrency,
            draft,
            prefix,
            prefix_enabled,
            chunk,
            host,
            preload_policy,
            preload_budget,
            cuteafd_core::remote_arena::HostCachePlacementMode::Auto,
            engram_placement,
            engram_warm,
            None,
            spark_commit,
            unavailable_reason,
        )
    }

    /// Emits the single structured `V4.1 HostCache placement resolved` log once the final
    /// admission decision is locked in (never during internal onboarding probes or re-solve
    /// iterations).
    pub fn log_host_cache_decision(&self, spark_ranks: usize) {
        tracing::info!(
            requested = %self.host_cache_decision.requested,
            resolved = %self.host_cache_decision.resolved,
            reason = %self.host_cache_decision.reason,
            available = self.host_budget.available,
            fixed_owners = self.host_budget.fixed_owners,
            headroom = self.host_budget.headroom,
            quota = self.host_budget.quota,
            local_prefix_bytes = self.prefix_bytes,
            spark_ranks,
            "V4.1 HostCache placement resolved"
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_inputs(
        config: &serde_json::Value,
        headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        prefill: PrefillShape,
        decode_lanes: u8,
        gpus: usize,
        context: u64,
        concurrency: u64,
        draft: bool,
        prefix: Option<u64>,
        prefix_enabled: bool,
        chunk: u64,
        host: (u64, u64),
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
        preload_budget: Option<u64>,
    ) -> anyhow::Result<(
        cuteafd_loader_placement::EngramStagingShape,
        usize,
        cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
        u64,
        u64,
    )> {
        use anyhow::Context;
        let shape = cuteafd_loader_placement::EngramStagingShape::new(
            prefill.rows as usize,
            prefill.waves as usize,
            decode_lanes,
        )?;
        let row_bytes = engram_row_bytes_for_checkpoint(headers, fitq2_manifest)?;
        let mapped = Self::mapped_placement_for_checkpoint(
            headers,
            fitq2_manifest,
            shape,
            preload_budget.unwrap_or_else(|| host.1.saturating_sub(host.0 / 10)),
            host.0,
            preload_policy,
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
        let vocab = config
            .get("text_config")
            .unwrap_or(config)["vocab_size"]
            .as_u64()
            .context("missing V4.1 vocab")?;
        Ok((shape, row_bytes, mapped, resolved_prefix_bytes, vocab))
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize(
        links: V41SparkLinks,
        shape: cuteafd_loader_placement::EngramStagingShape,
        row_bytes: usize,
        mapped: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
        prefill: PrefillShape,
        sparks: usize,
        vocab: u64,
        chunk: u64,
        host: (u64, u64),
        extra_host_bytes: u64,
        resolved_prefix_bytes: u64,
        prefix_bytes: u64,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
        host_cache_decision: cuteafd_core::remote_arena::HostCachePlacementDecision,
        host_cache_unqualified_warning: Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
        engram_decision: cuteafd_core::remote_arena::EngramPlacementDecision,
        engram_unqualified_warning: Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
        spark_remote_arena_plan: Option<cuteafd_core::remote_arena::SparkRemoteArenaPlan>,
    ) -> anyhow::Result<Self> {
        use cuteafd_core::remote_arena::{ResolvedEngramPlacement, ResolvedHostCachePlacement};
        let spark_host_cache_active =
            host_cache_decision.resolved == ResolvedHostCachePlacement::Spark;
        let spark_engram_active = engram_decision.resolved == ResolvedEngramPlacement::Spark;
        let (mut owners, estimates) = build_v41_non_prefix_host_owners(
            links,
            &shape,
            row_bytes,
            &mapped,
            spark_engram_active,
            prefill,
            sparks,
            vocab,
        )?;
        let host_budget = compute_v41_host_budget_fit(
            &owners,
            &estimates,
            extra_host_bytes,
            host,
            resolved_prefix_bytes,
        );
        let local_prefix_charge = v41_local_prefix_charge(prefix_bytes, chunk);
        if local_prefix_charge > 0 {
            owners.push(
                Owner::host(Category::Prefix, "host prefix cache", local_prefix_charge)
                    .at(Location::PINNED),
            );
        }
        Ok(Self {
            engram_shape: shape,
            engram_row_bytes: row_bytes,
            owners,
            estimates,
            prefix_bytes,
            mapped,
            host_cache_placement,
            host_cache_decision,
            host_budget,
            spark_host_cache_active,
            host_cache_unqualified_warning,
            engram_placement,
            engram_decision,
            spark_engram_active,
            engram_unqualified_warning,
            spark_remote_arena_plan,
        })
    }

    /// Prepares local-only `HostFacts` for the initial `Onboard::Auto` probe solve (before Spark
    /// leftovers are known) without emitting any placement resolution log.
    ///
    /// Shares the exact same [`compute_v41_host_budget_fit`] check as `HOST_CACHE_PLACEMENT=auto`:
    /// includes local pinned HostCache iff `Local`, `sparks == 0`, or coordinator host budget fits
    /// the quota locally; omits local HostCache for `Spark` or host-budget overflow under `Auto`
    /// so the probe never refuses prematurely before Spark leftovers are evaluated.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_onboarding_probe(
        config: &serde_json::Value,
        headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        prefill: PrefillShape,
        links: V41SparkLinks,
        gpus: usize,
        sparks: usize,
        context: u64,
        concurrency: u64,
        draft: bool,
        prefix: Option<u64>,
        prefix_enabled: bool,
        chunk: u64,
        host: (u64, u64),
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
        preload_budget: Option<u64>,
        extra_host_bytes: u64,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
    ) -> anyhow::Result<Self> {
        use cuteafd_core::remote_arena::{
            EngramPlacementDecision, EngramPlacementMode, HostCachePlacementDecision,
            HostCachePlacementMode, ResolvedEngramPlacement, ResolvedHostCachePlacement,
        };
        let (shape, row_bytes, mut mapped, resolved_prefix_bytes, vocab) = Self::prepare_inputs(
            config, headers, fitq2_manifest, prefill, links.decode_lanes, gpus, context, concurrency, draft, prefix,
            prefix_enabled, chunk, host, preload_policy, preload_budget,
        )?;
        // Defer provisional scale preload during the onboarding probe whenever:
        // - `preload_policy.is_auto()` (so optional automatic scale preload never causes the probe
        //   to refuse tight host RAM, drop a vision encoder, or push `HOST_CACHE_PLACEMENT=auto`
        //   off local RAM before the final host-budget fit check), OR
        // - Sparks are present and Engram may promote to Spark (not forced Local and not
        //   full-table preloaded), so tight coordinator host RAM cannot refuse prematurely before
        //   Spark Engram suppresses an explicit scale-only cap.
        // The final solve after Spark leftovers and encoder selection are known charges exact
        // scale preload whenever Engram stays Local and host RAM fits.
        if mapped.preloaded_bytes > 0
            && (preload_policy.is_auto()
                || (sparks > 0
                    && engram_placement != EngramPlacementMode::Local
                    && !mapped.tables_preloaded()))
        {
            mapped.suppress_preload("deferred during onboarding probe");
        }
        let (owners, estimates) = build_v41_non_prefix_host_owners(
            links,
            &shape, row_bytes, &mapped, false, prefill, sparks, vocab,
        )?;
        let host_budget = compute_v41_host_budget_fit(
            &owners, &estimates, extra_host_bytes, host, resolved_prefix_bytes,
        );
        let include_local_prefix = prefix_enabled
            && resolved_prefix_bytes > 0
            && match host_cache_placement {
                HostCachePlacementMode::Local => true,
                HostCachePlacementMode::Spark => false,
                HostCachePlacementMode::Auto => sparks == 0 || host_budget.fits_local(),
            };
        let prefix_bytes = if include_local_prefix { resolved_prefix_bytes } else { 0 };
        Self::finalize(
            links,
            shape, row_bytes, mapped, prefill, sparks, vocab, chunk, host, extra_host_bytes,
            resolved_prefix_bytes, prefix_bytes, HostCachePlacementMode::Local,
            HostCachePlacementDecision {
                requested: HostCachePlacementMode::Local,
                resolved: ResolvedHostCachePlacement::Local,
                reason: "onboarding probe".into(),
            },
            None,
            EngramPlacementMode::Local,
            EngramPlacementDecision {
                requested: EngramPlacementMode::Local,
                resolved: ResolvedEngramPlacement::Local,
                reason: "onboarding probe".into(),
            },
            None,
            None,
        )
    }

    /// Prepares V4.1 host facts jointly with Spark RemoteArena admission using zero extra fixed
    /// host bytes and an already-verified Spark HostCache preflight.
    ///
    /// - Under explicit `HOST_CACHE_PLACEMENT=spark`, `remote-arena/kv` is reserved FIRST from
    ///   Spark leftover RAM up to bounded `HOST_CACHE_BYTES` and `remote-arena/engram` SECOND
    ///   all-or-nothing from remaining Spark RAM (Decision #163 A2), while coordinator host RAM
    ///   charges `0` for local HostCache (`prefix_bytes = 0`, zero double-charge).
    /// - Under `HOST_CACHE_PLACEMENT=auto`, keeps local pinned RAM whenever coordinator host
    ///   admission fits the quota (`quota <= headroom`); promotes to Spark `remote-arena/kv` only
    ///   when local admission would refuse the quota (`quota > headroom`), Spark attic fits after
    ///   protecting `ENGRAM_PLACEMENT=auto`, and RDMA + `GpuLandingProbe` preflight passes.
    /// - Under `HOST_CACHE_PLACEMENT=local` (or `auto -> local`), `0` bytes are deducted for
    ///   `remote-arena/kv` on Sparks so 100% of Spark leftover RAM remains available for
    ///   `remote-arena/engram`, while coordinator host RAM retains the full local HostCache
    ///   quota (`prefix_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_spark_plan(
        config: &serde_json::Value,
        headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        prefill: PrefillShape,
        links: V41SparkLinks,
        gpus: usize,
        min_rtx_bytes: u64,
        sparks: usize,
        context: u64,
        concurrency: u64,
        draft: bool,
        prefix: Option<u64>,
        prefix_enabled: bool,
        chunk: u64,
        host: (u64, u64),
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
        preload_budget: Option<u64>,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
        engram_warm: bool,
        spark_leftover_bytes: Option<&[u64]>,
        spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
        unavailable_reason: Option<&str>,
    ) -> anyhow::Result<Self> {
        Self::prepare_with_spark_plan_and_preflight(
            config,
            headers,
            fitq2_manifest,
            prefill,
            links,
            gpus,
            min_rtx_bytes,
            sparks,
            context,
            concurrency,
            draft,
            prefix,
            prefix_enabled,
            chunk,
            host,
            preload_policy,
            preload_budget,
            0,
            host_cache_placement,
            engram_placement,
            engram_warm,
            spark_leftover_bytes,
            spark_commit,
            unavailable_reason,
            || Ok(()),
        )
    }

    /// Full V4.1 host-fact preparation parameterized over extra fixed host bytes (e.g. host
    /// embeddings, expert-usage telemetry, media cache) and a lazy Spark HostCache RDMA +
    /// `GpuLandingProbe` preflight callback (invoked only when Spark `remote-arena/kv` is
    /// explicitly requested or needed on coordinator host overflow under `auto`).
    ///
    /// Does not emit placement logs directly; callers invoke [`Self::log_host_cache_decision`]
    /// once after the final decision is locked in.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_spark_plan_and_preflight(
        config: &serde_json::Value,
        headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
        fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        prefill: PrefillShape,
        links: V41SparkLinks,
        gpus: usize,
        min_rtx_bytes: u64,
        sparks: usize,
        context: u64,
        concurrency: u64,
        draft: bool,
        prefix: Option<u64>,
        prefix_enabled: bool,
        chunk: u64,
        host: (u64, u64),
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
        preload_budget: Option<u64>,
        extra_host_bytes: u64,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
        engram_warm: bool,
        spark_leftover_bytes: Option<&[u64]>,
        spark_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
        unavailable_reason: Option<&str>,
        check_spark_host_cache_ready: impl FnOnce() -> Result<(), String>,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, HostCachePlacementDecision,
            HostCachePlacementMode, ResolvedEngramPlacement, ResolvedHostCachePlacement,
            REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_STRIPE_BYTES,
        };
        if host_cache_placement == HostCachePlacementMode::Spark {
            anyhow::ensure!(
                sparks > 0 && spark_leftover_bytes.is_some_and(|l| !l.is_empty()),
                "HOST_CACHE_PLACEMENT=spark requires a Spark RemoteArena plan across live Spark peers"
            );
            anyhow::ensure!(
                prefix_enabled,
                "HOST_CACHE_PLACEMENT=spark requires an enabled prefix host cache quota and nonzero prefix_cache_entries"
            );
        }
        if engram_placement == EngramPlacementMode::Spark {
            if let Some(preload_cap_bytes) = preload_policy.explicit_nonzero_cap_bytes() {
                return Err(SparkEngramPreloadConflict { preload_cap_bytes }.into());
            }
        }
        let (shape, row_bytes, mut mapped, resolved_prefix_bytes, vocab) = Self::prepare_inputs(
            config,
            headers,
            fitq2_manifest,
            prefill,
            links.decode_lanes,
            gpus,
            context,
            concurrency,
            draft,
            prefix,
            prefix_enabled,
            chunk,
            host,
            preload_policy,
            preload_budget,
        )?;
        if host_cache_placement == HostCachePlacementMode::Spark {
            anyhow::ensure!(
                resolved_prefix_bytes > 0,
                "HOST_CACHE_PLACEMENT=spark requires an enabled prefix host cache quota and nonzero prefix_cache_entries"
            );
        }

        let plan_zero_kv_engram = || -> anyhow::Result<(
            Option<cuteafd_core::remote_arena::SparkRemoteArenaPlan>,
            cuteafd_core::remote_arena::EngramPlacementDecision,
            Option<EngramColumnMap>,
        )> {
            match spark_leftover_bytes {
                Some(leftovers) if !leftovers.is_empty() => {
                    anyhow::ensure!(
                        leftovers.len() == sparks,
                        "Spark leftover rank count {} differs from spark_ranks {sparks}",
                        leftovers.len()
                    );
                    let column_map = EngramColumnMap::for_v41(row_bytes, sparks)?;
                    let plan = plan_spark_remote_arenas(
                        leftovers,
                        0,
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
                    Ok((Some(plan), decision, Some(column_map)))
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
                    Ok((None, decision, None))
                }
            }
        };

        let (spark_remote_arena_plan, engram_decision, host_cache_decision, prefix_bytes) =
            match host_cache_placement {
                HostCachePlacementMode::Local => {
                    let (plan, engram_decision, _) = plan_zero_kv_engram()?;
                    let hc_decision = HostCachePlacementDecision {
                        requested: HostCachePlacementMode::Local,
                        resolved: ResolvedHostCachePlacement::Local,
                        reason: "explicit HOST_CACHE_PLACEMENT=local".into(),
                    };
                    (plan, engram_decision, hc_decision, resolved_prefix_bytes)
                }
                HostCachePlacementMode::Spark => {
                    if let Err(reason) = check_spark_host_cache_ready() {
                        anyhow::bail!("HOST_CACHE_PLACEMENT=spark refused: {reason}");
                    }
                    let leftovers = spark_leftover_bytes.context(
                        "HOST_CACHE_PLACEMENT=spark requires a Spark RemoteArena plan across live Spark peers",
                    )?;
                    anyhow::ensure!(
                        leftovers.len() == sparks,
                        "Spark leftover rank count {} differs from spark_ranks {sparks}",
                        leftovers.len()
                    );
                    let column_map = EngramColumnMap::for_v41(row_bytes, sparks)?;
                    // Explicit HOST_CACHE_PLACEMENT=spark preserves KV-first SPARK_ADMISSION_ORDER
                    // verbatim (Decision #163 A2).
                    let plan = plan_spark_remote_arenas(
                        leftovers,
                        resolved_prefix_bytes,
                        &column_map,
                        REMOTE_ARENA_DMABUF_ALIGN as u64,
                    )?;
                    let Some(grant) = plan.kv.per_rank_grant.filter(|g| g.bytes > 0) else {
                        let (short_rank, min_avail) = leftovers
                            .iter()
                            .copied()
                            .enumerate()
                            .min_by_key(|&(_, avail)| avail)
                            .unwrap_or((0, 0));
                        let per_rank_req = plan
                            .kv
                            .requested_cluster_bytes
                            .div_ceil(sparks.max(1) as u64)
                            .max(REMOTE_ARENA_STRIPE_BYTES as u64)
                            .max(min_avail.saturating_add(1));
                        return Err(anyhow::Error::new(Refusal::Capacity {
                            budget: format!("spark{short_rank}"),
                            phase: Phase::Ready,
                            required: per_rank_req,
                            available: min_avail,
                            owners: vec![cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_KV.into()],
                        })
                        .context(format!(
                            "HOST_CACHE_PLACEMENT=spark refused: Spark cluster has insufficient leftover RAM for remote-arena/kv (requested={} B, granted={} B)",
                            plan.kv.requested_cluster_bytes,
                            plan.kv.granted_cluster_bytes,
                        )));
                    };
                    let engram_decision = resolve_engram_placement_for_spark_plan(
                        engram_placement,
                        engram_warm,
                        &mapped,
                        &plan,
                        spark_commit,
                        unavailable_reason,
                    )?;
                    let hc_decision = HostCachePlacementDecision {
                        requested: HostCachePlacementMode::Spark,
                        resolved: ResolvedHostCachePlacement::Spark,
                        reason: format!(
                            "explicit HOST_CACHE_PLACEMENT=spark granted {} B/rank ({} B cluster)",
                            grant.bytes, plan.kv.granted_cluster_bytes
                        ),
                    };
                    (Some(plan), engram_decision, hc_decision, 0)
                }
                HostCachePlacementMode::Auto => {
                    // 1. Baseline zero-KV Spark plan & Engram decision so we know whether
                    //    ENGRAM_PLACEMENT=auto (or explicit spark) fits on Sparks before KV.
                    let (engram_only_plan, engram_only_decision, column_map_opt) =
                        plan_zero_kv_engram()?;
                    let engram_protected_on_sparks =
                        engram_only_decision.resolved == ResolvedEngramPlacement::Spark;
                    // Under `MAPPED_SCALE_PRELOAD_GIB=auto`, evaluate whether local HostCache fits
                    // WITHOUT provisional auto scale preload so automatic preload never pushes a
                    // locally-fitting HostCache from coordinator RAM to Sparks. Explicit numeric
                    // caps keep today's behavior unchanged.
                    let mapped_for_host_cache_fit =
                        if preload_policy.is_auto() && mapped.preloaded_bytes > 0 {
                            let mut deferred = mapped.clone();
                            deferred.suppress_preload("deferred for HOST_CACHE_PLACEMENT=auto fit check");
                            deferred
                        } else {
                            mapped.clone()
                        };
                    let (non_prefix_owners, non_prefix_estimates) =
                        build_v41_non_prefix_host_owners(
                            links,
                            &shape,
                            row_bytes,
                            &mapped_for_host_cache_fit,
                            engram_protected_on_sparks,
                            prefill,
                            sparks,
                            vocab,
                        )?;
                    let host_budget = compute_v41_host_budget_fit(
                        &non_prefix_owners,
                        &non_prefix_estimates,
                        extra_host_bytes,
                        host,
                        resolved_prefix_bytes,
                    );
                    let stay_local = |plan, reason: String, local_bytes: u64| {
                        Ok((
                            plan,
                            HostCachePlacementDecision {
                                requested: HostCachePlacementMode::Auto,
                                resolved: ResolvedHostCachePlacement::Local,
                                reason,
                            },
                            local_bytes,
                        ))
                    };
                    let (plan, hc_decision, local_bytes): (
                        Option<cuteafd_core::remote_arena::SparkRemoteArenaPlan>,
                        HostCachePlacementDecision,
                        u64,
                    ) = (|| -> anyhow::Result<_> {
                        if !prefix_enabled || resolved_prefix_bytes == 0 {
                            return stay_local(
                                engram_only_plan,
                                "prefix host cache disabled (0 B quota)".into(),
                                0,
                            );
                        }
                        if host_budget.fits_local() {
                            return stay_local(
                                engram_only_plan,
                                format!(
                                    "coordinator host budget fits {resolved_prefix_bytes} B HostCache quota ({} B headroom after {} B fixed owners); keeping local pinned host tier",
                                    host_budget.headroom, host_budget.fixed_owners,
                                ),
                                resolved_prefix_bytes,
                            );
                        }
                        let (Some(leftovers), Some(column_map)) = (
                            spark_leftover_bytes.filter(|l| !l.is_empty() && sparks > 0),
                            column_map_opt.as_ref(),
                        ) else {
                            return stay_local(
                                engram_only_plan,
                                "no Spark ranks available for HOST_CACHE_PLACEMENT=auto; keeping local pinned host tier".into(),
                                resolved_prefix_bytes,
                            );
                        };
                        let stripe_set = (sparks as u64)
                            .checked_mul(REMOTE_ARENA_STRIPE_BYTES as u64)
                            .context("Spark KV stripe set overflow")?;
                        let expected_cluster_kv =
                            (resolved_prefix_bytes / stripe_set) * stripe_set;
                        if expected_cluster_kv == 0 {
                            return stay_local(
                                engram_only_plan,
                                format!(
                                    "HostCache quota {resolved_prefix_bytes} B is below one {sparks}-rank Spark stripe set ({stripe_set} B); keeping local pinned host tier"
                                ),
                                resolved_prefix_bytes,
                            );
                        }
                        let combined_plan = plan_spark_remote_arenas(
                            leftovers,
                            resolved_prefix_bytes,
                            column_map,
                            REMOTE_ARENA_DMABUF_ALIGN as u64,
                        )?;
                        if engram_protected_on_sparks && !combined_plan.engram_granted() {
                            // Non-starvation guard: never let HOST_CACHE_PLACEMENT=auto evict an
                            // otherwise-fitting ENGRAM_PLACEMENT=auto/spark off Sparks.
                            let engram_label = if engram_placement == EngramPlacementMode::Auto {
                                "ENGRAM_PLACEMENT=auto"
                            } else {
                                "ENGRAM_PLACEMENT=spark"
                            };
                            let detail = combined_plan
                                .engram_unavailable_reason()
                                .unwrap_or_else(|| "insufficient remaining Spark RAM for Engram".into());
                            return stay_local(
                                engram_only_plan,
                                format!(
                                    "Spark attic headroom after protecting {engram_label} is insufficient for {resolved_prefix_bytes} B remote-arena/kv ({detail}); keeping HostCache local so Engram stays on Sparks"
                                ),
                                resolved_prefix_bytes,
                            );
                        }
                        if combined_plan.kv.per_rank_grant.is_none()
                            || combined_plan.kv.granted_cluster_bytes < expected_cluster_kv
                        {
                            return stay_local(
                                engram_only_plan,
                                format!(
                                    "Spark attic leftover RAM is insufficient for full {expected_cluster_kv} B remote-arena/kv quota (granted {} B); keeping HostCache local",
                                    combined_plan.kv.granted_cluster_bytes
                                ),
                                resolved_prefix_bytes,
                            );
                        }
                        if let Err(preflight_reason) = check_spark_host_cache_ready() {
                            return stay_local(
                                engram_only_plan,
                                format!("HOST_CACHE_PLACEMENT=auto stays local: {preflight_reason}"),
                                resolved_prefix_bytes,
                            );
                        }
                        let grant = combined_plan
                            .kv
                            .per_rank_grant
                            .expect("verified Some per_rank_grant above");
                        let granted_cluster_bytes = combined_plan.kv.granted_cluster_bytes;
                        Ok((
                            Some(combined_plan),
                            HostCachePlacementDecision {
                                requested: HostCachePlacementMode::Auto,
                                resolved: ResolvedHostCachePlacement::Spark,
                                reason: format!(
                                    "coordinator host budget headroom ({} B after {} B fixed owners) cannot fit {resolved_prefix_bytes} B HostCache quota; Spark attic fits {} B/rank ({granted_cluster_bytes} B cluster){}",
                                    host_budget.headroom,
                                    host_budget.fixed_owners,
                                    grant.bytes,
                                    if engram_protected_on_sparks {
                                        " without starving Spark Engram"
                                    } else {
                                        ""
                                    }
                                ),
                            },
                            0,
                        ))
                    })()?;
                    (plan, engram_only_decision, hc_decision, local_bytes)
                }
            };

        let spark_host_cache_active =
            host_cache_decision.resolved == ResolvedHostCachePlacement::Spark;
        let host_cache_unqualified_warning =
            if host_cache_placement == HostCachePlacementMode::Auto && spark_host_cache_active {
                let cell = v41_host_cache_cell_label(gpus, min_rtx_bytes, sparks);
                Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
                    "host_cache_placement",
                    "deepseek_v41",
                    cell,
                    UNVERIFIED_AUTO_HOST_CACHE_DETAIL,
                ))
            } else {
                None
            };

        let spark_engram_active = engram_decision.resolved == ResolvedEngramPlacement::Spark;
        let engram_unqualified_warning =
            if engram_placement == EngramPlacementMode::Auto && spark_engram_active {
                let encoding = v41_engram_cell_encoding(config, headers, row_bytes);
                if is_verified_auto_engram_cell(gpus, sparks, encoding, min_rtx_bytes) {
                    None
                } else {
                    let cell = v41_engram_cell_label(gpus, min_rtx_bytes, sparks, encoding);
                    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
                        "engram_placement",
                        "deepseek_v41",
                        cell,
                        UNVERIFIED_AUTO_ENGRAM_DETAIL,
                    ))
                }
            } else {
                None
            };
        if spark_engram_active {
            if engram_placement == EngramPlacementMode::Auto && mapped.preloaded_bytes > 0 {
                tracing::info!(
                    suppressed_preloaded_bytes = mapped.preloaded_bytes,
                    preload_policy = %preload_policy,
                    "ENGRAM_PLACEMENT=auto selected Spark offload; suppressing coordinator local preload to 0"
                );
            }
            mapped.suppress_preload("suppressed by ENGRAM_PLACEMENT=spark");
        } else if preload_policy.is_auto() && mapped.preloaded_bytes > 0 {
            // Under `MAPPED_SCALE_PRELOAD_GIB=auto`, admit the split scales ONLY when they fit in
            // remaining coordinator host RAM AFTER all fixed host owners and the resolved local
            // host prefix-cache quota, so automatic scale preload never refuses a start that fits
            // without it. Explicit numeric caps keep today's behavior unchanged.
            let mut mapped_without_preload = mapped.clone();
            mapped_without_preload.suppress_preload("checking host headroom for auto scale preload");
            let (base_owners, base_estimates) = build_v41_non_prefix_host_owners(
                links,
                &shape,
                row_bytes,
                &mapped_without_preload,
                false,
                prefill,
                sparks,
                vocab,
            )?;
            let base_budget = compute_v41_host_budget_fit(
                &base_owners,
                &base_estimates,
                extra_host_bytes,
                host,
                prefix_bytes,
            );
            let required_local_prefix = prefix_bytes.max(v41_local_prefix_charge(prefix_bytes, chunk));
            let remaining_host_bytes = base_budget.headroom.saturating_sub(required_local_prefix);
            if mapped.preloaded_bytes > remaining_host_bytes {
                let reason = format!(
                    "auto scale preload skipped: insufficient host RAM after fixed owners and host cache \
                     ({remaining_host_bytes} B remaining < {} B scales)",
                    mapped.preloaded_bytes
                );
                mapped.suppress_preload(&reason);
            }
        }
        Self::finalize(
            links,
            shape,
            row_bytes,
            mapped,
            prefill,
            sparks,
            vocab,
            chunk,
            host,
            extra_host_bytes,
            resolved_prefix_bytes,
            prefix_bytes,
            host_cache_placement,
            host_cache_decision,
            host_cache_unqualified_warning,
            engram_placement,
            engram_decision,
            engram_unqualified_warning,
            spark_remote_arena_plan,
        )
    }
}

fn v41_local_prefix_charge(quota: u64, chunk: u64) -> u64 {
    if quota == 0 {
        0
    } else {
        let unit = chunk.max(1).min(quota);
        (quota / unit) * unit
    }
}

fn compute_v41_host_budget_fit(
    owners: &[Owner],
    estimates: &[Opaque],
    extra_host_bytes: u64,
    host: (u64, u64),
    quota: u64,
) -> V41HostBudgetSummary {
    let fixed_owners = owners
        .iter()
        .map(|o| o.bytes)
        .sum::<u64>()
        .saturating_add(estimates.iter().map(|e| e.bytes).sum::<u64>())
        .saturating_add(extra_host_bytes);
    let headroom = host.1.saturating_sub(fixed_owners);
    V41HostBudgetSummary {
        available: host.1,
        fixed_owners,
        headroom,
        quota,
    }
}

/// Builds the exact non-prefix coordinator host owners and upper-bound estimates for V4.1 so both
/// `HOST_CACHE_PLACEMENT=auto` host-RAM fit evaluation and the emitted `HostFacts` ledger share
/// identical byte accounting.
fn build_v41_non_prefix_host_owners(
    links: V41SparkLinks,
    shape: &cuteafd_loader_placement::EngramStagingShape,
    row_bytes: usize,
    mapped: &cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    spark_engram_active: bool,
    prefill: PrefillShape,
    sparks: usize,
    vocab: u64,
) -> anyhow::Result<(Vec<Owner>, Vec<Opaque>)> {
    use anyhow::Context;
    let mut owners = Vec::new();
    let mut add = |name: &str, bytes: u64, pinned: bool, category| {
        if bytes > 0 {
            owners.push(
                Owner::host(category, name, bytes).at(if pinned {
                    Location::PINNED
                } else {
                    Location::HOST
                }),
            );
        }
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
    let preloaded_bytes = if spark_engram_active {
        0
    } else {
        mapped.preloaded_bytes
    };
    add("mapped-tables/preloaded (coordinator local)", preloaded_bytes, false, Category::Tables);
    let mapped_tables = if spark_engram_active {
        mapped.mapped + mapped.preloaded
    } else {
        mapped.mapped
    };
    add(
        "workspace/table-read-reactor",
        cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(mapped_tables) as u64,
        false,
        Category::Workspace,
    );
    let rows = prefill.rows * prefill.waves;
    add(
        "scoring/full-logits",
        cuteafd_core::memory_layout::host_logits_bytes(rows.max(256), rows, vocab)
            .context("host logits overflow")?,
        false,
        Category::Workspace,
    );
    // Estimated upper bounds from the live wire/row metadata allocators, not a measured census.
    let mut estimates = Vec::new();
    let mut estimate = |name: &str, bytes: u64, pinned: bool| {
        estimates.push(Opaque {
            location: if pinned {
                Location::PINNED
            } else {
                Location::HOST
            },
            bytes,
            basis: Basis::Estimated,
            lifetime: Lifetime::RESIDENT,
            source: format!("{name} (estimated allocator upper bound)"),
            physical: false,
        });
    };
    let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
    if sparks > 0 && links.active {
        let rings = cuteafd_loader_placement::serving_capacity::configured_spark_rings()?;
        let mut ring_bytes = 0u64;
        for endpoint in links.endpoints(u32::try_from(prefill.rows)?) {
            let per_rank = endpoint.ring_bytes(geometry, rings).context("host transport overflow")? as u64;
            ring_bytes = per_rank.checked_mul(sparks as u64)
                .and_then(|bytes| ring_bytes.checked_add(bytes))
                .context("host transport overflow")?;
        }
        add(RDMA_RINGS, ring_bytes, true, Category::Transport);
        let request = geometry
            .compact_wire_bytes(prefill.rows as u32, false)
            .context("host egress overflow")?
            .0 as u64;
        add("transport/egress", request * (prefill.waves + 2), true, Category::Transport);
        estimate("spark-intake", rows * 5120 * 4 * sparks as u64 * 3, true);
    }
    estimate("workspace/router", (prefill.rows + 64) * (5120 * 2 + 8 * 8), false);
    estimate("staging/tables-and-sync", (prefill.rows + 64) * 5120 * 8 + (2 << 20), true);
    Ok((owners, estimates))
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
    host.engram_unqualified_warning = None;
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

/// Applies graceful live fallback after a pre-Spark coordinator setup failure or a confirmed-clean
/// Spark `remote-arena/kv` attach failure under `HOST_CACHE_PLACEMENT=auto`:
/// clears the Spark KV grant, transitions `host` to
/// [`cuteafd_core::remote_arena::ResolvedHostCachePlacement::Off`] (`prefix_bytes = 0`), and
/// leaves `solved` (including the host-off device prefix mark arenas reserved at admission) intact.
pub fn apply_host_cache_auto_fallback(
    host: &mut HostFacts,
    solved: &ResolvedPlan,
    decline_reason: &str,
) -> anyhow::Result<cuteafd_core::memory_layout::HostLayout> {
    use anyhow::ensure;
    use cuteafd_core::remote_arena::{
        HostCachePlacementDecision, HostCachePlacementMode, ResolvedHostCachePlacement,
    };

    ensure!(
        host.host_cache_placement == HostCachePlacementMode::Auto,
        "live HostCache fallback is allowed only under HOST_CACHE_PLACEMENT=auto (got {})",
        host.host_cache_placement
    );
    ensure!(
        host.spark_host_cache_active
            && host.host_cache_decision.resolved == ResolvedHostCachePlacement::Spark,
        "live HostCache fallback invoked when Spark HostCache was not active"
    );

    let host_ledger = host_ledger_from_solved(solved, 0)?;
    host.spark_host_cache_active = false;
    host.host_cache_unqualified_warning = None;
    if let Some(plan) = &mut host.spark_remote_arena_plan {
        plan.kv.per_rank_grant = None;
        plan.kv.granted_cluster_bytes = 0;
    }
    host.prefix_bytes = 0;
    host.host_cache_decision = HostCachePlacementDecision {
        requested: HostCachePlacementMode::Auto,
        resolved: ResolvedHostCachePlacement::Off,
        reason: format!(
            "HOST_CACHE_PLACEMENT=auto disabled host tier (retaining full host-off GPU prefix snapshots): {decline_reason}"
        ),
    };
    Ok(host_ledger)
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
            headroom: cuteafd_loader_placement::placement::reserve::gpu("deepseek_v41"),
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
    context: impl Into<cuteafd_loader_placement::placement::planner::Context>,
    pool: Option<u64>,
    onboard: cuteafd_loader_placement::placement::Onboard,
    prefill: PrefillShape,
    operation: Operation,
    resident_weight_limit: u64,
    spark_reply_formats: SparkReplyFormats,
) -> Request {
    Request {
        context: context.into(),
        pool: cuteafd_loader_placement::placement::PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard {
            cuteafd_loader_placement::placement::Onboard::Auto => Pin::Auto,
            cuteafd_loader_placement::placement::Onboard::Layers(n) => Pin::Exact(n as u64),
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
    /// The expert waves' allocations on each GPU, part of every nonempty prefix's peak.
    pub workspace: Vec<u64>,
    pub encoders: Vec<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    /// The bundled tower's exact arena (`weight_layout::vision_layout_from_headers`),
    /// charged wherever an encoder option places it (Managed has no SM120 tail).
    pub vision_arena: Option<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
    pub media_cache_bytes: u64,
    pub concurrency: u64,
    pub tails: u64,
    pub replicated: bool,
    pub draft: Option<DraftInventory>,
    pub blas: Vec<serving::BlasOwners>,
    /// Every always-active physical owner except KV and the routed-expert arena.
    pub owners: Vec<Case<Vec<Component>>>,
    pub opaques: Vec<Opaque>,
    pub streams: Option<super::streams::ServingStreams>,
    /// Opt-in `#1579` FITQ 2.0 partial/online expert cache contract (`None` in default `off` mode).
    pub partial_expert_cache: Option<super::expert_cache::V41PartialCacheContract>,
    /// Exact 2× RTX zero-layer partial-cache floor charged ONLY on `count == 0` during Pass 1
    /// (`partial_expert_cache.is_none()`) so an automatic KV pool never consumes the zero-layer
    /// workspace, split buffers, and smallest non-empty partial cache before Pass 2 runs.
    pub zero_partial_floor: Option<super::expert_cache::V41PartialCacheContract>,
}

impl V41Recipe<'_> {
    fn destination(&self) -> Vec<u8> {
        (0..self.gpus as u8).collect()
    }

    /// Mechanical executor output from the admitted decisions.
    pub fn execution(
        &self,
        solved: &ResolvedPlan,
    ) -> Result<(cuteafd_loader_placement::placement::Placement, cuteafd_loader_placement::placement::SparkWorkingSet), Refusal> {
        use cuteafd_loader_placement::{placement::AttentionClass, placement::ExpertHome, placement::ExpertRange, placement::LayerAssignment, placement::Placement, placement::PoolLimits, placement::Tp2Range, placement::plan_hops, placement::residual_homes};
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
        let attention = if self.gpus == 1 || self.replicated {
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
        let tp2 = if let Some(contract) = self.partial_expert_cache.as_ref().filter(|_| self.gpus == 2) {
            let ws_bytes: u64 = contract.workspace.iter().copied().sum();
            let peak_bytes = [0, 1].map(|rank| {
                let arena_bytes = contract
                    .arena_layout(rank)
                    .map_or(0, |l| l.bytes() as u64);
                arena_bytes.saturating_add(ws_bytes)
            });
            Some(Tp2Range {
                first: 0,
                layers: count,
                peak_bytes,
            })
        } else if count > 0 && !whole {
            Some(Tp2Range { first: 0, layers: count, peak_bytes: peak })
        } else {
            None
        };
        let ranges = (0..self.gpus)
            .map(|rank| {
                if let Some(contract) = self.partial_expert_cache.as_ref().filter(|_| self.gpus == 1 && rank == 0) {
                    let arena_bytes = contract.arena_layout(0).map_or(0, |l| l.bytes() as u64);
                    let ws_bytes: u64 = contract.workspace.iter().copied().sum();
                    ExpertRange {
                        first: 0,
                        layers: count,
                        peak_bytes: arena_bytes.saturating_add(ws_bytes),
                    }
                } else if tp2.is_some() || count == 0 {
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
        cuteafd_loader_placement::placement::executor_modes::DEEPSEEK_V41
            .check(&placement)
            .map_err(|error| invalid(&error.to_string()))?;
        let working = cuteafd_loader_placement::placement::SparkWorkingSet {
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
    pub pool: cuteafd_loader_placement::placement::PoolPolicy,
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
    /// The expert waves' device allocations on each GPU.
    pub workspace: Vec<u64>,
    /// Every retained physical owner except KV and the routed-expert arena.
    pub owners: Vec<Owner>,
    /// Weight arenas (target ranks, serving vision tower). Each replaces the one
    /// `owners::arena_demand` owner naming its ID, which carries the same extent
    /// B, with the shared root, a logical-payload claim and the tail.
    pub weight_arenas: Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
    /// Sequential load peaks in absolute bytes above the availability sample.
    /// Each is charged as the part above the owners already live at load, and
    /// the peaks never coexist.
    pub startup: Vec<Owner>,
    /// Post-ready reserves that are not allocator receipts.
    pub allowances: Vec<Opaque>,
    /// The server's CUDA streams, whose slabs follow the solve's choices.
    pub streams: Option<super::streams::ServingStreams>,
    pub draft: Option<DraftInventory>,
    /// Future native borrowers above the sample, including a local media thread.
    pub blas: Vec<serving::BlasOwners>,
    pub encoders: Vec<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    pub media_cache_bytes: u64,
    pub resident_weight_limit: u64,
    pub spark_reply_formats: SparkReplyFormats,
    pub operation: Operation,
    pub budgets: Vec<Budget>,
}

pub struct PreparedV41<'a> {
    pub pool: cuteafd_loader_placement::placement::PoolPolicy,
    pub recipe: V41Recipe<'a>,
    budgets: Vec<Budget>,
    /// Compulsory local routed layers; a smaller solved prefix is refused.
    minimum: usize,
}

pub struct AdmittedV41 {
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub placement: cuteafd_loader_placement::placement::Placement,
    pub spark: cuteafd_loader_placement::placement::SparkWorkingSet,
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
                    source: cuteafd_loader_placement::placement::sampled_baseline::source(&format!(
                        "V4.1 context and selected modules: {source}")),
                    physical: false });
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
        let workspace = self.workspace.iter().try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .ok_or(Refusal::Overflow("V4.1 expert workspace"))?;
        let mut arenas = Vec::with_capacity(routed + 1);
        for count in 0..=routed {
            arenas.push(arena(count, self.gpus, &self.experts, workspace)?);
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
            workspace: self.workspace.into_iter().filter(|&bytes| bytes > 0).collect(),
            streams: self.streams,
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
            partial_expert_cache: None,
            zero_partial_floor: None,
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
    let arenas = draft.expert_arenas.max(1);
    if experts > 0 { owners.push(Owner::weights(home, Category::Drafter, "dSpark experts", experts).split(arenas)); }
    if draft.marks > 0 {
        owners.push(Owner::charged(home, Category::Prefix, "dSpark marks", draft.marks).split(1));
    }
    if draft.peer_half > 0 {
        owners.push(Owner::weights(
            0,
            Category::Drafter,
            "dSpark TP2 expert half",
            draft.peer_half,
        ).split(arenas));
    }
    owners.extend(draft.runtime.iter().map(Owner::from_demand));
    Ok(owners)
}

impl PreparedV41<'_> {
    pub fn with_partial_expert_cache(
        mut self,
        contract: super::expert_cache::V41PartialCacheContract,
    ) -> Self {
        self.recipe.partial_expert_cache = Some(contract);
        self
    }

    /// Attach a 2× RTX zero-layer partial-cache floor charged ONLY on the `count == 0` option
    /// during Pass 1 (when `partial_expert_cache` is `None`).
    pub fn with_zero_partial_floor(
        mut self,
        floor: Option<super::expert_cache::V41PartialCacheContract>,
    ) -> Self {
        self.recipe.zero_partial_floor = floor;
        self
    }

    pub fn admit(self, request: Request) -> Result<AdmittedV41, Refusal> {
        let solved = cuteafd_loader_placement::placement::planner::solve_prepared(request, self.budgets, &self.recipe, &self.pool)?;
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

impl V41Recipe<'_> {
    /// The stream slabs of every combination of choices that opens the same streams, active under its choices alone.
    fn stream_slabs(&self, streams: &super::streams::ServingStreams, onboard: usize, encoder: Option<usize>)
        -> Result<Vec<Component>, Refusal> {
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        if streams.dual_attention != self.replicated {
            return Err(invalid("V4.1 dual attention streams differ from cache replication"));
        }
        if streams.gpus != self.gpus || streams.vision.is_some_and(|gpu| gpu >= self.gpus || encoder.is_some()) {
            return Err(invalid("V4.1 streams differ from the recipe's GPUs or vision tower"));
        }
        let encoders = match encoder {
            None => vec![(None, None)],
            Some(variable) => self.encoders.iter().enumerate().map(|(option, encoder)| (Some(Choice { variable, option }),
                match encoder.kind { EncoderKind::Rtx { gpu } => Some(gpu), _ => None })).collect(),
        };
        let mut solved = BTreeMap::<_, Vec<Vec<Choice>>>::new();
        for (option, &count) in self.counts.iter().enumerate() {
            for (encoder, vision) in &encoders {
                solved.entry(super::streams::Solved::new(count, self.layers.len(), *vision)).or_default()
                    .push(std::iter::once(Choice { variable: onboard, option }).chain(*encoder).collect());
            }
        }
        let mut out = Vec::new();
        for (solved, clauses) in solved {
            let (before_delta, late_extra) = if let Some(c) = self.partial_expert_cache.as_ref() {
                if self.gpus == 1 {
                    // On 1x RTX, `PartialExpertCache::new` runs AFTER `adopt_measured_pool`, so
                    // `GpuRepackExecutor`'s 1 stream is a late stream.
                    (
                        vec![i64::from(c.pinned_layers == 0)],
                        vec![u64::from(c.online.is_some())],
                    )
                } else {
                    // On 2x RTX, `PartialExpertCache::new_multi_with_landing` runs BEFORE
                    // `adopt_measured_pool(..., SparkBootstrap::Complete)`:
                    // - When P == 0, prefill runs shared-only TP2 (no prefill OwnerPair -> -2 streams/card).
                    // - When `online` is active, `GpuRepackExecutor` opens 1 repack stream per card
                    //   before the pre-pool measurement (`+1` in `before_delta`, `0` in `late_extra`)
                    //   so `install_measurements` does not double-charge it after `adopt_measured_pool`.
                    let delta = (if c.pinned_layers == 0 { -2 } else { 0 })
                        + i64::from(c.online.is_some());
                    (vec![delta; self.gpus], vec![0; self.gpus])
                }
            } else if !solved.local {
                if let Some(floor) = self.zero_partial_floor.as_ref().filter(|_| self.gpus == 2) {
                    // Match 2x RTX `partial_expert_cache` at P == 0: -2 streams/card from
                    // shared-only prefill plus +1 pre-pool repack stream/card when `online` is
                    // active (`[-2, -2]` for static, `[-1, -1]` for on; zero `late_extra`).
                    let delta = -2 + i64::from(floor.online.is_some());
                    (vec![delta; 2], vec![0; 2])
                } else {
                    (vec![0; self.gpus], vec![0; self.gpus])
                }
            } else {
                (vec![0; self.gpus], vec![0; self.gpus])
            };
            out.extend(opaque_components(&streams.allowances_with_partial_per_gpu(solved, &before_delta, &late_extra)?, self.maximum_pages).into_iter().map(|component|
                Component { activation: Activation { clauses: clauses.clone() }, ..component }));
        }
        Ok(out)
    }

    fn emit_partial_cache_components(
        &self,
        partial: &super::expert_cache::V41PartialCacheContract,
    ) -> Result<Vec<Component>, Refusal> {
        if !(1..=2).contains(&self.gpus)
            || partial.arena_layouts.len() != self.gpus
            || usize::from(partial.landing_gpu) >= self.gpus
        {
            return Err(invalid(
                "V4.1 partial expert cache requires 1..=2 coordinator GPUs matching arena_layouts/landing_gpu",
            ));
        }
        let mut components = Vec::new();
        let ws_sum = partial
            .workspace
            .iter()
            .try_fold(0u64, |sum, &b| sum.checked_add(b))
            .ok_or(Refusal::Overflow("V4.1 partial expert workspace"))?;
        for rank in 0..self.gpus {
            let gpu = rank as u8;
            let loc = Location::coordinator(gpu);
            if let Some(layout) = partial.arena_layout(rank) {
                let extent = u64::try_from(layout.bytes())
                    .map_err(|_| Refusal::Overflow("V4.1 partial expert arena"))?;
                let payload = u64::try_from(layout.payload_bytes())
                    .map_err(|_| Refusal::Overflow("V4.1 partial expert payload"))?;
                let id = format!("v41.experts.partial.{rank}");
                let mut arena = weight_arena_extent_components(
                    &id,
                    extent,
                    loc,
                    Lifetime::RESIDENT,
                    self.maximum_pages,
                    MemoryKind::Experts,
                )?;
                arena.retain(|c| !matches!(c.kind, ComponentKind::ResidentWeight(_)));
                let root = Allocation::buffer(
                    id,
                    loc,
                    extent,
                    Lifetime::RESIDENT,
                    Category::Experts,
                    "weight arena",
                );
                arena.push(Component::resident_weight(
                    ResidentWeight::from_allocation(&root, ResidentWeights(payload)),
                    ByteCurve::fixed(payload, self.maximum_pages),
                ));
                components.extend(arena);
            }
            if ws_sum > 0 {
                let ws_id = format!("v41.experts.workspace.{rank}");
                let allocation = Allocation::buffer(
                    ws_id.clone(),
                    loc,
                    ws_sum,
                    Lifetime::RESIDENT,
                    Category::Experts,
                    "routed experts",
                );
                components.push(Component::allocation(
                    allocation,
                    ByteCurve::fixed(ws_sum, self.maximum_pages),
                    false,
                    self.maximum_pages,
                ));
                components.extend(request_list_tail(
                    &ws_id,
                    loc,
                    Lifetime::RESIDENT,
                    partial.workspace.clone(),
                    self.maximum_pages,
                )?);
            }
            components.extend(
                cuteafd_loader_placement::placement::expert_cache::fitq2_partial_cache_components_with_landing(
                    "v41",
                    gpu,
                    partial.landing_gpu,
                    &partial.split,
                    partial.online.as_ref(),
                    self.maximum_pages,
                )?,
            );
        }
        if partial.masked_staging_delta > 0 {
            components.push(Component::allocation(
                Allocation::buffer(
                    "v41.expert_cache.0.masked_staging",
                    Location::PINNED,
                    partial.masked_staging_delta,
                    Lifetime::TARGET,
                    Category::Transport,
                    "transport/egress",
                ),
                ByteCurve::fixed(partial.masked_staging_delta, self.maximum_pages),
                false,
                self.maximum_pages,
            ));
        }
        if let Some(online) = &partial.online {
            if self.spark_ranks > 0 {
                components.extend(online.spark_export_components(
                    "v41",
                    self.spark_ranks,
                    partial.pinned_layers,
                    self.maximum_pages,
                ));
            }
        }
        Ok(components)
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
            contract.components.extend(cuteafd_loader_placement::placement::expert_usage::components(
                geometry, &(0..self.gpus as u8).collect::<Vec<_>>(), self.maximum_pages)?);
        }
        // Opaque reserves are unconditional and price only the post-ready phases.
        contract
            .components
            .extend(opaque_components(&self.opaques, self.maximum_pages));
        // Routed-expert arena residency per ordered prefix (or unified `#1579` / `#1750` partial/online
        // expert cache contract on `1..=2` coordinator GPUs).
        if let Some(partial) = &self.partial_expert_cache {
            if self.counts != [partial.pinned_layers] {
                return Err(invalid(
                    "V4.1 partial expert cache requires exact pinned_layers",
                ));
            }
            let components = self.emit_partial_cache_components(partial)?;
            contract.components.extend(components.into_iter().map(|mut component| {
                component.activation = Activation::choice(onboard, 0);
                component
            }));
        } else {
            for (option, &count) in self.counts.iter().enumerate() {
                if count == 0 {
                    if let Some(floor) = &self.zero_partial_floor {
                        if self.gpus != 2 || floor.pinned_layers != 0 {
                            return Err(invalid(
                                "V4.1 zero_partial_floor requires 2 coordinator GPUs and pinned_layers == 0",
                            ));
                        }
                        let components = self.emit_partial_cache_components(floor)?;
                        contract.components.extend(components.into_iter().map(|mut component| {
                            component.activation = Activation::choice(onboard, option);
                            component
                        }));
                        continue;
                    }
                }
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
                        // The waves' buffers, one arena of every loaded layer, and the staging it loads through.
                        let mut requests = self.workspace.clone();
                        let staging = peak - resident - requests.iter().sum::<u64>();
                        requests.extend([resident, staging].into_iter().filter(|&bytes| bytes > 0));
                        components.extend(request_list_tail(&format!("v41.experts.{option}.{rank}"),
                            Location::coordinator(rank as u8), Lifetime::RESIDENT, requests, self.maximum_pages)?);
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
        }
        let mut encoder_choice = None;
        let mut blas = self.blas.clone();
        // Encoder candidates are finite; the shared solve picks the first that
        // fits every phase and never runs again to choose a topology.
        if !self.encoders.is_empty() {
            use cuteafd_loader_plan::plan::encoder::EncoderKind;
            let variable = contract.variables.len();
            encoder_choice = Some(variable);
            contract
                .variables
                .push(Variable::Encoder(cuteafd_loader_plan::plan::encoder::solver_options(self.encoders.iter().map(|tower| [tower]))));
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
                                "weights" => cuteafd_loader_placement::media::still_tower::vision_weight_arena_label().to_string(),
                                _ => "vision scratch".to_string(),
                            },
                        );
                        if part == "weights" {
                            components.push(Component::resident_weight(
                                ResidentWeight::from_allocation(&owner, ResidentWeights(bytes)),
                                ByteCurve::fixed(bytes, self.maximum_pages),
                            ));
                        }
                        if matches!(location.device, Device::Coordinator(_)) {
                            let listed = super::resident::vision_scratch_requests();
                            let listed_fitq2 = super::resident::vision_scratch_requests_fitq2()
                                .map_err(|e| invalid(&e.to_string()))?;
                            let requests = if listed.iter().sum::<u64>() == bytes {
                                listed
                            } else if listed_fitq2.iter().sum::<u64>() == bytes {
                                listed_fitq2
                            } else {
                                vec![bytes]
                            };
                            components.extend(request_list_tail(&owner.id, location, owner.lifetime, requests,
                                self.maximum_pages)?);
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
        if let Some(streams) = &self.streams {
            contract.components.extend(self.stream_slabs(streams, onboard, encoder_choice)?);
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
        contract.add_small_request_pool();
        Ok(contract)
    }
}

#[cfg(test)]
mod explicit_budget_tests {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;

    #[test]
    fn graph_reserve_prices_only_the_named_arena() {
        for lanes in [1u8, 2] {
            let owner = super::graph_allowance(1, 0, lanes, 64, true, BucketsMode::Off).unwrap();
            let measured = cuteafd_loader_placement::placement::graph_reserve::v41_working_set(1, 0, lanes, 64, false).unwrap();
            assert_eq!(owner.bytes, cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(None, None, None, 0, measured).unwrap().bytes);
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
        use cuteafd_loader_placement::{placement::graph_reserve::resolve_working_set, placement::graph_reserve::v41_working_set};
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
    use cuteafd_loader_placement::{placement::planner::DriverPageTable, placement::planner::DriverPageTableModel, placement::planner::PhaseOrder, placement::planner::View};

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
            source: cuteafd_loader_placement::placement::sampled_baseline::source("V4.1 context and selected modules") });
        assert_eq!(runtime_base_check(&facts, 0, (6 << 30) + sample + 1234).unwrap(),
            (sample, sample + 1234));
        assert_eq!(runtime_base_components(&facts, 0), RuntimeBaseComponents {
            context_bytes: sample, module_bytes: 0 });
        assert_eq!(untracked_ready_owners(&facts, 0, SparkBootstrap::Complete).unwrap(), sample);
        assert_eq!(runtime_base_components(&facts, 1), RuntimeBaseComponents::default());
        assert_eq!(untracked_ready_owners(&facts, 1, SparkBootstrap::Complete).unwrap(), 0);
    }

    #[test]
    fn ready_stream_slabs_follow_the_remaining_plan_after_measurement() {
        use super::super::streams::{ServingStreams, Solved, LATE_STREAM_SLABS};
        let streams = ServingStreams { gpus: 2, decode_lanes: 2, prefill_slots: 2, sparks: false,
            draft_lanes: 0, draft_pair: false, dual_attention: true, projections: Default::default(), vision: None, host_cache: true,
            expert_usage: true };
        let solved = Solved::new(40, 40, None);
        let sample = 691_273_728;
        let mut plan = facts(vec![ready("context", 1, sample, Category::Runtime, CONTEXT_OWNER)]);
        plan.allowances = streams.allowances(solved).unwrap().into_iter().map(|a| Allowance {
            location: a.location, source: a.source, bytes: a.bytes, lifetime: a.lifetime, assumed: false,
        }).collect();
        // GPU 1 has 88 streams before prefix staging, 90 after it and 205 at Ready.
        let used = sample + (102 << 20) + 1234;
        let check = |plan: &Facts| assert_eq!(runtime_base_check(plan, 1, used).unwrap(), (sample, sample + 1234));
        check(&plan);
        for (staged, mib) in [(false, 44), (true, 46)] {
            let mut measured = plan.clone();
            if staged {
                let prefix = format!("{LATE_STREAM_SLABS}/gpu");
                measured.allowances.retain(|a| !a.source.starts_with(&prefix));
            }
            install_measurements(&mut measured, &[MeasuredOccupancy {
                gpu: 1, cache_raw: 0, backing: 0, unattributed: mib << 20,
            }]);
            check(&measured);
        }
    }

    #[test]
    fn both_ready_checks_share_the_live_table_tail_and_ignore_retired_staging() {
        let mut facts = facts(vec![]);
        for (name, bytes, lifetime) in [
            ("upload", 3 << 30, Lifetime { first: Phase::Load, last: Phase::Load }),
            ("cache", 17 * (256 << 20), Lifetime::RESIDENT),
            ("ring", 1 << 20, Lifetime::RESIDENT),
        ] {
            facts.allocations.push(Allocation::buffer(name, Location::PINNED, bytes, lifetime,
                Category::Staging, name));
            facts.driver_page_tables.push(DriverPageTable {
                model: DriverPageTableModel::Sm120Portable, location: Location::coordinator(0),
                lifetime, backing: name.into(), mapped_bytes: bytes,
            });
        }
        let tables = 10 << 20;
        assert_eq!(runtime_base_check(&facts, 0, tables + 123).unwrap(), (0, 123));
        assert_eq!(untracked_ready_owners(&facts, 0, SparkBootstrap::Complete).unwrap(), tables);
    }

    #[test]
    fn flash_1214_ring_tables_are_deferred_until_bootstrap() {
        // Recorded host owners after prefix adoption. #21047 opens three
        // decode and three prefill endpoint pairs. The rc2 EXL3 min plan
        // shares part of its rings' table block with existing mappings.
        let location = Location::coordinator(0);
        for (embedding, intake, rings, before) in [
            (0, 1_521_745_920, 3 * (134_217_728 + 344_260_608), 4 << 20),
            (1_323_827_200, 1_014_497_280, 1_225_392_128, 6 << 20),
        ] {
            let mut f = facts(vec![]);
            for (group, bytes) in [
                ("embedding", embedding),
                ("v41/engram-prefill", 221_954_304),
                ("v41/engram-decode", 6_882_304),
                ("transport/egress", 74_194_400),
                ("expert-usage.gpu0.pinned", 245_760),
                ("spark-intake", intake),
                ("staging/tables-and-sync", 117_440_512),
                (RDMA_RINGS, rings),
            ] {
                if bytes == 0 { continue; }
                let id = format!("v41.owner.{}", f.allocations.len());
                f.allocations.push(Allocation::buffer(&id, Location::PINNED, bytes, Lifetime::RESIDENT,
                    if group.starts_with("transport/") { Category::Transport } else { Category::Staging }, group));
                f.driver_page_tables.push(DriverPageTable {
                    model: DriverPageTableModel::Sm120Portable, location, lifetime: Lifetime::RESIDENT,
                    backing: id, mapped_bytes: bytes,
                });
            }
            assert_eq!(untracked_ready_owners(&f, 0, SparkBootstrap::Pending).unwrap(), before);
            assert_eq!(untracked_ready_owners(&f, 0, SparkBootstrap::Complete).unwrap(), 8 << 20);
            assert_eq!(f.table_bytes_at(location, Phase::Ready).unwrap(), 8 << 20);
            assert_eq!(untracked_ready_owners(&f, 1, SparkBootstrap::Pending).unwrap(), 0);
        }
    }

    #[test]
    fn pending_bootstrap_defers_only_an_explicit_pinned_ring_allowance() {
        let mut f = facts(vec![]);
        let bytes = 1 << 30;
        f.allowances.push(Allowance { location: Location::PINNED, bytes, lifetime: Lifetime::RESIDENT,
            assumed: false, source: RDMA_RINGS.into() });
        f.driver_page_tables.push(DriverPageTable {
            model: DriverPageTableModel::Sm120Portable, location: Location::coordinator(0),
            lifetime: Lifetime::RESIDENT, backing: RDMA_RINGS.into(), mapped_bytes: bytes,
        });
        assert_eq!(untracked_ready_owners(&f, 0, SparkBootstrap::Pending).unwrap(), 0);
        assert_eq!(untracked_ready_owners(&f, 0, SparkBootstrap::Complete).unwrap(), 2 << 20);
        f.deferred.push(Allocation::buffer(RDMA_RINGS, Location::PINNED, bytes, Lifetime::RESIDENT,
            Category::Transport, "transport/egress"));
        assert_eq!(untracked_ready_owners(&f, 0, SparkBootstrap::Pending).unwrap(), 2 << 20);
        f.deferred.clear();
        f.allowances[0].location = Location::coordinator(0);
        assert!(!is_ring_backing(&f, RDMA_RINGS));
    }

    #[test]
    fn ring_groups_respect_member_identity_and_backing_precedence() {
        // Sequential backings are load-only today. Exercise their resolution
        // directly without introducing a sequential owner active at Ready.
        let lifetime = Lifetime { first: Phase::Load, last: Phase::Load };
        let buffer = |id: &str, group: &str| Allocation::buffer(id, Location::PINNED, 1 << 20,
            lifetime, Category::Transport, group);
        let mut f = facts(vec![]);
        f.allowances.push(Allowance { location: Location::PINNED, bytes: 1 << 20, lifetime,
            assumed: false, source: RDMA_RINGS.into() });
        f.sequential.push(Sequential { id: RDMA_RINGS.into(),
            members: vec![buffer("decode", RDMA_RINGS), buffer("prefill", RDMA_RINGS)] });
        assert!(is_ring_backing(&f, RDMA_RINGS));
        assert!(is_ring_backing(&f, "decode"));
        f.sequential[0].members[1].group = "transport/egress".into();
        assert!(!is_ring_backing(&f, RDMA_RINGS));
        assert!(!is_ring_backing(&f, "prefill"));
        f.allocations.push(buffer(RDMA_RINGS, RDMA_RINGS));
        assert!(is_ring_backing(&f, RDMA_RINGS));
    }

    #[test]
    fn ready_check_prices_every_other_ready_owner_before_measuring_the_base() {
        let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, None);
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
    const SINGLE_DECODE: V41SparkLinks = V41SparkLinks { active: true, decode_lanes: 1, decode_rows: 64, bf16: false };
    use super::*;
    use cuteafd_loader_placement::{placement::planner::DriverPageTable, placement::planner::DriverPageTableModel, placement::planner::PhaseOrder};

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
        let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, None);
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
        assert_eq!(untracked_ready_owners(&facts, 0, SparkBootstrap::Complete).unwrap(),
            arch.context_bytes + (40 << 20) + (64 << 20) + (2 << 20) + tables);
        assert_eq!(untracked_ready_owners(&facts, 1, SparkBootstrap::Complete).unwrap(), 0,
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
            request: production_request(1024u64, None, cuteafd_loader_placement::placement::Onboard::Auto,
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
    fn pinned_prefix_mapping_replaces_only_its_own_tables() {
        let prefix = 71 * (256 << 20);
        let mut f = facts(vec![
            Allocation::buffer("slabs", Location::PINNED, prefix, Lifetime::RESIDENT, Category::Prefix, "host prefix cache"),
            Allocation::buffer("other", Location::PINNED, 256 << 20, Lifetime::RESIDENT, Category::Workspace, "staging"),
        ]);
        for rank in 0..2 {
            for (id, bytes) in [("slabs", prefix), ("other", 256 << 20)] {
                f.driver_page_tables.push(DriverPageTable { model: DriverPageTableModel::Sm120Portable,
                    location: Location::coordinator(rank), lifetime: Lifetime::RESIDENT,
                    backing: id.into(), mapped_bytes: bytes });
            }
        }
        let mapping = 37_748_736;
        assert!(adopt_prefix_mapping(&mut f, prefix, &[mapping]).is_err());
        assert!(adopt_prefix_mapping(&mut f, prefix - 1, &[mapping, 0]).is_err());
        assert_eq!(f.driver_page_tables.len(), 4);
        adopt_prefix_mapping(&mut f, prefix, &[mapping, 0]).unwrap();
        assert_eq!(f.driver_page_tables.len(), 2);
        assert!(f.driver_page_tables.iter().all(|m| m.backing == "other"));
        assert_eq!(untracked_ready_owners(&f, 0, SparkBootstrap::Complete).unwrap(), mapping + (2 << 20));
        assert_eq!(untracked_ready_owners(&f, 1, SparkBootstrap::Complete).unwrap(), 2 << 20);
        assert!(adopt_prefix_mapping(&mut f, prefix, &[mapping, 0]).is_err());
    }

    #[test]
    fn pinned_prefix_mapping_straddle_shrinks_kv_without_reopening_load() {
        // Both Load (4 MiB weights + 10 MiB staging) and the solved target
        // (4 MiB weights + 10 KV pages) leave exactly one 2 MiB table block.
        let (mut p, owners, unit) = plan(10, 16 << 20);
        let gpu = Location::coordinator(0);
        p.facts.allocations.push(Allocation::buffer("upload", gpu, 10 * unit,
            Lifetime { first: Phase::Load, last: Phase::Load }, Category::Workspace, "upload"));
        let payload = 256 * unit;
        p.budgets.push(Budget {
            id: "host".into(), locations: vec![Location::PINNED],
            physical_bytes: 2 * payload, logical_bytes: 2 * payload,
            ..p.budgets[0].clone()
        });
        for (id, category, group) in [("slabs", Category::Prefix, "host prefix cache"),
            ("other", Category::Workspace, "staging")] {
            p.facts.allocations.push(Allocation::buffer(id, Location::PINNED, payload,
                Lifetime::RESIDENT, category, group));
            p.facts.driver_page_tables.push(DriverPageTable { model: DriverPageTableModel::Sm120Portable,
                location: gpu, lifetime: Lifetime::RESIDENT, backing: id.into(), mapped_bytes: payload });
        }
        assert_eq!(p.facts.table_bytes_at(gpu, Phase::Load).unwrap(), 2 * unit);
        assert_eq!(refit_pool(&mut p, &owners, 0, |_, _, _| Ok(())).unwrap().pages, 10);

        // Still validate the original table against its backing's lifetime.
        p.facts.driver_page_tables[0].lifetime = Lifetime::TARGET;
        assert!(adopt_prefix_mapping(&mut p.facts, payload, &[2 * unit]).is_err());
        p.facts.driver_page_tables[0].lifetime = Lifetime::RESIDENT;
        adopt_prefix_mapping(&mut p.facts, payload, &[2 * unit]).unwrap();
        assert!(matches!(evaluate(&p.facts, &p.budgets),
            Err(Refusal::Capacity { phase: Phase::PostTargetKv, required, available, .. })
                if required == 18 * unit && available == 16 * unit));
        let chosen = refit_pool(&mut p, &owners, 0, |_, _, _| Ok(())).unwrap();
        assert_eq!(chosen.pages, 8);
        for phase in [Phase::Load, Phase::PostTargetKv, Phase::Ready, Phase::Growth] {
            let row = p.phases.iter().find(|r| r.budget == "gpu" && r.phase == phase).unwrap();
            assert_eq!(row.owned + row.opaque, 16 * unit);
        }
    }

    #[test]
    fn measured_probe_replaces_prior_backing_and_respects_exact_pool() {
        let (mut p, owners, unit) = plan(12, 16 << 20);
        let price = |facts: &mut Facts, groups, _: &[u64]| {
            let backing = if groups <= 10 { 3 * unit } else { 4 * unit };
            install_measurements(facts, &[MeasuredOccupancy { gpu: 0, backing, cache_raw: 0, unattributed: 0 }]);
            Ok(())
        };
        let chosen = refit_pool(&mut p, &owners, 2, price).unwrap();
        assert_eq!((chosen.pages, chosen.groups), (8, 10));
        assert_eq!(p.facts.allocations.iter().filter(|a| a.group == BACKING_OWNER)
            .map(|a| a.bytes).collect::<Vec<_>>(), [3 * unit]);
        let (mut fixed, owners, _) = plan(12, 16 << 20);
        fixed.request.pool = Pin::Exact(fixed.pool_tokens);
        assert!(matches!(refit_pool(&mut fixed, &owners, 2, price), Err(Refusal::Capacity { .. })));
    }

    #[test]
    fn a_measured_charge_shrinks_a_budget_bound_pool_and_keeps_a_free_one() {
        // 16 MiB available, 4 MiB fixed and 12 MiB of KV: the solved pool fills it.
        let (mut bound, owners, unit) = plan(12, 16 * (1 << 20));
        let adopted = refit_pool(&mut bound, &owners, 0, |_, _, _| Ok(())).unwrap();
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
        let adopted = refit_pool(&mut bound, &owners, 0, |_, _, _| Ok(())).unwrap();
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
        let adopted = refit_pool(&mut tight, &owners, 0, |_, _, _| Ok(())).unwrap();
        assert_eq!((adopted.pages, adopted.bytes), (8, vec![8 * unit]));
        let kv = tight.facts.allocations.iter()
            .filter(|owner| owner.category == Category::Kv).map(|owner| owner.bytes).sum::<u64>();
        assert_eq!(kv, 8 * unit, "facts end at the adopted page count, not the last probe");

        // A pool with room to spare keeps every page.
        let (mut slack, owners, _) = plan(12, 24 * (1 << 20));
        assert_eq!(refit_pool(&mut slack, &owners, 0, |_, _, _| Ok(())).unwrap().pages, 12);
    }

    #[test]
    fn engram_placement_resolution_honors_auto_local_spark_and_preload_rules() {
        use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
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
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 8,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 8,
            },
        ];
        let header_refs: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> = headers_owned.iter().collect();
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
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(256u64 << 30),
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
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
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
        let off = cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0);
        assert!(
            HostFacts::prepare_with_engram_placement(
                &config, &header_refs, prefill, 1, 1, 6, 262144, 16, false, None, false, 256 << 20,
                (512u64 << 30, 480u64 << 30), off, None, EngramPlacementMode::Spark, false, None,
                Some("control plane not committed"),
            )
            .is_err(),
            "ENGRAM_PLACEMENT=spark without Commit must fail closed in HostFacts"
        );
        // 2) Auto with ENGRAM_WARM=on resolves to Local and keeps spark_engram_active == false
        //    (no pinned THP RowCache or Uncached scratch) even when Spark commits!
        let auto_warm = HostFacts::prepare_with_engram_placement(
            &config, &header_refs, prefill, 1, 1, 6, 262144, 16, false, None, false, 256 << 20,
            (512u64 << 30, 480u64 << 30), off, None, EngramPlacementMode::Auto, true, Some(&commit), None,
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
            (512u64 << 30, 480u64 << 30),
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(8u64 << 30),
            None, EngramPlacementMode::Auto, false, Some(&commit), None,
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
        use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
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
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 8,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 8,
            },
        ];
        let header_refs: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> = headers_owned.iter().collect();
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
        let preload_auto = cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto;
        for hc_mode in [HostCachePlacementMode::Auto, HostCachePlacementMode::Local] {
            for engram_mode in [EngramPlacementMode::Auto, EngramPlacementMode::Spark] {
                let facts = HostFacts::prepare_with_spark_plan(
                    &config,
                    &header_refs,
                    None,
                    prefill,
                    SINGLE_DECODE,
                    1,
                    cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                    4,
                    1_048_576,
                    64,
                    false,
                    None,
                    true,
                    chunk,
                    host_128g,
                    preload_auto,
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
            None,
            prefill,
            SINGLE_DECODE,
            1,
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            4,
            1_048_576,
            64,
            false,
            None,
            true,
            chunk,
            host_128g,
            preload_auto,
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
            None,
            prefill,
            SINGLE_DECODE,
            1,
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            4,
            1_048_576,
            64,
            false,
            None,
            true,
            chunk,
            host_128g,
            preload_auto,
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
            None,
            prefill,
            SINGLE_DECODE,
            1,
            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            4,
            1_048_576,
            64,
            false,
            None,
            true,
            chunk,
            (512u64 << 30, 480u64 << 30),
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(256u64 << 30),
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
                None,
                prefill,
                SINGLE_DECODE,
                1,
                cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                0,
                1_048_576,
                64,
                false,
                None,
                true,
                chunk,
                host_128g,
                preload_auto,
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
        use cuteafd_loader_io::{formats::mapped_table::row_cache::Lookup, formats::mapped_table::row_cache::RowCache, formats::mapped_table::row_cache::RowClass};
        use cuteafd_loader_io::formats::mapped_table::TableStats;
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
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
        let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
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
        let one_layer_working = cuteafd_loader_placement::placement::SparkWorkingSet {
            rtx_layers: Vec::new(),
            spark_layers: one_layer_layers.to_vec(),
            spark_ranks: 4,
            prefill_lanes: 2,
        };
        let one_layer_resident = cuteafd_loader_placement::placement::SparkAssignment::resident_from_catalog(
            &catalog,
            &one_layer_working,
            0,
            cuteafd_loader_placement::placement::SparkResidentLayout::Native { world: 4, rank: 0 },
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
        use cuteafd_loader_plan::plan::layout::LayoutOptions;

        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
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
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
        let headers: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> =
            catalog.tensors().iter().map(|t| &t.metadata).collect();
        let expected_vision =
            crate::placement::families::deepseek_v41::weight_layout::vision_layout_from_headers(
                headers.iter().copied(),
            )?
            .bytes() as u64
            + crate::placement::families::deepseek_v41::resident::vision_scratch_bytes()
            + cuteafd_loader_plan::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES;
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
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 8,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 256],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 8],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 8,
            },
        ];
        let strided = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.strided_0".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![cuteafd_core::ENGRAM_ROWS[0] as usize, 264],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[0] * 264,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.strided_0".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![cuteafd_core::ENGRAM_ROWS[1] as usize, 264],
                byte_offset: 0,
                byte_length: cuteafd_core::ENGRAM_ROWS[1] * 264,
            },
        ];
        let non_strided_refs: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> = non_strided.iter().collect();
        let strided_refs: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> = strided.iter().collect();
        let prefill = PrefillShape { rows: 2752, waves: 2 };
        let host_512g = (512u64 << 30, 480u64 << 30);
        let leftovers = [50u64 << 30; 6];
        let commit = RemoteArenaDecision::Commit;

        // 1. Explicit ENGRAM_PLACEMENT=spark with any explicit nonzero MAPPED_SCALE_PRELOAD_GIB refuses with typed error.
        use cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy;
        for cap in [1u64, 6u64 << 30, 189u64 << 30] {
            let err = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
                256 << 20, host_512g, ScalePreloadPolicy::CapBytes(cap), None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Spark, false, Some(&leftovers), Some(&commit), None,
            )
            .unwrap_err();
            assert_eq!(
                err.downcast_ref::<SparkEngramPreloadConflict>(),
                Some(&SparkEngramPreloadConflict { preload_cap_bytes: cap }),
                "cap={cap}"
            );
        }
        // Explicit ENGRAM_PLACEMENT=spark with ScalePreloadPolicy::Auto succeeds and suppresses local preload to 0.
        let spark_auto_policy = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Spark, false, Some(&leftovers), Some(&commit), None,
        )?;
        assert_eq!(spark_auto_policy.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(spark_auto_policy.mapped.preloaded_bytes, 0);

        // 2. Local non-strided checkpoint honors scale-only (6 GiB) and full-table (200 GiB) preload.
        let local_scales = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(6u64 << 30), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert!(local_scales.mapped.preloaded_bytes > 0);
        assert!(!local_scales.mapped.tables_preloaded());
        let local_full = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(200u64 << 30), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert!(local_full.mapped.tables_preloaded());

        // 3. Local strided checkpoint (#16840 contract): scale-only cap stays 0; >= 189 GiB preloads full tables.
        let strided_scales = HostFacts::prepare_with_spark_plan(
            &config, &strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(6u64 << 30), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert_eq!(strided_scales.mapped.preloaded_bytes, 0);
        assert!(!strided_scales.mapped.tables_preloaded());
        let strided_full = HostFacts::prepare_with_spark_plan(
            &config, &strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(200u64 << 30), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Local, false, Some(&leftovers), None, None,
        )?;
        assert!(strided_full.mapped.tables_preloaded());
        assert!(strided_full.mapped.preloaded_bytes >= (185u64 << 30));

        // 4. ENGRAM_PLACEMENT=auto selecting Spark offload (when tables are un-preloaded) logs suppression
        //    to preloaded_bytes = 0 instead of refusing, while full-table preload stays Local.
        let auto_spark = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(6u64 << 30), None, HostCachePlacementMode::Auto,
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
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(200u64 << 30), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, Some(&leftovers), Some(&commit), None,
        )?;
        assert_eq!(auto_preloaded.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(auto_preloaded.mapped.tables_preloaded());

        // 5. Item #1684: ScalePreloadPolicy::Auto preloads ONLY separate split scale tensors when
        //    Engram stays Local and host_total >= 60 GiB (64 GB installed, e.g. ~62.5 GiB MemTotal);
        //    Spark still wins under ENGRAM_PLACEMENT=auto; full 189 GiB row tables are NEVER
        //    preloaded under Auto even on 512 GiB host; 48 GiB / 59.9 GiB stay mapped-only;
        //    60 GiB / 62.5 GiB / 63.9 GiB preload; StridedPLE stays 0; CapBytes(0) forces off.
        let host_48g = (48u64 << 30, 46u64 << 30);
        let host_59_9g = ((60u64 << 30) - (100 << 20), (60u64 << 30) - (200 << 20));
        let host_60g = (60u64 << 30, 56u64 << 30);
        let host_62_5g = ((62u64 << 30) + (512 << 20), 58u64 << 30);
        let host_63_9g = ((64u64 << 30) - (100 << 20), 58u64 << 30);
        let auto_spark_wins = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 6, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, Some(&leftovers), Some(&commit), None,
        )?;
        assert_eq!(auto_spark_wins.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(auto_spark_wins.mapped.preloaded_bytes, 0);
        assert!(auto_spark_wins.owners.iter().all(|o| o.group != "mapped-tables/preloaded (coordinator local)"));

        for host_below in [host_48g, host_59_9g] {
            let auto_local_below = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, None, false,
                256 << 20, host_below, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            assert_eq!(auto_local_below.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert_eq!(auto_local_below.mapped.preloaded_bytes, 0);
            assert!(auto_local_below.mapped.reason.contains("60 GiB"), "{}", auto_local_below.mapped.reason);
        }

        let expected_fp8_scales = (cuteafd_core::ENGRAM_ROWS[0] + cuteafd_core::ENGRAM_ROWS[1]) * 8;
        for host in [host_60g, host_62_5g, host_63_9g, host_512g] {
            let auto_local = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, None, false,
                256 << 20, host, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            assert_eq!(auto_local.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert_eq!(auto_local.mapped.preloaded, 2);
            assert_eq!(auto_local.mapped.preloaded_bytes, expected_fp8_scales);
            assert_eq!(
                auto_local.mapped.cap_bytes,
                cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES
            );
            assert!(!auto_local.mapped.tables_preloaded());
            assert_eq!(
                auto_local
                    .owners
                    .iter()
                    .find(|o| o.group == "mapped-tables/preloaded (coordinator local)")
                    .expect("preloaded scale owner")
                    .bytes,
                expected_fp8_scales
            );
        }

        // 6. Review #5781 [IMPORTANT #2]: Under `ScalePreloadPolicy::Auto`, never refuse a
        //    previously-fitting start or push local HostCache to Sparks when remaining host RAM
        //    after fixed owners + local HostCache quota cannot hold the split scales!
        //    Explicit numeric `CapBytes(8 GiB)` preserves today's behavior unchanged.
        use cuteafd_core::remote_arena::ResolvedHostCachePlacement;
        let chunk = 256u64 << 20;
        let spark3_leftovers = [50u64 << 30; 3]; // fits 32+ GiB KV on Sparks, too small for 189 GiB Engram
        for (host_label, host_ram) in [
            ("64gb-real", host_62_5g),
            ("96gb", (96u64 << 30, 90u64 << 30)),
        ] {
            // Measure exact fixed owners without scale preload for 0 Sparks and 3 Sparks.
            let base_0 = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, Some(0), false,
                chunk, host_ram, ScalePreloadPolicy::CapBytes(0), None, HostCachePlacementMode::Local,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            let base_3 = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 3, 262144, 16, false, Some(0), false,
                chunk, host_ram, ScalePreloadPolicy::CapBytes(0), None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto, false, Some(&spark3_leftovers), Some(&commit), None,
            )?;
            assert_eq!(base_3.engram_decision.resolved, ResolvedEngramPlacement::Local);
            let quota_leaving_3g_0 = (host_ram.1 - base_0.host_budget.fixed_owners - (3u64 << 30)) / chunk * chunk;
            let quota_leaving_3g_3 = (host_ram.1 - base_3.host_budget.fixed_owners - (3u64 << 30)) / chunk * chunk;
            let quota_leaving_8g_0 = (host_ram.1 - base_0.host_budget.fixed_owners - (8u64 << 30)) / chunk * chunk;
            let quota_leaving_8g_3 = (host_ram.1 - base_3.host_budget.fixed_owners - (8u64 << 30)) / chunk * chunk;

            // (a) Tight 3 GiB headroom + 0 Sparks / HOST_CACHE_PLACEMENT=local + Auto:
            //     suppresses auto scale preload cleanly and keeps full local HostCache fitting!
            for hc_mode in [HostCachePlacementMode::Local, HostCachePlacementMode::Auto] {
                let tight_local = HostFacts::prepare_with_spark_plan(
                    &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, Some(quota_leaving_3g_0), true,
                    chunk, host_ram, ScalePreloadPolicy::Auto, None, hc_mode,
                    EngramPlacementMode::Auto, false, None, None, None,
                )?;
                assert_eq!(tight_local.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{host_label} {hc_mode}");
                assert_eq!(tight_local.prefix_bytes, quota_leaving_3g_0, "{host_label} {hc_mode}");
                assert!(tight_local.host_budget.fits_local(), "{host_label} {hc_mode}");
                assert_eq!(tight_local.mapped.preloaded, 0, "{host_label} {hc_mode}");
                assert_eq!(tight_local.mapped.preloaded_bytes, 0, "{host_label} {hc_mode}");
                assert!(
                    tight_local.mapped.reason.contains("insufficient host RAM after fixed owners and host cache"),
                    "{host_label} {hc_mode}: {}",
                    tight_local.mapped.reason
                );
                assert!(tight_local.owners.iter().all(|o| o.group != "mapped-tables/preloaded (coordinator local)"));
            }

            // (b) Tight 3 GiB headroom + 1x3 Sparks (Engram stays Local) + HOST_CACHE_PLACEMENT=auto + Auto:
            //     MUST KEEP HOST CACHE LOCAL (NOT pushed to Sparks!), preflight untouched, scales mapped!
            let preflight_calls = std::sync::atomic::AtomicUsize::new(0);
            let tight_sparks = HostFacts::prepare_with_spark_plan_and_preflight(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 3, 262144, 16, false, Some(quota_leaving_3g_3), true,
                chunk, host_ram, ScalePreloadPolicy::Auto, None, 0, HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto, false, Some(&spark3_leftovers), Some(&commit), None,
                || {
                    preflight_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                },
            )?;
            assert_eq!(preflight_calls.load(std::sync::atomic::Ordering::Relaxed), 0, "{host_label}: must not probe Spark KV when local fits");
            assert_eq!(tight_sparks.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{host_label}");
            assert!(!tight_sparks.spark_host_cache_active, "{host_label}");
            assert_eq!(tight_sparks.prefix_bytes, quota_leaving_3g_3, "{host_label}");
            assert_eq!(tight_sparks.spark_remote_arena_plan.as_ref().unwrap().kv.granted_cluster_bytes, 0, "{host_label}");
            assert!(tight_sparks.host_budget.fits_local(), "{host_label}");
            assert_eq!(tight_sparks.mapped.preloaded, 0, "{host_label}");
            assert_eq!(tight_sparks.mapped.preloaded_bytes, 0, "{host_label}");
            assert!(
                tight_sparks.mapped.reason.contains("insufficient host RAM after fixed owners and host cache"),
                "{host_label}: {}",
                tight_sparks.mapped.reason
            );

            // (c) Ample 8 GiB headroom (>= 5.72 GiB official scales) + Auto:
            //     PRELOADS scales AND keeps local HostCache intact on both 0 Sparks and 1x3 Sparks!
            let ample_0 = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, Some(quota_leaving_8g_0), true,
                chunk, host_ram, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Local,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            assert_eq!(ample_0.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{host_label}");
            assert_eq!(ample_0.prefix_bytes, quota_leaving_8g_0, "{host_label}");
            assert!(ample_0.host_budget.fits_local(), "{host_label}");
            assert_eq!(ample_0.mapped.preloaded, 2, "{host_label}");
            assert_eq!(ample_0.mapped.preloaded_bytes, expected_fp8_scales, "{host_label}");

            let ample_3 = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 3, 262144, 16, false, Some(quota_leaving_8g_3), true,
                chunk, host_ram, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto, false, Some(&spark3_leftovers), Some(&commit), None,
            )?;
            assert_eq!(ample_3.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{host_label}");
            assert_eq!(ample_3.prefix_bytes, quota_leaving_8g_3, "{host_label}");
            assert!(ample_3.host_budget.fits_local(), "{host_label}");
            assert_eq!(ample_3.mapped.preloaded, 2, "{host_label}");
            assert_eq!(ample_3.mapped.preloaded_bytes, expected_fp8_scales, "{host_label}");

            // (d) Exact byte boundary for Auto: remaining == scale_bytes admits; scale_bytes - 1 skips.
            let exact_fit_avail = base_0.host_budget.fixed_owners + quota_leaving_8g_0 + expected_fp8_scales;
            let exact_admit = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, Some(quota_leaving_8g_0), true,
                chunk, (host_ram.0.max(exact_fit_avail), exact_fit_avail), ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Local,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            assert_eq!(exact_admit.mapped.preloaded_bytes, expected_fp8_scales, "{host_label} exact fit");
            assert!(exact_admit.host_budget.fits_local(), "{host_label} exact fit");
            let one_byte_short = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, Some(quota_leaving_8g_0), true,
                chunk, (host_ram.0.max(exact_fit_avail), exact_fit_avail - 1), ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Local,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            assert_eq!(one_byte_short.mapped.preloaded_bytes, 0, "{host_label} 1B short");
            assert!(one_byte_short.host_budget.fits_local(), "{host_label} 1B short");

            // (e) Explicit numeric MAPPED_SCALE_PRELOAD_GIB=8 on tight 3 GiB host preserves
            //     today's explicit-cap behavior unchanged (preloads scales -> local budget overflows,
            //     and HOST_CACHE_PLACEMENT=auto overflows to Sparks when Sparks fit!).
            let explicit_tight_local = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, Some(quota_leaving_3g_0), true,
                chunk, host_ram, ScalePreloadPolicy::CapBytes(8u64 << 30), None, HostCachePlacementMode::Local,
                EngramPlacementMode::Auto, false, None, None, None,
            )?;
            assert_eq!(explicit_tight_local.mapped.preloaded_bytes, expected_fp8_scales, "{host_label} explicit local");
            assert!(!explicit_tight_local.host_budget.fits_local(), "{host_label} explicit local must overflow host budget");

            let explicit_tight_sparks = HostFacts::prepare_with_spark_plan(
                &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 3, 262144, 16, false, Some(quota_leaving_3g_3), true,
                chunk, host_ram, ScalePreloadPolicy::CapBytes(8u64 << 30), None, HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto, false, Some(&spark3_leftovers), Some(&commit), None,
            )?;
            assert_eq!(explicit_tight_sparks.mapped.preloaded_bytes, expected_fp8_scales, "{host_label} explicit sparks");
            assert_eq!(explicit_tight_sparks.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark, "{host_label} explicit sparks must preserve overflow to Spark");
            assert_eq!(explicit_tight_sparks.prefix_bytes, 0, "{host_label} explicit sparks");
        }
        // Synthetic > 8 GiB scale tensors (~9 GiB across 2 layers) are rejected under `Auto`
        // (8 GiB auto cap) even on a 512 GiB host, while explicit CapBytes(12 GiB) admits them.
        let big_rows = (4_500u64 << 20) / 8;
        let big_scale_headers = vec![
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![big_rows as usize, 256],
                byte_offset: 0,
                byte_length: big_rows * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![big_rows as usize, 8],
                byte_offset: 0,
                byte_length: big_rows * 8,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![big_rows as usize, 256],
                byte_offset: 0,
                byte_length: big_rows * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![big_rows as usize, 8],
                byte_offset: 0,
                byte_length: big_rows * 8,
            },
        ];
        let big_scale_refs: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> =
            big_scale_headers.iter().collect();
        let big_auto_rejected = HostFacts::prepare_with_spark_plan(
            &config, &big_scale_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, None, None, None,
        )?;
        assert_eq!(big_auto_rejected.mapped.preloaded, 0);
        assert_eq!(big_auto_rejected.mapped.preloaded_bytes, 0);
        assert_eq!(
            big_auto_rejected.mapped.cap_bytes,
            cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES
        );
        assert!(big_auto_rejected.mapped.reason.contains("8 GiB auto scale preload cap"));
        let big_explicit_12g = HostFacts::prepare_with_spark_plan(
            &config, &big_scale_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(12u64 << 30), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, None, None, None,
        )?;
        assert_eq!(big_explicit_12g.mapped.preloaded, 2);
        assert_eq!(big_explicit_12g.mapped.preloaded_bytes, big_rows * 8 * 2);
        let auto_strided_local = HostFacts::prepare_with_spark_plan(
            &config, &strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::Auto, None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, None, None, None,
        )?;
        assert_eq!(auto_strided_local.mapped.preloaded_bytes, 0);
        let explicit_zero_local = HostFacts::prepare_with_spark_plan(
            &config, &non_strided_refs, None, prefill, SINGLE_DECODE, 1, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 0, 262144, 16, false, None, false,
            256 << 20, host_512g, ScalePreloadPolicy::CapBytes(0), None, HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto, false, None, None, None,
        )?;
        assert_eq!(explicit_zero_local.mapped.preloaded_bytes, 0);
        Ok(())
    }

    #[test]
    fn evaluate_spark_engram_candidate_allows_all_feasible_topologies_and_blocks_abi_gaps() {
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, RemoteArenaDecision, ENGRAM_FP8_ROW_BYTES, ENGRAM_FQ6_ROW_BYTES,
            ENGRAM_INT8ROW_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
        };

        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        assert_eq!(
            VERIFIED_AUTO_ENGRAM_CELLS,
            &[(1, 4, "fp8", "96gb"), (1, 4, "strided-ple", "96gb")]
        );
        assert!(is_verified_auto_engram_cell(1, 4, "fp8", pro_bytes));
        assert!(is_verified_auto_engram_cell(1, 4, "strided-ple", pro_bytes));
        assert!(is_verified_auto_engram_cell(1, 4, "fp8", 96u64 << 30));
        // 32 GB cards (e.g. RTX 5090 / simulated 32 GiB cap) are unverified even on (1, 4).
        assert!(!is_verified_auto_engram_cell(1, 4, "fp8", 32u64 << 30));
        assert!(!is_verified_auto_engram_cell(1, 4, "strided-ple", 32u64 << 30));
        assert!(!is_verified_auto_engram_cell(2, 4, "fp8", pro_bytes));
        assert!(!is_verified_auto_engram_cell(1, 6, "fp8", pro_bytes));
        assert!(!is_verified_auto_engram_cell(2, 6, "fp8", pro_bytes));
        assert!(!is_verified_auto_engram_cell(1, 4, "nvfp4", pro_bytes));

        // Every Spark world > 0 with supported 264 B/row FP8/StridedPLE Engram tables (including
        // ModelOpt NVFP4 routed-expert checkpoints, which keep 264 B/row paired FP8 Engram) is
        // eligible under ENGRAM_PLACEMENT=auto; physical Spark RAM admission decides fit.
        for row_bytes in [
            ENGRAM_FP8_ROW_BYTES,
            ENGRAM_INT8ROW_ROW_BYTES,
            ENGRAM_FQ6_ROW_BYTES,
        ] {
            for sparks in [1usize, 2, 3, 4, 5, 6, 8] {
                assert_eq!(
                    evaluate_spark_engram_candidate(
                        EngramPlacementMode::Auto,
                        row_bytes,
                        false,
                        sparks,
                    ),
                    (Some(RemoteArenaDecision::Commit), None),
                    "row_bytes={row_bytes} sparks={sparks} must not be blocked by any topology allowlist"
                );
            }
        }

        // Genuine ABI incompatibilities stay Local with an explicit typed reason:
        // 1. 144 B/row NVFP4 Engram table encoding (not yet wired in OfficialV41Catalog::map_engram).
        let (nvfp4_tbl_dec, nvfp4_tbl_reason) = evaluate_spark_engram_candidate(
            EngramPlacementMode::Auto,
            ENGRAM_NVFP4_ROW_BYTES,
            false,
            4,
        );
        assert!(nvfp4_tbl_dec.is_none());
        let nvfp4_tbl_reason = nvfp4_tbl_reason.expect("144 B/row refusal reason");
        assert!(
            nvfp4_tbl_reason.contains("NVFP4 Engram table encoding")
                && nvfp4_tbl_reason.contains("map_engram"),
            "{nvfp4_tbl_reason}"
        );

        // 2. EXL3 V4.1 checkpoints (refused by read_official_v41_role_catalog / engram catalog).
        let (exl3_dec, exl3_reason) = evaluate_spark_engram_candidate(
            EngramPlacementMode::Auto,
            ENGRAM_FP8_ROW_BYTES,
            true,
            4,
        );
        assert!(exl3_dec.is_none());
        assert!(exl3_reason.unwrap().contains("EXL3"));

        // 3. Unknown row width.
        let (odd_dec, odd_reason) =
            evaluate_spark_engram_candidate(EngramPlacementMode::Auto, 512, false, 4);
        assert!(odd_dec.is_none());
        assert!(odd_reason
            .unwrap()
            .contains("unsupported Engram table encoding (512 B/row"));

        // 0 Sparks defers cleanly to resolve_engram_placement's "no Spark ranks available".
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Auto,
                ENGRAM_FP8_ROW_BYTES,
                false,
                0,
            ),
            (None, None)
        );

        // Explicit Spark/Local override regardless of cell verification.
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Spark,
                ENGRAM_NVFP4_ROW_BYTES,
                false,
                6,
            ),
            (Some(RemoteArenaDecision::Commit), None)
        );
        assert_eq!(
            evaluate_spark_engram_candidate(
                EngramPlacementMode::Local,
                ENGRAM_FP8_ROW_BYTES,
                false,
                4,
            ),
            (None, None)
        );
    }

    #[test]
    fn host_facts_auto_engram_emits_unqualified_work_only_for_unverified_spark_promotions()
    -> anyhow::Result<()> {
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, HostCachePlacementMode, RemoteArenaDecision,
            ResolvedEngramPlacement,
        };
        use cuteafd_core::unqualified_work::{
            format_unqualified_work, UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET,
        };
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Level, Metadata, Subscriber};

        #[derive(Debug)]
        struct RecordedEvent {
            target: String,
            level: Level,
            fields: BTreeMap<String, String>,
        }
        struct Recorder<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Recorder<'_> {
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0
                    .insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        struct Capture(Arc<Mutex<Vec<RecordedEvent>>>);
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.target() == UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
                    return;
                }
                let mut fields = BTreeMap::new();
                event.record(&mut Recorder(&mut fields));
                self.0.lock().unwrap().push(RecordedEvent {
                    target: event.metadata().target().to_owned(),
                    level: *event.metadata().level(),
                    fields,
                });
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        ))?;
        let mut nvfp4_config = config.clone();
        nvfp4_config["quantization_config"]["moe_quant_algo"] = serde_json::json!("NVFP4");

        let paired_headers = [
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![384_006_168, 256],
                byte_offset: 0,
                byte_length: 384_006_168 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![384_006_168, 8],
                byte_offset: 0,
                byte_length: 384_006_168 * 8,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![384_016_682, 256],
                byte_offset: 0,
                byte_length: 384_016_682 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![384_016_682, 8],
                byte_offset: 0,
                byte_length: 384_016_682 * 8,
            },
        ];
        let paired_refs: Vec<_> = paired_headers.iter().collect();
        let strided_headers = [
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.strided_00000".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![384_006_168, 264],
                byte_offset: 0,
                byte_length: 384_006_168 * 264,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.strided_00000".into(),
                dtype: cuteafd_core::DType::U8,
                shape: vec![384_016_682, 264],
                byte_offset: 0,
                byte_length: 384_016_682 * 264,
            },
        ];
        let strided_refs: Vec<_> = strided_headers.iter().collect();
        let prefill = PrefillShape {
            rows: 2048,
            waves: 2,
        };
        let host_128g = (128u64 << 30, 120u64 << 30);
        let commit = RemoteArenaDecision::Commit;

        let run_case = |cfg: &serde_json::Value,
                        hdrs: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
                        gpus: usize,
                        min_rtx_bytes: u64,
                        sparks: usize,
                        leftovers: Vec<u64>,
                        mode: EngramPlacementMode|
         -> anyhow::Result<(HostFacts, Vec<RecordedEvent>)> {
            let events = Arc::new(Mutex::new(Vec::new()));
            let facts = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&events)), || {
                HostFacts::prepare_with_spark_plan(
                    cfg,
                    hdrs,
                    None,
                    prefill,
                    SINGLE_DECODE,
                    gpus,
                    min_rtx_bytes,
                    sparks,
                    262_144,
                    16,
                    false,
                    None,
                    false,
                    256 << 20,
                    host_128g,
                    cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
                    None,
                    HostCachePlacementMode::Auto,
                    mode,
                    false,
                    (!leftovers.is_empty()).then_some(leftovers.as_slice()),
                    Some(&commit),
                    None,
                )
            })?;
            let captured = std::mem::take(&mut *events.lock().unwrap());
            Ok((facts, captured))
        };

        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let card_32g = 32u64 << 30;

        // 1. Verified Cell 1 (1xRTX 96 GB + 4xSpark FP8 & StridedPLE): promotes to Spark silently (0 warnings).
        for hdrs in [paired_refs.as_slice(), strided_refs.as_slice()] {
            let (facts, evs) = run_case(
                &config,
                hdrs,
                1,
                pro_bytes,
                4,
                vec![70u64 << 30; 4],
                EngramPlacementMode::Auto,
            )?;
            assert_eq!(facts.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert!(facts.engram_unqualified_warning.is_none());
            assert!(evs.is_empty(), "verified cell 1 must emit 0 warnings: {evs:?}");
        }

        // 2. Unverified feasible cells (including 32 GB card on 1x4!) populate structured
        //    `engram_unqualified_warning` WITHOUT emitting tracing events during speculative
        //    `prepare_with_spark_plan`; emitting the returned warning produces the exact event.
        for (cfg, hdrs, gpus, min_rtx_bytes, sparks, leftover_gib, expected_cell) in [
            (&config, paired_refs.as_slice(), 2, pro_bytes, 6, 70u64, "2xRTX+6xSpark/fp8"),
            (&config, strided_refs.as_slice(), 2, pro_bytes, 4, 70u64, "2xRTX+4xSpark/strided-ple"),
            (&config, paired_refs.as_slice(), 1, pro_bytes, 6, 70u64, "1xRTX+6xSpark/fp8"),
            (&nvfp4_config, paired_refs.as_slice(), 1, pro_bytes, 4, 70u64, "1xRTX+4xSpark/nvfp4"),
            (&config, paired_refs.as_slice(), 1, card_32g, 4, 70u64, "1xRTX-32gb+4xSpark/fp8"),
            (&config, strided_refs.as_slice(), 1, card_32g, 4, 70u64, "1xRTX-32gb+4xSpark/strided-ple"),
        ] {
            let (facts, speculative_evs) = run_case(
                cfg,
                hdrs,
                gpus,
                min_rtx_bytes,
                sparks,
                vec![leftover_gib << 30; sparks],
                EngramPlacementMode::Auto,
            )?;
            assert_eq!(facts.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert!(
                speculative_evs.is_empty(),
                "prepare_with_spark_plan must not emit tracing warnings directly for {expected_cell}: {speculative_evs:?}"
            );
            let warning = facts
                .engram_unqualified_warning
                .as_ref()
                .unwrap_or_else(|| panic!("expected structured warning for {expected_cell}"));
            let expected_msg = format_unqualified_work(
                "engram_placement",
                "deepseek_v41",
                expected_cell,
                UNVERIFIED_AUTO_ENGRAM_DETAIL,
            );
            assert_eq!(warning.cell, expected_cell);
            assert_eq!(warning.format(), expected_msg);

            let emitted = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&emitted)), || {
                warning.emit();
            });
            let evs = std::mem::take(&mut *emitted.lock().unwrap());
            assert_eq!(evs.len(), 1, "expected 1 warning on emit for {expected_cell}: {evs:?}");
            assert_eq!(evs[0].target, UNQUALIFIED_WORK_TARGET);
            assert_eq!(evs[0].level, Level::WARN);
            assert_eq!(evs[0].fields.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
            assert_eq!(evs[0].fields.get("area").map(String::as_str), Some("engram_placement"));
            assert_eq!(evs[0].fields.get("family").map(String::as_str), Some("deepseek_v41"));
            assert_eq!(evs[0].fields.get("cell").map(String::as_str), Some(expected_cell));
            assert_eq!(evs[0].fields.get("detail").map(String::as_str), Some(UNVERIFIED_AUTO_ENGRAM_DETAIL));
            assert_eq!(evs[0].fields.get("message").map(String::as_str), Some(expected_msg.as_str()));
        }

        // 3. Insufficient Spark RAM (e.g. 1xRTX+3xSpark with 40 GiB leftover < 62.95 GiB required):
        //    stays Local cleanly with ZERO [UNQUALIFIED_WORK] warnings!
        let (tight_facts, tight_evs) = run_case(
            &config,
            &paired_refs,
            1,
            pro_bytes,
            3,
            vec![40u64 << 30; 3],
            EngramPlacementMode::Auto,
        )?;
        assert_eq!(tight_facts.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(tight_facts.engram_unqualified_warning.is_none());
        assert!(tight_evs.is_empty(), "Local fallback must not emit [UNQUALIFIED_WORK]: {tight_evs:?}");

        // 4. Explicit ENGRAM_PLACEMENT=spark does not emit the Auto promotion warning.
        let (explicit_facts, explicit_evs) = run_case(
            &config,
            &paired_refs,
            2,
            pro_bytes,
            6,
            vec![70u64 << 30; 6],
            EngramPlacementMode::Spark,
        )?;
        assert_eq!(explicit_facts.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(explicit_facts.engram_unqualified_warning.is_none());
        assert!(explicit_evs.is_empty());

        Ok(())
    }

    /// Item #821 + Review #3043: `HOST_CACHE_PLACEMENT=auto` decides by the exact shared
    /// coordinator host budget (`quota <= headroom` stays Local; `quota > headroom` promotes to
    /// Spark when Spark attic fits after protecting `ENGRAM_PLACEMENT=auto` and RDMA +
    /// `GpuLandingProbe` preflight passes), emits `[UNQUALIFIED_WORK]` on every `auto -> spark`
    /// promotion, and logs structured budget fields once via `log_host_cache_decision`.
    #[test]
    fn host_cache_auto_decides_by_host_budget_engram_protection_and_preflight() -> anyhow::Result<()> {
        use cuteafd_core::remote_arena::{
            plan_spark_kv_arena, EngramColumnMap, EngramPlacementMode, HostCachePlacementMode,
            RemoteArenaDecision, RemoteArenaOwner, ResolvedEngramPlacement,
            ResolvedHostCachePlacement, ENGRAM_FP8_ROW_BYTES, REMOTE_ARENA_DMABUF_ALIGN,
            REMOTE_ARENA_STRIPE_BYTES,
        };
        use cuteafd_core::unqualified_work::{
            format_unqualified_work, UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET,
        };
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Level, Metadata, Subscriber};

        #[derive(Debug, Default)]
        struct Ev {
            target: String,
            level: Option<Level>,
            fields: BTreeMap<String, String>,
        }
        struct Rec<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Rec<'_> {
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_u64(&mut self, field: &Field, value: u64) {
                self.0.insert(field.name().to_owned(), value.to_string());
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        struct Capture {
            target_filter: Option<&'static str>,
            events: Arc<Mutex<Vec<Ev>>>,
        }
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                self.target_filter
                    .is_none_or(|t| metadata.target() == t)
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if self
                    .target_filter
                    .is_some_and(|t| event.metadata().target() != t)
                {
                    return;
                }
                let mut fields = BTreeMap::new();
                event.record(&mut Rec(&mut fields));
                self.events.lock().unwrap().push(Ev {
                    target: event.metadata().target().to_owned(),
                    level: Some(*event.metadata().level()),
                    fields,
                });
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        ))?;
        let headers = [
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![384_006_168, 256],
                byte_offset: 0,
                byte_length: 384_006_168 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.1.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![384_006_168, 8],
                byte_offset: 0,
                byte_length: 384_006_168 * 8,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.weight".into(),
                dtype: cuteafd_core::DType::F8E4M3,
                shape: vec![384_016_682, 256],
                byte_offset: 0,
                byte_length: 384_016_682 * 256,
            },
            cuteafd_loader_io::SafetensorsTensorMetadata {
                name: "layers.14.engram.embed.scale".into(),
                dtype: cuteafd_core::DType::F8E8M0,
                shape: vec![384_016_682, 8],
                byte_offset: 0,
                byte_length: 384_016_682 * 8,
            },
        ];
        let header_refs: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> = headers.iter().collect();
        let prefill = PrefillShape { rows: 2048, waves: 2 };
        let chunk = 256u64 << 20;
        let commit = RemoteArenaDecision::Commit;
        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let host_192g = (192u64 << 30, 184u64 << 30);
        let host_tight = (48u64 << 30, 26u64 << 30);
        let fp8_4_map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 4)?;
        let engram_4_per_rank =
            fp8_4_map.per_rank_accounting(REMOTE_ARENA_DMABUF_ALIGN as u64)?.total_bytes();
        let kv_32g_4spark_per_rank = plan_spark_kv_arena(
            &[u64::MAX; 4],
            32u64 << 30,
            REMOTE_ARENA_DMABUF_ALIGN as u64,
        )?
        .per_rank_accounting
        .total_bytes();
        let spacious_6_leftovers = [70u64 << 30; 6];

        let links = V41SparkLinks { decode_lanes: 2, ..SINGLE_DECODE };
        let per_rank = links.ring_bytes(prefill.rows as u32, cuteafd_loader_placement::serving_capacity::configured_spark_rings()?)?;
        let check_rings = |facts: &HostFacts| {
            let bytes = facts.owners.iter().filter(|o| o.group == "transport/rdma-rings")
                .map(|o| o.bytes).collect::<Vec<_>>();
            assert_eq!(bytes, [6 * per_rank]);
        };

        // 1. Coordinator host budget fits -> stays Local, zero Spark KV deduction, preflight NOT called.
        let preload_off = cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0);
        let preflight_calls = AtomicUsize::new(0);
        let prepare = |links| HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            links,
            2,
            pro_bytes,
            6,
            1_048_576,
            16,
            true,
            None,
            true,
            chunk,
            host_192g,
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&spacious_6_leftovers),
            Some(&commit),
            None,
            || {
                preflight_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        );
        let idle = prepare(V41SparkLinks { active: false, ..links })?;
        // Fully onboard experts leave Remote Engram's landing MRs in place.
        // The spot-check buffer is released before the per-lane scratch is registered.
        assert!(idle.spark_engram_active);
        for group in [cuteafd_core::remote_arena::OWNER_V41_ENGRAM_ROW_CACHE,
            cuteafd_core::remote_arena::OWNER_V41_ENGRAM_UNCACHED_SCRATCH] {
            assert!(idle.owners.iter().any(|o| o.group == group && o.location == Location::PINNED && o.bytes > 0));
        }
        assert!(idle.owners.iter().all(|o| !matches!(o.group.as_str(), "transport/rdma-rings" | "transport/egress" | "spark-intake")));
        let local_fit = prepare(links)?;
        assert_eq!(preflight_calls.load(Ordering::Relaxed), 0, "local fit must skip Spark KV preflight");
        assert_eq!(local_fit.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        check_rings(&local_fit);
        assert!(!local_fit.spark_host_cache_active);
        assert!(local_fit.prefix_bytes > 0);
        assert!(local_fit.host_cache_unqualified_warning.is_none());
        let reason_lc = local_fit.host_cache_decision.reason.to_ascii_lowercase();
        assert!(
            reason_lc.contains("host budget") && reason_lc.contains("headroom"),
            "expected host-budget reason, got: {}",
            local_fit.host_cache_decision.reason
        );
        assert!(
            !reason_lc.contains("g2") && !reason_lc.contains("g6") && !reason_lc.contains("qualification"),
            "must not carry G2-G6 qualification hold wording: {}",
            local_fit.host_cache_decision.reason
        );
        assert_eq!(local_fit.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(local_fit.spark_remote_arena_plan.as_ref().unwrap().kv.granted_cluster_bytes, 0);

        // 2. Exact boundary (Review #3043 test 1): `quota == headroom` stays Local; BOTH
        //    `available = fixed_owners + quota - 1` (`quota == headroom + 1`) AND explicit
        //    `quota = headroom + 1` promote to Spark when Sparks have room & RDMA passes.
        let fixed_2x6 = local_fit.host_budget.fixed_owners;
        let boundary_quota = 32u64 << 30;
        let host_exact = (128u64 << 30, fixed_2x6 + boundary_quota);
        let host_short_by_1 = (128u64 << 30, fixed_2x6 + boundary_quota - 1);

        let exact_fit = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            links,
            2,
            pro_bytes,
            6,
            1_048_576,
            16,
            true,
            Some(boundary_quota),
            true,
            chunk,
            host_exact,
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&spacious_6_leftovers),
            Some(&commit),
            None,
            || {
                preflight_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )?;
        assert_eq!(preflight_calls.load(Ordering::Relaxed), 0, "quota == headroom must skip Spark KV preflight");
        assert_eq!(exact_fit.host_budget.headroom, boundary_quota);
        assert_eq!(exact_fit.host_budget.quota, boundary_quota);
        assert!(exact_fit.host_budget.fits_local());
        assert_eq!(exact_fit.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        assert_eq!(exact_fit.prefix_bytes, boundary_quota);

        for (label, test_host, test_quota) in [
            ("available-1", host_short_by_1, boundary_quota),
            ("quota+1", host_exact, boundary_quota + 1),
        ] {
            let calls_before = preflight_calls.load(Ordering::Relaxed);
            let over = HostFacts::prepare_with_spark_plan_and_preflight(
                &config,
                &header_refs,
                None,
                prefill,
                links,
                2,
                pro_bytes,
                6,
                1_048_576,
                16,
                true,
                Some(test_quota),
                true,
                chunk,
                test_host,
                preload_off,
                None,
                0,
                HostCachePlacementMode::Auto,
                EngramPlacementMode::Auto,
                false,
                Some(&spacious_6_leftovers),
                Some(&commit),
                None,
                || {
                    preflight_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )?;
            assert_eq!(preflight_calls.load(Ordering::Relaxed), calls_before + 1, "{label}");
            assert_eq!(over.host_budget.quota, over.host_budget.headroom + 1, "{label}");
            assert!(!over.host_budget.fits_local(), "{label}");
            assert_eq!(over.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark, "{label}");
            assert_eq!(over.prefix_bytes, 0, "{label}");
            assert_eq!(over.engram_decision.resolved, ResolvedEngramPlacement::Spark, "{label}");
        }

        // 3. Former 18 GiB mismatch band (Review #3043 test 2):
        //    (64 GiB total, 38 GiB available, 32 GiB quota) AND raptor (192 GiB total, 38 GiB
        //    available, auto quota) are locally admissible and MUST stay Local even when Sparks
        //    have plenty of room!
        let calls_before = preflight_calls.load(Ordering::Relaxed);
        let mismatch_64g = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            SINGLE_DECODE,
            1,
            pro_bytes,
            4,
            262_144,
            16,
            false,
            Some(32u64 << 30),
            true,
            chunk,
            (64u64 << 30, 38u64 << 30),
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&[70u64 << 30; 4]),
            Some(&commit),
            None,
            || {
                preflight_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )?;
        assert_eq!(preflight_calls.load(Ordering::Relaxed), calls_before);
        assert!(mismatch_64g.host_budget.fits_local());
        assert_eq!(mismatch_64g.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        assert_eq!(mismatch_64g.prefix_bytes, 32u64 << 30);
        assert_eq!(mismatch_64g.engram_decision.resolved, ResolvedEngramPlacement::Spark);

        let mismatch_raptor = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            links,
            2,
            pro_bytes,
            6,
            262_144,
            16,
            true,
            None,
            true,
            chunk,
            (192u64 << 30, 38u64 << 30),
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&spacious_6_leftovers),
            Some(&commit),
            None,
            || {
                preflight_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )?;
        assert_eq!(preflight_calls.load(Ordering::Relaxed), calls_before);
        assert_eq!(mismatch_raptor.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        assert_eq!(mismatch_raptor.engram_decision.resolved, ResolvedEngramPlacement::Spark);

        // 4. Coordinator host RAM overflow (32 GiB on 26 GiB available) on spacious 2x6 Sparks ->
        //    promotes auto -> Spark, zero coordinator double-charge, Engram stays Spark, attaches
        //    structured [UNQUALIFIED_WORK] warning, emits ZERO logs during prepare/probe, and
        //    emits ONE structured log with `available`, `fixed_owners`, `headroom`, `quota` on
        //    `log_host_cache_decision`.
        let spec_evs = Arc::new(Mutex::new(Vec::new()));
        let promoted = cuteafd_core::test_tracing::with_default(
            Capture {
                target_filter: None,
                events: Arc::clone(&spec_evs),
            },
            || {
                let _probe = HostFacts::prepare_onboarding_probe(
                    &config,
                    &header_refs,
                    None,
                    prefill,
                    links,
                    2,
                    6,
                    1_048_576,
                    16,
                    true,
                    Some(32u64 << 30),
                    true,
                    chunk,
                    host_tight,
                    preload_off,
                    None,
                    0,
                    HostCachePlacementMode::Auto,
                    EngramPlacementMode::Auto,
                )?;
                check_rings(&_probe);
                assert_eq!(_probe.prefix_bytes, 0, "overflow probe must omit local prefix");
                HostFacts::prepare_with_spark_plan_and_preflight(
                    &config,
                    &header_refs,
                    None,
                    prefill,
                    links,
                    2,
                    pro_bytes,
                    6,
                    1_048_576,
                    16,
                    true,
                    Some(32u64 << 30),
                    true,
                    chunk,
                    host_tight,
                    preload_off,
                    None,
                    0,
                    HostCachePlacementMode::Auto,
                    EngramPlacementMode::Auto,
                    false,
                    Some(&spacious_6_leftovers),
                    Some(&commit),
                    None,
                    || {
                        preflight_calls.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                )
            },
        )?;
        let bad_evs: Vec<_> = spec_evs
            .lock()
            .unwrap()
            .iter()
            .filter(|ev| {
                ev.target == UNQUALIFIED_WORK_TARGET
                    || ev
                        .fields
                        .get("message")
                        .is_some_and(|m| m.contains("HostCache placement resolved"))
            })
            .map(|ev| ev.fields.clone())
            .collect();
        assert!(
            bad_evs.is_empty(),
            "prepare/probe must not emit HostCache resolution logs or [UNQUALIFIED_WORK] warnings directly: {bad_evs:?}"
        );
        let log_evs = Arc::new(Mutex::new(Vec::new()));
        cuteafd_core::test_tracing::with_default(
            Capture {
                target_filter: None,
                events: Arc::clone(&log_evs),
            },
            || {
                promoted.log_host_cache_decision(6);
            },
        );
        {
            let evs = log_evs.lock().unwrap();
            assert_eq!(evs.len(), 1, "log_host_cache_decision must emit exactly one event");
            assert_eq!(evs[0].fields.get("requested").map(String::as_str), Some("auto"));
            assert_eq!(evs[0].fields.get("resolved").map(String::as_str), Some("spark"));
            assert_eq!(
                evs[0].fields.get("available").map(String::as_str),
                Some(host_tight.1.to_string().as_str())
            );
            assert!(evs[0].fields.get("reserve").is_none());
            assert_eq!(
                evs[0].fields.get("fixed_owners").map(String::as_str),
                Some(promoted.host_budget.fixed_owners.to_string().as_str())
            );
            assert_eq!(
                evs[0].fields.get("quota").map(String::as_str),
                Some((32u64 << 30).to_string().as_str())
            );
        }
        assert_eq!(promoted.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
        assert!(promoted.spark_host_cache_active);
        assert_eq!(promoted.prefix_bytes, 0, "auto -> Spark must not double-charge coordinator host RAM");
        check_rings(&promoted);
        assert!(promoted.owners.iter().all(|o| o.group != "host prefix cache"));
        assert_eq!(promoted.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        let plan = promoted.spark_remote_arena_plan.as_ref().unwrap();
        assert!(plan.kv.per_rank_grant.is_some());
        assert!(plan.engram_granted());
        assert_eq!(
            plan.two_phase_grants().iter().map(|g| g.owner).collect::<Vec<_>>(),
            vec![RemoteArenaOwner::Kv, RemoteArenaOwner::Engram]
        );
        let hc_warn = promoted
            .host_cache_unqualified_warning
            .as_ref()
            .expect("every auto -> Spark promotion must carry host_cache_placement [UNQUALIFIED_WORK] warning");
        assert_eq!(hc_warn.area, "host_cache_placement");
        assert_eq!(hc_warn.family, "deepseek_v41");
        assert_eq!(hc_warn.cell, "2xRTX+6xSpark/spark-kv");
        let expected_msg = format_unqualified_work(
            "host_cache_placement",
            "deepseek_v41",
            "2xRTX+6xSpark/spark-kv",
            UNVERIFIED_AUTO_HOST_CACHE_DETAIL,
        );
        assert_eq!(hc_warn.format(), expected_msg);
        let emitted = Arc::new(Mutex::new(Vec::new()));
        cuteafd_core::test_tracing::with_default(
            Capture {
                target_filter: Some(UNQUALIFIED_WORK_TARGET),
                events: Arc::clone(&emitted),
            },
            || {
                hc_warn.emit();
            },
        );
        let evs = emitted.lock().unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].target, UNQUALIFIED_WORK_TARGET);
        assert_eq!(evs[0].level, Some(Level::WARN));
        assert_eq!(evs[0].fields.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
        assert_eq!(evs[0].fields.get("area").map(String::as_str), Some("host_cache_placement"));
        assert_eq!(evs[0].fields.get("cell").map(String::as_str), Some("2xRTX+6xSpark/spark-kv"));
        drop(evs);

        // 5. Exact Spark attic boundary (Review #3043 test 3):
        //    - Exactly enough Spark leftover for `Engram + 32 GiB KV` promotes BOTH to Spark.
        //    - One 2 MiB stripe less keeps `ENGRAM_PLACEMENT=auto` on Spark and refuses auto KV
        //      promotion (non-starvation guard, skipping Spark KV preflight).
        //    - Explicit `HOST_CACHE_PLACEMENT=spark` on the exact same one-stripe-short attic
        //      STILL preserves KV-first `SPARK_ADMISSION_ORDER` (Decision #163 A2).
        let exact_engram_plus_kv = engram_4_per_rank + kv_32g_4spark_per_rank;
        let one_stripe_short = exact_engram_plus_kv - REMOTE_ARENA_STRIPE_BYTES as u64;
        assert!(one_stripe_short > engram_4_per_rank);

        let exact_both = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            SINGLE_DECODE,
            1,
            pro_bytes,
            4,
            1_048_576,
            64,
            false,
            Some(32u64 << 30),
            true,
            chunk,
            host_tight,
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&[exact_engram_plus_kv; 4]),
            Some(&commit),
            None,
            || {
                preflight_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )?;
        assert_eq!(exact_both.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
        assert_eq!(exact_both.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        let exact_plan = exact_both.spark_remote_arena_plan.as_ref().unwrap();
        assert_eq!(exact_plan.kv.granted_cluster_bytes, 32u64 << 30);
        assert!(exact_plan.engram_granted());

        let calls_before_short = preflight_calls.load(Ordering::Relaxed);
        let guarded = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            SINGLE_DECODE,
            1,
            pro_bytes,
            4,
            1_048_576,
            64,
            false,
            Some(32u64 << 30),
            true,
            chunk,
            host_tight,
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&[one_stripe_short; 4]),
            Some(&commit),
            None,
            || {
                preflight_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )?;
        assert_eq!(
            preflight_calls.load(Ordering::Relaxed),
            calls_before_short,
            "one-stripe-short non-starvation rejection must skip Spark KV preflight"
        );
        assert_eq!(guarded.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        assert!(!guarded.spark_host_cache_active);
        assert!(guarded.host_cache_unqualified_warning.is_none());
        assert!(
            guarded.host_cache_decision.reason.contains("ENGRAM_PLACEMENT=auto")
                && guarded.host_cache_decision.reason.contains("Engram stays on Sparks"),
            "{}",
            guarded.host_cache_decision.reason
        );
        assert_eq!(guarded.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(guarded.spark_engram_active);
        let short_plan = guarded.spark_remote_arena_plan.as_ref().unwrap();
        assert_eq!(short_plan.kv.granted_cluster_bytes, 0);
        assert!(short_plan.engram_granted());

        let explicit_kv_first = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            SINGLE_DECODE,
            1,
            pro_bytes,
            4,
            1_048_576,
            64,
            false,
            Some(32u64 << 30),
            true,
            chunk,
            host_192g,
            preload_off,
            None,
            0,
            HostCachePlacementMode::Spark,
            EngramPlacementMode::Auto,
            false,
            Some(&[one_stripe_short; 4]),
            Some(&commit),
            None,
            || Ok(()),
        )?;
        assert_eq!(explicit_kv_first.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
        assert!(explicit_kv_first.host_cache_unqualified_warning.is_none());
        assert_eq!(explicit_kv_first.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert_eq!(
            explicit_kv_first.spark_remote_arena_plan.as_ref().unwrap().kv.granted_cluster_bytes,
            32u64 << 30
        );

        // 6. RDMA / GpuLandingProbe preflight failure under HOST_CACHE_PLACEMENT=auto falls back
        //    cleanly to Local (while keeping ENGRAM_PLACEMENT=auto on Sparks when only GPUDirect fails).
        let preflight_fallback = HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &header_refs,
            None,
            prefill,
            links,
            2,
            pro_bytes,
            6,
            1_048_576,
            16,
            true,
            Some(32u64 << 30),
            true,
            chunk,
            host_tight,
            preload_off,
            None,
            0,
            HostCachePlacementMode::Auto,
            EngramPlacementMode::Auto,
            false,
            Some(&spacious_6_leftovers),
            Some(&commit),
            None,
            || Err("GPU 0 failed RemoteArena GPUDirect dma-buf landing probe".into()),
        )?;
        assert_eq!(preflight_fallback.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        assert!(!preflight_fallback.spark_host_cache_active);
        assert!(preflight_fallback.host_cache_unqualified_warning.is_none());
        assert!(
            preflight_fallback.host_cache_decision.reason.contains("landing probe"),
            "{}",
            preflight_fallback.host_cache_decision.reason
        );
        assert_eq!(preflight_fallback.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(
            preflight_fallback.spark_remote_arena_plan.as_ref().unwrap().kv.granted_cluster_bytes,
            0
        );

        Ok(())
    }

    /// Review #3053 Nits 1–2: `prefix_mark_slots_for_decision` clamps `auto -> spark` (and live
    /// `auto -> off` fallback) to at least `HOST_MARK_STAGING_SLOTS` (2) even at tiny
    /// `PREFIX_CACHE_MARK_MIB` budgets (`0`/`1`/`4`/`5` MiB with ~2.9 MiB dSpark marks), while
    /// preserving `0` when `entries == 0`, unclamped host-off counts when `HOST_CACHE_BYTES=0`,
    /// and `2` staging marks for explicit `local`/`spark` and `auto -> local`.
    #[test]
    fn prefix_mark_slots_for_decision_clamps_tiny_budgets_under_auto_spark() {
        use cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS;
        use cuteafd_core::remote_arena::{
            HostCachePlacementDecision, HostCachePlacementMode, ResolvedHostCachePlacement,
        };

        let decision = |requested, resolved| HostCachePlacementDecision {
            requested,
            resolved,
            reason: String::new(),
        };
        let auto_spark = decision(HostCachePlacementMode::Auto, ResolvedHostCachePlacement::Spark);
        let auto_off = decision(HostCachePlacementMode::Auto, ResolvedHostCachePlacement::Off);
        let auto_local = decision(HostCachePlacementMode::Auto, ResolvedHostCachePlacement::Local);
        let explicit_spark =
            decision(HostCachePlacementMode::Spark, ResolvedHostCachePlacement::Spark);
        let explicit_local =
            decision(HostCachePlacementMode::Local, ResolvedHostCachePlacement::Local);

        let dspark_mark = super::super::resident::prefix_mark_bytes(true);
        let no_dspark_mark = super::super::resident::prefix_mark_bytes(false);
        assert_eq!(dspark_mark, 2_922_816);
        assert_eq!(no_dspark_mark, 2_720_064);

        for mark_bytes in [dspark_mark, no_dspark_mark] {
            for (mib, expected_auto_spark, expected_host_off) in [
                (0u64, 2u64, 0u64),
                (1, 2, 0),
                (4, 2, 1),
                (5, 2, 1),
                (6, 2, 2),
                (9, 3, 3),
                (2048, 42, 42),
            ] {
                let budget = mib << 20;
                for d in [&auto_spark, &auto_off] {
                    assert_eq!(
                        prefix_mark_slots_for_decision(16, 20, mark_bytes, budget, true, d),
                        expected_auto_spark,
                        "mark_bytes={mark_bytes} mib={mib} decision={d:?}"
                    );
                    assert_eq!(
                        prefix_mark_slots_for_decision(16, 0, mark_bytes, budget, true, d),
                        0,
                        "entries=0 must always yield 0 slots"
                    );
                }
                for d in [&auto_local, &explicit_spark, &explicit_local] {
                    assert_eq!(
                        prefix_mark_slots_for_decision(16, 20, mark_bytes, budget, true, d),
                        HOST_MARK_STAGING_SLOTS,
                        "mark_bytes={mark_bytes} mib={mib} decision={d:?}"
                    );
                }
                assert_eq!(
                    prefix_mark_slots_for_decision(16, 20, mark_bytes, budget, false, &auto_local),
                    expected_host_off,
                    "host-off must stay unclamped for mark_bytes={mark_bytes} mib={mib}"
                );
            }
        }
    }

    #[test]
    fn fitq2_int8row_and_fq6_engram_admission_and_spark_accounting_have_zero_other_bytes() -> anyhow::Result<()> {
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, HostCachePlacementMode, RemoteArenaDecision,
            ResolvedEngramPlacement, ENGRAM_FQ6_ROW_BYTES, ENGRAM_INT8ROW_ROW_BYTES,
            OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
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
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0",
                "manifest": "fitq_manifest.json",
                "tile_order": "input_major"
            }
        });

        let r0 = cuteafd_core::ENGRAM_ROWS[0];
        let r1 = cuteafd_core::ENGRAM_ROWS[1];
        let prefill = PrefillShape { rows: 2752, waves: 3 };
        let links = V41SparkLinks {
            active: true,
            decode_lanes: 1,
            decode_rows: cuteafd_core::V41_VERIFY_ROWS as u32,
            bf16: false,
        };
        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let host = (180u64 << 30, 140u64 << 30);

        for (label, expected_row_bytes, expected_cell_enc, headers_owned) in [
            (
                "int8row_3.25bpw",
                ENGRAM_INT8ROW_ROW_BYTES,
                "fitq2-int8row",
                vec![
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.1.engram.embed.weight.q".into(),
                        dtype: cuteafd_core::DType::U8,
                        shape: vec![r0 as usize, 256],
                        byte_offset: 0,
                        byte_length: r0 * 256,
                    },
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.1.engram.embed.weight.scales".into(),
                        dtype: cuteafd_core::DType::F16,
                        shape: vec![r0 as usize],
                        byte_offset: 0,
                        byte_length: r0 * 2,
                    },
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.14.engram.embed.weight.q".into(),
                        dtype: cuteafd_core::DType::U8,
                        shape: vec![r1 as usize, 256],
                        byte_offset: 0,
                        byte_length: r1 * 256,
                    },
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.14.engram.embed.weight.scales".into(),
                        dtype: cuteafd_core::DType::F16,
                        shape: vec![r1 as usize],
                        byte_offset: 0,
                        byte_length: r1 * 2,
                    },
                ],
            ),
            (
                "fq6_2.60bpw",
                ENGRAM_FQ6_ROW_BYTES,
                "fitq2-fq6",
                vec![
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.1.engram.embed.weight.streams".into(),
                        dtype: cuteafd_core::DType::Unknown("U32".into()),
                        shape: vec![r0 as usize, 48],
                        byte_offset: 0,
                        byte_length: r0 * 192,
                    },
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.1.engram.embed.weight.scales".into(),
                        dtype: cuteafd_core::DType::F16,
                        shape: vec![r0 as usize],
                        byte_offset: 0,
                        byte_length: r0 * 2,
                    },
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.14.engram.embed.weight.streams".into(),
                        dtype: cuteafd_core::DType::Unknown("U32".into()),
                        shape: vec![r1 as usize, 48],
                        byte_offset: 0,
                        byte_length: r1 * 192,
                    },
                    cuteafd_loader_io::SafetensorsTensorMetadata {
                        name: "layers.14.engram.embed.weight.scales".into(),
                        dtype: cuteafd_core::DType::F16,
                        shape: vec![r1 as usize],
                        byte_offset: 0,
                        byte_length: r1 * 2,
                    },
                ],
            ),
        ] {
            let header_refs: Vec<_> = headers_owned.iter().collect();
            let row_bytes = engram_row_bytes_from_headers(&header_refs)?;
            assert_eq!(row_bytes, expected_row_bytes, "{label}");
            assert_eq!(
                v41_engram_cell_encoding(&config, &header_refs, row_bytes),
                expected_cell_enc,
                "{label}"
            );

            // 4 Sparks with 64 GiB/rank leftover easily fits both 46.1 GiB/rank (int8row) and
            // 34.7 GiB/rank (fq6) with exact zero other_bytes accounting.
            let spark_leftovers = [64u64 << 30; 4];
            let (commit, reason) =
                evaluate_spark_engram_candidate(EngramPlacementMode::Auto, row_bytes, false, 4);
            assert_eq!(commit, Some(RemoteArenaDecision::Commit), "{label}");
            assert!(reason.is_none(), "{label}");

            let spark_facts = HostFacts::prepare_with_spark_plan(
                &config,
                &header_refs,
                None,
                prefill,
                links,
                1,
                pro_bytes,
                4,
                131_072,
                16,
                false,
                None,
                true,
                256 << 20,
                host,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
                None,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Auto,
                false,
                Some(&spark_leftovers),
                commit.as_ref(),
                None,
            )?;
            assert_eq!(spark_facts.engram_row_bytes, expected_row_bytes, "{label}");
            assert_eq!(
                spark_facts.engram_decision.resolved,
                ResolvedEngramPlacement::Spark,
                "{label}"
            );
            assert!(spark_facts.spark_engram_active, "{label}");
            assert_eq!(
                spark_facts.mapped.table_bytes,
                (r0 + r1) * expected_row_bytes as u64,
                "{label}"
            );
            assert_eq!(spark_facts.mapped.scale_bytes, (r0 + r1) * 2, "{label}");
            assert_eq!(spark_facts.mapped.preloaded_bytes, 0, "{label}");

            // Unqualified-work warning is emitted with the exact FITQ 2.0 cell encoding until PR 3 qualifies it.
            let warn = spark_facts
                .engram_unqualified_warning
                .as_ref()
                .expect("unqualified auto cell warning expected for FITQ 2.0 Engram");
            assert!(
                warn.cell.ends_with(&format!("/{expected_cell_enc}")),
                "{label}: unexpected cell {}",
                warn.cell
            );

            // Spark RemoteArena accounting has zero other_bytes and matches EngramColumnMap::for_v41.
            let plan = spark_facts
                .spark_remote_arena_plan
                .as_ref()
                .expect("Spark RemoteArena plan");
            assert!(plan.engram_granted(), "{label}");
            assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0, "{label}");
            let expected_map = EngramColumnMap::for_v41(expected_row_bytes, 4)?;
            assert_eq!(
                plan.total_per_rank_accounting.engram_bytes,
                expected_map.per_rank_arena_bytes() as u64,
                "{label}"
            );

            // Host owners charge exact width-scaled pinned RowCache and per-lane Uncached scratch.
            let [prefill_share, decode_share] = spark_facts.engram_shape.cache_shares();
            let expected_spark_cache = spark_facts
                .engram_shape
                .spark_cache_bytes(expected_row_bytes, prefill_share + decode_share)?
                as u64;
            let expected_scratch = spark_facts
                .engram_shape
                .total_uncached_scratch_bytes(expected_row_bytes)
                as u64;
            assert_eq!(
                spark_facts
                    .engram_shape
                    .uncached_scratch_per_layer_lane(expected_row_bytes),
                2752 * 24 * expected_row_bytes,
                "{label}"
            );
            let cache_owner = spark_facts
                .owners
                .iter()
                .find(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE)
                .expect("RowCache owner");
            assert_eq!(cache_owner.location, Location::PINNED, "{label}");
            assert_eq!(cache_owner.bytes, expected_spark_cache, "{label}");
            let scratch_owner = spark_facts
                .owners
                .iter()
                .find(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH)
                .expect("Uncached scratch owner");
            assert_eq!(scratch_owner.location, Location::PINNED, "{label}");
            assert_eq!(scratch_owner.bytes, expected_scratch, "{label}");

            // Local mode charges unpinned width-scaled RowCache and zero Uncached scratch.
            let local_facts = HostFacts::prepare_with_spark_plan(
                &config,
                &header_refs,
                None,
                prefill,
                links,
                1,
                pro_bytes,
                4,
                131_072,
                16,
                false,
                None,
                true,
                256 << 20,
                host,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
                None,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Local,
                false,
                Some(&spark_leftovers),
                None,
                None,
            )?;
            assert_eq!(local_facts.engram_row_bytes, expected_row_bytes, "{label}");
            assert!(!local_facts.spark_engram_active, "{label}");
            let local_cache_owner = local_facts
                .owners
                .iter()
                .find(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE)
                .expect("local RowCache owner");
            assert_eq!(local_cache_owner.location, Location::HOST, "{label}");
            assert_eq!(
                local_cache_owner.bytes,
                local_facts.engram_shape.cache_bytes(expected_row_bytes) as u64,
                "{label}"
            );
            assert!(
                !local_facts
                    .owners
                    .iter()
                    .any(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH),
                "{label}: local mode must not charge Spark uncached scratch"
            );
        }
        Ok(())
    }

    #[test]
    fn v41_fitq2_opaque_part_manifest_admission_succeeds_local_and_spark() -> anyhow::Result<()> {
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, HostCachePlacementMode, RemoteArenaDecision,
            ResolvedEngramPlacement, ENGRAM_FQ6_ROW_BYTES, ENGRAM_INT8ROW_ROW_BYTES,
            OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };
        use cuteafd_core::{DType, ENGRAM_ROWS};
        use cuteafd_loader_io::formats::fitq2::{
            A8Block, Kind, Manifest, Record, FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
        };
        use cuteafd_loader_io::SafetensorsTensorMetadata;
        use std::collections::BTreeMap;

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
            "quantization_config": {
                "quant_method": "fitq",
                "format": "fitq-2.0"
            }
        });
        let r0 = ENGRAM_ROWS[0];
        let r1 = ENGRAM_ROWS[1];
        let prefill = PrefillShape { rows: 2752, waves: 3 };
        let links = V41SparkLinks {
            active: true,
            decode_lanes: 1,
            decode_rows: cuteafd_core::V41_VERIFY_ROWS as u32,
            bf16: false,
        };
        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let host = (192u64 << 30, 140u64 << 30);
        let spark_leftovers = [64u64 << 30; 4];

        for (label, kind, field, dtype, data_cols, data_w, expected_row_bytes, expected_cell_enc) in [
            (
                "opaque_int8row",
                Kind::Int8Row,
                "u8",
                DType::U8,
                256usize,
                256u64,
                ENGRAM_INT8ROW_ROW_BYTES,
                "fitq2-int8row",
            ),
            (
                "opaque_fq6",
                Kind::PackedRow {
                    marker: FITQ2_FQ6_MARKER,
                    unit_bits: FITQ2_FQ6_UNIT_BITS,
                },
                "streams",
                DType::Unknown("U32".into()),
                48usize,
                192u64,
                ENGRAM_FQ6_ROW_BYTES,
                "fitq2-fq6",
            ),
        ] {
            let mut records = BTreeMap::new();
            for (idx, (layer, rows)) in [(1i64, r0), (14i64, r1)].into_iter().enumerate() {
                let mut parts = BTreeMap::new();
                parts.insert(
                    field.into(),
                    SafetensorsTensorMetadata {
                        name: format!("opaque_d{idx}"),
                        dtype: dtype.clone(),
                        shape: vec![rows as usize, data_cols],
                        byte_offset: 0,
                        byte_length: rows * data_w,
                    },
                );
                parts.insert(
                    "scale".into(),
                    SafetensorsTensorMetadata {
                        name: format!("opaque_s{idx}"),
                        dtype: DType::F16,
                        shape: vec![rows as usize],
                        byte_offset: 0,
                        byte_length: rows * 2,
                    },
                );
                records.insert(
                    format!("layers.{layer}.engram.embed.weight"),
                    Record {
                        kind: kind.clone(),
                        shape: vec![rows as usize, 256],
                        layer,
                        role: "table".into(),
                        shard: format!("shard{idx}.safetensors"),
                        parts,
                    },
                );
            }
            let manifest = Manifest {
                records,
                shards: vec![],
                a8: A8Block::Default,
                weights_sha256: "test".into(),
                addendum: None,
                names_layers: String::new(),
                names_experts: String::new(),
                ragged: None,
            };
            let opaque_headers: Vec<&SafetensorsTensorMetadata> = manifest
                .records
                .values()
                .flat_map(|r| r.parts.values())
                .collect();

            // Header-only path rejects opaque physical part names without `.engram.embed.`.
            let header_err = engram_row_bytes_from_headers(&opaque_headers).unwrap_err();
            assert!(
                header_err.to_string().contains("V4.1 host contract requires Engram headers"),
                "{label}: unexpected header error {header_err:#}"
            );

            // Manifest-aware admission succeeds for width, onboarding probe, Local, and Spark.
            let row_bytes = engram_row_bytes_for_checkpoint(&opaque_headers, Some(&manifest))?;
            assert_eq!(row_bytes, expected_row_bytes, "{label}");
            assert_eq!(
                v41_engram_cell_encoding(&config, &opaque_headers, row_bytes),
                expected_cell_enc,
                "{label}"
            );

            let probe = HostFacts::prepare_onboarding_probe(
                &config,
                &opaque_headers,
                Some(&manifest),
                prefill,
                links,
                1,
                4,
                131_072,
                16,
                false,
                None,
                true,
                256 << 20,
                host,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
                None,
                0,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Auto,
            )?;
            assert_eq!(probe.engram_row_bytes, expected_row_bytes, "{label}");
            assert_eq!(probe.mapped.mapped, 4, "{label}");
            assert_eq!(probe.mapped.scale_bytes, (r0 + r1) * 2, "{label}");
            assert_eq!(
                probe.mapped.table_bytes,
                (r0 + r1) * expected_row_bytes as u64,
                "{label}"
            );

            // Local mode (0 Sparks) succeeds without `.engram.embed.` physical header names
            // and auto-preloads the ~1.43 GiB F16 separate scale tensors on >= 64 GB host RAM (`MemTotal >= 60 GiB`)!
            let local_facts = HostFacts::prepare_with_spark_plan_and_preflight(
                &config,
                &opaque_headers,
                Some(&manifest),
                prefill,
                V41SparkLinks { active: false, ..links },
                1,
                pro_bytes,
                0,
                131_072,
                16,
                false,
                None,
                true,
                256 << 20,
                host,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
                None,
                0,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Local,
                false,
                None,
                None,
                None,
                || Ok(()),
            )?;
            assert_eq!(local_facts.engram_row_bytes, expected_row_bytes, "{label}");
            assert!(!local_facts.spark_engram_active, "{label}");
            assert_eq!(local_facts.mapped.preloaded, 2, "{label}");
            assert_eq!(local_facts.mapped.preloaded_bytes, (r0 + r1) * 2, "{label}");
            assert!(!local_facts.mapped.tables_preloaded(), "{label}");
            assert_eq!(
                local_facts.mapped.table_bytes,
                (r0 + r1) * expected_row_bytes as u64,
                "{label}"
            );
            let local_cache_owner = local_facts
                .owners
                .iter()
                .find(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE)
                .expect("local RowCache owner");
            assert_eq!(local_cache_owner.location, Location::HOST, "{label}");
            assert_eq!(
                local_cache_owner.bytes,
                local_facts.engram_shape.cache_bytes(expected_row_bytes) as u64,
                "{label}"
            );

            // Spark Auto mode promotes cleanly using manifest-derived width and exact accounting.
            let (commit, reason) =
                evaluate_spark_engram_candidate(EngramPlacementMode::Auto, row_bytes, false, 4);
            assert_eq!(commit, Some(RemoteArenaDecision::Commit), "{label}");
            assert!(reason.is_none(), "{label}");
            let spark_facts = HostFacts::prepare_with_spark_plan_and_preflight(
                &config,
                &opaque_headers,
                Some(&manifest),
                prefill,
                links,
                1,
                pro_bytes,
                4,
                131_072,
                16,
                false,
                None,
                true,
                256 << 20,
                host,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
                None,
                0,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Auto,
                false,
                Some(&spark_leftovers),
                commit.as_ref(),
                None,
                || Ok(()),
            )?;
            assert_eq!(spark_facts.engram_row_bytes, expected_row_bytes, "{label}");
            assert_eq!(
                spark_facts.engram_decision.resolved,
                ResolvedEngramPlacement::Spark,
                "{label}"
            );
            assert!(spark_facts.spark_engram_active, "{label}");
            let plan = spark_facts
                .spark_remote_arena_plan
                .as_ref()
                .expect("Spark RemoteArena plan");
            assert!(plan.engram_granted(), "{label}");
            assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0, "{label}");
            assert_eq!(
                plan.total_per_rank_accounting.engram_bytes,
                EngramColumnMap::for_v41(expected_row_bytes, 4)?.per_rank_arena_bytes() as u64,
                "{label}"
            );
            // Public convenience wrapper `prepare_with_spark_plan` also threads the manifest cleanly.
            let conv_facts = HostFacts::prepare_with_spark_plan(
                &config,
                &opaque_headers,
                Some(&manifest),
                prefill,
                links,
                1,
                pro_bytes,
                4,
                131_072,
                16,
                false,
                None,
                true,
                256 << 20,
                host,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
                None,
                HostCachePlacementMode::Local,
                EngramPlacementMode::Auto,
                false,
                Some(&spark_leftovers),
                commit.as_ref(),
                None,
            )?;
            assert_eq!(conv_facts.engram_row_bytes, expected_row_bytes, "{label}");
            assert_eq!(
                conv_facts.engram_decision.resolved,
                ResolvedEngramPlacement::Spark,
                "{label}"
            );
            assert_eq!(
                conv_facts
                    .spark_remote_arena_plan
                    .as_ref()
                    .unwrap()
                    .total_per_rank_accounting
                    .other_bytes(),
                0,
                "{label}"
            );
            assert!(
                spark_facts
                    .owners
                    .iter()
                    .any(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH
                        && o.location == Location::PINNED
                        && o.bytes
                            == spark_facts
                                .engram_shape
                                .total_uncached_scratch_bytes(expected_row_bytes)
                                as u64),
                "{label}: expected exact pinned Spark uncached scratch owner"
            );
        }
        Ok(())
    }
}
