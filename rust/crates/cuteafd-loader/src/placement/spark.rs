//! Component selection and per-selected-rank expert transport accounting.
use super::{Demand, PlacementError};
use cuteafd_core::ExpertGeometry;

/// Selected receive mode is a physical fact; this recipe never runs the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkIntakeMode { Gpu, Pinned, Host }

/// Raw intake storage only. Worker arenas, endpoint rings, native code and
/// stream/event overhead must be composed independently before family Ready.
#[derive(Debug, Clone, Copy)]
pub struct SparkIntakeOwners {
    pub gpu: u8,
    pub ranks: usize,
    pub rows: u64,
    pub row_bytes: u64,
    pub waves: usize,
    pub mode: SparkIntakeMode,
}

impl SparkIntakeOwners {
    pub fn allocations(self, prefix: &str, lifetime: super::planner::Lifetime)
        -> Result<Vec<super::planner::Allocation>, super::planner::Refusal> {
        use super::planner::{Allocation, Location, Refusal};
        use cuteafd_core::memory_layout::Category;
        if prefix.is_empty() || self.gpu > 1 || !(1..=8).contains(&self.ranks)
            || !(1..=4).contains(&self.waves) || self.rows == 0 || self.row_bytes == 0 {
            return Err(Refusal::InvalidFact("invalid Spark intake owner geometry".into()));
        }
        let plane = self.rows.checked_mul(self.row_bytes)
            .ok_or(Refusal::Overflow("Spark intake plane"))?;
        let logical = plane.checked_mul(self.waves as u64)
            .ok_or(Refusal::Overflow("Spark intake reserve"))?;
        let raw = cuteafd_core::serving_capacity::spark_intake_allocation_bytes(logical.max(256))
            .map_err(|e| Refusal::InvalidFact(e.to_string()))?;
        let mut owners = (0..self.ranks).map(|rank| Allocation::buffer(
            format!("{prefix}.rank.{rank}.storage"), Location::coordinator(self.gpu), raw,
            lifetime, Category::Transport, "Spark intake")).collect::<Vec<_>>();
        if self.mode != SparkIntakeMode::Gpu {
            let whole = plane.checked_mul(self.ranks as u64)
                .ok_or(Refusal::Overflow("Spark intake pinned staging"))?;
            let bytes = if self.mode == SparkIntakeMode::Pinned {
                whole.min(cuteafd_core::serving_capacity::SPARK_INTAKE_SMALL_WAVE_BYTES).max(256)
            } else { whole };
            owners.push(Allocation::buffer(format!("{prefix}.staging"), Location::PINNED,
                bytes, lifetime, Category::Staging, "Spark intake"));
        }
        Ok(owners)
    }

    pub fn components(self, prefix: &str, lifetime: super::planner::Lifetime, maximum_pages: u64)
        -> Result<Vec<super::planner::Component>, super::planner::Refusal> {
        use super::planner::{ByteCurve, Component, Refusal};
        if maximum_pages == 0 {
            return Err(Refusal::InvalidFact("Spark intake requires a positive pool domain".into()));
        }
        Ok(self.allocations(prefix, lifetime)?.into_iter().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum_pages);
            Component::allocation(owner, bytes, false, maximum_pages)
        }).collect())
    }
}

/// Selected request-staging topology; registered slots alias one whole owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkWaveStaging {
    Registered { slot_bytes: u64 },
    Standalone { slot_bytes: u64 },
}

/// Wave controls, optional mapped pull descriptors and request staging only.
/// Intake planes, endpoint rings and native overhead are separate components.
#[derive(Debug, Clone, Copy)]
pub struct SparkWaveOwners {
    pub ranks: usize,
    pub waves: usize,
    pub pinned: u8,
    pub staging: SparkWaveStaging,
}

impl SparkWaveOwners {
    pub fn allocations(self, prefix: &str, lifetime: super::planner::Lifetime)
        -> Result<Vec<super::planner::Allocation>, super::planner::Refusal> {
        use super::planner::{Allocation, Location, Refusal, View};
        use cuteafd_core::{memory_layout::Category, serving_capacity::*};
        let all = if self.ranks == SPARK_INTAKE_MAX_RANKS { u8::MAX }
            else if self.ranks < SPARK_INTAKE_MAX_RANKS { (1u8 << self.ranks) - 1 } else { 0 };
        let (registered, slot_bytes) = match self.staging {
            SparkWaveStaging::Registered { slot_bytes } => (true, slot_bytes),
            SparkWaveStaging::Standalone { slot_bytes } => (false, slot_bytes),
        };
        if prefix.is_empty() || !(1..=SPARK_INTAKE_MAX_RANKS).contains(&self.ranks)
            || !(1..=4).contains(&self.waves) || self.pinned & !all != 0 || slot_bytes == 0 {
            return Err(Refusal::InvalidFact("invalid Spark wave owner geometry".into()));
        }
        let owner = |leaf: String, bytes, category| Allocation::buffer(
            format!("{prefix}.{leaf}"), Location::PINNED, bytes, lifetime, category, "Spark wave storage");
        let mut allocations = vec![owner("control".into(),
            ((1 + 3 * self.waves + SPARK_INTAKE_MAX_RANKS) * SPARK_WAVE_CONTROL_LINE_BYTES) as u64,
            Category::Transport)];
        if self.pinned != 0 {
            allocations.push(owner("pulls".into(),
                (self.waves * SPARK_INTAKE_MAX_RANKS * SPARK_WAVE_PULL_STRIDE_BYTES) as u64, Category::Transport));
        }
        let backing_bytes = if registered {
            slot_bytes.checked_mul(self.waves as u64)
                .ok_or(Refusal::Overflow("Spark registered request staging"))?
        } else { slot_bytes };
        for slot in 0..if registered { 1 } else { self.waves } {
            allocations.push(owner(format!("staging.storage.{slot}"), backing_bytes, Category::Staging));
        }
        for slot in 0..self.waves {
            let mut allocation = owner(format!("staging.slot.{slot}"), slot_bytes, Category::Staging);
            allocation.view = Some(View { backing: format!("{prefix}.staging.storage.{}", if registered { 0 } else { slot }),
                offset: if registered { slot_bytes * slot as u64 } else { 0 } });
            allocations.push(allocation);
        }
        Ok(allocations)
    }

    pub fn components(self, prefix: &str, lifetime: super::planner::Lifetime, maximum_pages: u64)
        -> Result<Vec<super::planner::Component>, super::planner::Refusal> {
        use super::planner::{ByteCurve, Component, Refusal};
        if maximum_pages == 0 {
            return Err(Refusal::InvalidFact("Spark waves require a positive pool domain".into()));
        }
        Ok(self.allocations(prefix, lifetime)?.into_iter().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum_pages);
            Component::allocation(owner, bytes, false, maximum_pages)
        }).collect())
    }
}

/// One coordinator link's native send/receive allocations. Registered egress,
/// GPU landing and retained receive-frame views are not additional ring owners.
#[derive(Debug, Clone, Copy)]
pub struct SparkEndpointOwners {
    pub ranks: usize,
    pub geometry: ExpertGeometry,
    pub endpoint: cuteafd_core::SparkEndpoint,
    pub rings: cuteafd_core::SparkRings,
}

impl SparkEndpointOwners {
    pub fn allocations(self, prefix: &str, lifetime: super::planner::Lifetime)
        -> Result<Vec<super::planner::Allocation>, super::planner::Refusal> {
        use super::planner::{Allocation, Location, Refusal};
        use cuteafd_core::memory_layout::Category;
        if prefix.is_empty() || !(1..=cuteafd_core::serving_capacity::SPARK_INTAKE_MAX_RANKS).contains(&self.ranks)
            || self.geometry.hidden == 0 || self.geometry.topk == 0 {
            return Err(Refusal::InvalidFact("invalid Spark endpoint owner geometry".into()));
        }
        let rings = self.endpoint.endpoint_rings(self.geometry, self.rings)
            .ok_or_else(|| Refusal::InvalidFact("invalid Spark endpoint ring geometry".into()))?;
        let (send, recv) = self.endpoint.wire_bytes(self.geometry)
            .ok_or_else(|| Refusal::InvalidFact("invalid Spark endpoint wire geometry".into()))?;
        if rings.max_frame_bytes == 0 || rings.slot_bytes == 0 || rings.alignment == 0
            || send > rings.max_frame_bytes || recv > rings.max_frame_bytes {
            return Err(Refusal::InvalidFact("Spark endpoint wire exceeds its ring capacity".into()));
        }
        let span = |wire: usize| -> Result<u64, Refusal> {
            let slot = wire.max(rings.slot_bytes).min(rings.max_frame_bytes);
            slot.checked_add(rings.alignment - 1).map(|bytes| bytes / rings.alignment * rings.alignment)
                .and_then(|stride| stride.checked_mul(rings.depth))
                .and_then(|bytes| u64::try_from(bytes).ok()).ok_or(Refusal::Overflow("Spark endpoint ring"))
        };
        let (send, recv) = (span(send)?, span(recv)?);
        Ok((0..self.ranks).flat_map(|rank| [("send", send), ("recv", recv)].into_iter().map(move |(name, bytes)|
            Allocation::buffer(format!("{prefix}.rank.{rank}.{name}"), Location::PINNED, bytes,
                lifetime, Category::Transport, "Spark endpoint rings"))).collect())
    }

    pub fn components(self, prefix: &str, lifetime: super::planner::Lifetime, maximum_pages: u64)
        -> Result<Vec<super::planner::Component>, super::planner::Refusal> {
        use super::planner::{ByteCurve, Component, Refusal};
        if maximum_pages == 0 {
            return Err(Refusal::InvalidFact("Spark endpoints require a positive pool domain".into()));
        }
        Ok(self.allocations(prefix, lifetime)?.into_iter().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum_pages);
            Component::allocation(owner, bytes, false, maximum_pages)
        }).collect())
    }
}

/// Physical coordinator owners of one running link, not Spark worker memory
/// or a complete family's Ready census.
#[derive(Debug, Clone, Copy)]
pub struct SparkLinkOwners {
    pub intake: SparkIntakeOwners,
    pub waves: SparkWaveOwners,
    pub endpoints: SparkEndpointOwners,
    pub spark_reply_format: cuteafd_core::SparkReplyFormat,
    /// Physical link capability, including shared decode/prefill links; never a request role.
    pub prefill: bool,
    /// Retained registered backing when staging falls back to standalone slots.
    pub unused_egress_bytes: Option<u64>,
}

impl SparkLinkOwners {
    pub fn allocations(self, prefix: &str, lifetime: super::planner::Lifetime)
        -> Result<Vec<super::planner::Allocation>, super::planner::Refusal> {
        use super::planner::{Allocation, Location, Refusal};
        use cuteafd_core::memory_layout::Category;
        let geometry = self.endpoints.geometry;
        let reply_row_bytes = geometry.reply_row_bytes().map(|bytes| bytes as u64)
            .ok_or(Refusal::Overflow("Spark reply row"))?;
        if prefix.is_empty() || self.intake.ranks != self.waves.ranks
            || self.intake.ranks != self.endpoints.ranks || self.intake.waves != self.waves.waves
            || !geometry.partial_replies() && self.intake.row_bytes != reply_row_bytes
            || self.unused_egress_bytes.is_some_and(|bytes| bytes == 0
                || matches!(self.waves.staging, SparkWaveStaging::Registered { .. })) {
            return Err(Refusal::InvalidFact("inconsistent Spark link owner geometry".into()));
        }
        let mut owners = self.intake.allocations(&format!("{prefix}.intake"), lifetime)?;
        owners.extend(self.waves.allocations(&format!("{prefix}.waves"), lifetime)?);
        owners.extend(self.endpoints.allocations(&format!("{prefix}.endpoints"), lifetime)?);
        if let Some(bytes) = self.unused_egress_bytes {
            owners.push(Allocation::buffer(format!("{prefix}.unused-egress"), Location::PINNED,
                bytes, lifetime, Category::Staging, "Spark unused registered egress"));
        }
        Ok(owners)
    }

    pub fn components(self, prefix: &str, lifetime: super::planner::Lifetime, maximum_pages: u64)
        -> Result<Vec<super::planner::Component>, super::planner::Refusal> {
        use super::planner::{ByteCurve, Component, Refusal};
        if maximum_pages == 0 {
            return Err(Refusal::InvalidFact("Spark link requires a positive pool domain".into()));
        }
        Ok(self.allocations(prefix, lifetime)?.into_iter().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum_pages);
            Component::allocation(owner, bytes, false, maximum_pages)
        }).collect())
    }
}

/// The setting before the existing runtime landing probe. Preparing candidates
/// is pure geometry and must not discover the fabric or create device storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkIntakeCandidates {
    Host,
    Pinned,
    Probed,
}

impl SparkIntakeCandidates {
    pub fn from_setting(setting: &str) -> Result<Self, super::planner::Refusal> {
        match setting {
            "host" => Ok(Self::Host),
            "pinned" => Ok(Self::Pinned),
            "auto" | "gpu" => Ok(Self::Probed),
            _ => Err(super::planner::Refusal::InvalidFact(format!(
                "CUTEAFD_SPARK_INTAKE={setting:?} is not one of auto, gpu, pinned, host"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SparkLinkCandidate {
    pub mode: SparkIntakeMode,
    /// Only zero/nonzero changes physical storage. A mixed landing world uses
    /// the same pull backing as an entirely host-landed world.
    pub pinned: bool,
    pub owners: Vec<super::planner::Allocation>,
}

/// Immutable link geometry admitted before construction. Endpoint and staging
/// facts are supplied by the selected transport; the probe stays at its old
/// construction point. An allowance is an envelope, never a fictitious owner.
#[derive(Debug, Clone)]
pub struct PreparedSparkLink {
    prefix: String,
    geometry: SparkLinkOwners,
    candidates: Vec<SparkLinkCandidate>,
    envelope: std::collections::BTreeMap<super::planner::Location, u64>,
    lifetime: super::planner::Lifetime,
}

impl PreparedSparkLink {
    /// A canonical endpoint's widest request fixes its retained staging before
    /// bootstrap. `registered_egress` is the selected transport capability, not
    /// a live capability probe. No allocations or device calls happen here.
    pub fn endpoint(prefix: &str, gpu: u8, endpoints: SparkEndpointOwners,
        waves: usize, prefill: bool, registered_egress: bool, modes: SparkIntakeCandidates,
        reply: cuteafd_core::SparkReplyFormat, lifetime: super::planner::Lifetime)
        -> Result<Self, super::planner::Refusal> {
        use super::planner::Refusal;
        let endpoint = endpoints.endpoint;
        let geometry = endpoints.geometry;
        let rows = u64::from(endpoint.capacity);
        let request_row = endpoint.ingress.request_row_bytes(geometry.hidden as usize);
        let row_bytes = request_row as u64;
        let staging = rows.checked_mul(u64::from(geometry.topk)).and_then(|bytes| bytes.checked_mul(8))
            .and_then(|bytes| bytes.checked_add(rows.checked_mul(row_bytes)?))
            .ok_or(Refusal::Overflow("Spark request staging"))?.max(256);
        let egress = if registered_egress {
            Some(geometry.compact_wire_bytes_for(endpoint.capacity, request_row)
                .ok_or_else(|| Refusal::InvalidFact("invalid Spark registered egress geometry".into()))?.0 as u64)
        } else { None };
        let (staging, unused_egress_bytes) = match egress {
            Some(slot_bytes) if slot_bytes >= staging => (SparkWaveStaging::Registered { slot_bytes }, None),
            bytes => (SparkWaveStaging::Standalone { slot_bytes: staging }, bytes.map(|bytes|
                bytes.checked_mul(waves as u64).ok_or(Refusal::Overflow("Spark unused egress"))).transpose()?),
        };
        Self::new(prefix, SparkLinkOwners {
            intake: SparkIntakeOwners { gpu, ranks: endpoints.ranks, rows,
                row_bytes: geometry.reply_row_bytes().map(|bytes| bytes as u64)
                    .ok_or(Refusal::Overflow("Spark reply row"))?, waves, mode: SparkIntakeMode::Gpu },
            waves: SparkWaveOwners { ranks: endpoints.ranks, waves, pinned: 0, staging },
            endpoints, spark_reply_format: reply, prefill, unused_egress_bytes,
        }, modes, lifetime)
    }

    pub fn new(prefix: &str, geometry: SparkLinkOwners, modes: SparkIntakeCandidates,
        lifetime: super::planner::Lifetime) -> Result<Self, super::planner::Refusal> {
        use super::planner::Refusal;
        let modes: &[(SparkIntakeMode, bool)] = match modes {
            SparkIntakeCandidates::Host => &[(SparkIntakeMode::Host, true)],
            SparkIntakeCandidates::Pinned => &[(SparkIntakeMode::Pinned, true)],
            SparkIntakeCandidates::Probed => &[(SparkIntakeMode::Gpu, false),
                (SparkIntakeMode::Gpu, true), (SparkIntakeMode::Pinned, true)],
        };
        let all = if geometry.intake.ranks == 8 { u8::MAX }
            else if geometry.intake.ranks < 8 { (1u8 << geometry.intake.ranks) - 1 } else { 0 };
        let mut envelope = std::collections::BTreeMap::<_, u64>::new();
        let mut candidates = Vec::new();
        for &(mode, pinned) in modes {
            let selected = SparkLinkOwners {
                intake: SparkIntakeOwners { mode, ..geometry.intake },
                waves: SparkWaveOwners { pinned: if pinned { all } else { 0 }, ..geometry.waves },
                ..geometry
            };
            let owners = selected.allocations(prefix, lifetime)?;
            for (location, bytes) in owner_totals(&owners)? {
                envelope.entry(location).and_modify(|peak| *peak = (*peak).max(bytes)).or_insert(bytes);
            }
            candidates.push(SparkLinkCandidate { mode, pinned, owners });
        }
        if candidates.is_empty() || envelope.is_empty() {
            return Err(Refusal::InvalidFact("empty Spark transport envelope".into()));
        }
        Ok(Self { prefix: prefix.into(), geometry, candidates, envelope, lifetime })
    }

    pub fn geometry(&self) -> SparkLinkOwners { self.geometry }
    pub fn candidates(&self) -> &[SparkLinkCandidate] { &self.candidates }
    pub fn envelope(&self) -> &std::collections::BTreeMap<super::planner::Location, u64> { &self.envelope }

    pub fn selected(&self, mode: SparkIntakeMode, pinned: bool)
        -> Result<&SparkLinkCandidate, super::planner::Refusal> {
        self.candidates.iter().find(|candidate| candidate.mode == mode && candidate.pinned == pinned)
            .ok_or_else(|| super::planner::Refusal::InvalidFact(
                "probed Spark receive mode is outside the admitted transport candidates".into()))
    }

    /// Called at construction with actual retained owners, excluding aliases.
    /// Candidate identity alone cannot authorize a larger physical allocation.
    pub fn check_owners(&self, mode: SparkIntakeMode, pinned: bool,
        actual: &[super::planner::Allocation]) -> Result<(), super::planner::Refusal> {
        use super::planner::Refusal;
        let selected = self.selected(mode, pinned)?;
        let expected = owner_totals(&selected.owners)?;
        let actual = owner_totals(actual)?;
        if self.geometry.endpoints.geometry.fp32_combined_reply() && actual != expected {
            return Err(Refusal::InvalidFact(format!("ERNIE Spark construction receipts {actual:?} differ from selected {expected:?}")));
        }
        if actual.keys().any(|location| !expected.contains_key(location)) {
            return Err(Refusal::InvalidFact("Spark construction used an unadmitted memory location".into()));
        }
        for (location, bytes) in actual {
            if bytes > expected[&location] || bytes > self.envelope[&location] {
                return Err(Refusal::InvalidFact(format!(
                    "Spark construction at {location:?} owns {bytes} bytes, selected candidate admits {} bytes",
                    expected[&location])));
            }
        }
        Ok(())
    }

    pub fn components(&self, maximum_pages: u64)
        -> Result<Vec<super::planner::Component>, super::planner::Refusal> {
        use super::planner::{Activation, Allowance, ByteCurve, Component, ComponentKind, Device,
            Domain, Location, Refusal};
        if maximum_pages == 0 {
            return Err(Refusal::InvalidFact("Spark transport envelope requires a positive pool domain".into()));
        }
        // Coordinator device storage every candidate owns identically (the
        // intake rank planes) is one named physical owner, not an envelope.
        // Only locations the construction-time probe selects among stay opaque.
        let device = |location: Location| matches!(location,
            Location { device: Device::Coordinator(_), domain: Domain::Device });
        let mut out = Vec::new();
        let first = self.candidates.first()
            .ok_or_else(|| Refusal::InvalidFact("empty Spark transport candidates".into()))?;
        for owner in first.owners.iter().filter(|owner| owner.view.is_none() && device(owner.location)) {
            if self.candidates.iter().any(|candidate| !candidate.owners.iter().any(|other|
                other.id == owner.id && other.bytes == owner.bytes && other.location == owner.location
                    && other.lifetime == owner.lifetime && other.category == owner.category
                    && other.view.is_none()))
            {
                return Err(Refusal::InvalidFact(format!(
                    "Spark transport owner {} is not identical across admitted candidates", owner.id)));
            }
            out.push(Component::allocation(owner.clone(),
                ByteCurve::fixed(owner.bytes, maximum_pages), false, maximum_pages));
        }
        let mut envelope = std::collections::BTreeMap::<Location, u64>::new();
        for candidate in &self.candidates {
            for (location, bytes) in owner_totals(&candidate.owners)? {
                if device(location) { continue; }
                envelope.entry(location).and_modify(|peak| *peak = (*peak).max(bytes)).or_insert(bytes);
            }
        }
        for (location, bytes) in envelope {
            let receipts = self.candidates.iter().map(|candidate| {
                let owners = candidate.owners.iter().filter(|owner| owner.location == location && owner.view.is_none())
                    .map(|owner| format!("{}={}", owner.id, owner.bytes)).collect::<Vec<_>>().join(",");
                format!("{:?}/pinned={}: [{owners}]", candidate.mode, candidate.pinned)
            }).collect::<Vec<_>>().join("; ");
            out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum_pages),
                kind: ComponentKind::Allowance(Allowance { location, bytes, lifetime: self.lifetime,
                    source: format!("{}: Spark intake transport envelope (probe-selected); derived exact finite maximum from candidate geometry; {receipts}", self.prefix),
                    assumed: false }) });
        }
        Ok(out)
    }
}

fn owner_totals(owners: &[super::planner::Allocation])
    -> Result<std::collections::BTreeMap<super::planner::Location, u64>, super::planner::Refusal> {
    let mut totals = std::collections::BTreeMap::<_, u64>::new();
    for owner in owners.iter().filter(|owner| owner.view.is_none()) {
        let bytes = totals.entry(owner.location).or_default();
        *bytes = bytes.checked_add(owner.bytes)
            .ok_or(super::planner::Refusal::Overflow("Spark transport envelope"))?;
    }
    Ok(totals)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkingSetComponent { Always, RtxExperts, SparkExperts }

#[derive(Debug, Clone)]
pub struct ComponentDemand {
    pub component: WorkingSetComponent,
    pub demand: Demand,
    /// The engine's exact device request list behind `demand.bytes` when the
    /// owner is more than one allocation. Empty means the owner is a single
    /// request of its whole extent (or not a device owner).
    pub requests: Vec<u64>,
}

impl ComponentDemand {
    pub fn new(component: WorkingSetComponent, gpu: u8,
        category: cuteafd_core::memory_layout::Category, group: &str, bytes: u64,
        basis: cuteafd_core::memory_layout::Basis) -> Self {
        Self { component, demand: Demand::new(gpu, category, group, bytes, basis), requests: Vec::new() }
    }

    /// The exact per-allocation requests this owner makes at runtime. Their sum
    /// is `demand.bytes`, except where part of the owner is a view into storage
    /// charged by another owner (GLM Flash's K6 receive suffix inside the peer
    /// exchange slot); the tail charge covers only the listed requests either way.
    pub fn with_requests(mut self, requests: Vec<u64>) -> Self {
        self.requests = requests;
        self
    }

    pub fn with_resident_weights(mut self, weights: super::ResidentWeights) -> Self {
        self.demand.resident_weights = weights;
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SparkWorkingSet {
    pub rtx_layers: Vec<usize>,
    pub spark_layers: Vec<usize>,
    pub spark_ranks: usize,
    pub prefill_lanes: u64,
}

impl SparkWorkingSet {
    /// Endpoint rings are summed; one GPU owner shares intake and exchange
    /// across all its QPs, so those allocations are maxima, not lane sums.
    pub fn rank_endpoints_io(&self, rank: usize, geometry: ExpertGeometry,
        endpoints: &[cuteafd_core::SparkEndpoint], rings: cuteafd_core::SparkRings)
        -> Result<SparkIoBytes, PlacementError> {
        if !self.selected_ranks().contains(&rank) { return Ok(SparkIoBytes::default()); }
        if endpoints.is_empty() || endpoints.len() > 8 {
            return Err(PlacementError::Inventory("selected Spark needs 1..=8 endpoints"));
        }
        let mut bytes = SparkIoBytes::default();
        for endpoint in endpoints {
            let rings = endpoint.resolved_rings(rings)
                .ok_or(PlacementError::Inventory("invalid Spark endpoint ring depth"))?;
            let ring = SparkRingGeometry { max_frame_bytes: rings.max_frame_bytes, depth: rings.depth,
                slot_bytes: rings.slot_bytes, alignment: rings.alignment, endpoints: 1 };
            let io = self.rank_io_rows(rank, geometry, endpoint.capacity,
                endpoint.ingress.request_row_bytes(geometry.hidden as usize),
                endpoint.partial_reply_bytes.is_some(), ring)?;
            bytes.intake = bytes.intake.max(io.intake);
            if let cuteafd_core::SparkIngress::Bf16Decode { rows } = endpoint.ingress {
                let decode = self.rank_io(rank, geometry, rows, true, ring)?;
                bytes.intake = bytes.intake.max(decode.intake);
            }
            bytes.host_exchange = bytes.host_exchange.max(io.host_exchange);
            bytes.row_indices = bytes.row_indices.max(io.row_indices);
            bytes.endpoint_staging = bytes.endpoint_staging.checked_add(
                endpoint.response_prefix_bytes()
                    .ok_or(PlacementError::Inventory("invalid Spark endpoint prefix capacity"))? as u64)
                .ok_or(PlacementError::Overflow("Spark endpoint staging"))?;
            let mapped = endpoint.ring_bytes(geometry, rings)
                .ok_or(PlacementError::Inventory("invalid Spark endpoint ring geometry"))? as u64;
            bytes.mapped_rings = bytes.mapped_rings.checked_add(mapped)
                .ok_or(PlacementError::Overflow("Spark endpoint rings"))?;
        }
        Ok(bytes)
    }

    pub fn includes(&self, component: WorkingSetComponent) -> bool {
        match component {
            WorkingSetComponent::Always => true,
            WorkingSetComponent::RtxExperts => !self.rtx_layers.is_empty(),
            WorkingSetComponent::SparkExperts => !self.spark_layers.is_empty() && self.spark_ranks > 0,
        }
    }

    pub fn selected_ranks(&self) -> std::ops::Range<usize> {
        0..if self.includes(WorkingSetComponent::SparkExperts) { self.spark_ranks } else { 0 }
    }

    pub fn demands<'a>(&'a self, rows: &'a [ComponentDemand]) -> impl Iterator<Item = &'a ComponentDemand> + 'a {
        rows.iter().filter(|row| self.includes(row.component))
    }

    /// Coordinator staging is shared across ranks, but not across prefill lanes.
    pub fn coordinator_staging(&self, geometry: ExpertGeometry, capacity: u32, bf16: bool)
        -> Result<u64, PlacementError> {
        if self.selected_ranks().is_empty() { return Ok(0); }
        if self.prefill_lanes == 0 {
            return Err(PlacementError::Inventory("selected Spark staging needs nonzero lanes"));
        }
        let hidden = geometry.hidden as u64;
        let input = if bf16 { hidden * 2 } else { hidden + hidden / 32 };
        (input + geometry.topk as u64 * 8).checked_mul(capacity as u64)
            .and_then(|bytes| bytes.checked_mul(self.prefill_lanes))
            .ok_or(PlacementError::Overflow("Spark coordinator staging"))
    }

    /// Each selected rank owns its intake/exchange and the stated endpoint rings.
    /// Unselected ranks (including every rank of an empty set) charge nothing.
    pub fn rank_io(&self, rank: usize, geometry: ExpertGeometry, capacity: u32,
        bf16: bool, rings: SparkRingGeometry) -> Result<SparkIoBytes, PlacementError> {
        let hidden = geometry.hidden as usize;
        self.rank_io_rows(rank, geometry, capacity, if bf16 { hidden * 2 } else { hidden + hidden / 32 }, false, rings)
    }

    /// [`Self::rank_io`] for `row_bytes`-wide request rows (any ingress).
    pub fn rank_io_rows(&self, rank: usize, geometry: ExpertGeometry, capacity: u32,
        row_bytes: usize, partial_reply: bool, rings: SparkRingGeometry) -> Result<SparkIoBytes, PlacementError> {
        if !self.selected_ranks().contains(&rank) { return Ok(SparkIoBytes::default()); }
        let rows = capacity as u64;
        let routes = geometry.topk as u64 * 8;
        let input = row_bytes as u64;
        let multiply = |stride: u64| rows.checked_mul(stride)
            .ok_or(PlacementError::Overflow("Spark intake/exchange"));
        let mapped = geometry.compact_ring_bytes_for(capacity, rings.max_frame_bytes,
            rings.depth, rings.slot_bytes, rings.alignment, rings.endpoints, row_bytes)
            .ok_or(PlacementError::Inventory("Spark ring geometry exceeds frame budget"))?;
        Ok(SparkIoBytes {
            intake: multiply(cuteafd_core::spark_worker_intake_row_bytes(geometry, input, partial_reply))?,
            host_exchange: multiply(routes + geometry.reply_row_bytes().ok_or(PlacementError::Overflow("Spark reply row"))? as u64)?,
            row_indices: multiply(4)?,
            mapped_rings: mapped as u64,
            endpoint_staging: cuteafd_core::SparkEndpoint { ring_depth: None, capacity,
                ingress: cuteafd_core::SparkIngress::Bf16, partial_reply_bytes: None }.response_prefix_bytes()
                .and_then(|bytes| bytes.checked_mul(rings.endpoints))
                .ok_or(PlacementError::Overflow("Spark endpoint staging"))? as u64,
        })
    }
}

/// One rank's header-derived contract. Workspace is deliberately absent:
/// the worker's architecture owns that measurement, not the coordinator build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkAssignment {
    pub rank: u32,
    pub resident_bytes: u64,
    pub slices: Vec<cuteafd_core::RoutedSparkSlice>,
    pub io: SparkIoBytes,
}

/// Selected storage policy; runtime validates its installed package against
/// this same layout before allocating.
#[derive(Debug, Clone, Copy)]
pub enum SparkResidentLayout {
    Exl3 { world: usize, rank: usize },
    Fp8 { world: usize, rank: usize, slicing: crate::formats::fp8_experts::Slicing },
    Native { world: usize, rank: usize },
    Nvfp4 { world: usize, rank: usize, stored_width: usize },
}

impl SparkAssignment {
    /// Reconstruct the ABI v1 resident image and native source map on the
    /// coordinator from the selected, authenticated routed catalog.
    pub fn from_pmul1x(catalog: &crate::plan::exlr8::pmul1x::Pmul1xCatalog,
        working: &SparkWorkingSet, world: usize, rank: usize,
        endpoints: &[cuteafd_core::SparkEndpoint], rings: cuteafd_core::SparkRings,
        programs: &cuteafd_ffi::pmul1x::RolePrograms) -> anyhow::Result<Self> {
        use anyhow::ensure;
        use crate::plan::exlr8::residency::pmul1x::PmulRankData;
        use cuteafd_core::expert_geometry::Pmul1xSlice;
        ensure!(programs.role() == cuteafd_ffi::pmul1x::Role::Spark, "PMUL1x assignment requires Spark programs");
        ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world) && rank < world,
            "PMUL1x Spark rank {rank} outside supported world {world}");
        ensure!(working.spark_layers.is_empty() || working.spark_ranks == world,
            "PMUL1x working set uses {} Spark ranks but assignment uses {world}", working.spark_ranks);
        ensure!(working.spark_layers.windows(2).all(|pair| pair[0] < pair[1]),
            "PMUL1x Spark assignment layers must be strictly ordered");
        let mut slices = Vec::with_capacity(working.spark_layers.len());
        let mut regions = Vec::with_capacity(working.spark_layers.len());
        for &layer in &working.spark_layers {
            let layout = PmulRankData::layout(layer, world, rank)?;
            regions.push(layout.resident_bytes());
            let slice = Pmul1xSlice::for_rank(catalog.identity(), programs.seal(), layer, world, rank)?;
            slices.push(cuteafd_core::RoutedSparkSlice::Pmul1x(slice));
        }
        Ok(Self {
            rank: u32::try_from(rank)?,
            resident_bytes: crate::serving_capacity::WeightArenaLayout::spark_backing_bytes(
                u64::try_from(crate::serving_capacity::PackedWeightRegions::new(regions)?.bytes)?)?,
            slices,
            io: working.rank_endpoints_io(rank, cuteafd_core::ExpertGeometry::KIMI_K3, endpoints, rings)?,
        })
    }

    pub fn from_catalog(catalog: &crate::OfficialV41Catalog, working: &SparkWorkingSet,
        rank: usize, layout: SparkResidentLayout, endpoints: &[cuteafd_core::SparkEndpoint],
        rings: cuteafd_core::SparkRings) -> anyhow::Result<Self> {
        let geometry = catalog.routed_experts().geometry()?;
        let mut assignment = Self::resident_from_catalog(catalog, working, rank, layout)?;
        assignment.io = working.rank_endpoints_io(rank, geometry, endpoints, rings)?;
        Ok(assignment)
    }

    /// Header-derived weights only; endpoint transport is charged independently
    /// by the planner, and added by `from_catalog` for runtime admission.
    pub(crate) fn resident_from_catalog(catalog: &crate::OfficialV41Catalog,
        working: &SparkWorkingSet, rank: usize, layout: SparkResidentLayout) -> anyhow::Result<Self> {
        use anyhow::{ensure, Context};
        let geometry = catalog.routed_experts().geometry()?;
        let mut assignment = Self { rank: u32::try_from(rank)?, resident_bytes: 0,
            slices: vec![], io: SparkIoBytes::default() };
        if !working.selected_ranks().contains(&rank) { return Ok(assignment); }
        ensure!(working.spark_layers.windows(2).all(|pair| pair[0] < pair[1]),
            "Spark layers must be sorted and unique");
        let mut regions = Vec::new();
        for &layer in &working.spark_layers {
            ensure!(layer >= catalog.routed_experts().first_layer && layer < geometry.layers as usize,
                "Spark layer {layer} is outside routed checkpoint headers");
            let mut slice = cuteafd_core::SparkSlice { unit_map: None, layer: u32::try_from(layer)?, first: 0,
                width: 0, stored_width: 0, tiers: vec![], projection_counts: vec![] };
            let resident = match layout {
                SparkResidentLayout::Exl3 { world, rank } => {
                    let plan = catalog.exl3_spark_residency(crate::V41Exl3Layer::Backbone(layer), world, rank)?;
                    slice.unit_map = plan.unit_map.as_ref().map(|map| map.fingerprint());
                    slice.first = u32::try_from(plan.intermediate_start)?;
                    slice.width = u32::try_from(plan.intermediate)?;
                    slice.stored_width = slice.width;
                    slice.tiers = plan.tiers.iter().map(|&tier| u32::try_from(tier)).collect::<Result<_, _>>()?;
                    slice.projection_counts = plan.projection_counts.iter().map(|counts| {
                        Ok([u32::try_from(counts[0])?, u32::try_from(counts[1])?, u32::try_from(counts[2])?])
                    }).collect::<Result<_, std::num::TryFromIntError>>()?;
                    vec![plan.device_arena_layout()?.1]
                }
                SparkResidentLayout::Fp8 { world, rank, slicing } => {
                    let tensors = catalog.fp8().context("Spark FP8-family layout needs checkpoint weight/scale headers")?
                        .for_layer(layer)?;
                    // Exact-even mixed layers share source ranges, but seal each
                    // format's native units just as its independent worker group does.
                    let exact = tensors.exact_slicing(world);
                    let slicing = match (slicing, exact) {
                        (crate::formats::fp8_experts::Slicing::Blocks(block),
                            crate::formats::fp8_experts::Slicing::Blocks(unit))
                            if world > 0 && geometry.intermediate as usize % (block * world) == 0
                                && geometry.intermediate as usize % (unit * world) == 0 => exact,
                        (other, _) => other,
                    };
                    let (first, width) = tensors.rank_range_with(world, rank, slicing)?;
                    slice.unit_map = Some(tensors.unit_map(world, rank, slicing)?.fingerprint());
                    slice.first = u32::try_from(first)?;
                    slice.width = u32::try_from(width)?;
                    slice.stored_width = u32::try_from(tensors.rank_width(world, rank, slicing)?)?;
                    let mut planes = Vec::new();
                    for &projection in tensors.projections() {
                        let (weights, _) = tensors.slice_bytes_with(projection, world, rank, slicing)?;
                        planes.push(weights.checked_mul(tensors.shape().experts)
                            .context("Spark FP8 resident overflow")?);
                        let scales = tensors.scale_region_bytes_with(projection, world, rank, slicing)?;
                        if scales > 0 { planes.push(scales); }
                    }
                    planes
                }
                SparkResidentLayout::Native { world, rank }
                | SparkResidentLayout::Nvfp4 { world, rank, .. } => {
                    use crate::V41ExpertSelection;
                    ensure!(catalog.exl3().is_none() && catalog.fp8().is_none(),
                        "Spark native layout cannot convert compressed checkpoint headers");
                    use crate::families::deepseek_v41::v41_expert_staging::V41BackboneTpGeometry;
                    let shard = if catalog.nvfp4().is_some() {
                        V41BackboneTpGeometry::equal(geometry.intermediate as usize,
                            geometry.hidden as usize, world, rank)?
                    } else {
                        V41BackboneTpGeometry::new(geometry.intermediate as usize,
                            geometry.hidden as usize, layer, world, rank)?
                    };
                    let width = shard.intermediate_size();
                    let stored_width = match layout {
                        SparkResidentLayout::Nvfp4 { stored_width, .. } => {
                            ensure!(catalog.nvfp4().is_some(), "NVFP4 layout requires NVFP4 headers");
                            stored_width
                        }
                        _ => {
                            ensure!(catalog.nvfp4().is_none(), "native MXFP4 layout cannot store NVFP4");
                            cuteafd_core::mxfp4_layouts::stored_width(geometry.hidden as usize, width)
                                .context("invalid native MXFP4 resident geometry")?
                        }
                    };
                    ensure!(stored_width >= width && stored_width % 32 == 0,
                        "Spark native installed width {stored_width} cannot store logical width {width}");
                    // Check every retained expert's tensor headers, not just config geometry.
                    for expert in 0..geometry.experts as usize {
                        let selected = if world == 1 { V41ExpertSelection::BackboneFull { layer, expert } }
                            else { V41ExpertSelection::BackboneTp { layer, expert, world, rank } };
                        let header_width = if catalog.nvfp4().is_some() {
                            catalog.nvfp4_expert_staging(selected)?.intermediate_size()
                        } else {
                            catalog.expert_staging(selected)?.intermediate_size()
                        };
                        ensure!(header_width == width, "Spark native header width {header_width}, expected {width}");
                    }
                    slice.first = u32::try_from(shard.first_intermediate())?;
                    slice.width = u32::try_from(width)?;
                    slice.stored_width = u32::try_from(stored_width)?;
                    let planes = crate::push_load::native::NativePlanes::with_scale_codes(
                        geometry.hidden as usize, width, stored_width, geometry.experts as usize,
                        catalog.nvfp4().is_some(), catalog.nvfp4().is_none() && catalog.mxfp4_scale_codes())?;
                    planes.planes.into_iter().chain(planes.vectors)
                        .filter_map(|(_, bytes)| (bytes > 0).then_some(bytes)).collect()
                }
            };
            regions.extend(resident);
            assignment.slices.push(slice.into());
        }
        assignment.resident_bytes = u64::try_from(
            crate::serving_capacity::PackedWeightRegions::new(regions)?.bytes)?;
        Ok(assignment)
    }

    pub fn validate(&self, report: &cuteafd_core::ModelAdmissionResponse) -> anyhow::Result<()> {
        use anyhow::ensure;
        let rank = self.rank;
        ensure!(report.rank == rank, "Spark rank {rank}: response rank {} differs", report.rank);
        ensure!(report.resident_bytes == self.resident_bytes,
            "Spark rank {rank}: resident bytes {}, expected {}", report.resident_bytes, self.resident_bytes);
        ensure!(report.slices == self.slices, "Spark rank {rank}: header resident/slice geometry differs");
        for (field, actual, expected) in [
            ("mapped rings", report.mapped_ring_bytes, self.io.mapped_rings),
            ("host exchange", report.host_exchange_bytes, self.io.host_exchange),
            ("row indices", report.row_indices_bytes, self.io.row_indices),
        ] {
            ensure!(actual == expected, "Spark rank {rank}: {field} bytes {actual}, expected {expected}");
        }
        let runtime = &report.runtime;
        let sample = &runtime.sample;
        ensure!(matches!(sample.arch.as_str(), "sm_120" | "sm_121") && sample.sms > 0
            && !sample.driver.is_empty(), "Spark rank {rank}: missing measured runtime architecture");
        ensure!(sample.total_bytes > 0 && sample.free_bytes <= sample.total_bytes
            && sample.context_bytes <= sample.total_bytes,
            "Spark rank {rank}: invalid measured runtime inventory");
        ensure!(runtime.workspace_bytes >= self.io.intake,
            "Spark rank {rank}: measured workspace {} omits intake {}",
            runtime.workspace_bytes, self.io.intake);
        [report.resident_bytes, runtime.workspace_bytes, runtime.pinned_workspace_bytes,
            report.mapped_ring_bytes, report.host_exchange_bytes, report.row_indices_bytes]
            .into_iter().try_fold(0u64, |sum, bytes| sum.checked_add(bytes))
            .ok_or_else(|| anyhow::anyhow!("Spark rank {rank}: retained byte total overflow"))?;
        Ok(())
    }
}

/// Unified host payload for one selected suffix. Shared solver phases charge
/// the steady metadata after upload and the complete source host high-water mark during load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparkLoadOwners {
    /// Tail of the single physical expert arena for this selected layer suffix.
    pub arena_padding: u64,
    pub metadata: u64,
    pub load_peak: u64,
    pub source: &'static str,
}

/// Offline Spark ceiling: exact header arenas and endpoint allocations plus an
/// explicitly estimated worker reserve. Feeds the existing pool-first solver's
/// mandatory prefix; it does not choose RTX owners or allocate worker storage.
#[derive(Debug, Clone)]
pub struct SparkBudgetInventory {
    /// Optional rank-by-onboard-count source census, including the empty suffix.
    pub load_owners: Vec<Vec<SparkLoadOwners>>,
    pub layers: Vec<usize>,
    pub resident: Vec<Vec<u64>>,
    pub overhead: Vec<u64>,
    pub budget: u64,
    pub rank_budgets: Vec<u64>,
}

impl SparkBudgetInventory {
    pub fn exl3(catalog: &crate::OfficialV41Catalog, working: &SparkWorkingSet,
        endpoints: &[cuteafd_core::SparkEndpoint], rings: cuteafd_core::SparkRings,
        budget: u64, estimated_reserve: u64) -> anyhow::Result<Self> {
        use anyhow::Context;
        let mut resident = vec![Vec::with_capacity(working.spark_layers.len()); working.spark_ranks];
        for &layer in &working.spark_layers {
            for (costs, bytes) in resident.iter_mut().zip(catalog.exl3_spark_arena_bytes(layer, working.spark_ranks)?) {
                costs.push(bytes);
            }
        }
        let mut overhead = Vec::new();
        for rank in 0..working.spark_ranks {
            let io = working.rank_endpoints_io(rank, catalog.routed_experts().geometry()?, endpoints, rings)?;
            let bytes = [io.intake, io.host_exchange, io.row_indices, io.mapped_rings,
                io.endpoint_staging, estimated_reserve].into_iter().try_fold(0u64, |sum, bytes|
                    sum.checked_add(bytes).context("Spark estimated overhead overflow"))?;
            overhead.push(bytes);
        }
        Ok(Self { load_owners: Vec::new(), layers: working.spark_layers.clone(), resident, overhead, budget, rank_budgets: Vec::new() })
    }

    /// Exact per-rank Spark ceiling for fp8-family / MXFP4 catalogs (e.g. Ergo native MXFP4),
    /// matching [`SparkAssignment::resident_from_catalog`] with zero disk reads.
    pub fn mxfp4(catalog: &crate::OfficialV41Catalog, working: &SparkWorkingSet,
        endpoints: &[cuteafd_core::SparkEndpoint], rings: cuteafd_core::SparkRings,
        budget: u64, estimated_reserve: u64) -> anyhow::Result<Self> {
        use anyhow::Context;
        let fp8 = catalog.fp8().context("MXFP4 Spark inventory requires routed expert headers")?;
        let mut resident = vec![Vec::with_capacity(working.spark_layers.len()); working.spark_ranks];
        for &layer in &working.spark_layers {
            let view = fp8.for_layer_metadata(layer)?;
            let slicing = view.exact_slicing(working.spark_ranks);
            for (rank, costs) in resident.iter_mut().enumerate() {
                let regions = crate::serving_capacity::fp8_expert_regions(
                    &view, &[layer], working.spark_ranks, rank, slicing)?;
                let packed = crate::serving_capacity::PackedWeightRegions::new(
                    regions.into_iter().map(|(_, bytes)| bytes))?;
                costs.push(u64::try_from(packed.bytes)?);
            }
        }
        let mut overhead = Vec::new();
        for rank in 0..working.spark_ranks {
            let io = working.rank_endpoints_io(rank, catalog.routed_experts().geometry()?, endpoints, rings)?;
            let bytes = [io.intake, io.host_exchange, io.row_indices, io.mapped_rings,
                io.endpoint_staging, estimated_reserve].into_iter().try_fold(0u64, |sum, bytes|
                    sum.checked_add(bytes).context("Spark estimated overhead overflow"))?;
            overhead.push(bytes);
        }
        Ok(Self { load_owners: Vec::new(), layers: working.spark_layers.clone(), resident, overhead, budget, rank_budgets: Vec::new() })
    }

    pub fn rank_budget(&self, rank: usize) -> u64 {
        self.rank_budgets.get(rank).copied().unwrap_or(self.budget)
    }

    pub fn load_at(&self, rank: usize, onboard: usize) -> anyhow::Result<SparkLoadOwners> {
        use anyhow::Context;
        if self.load_owners.is_empty() { return Ok(SparkLoadOwners::default()); }
        let costs = self.load_owners.get(rank).context("missing Spark rank source load census")?;
        anyhow::ensure!(costs.len() == self.layers.len() + 1, "Spark source load census has incomplete layer suffixes");
        costs.get(onboard).copied().context("Spark source load census outside layer suffix")
    }

    pub fn resident_at(&self, rank: usize, onboard: usize) -> anyhow::Result<u64> {
        use anyhow::Context;
        let layers = self.resident.get(rank).and_then(|row| row.get(onboard..))
            .context("missing Spark resident suffix")?;
        layers.iter().try_fold(self.load_at(rank, onboard)?.arena_padding, |sum, &bytes|
            sum.checked_add(bytes).context("Spark resident arena overflow"))
    }

    pub fn rank_bytes(&self, rank: usize, onboard: usize) -> anyhow::Result<u64> {
        use anyhow::{ensure, Context};
        ensure!(onboard <= self.layers.len() && self.resident.len() == self.overhead.len()
            && self.resident.iter().all(|costs| costs.len() == self.layers.len()), "Spark budget inventory extent");
        ensure!(rank < self.resident.len(), "Spark budget rank outside inventory");
        // An empty selected set allocates no worker storage or endpoint rings.
        if onboard == self.layers.len() { return Ok(0); }
        let resident = self.resident_at(rank, onboard)?;
        let growth = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(resident);
        let source = self.load_at(rank, onboard)?;
        let serve = self.overhead[rank].checked_add(source.metadata).context("Spark serve overhead overflow")?;
        let peak = if source.source.is_empty() { serve } else {
            let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).context("Spark runtime overflow")?;
            serve.max(runtime.checked_add(source.load_peak).context("Spark load peak overflow")?)
        };
        resident.checked_add(growth).and_then(|bytes| bytes.checked_add(peak))
            .context("Spark estimated peak overflow")
    }

    pub fn minimum_rtx_layers(&self) -> anyhow::Result<usize> {
        anyhow::ensure!(self.budget > 0 && !self.resident.is_empty(), "Spark budget must be positive with selected ranks");
        anyhow::ensure!(self.rank_budgets.is_empty() || (self.rank_budgets.len() == self.resident.len()
            && self.rank_budgets.iter().all(|bytes| *bytes > 0)), "missing per-rank Spark capacity");
        for count in 0..=self.layers.len() {
            let fits = (0..self.resident.len()).map(|rank| self.rank_bytes(rank, count))
                .collect::<anyhow::Result<Vec<_>>>()?.into_iter().enumerate().all(|(rank, bytes)| bytes <= self.rank_budget(rank));
            if fits { return Ok(count); }
        }
        unreachable!("empty Spark working set has zero bytes")
    }

    pub fn constrain(&self, request: &mut super::PlacementRequest) -> anyhow::Result<()> {
        let layers = request.layers.iter().enumerate().filter_map(|(layer, demand)|
            demand.experts.is_some().then_some(layer)).collect::<Vec<_>>();
        anyhow::ensure!(layers == self.layers, "Spark budget routed inventory differs from coordinator");
        let minimum = self.minimum_rtx_layers()?;
        if let super::Onboard::Layers(count) = request.onboard {
            anyhow::ensure!(count <= layers.len(), "explicit --rtx-expert-layers {count} exceeds {} routed layers", layers.len());
        }
        if let Some(count) = request.onboard.layers(layers.len()) {
            anyhow::ensure!(count >= minimum,
                "explicit --rtx-expert-layers {count} is below {minimum} required by estimated --spark-memory-cap ({budget} bytes including reserve and I/O)",
                budget = self.budget);
        }
        request.minimum_expert_layers = request.minimum_expert_layers.max(minimum);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SparkRingGeometry {
    pub max_frame_bytes: usize,
    pub depth: usize,
    pub slot_bytes: usize,
    pub alignment: usize,
    pub endpoints: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparkIoBytes {
    /// Input rows, expert IDs, gate weights and compact BF16 output rows.
    pub intake: u64,
    pub host_exchange: u64,
    pub row_indices: u64,
    pub mapped_rings: u64,
    /// Retained response prefixes are private to each persistent connection.
    pub endpoint_staging: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::memory_layout::{Basis, Category};

    #[test]
    fn prepared_link_envelope_is_candidate_maximum_not_sum_and_keeps_receipts() {
        use super::super::planner::{ComponentKind, Lifetime, Location, Phase};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkReplyFormat, SparkRings};
        let lifetime = Lifetime { first: Phase::PostTargetKv, last: Phase::Growth };
        for ranks in [1, 4, 8] { for rows in [64, 2752] { for waves in [1, 3] {
            let endpoint = SparkEndpointOwners { ranks, geometry: ExpertGeometry::GLM5,
                endpoint: SparkEndpoint { capacity: rows, ingress: SparkIngress::Fp8K32,
                    ring_depth: None, partial_reply_bytes: None },
                rings: SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 } };
            let plan = PreparedSparkLink::endpoint("test", 1, endpoint, waves, rows > 64, true,
                SparkIntakeCandidates::Probed, SparkReplyFormat::Bf16, lifetime).unwrap();
            assert_eq!(plan.candidates().len(), 3);
            let mut independent = std::collections::BTreeMap::<_, u64>::new();
            for candidate in plan.candidates() {
                let mut bytes = std::collections::BTreeMap::<_, u64>::new();
                for owner in candidate.owners.iter().filter(|owner| owner.view.is_none()) {
                    *bytes.entry(owner.location).or_default() += owner.bytes;
                }
                for (location, bytes) in bytes {
                    independent.entry(location).and_modify(|peak| *peak = (*peak).max(bytes)).or_insert(bytes);
                }
                plan.check_owners(candidate.mode, candidate.pinned, &candidate.owners).unwrap();
            }
            assert_eq!(plan.envelope(), &independent);
            assert_eq!(independent.len(), 2);
            assert!(independent.contains_key(&Location::coordinator(1)));
            assert!(independent.contains_key(&Location::PINNED));
            // Coordinator device storage every candidate owns identically is a
            // named transport owner; only probe-selected storage stays an envelope.
            let mut named = std::collections::BTreeMap::<Location, u64>::new();
            for component in plan.components(64).unwrap() {
                match component.kind {
                    ComponentKind::Allocation { template, .. } => {
                        assert_eq!(template.location, Location::coordinator(1));
                        assert!(template.view.is_none());
                        assert_eq!(template.category, Category::Transport);
                        *named.entry(template.location).or_default() += component.bytes.at(1).unwrap();
                    }
                    ComponentKind::Allowance(allowance) => {
                        assert_eq!(allowance.location, Location::PINNED);
                        assert_eq!(allowance.bytes, independent[&allowance.location]);
                        assert_eq!(allowance.lifetime, lifetime);
                        assert!(!allowance.assumed);
                        assert!(allowance.source.contains("derived exact finite maximum from candidate geometry"));
                        assert!(allowance.source.contains("Gpu/pinned=false"));
                        assert!(allowance.source.contains("Pinned/pinned=true"));
                    }
                    other => panic!("unexpected Spark transport component {other:?}"),
                }
            }
            assert_eq!(named.len(), 1);
            assert_eq!(named[&Location::coordinator(1)], independent[&Location::coordinator(1)]);
            let candidate = plan.selected(SparkIntakeMode::Pinned, true).unwrap();
            let mut oversized = candidate.owners.clone();
            oversized.iter_mut().find(|owner| owner.location == Location::PINNED
                && owner.view.is_none()).unwrap().bytes += 1;
            assert!(plan.check_owners(candidate.mode, candidate.pinned, &oversized).is_err());
            assert!(plan.selected(SparkIntakeMode::Host, true).is_err());
            assert!(plan.selected(SparkIntakeMode::Pinned, false).is_err());
        } } }
    }

    #[test]
    fn prepared_link_staging_uses_selected_endpoint_and_egress_capability_without_probe() {
        use super::super::planner::{Lifetime, Phase};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkReplyFormat, SparkRings};
        let lifetime = Lifetime { first: Phase::PostTargetKv, last: Phase::Growth };
        for (setting, expected) in [("host", SparkIntakeMode::Host), ("pinned", SparkIntakeMode::Pinned)] {
            for ingress in [SparkIngress::Fp8K32, SparkIngress::Bf16] {
                for registered in [false, true] {
                    let endpoints = SparkEndpointOwners { ranks: 4, geometry: ExpertGeometry::GLM5,
                        endpoint: SparkEndpoint { capacity: 2752, ingress, ring_depth: None, partial_reply_bytes: None },
                        rings: SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 } };
                    let plan = PreparedSparkLink::endpoint("prefill", 0, endpoints, 3, true, registered,
                        SparkIntakeCandidates::from_setting(setting).unwrap(), SparkReplyFormat::Bf16, lifetime).unwrap();
                    assert_eq!(plan.candidates().len(), 1);
                    assert_eq!(plan.candidates()[0].mode, expected);
                    let geometry = plan.geometry();
                    let bf16 = ingress == SparkIngress::Bf16;
                    let row = if bf16 { 6144 * 2 } else { 6144 + 6144 / 32 };
                    let stage = 2752 * (8 * 8 + row);
                    if registered {
                        let SparkWaveStaging::Registered { slot_bytes } = geometry.waves.staging else { panic!("not registered") };
                        assert_eq!(slot_bytes, ExpertGeometry::GLM5.compact_wire_bytes(2752, bf16).unwrap().0 as u64);
                        assert!(slot_bytes >= stage);
                    } else {
                        assert_eq!(geometry.waves.staging, SparkWaveStaging::Standalone { slot_bytes: stage });
                    }
                    assert!(geometry.unused_egress_bytes.is_none());
                }
            }
        }
        assert!(SparkIntakeCandidates::from_setting("other").is_err());
        assert_eq!(SparkIntakeCandidates::from_setting("auto").unwrap(), SparkIntakeCandidates::Probed);
        assert_eq!(SparkIntakeCandidates::from_setting("gpu").unwrap(), SparkIntakeCandidates::Probed);
    }

    #[test]
    fn compressed_prefill_reply_reuses_raw_bf16_without_scratch() {
        use super::super::planner::{Facts, Lifetime, PhaseOrder};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkReplyFormat, SparkRings};
        for geometry in [ExpertGeometry::GLM5, ExpertGeometry::MUSE_SPARK] {
            for ranks in [1, 6, 8] { for waves in [1, 3, 4] { for rows in [1, 64, 80, 2752] {
                for prefill in [false, true] {
                    let base = SparkLinkOwners {
                        intake: SparkIntakeOwners { gpu: 1, ranks, rows,
                            row_bytes: u64::from(geometry.hidden) * 2, waves, mode: SparkIntakeMode::Gpu },
                        waves: SparkWaveOwners { ranks, waves, pinned: 0,
                            staging: SparkWaveStaging::Registered { slot_bytes: 1 << 20 } },
                        endpoints: SparkEndpointOwners { ranks, geometry,
                            endpoint: SparkEndpoint { capacity: rows as u32, ingress: SparkIngress::Bf16,
                                ring_depth: None, partial_reply_bytes: geometry.partial_reply_bound(rows as u32).map(|b| b as u64) },
                            rings: SparkRings { max_frame_bytes: 1 << 30, depth: 2, slot_bytes: 256, alignment: 64 } },
                        spark_reply_format: SparkReplyFormat::Bf16, prefill, unused_egress_bytes: None,
                    };
                    let raw = base.allocations("link", Lifetime::TARGET).unwrap();
                    for format in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4] {
                        let spec = SparkLinkOwners { spark_reply_format: format, ..base };
                        let owners = spec.allocations("link", Lifetime::TARGET).unwrap();
                        assert_eq!(owners, raw, "all formats reuse the same raw BF16 capacity");
                        if prefill && !geometry.partial_replies() {
                            let receive_bytes: u64 = owners.iter().filter(|owner|
                                owner.id.starts_with("link.intake.rank.")).map(|owner| owner.bytes).sum();
                            assert_eq!(receive_bytes, crate::serving_capacity::prefill_return_bytes_with_format(
                                waves as u64, rows, ranks as u64, u64::from(geometry.hidden), format).unwrap());
                        }
                        let mut contract = super::super::planner::Contract::fixed(64, 1, 2, Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
                            phase_order: PhaseOrder::DRAFT_THEN_TARGET, allocations: owners.clone(), deferred: vec![],
                            sequential: vec![], reservations: vec![], allowances: vec![],
                        });
                        contract.variables = vec![super::super::planner::Variable::Prefill(vec![
                            super::super::planner::PrefillShape {rows: 64, waves: 1}]),
                            super::super::planner::Variable::Lanes(vec![1])];
                        assert_eq!(contract.facts(&[0, 0], 1).unwrap().allocations, owners);
                        assert_eq!(spec.components("link", Lifetime::TARGET, 1).unwrap().len(), owners.len());
                    }
                    let shrunk = SparkLinkOwners { intake: SparkIntakeOwners {row_bytes: 1, ..base.intake}, ..base };
                    if !geometry.partial_replies() { assert!(shrunk.allocations("link", Lifetime::TARGET).is_err()); }
                    let overflow = SparkLinkOwners { intake: SparkIntakeOwners {rows: u64::MAX, ..base.intake},
                        spark_reply_format: SparkReplyFormat::Fp8, ..base };
                    assert!(overflow.allocations("link", Lifetime::TARGET).is_err());
                }
            } } }
        }
    }

    #[test]
    fn endpoint_owners_charge_each_native_span_without_egress_or_landing_aliases() {
        use super::super::planner::{Lifetime, Location};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let geometry = ExpertGeometry::GLM5;
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 1 << 20, alignment: 4096 };
        for ranks in [1, 6, 8] {
            for rows in [1, 64, 2752, 4096] {
                for ingress in [SparkIngress::Fp8K32, SparkIngress::Bf16, SparkIngress::Native,
                    SparkIngress::Bf16Decode { rows: rows.min(21) }, SparkIngress::Nvfp4] {
                    for (depth, partial) in [(None, None), (Some(3), None), (Some(4), Some(80 << 20))] {
                        let endpoint = SparkEndpoint { capacity: rows, ingress, ring_depth: depth, partial_reply_bytes: partial };
                        let spec = SparkEndpointOwners { ranks, geometry, endpoint, rings };
                        let owners = spec.allocations("link", Lifetime::TARGET).unwrap();
                        // Independently spell out the wire layout and aligned physical spans.
                        let wire_request = |count: u32, bf16: bool| {
                            let rows = count as usize;
                            let prefix = (96 + rows * 40 + rows * 8 * 12 + 15) / 16 * 16;
                            prefix + rows * if bf16 { 6144 * 2 } else { 6144 + 6144 / 32 }
                        };
                        let request = match ingress {
                            SparkIngress::Bf16 | SparkIngress::Native => wire_request(rows, true),
                            SparkIngress::Fp8K32 => wire_request(rows, false),
                            SparkIngress::Bf16Decode {rows: decode} => wire_request(rows, false).max(wire_request(decode, true)),
                            SparkIngress::Nvfp4 => (96 + rows as usize * 40 + rows as usize * 8 * 12 + 15) / 16 * 16
                                + rows as usize * (6144 / 2 + 6144 / 16 + 16),
                        };
                        let response = partial.map_or(96 + rows as usize * (4 + 6144 * 2), |bytes| bytes as usize + 128);
                        let frame = if partial.is_some() { rings.max_frame_bytes.max(request).max(response) }
                            else { rings.max_frame_bytes };
                        let span = |wire: usize| {
                            let slot = wire.max(rings.slot_bytes).min(frame);
                            ((slot + rings.alignment - 1) / rings.alignment * rings.alignment * depth.unwrap_or(rings.depth)) as u64
                        };
                        assert_eq!(owners.len(), ranks * 2);
                        for rank in 0..ranks {
                            for (index, name, bytes) in [(0, "send", span(request)), (1, "recv", span(response))] {
                                let owner = &owners[2 * rank + index];
                                assert_eq!(owner.id, format!("link.rank.{rank}.{name}"));
                                assert_eq!(owner.location, Location::PINNED);
                                assert_eq!(owner.bytes, bytes);
                                assert_eq!(owner.lifetime, Lifetime::TARGET);
                                assert!(owner.view.is_none());
                            }
                        }
                        assert_eq!(spec.components("link", Lifetime::TARGET, 16).unwrap().len(), owners.len());
                    }
                }
            }
        }
    }

    #[test]
    fn endpoint_owners_refuse_invalid_or_overflowing_selected_geometry() {
        use super::super::planner::Lifetime;
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let base = SparkEndpointOwners { ranks: 6, geometry: ExpertGeometry::GLM5,
            endpoint: SparkEndpoint { capacity: 64, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None },
            rings: SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 1 << 20, alignment: 4096 } };
        for spec in [SparkEndpointOwners {ranks: 0, ..base}, SparkEndpointOwners {ranks: 9, ..base},
            SparkEndpointOwners {geometry: ExpertGeometry {hidden: 0, ..base.geometry}, ..base},
            SparkEndpointOwners {geometry: ExpertGeometry {topk: 0, ..base.geometry}, ..base},
            SparkEndpointOwners {endpoint: cuteafd_core::SparkEndpoint {capacity: 0, ..base.endpoint}, ..base},
            SparkEndpointOwners {endpoint: cuteafd_core::SparkEndpoint {capacity: 4097, ..base.endpoint}, ..base},
            SparkEndpointOwners {endpoint: cuteafd_core::SparkEndpoint {ring_depth: Some(0), ..base.endpoint}, ..base},
            SparkEndpointOwners {endpoint: cuteafd_core::SparkEndpoint {ring_depth: Some(9), ..base.endpoint}, ..base},
            SparkEndpointOwners {endpoint: cuteafd_core::SparkEndpoint {ingress: SparkIngress::Bf16Decode {rows: 65}, ..base.endpoint}, ..base},
            SparkEndpointOwners {endpoint: cuteafd_core::SparkEndpoint {partial_reply_bytes: Some(u64::MAX), ..base.endpoint}, ..base},
            SparkEndpointOwners {rings: SparkRings {max_frame_bytes: 1, ..base.rings}, ..base},
            SparkEndpointOwners {rings: SparkRings {slot_bytes: 0, ..base.rings}, ..base},
            SparkEndpointOwners {rings: SparkRings {alignment: 0, ..base.rings}, ..base},
            SparkEndpointOwners {rings: SparkRings {depth: 0, ..base.rings}, ..base},
            SparkEndpointOwners {rings: SparkRings {alignment: usize::MAX, ..base.rings}, ..base},
            SparkEndpointOwners {rings: SparkRings {max_frame_bytes: usize::MAX, slot_bytes: usize::MAX, alignment: 1, ..base.rings}, ..base}] {
            assert!(spec.allocations("link", Lifetime::TARGET).is_err(), "{spec:?}");
        }
        assert!(base.allocations("", Lifetime::TARGET).is_err());
        assert!(base.components("link", Lifetime::TARGET, 0).is_err());
    }

    #[test]
    fn intake_owner_geometry_charges_raw_padding_and_one_shared_staging_owner() {
        use super::super::planner::{Lifetime, Location};
        let base = SparkIntakeOwners { gpu: 1, ranks: 6, rows: 2752,
            row_bytes: 6144 * 2, waves: 3, mode: SparkIntakeMode::Gpu };
        for mode in [SparkIntakeMode::Gpu, SparkIntakeMode::Pinned, SparkIntakeMode::Host] {
            let spec = SparkIntakeOwners { mode, ..base };
            let owners = spec.allocations("prefill", Lifetime::TARGET).unwrap();
            assert_eq!(owners.len(), if mode == SparkIntakeMode::Gpu { 6 } else { 7 });
            let logical = 3 * 2752 * 6144 * 2;
            let raw = (logical + 4095) / 4096 * 4096 + 4096;
            for (rank, owner) in owners[..6].iter().enumerate() {
                assert_eq!(owner.id, format!("prefill.rank.{rank}.storage"));
                assert_eq!(owner.location, Location::coordinator(1));
                assert_eq!(owner.bytes, raw);
                assert!(owner.view.is_none());
            }
            if mode != SparkIntakeMode::Gpu {
                assert_eq!(owners[6].location, Location::PINNED);
                assert_eq!(owners[6].bytes, if mode == SparkIntakeMode::Pinned { 1 << 20 }
                    else { 6 * 2752 * 6144 * 2 });
            }
            assert_eq!(spec.components("prefill", Lifetime::TARGET, 16).unwrap().len(), owners.len());
        }
        for spec in [SparkIntakeOwners {gpu: 2, ..base}, SparkIntakeOwners {ranks: 0, ..base},
            SparkIntakeOwners {ranks: 9, ..base}, SparkIntakeOwners {rows: 0, ..base},
            SparkIntakeOwners {row_bytes: 0, ..base}, SparkIntakeOwners {waves: 0, ..base},
            SparkIntakeOwners {waves: 5, ..base}, SparkIntakeOwners {rows: u64::MAX, ..base}] {
            assert!(spec.allocations("prefill", Lifetime::TARGET).is_err());
        }
        assert!(base.allocations("", Lifetime::TARGET).is_err());
        assert!(base.components("prefill", Lifetime::TARGET, 0).is_err());
        let tiny = SparkIntakeOwners {ranks: 1, rows: 1, row_bytes: 1, waves: 1,
            mode: SparkIntakeMode::Pinned, ..base};
        let owners = tiny.allocations("tiny", Lifetime::TARGET).unwrap();
        assert_eq!((owners[0].bytes, owners[1].bytes), (8192, 256));
        let host = SparkIntakeOwners {mode: SparkIntakeMode::Host, ..tiny};
        assert_eq!(host.allocations("tiny", Lifetime::TARGET).unwrap()[1].bytes, 1);
    }

    #[test]
    fn wave_owners_charge_backings_once_and_preserve_slot_views() {
        use super::super::planner::{Lifetime, Location};
        for waves in 1..=4 {
            for pinned in [0, 1, 0b10_1010] {
                for registered in [false, true] {
                    let slot_bytes = 12345;
                    let staging = if registered { SparkWaveStaging::Registered { slot_bytes } }
                        else { SparkWaveStaging::Standalone { slot_bytes } };
                    let spec = SparkWaveOwners { ranks: 6, waves, pinned, staging };
                    let owners = spec.allocations("wave", Lifetime::TARGET).unwrap();
                    let physical = owners.iter().filter(|owner| owner.view.is_none()).collect::<Vec<_>>();
                    assert_eq!(physical.len(), 1 + usize::from(pinned != 0) + if registered { 1 } else { waves });
                    let expected = (9 + 3 * waves) as u64 * 64
                        + if pinned == 0 { 0 } else { waves as u64 * 8 * 128 }
                        + waves as u64 * slot_bytes;
                    assert_eq!(physical.iter().map(|owner| owner.bytes).sum::<u64>(), expected);
                    assert!(owners.iter().all(|owner| owner.location == Location::PINNED));
                    for slot in 0..waves {
                        let view = owners.iter().find(|owner| owner.id == format!("wave.staging.slot.{slot}")).unwrap();
                        let alias = view.view.as_ref().unwrap();
                        assert_eq!(alias.backing, format!("wave.staging.storage.{}", if registered { 0 } else { slot }));
                        assert_eq!((alias.offset, view.bytes), (if registered { slot as u64 * slot_bytes } else { 0 }, slot_bytes));
                    }
                    assert_eq!(spec.components("wave", Lifetime::TARGET, 16).unwrap().len(), owners.len());
                    assert!(spec.components("wave", Lifetime::TARGET, 0).is_err());
                }
            }
        }
        let base = SparkWaveOwners { ranks: 1, waves: 1, pinned: 0,
            staging: SparkWaveStaging::Standalone { slot_bytes: 1 } };
        for spec in [SparkWaveOwners {ranks: 0, ..base}, SparkWaveOwners {ranks: 9, ..base},
            SparkWaveOwners {waves: 0, ..base}, SparkWaveOwners {waves: 5, ..base},
            SparkWaveOwners {pinned: 2, ..base},
            SparkWaveOwners {staging: SparkWaveStaging::Standalone {slot_bytes: 0}, ..base},
            SparkWaveOwners {waves: 4, staging: SparkWaveStaging::Registered {slot_bytes: u64::MAX}, ..base}] {
            assert!(spec.allocations("wave", Lifetime::TARGET).is_err());
        }
        assert!(base.allocations("", Lifetime::TARGET).is_err());
    }

    #[test]
    fn header_assignment_uses_installed_native_width_and_rejects_missing_headers() {
        use crate::plan::testing::{write_v41_snapshot, write_v41_nvfp4_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        for nvfp4 in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            if nvfp4 { write_v41_nvfp4_snapshot(dir.path()); } else { write_v41_snapshot(dir.path()); }
            let catalog = crate::read_expert_catalog(dir.path()).unwrap();
            let working = SparkWorkingSet { spark_layers: vec![0], spark_ranks: 4,
                prefill_lanes: 1, ..Default::default() };
            let endpoints = [SparkEndpoint { ring_depth: None, capacity: 80, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }];
            let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
            let native_stored = cuteafd_core::mxfp4_layouts::stored_width(5120, 576).unwrap();
            for stored_width in if nvfp4 { vec![576, 640] } else { vec![native_stored] } {
                let layout = if nvfp4 { SparkResidentLayout::Nvfp4 { world: 4, rank: 3, stored_width } }
                    else { SparkResidentLayout::Native { world: 4, rank: 3 } };
                let assignment = SparkAssignment::from_catalog(&catalog, &working, 3,
                    layout, &endpoints, rings).unwrap();
                assert_eq!((assignment.slices[0].legacy().unwrap().first, assignment.slices[0].legacy().unwrap().width, assignment.slices[0].legacy().unwrap().stored_width),
                    (1728, 576, stored_width as u32));
                let expected = if nvfp4 {
                    super::super::families::deepseek_v41::resident_bytes(
                        5120, stored_width as u64, 384, true).unwrap()
                } else {
                    // Independent coded-plane arithmetic; only storage comes from policy.
                    let (hidden, logical, stored, experts) = (5120u64, 576u64, native_stored as u64, 384u64);
                    let payloads = hidden * stored + hidden * stored / 2;
                    let gate_up = 2 * stored * (1 + 2 * (hidden / 128));
                    let down = hidden * (1 + 2 * logical.div_ceil(128));
                    experts * (payloads + gate_up + down)
                };
                assert_eq!(assignment.resident_bytes, expected);
                let resident = SparkAssignment::resident_from_catalog(&catalog, &working, 3, layout).unwrap();
                assert_eq!(resident.resident_bytes, assignment.resident_bytes);
                assert_eq!(resident.slices, assignment.slices);
                assert_eq!(resident.io, SparkIoBytes::default());
                assert!(SparkAssignment::from_catalog(&catalog, &working, 3, layout, &[], rings).is_err(),
                    "residency-only planning must not bypass runtime endpoint admission");
            }
            for stored_width in [544, 577] {
                assert!(SparkAssignment::from_catalog(&catalog, &working, 3,
                    SparkResidentLayout::Nvfp4 { world: 4, rank: 3, stored_width }, &endpoints, rings).is_err());
            }
            // Config geometry alone must not admit an expert with a missing projection.
            let index_path = dir.path().join("model.safetensors.index.json");
            let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
            let weights = index["weight_map"].as_object_mut().unwrap();
            let name = weights.keys().find(|key| key.starts_with("layers.0.ffn.experts.383.w2.")).unwrap().clone();
            weights.remove(&name);
            std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
            let result = crate::read_expert_catalog(dir.path()).and_then(|catalog| SparkAssignment::from_catalog(
                &catalog, &working, 3, if nvfp4 { SparkResidentLayout::Nvfp4 { world: 4, rank: 3, stored_width: 640 } }
                    else { SparkResidentLayout::Native { world: 4, rank: 3 } }, &endpoints, rings));
            assert!(result.is_err());
        }
    }

    #[test]
    fn header_assignment_uses_exl3_projection_counts_and_padded_arena() {
        use crate::plan::testing::{qwen4_config, qwen4_exl3, write_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let dir = tempfile::tempdir().unwrap();
        let (tensors, _) = qwen4_exl3(1, 4);
        write_snapshot(dir.path(), &qwen4_config(1), &tensors, None);
        let catalog = crate::read_expert_catalog(dir.path()).unwrap();
        let working = SparkWorkingSet { spark_layers: vec![0], spark_ranks: 4,
            prefill_lanes: 1, ..Default::default() };
        let endpoints = [SparkEndpoint { ring_depth: None, capacity: 80, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }];
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        let assignment = SparkAssignment::from_catalog(&catalog, &working, 3,
            SparkResidentLayout::Exl3 { world: 4, rank: 3 },
            &endpoints, rings).unwrap();
        let plan = catalog.exl3().unwrap().balanced_residency(crate::V41Exl3Layer::Backbone(0), 4, 3).unwrap();
        assert_eq!(assignment.resident_bytes, plan.device_arena_layout().unwrap().1 as u64);
        assert!(assignment.resident_bytes > plan.bytes() as u64);
        assert_eq!(assignment.slices[0].legacy().unwrap().unit_map, plan.unit_map.as_ref().map(|map| map.fingerprint()));
        assert_eq!(assignment.slices[0].legacy().unwrap().width, plan.intermediate as u32);
        assert_eq!(assignment.slices[0].legacy().unwrap().tiers, plan.tiers.iter().map(|&tier| tier as u32).collect::<Vec<_>>());
        assert_eq!(assignment.slices[0].legacy().unwrap().projection_counts,
            plan.projection_counts.iter().map(|row| row.map(|count| count as u32)).collect::<Vec<_>>());
    }

    #[test]
    fn header_assignment_preserves_exact_and_padded_fp8_family_slices() {
        use crate::formats::fp8_experts::Slicing;
        use crate::plan::testing::{fp8, mxfp4, mimo_flash_config, write_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        for packed in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut config = mimo_flash_config();
            config["n_routed_experts"] = 2.into();
            config["num_experts_per_tok"] = 1.into();
            let mut tensors = Vec::new();
            for expert in 0..2 {
                for (name, rows, cols) in [("gate", 2048, 4096), ("up", 2048, 4096), ("down", 4096, 2048)] {
                    let prefix = format!("model.layers.1.mlp.experts.{expert}.{name}_proj");
                    tensors.extend(if packed { mxfp4(&prefix, rows, cols) } else { fp8(&prefix, rows, cols, None) });
                }
            }
            write_snapshot(dir.path(), &config, &tensors, None);
            let catalog = crate::read_expert_catalog(dir.path()).unwrap();
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6,
                prefill_lanes: 1, ..Default::default() };
            let endpoints = [SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }];
            let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
            let exact = SparkAssignment::from_catalog(&catalog, &working, 5,
                SparkResidentLayout::Fp8 { world: 6, rank: 5, slicing: Slicing::Blocks(128) }, &endpoints, rings).unwrap();
            let padded = SparkAssignment::from_catalog(&catalog, &working, 5,
                SparkResidentLayout::Fp8 { world: 6, rank: 5, slicing: Slicing::Padded }, &endpoints, rings).unwrap();
            assert_eq!((exact.slices[0].legacy().unwrap().first, exact.slices[0].legacy().unwrap().width, exact.slices[0].legacy().unwrap().stored_width), (1536, 256, 256));
            assert_eq!(padded.slices[0].legacy().unwrap().stored_width, 384);
            assert!(exact.resident_bytes < padded.resident_bytes);
            assert_eq!(exact.io, padded.io);
            let empty = SparkAssignment::from_catalog(&catalog, &working, 6,
                SparkResidentLayout::Fp8 { world: 6, rank: 6, slicing: Slicing::Padded }, &[], rings).unwrap();
            assert_eq!(empty.resident_bytes, 0);
            assert!(empty.slices.is_empty());
            assert_eq!(empty.io, SparkIoBytes::default());
        }
    }

    #[test]
    fn header_assignment_uses_each_layers_native_storage_format() {
        use crate::formats::fp8_experts::Slicing;
        use crate::plan::testing::{fp8, t, mimo_flash_config, write_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let dir = tempfile::tempdir().unwrap();
        let mut config = mimo_flash_config();
        config["num_hidden_layers"] = 3.into();
        config["hybrid_layer_pattern"] = serde_json::json!([0, 1, 1]);
        config["moe_layer_freq"] = serde_json::json!([0, 1, 1]);
        config["n_routed_experts"] = 2.into();
        config["num_experts_per_tok"] = 1.into();
        let mut tensors = Vec::new();
        for layer in [1, 2] {
            for expert in 0..2 {
                for (name, rows, cols) in [("gate", 2048, 4096), ("up", 2048, 4096), ("down", 4096, 2048)] {
                    let prefix = format!("model.layers.{layer}.mlp.experts.{expert}.{name}_proj");
                    if layer == 1 { tensors.extend(fp8(&prefix, rows, cols, None)); }
                    else { tensors.push(t(format!("{prefix}.weight"), "BF16", &[rows, cols])); }
                }
            }
        }
        write_snapshot(dir.path(), &config, &tensors, None);
        let catalog = crate::read_expert_catalog(dir.path()).unwrap();
        let endpoints = [SparkEndpoint { ring_depth: None, capacity: 64, ingress: SparkIngress::Bf16, partial_reply_bytes: None }];
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        for world in [4, 6] {
            for rank in 0..world {
                let layout = SparkResidentLayout::Fp8 { world, rank, slicing: Slicing::Blocks(128) };
                let assign = |layers| SparkAssignment::from_catalog(&catalog,
                    &SparkWorkingSet { spark_layers: layers, spark_ranks: world,
                        prefill_lanes: 1, ..Default::default() }, rank, layout, &endpoints, rings).unwrap();
                let fp8 = assign(vec![1]);
                let original = catalog.fp8().unwrap();
                original.validate_layer(1).unwrap();
                assert_eq!(fp8.resident_bytes,
                    (original.weight_read_bytes_with(world, rank, Slicing::Blocks(128)).unwrap()
                        * original.shape().experts) as u64);
                let bf16 = assign(vec![2]);
                let mixed = assign(vec![1, 2]);
                let slice = bf16.slices[0].legacy().unwrap();
                assert_eq!(bf16.resident_bytes, 3 * 4096 * u64::from(slice.stored_width) * 2 * 2);
                assert_eq!(mixed.resident_bytes, fp8.resident_bytes + bf16.resident_bytes);
                assert_eq!(mixed.slices, [fp8.slices[0].clone(), bf16.slices[0].clone()]);
                let view = original.for_layer(2).unwrap();
                let (first, width) = view.rank_range_with(world, rank, Slicing::Blocks(128)).unwrap();
                assert_eq!((slice.first, slice.width, slice.stored_width),
                    (first as u32, width as u32, width as u32));
                assert_eq!(mixed.io, bf16.io);
            }
        }
    }

    #[test]
    fn assignment_reconciles_exact_bytes_and_worker_architecture() {
        use cuteafd_core::{ModelAdmissionResponse, RuntimeSample, SparkRuntimeInventory, SparkSlice};
        let assignment = SparkAssignment { rank: 2, resident_bytes: 1 << 30,
            slices: vec![SparkSlice { unit_map: None, layer: 3, first: 768, width: 384, stored_width: 384,
                tiers: vec![2, 3], projection_counts: vec![[10, 11, 12], [12, 11, 10]] }.into()],
            io: SparkIoBytes { intake: 100, host_exchange: 200, row_indices: 400, mapped_rings: 800, endpoint_staging: 160 } };
        let report = ModelAdmissionResponse { rank: 2, resident_bytes: assignment.resident_bytes,
            slices: assignment.slices.clone(), mapped_ring_bytes: 800, host_exchange_bytes: 200,
            row_indices_bytes: 400, runtime: SparkRuntimeInventory { detail: Default::default(),
                sample: RuntimeSample { device: 0, total_bytes: 121 << 30, free_bytes: 100 << 30,
                    context_bytes: 1 << 30, module_bytes: 1 << 20, sms: 48,
                    arch: "sm_121".into(), driver: "test".into() },
                workspace_bytes: 100, pinned_workspace_bytes: 0 },
            remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested };
        assignment.validate(&report).unwrap();
        for field in 0..11 {
            let mut invalid = report.clone();
            match field {
                0 => invalid.rank = 3,
                1 => invalid.resident_bytes += 1,
                2 => invalid.slices[0].legacy_mut().unwrap().projection_counts[0][1] += 1,
                3 => invalid.slices[0].legacy_mut().unwrap().stored_width += 128,
                4 => invalid.mapped_ring_bytes += 1,
                5 => invalid.host_exchange_bytes += 1,
                6 => invalid.row_indices_bytes += 1,
                7 => invalid.runtime.sample.arch = "sm_90".into(),
                8 => invalid.runtime.sample.free_bytes = invalid.runtime.sample.total_bytes + 1,
                9 => invalid.runtime.workspace_bytes = 99,
                _ => invalid.runtime.pinned_workspace_bytes = u64::MAX,
            }
            assert!(assignment.validate(&invalid).is_err(), "field {field}");
        }
        // Workspace belongs to the worker: no SM120 estimate is substituted.
        let mut larger = report;
        larger.runtime.workspace_bytes = 1 << 30;
        assignment.validate(&larger).unwrap();
    }

    #[test]
    fn fp8_endpoint_io_charges_bf16_partials() {
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let set = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
            ..Default::default() };
        let geometry = ExpertGeometry::GLM5;
        let endpoint = SparkEndpoint { ring_depth: None, capacity: 64, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None };
        let rings = SparkRings { max_frame_bytes: 4 << 20, depth: 2,
            slot_bytes: 1 << 20, alignment: 4096 };
        let io = set.rank_endpoints_io(0, geometry, &[endpoint], rings).unwrap();
        assert_eq!(io.intake, 64 * (6144 + 6144 / 32 + 6144 * 2 + 8 * 8));
        for capacity in [1, 16, 64, 65, 4096] {
            let endpoint = SparkEndpoint { capacity, ..endpoint };
            let rings = SparkRings { max_frame_bytes: 128 << 20, ..rings };
            let bounded = set.rank_endpoints_io(0, geometry, &[endpoint], rings).unwrap();
            assert_eq!(bounded.intake, u64::from(capacity) * (6144 + 6144 / 32 + 6144 * 2 + 8 * 8));
            assert_eq!(bounded.host_exchange, u64::from(capacity) * (6144 * 2 + 8 * 8));
            assert_eq!(bounded.row_indices, u64::from(capacity) * 4);
            assert_eq!(bounded.mapped_rings, endpoint.ring_bytes(geometry, rings).unwrap() as u64);
        }
        assert_eq!(io.host_exchange, 64 * (6144 * 2 + 8 * 8));
        assert_eq!(io.row_indices, 64 * 4);
        assert_eq!(io.mapped_rings, endpoint.ring_bytes(geometry, rings).unwrap() as u64);
        assert_eq!(set.rank_endpoints_io(4, geometry, &[endpoint], rings).unwrap(), SparkIoBytes::default());
        assert!(set.rank_endpoints_io(0, geometry, &[endpoint], SparkRings {
            max_frame_bytes: 64 * (6144 * 2 + 4) + 95, ..rings }).is_err());
    }

    #[test]
    fn endpoint_io_sums_rings_but_shares_owner_buffers() {
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let set = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 6,
            prefill_lanes: 3, ..Default::default() };
        let geometry = ExpertGeometry::MIMO_V26_PRO;
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8,
            slot_bytes: 8 << 20, alignment: 4096 };
        let main = SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Bf16Decode { rows: 80 }, partial_reply_bytes: None };
        let lane = SparkEndpoint { ring_depth: None, capacity: 1024, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None };
        let io = set.rank_endpoints_io(0, geometry, &[main, lane], rings).unwrap();
        assert_eq!(io.mapped_rings, (main.ring_bytes(geometry, rings).unwrap()
            + lane.ring_bytes(geometry, rings).unwrap()) as u64);
        let full_fp8 = set.rank_io(0, geometry, 4096, false, two_endpoints()).unwrap();
        assert_eq!(io.intake, full_fp8.intake);
        assert_eq!(io.host_exchange, full_fp8.host_exchange);
        assert_eq!(io.row_indices, full_fp8.row_indices);
        assert_eq!(io.endpoint_staging, (main.response_prefix_bytes().unwrap()
            + lane.response_prefix_bytes().unwrap()) as u64);
        assert_ne!(io.endpoint_staging, full_fp8.endpoint_staging);
        assert!(main.ring_bytes(geometry, rings).unwrap()
            < SparkEndpoint { ingress: SparkIngress::Bf16, ..main }.ring_bytes(geometry, rings).unwrap());
        assert!(set.rank_endpoints_io(0, geometry, &[], rings).is_err());
        assert!(set.rank_endpoints_io(0, geometry, &[SparkEndpoint {
            ingress: SparkIngress::Bf16Decode { rows: 4097 }, ..main }], rings).is_err());
        assert_eq!(set.rank_endpoints_io(6, geometry, &[], rings).unwrap(), SparkIoBytes::default());
    }

    fn two_endpoints() -> SparkRingGeometry {
        SparkRingGeometry { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20,
            alignment: 4096, endpoints: 2 }
    }

    #[test]
    fn empty_and_unselected_components_charge_zero() {
        let empty = SparkWorkingSet::default();
        assert!(empty.selected_ranks().is_empty());
        assert_eq!(empty.rank_io(0, ExpertGeometry::GLM5, 4096, true,
            two_endpoints()).unwrap(), SparkIoBytes::default());
        assert_eq!(empty.coordinator_staging(ExpertGeometry::GLM5, 4096, true).unwrap(), 0);
        let rows: Vec<_> = [WorkingSetComponent::Always, WorkingSetComponent::RtxExperts,
            WorkingSetComponent::SparkExperts].into_iter().map(|component|
            ComponentDemand { component, demand: Demand::new(0, Category::Workspace,
                "selected rows", 100, Basis::Formula), requests: Vec::new() }).collect();
        assert_eq!(empty.demands(&rows).map(|d| d.demand.bytes).sum::<u64>(), 100);
        let local = SparkWorkingSet { rtx_layers: vec![3], ..empty };
        assert_eq!(local.demands(&rows).map(|d| d.demand.bytes).sum::<u64>(), 200);
    }

    #[test]
    fn bf16_io_is_per_selected_rank_not_world_scaled_or_lane_replicated() {
        for geometry in [ExpertGeometry::DEEPSEEK_V41, ExpertGeometry::GLM5,
            ExpertGeometry::GLM5_FLASH, ExpertGeometry::QWEN4] {
            for ranks in [2, 3, 4, 6] {
                let set = SparkWorkingSet { spark_layers: vec![3], spark_ranks: ranks,
                    prefill_lanes: 2, ..SparkWorkingSet::default() };
                let io = set.rank_io(0, geometry, 4096, true, two_endpoints()).unwrap();
                assert_eq!(io.intake, 4096 * (geometry.hidden as u64 * 4 + geometry.topk as u64 * 8));
                assert_eq!(io.host_exchange, 4096 * (geometry.hidden as u64 * 2 + geometry.topk as u64 * 8));
                assert_eq!(io.mapped_rings, geometry.compact_ring_bytes(4096, 64 << 20,
                    8, 8 << 20, 4096, 2, true).unwrap() as u64);
                assert_eq!(set.rank_io(ranks - 1, geometry, 4096, true,
                    two_endpoints()).unwrap(), io);
                assert_eq!(set.rank_io(ranks, geometry, 4096, true,
                    two_endpoints()).unwrap(), SparkIoBytes::default());
                let mut serial = set.clone(); serial.prefill_lanes = 1;
                assert_eq!(set.coordinator_staging(geometry, 4096, true).unwrap(),
                    serial.coordinator_staging(geometry, 4096, true).unwrap() * 2);
            }
        }
    }

    #[test]
    fn selected_coordinator_staging_requires_nonzero_lanes() {
        let set = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
            ..SparkWorkingSet::default() };
        assert!(set.coordinator_staging(ExpertGeometry::GLM5, 4096, true).is_err());
        let unselected = SparkWorkingSet { spark_layers: vec![], ..set };
        assert_eq!(unselected.coordinator_staging(ExpertGeometry::GLM5, 4096, true).unwrap(), 0);
    }

    #[test]
    fn legacy_wire_and_bad_geometry_do_not_silently_become_bf16() {
        let set = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
            prefill_lanes: 1, ..SparkWorkingSet::default() };
        let g = ExpertGeometry::GLM5;
        let bf16 = set.rank_io(0, g, 4096, true, two_endpoints()).unwrap();
        let wire = set.rank_io(0, g, 4096, false, two_endpoints()).unwrap();
        assert_eq!(bf16.intake - wire.intake, 4096 * (6144 - 6144 / 32));
        assert!(bf16.mapped_rings > wire.mapped_rings);
        assert!(set.rank_io(0, g, 4096, true, SparkRingGeometry {
            max_frame_bytes: 1024, ..two_endpoints() }).is_err());
        assert!(set.rank_io(0, g, 4096, true, SparkRingGeometry {
            alignment: 0, ..two_endpoints() }).is_err());
    }
}
