//! Startup-only, coordinator-authoritative Spark weight selection.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use cuteafd_loader_placement::plan::fitq_decode::{Policy, RoutedPrograms};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::{BufRead, BufReader, Read, Write}, net::{SocketAddr, TcpStream},
    path::Path, sync::{atomic::{AtomicBool, AtomicUsize, Ordering}, mpsc, Arc, Mutex, OnceLock}, time::{Duration, Instant}};
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;

pub mod push;

const CONTROL_LIMIT: usize = 64 * 1024;
const VERSION: u32 = 12;
const PMUL1X_VERSION: u32 = 13;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pmul1xSource {
    codec: cuteafd_core::expert_geometry::Pmul1xCodec,
    width: cuteafd_core::expert_geometry::Pmul1xWidth,
    sha256: String,
    abi_version: u32,
    program_sha256: String,
}

/// Per-attempt bound on one rank's `Ready` before the coordinator re-handshakes on a fresh
/// connection. Healthy multi-Spark starts admit in about 23-47 s end to end, so 60 s never
/// re-handshakes a healthy start. A re-handshake is harmless anyway: earlier connections stay
/// open and a worker answers a repeated Start only once its load is installed
/// (`acknowledge_repeat`), with the same `worker_session_id`.
const READY_ATTEMPT: Duration = Duration::from_secs(60);
/// Fresh-connection handshakes after the first. The last attempt waits out the admission
/// timeout, so a slow (cold) load keeps its whole bound; three connections per rank at most.
const READY_RETRIES: usize = 2;
// Cancellation must wake a connector as well as connected readers/writers. A
// single kernel connect timeout would otherwise outlive the admission owner.
const CONNECT_PROBE: Duration = Duration::from_millis(200);

/// How long a worker waits for the first byte of a request on an accepted connection.
pub const REQUEST_WAIT: Duration = Duration::from_secs(30);
/// A connection that waited longer than this for the other Sparks is opened again before the
/// request is sent, because its worker may have stopped waiting.
const REOPEN_AFTER: Duration = Duration::from_secs(REQUEST_WAIT.as_secs() / 2);

fn check_version(actual: u64, expected: u32) -> Result<()> {
    ensure!(actual == u64::from(expected),
        "unsupported worker selection version {actual}; expected {expected}; rebuild coordinator and workers together");
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerIdentity {
    checkpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    manifest: Option<cuteafd_loader_placement::plan::checkpoint::identity::ManifestIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pmul1x: Option<Pmul1xSource>,
    geometry: [u32; 5],
    world: u32,
}

impl WorkerIdentity {
    pub fn pmul1x_sha256(&self) -> Option<&str> {
        self.pmul1x.as_ref().map(|source| source.sha256.as_str())
    }

    pub fn pmul1x_program_sha256(&self) -> Option<&str> {
        self.pmul1x.as_ref().map(|source| source.program_sha256.as_str())
    }

    fn version(&self) -> u32 {
        if self.pmul1x.is_some() { PMUL1X_VERSION } else { VERSION }
    }

    /// Paths may differ between hosts; the checkpoint's config and tensor index
    /// bytes, not a local pathname or a separately computed plan, identify it.
    pub fn from_snapshot(snapshot: &Path, geometry: cuteafd_core::ExpertGeometry,
        selected: crate::expert::SparkWorld) -> Result<Self> {
        Self::from_snapshot_manifest(snapshot, geometry, selected, None)
    }

    pub fn from_snapshot_manifest(snapshot: &Path, geometry: cuteafd_core::ExpertGeometry,
        selected: crate::expert::SparkWorld, manifest: Option<&str>) -> Result<Self> {
        Self::from_view(&cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_with_manifest(snapshot,
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original, manifest)?, geometry, selected, manifest)
    }

    pub fn from_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        geometry: cuteafd_core::ExpertGeometry, selected: crate::expert::SparkWorld,
        manifest: Option<&str>) -> Result<Self> {
        Self::from_view_programs(view, geometry, selected, manifest, None)
    }

    pub fn from_view_programs(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        geometry: cuteafd_core::ExpertGeometry, selected: crate::expert::SparkWorld,
        manifest: Option<&str>, programs: Option<&cuteafd_ffi::pmul1x::RolePrograms>) -> Result<Self> {
        let world = selected.topology().world_size();
        let identity = cuteafd_loader_placement::plan::checkpoint::identity::CheckpointIdentity::from_view(view, manifest)?;
        let pmul1x = match (identity.pmul1x_sha256, programs) {
            (Some(sha256), Some(programs)) if programs.role() == cuteafd_ffi::pmul1x::Role::Spark => {
                Some(Pmul1xSource {
                    codec: cuteafd_core::expert_geometry::Pmul1xCodec::Pmul1xF16,
                    width: cuteafd_core::expert_geometry::Pmul1xWidth::K1p5, sha256,
                    abi_version: cuteafd_core::expert_geometry::Pmul1xSlice::ABI_VERSION,
                    program_sha256: programs.seal().to_owned(),
                })
            }
            (None, None) => None,
            _ => anyhow::bail!("PMUL1x source requires matching qualified Spark role programs"),
        };
        Ok(Self { checkpoint: identity.fingerprint, manifest: identity.manifest, pmul1x,
            geometry: [geometry.hidden, geometry.experts, geometry.topk, geometry.intermediate, geometry.layers],
            world: u32::try_from(world)? })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerRange {
    pub first: u32,
    /// Exclusive absolute layer bound.
    pub end: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteEngramSelection {
    /// Packed `[weight|scale]` row width in bytes (`264` FP8 or `144` NVFP4).
    pub row_bytes: u32,
    /// When `true`, Spark workers receive a single contiguous SparkNest bulk host-arena push pass
    /// over the control stream (`Interleaved` directly or `PairedBlocks` + parallel in-place
    /// interleave).
    /// When `false`, each Spark reads its assigned Engram columns directly in parallel from its
    /// local/NFS checkpoint snapshot mount (`SparkLocalMount`).
    pub push_host_arena: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerSelection {
    version: u32,
    identity: WorkerIdentity,
    ranges: Vec<LayerRange>,
    model: Option<ModelAdmission>,
    push_weights: bool,
    /// Optional per-rank worker process session IDs (`0..world`) captured during
    /// pre-weight rendezvous. When present, each rank must prove its live worker
    /// process matches `expected_worker_sessions[rank]` before loading weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_worker_sessions: Option<Vec<u64>>,
    /// The FITQ 2.0 slot class every rank runs, where the coordinator chose among the installed ones. A rank without
    /// it refuses; absent, a rank runs the class its checkpoint needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fitq_slot_class: Option<SlotClass>,
    /// Optional Remote Engram Spark host-arena contract (Decision #163). Absent
    /// when Remote Engram is inactive (preserving exact wire bytes for all other launches).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    remote_engram: Option<RemoteEngramSelection>,
    /// Routed prefill of a FITQ checkpoint's Spark ranks, as the coordinator's plan resolved and
    /// priced it. The worker runs exactly this; it never resolves the mode from its own package.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fitq_prefill: Option<Policy>,
    /// Only INT8 changes the seal. Existing A16 selections keep their wire bytes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    fitq_int8_decode: bool,
}

/// The same immutable placement seal also fixes every persistent endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAdmission {
    pub endpoints: Vec<cuteafd_core::SparkEndpoint>,
    pub rings: cuteafd_core::SparkRings,
    /// Typed compute owners each rank allocates once: one decode execution per
    /// decode lane and the singleton prefill execution. They bound every
    /// request and every Spark workspace.
    pub executions: cuteafd_core::SparkExecutions,
}

pub use cuteafd_core::spark_executions::{DecodeExecution, ExecutionAdmissionError, ExecutionOwner,
    PrefillExecution, SparkExecutions, MAX_BUFFERED_PREFILL_UNITS};

/// The request's typed owner from its wire source kind and execution lane.
pub fn execution_owner(executions: &SparkExecutions, source: crate::ExpertV2SourceKind, lane: u32, rows: u32)
    -> std::result::Result<ExecutionOwner, ExecutionAdmissionError> {
    use crate::ExpertV2SourceKind::*;
    executions.owner(match source { Prefill | Benchmark => None, Decode | MtpVerify => Some(lane) }, rows)
}

impl ModelAdmission {
    /// Admit `clients` identical persistent endpoints (endpoint storage may
    /// span several units; requests are still bounded by the typed owners).
    pub fn for_clients(geometry: cuteafd_core::ExpertGeometry, endpoint: cuteafd_core::SparkEndpoint,
        rings: cuteafd_core::SparkRings, clients: usize, executions: SparkExecutions) -> Result<Self> {
        ensure!((1..=8).contains(&clients), "ModelAdmission requires 1..=8 persistent clients");
        let model = Self::new(vec![endpoint; clients], rings, executions)?;
        model.validate(geometry)?;
        model.require_clients(endpoint, clients)?;
        Ok(model)
    }

    pub fn new(endpoints: Vec<cuteafd_core::SparkEndpoint>, rings: cuteafd_core::SparkRings,
        executions: SparkExecutions) -> Result<Self> {
        executions.validate()?;
        Ok(Self { endpoints, rings, executions })
    }

    /// Largest live request any owner admits (the prefill ladder's maximum
    /// unit, or a wider decode owner). Endpoint intake may retain several units.
    pub fn capacity(&self) -> u32 { self.executions.capacity() }

    /// Largest compiled export any owner loads; scratch may exceed live rows.
    pub fn compiled_capacity(&self) -> u32 { self.executions.compiled_capacity() }

    /// Check the immutable worker contract before allocating or opening clients.
    pub fn require_clients(&self, endpoint: cuteafd_core::SparkEndpoint, clients: usize) -> Result<()> {
        ensure!((1..=8).contains(&clients), "ModelAdmission requires 1..=8 persistent clients");
        let admitted = self.endpoints.iter().filter(|spec|
            spec.capacity >= endpoint.capacity && spec.ingress == endpoint.ingress).count();
        ensure!(admitted >= clients,
            "ModelAdmission admits {admitted} matching endpoints for {clients} persistent clients ({endpoint:?})");
        Ok(())
    }

    pub fn validate(&self, geometry: cuteafd_core::ExpertGeometry) -> Result<()> {
        ensure!(!self.endpoints.is_empty() && self.endpoints.len() <= 8,
            "ModelAdmission requires 1..=8 endpoints");
        self.executions.validate()?;
        // Endpoint storage may retain every buffered prefill unit; requests are
        // still validated against their typed owner.
        let prefill = self.executions.prefill;
        let unit = prefill.unit_rows;
        let decode = self.executions.decode.iter().map(|lane| lane.capacity).max().unwrap_or(0);
        let intake_capacity = (unit * u32::from(prefill.buffered_units)).max(decode);
        let endpoint_capacity = self.endpoints.iter().map(|endpoint| endpoint.capacity).max().unwrap();
        ensure!((unit.max(decode)..=intake_capacity).contains(&endpoint_capacity),
            "ModelAdmission prefill unit {unit} x {} and decode {decode} rows require maximum endpoint capacity in {}..={intake_capacity}, got endpoint capacity {endpoint_capacity}",
            prefill.buffered_units, unit.max(decode));
        for (endpoint, spec) in self.endpoints.iter().enumerate() {
            ensure!(spec.capacity <= intake_capacity && spec.ring_bytes(geometry, self.rings).is_some(),
                "invalid ModelAdmission endpoint {endpoint} capacity/ingress/ring geometry");
        }
        self.ring_bytes(geometry)?;
        Ok(())
    }

    pub fn validate_pmul1x(&self) -> Result<()> {
        self.validate(cuteafd_core::ExpertGeometry::KIMI_K3)?;
        ensure!(self.endpoints.iter().all(|endpoint| endpoint.ingress == cuteafd_core::SparkIngress::Fp8K32
            && endpoint.partial_reply_bytes.is_none()),
            "Kimi PMUL1x-F16 Spark requires FP8 K32 ingress and compact BF16 token sums");
        ensure!(self.executions.decode.iter().all(|owner| owner.capacity <= 64 && owner.compiled_capacity == 64),
            "Kimi PMUL1x-F16 Spark decode requires a single 64-row program per lane");
        ensure!(self.executions.prefill.compiled_capacity == 4096,
            "Kimi PMUL1x-F16 Spark prefill requires the 4096-row program");
        Ok(())
    }

    pub fn ring_bytes(&self, geometry: cuteafd_core::ExpertGeometry) -> Result<usize> {
        self.endpoints.iter().try_fold(0usize, |total, endpoint| {
            total.checked_add(endpoint.ring_bytes(geometry, self.rings)
                .context("invalid ModelAdmission endpoint")?).context("ModelAdmission ring overflow")
        })
    }
}

impl WorkerSelection {
    pub fn new(identity: WorkerIdentity, layers: &[usize]) -> Result<Self> {
        ensure!(layers.windows(2).all(|pair| pair[0] < pair[1]), "worker layers must be sorted and unique");
        let mut ranges = Vec::<LayerRange>::new();
        for &layer in layers {
            let layer = u32::try_from(layer)?;
            if let Some(range) = ranges.last_mut().filter(|range| range.end == layer) { range.end = layer.checked_add(1).context("worker layer overflow")?; }
            else { ranges.push(LayerRange { first: layer, end: layer.checked_add(1).context("worker layer overflow")? }); }
        }
        let selection = Self {
            version: identity.version(),
            identity,
            ranges,
            model: None,
            push_weights: false,
            fitq_slot_class: None,
            expected_worker_sessions: None,
            remote_engram: None,
            fitq_prefill: None,
            fitq_int8_decode: false,
        };
        selection.validate()?;
        Ok(selection)
    }

    pub fn ranges(&self) -> &[LayerRange] { &self.ranges }
    /// Exact ordered absolute backbone IDs; ranges are only the compact wire encoding.
    pub fn layers(&self) -> Vec<usize> {
        self.ranges.iter().flat_map(|range| range.first as usize..range.end as usize).collect()
    }
    pub fn identity(&self) -> &WorkerIdentity { &self.identity }
    pub fn model(&self) -> Option<&ModelAdmission> { self.model.as_ref() }
    pub fn push_weights(&self) -> bool { self.push_weights }
    pub fn expected_worker_sessions(&self) -> Option<&[u64]> { self.expected_worker_sessions.as_deref() }
    pub fn remote_engram(&self) -> Option<RemoteEngramSelection> { self.remote_engram }
    pub fn fitq_prefill(&self) -> Option<cuteafd_loader_placement::plan::fitq_prefill::Policy> { self.fitq_prefill }
    pub fn fitq_programs(&self) -> Option<RoutedPrograms> {
        self.fitq_prefill.map(|prefill| RoutedPrograms {
            prefill, decode: if self.fitq_int8_decode { Policy::Int8 } else { Policy::Exact }, c6_decode: false,
        })
    }
    pub fn with_fitq_programs(mut self, programs: RoutedPrograms) -> Result<Self> {
        ensure!(!programs.c6_decode, "Spark selection cannot carry a C6 decode program");
        self.fitq_prefill = Some(programs.prefill);
        self.fitq_int8_decode = programs.decode == Policy::Int8;
        self.validate()?;
        Ok(self)
    }
    pub fn with_push_weights(mut self) -> Self { self.push_weights = true; self }
    pub fn with_fitq_prefill(mut self, resolved: cuteafd_loader_placement::plan::fitq_prefill::Policy) -> Self {
        self.fitq_prefill = Some(resolved);
        self
    }
    pub fn with_model(mut self, model: ModelAdmission) -> Result<Self> {
        self.model = Some(model);
        self.validate()?;
        Ok(self)
    }
    pub fn with_expected_worker_sessions(mut self, sessions: Vec<u64>) -> Result<Self> {
        self.expected_worker_sessions = Some(sessions);
        self.validate()?;
        Ok(self)
    }
    pub fn with_remote_engram(mut self, remote_engram: RemoteEngramSelection) -> Result<Self> {
        self.remote_engram = Some(remote_engram);
        self.validate()?;
        Ok(self)
    }
    pub fn fitq_slot_class(&self) -> Option<SlotClass> { self.fitq_slot_class }
    pub fn with_fitq_slot_class(mut self, class: SlotClass) -> Self { self.fitq_slot_class = Some(class); self }
    pub fn geometry(&self) -> cuteafd_core::ExpertGeometry {
        let [hidden, experts, topk, intermediate, layers] = self.identity.geometry;
        cuteafd_core::ExpertGeometry::from_wire_dims(hidden, experts, topk, intermediate, layers)
    }
    pub fn digest(&self) -> Result<String> { Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(self)?))) }

    fn validate(&self) -> Result<()> {
        check_version(u64::from(self.version), self.identity.version())?;
        if self.fitq_int8_decode {
            let model = self.model().context("Spark INT8 decode requires model admission")?;
            self.fitq_programs().context("Spark INT8 decode requires sealed prefill")?
                .check_spark_executions(&model.executions)?;
        }
        if let Some(source) = &self.identity.pmul1x {
            let g = cuteafd_core::ExpertGeometry::KIMI_K3;
            ensure!(source.abi_version == cuteafd_core::expert_geometry::Pmul1xSlice::ABI_VERSION
                && [&source.sha256, &source.program_sha256].iter().all(|s| s.len() == 64
                    && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
                && self.identity.geometry == [g.hidden, g.experts, g.topk, g.intermediate, g.layers]
                && self.ranges.iter().all(|range| range.first >= 1),
                "PMUL1x worker source or Kimi geometry mismatch");
        }
        if let Some(manifest) = &self.identity.manifest {
            ensure!(!manifest.name.is_empty() && manifest.name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
                && manifest.sha256.len() == 64 && manifest.sha256.bytes().all(|c| c.is_ascii_hexdigit()),
                "invalid worker manifest identity");
        }
        ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&(self.identity.world as usize)), "unsupported worker world");
        ensure!(self.identity.geometry.iter().all(|&value| value > 0), "invalid worker geometry");
        crate::expert::SparkWorld::canonical(self.identity.world as usize)?;
        ensure!(self.ranges.iter().all(|range| range.first < range.end && range.end <= self.identity.geometry[4]),
            "worker layer range is outside checkpoint");
        ensure!(self.ranges.windows(2).all(|pair| pair[0].end < pair[1].first),
            "worker ranges must be sorted, disjoint and coalesced");
        if let Some(model) = &self.model {
            if self.identity.pmul1x.is_some() { model.validate_pmul1x()?; }
            else { model.validate(self.geometry())?; }
        }
        if let Some(sessions) = &self.expected_worker_sessions {
            ensure!(
                sessions.len() == self.identity.world as usize,
                "expected worker session count ({}) differs from world ({})",
                sessions.len(),
                self.identity.world
            );
            ensure!(
                sessions.iter().all(|&id| id > 0),
                "expected worker session IDs must be nonzero"
            );
            ensure!(
                sessions.iter().collect::<std::collections::BTreeSet<_>>().len() == sessions.len(),
                "expected worker session IDs must be distinct across ranks"
            );
        }
        if let Some(engram) = self.remote_engram {
            let row_bytes = engram.row_bytes as usize;
            ensure!(
                cuteafd_core::remote_arena::is_supported_engram_row_bytes(row_bytes),
                "invalid Remote Engram row width {row_bytes} in worker selection"
            );
        }
        Ok(())
    }

    fn validate_handshake(&self) -> Result<()> {
        self.validate()?;
        ensure!(self.identity.pmul1x.is_none() || self.model.is_some(), "PMUL1x worker requires typed model admission");
        Ok(())
    }

    pub fn validate_for(&self, identity: &WorkerIdentity) -> Result<()> {
        self.validate_handshake()?;
        ensure!(&self.identity == identity,
            "worker checkpoint/geometry/topology/placement identity mismatch: coordinator={:?}; worker={identity:?}",
            self.identity);
        Ok(())
    }
}

/// One actually installed capacity specialization, including a hybrid's compact prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstalledExpertVariant {
    capacity: usize,
    group_rows: usize,
    compact_live_rows: usize,
    segments: Vec<ExpertGroupingSegment>,
    arithmetic_routes: Vec<ExpertArithmeticRoute>,
    contract: ExpertTrafficContract,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertTrafficContract { ExactGrouping, ConservativeRouteUpperBound }

impl ExpertTrafficContract {
    pub fn label(self) -> &'static str {
        match self { Self::ExactGrouping => "exact_grouping",
            Self::ConservativeRouteUpperBound => "conservative_route_upper_bound" }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertGroupingSegment { end_rows: usize, group_rows: usize }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpertArithmeticRoute { end_rows: usize, route_id: u32 }

impl InstalledExpertVariant {
    /// Unknown route metadata forces singleton execution; traffic groups are unrelated.
    pub fn packed_row_cap(&self) -> Option<usize> {
        if self.arithmetic_routes.is_empty() { return Some(0); }
        // A single route ends at this compiled program's capacity too. Packing
        // beyond it can select another program, even when its route id agrees.
        Some(self.arithmetic_routes[0].end_rows.min(self.capacity))
    }

    pub fn with_arithmetic_routes(mut self,
        mut query: impl FnMut(usize) -> Result<Option<(u32, usize)>>) -> Result<Self> {
        self.arithmetic_routes.clear();
        let mut rows = 1;
        while rows <= self.capacity {
            let Some((route_id, end_rows)) = query(rows)? else {
                self.arithmetic_routes.clear();
                return Ok(self);
            };
            ensure!((1..=3).contains(&route_id) && (rows..=self.capacity).contains(&end_rows),
                "invalid installed arithmetic route interval");
            self.arithmetic_routes.push(ExpertArithmeticRoute { route_id, end_rows });
            rows = end_rows + 1;
        }
        self.validate()?;
        Ok(self)
    }

    /// Read the loaded execution once at startup, never from a coordinator-side manifest.
    pub fn from_queries(capacity: usize, mut query: impl FnMut(usize) -> Result<usize>) -> Result<Self> {
        ensure!((1..=4096).contains(&capacity), "invalid installed expert variant capacity");
        let group_rows = query(0)?;
        ensure!(matches!(group_rows, 1 | 8 | 16 | 32 | 64 | 128), "invalid native installed expert group");
        let mut compact_live_rows = 0;
        let mut grouped = false;
        for rows in 1..=capacity {
            let group = query(rows)?;
            if group == group_rows { grouped = true; }
            else {
                ensure!(group == 1 && !grouped,
                    "installed expert grouping is not a compact prefix at rows {rows}");
                compact_live_rows = rows;
            }
        }
        let variant = Self { capacity, group_rows, compact_live_rows,
            segments: Vec::new(), arithmetic_routes: Vec::new(), contract: ExpertTrafficContract::ExactGrouping };
        variant.validate()?;
        Ok(variant)
    }

    /// Piecewise groups from the actual loaded FP8-family capacity/form.
    pub fn from_piecewise_queries(capacity: usize, contract: ExpertTrafficContract,
        mut query: impl FnMut(usize) -> Result<usize>) -> Result<Self> {
        ensure!((1..=4096).contains(&capacity), "invalid installed expert variant capacity");
        let group_rows = query(0)?;
        let mut segments = Vec::<ExpertGroupingSegment>::new();
        for rows in 1..=capacity {
            let group = query(rows)?;
            if let Some(last) = segments.last_mut().filter(|last| last.group_rows == group) {
                last.end_rows = rows;
            } else { segments.push(ExpertGroupingSegment { end_rows: rows, group_rows: group }); }
        }
        let variant = Self { capacity, group_rows, compact_live_rows: 0, segments, arithmetic_routes: Vec::new(), contract };
        variant.validate()?;
        Ok(variant)
    }

    fn validate(&self) -> Result<()> {
        ensure!((1..=4096).contains(&self.capacity)
            && (1..=4096).contains(&self.group_rows)
            && self.compact_live_rows <= self.capacity,
            "invalid installed expert capacity/group/compact cutoff");
        ensure!(self.group_rows != 1 || self.compact_live_rows == 0,
            "group-one expert variant cannot have a separate compact prefix");
        if !self.arithmetic_routes.is_empty() {
            ensure!(self.arithmetic_routes.len() <= 16
                && self.arithmetic_routes.iter().all(|s| (1..=3).contains(&s.route_id)
                    && (1..=self.capacity).contains(&s.end_rows))
                && self.arithmetic_routes.windows(2).all(|p| p[0].end_rows < p[1].end_rows)
                && self.arithmetic_routes.last().is_some_and(|s| s.end_rows == self.capacity),
                "invalid installed arithmetic routes");
        }
        if !self.segments.is_empty() {
            ensure!(self.compact_live_rows == 0 && self.segments.len() <= 16
                && self.segments.iter().all(|segment| segment.end_rows > 0
                    && segment.end_rows <= self.capacity && (1..=4096).contains(&segment.group_rows))
                && self.segments.windows(2).all(|pair| pair[0].end_rows < pair[1].end_rows
                    && pair[0].group_rows != pair[1].group_rows)
                && self.segments.last().is_some_and(|last| last.end_rows == self.capacity
                    && last.group_rows == self.group_rows), "invalid piecewise installed expert grouping");
        }
        if self.contract == ExpertTrafficContract::ConservativeRouteUpperBound {
            ensure!(self.group_rows == 1 && self.compact_live_rows == 0
                && self.segments.iter().all(|segment| segment.group_rows == 1),
                "conservative expert traffic bound must charge every routed occurrence");
        }
        Ok(())
    }

    fn group_rows(&self, rows: usize) -> usize {
        if rows > 0 && !self.segments.is_empty() {
            return self.segments.iter().find(|segment| rows <= segment.end_rows)
                .expect("validated segment covers installed capacity").group_rows;
        }
        if rows > 0 && rows <= self.compact_live_rows { 1 } else { self.group_rows }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertGroupingSelector {
    Native { exports: cuteafd_core::spark_executions::ExpertExportCapacities },
    Exl3Nearest,
    Exl3GlmFlashK64,
    /// Ling class banks: the listed compiled EXL3 exports, the smallest covering one per live row count.
    Exl3Banks { capacities: Vec<u32> },
    Fp8Nearest,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("installed expert weight_read_bytes missing for rank {rank}, selector {selector:?}, checkpoint {checkpoint}, manifest {manifest:?}; EXL3 pricing requires its checkpoint manifest")]
pub struct MissingWeightReadBytes {
    pub rank: usize,
    pub selector: ExpertGroupingSelector,
    pub checkpoint: String,
    pub manifest: Option<String>,
}

/// The exact loaded worker, its resident layers and its immutable launch selector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstalledExpertGrouping {
    loaded: WorkerSelection,
    rank: usize,
    capacity: usize,
    selector: ExpertGroupingSelector,
    variants: Vec<InstalledExpertVariant>,
    bf16_variants: Option<Vec<InstalledExpertVariant>>,
    /// Checkpoint weight and scale read extent per expert for this loaded rank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    weight_read_bytes: Option<usize>,
}

impl InstalledExpertGrouping {
    pub fn new(loaded: WorkerSelection, rank: usize, capacity: usize,
        selector: ExpertGroupingSelector, mut variants: Vec<InstalledExpertVariant>) -> Result<Self> {
        variants.sort_by_key(|variant| variant.capacity);
        let report = Self { loaded, rank, capacity, selector, variants, bf16_variants: None, weight_read_bytes: None };
        report.validate()?;
        Ok(report)
    }

    pub fn with_bf16_variants(mut self, mut variants: Vec<InstalledExpertVariant>) -> Result<Self> {
        ensure!(self.selector == ExpertGroupingSelector::Fp8Nearest, "BF16 sibling requires FP8 selector");
        variants.sort_by_key(|variant| variant.capacity);
        self.bf16_variants = Some(variants);
        self.validate()?;
        Ok(self)
    }

    pub fn with_weight_read_bytes(mut self, bytes: usize) -> Result<Self> {
        self.weight_read_bytes = Some(bytes);
        self.validate()?;
        Ok(self)
    }

    pub fn weight_read_bytes(&self) -> Result<usize> {
        self.weight_read_bytes.ok_or_else(|| MissingWeightReadBytes {
            rank: self.rank, selector: self.selector.clone(), checkpoint: self.loaded.identity.checkpoint.clone(),
            manifest: self.loaded.identity.manifest.as_ref().map(|manifest| manifest.name.clone()),
        }.into())
    }

    pub fn layers(&self) -> &[LayerRange] { self.loaded.ranges() }

    /// The input form actually used for prefill, not its decode sibling.
    pub fn packed_row_cap(&self, bf16: bool) -> usize {
        let variants = if bf16 { self.bf16_variants.as_ref().unwrap_or(&self.variants) }
            else { &self.variants };
        variants.iter().filter_map(InstalledExpertVariant::packed_row_cap)
            .min().unwrap_or(self.capacity).min(self.capacity)
    }

    pub fn traffic_contract(&self) -> ExpertTrafficContract {
        if self.variants.iter().chain(self.bf16_variants.iter().flatten())
            .any(|variant| variant.contract == ExpertTrafficContract::ConservativeRouteUpperBound) {
            ExpertTrafficContract::ConservativeRouteUpperBound
        } else { ExpertTrafficContract::ExactGrouping }
    }

    fn validate(&self) -> Result<()> {
        self.loaded.validate()?;
        ensure!(self.weight_read_bytes.is_none_or(|bytes| bytes > 0)
            && (self.selector == ExpertGroupingSelector::Fp8Nearest || self.weight_read_bytes.is_none()),
            "invalid installed FP8 expert read-byte descriptor");
        ensure!(self.rank < self.loaded.identity.world as usize && !self.loaded.ranges.is_empty(),
            "invalid installed expert rank/resident layers");
        ensure!((1..=4096).contains(&self.capacity) && (1..=cuteafd_core::EXL3_CAPACITIES.len()).contains(&self.variants.len()),
            "invalid installed expert report capacity/variant count");
        if let Some(model) = self.loaded.model() {
            ensure!(self.capacity == model.capacity() as usize,
                "installed expert live capacity differs from ModelAdmission");
        }
        for variant in &self.variants { variant.validate()?; }
        if self.selector != ExpertGroupingSelector::Fp8Nearest {
            ensure!(self.variants.iter().all(|variant| variant.segments.is_empty()
                && variant.contract == ExpertTrafficContract::ExactGrouping
                && matches!(variant.group_rows, 1 | 8 | 16 | 32 | 64 | 128)),
                "non-FP8 installed grouping must retain its native group contract");
        }
        ensure!(self.variants.windows(2).all(|pair| pair[0].capacity < pair[1].capacity),
            "installed expert capacities must be distinct and ascending");
        let capacities: Vec<_> = self.variants.iter().map(|variant| variant.capacity).collect();
        if self.loaded.fitq_int8_decode {
            ensure!(self.selector == ExpertGroupingSelector::Exl3Nearest,
                "Spark INT8 decode requires nearest EXL3 grouping");
        }
        let expected = match &self.selector {
            ExpertGroupingSelector::Native { exports } => {
                exports.validate().map_err(anyhow::Error::msg)?;
                let main = *capacities.last().context("native main capacity missing")?;
                ensure!(main >= self.capacity
                    && capacities.iter().all(|&c| exports.capacities.contains(&(c as u32))),
                    "native report must name manifest-declared executions covering its live capacity");
                if let Some(model) = self.loaded.model() {
                    ensure!(main == model.compiled_capacity() as usize,
                        "installed native main capacity differs from ModelAdmission compiled capacity");
                }
                let grouped = exports.grouped_decode(main as u32).map_err(anyhow::Error::msg)?;
                let mut expected = vec![1, grouped as usize, main];
                expected.sort_unstable();
                expected.dedup();
                expected
            }
            ExpertGroupingSelector::Fp8Nearest => {
                ensure!(capacities.last().is_some_and(|&last| last >= self.capacity),
                    "FP8 report must cover its admitted capacity with installed programs");
                capacities.clone()
            }
            ExpertGroupingSelector::Exl3Nearest | ExpertGroupingSelector::Exl3GlmFlashK64 => {
                let policy = if self.selector == ExpertGroupingSelector::Exl3Nearest {
                    cuteafd_core::Exl3RowPolicy::Nearest
                } else { cuteafd_core::Exl3RowPolicy::GlmFlashK64 };
                let programs = self.loaded.fitq_programs().unwrap_or_else(|| Policy::Exact.into());
                programs.capacities(policy, self.capacity)?.into_iter().map(|c| c as usize).collect()
            }
            ExpertGroupingSelector::Exl3Banks { capacities } => {
                let widest = *capacities.last().context("EXL3 class banks list no exports")?;
                ensure!(capacities.iter().all(|rows| cuteafd_core::EXL3_CAPACITIES.contains(rows))
                    && widest as usize >= self.capacity,
                    "EXL3 class bank exports {capacities:?} do not cover live capacity {}", self.capacity);
                if let Some(model) = self.loaded.model() {
                    // A wide owner also runs the decode owners' program, which groups routes differently.
                    let admitted = model.executions.owners().map(|owner| owner.compiled)
                        .collect::<std::collections::BTreeSet<_>>();
                    ensure!(capacities.iter().copied().eq(admitted.iter().copied()),
                        "installed EXL3 class bank exports {capacities:?} differ from the admitted {admitted:?}");
                }
                capacities.iter().map(|&rows| rows as usize).collect()
            }
        };
        ensure!(capacities == expected, "installed expert capacities disagree with launch selector");
        if let Some(variants) = &self.bf16_variants {
            ensure!(self.selector == ExpertGroupingSelector::Fp8Nearest && (1..=6).contains(&variants.len())
                && variants.windows(2).all(|pair| pair[0].capacity < pair[1].capacity)
                && variants.last().is_some_and(|last| last.capacity >= self.capacity),
                "invalid installed BF16 sibling capacities");
            for variant in variants { variant.validate()?; }
        }
        Ok(())
    }

    /// Zero is the main compiled tile; positive rows follow the installed selector.
    pub fn group_rows(&self, rows: usize) -> Result<usize> {
        self.group_rows_for_input(rows, false)
    }

    /// Select the same loaded BF16 sibling as the worker request adapter.
    pub fn group_rows_for_input(&self, rows: usize, bf16: bool) -> Result<usize> {
        let variants = if bf16 { self.bf16_variants.as_ref().unwrap_or(&self.variants) }
            else { &self.variants };
        ensure!(rows <= self.capacity, "expert rows {rows} exceed installed capacity {}", self.capacity);
        let required = if self.selector == ExpertGroupingSelector::Exl3GlmFlashK64 {
            cuteafd_core::Exl3RowPolicy::GlmFlashK64.required_capacity(rows)
        } else { rows };
        let variant = if rows == 0 { variants.last() } else {
            variants.iter().find(|variant| variant.capacity >= required)
        }.context("missing installed expert grouping capacity")?;
        Ok(variant.group_rows(rows))
    }

    pub fn validate_for(&self, identity: &WorkerIdentity, rank: usize, rows: usize,
        mut layers: std::ops::Range<usize>) -> Result<()> {
        self.validate()?;
        self.loaded.validate_for(identity)?;
        ensure!(self.rank == rank, "installed expert grouping rank mismatch");
        ensure!(rows <= self.capacity, "installed expert grouping does not cover verifier rows {rows}");
        ensure!(layers.all(|layer| self.loaded.ranges.iter()
            .any(|range| (range.first as usize..range.end as usize).contains(&layer))),
            "installed expert grouping does not cover admitted remote layers");
        Ok(())
    }

    pub(crate) fn validate_connection(&self, rank: usize, world: usize) -> Result<()> {
        self.validate()?;
        let geometry = cuteafd_core::expert_geometry();
        ensure!(self.rank == rank && self.loaded.identity.world as usize == world
            && self.loaded.identity.geometry == [geometry.hidden, geometry.experts, geometry.topk,
                geometry.intermediate, geometry.layers],
            "installed expert grouping connection rank/world/geometry mismatch");
        Ok(())
    }

    /// Mixed packages for any shared layer fail before the coordinator becomes ready.
    pub fn validate_ranks(reports: &[Self]) -> Result<()> {
        ensure!(!reports.is_empty(), "no installed expert grouping reports");
        for (rank, report) in reports.iter().enumerate() {
            report.validate()?;
            ensure!(report.rank == rank && report.loaded.identity.world as usize == reports.len()
                && report.loaded.identity == reports[0].loaded.identity,
                "installed expert grouping identity/rank/world mismatch");
            for previous in &reports[..rank] {
                let overlap = report.layers().iter().any(|a| previous.layers().iter()
                    .any(|b| a.first < b.end && b.first < a.end));
                ensure!(!overlap || (report.capacity == previous.capacity
                    && report.selector == previous.selector && report.variants == previous.variants
                    && report.bf16_variants == previous.bf16_variants
                    && report.weight_read_bytes.is_some() == previous.weight_read_bytes.is_some()),
                    "installed expert grouping differs across ranks {} and {rank} for the same layer (mixed packages)",
                    previous.rank);
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Start { message: String, rank: usize, selection: WorkerSelection, digest: String, admission_timeout_ms: u64 }
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ready {
    message: String,
    rank: usize,
    selection: WorkerSelection,
    digest: String,
    admission: Option<cuteafd_core::ModelAdmissionResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    worker_session_id: Option<u64>,
}

/// Generate a unique nonzero per-worker-process session identifier without
/// external RNG crates, mixing OS randomness (`/dev/urandom`), PID, wall clock,
/// and a monotonic process-local counter via SHA-256.
pub fn generate_worker_session_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let mut hasher = Sha256::new();
    let mut urandom = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(&mut urandom);
    }
    hasher.update(urandom);
    hasher.update(std::process::id().to_le_bytes());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    hasher.update(nanos.to_le_bytes());
    hasher.update(COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let digest = hasher.finalize();
    let id = u64::from_le_bytes(digest[..8].try_into().expect("sha256 prefix"));
    if id == 0 { 1 } else { id }
}

fn write(stream: &mut TcpStream, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *stream, value)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    Ok(())
}

#[derive(Debug, thiserror::Error)]
#[error("worker selection rejected: {reason}")]
pub struct WorkerSelectionRejected {
    pub reason: String,
}

/// Sentinel returned by [`receive_worker_selection_with_preweight`] after answering
/// a coordinator pre-weight memory probe so the worker remains in its bootstrap
/// accept loop until `worker_selection_start` arrives.
#[derive(Debug, thiserror::Error)]
#[error("pre-weight memory probe handled")]
pub struct PreweightProbeOnly;

/// The connection was closed or stayed silent without a request, as when a start
/// ends because another Spark can't be reached. The worker keeps accepting.
#[derive(Debug, thiserror::Error)]
#[error("connection without a request")]
pub struct NoRequest;

/// Exact worker memory lifecycle boundary at which a [`PreweightMemorySample`] was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreweightSamplePhase {
    /// Captured after primary CUDA context bind, before any media encoders and before expert weights.
    PreMediaPreweight,
    /// Captured after retained media encoders started, before expert modules and weights.
    PostMediaPreweight,
}

/// Live pre-weight memory sample reported by a Spark worker on its bootstrap
/// listener before any expert weights or worker selection load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreweightMemorySample {
    pub rank: usize,
    pub world: usize,
    /// Per-worker-process session identifier bound into the subsequent `WorkerSelection`.
    pub session_id: u64,
    /// Concrete CUDA device ordinal on the worker host.
    pub device_id: i32,
    /// Reported CUDA device name (non-empty).
    pub device_name: String,
    /// Normalized SM architecture string (e.g. `"sm_121"`).
    pub arch: String,
    pub sm_major: u32,
    pub sm_minor: u32,
    /// Exact sample boundary relative to retained media encoder owners.
    pub phase: PreweightSamplePhase,
    pub physical_bytes: u64,
    /// Live allocatable free bytes at probe time (`pre-media` when `PreMediaPreweight`,
    /// `post-media` when `PostMediaPreweight`).
    pub free_bytes: u64,
    /// Genuine pre-media allocatable free bytes captured after primary CUDA context bind
    /// and before `start_encoders(...)`. Required (`Some`) when `phase == PostMediaPreweight`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_media_free_bytes: Option<u64>,
    /// Exact media reservation bytes returned by `start_encoders(...)` (0 when no media loaded).
    #[serde(default)]
    pub media_reserved_bytes: u64,
    pub source: String,
}

impl PreweightMemorySample {
    pub fn validate(&self, expected_rank: usize, expected_world: usize) -> Result<()> {
        ensure!(
            self.rank == expected_rank && self.world == expected_world,
            "Spark pre-weight sample rank/world mismatch: got {}/{}, expected {expected_rank}/{expected_world}",
            self.rank,
            self.world
        );
        ensure!(
            self.session_id > 0,
            "Spark rank {} pre-weight sample missing nonzero worker session_id",
            self.rank
        );
        ensure!(
            self.device_id >= 0,
            "Spark rank {} pre-weight sample invalid device_id ({})",
            self.rank,
            self.device_id
        );
        ensure!(
            !self.device_name.trim().is_empty(),
            "Spark rank {} pre-weight sample missing device_name",
            self.rank
        );
        ensure!(self.sm_major > 0, "Spark rank {} pre-weight sample missing compute capability", self.rank);
        let expected_arch = format!("sm_{}{}", self.sm_major, self.sm_minor);
        ensure!(
            self.arch == expected_arch,
            "Spark rank {} pre-weight sample arch {:?} disagrees with compute capability {}",
            self.rank,
            self.arch,
            expected_arch
        );
        ensure!(
            self.physical_bytes > 0
                && self.free_bytes > 0
                && self.free_bytes < self.physical_bytes,
            "Spark rank {} pre-weight memory sample invalid (free {} / physical {})",
            self.rank,
            self.free_bytes,
            self.physical_bytes
        );
        match self.phase {
            PreweightSamplePhase::PreMediaPreweight => {
                ensure!(
                    self.media_reserved_bytes == 0,
                    "Spark rank {} PreMediaPreweight sample reported nonzero media_reserved_bytes ({})",
                    self.rank,
                    self.media_reserved_bytes
                );
                ensure!(
                    self.pre_media_free_bytes.is_none_or(|pre| pre == self.free_bytes),
                    "Spark rank {} PreMediaPreweight pre_media_free_bytes ({:?}) disagrees with free_bytes ({})",
                    self.rank,
                    self.pre_media_free_bytes,
                    self.free_bytes
                );
            }
            PreweightSamplePhase::PostMediaPreweight => {
                ensure!(
                    self.media_reserved_bytes > 0,
                    "Spark rank {} PostMediaPreweight sample missing nonzero media_reserved_bytes",
                    self.rank
                );
                let pre = self.pre_media_free_bytes.with_context(|| {
                    format!(
                        "Spark rank {} PostMediaPreweight sample missing genuine pre_media_free_bytes",
                        self.rank
                    )
                })?;
                ensure!(
                    pre > 0 && pre < self.physical_bytes,
                    "Spark rank {} PostMediaPreweight pre_media_free_bytes ({pre}) out of physical bounds ({})",
                    self.rank,
                    self.physical_bytes
                );
            }
        }
        ensure!(!self.source.trim().is_empty(), "Spark rank {} pre-weight sample missing provenance source", self.rank);
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreweightRequest {
    message: String,
    rank: usize,
    world: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreweightResponse {
    message: String,
    sample: PreweightMemorySample,
}

/// Read one bounded control message without consuming the following bootstrap.
fn read<T: serde::de::DeserializeOwned>(stream: &TcpStream) -> Result<T> {
    parse_control(&read_control_line(stream, None)?)
}

/// Counts every byte a control read takes off the socket, for a rank-labelled timeout.
struct Counted<'a> { stream: TcpStream, received: &'a AtomicUsize }
impl Read for Counted<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let bytes = self.stream.read(buf)?;
        self.received.fetch_add(bytes, Ordering::Relaxed);
        Ok(bytes)
    }
}

fn read_control_line(stream: &TcpStream, received: Option<&AtomicUsize>) -> Result<Vec<u8>> {
    let unused = AtomicUsize::new(0);
    let counted = Counted { stream: stream.try_clone()?, received: received.unwrap_or(&unused) };
    let mut reader = BufReader::with_capacity(1, counted);
    let mut line = Vec::new();
    let bytes = reader.by_ref().take((CONTROL_LIMIT + 1) as u64).read_until(b'\n', &mut line)?;
    ensure!(bytes <= CONTROL_LIMIT, "invalid worker selection control frame");
    if line.last() != Some(&b'\n') {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof,
            "invalid worker selection control frame: incomplete reply").into());
    }
    Ok(line)
}

fn parse_control<T: serde::de::DeserializeOwned>(line: &[u8]) -> Result<T> {
    let value: serde_json::Value = serde_json::from_slice(line)?;
    if value["message"] == "protocol_v2_bootstrap_error" {
        return Err(WorkerSelectionRejected { reason: value["error"].as_str()
            .context("worker rejection lacks a reason")?.to_owned() }.into());
    }
    if matches!(value["message"].as_str(), Some("worker_selection_start" | "worker_selection_ready")) {
        let expected = if value["selection"]["identity"].get("pmul1x").is_some() { PMUL1X_VERSION } else { VERSION };
        check_version(value["selection"]["version"].as_u64().context("missing worker selection version")?, expected)?;
    }
    Ok(serde_json::from_value(value)?)
}

pub fn receive_worker_selection(stream: &TcpStream, rank: usize, timeout: Duration) -> Result<WorkerSelection> {
    receive_worker_selection_with_preweight(
        stream,
        rank,
        0,
        None,
        timeout,
        None::<fn() -> Result<PreweightMemorySample>>,
    )
}

/// Receive one worker bootstrap control frame, servicing non-destructive fabric
/// traffic and pre-weight memory probes without leaving the worker's accept loop.
///
/// When `worker_session_id` is `Some(local)` and a `WorkerSelection` binds
/// `expected_worker_sessions`, the worker fails closed if `expected[rank] != local`
/// (rejecting restarted or swapped workers between preweight probe and load).
pub fn receive_worker_selection_with_preweight<F>(
    stream: &TcpStream,
    rank: usize,
    world: usize,
    worker_session_id: Option<u64>,
    timeout: Duration,
    mut sample_preweight: Option<F>,
) -> Result<WorkerSelection>
where
    F: FnMut() -> Result<PreweightMemorySample>,
{
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    match stream.peek(&mut [0]) {
        Ok(0) => return Err(NoRequest.into()),
        Err(error) if matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            | std::io::ErrorKind::ConnectionReset) => return Err(NoRequest.into()),
        _ => {}
    }
    let value: serde_json::Value = match read(stream) {
        Ok(value) => value,
        Err(error) => {
            let _ = reject_worker_selection(&mut stream.try_clone()?, &error);
            return Err(error);
        }
    };
    if value["message"] == "fabric_traffic" {
            crate::traffic::control_phase(&value);
        write(&mut stream.try_clone()?, &serde_json::json!({"message": "fabric_traffic", "sample": crate::traffic::local()}))?;
        return Err(crate::traffic::TrafficProbeOnly.into());
    }
    if value["message"] == "spark_preweight_sample" {
        let reply = (|| -> Result<PreweightResponse> {
            let request: PreweightRequest = serde_json::from_value(value)?;
            ensure!(request.message == "spark_preweight_sample", "invalid Spark pre-weight sample message");
            ensure!(
                world > 0 && request.rank == rank && request.world == world,
                "Spark pre-weight probe rank/world mismatch: got {}/{}, expected {rank}/{world}",
                request.rank,
                request.world
            );
            let sampler = sample_preweight
                .as_mut()
                .context("Spark worker does not support pre-weight memory rendezvous")?;
            let sample = sampler()?;
            sample.validate(rank, world)?;
            if let Some(local_session) = worker_session_id {
                ensure!(
                    sample.session_id == local_session,
                    "Spark rank {rank} pre-weight sample session_id ({:#018x}) disagrees with worker session ({local_session:#018x})",
                    sample.session_id
                );
            }
            Ok(PreweightResponse { message: "spark_preweight_sample".into(), sample })
        })();
        match reply {
            Ok(response) => {
                write(&mut stream.try_clone()?, &response)?;
            }
            Err(error) => {
                let _ = reject_worker_selection(&mut stream.try_clone()?, &error);
            }
        }
        return Err(PreweightProbeOnly.into());
    }
    let parsed = (|| -> Result<(WorkerSelection, Duration)> {
        let start: Start = serde_json::from_value(value)?;
        ensure!(start.message == "worker_selection_start", "worker requires coordinator placement handshake");
        ensure!(start.rank == rank && rank < start.selection.identity.world as usize, "worker selection rank mismatch");
        start.selection.validate_handshake()?;
        ensure!(start.digest == start.selection.digest()?, "worker selection digest mismatch");
        if let Some(expected_sessions) = start.selection.expected_worker_sessions() {
            let expected = *expected_sessions
                .get(rank)
                .context("expected worker session missing for rank")?;
            let actual = worker_session_id.context(
                "coordinator bound worker selection to a pre-weight session_id, but worker lacks a session identity",
            )?;
            ensure!(
                actual == expected,
                "worker session_id mismatch for rank {rank}: coordinator probed {expected:#018x}, live worker is {actual:#018x} (restarted or swapped worker)"
            );
        }
        let admission_timeout = Duration::from_millis(start.admission_timeout_ms);
        ensure!(!admission_timeout.is_zero()
            && std::time::Instant::now().checked_add(admission_timeout).is_some(),
            "invalid coordinator admission timeout");
        Ok((start.selection, admission_timeout))
    })();
    let (selection, admission_timeout) = match parsed {
        Ok(ok) => ok,
        Err(error) => {
            let _ = reject_worker_selection(&mut stream.try_clone()?, &error);
            return Err(error);
        }
    };
    // Selection parsing is short; checkpoint planning/loading has the explicit
    // coordinator bound, not the inherited bootstrap read timeout.
    stream.set_read_timeout(Some(admission_timeout))?;
    stream.set_write_timeout(Some(admission_timeout))?;
    Ok(selection)
}

pub fn acknowledge_model_admission(stream: &mut TcpStream, rank: usize, selection: &WorkerSelection,
    admission: Option<&cuteafd_core::ModelAdmissionResponse>) -> Result<()> {
    acknowledge_model_admission_with_session(stream, rank, selection, admission, None)
}

pub fn acknowledge_model_admission_with_session(
    stream: &mut TcpStream,
    rank: usize,
    selection: &WorkerSelection,
    admission: Option<&cuteafd_core::ModelAdmissionResponse>,
    worker_session_id: Option<u64>,
) -> Result<()> {
    validate_admission_response(selection, rank, admission)?;
    if let Some(session_id) = worker_session_id {
        ensure!(session_id > 0, "worker_selection_ready session_id must be nonzero");
        if let Some(expected_sessions) = selection.expected_worker_sessions() {
            let expected = *expected_sessions
                .get(rank)
                .context("expected worker session missing for rank")?;
            ensure!(
                session_id == expected,
                "worker_selection_ready session_id ({session_id:#018x}) differs from bound session ({expected:#018x})"
            );
        }
    } else if selection.expected_worker_sessions().is_some() {
        anyhow::bail!(
            "worker_selection_ready requires worker_session_id when selection binds expected_worker_sessions"
        );
    }
    write(stream, &Ready {
        message: "worker_selection_ready".into(),
        rank,
        selection: selection.clone(),
        digest: selection.digest()?,
        admission: admission.cloned(),
        worker_session_id,
    })
}

fn validate_admission_response(selection: &WorkerSelection, rank: usize,
    report: Option<&cuteafd_core::ModelAdmissionResponse>) -> Result<()> {
    match (selection.model(), report) {
        (Some(model), Some(report)) => {
            ensure!(report.rank as usize == rank, "ModelAdmissionResponse rank mismatch for rank {rank}");
            ensure!(report.mapped_ring_bytes == if selection.ranges().is_empty() { 0 }
                else { model.ring_bytes(selection.geometry())? as u64 },
                "ModelAdmissionResponse ring bytes differ for rank {rank}");
            let layers = selection.ranges().iter().flat_map(|range| range.first..range.end).collect::<Vec<_>>();
            ensure!(report.slices.iter().map(|slice| slice.layer()).eq(layers),
                "ModelAdmissionResponse slice layers differ for rank {rank}");
            for slice in &report.slices {
                match (slice, &selection.identity.pmul1x) {
                    (cuteafd_core::RoutedSparkSlice::Pmul1x(slice), Some(source)) => {
                        slice.validate_for_rank(&source.sha256, &source.program_sha256, slice.layer as usize, selection.identity.world as usize, rank)?;
                    }
                    (cuteafd_core::RoutedSparkSlice::Legacy(slice), None) => {
                        ensure!(slice.width > 0 && slice.stored_width >= slice.width
                            && slice.first.checked_add(slice.width).is_some_and(|end| end <= selection.geometry().intermediate)
                            && slice.tiers.len() == slice.projection_counts.len(),
                            "ModelAdmissionResponse malformed slice geometry for rank {rank}");
                    }
                    _ => anyhow::bail!("ModelAdmissionResponse slice codec differs from selected checkpoint"),
                }
            }
            if selection.remote_engram().is_some() {
                match &report.remote_engram {
                    cuteafd_core::RemoteEngramAdmissionOutcome::Accepted => {}
                    cuteafd_core::RemoteEngramAdmissionOutcome::Declined { reason } => {
                        ensure!(
                            !reason.trim().is_empty(),
                            "ModelAdmissionResponse declined Remote Engram without a reason for rank {rank}"
                        );
                    }
                    cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested => {
                        anyhow::bail!(
                            "ModelAdmissionResponse reported NotRequested for admitted Remote Engram selection on rank {rank}"
                        );
                    }
                }
            } else {
                ensure!(
                    report.remote_engram == cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
                    "ModelAdmissionResponse reported unexpected Remote Engram outcome {:?} on rank {rank}",
                    report.remote_engram
                );
            }
            Ok(())
        }
        (None, None) => Ok(()),
        _ => anyhow::bail!("ModelAdmissionResponse presence differs for rank {rank}"),
    }
}

/// The coordinator closed its admission connection, or its host reset it, before it read Ready.
/// A type of its own, so that no other failed read or write is taken for it.
#[derive(Debug, thiserror::Error)]
#[error("coordinator disconnected before Ready ({0})")]
pub struct CoordinatorGone(String);

/// Refuse once the coordinator has closed its connection or its host has reset it:
/// then nobody waits for this rank's Ready. Reads nothing and never blocks; a silent
/// connection counts as open, because a coordinator says nothing while it loads.
pub fn check_coordinator(stream: &TcpStream) -> Result<()> {
    use rustix::net::{recv, RecvFlags};
    loop {
        match recv(stream, &mut [0u8][..], RecvFlags::PEEK | RecvFlags::DONTWAIT) {
            Ok((_, 0)) => return Err(CoordinatorGone("connection closed".into()).into()),
            Ok(_) | Err(rustix::io::Errno::AGAIN) => return Ok(()),
            Err(rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(CoordinatorGone(std::io::Error::from(error).to_string()).into()),
        }
    }
}

/// Whether an error of an operation on an admission connection only says that the peer closed or
/// reset it. Not for a load's errors, whose reads can fail in the same way.
pub fn is_disconnect(error: &anyhow::Error) -> bool {
    let closed = |kind| matches!(kind, std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset);
    error.is::<CoordinatorGone>() || error.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|io| closed(io.kind()))
            || cause.downcast_ref::<serde_json::Error>().and_then(|json| json.io_error_kind()).is_some_and(closed)
    })
}

pub fn reject_worker_selection(stream: &mut TcpStream, error: &anyhow::Error) -> Result<()> {
    write(stream, &serde_json::json!({"message": "protocol_v2_bootstrap_error", "error": format!("{error:#}")}))
}

/// Probe every Spark worker's bootstrap listener concurrently for a live pre-weight
/// (`Phase::Load`) allocatable memory sample before coordinator admission. Fails
/// closed if any rank is unreachable, rejects, or reports an invalid/mismatched sample.
pub fn probe_preweight_memory(peers: &[SocketAddr], timeout: Duration) -> Result<Vec<PreweightMemorySample>> {
    ensure!(!peers.is_empty(), "pre-weight Spark rendezvous requires at least one peer");
    ensure!(!timeout.is_zero(), "pre-weight Spark rendezvous timeout must be positive");
    ensure!(
        peers.iter().collect::<std::collections::BTreeSet<_>>().len() == peers.len(),
        "duplicate Spark worker peer in pre-weight rendezvous"
    );
    let world = peers.len();
    let deadline = std::time::Instant::now()
        .checked_add(timeout)
        .context("pre-weight Spark rendezvous timeout overflow")?;
    std::thread::scope(|scope| -> Result<Vec<PreweightMemorySample>> {
        let jobs = peers.iter().enumerate().map(|(rank, &peer)| {
            scope.spawn(move || -> Result<PreweightMemorySample> {
                let mut stream = loop {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    ensure!(!remaining.is_zero(), "Spark rank {rank} ({peer}) pre-weight rendezvous timed out");
                    match TcpStream::connect_timeout(&peer, remaining.min(Duration::from_secs(5))) {
                        Ok(stream) => break stream,
                        Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                            let sleep = Duration::from_millis(50).min(deadline.saturating_duration_since(std::time::Instant::now()));
                            if sleep.is_zero() {
                                return Err(anyhow::Error::from(error))
                                    .with_context(|| format!("Spark rank {rank} ({peer}) pre-weight rendezvous refused"));
                            }
                            std::thread::sleep(sleep);
                        }
                        Err(error) => {
                            return Err(anyhow::Error::from(error))
                                .with_context(|| format!("Spark rank {rank} ({peer}) pre-weight rendezvous connect failed"));
                        }
                    }
                };
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                ensure!(!remaining.is_zero(), "Spark rank {rank} ({peer}) pre-weight rendezvous timed out");
                stream.set_read_timeout(Some(remaining))?;
                stream.set_write_timeout(Some(remaining))?;
                write(&mut stream, &PreweightRequest {
                    message: "spark_preweight_sample".into(),
                    rank,
                    world,
                })?;
                let reply: PreweightResponse = read(&stream)
                    .with_context(|| format!("Spark rank {rank} ({peer}) pre-weight rendezvous reply failed"))?;
                ensure!(
                    reply.message == "spark_preweight_sample",
                    "Spark rank {rank} ({peer}) unexpected pre-weight reply message {:?}",
                    reply.message
                );
                reply.sample.validate(rank, world)?;
                Ok(reply.sample)
            })
        }).collect::<Vec<_>>();
        let mut samples = Vec::with_capacity(world);
        for (rank, job) in jobs.into_iter().enumerate() {
            let sample = job
                .join()
                .map_err(|_| anyhow::anyhow!("Spark rank {rank} pre-weight rendezvous thread panicked"))??;
            samples.push(sample);
        }
        ensure!(
            samples.iter().map(|s| s.session_id).collect::<std::collections::BTreeSet<_>>().len() == samples.len(),
            "duplicate Spark worker session_id reported across distinct ranks in pre-weight rendezvous"
        );
        Ok(samples)
    })
}

// Immutable peer seals are consulted only while opening a connection, never on
// a request's hot path. This lets every later lane carry the same solved set.
#[derive(Clone)]
struct PeerSeal {
    digest: String,
    admission: Option<cuteafd_core::ModelAdmissionResponse>,
    worker_session_id: Option<u64>,
    endpoints: std::sync::Arc<EndpointSet>,
}
impl PartialEq for PeerSeal {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest
            && self.admission == other.admission
            && self.worker_session_id == other.worker_session_id
    }
}
impl Eq for PeerSeal {}
fn seals() -> &'static Mutex<BTreeMap<SocketAddr, PeerSeal>> {
    static SEALS: OnceLock<Mutex<BTreeMap<SocketAddr, PeerSeal>>> = OnceLock::new();
    SEALS.get_or_init(Mutex::default)
}
pub(crate) fn peer_selection_digest(peer: SocketAddr) -> Result<Option<String>> {
    Ok(seals().lock().map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))?
        .get(&peer).map(|seal| seal.digest.clone()))
}

/// Cold-path diagnostics only. Use the worker's acknowledged rank and mapped
/// budget, not an inference from address order or the lease's local rank.
pub(crate) fn peer_ring_admission(peer: SocketAddr) -> Option<serde_json::Value> {
    let seals = seals().lock().ok()?;
    let seal = seals.get(&peer)?;
    let report = seal.admission.as_ref()?;
    let selection = &seal.endpoints.selection;
    let model = selection.model()?;
    Some(serde_json::json!({
        "rank": report.rank, "world": selection.identity.world,
        "geometry": selection.identity.geometry, "checkpoint": selection.identity.checkpoint,
        "selection": seal.digest, "mapped_ring_bytes": report.mapped_ring_bytes,
        "rings": model.rings, "endpoints": model.endpoints,
    }))
}

/// Cold-path diagnostics. Read the Ready report and its session in one
/// snapshot, before an endpoint can be released and reused by another worker.
pub fn peer_ready_snapshot(peer: SocketAddr) -> Option<(Option<u64>, cuteafd_core::ModelAdmissionResponse)> {
    let seals = seals().lock().ok()?;
    let seal = seals.get(&peer)?;
    Some((seal.worker_session_id, seal.admission.clone()?))
}

/// Returns the sealed `worker_session_id` acknowledged by `peer` during model admission
/// (`None` if the peer has not been sealed or did not publish a session ID).
pub fn peer_worker_session_id(peer: SocketAddr) -> Result<Option<u64>> {
    Ok(seals().lock().map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))?
        .get(&peer).and_then(|seal| seal.worker_session_id))
}

/// Refuse an undersized worker contract before constructing persistent clients.
pub fn require_peer_clients(peers: &[SocketAddr], endpoint: cuteafd_core::SparkEndpoint,
    clients: usize) -> Result<()> {
    let seals = seals().lock().map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))?;
    for peer in peers {
        seals.get(peer).and_then(|seal| seal.endpoints.selection.model())
            .context("persistent clients require sealed ModelAdmission")?
            .require_clients(endpoint, clients)
            .with_context(|| format!("worker {peer} persistent-client admission"))?;
    }
    Ok(())
}

/// Claim one coordinator endpoint before allocating its native buffers. The
/// lease lives on that endpoint, including any retained response payloads.
pub(crate) fn reserve_peer_endpoint(peer: SocketAddr, shape: &crate::SparkSessionShape,
    capacity: Option<u32>, endpoint: Option<u32>) -> Result<Option<EndpointReservation>> {
    let endpoints = seals().lock().map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))?
        .get(&peer).map(|seal| seal.endpoints.clone());
    let Some(endpoints) = endpoints else {
        ensure!(endpoint.is_none(), "explicit endpoint requires sealed ModelAdmission");
        return Ok(None);
    };
    let Some(model) = endpoints.selection.model() else {
        ensure!(endpoint.is_none(), "explicit endpoint requires typed ModelAdmission");
        return Ok(None);
    };
    let installed = InstalledModelAdmission { rank: 0, endpoints: endpoints.clone(), report: None, session_id: None };
    if let Some(index) = endpoint {
        let spec = model.endpoints.get(index as usize)
            .context("explicit endpoint index outside ModelAdmission")?;
        ensure!(capacity.is_none_or(|rows| rows <= spec.capacity),
            "explicit endpoint {index} capacity {} is smaller than requested {capacity:?}", spec.capacity);
        validate_endpoint_shape(&endpoints.selection, index as usize, shape)?;
        return installed.reserve_endpoint(Some(index));
    }
    let mut candidates = model.endpoints.iter().enumerate().collect::<Vec<_>>();
    candidates.sort_by_key(|(_, spec)| spec.capacity);
    for (index, spec) in candidates {
        if capacity.is_some_and(|rows| rows > spec.capacity) { continue; }
        let valid = validate_endpoint_shape(&endpoints.selection, index, shape).is_ok();
        if valid {
            if let Ok(lease) = installed.reserve_endpoint(Some(index as u32)) { return Ok(lease); }
        }
    }
    anyhow::bail!("worker {peer} has no free ModelAdmission endpoint for capacity {:?} / {:?}", capacity, shape.hidden_dtype)
}

// Prefill lanes and device proxies open separate clients to the same worker.
// Seal their loaded reports together, including reconnects, before posting work.
pub(crate) fn seal_installed_grouping(peer: SocketAddr, current: Option<&InstalledExpertGrouping>) -> Result<()> {
    static GROUPING: OnceLock<Mutex<BTreeMap<SocketAddr, InstalledExpertGrouping>>> = OnceLock::new();
    if let Some(report) = current {
        report.validate()?;
        if let Some(digest) = peer_selection_digest(peer)? {
            ensure!(report.loaded.digest()? == digest, "worker {peer} grouping differs from sealed placement");
        }
    }
    let mut seals = GROUPING.get_or_init(Mutex::default).lock()
        .map_err(|_| anyhow::anyhow!("worker grouping seals poisoned"))?;
    if let Some(previous) = seals.get(&peer) {
        ensure!(current == Some(previous), "worker {peer} changed installed grouping across lanes or reconnect");
    } else if let Some(report) = current {
        seals.insert(peer, report.clone());
    }
    Ok(())
}

/// One admission owner can cancel all rank/attempt control streams, including
/// those opened after admission begins. Registration and cancellation serialize
/// under the same lock, so an attempt cannot escape shutdown.
#[derive(Clone, Default)]
pub struct AdmissionCancel(Arc<CancelState>);

#[derive(Default)]
struct CancelState {
    cancelled: AtomicBool,
    streams: Mutex<Vec<TcpStream>>,
}

#[derive(Debug, thiserror::Error)]
#[error("Spark worker admission cancelled")]
struct AdmissionCancelled;

impl AdmissionCancel {
    /// Returns true for the first cancellation, preserving the triggering error
    /// rather than reporting an arbitrary sibling's induced EOF.
    pub fn cancel(&self) -> bool {
        if self.0.cancelled.swap(true, Ordering::AcqRel) { return false; }
        let mut streams = self.0.streams.lock().unwrap_or_else(|poison| poison.into_inner());
        for stream in streams.drain(..) { let _ = stream.shutdown(std::net::Shutdown::Both); }
        true
    }

    fn check(&self) -> Result<()> {
        if self.0.cancelled.load(Ordering::Acquire) { return Err(AdmissionCancelled.into()); }
        Ok(())
    }

    fn register(&self, stream: &TcpStream) -> Result<()> {
        let mut streams = self.0.streams.lock().map_err(|_| anyhow::anyhow!("admission cancellation lock poisoned"))?;
        if let Err(error) = self.check() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
            return Err(error);
        }
        streams.push(stream.try_clone()?);
        Ok(())
    }

    fn run<T>(&self, f: impl FnOnce() -> Result<T>) -> (Result<T>, bool) {
        struct CancelOnPanic<'a>(&'a AdmissionCancel);
        impl Drop for CancelOnPanic<'_> {
            fn drop(&mut self) { if std::thread::panicking() { self.0.cancel(); } }
        }
        let _guard = CancelOnPanic(self);
        let result = f();
        let primary = result.is_err() && self.cancel();
        (result, primary)
    }
}

/// Sent selections own only control sockets; dropping closes them without leaving
/// startup threads behind. No peer seal is published until every reply validates.
pub struct PendingModelAdmission {
    peers: Vec<SocketAddr>,
    selection: WorkerSelection,
    streams: Vec<TcpStream>,
    /// Bytes of each rank's Start frame, for the rank-labelled timeout.
    sent: Vec<usize>,
    timeout: Duration,
    attempt: Duration,
    cancel: AdmissionCancel,
}

impl Drop for PendingModelAdmission {
    fn drop(&mut self) { self.cancel.cancel(); }
}

/// Poll only the bounded kernel connection operation. A refused connection
/// fails at once; a stalled connect is divided into cancellable steps.
fn connect_interruptibly(peer: SocketAddr, deadline: Instant, cancel: &AdmissionCancel,
    rank_cancel: Option<&AdmissionCancel>) -> Result<TcpStream> {
    loop {
        cancel.check()?;
        if let Some(rank_cancel) = rank_cancel { rank_cancel.check()?; }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "worker selection connect timed out").into());
        }
        match TcpStream::connect_timeout(&peer, remaining.min(CONNECT_PROBE)) {
            Ok(stream) => return Ok(stream),
            Err(error) if matches!(error.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted)
                && Instant::now() < deadline => {},
            Err(error) => return Err(error.into()),
        }
    }
}

/// One `worker_selection_start` frame; returns the bytes written.
fn connect_and_start(peer: SocketAddr, rank: usize, selection: &WorkerSelection, timeout: Duration,
    admission_timeout_ms: u64, cancel: &AdmissionCancel,
    rank_cancel: Option<&AdmissionCancel>) -> Result<(TcpStream, usize)> {
    let deadline = Instant::now().checked_add(timeout).context("invalid coordinator admission timeout")?;
    let stream = connect_interruptibly(peer, deadline, cancel, rank_cancel)?;
    send_start(stream, rank, selection, timeout, deadline, admission_timeout_ms, cancel, rank_cancel)
}

#[allow(clippy::too_many_arguments)]
fn send_start(mut stream: TcpStream, rank: usize, selection: &WorkerSelection, timeout: Duration, deadline: Instant,
    admission_timeout_ms: u64, cancel: &AdmissionCancel,
    rank_cancel: Option<&AdmissionCancel>) -> Result<(TcpStream, usize)> {
    // Register before touching the socket; cancellation also interrupts Start
    // writes. Local rank cancellation lets the winning Ready stop a retry
    // without cancelling the other ranks.
    let result = (|| -> Result<usize> {
        cancel.register(&stream)?;
        if let Some(rank_cancel) = rank_cancel { rank_cancel.register(&stream)?; }
        stream.set_read_timeout(Some(timeout))?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "worker selection start timed out").into());
        }
        stream.set_write_timeout(Some(remaining))?;
        let mut frame = serde_json::to_vec(&Start { message: "worker_selection_start".into(), rank,
            selection: selection.clone(), digest: selection.digest()?, admission_timeout_ms })?;
        frame.push(b'\n');
        stream.write_all(&frame)?;
        stream.flush()?;
        // Push weight rendezvous still uses the full write bound after Start.
        stream.set_write_timeout(Some(timeout))?;
        Ok(frame.len())
    })();
    match result {
        Ok(bytes) => Ok((stream, bytes)),
        Err(error) => {
            let _ = stream.shutdown(std::net::Shutdown::Both);
            Err(error)
        }
    }
}

/// Run `job` for every rank at once. The first failure cancels the other ranks and is returned.
fn on_every_rank<T: Send, U: Send>(peers: &[SocketAddr], inputs: Vec<T>, cancel: &AdmissionCancel,
    job: impl Fn(usize, SocketAddr, T) -> Result<U> + Sync) -> Result<Vec<U>> {
    std::thread::scope(|scope| {
        let job = &job;
        let jobs = peers.iter().zip(inputs).enumerate().map(|(rank, (&peer, input))| {
            scope.spawn(move || cancel.run(|| job(rank, peer, input)
                .with_context(|| format!("Spark rank {rank} ({peer}): worker selection start failed"))))
        }).collect::<Vec<_>>();
        let mut outputs = Vec::new();
        let mut failure = None;
        for job in jobs {
            let (result, primary) = job.join().unwrap_or_else(|_| (
                Err(anyhow::anyhow!("worker selection thread panicked")), true));
            match result {
                Ok(output) => outputs.push(output),
                Err(error) => if primary || failure.is_none() { failure = Some(error); },
            }
        }
        failure.map_or(Ok(outputs), Err)
    })
}

/// Connect to every worker, then send the solved selection to all at once, without waiting
/// for worker loading. A Spark that can't be reached so costs the others nothing.
pub fn start_model_admission(peers: &[SocketAddr], selection: &WorkerSelection,
    timeout: Duration) -> Result<PendingModelAdmission> {
    start_model_admission_reopening(peers, selection, timeout, REOPEN_AFTER)
}

fn start_model_admission_reopening(peers: &[SocketAddr], selection: &WorkerSelection,
    timeout: Duration, reopen_after: Duration) -> Result<PendingModelAdmission> {
    selection.validate_handshake()?;
    let admission_timeout_ms = u64::try_from(timeout.as_millis())?;
    ensure!(admission_timeout_ms > 0
        && std::time::Instant::now().checked_add(timeout).is_some(),
        "invalid coordinator admission timeout");
    ensure!(selection.model().is_some(), "Spark selection requires typed ModelAdmission");
    ensure!(peers.len() == selection.identity.world as usize, "worker peer world mismatch");
    ensure!(peers.iter().collect::<std::collections::BTreeSet<_>>().len() == peers.len(), "duplicate worker peer");
    let digest = selection.digest()?;
    for &peer in peers {
        if let Some(previous) = peer_selection_digest(peer)? { ensure!(previous == digest, "worker peer already sealed to another placement"); }
    }
    let cancel = AdmissionCancel::default();
    let deadline = Instant::now().checked_add(timeout).context("invalid coordinator admission timeout")?;
    // No request goes out before every rank has a fresh connection: a request can't be taken back.
    let fresh = |link: &Option<(TcpStream, Instant)>| link.as_ref().is_some_and(|(_, since)| since.elapsed() <= reopen_after);
    let mut links: Vec<_> = peers.iter().map(|_| None).collect();
    while !links.iter().all(fresh) {
        links = on_every_rank(peers, links, &cancel, |_, peer, link| {
            if fresh(&link) { return Ok(link); }
            drop(link);
            Ok(Some((connect_interruptibly(peer, deadline, &cancel, None)?, Instant::now())))
        })?;
    }
    let started = on_every_rank(peers, links.into_iter().flatten().collect(), &cancel, |rank, _, (stream, _)|
        send_start(stream, rank, selection, timeout, deadline, admission_timeout_ms, &cancel, None))?;
    let (streams, sent) = started.into_iter().unzip();
    Ok(PendingModelAdmission { peers: peers.to_vec(), selection: selection.clone(), streams, sent,
        timeout, attempt: READY_ATTEMPT.min(timeout), cancel })
}

/// Await one rank's Ready. Re-handshakes run independently of existing readers
/// so even a stalled connect cannot delay a healthy earlier reply. Ignore a
/// transport failure only while another attempt is in flight; a rejection or
/// malformed peer response remains fatal. The rank's own cancellation/cleanup
/// never closes sibling ranks' sockets.
fn await_ready(rank: usize, peer: SocketAddr, first: TcpStream, first_sent: usize, selection: &WorkerSelection,
    timeout: Duration, attempt: Duration, cancel: &AdmissionCancel) -> Result<Ready> {
    let started = Instant::now();
    let deadline = started.checked_add(timeout).context("invalid coordinator admission timeout")?;
    let admission_timeout_ms = u64::try_from(timeout.as_millis())?;
    let (tx, rx) = mpsc::channel::<(usize, Result<Vec<u8>>)>();
    let sent = AtomicUsize::new(first_sent);
    let received: Vec<_> = (0..=READY_RETRIES).map(|_| AtomicUsize::new(0)).collect();
    let rank_cancel = AdmissionCancel::default();
    let label = |attempts: usize| format!(
        "Spark rank {rank} ({peer}): attempts {attempts}, sent {} B, received {} B, elapsed {:.1} s \
         (Ready attempt bound {} ms, admission timeout {} s)",
        sent.load(Ordering::Relaxed),
        received.iter().map(|bytes| bytes.load(Ordering::Relaxed)).sum::<usize>(),
        started.elapsed().as_secs_f64(), attempt.as_millis(), timeout.as_secs());
    std::thread::scope(|scope| {
        let spawn = |index: usize, stream: Option<TcpStream>, connect_timeout: Duration| {
            let tx = tx.clone();
            let counter = &received[index];
            let sent = &sent;
            let rank_cancel = &rank_cancel;
            scope.spawn(move || {
                let result = (|| -> Result<Vec<u8>> {
                    let stream = match stream {
                        Some(stream) => { rank_cancel.register(&stream)?; stream }
                        None => {
                            let (stream, bytes) = connect_and_start(peer, rank, selection, connect_timeout,
                                admission_timeout_ms, cancel, Some(rank_cancel))?;
                            sent.fetch_add(bytes, Ordering::Relaxed);
                            stream
                        }
                    };
                    // Readers outlive the attempt bound; this timeout is a
                    // backstop. The owning state machine enforces the deadline.
                    stream.set_read_timeout(Some(deadline.saturating_duration_since(Instant::now()) + Duration::from_secs(1)))?;
                    read_control_line(&stream, Some(counter))
                })();
                let _ = tx.send((index, result));
            });
        };
        let result = (|| -> Result<Ready> {
            let mut attempts = 1;
            let mut active_readers = 1;
            spawn(0, Some(first), Duration::ZERO);
            let mut attempt_end = started + attempt;
            loop {
                cancel.check()?;
                let end = if attempts > READY_RETRIES { deadline } else { attempt_end.min(deadline) };
                match rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
                    // A malformed or rejecting response is not a stale
                    // transport failure. Validate every acknowledged response.
                    Ok((_, Ok(line))) => { cancel.check()?; return parse_control(&line); }
                    Ok((index, Err(error))) => {
                        active_readers -= 1;
                        cancel.check()?;
                        if active_readers == 0 || !error.is::<std::io::Error>() {
                            return Err(error.context(label(attempts)));
                        }
                        tracing::debug!(rank, %peer, attempt = index + 1, %error,
                            "Spark worker Ready attempt failed; another attempt remains in flight");
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => anyhow::bail!("{}: readers gone", label(attempts)),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
                let now = Instant::now();
                ensure!(now < deadline && attempts <= READY_RETRIES,
                    "{}: no worker_selection_ready", label(attempts));
                tracing::warn!(rank, %peer, attempts, elapsed_ms = started.elapsed().as_millis() as u64,
                    "Spark worker Ready not received within the attempt bound; re-handshaking on a fresh connection");
                spawn(attempts, None, attempt.min(deadline.saturating_duration_since(now)));
                attempts += 1;
                active_readers += 1;
                attempt_end = now + attempt;
            }
        })();
        rank_cancel.cancel();
        result
    })
}

/// One rank's validated `worker_selection_ready` reply captured during admission wait,
/// preserved even if a sibling rank or push driver fails so callers can release prepopulated
/// Remote Engram arenas on ranks that already reported `RemoteEngramAdmissionOutcome::Accepted`.
#[derive(Debug, Clone)]
pub struct RankAdmissionReply {
    pub rank: usize,
    pub peer: SocketAddr,
    pub report: cuteafd_core::ModelAdmissionResponse,
    pub worker_session_id: Option<u64>,
}

fn parse_ready_reply(
    rank: usize,
    selection: &WorkerSelection,
    digest: &str,
    line: &[u8],
) -> Result<(Option<cuteafd_core::ModelAdmissionResponse>, Option<u64>)> {
    let ready: Ready = parse_control(line)?;
    ensure!(
        ready.message == "worker_selection_ready"
            && ready.rank == rank
            && &ready.selection == selection
            && ready.digest == digest,
        "worker loaded-set acknowledgment mismatch for rank {rank}"
    );
    if let Some(expected_sessions) = selection.expected_worker_sessions() {
        let expected = *expected_sessions
            .get(rank)
            .context("expected worker session missing for rank")?;
        ensure!(
            ready.worker_session_id == Some(expected),
            "worker_selection_ready session_id mismatch for rank {rank}: expected {expected:#018x}, got {:?}",
            ready.worker_session_id
        );
    }
    validate_admission_response(selection, rank, ready.admission.as_ref())?;
    Ok((ready.admission, ready.worker_session_id))
}

fn probe_one_ready_reply(
    rank: usize,
    peer: SocketAddr,
    selection: &WorkerSelection,
    digest: &str,
    deadline: Instant,
    cancel: &AdmissionCancel,
) -> Option<RankAdmissionReply> {
    if cancel.check().is_err() {
        return None;
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return None;
    }
    let timeout_ms = u64::try_from(remaining.as_millis()).ok()?.max(1);
    let (stream, _) =
        connect_and_start(peer, rank, selection, remaining, timeout_ms, cancel, None).ok()?;
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return None;
    }
    stream.set_read_timeout(Some(remaining)).ok()?;
    let line = read_control_line(&stream, None).ok()?;
    let (report, worker_session_id) =
        parse_ready_reply(rank, selection, digest, &line).ok()?;
    report.map(|report| RankAdmissionReply {
        rank,
        peer,
        report,
        worker_session_id,
    })
}

/// Best-effort bounded single-attempt `worker_selection_start` probe for ranks whose
/// `worker_selection_ready` reply was not observed before admission failed, used to recover
/// already-ready ranks holding prepopulated Remote Engram arenas and their `worker_session_id`.
pub fn probe_ready_replies_bounded(
    peers: &[SocketAddr],
    selection: &WorkerSelection,
    ranks: &[usize],
    timeout: Duration,
    cancel: &AdmissionCancel,
) -> Vec<RankAdmissionReply> {
    if cancel.check().is_err() || ranks.is_empty() || timeout.is_zero() {
        return Vec::new();
    }
    let Ok(digest) = selection.digest() else {
        return Vec::new();
    };
    let Some(deadline) = Instant::now().checked_add(timeout) else {
        return Vec::new();
    };
    std::thread::scope(|scope| {
        let jobs: Vec<_> = ranks
            .iter()
            .copied()
            .filter_map(|rank| peers.get(rank).copied().map(|peer| (rank, peer)))
            .map(|(rank, peer)| {
                let digest = digest.as_str();
                (
                    rank,
                    scope.spawn(move || {
                        probe_one_ready_reply(rank, peer, selection, digest, deadline, cancel)
                    }),
                )
            })
            .collect();
        jobs.into_iter()
            .filter_map(|(rank, job)| match job.join() {
                Ok(reply) => reply,
                Err(_) => {
                    tracing::warn!(
                        rank,
                        "worker selection recovery probe panicked; reply unavailable"
                    );
                    None
                }
            })
            .collect()
    })
}

impl PendingModelAdmission {
    /// Cancellation handles belong to the admission owner, never a detached
    /// startup thread. Shutting them down wakes every bounded control read.
    pub fn cancellation_handle(&self) -> AdmissionCancel { self.cancel.clone() }

    /// Test hook: shrink the per-attempt `Ready` bound (production: `READY_ATTEMPT`).
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_ready_attempt(mut self, attempt: Duration) -> Self {
        assert!(!attempt.is_zero());
        self.attempt = attempt.min(self.timeout);
        self
    }

    /// Drive optional weight startup without publishing any model admission seal.
    /// `coordinator` are in-process coordinator-GPU ranks (loopback streams under
    /// the same protocol), appended after the Spark ranks of the same group.
    pub fn push_weights(&mut self, coordinator: Vec<TcpStream>,
        prepare: impl FnOnce(&[push::Offer]) -> Result<cuteafd_loader_placement::push_load::PushGroup>) -> Result<()> {
        ensure!(self.selection.push_weights(), "push rendezvous was not admitted");
        let mut streams = self.streams.iter().map(TcpStream::try_clone).collect::<std::io::Result<Vec<_>>>()?;
        for stream in &coordinator { self.cancel.register(stream)?; }
        streams.extend(coordinator);
        // Even a late Commit write failure is terminal. Never reconnect
        // for Ready or seal a subset of workers from a failed weight push.
        self.cancel.run(|| push::coordinate(&mut streams, prepare)).0
    }

    /// Drive one SparkNest host-arena push pass (e.g. Remote Engram `Interleaved`,
    /// `Weights`, or `Scales` pass) across the admitted Spark rank streams.
    pub fn push_host_arena_pass(
        &mut self,
        prepare: impl FnOnce(&[push::Offer]) -> Result<cuteafd_loader_placement::push_load::PushGroup>,
    ) -> Result<cuteafd_core::push_outcome::Outcome> {
        ensure!(
            self.selection
                .remote_engram()
                .is_some_and(|engram| engram.push_host_arena),
            "Remote Engram host-arena push pass was not admitted"
        );
        let mut streams = self
            .streams
            .iter()
            .map(TcpStream::try_clone)
            .collect::<std::io::Result<Vec<_>>>()?;
        push::coordinate_outcome(&mut streams, prepare)
    }

    /// Best-effort bounded collection of any already-acknowledged `worker_selection_ready` replies
    /// after an error in a push driver (without cancelling sibling ranks on one rank's EOF/error).
    pub fn collect_ready_replies_bounded(mut self, timeout: Duration) -> Vec<RankAdmissionReply> {
        if self.cancel.check().is_err() || timeout.is_zero() {
            return Vec::new();
        }
        let Ok(digest) = self.selection.digest() else {
            return Vec::new();
        };
        let bounded = timeout.min(self.timeout);
        let Some(deadline) = Instant::now().checked_add(bounded) else {
            return Vec::new();
        };
        let peers = &self.peers;
        let selection = &self.selection;
        let cancel = &self.cancel;
        let streams = std::mem::take(&mut self.streams);
        let _ = std::mem::take(&mut self.sent);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = streams
                .into_iter()
                .enumerate()
                .map(|(rank, stream)| {
                    let peer = peers[rank];
                    let digest = digest.as_str();
                    scope.spawn(move || -> Option<RankAdmissionReply> {
                        if cancel.check().is_err() {
                            return None;
                        }
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            return None;
                        }
                        if stream.set_read_timeout(Some(remaining)).is_ok() {
                            if let Ok(line) = read_control_line(&stream, None) {
                                match parse_ready_reply(rank, selection, digest, &line) {
                                    Ok((Some(report), worker_session_id)) => {
                                        return Some(RankAdmissionReply {
                                            rank,
                                            peer,
                                            report,
                                            worker_session_id,
                                        });
                                    }
                                    Ok((None, _)) => return None,
                                    Err(err) if err.is::<WorkerSelectionRejected>() => return None,
                                    Err(_) => {}
                                }
                            }
                        }
                        drop(stream);
                        // If the push driver shut down the initial stream after a worker had
                        // already acknowledged and entered its serving loop, one bounded reconnect
                        // probe recovers its `ModelAdmissionResponse` and `worker_session_id`.
                        probe_one_ready_reply(rank, peer, selection, digest, deadline, cancel)
                    })
                })
                .collect();
            jobs.into_iter()
                .enumerate()
                .filter_map(|(rank, job)| match job.join() {
                    Ok(reply) => reply,
                    Err(_) => {
                        tracing::warn!(
                            rank,
                            "worker selection recovery probe panicked; reply unavailable"
                        );
                        None
                    }
                })
                .collect()
        })
    }

    /// Await rank-ordered measurements and seal validated replies before links open.
    pub fn wait(self) -> Result<Vec<cuteafd_core::ModelAdmissionResponse>> {
        self.wait_with_partial_replies().map_err(|(error, _)| error)
    }

    /// Like [`Self::wait`], but on error also returns every rank's validated `worker_selection_ready`
    /// reply observed before failure (without publishing any peer seal) so callers can discard
    /// prepopulated Remote Engram arenas on ranks that reported `Accepted`.
    pub fn wait_with_partial_replies(
        mut self,
    ) -> std::result::Result<
        Vec<cuteafd_core::ModelAdmissionResponse>,
        (anyhow::Error, Vec<RankAdmissionReply>),
    > {
        let peers = &self.peers;
        let selection = &self.selection;
        let (timeout, attempt) = (self.timeout, self.attempt);
        let cancel = &self.cancel;
        let (streams, sent) = (std::mem::take(&mut self.streams), std::mem::take(&mut self.sent));
        let digest = match selection.digest() {
            Ok(digest) => digest,
            Err(error) => return Err((error, Vec::new())),
        };
        let (reports, session_ids, partial_replies) = std::thread::scope(|scope| {
            let jobs = streams
                .into_iter()
                .zip(sent)
                .enumerate()
                .map(|(rank, (stream, sent))| {
                    let digest = digest.as_str();
                    scope.spawn(move || {
                        cancel.run(|| {
                            let ready = await_ready(
                                rank, peers[rank], stream, sent, selection, timeout, attempt,
                                cancel,
                            )?;
                            ensure!(
                                ready.message == "worker_selection_ready"
                                    && ready.rank == rank
                                    && &ready.selection == selection
                                    && ready.digest == digest,
                                "worker loaded-set acknowledgment mismatch for rank {rank}"
                            );
                            if let Some(expected_sessions) = selection.expected_worker_sessions() {
                                let expected = *expected_sessions
                                    .get(rank)
                                    .context("expected worker session missing for rank")?;
                                ensure!(
                                    ready.worker_session_id == Some(expected),
                                    "worker_selection_ready session_id mismatch for rank {rank}: expected {expected:#018x}, got {:?}",
                                    ready.worker_session_id
                                );
                            }
                            validate_admission_response(selection, rank, ready.admission.as_ref())?;
                            Ok((ready.admission, ready.worker_session_id))
                        })
                    })
                })
                .collect::<Vec<_>>();
            let mut failure = None;
            let mut reports = Vec::new();
            let mut session_ids = Vec::with_capacity(peers.len());
            let mut partial_replies = Vec::new();
            for (rank, job) in jobs.into_iter().enumerate() {
                let (result, primary) = job.join().unwrap_or_else(|_| {
                    (Err(anyhow::anyhow!("worker selection thread panicked")), true)
                });
                match result {
                    Ok((Some(report), session_id)) => {
                        partial_replies.push(RankAdmissionReply {
                            rank,
                            peer: peers[rank],
                            report: report.clone(),
                            worker_session_id: session_id,
                        });
                        reports.push(report);
                        session_ids.push(session_id);
                    }
                    Ok((None, session_id)) => {
                        session_ids.push(session_id);
                    }
                    Err(error) => {
                        if primary || failure.is_none() {
                            failure = Some(error);
                        }
                    }
                }
            }
            if let Some(error) = failure {
                return Err((error, partial_replies));
            }
            Ok((reports, session_ids, partial_replies))
        })?;
        if let Err(error) = cancel.check() {
            return Err((error, partial_replies));
        }
        let mut seals = match seals()
            .lock()
            .map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))
        {
            Ok(seals) => seals,
            Err(error) => return Err((error, partial_replies)),
        };
        let candidates = peers
            .iter()
            .enumerate()
            .map(|(rank, &peer)| {
                (
                    peer,
                    PeerSeal {
                        digest: digest.clone(),
                        admission: reports.get(rank).cloned(),
                        worker_session_id: session_ids.get(rank).copied().flatten(),
                        endpoints: std::sync::Arc::new(EndpointSet {
                            selection: (*selection).clone(),
                            used: std::sync::atomic::AtomicUsize::new(0),
                        }),
                    },
                )
            })
            .collect::<Vec<_>>();
        for (peer, seal) in &candidates {
            if let Some(previous) = seals.get(peer) {
                if previous != seal {
                    return Err((
                        anyhow::anyhow!("worker {peer} changed placement or admission across reconnect"),
                        partial_replies,
                    ));
                }
            }
        }
        for (peer, seal) in candidates {
            seals.entry(peer).or_insert(seal);
        }
        crate::traffic::observe_peers(peers);
        Ok(reports)
    }
}

/// Send and await immediately when no independent coordinator load can overlap.
pub fn select_model_admission(peers: &[SocketAddr], selection: &WorkerSelection,
    timeout: Duration) -> Result<Vec<cuteafd_core::ModelAdmissionResponse>> {
    start_model_admission(peers, selection, timeout)?.wait()
}

/// A startup/reconnect control-only request; no QP or GPU allocation occurred.
#[derive(Debug)]
pub struct WorkerSelectionOnly;
impl std::fmt::Display for WorkerSelectionOnly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("worker selection acknowledged") }
}
impl std::error::Error for WorkerSelectionOnly {}

/// The worker's loaded, immutable selection and measured response. Every later
/// control replay and endpoint admission uses this same owner.
pub struct InstalledModelAdmission {
    rank: usize,
    endpoints: std::sync::Arc<EndpointSet>,
    report: Option<cuteafd_core::ModelAdmissionResponse>,
    session_id: Option<u64>,
}

struct EndpointSet {
    selection: WorkerSelection,
    used: std::sync::atomic::AtomicUsize,
}

impl InstalledModelAdmission {
    pub fn new(rank: usize, selection: WorkerSelection,
        report: Option<cuteafd_core::ModelAdmissionResponse>) -> Result<Self> {
        selection.validate_handshake()?;
        ensure!(rank < selection.identity.world as usize, "installed worker rank outside world");
        validate_admission_response(&selection, rank, report.as_ref())?;
        Ok(Self { rank, endpoints: std::sync::Arc::new(EndpointSet {
            selection, used: std::sync::atomic::AtomicUsize::new(0),
        }), report, session_id: None })
    }

    pub fn with_session_id(mut self, session_id: u64) -> Result<Self> {
        ensure!(session_id > 0, "installed worker session_id must be nonzero");
        if let Some(expected_sessions) = self.endpoints.selection.expected_worker_sessions() {
            let expected = *expected_sessions
                .get(self.rank)
                .context("expected worker session missing for rank")?;
            ensure!(
                session_id == expected,
                "installed worker session_id ({session_id:#018x}) differs from bound session ({expected:#018x})"
            );
        }
        self.session_id = Some(session_id);
        Ok(self)
    }

    pub fn session_id(&self) -> Option<u64> { self.session_id }
    pub fn selection(&self) -> &WorkerSelection { &self.endpoints.selection }
    pub fn acknowledge(&self, stream: &mut TcpStream) -> Result<()> {
        // The coordinator keeps its write side open until it has read Ready. TCP may still
        // accept Ready writes after its FIN, so check before the service transfers weights
        // or a prepopulated Engram arena to its serving loop.
        check_coordinator(stream)?;
        acknowledge_model_admission_with_session(stream, self.rank, self.selection(), self.report.as_ref(), self.session_id)
    }
    /// A worker keeps what it loaded, also after a start that failed later. It serves that selection
    /// again, but loads no other.
    pub fn require_same(&self, selection: &WorkerSelection) -> Result<()> {
        ensure!(selection == self.selection(), "the worker of rank {} holds the layers of another start and loads no \
            others: stop it on its Spark (./stop.sh stops the configured ones) and start it again", self.rank);
        Ok(())
    }

    pub(crate) fn acknowledge_repeat(&self, stream: &mut TcpStream, value: serde_json::Value) -> Result<()> {
        let start: Start = serde_json::from_value(value)?;
        ensure!(start.message == "worker_selection_start" && start.rank == self.rank
            && start.digest == start.selection.digest()?, "invalid repeated worker selection for rank {}", self.rank);
        self.require_same(&start.selection)?;
        if let Err(error) = self.acknowledge(stream) {
            // Another Ready may have won and closed this repeated Start.
            // Only transport disconnects are benign, never a changed selection.
            if !is_disconnect(&error) { return Err(error); }
            tracing::debug!(%error, "Spark repeated Ready discarded by coordinator");
        }
        Ok(())
    }

    pub(crate) fn endpoint_spec(&self, index: Option<u32>) -> Result<Option<cuteafd_core::SparkEndpoint>> {
        match self.selection().model() {
            None => { ensure!(index.is_none(), "untyped worker cannot admit a typed endpoint"); Ok(None) }
            Some(model) => {
                ensure!(!self.selection().ranges().is_empty(), "empty worker cannot admit expert endpoints");
                let index = index.context("ModelAdmission endpoint identity is required")? as usize;
                Ok(Some(*model.endpoints.get(index).context("ModelAdmission endpoint index outside admitted set")?))
            }
        }
    }

    pub(crate) fn reserve_endpoint(&self, index: Option<u32>) -> Result<Option<EndpointReservation>> {
        use std::sync::atomic::Ordering;
        if self.endpoint_spec(index)?.is_none() { return Ok(None); }
        let index = index.expect("typed endpoint validated") as usize;
        let bit = 1usize << index;
        self.endpoints.used.try_update(Ordering::AcqRel, Ordering::Acquire, |used|
            (used & bit == 0).then_some(used | bit))
            .map_err(|_| anyhow::anyhow!("ModelAdmission endpoint {index} is already live or pending"))?;
        Ok(Some(EndpointReservation { endpoints: self.endpoints.clone(), index }))
    }
}

pub(crate) struct EndpointReservation {
    endpoints: std::sync::Arc<EndpointSet>,
    index: usize,
}

impl EndpointReservation {
    pub(crate) fn validate_request(&self, header: &crate::ExpertProtocolV2RequestHeader) -> Result<()> {
        validate_endpoint_request(&self.endpoints.selection, self.index, header)
    }
    pub(crate) fn index(&self) -> u32 { self.index as u32 }
    pub(crate) fn contract(&self) -> (cuteafd_core::SparkEndpoint, cuteafd_core::SparkRings) {
        let model = self.endpoints.selection.model().expect("typed endpoint");
        let endpoint = model.endpoints[self.index];
        (endpoint, endpoint.endpoint_rings(self.endpoints.selection.geometry(), model.rings)
            .expect("validated endpoint rings"))
    }
}

fn validate_endpoint_shape(selection: &WorkerSelection, index: usize,
    header: &crate::SparkSessionShape) -> Result<()> {
    use cuteafd_core::SparkIngress;
    use crate::ExpertV2Dtype;
    let model = selection.model().expect("typed endpoint");
    let spec = model.endpoints[index];
    let capacity = spec.capacity.min(model.capacity());
    ensure!(header.row_count <= capacity,
        "endpoint {} rows {} exceed admitted capacity {}", index, header.row_count, capacity);
    let ingress = match spec.ingress {
        SparkIngress::Fp8K32 => header.hidden_dtype == ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        SparkIngress::Bf16 => header.hidden_dtype == ExpertV2Dtype::Bf16,
        SparkIngress::Native => matches!(header.hidden_dtype,
            ExpertV2Dtype::Bf16 | ExpertV2Dtype::Fp8E4m3Ue8m0K32),
        SparkIngress::Bf16Decode { rows } => header.hidden_dtype == ExpertV2Dtype::Fp8E4m3Ue8m0K32
            || (header.hidden_dtype == ExpertV2Dtype::Bf16 && header.row_count <= rows),
        SparkIngress::Nvfp4 => header.hidden_dtype == ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax,
    };
    if selection.identity.pmul1x.is_some() {
        use crate::protocol_v2::{EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16};
        ensure!(header.flags & !EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM == EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
            "PMUL1x requires uncompressed compact BF16 replies");
    }
    ensure!(ingress, "endpoint {} rejects {:?} ingress at {} rows", index, header.hidden_dtype, header.row_count);
    let geometry = selection.geometry();
    ensure!(header.hidden_dim == geometry.hidden && header.route_count as u64 <= header.row_count as u64 * geometry.topk as u64,
        "endpoint {} request exceeds admitted hidden/route geometry", index);
    Ok(())
}

fn validate_endpoint_request(selection: &WorkerSelection, index: usize,
    header: &crate::ExpertProtocolV2RequestHeader) -> Result<()> {
    validate_endpoint_shape(selection, index, &crate::SparkSessionShape {
        row_count: header.row_count, hidden_dim: header.hidden_dim, hidden_dtype: header.hidden_dtype,
        route_count: header.route_count, hidden_row_stride_bytes: header.hidden_row_stride_bytes,
        hidden_payload_bytes: header.hidden_payload_bytes, flags: header.flags,
        request_wire_bytes: 0, response_wire_bytes: 0,
    })?;
    if selection.identity.pmul1x.is_some() {
        ensure!(header.placement_version == cuteafd_core::expert_geometry::KIMI_K3_PLACEMENT_VERSION,
            "PMUL1x requires the Kimi expert placement version");
    }
    ensure!(selection.ranges().iter().any(|range| (range.first..range.end).contains(&header.layer_id)),
        "endpoint {} request layer {} outside loaded selection", index, header.layer_id);
    Ok(())
}


impl Drop for EndpointReservation {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.endpoints.used.fetch_and(!(1usize << self.index), Ordering::AcqRel);
    }
}

#[cfg(test)]
pub(crate) use tests::seal_test_single_endpoint;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    // Keep the exact loopback addresses bound until all test-owned seals have
    // been removed. Scoped servers borrow the listeners; even an unwind joins
    // them before this owner drops. Production seals remain immutable.
    struct TestPeerOwner {
        listeners: Vec<TcpListener>,
        peers: Vec<SocketAddr>,
    }
    impl TestPeerOwner {
        fn bind(count: usize) -> Result<Self> {
            let listeners = (0..count).map(|_| TcpListener::bind("127.0.0.1:0"))
                .collect::<std::io::Result<Vec<_>>>()?;
            Self::new(listeners)
        }
        fn new(listeners: Vec<TcpListener>) -> Result<Self> {
            let peers = listeners.iter().map(TcpListener::local_addr)
                .collect::<std::io::Result<Vec<_>>>()?;
            let current = seals().lock().map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))?;
            ensure!(peers.iter().all(|peer| !current.contains_key(peer)), "test peer already has a seal");
            drop(current);
            Ok(Self { listeners, peers })
        }
    }
    impl Drop for TestPeerOwner {
        fn drop(&mut self) {
            // An assertion while holding the mutex may have poisoned it; do
            // not panic during an unwind or clear the poison for other users.
            let mut current = seals().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            for peer in &self.peers { current.remove(peer); }
            // Drop runs before the listener fields are dropped.
        }
    }

    fn session(header: &crate::ExpertProtocolV2RequestHeader) -> crate::SparkSessionShape {
        crate::SparkSessionShape { row_count: header.row_count, hidden_dim: header.hidden_dim,
            hidden_dtype: header.hidden_dtype, route_count: header.route_count,
            hidden_row_stride_bytes: header.hidden_row_stride_bytes, hidden_payload_bytes: header.hidden_payload_bytes,
            flags: header.flags, request_wire_bytes: 0, response_wire_bytes: 0 }
    }
    fn identity() -> WorkerIdentity { WorkerIdentity { checkpoint: "0".repeat(64), manifest: None, pmul1x: None, geometry: [6144, 384, 8, 2048, 70], world: 2 } }
    pub(super) fn executions(decode: u32, prefill: u32, unit: u32, units: u8) -> SparkExecutions {
        SparkExecutions::admit(&[decode], prefill, unit, units, &cuteafd_core::EXL3_CAPACITIES).unwrap()
    }

    // Only the accept is nonblocking. The accepted stream retains normal
    // blocking IO; receive_worker_selection sets its existing message limits.
    fn accept_test_connection(listener: &TcpListener, timeout: Duration) -> Result<TcpStream> {
        listener.set_nonblocking(true)?;
        let deadline = std::time::Instant::now() + timeout;
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false)?;
                    return Ok(stream);
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    ensure!(std::time::Instant::now() < deadline, "test admission accept timed out");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    #[test]
    fn test_admission_accept_times_out_without_connection() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let error = accept_test_connection(&listener, Duration::from_millis(1)).unwrap_err();
        assert_eq!(error.to_string(), "test admission accept timed out");
        Ok(())
    }

    #[test]
    fn test_peer_owner_cleans_seals_on_error_and_unwind() -> Result<()> {
        // Keep both addresses bound across owner lifetimes, so this does not
        // depend on the OS reusing an ephemeral port or on test scheduling.
        let held = TcpListener::bind("127.0.0.1:0")?;
        let peer = held.local_addr()?;
        let other = TestPeerOwner::bind(1)?;
        let other_peer = other.peers[0];
        let selection = admission_selection();
        let mut replacement = selection.clone();
        replacement.identity.checkpoint = "b".repeat(64);
        let digest = selection.digest()?;
        let replacement_digest = replacement.digest()?;
        assert_ne!(digest, replacement_digest);
        let publish = |peer, selection: &WorkerSelection| -> Result<()> {
            let installed = InstalledModelAdmission::new(0, selection.clone(), Some(admission_report(selection)))?;
            let seal = PeerSeal { digest: selection.digest()?, admission: None,
                worker_session_id: None,
                endpoints: installed.endpoints.clone() };
            let mut current = seals().lock().map_err(|_| anyhow::anyhow!("worker selection seals poisoned"))?;
            ensure!(!current.contains_key(&peer), "test seal already present");
            current.insert(peer, seal);
            Ok(())
        };
        publish(other_peer, &selection)?;
        // Refusing to construct a second owner must not remove the first seal.
        assert!(TestPeerOwner::new(vec![other.listeners[0].try_clone()?]).is_err());
        for unwind in [false, true] {
            let result = std::panic::catch_unwind(|| -> Result<()> {
                let owner = TestPeerOwner::new(vec![held.try_clone()?])?;
                publish(owner.peers[0], &selection)?;
                assert_eq!(peer_selection_digest(peer)?, Some(digest.clone()));
                if unwind { panic!("test owner unwind"); }
                anyhow::bail!("test owner early return")
            });
            if unwind {
                assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"test owner unwind"));
            } else {
                assert_eq!(result.unwrap().unwrap_err().to_string(), "test owner early return");
            }
            assert!(peer_selection_digest(peer)?.is_none());
            assert_eq!(peer_selection_digest(other_peer)?, Some(digest.clone()));
            {
                let owner = TestPeerOwner::new(vec![held.try_clone()?])?;
                publish(owner.peers[0], &replacement)?;
                assert_eq!(peer_selection_digest(peer)?, Some(replacement_digest.clone()));
            }
            assert!(peer_selection_digest(peer)?.is_none());
            assert_eq!(peer_selection_digest(other_peer)?, Some(digest.clone()));
        }
        Ok(())
    }

    #[test]
    fn wire_source_selects_the_typed_owner() {
        let plan = SparkExecutions::admit(&[80, 64], 4096, 2752, 3, &cuteafd_core::EXL3_CAPACITIES).unwrap();
        use crate::ExpertV2SourceKind::*;
        assert_eq!(execution_owner(&plan, Decode, 0, 80).unwrap(), ExecutionOwner::Decode(0));
        assert_eq!(execution_owner(&plan, MtpVerify, 1, 64).unwrap(), ExecutionOwner::Decode(1));
        for source in [Prefill, Benchmark] {
            assert_eq!(execution_owner(&plan, source, 7, 2752).unwrap(), ExecutionOwner::Prefill);
            assert!(execution_owner(&plan, source, 0, 2753).is_err());
        }
        assert!(matches!(execution_owner(&plan, Decode, 2, 1), Err(ExecutionAdmissionError::DecodeLane { .. })));
    }

    #[test]
    fn model_admission_extents_are_the_typed_owner_maxima() {
        let endpoint = cuteafd_core::SparkEndpoint { capacity: 2752,
            ingress: cuteafd_core::SparkIngress::Fp8K32, ring_depth: Some(1), partial_reply_bytes: None };
        let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        let model = ModelAdmission::new(vec![endpoint; 2], rings, executions(80, 4096, 2752, 3)).unwrap();
        model.validate(geometry).unwrap();
        assert_eq!((model.capacity(), model.compiled_capacity()), (4096, 4096));
        let encoded = serde_json::to_value(&model).unwrap();
        assert!(encoded.get("capacity").is_none() && encoded.get("execution_slots").is_none());
        assert_eq!(serde_json::from_value::<ModelAdmission>(encoded).unwrap(), model);
        let mut invalid = model.clone();
        invalid.executions.prefill.buffered_units = 0;
        assert!(invalid.validate(geometry).is_err());
        assert!(ModelAdmission::new(vec![endpoint], rings, invalid.executions).is_err());
    }

    #[test]
    fn exlr8_bootstrap_refuses_different_manifest_name_or_content() {
        use cuteafd_loader_placement::plan::checkpoint::identity::ManifestIdentity;
        let mut coordinator = identity();
        coordinator.manifest = Some(ManifestIdentity { name: "up1".into(), sha256: "a".repeat(64) });
        let selection = WorkerSelection::new(coordinator.clone(), &[13]).unwrap();
        // Exercise the serialized bootstrap seal, not just the digest helper.
        let selection: WorkerSelection = serde_json::from_slice(&serde_json::to_vec(&selection).unwrap()).unwrap();
        selection.validate_for(&coordinator).unwrap();
        let mut worker = coordinator.clone();
        worker.manifest.as_mut().unwrap().name = "bit325".into();
        assert!(selection.validate_for(&worker).is_err());
        worker = coordinator.clone();
        worker.manifest.as_mut().unwrap().sha256 = "b".repeat(64);
        assert!(selection.validate_for(&worker).is_err());
        worker = coordinator.clone();
        worker.checkpoint = "c".repeat(64);
        assert!(selection.validate_for(&worker).is_err());
        worker = coordinator;
        worker.manifest = None;
        assert!(selection.validate_for(&worker).is_err());
    }

    #[test]
    fn exlr8_manifest_mismatch_rejects_control_handshake_without_publishing_seal() -> Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::identity::ManifestIdentity;
        let mut coordinator = WorkerIdentity { world: 1, ..identity() };
        coordinator.manifest = Some(ManifestIdentity { name: "up1".into(), sha256: "a".repeat(64) });
        for content_mismatch in [false, true] {
            let mut worker = coordinator.clone();
            if content_mismatch { worker.manifest.as_mut().unwrap().sha256 = "b".repeat(64); }
            else { worker.manifest.as_mut().unwrap().name = "bit325".into(); }
            let selection = WorkerSelection::new(coordinator.clone(), &[13])?
                .with_model(admission_selection().model().unwrap().clone())?;
            let owner = TestPeerOwner::bind(1)?;
            let listener = &owner.listeners[0];
            let peer = owner.peers[0];
            let pending = start_model_admission(&[peer], &selection, Duration::from_secs(3))?;
            let (mut stream, _) = listener.accept()?;
            let received = receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
            let error = received.validate_for(&worker).unwrap_err();
            reject_worker_selection(&mut stream, &error)?;
            assert!(pending.wait().is_err());
            assert!(peer_selection_digest(peer)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn worker_selection_versions_refuse_before_decoding_identity() -> Result<()> {
        for (actual, expected) in [(1, 2), (2, 1)] {
            let error = check_version(actual, expected).unwrap_err().to_string();
            assert!(error.contains(&format!("version {actual}; expected {expected}")));
        }
        for (message, version) in ["worker_selection_start", "worker_selection_ready"]
            .into_iter().flat_map(|message| [1, VERSION - 1].map(|version| (message, version))) {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let mut client = TcpStream::connect(listener.local_addr()?)?;
            let (server, _) = listener.accept()?;
            server.set_read_timeout(Some(Duration::from_secs(3)))?;
            // Deliberately undecodable identity: version must win over schema errors.
            write(&mut client, &serde_json::json!({"message":message,
                "selection":{"version":version,"identity":{"legacy":true}}}))?;
            let error = read::<serde_json::Value>(&server).unwrap_err().to_string();
            assert!(error.contains(&format!("version {version}; expected {VERSION}")), "{error}");
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let mut client = TcpStream::connect(listener.local_addr()?)?;
        let (server, _) = listener.accept()?;
        write(&mut client, &serde_json::json!({"message":"worker_selection_start",
            "selection":{"version":1}}))?;
        let error = receive_worker_selection(&server, 0, Duration::from_secs(3)).unwrap_err();
        assert!(error.to_string().contains(&format!("version 1; expected {VERSION}")));
        let rejection = read::<serde_json::Value>(&client).unwrap_err();
        assert!(rejection.to_string().contains(&format!("version 1; expected {VERSION}")));
        let envelope = serde_json::to_value(admission_selection())?;
        assert!(envelope["identity"].get("manifest").is_none());
        assert_eq!(envelope["version"], VERSION);
        Ok(())
    }

    #[test]
    fn hf_indexed_glm_worker_bootstrap_identity_is_stable() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_snapshot(root.path(),
            &cuteafd_loader_placement::plan::testing::glm5_config(),
            &[cuteafd_loader_placement::plan::testing::t("model.norm.weight", "BF16", &[6144])], None);
        let geometry = cuteafd_core::ExpertGeometry::GLM5;
        let world = crate::expert::SparkWorld::canonical(1)?;
        let coordinator = WorkerIdentity::from_snapshot(root.path(), geometry, world)?;
        let worker = WorkerIdentity::from_snapshot(root.path(), geometry, world)?;
        assert_eq!(coordinator, worker);
        let selection = WorkerSelection::new(coordinator, &[1])?;
        selection.validate_for(&worker)?;
        assert_eq!(selection.digest()?, WorkerSelection::new(worker.clone(), &[1])?.digest()?);
        let selection = selection.with_model(admission_selection().model().unwrap().clone())?;
        let owner = TestPeerOwner::bind(1)?;
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        let pending = start_model_admission(&[peer], &selection, Duration::from_secs(3))?;
        let (mut stream, _) = listener.accept()?;
        let received = receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
        received.validate_for(&worker)?;
        let mut report = admission_report(&selection);
        report.slices[0].legacy_mut().unwrap().layer = 1;
        acknowledge_model_admission(&mut stream, 0, &received, Some(&report))?;
        assert_eq!(pending.wait()?, [report]);
        assert_eq!(peer_selection_digest(peer)?, Some(selection.digest()?));
        Ok(())
    }

    #[test]
    fn spark_int8_decode_seals_the_ladder_and_installed_grouping() -> Result<()> {
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() };
        let mut selection = admission_selection().with_fitq_prefill(Policy::Exact);
        assert!(serde_json::to_value(&selection)?.get("fitq_int8_decode").is_none());
        assert!(selection.clone().with_fitq_programs(programs).is_err(), "80 decode rows");
        let caps = programs.capacities(cuteafd_core::Exl3RowPolicy::GlmFlashK64, 4096)?;
        let model = selection.model.as_mut().unwrap();
        model.executions = SparkExecutions::admit(&[16, 64], 4096, 4096, 1, &caps)?;
        let exact = selection.digest()?;
        let seal = selection.with_fitq_programs(programs)?;
        assert_ne!(exact, seal.digest()?);
        let mut received: WorkerSelection = serde_json::from_slice(&serde_json::to_vec(&seal)?)?;
        received.validate_for(seal.identity())?;
        assert_eq!(received.fitq_programs(), Some(programs));
        let variants = caps.into_iter().map(|cap| InstalledExpertVariant::from_queries(cap as usize, |_| Ok(8)))
            .collect::<Result<Vec<_>>>()?;
        InstalledExpertGrouping::new(received.clone(), 0, 4096, ExpertGroupingSelector::Exl3Nearest, variants.clone())?;
        assert!(InstalledExpertGrouping::new(received.clone(), 0, 4096,
            ExpertGroupingSelector::Exl3GlmFlashK64, variants).is_err());
        received.model.as_mut().unwrap().executions.decode[1].compiled_capacity = 80;
        assert!(received.validate_for(seal.identity()).is_err());
        Ok(())
    }

    fn native_selector() -> ExpertGroupingSelector {
        ExpertGroupingSelector::Native {
            exports: cuteafd_core::spark_executions::ExpertExportCapacities {
                capacities: vec![1, 16, 80, 256, 1024, 4096], decode: vec![1, 16, 80],
            },
        }
    }

    fn grouping(rank: usize, compact: usize) -> InstalledExpertGrouping {
        let loaded = WorkerSelection::new(identity(), &[13, 14, 15]).unwrap();
        let variants = [1, 80, 256].into_iter().map(|capacity|
            InstalledExpertVariant::from_queries(capacity, |rows|
                Ok(if rows > 0 && rows <= compact.min(capacity) { 1 } else { 16 })).unwrap()).collect();
        InstalledExpertGrouping::new(loaded, rank, 256, native_selector(), variants).unwrap()
    }

    pub(super) fn admission_selection() -> WorkerSelection {
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        WorkerSelection::new(WorkerIdentity { world: 1, ..identity() }, &[13]).unwrap()
            .with_model(ModelAdmission { executions: executions(80, 4096, 4096, 1),
                endpoints: vec![SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Bf16Decode { rows: 80 }, partial_reply_bytes: None }],
                rings: SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 } }).unwrap()
    }

    #[test]
    fn the_chosen_slot_class_travels_with_the_selection() -> Result<()> {
        let plain = admission_selection();
        assert!(serde_json::to_value(&plain)?.get("fitq_slot_class").is_none());
        for class in SlotClass::ALL {
            let sealed = plain.clone().with_fitq_slot_class(class);
            assert_ne!(sealed.digest()?, plain.digest()?);
            let received: WorkerSelection = serde_json::from_slice(&serde_json::to_vec(&sealed)?)?;
            assert_eq!((received.fitq_slot_class(), &received), (Some(class), &sealed));
        }
        Ok(())
    }

    /// Seals one compact single-endpoint `ModelAdmission` for `peer` so sibling
    /// unit tests can exercise real `connect_local` endpoint-credit lifecycle.
    pub(crate) fn seal_test_single_endpoint(peer: SocketAddr) -> Result<()> {
        let mut selection = admission_selection();
        let model = selection.model.as_mut().unwrap();
        model.executions = executions(80, 80, 80, 1);
        model.rings.depth = 2;
        model.rings.slot_bytes = 1 << 18;
        model.endpoints = vec![cuteafd_core::SparkEndpoint {
            ring_depth: Some(2),
            capacity: 80,
            ingress: cuteafd_core::SparkIngress::Bf16,
            partial_reply_bytes: None,
        }];
        selection.validate()?;
        let installed =
            InstalledModelAdmission::new(0, selection.clone(), Some(admission_report(&selection)))?;
        seals().lock().unwrap().insert(
            peer,
            PeerSeal {
                digest: selection.digest()?,
                admission: installed.report,
                worker_session_id: None,
                endpoints: installed.endpoints,
            },
        );
        Ok(())
    }

    pub(super) fn admission_report(selection: &WorkerSelection) -> cuteafd_core::ModelAdmissionResponse {
        use cuteafd_core::{
            ModelAdmissionResponse, RemoteEngramAdmissionOutcome, RuntimeSample,
            SparkRuntimeInventory, SparkSlice,
        };
        let remote_engram = if selection.remote_engram().is_some() {
            RemoteEngramAdmissionOutcome::Accepted
        } else {
            RemoteEngramAdmissionOutcome::NotRequested
        };
        ModelAdmissionResponse { rank: 0, resident_bytes: 1 << 30,
            slices: vec![SparkSlice { unit_map: None, layer: 13, first: 0, width: 2048, stored_width: 2048,
                tiers: vec![], projection_counts: vec![] }.into()],
            runtime: SparkRuntimeInventory { detail: Default::default(), sample: RuntimeSample { device: 0, arch: "sm_121".into(),
                sms: 48, driver: "test".into(), total_bytes: 121 << 30, free_bytes: 100 << 30,
                context_bytes: 1 << 30, module_bytes: 1 << 20 },
                workspace_bytes: 1 << 28, pinned_workspace_bytes: 0 },
            mapped_ring_bytes: selection.model().unwrap().ring_bytes(selection.geometry()).unwrap() as u64,
            host_exchange_bytes: 4096 * (6144 * 2 + 8 * 8), row_indices_bytes: 4096 * 4,
            remote_engram }
    }

    #[test]
    fn pmul1x_handshake_binds_codec_rank_source_and_reply() -> Result<()> {
        use cuteafd_core::expert_geometry::{Pmul1xCodec, Pmul1xSlice, Pmul1xWidth};
        let legacy = admission_selection();
        let source = "a".repeat(64);
        let program = "c".repeat(64);
        let identity = WorkerIdentity {
            geometry: [3584, 896, 16, 3072, 93], world: 1,
            pmul1x: Some(Pmul1xSource { codec: Pmul1xCodec::Pmul1xF16, width: Pmul1xWidth::K1p5, sha256: source.clone(), abi_version: 1, program_sha256: program.clone() }),
            ..identity()
        };
        let bare = WorkerSelection::new(identity.clone(), &[13])?;
        assert!(bare.validate_handshake().is_err());
        let mut model = legacy.model().unwrap().clone();
        assert!(bare.clone().with_model(model.clone()).is_err());
        model.executions = SparkExecutions::admit(&[64], 4096, 4096, 1, &[64, 4096])?;
        model.endpoints[0].ingress = cuteafd_core::SparkIngress::Fp8K32;
        let mut short_prefill = model.clone();
        short_prefill.executions = SparkExecutions::admit(&[64], 64, 64, 2, &[64, 4096])?;
        assert!(bare.clone().with_model(short_prefill).is_err());
        let selected = bare.with_model(model)?;
        assert!(selected.validate_for(legacy.identity()).is_err());
        let mut old = selected.clone();
        old.version = VERSION;
        assert!(old.validate_for(&identity).is_err());
        let mut report = admission_report(&selected);
        assert!(validate_admission_response(&selected, 0, Some(&report)).is_err());
        report.slices = vec![cuteafd_core::RoutedSparkSlice::Pmul1x(Pmul1xSlice::for_rank(&source, &program, 13, 1, 0)?)];
        validate_admission_response(&selected, 0, Some(&report))?;
        let mut foreign = report.clone();
        foreign.slices = vec![cuteafd_core::RoutedSparkSlice::Pmul1x(Pmul1xSlice::for_rank(&"b".repeat(64), &program, 13, 1, 0)?)];
        assert!(validate_admission_response(&selected, 0, Some(&foreign)).is_err());
        foreign.slices = vec![cuteafd_core::RoutedSparkSlice::Pmul1x(Pmul1xSlice::for_rank(&source, &"d".repeat(64), 13, 1, 0)?)];
        assert!(validate_admission_response(&selected, 0, Some(&foreign)).is_err());
        report.mapped_ring_bytes = legacy.model().unwrap().ring_bytes(legacy.geometry())? as u64;
        assert!(validate_admission_response(&legacy, 0, Some(&report)).is_err());

        let mut header = crate::ExpertProtocolV2RequestHeader { request_id: 1,
            placement_version: cuteafd_core::expert_geometry::KIMI_K3_PLACEMENT_VERSION,
            layer_id: 13, row_count: 1, hidden_dim: 3584, hidden_dtype: crate::ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            hidden_row_stride_bytes: 3696, route_count: 16, row_descriptor_bytes: 40, route_bytes: 192,
            hidden_payload_bytes: 3696, flags: crate::protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16 };
        validate_endpoint_request(&selected, 0, &header)?;
        header.placement_version -= 1;
        assert!(validate_endpoint_request(&selected, 0, &header).is_err());
        header.placement_version += 1;
        header.flags |= crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32;
        assert!(validate_endpoint_request(&selected, 0, &header).is_err());
        Ok(())
    }

    #[test]
    fn pmul1x_exlr8_v4_allows_manifest_and_enforces_manifest_identity() -> Result<()> {
        use cuteafd_core::expert_geometry::{Pmul1xCodec, Pmul1xWidth};
        use cuteafd_loader_placement::plan::checkpoint::identity::ManifestIdentity;
        let legacy = admission_selection();
        let source = "a".repeat(64);
        let program = "c".repeat(64);
        let manifest_sha = "e".repeat(64);
        let coordinator = WorkerIdentity {
            geometry: [3584, 896, 16, 3072, 93],
            world: 1,
            manifest: Some(ManifestIdentity { name: "k1p5".into(), sha256: manifest_sha.clone() }),
            pmul1x: Some(Pmul1xSource {
                codec: Pmul1xCodec::Pmul1xF16,
                width: Pmul1xWidth::K1p5,
                sha256: source,
                abi_version: 1,
                program_sha256: program,
            }),
            ..identity()
        };
        let bare = WorkerSelection::new(coordinator.clone(), &[13])?;
        assert_eq!(bare.version, PMUL1X_VERSION);
        assert!(bare.validate_handshake().is_err());

        let mut model = legacy.model().unwrap().clone();
        model.executions = SparkExecutions::admit(&[64], 4096, 4096, 1, &[64, 4096])?;
        model.endpoints[0].ingress = cuteafd_core::SparkIngress::Fp8K32;
        let selected = bare.with_model(model)?;
        selected.validate_handshake()?;
        selected.validate_for(&coordinator)?;

        let encoded = serde_json::to_vec(&selected)?;
        let decoded: WorkerSelection = serde_json::from_slice(&encoded)?;
        assert_eq!(decoded, selected);
        decoded.validate_handshake()?;
        decoded.validate_for(&coordinator)?;

        // Exercise wire-frame version check and receive path with both pmul1x and manifest set.
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let mut client = TcpStream::connect(listener.local_addr()?)?;
        let (server, _) = listener.accept()?;
        write(&mut client, &Start {
            message: "worker_selection_start".into(),
            rank: 0,
            selection: selected.clone(),
            digest: selected.digest()?,
            admission_timeout_ms: 3000,
        })?;
        let received = receive_worker_selection(&server, 0, Duration::from_secs(3))?;
        assert_eq!(received, selected);
        received.validate_for(&coordinator)?;

        // Mismatched or missing worker manifest must fail closed.
        let mut worker = coordinator.clone();
        worker.manifest.as_mut().unwrap().name = "k2".into();
        assert!(decoded.validate_for(&worker).is_err());
        worker = coordinator.clone();
        worker.manifest.as_mut().unwrap().sha256 = "f".repeat(64);
        assert!(decoded.validate_for(&worker).is_err());
        worker = coordinator.clone();
        worker.manifest = None;
        assert!(decoded.validate_for(&worker).is_err());

        // Invalid manifest characters or digest must fail both construction and validation.
        for bad in [
            ManifestIdentity { name: "".into(), sha256: manifest_sha.clone() },
            ManifestIdentity { name: "../k1p5".into(), sha256: manifest_sha.clone() },
            ManifestIdentity { name: "k1p5/bad".into(), sha256: manifest_sha.clone() },
            ManifestIdentity { name: "k1p5.json".into(), sha256: manifest_sha.clone() },
            ManifestIdentity { name: "k1p5".into(), sha256: "e".repeat(63) },
            ManifestIdentity { name: "k1p5".into(), sha256: "e".repeat(65) },
            ManifestIdentity { name: "k1p5".into(), sha256: "g".repeat(64) },
        ] {
            let mut bad_identity = coordinator.clone();
            bad_identity.manifest = Some(bad.clone());
            assert!(WorkerSelection::new(bad_identity.clone(), &[13]).is_err(), "accepted {bad:?}");
            let mut bad_selection = decoded.clone();
            bad_selection.identity.manifest = Some(bad.clone());
            let err = bad_selection.validate_for(&bad_identity).unwrap_err();
            assert!(err.to_string().contains("invalid worker manifest identity"), "unexpected error for {bad:?}: {err:#}");
        }
        Ok(())
    }

    #[test]
    fn endpoint_ring_depth_contract_matches_planner_and_seals_each_endpoint() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkRings};
        use cuteafd_loader_placement::placement::SparkWorkingSet;
        let mut selection = admission_selection();
        let model = selection.model.as_mut().unwrap();
        let endpoint = model.endpoints[0];
        model.endpoints = vec![endpoint, endpoint, SparkEndpoint { ring_depth: Some(2), ..endpoint }];
        selection.validate()?;
        let roundtrip: WorkerSelection = serde_json::from_slice(&serde_json::to_vec(&selection)?)?;
        assert_eq!(roundtrip, selection);
        let model = selection.model().unwrap();
        let working = SparkWorkingSet { spark_layers: vec![13], spark_ranks: 1, ..Default::default() };
        let planned = working.rank_endpoints_io(0, selection.geometry(), &model.endpoints, model.rings)?;
        let installed = InstalledModelAdmission::new(0, selection.clone(), Some(admission_report(&selection)))?;
        let mut actual_bytes = 0;
        for (index, depth) in [8, 8, 2].into_iter().enumerate() {
            let lease = installed.reserve_endpoint(Some(index as u32))?.unwrap();
            let (endpoint, rings) = lease.contract();
            assert_eq!(rings, SparkRings { depth, ..model.rings });
            let (request, response) = endpoint.wire_bytes(selection.geometry()).unwrap();
            actual_bytes += crate::verbs_host_persistent_ring_bytes(rings.max_frame_bytes,
                request, response, rings.slot_bytes, rings.alignment, rings.depth)?;
        }
        assert_eq!(actual_bytes as u64, planned.mapped_rings);
        assert_eq!(actual_bytes, model.ring_bytes(selection.geometry())?);
        let mut changed = selection.clone();
        changed.model.as_mut().unwrap().endpoints[2].ring_depth = Some(8);
        assert_ne!(changed.digest()?, selection.digest()?);
        for depth in [0, 9, usize::MAX] {
            changed.model.as_mut().unwrap().endpoints[2].ring_depth = Some(depth);
            assert!(changed.validate().is_err());
            let model = changed.model().unwrap();
            assert!(working.rank_endpoints_io(0, selection.geometry(), &model.endpoints, model.rings).is_err());
        }
        Ok(())
    }

    #[test]
    fn explicit_endpoint_identity_preserves_mixed_depth_across_reconnect() -> Result<()> {
        let mut selection = admission_selection();
        let model = selection.model.as_mut().unwrap();
        let endpoint = model.endpoints[0];
        model.endpoints = vec![endpoint, endpoint,
            cuteafd_core::SparkEndpoint { ring_depth: Some(2), ..endpoint }];
        let installed = InstalledModelAdmission::new(0, selection.clone(), Some(admission_report(&selection)))?;
        let owner = TestPeerOwner::bind(1)?;
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        seals().lock().unwrap().insert(peer, PeerSeal { digest: selection.digest()?,
            admission: None, worker_session_id: None, endpoints: installed.endpoints.clone() });
        let header = crate::ExpertProtocolV2RequestHeader {
            request_id: 1, placement_version: 1, layer_id: 13, row_count: 80,
            hidden_dim: 6144, hidden_dtype: crate::ExpertV2Dtype::Bf16,
            hidden_row_stride_bytes: 12288, route_count: 640, row_descriptor_bytes: 40,
            route_bytes: 12, hidden_payload_bytes: 80 * 12288, flags: 0,
        };
        // Prefill connects first while both decode endpoints are still free.
        let prefill = reserve_peer_endpoint(peer, &session(&header), Some(4096), Some(2))?.unwrap();
        assert_eq!((prefill.index(), prefill.contract().1.depth), (2, 2));
        let first = reserve_peer_endpoint(peer, &session(&header), Some(4096), Some(0))?.unwrap();
        assert_eq!((first.index(), first.contract().1.depth), (0, 8));
        // A busy explicit identity must not fall back to the free second lane.
        assert!(reserve_peer_endpoint(peer, &session(&header), Some(4096), Some(2)).is_err());
        let second = reserve_peer_endpoint(peer, &session(&header), Some(4096), None)?.unwrap();
        assert_eq!((second.index(), second.contract().1.depth), (1, 8));
        drop(first);
        drop(prefill);
        let reconnected = reserve_peer_endpoint(peer, &session(&header), Some(4096), Some(2))?.unwrap();
        assert_eq!((reconnected.index(), reconnected.contract().1.depth), (2, 2));
        drop(reconnected);
        assert!(reserve_peer_endpoint(peer, &session(&header), Some(4097), Some(2)).is_err());
        assert!(reserve_peer_endpoint(peer, &session(&header), None, Some(3)).is_err());
        let mut invalid = header.clone();
        invalid.row_count = 81;
        assert!(reserve_peer_endpoint(peer, &session(&invalid), None, Some(2)).is_err());
        invalid = header.clone();
        invalid.layer_id = 12;
        let layer_free = reserve_peer_endpoint(peer, &session(&invalid), None, Some(2))?.unwrap();
        assert!(layer_free.validate_request(&invalid).is_err());
        drop(layer_free);
        drop(second);
        let _bound = listener.try_clone()?;
        drop(owner);
        assert!(reserve_peer_endpoint(peer, &session(&header), None, Some(2)).is_err());
        assert!(reserve_peer_endpoint(peer, &session(&header), None, None)?.is_none());
        Ok(())
    }

    #[test]
    fn native_endpoint_accepts_both_row_types_but_not_other_dtypes_or_layers() -> Result<()> {
        let mut selection = admission_selection();
        selection.model.as_mut().unwrap().endpoints[0].ingress = cuteafd_core::SparkIngress::Native;
        selection.validate()?;
        let mut header = crate::ExpertProtocolV2RequestHeader {
            request_id: 1, placement_version: 1, layer_id: 13, row_count: 4096,
            hidden_dim: 6144, hidden_dtype: crate::ExpertV2Dtype::Bf16,
            hidden_row_stride_bytes: 12288, route_count: 4096 * 8, row_descriptor_bytes: 40,
            route_bytes: 12, hidden_payload_bytes: 4096 * 12288, flags: 0,
        };
        for dtype in [crate::ExpertV2Dtype::Bf16, crate::ExpertV2Dtype::Fp8E4m3Ue8m0K32] {
            header.hidden_dtype = dtype;
            validate_endpoint_request(&selection, 0, &header)?;
        }
        for dtype in [crate::ExpertV2Dtype::F16, crate::ExpertV2Dtype::F32, crate::ExpertV2Dtype::Fp8Debug] {
            header.hidden_dtype = dtype;
            assert!(validate_endpoint_request(&selection, 0, &header).is_err());
        }
        header.hidden_dtype = crate::ExpertV2Dtype::Bf16;
        header.layer_id = 14;
        assert!(validate_endpoint_request(&selection, 0, &header).is_err());
        header.layer_id = 13;
        header.row_count = 4097;
        assert!(validate_endpoint_request(&selection, 0, &header).is_err());
        Ok(())
    }

    #[test]
    fn endpoint_identity_capacity_ingress_and_lifetime_are_sealed() -> Result<()> {
        let selection = admission_selection();
        let installed = InstalledModelAdmission::new(0, selection.clone(), Some(admission_report(&selection)))?;
        assert!(installed.reserve_endpoint(None).is_err());
        assert!(installed.reserve_endpoint(Some(1)).is_err());
        let lease = installed.reserve_endpoint(Some(0))?.unwrap();
        assert!(installed.reserve_endpoint(Some(0)).is_err());
        let mut header = crate::ExpertProtocolV2RequestHeader {
            request_id: 1, placement_version: 1, layer_id: 13, row_count: 80,
            hidden_dim: 6144, hidden_dtype: crate::ExpertV2Dtype::Bf16,
            hidden_row_stride_bytes: 12288, route_count: 640, row_descriptor_bytes: 40,
            route_bytes: 12, hidden_payload_bytes: 80 * 12288, flags: 0,
        };
        lease.validate_request(&header)?;
        header.row_count = 81;
        assert!(lease.validate_request(&header).is_err());
        header.hidden_dtype = crate::ExpertV2Dtype::Fp8E4m3Ue8m0K32;
        lease.validate_request(&header)?;
        header.row_count = 4097;
        assert!(lease.validate_request(&header).is_err());
        header.row_count = 80;
        header.layer_id = 14;
        assert!(lease.validate_request(&header).is_err());
        header.layer_id = 13;
        header.hidden_dim = 5120;
        assert!(lease.validate_request(&header).is_err());
        header.hidden_dim = 6144;
        header.route_count = 641;
        assert!(lease.validate_request(&header).is_err());
        drop(lease);
        drop(installed.reserve_endpoint(Some(0))?);
        Ok(())
    }

    #[test]
    fn sparse_installed_layers_are_exact_and_gaps_reject_requests() -> Result<()> {
        let mut selection = admission_selection();
        selection.ranges = WorkerSelection::new(selection.identity.clone(), &[13, 15, 20])?.ranges;
        let mut report = admission_report(&selection);
        let slice = report.slices[0].legacy().unwrap().clone();
        report.slices = selection.layers().into_iter().map(|layer| cuteafd_core::SparkSlice { unit_map: None,
            layer: layer as u32, ..slice.clone()
        }.into()).collect();
        let installed = InstalledModelAdmission::new(0, selection.clone(), Some(report.clone()))?;
        assert_eq!(installed.selection().layers(), vec![13, 15, 20]);
        let lease = installed.reserve_endpoint(Some(0))?.unwrap();
        let mut header = crate::ExpertProtocolV2RequestHeader {
            request_id: 1, placement_version: 1, layer_id: 13, row_count: 1,
            hidden_dim: 6144, hidden_dtype: crate::ExpertV2Dtype::Bf16,
            hidden_row_stride_bytes: 12288, route_count: 8, row_descriptor_bytes: 40,
            route_bytes: 12, hidden_payload_bytes: 12288, flags: 0,
        };
        for layer in [13, 15, 20] {
            header.layer_id = layer;
            lease.validate_request(&header)?;
        }
        for layer in [12, 14, 16, 19, 21] {
            header.layer_id = layer;
            assert!(lease.validate_request(&header).is_err());
        }
        report.slices[1].legacy_mut().unwrap().layer = 14;
        assert!(InstalledModelAdmission::new(0, selection, Some(report)).is_err());
        Ok(())
    }

    #[test]
    fn coordinator_endpoint_credit_survives_selection_replay() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        std::thread::scope(|scope| -> Result<()> {
            let server = scope.spawn(|| -> Result<()> {
                let installed = InstalledModelAdmission::new(0, selection.clone(), Some(report))?;
                for _ in 0..2 {
                    let mut stream = accept_test_connection(listener, Duration::from_secs(10))?;
                    let received = receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
                    ensure!(received == selection);
                    installed.acknowledge(&mut stream)?;
                }
                Ok(())
            });
            select_model_admission(&[peer], &selection, Duration::from_secs(3))?;
            let header = crate::ExpertProtocolV2RequestHeader {
                request_id: 1, placement_version: 1, layer_id: 13, row_count: 80,
                hidden_dim: 6144, hidden_dtype: crate::ExpertV2Dtype::Bf16,
                hidden_row_stride_bytes: 12288, route_count: 640, row_descriptor_bytes: 40,
                route_bytes: 12, hidden_payload_bytes: 80 * 12288, flags: 0,
            };
            let lease = reserve_peer_endpoint(peer, &session(&header), Some(4096), None)?.unwrap();
            assert_eq!(lease.index(), 0);
            assert!(reserve_peer_endpoint(peer, &session(&header), Some(4096), None).is_err());
            select_model_admission(&[peer], &selection, Duration::from_secs(3))?;
            assert!(reserve_peer_endpoint(peer, &session(&header), Some(4096), None).is_err());
            drop(lease);
            assert!(reserve_peer_endpoint(peer, &session(&header), Some(4096), None)?.is_some());
            assert!(reserve_peer_endpoint(peer, &session(&header), Some(4097), None).is_err());
            server.join().unwrap()?;
            Ok(())
        })
    }

    #[test]
    fn step5_two_rank_two_lane_clients_replay_admission_and_retained_endpoint_credit() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkIngress, ExpertGeometry};
        use std::sync::atomic::Ordering;
        let geometry = ExpertGeometry::STEP5;
        let endpoint = SparkEndpoint { ring_depth: None, capacity: 640, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
        let rings = admission_selection().model().unwrap().rings;
        for clients in [0, 9, usize::MAX] {
            assert!(ModelAdmission::for_clients(geometry, endpoint, rings, clients, executions(80, 640, 640, 1)).is_err());
        }
        for clients in [1, 2, 4] {
            let model = ModelAdmission::for_clients(geometry, endpoint, rings, clients, executions(80, 640, 640, 1))?;
            assert_eq!(model.ring_bytes(geometry)?, clients * 134217728);
            let selection = WorkerSelection::new(WorkerIdentity {
                checkpoint: "0".repeat(64), manifest: None, pmul1x: None,
                geometry: [4096, 352, 8, 1536, 91], world: 6,
            }, &(3..91).collect::<Vec<_>>())?.with_model(model)?;
            let mut reports = Vec::new();
            for rank in 0..6 {
                let mut report = admission_report(&selection);
                report.rank = rank;
                report.resident_bytes = 100965469184;
                report.runtime.workspace_bytes = 199584768;
                report.slices = (3..91).map(|layer| cuteafd_core::SparkSlice {
                    layer, first: rank * 256, width: 256, stored_width: 256,
                    unit_map: None, tiers: vec![], projection_counts: vec![],
                }.into()).collect();
                report.host_exchange_bytes = 640 * (4096 * 2 + 8 * 8);
                report.row_indices_bytes = 640 * 4;
                reports.push(report);
            }
            let owner = TestPeerOwner::bind(6)?;
            let peers = &owner.peers;
            std::thread::scope(|scope| -> Result<()> {
                let mut servers = Vec::new();
                for (rank, (listener, report)) in owner.listeners.iter().zip(reports).enumerate() {
                    let selection = selection.clone();
                    servers.push(scope.spawn(move || -> Result<()> {
                        let installed = InstalledModelAdmission::new(rank, selection.clone(), Some(report))?;
                        for _ in 0..3 {
                            let mut stream = accept_test_connection(listener, Duration::from_secs(10))?;
                            assert_eq!(receive_worker_selection(&stream, rank, Duration::from_secs(5))?, selection);
                            installed.acknowledge(&mut stream)?;
                        }
                        Ok(())
                    }));
                }
                select_model_admission(peers, &selection, Duration::from_secs(5))?;
                for (rank, &peer) in peers.iter().enumerate() {
                    let receipt = peer_ring_admission(peer).context("missing sealed ring receipt")?;
                    let (session, ready) = peer_ready_snapshot(peer).context("missing sealed Ready")?;
                    assert_eq!(session, peer_worker_session_id(peer)?);
                    assert_eq!(ready.rank as usize, rank);
                    assert_eq!(ready.mapped_ring_bytes, clients as u64 * 134217728);
                    assert_eq!(receipt["rank"], rank);
                    assert_eq!(receipt["world"], 6);
                    assert_eq!(receipt["selection"], selection.digest()?);
                    assert_eq!(receipt["mapped_ring_bytes"], clients * 134217728);
                    assert_eq!(receipt["endpoints"].as_array().unwrap().len(), clients);
                    assert_eq!(receipt["rings"]["depth"], 8);
                }
                for required in [1, 2, 4] {
                    assert_eq!(require_peer_clients(peers, endpoint, required).is_ok(), clients >= required);
                }
                for peer in peers {
                    assert_eq!(seals().lock().unwrap()[peer].endpoints.used.load(Ordering::Acquire), 0);
                }
                let mut header = crate::ExpertProtocolV2RequestHeader {
                    request_id: 4, placement_version: 17, layer_id: 3, row_count: 640,
                    hidden_dim: 4096, hidden_dtype: crate::ExpertV2Dtype::Bf16,
                    hidden_row_stride_bytes: 8192, route_count: 5120,
                    row_descriptor_bytes: 40, route_bytes: 12,
                    hidden_payload_bytes: 640 * 8192,
                    flags: crate::protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
                };
                let first = peers.iter().map(|&peer| reserve_peer_endpoint(peer, &session(&header), None, None)
                    .map(|lease| lease.unwrap())).collect::<Result<Vec<_>>>()?;
                // Rank0's layer3 wave has completed, but its persistent QPs live.
                header.layer_id = 7;
                header.request_id = 8;
                select_model_admission(peers, &selection, Duration::from_secs(5))?;
                for &peer in peers {
                    let seals = seals().lock().unwrap();
                    let endpoints = &seals[&peer].endpoints;
                    assert_eq!(endpoints.used.load(Ordering::Acquire).count_ones(), 1);
                    validate_endpoint_request(&selection, 0, &header)?;
                }
                let mut remaining = Vec::new();
                for index in 1..clients {
                    header.request_id += 1;
                    for &peer in peers {
                        let lease = reserve_peer_endpoint(peer, &session(&header), None, None)?.expect("typed endpoint lease");
                        assert_eq!(lease.index(), u32::try_from(index)?);
                        remaining.push(lease);
                    }
                }
                select_model_admission(peers, &selection, Duration::from_secs(5))?;
                for &peer in peers {
                    assert_eq!(seals().lock().unwrap()[&peer].endpoints.used.load(Ordering::Acquire).count_ones(), clients as u32);
                    let error = reserve_peer_endpoint(peer, &session(&header), None, None).err().expect("endpoint exhaustion");
                    assert!(error.to_string().contains("has no free ModelAdmission endpoint for capacity None / Bf16"));
                }
                for server in servers { server.join().unwrap()?; }
                drop(remaining);
                drop(first);
                for &peer in peers {
                    assert_eq!(seals().lock().unwrap()[&peer].endpoints.used.load(Ordering::Acquire), 0);
                    let lease = reserve_peer_endpoint(peer, &session(&header), None, None)?.expect("released endpoint reusable");
                    assert_eq!(lease.index(), 0);
                    drop(lease);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn installed_report_replay_preserves_measured_bytes() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let installed = InstalledModelAdmission::new(0, selection.clone(), Some(report.clone()))?;
        for _ in 0..2 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let mut client = TcpStream::connect(listener.local_addr()?)?;
            let (mut server, _) = listener.accept()?;
            installed.acknowledge_repeat(&mut server, serde_json::to_value(Start {
                message: "worker_selection_start".into(), rank: 0,
                selection: selection.clone(), digest: selection.digest()?, admission_timeout_ms: 5000,
            })?)?;
            let ready: Ready = read(&mut client)?;
            assert_eq!(ready.admission, Some(report.clone()));
        }
        let mut changed = selection.clone();
        changed.model.as_mut().unwrap().endpoints[0].ingress = cuteafd_core::SparkIngress::Fp8K32;
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let _client = TcpStream::connect(listener.local_addr()?)?;
        let (mut server, _) = listener.accept()?;
        assert!(installed.acknowledge_repeat(&mut server, serde_json::to_value(Start {
            message: "worker_selection_start".into(), rank: 0,
            digest: changed.digest()?, selection: changed, admission_timeout_ms: 5000,
        })?).is_err());
        Ok(())
    }

    #[test]
    fn v41_spark_native_reports_follow_installed_decode_contract() -> Result<()> {
        use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings, V41_VERIFY_ROWS};
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let verify = V41_VERIFY_ROWS as u32;
        for (tp, role) in [(3u8, "spark_tp3"), (4, "spark"), (6, "spark_tp6"), (8, "spark_tp8")] {
            let exports = cuteafd_core::mxfp4_layouts::native_export_capacities("v41", role);
            let identity = WorkerIdentity {
                geometry: [geometry.hidden, geometry.experts, geometry.topk, geometry.intermediate, geometry.layers],
                world: u32::from(tp), ..identity()
            };
            let model = ModelAdmission::new(vec![
                SparkEndpoint { capacity: verify, ingress: SparkIngress::Bf16, ring_depth: None, partial_reply_bytes: None },
                SparkEndpoint { capacity: verify, ingress: SparkIngress::Bf16, ring_depth: None, partial_reply_bytes: None },
                SparkEndpoint { capacity: 2752, ingress: SparkIngress::Bf16, ring_depth: None, partial_reply_bytes: None },
            ], SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 },
                SparkExecutions::admit(&[verify, verify], 2752, 2752, 3, &exports.capacities)?)?;
            let loaded = WorkerSelection::new(identity.clone(), &[13])?.with_model(model)?;
            let variants = |grouped| [1, grouped, 4096].into_iter().map(|capacity|
                InstalledExpertVariant::from_queries(capacity, |_| Ok(16))).collect::<Result<Vec<_>>>();
            // TP3 groups decode at V41_VERIFY_ROWS; wide native roles at m256.
            let grouped = *exports.decode.last().unwrap() as usize;
            assert_eq!(grouped, if tp == 3 { V41_VERIFY_ROWS } else { cuteafd_core::V41_SPARK_MAX_DECODE_ROWS });
            let selector = ExpertGroupingSelector::Native { exports };
            let reports = (0..usize::from(tp)).map(|rank| InstalledExpertGrouping::new(
                loaded.clone(), rank, 2752, selector.clone(), variants(grouped)?))
                .collect::<Result<Vec<_>>>()?;
            InstalledExpertGrouping::validate_ranks(&reports)?;
            let encoded = serde_json::to_value(&reports[0])?;
            let restored: InstalledExpertGrouping = serde_json::from_value(encoded.clone())?;
            restored.validate_for(&identity, 0, V41_VERIFY_ROWS, 13..14)?;
            assert_eq!(restored, reports[0]);
            for bad in [16, 64, 80, 128, 256].into_iter().filter(|&bad| bad != grouped) {
                assert!(InstalledExpertGrouping::new(loaded.clone(), 0, 2752,
                    selector.clone(), variants(bad)?).is_err(), "TP{tp} accepted m{bad}");
            }
            let mut malformed = encoded;
            malformed["selector"]["native"]["exports"]["decode"] = serde_json::json!([1, 80]);
            let malformed: InstalledExpertGrouping = serde_json::from_value(malformed)?;
            assert!(malformed.validate_for(&identity, 0, V41_VERIFY_ROWS, 13..14).is_err());
        }
        Ok(())
    }

    #[test]
    fn native_compiled_capacity_covers_live_but_does_not_admit_extra_rows() -> Result<()> {
        let mut selection = admission_selection();
        let model = selection.model.as_mut().unwrap();
        model.executions = SparkExecutions::admit(&[80], 2048, 2048, 1, &[1, 80, 4096])?;
        model.endpoints[0].capacity = 2048;
        selection.validate()?;
        let variants = [1, 80, 4096].into_iter().map(|capacity|
            InstalledExpertVariant::from_queries(capacity, |_| Ok(16))).collect::<Result<Vec<_>>>()?;
        let report = InstalledExpertGrouping::new(selection.clone(), 0, 2048,
            native_selector(), variants.clone())?;
        assert!(report.group_rows(2048).is_ok());
        assert!(report.group_rows(2049).is_err());
        assert!(InstalledExpertGrouping::new(selection.clone(), 0, 4096,
            native_selector(), variants.clone()).is_err());
        selection.model.as_mut().unwrap().executions.prefill.compiled_capacity = 1024;
        assert!(selection.validate().is_err());
        selection.model.as_mut().unwrap().executions.prefill.compiled_capacity = 2048;
        assert!(InstalledExpertGrouping::new(selection, 0, 2048,
            native_selector(), variants).is_err());
        Ok(())
    }

    #[test]
    fn multiunit_endpoint_storage_never_authorizes_an_oversized_kernel_request() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let rings = SparkRings { max_frame_bytes: 128 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        for (unit, endpoint_rows) in [(1024, 3072), (2752, 2752), (4096, 4096)] {
            let mut selection = admission_selection();
            let endpoint = SparkEndpoint { ring_depth: None, capacity: endpoint_rows, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
            let model = ModelAdmission::for_clients(selection.geometry(), endpoint, rings, 2,
                executions(80, unit, unit, 3))?;
            assert_eq!((model.capacity(), model.compiled_capacity()), (unit, cuteafd_core::covering_export(&cuteafd_core::EXL3_CAPACITIES, unit).unwrap()));
            assert_eq!(model.endpoints, [endpoint, endpoint]);
            if endpoint_rows > unit {
                let mut invalid = model.clone();
                invalid.executions.prefill.buffered_units = 2;
                assert!(invalid.validate(selection.geometry()).is_err());
            }
            selection.model = Some(model);
            let mut header = crate::ExpertProtocolV2RequestHeader {
                request_id: 1, placement_version: 17, layer_id: 13, row_count: unit,
                hidden_dim: 6144, hidden_dtype: crate::ExpertV2Dtype::Bf16,
                hidden_row_stride_bytes: 12288, route_count: unit * 8,
                row_descriptor_bytes: 40, route_bytes: 12, hidden_payload_bytes: u64::from(unit) * 12288,
                flags: crate::protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
            };
            validate_endpoint_request(&selection, 0, &header)?;
            header.row_count += 1;
            assert!(validate_endpoint_request(&selection, 0, &header).is_err());
        }
        let selection = admission_selection();
        let span = SparkEndpoint { ring_depth: None, capacity: 8256, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
        assert!(ModelAdmission::for_clients(selection.geometry(), span, rings, 2, executions(80, 4096, 2752, 3)).is_err(),
            "a whole three-unit lane span is not a legal per-request endpoint");
        Ok(())
    }

    #[test]
    fn model_admission_capacity_equals_the_largest_endpoint() {
        let selection = admission_selection();
        let mut admission = selection.model().unwrap().clone();
        admission.validate(selection.geometry()).unwrap();
        admission.endpoints.push(cuteafd_core::SparkEndpoint { ring_depth: None,
            capacity: 80, ingress: cuteafd_core::SparkIngress::Bf16, partial_reply_bytes: None });
        admission.validate(selection.geometry()).unwrap();
        admission.endpoints[0].capacity = 128;
        let error = admission.validate(selection.geometry()).unwrap_err().to_string();
        assert!(error.contains("prefill unit 4096"), "{error}");
        assert!(error.contains("endpoint capacity 128"), "{error}");
        admission.executions = executions(80, 128, 128, 1);
        admission.validate(selection.geometry()).unwrap();
        admission.executions = executions(80, 80, 80, 1);
        let error = admission.validate(selection.geometry()).unwrap_err().to_string();
        assert!(error.contains("prefill unit 80"), "{error}");
        assert!(error.contains("endpoint capacity 128"), "{error}");
    }

    #[test]
    fn model_admission_is_sealed_and_requires_an_exact_response() {
        let selection = admission_selection();
        let report = admission_report(&selection);
        validate_admission_response(&selection, 0, Some(&report)).unwrap();
        assert!(validate_admission_response(&selection, 0, None).is_err());
        assert!(validate_admission_response(&selection, 1, Some(&report)).is_err());
        let bare = WorkerSelection::new(WorkerIdentity { world: 1, ..identity() }, &[13]).unwrap();
        assert_ne!(selection.digest().unwrap(), bare.digest().unwrap());
        assert!(validate_admission_response(&bare, 0, Some(&report)).is_err());
        for mutate in [0, 1, 2, 3] {
            let mut changed = report.clone();
            match mutate {
                0 => changed.mapped_ring_bytes += 1,
                1 => changed.slices[0].legacy_mut().unwrap().layer = 14,
                2 => changed.slices[0].legacy_mut().unwrap().stored_width = 128,
                _ => changed.slices[0].legacy_mut().unwrap().first = 1,
            }
            assert!(validate_admission_response(&selection, 0, Some(&changed)).is_err());
        }
    }

    #[test]
    fn selection_send_overlaps_load_and_wait_seals_only_valid_replies() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        let (loaded_tx, loaded_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| -> Result<()> {
            let worker_selection = &selection;
            let worker_report = &report;
            let worker = scope.spawn(move || -> Result<()> {
                let mut stream = accept_test_connection(listener, Duration::from_secs(10))?;
                let received = receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
                // The coordinator can finish an independent load before Ready.
                ensure!(&received == worker_selection);
                loaded_rx.recv_timeout(Duration::from_secs(3))?;
                acknowledge_model_admission(&mut stream, 0, &received, Some(worker_report))
            });
            let pending = start_model_admission(&[peer], &selection, Duration::from_secs(3))?;
            assert!(peer_selection_digest(peer)?.is_none());
            loaded_tx.send(())?;
            assert_eq!(pending.wait()?, [report.clone()]);
            worker.join().unwrap()?;
            Ok(())
        })?;
        assert_eq!(peer_selection_digest(peer)?, Some(selection.digest()?));
        Ok(())
    }

    #[test]
    fn abandoned_selection_closes_control_without_waiting_for_ready() -> Result<()> {
        let owner = TestPeerOwner::bind(1)?;
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        let pending = start_model_admission(&[peer], &admission_selection(), Duration::from_secs(3))?;
        let (mut stream, _) = listener.accept()?;
        receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
        drop(pending);
        let mut byte = [0];
        assert_eq!(stream.read(&mut byte)?, 0);
        assert!(peer_selection_digest(peer)?.is_none());
        Ok(())
    }

    fn accept_request(listener: &TcpListener) -> Result<(TcpStream, WorkerSelection)> {
        let stream = accept_test_connection(listener, Duration::from_secs(10))?;
        let selection = receive_worker_selection(&stream, 0, Duration::from_secs(10))?;
        Ok((stream, selection))
    }

    /// Linux's listen(0) has one pending place. Whoever holds it keeps every later connection waiting.
    fn one_place() -> Result<TcpListener> {
        let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
        socket.bind(&"127.0.0.1:0".parse::<SocketAddr>()?.into())?;
        socket.listen(0)?;
        Ok(TcpListener::from(socket))
    }

    fn take_place(listener: &TcpListener) -> Result<TcpStream> {
        Ok(TcpStream::connect_timeout(&listener.local_addr()?, Duration::from_secs(1))?)
    }

    fn selection_for_two() -> Result<WorkerSelection> {
        WorkerSelection::new(identity(), &[13])?.with_model(admission_selection().model().context("model")?.clone())
    }

    /// A selection for two ranks, a worker that listens and one that takes no connection yet.
    fn one_of_two_reachable() -> Result<(WorkerSelection, TestPeerOwner, TcpListener, TcpStream)> {
        let full = one_place()?;
        let queued = take_place(&full)?;
        Ok((selection_for_two()?, TestPeerOwner::bind(1)?, full, queued))
    }

    #[test]
    fn an_unreachable_spark_leaves_the_others_without_a_request() -> Result<()> {
        let (selection, owner, full, _queued) = one_of_two_reachable()?;
        let peers = [owner.peers[0], full.local_addr()?];
        let error = start_model_admission(&peers, &selection, Duration::from_millis(600)).err().context("started")?;
        assert!(format!("{error:#}").contains(&format!("Spark rank 1 ({})", peers[1])), "{error:#}");
        assert!(accept_request(&owner.listeners[0]).unwrap_err().is::<NoRequest>());
        Ok(())
    }

    #[test]
    fn a_connection_that_waited_long_for_another_spark_is_opened_again() -> Result<()> {
        let (selection, owner, full, queued) = one_of_two_reachable()?;
        let peers = [owner.peers[0], full.local_addr()?];
        std::thread::scope(|scope| -> Result<()> {
            let start = scope.spawn(|| start_model_admission_reopening(&peers, &selection, Duration::from_secs(30),
                Duration::from_millis(100)));
            // Blocks until the coordinator gives this connection up.
            assert!(accept_request_after(&owner.listeners[0], || {
                std::thread::sleep(Duration::from_millis(300));
                drop(full.accept()?);
                Ok(())
            })?.is::<NoRequest>());
            assert_eq!(accept_request(&owner.listeners[0])?.1, selection);
            drop(start.join().unwrap()?);
            Ok(())
        })?;
        drop(queued);
        Ok(())
    }

    #[test]
    fn a_connection_that_cannot_be_opened_again_leaves_every_spark_without_a_request() -> Result<()> {
        let selection = selection_for_two()?;
        let (first, second) = (one_place()?, one_place()?);
        let peers = [first.local_addr()?, second.local_addr()?];
        let _queued = take_place(&second)?;
        std::thread::scope(|scope| -> Result<()> {
            let start = scope.spawn(|| start_model_admission_reopening(&peers, &selection, Duration::from_secs(4),
                Duration::from_millis(200)));
            // The first Spark is connected and then takes no other connection. When the second one can
            // be reached at last, the first one's connection is too old and can't be opened again.
            let _old = accept_test_connection(&first, Duration::from_secs(10))?;
            let _taken = take_place(&first)?;
            std::thread::sleep(Duration::from_millis(400));
            drop(second.accept()?);
            assert!(accept_request(&second).unwrap_err().is::<NoRequest>());
            let error = start.join().unwrap().err().context("started")?;
            assert!(format!("{error:#}").contains(&format!("Spark rank 0 ({})", peers[0])), "{error:#}");
            Ok(())
        })
    }

    fn accept_request_after(listener: &TcpListener, meanwhile: impl FnOnce() -> Result<()>) -> Result<anyhow::Error> {
        let stream = accept_test_connection(listener, Duration::from_secs(10))?;
        meanwhile()?;
        receive_worker_selection(&stream, 0, Duration::from_secs(10)).err().context("got a request")
    }

    /// A start fails after Ready, when a card or link of the coordinator fails. The worker keeps what it
    /// loaded: it serves the same selection again and tells a start with another one what to do.
    #[test]
    fn after_ready_a_worker_serves_its_selection_again_and_refuses_another() -> Result<()> {
        let selection = admission_selection();
        let other = WorkerSelection::new(selection.identity().clone(), &[14])?
            .with_model(selection.model().context("model")?.clone())?;
        let installed = InstalledModelAdmission::new(0, selection.clone(), Some(admission_report(&selection)))?;
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| -> Result<Vec<String>> {
                let (mut first, _) = accept_request(listener)?;
                installed.acknowledge(&mut first)?;
                (0..2).map(|_| {
                    let stream = accept_test_connection(listener, Duration::from_secs(10))?;
                    let result = crate::LocalVerbsExpertConnection::accept_with_selection(stream, 4096, false,
                        crate::RingBudget::new(0), Some(&installed));
                    Ok(format!("{:#}", result.err().context("opened a link")?))
                }).collect()
            });
            // Each start is a coordinator process of its own, which knows nothing of the one before.
            let start = |selection: &WorkerSelection| -> Result<()> {
                let result = start_model_admission(&[peer], selection, Duration::from_secs(10))?.wait();
                seals().lock().unwrap().remove(&peer);
                result.map(drop)
            };
            start(&selection)?;
            let error = start(&other).err().context("loaded another selection")?;
            assert!(error.is::<WorkerSelectionRejected>(), "{error:#}");
            assert!(format!("{error:#}").contains("holds the layers of another start")
                && format!("{error:#}").contains("./stop.sh"), "{error:#}");
            start(&selection)?;
            let replies = worker.join().unwrap()?;
            assert!(replies[0].contains("holds the layers of another start"), "{replies:?}");
            assert_eq!(replies[1], WorkerSelectionOnly.to_string());
            Ok(())
        })
    }

    #[test]
    fn malformed_ready_never_publishes_peer_seal() -> Result<()> {
        let selection = admission_selection();
        let owner = TestPeerOwner::bind(1)?;
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        let pending = start_model_admission(&[peer], &selection, Duration::from_secs(3))?;
        let (mut stream, _) = listener.accept()?;
        receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
        write(&mut stream, &Ready { message: "worker_selection_ready".into(), rank: 1,
            selection: selection.clone(), digest: selection.digest()?,
            admission: Some(admission_report(&selection)), worker_session_id: None })?;
        assert!(pending.wait().is_err());
        assert!(peer_selection_digest(peer)?.is_none());
        Ok(())
    }

    #[test]
    fn reduced_worker_endpoints_or_ring_report_fail_before_peer_seal() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkIngress};
        let mut selection = admission_selection();
        let geometry = selection.geometry();
        selection.model = Some(ModelAdmission::for_clients(geometry,
            SparkEndpoint { ring_depth: None, capacity: 640, ingress: SparkIngress::Bf16, partial_reply_bytes: None },
            selection.model().unwrap().rings, 2, executions(80, 640, 640, 1))?);
        for shrink_selection in [true, false] {
            let owner = TestPeerOwner::bind(1)?;
            let listener = &owner.listeners[0];
            let peer = owner.peers[0];
            let pending = start_model_admission(&[peer], &selection, Duration::from_secs(3))?;
            let (mut stream, _) = listener.accept()?;
            receive_worker_selection(&stream, 0, Duration::from_secs(3))?;
            let mut echoed = selection.clone();
            let mut report = admission_report(&selection);
            if shrink_selection {
                echoed.model.as_mut().unwrap().endpoints.pop();
                report.mapped_ring_bytes = echoed.model().unwrap().ring_bytes(geometry)? as u64;
            } else { report.mapped_ring_bytes /= 2; }
            write(&mut stream, &Ready { message: "worker_selection_ready".into(), rank: 0,
                digest: echoed.digest()?, selection: echoed, admission: Some(report), worker_session_id: None })?;
            assert!(pending.wait().is_err());
            assert!(peer_selection_digest(peer)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn model_admission_returns_rank_reports_and_rejects_changed_reconnect() {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1).unwrap();
        let listener = &owner.listeners[0];
        let peer = owner.peers[0];
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for changed in [false, false, true] {
                    let mut stream = accept_test_connection(listener, Duration::from_secs(10)).unwrap();
                    let received = receive_worker_selection(&stream, 0, Duration::from_secs(3)).unwrap();
                    let mut response = report.clone();
                    if changed { response.runtime.workspace_bytes += 1; }
                    acknowledge_model_admission(&mut stream, 0, &received, Some(&response)).unwrap();
                }
            });
            for _ in 0..2 {
                let reports = select_model_admission(&[peer], &selection, Duration::from_secs(3)).unwrap();
                assert_eq!(reports, [report.clone()]);
            }
            assert!(select_model_admission(&[peer], &selection, Duration::from_secs(3)).is_err());
        });
    }

    /// Test hook: shrink the per-attempt `Ready` bound so a lost reply shows in ms.
    fn shrunk(pending: PendingModelAdmission) -> PendingModelAdmission {
        pending.with_ready_attempt(Duration::from_millis(80))
    }

    // The worker logs its acknowledgment but the `Ready` never reaches the coordinator (the reply
    // is stuck in the worker's send queue on a lossy inbound path). The coordinator must
    // re-handshake on a fresh connection and take the repeat acknowledgment.
    #[test]
    fn lost_ready_is_recovered_by_a_fresh_handshake() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        // Recovery must beat the admission deadline; the deadline itself is a
        // hang guard, generous for descheduling under parallel gates.
        let timeout = Duration::from_secs(30);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| -> Result<Vec<TcpStream>> {
                let lost = accept_test_connection(listener, Duration::from_secs(6))?;
                receive_worker_selection(&lost, 0, Duration::from_secs(3))?;
                let mut retry = accept_test_connection(listener, Duration::from_secs(6))?;
                let received = receive_worker_selection(&retry, 0, Duration::from_secs(3))?;
                acknowledge_model_admission(&mut retry, 0, &received, Some(&report))?;
                Ok(vec![lost, retry])
            });
            let started = std::time::Instant::now();
            let result = shrunk(start_model_admission(&[peer], &selection, timeout)?).wait();
            let elapsed = started.elapsed();
            let reports = result.map_err(|error| anyhow::anyhow!(
                "admission did not recover a lost Ready after {elapsed:?}: {error:#}"))?;
            assert_eq!(reports, [report.clone()]);
            assert!(elapsed < timeout, "recovered only after {elapsed:?}");
            drop(worker.join().map_err(|_| anyhow::anyhow!("fake worker panicked"))??);
            Ok(())
        })
    }

    #[test]
    fn stale_ready_socket_eof_does_not_kill_connected_retry() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| -> Result<()> {
                let first = accept_test_connection(listener, Duration::from_secs(3))?;
                receive_worker_selection(&first, 0, Duration::from_secs(3))?;
                let mut retry = accept_test_connection(listener, Duration::from_secs(3))?;
                let received = receive_worker_selection(&retry, 0, Duration::from_secs(3))?;
                // The original reader observes EOF only after retry Start.
                first.shutdown(std::net::Shutdown::Both)?;
                drop(first);
                std::thread::sleep(Duration::from_millis(25));
                acknowledge_model_admission(&mut retry, 0, &received, Some(&report))
            });
            let result = shrunk(start_model_admission(&[peer], &selection, Duration::from_secs(30))?).wait();
            worker.join().unwrap()?;
            assert_eq!(result?, [report.clone()]);
            Ok(())
        })
    }

    #[test]
    fn refused_retry_does_not_kill_original_ready_reader() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        // A bound but non-listening socket makes retries refuse deterministically,
        // without depending on a particular network host or unused port.
        let refused = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
        refused.bind(&"127.0.0.1:0".parse::<SocketAddr>()?.into())?;
        let retry_peer = refused.local_addr()?.as_socket().context("loopback address")?;
        let timeout = Duration::from_secs(30);
        let cancel = AdmissionCancel::default();
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| -> Result<()> {
                let mut first = accept_test_connection(listener, Duration::from_secs(3))?;
                let received = receive_worker_selection(&first, 0, Duration::from_secs(3))?;
                std::thread::sleep(Duration::from_millis(180));
                acknowledge_model_admission(&mut first, 0, &received, Some(&report))
            });
            let (first, sent) = connect_and_start(peer, 0, &selection, timeout, 4000, &cancel, None)?;
            let result = await_ready(0, retry_peer, first, sent, &selection, timeout,
                Duration::from_millis(50), &cancel);
            worker.join().unwrap()?;
            assert_eq!(result?.admission, Some(report.clone()));
            Ok(())
        })
    }

    #[test]
    fn original_ready_wins_while_cold_worker_drains_cancelled_repeat() -> Result<()> {
        let selection = admission_selection();
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| -> Result<()> {
                let mut first = accept_test_connection(listener, Duration::from_secs(3))?;
                let received = receive_worker_selection(&first, 0, Duration::from_secs(3))?;
                let installed = InstalledModelAdmission::new(0, received, Some(report.clone()))?;
                let mut retry = accept_test_connection(listener, Duration::from_secs(3))?;
                retry.set_read_timeout(Some(Duration::from_secs(3)))?;
                let repeat: serde_json::Value = read(&retry)?;
                installed.acknowledge(&mut first)?;
                // The coordinator chose S1 and cancelled S2 while the worker's
                // repeated request was queued. Wait for that real cancellation.
                assert_eq!(retry.read(&mut [0u8; 1])?, 0);
                // Make the write failure deterministic (a TCP FIN alone can
                // permit one write before EPIPE); repeat's immutable Start was
                // valid and its reply now has no consumer.
                retry.shutdown(std::net::Shutdown::Write)?;
                installed.acknowledge_repeat(&mut retry, repeat)
            });
            assert_eq!(shrunk(start_model_admission(&[peer], &selection, Duration::from_secs(30))?).wait()?, [report.clone()]);
            worker.join().unwrap()?;
            Ok(())
        })
    }

    #[test]
    fn cancellation_interrupts_stalled_connect_probe() -> Result<()> {
        // Linux listen(0) has one pending slot. Keep it full on a loopback
        // listener so an additional connect can't finish before cancellation.
        // No off-host network or transport endpoint dependency.
        let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
        socket.bind(&"127.0.0.1:0".parse::<SocketAddr>()?.into())?;
        socket.listen(0)?;
        let peer = socket.local_addr()?.as_socket().context("loopback address")?;
        let _queued = TcpStream::connect_timeout(&peer, Duration::from_secs(1))?;
        let cancel = AdmissionCancel::default();
        std::thread::scope(|scope| -> Result<()> {
            let (started_tx, started_rx) = mpsc::channel();
            let connector_cancel = &cancel;
            let connector = scope.spawn(move || {
                started_tx.send(()).unwrap();
                // A connect deadline far past the bound below: only cancellation can end it in time.
                connect_interruptibly(peer, Instant::now() + Duration::from_secs(300), connector_cancel, None)
            });
            started_rx.recv_timeout(Duration::from_secs(30))?;
            std::thread::sleep(Duration::from_millis(100));
            let start = Instant::now();
            cancel.cancel();
            let error = connector.join().unwrap().expect_err("stalled connector survived cancellation");
            assert!(error.is::<AdmissionCancelled>(), "{error:#}");
            assert!(start.elapsed() < Duration::from_secs(60));
            Ok(())
        })
    }

    // A `Ready` that never arrives fails admission within the bound with the rank, its address
    // and the byte counts, after a bounded number of fresh handshakes.
    #[test]
    fn ready_that_never_arrives_fails_with_a_rank_label_within_the_bound() -> Result<()> {
        let selection = admission_selection();
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        // Long enough for the fake worker to receive the final handshake before
        // the deadline under parallel gates (it stops counting once `done`).
        let timeout = Duration::from_secs(2);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| {
                let mut held = Vec::new();
                while let Ok(stream) = accept_test_connection(listener, Duration::from_secs(3)) {
                    if done.load(std::sync::atomic::Ordering::Acquire) { break; }
                    if receive_worker_selection(&stream, 0, Duration::from_secs(3)).is_ok() { held.push(stream); }
                }
                held.len()
            });
            let started = std::time::Instant::now();
            let error = shrunk(start_model_admission(&[peer], &selection, timeout)?).wait()
                .expect_err("a Ready that never arrives must fail admission");
            let elapsed = started.elapsed();
            done.store(true, std::sync::atomic::Ordering::Release);
            let _ = TcpStream::connect(peer);
            let text = format!("{error:#}");
            let handshakes = worker.join().map_err(|_| anyhow::anyhow!("fake worker panicked"))?;
            // The deadline ends admission; the slack only absorbs descheduling.
            assert!(elapsed >= timeout && elapsed < timeout + Duration::from_secs(10), "failed after {elapsed:?}: {text}");
            for needle in ["rank 0", &peer.to_string(), "attempts 3", "received 0 B", "sent "] {
                assert!(text.contains(needle), "missing {needle:?} in: {text}");
            }
            assert_eq!(handshakes, 1 + READY_RETRIES, "{text}");
            Ok(())
        })
    }

    // A selection bound to worker sessions: the re-handshake is answered by the worker's real
    // repeat path (`acknowledge_repeat`, as the persistent accept loop calls it) and the Ready
    // carries the same `worker_session_id`, so the coordinator's session check still holds.
    #[test]
    fn lost_ready_rehandshake_keeps_the_bound_worker_session() -> Result<()> {
        let session = generate_worker_session_id();
        let selection = admission_selection().with_expected_worker_sessions(vec![session])?;
        let report = admission_report(&selection);
        let owner = TestPeerOwner::bind(1)?;
        let (listener, peer) = (&owner.listeners[0], owner.peers[0]);
        let timeout = Duration::from_secs(30);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| -> Result<Vec<TcpStream>> {
                let lost = accept_test_connection(listener, Duration::from_secs(6))?;
                let received = receive_worker_selection_with_preweight(&lost, 0, 1, Some(session),
                    Duration::from_secs(3), None::<fn() -> Result<PreweightMemorySample>>)?;
                let installed = InstalledModelAdmission::new(0, received, Some(report.clone()))?
                    .with_session_id(session)?;
                let mut retry = accept_test_connection(listener, Duration::from_secs(6))?;
                retry.set_read_timeout(Some(Duration::from_secs(3)))?;
                let repeat: serde_json::Value = read(&retry)?;
                installed.acknowledge_repeat(&mut retry, repeat)?;
                Ok(vec![lost, retry])
            });
            let started = std::time::Instant::now();
            let result = shrunk(start_model_admission(&[peer], &selection, timeout)?).wait();
            let elapsed = started.elapsed();
            let reports = result.map_err(|error| anyhow::anyhow!(
                "session-bound admission did not recover a lost Ready after {elapsed:?}: {error:#}"))?;
            assert_eq!(reports, [report.clone()]);
            drop(worker.join().map_err(|_| anyhow::anyhow!("fake worker panicked"))??);
            Ok(())
        })
    }

    #[test]
    fn installed_fp8_rank_read_bytes_allow_unequal_exact_slices_but_not_mixed_descriptors() {
        let report = |rank| {
            let loaded = WorkerSelection::new(identity(), &[13, 14, 15]).unwrap();
            let variant = InstalledExpertVariant::from_piecewise_queries(80,
                ExpertTrafficContract::ExactGrouping, |_| Ok(48)).unwrap();
            InstalledExpertGrouping::new(loaded, rank, 80, ExpertGroupingSelector::Fp8Nearest,
                vec![variant]).unwrap()
        };
        let left = report(0).with_weight_read_bytes(9_216_024).unwrap();
        let right = report(1).with_weight_read_bytes(6_144_024).unwrap();
        InstalledExpertGrouping::validate_ranks(&[left.clone(), right]).unwrap();
        let restored: InstalledExpertGrouping = serde_json::from_slice(&serde_json::to_vec(&left).unwrap()).unwrap();
        assert_eq!(restored.weight_read_bytes().unwrap(), 9_216_024);
        assert!(report(0).weight_read_bytes().is_err());
        assert!(report(0).with_weight_read_bytes(0).is_err());
        assert!(InstalledExpertGrouping::validate_ranks(&[left, report(1)]).is_err());
        assert!(grouping(0, 8).with_weight_read_bytes(10).is_err());
    }

    #[test]
    fn loaded_grouping_roundtrips_and_checks_identity_rank_range_and_capacity() {
        let report = grouping(0, 8);
        let restored: InstalledExpertGrouping = serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
        assert_eq!(report, restored);
        restored.validate_for(&identity(), 0, 128, 13..16).unwrap();
        for (rows, group) in [(0, 16), (1, 1), (8, 1), (9, 16), (80, 16), (81, 16), (256, 16)] {
            assert_eq!(restored.group_rows(rows).unwrap(), group);
        }
        assert!(restored.group_rows(257).is_err());
        assert!(restored.validate_for(&identity(), 1, 128, 13..16).is_err());
        assert!(restored.validate_for(&identity(), 0, 257, 13..16).is_err());
        assert!(restored.validate_for(&identity(), 0, 128, 12..16).is_err());
        let mut other = identity(); other.checkpoint = "1".repeat(64);
        assert!(restored.validate_for(&other, 0, 128, 13..16).is_err());
    }

    #[test]
    fn mixed_loaded_grouping_is_rejected_for_shared_layers() {
        InstalledExpertGrouping::validate_ranks(&[grouping(0, 8), grouping(1, 8)]).unwrap();
        let error = InstalledExpertGrouping::validate_ranks(&[grouping(0, 8), grouping(1, 4)]).unwrap_err();
        assert!(error.to_string().contains("mixed packages"));
        assert!(InstalledExpertGrouping::validate_ranks(&[grouping(0, 8), grouping(0, 8)]).is_err());
    }

    #[test]
    fn loaded_grouping_seal_rejects_changed_or_missing_reconnect_report() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = listener.local_addr().unwrap();
        let original = grouping(0, 8);
        seal_installed_grouping(peer, Some(&original)).unwrap();
        seal_installed_grouping(peer, Some(&original)).unwrap();
        assert!(seal_installed_grouping(peer, Some(&grouping(0, 4))).is_err());
        assert!(seal_installed_grouping(peer, None).is_err());
    }

    #[test]
    fn loaded_grouping_checks_selector_and_compact_prefix() {
        assert!(InstalledExpertVariant::from_queries(80, |rows|
            Ok(if rows == 7 { 1 } else { 16 })).is_err());
        assert!(InstalledExpertVariant::from_queries(0, |_| Ok(16)).is_err());
        assert!(InstalledExpertVariant::from_queries(1, |_| Ok(3)).is_err());
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let variants = [1, 16, 80].into_iter().map(|capacity|
            InstalledExpertVariant::from_queries(capacity, |_| Ok(capacity.min(64))).unwrap()).collect::<Vec<_>>();
        let report = InstalledExpertGrouping::new(loaded.clone(), 0, 16,
            ExpertGroupingSelector::Exl3GlmFlashK64, variants.iter().filter(|v| v.capacity != 16).cloned().collect()).unwrap();
        assert_eq!(report.group_rows(1).unwrap(), 1);
        assert_eq!(report.group_rows(2).unwrap(), 64);
        assert_eq!(report.group_rows(16).unwrap(), 64);
        let nearest = InstalledExpertGrouping::new(loaded.clone(), 0, 16,
            ExpertGroupingSelector::Exl3Nearest, variants.clone()).unwrap();
        assert_eq!(nearest.group_rows(0).unwrap(), 64);
        assert_eq!(nearest.group_rows(2).unwrap(), 16);
        assert_eq!(nearest.group_rows(16).unwrap(), 16);
        assert!(InstalledExpertGrouping::new(loaded, 0, 16,
            ExpertGroupingSelector::Exl3Nearest, variants[..2].to_vec()).is_err());
    }

    #[test]
    fn exl3_class_banks_report_the_smallest_covering_export() {
        let variant = |capacity| InstalledExpertVariant::from_queries(capacity, |_| Ok(64)).unwrap();
        let fixed = |capacity| ExpertGroupingSelector::Exl3Banks { capacities: vec![capacity] };
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let report = InstalledExpertGrouping::new(loaded.clone(), 0, 64, fixed(80), vec![variant(80)]).unwrap();
        for rows in [0, 1, 16, 64] { assert_eq!(report.group_rows(rows).unwrap(), 64); }
        assert!(report.group_rows(65).is_err());
        let decode = InstalledExpertVariant::from_queries(80, |_| Ok(8)).unwrap();
        let both = || ExpertGroupingSelector::Exl3Banks { capacities: vec![80, 2752] };
        let wide = InstalledExpertGrouping::new(loaded.clone(), 0, 1024, both(), vec![decode.clone(), variant(2752)]).unwrap();
        assert_eq!([1, 80, 81, 1024, 0].map(|rows| wide.group_rows(rows).unwrap()), [8, 8, 64, 64, 64]);
        assert!(wide.group_rows(1025).is_err());
        assert!(InstalledExpertGrouping::new(loaded.clone(), 0, 1024, both(), vec![decode]).is_err());
        // A ladder, another export, rows past the export and an uncompiled capacity are refused.
        for (rows, selector, variants) in [(64, fixed(80), vec![variant(16), variant(80)]),
            (64, fixed(80), vec![variant(256)]), (81, fixed(80), vec![variant(80)]), (64, fixed(64), vec![variant(64)]),
            (64, ExpertGroupingSelector::Exl3Nearest, vec![variant(80)])] {
            assert!(InstalledExpertGrouping::new(loaded.clone(), 0, rows, selector, variants).is_err());
        }
    }

    fn arithmetic_variant(capacity: usize, cutoff: usize) -> InstalledExpertVariant {
        // Identical traffic groups deliberately erase the arithmetic transition.
        InstalledExpertVariant::from_piecewise_queries(capacity, ExpertTrafficContract::ExactGrouping,
            |_| Ok(64)).unwrap().with_arithmetic_routes(|rows|
                Ok(Some(if rows <= cutoff { (1, cutoff.min(capacity)) } else { (3, capacity) }))).unwrap()
    }

    #[test]
    fn packed_caps_follow_arithmetic_not_traffic_groups() {
        for cutoff in [640, 1000, 80, 256, 37] {
            let variants = [1, 16, 80, 4096].into_iter().map(|capacity|
                arithmetic_variant(capacity, cutoff)).collect();
            let report = InstalledExpertGrouping::new(WorkerSelection::new(identity(), &[13]).unwrap(),
                0, 4096, ExpertGroupingSelector::Fp8Nearest, variants).unwrap()
                .with_bf16_variants(vec![arithmetic_variant(4096, 320)]).unwrap();
            let restored: InstalledExpertGrouping = serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
            assert_eq!(restored.packed_row_cap(false), 1.min(cutoff));
            assert_eq!(restored.packed_row_cap(true), 320);
            assert_eq!(restored.group_rows(cutoff).unwrap(), 64);
            assert_eq!(restored.group_rows(cutoff + 1).unwrap(), 64);
        }
        assert_eq!(arithmetic_variant(4096, 4096).packed_row_cap(), Some(4096));
        let compiled = [arithmetic_variant(64, 64), arithmetic_variant(256, 256)];
        assert_eq!(compiled.iter().filter_map(InstalledExpertVariant::packed_row_cap).min(), Some(64),
            "one arithmetic route must not erase a compiled-program boundary");
        assert_eq!([arithmetic_variant(4096, 1000), arithmetic_variant(4096, 640)]
            .iter().filter_map(InstalledExpertVariant::packed_row_cap).min(), Some(640));
        let unknown = InstalledExpertVariant::from_queries(4096, |_| Ok(64)).unwrap();
        assert_eq!(unknown.packed_row_cap(), Some(0));
        assert_eq!(arithmetic_variant(4096, 640).with_arithmetic_routes(|_| Ok(None)).unwrap()
            .packed_row_cap(), Some(0));
    }

    #[test]
    fn arithmetic_route_metadata_rejects_invalid_intervals_and_preserves_unknowns() {
        let variant = || InstalledExpertVariant::from_queries(80, |_| Ok(64)).unwrap();
        for interval in [(1, 0), (1, 81), (4, 80)] {
            assert!(variant().with_arithmetic_routes(|_| Ok(Some(interval))).is_err());
        }
        let partial = variant().with_arithmetic_routes(|rows|
            Ok(if rows <= 16 { Some((1, 16)) } else { None })).unwrap();
        assert_eq!(partial.packed_row_cap(), Some(0));
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let report = InstalledExpertGrouping::new(loaded, 0, 80,
            ExpertGroupingSelector::Fp8Nearest, vec![variant()]).unwrap();
        let restored: InstalledExpertGrouping = serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
        assert_eq!(restored.packed_row_cap(false), 0);
        assert_eq!(restored.packed_row_cap(true), 0);
    }

    #[test]
    fn fp8_loaded_capacities_and_input_forms_follow_piecewise_groups() {
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let variants = [1, 16, 80, 4096].into_iter().map(|capacity|
            InstalledExpertVariant::from_piecewise_queries(capacity, ExpertTrafficContract::ExactGrouping,
                |rows| Ok(if capacity == 1 || capacity == 16 { 16 }
                    else if capacity == 80 || (1..=80).contains(&rows) { 64 } else { 128 })).unwrap()).collect();
        let bf16 = [16, 4096].into_iter().map(|capacity|
            InstalledExpertVariant::from_piecewise_queries(capacity, ExpertTrafficContract::ExactGrouping,
                |_| Ok(if capacity == 16 { 16 } else { 64 })).unwrap()).collect();
        let report = InstalledExpertGrouping::new(loaded, 0, 128, ExpertGroupingSelector::Fp8Nearest, variants)
            .unwrap().with_bf16_variants(bf16).unwrap();
        let restored: InstalledExpertGrouping = serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
        for (rows, expected) in [(1, 16), (16, 16), (17, 64), (80, 64), (81, 128), (128, 128)] {
            assert_eq!(restored.group_rows(rows).unwrap(), expected);
        }
        assert_eq!(restored.group_rows_for_input(81, true).unwrap(), 64);
        assert_eq!(restored.traffic_contract(), ExpertTrafficContract::ExactGrouping);
    }

    #[test]
    fn fp8_grouping_rejects_malformed_segments_and_companions_at_admission() {
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let variant = InstalledExpertVariant::from_piecewise_queries(80,
            ExpertTrafficContract::ExactGrouping, |_| Ok(48)).unwrap();
        let report = InstalledExpertGrouping::new(loaded, 0, 80,
            ExpertGroupingSelector::Fp8Nearest, vec![variant]).unwrap();
        assert_eq!(report.group_rows(17).unwrap(), 48);
        for segments in [
            serde_json::json!([{"end_rows":79,"group_rows":48}]),
            serde_json::json!([{"end_rows":80,"group_rows":0}]),
            serde_json::json!([{"end_rows":80,"group_rows":16},{"end_rows":80,"group_rows":48}]),
        ] {
            let mut value = serde_json::to_value(&report).unwrap();
            value["variants"][0]["segments"] = segments;
            let malformed: InstalledExpertGrouping = serde_json::from_value(value).unwrap();
            assert!(malformed.validate_for(&identity(), 0, 80, 13..14).is_err());
        }
        let mut value = serde_json::to_value(&report).unwrap();
        value["variants"][0]["contract"] = "conservative_route_upper_bound".into();
        let malformed: InstalledExpertGrouping = serde_json::from_value(value).unwrap();
        assert!(malformed.validate_for(&identity(), 0, 80, 13..14).is_err());
        let companion = InstalledExpertVariant::from_piecewise_queries(16,
            ExpertTrafficContract::ExactGrouping, |_| Ok(16)).unwrap();
        assert!(report.with_bf16_variants(vec![companion]).is_err());
    }

    /// An NVFP4 package's workers install one FP8 family of tiles and report no
    /// BF16 siblings, while the checkpoint's Spark wire is BF16 (the workers
    /// quantize the activations themselves). The report must answer that
    /// package's own wire form from the variants it did install, so a planner
    /// pricing a BF16 request is not left without a grouping.
    #[test]
    fn nvfp4_report_without_bf16_siblings_answers_the_bf16_wire() {
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let variants = [1, 16, 80, 4096].into_iter().map(|capacity|
            InstalledExpertVariant::from_piecewise_queries(capacity, ExpertTrafficContract::ExactGrouping,
                |rows| Ok(if capacity <= 16 { 16 }
                    else if capacity == 80 || (1..=80).contains(&rows) { 64 } else { 128 })).unwrap()).collect();
        let report = InstalledExpertGrouping::new(loaded, 0, 128, ExpertGroupingSelector::Fp8Nearest, variants).unwrap();
        assert!(report.bf16_variants.is_none() && report.validate().is_ok());
        for (rows, expected) in [(1, 16), (16, 16), (17, 64), (80, 64), (81, 128), (128, 128)] {
            assert_eq!(report.group_rows(rows).unwrap(), expected, "fp8 rows {rows}");
            assert_eq!(report.group_rows_for_input(rows, true).unwrap(), expected, "bf16 rows {rows}");
        }
    }

    #[test]
    fn nvfp4_installed_bound_admits_without_claiming_an_exact_tile() {
        let loaded = WorkerSelection::new(identity(), &[13]).unwrap();
        let variant = InstalledExpertVariant::from_piecewise_queries(4096,
            ExpertTrafficContract::ConservativeRouteUpperBound, |_| Ok(1)).unwrap();
        let report = InstalledExpertGrouping::new(loaded, 0, 128, ExpertGroupingSelector::Fp8Nearest,
            vec![variant]).unwrap();
        report.validate_for(&identity(), 0, 128, 13..14).unwrap();
        assert_eq!(report.group_rows(128).unwrap(), 1);
        assert_eq!(report.traffic_contract().label(), "conservative_route_upper_bound");
        assert_eq!(report.packed_row_cap(false), 0);
        assert_eq!(report.packed_row_cap(true), 0);
        assert!(InstalledExpertVariant::from_piecewise_queries(16,
            ExpertTrafficContract::ConservativeRouteUpperBound, |_| Ok(16)).is_err());
    }

    #[test]
    fn worker_selection_validates_absolute_ranges_and_identity() {
        let selection = WorkerSelection::new(identity(), &[13, 14, 15, 20]).unwrap();
        assert_eq!(selection.ranges(), &[LayerRange { first: 13, end: 16 }, LayerRange { first: 20, end: 21 }]);
        assert_eq!(selection.layers(), vec![13, 14, 15, 20]);
        for invalid in [vec![70], vec![14, 13], vec![13, 13]] { assert!(WorkerSelection::new(identity(), &invalid).is_err()); }
        let mut other = identity(); other.checkpoint = "1".repeat(64);
        assert!(selection.validate_for(&other).is_err());
        assert_ne!(selection.digest().unwrap(), WorkerSelection::new(identity(), &[14, 15, 20]).unwrap().digest().unwrap());
        assert!(WorkerSelection::new(identity(), &[]).unwrap().ranges().is_empty());
        let mut invalid = identity(); invalid.world = 9;
        assert!(WorkerSelection::new(invalid, &[]).is_err());
        assert!(WorkerSelection::new(identity(), &[u32::MAX as usize - 1, u32::MAX as usize]).is_err());
    }
    #[test]
    fn seven_and_eight_rank_manifest_selections_round_trip() -> Result<()> {
        for world in [7, 8] {
            let mut identity = identity();
            identity.world = world;
            identity.manifest = Some(cuteafd_loader_placement::plan::checkpoint::identity::ManifestIdentity {
                name: "up1".into(), sha256: "a".repeat(64),
            });
            let selection = WorkerSelection::new(identity.clone(), &[13, 14, 20])?;
            let encoded = serde_json::to_vec(&selection)?;
            let decoded: WorkerSelection = serde_json::from_slice(&encoded)?;
            decoded.validate_for(&identity)?;
            assert_eq!(decoded, selection);
            for rank in 0..world as usize {
                let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
                let mut client = TcpStream::connect(listener.local_addr()?)?;
                let (server, _) = listener.accept()?;
                write(&mut client, &Start { message: "worker_selection_start".into(), rank,
                    selection: selection.clone(), digest: selection.digest()?, admission_timeout_ms: 3000 })?;
                assert_eq!(receive_worker_selection(&server, rank, Duration::from_secs(3))?, selection);
            }
        }
        Ok(())
    }

    #[test]
    fn worker_identity_requires_world_without_compatibility_defaults() {
        let encoded = serde_json::to_value(identity()).unwrap();
        let mut missing = encoded.clone();
        missing.as_object_mut().unwrap().remove("world");
        assert!(serde_json::from_value::<WorkerIdentity>(missing).is_err());
        for retired in ["topology", "ownership_wire"] {
            let mut extra = encoded.clone();
            extra[retired] = serde_json::json!(null);
            assert!(serde_json::from_value::<WorkerIdentity>(extra).is_err(), "{retired}");
        }
        let two = WorkerSelection::new(identity(), &[13]).unwrap();
        let four = WorkerIdentity { world: 4, ..identity() };
        assert!(two.validate_for(&four).is_err());
    }

    #[test]
    fn worker_selection_control_is_bounded_and_checks_rank_digest() {
        let selection = WorkerSelection::new(identity(), &[13, 14]).unwrap();
        for (rank, digest) in [(1, selection.digest().unwrap()), (0, "1".repeat(64))] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            write(&mut client, &Start { message: "worker_selection_start".into(), rank,
                selection: selection.clone(), digest, admission_timeout_ms: 5000 }).unwrap();
            assert!(receive_worker_selection(&server, 0, Duration::from_secs(3)).is_err());
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.write_all(&vec![b' '; CONTROL_LIMIT + 1]).unwrap();
        assert!(receive_worker_selection(&server, 0, Duration::from_secs(3)).is_err());
    }
    #[test]
    fn fabric_control_is_served_without_worker_or_native_admission() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        write(&mut client, &serde_json::json!({"message": "fabric_traffic"})).unwrap();
        let error = receive_worker_selection(&server, 0, Duration::from_secs(3)).unwrap_err();
        assert!(error.is::<crate::traffic::TrafficProbeOnly>());
        let reply: serde_json::Value = read(&client).unwrap();
        assert_eq!(reply["message"], "fabric_traffic");
        assert!(reply["sample"].is_object());
    }

    fn test_preweight_sample(rank: usize, world: usize, session_id: u64) -> PreweightMemorySample {
        PreweightMemorySample {
            rank,
            world,
            session_id,
            device_id: 0,
            device_name: "NVIDIA GB10".into(),
            arch: "sm_121".into(),
            sm_major: 12,
            sm_minor: 1,
            phase: PreweightSamplePhase::PreMediaPreweight,
            physical_bytes: 121 << 30,
            free_bytes: (118 - rank as u64) << 30,
            pre_media_free_bytes: None,
            media_reserved_bytes: 0,
            source: format!("test spark{rank} sm_121"),
        }
    }

    #[test]
    fn preweight_memory_rendezvous_returns_rank_ordered_samples_and_keeps_bootstrap_alive() -> Result<()> {
        let listeners = [
            std::net::TcpListener::bind("127.0.0.1:0")?,
            std::net::TcpListener::bind("127.0.0.1:0")?,
        ];
        let peers: Vec<SocketAddr> = listeners.iter().map(|l| l.local_addr().unwrap()).collect();
        let sessions = [generate_worker_session_id(), generate_worker_session_id()];
        assert_ne!(sessions[0], sessions[1]);
        let handles: Vec<_> = listeners.into_iter().enumerate().map(|(rank, listener)| {
            let session_id = sessions[rank];
            std::thread::spawn(move || -> Result<()> {
                // Service first pre-weight probe, then a second probe on the same listener
                // to prove the worker accept loop remains intact for worker_selection_start.
                for _ in 0..2 {
                    let (server, _) = listener.accept()?;
                    let err = receive_worker_selection_with_preweight(
                        &server,
                        rank,
                        2,
                        Some(session_id),
                        Duration::from_secs(3),
                        Some(|| Ok(test_preweight_sample(rank, 2, session_id))),
                    ).unwrap_err();
                    assert!(err.is::<PreweightProbeOnly>(), "unexpected error: {err:#}");
                }
                Ok(())
            })
        }).collect();

        for _ in 0..2 {
            let samples = probe_preweight_memory(&peers, Duration::from_secs(3))?;
            assert_eq!(samples.len(), 2);
            assert_eq!((samples[0].rank, samples[0].free_bytes, samples[0].session_id), (0, 118 << 30, sessions[0]));
            assert_eq!((samples[1].rank, samples[1].free_bytes, samples[1].session_id), (1, 117 << 30, sessions[1]));
            assert_eq!(samples[0].arch, "sm_121");
            assert_eq!(samples[0].phase, PreweightSamplePhase::PreMediaPreweight);
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    }

    #[test]
    fn preweight_probe_session_id_binds_subsequent_worker_selection_and_rejects_restarted_worker() -> Result<()> {
        // 1. Valid probe -> matching session_id selection + Ready acknowledgement succeeds.
        let owner = TestPeerOwner::bind(1)?;
        let peer = owner.peers[0];
        let session_id = generate_worker_session_id();
        let base_selection = admission_selection();
        let worker_report = admission_report(&base_selection);
        let listener = owner.listeners[0].try_clone()?;
        let worker = std::thread::spawn(move || -> Result<()> {
            let (probe_stream, _) = listener.accept()?;
            let err = receive_worker_selection_with_preweight(
                &probe_stream,
                0,
                1,
                Some(session_id),
                Duration::from_secs(3),
                Some(|| Ok(test_preweight_sample(0, 1, session_id))),
            ).unwrap_err();
            assert!(err.is::<PreweightProbeOnly>());

            let (mut sel_stream, _) = listener.accept()?;
            let received = receive_worker_selection_with_preweight(
                &sel_stream,
                0,
                1,
                Some(session_id),
                Duration::from_secs(3),
                None::<fn() -> Result<PreweightMemorySample>>,
            )?;
            let installed = InstalledModelAdmission::new(0, received, Some(worker_report))?
                .with_session_id(session_id)?;
            installed.acknowledge(&mut sel_stream)?;
            Ok(())
        });

        let samples = probe_preweight_memory(&[peer], Duration::from_secs(3))?;
        assert_eq!(samples[0].session_id, session_id);
        let bound_selection = base_selection
            .clone()
            .with_expected_worker_sessions(vec![samples[0].session_id])?;
        let reports = select_model_admission(&[peer], &bound_selection, Duration::from_secs(3))?;
        assert_eq!(reports.len(), 1);
        worker.join().unwrap()?;

        // 2. Restarted/stale worker (different session_id on selection vs probe) fails closed!
        let stale_owner = TestPeerOwner::bind(1)?;
        let stale_peer = stale_owner.peers[0];
        let probed_session = generate_worker_session_id();
        let restarted_session = generate_worker_session_id();
        assert_ne!(probed_session, restarted_session);
        let stale_listener = stale_owner.listeners[0].try_clone()?;
        let stale_worker = std::thread::spawn(move || -> Result<()> {
            // First connection: original worker answers preweight probe.
            let (probe_stream, _) = stale_listener.accept()?;
            let err = receive_worker_selection_with_preweight(
                &probe_stream,
                0,
                1,
                Some(probed_session),
                Duration::from_secs(3),
                Some(|| Ok(test_preweight_sample(0, 1, probed_session))),
            ).unwrap_err();
            assert!(err.is::<PreweightProbeOnly>());

            // Second connection: worker restarted with a brand-new session_id!
            let (sel_stream, _) = stale_listener.accept()?;
            let err = receive_worker_selection_with_preweight(
                &sel_stream,
                0,
                1,
                Some(restarted_session),
                Duration::from_secs(3),
                None::<fn() -> Result<PreweightMemorySample>>,
            ).unwrap_err();
            assert!(err.to_string().contains("worker session_id mismatch"), "unexpected err: {err:#}");
            Ok(())
        });

        let samples = probe_preweight_memory(&[stale_peer], Duration::from_secs(3))?;
        assert_eq!(samples[0].session_id, probed_session);
        let bound_selection = base_selection
            .clone()
            .with_expected_worker_sessions(vec![samples[0].session_id])?;
        let err = select_model_admission(&[stale_peer], &bound_selection, Duration::from_secs(3)).unwrap_err();
        assert!(err.to_string().contains("worker session_id mismatch"), "unexpected coordinator err: {err:#}");
        assert!(peer_selection_digest(stale_peer)?.is_none(), "rejected stale worker must never publish peer seal");
        stale_worker.join().unwrap()?;

        // 3. Ready reply missing worker_session_id when selection binds expected_worker_sessions fails closed!
        let missing_owner = TestPeerOwner::bind(1)?;
        let missing_peer = missing_owner.peers[0];
        let missing_session = generate_worker_session_id();
        let bound_missing = base_selection
            .clone()
            .with_expected_worker_sessions(vec![missing_session])?;
        let pending = start_model_admission(&[missing_peer], &bound_missing, Duration::from_secs(3))?;
        let (mut stream, _) = missing_owner.listeners[0].accept()?;
        let received = receive_worker_selection_with_preweight(
            &stream,
            0,
            1,
            Some(missing_session),
            Duration::from_secs(3),
            None::<fn() -> Result<PreweightMemorySample>>,
        )?;
        // Deliberately send a malformed Ready without worker_session_id.
        write(&mut stream, &Ready {
            message: "worker_selection_ready".into(),
            rank: 0,
            digest: received.digest()?,
            selection: received,
            admission: Some(admission_report(&bound_missing)),
            worker_session_id: None,
        })?;
        let err = pending.wait().unwrap_err();
        assert!(err.to_string().contains("session_id mismatch"), "unexpected err: {err:#}");
        assert!(peer_selection_digest(missing_peer)?.is_none());
        Ok(())
    }

    #[test]
    fn preweight_memory_rendezvous_fails_closed_on_mismatch_invalid_sample_or_duplicate_peer() -> Result<()> {
        // 1. Duplicate peers fail before connecting.
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        assert!(probe_preweight_memory(&[addr, addr], Duration::from_secs(1)).is_err());

        // 2. Rank/world mismatch on worker rejects cleanly and returns PreweightProbeOnly on worker.
        let worker_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let worker_addr = worker_listener.local_addr()?;
        let server_thread = std::thread::spawn(move || -> Result<()> {
            let (server, _) = worker_listener.accept()?;
            let session_id = generate_worker_session_id();
            let err = receive_worker_selection_with_preweight(
                &server,
                1, // worker thinks it is rank 1, coordinator asks for rank 0
                1,
                Some(session_id),
                Duration::from_secs(3),
                Some(|| Ok(test_preweight_sample(1, 1, session_id))),
            ).unwrap_err();
            assert!(err.is::<PreweightProbeOnly>());
            Ok(())
        });
        assert!(probe_preweight_memory(&[worker_addr], Duration::from_secs(3)).is_err());
        server_thread.join().unwrap()?;

        // 3. Invalid samples (free >= physical, mismatched arch, missing pre_media_free_bytes on
        //    PostMediaPreweight, nonzero media_reserved on PreMediaPreweight) fail closed.
        let mut bad_samples = vec![
            PreweightMemorySample { free_bytes: 121 << 30, ..test_preweight_sample(0, 1, 11) },
            PreweightMemorySample { arch: "sm_120".into(), ..test_preweight_sample(0, 1, 12) },
            PreweightMemorySample { session_id: 0, ..test_preweight_sample(0, 1, 13) },
            PreweightMemorySample { device_name: "   ".into(), ..test_preweight_sample(0, 1, 14) },
            PreweightMemorySample {
                phase: PreweightSamplePhase::PostMediaPreweight,
                pre_media_free_bytes: None,
                media_reserved_bytes: 2 << 30,
                ..test_preweight_sample(0, 1, 15)
            },
            PreweightMemorySample {
                phase: PreweightSamplePhase::PostMediaPreweight,
                pre_media_free_bytes: Some(119 << 30),
                media_reserved_bytes: 0,
                ..test_preweight_sample(0, 1, 16)
            },
            PreweightMemorySample {
                phase: PreweightSamplePhase::PreMediaPreweight,
                media_reserved_bytes: 1 << 20,
                ..test_preweight_sample(0, 1, 17)
            },
        ];
        for bad in bad_samples.drain(..) {
            let bad_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let bad_addr = bad_listener.local_addr()?;
            let session_id = bad.session_id;
            let bad_thread = std::thread::spawn(move || -> Result<()> {
                let (server, _) = bad_listener.accept()?;
                let err = receive_worker_selection_with_preweight(
                    &server,
                    0,
                    1,
                    (session_id > 0).then_some(session_id),
                    Duration::from_secs(3),
                    Some(|| Ok(bad.clone())),
                ).unwrap_err();
                assert!(err.is::<PreweightProbeOnly>());
                Ok(())
            });
            assert!(probe_preweight_memory(&[bad_addr], Duration::from_secs(3)).is_err());
            bad_thread.join().unwrap()?;
        }

        // 4. Duplicate session_id across two distinct Spark ranks fails closed on coordinator.
        let dup_listeners = [
            std::net::TcpListener::bind("127.0.0.1:0")?,
            std::net::TcpListener::bind("127.0.0.1:0")?,
        ];
        let dup_peers: Vec<SocketAddr> = dup_listeners.iter().map(|l| l.local_addr().unwrap()).collect();
        let dup_handles: Vec<_> = dup_listeners.into_iter().enumerate().map(|(rank, listener)| {
            std::thread::spawn(move || -> Result<()> {
                let (server, _) = listener.accept()?;
                let err = receive_worker_selection_with_preweight(
                    &server,
                    rank,
                    2,
                    Some(0xDEAD_BEEF),
                    Duration::from_secs(3),
                    Some(|| Ok(test_preweight_sample(rank, 2, 0xDEAD_BEEF))),
                ).unwrap_err();
                assert!(err.is::<PreweightProbeOnly>());
                Ok(())
            })
        }).collect();
        let dup_err = probe_preweight_memory(&dup_peers, Duration::from_secs(3)).unwrap_err();
        assert!(dup_err.to_string().contains("duplicate Spark worker session_id"), "unexpected err: {dup_err:#}");
        for handle in dup_handles {
            handle.join().unwrap()?;
        }

        // 5. Unreachable peer fails closed within timeout.
        let closed = std::net::TcpListener::bind("127.0.0.1:0")?;
        let closed_addr = closed.local_addr()?;
        drop(closed);
        assert!(probe_preweight_memory(&[closed_addr], Duration::from_millis(200)).is_err());
        Ok(())
    }

    /// Review #1714 Nit: `ModelAdmissionResponse.remote_engram` is a required typed field with
    /// zero `#[serde(default)]` compat shim, `#[serde(deny_unknown_fields)]` preserved, bumped
    /// `VERSION`/`PMUL1X_VERSION`, and strict consistency enforcement against `RemoteEngramSelection`.
    #[test]
    fn model_admission_response_requires_remote_engram_and_validates_against_selection() -> Result<()> {
        use cuteafd_core::{ModelAdmissionResponse, RemoteEngramAdmissionOutcome};

        assert_eq!(VERSION, 12);
        assert_eq!(PMUL1X_VERSION, 13);

        let base = admission_selection();
        let base_report = admission_report(&base);
        validate_admission_response(&base, 0, Some(&base_report))?;

        // Missing `remote_engram` field MUST fail deserialization (no `#[serde(default)]` shim).
        let mut json = serde_json::to_value(&base_report)?;
        json.as_object_mut().unwrap().remove("remote_engram");
        assert!(
            serde_json::from_value::<ModelAdmissionResponse>(json).is_err(),
            "ModelAdmissionResponse without required remote_engram must fail JSON decode"
        );

        // Unknown field on `ModelAdmissionResponse` or `RemoteEngramSelection` fails closed.
        let mut extra = serde_json::to_value(&base_report)?;
        extra.as_object_mut().unwrap().insert("optional_fallback".into(), serde_json::json!(true));
        assert!(serde_json::from_value::<ModelAdmissionResponse>(extra).is_err());
        assert!(
            serde_json::from_value::<RemoteEngramSelection>(serde_json::json!({
                "row_bytes": 264,
                "push_host_arena": true,
                "optional_fallback": true,
            }))
            .is_err(),
            "RemoteEngramSelection must refuse unknown optional_fallback field"
        );

        // Absent Remote Engram selection requires `NotRequested`.
        {
            let mut ok_report = admission_report(&base);
            assert_eq!(ok_report.remote_engram, RemoteEngramAdmissionOutcome::NotRequested);
            validate_admission_response(&base, 0, Some(&ok_report))?;
            ok_report.remote_engram = RemoteEngramAdmissionOutcome::Accepted;
            assert!(validate_admission_response(&base, 0, Some(&ok_report)).is_err());
            ok_report.remote_engram = RemoteEngramAdmissionOutcome::Declined {
                reason: "unexpected".into(),
            };
            assert!(validate_admission_response(&base, 0, Some(&ok_report)).is_err());
        }

        // Both SparkNestPush (`push_host_arena: true`) and SparkLocalMount (`push_host_arena: false`)
        // require `Accepted` or `Declined { non-empty reason }` and reject `NotRequested`.
        for push_host_arena in [true, false] {
            let sel = base.clone().with_remote_engram(RemoteEngramSelection {
                row_bytes: 264,
                push_host_arena,
            })?;
            let mut report = admission_report(&sel);
            assert_eq!(report.remote_engram, RemoteEngramAdmissionOutcome::Accepted);
            validate_admission_response(&sel, 0, Some(&report))?;

            report.remote_engram = RemoteEngramAdmissionOutcome::Declined {
                reason: "rank 1 THP allocation refused".into(),
            };
            validate_admission_response(&sel, 0, Some(&report))?;

            report.remote_engram = RemoteEngramAdmissionOutcome::Declined { reason: "   ".into() };
            assert!(validate_admission_response(&sel, 0, Some(&report)).is_err());

            report.remote_engram = RemoteEngramAdmissionOutcome::NotRequested;
            assert!(validate_admission_response(&sel, 0, Some(&report)).is_err());
        }
        Ok(())
    }

    #[test]
    fn remote_engram_worker_selection_accepts_all_six_supported_row_widths_and_rejects_others() -> Result<()> {
        let base = admission_selection();
        for row_bytes in [100u32, 128, 144, 160, 264, 320] {
            for push_host_arena in [true, false] {
                let sel = base.clone().with_remote_engram(RemoteEngramSelection {
                    row_bytes,
                    push_host_arena,
                })?;
                sel.validate_for(&base.identity)?;
                assert_eq!(sel.remote_engram().unwrap().row_bytes, row_bytes);
                assert_eq!(sel.remote_engram().unwrap().push_host_arena, push_host_arena);
            }
        }
        for bad_width in [0u32, 64, 99, 101, 127, 129, 143, 145, 159, 161, 256, 263, 265, 319, 321, 512] {
            let err = base
                .clone()
                .with_remote_engram(RemoteEngramSelection {
                    row_bytes: bad_width,
                    push_host_arena: true,
                })
                .expect_err("unsupported Remote Engram row width must fail closed");
            assert!(
                err.to_string().contains("invalid Remote Engram row width"),
                "width {bad_width}: {err:#}"
            );
        }
        Ok(())
    }

    /// Review #1734 Important #2: recovery probes in `probe_ready_replies_bounded` and
    /// `PendingModelAdmission::collect_ready_replies_bounded` thread the caller/owner
    /// `AdmissionCancel` so cancellation wakes stalled probe reads immediately instead of waiting
    /// out the full probe timeout.
    #[test]
    fn recovery_probes_honor_admission_cancel_immediately() -> Result<()> {
        use std::io::Read;
        use std::sync::mpsc;

        let selection = admission_selection();
        let long_timeout = Duration::from_secs(30);
        let prompt = Duration::from_secs(5);

        // 1. Direct `probe_ready_replies_bounded` wakes promptly when `cancel` fires.
        {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let peer = listener.local_addr()?;
            let cancel = AdmissionCancel::default();
            let cancel_trigger = cancel.clone();
            let (accepted_tx, accepted_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || -> Result<()> {
                let (mut stream, _) = listener.accept()?;
                receive_worker_selection(&stream, 0, long_timeout)?;
                accepted_tx.send(())?;
                stream.set_read_timeout(Some(prompt))?;
                // Keep socket open without replying until cancellation closes it.
                let _ = stream.read(&mut [0u8; 1]);
                Ok(())
            });
            let canceller = std::thread::spawn(move || {
                accepted_rx.recv_timeout(prompt).expect("probe reached worker");
                cancel_trigger.cancel();
            });
            let started = Instant::now();
            let replies = probe_ready_replies_bounded(&[peer], &selection, &[0], long_timeout, &cancel);
            assert!(replies.is_empty());
            assert!(
                started.elapsed() < prompt,
                "probe_ready_replies_bounded ignored AdmissionCancel and blocked {:?}",
                started.elapsed()
            );
            canceller.join().unwrap();
            worker.join().unwrap()?;
        }

        // 2. `PendingModelAdmission::collect_ready_replies_bounded` reconnect probe wakes promptly
        //    when the owner's `cancellation_handle()` fires.
        {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let peer = listener.local_addr()?;
            let (reconnected_tx, reconnected_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || -> Result<()> {
                // First connection (from `start_model_admission`): accept, read Start, and close
                // immediately to force `collect_ready_replies_bounded` into its reconnect probe.
                let (first, _) = listener.accept()?;
                receive_worker_selection(&first, 0, long_timeout)?;
                drop(first);

                // Second connection (the reconnect probe): accept, read Start, hold open silently
                // until `cancellation_handle().cancel()` shuts it down.
                let (mut second, _) = listener.accept()?;
                receive_worker_selection(&second, 0, long_timeout)?;
                reconnected_tx.send(())?;
                second.set_read_timeout(Some(prompt))?;
                let _ = second.read(&mut [0u8; 1]);
                Ok(())
            });
            let pending = start_model_admission(&[peer], &selection, long_timeout)?;
            let cancel = pending.cancellation_handle();
            let canceller = std::thread::spawn(move || {
                reconnected_rx
                    .recv_timeout(prompt)
                    .expect("reconnect probe reached worker");
                cancel.cancel();
            });
            let started = Instant::now();
            let replies = pending.collect_ready_replies_bounded(long_timeout);
            assert!(replies.is_empty());
            assert!(
                started.elapsed() < prompt,
                "collect_ready_replies_bounded reconnect probe ignored AdmissionCancel and blocked {:?}",
                started.elapsed()
            );
            canceller.join().unwrap();
            worker.join().unwrap()?;
        }

        Ok(())
    }
}
