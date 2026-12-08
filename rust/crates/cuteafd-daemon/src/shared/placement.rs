//! Shared startup admission protocols.
pub(crate) mod layers;
pub(crate) mod preweight;

use cuteafd_loader::plan::checkpoint::Exlr8Codec;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, ModelAdmissionResponse, SparkRings};
use cuteafd_loader::placement::{SparkAssignment, SparkResidentLayout, SparkWorkingSet};
use cuteafd_transport::worker_selection::{
    ModelAdmission, RemoteEngramSelection, WorkerIdentity, WorkerSelection,
};
use std::{net::SocketAddr, time::Duration};

const ADMISSION_TIMEOUT_ENV: &str = "CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS";

fn admission_timeout(value: Option<&str>) -> Result<Duration> {
    let seconds = value.unwrap_or("1200").parse::<u64>()
        .with_context(|| format!("{ADMISSION_TIMEOUT_ENV} must be positive integer seconds"))?;
    ensure!(seconds > 0 && std::time::Instant::now().checked_add(Duration::from_secs(seconds)).is_some(),
        "{ADMISSION_TIMEOUT_ENV} must be positive, representable seconds");
    Ok(Duration::from_secs(seconds))
}

/// Header-derived expectations exist before workers load or coordinator owners allocate.
pub(crate) struct SparkAdmission {
    selection: WorkerSelection,
    assignments: Vec<SparkAssignment>,
    execution_owners: Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>,
    push_snapshot: Option<std::path::PathBuf>,
    push_manifest: Option<String>,
    /// Qwen4 MoE Spark ranks: the contiguous target layers each rank's arena holds.
    qwen4moe: Option<std::ops::Range<usize>>,
    /// Optional Remote Engram fill plan (SparkNest host-push or M2c RDMA_WRITE fallback).
    engram_fill: Option<super::memory::push_engram::EngramFillCoordinatorPlan>,
    engram_pushed_map: Option<cuteafd_core::remote_arena::EngramColumnMap>,
    view: cuteafd_loader::plan::checkpoint::CheckpointView,
}

impl SparkAdmission {
    #[cfg(test)]
    pub(crate) fn plan_original_for_test(snapshot: &std::path::Path, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader::OfficialV41Catalog>, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission) -> Result<Self> {
        Self::plan_hqa_manifest_for_test(snapshot, geometry, catalog, working, world, model, None)
    }

    #[cfg(test)]
    fn plan_hqa_manifest_for_test(snapshot: &std::path::Path, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader::OfficialV41Catalog>, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission,
        manifest: Option<&str>) -> Result<Self> {
        Self::plan_view(&cuteafd_loader::plan::checkpoint::CheckpointView::select(snapshot,
            cuteafd_loader::plan::checkpoint::CoreView::Original)?, geometry, catalog, working,
            world, model, manifest)
    }

    pub(crate) fn plan_view(view: &cuteafd_loader::plan::checkpoint::CheckpointView, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader::OfficialV41Catalog>, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission, manifest: Option<&str>) -> Result<Self> {
        Self::plan_view_programs(view, geometry, catalog, working, world, model, manifest, None)
    }

    pub(crate) fn plan_view_programs(view: &cuteafd_loader::plan::checkpoint::CheckpointView, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader::OfficialV41Catalog>, working: &SparkWorkingSet, world: usize,
        model: ModelAdmission, manifest: Option<&str>, programs: Option<&cuteafd_ffi::pmul1x::RolePrograms>) -> Result<Self> {
        let snapshot = view.snapshot();
        let hybrid = view.hybrid_codec() == Some(Exlr8Codec::Pmul1xF16K1p5);
        ensure!(hybrid == programs.is_some(), "PMUL Spark admission requires a matching validated role program");
        let pmul = if hybrid {
            if view.is_native_exlr8_v4() {
                let expected = view.exlr8_v4_manifest()
                    .context("native EXLR8 v4 Kimi Spark admission missing selected manifest")?;
                ensure!(manifest == Some(expected.name.as_str()),
                    "native EXLR8 v4 Kimi Spark admission manifest {:?} differs from selected '{}'",
                    manifest, expected.name);
            } else {
                ensure!(manifest.is_none(), "Kimi PMUL1x-F16 has no v2 bootstrap manifest");
            }
            super::spark_topology::require_pmul1x_admission(&model, cuteafd_core::spark_reply::requested())?;
            let catalog = catalog.context("Kimi PMUL Spark admission needs selected catalog")?;
            ensure!(catalog.routed_experts().geometry()? == geometry
                && catalog.selected_view().is_some_and(|v| v.fingerprint()==view.fingerprint()),
                "PMUL Spark rank source or geometry differs from coordinator");
            Some((catalog.pmul1x().context("Kimi routed catalog has no PMUL weights")?, programs.context("PMUL Spark role")?))
        } else { None };
        let selection = Self::selection(view, geometry, working, world, &model, manifest, programs)?;
        // Idle workers still acknowledge the identity, but need no storage package.
        let assignments = if working.spark_layers.is_empty() {
            Self::idle(world)?
        } else if let Some((catalog, programs)) = pmul {
            (0..world).map(|rank| SparkAssignment::from_pmul1x(catalog, working, world, rank,
                &model.endpoints, model.rings, programs)).collect::<Result<Vec<_>>>()?
        } else if let Some(manifest) = manifest {
            use cuteafd_loader::plan::exlr8::residency::{ExpertSet, Residency};
            let catalog = catalog.context("EXLR8 Spark admission needs native catalog")?;
            ensure!(catalog.exlr8_codec() == Some(Exlr8Codec::E4m3V2)
                && catalog.routed_experts().geometry()? == geometry,
                "EXLR8 Spark admission catalog differs from coordinator");
            crate::shared::spark_topology::require_world(
                crate::shared::spark_topology::world(world)?, catalog, &working.spark_layers)?;
            ensure!(model.endpoints.iter().all(|endpoint|
                endpoint.ingress == cuteafd_core::SparkIngress::Fp8K32),
                "EXLR8 Spark admission requires FP8 K32 endpoints");
            (0..world).map(|rank| {
                let mut assignment = SparkAssignment { rank: u32::try_from(rank)?, resident_bytes: 0,
                    slices: vec![], io: working.rank_endpoints_io(rank, geometry, &model.endpoints, model.rings)? };
                for &layer in &working.spark_layers {
                    ensure!(layer >= catalog.routed_experts().first_layer && layer < geometry.layers as usize,
                        "EXLR8 selected layer outside native backbone");
                    let layout = Residency::plan(snapshot, manifest, layer, world, rank, ExpertSet::Routed)?;
                    assignment.resident_bytes = assignment.resident_bytes.checked_add(layout.resident_bytes as u64)
                        .context("EXLR8 Spark assignment resident overflow")?;
                    assignment.slices.push(layout.spark_slice()?.into());
                }
                Ok(assignment)
            }).collect::<Result<Vec<_>>>()?
        } else {
            let catalog = catalog.context("Spark admission needs routed checkpoint headers")?;
            ensure!(catalog.routed_experts().geometry()? == geometry,
                "Spark admission catalog geometry differs from coordinator");
            crate::shared::spark_topology::require_supported(catalog)?;
            let tp = world;
            let headers = cuteafd_loader::plan::files::open_role_view(view,
                cuteafd_loader::plan::files::ReadRole::Spark { rank: 0, world: tp })?;
            // Ergo workers admit the source-locked native registry (see
            // service::validate_topology), not the generic package table,
            // which does not carry Ergo. Expect what the workers load.
            let recipe = if geometry.family() == Some("ergo") {
                cuteafd_loader::plan::experts::checkpoint_ergo_native_recipe(&headers, tp, &working.spark_layers)?
            } else {
                cuteafd_loader::plan::experts::checkpoint_spark_recipe(&headers, tp, &working.spark_layers)?
            };
            (0..world).map(|rank| {
                let shard = rank;
                let layout = if catalog.exl3().is_some() {
                    SparkResidentLayout::Exl3 { world: tp, rank: shard }
                } else if catalog.fp8().is_some() {
                    SparkResidentLayout::Fp8 { world: tp, rank: shard, slicing: recipe.slicing }
                } else if catalog.nvfp4().is_some() {
                    SparkResidentLayout::Nvfp4 { world: tp, rank: shard,
                        stored_width: *recipe.widths.get(shard).context("Spark recipe has no rank width")? }
                } else { SparkResidentLayout::Native { world: tp, rank: shard } };
                SparkAssignment::from_catalog(catalog, working, rank, layout, &model.endpoints, model.rings)
                    .with_context(|| format!("Spark admission rank {rank} checkpoint assignment"))
            }).collect::<Result<Vec<_>>>()?
        };
        let push_policy = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(snapshot)?;
        let push_snapshot = if catalog.is_some_and(|c|
            c.exlr8_codec() != Some(Exlr8Codec::E4m3V2) || manifest.is_some())
            && !working.spark_layers.is_empty() && assignments.iter().all(|a| a.resident_bytes > 0)
            && push_policy == crate::shared::experts::rtx::push::PushPolicy::Required {
            Some(snapshot.to_path_buf())
        } else { None };
        let selection = if push_snapshot.is_some() { selection.with_push_weights() } else { selection };
        Ok(Self { selection, assignments, execution_owners: None, push_snapshot, push_manifest: manifest.map(str::to_owned),
            qwen4moe: None, engram_fill: None, engram_pushed_map: None, view: view.clone() })
    }

    /// Qwen4 MoE ranks, from the model geometry alone (it has no expert catalog): each
    /// rank's unit-major arena of the selected contiguous target layers, at exactly the
    /// bytes and sealed unit-map slices its worker loads and reports. On SparkNest the
    /// ranks join one push group (coordinator GPUs push their own sets separately);
    /// elsewhere each rank mounts.
    pub(crate) fn plan_qwen4moe(view: &cuteafd_loader::plan::checkpoint::CheckpointView,
        cfg: &cuteafd_loader::families::qwen4::Qwen4Config, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission) -> Result<Self> {
        use cuteafd_loader::placement::families::qwen4::moe_experts::{ExpertArena, ExpertHome};
        let geometry = ExpertGeometry::QWEN4_MOE;
        let selection = Self::selection(view, geometry, working, world, &model, None, None)?;
        ensure!(model.endpoints.iter().all(|endpoint| endpoint.ingress == cuteafd_core::SparkIngress::Bf16),
            "Qwen4 MoE Spark admission requires BF16 endpoints");
        let mut layers = None;
        let assignments = match (working.spark_layers.first(), working.spark_layers.last()) {
            (Some(&first), Some(&last)) => {
                layers = Some(first..last + 1);
                ensure!(working.spark_layers.iter().copied().eq(first..=last),
                    "Qwen4 MoE Spark ranks hold one contiguous target range");
                (0..world).map(|rank| {
                    let mut sets = ExpertArena::assigned(cfg, ExpertHome::Spark { world, rank }, first..last + 1, false)?;
                    ensure!(sets.len() == 1, "Qwen4 MoE Spark rank plans one target set");
                    let arena = sets.pop().context("Qwen4 MoE Spark target set missing")?;
                    Ok(SparkAssignment { rank: u32::try_from(rank)?, resident_bytes: arena.layout.bytes() as u64,
                        slices: arena.layers.iter().map(|layer| layer.spark_slice().map(Into::into)).collect::<Result<_, _>>()?,
                        io: working.rank_endpoints_io(rank, geometry, &model.endpoints, model.rings)? })
                }).collect::<Result<Vec<_>>>()?
            }
            _ => Self::idle(world)?,
        };
        let push_snapshot = (layers.is_some() && crate::shared::experts::rtx::push::PushPolicy::for_snapshot(view.snapshot())?
            == crate::shared::experts::rtx::push::PushPolicy::Required).then(|| view.snapshot().to_path_buf());
        let selection = if push_snapshot.is_some() { selection.with_push_weights() } else { selection };
        Ok(Self { selection, assignments, execution_owners: None, push_snapshot, push_manifest: None,
            qwen4moe: layers, engram_fill: None, engram_pushed_map: None, view: view.clone() })
    }

    fn selection(view: &cuteafd_loader::plan::checkpoint::CheckpointView, geometry: ExpertGeometry,
        working: &SparkWorkingSet, world: usize, model: &ModelAdmission, manifest: Option<&str>,
        programs: Option<&cuteafd_ffi::pmul1x::RolePrograms>) -> Result<WorkerSelection> {
        ensure!(working.spark_layers.is_empty() || working.spark_ranks == world,
            "Spark admission working-set world differs from launched peers");
        let identity = WorkerIdentity::from_view_programs(view, geometry,
            crate::shared::spark_topology::world(world)?, manifest, programs)?;
        WorkerSelection::new(identity, &working.spark_layers)?.with_model(model.clone())
    }

    fn idle(world: usize) -> Result<Vec<SparkAssignment>> {
        (0..world).map(|rank| Ok(SparkAssignment { rank: u32::try_from(rank)?, resident_bytes: 0,
            slices: vec![], io: Default::default() })).collect()
    }

    pub(crate) fn with_execution_owners(mut self, owners: Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>) -> Result<Self> {
        ensure!(owners.len() == self.assignments.len(), "Spark execution owner count differs from admitted ranks");
        self.execution_owners = Some(owners);
        Ok(self)
    }

    pub(crate) fn with_expected_worker_sessions(mut self, sessions: Vec<u64>) -> Result<Self> {
        self.selection = self.selection.with_expected_worker_sessions(sessions)?;
        Ok(self)
    }

    /// Attaches a Remote Engram fill plan to this Spark admission. When `plan` selected
    /// SparkNest host-arena push, every Spark worker receives the paired/interleaved host-arena
    /// passes during admission before acknowledging; otherwise M2c's coordinator `RDMA_WRITE`
    /// fallback plan is returned from [`PendingSparkAdmission::wait_with_engram_plan`].
    pub(crate) fn with_remote_engram(
        mut self,
        plan: super::memory::push_engram::EngramFillCoordinatorPlan,
    ) -> Result<Self> {
        ensure!(
            plan.column_map.num_ranks() == self.assignments.len(),
            "Remote Engram fill rank count {} differs from admitted Spark world {}",
            plan.column_map.num_ranks(),
            self.assignments.len()
        );
        let row_bytes = u32::try_from(plan.column_map.row_bytes())
            .context("Remote Engram row width overflows u32")?;
        self.selection = self.selection.with_remote_engram(RemoteEngramSelection {
            row_bytes,
            push_host_arena: plan.uses_sparknest_push(),
        })?;
        self.engram_fill = Some(plan);
        Ok(self)
    }

    fn reconcile(&self, reports: &[ModelAdmissionResponse]) -> Result<()> {
        ensure!(reports.len() == self.assignments.len(), "Spark admission response count differs from launched peers");
        for (assignment, report) in self.assignments.iter().zip(reports) {
            assignment.validate(report)?;
            if let Some(owners) = &self.execution_owners {
                let expected = owners.get(assignment.rank as usize).copied().context("Spark rank outside admitted execution owners")?;
                ensure!(report.runtime.sample.arch == "sm_121" && report.runtime.sample.sms == 48
                    && report.runtime.workspace_bytes == expected.device_bytes
                    && report.runtime.pinned_workspace_bytes == expected.pinned_bytes,
                    "Spark rank {} SM121 workspace receipt ({}, {}) differs from admission ({}, {})",
                    assignment.rank, report.runtime.workspace_bytes, report.runtime.pinned_workspace_bytes,
                    expected.device_bytes, expected.pinned_bytes);
            }
        }
        Ok(())
    }

    pub(crate) fn start(self, peers: &[SocketAddr]) -> Result<PendingSparkAdmission> {
        self.start_with(peers, None)
    }

    /// Test-only: the exact layer list and per-rank assignments the workers
    /// are told, for plan dumps that rebuild the group's plans offline.
    #[cfg(test)]
    pub(crate) fn admitted(&self) -> (Vec<usize>, &[cuteafd_loader::placement::SparkAssignment]) {
        (self.selection.layers(), &self.assignments)
    }

    /// Whether this admission opens a push group (Spark experts on SparkNest).
    pub(crate) fn pushes(&self) -> bool { self.push_snapshot.is_some() }

    /// Whether coordinator GPUs may join this admission's push group as ranks:
    /// every supported Spark format accepts coordinator entries after its own.
    pub(crate) fn coordinator_pushes(&self) -> bool { self.pushes() }

    /// `coordinator`: in-process coordinator-GPU ranks joining the Spark push
    /// group (loopback streams in rank order, and their plan entries).
    pub(crate) fn start_with(mut self, peers: &[SocketAddr],
        coordinator: Option<(Vec<std::net::TcpStream>, super::memory::push_exl3::CoordinatorRanks)>)
        -> Result<PendingSparkAdmission> {
        ensure!(coordinator.is_none() || self.pushes(),
            "coordinator push ranks without a Spark push group");
        let value = std::env::var(ADMISSION_TIMEOUT_ENV).ok();
        let timeout = admission_timeout(value.as_deref())?;
        let pending = cuteafd_transport::worker_selection::start_model_admission(
            peers, &self.selection, timeout)
            .with_context(|| format!("Spark worker admission start failed (timeout {} s)", timeout.as_secs()))?;
        ensure!(coordinator.is_none() || self.qwen4moe.is_none(),
            "Qwen4 MoE coordinator sets push in their own group");
        let engram_push_plan = if self
            .engram_fill
            .as_ref()
            .is_some_and(|plan| plan.uses_sparknest_push())
        {
            let plan = self.engram_fill.take().expect("checked is_some");
            self.engram_pushed_map = Some(plan.column_map.clone());
            Some(plan)
        } else {
            None
        };
        let pending = if self.push_snapshot.is_some() || engram_push_plan.is_some() {
            let snapshot = self.push_snapshot.clone();
            let qwen4moe = self.qwen4moe.clone();
            let assignments = self.assignments.clone();
            let layers = self.selection.layers();
            let manifest = self.push_manifest.clone();
            let view = self.view.clone();
            let cancel = pending.cancellation_handle();
            let (streams, ranks) = match coordinator {
                Some((streams, ranks)) => (streams, Some(ranks)),
                None => (Vec::new(), None),
            };
            AdmissionWait::Push(PushAdmissionDriver { cancel, thread: Some(std::thread::spawn(move || {
                let mut pending = pending;
                if let Some(snapshot) = snapshot {
                    pending.push_weights(streams, |offers| {
                        if let Some(layers) = qwen4moe.clone() {
                            return super::memory::push_qwen4moe::prepare(&snapshot, layers, &assignments, offers);
                        }
                        let started = std::time::Instant::now();
                        let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
                        tracing::info!(elapsed_ms = started.elapsed().as_millis(),
                            "Spark push admission catalog opened");
                        if catalog.pmul1x().is_some() {
                            super::memory::push_pmul1x::prepare(&cuteafd_loader::push_load::PushClient::default(),
                                &snapshot, &catalog, &layers, &assignments, offers, ranks.as_ref())
                        } else if let Some(manifest) = manifest.as_deref() {
                            super::memory::push_exlr8::prepare(&snapshot, &catalog, manifest, &layers, &assignments, offers, ranks.as_ref())
                        } else if catalog.exl3().is_some() {
                            super::memory::push_exl3::prepare(&snapshot, &catalog, &layers, &assignments, offers, ranks.as_ref())
                        } else if catalog.fp8().is_some() {
                            super::memory::push_fp8::prepare(&snapshot, &catalog, &assignments, offers, ranks.as_ref())
                        } else {
                            super::memory::push_native::prepare(&snapshot, &catalog, &assignments, offers, ranks.as_ref())
                        }
                    })?;
                }
                if let Some(engram_plan) = engram_push_plan {
                    let client = cuteafd_loader::push_load::PushClient::default();
                    let exec = super::memory::push_engram::execute_engram_fill::<
                        cuteafd_transport::remote_arena::NativeRemoteArenaBackend,
                    >(
                        &engram_plan,
                        &client,
                        |_kind, prepare| pending.push_host_arena_pass(prepare),
                        &[],
                        &mut [],
                        None,
                        timeout,
                    )?;
                    if let super::memory::push_engram::EngramFillExecutionReport::SparkNestPush(report) = exec {
                        tracing::info!(
                            encoding = ?report.encoding,
                            interleaved = report.interleaved,
                            passes = ?report.passes_committed,
                            total_bytes = report.total_bytes,
                            per_rank_bytes = ?report.per_rank_bytes,
                            "Remote Engram SparkNest host-arena push committed across all Spark ranks"
                        );
                    }
                }
                pending.wait()
            })) })
        } else {
            // Callers add coordinator ranks only when this admission pushes.
            ensure!(coordinator.is_none(), "coordinator push ranks without a Spark push group");
            AdmissionWait::Mount(pending)
        };
        Ok(PendingSparkAdmission { plan: self, pending, timeout })
    }

    pub(crate) fn select(self, peers: &[SocketAddr]) -> Result<()> {
        self.start(peers)?.wait()
    }
}

struct PushAdmissionDriver {
    cancel: cuteafd_transport::worker_selection::AdmissionCancel,
    thread: Option<std::thread::JoinHandle<Result<Vec<ModelAdmissionResponse>>>>,
}
impl PushAdmissionDriver {
    fn wait(mut self) -> Result<Vec<ModelAdmissionResponse>> {
        self.thread.take().expect("owned admission driver").join()
            .map_err(|_| anyhow::anyhow!("Spark push admission driver panicked"))?
    }
}
impl Drop for PushAdmissionDriver {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

enum AdmissionWait {
    Mount(cuteafd_transport::worker_selection::PendingModelAdmission),
    Push(PushAdmissionDriver),
}

pub(crate) struct PendingSparkAdmission {
    plan: SparkAdmission,
    pending: AdmissionWait,
    timeout: Duration,
}

/// Outcome of Remote Engram admission after Spark workers acknowledge startup.
pub(crate) enum CompletedEngramAdmission {
    /// Remote Engram was not active for this Spark admission.
    Inactive,
    /// SparkNest host-arena push already delivered and verified every Engram column on all Sparks;
    /// coordinator attaches directly as `REMOTE_READ`-only `ENGRAM_SERVING` (zero fill MR).
    SparkNestPushed {
        column_map: cuteafd_core::remote_arena::EngramColumnMap,
    },
    /// Non-pushable snapshot: coordinator must attach `ENGRAM_FILL`, stream `fill_spark_engram`,
    /// then execute `EngramFillComplete` -> `ENGRAM_SERVING`.
    CoordinatorRdmaWrite {
        plan: super::memory::push_engram::EngramFillCoordinatorPlan,
    },
}

impl PendingSparkAdmission {
    pub(crate) fn wait(self) -> Result<()> {
        self.wait_with_engram_admission().map(|_| ())
    }

    /// Waits for Spark admission reconciliation and reports whether Remote Engram was inactive,
    /// already host-pushed via SparkNest, or deferred to coordinator `RDMA_WRITE` fill.
    pub(crate) fn wait_with_engram_admission(mut self) -> Result<CompletedEngramAdmission> {
        let reports = match self.pending {
            AdmissionWait::Mount(pending) => pending.wait(),
            AdmissionWait::Push(driver) => driver.wait(),
        }
            .with_context(|| format!("Spark worker admission failed (timeout {} s)", self.timeout.as_secs()))?;
        self.plan.reconcile(&reports)?;
        for report in reports {
            super::memory_report::reconcile::spark_ready(&report);
            tracing::info!(rank = report.rank, resident_bytes = report.resident_bytes,
                workspace_bytes = report.runtime.workspace_bytes, ring_bytes = report.mapped_ring_bytes,
                slices = ?report.slices, "Spark checkpoint assignment reconciled before transport connection");
        }
        if let Some(plan) = self.plan.engram_fill.take() {
            Ok(CompletedEngramAdmission::CoordinatorRdmaWrite { plan })
        } else if let Some(column_map) = self.plan.engram_pushed_map.take() {
            Ok(CompletedEngramAdmission::SparkNestPushed { column_map })
        } else {
            Ok(CompletedEngramAdmission::Inactive)
        }
    }
}

/// Placement and reservations are final; only worker validation is pending.
/// Keep loaded owners local until validation succeeds, before any serving pool or link.
pub(crate) fn load_while_admitting<T>(pending: Option<PendingSparkAdmission>,
    load: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = std::time::Instant::now();
    tracing::info!(spark_pending = pending.is_some(), "loading admitted coordinator target weights");
    let loaded = load()?;
    tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64,
        "coordinator target weights loaded; awaiting Spark admission");
    if let Some(pending) = pending { pending.wait()?; }
    Ok(loaded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use cuteafd_core::{RuntimeSample, SparkEndpoint, SparkIngress, SparkRuntimeInventory};

    struct LoadedOwners(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl Drop for LoadedOwners {
        fn drop(&mut self) { self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst); }
    }

    fn pending_fixture() -> Result<(PendingSparkAdmission, Vec<std::net::TcpListener>)> {
        let plan = idle_plan()?;
        let listeners = (0..2).map(|_| std::net::TcpListener::bind("127.0.0.1:0"))
            .collect::<std::io::Result<Vec<_>>>()?;
        let peers = listeners.iter().map(|listener| listener.local_addr())
            .collect::<std::io::Result<Vec<_>>>()?;
        // A hang guard: the fixtures release their workers by event.
        let timeout = Duration::from_secs(60);
        let pending = cuteafd_transport::worker_selection::start_model_admission(
            &peers, &plan.selection, timeout)?;
        Ok((PendingSparkAdmission { plan, pending: AdmissionWait::Mount(pending), timeout }, listeners))
    }

    #[test]
    fn push_driver_drop_cancels_open_ready_rehandshakes() -> Result<()> {
        use std::{io::Read, sync::mpsc};
        let plan = idle_plan()?;
        let listeners = (0..2).map(|_| std::net::TcpListener::bind("127.0.0.1:0"))
            .collect::<std::io::Result<Vec<_>>>()?;
        let peers = listeners.iter().map(|listener| listener.local_addr())
            .collect::<std::io::Result<Vec<_>>>()?;
        // The admission bound the drop must not wait out: far beyond the
        // generous bounds below, so finishing at all proves the cancel.
        let timeout = Duration::from_secs(120);
        let prompt = Duration::from_secs(30);
        let pending = cuteafd_transport::worker_selection::start_model_admission(&peers, &plan.selection, timeout)?
            .with_ready_attempt(Duration::from_millis(300));
        let driver = PushAdmissionDriver { cancel: pending.cancellation_handle(),
            thread: Some(std::thread::spawn(move || pending.wait())) };
        std::thread::scope(|scope| -> Result<()> {
            let (ready_tx, ready_rx) = mpsc::channel();
            let workers: Vec<_> = listeners.into_iter().enumerate().map(|(rank, listener)| {
                let ready_tx = ready_tx.clone();
                scope.spawn(move || -> Result<()> {
                    listener.set_nonblocking(true)?;
                    let mut held = Vec::new();
                    let deadline = std::time::Instant::now() + prompt;
                    while held.len() < 2 {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                stream.set_nonblocking(false)?;
                                cuteafd_transport::worker_selection::receive_worker_selection(&stream, rank, timeout)?;
                                held.push(stream);
                            }
                            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                                ensure!(std::time::Instant::now() < deadline, "retry did not arrive");
                                std::thread::sleep(Duration::from_millis(10));
                            }
                            Err(error) => return Err(error.into()),
                        }
                    }
                    ready_tx.send(())?;
                    for mut stream in held {
                        stream.set_read_timeout(Some(prompt))?;
                        assert_eq!(stream.read(&mut [0u8; 1])?, 0);
                    }
                    Ok(())
                })
            }).collect();
            for _ in 0..2 { ready_rx.recv_timeout(prompt)?; }
            let start = std::time::Instant::now();
            drop(driver);
            assert!(start.elapsed() < prompt, "driver drop took {:?}", start.elapsed());
            for worker in workers { worker.join().unwrap()?; }
            Ok(())
        })
    }

    #[test]
    fn rank_rejection_cancels_silent_sibling_immediately() -> Result<()> {
        use std::{io::Read, sync::mpsc};
        let plan = idle_plan()?;
        let listeners = (0..2).map(|_| std::net::TcpListener::bind("127.0.0.1:0"))
            .collect::<std::io::Result<Vec<_>>>()?;
        let peers = listeners.iter().map(|listener| listener.local_addr())
            .collect::<std::io::Result<Vec<_>>>()?;
        // The silent sibling would hold the admission for this whole bound:
        // far beyond `prompt`, so meeting `prompt` proves the cancel.
        let timeout = Duration::from_secs(120);
        let prompt = Duration::from_secs(30);
        let pending = cuteafd_transport::worker_selection::start_model_admission(&peers, &plan.selection, timeout)?;
        let (mut first, _) = listeners[0].accept()?;
        cuteafd_transport::worker_selection::receive_worker_selection(&first, 0, timeout)?;
        let (mut silent, _) = listeners[1].accept()?;
        cuteafd_transport::worker_selection::receive_worker_selection(&silent, 1, timeout)?;
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::channel();
            let waiter = scope.spawn(move || tx.send(pending.wait()).unwrap());
            let start = std::time::Instant::now();
            cuteafd_transport::worker_selection::reject_worker_selection(
                &mut first, &anyhow::anyhow!("test rank 0 refusal"))?;
            let error = rx.recv_timeout(prompt)?.expect_err("a rejected admission succeeded");
            assert!(error.is::<cuteafd_transport::worker_selection::WorkerSelectionRejected>(), "{error:#}");
            assert!(format!("{error:#}").contains("test rank 0 refusal"));
            silent.set_read_timeout(Some(prompt))?;
            assert_eq!(silent.read(&mut [0u8; 1])?, 0);
            assert!(start.elapsed() < prompt);
            waiter.join().unwrap();
            Ok(())
        })
    }

    #[test]
    fn coordinator_load_overlaps_slow_admission_and_returns_only_after_reconciliation() -> Result<()> {
        let (pending, listeners) = pending_fixture()?;
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (loaded_tx, loaded_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let mut releases = Vec::new();
        let mut workers = Vec::new();
        for (rank, listener) in listeners.into_iter().enumerate() {
            let (release, hold) = std::sync::mpsc::channel();
            releases.push(release);
            workers.push(std::thread::spawn(move || -> Result<()> {
                let (mut stream, _) = listener.accept()?;
                let selection = cuteafd_transport::worker_selection::receive_worker_selection(
                    &stream, rank, Duration::from_secs(30))?;
                hold.recv_timeout(Duration::from_secs(30))?;
                cuteafd_transport::worker_selection::acknowledge_model_admission(
                    &mut stream, rank, &selection, Some(&idle_report(rank as u32)))
            }));
        }
        let owned_drops = drops.clone();
        let coordinator = std::thread::spawn(move || {
            let result = load_while_admitting(Some(pending), || {
                loaded_tx.send(())?;
                Ok(LoadedOwners(owned_drops))
            });
            done_tx.send(result).unwrap();
        });
        loaded_rx.recv_timeout(Duration::from_secs(30))?;
        assert!(matches!(done_rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 0);
        for release in releases { release.send(())?; }
        let owners = done_rx.recv_timeout(Duration::from_secs(30))??;
        for worker in workers { worker.join().unwrap()?; }
        coordinator.join().unwrap();
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 0);
        drop(owners);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn admission_failure_after_load_drops_coordinator_owners_without_publishing() -> Result<()> {
        for reject in [false, true] {
            let (pending, listeners) = pending_fixture()?;
            let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut releases = Vec::new();
            let workers = listeners.into_iter().enumerate().map(|(rank, listener)| {
                let (release, hold) = std::sync::mpsc::channel();
                releases.push(release);
                std::thread::spawn(move || -> Result<()> {
                    let (mut stream, _) = listener.accept()?;
                    let selection = cuteafd_transport::worker_selection::receive_worker_selection(
                        &stream, rank, Duration::from_secs(30))?;
                    hold.recv_timeout(Duration::from_secs(30))?;
                    if reject {
                        if rank == 0 {
                            cuteafd_transport::worker_selection::reject_worker_selection(
                                &mut stream, &anyhow::anyhow!("fixture Spark load failed"))
                        } else {
                            // One rank's rejection cancels the sibling's pending
                            // reply now. Expect EOF, not a successful competing
                            // rejection write on a socket already shut down.
                            stream.set_read_timeout(Some(Duration::from_secs(30)))?;
                            assert_eq!(std::io::Read::read(&mut stream, &mut [0u8; 1])?, 0);
                            Ok(())
                        }
                    } else {
                        let mut report = idle_report(rank as u32);
                        report.resident_bytes = 1;
                        cuteafd_transport::worker_selection::acknowledge_model_admission(
                            &mut stream, rank, &selection, Some(&report))
                    }
                })
            }).collect::<Vec<_>>();
            let result = load_while_admitting(Some(pending), || {
                let owners = LoadedOwners(drops.clone());
                for release in releases { release.send(())?; }
                Ok(owners)
            });
            let error = result.err().expect("invalid admission returned loaded owners");
            if reject {
                assert!(error.is::<cuteafd_transport::worker_selection::WorkerSelectionRejected>(),
                    "{error:#}");
                assert!(format!("{error:#}").contains("fixture Spark load failed"));
            } else {
                assert!(format!("{error:#}").contains("resident bytes 1, expected 0"), "{error:#}");
            }
            assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
            for worker in workers { worker.join().unwrap()?; }
        }
        Ok(())
    }

    #[test]
    fn coordinator_load_failure_closes_pending_worker_connections() -> Result<()> {
        let (pending, listeners) = pending_fixture()?;
        assert!(load_while_admitting::<()>(Some(pending), || anyhow::bail!("load failed")).is_err());
        for (rank, listener) in listeners.into_iter().enumerate() {
            let (mut stream, _) = listener.accept()?;
            cuteafd_transport::worker_selection::receive_worker_selection(
                &stream, rank, Duration::from_secs(30))?;
            let mut byte = [0];
            assert_eq!(std::io::Read::read(&mut stream, &mut byte)?, 0);
        }
        Ok(())
    }

    #[test]
    fn coordinator_only_load_needs_no_worker_admission() -> Result<()> {
        assert_eq!(load_while_admitting(None, || Ok(42))?, 42);
        assert!(load_while_admitting::<()>(None, || anyhow::bail!("load failed")).is_err());
        Ok(())
    }

    #[test]
    fn admission_timeout_uses_launch_bound_and_rejects_invalid_values() -> Result<()> {
        assert_eq!(admission_timeout(Some("2400"))?, Duration::from_secs(2400));
        assert_eq!(admission_timeout(None)?, Duration::from_secs(1200));
        for value in ["", "0", "-1", "1.5", "invalid", "18446744073709551615"] {
            let error = format!("{:#}", admission_timeout(Some(value)).unwrap_err());
            assert!(error.contains(ADMISSION_TIMEOUT_ENV), "{error}");
        }
        Ok(())
    }

    #[test]
    fn admission_timeout_failure_names_the_configured_bound() -> Result<()> {
        let plan = idle_plan()?;
        let listeners = (0..2).map(|_| std::net::TcpListener::bind("127.0.0.1:0"))
            .collect::<std::io::Result<Vec<_>>>()?;
        let peers = listeners.iter().map(|listener| listener.local_addr())
            .collect::<std::io::Result<Vec<_>>>()?;
        let (release, hold) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let _streams = listeners.into_iter().map(|listener| listener.accept().unwrap())
                .collect::<Vec<_>>();
            // Held open until the 1 s admission bound has fired (released by
            // event); a worker that let go first would turn it into an EOF.
            let _ = hold.recv_timeout(Duration::from_secs(60));
        });
        let timeout = Duration::from_secs(1);
        let pending = cuteafd_transport::worker_selection::start_model_admission(
            &peers, &plan.selection, timeout)?;
        let result = PendingSparkAdmission { plan, pending: AdmissionWait::Mount(pending), timeout }.wait();
        let _ = release.send(());
        worker.join().unwrap();
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains("Spark worker admission failed (timeout 1 s)"), "{error}");
        Ok(())
    }

    fn idle_plan() -> Result<SparkAdmission> {
        let root = tempfile::tempdir()?;
        // Identity only: idle admission must not try to infer a storage recipe.
        std::fs::write(root.path().join("config.json"), b"{}")?;
        std::fs::write(root.path().join("model.safetensors.index.json"), br#"{"weight_map":{}}"#)?;
        SparkAdmission::plan_original_for_test(root.path(), ExpertGeometry::GLM5_FLASH, None,
            &SparkWorkingSet::default(), 2,
            ModelAdmission::new(vec![SparkEndpoint { ring_depth: None, capacity: 2048, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }],
                SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 },
                cuteafd_loader::plan::spark_executions::admit_family("glm5_flash",
                    &cuteafd_core::EXL3_CAPACITIES, None, 2048, 4)?)?)
    }

    #[test]
    fn qwen4_moe_ranks_are_admitted_from_the_geometry_at_their_worker_arenas() -> Result<()> {
        use cuteafd_loader::placement::families::qwen4::moe_experts::{ExpertArena, ExpertHome};
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), b"{}")?;
        std::fs::write(root.path().join("model.safetensors.index.json"), br#"{"weight_map":{}}"#)?;
        let view = cuteafd_loader::plan::checkpoint::CheckpointView::select(root.path(),
            cuteafd_loader::plan::checkpoint::CoreView::Original)?;
        let cfg = cuteafd_loader::families::qwen4::Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?)?;
        let model = |ingress| -> Result<ModelAdmission> {
            Ok(ModelAdmission::new(vec![SparkEndpoint { ring_depth: None, capacity: 4096, ingress, partial_reply_bytes: None }],
                SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 },
                cuteafd_loader::plan::spark_executions::admit_family("qwen4_moe", &[64, 128, 4096], Some(64), 4096, 1)?)?)
        };
        let working = |layers: Vec<usize>| SparkWorkingSet { rtx_layers: (0..layers[0]).collect(), spark_layers: layers,
            spark_ranks: 5, prefill_lanes: 1 };
        let plan = SparkAdmission::plan_qwen4moe(&view, &cfg, &working((3..40).collect()), 5, model(SparkIngress::Bf16)?)?;
        assert!(!plan.pushes(), "outside a SparkNest namespace Qwen4 MoE ranks mount");
        let (layers, assignments) = plan.admitted();
        assert_eq!(layers, (3..40).collect::<Vec<_>>());
        assert_eq!(assignments.len(), 5);
        for (rank, assignment) in assignments.iter().enumerate() {
            let arena = ExpertArena::assigned(&cfg, ExpertHome::Spark { world: 5, rank }, 3..40, false)?.pop().unwrap();
            assert_eq!(assignment.resident_bytes, arena.layout.bytes() as u64);
            assert_eq!(assignment.slices.len(), 37);
            for (slice, layer) in assignment.slices.iter().zip(&arena.layers) {
                assert_eq!(slice.legacy(), Some(&layer.spark_slice()?));
            }
            assert!(assignment.io.mapped_rings > 0);
        }
        // Different ranks seal different unit maps of the same layer.
        assert_ne!(assignments[0].slices[0].legacy().unwrap().unit_map, assignments[4].slices[0].legacy().unwrap().unit_map);
        assert!(SparkAdmission::plan_qwen4moe(&view, &cfg, &working(vec![3, 5]), 5, model(SparkIngress::Bf16)?).is_err());
        assert!(SparkAdmission::plan_qwen4moe(&view, &cfg, &working((3..40).collect()), 5, model(SparkIngress::Fp8K32)?).is_err());
        let idle = SparkAdmission::plan_qwen4moe(&view, &cfg, &SparkWorkingSet::default(), 5, model(SparkIngress::Bf16)?)?;
        assert!(idle.admitted().1.iter().all(|assignment| assignment.resident_bytes == 0 && assignment.slices.is_empty()));
        Ok(())
    }

    #[test]
    fn compact_admission_matches_compact_worker_and_rejects_original() -> Result<()> {
        use cuteafd_loader::plan::checkpoint::{CoreView, CheckpointView};
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_mc_snapshot(root.path(), &serde_json::json!({}), &[],
            &std::collections::BTreeMap::from([("lm_head.weight".into(), vec![128,128])]));
        let compact = CheckpointView::select(root.path(), CoreView::K6Compact)?;
        let geometry = ExpertGeometry::GLM5_FLASH;
        let model = idle_plan()?.selection.model().context("fixture admission model")?.clone();
        // Idle workers still seal the selected bundle, without needing weight payloads.
        let coordinator = SparkAdmission::plan_view(&compact, geometry, None,
            &SparkWorkingSet::default(), 2, model, None)?;
        let world = crate::shared::spark_topology::world(2)?;
        let worker_view = CheckpointView::select(root.path(), CoreView::K6Compact)?;
        let worker = WorkerIdentity::from_view(&worker_view, geometry, world, None)?;
        let received: WorkerSelection = serde_json::from_slice(&serde_json::to_vec(&coordinator.selection)?)?;
        received.validate_for(&worker)?;
        let hqa = WorkerIdentity::from_view(
            &CheckpointView::select(root.path(), CoreView::Original)?, geometry, world, None)?;
        assert_ne!(worker, hqa);
        let error = received.validate_for(&hqa).unwrap_err().to_string();
        assert!(error.contains(&format!("coordinator={worker:?}")), "{error}");
        assert!(error.contains(&format!("worker={hqa:?}")), "{error}");
        Ok(())
    }

    fn idle_report(rank: u32) -> ModelAdmissionResponse {
        ModelAdmissionResponse { rank, resident_bytes: 0, slices: vec![],
            runtime: SparkRuntimeInventory { detail: Default::default(), sample: RuntimeSample { device: 0,
                total_bytes: 120 << 30, free_bytes: 100 << 30, context_bytes: 1 << 30,
                module_bytes: 0, sms: 48, arch: "sm_121".into(), driver: "test".into() },
                workspace_bytes: 0, pinned_workspace_bytes: 0 },
            mapped_ring_bytes: 0, host_exchange_bytes: 0, row_indices_bytes: 0 }
    }

    fn fixture_model() -> ModelAdmission {
        ModelAdmission { executions: cuteafd_core::SparkExecutions::admit(&[16], 80, 80, 1,
                &cuteafd_core::EXL3_CAPACITIES).unwrap(),
            endpoints: vec![SparkEndpoint { ring_depth: None, capacity: 80, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
                SparkEndpoint { ring_depth: None, capacity: 16, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }],
            rings: SparkRings { max_frame_bytes: 64 << 20, depth: 2, slot_bytes: 1 << 20, alignment: 4096 } }
    }

    /// serve-ergo's coordinator must expect exactly what each Ergo MXFP4 Spark
    /// worker loads and reports (service::ergo_mxfp4::load: K32 exact slices,
    /// raw plane bytes) for every onboard count the solver can pick (Spark
    /// hosts the routed suffix), at every native world, and only at widths the
    /// Spark image packages.
    #[test]
    fn ergo_mxfp4_spark_admission_matches_worker_load_at_onboarding_boundaries() -> Result<()> {
        use cuteafd_loader::families::ergo::NativeSparkFormat;
        use cuteafd_loader::formats::fp8_experts::Slicing;
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_ergo_mxfp4_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let geometry = catalog.routed_experts().geometry()?;
        assert_eq!(geometry, ExpertGeometry::ERGO);
        let tensors = catalog.fp8().context("Ergo MXFP4 expert headers")?;
        let first = catalog.routed_experts().first_layer;
        let layers = geometry.layers as usize;
        // export_b12x_ergo_aot.py: SM121 FP8-input partials, exact K32 widths of TP4 and TP6.
        let packaged = [672u32, 704, 1024];
        let headers = cuteafd_loader::plan::files::open_role(root.path(),
            cuteafd_loader::plan::files::ReadRole::Spark { rank: 0, world: 4 })?;
        let generic = cuteafd_loader::plan::experts::checkpoint_spark_recipe(&headers, 4, &[first]).unwrap_err();
        assert!(format!("{generic:#}").contains("missing Spark package recipe: ergo:mxfp4 TP4"), "{generic:#}");
        for &world in NativeSparkFormat::Mxfp4.worlds() {
            for onboard in [0, 13, layers - first - 1] {
                let working = SparkWorkingSet { spark_layers: (first + onboard..layers).collect(),
                    spark_ranks: world, prefill_lanes: 1, ..Default::default() };
                let plan = SparkAdmission::plan_original_for_test(root.path(), geometry, Some(&catalog),
                    &working, world, fixture_model())
                    .with_context(|| format!("TP{world} with {onboard} onboarded layers"))?;
                assert_eq!(plan.assignments.len(), world);
                for assignment in &plan.assignments {
                    let rank = assignment.rank as usize;
                    let slices = working.spark_layers.iter().map(|&layer|
                        crate::shared::memory::push_fp8::slice(tensors, layer, world, rank, Slicing::Blocks(32)))
                        .collect::<Result<Vec<_>>>()?;
                    let admitted = assignment.slices.iter().map(|slice|
                        slice.legacy().context("Ergo MXFP4 requires a legacy Spark slice"))
                        .collect::<Result<Vec<_>>>()?;
                    assert!(admitted.iter().copied().eq(slices.iter()), "TP{world} rank {rank} onboard {onboard}: {admitted:?} != {slices:?}");
                    assert!(slices.iter().all(|slice| slice.width == slice.stored_width
                        && packaged.contains(&slice.width)), "TP{world} rank {rank}: {slices:?}");
                    let regions = cuteafd_loader::serving_capacity::fp8_expert_regions(tensors,
                        &working.spark_layers, world, rank, Slicing::Blocks(32))?;
                    let resident = regions.iter().map(|(_, bytes)| *bytes as u64).sum::<u64>();
                    assert_eq!(assignment.resident_bytes, resident, "TP{world} rank {rank} onboard {onboard}");
                    // SparkNest push (sealed per-layer plans) for all-Spark, the
                    // witness split and one Spark layer: the coordinator's
                    // checked plan must accept the worker's offer.
                    if [0, 13, layers - first - 1].contains(&onboard) {
                        use crate::shared::memory::push_fp8::RankPlan;
                        let worker_layout = crate::shared::experts::weight_layout::layout(0, "fp8", regions)?;
                        let worker = RankPlan::new(&catalog, &working.spark_layers.iter()
                            .map(|&layer| (layer, Slicing::Blocks(32))).collect::<Vec<_>>(),
                            world, rank, worker_layout.bytes())?;
                        let selected = admitted.into_iter().map(|expected| {
                            let layer = expected.layer as usize;
                            let layer_tensors = tensors.for_layer_metadata(layer)?;
                            [Slicing::Padded, layer_tensors.exact_slicing(world)].into_iter()
                                .find(|&slicing| crate::shared::memory::push_fp8::slice(&layer_tensors, layer, world, rank, slicing)
                                    .is_ok_and(|slice| &slice == expected))
                                .map(|slicing| (layer, slicing))
                                .context("push slice differs from admission")
                        }).collect::<Result<Vec<_>>>()?;
                        let coordinator = RankPlan::new(&catalog, &selected, world, rank,
                            usize::try_from(assignment.resident_bytes)?)?;
                        assert_eq!(worker.placement, coordinator.placement, "TP{world} rank {rank} onboard {onboard}");
                        assert_eq!(worker.layout.logical_bytes(), coordinator.layout.bytes(),
                            "TP{world} rank {rank} onboard {onboard}");
                    }
                }
            }
        }
        for world in (1..=8).filter(|&world| !NativeSparkFormat::Mxfp4.supports(world)) {
            let working = SparkWorkingSet { spark_layers: (first..layers).collect(), spark_ranks: world,
                prefill_lanes: 1, ..Default::default() };
            let error = SparkAdmission::plan_original_for_test(root.path(), geometry, Some(&catalog),
                &working, world, fixture_model()).err().context("unpackaged Ergo world admitted")?;
            assert!(format!("{error:#}").contains("no exact checkpoint program"), "TP{world}: {error:#}");
        }
        Ok(())
    }

    #[test]
    fn coordinator_only_plan_rejects_compressed_nvfp4_weight_replies_at_admission() -> Result<()> {
        const CHILD: &str = "CUTEAFD_NVFP4_REPLY_ADMISSION_CHILD";
        if let Ok(selection) = std::env::var(CHILD) {
            use cuteafd_core::{spark_reply::{self, SparkReplyFormats}, SparkReplyFormat};
            use cuteafd_loader::plan::testing::{glm5_config, nvfp4, write_snapshot};
            let format: SparkReplyFormat = selection.split_once('-').unwrap().1.parse().unwrap();
            spark_reply::set_requested(if selection.starts_with("prefill-") {
                SparkReplyFormats { prefill: Some(format), decode: None }
            } else { SparkReplyFormats { prefill: None, decode: Some(format) } }).unwrap();
            let root = tempfile::tempdir()?;
            let mut config = glm5_config();
            config["quantization_config"] = serde_json::json!({
                "quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16 });
            let tensors = (0..256).flat_map(|expert| [
                ("gate_proj", 2048, 6144), ("up_proj", 2048, 6144), ("down_proj", 6144, 2048),
            ].into_iter().flat_map(move |(projection, n, k)|
                nvfp4(&format!("model.layers.1.mlp.experts.{expert}.{projection}"), n, k))).collect::<Vec<_>>();
            write_snapshot(root.path(), &config, &tensors, None);
            let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
            assert_eq!(catalog.fp8().unwrap().format(), cuteafd_loader::formats::fp8_experts::ExpertFormat::Nvfp4);
            let geometry = catalog.routed_experts().geometry()?;
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 4, prefill_lanes: 1,
                ..Default::default() };
            let mut model = fixture_model();
            for endpoint in &mut model.endpoints { endpoint.ingress = SparkIngress::Bf16; }
            // No worker process is involved: coordinator admission must reject the selection itself.
            let error = SparkAdmission::plan_original_for_test(root.path(), geometry, Some(&catalog), &working, 4, model)
                .err().expect("compressed NVFP4-weight replies must fail coordinator admission");
            assert!(format!("{error:#}").contains("only BF16 replies"), "{error:#}");
            return Ok(());
        }
        // Reply selections are process-global; isolate each phase/codec from parallel tests.
        for selection in ["prefill-fp8", "prefill-nvfp4", "decode-fp8", "decode-nvfp4"] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::placement::tests::coordinator_only_plan_rejects_compressed_nvfp4_weight_replies_at_admission", "--nocapture"])
                .env(CHILD, selection).output()?;
            ensure!(output.status.success(), "coordinator admission child failed for {selection}; child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        }
        Ok(())
    }

    fn check_reports(plan: &SparkAdmission) -> Result<()> {
        let reports = plan.assignments.iter().map(|assignment| {
            let mut report = idle_report(assignment.rank);
            report.resident_bytes = assignment.resident_bytes;
            report.slices = assignment.slices.clone();
            report.runtime.workspace_bytes = assignment.io.intake;
            report.mapped_ring_bytes = assignment.io.mapped_rings;
            report.host_exchange_bytes = assignment.io.host_exchange;
            report.row_indices_bytes = assignment.io.row_indices;
            report
        }).collect::<Vec<_>>();
        plan.reconcile(&reports)?;
        for field in 0..6 {
            let mut changed = reports.clone();
            let report = &mut changed[0];
            match field {
                0 => report.resident_bytes += 1,
                1 => report.slices[0].legacy_mut().unwrap().stored_width += 128,
                2 => report.mapped_ring_bytes += 1,
                3 => report.host_exchange_bytes += 1,
                4 => report.row_indices_bytes += 1,
                _ => report.runtime.workspace_bytes = plan.assignments[0].io.intake - 1,
            }
            assert!(plan.reconcile(&changed).is_err());
        }
        Ok(())
    }

    #[test]
    fn exlr8_spark_plan_reconciles_native_manifest_when_supplied() -> Result<()> {
        let Some(snapshot) = std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT") else { return Ok(()); };
        let snapshot = Path::new(&snapshot);
        let mut catalog = cuteafd_loader::read_expert_catalog(snapshot)?;
        catalog.select_draft(cuteafd_loader::plan::spec::DraftOwnership::None)?;
        let shape = catalog.routed_experts();
        let selected = [shape.first_layer];
        for ranks in 1..=8 {
            crate::shared::spark_topology::require_world(
                cuteafd_transport::expert::SparkWorld::canonical(ranks)?, &catalog, &selected)?;
        }
        let canonical = cuteafd_transport::expert::SparkWorld::canonical(4)?;
        crate::shared::spark_topology::require_wire(canonical, &catalog)?;
        for layers in [vec![], vec![shape.first_layer, shape.first_layer],
            vec![shape.first_layer + 1, shape.first_layer], vec![0], vec![shape.layers]] {
            let error = crate::shared::spark_topology::require_world(canonical, &catalog, &layers).unwrap_err();
            assert!(error.to_string().contains("hosted layers"), "{layers:?}: {error:#}");
        }
        let geometry = catalog.routed_experts().geometry()?;
        let working = SparkWorkingSet { spark_layers: vec![catalog.routed_experts().first_layer],
            spark_ranks: 4, prefill_lanes: 1, ..Default::default() };
        let mut model = fixture_model();
        model.endpoints.iter_mut().for_each(|endpoint| endpoint.ingress = SparkIngress::Fp8K32);
        let plan = SparkAdmission::plan_hqa_manifest_for_test(snapshot, geometry, Some(&catalog), &working,
            4, model.clone(), Some("up1"))?;
        assert_eq!(plan.selection.layers(), working.spark_layers);
        for assignment in &plan.assignments {
            assert!(assignment.resident_bytes > 0);
            assert_eq!(assignment.slices[0].legacy().unwrap().first, 0);
            assert_eq!(assignment.slices[0].legacy().unwrap().width, 2048);
            assert_eq!(assignment.slices[0].legacy().unwrap().tiers, [2, 3, 4]);
            assert_eq!(assignment.slices[0].legacy().unwrap().projection_counts.iter().flatten().sum::<u32>(), 256 * 16 * 3 / 4);
        }
        check_reports(&plan)?;
        model.endpoints[0].ingress = SparkIngress::Bf16;
        assert!(SparkAdmission::plan_hqa_manifest_for_test(snapshot, geometry, Some(&catalog), &working,
            4, model, Some("up1")).is_err());
        Ok(())
    }

    #[test]
    fn fp8_spark_plan_uses_checkpoint_exact_widths_and_all_endpoints() -> Result<()> {
        use cuteafd_loader::plan::testing::{fp8, mimo_flash_config, write_snapshot};
        let root = tempfile::tempdir()?;
        let config = mimo_flash_config();
        let mut tensors = Vec::new();
        for expert in 0..256 {
            for (name, rows, cols) in [("gate", 2048, 4096), ("up", 2048, 4096), ("down", 4096, 2048)] {
                tensors.extend(fp8(&format!("model.layers.1.mlp.experts.{expert}.{name}_proj"), rows, cols, None));
            }
        }
        write_snapshot(root.path(), &config, &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let geometry = catalog.routed_experts().geometry()?;
        let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6, prefill_lanes: 1,
            ..Default::default() };
        let plan = SparkAdmission::plan_original_for_test(root.path(), geometry, Some(&catalog), &working, 6,
            fixture_model())?;
        assert_eq!(plan.selection.layers(), [1]);
        assert_eq!(plan.assignments.iter().map(|rank| rank.slices[0].legacy().unwrap().stored_width).collect::<Vec<_>>(),
            [256, 384, 384, 384, 384, 256]);
        for assignment in &plan.assignments {
            assert!(assignment.resident_bytes > 0 && assignment.io.mapped_rings > 0);
            assert_eq!(assignment.io.mapped_rings, fixture_model().ring_bytes(geometry)? as u64);
        }
        check_reports(&plan)
    }

    /// Marks `root` a SparkNest namespace with every file a hosted shard, so a
    /// populated Spark admission opens a push group.
    fn mark_namespace(root: &Path) -> Result<()> {
        let mark = |path: &Path, name: &std::ffi::CStr, value: &[u8]| -> Result<()> {
            let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
            // SAFETY: both strings are NUL-terminated and live across the call; the
            // value pointer and length describe one live buffer.
            let status = unsafe { libc::setxattr(path.as_ptr(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) };
            ensure!(status == 0, "setxattr: {}", std::io::Error::last_os_error());
            Ok(())
        };
        mark(root, c"user.sparknest.cluster", br#"{"me":"coordinator"}"#)?;
        for entry in std::fs::read_dir(root)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "safetensors") { mark(&path, c"user.sparknest.hosts", b"coordinator")?; }
        }
        Ok(())
    }

    /// Every Spark push format accepts coordinator ranks after its Spark prefix.
    #[test]
    fn coordinator_ranks_join_every_spark_push_format() -> Result<()> {
        use cuteafd_loader::plan::testing::{fp8, mimo_flash_config, qwen4_config, qwen4_exl3, write_snapshot,
            write_v41_snapshot};
        let check = |root: &Path, working: SparkWorkingSet, world: usize, geometry: Option<ExpertGeometry>,
            manifest: Option<&str>| -> Result<()> {
            let mut catalog = cuteafd_loader::read_expert_catalog(root)?;
            if manifest.is_some() { catalog.select_draft(cuteafd_loader::plan::spec::DraftOwnership::None)?; }
            let geometry = match geometry { Some(g) => g, None => catalog.routed_experts().geometry()? };
            let mut model = fixture_model();
            if manifest.is_some() { model.endpoints.iter_mut().for_each(|e| e.ingress = SparkIngress::Fp8K32); }
            let plan = SparkAdmission::plan_hqa_manifest_for_test(root, geometry, Some(&catalog), &working, world, model,
                manifest)?;
            assert!(plan.pushes(), "{root:?}: the Spark ranks push");
            assert!(plan.coordinator_pushes(), "{root:?}: coordinator ranks join the push group");
            Ok(())
        };
        // EXL3: coordinator ranks join.
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(3, 4);
        write_snapshot(root.path(), &qwen4_config(3), &tensors, None);
        mark_namespace(root.path())?;
        check(root.path(), SparkWorkingSet { spark_layers: vec![0, 2], spark_ranks: 3, prefill_lanes: 1,
            ..Default::default() }, 3, None, None)?;
        // FP8.
        let root = tempfile::tempdir()?;
        let mut tensors = Vec::new();
        for expert in 0..256 {
            for (name, rows, cols) in [("gate", 2048, 4096), ("up", 2048, 4096), ("down", 4096, 2048)] {
                tensors.extend(fp8(&format!("model.layers.1.mlp.experts.{expert}.{name}_proj"), rows, cols, None));
            }
        }
        write_snapshot(root.path(), &mimo_flash_config(), &tensors, None);
        mark_namespace(root.path())?;
        check(root.path(), SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6, prefill_lanes: 1,
            ..Default::default() }, 6, None, None)?;
        // Native (V4.1 MXFP4).
        let root = tempfile::tempdir()?;
        write_v41_snapshot(root.path());
        mark_namespace(root.path())?;
        check(root.path(), SparkWorkingSet { spark_layers: vec![17, 39], spark_ranks: 4, prefill_lanes: 2,
            ..Default::default() }, 4, Some(ExpertGeometry::DEEPSEEK_V41), None)?;
        // EXLR8 (installed snapshot, read-only: its own namespace marks).
        if let Some(snapshot) = std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT") {
            let snapshot = Path::new(&snapshot);
            let catalog = cuteafd_loader::read_expert_catalog(snapshot)?;
            let first = catalog.routed_experts().first_layer;
            if cuteafd_loader::push_load::namespace(snapshot).is_ok() {
                check(snapshot, SparkWorkingSet { spark_layers: vec![first], spark_ranks: 4, prefill_lanes: 1,
                    ..Default::default() }, 4, None, Some("up1"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn exl3_spark_plan_preserves_sparse_absolute_ids_and_tier_counts() -> Result<()> {
        use cuteafd_loader::plan::testing::{qwen4_config, qwen4_exl3, write_snapshot};
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(3, 4);
        write_snapshot(root.path(), &qwen4_config(3), &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let working = SparkWorkingSet { spark_layers: vec![0, 2], rtx_layers: vec![1], spark_ranks: 3,
            prefill_lanes: 1 };
        let plan = SparkAdmission::plan_original_for_test(root.path(), catalog.routed_experts().geometry()?, Some(&catalog),
            &working, 3, fixture_model())?;
        assert_eq!(plan.selection.layers(), [0, 2]);
        for (rank, assignment) in plan.assignments.iter().enumerate() {
            assert_eq!(assignment.slices.iter().map(|slice| slice.layer()).collect::<Vec<_>>(), [0, 2]);
            let expected = catalog.exl3().unwrap().balanced_residency(cuteafd_loader::V41Exl3Layer::Backbone(0), 3, rank)?;
            let other = catalog.exl3().unwrap().balanced_residency(cuteafd_loader::V41Exl3Layer::Backbone(2), 3, rank)?;
            assert_eq!(assignment.resident_bytes,
                (expected.device_arena_layout()?.1 + other.device_arena_layout()?.1) as u64);
            assert_eq!(assignment.slices[0].legacy().unwrap().tiers, expected.tiers.iter().map(|&tier| tier as u32).collect::<Vec<_>>());
            assert!(!assignment.slices[0].legacy().unwrap().projection_counts.is_empty());
        }
        check_reports(&plan)
    }

    #[test]
    fn kimi_tp6_push_plans_match_admitted_exl3_residency() -> Result<()> {
        use crate::shared::{experts::{exl3::Exl3Weights, layer::ExpertLayer}, memory::push_exl3};
        use cuteafd_transport::worker_selection::push::Offer;
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_kimi_snapshot(root.path(), true);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6, prefill_lanes: 1,
            ..Default::default() };
        let admission = SparkAdmission::plan_original_for_test(root.path(), catalog.routed_experts().geometry()?,
            Some(&catalog), &working, 6, fixture_model())?;
        assert_eq!(admission.selection.layers(), [1]);
        for (rank, assignment) in admission.assignments.iter().enumerate() {
            assert_eq!(assignment.slices[0].legacy().unwrap().width, 512);
            let budget = Exl3Weights::plan(&catalog, ExpertLayer::BackboneExl3Tp { layer: 1, rank, world: 6 })?;
            assert_eq!(assignment.resident_bytes, budget.resident_bytes as u64);
            let plan = push_exl3::RankPlan::new(&catalog, &[1], 6, rank, budget.resident_bytes)?;
            let offer = Offer { rank, host: format!("rank-{rank}"),
                arena_bytes: plan.layout.logical_bytes() as u64, placement: plan.placement.clone() };
            push_exl3::validate_offer(&offer, rank, assignment, &plan.placement, offer.arena_bytes)?;
            let checked = plan.checked(&catalog, root.path(), 6, rank)?;
            assert!(!checked.plan.entries.is_empty());
            assert_eq!(checked.arenas[rank], offer.arena_bytes);
            // Mount staging is not a push limit; service::push tests exercise
            // independent ring admission against the actual allocatable pool.
            let ring = cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES;
            assert_eq!(ring, 134_217_728);
            assert_eq!(budget.pinned_host_bytes, 44_826_624);
            assert_eq!(budget.read_scratch_bytes, 268_435_456);
            assert!(ring > budget.pinned_host_bytes, "Kimi push must admit its ring independently");
            assert!(plan.validation.bytes() <= budget.read_scratch_bytes);
            let headroom = usize::try_from(cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(plan.layout.bytes() as u64))?;
            let peak = plan.layout.bytes() + ring + plan.validation.bytes() + headroom;
            crate::shared::experts::service::assert_push_peak(plan.layout.bytes(), plan.validation.bytes(),
                budget.read_scratch_bytes, headroom, peak)?;
        }
        check_reports(&admission)?;
        use cuteafd_loader::plan::testing::{exl3, glm5_config, write_snapshot};
        let glm = tempfile::tempdir()?;
        let tensors = (0..256).flat_map(|expert| [
            ("gate_proj", 2048, 6144), ("up_proj", 2048, 6144), ("down_proj", 6144, 2048),
        ].into_iter().flat_map(move |(projection, n, k)|
            exl3(&format!("model.layers.1.mlp.experts.{expert}.{projection}"), n, k, 4))).collect::<Vec<_>>();
        let mut config = glm5_config();
        config["quantization_config"] = serde_json::json!({"quant_method": "exl3", "bits": 4.0,
            "checkpoint_format": "exl3", "format": "exl3"});
        write_snapshot(glm.path(), &config, &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(glm.path())?;
        let budget = Exl3Weights::plan(&catalog, ExpertLayer::BackboneExl3Tp { layer: 1, rank: 0, world: 6 })?;
        assert_eq!(budget.pinned_host_bytes, 114_499_584);
        assert_eq!(budget.read_scratch_bytes, 268_435_456);
        assert!(cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES
            > budget.pinned_host_bytes, "GLM K4 push must admit its ring independently");
        for rank in 0..6 {
            let budget = Exl3Weights::plan(&catalog, ExpertLayer::BackboneExl3Tp { layer: 1, rank, world: 6 })?;
            let plan = push_exl3::RankPlan::new(&catalog, &[1], 6, rank, budget.resident_bytes)?;
            let ring = cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES;
            let headroom = usize::try_from(cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(plan.layout.bytes() as u64))?;
            let peak = plan.layout.bytes() + ring + plan.validation.bytes() + headroom;
            crate::shared::experts::service::assert_push_peak(plan.layout.bytes(), plan.validation.bytes(),
                budget.read_scratch_bytes, headroom, peak)?;
        }
        Ok(())
    }

    #[test]
    fn v41_native_and_modelopt_headers_reconcile_all_worker_owners() -> Result<()> {
        use cuteafd_loader::plan::testing::{write_v41_snapshot, write_v41_nvfp4_snapshot};
        for nvfp4 in [false, true] {
            let root = tempfile::tempdir()?;
            if nvfp4 { write_v41_nvfp4_snapshot(root.path()); } else { write_v41_snapshot(root.path()); }
            let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
            for world in 1..=cuteafd_core::MAX_SPARK_WORLD {
                let accepted = if nvfp4 { matches!(world, 2 | 3 | 4 | 6) }
                    else { (2..=8).contains(&world) };
                assert_eq!(crate::shared::spark_topology::require_wire(
                    cuteafd_transport::expert::SparkWorld::canonical(world)?, &catalog).is_ok(),
                    accepted, "nvfp4={nvfp4} TP{world}");
            }
            // The representative TP4 admission below also checks the actual
            // checkpoint recipe on the selected layers.
            let working = SparkWorkingSet { spark_layers: vec![17, 39], spark_ranks: 4,
                prefill_lanes: 2, ..Default::default() };
            let mut model = fixture_model();
            if nvfp4 { model.endpoints.iter_mut().for_each(|e| e.ingress = SparkIngress::Bf16); }
            let plan = SparkAdmission::plan_original_for_test(root.path(), ExpertGeometry::DEEPSEEK_V41, Some(&catalog),
                &working, 4, model)?;
            assert_eq!(plan.selection.layers(), [17, 39]);
            assert!(plan.assignments.iter().all(|a| a.resident_bytes > 0 && a.slices.len() == 2));
            check_reports(&plan)?;
        }
        Ok(())
    }

    #[test]
    fn v4_pro_exl3_tp4_tp6_reconcile_checkpoint_layout() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v4_pro_exl3_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        for world in [4, 6] {
        let working = SparkWorkingSet { spark_layers: vec![1, 3], spark_ranks: world,
            prefill_lanes: 2, ..Default::default() };
        let plan = SparkAdmission::plan_original_for_test(root.path(), catalog.routed_experts().geometry()?, Some(&catalog),
            &working, world, fixture_model())?;
        for (rank, assignment) in plan.assignments.iter().enumerate() {
            let expected = [1, 3].into_iter().map(|layer| -> Result<u64> {
                catalog.exl3().unwrap().balanced_residency(
                    cuteafd_loader::V41Exl3Layer::Backbone(layer), world, rank).and_then(|plan| Ok(plan.device_arena_layout()?.1 as u64))
            }).collect::<Result<Vec<_>>>()?;
            assert_eq!(assignment.resident_bytes, expected.iter().sum::<u64>());
        }
        check_reports(&plan)?;
        }
        Ok(())
    }

    #[test]
    fn empty_spark_admission_needs_no_storage_recipe_and_reconciles_every_rank() -> Result<()> {
        let plan = idle_plan()?;
        assert!(plan.selection.layers().is_empty());
        assert_eq!(plan.assignments.len(), 2);
        let reports = [idle_report(0), idle_report(1)];
        plan.reconcile(&reports)?;
        assert!(plan.reconcile(&reports[..1]).is_err());
        let mut reports = reports;
        reports.swap(0, 1);
        assert!(plan.reconcile(&reports).is_err());
        Ok(())
    }

    #[test]
    fn ernie55_flash_reconciles_exact_execution_device_and_pinned_bytes() -> Result<()> {
        use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
        let expected = SparkWorkspaceBytes { device_bytes: 16384, pinned_bytes: 320 };
        assert!(idle_plan()?.with_execution_owners(vec![expected]).is_err());
        let mut plan = idle_plan()?.with_execution_owners(vec![expected; 2])?;
        let mut reports = [idle_report(0), idle_report(1)];
        for report in &mut reports {
            report.runtime.workspace_bytes = expected.device_bytes;
            report.runtime.pinned_workspace_bytes = expected.pinned_bytes;
        }
        plan.reconcile(&reports)?;
        for field in 0..4 {
            let mut wrong = reports.clone();
            match field {
                0 => wrong[0].runtime.pinned_workspace_bytes += 4096,
                1 => wrong[0].runtime.workspace_bytes -= 1,
                2 => wrong[0].runtime.sample.sms -= 1,
                _ => wrong[0].runtime.sample.arch = "sm_120".into(),
            }
            assert!(plan.reconcile(&wrong).is_err());
        }
        plan.assignments[1].rank = 2;
        reports[1].rank = 2;
        assert!(plan.reconcile(&reports).unwrap_err().to_string().contains("outside admitted"));
        Ok(())
    }

    #[test]
    fn spark_reconciliation_refuses_each_mismatched_owner_field() -> Result<()> {
        let plan = idle_plan()?;
        for field in 0..7 {
            let mut reports = [idle_report(0), idle_report(1)];
            match field {
                0 => reports[1].resident_bytes = 1,
                1 => reports[1].mapped_ring_bytes = 1,
                2 => reports[1].host_exchange_bytes = 1,
                3 => reports[1].row_indices_bytes = 1,
                4 => reports[1].runtime.sample.arch.clear(),
                5 => reports[1].slices.push(cuteafd_core::SparkSlice { unit_map: None, layer: 13,
                    first: 0, width: 128, stored_width: 128, tiers: vec![], projection_counts: vec![] }.into()),
                _ => {
                    let slice = cuteafd_core::expert_geometry::Pmul1xSlice::for_rank(&"a".repeat(64),
                        &"b".repeat(64), 13, 2, 1)?;
                    reports[1].slices.push(cuteafd_core::RoutedSparkSlice::Pmul1x(slice));
                }
            }
            let error = format!("{:#}", plan.reconcile(&reports).unwrap_err());
            assert!(error.contains("Spark rank 1"), "{error}");
        }
        Ok(())
    }
}

pub(crate) fn spark_rings(max_frame_bytes: usize) -> Result<SparkRings> {
    let configured = |name: &str, default| -> Result<usize> {
        match std::env::var(name) {
            Ok(value) => value.parse().with_context(|| format!("invalid {name}")),
            Err(std::env::VarError::NotPresent) => Ok(default),
            Err(error) => Err(error).with_context(|| format!("invalid {name}")),
        }
    };
    Ok(SparkRings { max_frame_bytes,
        depth: configured("CUTEAFD_VERBS_HOST_RING_DEPTH", 8)?,
        slot_bytes: configured("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES", 8 << 20)?,
        alignment: cuteafd_transport::verbs_host_capabilities().preferred_alignment })
}
