//! Shared startup admission protocols.
pub mod layers;
pub mod preweight;

use cuteafd_loader_placement::plan::{checkpoint::Exlr8Codec, fitq_decode::RoutedPrograms};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, ExpertPackage, ModelAdmissionResponse, SparkRings};
use cuteafd_loader_placement::{placement::SparkAssignment, placement::SparkResidentLayout, placement::SparkWorkingSet};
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

/// Per-rank input for [`SparkAdmission::plan_fitq2`]: preplanned `#1061`
/// [`RoutedLayerStaging`](cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)
/// descriptors (1:1 with `working.spark_layers`), the rank's installed Option-C
/// AOT package directory, and the rank's admitted device budget ceiling.
#[derive(Debug, Clone, Copy)]
pub struct Fitq2SparkRankInput<'a> {
    pub plans: &'a [cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging],
    pub package: &'a std::path::Path,
    pub device_budget: usize,
}

/// Multi-package per-rank input for [`SparkAdmission::plan_fitq2_packages`]: preplanned `#1061`
/// staging descriptors (1:1 with `working.spark_layers`), the deployment's full list of
/// [`ExpertPackage`] entries for this rank (each differing only in activation, e.g. Ling-3.3-flash
/// `Unclamped` `L4..63` + `Clamp10` `L64..71`), and the rank's admitted device budget ceiling.
#[derive(Debug, Clone, Copy)]
pub struct Fitq2SparkPackagesRankInput<'a> {
    pub plans: &'a [cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging],
    pub packages: &'a [ExpertPackage],
    pub device_budget: usize,
}

/// Per-rank input for [`SparkAdmission::plan_fitq2_remote_workers`] on separated SM120
/// coordinator builds where SM121 `tp{world}-rank{rank}` manifests live on the remote Spark
/// worker hosts and are verified locally during `cuteafd serve-experts` startup.
#[derive(Debug, Clone, Copy)]
pub struct Fitq2RemoteSparkRankInput<'a> {
    pub plans: &'a [cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging],
    pub workspace_bound: cuteafd_core::expert_geometry::SparkWorkspaceBytes,
    pub device_budget: usize,
}

#[derive(Debug, Clone)]
enum Fitq2SparkRankSource<'a> {
    Installed(std::borrow::Cow<'a, [ExpertPackage]>),
    RemoteWorkerValidated(cuteafd_core::expert_geometry::SparkWorkspaceBytes),
}

#[derive(Debug, Clone)]
struct Fitq2SparkRankInternal<'a> {
    plans: &'a [cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging],
    source: Fitq2SparkRankSource<'a>,
    device_budget: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SparkExecutionOwners {
    /// Exact SM121 workspace bytes derived from locally verified packages/catalogs;
    /// worker receipts must match both device and pinned bytes identically.
    Exact(Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>),
    /// Coordinator-budgeted SM121 workspace upper bounds for remote-validated Spark workers;
    /// worker receipts must come from SM121 (`sm_121`, 48 SMs) and must not exceed either
    /// budgeted device or pinned workspace bytes.
    UpperBound(Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>),
}

/// Header-derived expectations exist before workers load or coordinator owners allocate.
pub struct SparkAdmission {
    selection: WorkerSelection,
    assignments: Vec<SparkAssignment>,
    execution_owners: Option<SparkExecutionOwners>,
    push_snapshot: Option<std::path::PathBuf>,
    push_manifest: Option<String>,
    /// Qwen4 MoE Spark ranks: the contiguous target layers each rank's arena holds.
    qwen4moe: Option<std::ops::Range<usize>>,
    /// Optional Remote Engram load plan (SparkNest bulk host-push or Spark-local parallel mount read).
    engram_load: Option<super::memory::push_engram::EngramLoadCoordinatorPlan>,
    engram_prepopulated_map: Option<cuteafd_core::remote_arena::EngramColumnMap>,
    engram_is_local_mount: bool,
    /// The checkpoint the push group is planned from. The coordinator's own view where that one names a
    /// second checkpoint: its catalog needs it, and the workers' view must not name it.
    push_view: cuteafd_loader_placement::plan::checkpoint::CheckpointView,
}

impl SparkAdmission {
    #[cfg(any(test, feature = "test-support"))]
    pub fn assignments_for_test(&self) -> &[SparkAssignment] { &self.assignments }

    #[cfg(any(test, feature = "test-support"))]
    pub fn selection_for_test(&self) -> &WorkerSelection { &self.selection }

    #[cfg(any(test, feature = "test-support"))]
    pub fn plan_original_for_test(snapshot: &std::path::Path, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission) -> Result<Self> {
        Self::plan_hqa_manifest_for_test(snapshot, geometry, catalog, working, world, model, None)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn plan_hqa_manifest_for_test(snapshot: &std::path::Path, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission,
        manifest: Option<&str>) -> Result<Self> {
        Self::plan_view(&cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(snapshot,
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?, geometry, catalog, working,
            world, model, manifest)
    }

    /// Test-only: builds a real EXL3 `SparkAdmission` (exact `SparkAssignment::from_catalog`,
    /// `WorkerSelection`, and `reconcile` path) for a pre-export EXL3 family whose SM121 package
    /// is not yet registered in `spark-package-ranges.json`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn plan_pre_export_exl3_for_test(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        geometry: ExpertGeometry,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        working: &SparkWorkingSet,
        world: usize,
        model: ModelAdmission,
    ) -> Result<Self> {
        ensure!(catalog.exl3().is_some(), "pre-export EXL3 test admission requires EXL3 catalog");
        ensure!(
            catalog.routed_experts().geometry()? == geometry,
            "Spark admission catalog geometry differs from coordinator"
        );
        crate::shared::spark_topology::require_supported(catalog)?;
        let selection = Self::selection(view, geometry, working, world, &model, None, None)?;
        let assignments = if working.spark_layers.is_empty() {
            Self::idle(world)?
        } else {
            (0..world)
                .map(|rank| {
                    SparkAssignment::from_catalog(
                        catalog,
                        working,
                        rank,
                        SparkResidentLayout::Exl3 { world, rank },
                        &model.endpoints,
                        model.rings,
                    )
                    .with_context(|| format!("Spark admission rank {rank} checkpoint assignment"))
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self {
            selection,
            assignments,
            execution_owners: None,
            push_snapshot: None,
            push_manifest: None,
            qwen4moe: None,
            engram_load: None,
            engram_prepopulated_map: None,
            engram_is_local_mount: false,
            push_view: view.clone(),
        })
    }

    pub fn plan_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission, manifest: Option<&str>) -> Result<Self> {
        Self::plan_view_programs(view, geometry, catalog, working, world, model, manifest, None)
    }

    pub fn plan_view_programs(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, geometry: ExpertGeometry,
        catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>, working: &SparkWorkingSet, world: usize,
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
            use cuteafd_loader_placement::{plan::exlr8::residency::ExpertSet, plan::exlr8::residency::Residency};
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
                cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: tp })?;
            // Ergo workers admit the source-locked native registry (see
            // service::validate_topology), not the generic package table,
            // which does not carry Ergo. Expect what the workers load.
            // Ling ranks hold class banks over each layer's own slice: EXL3 K4
            // uses BF16 endpoints and official FP8 uses FP8-K32 wire endpoints
            // with whole 128-row exact LayerShard blocks.
            let class_banks = cuteafd_loader_ling3::plan::experts::ling::LingRoutedCatalog::from_catalog(catalog);
            let recipe = if let Some(routed) = class_banks {
                routed.spark_banks(tp, &working.spark_layers)?;
                let ingress = routed.format().spark_ingress();
                ensure!(model.endpoints.iter().all(|endpoint| endpoint.ingress == ingress),
                    "Ling {} Spark class banks require {ingress:?} endpoints", routed.format().tag());
                None
            } else if geometry.family() == Some("ergo") {
                Some(cuteafd_loader::plan::experts::checkpoint_ergo_native_recipe(&headers, tp, &working.spark_layers)?)
            } else {
                Some(cuteafd_loader::plan::experts::checkpoint_spark_recipe(&headers, tp, &working.spark_layers)?)
            };
            let recipe = || recipe.as_ref().context("Spark admission has no package recipe");
            (0..world).map(|rank| {
                let shard = rank;
                let layout = if catalog.exl3().is_some() {
                    SparkResidentLayout::Exl3 { world: tp, rank: shard }
                } else if catalog.fp8().is_some() {
                    let slicing = if class_banks.is_some() {
                        cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128)
                    } else {
                        recipe()?.slicing
                    };
                    SparkResidentLayout::Fp8 { world: tp, rank: shard, slicing }
                } else if catalog.nvfp4().is_some() {
                    SparkResidentLayout::Nvfp4 { world: tp, rank: shard,
                        stored_width: *recipe()?.widths.get(shard).context("Spark recipe has no rank width")? }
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
        let push_view = catalog.and_then(|catalog| catalog.selected_view()).filter(|own| own.companion().is_some()).unwrap_or(view);
        ensure!(push_view.snapshot() == snapshot, "Spark admission catalog is another checkpoint than its workers'");
        Ok(Self { selection, assignments, execution_owners: None, push_snapshot, push_manifest: manifest.map(str::to_owned),
            qwen4moe: None, engram_load: None, engram_prepopulated_map: None, engram_is_local_mount: false, push_view: push_view.clone() })
    }

    /// The FITQ 2.0 slot class every rank runs. A Spark whose build lacks it refuses before it allocates.
    pub fn with_fitq_slot_class(mut self, class: cuteafd_loader_io::formats::fitq2::slots::SlotClass) -> Self {
        self.selection = self.selection.with_fitq_slot_class(class);
        self
    }

    /// Qwen4 MoE ranks, from the model geometry alone (it has no expert catalog): each
    /// rank's unit-major arena of the selected contiguous target layers, at exactly the
    /// bytes and sealed unit-map slices its worker loads and reports. On SparkNest the
    /// ranks join one push group (coordinator GPUs push their own sets separately);
    /// elsewhere each rank mounts.
    pub fn plan_qwen4moe(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        cfg: &cuteafd_loader_qwen4::families::qwen4::Qwen4Config, working: &SparkWorkingSet,
        world: usize, model: ModelAdmission) -> Result<Self> {
        use cuteafd_loader_qwen4::{placement::families::qwen4::moe_experts::ExpertArena, placement::families::qwen4::moe_experts::ExpertHome};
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
            qwen4moe: layers, engram_load: None, engram_prepopulated_map: None, engram_is_local_mount: false, push_view: view.clone() })
    }

    /// Native FITQ 2.0 Spark rank admission built directly from `#1061`
    /// [`RoutedLayerStaging`](cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)
    /// plans and installed Option-C AOT packages, with zero legacy `Exl3Catalog` dependency.
    ///
    /// Enforces:
    /// - `residency_for_fitq2_layer` + `Fitq2RankPlan` exact rank-wide arena layout
    ///   (`other_bytes == 0`).
    /// - `Exl3Execution::validate_fitq2_manifest` (`codebook == "fitq"`,
    ///   `fitq_abi == 1`, Option-C `fitq2_routed_layout` matching `tile_order`,
    ///   exact geometry/capacity/TP, and Spark output precision) and
    ///   `Exl3Execution::validate_planned_residencies` on every required capacity.
    /// - Exact SM121 Spark execution workspace pricing (`execution_owners`) and
    ///   per-rank steady serve & transient load peaks within `device_budget`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_fitq2(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        geometry: ExpertGeometry,
        working: &SparkWorkingSet,
        world: usize,
        model: ModelAdmission,
        programs: impl Into<RoutedPrograms>,
        ranks: &[Fitq2SparkRankInput<'_>],
    ) -> Result<Self> {
        let single_entry = [ExpertPackage {
            geometry,
            package: ranks.first().map(|r| r.package.to_path_buf()).unwrap_or_default(),
            layers: working.spark_layers.clone(),
        }];
        let internal: Vec<Fitq2SparkRankInternal<'_>> = ranks
            .iter()
            .map(|r| Fitq2SparkRankInternal {
                plans: r.plans,
                source: Fitq2SparkRankSource::Installed(std::borrow::Cow::Owned(vec![ExpertPackage {
                    geometry,
                    package: r.package.to_path_buf(),
                    layers: working.spark_layers.clone(),
                }])),
                device_budget: r.device_budget,
            })
            .collect();
        Self::plan_fitq2_impl(view, &single_entry, working, world, model, programs.into(), &internal, true)
    }

    /// Multi-package native FITQ 2.0 Spark rank admission (e.g. Ling-3.3-flash `Unclamped` `L4..63` +
    /// `Clamp10` `L64..71`): one load, one arena, one workspace (shared scratch once + private owners
    /// of every active entry + one I/O set), one admission. Single-package families pass 1 entry and
    /// behave identically to [`Self::plan_fitq2`].
    #[allow(clippy::too_many_arguments)]
    pub fn plan_fitq2_packages(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        entries: &[ExpertPackage],
        working: &SparkWorkingSet,
        world: usize,
        model: ModelAdmission,
        programs: impl Into<RoutedPrograms>,
        ranks: &[Fitq2SparkPackagesRankInput<'_>],
    ) -> Result<Self> {
        let internal: Vec<Fitq2SparkRankInternal<'_>> = ranks
            .iter()
            .map(|r| Fitq2SparkRankInternal {
                plans: r.plans,
                source: Fitq2SparkRankSource::Installed(std::borrow::Cow::Borrowed(r.packages)),
                device_budget: r.device_budget,
            })
            .collect();
        Self::plan_fitq2_impl(view, entries, working, world, model, programs.into(), &internal, true)
    }

    /// Coordinator-side native FITQ 2.0 Spark admission for separated SM120 coordinator builds
    /// whose local `PROGRAMS.json` directory packages only SM120 `rtx-tp*` layouts while SM121
    /// `tp{world}-rank{rank}` manifests live on the remote Spark worker hosts.
    ///
    /// Enforces the exact same `#1061` staging identity, EP/TP disjointness, `other_bytes == 0`
    /// resident arena accounting, and workspace-bounded device budget checks; each Spark worker
    /// validates its own local SM121 package manifests and workspace in `cuteafd serve-experts`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_fitq2_remote_workers(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        geometry: ExpertGeometry,
        working: &SparkWorkingSet,
        world: usize,
        model: ModelAdmission,
        programs: impl Into<RoutedPrograms>,
        ranks: &[Fitq2RemoteSparkRankInput<'_>],
    ) -> Result<Self> {
        let single_entry = [ExpertPackage {
            geometry,
            package: std::path::PathBuf::new(),
            layers: working.spark_layers.clone(),
        }];
        Self::plan_fitq2_remote_workers_packages(view, &single_entry, working, world, model, programs, ranks)
    }

    /// Multi-package counterpart of [`Self::plan_fitq2_remote_workers`]: validates `entries`
    /// (`ExpertPackage::check` + `check_cover` on `working.spark_layers`) and per-layer gatedness
    /// while admitting remote-validated SM121 workspace bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_fitq2_remote_workers_packages(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        entries: &[ExpertPackage],
        working: &SparkWorkingSet,
        world: usize,
        model: ModelAdmission,
        programs: impl Into<RoutedPrograms>,
        ranks: &[Fitq2RemoteSparkRankInput<'_>],
    ) -> Result<Self> {
        let internal: Vec<Fitq2SparkRankInternal<'_>> = ranks
            .iter()
            .map(|r| Fitq2SparkRankInternal {
                plans: r.plans,
                source: Fitq2SparkRankSource::RemoteWorkerValidated(r.workspace_bound),
                device_budget: r.device_budget,
            })
            .collect();
        Self::plan_fitq2_impl(view, entries, working, world, model, programs.into(), &internal, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_fitq2_impl(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        entries: &[ExpertPackage],
        working: &SparkWorkingSet,
        world: usize,
        model: ModelAdmission,
        programs: RoutedPrograms,
        ranks: &[Fitq2SparkRankInternal<'_>],
        verify_local_packages: bool,
    ) -> Result<Self> {
        use super::{experts::exl3::fitq2, memory::push_exl3::Fitq2RankPlan};
        use cuteafd_loader_placement::{V41Exl3Layer, plan::checkpoint::CoreView};
        use std::collections::BTreeSet;

        ExpertPackage::check(entries)?;
        let geometry = entries[0].geometry;

        let manifest = view
            .fitq2()
            .context("FITQ 2.0 Spark admission requires a FITQ 2.0 checkpoint view")?;
        ensure!(
            !view.is_mc() && view.mode() == CoreView::Original,
            "FITQ 2.0 Spark admission requires original FITQ 2.0 view, got {}",
            view.mode().name()
        );
        if programs.staging_policy().routed() {
            manifest
                .a8
                .require_a8()
                .context("FITQ 2.0 Spark INT8 rejected by checkpoint manifest")?;
        }
        let plans = || ranks.iter().flat_map(|r| r.plans);
        if let Some(plan) = plans().next() {
            fitq2::check_spark_decode_tiers(plan.abi, view, programs, plans().flat_map(|p| &p.tiers).map(|t| t.marker as usize))?;
        }
        model.validate(geometry)?;
        let selection = Self::selection(view, geometry, working, world, &model, None, None)?
            .with_fitq_programs(programs)?;

        if working.spark_layers.is_empty() {
            ensure!(
                ranks.is_empty()
                    || (ranks.len() == world && ranks.iter().all(|r| r.plans.is_empty())),
                "idle FITQ 2.0 Spark admission cannot accept non-empty rank layer plans"
            );
            return Ok(Self {
                selection,
                assignments: Self::idle(world)?,
                execution_owners: None,
                push_snapshot: None,
                push_manifest: None,
                qwen4moe: None,
                engram_load: None,
                engram_prepopulated_map: None,
                engram_is_local_mount: false,
                push_view: view.clone(),
            });
        }

        ensure!(
            working.spark_layers.windows(2).all(|pair| pair[0] < pair[1]),
            "FITQ 2.0 Spark layers must be strictly ascending and unique"
        );
        ensure!(
            working
                .spark_layers
                .iter()
                .all(|&layer| layer < geometry.layers as usize),
            "FITQ 2.0 Spark layer outside backbone geometry ({} layers)",
            geometry.layers
        );
        ExpertPackage::check_cover(entries, &working.spark_layers)?;
        ensure!(
            ranks.len() == world,
            "FITQ 2.0 Spark rank inputs ({}) differ from world ({world})",
            ranks.len()
        );
        for (rank, input) in ranks.iter().enumerate() {
            ensure!(
                input.plans.len() == working.spark_layers.len(),
                "FITQ 2.0 Spark rank {rank} supplied {} layer plans for {} assigned layers",
                input.plans.len(),
                working.spark_layers.len()
            );
        }
        let routed_tp = ranks[0].plans[0].world;
        ensure!(
            routed_tp > 0 && world > 0 && world % routed_tp == 0,
            "FITQ 2.0 Spark routed_tp {routed_tp} must evenly divide world {world}"
        );
        let ep_groups = world / routed_tp;
        ensure!(
            (geometry.intermediate as usize) % routed_tp == 0,
            "FITQ 2.0 Spark routed_tp {routed_tp} must evenly divide intermediate {}",
            geometry.intermediate
        );
        ensure!(
            (geometry.experts as usize) % ep_groups == 0,
            "FITQ 2.0 Spark ep_groups {ep_groups} must evenly divide experts {}",
            geometry.experts
        );

        let expected_width = geometry.intermediate as usize / routed_tp;
        let expected_experts = geometry.experts as usize / ep_groups;
        // Track global expert sets per (layer_idx, ep_rank) to prove exact disjoint coverage across EP groups.
        let mut ep_expert_sets: Vec<Vec<Option<BTreeSet<usize>>>> =
            vec![vec![None; ep_groups]; working.spark_layers.len()];

        let mut assignments = Vec::with_capacity(world);
        let mut workspaces = Vec::with_capacity(world);
        for (rank, input) in ranks.iter().enumerate() {
            let ep_rank = rank / routed_tp;
            let expected_tp_rank = rank % routed_tp;
            let mut layer_plans = Vec::with_capacity(input.plans.len());
            for (layer_idx, (&layer, plan)) in working
                .spark_layers
                .iter()
                .zip(input.plans.iter())
                .enumerate()
            {
                let layer_geom = ExpertPackage::of(entries, layer)?.geometry;
                ensure!(
                    plan.spark,
                    "FITQ 2.0 Spark rank {rank} layer {layer} ({}) requires spark=true staging plan",
                    plan.layer_prefix
                );
                fitq2::verify_fitq2_layer_identity(V41Exl3Layer::Backbone(layer), plan, Some(view))?;
                ensure!(
                    plan.world == routed_tp
                        && plan.rank == expected_tp_rank
                        && plan.hidden == layer_geom.hidden as usize
                        && plan.experts == expected_experts
                        && plan.global_intermediate == layer_geom.intermediate as usize
                        && plan.local_intermediate == expected_width
                        && plan.intermediate_start == expected_tp_rank * expected_width
                        && plan.gated == layer_geom.activation.is_gated(),
                    "FITQ 2.0 Spark rank {rank} layer {layer} ({}) disagrees with {} EP{ep_groups}xTP{routed_tp} \
                     geometry/gatedness (got rank={}/{}, experts={}, width={}, start={})",
                    plan.layer_prefix,
                    layer_geom.key(),
                    plan.rank,
                    plan.world,
                    plan.experts,
                    plan.local_intermediate,
                    plan.intermediate_start
                );
                let global_experts = fitq2::verify_fitq2_ep_expert_block(
                    plan,
                    ep_rank,
                    ep_groups,
                    layer_geom.experts as usize,
                )?;
                match &ep_expert_sets[layer_idx][ep_rank] {
                    Some(prev) => ensure!(
                        prev == &global_experts,
                        "FITQ 2.0 Spark rank {rank} layer {layer} ({}) EP group {ep_rank} expert set disagrees across TP ranks",
                        plan.layer_prefix
                    ),
                    None => ep_expert_sets[layer_idx][ep_rank] = Some(global_experts),
                }
                layer_plans.push((layer, plan));
            }

            let rank_plan = Fitq2RankPlan::new(
                &layer_plans,
                world,
                rank,
                geometry.experts as usize,
                input.device_budget,
            )?;
            let workspace = match &input.source {
                Fitq2SparkRankSource::Installed(rank_entries) => {
                    ExpertPackage::check_cover(rank_entries, &working.spark_layers)?;
                    ensure!(
                        rank_entries.len() == entries.len()
                            && rank_entries.iter().zip(entries).all(|(r, d)| {
                                r.geometry == d.geometry && r.layers == d.layers
                            }),
                        "FITQ 2.0 Spark rank {rank} expert packages disagree with deployment entries"
                    );
                    Self::fitq2_packages_workspace(
                        &model,
                        rank_entries,
                        &working.spark_layers,
                        routed_tp,
                        ep_groups,
                        rank,
                        programs,
                        rank_plan.tile_order,
                        &rank_plan.residencies,
                    )?
                }
                Fitq2SparkRankSource::RemoteWorkerValidated(workspace_bound) => *workspace_bound,
            };

            let io = working.rank_endpoints_io(rank, geometry, &model.endpoints, model.rings)?;
            ensure!(
                workspace.device_bytes >= io.intake,
                "FITQ 2.0 Spark rank {rank} execution workspace {} omits intake {}",
                workspace.device_bytes,
                io.intake
            );

            let ws_total = usize::try_from(
                workspace
                    .device_bytes
                    .checked_add(workspace.pinned_bytes)
                    .context("FITQ 2.0 Spark workspace total overflow")?,
            )?;
            let peak = super::experts::service::compute_spark_admission_budget(
                geometry,
                world,
                model.executions.compiled_capacity(),
                io,
                usize::try_from(rank_plan.resident_bytes)?,
                0,
                0,
                usize::try_from(rank_plan.transient_staging_bytes)?,
                ws_total,
            )?;
            ensure!(
                peak.serve_peak <= input.device_budget && peak.load_peak <= input.device_budget,
                "FITQ 2.0 Spark rank {rank} exceeds budget {} \
                 (serve_peak={}, load_peak={}, resident={}, headroom={}, serve_owners={}, transient={})",
                input.device_budget,
                peak.serve_peak,
                peak.load_peak,
                rank_plan.resident_bytes,
                peak.headroom,
                peak.serve_owners,
                rank_plan.transient_staging_bytes
            );

            assignments.push(rank_plan.spark_assignment(rank, io)?);
            workspaces.push(workspace);
        }

        for (layer_idx, groups) in ep_expert_sets.iter().enumerate() {
            let mut covered = BTreeSet::new();
            for (ep_rank, maybe_set) in groups.iter().enumerate() {
                let set = maybe_set.as_ref().with_context(|| {
                    format!(
                        "FITQ 2.0 Spark layer {} missing EP group {ep_rank}",
                        working.spark_layers[layer_idx]
                    )
                })?;
                for &e in set {
                    ensure!(
                        covered.insert(e),
                        "FITQ 2.0 Spark layer {} duplicates global expert {e} across EP groups",
                        working.spark_layers[layer_idx]
                    );
                }
            }
            ensure!(
                covered.len() == geometry.experts as usize,
                "FITQ 2.0 Spark layer {} covers {} of {} global experts across {ep_groups} EP groups",
                working.spark_layers[layer_idx],
                covered.len(),
                geometry.experts
            );
        }

        let execution_owners = Some(if verify_local_packages {
            SparkExecutionOwners::Exact(workspaces)
        } else {
            SparkExecutionOwners::UpperBound(workspaces)
        });
        Ok(Self {
            selection,
            assignments,
            execution_owners,
            push_snapshot: None,
            push_manifest: None,
            qwen4moe: None,
            engram_load: None,
            engram_prepopulated_map: None,
            engram_is_local_mount: false,
            push_view: view.clone(),
        })
    }

    /// Quote execution owners independently of which layers fit. Only plan_fitq2
    /// binds the selected rank residencies and admits a worker against its budget.
    pub fn fitq2_tp_workspace(
        model: &ModelAdmission, geometry: ExpertGeometry, world: usize, rank: usize,
        package: &std::path::Path, programs: impl Into<RoutedPrograms>,
        order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
        ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world) && rank < world, "invalid FITQ Spark rank");
        model.validate(geometry)?;
        let entry = [ExpertPackage {
            geometry,
            package: package.to_path_buf(),
            layers: Vec::new(),
        }];
        Self::fitq2_packages_workspace(model, &entry, &[], world, 1, rank, programs.into(), order, &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fitq2_workspace(
        model: &ModelAdmission,
        geometry: ExpertGeometry,
        routed_tp: usize,
        ep_groups: usize,
        rank: usize,
        package: &std::path::Path,
        programs: RoutedPrograms,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        residencies: &[cuteafd_loader_placement::V41Exl3Residency],
    ) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
        let entry = [ExpertPackage {
            geometry,
            package: package.to_path_buf(),
            layers: Vec::new(),
        }];
        Self::fitq2_packages_workspace(
            model, &entry, &[], routed_tp, ep_groups, rank, programs, tile_order, residencies,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fitq2_packages_workspace(
        model: &ModelAdmission,
        entries: &[ExpertPackage],
        layers: &[usize],
        routed_tp: usize,
        ep_groups: usize,
        rank: usize,
        programs: RoutedPrograms,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        residencies: &[cuteafd_loader_placement::V41Exl3Residency],
    ) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
        use super::{
            experts::exl3::{
                execution::{
                    Exl3Epilogue, Exl3Execution, Exl3InputFormat, Exl3Prefill, Exl3ReductionPlan,
                    Exl3RowPolicy,
                },
                worker::Exl3Worker,
            },
        };
        use cuteafd_core::OwnerBytes;
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::{
            placement::rtx_onboard::routed_capacity_manifest,
            serving_capacity::{Exl3WorkspaceAlign, Exl3WorkspaceLayout},
            V41Exl3Layer,
        };
        use std::collections::{BTreeMap, BTreeSet};

        if layers.is_empty() {
            ExpertPackage::check(entries)?;
        } else {
            ExpertPackage::check_cover(entries, layers)?;
        }
        let active: Vec<&ExpertPackage> = if layers.is_empty() {
            entries.iter().collect()
        } else {
            ExpertPackage::held(entries, layers).into_iter().map(|(entry, _)| entry).collect()
        };
        ensure!(!active.is_empty(), "FITQ 2.0 Spark rank {rank} has no active expert packages");
        let lead = active[0].geometry;

        let input_format = Exl3Worker::input_format(Some(model))?;
        let fp8_wire = input_format == Exl3InputFormat::Fp8K32;
        let epilogue = if lead.partial_replies() {
            Exl3Epilogue::PartialReplies
        } else {
            Exl3Epilogue::Sum
        };
        let row_policy = Exl3RowPolicy::for_geometry(lead);
        programs.check_spark_executions(&model.executions)?;
        let exl3_prefill = Exl3Prefill::from(programs.prefill);
        let hidden = u64::from(lead.hidden);
        let input_row = if fp8_wire {
            hidden
                .checked_mul(33)
                .map(|v| v / 32)
                .context("FITQ 2.0 Spark FP8 wire row overflow")?
        } else {
            hidden
                .checked_mul(2)
                .context("FITQ 2.0 Spark BF16 row overflow")?
        };
        let topk_route_row = u64::from(lead.topk)
            .checked_mul(8)
            .context("FITQ 2.0 Spark route row overflow")?;

        let mut required_capacities = BTreeSet::new();
        for extent in model.executions.owners() {
            for cap in programs.capacities(row_policy, extent.capacity as usize)? {
                required_capacities.insert(cap);
            }
        }
        ensure!(
            !required_capacities.is_empty(),
            "FITQ 2.0 Spark admission resolved zero required capacities"
        );

        let mut manifests_by_package: Vec<BTreeMap<u32, serde_json::Value>> =
            Vec::with_capacity(active.len());
        for entry in &active {
            let entry_geom = entry.geometry;
            let expected_output_dtype = if entry_geom.fp32_combined_reply() { "fp32" } else { "bf16" };
            ensure!(
                Exl3Worker::segments_directory(&entry.package, epilogue, exl3_prefill).is_none(),
                "FITQ 2.0 Spark rank {rank} package {} contains an unsupported row-addressed segments program; \
                 native Option-C FITQ 2.0 supports non-segment programs only",
                entry.package.display()
            );
            let entry_residencies: Vec<&_> = residencies
                .iter()
                .filter(|r| match r.layer {
                    V41Exl3Layer::Backbone(layer) => layers.is_empty() || entry.layers.contains(&layer),
                    V41Exl3Layer::Dspark(_) => layers.is_empty(),
                })
                .collect();
            let mut manifests = BTreeMap::<u32, serde_json::Value>::new();
            let mut reduction_dirs = Vec::with_capacity(required_capacities.len());
            for &cap in &required_capacities {
                let meta = routed_capacity_manifest(
                    &entry.package,
                    Exl3Codebook::FitqF32,
                    cap,
                    programs,
                )?;
                programs.check_codes(cap, &meta, entry_residencies.iter().flat_map(|r| r.tiers.iter().copied()))?;
                Exl3Execution::validate_fitq2_manifest(
                    &meta,
                    entry_geom,
                    cap,
                    routed_tp,
                    ep_groups,
                    tile_order,
                    [12, 1],
                )
                .with_context(|| {
                    format!(
                        "FITQ 2.0 Spark rank {rank} m{cap} routed program ({})",
                        entry.package.display()
                    )
                })?;
                ensure!(
                    meta.get("output_dtype").and_then(serde_json::Value::as_str)
                        == Some(expected_output_dtype),
                    "FITQ 2.0 Spark rank {rank} m{cap} requires SM121 non-segment {expected_output_dtype}-output Option-C export (got output_dtype={:?})",
                    meta.get("output_dtype")
                );
                let dir = entry.package.join(programs.export(cap));
                if !entry_residencies.is_empty() {
                    Exl3Execution::validate_planned_residencies(&dir, &entry_residencies, entry_geom)?;
                }
                reduction_dirs.push(dir);
                manifests.insert(cap, meta);
            }
            Exl3ReductionPlan::new(&reduction_dirs)?;
            manifests_by_package.push(manifests);
        }

        let workspace = model
            .executions
            .workspace_bytes(|extent| -> Result<OwnerBytes> {
                let caps = programs.capacities(row_policy, extent.capacity as usize)?;
                let mut owner_packages: Vec<Vec<serde_json::Value>> =
                    Vec::with_capacity(manifests_by_package.len());
                for manifests in &manifests_by_package {
                    let owner_manifests: Vec<serde_json::Value> = caps
                        .iter()
                        .map(|c| {
                            manifests
                                .get(c)
                                .cloned()
                                .with_context(|| format!("missing validated FITQ 2.0 m{c} manifest"))
                        })
                        .collect::<Result<_>>()?;
                    owner_packages.push(owner_manifests);
                }
                let refs: Vec<&[serde_json::Value]> =
                    owner_packages.iter().map(Vec::as_slice).collect();
                let layout = Exl3WorkspaceLayout::from_packages_with_align(
                    &refs,
                    fp8_wire,
                    epilogue,
                    Exl3WorkspaceAlign::Standard,
                )?;
                let route_io = u64::from(extent.capacity)
                    .checked_mul(topk_route_row)
                    .context("FITQ 2.0 Spark route I/O overflow")?;
                let pinned_routes = u64::from(extent.staging_rows)
                    .checked_mul(topk_route_row)
                    .context("FITQ 2.0 Spark route staging overflow")?;
                let scratch = layout.bytes()?;
                let io = u64::from(extent.capacity)
                    .checked_mul(input_row)
                    .and_then(|v| v.checked_add(route_io))
                    .context("FITQ 2.0 Spark singleton owner I/O overflow")?;
                Ok(OwnerBytes {
                    scratch,
                    io,
                    pinned_staging: pinned_routes,
                })
            })?
            .context("FITQ 2.0 Spark execution workspace overflow")?;

        Ok(workspace)
    }

    pub fn execution_owners(&self) -> Option<&[cuteafd_core::expert_geometry::SparkWorkspaceBytes]> {
        match self.execution_owners.as_ref()? {
            SparkExecutionOwners::Exact(owners) | SparkExecutionOwners::UpperBound(owners) => {
                Some(owners.as_slice())
            }
        }
    }

    /// True when retained execution workspace entries are remote-worker upper bounds
    /// rather than locally verified exact package receipts.
    pub fn execution_owners_are_upper_bounds(&self) -> bool {
        matches!(self.execution_owners, Some(SparkExecutionOwners::UpperBound(_)))
    }

    fn selection(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, geometry: ExpertGeometry,
        working: &SparkWorkingSet, world: usize, model: &ModelAdmission, manifest: Option<&str>,
        programs: Option<&cuteafd_ffi::pmul1x::RolePrograms>) -> Result<WorkerSelection> {
        ensure!(working.spark_layers.is_empty() || working.spark_ranks == world,
            "Spark admission working-set world differs from launched peers");
        // A worker opens the checkpoint alone, so it would refuse a fingerprint that also names a companion.
        ensure!(view.companion().is_none(), "Spark admission needs the checkpoint as its workers open it, without {}",
            view.companion().map(|companion| companion.label()).unwrap_or_default());
        let identity = WorkerIdentity::from_view_programs(view, geometry,
            crate::shared::spark_topology::world(world)?, manifest, programs)?;
        WorkerSelection::new(identity, &working.spark_layers)?.with_model(model.clone())
    }

    fn idle(world: usize) -> Result<Vec<SparkAssignment>> {
        (0..world).map(|rank| Ok(SparkAssignment { rank: u32::try_from(rank)?, resident_bytes: 0,
            slices: vec![], io: Default::default() })).collect()
    }

    pub fn with_execution_owners(mut self, owners: Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>) -> Result<Self> {
        ensure!(owners.len() == self.assignments.len(), "Spark execution owner count differs from admitted ranks");
        self.execution_owners = Some(SparkExecutionOwners::Exact(owners));
        Ok(self)
    }

    /// As [`Self::with_execution_owners`] with what each rank may allocate at most, where its programs are on the Spark only.
    pub fn with_execution_owner_bounds(mut self, owners: Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>) -> Result<Self> {
        ensure!(owners.len() == self.assignments.len(), "Spark execution owner count differs from admitted ranks");
        self.execution_owners = Some(SparkExecutionOwners::UpperBound(owners));
        Ok(self)
    }

    /// Seal the resolved routed prefill of an EXL3 checkpoint's Spark ranks: always for FITQ, and int8 for any
    /// other codebook (#898). Every other selection keeps the wire bytes it had before the field existed, and
    /// its workers run exact.
    pub fn with_fitq_prefill(mut self, experts: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
        prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy) -> Self {
        if experts.and_then(|catalog| catalog.exl3())
            .is_some_and(|exl3| exl3.codebook().is_fitq() || prefill.routed()) {
            self.selection = self.selection.with_fitq_prefill(prefill);
        }
        self
    }

    /// Fail-closed check that `SparkAdmission`'s planned per-rank resident weight arenas and
    /// transport I/O match the solver's admitted Spark owners before talking to the workers.
    pub fn verify_assignment_bytes(
        &self,
        expected: &[(u64, cuteafd_loader_placement::placement::SparkIoBytes)],
    ) -> Result<()> {
        ensure!(
            expected.len() == self.assignments.len(),
            "Spark admitted rank count ({}) differs from assignments ({})",
            expected.len(),
            self.assignments.len()
        );
        for (assignment, &(resident_bytes, io)) in self.assignments.iter().zip(expected) {
            ensure!(
                assignment.resident_bytes == resident_bytes
                    && assignment.io.mapped_rings == io.mapped_rings
                    && assignment.io.host_exchange == io.host_exchange
                    && assignment.io.row_indices == io.row_indices
                    && assignment.io.endpoint_staging == io.endpoint_staging,
                "Spark rank {} planned assignment (resident={}, rings={}, exchange={}, row_indices={}, staging={}) \
                 differs from solver admission (resident={}, rings={}, exchange={}, row_indices={}, staging={})",
                assignment.rank,
                assignment.resident_bytes,
                assignment.io.mapped_rings,
                assignment.io.host_exchange,
                assignment.io.row_indices,
                assignment.io.endpoint_staging,
                resident_bytes,
                io.mapped_rings,
                io.host_exchange,
                io.row_indices,
                io.endpoint_staging,
            );
        }
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn reconcile_for_test(&self, reports: &[ModelAdmissionResponse]) -> Result<()> {
        self.reconcile(reports)
    }

    pub fn with_expected_worker_sessions(mut self, sessions: Vec<u64>) -> Result<Self> {
        self.selection = self.selection.with_expected_worker_sessions(sessions)?;
        Ok(self)
    }

    /// Header-derived per-rank Spark bytes planned by this admission (resident expert arena,
    /// driver page-table overhead, transport I/O buffers, and any priced execution workspaces).
    pub fn planned_rank_bytes(&self) -> Vec<u64> {
        self.assignments
            .iter()
            .enumerate()
            .map(|(rank, a)| {
                let driver = if a.resident_bytes > 0 {
                    cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(a.resident_bytes)
                } else {
                    0
                };
                let io = a
                    .io
                    .mapped_rings
                    .saturating_add(a.io.host_exchange)
                    .saturating_add(a.io.row_indices)
                    .saturating_add(a.io.endpoint_staging);
                let exec = self
                    .execution_owners()
                    .and_then(|owners| owners.get(rank))
                    .map_or(0, |ws| ws.device_bytes.saturating_add(ws.pinned_bytes));
                a.resident_bytes
                    .saturating_add(driver)
                    .saturating_add(io)
                    .saturating_add(exec)
            })
            .collect()
    }

    /// Attaches a Remote Engram load plan to this Spark admission. When `plan` selected
    /// `SparkNestPush`, every Spark worker receives the single contiguous host-arena push pass
    /// during admission before acknowledging; when `plan` selected `SparkLocalMount`, every Spark
    /// reads and interleaves its assigned Engram columns directly in parallel from its local/NFS
    /// snapshot path before acknowledging.
    pub fn with_remote_engram(
        mut self,
        plan: super::memory::push_engram::EngramLoadCoordinatorPlan,
    ) -> Result<Self> {
        ensure!(
            plan.column_map.num_ranks() == self.assignments.len(),
            "Remote Engram load rank count {} differs from admitted Spark world {}",
            plan.column_map.num_ranks(),
            self.assignments.len()
        );
        let row_bytes = u32::try_from(plan.column_map.row_bytes())
            .context("Remote Engram row width overflows u32")?;
        self.selection = self.selection.with_remote_engram(RemoteEngramSelection {
            row_bytes,
            push_host_arena: plan.uses_sparknest_push(),
        })?;
        self.engram_is_local_mount = !plan.uses_sparknest_push();
        self.engram_load = Some(plan);
        Ok(self)
    }

    fn reconcile(&self, reports: &[ModelAdmissionResponse]) -> Result<()> {
        ensure!(reports.len() == self.assignments.len(), "Spark admission response count differs from launched peers");
        for (assignment, report) in self.assignments.iter().zip(reports) {
            assignment.validate(report)?;
            match &self.execution_owners {
                Some(SparkExecutionOwners::Exact(owners)) => {
                    let expected = owners
                        .get(assignment.rank as usize)
                        .copied()
                        .context("Spark rank outside admitted execution owners")?;
                    ensure!(
                        report.runtime.sample.arch == "sm_121"
                            && report.runtime.sample.sms == 48
                            && report.runtime.workspace_bytes == expected.device_bytes
                            && report.runtime.pinned_workspace_bytes == expected.pinned_bytes,
                        "Spark rank {} SM121 workspace receipt ({}, {}) differs from admission ({}, {})",
                        assignment.rank,
                        report.runtime.workspace_bytes,
                        report.runtime.pinned_workspace_bytes,
                        expected.device_bytes,
                        expected.pinned_bytes
                    );
                }
                Some(SparkExecutionOwners::UpperBound(bounds)) => {
                    let bound = bounds
                        .get(assignment.rank as usize)
                        .copied()
                        .context("Spark rank outside admitted remote workspace bounds")?;
                    ensure!(
                        report.runtime.sample.arch == "sm_121"
                            && report.runtime.sample.sms == 48
                            && report.runtime.workspace_bytes <= bound.device_bytes
                            && report.runtime.pinned_workspace_bytes <= bound.pinned_bytes,
                        "Spark rank {} SM121 workspace receipt ({}, {}) exceeds coordinator-budgeted bound ({}, {})",
                        assignment.rank,
                        report.runtime.workspace_bytes,
                        report.runtime.pinned_workspace_bytes,
                        bound.device_bytes,
                        bound.pinned_bytes
                    );
                }
                None => {}
            }
        }
        Ok(())
    }

    pub fn start(self, peers: &[SocketAddr]) -> Result<PendingSparkAdmission> {
        self.start_with(peers, None)
    }

    /// The exact layer list and per-rank assignments sent to workers.
    /// Coordinator placement uses these same resident and endpoint owners.
    pub fn admitted(&self) -> (Vec<usize>, &[cuteafd_loader_placement::placement::SparkAssignment]) {
        (self.selection.layers(), &self.assignments)
    }

    /// Test-only: the checkpoint as the push driver reopens it on its own thread.
    #[cfg(any(test, feature = "test-support"))]
    pub fn push_catalog_for_test(&self) -> Result<cuteafd_loader_placement::OfficialV41Catalog> {
        cuteafd_loader::read_expert_catalog_view(&self.push_view)
    }

    /// Whether this admission opens a push group (Spark experts on SparkNest).
    pub fn pushes(&self) -> bool { self.push_snapshot.is_some() }

    /// Whether coordinator GPUs may join this admission's push group as ranks:
    /// every supported Spark format accepts coordinator entries after its own.
    pub fn coordinator_pushes(&self) -> bool { self.pushes() }

    /// `coordinator`: in-process coordinator-GPU ranks joining the Spark push
    /// group (loopback streams in rank order, and their plan entries).
    pub fn start_with(self, peers: &[SocketAddr],
        coordinator: Option<(Vec<std::net::TcpStream>, super::memory::push_exl3::CoordinatorRanks)>)
        -> Result<PendingSparkAdmission> {
        self.start_group(peers, coordinator, None)
    }

    /// One provisional core arena, an optional packed exact arena and separately retired routed sets per GPU.
    /// Without a contract every view must be an exact record. Host budgets
    /// cover each rank’s recipe, packed tail, expected coverage and transform scratch.
    pub fn load_fitq2_core_routed<'d, const N: usize>(mut self, peers: &[SocketAddr],
        devices: [super::memory::device::Device<'d>; N],
        layouts: [cuteafd_loader_placement::serving_capacity::WeightArenaLayout; N],
        contract: Option<super::memory::push_fitq2_dense::DenseContract<'_>>,
        packed: Option<[super::memory::push_fitq2_dense::PackedPlan; N]>,
        dense_host_bytes: [usize; N],
        sets: Vec<[super::memory::push_fitq2::RtxSet; N]>,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder)
        -> Result<Vec<super::memory::push_fitq2_exact::CoordinatorWeights<'d>>> {
        ensure!(self.push_view.fitq2().is_some() && !self.pushes(), "mixed FITQ push requires active FITQ Spark admission");
        let inventory = cuteafd_loader_placement::plan::Checkpoint::inventory_view(&self.push_view)?;
        let family = cuteafd_loader::plan::family_registry::detect(&inventory)
            .context("unknown FITQ push family")?.id();
        // The ranks stage for both paths: INT8 decode needs the INT8 form beside a 16-bit prefill too.
        let programs = self.selection.fitq_programs().context("missing FITQ Spark program policy")?;
        self.push_snapshot = Some(self.push_view.snapshot().to_owned());
        self.selection = self.selection.with_push_weights();
        let experts = super::experts::rtx::push::CoordinatorExperts::fitq2_sets(sets);
        let (core, exact, received) = self.load_core_routed(peers, devices, layouts, contract, packed, dense_host_bytes, None, experts,
            Some((family, programs, tile_order)))?;
        super::memory::push_fitq2_exact::CoordinatorWeights::committed(core, exact, received)
    }

    /// As [`Self::load_fitq2_core_routed`] for a checkpoint with FP8 experts, which `catalog` describes: every GPU's dense
    /// arena, and its expert layers in one arena beside it.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fp8_core_routed<'d, const N: usize>(self, peers: &[SocketAddr],
        devices: [super::memory::device::Device<'d>; N],
        layouts: [cuteafd_loader_placement::serving_capacity::WeightArenaLayout; N],
        contract: super::memory::push_fitq2_dense::DenseContract<'_>, dense_host_bytes: [usize; N],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        experts: Option<super::experts::rtx::push::CoordinatorExperts>)
        -> Result<Vec<super::memory::push_fitq2_exact::CoordinatorFp8<'d>>> {
        ensure!(catalog.fp8().is_some() && self.pushes(), "a push of FP8 experts requires an active FP8 Spark admission from SparkNest");
        let (core, _, received) = self.load_core_routed(peers, devices, layouts, Some(contract), None, dense_host_bytes, Some(catalog), experts, None)?;
        super::memory::push_fitq2_exact::CoordinatorFp8::committed(core, received)
    }

    /// One group of the Sparks and the GPUs. Returns each GPU's dense and packed exact arena and its expert sets.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn load_core_routed<'d, const N: usize>(self, peers: &[SocketAddr],
        devices: [super::memory::device::Device<'d>; N],
        layouts: [cuteafd_loader_placement::serving_capacity::WeightArenaLayout; N],
        contract: Option<super::memory::push_fitq2_dense::DenseContract<'_>>,
        packed: Option<[super::memory::push_fitq2_dense::PackedPlan; N]>,
        dense_host_bytes: [usize; N],
        catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
        experts: Option<super::experts::rtx::push::CoordinatorExperts>,
        fitq: Option<(&'static str, RoutedPrograms,
            cuteafd_loader_placement::formats::fitq2::ExpertTileOrder)>)
        -> Result<([Option<super::memory::weight_arena::ReadyArena<'d>>; N], [Option<super::memory::weight_arena::ReadyArena<'d>>; N],
            Vec<Vec<super::experts::rtx::push::PushedExperts<'d>>>)> {
        use super::experts::rtx::push::{CoordinatorPush, PushPolicy};
        use super::memory::push_fitq2_dense;
        let sparks = self.assignments.len();
        ensure!(sparks > 0 && sparks == peers.len() && !self.selection.layers().is_empty()
            && self.execution_owners.is_some() && self.engram_load.is_none(),
            "a mixed push requires an active Spark admission");
        ensure!(matches!(N, 1 | 2) && devices.windows(2).all(|d|
            d[0].id != d[1].id && std::ptr::eq(d[0].library, d[1].library)),
            "a mixed push needs one or two distinct coordinator devices in one library");
        ensure!(PushPolicy::for_snapshot(self.push_view.snapshot())? == PushPolicy::Required,
            "a mixed push requires SparkNest");
        let (push, streams, ranks) = CoordinatorPush::prepare_view(&self.push_view, catalog, N, experts)?;
        let mut core = std::array::from_fn(|_| None);
        let mut exact = std::array::from_fn(|_| None);
        let has_exact = packed.is_some();
        enum Arenas<P, S> { Packed(P), Single(S) }
        let dense = match packed {
            Some(plans) => Arenas::Packed(push_fitq2_dense::prepare_packed(&self.push_view, layouts, plans,
                devices, contract, dense_host_bytes, &mut core, &mut exact)?),
            None => Arenas::Single(push_fitq2_dense::prepare(&self.push_view, layouts, devices, contract,
                dense_host_bytes, &mut core)?),
        };
        let pending = self.start_group(peers, Some((streams, ranks)), fitq)?;
        let received = load_while_admitting(Some(pending), || {
            let (received, ()) = match dense {
                Arenas::Packed(pair) => push.receive_sets_with(devices.to_vec(), catalog, sparks, Some(Ok(pair)), || ()),
                Arenas::Single(single) => push.receive_sets_with(devices.to_vec(), catalog, sparks, Some(Ok(single)), || ()),
            };
            received?.context("the push group did not commit")
        })?;
        ensure!(exact.iter().all(|owner| owner.is_some() == has_exact), "missing delivered FITQ exact arena");
        Ok((core, exact, received))
    }

    fn start_group(mut self, peers: &[SocketAddr],
        coordinator: Option<(Vec<std::net::TcpStream>, super::memory::push_exl3::CoordinatorRanks)>,
        fitq: Option<(&'static str, RoutedPrograms,
            cuteafd_loader_placement::formats::fitq2::ExpertTileOrder)>)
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
        let engram_push_plan = if let Some(plan) = self.engram_load.take() {
            self.engram_prepopulated_map = Some(plan.column_map.clone());
            if plan.uses_sparknest_push() {
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };
        let engram_requested = self.engram_prepopulated_map.is_some();
        let pending = if self.push_snapshot.is_some() || engram_push_plan.is_some() {
            let snapshot = self.push_snapshot.clone();
            let qwen4moe = self.qwen4moe.clone();
            let assignments = self.assignments.clone();
            let layers = self.selection.layers();
            let manifest = self.push_manifest.clone();
            let view = self.push_view.clone();
            let cancel = pending.cancellation_handle();
            let (streams, ranks) = match coordinator {
                Some((streams, ranks)) => (streams, Some(ranks)),
                None => (Vec::new(), None),
            };
            AdmissionWait::Push(PushAdmissionDriver { cancel, thread: Some(std::thread::spawn(move || {
                let mut pending = pending;
                if let Some(snapshot) = snapshot {
                    if let Err(err) = pending.push_weights(streams, |offers| {
                        if let Some((family, programs, tile_order)) = fitq {
                            return super::experts::service::Fitq2SparkGroup {
                                view: &view, family, layers: &layers, assignments: &assignments, programs, tile_order,
                            }.prepare(offers, ranks.as_ref(), &cuteafd_loader_placement::push_load::PushClient::default());
                        }
                        if let Some(layers) = qwen4moe.clone() {
                            return super::memory::push_qwen4moe::prepare(&snapshot, layers, &assignments, offers);
                        }
                        let started = std::time::Instant::now();
                        let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
                        tracing::info!(elapsed_ms = started.elapsed().as_millis(),
                            "Spark push admission catalog opened");
                        if catalog.pmul1x().is_some() {
                            super::memory::push_pmul1x::prepare(&cuteafd_loader_placement::push_load::PushClient::default(),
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
                    }) {
                        return PushDriverWaitResult::Failed {
                            error: err,
                            engram_push_started: false,
                            accepted_ranks: Vec::new(),
                            reported_ranks: std::collections::BTreeSet::new(),
                        };
                    }
                }
                if let Some(engram_plan) = engram_push_plan {
                    let client = cuteafd_loader_placement::push_load::PushClient::default();
                    let push_plan = match engram_plan.push_plan() {
                        Ok(plan) => plan,
                        Err(err) => {
                            return PushDriverWaitResult::Failed {
                                error: err,
                                engram_push_started: false,
                                accepted_ranks: Vec::new(),
                                reported_ranks: std::collections::BTreeSet::new(),
                            };
                        }
                    };
                    return finish_engram_push_and_wait(pending, |pending| {
                        super::memory::push_engram::drive_spark_host_push_outcome(
                            &client,
                            push_plan,
                            engram_plan.column_map.num_ranks(),
                            |_kind, prepare| pending.push_host_arena_pass(prepare),
                        )
                    });
                }
                finish_plain_admission_wait(pending, engram_requested)
            })) })
        } else {
            // Callers add coordinator ranks only when this admission pushes.
            ensure!(coordinator.is_none(), "coordinator push ranks without a Spark push group");
            AdmissionWait::Mount(pending)
        };
        Ok(PendingSparkAdmission {
            plan: self,
            peers: peers.to_vec(),
            pending,
            timeout,
        })
    }

    pub fn select(self, peers: &[SocketAddr]) -> Result<()> {
        self.start(peers)?.wait()
    }
}

/// Bounded probe window for recovering already-acknowledged `worker_selection_ready` replies
/// after a push-driver or partial-wait failure so accepted Remote Engram arenas can be released.
const ENGRAM_CLEANUP_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy)]
struct EngramCleanupCandidate {
    rank: usize,
    worker_session_id: Option<u64>,
}

enum PushDriverWaitResult {
    Completed {
        reports: Vec<ModelAdmissionResponse>,
        push_declined_reason: Option<String>,
    },
    Failed {
        error: anyhow::Error,
        engram_push_started: bool,
        accepted_ranks: Vec<EngramCleanupCandidate>,
        reported_ranks: std::collections::BTreeSet<usize>,
    },
}

impl PushDriverWaitResult {
    fn from_partial_failure(
        error: anyhow::Error,
        engram_push_started: bool,
        replies: Vec<cuteafd_transport::worker_selection::RankAdmissionReply>,
    ) -> Self {
        let mut reported_ranks = std::collections::BTreeSet::new();
        let mut accepted_ranks = Vec::new();
        for reply in replies {
            reported_ranks.insert(reply.rank);
            if reply.report.remote_engram == cuteafd_core::RemoteEngramAdmissionOutcome::Accepted {
                accepted_ranks.push(EngramCleanupCandidate {
                    rank: reply.rank,
                    worker_session_id: reply.worker_session_id,
                });
            }
        }
        Self::Failed {
            error,
            engram_push_started,
            accepted_ranks,
            reported_ranks,
        }
    }
}

fn finish_plain_admission_wait(
    pending: cuteafd_transport::worker_selection::PendingModelAdmission,
    engram_push_started: bool,
) -> PushDriverWaitResult {
    match pending.wait_with_partial_replies() {
        Ok(reports) => PushDriverWaitResult::Completed {
            reports,
            push_declined_reason: None,
        },
        Err((error, partial_replies)) => {
            PushDriverWaitResult::from_partial_failure(error, engram_push_started, partial_replies)
        }
    }
}

fn finish_engram_push_and_wait(
    mut pending: cuteafd_transport::worker_selection::PendingModelAdmission,
    drive_engram_push: impl FnOnce(
        &mut cuteafd_transport::worker_selection::PendingModelAdmission,
    ) -> Result<super::memory::push_engram::EngramHostPushOutcome>,
) -> PushDriverWaitResult {
    let push_declined_reason = match drive_engram_push(&mut pending) {
        Ok(super::memory::push_engram::EngramHostPushOutcome::Committed(report)) => {
            tracing::info!(
                row_bytes = report.row_bytes,
                interleaved = report.interleaved,
                pass_kind = ?report.pass_kind,
                total_bytes = report.total_bytes,
                per_rank_bytes = ?report.per_rank_bytes,
                elapsed_ms = report.elapsed_ms,
                "Remote Engram SparkNest host-arena push committed across all Spark ranks"
            );
            None
        }
        Ok(super::memory::push_engram::EngramHostPushOutcome::Declined { reason, .. }) => {
            // Workers already dropped/unmapped their host arenas before ack;
            // continue to `pending.wait()` so every rank's `ModelAdmissionResponse`
            // (`remote_engram: Declined`) is reconciled cleanly!
            Some(reason)
        }
        Err(push_err) => {
            // Push driver failed after Engram push started: drain any ranks that already
            // acknowledged `Accepted` before propagating `push_err` so the caller releases their
            // prepopulated THP arenas (Review #1729 Important #1).
            let replies = pending.collect_ready_replies_bounded(
                ENGRAM_CLEANUP_PROBE_TIMEOUT
                    .min(cuteafd_transport::remote_arena::POST_COMMIT_RELEASE_DEADLINE),
            );
            return PushDriverWaitResult::from_partial_failure(push_err, true, replies);
        }
    };
    match pending.wait_with_partial_replies() {
        Ok(reports) => PushDriverWaitResult::Completed {
            reports,
            push_declined_reason,
        },
        Err((wait_err, partial_replies)) => {
            PushDriverWaitResult::from_partial_failure(wait_err, true, partial_replies)
        }
    }
}

struct PushAdmissionDriver {
    cancel: cuteafd_transport::worker_selection::AdmissionCancel,
    thread: Option<std::thread::JoinHandle<PushDriverWaitResult>>,
}
impl PushAdmissionDriver {
    fn wait(mut self, engram_push_requested: bool) -> PushDriverWaitResult {
        match self.thread.take().expect("owned admission driver").join() {
            Ok(result) => result,
            Err(_) => PushDriverWaitResult::Failed {
                error: anyhow::anyhow!("Spark push admission driver panicked"),
                engram_push_started: engram_push_requested,
                accepted_ranks: Vec::new(),
                reported_ranks: std::collections::BTreeSet::new(),
            },
        }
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

pub struct PendingSparkAdmission {
    plan: SparkAdmission,
    peers: Vec<SocketAddr>,
    pending: AdmissionWait,
    timeout: Duration,
}

/// Outcome of Remote Engram admission after Spark workers acknowledge startup.
pub enum CompletedEngramAdmission {
    /// Remote Engram was not active for this Spark admission.
    Inactive,
    /// Every Spark rank prepopulated and verified its Engram THP arena (either via single-pass
    /// contiguous SparkNest push or Spark-local parallel mount read); coordinator attaches
    /// directly as `REMOTE_READ`-only `ENGRAM_SERVING`.
    SparkPrepopulated {
        column_map: cuteafd_core::remote_arena::EngramColumnMap,
    },
    /// Remote Engram declined cleanly and every Spark rank has `0` Engram THP bytes retained
    /// (workers remain alive so `ENGRAM_PLACEMENT=auto` can fall back cleanly to local Engram).
    Declined {
        reason: String,
    },
}

/// Reconciles per-rank `ModelAdmissionResponse.remote_engram` outcomes against the coordinator's
/// load route and push-group result.
///
/// - All `Accepted` (and no coordinator push decline) -> `SparkPrepopulated`.
/// - All `Declined` (zero `Accepted`, zero `NotRequested`) -> `Declined { reason }`.
/// - Mixed `Accepted` + `Declined` on `SparkLocalMount` (`is_local_mount == true`, zero
///   `NotRequested`, no coordinator push decline): sends `RemoteArenaRelease { owner: Engram,
///   discard_prepopulated: true }` via `discard_accepted_ranks` to every `Accepted` rank; once
///   all confirm unmap, settles cleanly as `Declined { reason }` (`0` bytes left on Sparks).
/// - Mixed outcome on `SparkNestPush` (or any `NotRequested` / push-decline inconsistency):
///   discards all `Accepted` ranks via `discard_accepted_ranks` BEFORE failing closed (Review `#1714 (1)`).
pub fn reconcile_engram_admission_outcomes(
    reports: &[ModelAdmissionResponse],
    column_map: cuteafd_core::remote_arena::EngramColumnMap,
    is_local_mount: bool,
    push_declined_reason: Option<String>,
    discard_accepted_ranks: impl FnOnce(&[usize], &str) -> Result<()>,
) -> Result<CompletedEngramAdmission> {
    use cuteafd_core::RemoteEngramAdmissionOutcome;

    let mut accepted_ranks = Vec::new();
    let mut declined = Vec::new();
    let mut not_requested_ranks = Vec::new();
    for report in reports {
        let rank = report.rank as usize;
        match &report.remote_engram {
            RemoteEngramAdmissionOutcome::Accepted => accepted_ranks.push(rank),
            RemoteEngramAdmissionOutcome::Declined { reason } => {
                declined.push((rank, reason.clone()))
            }
            RemoteEngramAdmissionOutcome::NotRequested => not_requested_ranks.push(rank),
        }
    }

    if accepted_ranks.len() == reports.len() && push_declined_reason.is_none() {
        return Ok(CompletedEngramAdmission::SparkPrepopulated { column_map });
    }
    if accepted_ranks.is_empty()
        && not_requested_ranks.is_empty()
        && declined.len() == reports.len()
    {
        let reason = push_declined_reason.unwrap_or_else(|| {
            declined
                .iter()
                .map(|(rank, cause)| format!("rank {rank}: {cause}"))
                .collect::<Vec<_>>()
                .join("; ")
        });
        return Ok(CompletedEngramAdmission::Declined { reason });
    }

    // On SparkLocalMount, ranks allocate THP arenas independently without a SparkNest pre-offer
    // barrier: if some ranks succeeded while one or more declined THP/headroom (and zero reported
    // `NotRequested`), discard all accepted ranks' prepopulated arenas and settle cleanly as
    // `Declined` once every accepted rank confirms unmap.
    if is_local_mount
        && not_requested_ranks.is_empty()
        && push_declined_reason.is_none()
        && !declined.is_empty()
        && !accepted_ranks.is_empty()
    {
        let reason = declined
            .iter()
            .map(|(rank, cause)| format!("rank {rank}: {cause}"))
            .collect::<Vec<_>>()
            .join("; ");
        if let Err(release_err) = discard_accepted_ranks(&accepted_ranks, &reason) {
            anyhow::bail!(
                "SparkLocalMount Remote Engram declined ({reason}); discard_prepopulated release on accepted ranks {accepted_ranks:?} failed: {release_err:#}"
            );
        }
        return Ok(CompletedEngramAdmission::Declined { reason });
    }

    let detail = format!(
        "mixed Spark Remote Engram push admission outcomes across {} ranks \
         (accepted={accepted_ranks:?}, declined={:?}, not_requested={not_requested_ranks:?}, \
         push_declined={push_declined_reason:?})",
        reports.len(),
        declined.iter().map(|(r, _)| *r).collect::<Vec<_>>()
    );
    if !accepted_ranks.is_empty() {
        if let Err(release_err) = discard_accepted_ranks(&accepted_ranks, &detail) {
            anyhow::bail!(
                "{detail}; discard_prepopulated release on accepted ranks {accepted_ranks:?} also failed: {release_err:#}"
            );
        }
    }
    anyhow::bail!("{detail}; discarded prepopulated arenas on accepted ranks {accepted_ranks:?}")
}

fn accepted_candidates_from_reports(
    reports: &[ModelAdmissionResponse],
) -> Vec<EngramCleanupCandidate> {
    reports
        .iter()
        .filter(|r| r.remote_engram == cuteafd_core::RemoteEngramAdmissionOutcome::Accepted)
        .map(|r| EngramCleanupCandidate {
            rank: r.rank as usize,
            worker_session_id: None,
        })
        .collect()
}

fn resolve_peer_session_id(
    selection: &WorkerSelection,
    rank: usize,
    addr: SocketAddr,
    observed: Option<u64>,
) -> Result<Option<u64>> {
    if let Some(sid) = observed {
        return Ok(Some(sid));
    }
    if let Some(sid) = cuteafd_transport::worker_selection::peer_worker_session_id(addr)? {
        return Ok(Some(sid));
    }
    Ok(selection
        .expected_worker_sessions()
        .and_then(|sessions| sessions.get(rank).copied()))
}

fn discard_accepted_engram_ranks(
    peers: &[SocketAddr],
    selection: &WorkerSelection,
    accepted: &[EngramCleanupCandidate],
    reason: &str,
) -> Result<()> {
    if accepted.is_empty() {
        return Ok(());
    }
    let mut unique: std::collections::BTreeMap<usize, Option<u64>> =
        std::collections::BTreeMap::new();
    for candidate in accepted {
        unique
            .entry(candidate.rank)
            .and_modify(|sid| {
                if sid.is_none() {
                    *sid = candidate.worker_session_id;
                }
            })
            .or_insert(candidate.worker_session_id);
    }
    let mut control_peers = Vec::with_capacity(unique.len());
    let mut unresolved = Vec::new();
    for (rank, observed_sid) in unique {
        let resolved = peers
            .get(rank)
            .copied()
            .with_context(|| format!("missing peer address for accepted rank {rank}"))
            .and_then(|addr| {
                resolve_peer_session_id(selection, rank, addr, observed_sid)?
                    .with_context(|| {
                        format!("missing sealed worker_session_id for accepted rank {rank} ({addr})")
                    })
                    .map(|sid| (addr, sid))
            });
        match resolved {
            Ok((addr, sid)) => {
                control_peers.push(cuteafd_transport::remote_arena::SparkControlPeer {
                    rank,
                    addr,
                    worker_session_id: sid,
                });
            }
            Err(err) => unresolved.push(format!("{err:#}")),
        }
    }
    let release_err = if !control_peers.is_empty() {
        cuteafd_transport::remote_arena::release_remote_arena_peers_with_deadline(
            &control_peers,
            cuteafd_core::remote_arena::RemoteArenaOwner::Engram,
            reason,
            true,
            cuteafd_transport::remote_arena::POST_COMMIT_RELEASE_DEADLINE,
        )
        .err()
    } else {
        None
    };
    match (release_err, unresolved.is_empty()) {
        (None, true) => Ok(()),
        (Some(release_err), true) => Err(anyhow::Error::from(release_err)),
        (None, false) => anyhow::bail!(
            "could not release accepted Engram ranks: {}",
            unresolved.join("; ")
        ),
        (Some(release_err), false) => Err(anyhow::Error::from(release_err).context(format!(
            "could not release all accepted Engram ranks (unresolved: {})",
            unresolved.join("; ")
        ))),
    }
}

fn cleanup_engram_after_wait_failure(
    peers: &[SocketAddr],
    selection: &WorkerSelection,
    error: &anyhow::Error,
    engram_push_started: bool,
    mut accepted_ranks: Vec<EngramCleanupCandidate>,
    reported_ranks: &std::collections::BTreeSet<usize>,
) -> Result<()> {
    let mut observed_ranks = reported_ranks.clone();
    if engram_push_started {
        let missing_ranks: Vec<usize> = (0..peers.len())
            .filter(|rank| !observed_ranks.contains(rank))
            .collect();
        if !missing_ranks.is_empty() {
            // The original `PendingModelAdmission` handle is already consumed and cancelled after
            // admission failure; post-failure recovery uses a fresh bounded cancel handle.
            let probe_cancel = cuteafd_transport::worker_selection::AdmissionCancel::default();
            let probed = cuteafd_transport::worker_selection::probe_ready_replies_bounded(
                peers,
                selection,
                &missing_ranks,
                ENGRAM_CLEANUP_PROBE_TIMEOUT
                    .min(cuteafd_transport::remote_arena::POST_COMMIT_RELEASE_DEADLINE),
                &probe_cancel,
            );
            for reply in probed {
                observed_ranks.insert(reply.rank);
                if reply.report.remote_engram
                    == cuteafd_core::RemoteEngramAdmissionOutcome::Accepted
                {
                    accepted_ranks.push(EngramCleanupCandidate {
                        rank: reply.rank,
                        worker_session_id: reply.worker_session_id,
                    });
                }
            }
        }
    }

    let reason = format!("Spark admission failed after Remote Engram push started: {error:#}");
    let confirmed_result = discard_accepted_engram_ranks(peers, selection, &accepted_ranks, &reason);

    // If `engram_push_started` and some ranks still returned no report (e.g., `pending.wait()`
    // failed before their `Ready` arrived), send best-effort `discard_prepopulated: true` to
    // any remaining control peers whose `worker_session_id` is already known.
    if engram_push_started {
        let mut best_effort_peers = Vec::new();
        for (rank, &addr) in peers.iter().enumerate() {
            if observed_ranks.contains(&rank) {
                continue;
            }
            if let Ok(Some(sid)) = resolve_peer_session_id(selection, rank, addr, None) {
                best_effort_peers.push(cuteafd_transport::remote_arena::SparkControlPeer {
                    rank,
                    addr,
                    worker_session_id: sid,
                });
            }
        }
        if !best_effort_peers.is_empty() {
            if let Err(err) =
                cuteafd_transport::remote_arena::release_remote_arena_peers_with_deadline(
                    &best_effort_peers,
                    cuteafd_core::remote_arena::RemoteArenaOwner::Engram,
                    &reason,
                    true,
                    cuteafd_transport::remote_arena::POST_COMMIT_RELEASE_DEADLINE,
                )
            {
                tracing::warn!(
                    peers = best_effort_peers.len(),
                    %err,
                    "best-effort discard_prepopulated release on unreported Spark peers after admission failure was incomplete"
                );
            }
        }
    }

    confirmed_result
}

impl PendingSparkAdmission {
    pub fn wait(self) -> Result<()> {
        self.wait_with_engram_admission().map(|_| ())
    }

    /// Waits for Spark admission reconciliation and reports whether Remote Engram was inactive,
    /// prepopulated across all Sparks (SparkNest push or Spark-local mount read), or cleanly
    /// declined across all ranks with zero retained Spark Engram bytes.
    pub fn wait_with_engram_admission(self) -> Result<CompletedEngramAdmission> {
        let Self {
            mut plan,
            peers,
            pending,
            timeout,
        } = self;
        let engram_requested = plan.engram_prepopulated_map.is_some();
        let wait_result = match pending {
            AdmissionWait::Mount(pending) => {
                finish_plain_admission_wait(pending, engram_requested)
            }
            AdmissionWait::Push(driver) => driver.wait(engram_requested),
        };
        let (reports, push_declined_reason) = match wait_result {
            PushDriverWaitResult::Completed {
                reports,
                push_declined_reason,
            } => (reports, push_declined_reason),
            PushDriverWaitResult::Failed {
                error,
                engram_push_started,
                accepted_ranks,
                reported_ranks,
            } => {
                let error = error.context(format!(
                    "Spark worker admission failed (timeout {} s)",
                    timeout.as_secs()
                ));
                if engram_push_started || !accepted_ranks.is_empty() {
                    if let Err(release_err) = cleanup_engram_after_wait_failure(
                        &peers,
                        &plan.selection,
                        &error,
                        engram_push_started,
                        accepted_ranks,
                        &reported_ranks,
                    ) {
                        return Err(error.context(format!(
                            "discard_prepopulated release after Spark admission failure also failed: {release_err:#}"
                        )));
                    }
                }
                return Err(error);
            }
        };

        if let Err(reconcile_err) = plan.reconcile(&reports) {
            let accepted = accepted_candidates_from_reports(&reports);
            if !accepted.is_empty() {
                let reason = format!(
                    "Spark admission reconciliation failed after Remote Engram push acceptance: {reconcile_err:#}"
                );
                if let Err(release_err) =
                    discard_accepted_engram_ranks(&peers, &plan.selection, &accepted, &reason)
                {
                    return Err(reconcile_err.context(format!(
                        "discard_prepopulated release on accepted Engram ranks {:?} also failed: {release_err:#}",
                        accepted.iter().map(|c| c.rank).collect::<Vec<_>>()
                    )));
                }
            }
            return Err(reconcile_err);
        }

        for report in &reports {
            super::memory_report::reconcile::spark_ready(report);
            tracing::info!(rank = report.rank, resident_bytes = report.resident_bytes,
                workspace_bytes = report.runtime.workspace_bytes, ring_bytes = report.mapped_ring_bytes,
                remote_engram = ?report.remote_engram,
                slices = ?report.slices, "Spark checkpoint assignment reconciled before transport connection");
        }
        if let Some(column_map) = plan.engram_prepopulated_map.take() {
            let selection = &plan.selection;
            reconcile_engram_admission_outcomes(
                &reports,
                column_map,
                plan.engram_is_local_mount,
                push_declined_reason,
                |accepted_ranks, reason| {
                    let candidates: Vec<EngramCleanupCandidate> = accepted_ranks
                        .iter()
                        .map(|&rank| EngramCleanupCandidate {
                            rank,
                            worker_session_id: None,
                        })
                        .collect();
                    discard_accepted_engram_ranks(&peers, selection, &candidates, reason)
                },
            )
        } else {
            if !reports.iter().all(|r| {
                r.remote_engram == cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested
            }) {
                let err = anyhow::anyhow!(
                    "Inactive Remote Engram Spark admission received unexpected push outcome"
                );
                let accepted = accepted_candidates_from_reports(&reports);
                if !accepted.is_empty() {
                    if let Err(release_err) = discard_accepted_engram_ranks(
                        &peers,
                        &plan.selection,
                        &accepted,
                        &format!("{err:#}"),
                    ) {
                        return Err(err.context(format!(
                            "discard_prepopulated release on unexpected accepted Engram ranks also failed: {release_err:#}"
                        )));
                    }
                }
                return Err(err);
            }
            Ok(CompletedEngramAdmission::Inactive)
        }
    }
}

/// Placement and reservations are final; only worker validation is pending.
/// Keep loaded owners local until validation succeeds, before any serving pool or link.
pub fn load_while_admitting<T>(pending: Option<PendingSparkAdmission>,
    load: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = std::time::Instant::now();
    tracing::info!(spark_pending = pending.is_some(), "loading admitted coordinator target weights");
    let loaded = load()?;
    tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64,
        "coordinator target weights loaded; awaiting Spark admission");
    if let Some(pending) = pending { pending.wait()?; }
    Ok(loaded)
}

/// Shared with GLM Flash family admission tests through the test-support feature.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod fitq2_fixture {
    use super::*;
    use std::path::Path;
    /// Marks `root` a SparkNest namespace with every file a hosted shard, so a
    /// populated Spark admission opens a push group.
    pub fn mark_namespace(root: &Path) -> Result<()> {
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

    #[allow(clippy::too_many_arguments)]
    pub fn write_spark_fitq2_package(
        root: &Path,
        geometry: ExpertGeometry,
        routed_tp: usize,
        ep_groups: usize,
        bits: [usize; 2],
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        capacities: &[u32],
        output_dtype: &str,
        layout_override: Option<Option<&str>>,
        srow_override: Option<Option<u64>>,
    ) -> Result<()> {
        let hidden = geometry.hidden as usize;
        let width = geometry.intermediate as usize / routed_tp;
        let experts = geometry.experts as usize / ep_groups;
        let activation = match geometry.activation() {
            cuteafd_core::FfnActivation::ClampedRelu2 { .. } => "clamped_relu2",
            _ => "silu",
        };
        let layout_val = layout_override.unwrap_or(Some(
            crate::shared::experts::exl3::fitq2::routed_layout_name(tile_order),
        ));
        let srow_val = srow_override.unwrap_or(Some(1));
        for &cap in capacities {
            let dir = root.join(format!("m{cap}"));
            std::fs::create_dir_all(&dir)?;
            let routed = cap as usize * geometry.topk as usize;
            let mut doc = serde_json::json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "sparkinfer_revision": "test-rev",
                "compute": [12, 1],
                "sms": 48,
                "capacity": cap,
                "decode_capacity": cap <= crate::shared::experts::exl3::execution::Exl3Prefill::DECODE_ROWS,
                "hidden": hidden,
                "intermediate": width,
                "experts": experts,
                "top_k": geometry.topk,
                "output_dtype": output_dtype,
                "activation": activation,
                "codebook": "fitq",
                "bits": bits,
                "swiglu_limit": geometry.swiglu_limit(),
                "direct": false,
                "route_block": 8,
                "tile": [64, 256, 64, 256],
                "blocks_per_sm": 1,
                "trellis_lut": { "file": "trellis_lut.bin", "bytes": 4096, "sha256": "00" },
                "objects": [
                    { "label": "v41_exl3_core", "pointer_slots": ["up_suh_ptr"], "scalar_slots": ["active_m"] },
                    { "label": "v41_exl3_sum", "pointer_slots": ["fc2_ptr", "output_ptr"], "scalar_slots": ["active_m"] }
                ],
                "buffers": {
                    "fc2": { "bytes": routed * hidden * 2, "dtype": "torch.float16", "allocation": "fc2", "zero_on_create": false },
                    "output": {
                        "bytes": cap as usize * hidden * if output_dtype == "fp32" { 4 } else { 2 },
                        "dtype": if output_dtype == "fp32" { "torch.float32" } else { "torch.bfloat16" },
                        "allocation": "output",
                        "zero_on_create": false
                    },
                    "workspace": { "bytes": 1024, "dtype": "torch.int32", "allocation": "workspace", "zero_on_create": true }
                }
            });
            if let Some(tag) = layout_val {
                doc["fitq2_routed_layout"] = serde_json::json!(tag);
            }
            if let Some(srow) = srow_val {
                doc["fitq_abi"] = serde_json::json!(srow);
            }
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
        }
        Ok(())
    }

    /// Write an SM121 FITQ 2.0 slot package (`m<c>` + optional `m<c>-a8`) matching
    /// SparkInfer `f59acd76fc8f` buffer sizes and aliasing rules.
    #[allow(clippy::too_many_arguments)]
    pub fn write_spark_fitq2_slot_package(
        root: &Path,
        geometry: ExpertGeometry,
        routed_tp: usize,
        ep_groups: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        capacities: &[u32],
        output_dtype: &str,
        with_a8: bool,
    ) -> Result<()> {
        use crate::shared::experts::{
            exl3::execution::Exl3Prefill,
            rtx::exl3::fitq2::fixture::slot_export_manifest,
        };
        use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
        for &cap in capacities {
            let prefill = cap > Exl3Prefill::DECODE_ROWS;
            let main_kernel = if prefill {
                SlotKernel::A16Prefill
            } else {
                SlotKernel::A16Decode
            };
            let dir = root.join(format!("m{cap}"));
            std::fs::create_dir_all(&dir)?;
            let doc = slot_export_manifest(
                geometry, routed_tp, ep_groups, class, main_kernel, tile_order, [12, 1], output_dtype, cap,
            );
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
            if with_a8 && prefill && geometry.activation.is_gated() {
                let a8_dir = root.join(format!("m{cap}-a8"));
                std::fs::create_dir_all(&a8_dir)?;
                let a8_doc = slot_export_manifest(
                    geometry, routed_tp, ep_groups, class, SlotKernel::A8Prefill, tile_order, [12, 1], output_dtype, cap,
                );
                std::fs::write(a8_dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&a8_doc)?)?;
            }
        }
        Ok(())
    }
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
        Ok((PendingSparkAdmission { plan, peers, pending: AdmissionWait::Mount(pending), timeout }, listeners))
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
            thread: Some(std::thread::spawn(move || finish_plain_admission_wait(pending, false))) };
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
        let result = PendingSparkAdmission { plan, peers, pending: AdmissionWait::Mount(pending), timeout }.wait();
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
                cuteafd_loader_plan::plan::spark_executions::admit_family("glm5_flash",
                    &cuteafd_core::EXL3_CAPACITIES, None, 2048, 4)?)?)
    }

    #[test]
    fn qwen4_moe_ranks_are_admitted_from_the_geometry_at_their_worker_arenas() -> Result<()> {
        use cuteafd_loader_qwen4::{placement::families::qwen4::moe_experts::ExpertArena, placement::families::qwen4::moe_experts::ExpertHome};
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), b"{}")?;
        std::fs::write(root.path().join("model.safetensors.index.json"), br#"{"weight_map":{}}"#)?;
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(root.path(),
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?)?;
        let model = |ingress| -> Result<ModelAdmission> {
            Ok(ModelAdmission::new(vec![SparkEndpoint { ring_depth: None, capacity: 4096, ingress, partial_reply_bytes: None }],
                SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 },
                cuteafd_loader_plan::plan::spark_executions::admit_family("qwen4_moe", &[64, 128, 4096], Some(64), 4096, 1)?)?)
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
        use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::checkpoint::CheckpointView};
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_mc_snapshot(root.path(), &serde_json::json!({}), &[],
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
            mapped_ring_bytes: 0, host_exchange_bytes: 0, row_indices_bytes: 0,
            remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested }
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
        use cuteafd_loader_ergo::families::ergo::NativeSparkFormat;
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let geometry = catalog.routed_experts().geometry()?;
        assert_eq!(geometry, ExpertGeometry::ERGO);
        let tensors = catalog.fp8().context("Ergo MXFP4 expert headers")?;
        let first = catalog.routed_experts().first_layer;
        let layers = geometry.layers as usize;
        // export_b12x_ergo_aot.py: SM121 FP8-input partials, exact K32 widths of TP4 and TP6.
        let packaged = [672u32, 704, 1024];
        let headers = cuteafd_loader::plan::files::open_role(root.path(),
            cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: 4 })?;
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
                    let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(tensors,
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
            use cuteafd_loader_placement::{plan::testing::glm5_config, plan::testing::nvfp4, plan::testing::write_snapshot};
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
            assert_eq!(catalog.fp8().unwrap().format(), cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Nvfp4);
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
        cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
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
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::mimo_flash_config, plan::testing::write_snapshot};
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

    use super::fitq2_fixture::mark_namespace;

    /// Every Spark push format accepts coordinator ranks after its Spark prefix.
    #[test]
    fn coordinator_ranks_join_every_spark_push_format() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::mimo_flash_config, plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot, plan::testing::write_v41_snapshot};
        let check = |root: &Path, working: SparkWorkingSet, world: usize, geometry: Option<ExpertGeometry>,
            manifest: Option<&str>| -> Result<()> {
            let mut catalog = cuteafd_loader::read_expert_catalog(root)?;
            if manifest.is_some() { cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?; }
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
            if cuteafd_loader_placement::push_load::namespace(snapshot).is_ok() {
                check(snapshot, SparkWorkingSet { spark_layers: vec![first], spark_ranks: 4, prefill_lanes: 1,
                    ..Default::default() }, 4, None, Some("up1"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn exl3_spark_plan_preserves_sparse_absolute_ids_and_tier_counts() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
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
            let expected = catalog.exl3().unwrap().balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 3, rank)?;
            let other = catalog.exl3().unwrap().balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(2), 3, rank)?;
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
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(root.path(), true);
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
        use cuteafd_loader_placement::{plan::testing::exl3, plan::testing::glm5_config, plan::testing::write_snapshot};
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
        use cuteafd_loader_placement::{plan::testing::write_v41_snapshot, plan::testing::write_v41_nvfp4_snapshot};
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
        cuteafd_loader_deepseek::plan::testing::write_v4_pro_exl3_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        for world in [4, 6] {
        let working = SparkWorkingSet { spark_layers: vec![1, 3], spark_ranks: world,
            prefill_lanes: 2, ..Default::default() };
        let plan = SparkAdmission::plan_original_for_test(root.path(), catalog.routed_experts().geometry()?, Some(&catalog),
            &working, world, fixture_model())?;
        for (rank, assignment) in plan.assignments.iter().enumerate() {
            let expected = [1, 3].into_iter().map(|layer| -> Result<u64> {
                catalog.exl3().unwrap().balanced_residency(
                    cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), world, rank).and_then(|plan| Ok(plan.device_arena_layout()?.1 as u64))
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

    /// Review #1714 (1): mixed `ModelAdmissionResponse.remote_engram` outcomes (e.g. rank 0
    /// `Accepted` holding a `prepopulated_engram` THP arena while rank 1 `Declined`) MUST send
    /// `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }` to EVERY `Accepted`
    /// rank so 0 THP bytes remain BEFORE failing closed; all-`Declined` settles cleanly to
    /// `CompletedEngramAdmission::Declined` without issuing any release.
    #[test]
    fn mixed_engram_push_outcome_discards_accepted_ranks_before_failing() -> Result<()> {
        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaOwner, ENGRAM_FP8_ROW_BYTES, REMOTE_ARENA_THP_BYTES,
        };
        use cuteafd_core::RemoteEngramAdmissionOutcome;
        use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpHostArena};
        use cuteafd_transport::remote_arena::control::test_fabric::{
            LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem,
        };
        use cuteafd_transport::remote_arena::{
            release_remote_arena_peers_with_deadline, SparkControlPeer, SparkRemoteArenaHost,
        };
        use std::sync::Arc;

        let cols: [&[u64]; 2] = [&[16, 16], &[16, 16]];
        let col_map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
        let rank_bytes = col_map.per_rank_arena_bytes();
        assert_eq!(rank_bytes, REMOTE_ARENA_THP_BYTES);

        // 1. All ranks `Declined` settles cleanly to `CompletedEngramAdmission::Declined`
        //    without calling the discard callback.
        let mut all_declined = [idle_report(0), idle_report(1)];
        all_declined[0].remote_engram = RemoteEngramAdmissionOutcome::Declined {
            reason: "sibling declined".into(),
        };
        all_declined[1].remote_engram = RemoteEngramAdmissionOutcome::Declined {
            reason: "THP OOM on rank 1".into(),
        };
        let settled = reconcile_engram_admission_outcomes(
            &all_declined,
            col_map.clone(),
            false,
            Some("rank 1: no push offer: THP OOM".into()),
            |_, _| panic!("all-declined settlement must not send post-ack discard release"),
        )?;
        match settled {
            CompletedEngramAdmission::Declined { reason } => {
                assert!(reason.contains("THP OOM"), "{reason}");
            }
            _ => anyhow::bail!("expected CompletedEngramAdmission::Declined"),
        }

        // 2. Mixed outcome (rank 0 Accepted holding a live ThpHostArena, rank 1 Declined):
        //    coordinator MUST send `discard_prepopulated=true` release to rank 0 and unmap
        //    its arena BEFORE failing closed!
        let fabric = MockControlFabric::new();
        let prepop0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )?;
        let thp_before = unregistered_thp_bytes();
        assert!(thp_before >= rank_bytes as u64);

        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7100,
            fabric.responder_driver(0, false),
            Some(prepop0),
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            7101,
            fabric.responder_driver(1, false),
            None,
        )));
        assert!(s0.host.has_prepopulated_engram());
        assert!(!s1.host.has_prepopulated_engram());

        let control_peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7100,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 7101,
            },
        ];
        let mut mixed = [idle_report(0), idle_report(1)];
        mixed[0].remote_engram = RemoteEngramAdmissionOutcome::Accepted;
        mixed[1].remote_engram = RemoteEngramAdmissionOutcome::Declined {
            reason: "post-pass anomaly".into(),
        };
        let mut discarded_ranks = Vec::new();
        let err = reconcile_engram_admission_outcomes(
            &mixed,
            col_map.clone(),
            false,
            None,
            |accepted_ranks, reason| {
                discarded_ranks.extend_from_slice(accepted_ranks);
                let targets: Vec<SparkControlPeer> = accepted_ranks
                    .iter()
                    .map(|&r| control_peers[r])
                    .collect();
                release_remote_arena_peers_with_deadline(
                    &targets,
                    RemoteArenaOwner::Engram,
                    reason,
                    true,
                    Duration::from_secs(5),
                )
                .map_err(anyhow::Error::from)
            },
        )
        .err()
        .expect("mixed SparkNestPush Remote Engram admission outcome must fail closed");
        let msg = format!("{err:#}");
        assert!(msg.contains("mixed Spark Remote Engram push admission outcomes"), "{msg}");
        assert_eq!(discarded_ranks, vec![0]);
        assert!(
            !s0.host.has_prepopulated_engram(),
            "rank 0 prepopulated THP arena must be unmapped before returning mixed-outcome Err"
        );
        assert_eq!(
            unregistered_thp_bytes(),
            thp_before - rank_bytes as u64,
            "full THP bytes from rank 0 must be unmapped"
        );
        drop(s0);
        drop(s1);

        // 3. Mixed outcome on SparkLocalMount (rank 0 Accepted, rank 1 THP Declined):
        //    discards rank 0's prepopulated THP arena cleanly AND settles to `Declined` (so
        //    `ENGRAM_PLACEMENT=auto` falls back cleanly with 0 B leaked on Sparks).
        let prepop0_local = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )?;
        let thp_local_before = unregistered_thp_bytes();
        let l0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7150,
            fabric.responder_driver(0, false),
            Some(prepop0_local),
        )));
        let local_peer0 = SparkControlPeer {
            rank: 0,
            addr: l0.addr,
            worker_session_id: 7150,
        };
        let mut local_discarded = Vec::new();
        let settled_local = reconcile_engram_admission_outcomes(
            &mixed,
            col_map,
            true,
            None,
            |accepted_ranks, reason| {
                local_discarded.extend_from_slice(accepted_ranks);
                release_remote_arena_peers_with_deadline(
                    &[local_peer0],
                    RemoteArenaOwner::Engram,
                    reason,
                    true,
                    Duration::from_secs(5),
                )
                .map_err(anyhow::Error::from)
            },
        )?;
        match settled_local {
            CompletedEngramAdmission::Declined { reason } => {
                assert!(reason.contains("rank 1") && reason.contains("post-pass anomaly"), "{reason}");
            }
            _ => anyhow::bail!("expected SparkLocalMount mixed THP decline to settle to Declined"),
        }
        assert_eq!(local_discarded, vec![0]);
        assert!(!l0.host.has_prepopulated_engram());
        assert_eq!(unregistered_thp_bytes(), thp_local_before - rank_bytes as u64);
        drop(l0);
        Ok(())
    }

    /// Review #1729 Important #1: `wait_with_engram_admission` MUST NOT short-circuit on
    /// `self.plan.reconcile(&reports)`, a push-driver `Err`, or a partial `pending.wait()`
    /// failure without first sending `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }`
    /// to every rank that reported `RemoteEngramAdmissionOutcome::Accepted`.
    #[test]
    fn wait_with_engram_admission_discards_accepted_ranks_on_reconcile_and_driver_errors() -> Result<()> {
        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaOwner, ENGRAM_FP8_ROW_BYTES,
        };
        use cuteafd_core::RemoteEngramAdmissionOutcome;
        use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpHostArena};
        use cuteafd_transport::remote_arena::control::test_fabric::{
            MockControlFabric, SyntheticThpSystem,
        };
        use cuteafd_transport::remote_arena::{
            peek_is_remote_arena_control, SparkRemoteArenaHost,
        };
        use cuteafd_transport::worker_selection::{
            receive_worker_selection, reject_worker_selection, start_model_admission,
            InstalledModelAdmission,
        };
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        struct TestSparkPeer {
            addr: SocketAddr,
            host: Arc<SparkRemoteArenaHost<cuteafd_transport::remote_arena::control::test_fabric::MockResponderDriver>>,
            stop: Arc<AtomicBool>,
            thread: Option<std::thread::JoinHandle<()>>,
        }
        impl TestSparkPeer {
            fn spawn_accepting(
                rank: usize,
                session_id: u64,
                host: Arc<SparkRemoteArenaHost<cuteafd_transport::remote_arena::control::test_fabric::MockResponderDriver>>,
                report: ModelAdmissionResponse,
            ) -> Result<Self> {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                let addr = listener.local_addr()?;
                let stop = Arc::new(AtomicBool::new(false));
                let stop_bg = Arc::clone(&stop);
                let host_bg = Arc::clone(&host);
                let thread = std::thread::spawn(move || {
                    let Ok((mut stream, _)) = listener.accept() else { return };
                    let selection = receive_worker_selection(&stream, rank, Duration::from_secs(10))
                        .expect("test peer receive_worker_selection");
                    let installed = InstalledModelAdmission::new(rank, selection, Some(report))
                        .and_then(|i| i.with_session_id(session_id))
                        .expect("test peer InstalledModelAdmission::new");
                    let _ = installed.acknowledge(&mut stream);
                    drop(stream);
                    let _ = listener.set_nonblocking(true);
                    while !stop_bg.load(Ordering::Acquire) {
                        match listener.accept() {
                            Ok((mut s, _)) => {
                                let _ = s.set_nonblocking(false);
                                match peek_is_remote_arena_control(&s) {
                                    Ok(true) => {
                                        let _ = host_bg.serve_stream(s);
                                    }
                                    Ok(false) => {
                                        if let Ok(sel) = receive_worker_selection(&s, rank, Duration::from_secs(5)) {
                                            if &sel == installed.selection() {
                                                let _ = installed.acknowledge(&mut s);
                                            }
                                        }
                                    }
                                    Err(_) => {}
                                }
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            Err(_) => break,
                        }
                    }
                });
                Ok(Self { addr, host, stop, thread: Some(thread) })
            }

            fn spawn_rejecting(rank: usize, reason: &'static str) -> Result<(SocketAddr, std::thread::JoinHandle<()>)> {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                let addr = listener.local_addr()?;
                let thread = std::thread::spawn(move || {
                    let Ok((mut stream, _)) = listener.accept() else { return };
                    let Ok(_) = receive_worker_selection(&stream, rank, Duration::from_secs(10)) else { return };
                    let _ = reject_worker_selection(&mut stream, &anyhow::anyhow!("{reason}"));
                });
                Ok((addr, thread))
            }
        }
        impl Drop for TestSparkPeer {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                if let Some(t) = self.thread.take() {
                    let _ = t.join();
                }
            }
        }

        let cols: [&[u64]; 2] = [&[16, 16], &[16, 16]];
        let col_map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
        let rank_bytes = col_map.per_rank_arena_bytes();
        let thp_before = unregistered_thp_bytes();

        // --- Subcase 1: `self.plan.reconcile(&reports)` fails when both ranks reported `Accepted` ---
        {
            let fabric = MockControlFabric::new();
            let prepop0 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            let prepop1 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            assert_eq!(unregistered_thp_bytes(), thp_before + 2 * rank_bytes as u64);

            let mut r0 = idle_report(0);
            r0.remote_engram = RemoteEngramAdmissionOutcome::Accepted;
            let mut r1 = idle_report(1);
            r1.remote_engram = RemoteEngramAdmissionOutcome::Accepted;
            // Mismatch `resident_bytes` against `idle_plan()` (expects 0) to fail `reconcile(&reports)`.
            r1.resident_bytes = 4096;

            let p0 = TestSparkPeer::spawn_accepting(
                0,
                7200,
                Arc::new(SparkRemoteArenaHost::new(0, 7200, fabric.responder_driver(0, false), Some(prepop0))),
                r0,
            )?;
            let p1 = TestSparkPeer::spawn_accepting(
                1,
                7201,
                Arc::new(SparkRemoteArenaHost::new(1, 7201, fabric.responder_driver(1, false), Some(prepop1))),
                r1,
            )?;
            let peers = vec![p0.addr, p1.addr];
            let mut plan = idle_plan()?;
            plan.selection = plan.selection.with_remote_engram(RemoteEngramSelection {
                row_bytes: ENGRAM_FP8_ROW_BYTES as u32,
                push_host_arena: true,
            })?;
            plan.engram_prepopulated_map = Some(col_map.clone());
            let timeout = Duration::from_secs(10);
            let pending = start_model_admission(&peers, &plan.selection, timeout)?;
            let admission = PendingSparkAdmission {
                plan,
                peers,
                pending: AdmissionWait::Mount(pending),
                timeout,
            };

            let err = admission
                .wait_with_engram_admission()
                .err()
                .expect("reconcile mismatch must fail wait_with_engram_admission");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("Spark rank 1") && msg.contains("resident"),
                "expected reconcile resident_bytes error, got: {msg}"
            );
            assert!(!p0.host.has_prepopulated_engram(), "rank 0 prepopulated Engram arena must be discarded on reconcile error");
            assert!(!p1.host.has_prepopulated_engram(), "rank 1 prepopulated Engram arena must be discarded on reconcile error");
            assert_eq!(unregistered_thp_bytes(), thp_before, "all prepopulated THP bytes must be unmapped on reconcile error");
            drop(p0);
            drop(p1);
        }

        // --- Subcase 2: Push-driver error (`drive_engram_push` returns `Err`) when ranks reported `Accepted` ---
        {
            let fabric = MockControlFabric::new();
            let prepop0 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            let prepop1 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            assert_eq!(unregistered_thp_bytes(), thp_before + 2 * rank_bytes as u64);

            let mut r0 = idle_report(0);
            r0.remote_engram = RemoteEngramAdmissionOutcome::Accepted;
            let mut r1 = idle_report(1);
            r1.remote_engram = RemoteEngramAdmissionOutcome::Accepted;

            let p0 = TestSparkPeer::spawn_accepting(
                0,
                7210,
                Arc::new(SparkRemoteArenaHost::new(0, 7210, fabric.responder_driver(0, false), Some(prepop0))),
                r0,
            )?;
            let p1 = TestSparkPeer::spawn_accepting(
                1,
                7211,
                Arc::new(SparkRemoteArenaHost::new(1, 7211, fabric.responder_driver(1, false), Some(prepop1))),
                r1,
            )?;
            let peers = vec![p0.addr, p1.addr];
            let mut plan = idle_plan()?;
            plan.selection = plan.selection.with_remote_engram(RemoteEngramSelection {
                row_bytes: ENGRAM_FP8_ROW_BYTES as u32,
                push_host_arena: true,
            })?;
            plan.engram_prepopulated_map = Some(col_map.clone());
            let timeout = Duration::from_secs(10);
            let pending = start_model_admission(&peers, &plan.selection, timeout)?;
            let cancel = pending.cancellation_handle();
            let driver = PushAdmissionDriver {
                cancel,
                thread: Some(std::thread::spawn(move || {
                    finish_engram_push_and_wait(pending, |_| {
                        anyhow::bail!("simulated SparkNest Engram push-driver transport error")
                    })
                })),
            };
            let admission = PendingSparkAdmission {
                plan,
                peers,
                pending: AdmissionWait::Push(driver),
                timeout,
            };

            let err = admission
                .wait_with_engram_admission()
                .err()
                .expect("push-driver error must fail wait_with_engram_admission");
            let msg = format!("{err:#}");
            assert!(msg.contains("simulated SparkNest Engram push-driver transport error"), "{msg}");
            assert!(!p0.host.has_prepopulated_engram(), "rank 0 prepopulated Engram arena must be discarded on push-driver error");
            assert!(!p1.host.has_prepopulated_engram(), "rank 1 prepopulated Engram arena must be discarded on push-driver error");
            assert_eq!(unregistered_thp_bytes(), thp_before, "all prepopulated THP bytes must be unmapped on push-driver error");
            drop(p0);
            drop(p1);
        }

        // --- Subcase 3: Partial `pending.wait()` failure (rank 0 `Accepted`, rank 1 rejects) ---
        {
            let fabric = MockControlFabric::new();
            let prepop0 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            assert_eq!(unregistered_thp_bytes(), thp_before + rank_bytes as u64);

            let mut r0 = idle_report(0);
            r0.remote_engram = RemoteEngramAdmissionOutcome::Accepted;
            let p0 = TestSparkPeer::spawn_accepting(
                0,
                7220,
                Arc::new(SparkRemoteArenaHost::new(0, 7220, fabric.responder_driver(0, false), Some(prepop0))),
                r0,
            )?;
            let (addr1, t1) = TestSparkPeer::spawn_rejecting(1, "simulated rank 1 post-push refusal")?;
            let peers = vec![p0.addr, addr1];
            let mut plan = idle_plan()?;
            plan.selection = plan.selection.with_remote_engram(RemoteEngramSelection {
                row_bytes: ENGRAM_FP8_ROW_BYTES as u32,
                push_host_arena: true,
            })?;
            plan.engram_prepopulated_map = Some(col_map);
            let timeout = Duration::from_secs(10);
            let pending = start_model_admission(&peers, &plan.selection, timeout)?;
            let cancel = pending.cancellation_handle();
            let driver = PushAdmissionDriver {
                cancel,
                thread: Some(std::thread::spawn(move || finish_plain_admission_wait(pending, true))),
            };
            let admission = PendingSparkAdmission {
                plan,
                peers,
                pending: AdmissionWait::Push(driver),
                timeout,
            };

            let err = admission
                .wait_with_engram_admission()
                .err()
                .expect("partial wait failure must fail wait_with_engram_admission");
            let msg = format!("{err:#}");
            assert!(msg.contains("simulated rank 1 post-push refusal"), "{msg}");
            assert!(
                !p0.host.has_prepopulated_engram(),
                "rank 0 prepopulated Engram arena must be discarded when sibling rank 1 fails pending.wait()"
            );
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "rank 0 prepopulated THP bytes must be unmapped on partial pending.wait() failure"
            );
            let _ = t1.join();
            drop(p0);
        }

        Ok(())
    }

    /// Review #1734 Important #4: `discard_accepted_engram_ranks` must NOT short-circuit when one
    /// accepted rank lacks a peer address or sealed `worker_session_id`; every resolvable rank's
    /// prepopulated THP arena MUST still be unmapped (`0` retained bytes) while still returning an
    /// `Err` naming the unresolved rank (and preserving both errors if release also fails).
    #[test]
    fn discard_accepted_engram_ranks_releases_resolvable_ranks_when_sibling_unresolved() -> Result<()> {
        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaOwner, ENGRAM_FP8_ROW_BYTES,
        };
        use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpHostArena};
        use cuteafd_transport::remote_arena::control::test_fabric::{
            LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem,
        };
        use cuteafd_transport::remote_arena::SparkRemoteArenaHost;
        use std::sync::Arc;

        let cols: [&[u64]; 2] = [&[16, 16], &[16, 16]];
        let col_map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
        let rank_bytes = col_map.per_rank_arena_bytes();
        let plan = idle_plan()?;
        assert!(plan.selection.expected_worker_sessions().is_none());
        let thp_before = unregistered_thp_bytes();

        // 1. Rank 0 resolvable, rank 1 missing peer address.
        {
            let fabric = MockControlFabric::new();
            let prepop0 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            assert_eq!(unregistered_thp_bytes(), thp_before + rank_bytes as u64);

            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                7300,
                fabric.responder_driver(0, false),
                Some(prepop0),
            )));
            assert!(s0.host.has_prepopulated_engram());

            let err = discard_accepted_engram_ranks(
                &[s0.addr],
                &plan.selection,
                &[
                    EngramCleanupCandidate {
                        rank: 0,
                        worker_session_id: Some(7300),
                    },
                    EngramCleanupCandidate {
                        rank: 1,
                        worker_session_id: None,
                    },
                ],
                "test missing peer address for rank 1",
            )
            .expect_err("missing peer address for rank 1 must still return Err");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("rank 1") && msg.contains("missing peer address"),
                "expected missing peer address error naming rank 1, got: {msg}"
            );
            assert!(
                !s0.host.has_prepopulated_engram(),
                "rank 0 prepopulated Engram arena must still be unmapped when rank 1 has no peer address"
            );
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "rank 0 THP bytes must be fully unmapped (0 retained bytes)"
            );
            drop(s0);
        }

        // 2. Rank 0 resolvable, rank 1 has peer address but lacks a sealed worker_session_id.
        {
            let fabric = MockControlFabric::new();
            let prepop0 = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            assert_eq!(unregistered_thp_bytes(), thp_before + rank_bytes as u64);

            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                7301,
                fabric.responder_driver(0, false),
                Some(prepop0),
            )));
            let unsealed_rank1 = std::net::TcpListener::bind("127.0.0.1:0")?;
            let unsealed_addr1 = unsealed_rank1.local_addr()?;

            let err = discard_accepted_engram_ranks(
                &[s0.addr, unsealed_addr1],
                &plan.selection,
                &[
                    EngramCleanupCandidate {
                        rank: 0,
                        worker_session_id: Some(7301),
                    },
                    EngramCleanupCandidate {
                        rank: 1,
                        worker_session_id: None,
                    },
                ],
                "test missing sealed worker_session_id for rank 1",
            )
            .expect_err("missing sealed worker_session_id for rank 1 must still return Err");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("rank 1") && msg.contains("missing sealed worker_session_id"),
                "expected missing session_id error naming rank 1, got: {msg}"
            );
            assert!(
                !s0.host.has_prepopulated_engram(),
                "rank 0 prepopulated Engram arena must still be unmapped when rank 1 lacks worker_session_id"
            );
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "rank 0 THP bytes must be fully unmapped (0 retained bytes)"
            );
            drop(unsealed_rank1);
            drop(s0);
        }

        // 3. Both release error (wrong session_id on rank 0) AND unresolved rank 1 are preserved.
        {
            let fabric = MockControlFabric::new();
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                7302,
                fabric.responder_driver(0, false),
                None,
            )));
            let err = discard_accepted_engram_ranks(
                &[s0.addr],
                &plan.selection,
                &[
                    EngramCleanupCandidate {
                        rank: 0,
                        worker_session_id: Some(9999),
                    },
                    EngramCleanupCandidate {
                        rank: 1,
                        worker_session_id: None,
                    },
                ],
                "test combined release and unresolved error",
            )
            .expect_err("combined release + unresolved failure must return Err");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("rank 1") && msg.contains("missing peer address"),
                "expected unresolved rank 1 context preserved, got: {msg}"
            );
            assert!(
                msg.contains("session") || msg.contains("7302") || msg.contains("9999"),
                "expected rank 0 release error preserved alongside unresolved rank 1, got: {msg}"
            );
            drop(s0);
        }

        Ok(())
    }

    /// Write a sparse, header-valid FITQ 2.0 snapshot with exact real-geometry routed layers
    /// (zero payload disk I/O via `File::set_len`) so `plan_routed_layer_staging` and
    /// `SparkAdmission::plan_fitq2` exercise genuine production shapes in milliseconds.
    fn write_sparse_fitq2_routed_snapshot(
        dir: &Path,
        geometry: ExpertGeometry,
        layer_ids: &[usize],
        prefix_fn: impl Fn(usize) -> String,
        codes: (&str, &str),
        a8_block_size: Option<Option<u64>>,
    ) -> Result<()> {
        use std::io::Write;
        let hidden = geometry.hidden as usize;
        let inter = geometry.intermediate as usize;
        let experts = geometry.experts as usize;
        let gated = geometry.activation.is_gated();
        let code_meta = |c: &str| -> (usize, u32) {
            match c {
                "fq2" => (16, 0x3e004030),
                "fq2p5" => (20, 0x3e05617a),
                "fq3" => (24, 0x3e18a01c),
                "fq3p5" => (28, 0x3e14f4b8),
                "fq4" => (32, 0x3df62acf),
                "fq6" => (48, 0x3d116618),
                other => panic!("unsupported test FITQ code {other}"),
            }
        };

        let mut st_header = serde_json::Map::new();
        let mut weight_map = serde_json::Map::new();
        let mut manifest_tensors = serde_json::Map::new();
        let mut cursor = 0u64;
        let mut pad_idx = 0usize;
        let shard_name = "model.safetensors";

        let mut push_part = |key: String, dtype: &str, shape: Vec<usize>, align: bool| {
            let elem: u64 = match dtype {
                "U8" => 1,
                "U32" | "F32" => 4,
                other => panic!("unexpected dtype {other}"),
            };
            let len = shape.iter().fold(elem, |acc, &d| acc * d as u64);
            if (align || len >= 256) && cursor % 256 != 0 {
                let pad = 256 - (cursor % 256);
                let pk = format!("__fitq_pad_{pad_idx}");
                pad_idx += 1;
                st_header.insert(
                    pk,
                    serde_json::json!({
                        "dtype": "U8",
                        "shape": [pad],
                        "data_offsets": [cursor, cursor + pad],
                    }),
                );
                cursor += pad;
            }
            let start = cursor;
            let end = start + len;
            cursor = end;
            st_header.insert(
                key.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            weight_map.insert(key, serde_json::json!(shard_name));
        };

        for &layer in layer_ids {
            let prefix = prefix_fn(layer);
            let sign_in_name = format!("L{layer}.in");
            let sign_bits_key = format!("p_s_{layer}_in");
            push_part(sign_bits_key.clone(), "U32", vec![hidden / 32], false);
            manifest_tensors.insert(
                sign_in_name.clone(),
                serde_json::json!({
                    "kind": "signs",
                    "block": 128,
                    "n": hidden,
                    "shape": [hidden],
                    "layer": layer as i64,
                    "role": "in_signs",
                    "shard": 0,
                    "parts": { "bits": sign_bits_key },
                }),
            );
            let down_sign_name = format!("L{layer}.down.in");
            let down_bits_key = format!("p_s_{layer}_down");
            push_part(down_bits_key.clone(), "U32", vec![inter / 32], false);
            manifest_tensors.insert(
                down_sign_name.clone(),
                serde_json::json!({
                    "kind": "signs",
                    "block": 128,
                    "n": inter,
                    "shape": [inter],
                    "layer": layer as i64,
                    "role": "down_in_signs",
                    "shard": 0,
                    "parts": { "bits": down_bits_key },
                }),
            );

            for e in 0..experts {
                let c = if e % 2 == 0 { codes.0 } else { codes.1 };
                let (words, unit_bits) = code_meta(c);
                let mut projs: Vec<(&str, [usize; 2], &str)> = Vec::new();
                if gated {
                    projs.push(("gate_proj", [inter, hidden], sign_in_name.as_str()));
                }
                projs.push(("up_proj", [inter, hidden], sign_in_name.as_str()));
                projs.push(("down_proj", [hidden, inter], down_sign_name.as_str()));
                for (leaf, [n, k], sin) in projs {
                    let rec_name = format!("{prefix}.experts.{e}.{leaf}.weight");
                    let sk = format!("p_{layer}_{e}_{leaf}_st");
                    let rk = format!("p_{layer}_{e}_{leaf}_sr");
                    let ok = format!("p_{layer}_{e}_{leaf}_os");
                    push_part(sk.clone(), "U32", vec![k / 16, n / 16, words], true);
                    push_part(rk.clone(), "F32", vec![n], true);
                    push_part(ok.clone(), "U32", vec![n / 32], false);
                    let entry = serde_json::json!({
                        "kind": "packed",
                        "code": c,
                        "shape": [n, k],
                        "layer": layer as i64,
                        "role": leaf,
                        "shard": 0,
                        "rot_in": 128,
                        "rot_out": 128,
                        "sign_in": sin,
                        "tile_order": "input_major",
                        "effort": "default",
                        "unit": f32::from_bits(unit_bits) as f64,
                        "parts": { "streams": sk, "s_row": rk, "out_signs": ok },
                    });
                    manifest_tensors.insert(rec_name, entry);
                }
            }
        }

        // Write safetensors header with 256B-aligned data_offset and 16KiB-aligned sparse file length.
        st_header.insert(
            "__metadata__".into(),
            serde_json::json!({
                "format": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            }),
        );
        // Reserve final shard pad key after computing data_offset.
        let base_header = serde_json::to_vec(&st_header)?;
        // Account for up to 128 extra bytes for optional `__fitq_shard_pad`.
        let est_data_offset = ((8 + base_header.len() + 128) as u64).next_multiple_of(256);
        let total_bytes = (est_data_offset + cursor).next_multiple_of(16384);
        let final_pad = total_bytes - est_data_offset - cursor;
        if final_pad > 0 {
            st_header.insert(
                "__fitq_shard_pad".into(),
                serde_json::json!({
                    "dtype": "U8",
                    "shape": [final_pad],
                    "data_offsets": [cursor, cursor + final_pad],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&st_header)?;
        let header_pad = (est_data_offset as usize)
            .checked_sub(8 + header_bytes.len())
            .context("sparse header pad underflow")?;
        header_bytes.resize(header_bytes.len() + header_pad, b' ');
        let mut file = std::fs::File::create(dir.join(shard_name))?;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        file.write_all(&header_bytes)?;
        file.set_len(total_bytes)?;

        let mut meta = serde_json::json!({
            "snapshot": "test-fitq2",
            "partial": null,
            "trim": null,
            "names": {
                "embedding": "model.embed_tokens",
                "experts": "experts",
                "head": "lm_head",
                "layers": "layers",
            },
            "weights_sha256": "0".repeat(64),
            "shards": [{ "file": shard_name, "bytes": total_bytes, "data_offset": est_data_offset }],
        });
        if let Some(blk) = a8_block_size {
            meta["a8_block_size"] = match blk {
                Some(n) => serde_json::json!(n),
                None => serde_json::Value::Null,
            };
        }
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec(&serde_json::json!({
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": meta,
                "tensors": manifest_tensors,
            }))?,
        )?;
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map }))?,
        )?;
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "num_hidden_layers": geometry.layers,
                "quantization_config": {
                    "quant_method": "fitq",
                    "version": "2.0",
                    "tile_order": "input_major",
                    "manifest": "fitq_manifest.json",
                }
            }))?,
        )?;
        Ok(())
    }

    use super::fitq2_fixture::write_spark_fitq2_package;

    /// Hand-computed 256B-aligned rank-wide arena bytes for `num_layers` identical even/odd
    /// two-tier FITQ 2.0 layers (completely independent of `rank_arena_layout` / `Fitq2RankPlan`).
    fn hand_computed_fitq2_rank_arena_bytes(
        geometry: ExpertGeometry,
        routed_tp: usize,
        ep_groups: usize,
        bits: [usize; 2],
        num_layers: usize,
    ) -> u64 {
        use cuteafd_loader_io::formats::{
            exl3_storage::fitq_srow_header_bytes,
            fitq2::fitq2_marker_tile_bytes,
        };
        let hidden = geometry.hidden as u64;
        let width = (geometry.intermediate as usize / routed_tp) as u64;
        let experts = (geometry.experts as usize / ep_groups) as u64;
        assert_eq!(experts % 2, 0);
        let n0 = experts / 2;
        let n1 = experts / 2;
        let gated = geometry.activation.is_gated();
        let kinds = if gated { 3u64 } else { 2u64 };
        let fc1_mult = if gated { 2u64 } else { 1u64 };
        let t0 = fitq2_marker_tile_bytes(bits[0] as u32).unwrap() as u64;
        let t1 = fitq2_marker_tile_bytes(bits[1] as u32).unwrap() as u64;
        let hdr0 = fitq_srow_header_bytes(bits[0]) as u64;
        let hdr1 = fitq_srow_header_bytes(bits[1]) as u64;
        let one0 = (hidden / 16) * (width / 16) * t0;
        let one1 = (hidden / 16) * (width / 16) * t1;
        let stride = experts * 2;
        let mut layer_regions = vec![
            (fc1_mult * n0 * one0).max(16),
            (n0 * one0).max(16),
            (fc1_mult * n1 * one1).max(16),
            (n1 * one1).max(16),
        ];
        if gated {
            layer_regions.push(stride * hidden * 2); // gate_suh
        }
        layer_regions.extend([
            stride * hidden * 2,                  // up_suh
            stride * hidden * 2,                  // down_svh
            stride * width * kinds * 2,           // intermediate_rotations
            3 * stride * 4,                       // descriptor_map
            experts * 4,                          // global_to_combined
            4,                                    // dummy_scales
            experts * 4,                          // unit_scales
            hdr0 + fc1_mult * n0 * width * 4,     // tier0_w13_srow
            hdr0 + n0 * hidden * 4,               // tier0_w2_srow
            hdr1 + fc1_mult * n1 * width * 4,     // tier1_w13_srow
            hdr1 + n1 * hidden * 4,               // tier1_w2_srow
        ]);
        let mut offset = 0u64;
        for _ in 0..num_layers {
            for &len in &layer_regions {
                offset = (offset + 255) & !255;
                offset += len;
            }
        }
        offset
    }

    /// Hand-computed Spark execution workspace `(device_bytes, pinned_bytes)` for the synthetic
    /// BF16-output manifests written by `write_spark_fitq2_package` (independent of `plan_fitq2`).
    fn hand_computed_spark_workspace_bytes(
        geometry: ExpertGeometry,
        model: &ModelAdmission,
        ingress: SparkIngress,
    ) -> Result<(u64, u64)> {
        let row_policy = crate::shared::experts::exl3::execution::Exl3RowPolicy::for_geometry(geometry);
        let hidden = u64::from(geometry.hidden);
        let topk = u64::from(geometry.topk);
        let fp8_wire = ingress == SparkIngress::Fp8K32;
        let input_row = if fp8_wire { hidden * 33 / 32 } else { hidden * 2 };
        let mut device = 0u64;
        let mut pinned = 0u64;
        for extent in model.executions.owners() {
            let caps = row_policy.capacities(extent.capacity as usize)?;
            let max_cap = u64::from(*caps.last().unwrap());
            let private_per_cap = 1024u64 + 4096u64; // workspace (zero_on_create) + trellis_lut
            let shared_fc2 = max_cap * topk * hidden * 2;
            let shared_out = max_cap * hidden * 2;
            let shared_wire = if fp8_wire { max_cap * hidden * 2 } else { 0 };
            let scratch = (caps.len() as u64) * private_per_cap + shared_fc2 + shared_out + shared_wire;
            let io = u64::from(extent.capacity) * (input_row + topk * 8);
            device += scratch + io;
            pinned += u64::from(extent.staging_rows) * topk * 8 * u64::from(extent.buffered_units);
        }
        Ok((device, pinned))
    }

    #[test]
    fn plan_fitq2_admits_qwen4_nemochonk_glmf_exact_accounting_and_fails_closed() -> Result<()> {
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q4K6};
        use cuteafd_loader_placement::{
            formats::fitq2::{ExpertTileOrder, plan_routed_layer_staging},
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_prefill::Policy,
            },
        };

        let make_model = |ingress: SparkIngress, capacity: u32| -> Result<ModelAdmission> {
            let executions = cuteafd_core::SparkExecutions::admit(
                &[16],
                capacity,
                capacity,
                1,
                &cuteafd_core::EXL3_CAPACITIES,
            )?;
            ModelAdmission::new(
                vec![SparkEndpoint {
                    ring_depth: None,
                    capacity,
                    ingress,
                    partial_reply_bytes: None,
                }],
                SparkRings {
                    max_frame_bytes: 64 << 20,
                    depth: 2,
                    slot_bytes: 2 << 20,
                    alignment: 4096,
                },
                executions,
            )
        };

        // 1. Qwen4 MoE (gated fq4+fq6, BF16 ingress, TP2, both InputMajor and N64Major) +
        //    NemoChonk Flash (ungated clamped_relu2 fq2p5+fq3p5, BF16 ingress, TP2) +
        //    GLM Flash (gated fq2+fq3, FP8-K32 ingress, TP2).
        for (geom, layers, codes, bits, ingress, order, prefix_kind) in [
            (
                ExpertGeometry::QWEN4_MOE,
                vec![2usize, 5usize],
                ("fq4", "fq6"),
                [4, FITQ_Q4K6],
                SparkIngress::Bf16,
                ExpertTileOrder::InputMajor,
                "mlp",
            ),
            (
                ExpertGeometry::QWEN4_MOE,
                vec![3usize],
                ("fq4", "fq6"),
                [4, FITQ_Q4K6],
                SparkIngress::Bf16,
                ExpertTileOrder::N64Major,
                "mlp",
            ),
            (
                ExpertGeometry::NEMOCHONK_FLASH,
                vec![1usize, 4usize],
                ("fq2p5", "fq3p5"),
                [FITQ_Q3K2P5, FITQ_Q2K3P5],
                SparkIngress::Bf16,
                ExpertTileOrder::InputMajor,
                "layers",
            ),
            (
                ExpertGeometry::GLM5_FLASH,
                vec![1usize],
                ("fq2", "fq3"),
                [FITQ_FQ2, FITQ_FQ3],
                SparkIngress::Fp8K32,
                ExpertTileOrder::InputMajor,
                "mlp",
            ),
        ] {
            let snap = tempfile::tempdir()?;
            write_sparse_fitq2_routed_snapshot(
                snap.path(),
                geom,
                &layers,
                |l| {
                    if prefix_kind == "layers" {
                        format!("layers.{l}")
                    } else {
                        format!("model.layers.{l}.mlp")
                    }
                },
                codes,
                Some(Some(128)),
            )?;
            let view = CheckpointView::select(snap.path(), CoreView::Original)?;
            let world = 2usize;
            let cap = 256u32;
            let model = make_model(ingress, cap)?;
            let working = SparkWorkingSet {
                rtx_layers: vec![],
                spark_layers: layers.clone(),
                spark_ranks: world,
                prefill_lanes: 1,
            };
            let caps = crate::shared::experts::exl3::execution::Exl3RowPolicy::for_geometry(geom)
                .capacities(cap as usize)?;

            let mut rank_pkgs = Vec::new();
            let mut rank_staged = Vec::new();
            for rank in 0..world {
                let pkg = tempfile::tempdir()?;
                write_spark_fitq2_package(
                    pkg.path(),
                    geom,
                    world,
                    1,
                    bits,
                    order,
                    &caps,
                    "bf16",
                    None,
                    None,
                )?;
                let mut staged = Vec::new();
                for &l in &layers {
                    let prefix = if prefix_kind == "layers" {
                        format!("layers.{l}")
                    } else {
                        format!("model.layers.{l}.mlp")
                    };
                    // BLOCKER 1: Spark plans MUST be generated with spark = true!
                    staged.push(plan_routed_layer_staging(
                        &view, &prefix, world, rank, true, false, order,
                    )?);
                }
                rank_pkgs.push(pkg);
                rank_staged.push(staged);
            }

            let inputs: Vec<Fitq2SparkRankInput<'_>> = (0..world)
                .map(|r| Fitq2SparkRankInput {
                    plans: &rank_staged[r],
                    package: rank_pkgs[r].path(),
                    device_budget: 64 << 30,
                })
                .collect();

            let admission = SparkAdmission::plan_fitq2(
                &view,
                geom,
                &working,
                world,
                model.clone(),
                Policy::Exact,
                &inputs,
            )?;
            assert!(!admission.pushes());
            assert_eq!(admission.selection.fitq_prefill(), Some(Policy::Exact));
            assert_eq!(admission.assignments.len(), world);
            let owners = admission
                .execution_owners()
                .context("plan_fitq2 must record priced SM121 workspace owners")?;
            assert_eq!(owners.len(), world);

            // IMPORTANT 6: Independent non-circular assertions against hand-computed resident bytes,
            // loader's own `plan.arena_bytes`, hand-computed workspace extents, and hand-built slices!
            let hand_resident =
                hand_computed_fitq2_rank_arena_bytes(geom, world, 1, bits, layers.len());
            let (hand_ws_dev, hand_ws_pin) =
                hand_computed_spark_workspace_bytes(geom, &model, ingress)?;
            let width = geom.intermediate as u32 / world as u32;
            let half_e = geom.experts / 2;
            let expected_counts = if geom.activation.is_gated() {
                vec![[half_e, half_e, half_e], [half_e, half_e, half_e]]
            } else {
                vec![[0, half_e, half_e], [0, half_e, half_e]]
            };

            let mut reports = Vec::with_capacity(world);
            for rank in 0..world {
                if layers.len() == 1 {
                    assert_eq!(
                        hand_resident, rank_staged[rank][0].arena_bytes,
                        "hand formula must match loader's single-layer plan.arena_bytes"
                    );
                }
                assert_eq!(admission.assignments[rank].resident_bytes, hand_resident);
                assert_eq!(owners[rank].device_bytes, hand_ws_dev);
                assert_eq!(owners[rank].pinned_bytes, hand_ws_pin);

                let expected_io =
                    working.rank_endpoints_io(rank, geom, &model.endpoints, model.rings)?;
                let expected_slices: Vec<cuteafd_core::RoutedSparkSlice> = layers
                    .iter()
                    .map(|&l| {
                        cuteafd_core::SparkSlice {
                            unit_map: None,
                            layer: l as u32,
                            first: rank as u32 * width,
                            width,
                            stored_width: width,
                            tiers: vec![bits[0] as u32, bits[1] as u32],
                            projection_counts: expected_counts.clone(),
                        }
                        .into()
                    })
                    .collect();

                let mut report = idle_report(rank as u32);
                report.resident_bytes = hand_resident;
                report.slices = expected_slices;
                report.runtime.workspace_bytes = hand_ws_dev;
                report.runtime.pinned_workspace_bytes = hand_ws_pin;
                report.mapped_ring_bytes = expected_io.mapped_rings;
                report.host_exchange_bytes = expected_io.host_exchange;
                report.row_indices_bytes = expected_io.row_indices;
                reports.push(report);
            }
            admission.reconcile(&reports)?;

            // Tampering with workspace, resident bytes, or slices fails reconciliation cleanly.
            let mut bad_ws = reports.clone();
            bad_ws[0].runtime.workspace_bytes += 4096;
            assert!(admission.reconcile(&bad_ws).is_err());
            let mut bad_res = reports.clone();
            bad_res[0].resident_bytes += 256;
            assert!(admission.reconcile(&bad_res).is_err());
            let mut bad_slice = reports.clone();
            bad_slice[0].slices[0].legacy_mut().unwrap().width += 128;
            assert!(admission.reconcile(&bad_slice).is_err());

            // IMPORTANT 3: For multi-layer cases, swapping layer 0 and layer 1 plans while
            // preserving `working.spark_layers` MUST fail closed!
            if layers.len() >= 2 {
                let mut swapped_r0 = rank_staged[0].clone();
                swapped_r0.swap(0, 1);
                let swapped_inputs = [
                    Fitq2SparkRankInput {
                        plans: &swapped_r0,
                        package: rank_pkgs[0].path(),
                        device_budget: 64 << 30,
                    },
                    Fitq2SparkRankInput {
                        plans: &rank_staged[1],
                        package: rank_pkgs[1].path(),
                        device_budget: 64 << 30,
                    },
                ];
                assert!(
                    SparkAdmission::plan_fitq2(
                        &view,
                        geom,
                        &working,
                        world,
                        model.clone(),
                        Policy::Exact,
                        &swapped_inputs,
                    )
                    .is_err(),
                    "SparkAdmission::plan_fitq2 must reject swapped layer plans fail-closed"
                );
            }

            // NIT 8: Exact budget boundary agrees 100% with shared `compute_spark_admission_budget`
            // (including `MemoryPolicy::spark_reserve` and NOT double-adding serving I/O into load_peak)!
            let expected_io =
                working.rank_endpoints_io(0, geom, &model.endpoints, model.rings)?;
            let max_transient = rank_staged[0]
                .iter()
                .map(|p| p.transient_expert_staging_bytes)
                .max()
                .unwrap();
            let ws_total = usize::try_from(hand_ws_dev + hand_ws_pin)?;
            let shared_peak = crate::shared::experts::service::compute_spark_admission_budget(
                geom,
                world,
                model.executions.compiled_capacity(),
                expected_io,
                usize::try_from(hand_resident)?,
                0,
                0,
                usize::try_from(max_transient)?,
                ws_total,
            )?;
            let io_total = usize::try_from(
                expected_io.mapped_rings
                    + expected_io.host_exchange
                    + expected_io.row_indices
                    + expected_io.endpoint_staging,
            )?;
            // Prove `load_peak` does NOT double-add serving I/O (`io_total` > 0).
            assert!(io_total > 0);
            assert_eq!(
                shared_peak.load_peak,
                usize::try_from(hand_resident)? + usize::try_from(max_transient)? + shared_peak.headroom
            );
            assert_eq!(
                shared_peak.serve_peak,
                usize::try_from(hand_resident)? + ws_total + io_total + shared_peak.headroom
            );

            let exact_budget = shared_peak.serve_peak.max(shared_peak.load_peak);
            let mut tight_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..world)
                .map(|r| Fitq2SparkRankInput {
                    plans: &rank_staged[r],
                    package: rank_pkgs[r].path(),
                    device_budget: exact_budget,
                })
                .collect();
            assert!(
                SparkAdmission::plan_fitq2(
                    &view,
                    geom,
                    &working,
                    world,
                    model.clone(),
                    Policy::Exact,
                    &tight_inputs,
                )
                .is_ok()
            );
            tight_inputs[0].device_budget = exact_budget - 1;
            assert!(
                SparkAdmission::plan_fitq2(
                    &view,
                    geom,
                    &working,
                    world,
                    model.clone(),
                    Policy::Exact,
                    &tight_inputs,
                )
                .is_err()
            );

            // Scoped `MemoryPolicy::spark_reserve` shifts the exact admission threshold by `reserve`!
            let reserve = 64u64 << 20;
            MemoryPolicy {
                spark_reserve: Some(reserve),
                ..Default::default()
            }
            .scoped(|| -> Result<()> {
                let mut res_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..world)
                    .map(|r| Fitq2SparkRankInput {
                        plans: &rank_staged[r],
                        package: rank_pkgs[r].path(),
                        device_budget: exact_budget + reserve as usize - 1,
                    })
                    .collect();
                assert!(
                    SparkAdmission::plan_fitq2(
                        &view,
                        geom,
                        &working,
                        world,
                        model.clone(),
                        Policy::Exact,
                        &res_inputs,
                    )
                    .is_err(),
                    "MemoryPolicy::spark_reserve must be enforced in SparkAdmission::plan_fitq2"
                );
                for inp in &mut res_inputs {
                    inp.device_budget = exact_budget + reserve as usize;
                }
                SparkAdmission::plan_fitq2(
                    &view,
                    geom,
                    &working,
                    world,
                    model.clone(),
                    Policy::Exact,
                    &res_inputs,
                )?;
                Ok(())
            })?;

            // Idle working set admits cleanly with 0 resident bytes and seals prefill policy.
            let idle = SparkAdmission::plan_fitq2(
                &view,
                geom,
                &SparkWorkingSet::default(),
                world,
                model,
                Policy::Exact,
                &[],
            )?;
            assert!(idle.assignments.iter().all(|a| a.resident_bytes == 0 && a.slices.is_empty()));
            assert_eq!(idle.selection.fitq_prefill(), Some(Policy::Exact));
        }

        // 2. Fail-closed checks: spark=false provenance, segments program, pre-C6, bad srow,
        //    mismatched tile order, wrong output_dtype, A8-disabled manifest, SM120 package,
        //    and non-FITQ2 checkpoint view.
        let snap = tempfile::tempdir()?;
        let geom = ExpertGeometry::QWEN4_MOE;
        let layers = vec![0usize];
        write_sparse_fitq2_routed_snapshot(
            snap.path(),
            geom,
            &layers,
            |l| format!("model.layers.{l}.mlp"),
            ("fq4", "fq6"),
            Some(None), // a8_block_size: null (WholeToken) -> A8 forbidden!
        )?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let world = 2usize;
        let cap = 256u32;
        let model = make_model(SparkIngress::Bf16, cap)?;
        let working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: layers.clone(),
            spark_ranks: world,
            prefill_lanes: 1,
        };
        let caps = crate::shared::experts::exl3::execution::Exl3RowPolicy::for_geometry(geom)
            .capacities(cap as usize)?;
        let plans_r0 = vec![plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            world,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?];
        let plans_r1 = vec![plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            world,
            1,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?];

        // BLOCKER 1: `spark = false` plan MUST be rejected by `SparkAdmission::plan_fitq2`!
        {
            let pkg = tempfile::tempdir()?;
            write_spark_fitq2_package(
                pkg.path(),
                geom,
                world,
                1,
                [4, FITQ_Q4K6],
                ExpertTileOrder::InputMajor,
                &caps,
                "bf16",
                None,
                None,
            )?;
            let rtx_plan_r0 = vec![plan_routed_layer_staging(
                &view,
                "model.layers.0.mlp",
                world,
                0,
                false,
                false,
                ExpertTileOrder::InputMajor,
            )?];
            let inputs = [
                Fitq2SparkRankInput {
                    plans: &rtx_plan_r0,
                    package: pkg.path(),
                    device_budget: 64 << 30,
                },
                Fitq2SparkRankInput {
                    plans: &plans_r1,
                    package: pkg.path(),
                    device_budget: 64 << 30,
                },
            ];
            assert!(
                SparkAdmission::plan_fitq2(
                    &view,
                    geom,
                    &working,
                    world,
                    model.clone(),
                    Policy::Exact,
                    &inputs,
                )
                .is_err(),
                "SparkAdmission::plan_fitq2 must reject spark=false plans fail-closed"
            );
        }

        // IMPORTANT 5: Installing a row-addressed segments program beside the Spark package
        // claiming `option_c_input_major` MUST fail closed!
        {
            let pkg = tempfile::tempdir()?;
            write_spark_fitq2_package(
                pkg.path(),
                geom,
                world,
                1,
                [4, FITQ_Q4K6],
                ExpertTileOrder::InputMajor,
                &caps,
                "bf16",
                None,
                None,
            )?;
            let seg_rows = cuteafd_core::spark_executions::SEGMENT_MAX_ROWS;
            let seg_dir = pkg.path().join(format!("m{seg_rows}-segments"));
            std::fs::create_dir_all(&seg_dir)?;
            let mut seg_doc: serde_json::Value =
                serde_json::from_slice(&std::fs::read(pkg.path().join("m256/v41_exl3.json"))?)?;
            seg_doc["capacity"] = serde_json::json!(seg_rows);
            seg_doc["decode_capacity"] = serde_json::json!(false);
            seg_doc["row_addresses"] = serde_json::json!(true);
            std::fs::write(seg_dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&seg_doc)?)?;
            let inputs = [
                Fitq2SparkRankInput {
                    plans: &plans_r0,
                    package: pkg.path(),
                    device_budget: 64 << 30,
                },
                Fitq2SparkRankInput {
                    plans: &plans_r1,
                    package: pkg.path(),
                    device_budget: 64 << 30,
                },
            ];
            assert!(
                SparkAdmission::plan_fitq2(
                    &view,
                    geom,
                    &working,
                    world,
                    model.clone(),
                    Policy::Exact,
                    &inputs,
                )
                .is_err(),
                "SparkAdmission::plan_fitq2 must reject row-addressed segments programs fail-closed"
            );
        }

        let run_with_pkg = |layout_ov: Option<Option<&str>>,
                            srow_ov: Option<Option<u64>>,
                            out_dtype: &str,
                            policy: Policy|
         -> Result<SparkAdmission> {
            let pkg = tempfile::tempdir()?;
            write_spark_fitq2_package(
                pkg.path(),
                geom,
                world,
                1,
                [4, FITQ_Q4K6],
                ExpertTileOrder::InputMajor,
                &caps,
                out_dtype,
                layout_ov,
                srow_ov,
            )?;
            let inputs = [
                Fitq2SparkRankInput {
                    plans: &plans_r0,
                    package: pkg.path(),
                    device_budget: 64 << 30,
                },
                Fitq2SparkRankInput {
                    plans: &plans_r1,
                    package: pkg.path(),
                    device_budget: 64 << 30,
                },
            ];
            SparkAdmission::plan_fitq2(&view, geom, &working, world, model.clone(), policy, &inputs)
        };

        // Pre-C6 (missing fitq2_routed_layout) -> fails with Option-C error.
        let pre_c6 = run_with_pkg(Some(None), None, "bf16", Policy::Exact)
            .err()
            .map(|e| format!("{e:#}"))
            .expect("pre-C6 manifest must fail");
        assert!(pre_c6.contains("Option-C"), "{pre_c6}");
        // Mismatched layout (N64Major package for InputMajor plan) -> fails with Option-C error.
        let wrong_order = run_with_pkg(Some(Some("option_c_n64_major")), None, "bf16", Policy::Exact)
            .err()
            .map(|e| format!("{e:#}"))
            .expect("mismatched layout must fail");
        assert!(wrong_order.contains("Option-C"), "{wrong_order}");
        // fitq_abi == 2 and omitted -> fail closed.
        assert!(run_with_pkg(None, Some(Some(2)), "bf16", Policy::Exact).is_err());
        assert!(run_with_pkg(None, Some(None), "bf16", Policy::Exact).is_err());
        // FP32 output package on BF16 Spark family -> fail closed.
        assert!(run_with_pkg(None, None, "fp32", Policy::Exact).is_err());
        // Policy::Int8 on a8_block_size: null checkpoint -> fail closed.
        assert!(run_with_pkg(None, None, "bf16", Policy::Int8).is_err());

        // SM120 RTX package must fail closed on Spark admission.
        let rtx_pkg = tempfile::tempdir()?;
        write_spark_fitq2_package(
            rtx_pkg.path(),
            geom,
            world,
            1,
            [4, FITQ_Q4K6],
            ExpertTileOrder::InputMajor,
            &caps,
            "bf16",
            None,
            None,
        )?;
        for &cap_id in &caps {
            let path = rtx_pkg.path().join(format!("m{cap_id}/v41_exl3.json"));
            let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            doc["compute"] = serde_json::json!([12, 0]);
            std::fs::write(&path, serde_json::to_vec_pretty(&doc)?)?;
        }
        let rtx_inputs = [
            Fitq2SparkRankInput {
                plans: &plans_r0,
                package: rtx_pkg.path(),
                device_budget: 64 << 30,
            },
            Fitq2SparkRankInput {
                plans: &plans_r1,
                package: rtx_pkg.path(),
                device_budget: 64 << 30,
            },
        ];
        assert!(
            SparkAdmission::plan_fitq2(
                &view,
                geom,
                &working,
                world,
                model.clone(),
                Policy::Exact,
                &rtx_inputs,
            )
            .is_err()
        );

        // Non-FITQ2 checkpoint view fails closed.
        let plain_dir = tempfile::tempdir()?;
        std::fs::write(plain_dir.path().join("config.json"), b"{}")?;
        std::fs::write(
            plain_dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{}}"#,
        )?;
        let plain_view = CheckpointView::select(plain_dir.path(), CoreView::Original)?;
        assert!(
            SparkAdmission::plan_fitq2(
                &plain_view,
                geom,
                &SparkWorkingSet::default(),
                world,
                model,
                Policy::Exact,
                &[],
            )
            .is_err()
        );

        Ok(())
    }

    #[test]
    fn plan_fitq2_qwen4_8spark_ep2_tp4_admits_half_routed_bytes_and_rejects_invalid_ep_tp() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
        use cuteafd_loader_placement::{
            formats::fitq2::{
                ExpertTileOrder, plan_routed_layer_staging, plan_routed_layer_staging_ep,
            },
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_prefill::Policy,
            },
        };

        let geom = ExpertGeometry::QWEN4_MOE; // hidden=2048, experts=256, intermediate=512, topk=8
        let layers = vec![0usize];
        let bits = [4usize, FITQ_Q4K6];
        let snap = tempfile::tempdir()?;
        write_sparse_fitq2_routed_snapshot(
            snap.path(),
            geom,
            &layers,
            |l| format!("model.layers.{l}.mlp"),
            ("fq4", "fq6"),
            Some(Some(128)),
        )?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;

        let cap = 256u32;
        let executions = cuteafd_core::SparkExecutions::admit(
            &[16],
            cap,
            cap,
            1,
            &cuteafd_core::EXL3_CAPACITIES,
        )?;
        let model = ModelAdmission::new(
            vec![SparkEndpoint {
                ring_depth: None,
                capacity: cap,
                ingress: SparkIngress::Bf16,
                partial_reply_bytes: None,
            }],
            SparkRings {
                max_frame_bytes: 64 << 20,
                depth: 2,
                slot_bytes: 2 << 20,
                alignment: 4096,
            },
            executions,
        )?;
        let caps = crate::shared::experts::exl3::execution::Exl3RowPolicy::for_geometry(geom)
            .capacities(cap as usize)?;

        // Baseline: 4-Spark TP4 (`world=4, routed_tp=4, ep_groups=1, experts_per_rank=256, width=128`).
        let pkg_tp4 = tempfile::tempdir()?;
        write_spark_fitq2_package(
            pkg_tp4.path(),
            geom,
            4,
            1,
            bits,
            ExpertTileOrder::InputMajor,
            &caps,
            "bf16",
            None,
            None,
        )?;
        let tp4_plans: Vec<Vec<_>> = (0..4)
            .map(|r| {
                Ok(vec![plan_routed_layer_staging(
                    &view,
                    "model.layers.0.mlp",
                    4,
                    r,
                    true,
                    false,
                    ExpertTileOrder::InputMajor,
                )?])
            })
            .collect::<Result<_>>()?;
        let tp4_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..4)
            .map(|r| Fitq2SparkRankInput {
                plans: &tp4_plans[r],
                package: pkg_tp4.path(),
                device_budget: 64 << 30,
            })
            .collect();
        let tp4_working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: layers.clone(),
            spark_ranks: 4,
            prefill_lanes: 1,
        };
        let tp4_admission = SparkAdmission::plan_fitq2(
            &view,
            geom,
            &tp4_working,
            4,
            model.clone(),
            Policy::Exact,
            &tp4_inputs,
        )?;
        let tp4_resident = tp4_admission.assignments[0].resident_bytes;
        assert_eq!(
            tp4_resident,
            hand_computed_fitq2_rank_arena_bytes(geom, 4, 1, bits, 1)
        );

        // Target: 8-Spark EP2xTP4 (`world=8, routed_tp=4, ep_groups=2, experts_per_rank=128, width=128`).
        let pkg_ep2_tp4 = tempfile::tempdir()?;
        write_spark_fitq2_package(
            pkg_ep2_tp4.path(),
            geom,
            4,
            2,
            bits,
            ExpertTileOrder::InputMajor,
            &caps,
            "bf16",
            None,
            None,
        )?;
        let ep2_plans: Vec<Vec<_>> = (0..8)
            .map(|spark_rank| {
                let ep_rank = spark_rank / 4;
                let tp_rank = spark_rank % 4;
                Ok(vec![plan_routed_layer_staging_ep(
                    &view,
                    "model.layers.0.mlp",
                    4,
                    tp_rank,
                    2,
                    ep_rank,
                    true,
                    false,
                    ExpertTileOrder::InputMajor,
                )?])
            })
            .collect::<Result<_>>()?;
        let ep2_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..8)
            .map(|r| Fitq2SparkRankInput {
                plans: &ep2_plans[r],
                package: pkg_ep2_tp4.path(),
                device_budget: 64 << 30,
            })
            .collect();
        let ep2_working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: layers.clone(),
            spark_ranks: 8,
            prefill_lanes: 1,
        };
        let ep2_admission = SparkAdmission::plan_fitq2(
            &view,
            geom,
            &ep2_working,
            8,
            model.clone(),
            Policy::Exact,
            &ep2_inputs,
        )?;
        let expected_ep2_resident = hand_computed_fitq2_rank_arena_bytes(geom, 4, 2, bits, 1);
        assert_eq!(expected_ep2_resident, ep2_plans[0][0].arena_bytes);
        let (hand_ws_dev, hand_ws_pin) =
            hand_computed_spark_workspace_bytes(geom, &model, SparkIngress::Bf16)?;

        let mut ep2_reports = Vec::with_capacity(8);
        for rank in 0..8usize {
            let res = ep2_admission.assignments[rank].resident_bytes;
            assert_eq!(res, expected_ep2_resident);
            // Each 8-Spark EP2xTP4 rank holds half the experts of 4-Spark TP4 (~half routed bytes,
            // NEVER 2x over-charged!).
            assert!(
                res * 2 <= tp4_resident + 4096 && res * 2 + 4096 >= tp4_resident,
                "8-Spark EP2xTP4 resident ({res}) must be ~half of 4-Spark TP4 resident ({tp4_resident})"
            );
            let io = ep2_working.rank_endpoints_io(rank, geom, &model.endpoints, model.rings)?;
            let tp_rank = (rank % 4) as u32;
            let mut report = idle_report(rank as u32);
            report.resident_bytes = expected_ep2_resident;
            report.slices = vec![
                cuteafd_core::SparkSlice {
                    unit_map: None,
                    layer: 0,
                    first: tp_rank * 128,
                    width: 128,
                    stored_width: 128,
                    tiers: vec![4, FITQ_Q4K6 as u32],
                    projection_counts: vec![[64, 64, 64], [64, 64, 64]],
                }
                .into(),
            ];
            report.runtime.workspace_bytes = hand_ws_dev;
            report.runtime.pinned_workspace_bytes = hand_ws_pin;
            report.mapped_ring_bytes = io.mapped_rings;
            report.host_exchange_bytes = io.host_exchange;
            report.row_indices_bytes = io.row_indices;
            ep2_reports.push(report);
        }
        ep2_admission.reconcile(&ep2_reports)?;

        // Fail-closed EPxTP checks:
        // (a) Non-divisor `routed_tp`: world=6 with routed_tp=4 plans MUST fail closed!
        let working_6 = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: layers.clone(),
            spark_ranks: 6,
            prefill_lanes: 1,
        };
        assert!(
            SparkAdmission::plan_fitq2(
                &view,
                geom,
                &working_6,
                6,
                model.clone(),
                Policy::Exact,
                &ep2_inputs[..6],
            )
            .is_err(),
            "non-divisor routed_tp (4 for world=6) must fail closed"
        );

        // (b) Wrong expert count (256-expert TP4 plans passed on 8-Spark world=8) MUST fail closed!
        let bad_expert_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..8)
            .map(|r| Fitq2SparkRankInput {
                plans: &tp4_plans[r % 4],
                package: pkg_tp4.path(),
                device_budget: 64 << 30,
            })
            .collect();
        assert!(
            SparkAdmission::plan_fitq2(
                &view,
                geom,
                &ep2_working,
                8,
                model.clone(),
                Policy::Exact,
                &bad_expert_inputs,
            )
            .is_err(),
            "8-Spark world=8 with 256-expert TP4 plans must fail closed"
        );

        // (c) Duplicate EP group (EP0 experts 0..128 passed to EP1 too -> experts 128..256 uncovered!)
        let dup_ep_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..8)
            .map(|r| Fitq2SparkRankInput {
                plans: &ep2_plans[r % 4],
                package: pkg_ep2_tp4.path(),
                device_budget: 64 << 30,
            })
            .collect();
        assert!(
            SparkAdmission::plan_fitq2(
                &view,
                geom,
                &ep2_working,
                8,
                model.clone(),
                Policy::Exact,
                &dup_ep_inputs,
            )
            .is_err(),
            "duplicate EP0 plans across both EP groups must fail closed"
        );

        // (d) Wrong `tp_rank` inside EP1 (swapping rank 4 and rank 5 plans) MUST fail closed!
        let mut wrong_tp_inputs = ep2_inputs.clone();
        wrong_tp_inputs.swap(4, 5);
        assert!(
            SparkAdmission::plan_fitq2(
                &view,
                geom,
                &ep2_working,
                8,
                model.clone(),
                Policy::Exact,
                &wrong_tp_inputs,
            )
            .is_err(),
            "mismatched tp_rank inside EP1 must fail closed"
        );

        // (e) Swapped EP groups: ranks 0..3 receive EP1 plans (`experts 128..256`) and ranks 4..7
        //     receive EP0 plans (`experts 0..128`) -> MUST fail closed even though TP ranks match
        //     and the union covers 0..256!
        let swapped_ep_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..8)
            .map(|r| Fitq2SparkRankInput {
                plans: &ep2_plans[(r + 4) % 8],
                package: pkg_ep2_tp4.path(),
                device_budget: 64 << 30,
            })
            .collect();
        let swapped_err = SparkAdmission::plan_fitq2(
            &view,
            geom,
            &ep2_working,
            8,
            model.clone(),
            Policy::Exact,
            &swapped_ep_inputs,
        )
        .err()
        .expect("swapped EP0/EP1 plans across ranks 0..3 and 4..7 must fail closed")
        .to_string();
        assert!(
            swapped_err.contains("outside EP group 0 block 0..128"),
            "unexpected swapped-EP error: {swapped_err}"
        );

        // (f) Permuted local-to-global expert mapping within EP0: swap `proj.expert` between
        //     global expert 0 (`proj.expert = 1`) and global expert 1 (`proj.expert = 0`) across
        //     all 4 TP ranks of EP0 -> MUST fail closed!
        let mut permuted_ep2_plans = ep2_plans.clone();
        for rank_plans in &mut permuted_ep2_plans[..4] {
            for proj in &mut rank_plans[0].projections {
                if proj.record_name.contains(".experts.0.") {
                    proj.expert = 1;
                } else if proj.record_name.contains(".experts.1.") {
                    proj.expert = 0;
                }
            }
        }
        let permuted_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..8)
            .map(|r| Fitq2SparkRankInput {
                plans: &permuted_ep2_plans[r],
                package: pkg_ep2_tp4.path(),
                device_budget: 64 << 30,
            })
            .collect();
        let permuted_err = SparkAdmission::plan_fitq2(
            &view,
            geom,
            &ep2_working,
            8,
            model.clone(),
            Policy::Exact,
            &permuted_inputs,
        )
        .err()
        .expect("permuted local-to-global expert mapping inside EP0 must fail closed")
        .to_string();
        assert!(
            permuted_err.contains("identity index"),
            "unexpected permuted-expert error: {permuted_err}"
        );

        // (g) Remote-worker admission retains workspace upper bounds for `planned_rank_bytes()`
        //     and reconciles measured remote worker device & pinned workspace bytes against them
        //     (rejecting > bound and non-SM121, while allowing <= bound >= intake; locally
        //     verified `plan_fitq2` still enforces exact equality).
        let remote_bound = cuteafd_core::expert_geometry::SparkWorkspaceBytes {
            device_bytes: hand_ws_dev,
            pinned_bytes: hand_ws_pin,
        };
        let remote_inputs: Vec<Fitq2RemoteSparkRankInput<'_>> = (0..8)
            .map(|r| Fitq2RemoteSparkRankInput {
                plans: &ep2_plans[r],
                workspace_bound: remote_bound,
                device_budget: 64 << 30,
            })
            .collect();
        let remote_admission = SparkAdmission::plan_fitq2_remote_workers(
            &view,
            geom,
            &ep2_working,
            8,
            model,
            Policy::Exact,
            &remote_inputs,
        )?;
        assert!(remote_admission.execution_owners_are_upper_bounds());
        assert!(!ep2_admission.execution_owners_are_upper_bounds());
        assert_eq!(
            remote_admission.execution_owners(),
            Some(vec![remote_bound; 8].as_slice())
        );
        // `planned_rank_bytes()` MUST include the retained remote workspace bounds identically
        // to locally verified admission with the same workspace sizes.
        assert_eq!(
            remote_admission.planned_rank_bytes(),
            ep2_admission.planned_rank_bytes()
        );
        // Exact bound passes reconciliation.
        remote_admission.reconcile(&ep2_reports)?;
        // Smaller device & pinned workspace (still >= intake) passes remote upper-bound
        // reconciliation, whereas locally verified `ep2_admission` rejects non-exact receipts.
        let mut smaller_reports = ep2_reports.clone();
        smaller_reports[0].runtime.workspace_bytes -= 1;
        smaller_reports[0].runtime.pinned_workspace_bytes -= 1;
        remote_admission.reconcile(&smaller_reports)?;
        assert!(
            ep2_admission.reconcile(&smaller_reports).is_err(),
            "locally verified admission must keep exact workspace equality"
        );
        // Exceeding budgeted device workspace by 1 byte MUST fail reconciliation.
        let mut over_dev = ep2_reports.clone();
        over_dev[3].runtime.workspace_bytes = remote_bound.device_bytes + 1;
        assert!(
            remote_admission.reconcile(&over_dev).is_err(),
            "remote worker exceeding budgeted device workspace must fail reconciliation"
        );
        // Exceeding budgeted pinned workspace by 1 byte MUST fail reconciliation.
        let mut over_pin = ep2_reports.clone();
        over_pin[5].runtime.pinned_workspace_bytes = remote_bound.pinned_bytes + 1;
        assert!(
            remote_admission.reconcile(&over_pin).is_err(),
            "remote worker exceeding budgeted pinned workspace must fail reconciliation"
        );
        // Non-SM121 worker arch MUST fail remote reconciliation too.
        let mut bad_arch = ep2_reports.clone();
        bad_arch[0].runtime.sample.arch = "sm_120".into();
        assert!(
            remote_admission.reconcile(&bad_arch).is_err(),
            "remote worker reporting non-sm_121 arch must fail reconciliation"
        );

        Ok(())
    }
}

pub fn spark_rings(max_frame_bytes: usize) -> Result<SparkRings> {
    Ok(SparkRings { max_frame_bytes,
        alignment: cuteafd_transport::verbs_host_capabilities().preferred_alignment,
        ..cuteafd_loader_plan::plan::layout::configured_spark_rings()? })
}
