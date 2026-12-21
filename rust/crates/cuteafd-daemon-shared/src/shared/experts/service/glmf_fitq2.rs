//! GLM Flash FITQ Spark rank mounting. The public worker selector remains unchanged.
use super::{
    LoadPath, admit_worker_peak, backend::Weights, check_worker_peaks,
    compute_spark_admission_budget, local, modules::WarmModules,
};
use crate::shared::{
    experts::exl3::{
        execution::{Exl3Epilogue, Exl3Exports},
        fitq2::mount_fitq2_spark_layers,
        glmf_fitq2,
        worker::Exl3Worker,
    },
    memory::{
        device::{Device, DeviceOwner},
        push_exl3::Fitq2RankPlan,
    },
    placement::SparkAdmission,
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExpertGeometry, expert_geometry::SparkWorkspaceBytes};
use cuteafd_ffi::memory_ledger::{Space, snapshot};
use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
use cuteafd_loader_placement::{
    placement::{SparkAssignment, SparkWorkingSet},
    plan::checkpoint::{CheckpointView, CoreView},
};
use cuteafd_transport::{
    expert::SparkWorld,
    worker_selection::{WorkerIdentity, WorkerSelection},
};
use std::{path::Path, rc::Rc};

pub fn validate_geometry(cfg: &GlmNextConfig) -> Result<()> {
    let g = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    ensure!(
        cfg.layers == g.layers as usize
            && cfg.hidden == g.hidden as usize
            && cfg.experts == g.experts as usize
            && cfg.topk == g.topk as usize
            && cfg.moe_intermediate == g.intermediate as usize
            && Some(cfg.swiglu_limit) == g.swiglu_limit().map(f64::from),
        "expected native GLM Flash geometry for the FITQ package"
    );
    Ok(())
}

/// Owners are ordered like SparkExecutions::owners (decode lanes, then prefill).
pub struct Mounted<'a> {
    pub assignment: SparkAssignment,
    pub workspace: SparkWorkspaceBytes,
    pub workers: Vec<Exl3Worker<'a>>,
}

/// Bind the received selection against this rank's mounted checkpoint and
/// installed SM121 exports. No coordinator-local staging plans are required.
pub fn mount<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    selection: &WorkerSelection,
    world: SparkWorld,
    rank: usize,
    package: &Path,
    device_budget: usize,
) -> Result<DeviceOwner<'a, Mounted<'a>>> {
    let geometry = ExpertGeometry::GLM5_FLASH;
    let ranks = world.topology().world_size();
    ensure!(
        rank < ranks && cuteafd_core::expert_geometry() == geometry,
        "invalid GLM Flash Spark rank or geometry"
    );
    selection.validate_for(&WorkerIdentity::from_view(view, geometry, world, None)?)?;
    ensure!(
        !selection.push_weights()
            && selection.remote_engram().is_none()
            && !view.is_mc()
            && view.mode() == CoreView::Original,
        "GLM Flash FITQ Spark requires original local weights"
    );
    let model = selection.model().context("missing Spark model admission")?;
    let policy = selection
        .fitq_prefill()
        .context("missing FITQ Spark prefill policy")?;
    let manifest = view.fitq2().context("missing FITQ checkpoint")?;
    if policy.routed() {
        manifest.a8.require_a8()?;
    }
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    validate_geometry(&cfg)?;
    let layers = selection.layers();
    let routed = cfg
        .dense
        .iter()
        .enumerate()
        .filter_map(|(layer, dense)| (!dense).then_some(layer))
        .collect::<Vec<_>>();
    ensure!(
        !layers.is_empty() && routed.ends_with(&layers),
        "expected nonempty GLM Flash FITQ Spark suffix"
    );

    let plans = layers
        .iter()
        .map(|&layer| glmf_fitq2::plan(view, layer, ranks, rank, policy, true))
        .collect::<Result<Vec<_>>>()?;
    let refs = layers.iter().copied().zip(&plans).collect::<Vec<_>>();
    let plan = Fitq2RankPlan::new(&refs, ranks, rank, geometry.experts as usize, device_budget)?;
    let workspace = SparkAdmission::fitq2_workspace(
        model,
        geometry,
        ranks,
        1,
        rank,
        package,
        policy,
        plan.tile_order,
        &plan.residencies,
    )?;
    let working = SparkWorkingSet {
        spark_layers: layers,
        spark_ranks: ranks,
        ..Default::default()
    };
    let io = working.rank_endpoints_io(rank, geometry, &model.endpoints, model.rings)?;
    io.validate_workspace(workspace)?;
    let assignment = plan.spark_assignment(rank, io)?;
    let total = usize::try_from(workspace.total().context("FITQ Spark workspace overflow")?)?;
    let peak = compute_spark_admission_budget(
        geometry,
        ranks,
        model.compiled_capacity(),
        io,
        plan.arena.bytes(),
        0,
        0,
        plan.transient_staging_bytes.try_into()?,
        total,
    )?;
    check_worker_peaks(
        rank,
        LoadPath::Mount,
        peak.load_peak,
        peak.serve_peak,
        device_budget,
    )?;
    let exports = Exl3Exports {
        prefill: policy.into(),
        ..Default::default()
    };
    let format = Exl3Worker::input_format(Some(model))?;
    Exl3Worker::validate_exports(package, model.capacity(), rank, exports)?;
    let library = device.library;
    device.own(|| {
        let info = library.cuda_device_info(device.id)?;
        ensure!(
            [info.compute_capability_major, info.compute_capability_minor] == [12, 1],
            "GLM Flash FITQ Spark requires SM121"
        );
        let mut modules =
            WarmModules::warm_exl3(library, package, model.capacity(), exports, format)?;
        admit_worker_peak(
            library,
            rank,
            LoadPath::Mount,
            peak.load_peak,
            peak.serve_peak,
        )?;
        let staged = plans.into_iter().zip(plan.residencies).collect();
        let weights = Rc::new(mount_fitq2_spark_layers(
            device,
            view,
            staged,
            total,
            device_budget,
        )?);
        library.release_sync_h2d_staging()?;
        let backend = Weights::Exl3(weights.clone());
        backend.validate_ingress(library, model)?;
        let (resident, slices) = backend.loaded_residency(library, model.compiled_capacity())?;
        ensure!(
            resident == assignment.resident_bytes
                && slices == assignment.slices
                && backend.layer_ids()? == working.spark_layers,
            "mounted GLM Flash FITQ Spark arena or slices differ from admission"
        );

        // The widest owner consumes the warmed modules. Each decode lane
        // constructs its own module state and shares only immutable weights.
        let mut extents = model.executions.owners().collect::<Vec<_>>();
        let widest = extents
            .iter()
            .position(|e| e.capacity == model.capacity())
            .context("missing widest Spark owner")?;
        extents.rotate_left(widest);
        let before = snapshot();
        let mut remaining = usize::try_from(workspace.device_bytes)?;
        let mut workers = Vec::new();
        for extent in extents {
            let start = local::device_bytes(&snapshot(), device.id);
            let mut worker = Exl3Worker::with_modules_and_extent(
                library,
                weights.clone(),
                package,
                extent.capacity,
                remaining,
                exports,
                Exl3Epilogue::Sum,
                modules.take_exl3()?,
                format,
                Some(extent),
            )?;
            worker.defer(
                extent.buffered_units.into(),
                extent.staging_rows as usize,
                extent.owner,
            )?;
            worker.prepare_waves(extent)?;
            let retained = local::device_bytes(&snapshot(), device.id)
                .checked_sub(start)
                .context("Spark owner ledger decreased")?;
            remaining = remaining
                .checked_sub(retained)
                .context("Spark execution exceeds FITQ workspace")?;
            workers.push(worker);
        }
        workers.rotate_right(widest);
        library.release_sync_h2d_staging()?;
        let after = snapshot();
        let measured = local::retained_workspace(
            local::device_bytes(&before, device.id),
            local::device_bytes(&after, device.id),
            0,
            before.total(Space::Pinned, -1),
            after.total(Space::Pinned, -1),
        )?;
        ensure!(
            measured == (workspace.device_bytes, workspace.pinned_bytes),
            "FITQ Spark measured workspace {measured:?} differs from {workspace:?}"
        );
        Ok(Mounted {
            assignment,
            workspace,
            workers,
        })
    })
}
