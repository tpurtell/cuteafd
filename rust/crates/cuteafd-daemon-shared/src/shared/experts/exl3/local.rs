//! Complete routed-expert layers resident on the coordinator GPU.
//!
//! An ordered inventory of absolute layers skips the Spark exchange: their experts run on the RTX
//! through the geometry's `rtx_backbone` kernels (`cuteafd_{family}_local_*`),
//! reading the same FP8 K32 wire rows and device routes the Sparks would get,
//! and the local reducer adds the shared expert. EXL3 checkpoints run the
//! coordinator's `exl3-<family>-k<tiers>/rtx-tp1` package instead.
#[cfg(test)]
#[path = "local/shared_tp2_tests.rs"]
mod shared_tp2_tests;
use crate::shared::experts::exl3::{
    aot_layout_directory_for,
    execution::{plane_rows, Exl3Epilogue, Exl3Execution, Exl3InputFormat, Exl3Prefill, Exl3ReductionPlan, Exl3RowPolicy, Exl3Workspace},
    Exl3Weights,
};
use crate::shared::experts::{layer::{ExpertLayer, ExpertWeights}, rtx::{exl3::short_prefill_index, ExpertInput}};
use crate::shared::memory::{DeviceAllocation, Tag};

/// Expert kernel scratch bound per launch capacity.
const EXPERT_SCRATCH: Tag = Tag::workspace("v4/local-experts/scratch");
/// Expert output rows the local reducer and the exchange consume.
const EXPERT_OUTPUT: Tag = Tag::workspace("v4/local-experts/output");
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    expert_usage::UsagePhase, CuteafdDeviceBuffer, NativeLibrary, V41ExpertKernel, V41ExpertLaunchArgs, V41LocalExpertReducer,
    V41_EXPERT_POINTER_COUNT,
};
use cuteafd_loader_placement::{
    plan::{fitq_decode::RoutedPrograms, fitq_prefill::Policy},
    OfficialV41Catalog,
};
use std::{ffi::c_void, path::Path, rc::Rc};

/// The exported capacities (rows per launch) a layer runs for at most
/// `max_rows` live rows: each once, up to the first at or above `max_rows`
/// for native, non-EXL3 kernels. EXL3 also admits canonical decode scratch.
fn capacities(max_rows: usize) -> Vec<u32> {
    const EXPORTED: [u32; 6] = [1, 16, 80, 256, 1024, 4096];
    let top = EXPORTED.into_iter().find(|&c| c as usize >= max_rows).unwrap_or(4096);
    EXPORTED.into_iter().filter(|&c| c <= top).collect()
}

struct State<'a> {
    kernel: V41ExpertKernel<'a>,
    slots: [*mut c_void; V41_EXPERT_POINTER_COUNT],
}

/// A resident expert layer: backbone layer `n`, or dSpark stage `n`.
#[derive(Debug, Clone, Copy)]
pub enum LocalLayer {
    Backbone(usize),
    Stage(usize),
}

enum Backend<'a> {
    Native {
        /// Strictly increasing absolute IDs matching the resident weight slots.
        ids: Vec<usize>,
        layers: Vec<ExpertWeights<'a>>,
        /// dSpark stage experts (same geometry), loaded before backbone layers.
        stages: Vec<ExpertWeights<'a>>,
        states: Vec<State<'a>>,
        reduction_plan: crate::shared::experts::ExpertReductionPlan,
        _scratch: DeviceAllocation<'a>,
    },
    /// One execution per package capacity over shared resident weights:
    /// stages `0..stages` first, then the exact ordered backbone inventory.
    Exl3 {
        executions: Vec<Exl3Execution<'a>>,
        row_policy: Exl3RowPolicy,
        programs: RoutedPrograms,
        reduction_plan: Exl3ReductionPlan,
        stages: usize,
        layers: Vec<usize>,
    },
}

pub struct LocalExperts<'a> {
    // Each EXL3 execution holds the resident weights through an `Rc`.
    backend: Backend<'a>,
    reducer: V41LocalExpertReducer<'a>,
    pub output: DeviceAllocation<'a>,
    topk: usize,
    device: i32,
    resident_weights: usize,
}

/// Admission for complete local layers, using the same package and weight
/// plans as loading. Peak includes the transient device staging of the last
/// layer; the KV pool must leave those bytes available during onboarding.
pub struct LocalPlan {
    pub layers: Vec<usize>,
    pub peak_bytes: usize,
    pub resident_weights: usize,
}

fn validate_backbone(layers: &[usize], first: usize, end: usize) -> Result<()> {
    ensure!(layers.windows(2).all(|ids| ids[0] < ids[1])
        && layers.iter().all(|&layer| (first..end).contains(&layer)),
        "invalid local expert backbone inventory {layers:?}, routed bounds {first}..{end}");
    Ok(())
}

fn native_local_inventory(shape_layers: usize, draft_stages: usize, backbone: &[usize]) -> Result<Vec<ExpertLayer>> {
    let stages = (0..draft_stages).map(|stage| shape_layers.checked_add(stage)
        .map(|layer| ExpertLayer::BackboneFull { layer }).context("local draft expert layer overflow"))
        .collect::<Result<Vec<_>>>()?;
    Ok(stages.into_iter().chain(backbone.iter().map(|&layer| ExpertLayer::BackboneFull { layer })).collect())
}

fn resident_index(layers: &[usize], layer: usize) -> Result<usize> {
    layers.binary_search(&layer).map_err(|_| anyhow::anyhow!("local expert layer {layer} is not resident in {layers:?}"))
}

fn exl3_index(layers: &[usize], stages: usize, layer: LocalLayer) -> Result<usize> {
    match layer {
        LocalLayer::Stage(n) if n < stages => Ok(n),
        LocalLayer::Backbone(n) => Ok(stages + resident_index(layers, n)?),
        _ => anyhow::bail!("local expert layer {layer:?} is not resident"),
    }
}

fn require_exl3_manifest(directory: &Path) -> Result<()> {
    let manifest = directory.join("v41_exl3.json");
    ensure!(manifest.is_file(), "EXL3 package manifest not found: {}", manifest.display());
    Ok(())
}

pub fn workspace_bytes(library: &NativeLibrary, native_lib: &Path, catalog: &OfficialV41Catalog,
    max_rows: usize) -> Result<Option<usize>> {
    let shape = *catalog.routed_experts();
    let capacities = capacities(max_rows);
    let workspace = if let Some(manifest) = catalog.exl3() {
        let directory = aot_layout_directory_for(native_lib, manifest.decoder_tiers(), manifest.codebook(), "rtx-tp1");
        let directories: Vec<_> = Exl3RowPolicy::active().capacities(max_rows)?.iter()
            .map(|c| directory.join(format!("m{c}"))).collect();
        Exl3ReductionPlan::new(&directories)?;
        for directory in &directories { require_exl3_manifest(directory)?; }
        Exl3Workspace::plan(&directories, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)? + max_rows * shape.hidden * 2
    } else {
        let mut scratch = 0;
        let mut infos = Vec::new();
        for capacity in capacities {
            let Ok(kernel) = library.v41_local_expert_kernel(capacity) else { return Ok(None); };
            scratch = scratch.max(usize::try_from(kernel.info().scratch_bytes)?);
            infos.push(*kernel.info());
        }
        crate::shared::experts::ExpertReductionPlan::native(library, infos)?;
        let measured = scratch + max_rows * (shape.hidden * 2 + shape.topk * 8);
        let planned = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_native_workspace(shape.hidden as u64,
            shape.intermediate as u64, shape.experts as u64, shape.topk as u64, max_rows as u64)?;
        ensure!(measured as u64 == planned,
            "V4 local expert scratch differs from the standard export: native {measured}, planned {planned}");
        measured
    };
    Ok(Some(workspace))
}

// Admission and loading traverse the same ordered absolute backbone IDs.
pub fn plan(library: &NativeLibrary, native_lib: &Path, catalog: &OfficialV41Catalog,
    draft_stages: usize, backbone: &[usize], max_rows: usize, budget: usize) -> Result<LocalPlan> {
    let shape = *catalog.routed_experts();
    validate_backbone(backbone, shape.first_layer, shape.layers)?;
    let empty = || LocalPlan { layers: Vec::new(), peak_bytes: 0, resident_weights: 0 };
    if backbone.is_empty() && draft_stages == 0 { return Ok(empty()); }
    let capacities = capacities(max_rows);
    let workspace = if let Some(manifest) = catalog.exl3() {
        let directory = aot_layout_directory_for(native_lib, manifest.decoder_tiers(), manifest.codebook(), "rtx-tp1");
        let directories: Vec<_> = Exl3RowPolicy::active().capacities(max_rows)?.iter()
            .map(|c| directory.join(format!("m{c}"))).collect();
        Exl3ReductionPlan::new(&directories)?;
        for directory in &directories { require_exl3_manifest(directory)?; }
        Exl3Workspace::plan(&directories, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)? + max_rows * shape.hidden * 2
    } else {
        let mut scratch = 0;
        let mut infos = Vec::new();
        for capacity in capacities {
            let Ok(kernel) = library.v41_local_expert_kernel(capacity) else { return Ok(empty()); };
            scratch = scratch.max(usize::try_from(kernel.info().scratch_bytes)?);
            infos.push(*kernel.info());
        }
        crate::shared::experts::ExpertReductionPlan::native(library, infos)?;
        scratch + max_rows * (shape.hidden * 2 + shape.topk * 8)
    };
    let weight_plan = |layer| -> Result<_> {
        if catalog.exl3().is_some() { Exl3Weights::plan(catalog, layer) }
        else { ExpertWeights::plan(library, catalog, layer) }
    };
    let (mut resident, mut peak) = (workspace, workspace);
    for stage in 0..draft_stages {
        let selection = if catalog.exl3().is_some() { ExpertLayer::Dspark { stage } }
            else { ExpertLayer::BackboneFull { layer: shape.layers + stage } };
        let weights = weight_plan(selection)?;
        peak = peak.max(resident.checked_add(weights.peak_device_bytes()?).context("local expert peak overflow")?);
        ensure!(peak <= budget, "dSpark stage {stage} experts need {peak} bytes, budget is {budget}");
        resident = resident.checked_add(weights.resident_bytes).context("local expert resident overflow")?;
    }
    let mut layers = Vec::new();
    for &layer in backbone {
        let weights = weight_plan(ExpertLayer::BackboneFull { layer })?;
        let next_peak = peak.max(resident.checked_add(weights.peak_device_bytes()?).context("local expert peak overflow")?);
        if next_peak > budget { break; }
        peak = next_peak;
        resident = resident.checked_add(weights.resident_bytes).context("local expert resident overflow")?;
        layers.push(layer);
    }
    Ok(if layers.is_empty() && draft_stages == 0 { empty() } else {
        LocalPlan { layers, peak_bytes: peak, resident_weights: resident - workspace }
    })
}

impl<'a> LocalExperts<'a> {
    pub fn resident_weights(&self) -> usize { self.resident_weights }

    #[allow(clippy::too_many_arguments)]
    pub fn load_pushed(device: crate::shared::memory::device::Device<'a>,
        snapshot: &Path, native_lib: &Path, catalog: &OfficialV41Catalog, draft_stages: usize,
        backbone: &[usize], max_rows: usize, budget: usize, stream: *mut c_void) -> Result<Option<Self>> {
        use crate::shared::experts::rtx::{dense::DenseArena, push::{CoordinatorExperts, CoordinatorPush, PushPolicy, WholeOwner}};
        let policy = PushPolicy::for_snapshot(snapshot)?;
        if policy == PushPolicy::Mount {
            return Self::load(device.library, native_lib, catalog, draft_stages, backbone, max_rows, budget, stream, Exl3Prefill::A16);
        }
        if backbone.is_empty() && draft_stages == 0 { return Ok(None); }
        let (selections, push) = policy.plan(|| {
            let selected = plan(device.library, native_lib, catalog, draft_stages, backbone, max_rows, budget)?;
            ensure!(selected.layers == backbone, "local push selection differs from admitted backbone");
            let exl3 = catalog.exl3().is_some();
            let shape = *catalog.routed_experts();
            let selections = if exl3 {
                (0..draft_stages).map(|stage| ExpertLayer::Dspark { stage })
                    .chain(backbone.iter().map(|&layer| ExpertLayer::BackboneFull { layer })).collect::<Vec<_>>()
            } else { native_local_inventory(shape.layers, draft_stages, backbone)? };
            let owners = vec![WholeOwner { rank: 0, selections: selections.clone(), budget: selected.resident_weights }];
            let experts = if exl3 { CoordinatorExperts::Whole { owners } } else { CoordinatorExperts::Native { owners } };
            Ok((selections, CoordinatorPush::prepare_alone(snapshot, Some(catalog), 1, Some(experts))?))
        })?.context("required local expert push was not planned")?;
        let (pushed, ()) = push.receive_with::<DenseArena<'a>, _>(vec![device], Some(catalog), 0, None, || ());
        let mut pushed = policy.committed(pushed)?.context("local expert group not committed")?;
        ensure!(pushed.len() == 1, "local expert push rank count differs");
        device.run(|| if catalog.exl3().is_some() {
            Self::from_exl3_weights(device.library, native_lib, catalog, &selections, pushed.remove(0).exl3()?, max_rows, Exl3Prefill::A16)
        } else {
            Self::from_native_weights(device.library, catalog, draft_stages, backbone, pushed.remove(0).native()?,
                max_rows, budget, stream)
        })
    }

    /// Loads draft stages first, then an exact ordered backbone inventory while
    /// complete layers fit. Callers validate the returned inventory against admission.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        library: &'a NativeLibrary,
        native_lib: &Path,
        catalog: &OfficialV41Catalog,
        draft_stages: usize,
        backbone: &[usize],
        max_rows: usize,
        budget: usize,
        stream: *mut c_void,
        prefill: impl Into<RoutedPrograms>,
    ) -> Result<Option<Self>> {
        let shape = *catalog.routed_experts();
        validate_backbone(backbone, shape.first_layer, shape.layers)?;
        if backbone.is_empty() && draft_stages == 0 { return Ok(None); }
        if catalog.exl3().is_some() {
            return Self::load_exl3(library, native_lib, catalog, draft_stages, backbone, max_rows, budget, prefill.into());
        }
        Self::native(library, catalog, draft_stages, backbone, max_rows, budget, stream, None)
    }

    pub fn from_native_weights(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        draft_stages: usize, backbone: &[usize], weights: Vec<ExpertWeights<'a>>,
        max_rows: usize, budget: usize, stream: *mut c_void) -> Result<Option<Self>> {
        let shape = *catalog.routed_experts();
        validate_backbone(backbone, shape.first_layer, shape.layers)?;
        let expected = native_local_inventory(shape.layers, draft_stages, backbone)?;
        ensure!(weights.iter().map(|w| w.layer).eq(expected), "committed native local experts differ from admission");
        if weights.is_empty() { return Ok(None); }
        Self::native(library, catalog, draft_stages, backbone, max_rows, budget, stream, Some(weights))
    }

    #[allow(clippy::too_many_arguments)]
    fn native(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        draft_stages: usize, backbone: &[usize], max_rows: usize, budget: usize,
        stream: *mut c_void, pushed: Option<Vec<ExpertWeights<'a>>>) -> Result<Option<Self>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("local-experts");
        let shape = *catalog.routed_experts();
        let capacities = capacities(max_rows);
        let mut pushed = pushed.map(Vec::into_iter);
        let mut states = Vec::new();
        let mut scratch_bytes = 0usize;
        for &capacity in &capacities {
            let kernel = match library.v41_local_expert_kernel(capacity) {
                Ok(kernel) => kernel,
                Err(error) => {
                    ensure!(pushed.is_none(), "committed native experts lack their execution kernel: {error:#}");
                    tracing::warn!("no coordinator expert kernels for this geometry ({error:#}); \
                        build with CUTEAFD_*_EXPERT_FAMILIES=<family>:rtx_backbone to keep layers local");
                    return Ok(None);
                }
            };
            scratch_bytes = scratch_bytes.max(usize::try_from(kernel.info().scratch_bytes)?);
            states.push(State { kernel, slots: [std::ptr::null_mut(); V41_EXPERT_POINTER_COUNT] });
        }
        let reduction_plan = crate::shared::experts::ExpertReductionPlan::native(library,
            states.iter().map(|s| *s.kernel.info()))?;
        let workspace = scratch_bytes + max_rows * (shape.hidden * 2 + shape.topk * 8);
        ensure!(budget > workspace, "local experts need {workspace} workspace bytes, budget is {budget}");
        let mut remaining = budget - workspace;
        tracing::info!(budget, workspace, scratch_bytes, "loading coordinator expert layers");
        let mut selected_backbone = backbone.len();
        let arena = if pushed.is_none() {
            let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
            let mut selections = Vec::new();
            let mut staging = 0;
            for stage in 0..draft_stages {
                let layer = ExpertLayer::BackboneFull { layer: shape.layers + stage };
                let plan = ExpertWeights::plan(library, catalog, layer)?;
                staging = staging.max(plan.device_staging_bytes);
                selections.push(layer);
                let layout = ExpertWeights::arena_layout(device, catalog, selections.iter().copied())?;
                crate::shared::experts::weight_layout::admit(&layout, staging, workspace, budget)
                    .with_context(|| format!("dSpark stage {stage} experts exceed local budget"))?;
            }
            selected_backbone = 0;
            for &layer in backbone {
                let selection = ExpertLayer::BackboneFull { layer };
                let plan = ExpertWeights::plan(library, catalog, selection)?;
                selections.push(selection);
                let candidate_staging = staging.max(plan.device_staging_bytes);
                let layout = ExpertWeights::arena_layout(device, catalog, selections.iter().copied())?;
                if !crate::shared::experts::weight_layout::fits(&layout, candidate_staging, workspace, budget)? {
                    selections.pop();
                    break;
                }
                staging = candidate_staging;
                selected_backbone += 1;
            }
            if selections.is_empty() { return Ok(None); }
            let layout = ExpertWeights::arena_layout(device, catalog, selections.iter().copied())?;
            crate::shared::experts::weight_layout::admit(&layout, staging, workspace, budget)?;
            Some(ExpertWeights::arena(device, catalog, selections)?)
        } else { None };
        let mut stages = Vec::new();
        for stage in 0..draft_stages {
            let layer = ExpertLayer::BackboneFull { layer: shape.layers + stage };
            let weights = match &mut pushed {
                Some(weights) => weights.next().context("committed dSpark stage absent")?,
                None => ExpertWeights::load_into(library, catalog, layer, remaining,
                    arena.as_ref().context("mounted dSpark transaction arena absent")?)
                    .with_context(|| format!("dSpark stage {stage} experts with {remaining} bytes left"))?,
            };
            ensure!(weights.budget().resident_bytes == ExpertWeights::plan(library, catalog, layer)?.resident_bytes,
                "committed dSpark resident bytes differ from admission");
            remaining = remaining.checked_sub(weights.budget().resident_bytes)
                .context("dSpark committed weights exceed local budget")?;
            stages.push(weights);
        }
        let mut layers = Vec::new();
        for &layer in &backbone[..selected_backbone] {
            let plan = ExpertWeights::plan(library, catalog, ExpertLayer::BackboneFull { layer })?;
            let weights = match &mut pushed {
                Some(weights) => weights.next().context("committed backbone layer absent")?,
                None => ExpertWeights::load_into(library, catalog, ExpertLayer::BackboneFull { layer }, remaining,
                    arena.as_ref().context("mounted backbone transaction arena absent")?)
                    .with_context(|| format!("coordinator expert layer {layer} with {remaining} bytes left"))?,
            };
            ensure!(weights.budget().resident_bytes == plan.resident_bytes,
                "committed backbone resident bytes differ from admission");
            remaining = remaining.checked_sub(weights.budget().resident_bytes)
                .context("committed backbone weights exceed local budget")?;
            tracing::debug!(layer, resident = weights.budget().resident_bytes, remaining, "coordinator expert layer resident");
            layers.push(weights);
        }
        if layers.is_empty() && stages.is_empty() {
            return Ok(None);
        }
        let scratch = DeviceAllocation::new(library, scratch_bytes.max(256), EXPERT_SCRATCH)?;
        for state in &mut states {
            // SAFETY: the arena is exclusively owned and sized for every variant.
            unsafe {
                state.kernel.bind_scratch(scratch.buffer.ptr, scratch.buffer.bytes as u64, &mut state.slots)?;
                state.kernel.initialize_scratch(scratch.buffer.ptr, scratch.buffer.bytes as u64, stream)?;
                library.cuda_stream_synchronize(stream)?;
            }
        }
        let resident_weights = layers.iter().chain(&stages).try_fold(0usize, |sum, weights|
            sum.checked_add(weights.budget().resident_bytes).context("local expert resident weights overflow"))?;
        Ok(Some(Self {
            resident_weights,
            backend: Backend::Native { ids: backbone[..layers.len()].to_vec(), layers, stages, states, reduction_plan, _scratch: scratch },
            reducer: library.v41_local_expert_reducer()?,
            output: DeviceAllocation::new(library, max_rows * shape.hidden * 2, EXPERT_OUTPUT)?,
            topk: shape.topk,
            device: library.cuda_get_device()?,
        }))
    }

    /// The coordinator EXL3 package's directories and capacities for `max_rows`,
    /// or None when this image has no package for the checkpoint's tiers. `programs`
    /// selects the A8 prefill siblings and/or opt-in INT8 decode siblings.
    fn exl3_package(native_lib: &Path, catalog: &OfficialV41Catalog, max_rows: usize, programs: RoutedPrograms)
        -> Result<Option<(Vec<std::path::PathBuf>, Vec<u32>, Exl3RowPolicy)>> {
        let manifest = catalog.exl3().context("EXL3 local experts need an EXL3 checkpoint")?;
        let directory = aot_layout_directory_for(native_lib, manifest.decoder_tiers(), manifest.codebook(), "rtx-tp1");
        let row_policy = Exl3RowPolicy::active();
        let capacities = programs.capacities(row_policy, max_rows)?;
        let Some(directories) = Self::exl3_exports(&directory, &capacities, programs)? else { return Ok(None) };
        Ok(Some((directories, capacities, row_policy)))
    }

    /// The export directory of every capacity, or None when the package is absent. Every
    /// selected export that is present is validated first and must carry its capacity's
    /// activations, whatever else the installation holds or lacks: a mislabeled install is
    /// rejected, never treated as absent and never run at another precision. Only then does
    /// a missing export decide: a FITQ WS A8 sibling or INT8 decode sibling whose A16 twin
    /// is installed fails closed; any other missing export means no package for this geometry.
    fn exl3_exports(directory: &Path, capacities: &[u32], programs: impl Into<RoutedPrograms>) -> Result<Option<Vec<std::path::PathBuf>>> {
        let programs = programs.into();
        let directories: Vec<_> = capacities.iter().map(|&c| directory.join(programs.export(c))).collect();
        let mut missing = None;
        for (export, &capacity) in directories.iter().zip(capacities) {
            let path = export.join("v41_exl3.json");
            if !path.is_file() { missing.get_or_insert((export, capacity)); continue; }
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
                .with_context(|| path.display().to_string())?).with_context(|| path.display().to_string())?;
            if programs.decode == Policy::Int8 || !meta["exl3_slots"].is_null() {
                programs.check_export(capacity, &meta).with_context(|| path.display().to_string())?;
            } else {
                Exl3Prefill::from(programs.prefill).check_export(capacity, &meta).with_context(|| path.display().to_string())?;
            }
        }
        let Some((export, _)) = missing else { return Ok(Some(directories)) };
        if let Some((sibling, _)) = directories.iter().zip(capacities).find(|&(export, &capacity)| programs.a8_decode(capacity)
            && !export.join("v41_exl3.json").is_file() && directory.join("m1/v41_exl3.json").is_file()) {
            anyhow::bail!("int8 decode needs the A8 decode export {}; EXL3_DECODE=exact keeps A16 decode", sibling.display());
        }
        if let Some((sibling, _)) = directories.iter().zip(capacities).find(|&(export, &capacity)| programs.prefill.routed_a8(capacity)
            && !export.join("v41_exl3.json").is_file() && directory.join(format!("m{capacity}/v41_exl3.json")).is_file()) {
            anyhow::bail!("int8 prefill needs the A8 export {}; EXL3_PREFILL=exact keeps A16 prefill", sibling.display());
        }
        tracing::warn!(package = %export.display(), "no coordinator EXL3 package for this geometry; \
            build with CUTEAFD_*_EXPERT_FAMILIES=<family>:exl3-k<tiers> to keep layers local");
        Ok(None)
    }

    /// The whole (world 1) EXL3 layers [`Self::load`] keeps resident within
    /// `budget`, from headers before any allocation: the draft stages, then
    /// backbone layers in order while each one's peak fits what is left.
    /// None when no coordinator package exists for this checkpoint.
    /// Also returns the budget left for weights after the shared workspace.
    pub fn exl3_selections(native_lib: &Path, catalog: &OfficialV41Catalog, draft_stages: usize,
        backbone: &[usize], max_rows: usize, budget: usize, prefill: impl Into<RoutedPrograms>)
        -> Result<Option<(Vec<ExpertLayer>, usize)>> {
        let shape = *catalog.routed_experts();
        validate_backbone(backbone, shape.first_layer, shape.layers)?;
        let Some((directories, _, _)) = Self::exl3_package(native_lib, catalog, max_rows, prefill.into())? else { return Ok(None) };
        let workspace = Exl3Workspace::plan(&directories, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)?
            .checked_add(max_rows * shape.hidden * 2).context("local EXL3 workspace overflow")?;
        ensure!(budget > workspace, "local EXL3 experts need {workspace} workspace bytes, budget is {budget}");
        let weights_budget = budget - workspace;
        let mut remaining = weights_budget;
        let mut selections = Vec::new();
        for stage in 0..draft_stages {
            let selection = ExpertLayer::Dspark { stage };
            let resident = Exl3Weights::plan(catalog, selection)?.resident_bytes;
            remaining = remaining.checked_sub(resident)
                .with_context(|| format!("dSpark stage {stage} EXL3 experts with {remaining} bytes left"))?;
            selections.push(selection);
        }
        for &layer in backbone {
            let selection = ExpertLayer::BackboneFull { layer };
            let plan = Exl3Weights::plan(catalog, selection)?;
            if plan.peak_device_bytes()? > remaining { break; }
            remaining -= plan.resident_bytes;
            selections.push(selection);
        }
        Ok(Some((selections, weights_budget)))
    }

    /// Coordinator-local EXL3 experts over already resident `weights` (mounted
    /// or pushed), in [`Self::exl3_selections`] order: the draft stages, then
    /// the backbone layers.
    pub fn from_exl3_weights(library: &'a NativeLibrary, native_lib: &Path, catalog: &OfficialV41Catalog,
        selections: &[ExpertLayer], weights: Vec<Exl3Weights<'a>>, max_rows: usize, prefill: impl Into<RoutedPrograms>)
        -> Result<Option<Self>> {
        let programs = prefill.into();
        ensure!(selections.len() == weights.len(), "local EXL3 weights differ from their selections");
        if weights.is_empty() { return Ok(None); }
        let Some((directories, capacities, row_policy)) = Self::exl3_package(native_lib, catalog, max_rows, programs)?
            else { anyhow::bail!("local EXL3 weights without a coordinator package") };
        let shape = *catalog.routed_experts();
        let stages = selections.iter().filter(|s| matches!(s, ExpertLayer::Dspark { .. })).count();
        ensure!(selections[..stages].iter().all(|s| matches!(s, ExpertLayer::Dspark { .. })),
            "local EXL3 draft stages precede the backbone layers");
        let layers = selections[stages..].iter().map(|s| match s {
            ExpertLayer::BackboneFull { layer } => Ok(*layer),
            other => anyhow::bail!("local EXL3 backbone takes whole layers, not {other:?}"),
        }).collect::<Result<Vec<_>>>()?;
        let output_bytes = max_rows * shape.hidden * 2;
        let reduction_plan = Exl3ReductionPlan::new(&directories)?;
        let resident_weights = weights.iter().try_fold(0usize, |sum, weight|
            sum.checked_add(weight.resident_bytes()).context("EXL3 resident weights overflow"))?;
        let weights = Rc::new(weights);
        let arena = Exl3Workspace::new(library, &directories, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)?;
        let mut executions = Vec::with_capacity(capacities.len());
        for (&capacity, directory) in capacities.iter().zip(&directories) {
            // SAFETY: the package is the image's own verified artifact; every
            // execution shares one arena and runs only on this struct's caller
            // stream, one launch at a time.
            let execution = unsafe {
                Exl3Execution::with_shared_workspace(library, weights.clone(), directory,
                    Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, Some(arena.clone()))?
            };
            ensure!(execution.capacity() == capacity as usize && execution.output_element_bytes() == 4,
                "coordinator EXL3 package must match capacity {capacity} with FP32 output");
            executions.push(execution);
        }
        Ok(Some(Self {
            resident_weights,
            backend: Backend::Exl3 { executions, row_policy, programs, reduction_plan, stages, layers },
            reducer: library.v41_local_expert_reducer()?,
            output: DeviceAllocation::new(library, output_bytes, EXPERT_OUTPUT)?,
            topk: shape.topk,
            device: library.cuda_get_device()?,
        }))
    }

    /// EXL3 residency: whole-intermediate (world 1) layers bound to the
    /// coordinator package's capacities, which share one scratch arena.
    fn load_exl3(library: &'a NativeLibrary, native_lib: &Path, catalog: &OfficialV41Catalog, draft_stages: usize,
        backbone: &[usize], max_rows: usize, budget: usize, programs: RoutedPrograms) -> Result<Option<Self>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("local-experts");
        let Some((selections, weights_budget)) = Self::exl3_selections(native_lib, catalog, draft_stages, backbone,
            max_rows, budget, programs)? else { return Ok(None) };
        let directory = catalog.exl3().map(|m| aot_layout_directory_for(native_lib, m.decoder_tiers(), m.codebook(), "rtx-tp1"));
        tracing::info!(budget, package = ?directory, layers = selections.len(), "loading coordinator EXL3 expert layers");
        if selections.is_empty() { return Ok(None); }
        let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
        let layout = crate::shared::experts::weight_layout::layout(device.id, "exl3",
            crate::shared::experts::exl3::regions(catalog, selections.iter().copied())?)?;
        let staging = selections.iter().map(|&selection| Exl3Weights::plan(catalog, selection))
            .collect::<Result<Vec<_>>>()?.iter().map(|plan| plan.device_staging_bytes).max().unwrap_or(0);
        crate::shared::experts::weight_layout::admit(&layout, staging, 0, weights_budget)?;
        let arena = crate::shared::experts::exl3::arena(device, catalog, selections.iter().copied())?;
        let mut remaining = weights_budget;
        let mut weights = Vec::with_capacity(selections.len());
        for &selection in &selections {
            let weight = Exl3Weights::load_into(library, catalog, selection, remaining, &arena)
                .with_context(|| format!("coordinator EXL3 {selection:?} with {remaining} bytes left"))?;
            remaining -= weight.budget.resident_bytes;
            tracing::debug!(?selection, resident = weight.budget.resident_bytes, remaining, "coordinator EXL3 layer resident");
            weights.push(weight);
        }
        Self::from_exl3_weights(library, native_lib, catalog, &selections, weights, max_rows, programs)
    }

    pub fn group_rows(&self, rows: usize) -> Result<usize> {
        match &self.backend {
            Backend::Native { states, reduction_plan, .. } => {
                if rows == 0 {
                    return Ok(states.last().context("no installed local expert capacity")?.kernel.group_rows());
                }
                let selected = reduction_plan.execution_index(rows, rows,
                    states.iter().map(|s| s.kernel.info().capacity_rows as usize))?;
                states[selected].kernel.group_rows_for(rows)
            }
            Backend::Exl3 { executions, row_policy, programs, .. } => {
                let selected = if rows == 0 { executions.last() } else {
                    executions.iter().find(|e| e.capacity() >= programs.required_capacity(*row_policy, rows))
                };
                Ok(selected.context("no local EXL3 capacity for this many rows")?.group_rows())
            }
        }
    }

    pub fn layers(&self) -> &[usize] {
        match &self.backend {
            Backend::Native { ids, .. } => ids,
            Backend::Exl3 { layers, .. } => layers,
        }
    }

    pub fn stages(&self) -> usize {
        match &self.backend {
            Backend::Native { stages, .. } => stages.len(),
            Backend::Exl3 { stages, .. } => *stages,
        }
    }

    /// A step runs as several launches, none of which sees how many rows the output takes in all.
    fn check_output(&self, rows: usize) -> Result<()> {
        let most = self.output.buffer.bytes / (cuteafd_core::expert_geometry().hidden as usize * 2);
        ensure!(rows <= most, "{rows} rows exceed the {most} that the local experts' output holds");
        Ok(())
    }

    /// Runs layer `layer`'s experts for `rows` wire rows with device routes
    /// and writes routed + shared into [`Self::output`].
    ///
    /// # Safety
    /// `wire` holds `rows` FP8 K32 rows, `ids`/`weights` `rows * topk` U32
    /// expert ids and FP32 route weights, and `shared` `rows` BF16 rows on this
    /// device, all complete in stream order and unchanged until it drains.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &mut self,
        layer: LocalLayer,
        rows: usize,
        wire: *mut c_void,
        ids: *mut c_void,
        weights: *mut c_void,
        shared: *mut c_void,
        stream: *mut c_void,
    ) -> Result<()> {
        self.check_output(rows)?;
        // SAFETY: this instance retains its private output through every queued reader.
        unsafe { self.run_into(UsagePhase::Decode, layer, rows, ExpertInput::Fp8K32(wire), ids, weights, shared, self.output.buffer.ptr, stream) }
    }

    /// Runs layer `layer`'s experts for `rows` decode/verify rows, chunking Native MXFP4
    /// batches above its canonical decode ceiling (`<= 80`) so `1..=128` never crosses onto
    /// `m256`'s prefill/atomic reduction recipe. EXL3 picks its decode launches in [`Self::run_into`].
    ///
    /// # Safety
    /// Same contract as [`Self::run`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_decode(
        &mut self,
        layer: LocalLayer,
        rows: usize,
        wire: *mut c_void,
        ids: *mut c_void,
        weights: *mut c_void,
        shared: *mut c_void,
        stream: *mut c_void,
    ) -> Result<()> {
        let native_limit = match &self.backend {
            Backend::Native { reduction_plan, .. } => Some(reduction_plan.decode_rows()),
            Backend::Exl3 { .. } => None,
        };
        let Some(limit) = native_limit.filter(|&limit| rows > limit) else {
            // SAFETY: identical pointer/stream contract to `run`.
            return unsafe { self.run(layer, rows, wire, ids, weights, shared, stream) };
        };
        self.check_output(rows)?;
        let h = cuteafd_core::expert_geometry().hidden as usize;
        let wire_row_bytes = h + h / 32;
        let route_row_bytes = self.topk * 4;
        let bf16_row_bytes = h * 2;
        let out_base = self.output.buffer.ptr;
        let mut start = 0;
        while start < rows {
            let chunk = (rows - start).min(limit);
            // SAFETY: every chunk lies strictly inside the caller's `[0..rows]` slices and
            // `self.output` (checked above), ordered sequentially on `stream`.
            unsafe {
                self.run_into(
                    UsagePhase::Decode,
                    layer,
                    chunk,
                    ExpertInput::Fp8K32(wire.cast::<u8>().add(start * wire_row_bytes).cast()),
                    ids.cast::<u8>().add(start * route_row_bytes).cast(),
                    weights.cast::<u8>().add(start * route_row_bytes).cast(),
                    shared.cast::<u8>().add(start * bf16_row_bytes).cast(),
                    out_base.cast::<u8>().add(start * bf16_row_bytes).cast(),
                    stream,
                )?;
            }
            start += chunk;
        }
        Ok(())
    }

    /// As `run` for a step of `phase`, reducing directly into the consumer's output instead of copying it later. `input` is the FP8 K32 wire
    /// rows.
    ///
    /// # Safety
    /// The `run` input contract applies; `out` holds `rows * hidden` BF16 elements,
    /// is disjoint from `shared`, and remains live through all queued consumers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_into(&mut self, phase: UsagePhase, layer: LocalLayer, rows: usize, input: ExpertInput,
        ids: *mut c_void, weights: *mut c_void, shared: *mut c_void, out: *mut c_void,
        stream: *mut c_void) -> Result<()> {
        let (backbone_ids, layers, stages, states, reduction_plan) = match &mut self.backend {
            Backend::Native { ids, layers, stages, states, reduction_plan, .. } =>
                (ids, layers, stages, states, reduction_plan),
            Backend::Exl3 { executions, row_policy, programs, reduction_plan, stages, layers } => {
                let index = exl3_index(layers, *stages, layer)?;
                let h = cuteafd_core::expert_geometry().hidden as usize;
                let ExpertInput::Fp8K32(wire) = input else { anyhow::bail!("local EXL3 experts take FP8 wire rows") };
                for launch in programs.launches(phase == UsagePhase::Prefill, rows) {
                    let count = launch.len();
                    let capacities = executions.iter().map(|e| e.capacity());
                    let selected = match short_prefill_index(capacities.clone(), phase, count, *programs) {
                        Some(index) => index,
                        None => reduction_plan.execution_index(count, programs.required_capacity(*row_policy, count), capacities)?,
                    };
                    let plane = |ptr: *mut c_void, row_bytes: usize| plane_rows(CuteafdDeviceBuffer {
                        ptr, device_id: self.device, ..Default::default()
                    }, &launch, row_bytes);
                    let inputs = [plane(wire, h + h / 32), plane(ids, self.topk * 4), plane(weights, self.topk * 4)];
                    // SAFETY: the caller's inputs are complete in stream order and
                    // live until it drains; the execution's arena is exclusive to
                    // this stream, on which each launch is reduced before the next.
                    unsafe {
                        let values = executions[selected].launch_layer(index, inputs, count, stream)?;
                        self.reducer.finish(values.ptr.cast(), plane(shared, h * 2).ptr.cast(), plane(out, h * 2).ptr.cast(),
                            count as u32, true, stream)?;
                    }
                }
                return Ok(());
            }
        };
        let ExpertInput::Fp8K32(wire) = input else { anyhow::bail!("native local experts take FP8 wire rows") };
        let resident = match layer {
            LocalLayer::Backbone(n) => layers.get(resident_index(backbone_ids, n)?),
            LocalLayer::Stage(n) => stages.get(n),
        }.with_context(|| format!("local expert layer {layer:?} is not resident"))?;
        let selected = reduction_plan.execution_index(rows, rows,
            states.iter().map(|s| s.kernel.info().capacity_rows as usize))?;
        let state = &mut states[selected];
        resident.bind(&state.kernel, &mut state.slots)?;
        state.slots[0] = wire;
        state.slots[1] = ids;
        state.slots[2] = weights;
        let info = state.kernel.info();
        let args = V41ExpertLaunchArgs {
            tensors: state.slots,
            num_tokens: rows as i32,
            max_rows: info.max_rows,
            scatter_rows: (rows * self.topk) as i32,
            rows_padded: info.rows_padded,
            max_tasks: info.max_tasks,
            max_phys_tiles: info.max_phys_tiles,
            max_active_clusters: info.max_active_clusters,
            stream,
        };
        // SAFETY: slots are bound to resident weights, the initialized arena
        // and this call's inputs; the stream orders everything.
        unsafe {
            state.kernel.launch(&args)?;
            self.reducer.finish(state.slots[41].cast(), shared.cast(), out.cast(),
                rows as u32, state.kernel.accumulates_tokens(), stream)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Experts sized for 64 rows refuse 65 before the first launch, though each launch of the step would fit.
    #[test]
    fn a_step_wider_than_the_output_launches_nothing() -> Result<()> {
        use crate::shared::{experts::{exl3::fitq2::{mount_fitq2_layers, residency_for_fitq2_layer},
            rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs}}, memory::{device::Device, TEST}};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_glm54::families::glm54::{live, routed::{self, RoutedBank, RoutedRequest, GEOMETRY, PROGRAMS}, testing, Catalog};
        use cuteafd_loader_placement::{plan::{checkpoint::{CheckpointView, CoreView}, fitq_decode, fitq_prefill}, V41Exl3Layer};
        const CHILD: &str = "CUTEAFD_LOCAL_OUTPUT_CHILD";
        const HIDDEN: usize = GEOMETRY.hidden as usize;
        // The expert geometry holds for a whole process.
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::experts::exl3::local::tests::a_step_wider_than_the_output_launches_nothing", "--nocapture"])
                .env(CHILD, "1").output()?;
            ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
                "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        cuteafd_core::set_expert_geometry(GEOMETRY).map_err(|set| anyhow::anyhow!("geometry {set:?}"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 96 << 30)?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        testing::write_live(dir.path(), &[], live::three_bits);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        let routed_programs = catalog.routed_programs(&view)?;
        let programs = testing::write_programs(dir.path(), routed_programs, &[1], &[]);
        let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs: &programs, cards: 1, sparks: 0, rows: 4096,
            decode_rows: 64, prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO })?;
        let layout = dir.path().join("exl3").join(routed::package_name(routed_programs)).join("rtx-tp1");
        write_slot_programs(&layout, GEOMETRY, 1, routed_programs.class, bank.tile_order, PROGRAMS, false, 4096)?;
        let capacities = PROGRAMS.capacities(Exl3RowPolicy::Nearest, 64)?;
        let directories: Vec<_> = capacities.iter().map(|&capacity| layout.join(PROGRAMS.export(capacity))).collect();
        let modules = install_cpu_slot_modules(&directories, GEOMETRY, 1, routed_programs.class, 4)?;
        let plans = bank.card_layers(&view, 0, &[54])?.into_iter().map(|(layer, plan)| {
            let residency = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), &plan)?;
            Ok((plan, residency))
        }).collect::<Result<Vec<_>>>()?;
        let weights = Rc::new(mount_fitq2_layers(Device { library: &library, id: 0 }, &view, plans, 0, usize::MAX)?);
        let arena = Exl3Workspace::new(&library, &directories, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)?;
        let executions = directories.iter().map(|directory| {
            // SAFETY: the fake programs compute nothing.
            unsafe { Exl3Execution::with_shared_workspace(&library, weights.clone(), directory, Exl3InputFormat::Fp8K32,
                Exl3Epilogue::Sum, Some(arena.clone())) }
        }).collect::<Result<Vec<_>>>()?;
        let mut experts = LocalExperts {
            backend: Backend::Exl3 { executions, row_policy: Exl3RowPolicy::Nearest, programs: PROGRAMS,
                reduction_plan: Exl3ReductionPlan::new(&directories)?, stages: 0, layers: vec![54] },
            reducer: library.v41_local_expert_reducer()?,
            output: DeviceAllocation::new(&library, 64 * HIDDEN * 2, EXPERT_OUTPUT)?,
            topk: GEOMETRY.topk as usize, device: 0, resident_weights: 0,
        };
        let planes = [HIDDEN * 33 / 32, 32, 32, HIDDEN * 2].map(|bytes| DeviceAllocation::new(&library, 128 * bytes, TEST));
        let [wire, ids, routes, shared] = planes.each_ref().map(|plane| plane.as_ref().unwrap().buffer.ptr);
        // The launches of a step in the main library: `w` decodes the wire rows, `f` reduces them into the output.
        let step = |experts: &mut LocalExperts<'_>, decode: bool, rows: usize| -> Result<(Result<()>, String)> {
            let layer = LocalLayer::Backbone(54);
            let stream = std::ptr::null_mut();
            // SAFETY: the planes hold 128 rows, and the fake programs read nothing.
            let ran = unsafe {
                if decode { experts.run_decode(layer, rows, wire, ids, routes, shared, stream) }
                else { experts.run(layer, rows, wire, ids, routes, shared, stream) }
            };
            let took = Fixture::take_exl3_launches(&library)?.iter().map(|launch| launch.kind).collect();
            Ok((ran, took))
        };
        let refused = |(ran, took): (Result<()>, String), rows: usize| {
            assert_eq!(ran.unwrap_err().to_string(), format!("{rows} rows exceed the 64 that the local experts' output holds"));
            assert_eq!(took, "");
        };
        for decode in [false, true] {
            for rows in [1, 64] {
                let (ran, took) = step(&mut experts, decode, rows)?;
                ran?;
                assert_eq!(took, "wf", "{rows} rows");
            }
            for module in &modules { Fixture::take_exl3_launches(module)?; }
            for rows in [65, 128] { refused(step(&mut experts, decode, rows)?, rows); }
            for module in &modules { assert_eq!(Fixture::take_exl3_launches(module)?, []); }
        }
        // With room for them the same step is two launches, each reduced before the next.
        experts.output = DeviceAllocation::new(&library, 128 * HIDDEN * 2, EXPERT_OUTPUT)?;
        let (ran, took) = step(&mut experts, true, 65)?;
        ran?;
        assert_eq!(took, "wfwf");
        // The native experts split above their own limit.
        experts.output = DeviceAllocation::new(&library, 64 * HIDDEN * 2, EXPERT_OUTPUT)?;
        experts.backend = Backend::Native { ids: Vec::new(), layers: Vec::new(), stages: Vec::new(), states: Vec::new(),
            reduction_plan: crate::shared::experts::ExpertReductionPlan::new(&[(1, ()), (16, ())], 16)?,
            _scratch: DeviceAllocation::new(&library, 256, EXPERT_SCRATCH)? };
        for rows in [65, 128] { refused(step(&mut experts, true, rows)?, rows); }
        Ok(())
    }

    /// Whole-layer FITQ export selection (#587, review #1866): activations are validated on
    /// every present selected export, with or without the unused A16 prefill twins.
    #[test]
    fn whole_layer_exports_validate_activations_whatever_else_is_installed() -> Result<()> {
        let root = tempfile::tempdir()?;
        let capacities = [1u32, 128, 256, 4096];
        let write = |name: &str, activations: Option<&str>| -> Result<()> {
            let directory = root.path().join(name);
            std::fs::create_dir_all(&directory)?;
            let mut meta = serde_json::json!({"schema": "cuteafd.v41-exl3-aot.v1"});
            if let Some(activations) = activations { meta["activations"] = activations.into(); }
            Ok(std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?)
        };
        let select = |prefill| LocalExperts::exl3_exports(root.path(), &capacities, prefill);
        // No package at all, for either precision.
        assert!(select(Exl3Prefill::A16)?.is_none() && select(Exl3Prefill::A8)?.is_none());
        // An A8-only installation: the selected exports without the unused A16 prefill twins.
        for name in ["m1", "m128"] { write(name, None)?; }
        for name in ["m256-a8", "m4096-a8"] { write(name, Some("a8"))?; }
        let names = |directories: Vec<std::path::PathBuf>| directories.iter()
            .map(|d| d.file_name().unwrap().to_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!(names(select(Exl3Prefill::A8)?.unwrap()), ["m1", "m128", "m256-a8", "m4096-a8"]);
        assert!(select(Exl3Prefill::A16)?.is_none());
        // An A16 manifest under an A8 directory is refused even though the A16 twins are absent.
        write("m256-a8", None)?;
        let error = format!("{:#}", select(Exl3Prefill::A8).unwrap_err());
        assert!(error.contains("m256-a8") && error.contains("activations"), "{error}");
        write("m256-a8", Some("a8"))?;
        // A mislabeled present export is rejected even when another selected export is missing
        // (review #1872): the install is malformed, not absent, so no fallback is taken.
        write("m256-a8", None)?;
        std::fs::remove_dir_all(root.path().join("m4096-a8"))?;
        let error = format!("{:#}", select(Exl3Prefill::A8).unwrap_err());
        assert!(error.contains("m256-a8") && error.contains("activations"), "{error}");
        std::fs::write(root.path().join("m256-a8/v41_exl3.json"), b"{not json")?;
        assert!(format!("{:#}", select(Exl3Prefill::A8).unwrap_err()).contains("m256-a8"));
        // With the present exports valid, the same ordinary gap means the package is absent.
        write("m256-a8", Some("a8"))?;
        assert!(select(Exl3Prefill::A8)?.is_none());
        write("m4096-a8", Some("a8"))?;
        // The complete package: both precisions select their own exports.
        for name in ["m256", "m4096"] { write(name, None)?; }
        assert_eq!(names(select(Exl3Prefill::A16)?.unwrap()), ["m1", "m128", "m256", "m4096"]);
        assert_eq!(names(select(Exl3Prefill::A8)?.unwrap()), ["m1", "m128", "m256-a8", "m4096-a8"]);
        // An A8 manifest under an A16 directory is refused on both selections that read it.
        write("m128", Some("a8"))?;
        assert!(select(Exl3Prefill::A16).is_err() && select(Exl3Prefill::A8).is_err());
        write("m128", None)?;
        // A missing A8 sibling beside its installed A16 twin fails closed and names the opt-out.
        std::fs::remove_dir_all(root.path().join("m4096-a8"))?;
        let error = format!("{:#}", select(Exl3Prefill::A8).unwrap_err());
        assert!(error.contains("m4096-a8") && error.contains("EXL3_PREFILL=exact"), "{error}");
        select(Exl3Prefill::A16)?.unwrap();
        Ok(())
    }

    #[test]
    fn whole_layer_int8_decode_selects_a8_decode_siblings_and_fails_closed() -> Result<()> {
        use cuteafd_loader_placement::plan::{fitq_decode::RoutedPrograms, fitq_prefill::Policy};
        let root = tempfile::tempdir()?;
        let write = |name: &str, meta: serde_json::Value| -> Result<()> {
            let dir = root.path().join(name);
            std::fs::create_dir_all(&dir)?;
            Ok(std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?)
        };
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass::M, SlotKernel::A8Decode};
        let a8_decode_meta = |cap: u32| serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1",
            "capacity": cap,
            "activations": "a8",
            "a8_decode": true,
            "codebook": "fitq",
            "decode_capacity": true,
            "direct": false,
            "fitq_abi": 1,
            "bits": M.menu(),
            "native_info_version": 4,
            "fitq2_routed_layout": "option_c_input_major",
            "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": M.name(), "menu": A8Decode.menu(M),
                "fitq_code_menu": A8Decode.menu_mask(M), "tile_order": "input_major", "path": A8Decode.path()},
        });
        let a16_meta = |cap: u32| serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1",
            "capacity": cap,
        });
        for cap in [1u32, 16, 64] {
            write(&format!("m{cap}-a8-decode"), a8_decode_meta(cap))?;
            write(&format!("m{cap}"), a16_meta(cap))?;
        }
        write("m256", a16_meta(256))?;
        let int8 = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: false };
        let caps = [1u32, 16, 64, 256];
        let selected = LocalExperts::exl3_exports(root.path(), &caps, int8)?.unwrap();
        let names: Vec<_> = selected.iter().map(|d| d.file_name().unwrap().to_str().unwrap().to_owned()).collect();
        assert_eq!(names, ["m1-a8-decode", "m16-a8-decode", "m64-a8-decode", "m256"]);

        // Corrupt a8_decode flag fails closed.
        write("m16-a8-decode", a16_meta(16))?;
        assert!(LocalExperts::exl3_exports(root.path(), &caps, int8).is_err());
        write("m16-a8-decode", a8_decode_meta(16))?;

        // Missing m64-a8-decode sibling beside installed m64 twin fails closed naming EXL3_DECODE=exact.
        std::fs::remove_dir_all(root.path().join("m64-a8-decode"))?;
        let err = format!("{:#}", LocalExperts::exl3_exports(root.path(), &caps, int8).unwrap_err());
        assert!(err.contains("m64-a8-decode") && err.contains("EXL3_DECODE=exact"), "{err}");
        Ok(())
    }

    #[test]
    fn native_push_inventory_keeps_draft_stages_before_exact_backbone() -> Result<()> {
        use ExpertLayer::BackboneFull;
        assert_eq!(native_local_inventory(43, 3, &[2, 5])?, vec![
            BackboneFull { layer: 43 }, BackboneFull { layer: 44 }, BackboneFull { layer: 45 },
            BackboneFull { layer: 2 }, BackboneFull { layer: 5 }]);
        assert_eq!(native_local_inventory(43, 1, &[])?, vec![BackboneFull { layer: 43 }]);
        assert_eq!(native_local_inventory(43, 0, &[5])?, vec![BackboneFull { layer: 5 }]);
        assert!(native_local_inventory(43, 0, &[])?.is_empty());
        assert!(native_local_inventory(usize::MAX, 2, &[]).is_err());
        Ok(())
    }

    #[test]
    fn sparse_backbone_inventory_preserves_absolute_ids_and_stage_namespace() -> Result<()> {
        let ids = [2, 5, 9];
        validate_backbone(&ids, 2, 10)?;
        validate_backbone(&[], 2, 10)?; // stage-only package
        for (slot, layer) in ids.into_iter().enumerate() {
            assert_eq!(resident_index(&ids, layer)?, slot);
            assert_eq!(exl3_index(&ids, 2, LocalLayer::Backbone(layer))?, 2 + slot);
        }
        assert_eq!(exl3_index(&ids, 2, LocalLayer::Stage(0))?, 0);
        assert_eq!(exl3_index(&ids, 2, LocalLayer::Stage(1))?, 1);
        assert!(exl3_index(&ids, 2, LocalLayer::Stage(2)).is_err());
        assert_eq!(exl3_index(&[], 1, LocalLayer::Stage(0))?, 0);
        assert!(exl3_index(&[], 1, LocalLayer::Backbone(0)).is_err());
        for absent in [0, 3, 4, 6, 8, 10] { assert!(resident_index(&ids, absent).is_err()); }
        for invalid in [&[2, 2][..], &[5, 2][..], &[1, 5][..], &[2, 10][..]] {
            assert!(validate_backbone(invalid, 2, 10).is_err());
        }
        Ok(())
    }

    #[test]
    fn missing_exl3_manifest_names_the_resolved_path() -> Result<()> {
        let root = tempfile::tempdir_in(std::env::current_dir()?)?;
        let directory = root.path().join("exl3/exl3-qwen4-k45/rtx-tp1/m256");
        let manifest = directory.join("v41_exl3.json");
        let error = require_exl3_manifest(&directory).unwrap_err();
        assert_eq!(error.to_string(), format!("EXL3 package manifest not found: {}", manifest.display()));
        std::fs::create_dir_all(&directory)?;
        std::fs::write(manifest, b"{}")?;
        require_exl3_manifest(&directory)
    }
}
