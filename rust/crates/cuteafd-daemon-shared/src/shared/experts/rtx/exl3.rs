//! Shared EXL3 whole/TP2 execution: FP32 token sums, without finish or re-quantization.
pub mod fitq2;
pub mod glmf_fitq2;
use super::native::{output_bytes, validate_layers, RankCompletion};
use super::{ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxSelectionPolicy, RtxShard};
use crate::shared::experts::{
    exl3::{
        execution::{
            plane_rows, Exl3Epilogue, Exl3Execution, Exl3InputFormat, Exl3Modules, Exl3Prefill, Exl3ReductionPlan,
            Exl3RowPolicy, Exl3Workspace, Exl3WorkspaceAlign,
        },
        Exl3Weights,
    },
    layer::ExpertLayer,
};
use crate::shared::memory::device::{Allocation, Device, DeviceOwner, Event, Stream};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{expert_geometry, ExpertGeometry};
use cuteafd_ffi::{expert_usage::UsagePhase, CuteafdDeviceBuffer};
use cuteafd_loader_placement::plan::{fitq_decode::RoutedPrograms, fitq_prefill::Policy};
use std::{
    ffi::c_void,
    path::{Path, PathBuf},
    rc::Rc,
};
use crate::shared::memory::Tag;

/// One expert package on a lane, and the lane's layers that run its programs.
#[derive(Clone)]
pub(super) struct LanePackage {
    pub geometry: ExpertGeometry,
    pub package: PathBuf,
    /// Ascending indices into the lane's layers.
    pub members: Vec<usize>,
    /// Which of the package's exports these layers bind.
    pub exports: PackageExports,
}

/// Which exports of an expert package a rank binds: the ragged (`-ragged`) siblings (`#1537`), and only the programs
/// decode runs (#1659).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PackageExports {
    pub ragged: bool,
    pub decode_only: bool,
}

impl From<&cuteafd_core::ExpertPackage> for PackageExports {
    fn from(entry: &cuteafd_core::ExpertPackage) -> Self {
        Self { ragged: entry.ragged, decode_only: entry.decode_only }
    }
}

impl LanePackage {
    /// The one package of a lane whose `layers` layers all run the same programs.
    pub(super) fn only(geometry: ExpertGeometry, package: &Path, layers: usize) -> Vec<Self> {
        vec![Self { geometry, package: package.to_owned(), members: (0..layers).collect(), exports: PackageExports::default() }]
    }

    /// Of the deployment's `entries`, those with one of the lane's `layers`, each with its layers. An entry without a
    /// layer here binds no program and allocates nothing.
    pub(super) fn held(entries: &[cuteafd_core::ExpertPackage], layers: &[usize]) -> Vec<Self> {
        cuteafd_core::ExpertPackage::held(entries, layers).into_iter()
            .map(|(entry, members)| Self {
                geometry: entry.geometry,
                package: entry.package.clone(),
                members,
                exports: entry.into(),
            })
            .collect()
    }
}

/// Exclusive to one rank's serialized stream; all capacities of all packages share one scratch arena.
pub struct Exl3Tp2<'a> {
    completion: RankCompletion<Event<'a>>,
    device: Device<'a>,
    rank: u8,
    shard: RtxShard,
    layers: Vec<usize>,
    geometry: ExpertGeometry,
    row_policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy,
    /// By package, as `packages` and `executions`.
    reduction_plans: Vec<Option<Exl3ReductionPlan>>,
    packages: Vec<LanePackage>,
    prefill: Exl3Prefill,
    max_rows: usize,
    workspace_bytes: usize,
    /// By package, then by capacity.
    executions: Option<DeviceOwner<'a, Vec<Vec<Exl3Execution<'a>>>>>,
    weights: Rc<DeviceOwner<'a, Rc<Vec<Exl3Weights<'a>>>>>,
    output: Option<Allocation<'a>>,
    /// Takes the launches of a rank without programs.
    #[cfg(any(test, feature = "test-support"))]
    recorded: Option<RecordedLaunches>,
}

/// What a rank without programs was asked for: layer, rows, phase, and its rows, route ids and route weights.
#[cfg(any(test, feature = "test-support"))]
pub type RecordedLaunches = Rc<std::cell::RefCell<Vec<(usize, usize, UsagePhase, [usize; 3])>>>;

#[derive(Clone)]
pub struct Exl3Tp2Weights<'a> {
    device: Device<'a>,
    rank: u8,
    shard: RtxShard,
    layers: Vec<usize>,
    geometry: ExpertGeometry,
    row_policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy,
    packages: Vec<LanePackage>,
    prefill: Exl3Prefill,
    max_rows: usize,
    workspace_bytes: usize,
    weights: Rc<DeviceOwner<'a, Rc<Vec<Exl3Weights<'a>>>>>,
}

impl<'a> Exl3Tp2Weights<'a> {
    /// How many expert packages the lanes of these weights bind.
    pub fn expert_packages(&self) -> usize {
        self.packages.len()
    }
    pub fn device(&self) -> Device<'a> {
        self.device
    }
    pub fn layers(&self) -> &[usize] {
        &self.layers
    }
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }
    pub fn execution(&self) -> Result<Exl3Tp2<'a>> {
        self.execution_with_modules(None)
    }
    pub(crate) fn selection(&self) -> RtxSelectionPolicy { self.selection }
    /// The routed prefill these weights were admitted with; every lane built from them runs it.
    pub fn prefill(&self) -> Exl3Prefill {
        self.prefill
    }

    /// A separately owned full-width draft weight set, using the same token-sum
    /// executor as a whole target layer without coupling their retirement.
    pub fn draft(device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path, stage: usize, max_rows: usize, budget: usize,
        pushed: Option<Vec<Exl3Weights<'a>>>) -> Result<Self> {
        let geometry = expert_geometry();
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        let selection = RtxSelectionPolicy::CanonicalDecode;
        validate_whole_package(package, max_rows, row_policy, selection, geometry, Exl3Prefill::A16)?;
        let layer = ExpertLayer::Dspark { stage };
        let layout = crate::shared::experts::weight_layout::layout(device.id, "exl3",
            crate::shared::experts::exl3::regions(catalog, [layer])?)?;
        let workspace_bytes = Exl3Tp2::whole_workspace_bytes(package, max_rows, geometry, selection)?;
        crate::shared::experts::weight_layout::admit(&layout, 0, workspace_bytes, budget)?;
        let weights = device.own(|| {
            let weights = match pushed {
                Some(weights) => weights,
                None => {
                    let arena = crate::shared::experts::exl3::arena(device, catalog, [layer])?;
                    vec![Exl3Weights::load_into(device.library, catalog, layer, budget, &arena)?]
                }
            };
            ensure!(weights.len() == 1 && matches!(weights[0].layout.layer, cuteafd_loader_placement::V41Exl3Layer::Dspark(actual) if actual == stage)
                && weights[0].layout.world == 1 && weights[0].layout.rank == 0,
                "draft EXL3 weight set differs from admitted stage");
            Ok(Rc::new(weights))
        })?;
        Ok(Self { device, rank: 0, shard: RtxShard::Whole,
            layers: vec![catalog.routed_experts().layers + stage], geometry, row_policy, selection,
            packages: LanePackage::only(geometry, package, 1), prefill: Exl3Prefill::A16, max_rows, workspace_bytes,
            weights: Rc::new(weights) })
    }
    /// Bind all draft stages on one rank to one serialized EXL3 execution workspace.
    /// Each stage's immutable planes live in its admitted view of the enclosing draft arena.
    /// `geometry` is the drafter's own: its expert count and top-k may differ from the target's
    /// (V4.1), while the rows and the expert program are the target's.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_regions(device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        geometry: ExpertGeometry, package: &Path, rank: usize, ranks: usize, regions: &[String], max_rows: usize,
        selection: RtxSelectionPolicy,
        arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>) -> Result<Self> {
        ensure!(catalog.routed_experts().geometry()? == expert_geometry() && matches!(ranks, 1 | 2) && rank < ranks
            && !regions.is_empty(), "draft EXL3 rank or geometry mismatch");
        check_draft_geometry(*catalog.routed_experts(), geometry, regions.len())?;
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        let shard = if ranks == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } };
        validate_shard_package(package, max_rows, row_policy, selection, geometry,
            u64::from(geometry.intermediate) / ranks as u64, Exl3Prefill::A16)?;
        let workspace_bytes = Exl3Tp2::workspace_bytes_for_selection_aligned(package, geometry.hidden as usize,
            max_rows, row_policy, selection, Exl3Tp2::input_format_for(geometry), Exl3Prefill::A16,
            Exl3WorkspaceAlign::for_rtx_geometry(geometry))?;
        let weights = device.own(|| {
            let mut weights = Vec::with_capacity(regions.len());
            for (stage, region) in regions.iter().enumerate() {
                let layer = if ranks == 1 { ExpertLayer::Dspark { stage } } else { ExpertLayer::DsparkTp2 { stage, rank } };
                let bytes = arena.layout().view(region).context("draft expert stage requires an admitted region")?.bytes();
                weights.push(Exl3Weights::load_named_region(device.library, catalog, layer, bytes, arena, region)?);
            }
            Ok(Rc::new(weights))
        })?;
        Ok(Self { device, rank: rank as u8, shard, layers: (0..regions.len()).collect(), geometry, row_policy,
            selection, packages: LanePackage::only(geometry, package, regions.len()), prefill: Exl3Prefill::A16, max_rows,
            workspace_bytes, weights: Rc::new(weights) })
    }

    /// The same resident weights admitted at another row capacity: lanes built
    /// from it select packages, workspace and output at `max_rows`.
    pub fn with_max_rows(&self, max_rows: usize) -> Result<Self> {
        let packages: Vec<(&Path, PackageExports)> = self
            .packages
            .iter()
            .map(|package| (package.package.as_path(), package.exports))
            .collect();
        let [scratch, output] = Exl3Tp2::allocation_sizes_for_package_specs(&packages, self.geometry.hidden as usize,
            max_rows, self.row_policy, self.selection, Exl3Tp2::input_format_for(self.geometry), self.prefill,
            Exl3WorkspaceAlign::for_rtx_geometry(self.geometry))?;
        let workspace_bytes = scratch.checked_add(output).context("EXL3 TP2 workspace overflow")?;
        Ok(Self { max_rows, workspace_bytes, ..self.clone() })
    }
    pub fn execution_with_modules(&self, modules: Option<Vec<Exl3Modules<'a>>>) -> Result<Exl3Tp2<'a>> {
        self.execution_with_serial(modules, None)
    }

    /// # Safety
    /// This binding and every other user of the arena serialize on its stream,
    /// including graph replay. Independent weight sets retain their own backing.
    pub unsafe fn execution_serial(&self, arena: Rc<Exl3Workspace<'a>>, stream: *mut c_void)
        -> Result<Exl3Tp2<'a>> {
        self.execution_with_serial(None, Some((arena, stream)))
    }

    fn execution_with_serial(&self, modules: Option<Vec<Exl3Modules<'a>>>,
        serial: Option<(Rc<Exl3Workspace<'a>>, *mut c_void)>) -> Result<Exl3Tp2<'a>> {
        let reduction_plans = self.packages.iter().map(|package| Ok(match self.selection {
            RtxSelectionPolicy::FirstCapacity | RtxSelectionPolicy::FixedCapacity => None,
            RtxSelectionPolicy::CanonicalDecode | RtxSelectionPolicy::Int8Decode | RtxSelectionPolicy::C6Decode => Some(Exl3ReductionPlan::new(
                &selected_directories_for(&package.package, self.max_rows, self.row_policy, self.selection, self.prefill, package.exports)?)?),
        })).collect::<Result<_>>()?;
        let mut lane = Exl3Tp2 {
            completion: RankCompletion::new(Event::new(self.device)?),
            device: self.device,
            rank: self.rank,
            shard: self.shard,
            layers: self.layers.clone(),
            geometry: self.geometry,
            row_policy: self.row_policy,
            selection: self.selection,
            reduction_plans,
            packages: self.packages.clone(),
            prefill: self.prefill,
            max_rows: self.max_rows,
            workspace_bytes: self.workspace_bytes,
            executions: None,
            weights: self.weights.clone(),
            output: None,
            #[cfg(any(test, feature = "test-support"))]
            recorded: None,
        };
        lane.initialize_lane_with_serial(modules, serial)?;
        Ok(lane)
    }
}

fn check_draft_geometry(checkpoint: cuteafd_loader_io::RoutedExpertShape, draft: ExpertGeometry,
    stages: usize) -> Result<()> {
    let target = checkpoint.geometry()?;
    ensure!(draft.hidden == target.hidden && draft.intermediate == target.intermediate
        && draft.activation == target.activation && draft.experts as usize == checkpoint.draft_experts
        && (1..=target.topk).contains(&draft.topk) && stages <= checkpoint.draft_stages,
        "draft EXL3 geometry {} over {stages} stages differs from the checkpoint's drafter", draft.key());
    Ok(())
}

fn load_layer_pairs<T, W>(
    mut ranks: [T; 2],
    layers: Vec<usize>,
    mut load: impl FnMut(usize) -> Result<[W; 2]>,
    mut publish: impl FnMut(&mut T, W, usize) -> Result<()>,
) -> Result<[T; 2]> {
    for layer in layers {
        let pair = load(layer)?;
        for (rank, weight) in pair.into_iter().enumerate() {
            publish(&mut ranks[rank], weight, rank)?;
        }
    }
    Ok(ranks)
}

/// The programs a lane of `selection` runs, by capacity.
fn programs(selection: RtxSelectionPolicy, prefill: Exl3Prefill) -> RoutedPrograms {
    let policy = |int8: bool| if int8 { Policy::Int8 } else { Policy::Exact };
    RoutedPrograms { prefill: policy(prefill == Exl3Prefill::A8), decode: policy(selection == RtxSelectionPolicy::Int8Decode),
        c6_decode: selection == RtxSelectionPolicy::C6Decode }
}

fn select_group_rows_index(
    capacities: &[usize],
    rows: usize,
    max_rows: usize,
    row_policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy,
    prefill: Exl3Prefill,
) -> Result<usize> {
    ensure!(rows <= max_rows, "invalid EXL3 TP2 grouping row count");
    if rows == 0 || selection == RtxSelectionPolicy::FixedCapacity {
        capacities.len().checked_sub(1)
    } else {
        let required = programs(selection, prefill).required_capacity(row_policy, rows);
        capacities.iter().position(|&capacity| capacity >= required)
    }
    .context("no EXL3 TP2 capacity for this many rows")
}

/// The execution of a prefill step whose row count alone would pick an INT8 decode program, where the launch prefills at
/// 16 bits and the executor binds a prefill capacity ([`RoutedPrograms::short_prefill_capacity`]).
pub(in crate::shared::experts) fn short_prefill_index(mut capacities: impl Iterator<Item = usize>, phase: UsagePhase, rows: usize,
    programs: RoutedPrograms) -> Option<usize> {
    let least = programs.short_prefill_capacity(rows).filter(|_| phase == UsagePhase::Prefill)?;
    capacities.position(|capacity| capacity >= least)
}

/// The execution of one launch of `rows` rows of a `phase` step on a lane that binds `capacities`.
fn launch_index(capacities: impl Iterator<Item = usize> + Clone, plan: Option<&Exl3ReductionPlan>, selection: RtxSelectionPolicy,
    prefill: Exl3Prefill, row_policy: Exl3RowPolicy, phase: UsagePhase, rows: usize) -> Result<usize> {
    let programs = programs(selection, prefill);
    if let Some(index) = short_prefill_index(capacities.clone(), phase, rows, programs) { return Ok(index); }
    let required = programs.required_capacity(row_policy, rows);
    selection.execution_index(rows, required, capacities.clone(),
        || plan.context("missing canonical EXL3 plan")?.execution_index(rows, required, capacities))
}

/// The first package of a lane that binds every capacity of the lane; the others may be decode-only.
fn widest_package<T>(packages: &[Vec<T>]) -> usize {
    (0..packages.len()).rev().max_by_key(|&package| packages[package].len()).expect("an EXL3 rank has an expert package")
}

/// One step for each of a lane's `capacities`, as wide as its program holds. Those above the decode rows are prefill
/// steps: a lane of 65 to 128 rows binds m256 beside its INT8 decode programs, and no decode step of its runs that.
fn prime_steps(capacities: impl Iterator<Item = usize>, rows: usize) -> Vec<(UsagePhase, usize)> {
    capacities.map(|capacity| {
        let phase = if capacity > Exl3Prefill::DECODE_ROWS as usize { UsagePhase::Prefill } else { UsagePhase::Decode };
        (phase, capacity.min(rows))
    }).collect()
}

fn selected_capacities(
    max_rows: usize,
    row_policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy,
) -> Result<Vec<u32>> {
    if selection == RtxSelectionPolicy::FirstCapacity {
        // Every capacity up to the first at or above the required rows, on the
        // EXL3 ladder (which also carries the 2048/2752 prefill units).
        let required = row_policy.required_capacity(max_rows);
        anyhow::ensure!((1..=4096).contains(&required), "invalid EXL3 rank capacity");
        let ladder = cuteafd_core::EXL3_CAPACITIES;
        let compiled = ladder.into_iter().find(|&c| c as usize >= required).unwrap_or(4096);
        let mut capacities: Vec<u32> = ladder.into_iter().filter(|&c| c <= compiled).collect();
        if row_policy == Exl3RowPolicy::GlmFlashK64 {
            capacities.retain(|&capacity| capacity != 16);
        }
        Ok(capacities)
    } else {
        programs(selection, Exl3Prefill::A16).capacities(row_policy, max_rows)
    }
}

fn selected_directories(
    package: &Path,
    max_rows: usize,
    row_policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy,
    prefill: Exl3Prefill,
) -> Result<Vec<PathBuf>> {
    selected_directories_for(package, max_rows, row_policy, selection, prefill, PackageExports::default())
}

pub(super) fn selected_directories_for(
    package: &Path,
    max_rows: usize,
    row_policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy,
    prefill: Exl3Prefill,
    exports: PackageExports,
) -> Result<Vec<PathBuf>> {
    Ok(package_capacities(max_rows, row_policy, selection, prefill, exports)?
        .into_iter()
        .map(|capacity| package.join(programs(selection, prefill).export_for(capacity, exports.ragged)))
        .collect())
}

/// [`selected_capacities`] of one package, without the prefill programs a decode-only package never runs.
fn package_capacities(max_rows: usize, row_policy: Exl3RowPolicy, selection: RtxSelectionPolicy, prefill: Exl3Prefill,
    exports: PackageExports) -> Result<Vec<u32>> {
    if !exports.decode_only { return selected_capacities(max_rows, row_policy, selection); }
    ensure!(selection != RtxSelectionPolicy::FirstCapacity, "EXL3 rank without decode programs binds a decode-only package");
    programs(selection, prefill).package_capacities(row_policy, max_rows, true)
}

fn validate_whole_package(package: &Path, rows: usize, policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy, geometry: ExpertGeometry, prefill: Exl3Prefill) -> Result<()> {
    validate_shard_package(package, rows, policy, selection, geometry, geometry.intermediate as u64, prefill)
}

fn validate_shard_package(package: &Path, rows: usize, policy: Exl3RowPolicy,
    selection: RtxSelectionPolicy, geometry: ExpertGeometry, intermediate: u64, prefill: Exl3Prefill) -> Result<()> {
    let package_name = package.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).unwrap_or("");
    let expected_codebook = [cuteafd_loader_io::Exl3Codebook::Mul1, cuteafd_loader_io::Exl3Codebook::FitqF32].into_iter()
        .find(|codebook| package_name.ends_with(codebook.package_suffix()))
        .unwrap_or(cuteafd_loader_io::Exl3Codebook::Mcg);
    let mut package_book = None;
    for (path, capacity) in selected_directories(package, rows, policy, selection, prefill)?.into_iter()
        .zip(selected_capacities(rows, policy, selection)?) {
        let meta: serde_json::Value = serde_json::from_slice(
            &crate::shared::experts::exl3::read_export_manifest_bytes(&path, Some(expected_codebook))?
        )?;
        // The directory suffix identifies FITQ only. Its exports must agree on
        // scale width, then dispatch compares that width to the actual residency.
        let book = if expected_codebook.is_fitq() {
            cuteafd_loader_io::Exl3Codebook::fitq_export(meta["fitq_abi"].as_u64())?
        } else { expected_codebook };
        package_book.get_or_insert(book).check_aot_manifest(&meta)?;
        programs(selection, prefill).check_export(capacity, &meta).with_context(|| path.display().to_string())?;
        ensure!(meta["hidden"].as_u64() == Some(geometry.hidden as u64)
            && meta["intermediate"].as_u64() == Some(intermediate)
            && meta["experts"].as_u64() == Some(geometry.experts as u64)
            && meta["top_k"].as_u64() == Some(geometry.topk as u64)
            && meta["output_dtype"].as_str() == Some("fp32"),
            "EXL3 shard package geometry/output differs from selected experts");
        let activation = geometry.activation();
        ensure!(!matches!(activation, cuteafd_core::FfnActivation::SiluFp32Once),
            "per-layer EXL3 activation bank is not yet installed");
        let activation = activation.exl3_manifest_name();
        // The exporter omits the activation key only for its ordinary SiLU default.
        let exported_activation = match meta.get("activation") {
            None => Some("silu"),
            Some(value) => value.as_str(),
        };
        ensure!(exported_activation == Some(activation),
            "EXL3 shard package activation differs from checkpoint geometry; rebuild exports for {activation}");
    }
    Ok(())
}

impl<'a> Exl3Tp2<'a> {
    /// Preserve the native/V4.1 input quantization; missing manifest input_format
    /// means the package reconstructs BF16 from these FP8 K32 wire rows.
    pub fn input_format_for(geometry: ExpertGeometry) -> Exl3InputFormat {
        if geometry.exl3_bf16_input() {
            // ERNIE's target latent projection and Qwen4 MoE's routed block take BF16
            // token rows (no FP8 wire program), and the routed sum stays FP32.
            Exl3InputFormat::Bf16
        } else {
            Exl3InputFormat::Fp8K32
        }
    }
    /// Shared max-sized scratch plus each unique capacity's private state/LUT
    /// and wire reconstruction, then one FP32 `[max_rows, hidden]` output.
    pub fn workspace_bytes_for(
        package: &Path,
        hidden: usize,
        max_rows: usize,
        prefill: Exl3Prefill,
    ) -> Result<usize> {
        Self::workspace_bytes_for_policy(package, hidden, max_rows, Exl3RowPolicy::active(), prefill)
    }

    fn workspace_bytes_for_policy(
        package: &Path,
        hidden: usize,
        max_rows: usize,
        row_policy: Exl3RowPolicy,
        prefill: Exl3Prefill,
    ) -> Result<usize> {
        Self::workspace_bytes_for_selection(
            package,
            hidden,
            max_rows,
            row_policy,
            RtxSelectionPolicy::CanonicalDecode,
            Self::input_format_for(expert_geometry()),
            prefill,
        )
    }

    pub fn workspace_bytes_for_selection(
        package: &Path,
        hidden: usize,
        max_rows: usize,
        row_policy: Exl3RowPolicy,
        selection: RtxSelectionPolicy,
        format: Exl3InputFormat,
        prefill: Exl3Prefill,
    ) -> Result<usize> {
        Self::workspace_bytes_for_selection_aligned(
            package,
            hidden,
            max_rows,
            row_policy,
            selection,
            format,
            prefill,
            Exl3WorkspaceAlign::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn workspace_bytes_for_selection_aligned(
        package: &Path,
        hidden: usize,
        max_rows: usize,
        row_policy: Exl3RowPolicy,
        selection: RtxSelectionPolicy,
        format: Exl3InputFormat,
        prefill: Exl3Prefill,
        align: Exl3WorkspaceAlign,
    ) -> Result<usize> {
        let sizes = Self::allocation_sizes_for_selection_aligned(
            package, hidden, max_rows, row_policy, selection, format, prefill, align,
        )?;
        sizes[0].checked_add(sizes[1]).context("EXL3 TP2 workspace overflow")
    }

    /// Shared max-sized scratch (FITQ WS A8 prefill exports included, each with its
    /// private zeroed accumulator), then the FP32 token output.
    pub fn allocation_sizes_for_selection(package: &Path, hidden: usize, max_rows: usize,
        row_policy: Exl3RowPolicy, selection: RtxSelectionPolicy, format: Exl3InputFormat,
        prefill: Exl3Prefill) -> Result<[usize; 2]> {
        Self::allocation_sizes_for_selection_aligned(
            package,
            hidden,
            max_rows,
            row_policy,
            selection,
            format,
            prefill,
            Exl3WorkspaceAlign::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn allocation_sizes_for_selection_aligned(
        package: &Path,
        hidden: usize,
        max_rows: usize,
        row_policy: Exl3RowPolicy,
        selection: RtxSelectionPolicy,
        format: Exl3InputFormat,
        prefill: Exl3Prefill,
        align: Exl3WorkspaceAlign,
    ) -> Result<[usize; 2]> {
        Self::allocation_sizes_for_packages(&[package], hidden, max_rows, row_policy, selection, format, prefill, align)
    }

    /// [`Self::allocation_sizes_for_selection_aligned`] of a lane that binds the programs of every one of `packages`:
    /// the scratch all of them share once, each one's private storage, and one output.
    #[allow(clippy::too_many_arguments)]
    pub fn allocation_sizes_for_packages(
        packages: &[&Path],
        hidden: usize,
        max_rows: usize,
        row_policy: Exl3RowPolicy,
        selection: RtxSelectionPolicy,
        format: Exl3InputFormat,
        prefill: Exl3Prefill,
        align: Exl3WorkspaceAlign,
    ) -> Result<[usize; 2]> {
        let specs: Vec<_> = packages.iter().map(|&p| (p, PackageExports::default())).collect();
        Self::allocation_sizes_for_package_specs(&specs, hidden, max_rows, row_policy, selection, format, prefill, align)
    }

    /// [`Self::allocation_sizes_for_packages`] where each package entry also specifies which
    /// exports inside its directory it binds.
    #[allow(clippy::too_many_arguments)]
    pub fn allocation_sizes_for_package_specs(
        packages: &[(&Path, PackageExports)],
        hidden: usize,
        max_rows: usize,
        row_policy: Exl3RowPolicy,
        selection: RtxSelectionPolicy,
        format: Exl3InputFormat,
        prefill: Exl3Prefill,
        align: Exl3WorkspaceAlign,
    ) -> Result<[usize; 2]> {
        let paths = packages.iter().map(|&(package, exports)| {
            Self::checked_directories(package, hidden, max_rows, row_policy, selection, prefill, exports)
        }).collect::<Result<Vec<_>>>()?;
        Ok([Exl3Workspace::plan_packages(&paths, format, Exl3Epilogue::Sum, align)?,
            usize::try_from(cuteafd_loader_placement::serving_capacity::exl3_rtx_output_bytes(
                max_rows as u64, hidden as u64)?)?])
    }

    /// The exports of one package that a lane of up to `max_rows` rows binds, each checked against its record.
    fn checked_directories(package: &Path, hidden: usize, max_rows: usize, row_policy: Exl3RowPolicy,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill, exports: PackageExports) -> Result<Vec<PathBuf>> {
        let paths = selected_directories_for(package, max_rows, row_policy, selection, prefill, exports)?;
        for (path, capacity) in paths.iter().zip(package_capacities(max_rows, row_policy, selection, prefill, exports)?) {
            let metadata = path.join("v41_exl3.json");
            let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&metadata)
                .with_context(|| format!("read EXL3 TP2 workspace metadata {}", metadata.display()))?)
                .with_context(|| format!("parse EXL3 TP2 workspace metadata {}", metadata.display()))?;
            ensure!(manifest["hidden"].as_u64() == Some(hidden as u64)
                && manifest["capacity"].as_u64() == Some(u64::from(capacity)),
                "EXL3 TP2 manifest geometry/capacity mismatch");
            programs(selection, prefill).check_export_for(capacity, &manifest, exports.ragged)
                .with_context(|| format!("EXL3 TP2 workspace metadata {}", metadata.display()))?;
        }
        if matches!(selection, RtxSelectionPolicy::CanonicalDecode | RtxSelectionPolicy::Int8Decode | RtxSelectionPolicy::C6Decode) {
            Exl3ReductionPlan::new(&paths)?;
        }
        Ok(paths)
    }

    /// Loads each layer's two slices concurrently before advancing to the next
    /// layer. Published Rc/executor owners never leave the parent thread.
    pub fn load_pair(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
    ) -> Result<[Self; 2]> {
        Self::load_pair_with_packages(
            devices,
            catalog,
            expert_geometry(),
            [package; 2],
            layers,
            max_rows,
            budgets,
        )
    }

    /// Rank-specific exports support unequal complete-H128 partitions (Qwen 384/256).
    pub fn load_pair_with_packages(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        geometry: ExpertGeometry,
        packages: [&Path; 2],
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
    ) -> Result<[Self; 2]> {
        Self::load_pair_with_selection(
            devices,
            catalog,
            geometry,
            packages,
            layers,
            max_rows,
            budgets,
            RtxSelectionPolicy::CanonicalDecode,
        )
    }

    pub fn load_pair_with_selection(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        geometry: ExpertGeometry,
        packages: [&Path; 2],
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
    ) -> Result<[Self; 2]> {
        let owners = Self::load_pair_weights(
            devices, catalog, geometry, packages, layers, max_rows, budgets, selection, Exl3Prefill::A16,
        )?;
        Ok([owners[0].execution()?, owners[1].execution()?])
    }

    pub fn load_pair_weights(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        geometry: ExpertGeometry,
        packages: [&Path; 2],
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
        prefill: Exl3Prefill,
    ) -> Result<[Exl3Tp2Weights<'a>; 2]> {
        Self::pair_weights(devices, catalog, geometry, packages, layers, max_rows, budgets, selection, prefill, None)
    }

    /// As `load_pair_weights`, but publishing halves a committed push group
    /// already landed (one rank arena per GPU), under the same admission checks.
    #[allow(clippy::too_many_arguments)]
    pub fn pushed_pair_weights(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        geometry: ExpertGeometry,
        packages: [&Path; 2],
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
        prefill: Exl3Prefill,
        pushed: [Vec<Exl3Weights<'a>>; 2],
    ) -> Result<[Exl3Tp2Weights<'a>; 2]> {
        Self::pair_weights(devices, catalog, geometry, packages, layers, max_rows, budgets, selection, prefill,
            Some(pushed))
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_weights(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        geometry: ExpertGeometry,
        packages: [&Path; 2],
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
        prefill: Exl3Prefill,
        pushed: Option<[Vec<Exl3Weights<'a>>; 2]>,
    ) -> Result<[Exl3Tp2Weights<'a>; 2]> {
        let started = std::time::Instant::now();
        let label = format!(
            "experts/TP2 expert layer halves {layers:?}"
        );
        let _memory_scope = cuteafd_ffi::memory_ledger::scope_owned(&label);
        validate_layers(&layers, 0)?;
        ensure!(
            geometry == expert_geometry(),
            "EXL3 TP2 geometry differs from native process geometry"
        );
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        ensure!(
            devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library),
            "invalid EXL3 TP2 device pair"
        );
        let align = Exl3WorkspaceAlign::for_rtx_geometry(geometry);
        let workspace_bytes = [
            Self::workspace_bytes_for_selection_aligned(
                packages[0],
                geometry.hidden as usize,
                max_rows,
                row_policy,
                selection,
                Self::input_format_for(geometry),
                prefill,
                align,
            )?,
            Self::workspace_bytes_for_selection_aligned(
                packages[1],
                geometry.hidden as usize,
                max_rows,
                row_policy,
                selection,
                Self::input_format_for(geometry),
                prefill,
                align,
            )?,
        ];
        let mut remaining = [0; 2];
        for rank in 0..2 {
            remaining[rank] = budgets[rank]
                .checked_sub(workspace_bytes[rank])
                .context("EXL3 TP2 workspace exceeds budget")?;
            let plans = layers.iter().map(|&layer|
                Exl3Weights::plan(catalog, ExpertLayer::BackboneTp2 { layer, rank }))
                .collect::<Result<Vec<_>>>()?;
            let layout = crate::shared::experts::weight_layout::layout(devices[rank].id, "exl3",
                crate::shared::experts::exl3::regions(catalog,
                    layers.iter().map(|&layer| ExpertLayer::BackboneTp2 { layer, rank }))?)?;
            crate::shared::experts::weight_layout::admit(&layout,
                plans.iter().map(|p| p.device_staging_bytes).max().unwrap_or(0),
                workspace_bytes[rank], budgets[rank])?;
        }
        let unloaded = [
            devices[0].own(|| Ok(Rc::new(Vec::with_capacity(layers.len()))))?,
            devices[1].own(|| Ok(Rc::new(Vec::with_capacity(layers.len()))))?,
        ];
        let [left, right] = unloaded;
        let make = |rank: usize, weights| Exl3Tp2Weights {
            device: devices[rank],
            rank: rank as u8,
            shard: RtxShard::Tp2 { rank: rank as u8 },
            layers: layers.clone(),
            geometry,
            row_policy,
            selection,
            packages: LanePackage::only(geometry, packages[rank], layers.len()),
            prefill,
            max_rows,
            workspace_bytes: workspace_bytes[rank],
            weights: Rc::new(weights),
        };
        let ranks = [make(0, left), make(1, right)];
        let ranks = if let Some(pushed) = pushed {
            let mut ranks = ranks;
            for (rank, mut loaded) in pushed.into_iter().enumerate() {
                ensure!(loaded.len() == layers.len() && loaded.iter().zip(&layers).all(|(weight, &layer)|
                    matches!(weight.layout.layer, cuteafd_loader_placement::V41Exl3Layer::Backbone(l) if l == layer)
                    && weight.layout.rank == rank && weight.layout.world == 2),
                    "pushed EXL3 TP2 rank {rank} differs from the admitted layers");
                let resident = loaded.iter().map(|weight| weight.budget.resident_bytes).sum::<usize>();
                ensure!(resident <= remaining[rank], "pushed EXL3 TP2 rank {rank} exceeds its admitted arena");
                devices[rank].run(|| {
                    Rc::get_mut(Rc::get_mut(&mut ranks[rank].weights).expect("unpublished device owner").get_mut())
                        .expect("unpublished EXL3 rank").append(&mut loaded);
                    Ok(())
                })?;
            }
            ranks
        } else if std::env::var("CUTEAFD_TP2_SHARED_READ").as_deref() == Ok("0") {
            // SAFETY: each thread creates and drains its own fresh rank backing. No
            // pre-existing Rc arena crosses synchronized_load's boundary.
            let pair = unsafe {
                cuteafd_ffi::synchronized_load::load_pair(|rank| devices[rank].own(|| {
                    let _memory_scope = cuteafd_ffi::memory_ledger::scope_owned(&label);
                    let arena = crate::shared::experts::exl3::arena(devices[rank], catalog,
                        layers.iter().map(|&layer| ExpertLayer::BackboneTp2 { layer, rank }))?;
                    let mut remaining = remaining[rank];
                    let mut loaded = Vec::with_capacity(layers.len());
                    for &layer in &layers {
                        let weight = Exl3Weights::load_into(devices[rank].library, catalog,
                            ExpertLayer::BackboneTp2 { layer, rank }, remaining, &arena)?;
                        remaining -= weight.budget.resident_bytes;
                        loaded.push(weight);
                    }
                    Ok(loaded)
                }))
            }?;
            let mut ranks = ranks;
            for (rank, mut loaded) in pair.into_iter().enumerate() {
                devices[rank].run(|| {
                    Rc::get_mut(Rc::get_mut(&mut ranks[rank].weights).expect("unpublished device owner").get_mut())
                        .expect("unpublished EXL3 rank").append(loaded.get_mut());
                    Ok(())
                })?;
            }
            ranks
        } else {
            let pair = Exl3Weights::load_tp2_pair(devices, catalog, &layers, remaining)?;
            let mut ranks = ranks;
            for (rank, mut loaded) in pair.into_iter().enumerate() {
                devices[rank].run(|| {
                    Rc::get_mut(
                        Rc::get_mut(&mut ranks[rank].weights)
                            .expect("unpublished device owner")
                            .get_mut(),
                    )
                    .expect("unpublished EXL3 rank")
                    .append(loaded.get_mut());
                    Ok(())
                })?;
            }
            ranks
        };
        for rank in &ranks {
            tracing::info!(
                rank = rank.rank,
                device = rank.device.id,
                layers = rank.layers.len(),
                resident_bytes = rank
                    .weights
                    .iter()
                    .map(|weight| weight.budget.resident_bytes)
                    .sum::<usize>(),
                workspace_bytes = rank.workspace_bytes,
                elapsed_seconds = started.elapsed().as_secs_f64(),
                "EXL3 TP2 rank load complete"
            );
        }
        Ok(ranks)
    }

    pub fn preload_tp2_modules(device: Device<'a>, package: &Path,
        rows: usize, geometry: ExpertGeometry, selection: RtxSelectionPolicy)
        -> Result<Vec<Exl3Modules<'a>>> {
        Self::preload_tp2_modules_with_prefill(device, package, rows, geometry, selection, Exl3Prefill::A16)
    }

    /// Preload TP2 routed-expert capacity modules for the resolved `prefill` mode
    /// (`A16` or `A8`) inside `PreWeight` so their CUDA driver code residency is
    /// captured in the pre-weight memory sample.
    pub fn preload_tp2_modules_with_prefill(device: Device<'a>, package: &Path,
        rows: usize, geometry: ExpertGeometry, selection: RtxSelectionPolicy, prefill: Exl3Prefill)
        -> Result<Vec<Exl3Modules<'a>>> {
        let policy = Exl3RowPolicy::for_geometry(geometry);
        ensure!(geometry.intermediate % 2 == 0, "EXL3 TP2 intermediate is odd");
        validate_shard_package(package, rows, policy, selection, geometry, u64::from(geometry.intermediate / 2),
            prefill)?;
        Self::preload_selected_modules(device, package, rows, policy, selection, Self::input_format_for(geometry),
            prefill)
    }

    pub(super) fn preload_selected_modules_for(device: Device<'a>, package: &Path, rows: usize,
        policy: Exl3RowPolicy, selection: RtxSelectionPolicy, format: Exl3InputFormat, prefill: Exl3Prefill,
        exports: PackageExports) -> Result<Vec<Exl3Modules<'a>>> {
        device.run(|| selected_directories_for(package, rows, policy, selection, prefill, exports)?.iter().map(|path| {
            // SAFETY: sealed modules remain retained until their execution owners retire.
            unsafe { Exl3Modules::load(device.library, path, format) }
        }).collect())
    }

    pub(super) fn preload_selected_modules(device: Device<'a>, package: &Path, rows: usize,
        policy: Exl3RowPolicy, selection: RtxSelectionPolicy, format: Exl3InputFormat, prefill: Exl3Prefill)
        -> Result<Vec<Exl3Modules<'a>>> {
        Self::preload_selected_modules_for(device, package, rows, policy, selection, format, prefill, PackageExports::default())
    }

    /// Narrow a preloaded module list (which may span uniform and ragged sibling exports) to the
    /// exact ordered exports required by `entries` (for `layers`) at `(rows, selection, prefill)`.
    pub fn select_preloaded_modules_for_packages(
        mut preloaded: Vec<Exl3Modules<'a>>,
        entries: &[cuteafd_core::ExpertPackage],
        layers: &[usize],
        rows: usize,
        geometry: ExpertGeometry,
        selection: RtxSelectionPolicy,
        prefill: Exl3Prefill,
    ) -> Result<Vec<Exl3Modules<'a>>> {
        let policy = Exl3RowPolicy::for_geometry(geometry);
        let held = LanePackage::held(entries, layers);
        let mut expected = Vec::new();
        for pkg in &held {
            expected.extend(selected_directories_for(&pkg.package, rows, policy, selection, prefill, pkg.exports)?);
        }
        let mut selected = Vec::with_capacity(expected.len());
        for path in &expected {
            let pos = preloaded.iter().position(|module| module.directory() == path.as_path()).with_context(|| {
                format!("preloaded EXL3 module set missing export {}", path.display())
            })?;
            selected.push(preloaded.remove(pos));
        }
        Ok(selected)
    }

    pub fn preload_whole_modules(device: Device<'a>, package: &Path,
        rows: usize, geometry: ExpertGeometry, selection: RtxSelectionPolicy)
        -> Result<Vec<Exl3Modules<'a>>> {
        Self::preload_whole_modules_with_prefill(device, package, rows, geometry, selection, Exl3Prefill::A16)
    }

    /// Preload whole-rank routed-expert capacity modules for the resolved `prefill` mode
    /// (`A16` or `A8`) inside `PreWeight` so their CUDA driver code residency is
    /// captured in the pre-weight memory sample.
    pub fn preload_whole_modules_with_prefill(device: Device<'a>, package: &Path,
        rows: usize, geometry: ExpertGeometry, selection: RtxSelectionPolicy, prefill: Exl3Prefill)
        -> Result<Vec<Exl3Modules<'a>>> {
        let policy = Exl3RowPolicy::for_geometry(geometry);
        validate_whole_package(package, rows, policy, selection, geometry, prefill)?;
        Self::preload_selected_modules(device, package, rows, policy, selection, Self::input_format_for(geometry),
            prefill)
    }

    /// Narrow a preloaded module list (for instance preloaded for local-fallback max rows
    /// and then bound at a narrower hybrid row cap) to the exact ordered exports selected
    /// for `(package, rows, geometry, selection, prefill)`. Fails closed if any required
    /// export directory is absent.
    pub fn select_preloaded_modules(
        mut preloaded: Vec<Exl3Modules<'a>>,
        package: &Path,
        rows: usize,
        geometry: ExpertGeometry,
        selection: RtxSelectionPolicy,
        prefill: Exl3Prefill,
    ) -> Result<Vec<Exl3Modules<'a>>> {
        let policy = Exl3RowPolicy::for_geometry(geometry);
        let expected = selected_directories(package, rows, policy, selection, prefill)?;
        let mut selected = Vec::with_capacity(expected.len());
        for path in &expected {
            let pos = preloaded.iter().position(|module| module.directory() == path.as_path()).with_context(|| {
                format!("preloaded EXL3 module set missing export {}", path.display())
            })?;
            selected.push(preloaded.remove(pos));
        }
        Ok(selected)
    }

    pub fn whole_workspace_bytes(package: &Path, max_rows: usize,
        geometry: ExpertGeometry, selection: RtxSelectionPolicy) -> Result<usize> {
        Self::whole_workspace_bytes_with_prefill(package, max_rows, geometry, selection, Exl3Prefill::A16)
    }

    /// [`Self::whole_workspace_bytes`] of the exports `prefill` selects.
    pub fn whole_workspace_bytes_with_prefill(package: &Path, max_rows: usize, geometry: ExpertGeometry,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill) -> Result<usize> {
        let policy = Exl3RowPolicy::for_geometry(geometry);
        validate_whole_package(package, max_rows, policy, selection, geometry, prefill)?;
        Self::workspace_bytes_for_selection_aligned(package, geometry.hidden as usize,
            max_rows, policy, selection, Self::input_format_for(geometry), prefill,
            Exl3WorkspaceAlign::for_rtx_geometry(geometry))
    }

    /// Named physical requests for callers which reconcile each allocation.
    pub fn whole_allocation_layout(package: &Path, rows: usize, geometry: ExpertGeometry,
        selection: RtxSelectionPolicy) -> Result<Vec<(String, usize)>> {
        let out = Self::allocation_layout_for_selection(package, rows, geometry, selection, Exl3Prefill::A16)?;
        ensure!(out.iter().map(|(_, bytes)| bytes).sum::<usize>() ==
            Self::whole_workspace_bytes(package, rows, geometry, selection)?, "EXL3 named workspace total differs");
        Ok(out)
    }

    /// Physical receipt names for the selected exports, including private capacity state.
    pub fn allocation_layout_for_selection(package: &Path, rows: usize, geometry: ExpertGeometry,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill) -> Result<Vec<(String, usize)>> {
        use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout;
        let policy = Exl3RowPolicy::for_geometry(geometry);
        let directories = selected_directories(package, rows, policy, selection, prefill)?;
        let manifests = directories.iter().map(|path| -> Result<serde_json::Value> {
            Ok(serde_json::from_slice(&crate::shared::experts::exl3::read_export_manifest_bytes(path, None)?)?)
        }).collect::<Result<Vec<_>>>()?;
        let physical = Exl3WorkspaceLayout::from_manifests_with_align(
            &manifests,
            Self::input_format_for(geometry) == Exl3InputFormat::Fp8K32,
            Exl3Epilogue::Sum,
            Exl3WorkspaceAlign::for_rtx_geometry(geometry),
        )?;
        let capacities = selected_capacities(rows, policy, selection)?;
        let mut out = Exl3WorkspaceLayout::rtx_receipts(
            physical.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes)), &capacities)?
            .into_iter().map(|(name, bytes)| Ok((name, usize::try_from(bytes)?)))
            .collect::<Result<Vec<_>>>()?;
        out.push(("output".into(), output_bytes(geometry, rows)?));
        Ok(out)
    }

    /// Complete experts on one admitted device. The same capacity bindings,
    /// scratch arena and completion protocol serve both whole and TP2 shards.
    pub fn load_whole_weights(
        device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path, layers: Vec<usize>, max_rows: usize, budget: usize,
        selection: RtxSelectionPolicy,
    ) -> Result<Exl3Tp2Weights<'a>> {
        Self::whole_weights(device, catalog, package, layers, max_rows, budget, selection, Exl3Prefill::A16, None)
    }

    /// [`Self::load_whole_weights`] with a resolved routed prefill (A8 binds the
    /// `m<capacity>-a8` siblings above the decode capacities).
    #[allow(clippy::too_many_arguments)]
    pub fn load_whole_weights_with_prefill(
        device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path, layers: Vec<usize>, max_rows: usize, budget: usize,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill,
    ) -> Result<Exl3Tp2Weights<'a>> {
        Self::whole_weights(device, catalog, package, layers, max_rows, budget, selection, prefill, None)
    }

    /// [`Self::pushed_whole_weights`] with a resolved routed prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn pushed_whole_weights_with_prefill(
        device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path, layers: Vec<usize>, max_rows: usize, budget: usize,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill, pushed: Vec<Exl3Weights<'a>>,
    ) -> Result<Exl3Tp2Weights<'a>> {
        Self::whole_weights(device, catalog, package, layers, max_rows, budget, selection, prefill, Some(pushed))
    }

    /// Binds committed whole-layer payloads with the mount path's package and admission checks.
    #[allow(clippy::too_many_arguments)]
    pub fn pushed_whole_weights(
        device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path, layers: Vec<usize>, max_rows: usize, budget: usize,
        selection: RtxSelectionPolicy, pushed: Vec<Exl3Weights<'a>>,
    ) -> Result<Exl3Tp2Weights<'a>> {
        Self::whole_weights(device, catalog, package, layers, max_rows, budget, selection, Exl3Prefill::A16,
            Some(pushed))
    }

    #[allow(clippy::too_many_arguments)]
    fn whole_weights(
        device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path, layers: Vec<usize>, max_rows: usize, budget: usize,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill, pushed: Option<Vec<Exl3Weights<'a>>>,
    ) -> Result<Exl3Tp2Weights<'a>> {
        validate_layers(&layers, 0)?;
        let geometry = expert_geometry();
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        let workspace_bytes = Self::workspace_bytes_for_selection_aligned(package,
            geometry.hidden as usize, max_rows, row_policy, selection, Self::input_format_for(geometry),
            prefill, Exl3WorkspaceAlign::for_rtx_geometry(geometry))?;
        validate_whole_package(package, max_rows, row_policy, selection, geometry, prefill)?;
        let plans = layers.iter().map(|&layer| Exl3Weights::plan(catalog,
            ExpertLayer::BackboneFull { layer })).collect::<Result<Vec<_>>>()?;
        let layout = crate::shared::experts::weight_layout::layout(device.id, "exl3",
            crate::shared::experts::exl3::regions(catalog,
                layers.iter().map(|&layer| ExpertLayer::BackboneFull { layer }))?)?;
        crate::shared::experts::weight_layout::admit(&layout,
            plans.iter().map(|p| p.device_staging_bytes).max().unwrap_or(0), workspace_bytes, budget)?;
        let label = format!("experts/whole expert layers {layers:?}");
        let weights = device.own(|| {
            let _scope = cuteafd_ffi::memory_ledger::scope_owned(&label);
            let weights = match pushed {
                Some(weights) => {
                    ensure!(weights.len() == plans.len() && weights.iter().zip(&layers).zip(&plans)
                        .all(|((weight, &layer), plan)|
                            matches!(weight.layout.layer, cuteafd_loader_placement::V41Exl3Layer::Backbone(id) if id == layer)
                            && weight.layout.world == 1 && weight.layout.rank == 0
                            && weight.budget.resident_bytes == plan.resident_bytes),
                        "pushed whole EXL3 weights differ from the admitted inventory and footprint");
                    weights
                }
                None => {
                    let arena = crate::shared::experts::exl3::arena(device, catalog,
                        layers.iter().map(|&layer| ExpertLayer::BackboneFull { layer }))?;
                    let mut weights = Vec::with_capacity(layers.len());
                    let mut remaining = budget.checked_sub(workspace_bytes).context("EXL3 whole workspace exceeds budget")?;
                    for &layer in &layers {
                        let weight = Exl3Weights::load_into(device.library, catalog,
                            ExpertLayer::BackboneFull { layer }, remaining, &arena)?;
                        remaining -= weight.budget.resident_bytes;
                        weights.push(weight);
                    }
                    weights
                }
            };
            Ok(Rc::new(weights))
        })?;
        let packages = LanePackage::only(geometry, package, layers.len());
        Ok(Exl3Tp2Weights { device, rank: 0, shard: RtxShard::Whole, layers, geometry,
            row_policy, selection, packages, prefill, max_rows,
            workspace_bytes, weights: Rc::new(weights) })
    }

    fn initialize_lane(&mut self, modules: Option<Vec<Exl3Modules<'a>>>) -> Result<()> {
        self.initialize_lane_with_serial(modules, None)
    }

    fn initialize_lane_with_serial(&mut self, modules: Option<Vec<Exl3Modules<'a>>>,
        serial: Option<(Rc<Exl3Workspace<'a>>, *mut c_void)>) -> Result<()> {
        // By package; preloaded modules come in the same order, package after package.
        let paths = self.packages.iter().map(|package| selected_directories_for(
            &package.package,
            self.max_rows,
            self.row_policy,
            self.selection,
            self.prefill,
            package.exports,
        )).collect::<Result<Vec<_>>>()?;
        let exports = paths.iter().map(Vec::len).sum::<usize>();
        if let Some(preloaded) = &modules {
            ensure!(preloaded.len() == exports, "EXL3 TP2 preload capacity count differs");
            for (module, expected) in preloaded.iter().zip(paths.iter().flatten()) {
                ensure!(
                    module.directory() == expected.as_path(),
                    "preloaded EXL3 module export {} differs from lane export {}",
                    module.directory().display(),
                    expected.display(),
                );
            }
        }
        let align = Exl3WorkspaceAlign::for_rtx_geometry(self.geometry);
        self.executions = Some(self.device.own(|| {
            let arena = match &serial {
                Some((arena, _)) => arena.clone(),
                None => Exl3Workspace::for_packages(self.device.library, &paths, Self::input_format_for(self.geometry), Exl3Epilogue::Sum, align)?,
            };
            let modules = match modules {
                Some(modules) => modules,
                None => paths.iter().flatten().map(|path| {
                    // SAFETY: these are the same trusted pinned packages used for binding.
                    unsafe { Exl3Modules::load(self.device.library, path, Self::input_format_for(self.geometry)) }
                }).collect::<Result<Vec<_>>>()?,
            };
            ensure!(modules.len() == exports, "EXL3 TP2 preload capacity count differs");
            let mut modules = modules.into_iter();
            let bound = self.packages.iter().map(|package| package_capacities(self.max_rows, self.row_policy,
                self.selection, self.prefill, package.exports)?.into_iter().zip(modules.by_ref())
                .map(|(capacity, modules)| {
                    // SAFETY: trusted pinned packages; capacities and packages serialize on the rank stream.
                    let execution = unsafe {
                        Exl3Execution::with_package(
                            self.device.library,
                            self.weights.get().clone(),
                            package.members.clone(),
                            package.geometry,
                            modules,
                            Exl3Epilogue::Sum,
                            arena.clone(),
                        )?
                    };
                    crate::shared::inventory::startup_probe(
                        self.device.library,
                        &[self.device.id],
                        &format!("exl3-package-m{capacity}"),
                        Default::default(),
                    )?;
                    ensure!(
                        execution.capacity() == capacity as usize
                            && execution.output_element_bytes() == 4,
                        "EXL3 TP2 requires matching capacity and FP32 token sums"
                    );
                    Ok(execution)
                })
                .collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?;
            // The lane tells its callers one grouping per row count, whichever layer they mean. A decode-only package
            // binds the first capacities of the others.
            let all = widest_package(&bound);
            for (package, executions) in self.packages.iter().zip(&bound) {
                ensure!(executions.iter().zip(&bound[all]).all(|(one, other)|
                        (one.capacity(), one.group_rows()) == (other.capacity(), other.group_rows())),
                    "expert package {} groups its routes differently from {}", package.package.display(),
                    self.packages[all].package.display());
            }
            Ok(bound)
        })?);
        let bytes = output_bytes(self.geometry, self.max_rows)?;
        self.output = Some(match serial {
            Some((arena, stream)) => self.device.run(|| arena.serial_output(self.device.library, stream, bytes))?,
            None => Allocation::new(self.device, bytes, Tag::workspace("experts/rtx-exl3-output"))?,
        });
        Ok(())
    }

    pub fn immutable_weights(&self) -> Exl3Tp2Weights<'a> {
        Exl3Tp2Weights {
            device: self.device,
            rank: self.rank,
            shard: self.shard,
            layers: self.layers.clone(),
            geometry: self.geometry,
            row_policy: self.row_policy,
            selection: self.selection,
            packages: self.packages.clone(),
            prefill: self.prefill,
            max_rows: self.max_rows,
            workspace_bytes: self.workspace_bytes,
            weights: self.weights.clone(),
        }
    }

    pub fn fork_lane(&self) -> Result<Self> {
        self.immutable_weights().execution()
    }

    pub(super) fn allocation(&self) -> &Allocation<'a> {
        self.output.as_ref().expect("initialized EXL3 output")
    }
    /// The FP32 token sums of the last `rows`-row enqueue.
    pub(super) fn output_rows(&self, rows: usize) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { bytes: rows * self.geometry.hidden as usize * 4, ..self.allocation().buffer }
    }
    pub(super) fn execution_device(&self) -> Device<'a> {
        self.device
    }
    pub(super) fn bytes_per_expert(&self, layer: usize) -> Result<usize> {
        ensure!(
            self.layers.contains(&layer),
            "EXL3 TP2 weight metadata layer unavailable"
        );
        let weight = &self.weights[super::resident_index(&self.layers, layer)?];
        Ok(weight.budget.resident_bytes / weight.layout.experts)
    }

    /// The package whose programs run `layer`, and the layer's place among that package's layers.
    fn bound(&self, layer: usize) -> Result<(usize, usize)> {
        let index = super::resident_index(&self.layers, layer)?;
        self.packages.iter().enumerate()
            .find_map(|(package, held)| held.members.iter().position(|&member| member == index).map(|at| (package, at)))
            .with_context(|| format!("no expert package of this EXL3 rank covers layer {layer}"))
    }

    fn execution_index(&self, package: usize, phase: UsagePhase, rows: usize) -> Result<usize> {
        let executions = self
            .executions
            .as_ref()
            .context("uninitialized EXL3 rank")?;
        launch_index(executions[package].iter().map(|execution| execution.capacity()), self.reduction_plans[package].as_ref(),
            self.selection, self.prefill, self.row_policy, phase, rows)
    }

    pub fn resident_bytes(&self) -> usize {
        self.weights
            .iter()
            .map(|weight| weight.budget.resident_bytes)
            .sum()
    }
}

impl Exl3Tp2<'_> {
    /// Per-expert partial replies of `layer` for `rows` rows (families with a
    /// per-expert output norm, combined by the coordinator): the EXL3 core on
    /// this rank's half, then the shared partial-reply epilogue writing every
    /// routed (row, slot)'s unweighted BF16 partial into `out` (`plan`'s BF16
    /// region; RTX holders reply BF16 at every width). The same core and
    /// epilogue the Spark worker runs, so the bytes are the Sparks'.
    ///
    /// # Safety
    /// `wire` and `routes` are this rank's FP8 K32 rows and route ids/weights,
    /// written on `stream` before this call; `out` is an exclusive device
    /// allocation of at least the plan's payload, live through the stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_partials(&mut self, layer: usize, rows: usize, wire: *mut c_void, routes: Routes,
        epilogue: &mut crate::shared::experts::exl3::partial::PartialEpilogue<'_>,
        plan: &cuteafd_transport::PartialReplyPlan, out: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        ensure!(self.uses_fp8_input(), "EXL3 partial-reply path requires FP8 K32 input");
        ensure!(self.layers.contains(&layer) && (1..=self.max_rows).contains(&rows) && plan.regions.len() == rows,
            "EXL3 TP2 partial layer/rows not resident");
        ensure!(!wire.is_null() && !routes.ids.is_null() && !routes.weights.is_null(), "null EXL3 TP2 partial input");
        let buffer = |ptr, width| CuteafdDeviceBuffer { ptr, bytes: rows * width, device_id: self.device.id, flags: 0 };
        let inputs = [buffer(wire, self.geometry.hidden as usize * 33 / 32),
            buffer(routes.ids, self.geometry.topk as usize * 4), buffer(routes.weights, self.geometry.topk as usize * 4)];
        let ids = inputs[1];
        let (package, resident) = self.bound(layer)?;
        let selected = self.execution_index(package, UsagePhase::Decode, rows)?;
        let (topk, width) = (self.geometry.topk as usize, self.geometry.hidden as usize);
        self.device.run(|| {
            let executions = &mut self.executions.as_mut().expect("initialized EXL3 rank")[package];
            // SAFETY: the caller's inputs and output contract; the core's sources are
            // this execution's own, read by the epilogue on the same stream.
            unsafe {
                let sources = executions[selected].launch_layer_core(resident, inputs, rows, stream)?;
                epilogue.launch(plan, rows, topk, width, sources, ids, out, stream)
            }
        })
    }
}

impl RtxExpertLayer for Exl3Tp2<'_> {
    fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        for (index, weight) in self.weights.iter().enumerate() {
            weight.allocation_receipts(inventory, &format!("{name}.weight.{}", self.layers[index]))?;
        }
        if let Some(executions) = &self.executions {
            for (package, executions) in executions.iter().enumerate() {
                // The first package keeps the names a lane of one package has.
                let name = if package == 0 { name.to_owned() } else { format!("{name}.package.{package}") };
                for (index, execution) in executions.iter().enumerate() {
                    execution.allocation_receipts(inventory, &format!("{name}.execution.{index}"))?;
                }
            }
        }
        if let Some(output) = &self.output { inventory.device(&format!("{name}.output"), output.buffer)?; }
        Ok(())
    }

    fn shard(&self) -> RtxShard {
        self.shard
    }
    fn partial(&self) -> PartialDtype {
        PartialDtype::F32
    }
    fn uses_fp8_input(&self) -> bool { Self::input_format_for(self.geometry) == Exl3InputFormat::Fp8K32 }
    fn layers(&self) -> &[usize] {
        &self.layers
    }
    fn prime_layers(&self) -> Vec<usize> {
        // In the lane's order, not the deployment's: startup begins with the lane's first layer
        // (preferring a complete layer when a package mixes whole-pinned and partial layers).
        let mut first: Vec<usize> = self
            .packages
            .iter()
            .map(|package| {
                package
                    .members
                    .iter()
                    .copied()
                    .find(|&member| !self.weights[member].layout.partial_residency)
                    .unwrap_or(package.members[0])
            })
            .collect();
        first.sort_unstable();
        first.into_iter().map(|member| self.layers[member]).collect()
    }
    fn prime_steps(&self, rows: usize) -> Vec<(UsagePhase, usize)> {
        let packages = self.executions.as_ref().expect("initialized EXL3 rank").get();
        let bound = &packages[widest_package(packages)];
        prime_steps(bound.iter().map(Exl3Execution::capacity), rows)
    }
    fn prime_steps_for_layer(&self, layer: usize, rows: usize) -> Vec<(UsagePhase, usize)> {
        let Ok((package, member)) = self.bound(layer) else {
            return self.prime_steps(rows);
        };
        let bound = &self.executions.as_ref().expect("initialized EXL3 rank")[package];
        if self.weights[self.packages[package].members[member]].runs_ws_a8_prefill() {
            return prime_steps(bound.iter().map(Exl3Execution::capacity), rows);
        }
        // An all-partial package has no complete layer to prime FITQ WS A8 prefill against, and
        // without split prefill `Exl3Execution::launch_rows_into` refuses WS A8 on partial-residency
        // layers (prefill runs on Sparks). Keep priming every non-WS-A8 capacity (decode, plus exact A16 if
        // selected) while skipping any step that would dispatch a FITQ WS A8 execution.
        let routed = programs(self.selection, self.prefill);
        prime_steps(
            bound
                .iter()
                .filter(|execution| !execution.fitq_ws_a8())
                .map(Exl3Execution::capacity),
            rows,
        )
        .into_iter()
        .filter(|&(phase, step_rows)| {
            !routed
                .launches(phase == UsagePhase::Prefill, step_rows)
                .any(|launch| {
                    self.execution_index(package, phase, launch.len())
                        .is_ok_and(|selected| bound[selected].fitq_ws_a8())
                })
        })
        .collect()
    }
    fn device(&self) -> i32 {
        self.device.id
    }
    fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    fn group_rows(&self, rows: usize) -> Result<usize> {
        let executions = self
            .executions
            .as_ref()
            .context("uninitialized EXL3 rank")?;
        // Every package groups alike, as the lane checked when it bound them.
        let executions = &executions[widest_package(executions)];
        let capacities: Vec<usize> = executions.iter().map(|e| e.capacity()).collect();
        let index = select_group_rows_index(
            &capacities,
            rows,
            self.max_rows,
            self.row_policy,
            self.selection,
            self.prefill,
        )?;
        Ok(executions[index].group_rows())
    }
    fn output(&self) -> *mut c_void {
        self.output
            .as_ref()
            .expect("initialized EXL3 rank")
            .buffer
            .ptr
    }
    unsafe fn enqueue(
        &mut self,
        layer: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        let output = self.output.as_ref().expect("initialized EXL3 output").buffer;
        // SAFETY: the trait contract retains inputs and our owned output.
        unsafe { self.enqueue_sum_into(layer, rows, input, routes, output, stream, abort) }
    }
    unsafe fn enqueue_phase(&mut self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput,
        routes: Routes, stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        let output = self.output.as_ref().expect("initialized EXL3 output").buffer;
        // SAFETY: the trait contract retains inputs and our owned output.
        unsafe { self.submit(phase, layer, rows, input, routes, output, stream, abort) }
    }
    fn fitq2_swap_target(
        &self,
        layer: usize,
    ) -> Result<Option<crate::shared::experts::cache::Fitq2LayerDeviceTarget>> {
        let index = super::resident_index(&self.layers, layer)?;
        let weight = &self.weights[index];
        if weight.fitq2_tile_order().is_none() {
            return Ok(None);
        }
        crate::shared::experts::cache::Fitq2LayerDeviceTarget::from_rtx_weights(weight).map(Some)
    }
}

impl Exl3Tp2<'_> {
    /// Consult the exact selector for each reachable width at graph setup.
    pub fn hy4_header_available(&self, rows: usize) -> Result<bool> {
        if self.geometry != ExpertGeometry::HY4_FLASH || self.selection != RtxSelectionPolicy::CanonicalDecode
            || !(2..=80).contains(&rows) || rows > self.max_rows {
            return Ok(false);
        }
        // Hy4-flash has one package.
        let selected = self.execution_index(0, UsagePhase::Decode, rows)?;
        Ok(self.executions.as_ref().context("uninitialized Hy4 rank")?[0][selected].hy4_header_ready())
    }

    /// # Safety
    /// As for enqueue. The complete rung must have passed hy4_header_available
    /// on this lane. Inputs cover the bucket. Retain the wave header through
    /// all captured replays and publish on this stream before each execution.
    pub unsafe fn enqueue_hy4_header(&mut self, layer: usize, rows: usize, bucket: usize,
        step: cuteafd_ffi::DecodeStepHeaderDeviceRef, inputs: [CuteafdDeviceBuffer; 3],
        stream: *mut c_void) -> Result<()> {
        let result = (|| {
            ensure!(self.geometry == ExpertGeometry::HY4_FLASH && (2..=bucket).contains(&rows)
                && bucket <= 80 && bucket <= self.max_rows, "invalid Hy4 m80 header launch");
            let (package, index) = self.bound(layer)?;
            let selected = self.execution_index(package, UsagePhase::Decode, rows)?;
            let output = self.output.as_ref().context("missing Hy4 output")?.buffer;
            let execution = &mut self.executions.as_mut().context("missing Hy4 execution")?[package][selected];
            ensure!(execution.capacity() == 80, "noncanonical Hy4 m80 launch");
            self.device.run(|| {
                // SAFETY: caller owns the stream and every bucket-sized operand.
                unsafe { execution.launch_rows_into(index, inputs, bucket, stream, output, Some((rows, step))) }
            })
        })();
        // Reuse the exact path's completion marker, including partial errors.
        self.completion.finish(result.map(|_| ()), stream, &mut || ())
    }

    /// Enqueue native FP32 token sums into the admitted caller-owned region;
    /// the EXL3 epilogue writes it directly without a BF16 round trip.
    ///
    /// # Safety
    /// The RtxExpertLayer enqueue contract applies. `output` is exclusive,
    /// rank-local and retained through the issuing stream's completion.
    pub unsafe fn enqueue_sum_into(
        &mut self,
        layer: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        output: CuteafdDeviceBuffer,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        // SAFETY: forwarded caller obligations.
        unsafe { self.submit(UsagePhase::Decode, layer, rows, input, routes, output, stream, abort) }
    }

    /// [`Self::enqueue_sum_into`] on the program a step of `phase` runs.
    ///
    /// # Safety
    /// As [`Self::enqueue_sum_into`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn submit(&mut self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        output: CuteafdDeviceBuffer, stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        let result = (|| {
            ensure!(
                self.layers.contains(&layer) && (1..=self.max_rows).contains(&rows),
                "EXL3 TP2 layer/rows not resident"
            );
            let (hidden, row_bytes) = match (Self::input_format_for(self.geometry), input) {
                (Exl3InputFormat::Fp8K32, ExpertInput::Fp8K32(ptr)) =>
                    (ptr, self.geometry.hidden as usize * 33 / 32),
                (Exl3InputFormat::Bf16, ExpertInput::Bf16(ptr)) =>
                    (ptr, self.geometry.hidden as usize * 2),
                _ => bail!("EXL3 input differs from admitted expert geometry"),
            };
            ensure!(
                !hidden.is_null() && !routes.ids.is_null() && !routes.weights.is_null(),
                "null EXL3 TP2 input"
            );
            #[cfg(any(test, feature = "test-support"))]
            if let Some(recorded) = &self.recorded {
                recorded.borrow_mut().push((layer, rows, phase, [hidden as usize, routes.ids as usize, routes.weights as usize]));
                return Ok(());
            }
            let buffer = |ptr, width| CuteafdDeviceBuffer {
                ptr,
                bytes: rows * width,
                device_id: self.device.id,
                flags: 0,
            };
            let inputs = [
                buffer(hidden, row_bytes),
                buffer(routes.ids, self.geometry.topk as usize * 4),
                buffer(routes.weights, self.geometry.topk as usize * 4),
            ];
            let programs = programs(self.selection, self.prefill);
            let (package, index) = self.bound(layer)?;
            let sum_bytes = self.geometry.hidden as usize * 4;
            ensure!(output.bytes >= rows * sum_bytes, "EXL3 output buffer contract mismatch");
            for launch in programs.launches(phase == UsagePhase::Prefill, rows) {
                let selected = self.execution_index(package, phase, launch.len())?;
                let inputs = inputs.map(|plane| plane_rows(plane, &launch, plane.bytes / rows));
                let output = plane_rows(output, &launch, sum_bytes);
                self.device.run(|| {
                    let executions = &mut self.executions.as_mut().expect("initialized EXL3 rank")[package];
                    // SAFETY: caller owns rank-local inputs and exclusive stream/arena/output use through completion.
                    // Launches follow each other on the stream, so they may share the arena.
                    unsafe { executions[selected].launch_layer_into(index, inputs, launch.len(), stream, output) }
                })?;
            }
            Ok(())
        })();
        self.completion.finish(result, stream, abort)
    }
}

/// A rank's experts with the stream they launch on. Experts that failed to record their completion
/// drain that stream on Drop, so they share it: their owner may drop its own handles first.
pub struct Exl3Lane<'a> {
    experts: Exl3Tp2<'a>,
    // Last: the experts' drain precedes the stream's destruction.
    _stream: Rc<Stream<'a>>,
}
impl<'a> Exl3Lane<'a> {
    /// `stream` is the one every launch of `experts` names.
    pub fn new(experts: Exl3Tp2<'a>, stream: &Rc<Stream<'a>>) -> Self {
        Self { experts, _stream: Rc::clone(stream) }
    }
}
impl<'a> std::ops::Deref for Exl3Lane<'a> {
    type Target = Exl3Tp2<'a>;
    fn deref(&self) -> &Self::Target { &self.experts }
}
impl std::ops::DerefMut for Exl3Lane<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.experts }
}

#[cfg(any(test, feature = "test-support"))]
impl<'a> Exl3Tp2<'a> {
    /// A rank without weights or modules that could not record its completion on `stream`.
    pub fn failed_record_for_test(device: Device<'a>, stream: *mut c_void) -> Result<Self> {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let mut completion = RankCompletion::new(Event::new(device)?);
        completion.fail_record_for_test(stream);
        Ok(Self {
            completion, device, rank: 0, shard: RtxShard::Whole, layers: Vec::new(), geometry,
            row_policy: Exl3RowPolicy::for_geometry(geometry), selection: RtxSelectionPolicy::FixedCapacity,
            reduction_plans: Vec::new(), packages: Vec::new(), prefill: Exl3Prefill::A16, max_rows: 1, workspace_bytes: 0,
            executions: None, weights: Rc::new(device.own(|| Ok(Rc::new(Vec::new())))?), output: None, recorded: None,
        })
    }
    /// A whole rank with `layers` but without weights or programs. It writes down what it is asked to launch.
    pub fn recording_for_test(device: Device<'a>, geometry: ExpertGeometry, layers: Vec<usize>, max_rows: usize) -> Result<(Self, RecordedLaunches)> {
        let recorded = RecordedLaunches::default();
        let output = Allocation::new(device, max_rows * geometry.hidden as usize * 4, crate::shared::memory::TEST)?;
        Ok((Self { completion: RankCompletion::new(Event::new(device)?), layers, geometry, max_rows, row_policy: Exl3RowPolicy::for_geometry(geometry),
            output: Some(output), recorded: Some(Rc::clone(&recorded)), device, rank: 0, shard: RtxShard::Whole, selection: RtxSelectionPolicy::FixedCapacity,
            reduction_plans: Vec::new(), packages: Vec::new(), prefill: Exl3Prefill::A16, workspace_bytes: 0, executions: None,
            weights: Rc::new(device.own(|| Ok(Rc::new(Vec::new())))?) }, recorded))
    }
}
/// Drop `owner`, which owns one stream: every drain must precede that stream's destruction.
#[cfg(any(test, feature = "test-support"))]
pub fn assert_drains_before_stream_destruction<T>(
    fixture: &cuteafd_ffi::native_library_lifetime_fixture::Fixture, owner: T) -> Result<()> {
    let before = fixture.events()?.len();
    drop(owner);
    let events = fixture.events()?.split_off(before);
    let destroyed = events.find('T').context("owner destroyed no stream")?;
    ensure!(events.matches('T').count() == 1 && events.rfind('S').is_some_and(|drain| drain < destroyed),
        "a drain follows the stream's destruction: {events}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ernie_latent_experts_keep_bf16_inputs_for_fp32_token_sum() {
        assert!(Exl3Tp2::input_format_for(ExpertGeometry::ERNIE55_FLASH) == Exl3InputFormat::Bf16);
        assert!(Exl3Tp2::input_format_for(ExpertGeometry::QWEN4_MOE) == Exl3InputFormat::Bf16);
        for geometry in [ExpertGeometry::DEEPSEEK_V41, ExpertGeometry::GLM5_FLASH,
            ExpertGeometry::STEP5, ExpertGeometry::HY4, ExpertGeometry::MUSE_SPARK, ExpertGeometry::QWEN4] {
            assert!(Exl3Tp2::input_format_for(geometry) == Exl3InputFormat::Fp8K32);
        }
    }

    #[test]
    fn draft_geometry_is_the_checkpoints_drafter() {
        let shape = |g: ExpertGeometry, draft_stages, draft_experts| cuteafd_loader_io::RoutedExpertShape {
            layers: g.layers as usize, first_layer: 0, experts: g.experts as usize, topk: g.topk as usize,
            hidden: g.hidden as usize, intermediate: g.intermediate as usize, draft_stages, draft_experts,
            activation: g.activation };
        // ERNIE drafts with its target's own expert geometry.
        let ernie = ExpertGeometry::ERNIE55_FLASH;
        check_draft_geometry(shape(ernie, 3, ernie.experts as usize), ernie, 3).unwrap();
        // V4.1 drafts with fewer, narrower-routed experts of the same shape.
        let target = ExpertGeometry::DEEPSEEK_V41;
        let checkpoint = shape(target, 3, 128);
        let draft = ExpertGeometry { experts: 128, topk: 3, layers: 3, ..target };
        check_draft_geometry(checkpoint, draft, 3).unwrap();
        assert!(Exl3Tp2::input_format_for(draft) == Exl3InputFormat::Fp8K32);
        for (wrong, stages) in [(target, 3), (draft, 4), (ExpertGeometry { hidden: 4096, ..draft }, 3),
            (ExpertGeometry { intermediate: 1152, ..draft }, 3), (ExpertGeometry { topk: 0, ..draft }, 3),
            (ExpertGeometry { activation: cuteafd_core::ExpertActivation::SiluUnclamped, ..draft }, 3)] {
            assert!(check_draft_geometry(checkpoint, wrong, stages).is_err(), "{}", wrong.key());
        }
    }

    #[test]
    fn package_activation_matches_exporter_defaults_and_all_native_variants() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let directory = temp.path().join("m1");
        std::fs::create_dir(&directory)?;
        for (geometry, activation) in [(ExpertGeometry::GLM5, "silu"),
            (ExpertGeometry::LING33_UNCLAMPED, "silu"),
            (ExpertGeometry::KIMI_K3, "situ"), (ExpertGeometry::STEP5, "silu_post_clamp")] {
            for intermediate in [geometry.intermediate, geometry.intermediate / 2] {
                let mut meta = serde_json::json!({"capacity":1,"hidden":geometry.hidden,
                    "intermediate":intermediate,"experts":geometry.experts,
                    "top_k":geometry.topk,"output_dtype":"fp32"});
                let validate = |meta: &serde_json::Value| -> Result<()> {
                    std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(meta)?)?;
                    validate_shard_package(temp.path(), 1, Exl3RowPolicy::for_geometry(geometry),
                        RtxSelectionPolicy::FirstCapacity, geometry, u64::from(intermediate), Exl3Prefill::A16)
                };
                if geometry == ExpertGeometry::LING33_UNCLAMPED {
                    // Even an explicit SiLU name cannot select a per-layer bank here.
                    meta["activation"] = activation.into();
                    assert!(validate(&meta).unwrap_err().to_string().contains("per-layer EXL3"));
                    continue;
                }
                assert_eq!(validate(&meta).is_ok(), activation == "silu");
                meta["activation"] = activation.into();
                validate(&meta)?;
                for wrong in [serde_json::Value::Null, serde_json::json!(false),
                    serde_json::json!(17), serde_json::json!("unknown"),
                    serde_json::json!(if activation == "silu" { "situ" } else { "silu" })] {
                    meta["activation"] = wrong;
                    let error = validate(&meta).unwrap_err();
                    assert!(error.to_string().contains("rebuild exports"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_package_rejects_half_width_and_wrong_output_before_allocation() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let directory = temp.path().join("m1");
        std::fs::create_dir(&directory)?;
        let geometry = ExpertGeometry::KIMI_K3;
        let mut meta = serde_json::json!({"capacity":1,"hidden":geometry.hidden,
            "intermediate":geometry.intermediate,"experts":geometry.experts,
            "top_k":geometry.topk,"output_dtype":"fp32","activation":"situ"});
        let write = |meta: &serde_json::Value| -> Result<()> {
            Ok(std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(meta)?)?)
        };
        write(&meta)?;
        let validate = || validate_whole_package(temp.path(), 1,
            Exl3RowPolicy::for_geometry(geometry), RtxSelectionPolicy::FirstCapacity, geometry, Exl3Prefill::A16);
        validate()?;
        meta["intermediate"] = (geometry.intermediate / 2).into();
        write(&meta)?;
        assert!(validate().is_err());
        meta["intermediate"] = geometry.intermediate.into();
        meta["output_dtype"] = "bf16".into();
        write(&meta)?;
        assert!(validate().is_err());
        meta["output_dtype"] = "fp32".into();
        meta["activation"] = "silu".into();
        write(&meta)?;
        assert!(validate().is_err());
        meta.as_object_mut().unwrap().remove("activation");
        write(&meta)?;
        assert!(validate().is_err());
        Ok(())
    }

    #[test]
    fn tp2_package_requires_half_width_fp32_and_native_activation() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let directory = temp.path().join("m1");
        std::fs::create_dir(&directory)?;
        let geometry = ExpertGeometry::KIMI_K3;
        let good = serde_json::json!({"capacity":1,"hidden":3584, "intermediate":1536, "experts":896,
            "top_k":16, "output_dtype":"fp32", "activation":"situ"});
        let validate = |meta: &serde_json::Value| -> Result<()> {
            std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(meta)?)?;
            validate_shard_package(temp.path(), 1, Exl3RowPolicy::for_geometry(geometry),
                RtxSelectionPolicy::FirstCapacity, geometry, u64::from(geometry.intermediate / 2), Exl3Prefill::A16)
        };
        validate(&good)?;
        for (key, value) in [("hidden", serde_json::json!(7168)), ("intermediate", serde_json::json!(3072)),
            ("experts", serde_json::json!(448)), ("top_k", serde_json::json!(8)),
            ("output_dtype", serde_json::json!("bf16")), ("activation", serde_json::json!("silu"))] {
            let mut bad = good.clone();
            bad[key] = value;
            assert!(validate(&bad).is_err(), "accepted invalid {key}");
        }
        Ok(())
    }

    #[test]
    fn rank1_mid_load_failure_releases_both_rank_owners() {
        use std::{
            cell::{Cell, RefCell},
            rc::Rc,
        };
        struct ProbeAllocation {
            rank: usize,
            live: Rc<Cell<usize>>,
            released: Rc<RefCell<Vec<usize>>>,
        }
        impl Drop for ProbeAllocation {
            fn drop(&mut self) {
                self.live.set(self.live.get() - 1);
                self.released.borrow_mut().push(self.rank);
            }
        }
        let live = Rc::new(Cell::new(0));
        let released = Rc::new(RefCell::new(Vec::new()));
        let mut order = Vec::new();
        let ranks = [Vec::new(), Vec::new()];
        let result = load_layer_pairs(
            ranks,
            vec![0, 2, 4],
            |layer| {
                let pair = std::array::from_fn(|rank| {
                    order.push((layer, rank));
                    live.set(live.get() + 1);
                    ProbeAllocation {
                        rank,
                        live: live.clone(),
                        released: released.clone(),
                    }
                });
                ensure!(layer != 2, "injected rank1 mid-load failure");
                Ok(pair)
            },
            |owner, weight, _| {
                owner.push(weight);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(order, [(0, 0), (0, 1), (2, 0), (2, 1)]);
        assert_eq!(live.get(), 0);
        let mut freed = released.borrow().clone();
        freed.sort();
        assert_eq!(freed, [0, 0, 1, 1]);
    }

    #[test]
    fn workspace_counts_shared_max_and_private_capacity_state_once() -> Result<()> {
        let root = tempfile::tempdir()?;
        for (capacity, scratch) in [(1, 64), (16, 1024)] {
            let directory = root.path().join(format!("m{capacity}"));
            std::fs::create_dir_all(&directory)?;
            std::fs::write(
                directory.join("v41_exl3.json"),
                serde_json::to_vec(&serde_json::json!({
                    "capacity": capacity, "decode_capacity": true, "hidden": 8, "tile": [64, 128, 64, 128], "trellis_lut": {"bytes": 32}, "buffers": {
                        "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": scratch, "zero_on_create": false},
                        "alias": {"allocation": "scratch", "dtype": "f32", "bytes": 99999, "zero_on_create": false},
                        "state": {"allocation": "state", "dtype": "i32", "bytes": 0, "zero_on_create": true}
                    }
                }))?,
            )?;
        }
        assert!(
            Exl3Tp2::workspace_bytes_for_policy(root.path(), 8, 16, Exl3RowPolicy::Nearest, Exl3Prefill::A16)
                .is_err()
        );
        assert!(
            Exl3Tp2::workspace_bytes_for_policy(root.path(), 8, 3, Exl3RowPolicy::Nearest, Exl3Prefill::A16).is_err()
        );
        assert!(Exl3Tp2::workspace_bytes_for_policy(root.path(), 8, 16, Exl3RowPolicy::GlmFlashK64, Exl3Prefill::A16)
        .is_err());
        let directory = root.path().join("m80");
        std::fs::create_dir_all(&directory)?;
        std::fs::write(
            directory.join("v41_exl3.json"),
            serde_json::to_vec(&serde_json::json!({
                "capacity": 80, "decode_capacity": true, "hidden": 8, "tile": [64, 128, 64, 128], "trellis_lut": {"bytes": 32}, "buffers": {
                    "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": 2048, "zero_on_create": false},
                    "state": {"allocation": "state", "dtype": "i32", "bytes": 0, "zero_on_create": true}
                }
            }))?,
        )?;
        for rows in [2, 3, 8, 16] {
            assert!(Exl3Tp2::workspace_bytes_for_policy(root.path(), 16, rows, Exl3RowPolicy::Nearest, Exl3Prefill::A16)
            .is_err());
            assert_eq!(
                Exl3Tp2::workspace_bytes_for_policy(root.path(), 8, rows, Exl3RowPolicy::Nearest, Exl3Prefill::A16)?,
                2048 + 3 * (32 + 16) + 80 * 8 * 2 + rows * 8 * 4
            );
            assert_eq!(
                Exl3Tp2::workspace_bytes_for_policy(root.path(), 8, rows, Exl3RowPolicy::GlmFlashK64, Exl3Prefill::A16)?,
                2048 + 2 * (32 + 16) + 80 * 8 * 2 + rows * 8 * 4
            );
        }
        Ok(())
    }

    /// EXL3_PREFILL=int8 (#491): prefill capacities size their `m<c>-a8` FITQ WS A8
    /// siblings, each with its own zeroed fixed-point accumulator (never shared),
    /// while decode/verify capacities keep the A16 exports; mislabeled exports fail.
    #[test]
    fn fitq_ws_a8_prefill_sizes_private_zeroed_accumulators_from_a8_siblings() -> Result<()> {
        let root = tempfile::tempdir()?;
        let (hidden, rows, policy) = (8usize, 1024usize, Exl3RowPolicy::GlmFlashK64);
        let capacities = policy.capacities(rows)?;
        assert_eq!(capacities, [1, 80, 128, 256, 1024]);
        let write = |directory: &str, capacity: u32, a8: bool, scratch: usize, workspace: usize| -> Result<()> {
            let directory = root.path().join(directory);
            std::fs::create_dir_all(&directory)?;
            let mut manifest = serde_json::json!({
                "capacity": capacity, "decode_capacity": capacity <= 128, "hidden": hidden, "tile": [64, 128, 64, 128],
                "trellis_lut": {"bytes": 32}, "buffers": {
                    "scratch": {"allocation": "scratch", "dtype": "f16", "bytes": scratch, "zero_on_create": false},
                    "workspace": {"allocation": "workspace", "dtype": "torch.int32", "bytes": workspace, "zero_on_create": true}
                }});
            if a8 { manifest["activations"] = "a8".into(); }
            Ok(std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&manifest)?)?)
        };
        for &capacity in &capacities {
            let c = capacity as usize;
            write(&format!("m{capacity}"), capacity, false, 1000 * c, 64)?;
            if capacity > Exl3Prefill::DECODE_ROWS { write(&format!("m{capacity}-a8"), capacity, true, 100 * c, 40 * c)?; }
        }
        let size = |prefill| Exl3Tp2::workspace_bytes_for_policy(root.path(), hidden, rows, policy, prefill);
        let (private, wire, output) = (|zeroed: usize| 32 + zeroed, 1024 * hidden * 2, rows * hidden * 4);
        let a16 = 1000 * 1024 + wire + capacities.iter().map(|_| private(64)).sum::<usize>() + output;
        assert_eq!(size(Exl3Prefill::A16)?, a16);
        // A8: the shared scratch is the widest decode export's (128 * 1000 > 1024 * 100), plus one
        // shared wire decode buffer and every prefill capacity's private zeroed accumulator.
        let a8 = 1000 * 128 + wire + capacities.iter().map(|&c| {
            let c = c as usize;
            private(if c > 128 { 40 * c } else { 64 })
        }).sum::<usize>() + output;
        assert_eq!(size(Exl3Prefill::A8)?, a8);
        let paths = selected_directories(root.path(), rows, policy, RtxSelectionPolicy::CanonicalDecode, Exl3Prefill::A8)?;
        assert_eq!(paths.iter().map(|p| p.file_name().unwrap().to_str().unwrap().to_owned()).collect::<Vec<_>>(),
            ["m1", "m80", "m128", "m256-a8", "m1024-a8"]);
        // A decode export claiming A8, or an A8 sibling that is not one, refuses before allocation.
        write("m128", 128, true, 1000 * 128, 64)?;
        assert!(size(Exl3Prefill::A8).is_err() && size(Exl3Prefill::A16).is_err());
        write("m128", 128, false, 1000 * 128, 64)?;
        write("m1024-a8", 1024, false, 100 * 1024, 40 * 1024)?;
        assert!(size(Exl3Prefill::A8).is_err());
        assert_eq!(size(Exl3Prefill::A16)?, a16);
        write("m1024", 1024, true, 1000 * 1024, 64)?;
        assert!(size(Exl3Prefill::A16).is_err());
        use cuteafd_loader_placement::plan::fitq_prefill::Policy;
        assert_eq!(Exl3Prefill::from(Policy::Int8), Exl3Prefill::A8);
        assert_eq!(Exl3Prefill::from(Policy::Exact), Exl3Prefill::A16);
        Ok(())
    }

    #[test]
    fn shared_policy_selects_preloaded_tp2_capacities() -> Result<()> {
        for policy in [Exl3RowPolicy::Nearest, Exl3RowPolicy::GlmFlashK64] {
            for maximum in [1, 2, 8, 16, 17, 80, 256, 4096] {
                let paths = selected_directories(Path::new("rtx-tp2"), maximum, policy, RtxSelectionPolicy::CanonicalDecode, Exl3Prefill::A16)?;
                let capacities = policy.capacities(maximum)?;
                assert_eq!(paths.len(), capacities.len());
                for live in 1..=maximum {
                    let selected = capacities
                        .iter()
                        .find(|&&c| c as usize >= policy.required_capacity(live))
                        .unwrap();
                    if policy == Exl3RowPolicy::GlmFlashK64 && (2..=16).contains(&live) {
                        assert_eq!(*selected, 80);
                    }
                    assert!(paths.contains(&Path::new("rtx-tp2").join(format!("m{selected}"))));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn first_capacity_preload_preserves_selection_without_dead_k64_m16() -> Result<()> {
        let ladder = |rows: usize| -> Vec<u32> {
            let top = cuteafd_core::EXL3_CAPACITIES.into_iter().find(|&c| c as usize >= rows).unwrap();
            cuteafd_core::EXL3_CAPACITIES.into_iter().filter(|&c| c <= top).collect()
        };
        for maximum in 1..=4096 {
            assert_eq!(selected_capacities(maximum, Exl3RowPolicy::Nearest,
                RtxSelectionPolicy::FirstCapacity)?, ladder(maximum));
            let policy = Exl3RowPolicy::GlmFlashK64;
            let before = ladder(policy.required_capacity(maximum));
            let after = selected_capacities(maximum, policy, RtxSelectionPolicy::FirstCapacity)?;
            assert_eq!(after, policy.capacities(maximum)?);
            assert_eq!(after, selected_capacities(maximum, policy, RtxSelectionPolicy::CanonicalDecode)?);
            assert!(!after.contains(&16));
            for live in [1, maximum.min(16), maximum] {
                let required = policy.required_capacity(live);
                assert_eq!(before.iter().find(|&&c| c as usize >= required),
                    after.iter().find(|&&c| c as usize >= required));
            }
        }
        Ok(())
    }

    /// Startup's steps launch every program a lane binds, whichever decode and prefill programs it runs.
    #[test]
    fn priming_launches_every_capacity_a_lane_binds() -> Result<()> {
        use RtxSelectionPolicy::{C6Decode, CanonicalDecode, Int8Decode};
        for selection in [CanonicalDecode, Int8Decode, C6Decode] { for prefill in [Exl3Prefill::A16, Exl3Prefill::A8] {
            for policy in [Exl3RowPolicy::Nearest, Exl3RowPolicy::GlmFlashK64] { for most in [1, 64, 80, 100, 128, 256, 1024, 2048, 2752, 4096] {
                let root = tempfile::tempdir()?;
                let capacities = selected_capacities(most, policy, selection)?;
                let directories = selected_directories(root.path(), most, policy, selection, prefill)?;
                for (directory, &capacity) in directories.iter().zip(&capacities) {
                    std::fs::create_dir_all(directory)?;
                    std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                        "capacity": capacity, "decode_capacity": capacity <= 128, "tile": [64, 128, 64, 128]}))?)?;
                }
                let plan = Exl3ReductionPlan::new(&directories)?;
                if selection == Int8Decode && prefill == Exl3Prefill::A16 && most >= 256 {
                    for rows in 1..=64 {
                        let selected = |phase| launch_index(capacities.iter().map(|&c| c as usize), Some(&plan),
                            selection, prefill, policy, phase, rows).map(|index| capacities[index]);
                        assert_eq!(selected(UsagePhase::Prefill)?, 256);
                        assert!(selected(UsagePhase::Decode)? <= 64);
                    }
                }
                let mut launched = std::collections::BTreeSet::new();
                for (phase, rows) in prime_steps(capacities.iter().map(|&c| c as usize), most) {
                    assert!((1..=most).contains(&rows), "{rows} rows on a lane of {most}");
                    for launch in programs(selection, prefill).launches(phase == UsagePhase::Prefill, rows) {
                        launched.insert(launch_index(capacities.iter().map(|&c| c as usize), Some(&plan), selection, prefill, policy,
                            phase, launch.len())?);
                    }
                }
                assert_eq!(launched.into_iter().collect::<Vec<_>>(), (0..capacities.len()).collect::<Vec<_>>(),
                    "{selection:?}, {prefill:?}, {policy:?}, {most} rows of {capacities:?}");
            } }
        } }
        Ok(())
    }

    #[test]
    fn capacity_paths_are_unique_at_exact_boundaries() {
        for rows in [1, 16, 80, 128, 256, 1024, 4096] {
            let paths = selected_directories(Path::new("rtx-tp2"), rows, Exl3RowPolicy::Nearest, RtxSelectionPolicy::CanonicalDecode, Exl3Prefill::A16).unwrap();
            assert_eq!(
                paths
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                paths.len()
            );
            assert_eq!(
                paths.last().unwrap(),
                &Path::new("rtx-tp2").join(format!("m{}", if rows == 16 { 80 } else { rows }))
            );
        }
    }

    #[test]
    fn ernie_draft_fixed_capacity_stays_on_m128_across_all_member_counts() -> Result<()> {
        let policy = Exl3RowPolicy::for_geometry(ExpertGeometry::ERNIE55_FLASH);
        let max_rows = cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::DRAFT_EXPERT_ROWS;
        assert_eq!(max_rows, 112);
        let capacities = selected_capacities(max_rows, policy, RtxSelectionPolicy::FixedCapacity)?;
        assert_eq!(capacities, vec![1, 16, 80, 128]);
        let usize_caps: Vec<usize> = capacities.iter().map(|&c| c as usize).collect();

        // FixedCapacity keeps every draft wave (1..=16 members -> 7..=112 rows) on cooperative m128,
        // avoiding any reduction-bucket switch between 11 and 12 members.
        for members in [1usize, 8, 11, 12, 16] {
            let rows = members * cuteafd_ffi::ernie55_flash::dspark::WIDTH;
            let required = policy.required_capacity(rows);
            let index = RtxSelectionPolicy::FixedCapacity.execution_index(
                rows,
                required,
                usize_caps.iter().copied(),
                || anyhow::bail!("FixedCapacity must not consult CanonicalDecode"),
            )?;
            assert_eq!(capacities[index], 128, "members={members} rows={rows}");
        }
        // Fail closed past the admitted ceiling.
        assert!(RtxSelectionPolicy::FixedCapacity
            .execution_index(129, 129, usize_caps.iter().copied(), || unreachable!())
            .is_err());
        Ok(())
    }

    /// #1096: Qwen4 MoE preloading supports both A16 and A8 routed prefills, hybrid
    /// row caps (`2752`) are an exact ordered prefix of local-fallback caps (`4096`),
    /// and `select_preloaded_modules` fails closed when a required export is absent.
    #[test]
    fn qwen4_moe_preload_selection_handles_a16_a8_and_narrowing() -> Result<()> {
        let pkg = Path::new("rtx-tp1");
        let policy = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE);
        for prefill in [Exl3Prefill::A16, Exl3Prefill::A8] {
            let hybrid = selected_directories(pkg, 2752, policy, RtxSelectionPolicy::CanonicalDecode, prefill)?;
            let local = selected_directories(pkg, 4096, policy, RtxSelectionPolicy::CanonicalDecode, prefill)?;
            assert!(local.len() > hybrid.len());
            assert_eq!(&local[..hybrid.len()], hybrid.as_slice());
            // Decode capacities (<= 128) stay un-suffixed; prefill capacities (>= 256) carry `-a8` under A8.
            assert_eq!(hybrid[0], pkg.join("m1"));
            let has_a8 = local.iter().any(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with("-a8")));
            assert_eq!(has_a8, prefill == Exl3Prefill::A8);
            assert_eq!(local.last().unwrap(), &pkg.join(if prefill == Exl3Prefill::A8 { "m4096-a8" } else { "m4096" }));

            // Empty preloaded set must fail closed naming the missing export.
            let err = Exl3Tp2::select_preloaded_modules(
                Vec::new(), pkg, 2752, ExpertGeometry::QWEN4_MOE, RtxSelectionPolicy::CanonicalDecode, prefill,
            ).err().expect("empty preload set must fail closed");
            assert!(err.to_string().contains("missing export"), "{err:#}");
        }
        Ok(())
    }

    /// EXL3_PREFILL=exact beside INT8 decode (#1128): a prefill step runs one 16-bit program class whatever its rows.
    #[test]
    fn short_prefill_steps_leave_the_int8_decode_programs_only_for_16_bit_prefill() -> Result<()> {
        use RtxSelectionPolicy::{C6Decode, CanonicalDecode, FirstCapacity, FixedCapacity, Int8Decode};
        for policy in [Exl3RowPolicy::Nearest, Exl3RowPolicy::GlmFlashK64] {
            for selection in [CanonicalDecode, C6Decode, Int8Decode, FirstCapacity, FixedCapacity] {
                for prefill in [Exl3Prefill::A16, Exl3Prefill::A8] {
                    for max_rows in [64, 128, 1024, 4096] {
                        let capacities: Vec<usize> = selected_capacities(max_rows, policy, selection)?.into_iter().map(|c| c as usize).collect();
                        for rows in 1..=max_rows {
                            let index = |phase| short_prefill_index(capacities.iter().copied(), phase, rows, programs(selection, prefill));
                            assert_eq!(index(UsagePhase::Decode), None, "decode goes by its rows");
                            let short = selection == Int8Decode && prefill == Exl3Prefill::A16 && rows <= 64 && max_rows > 64;
                            assert_eq!(index(UsagePhase::Prefill).map(|i| capacities[i]), short.then_some(256),
                                "{policy:?} {selection:?} {prefill:?} max_rows {max_rows} rows {rows}");
                            if let Some(i) = index(UsagePhase::Prefill) {
                                assert_eq!(programs(selection, prefill).export(capacities[i] as u32), "m256");
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn group_rows_routing_handles_glmf_int8_decode_max_rows_64_and_1024() -> Result<()> {
        let policy = Exl3RowPolicy::GlmFlashK64;
        // GLM Flash INT8 decode at max_rows = 64 binds [1, 16, 64] (no m80).
        // Grouping 2..=16 rows must select m16-a8-decode rather than failing on 16-bit m80 lookup.
        let caps_64: Vec<usize> =
            selected_capacities(64, policy, RtxSelectionPolicy::Int8Decode)?
                .into_iter()
                .map(|c| c as usize)
                .collect();
        assert_eq!(caps_64, [1, 16, 64]);
        for (rows, expected_cap) in [(0, 64), (1, 1), (2, 16), (8, 16), (16, 16), (17, 64), (64, 64)]
        {
            let idx = select_group_rows_index(
                &caps_64,
                rows,
                64,
                policy,
                RtxSelectionPolicy::Int8Decode,
                Exl3Prefill::A16,
            )?;
            assert_eq!(caps_64[idx], expected_cap, "max_rows=64 rows={rows}");
        }
        assert!(select_group_rows_index(
            &caps_64,
            65,
            64,
            policy,
            RtxSelectionPolicy::Int8Decode,
            Exl3Prefill::A16,
        )
        .is_err());

        // With prefill capacities also present, 2..=16 rows still route to m16-a8-decode (not m256).
        let caps_1024: Vec<usize> =
            selected_capacities(1024, policy, RtxSelectionPolicy::Int8Decode)?
                .into_iter()
                .map(|c| c as usize)
                .collect();
        assert_eq!(caps_1024, [1, 16, 64, 256, 1024]);
        for (rows, expected_cap) in [(0, 1024), (1, 1), (2, 16), (16, 16), (17, 64), (64, 64), (65, 256)]
        {
            let idx = select_group_rows_index(
                &caps_1024,
                rows,
                1024,
                policy,
                RtxSelectionPolicy::Int8Decode,
                Exl3Prefill::A16,
            )?;
            assert_eq!(caps_1024[idx], expected_cap, "max_rows=1024 rows={rows}");
        }

        // 16-bit CanonicalDecode preserves GlmFlashK64's 2..=16 -> m80 rule.
        let caps_exact: Vec<usize> =
            selected_capacities(80, policy, RtxSelectionPolicy::CanonicalDecode)?
                .into_iter()
                .map(|c| c as usize)
                .collect();
        assert_eq!(caps_exact, [1, 80]);
        let idx = select_group_rows_index(
            &caps_exact,
            2,
            80,
            policy,
            RtxSelectionPolicy::CanonicalDecode,
            Exl3Prefill::A16,
        )?;
        assert_eq!(caps_exact[idx], 80);
        Ok(())
    }
}
