//! One rank's native FP8-K32 TP2 experts, using V4.1's rank launch sequence.
use super::{
    ExpertInput, PartialDtype, PartialLayout, Routes, RtxExpertLayer, RtxSelectionPolicy, RtxShard,
};
use crate::shared::experts::layer::{ExpertFormat, ExpertLayer, ExpertLoadBudget, ExpertWeights};
use crate::shared::memory::device::{Allocation, Device, DeviceOwner, Event, Stream};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{expert_geometry, ExpertGeometry};
use cuteafd_ffi::{
    expert_usage::UsagePhase, CuteafdDeviceBuffer, NativeLibrary, V41ExpertKernel, V41ExpertLaunchArgs, V41ExpertOutputKind,
    V41Tp2ExpertReducer,
};
use std::{ffi::c_void, rc::Rc};
use crate::shared::memory::Tag;

pub fn kernel_capacities(max_rows: usize, exports: &[u32]) -> Result<Vec<u32>> {
    ensure!((1..=4096).contains(&max_rows), "invalid TP2 rank capacity");
    let capacities = exports;
    let compiled = capacities
        .iter().copied()
        .find(|&c| c as usize >= max_rows)
        .context("native package lacks covering capacity")?;
    Ok(capacities.iter().copied().filter(|&c| c <= compiled).collect())
}

pub(super) fn output_bytes(geometry: ExpertGeometry, rows: usize) -> Result<usize> {
    rows.checked_mul(geometry.hidden as usize)
        .and_then(|n| n.checked_mul(4))
        .context("TP2 output extent overflow")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StageInventory {
    geometry: ExpertGeometry,
    stages: usize,
}

impl StageInventory {
    fn new(geometry: ExpertGeometry, accepted_families: &[&str], stages: usize) -> Result<Self> {
        ensure!(geometry.family().is_some_and(|family| accepted_families.contains(&family)),
            "stage inventory does not accept the process expert family");
        (geometry.layers as usize).checked_add(stages).context("stage inventory overflow")?;
        Ok(Self { geometry, stages })
    }
}

static STAGE_INVENTORY: std::sync::OnceLock<StageInventory> = std::sync::OnceLock::new();

/// The family launch layer declares same-geometry absolute stages before loading
/// any arena. Like the process geometry, this inventory cannot change afterward.
pub fn register_stage_inventory(accepted_families: &[&str], stages: usize) -> Result<()> {
    let inventory = StageInventory::new(expert_geometry(), accepted_families, stages)?;
    let registered = STAGE_INVENTORY.get_or_init(|| inventory);
    ensure!(*registered == inventory, "process stage inventory already differs");
    Ok(())
}

pub(super) fn validate_layers(layers: &[usize], rank: u8) -> Result<()> {
    validate_layers_for(expert_geometry(), STAGE_INVENTORY.get().copied(), layers, rank)
}

fn validate_layers_for(geometry: ExpertGeometry, inventory: Option<StageInventory>,
    layers: &[usize], rank: u8) -> Result<()> {
    let stages = match inventory {
        Some(inventory) => {
            ensure!(inventory.geometry == geometry, "stage inventory geometry differs");
            inventory.stages
        }
        None => 0,
    };
    let bound = (geometry.layers as usize).checked_add(stages).context("stage inventory overflow")?;
    ensure!(rank < 2 && !layers.is_empty()
        && layers.windows(2).all(|ids| ids[0] < ids[1])
        && layers.iter().all(|&layer| layer < bound),
        "invalid TP2 rank or ordered absolute layer IDs");
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeOutputPolicy {
    TokenSums,
    KernelPlanes,
}

struct RankState<'a> {
    kernel: V41ExpertKernel<'a>,
    slots: [*mut c_void; 44],
}

pub(super) trait CompletionEvent {
    fn record(&self, stream: *mut c_void) -> Result<()>;
    fn drain(&self, stream: *mut c_void) -> Result<()>;
    fn wait(&self) -> Result<()>;
}

impl CompletionEvent for Event<'_> {
    fn record(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: enqueue's caller retains its rank-local stream through recording,
        // and any captured graph referencing this event drains and destroys before
        // this owner drops (using external record during stream capture keeps the
        // event synchronizable on Drop without a later eager enqueue).
        self.device
            .run(|| unsafe { self.device.library.cuda_event_record_external(self.raw, stream) })
    }
    fn drain(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: the caller already published every peer abort word and retains the stream.
        self.device
            .run(|| unsafe { self.device.library.cuda_stream_synchronize(stream) })
    }
    fn wait(&self) -> Result<()> {
        // SAFETY: the retained event outlives every queued operation using this arena.
        self.device
            .run(|| unsafe { self.device.library.cuda_event_synchronize(self.raw) })
    }
}

/// Must be the first owner field: drains before weights/scratch/output release.
pub(super) struct RankCompletion<E: CompletionEvent> {
    event: E,
    queued: bool,
    failed_record_stream: Option<usize>,
}

impl<E: CompletionEvent> RankCompletion<E> {
    pub(super) fn new(event: E) -> Self {
        Self {
            event,
            queued: false,
            failed_record_stream: None,
        }
    }
    /// As after a launch on `stream` whose completion record failed.
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn fail_record_for_test(&mut self, stream: *mut c_void) {
        self.failed_record_stream = Some(stream as usize);
    }
    pub(super) fn finish(
        &mut self,
        result: Result<()>,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        let recorded = self.event.record(stream);
        self.queued |= recorded.is_ok();
        if recorded.is_err() {
            self.failed_record_stream = Some(stream as usize);
        }
        let result = result.and(recorded);
        if result.is_err() {
            // An unmatched peer wait may precede this launch. Never drain here:
            // the engine publishes abort first, then drains every consumer.
            abort();
        }
        result
    }
}

impl<E: CompletionEvent> Drop for RankCompletion<E> {
    fn drop(&mut self) {
        if let Some(stream) = self.failed_record_stream {
            crate::shared::decode_graph::fatal_drain(
                self.event.drain(stream as *mut c_void),
                "RTX failed completion record Drop",
            );
        } else if self.queued {
            crate::shared::decode_graph::fatal_drain(self.event.wait(), "RTX rank completion Drop");
        }
    }
}

/// Exclusive to one rank's serialized stream; destroy graphs before this owner.
pub struct NativeTp2<'a> {
    completion: RankCompletion<Event<'a>>,
    device: Device<'a>,
    rank: u8,
    layers: Vec<usize>,
    geometry: ExpertGeometry,
    max_rows: usize,
    workspace_bytes: usize,
    states: DeviceOwner<'a, Vec<RankState<'a>>>,
    selection: RtxSelectionPolicy,
    output_policy: NativeOutputPolicy,
    nvfp4: bool,
    reduction_plan: Option<crate::shared::experts::ExpertReductionPlan>,
    weights: Rc<DeviceOwner<'a, Vec<ExpertWeights<'a>>>>,
    _scratch: Allocation<'a>,
    output: Allocation<'a>,
    reducer: V41Tp2ExpertReducer<'a>,
}

#[derive(Clone)]
pub struct NativeTp2Weights<'a> {
    device: Device<'a>,
    rank: u8,
    layers: Vec<usize>,
    max_rows: usize,
    workspace_bytes: usize,
    weights: Rc<DeviceOwner<'a, Vec<ExpertWeights<'a>>>>,
    selection: RtxSelectionPolicy,
    output_policy: NativeOutputPolicy,
}

impl<'a> NativeTp2Weights<'a> {
    pub fn execution(&self) -> Result<NativeTp2<'a>> {
        NativeTp2::execution(
            self.device,
            self.rank,
            self.layers.clone(),
            self.max_rows,
            self.workspace_bytes,
            self.weights.clone(),
            self.selection,
            self.output_policy,
        )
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
    pub fn uses_bf16_input(&self) -> bool {
        self.weights[0].is_nvfp4()
    }
    /// The same resident weights admitted at another row capacity: executions
    /// built from it size kernel capacities, scratch and output at `max_rows`.
    pub fn with_max_rows(&self, max_rows: usize) -> Result<Self> {
        let workspace_bytes = NativeTp2::workspace_bytes_for_format(self.device.library, max_rows,
            self.selection, self.output_policy, self.uses_bf16_input())?;
        Ok(Self { max_rows, workspace_bytes, ..self.clone() })
    }
}

impl<'a> NativeTp2<'a> {
    /// CPU-only load plan. Solver half cost is resident + staging from this
    /// plan; workspace is charged once per rank/lane, not once per layer.
    pub fn plan_layer(
        library: &NativeLibrary,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        layer: usize,
        rank: u8,
    ) -> Result<ExpertLoadBudget> {
        validate_layers(
            &[layer],
            rank,
        )?;
        ensure!(
            !ExpertFormat::of(catalog).is_nvfp4() && !ExpertFormat::of(catalog).is_exl3(),
            "NativeTp2 requires native MXFP4; use the checkpoint's native-format backend"
        );
        ExpertWeights::plan(
            library,
            catalog,
            ExpertLayer::BackboneTp2 {
                layer,
                rank: rank as usize,
            },
        )
    }

    /// Max kernel scratch across unique compiled capacities plus one FP32
    /// `[max_rows, hidden]` output. Weight and module bytes are separate.
    pub fn workspace_bytes_for(library: &NativeLibrary, max_rows: usize) -> Result<usize> {
        Self::workspace_bytes_for_selection(library, max_rows, RtxSelectionPolicy::CanonicalDecode)
    }

    pub fn workspace_bytes_for_selection(
        library: &NativeLibrary,
        max_rows: usize,
        selection: RtxSelectionPolicy,
    ) -> Result<usize> {
        Self::workspace_bytes_for_format(
            library,
            max_rows,
            selection,
            NativeOutputPolicy::TokenSums,
            false,
        )
    }

    pub fn workspace_bytes_for_format(
        library: &NativeLibrary,
        max_rows: usize,
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
        nvfp4: bool,
    ) -> Result<usize> {
        Ok(Self::allocation_sizes_for_format(library, max_rows, selection, output_policy, nvfp4)?
            .into_iter().sum())
    }

    pub fn allocation_sizes_for_format(library: &NativeLibrary, max_rows: usize,
        selection: RtxSelectionPolicy, output_policy: NativeOutputPolicy, nvfp4: bool) -> Result<[usize; 2]> {
        ensure!(
            !nvfp4
                || (output_policy == NativeOutputPolicy::KernelPlanes
                    && selection == RtxSelectionPolicy::FirstCapacity),
            "NVFP4 W4A4 requires BF16 route planes and explicit FirstCapacity selection"
        );
        let layer = ExpertLayer::BackboneTp2 { layer: 0, rank: 0 };
        let infos = kernel_capacities(max_rows, &if nvfp4 { library.nvfp4_expert_exports(3)? }
            else { library.native_expert_exports(3)? }.capacities)?
            .into_iter()
            .map(|capacity| layer.select_info(library, capacity, nvfp4))
            .collect::<Result<Vec<_>>>()?;
        if selection == RtxSelectionPolicy::CanonicalDecode && !nvfp4 {
            crate::shared::experts::ExpertReductionPlan::native(library, infos.iter().copied())?;
        }
        let scratch = infos
            .iter()
            .map(|info| usize::try_from(info.scratch_bytes))
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .max()
            .unwrap();
        Self::allocation_sizes(scratch, expert_geometry(), max_rows, output_policy, nvfp4)
    }

    pub(super) fn allocation_sizes(scratch: usize, geometry: ExpertGeometry, rows: usize,
        output_policy: NativeOutputPolicy, nvfp4: bool) -> Result<[usize; 2]> {
        let partial = Self::partial_bytes(geometry, rows, output_policy, nvfp4)?;
        scratch.checked_add(partial).context("TP2 workspace overflow")?;
        Ok([scratch, partial])
    }

    fn partial_bytes(
        geometry: ExpertGeometry,
        rows: usize,
        output_policy: NativeOutputPolicy,
        nvfp4: bool,
    ) -> Result<usize> {
        let columns = if output_policy == NativeOutputPolicy::KernelPlanes {
            geometry.topk as usize
        } else {
            1
        };
        rows.checked_mul(geometry.hidden as usize)
            .and_then(|n| n.checked_mul(columns))
            .and_then(|n| n.checked_mul(if nvfp4 { 2 } else { 4 }))
            .context("TP2 partial output extent overflow")
    }

    fn admit(
        device: Device<'a>,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        rank: u8,
        layers: &[usize],
        max_rows: usize,
        budget: usize,
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
    ) -> Result<usize> {
        validate_layers(layers, rank)?;
        let format = ExpertFormat::of(catalog);
        ensure!(!format.is_exl3(), "native TP2 excludes EXL3 checkpoints");
        let workspace = Self::workspace_bytes_for_format(
            device.library,
            max_rows,
            selection,
            output_policy,
            format.is_nvfp4(),
        )?;
        let selections = layers.iter().map(|&layer| ExpertLayer::BackboneTp2 {
            layer, rank: rank as usize }).collect::<Vec<_>>();
        let layout = ExpertWeights::arena_layout(device, catalog, selections.iter().copied())?;
        let plans = selections.into_iter().map(|layer| device.run(||
            ExpertWeights::plan(device.library, catalog, layer))).collect::<Result<Vec<_>>>()?;
        crate::shared::experts::weight_layout::admit(&layout,
            plans.iter().map(|p| p.device_staging_bytes).max().unwrap_or(0), workspace, budget)?;
        Ok(workspace)
    }

    /// Load each projection once into shared pinned banks, then pack each half
    /// on its owning GPU. Both rank budgets precede allocation and payload reads.
    pub fn load_pair(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
    ) -> Result<[Self; 2]> {
        Self::load_pair_with_selection(
            devices,
            catalog,
            layers,
            max_rows,
            budgets,
            RtxSelectionPolicy::CanonicalDecode,
        )
    }

    pub fn load_pair_with_selection(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
    ) -> Result<[Self; 2]> {
        ensure!(
            ExpertFormat::of(catalog) == ExpertFormat::Native,
            "NativeTp2 requires MXFP4; choose the native-format executor"
        );
        Self::load_pair_with_output(
            devices,
            catalog,
            layers,
            max_rows,
            budgets,
            selection,
            NativeOutputPolicy::TokenSums,
        )
    }

    pub fn load_pair_with_output(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
    ) -> Result<[Self; 2]> {
        let owners = Self::load_pair_weights(
            devices,
            catalog,
            layers,
            max_rows,
            budgets,
            selection,
            output_policy,
        )?;
        Ok([owners[0].execution()?, owners[1].execution()?])
    }

    pub fn load_pair_weights(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
    ) -> Result<[NativeTp2Weights<'a>; 2]> {
        ensure!(
            devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library),
            "invalid native TP2 device pair"
        );
        let label = format!(
            "experts/TP2 expert layer halves {layers:?}"
        );
        let _memory_scope = cuteafd_ffi::memory_ledger::scope_owned(&label);
        let workspaces = [
            Self::admit(
                devices[0],
                catalog,
                0,
                &layers,
                max_rows,
                budgets[0],
                selection,
                output_policy,
            )?,
            Self::admit(
                devices[1],
                catalog,
                1,
                &layers,
                max_rows,
                budgets[1],
                selection,
                output_policy,
            )?,
        ];
        let available = [budgets[0] - workspaces[0], budgets[1] - workspaces[1]];
        // Diagnostic A/B arm retains the previous loader with real I/O counters.
        let weights = if ExpertFormat::of(catalog).is_nvfp4()
            || std::env::var("CUTEAFD_TP2_SHARED_READ").as_deref() == Ok("0")
        {
            // SAFETY: each worker builds its own fresh rank backing and drains
            // all uploads. DeviceOwner retires that backing on its original GPU.
            unsafe {
                cuteafd_ffi::synchronized_load::load_pair(|rank| devices[rank].own(|| {
                    let _memory_scope = cuteafd_ffi::memory_ledger::scope_owned(&label);
                    let arena = ExpertWeights::arena(devices[rank], catalog,
                        layers.iter().map(|&layer| ExpertLayer::BackboneTp2 { layer, rank }))?;
                    let mut remaining = available[rank];
                    let mut loaded = Vec::with_capacity(layers.len());
                    for &layer in &layers {
                        let weight = ExpertWeights::load_into(devices[rank].library, catalog,
                            ExpertLayer::BackboneTp2 { layer, rank }, remaining, &arena)?;
                        remaining -= weight.budget().resident_bytes;
                        loaded.push(weight);
                    }
                    Ok(loaded)
                }))
            }?
        } else {
            ExpertWeights::load_tp2_pair(devices, catalog, &layers, available)?
        };
        let [left, right] = weights;
        let owners = [Rc::new(left), Rc::new(right)];
        Ok(std::array::from_fn(|rank| NativeTp2Weights {
            device: devices[rank],
            rank: rank as u8,
            layers: layers.clone(),
            max_rows,
            workspace_bytes: workspaces[rank],
            weights: owners[rank].clone(),
            selection,
            output_policy,
        }))
    }

    /// [`Self::load_pair_weights`] over halves a push group delivered
    /// (already transformed and published on their GPUs).
    #[allow(clippy::too_many_arguments)]
    pub fn pushed_pair_weights(
        devices: [Device<'a>; 2],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
        pushed: [Vec<ExpertWeights<'a>>; 2],
    ) -> Result<[NativeTp2Weights<'a>; 2]> {
        let workspaces = [Self::admit(devices[0], catalog, 0, &layers, max_rows, budgets[0], selection, output_policy)?,
            Self::admit(devices[1], catalog, 1, &layers, max_rows, budgets[1], selection, output_policy)?];
        let [left, right] = pushed;
        for (rank, weights) in [&left, &right].into_iter().enumerate() {
            ensure!(weights.len() == layers.len() && weights.iter().zip(&layers).all(|(w, &layer)|
                w.layer == ExpertLayer::BackboneTp2 { layer, rank }), "pushed TP2 halves differ from admission");
        }
        let owners = [Rc::new(devices[0].own(|| Ok(left))?), Rc::new(devices[1].own(|| Ok(right))?)];
        Ok(std::array::from_fn(|rank| NativeTp2Weights {
            device: devices[rank],
            rank: rank as u8,
            layers: layers.clone(),
            max_rows,
            workspace_bytes: workspaces[rank],
            weights: owners[rank].clone(),
            selection,
            output_policy,
        }))
    }

    pub fn load(
        device: Device<'a>,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        rank: u8,
        layers: Vec<usize>,
        max_rows: usize,
        budget: usize,
    ) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope_owned(&format!(
            "experts/TP2 expert layer halves {layers:?}"
        ));
        ensure!(
            ExpertFormat::of(catalog) == ExpertFormat::Native,
            "NativeTp2 requires MXFP4; choose the native-format executor"
        );
        let workspace_bytes = Self::admit(
            device,
            catalog,
            rank,
            &layers,
            max_rows,
            budget,
            RtxSelectionPolicy::CanonicalDecode,
            NativeOutputPolicy::TokenSums,
        )?;
        let weights = device.own(|| {
            let arena = ExpertWeights::arena(device, catalog,
                layers.iter().map(|&layer| ExpertLayer::BackboneTp2 { layer, rank: rank as usize }))?;
            let mut loaded = Vec::with_capacity(layers.len());
            let mut remaining = budget - workspace_bytes;
            for &layer in &layers {
                let weight = ExpertWeights::load_into(
                    device.library,
                    catalog,
                    ExpertLayer::BackboneTp2 {
                        layer,
                        rank: rank as usize,
                    },
                    remaining,
                    &arena,
                )?;
                remaining -= weight.budget().resident_bytes;
                loaded.push(weight);
            }
            Ok(loaded)
        })?;
        Self::finish_load(
            device,
            rank,
            layers,
            max_rows,
            workspace_bytes,
            weights,
            RtxSelectionPolicy::CanonicalDecode,
            NativeOutputPolicy::TokenSums,
        )
    }

    fn finish_load(
        device: Device<'a>,
        rank: u8,
        layers: Vec<usize>,
        max_rows: usize,
        workspace_bytes: usize,
        weights: DeviceOwner<'a, Vec<ExpertWeights<'a>>>,
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
    ) -> Result<Self> {
        Self::execution(
            device,
            rank,
            layers,
            max_rows,
            workspace_bytes,
            Rc::new(weights),
            selection,
            output_policy,
        )
    }

    /// Each lane shares only immutable weights; launch slots, scratch, output and
    /// completion events are allocated afresh on the weight owner's device.
    pub fn fork_lane(&self) -> Result<Self> {
        Self::execution(
            self.device,
            self.rank,
            self.layers.clone(),
            self.max_rows,
            self.workspace_bytes,
            self.weights.clone(),
            self.selection,
            self.output_policy,
        )
    }

    pub fn execution(
        device: Device<'a>,
        rank: u8,
        layers: Vec<usize>,
        max_rows: usize,
        workspace_bytes: usize,
        weights: Rc<DeviceOwner<'a, Vec<ExpertWeights<'a>>>>,
        selection: RtxSelectionPolicy,
        output_policy: NativeOutputPolicy,
    ) -> Result<Self> {
        validate_layers(&layers, rank)?;
        ensure!(
            weights.device.id == device.id
                && std::ptr::eq(weights.device.library, device.library)
                && weights.len() == layers.len(),
            "native TP2 weight owner mismatch"
        );
        let geometry = expert_geometry();
        let nvfp4 = weights[0].is_nvfp4();
        ensure!(
            weights.iter().all(|weight| weight.is_nvfp4() == nvfp4),
            "native TP2 mixed weight formats"
        );
        ensure!(
            !nvfp4
                || (output_policy == NativeOutputPolicy::KernelPlanes
                    && selection == RtxSelectionPolicy::FirstCapacity),
            "NVFP4 W4A4 requires BF16 route planes and explicit FirstCapacity selection"
        );
        let kernels = device.run(|| {
            kernel_capacities(max_rows, &if nvfp4 { device.library.nvfp4_expert_exports(3)? }
                else { device.library.native_expert_exports(3)? }.capacities)?
                .into_iter()
                .map(|c| {
                    ExpertLayer::BackboneTp2 {
                        layer: layers[0],
                        rank: rank as usize,
                    }
                    .select_kernel(device.library, c, nvfp4)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        for kernel in &kernels {
            let info = kernel.info();
            ensure!(
                info.hidden_size == geometry.hidden
                    && info.topk == geometry.topk
                    && info.experts == geometry.experts
                    && info.logical_intermediate == geometry.intermediate / 2
                    && info.input_dtype == if nvfp4 { 1 } else { 7 }
                    && (kernel.output_kind() == V41ExpertOutputKind::Bf16Routes) == nvfp4,
                "TP2 native geometry/format mismatch"
            );
        }
        let reduction_plan = match selection {
            RtxSelectionPolicy::FirstCapacity | RtxSelectionPolicy::FixedCapacity => None,
            RtxSelectionPolicy::CanonicalDecode if !nvfp4 => {
                Some(crate::shared::experts::ExpertReductionPlan::native(
                    device.library,
                    kernels.iter().map(|k| *k.info()),
                )?)
            }
            RtxSelectionPolicy::CanonicalDecode => None,
            RtxSelectionPolicy::Int8Decode | RtxSelectionPolicy::C6Decode =>
                bail!("native experts have no FITQ decode exports"),
        };
        let scratch_bytes = kernels
            .iter()
            .map(|k| k.info().scratch_bytes as usize)
            .max()
            .unwrap();
        let [scratch_bytes, partial_bytes] = Self::allocation_sizes(
            scratch_bytes, geometry, max_rows, output_policy, nvfp4)?;
        let scratch = Allocation::new(device, scratch_bytes, Tag::workspace("experts/rtx-native-scratch"))?;
        let output = Allocation::new(device, partial_bytes, Tag::workspace("experts/rtx-native-output"))?;
        let stream = Stream::new(device)?;
        let states = device.own(|| {
            let mut states = Vec::with_capacity(kernels.len());
            for kernel in kernels {
                let mut slots = [std::ptr::null_mut(); 44];
                // SAFETY: one startup stream initializes the arena, drained before publication.
                let initialized = unsafe {
                    kernel.bind_scratch(scratch.buffer.ptr, scratch_bytes as u64, &mut slots)?;
                    kernel.initialize_scratch(scratch.buffer.ptr, scratch_bytes as u64, stream.raw)
                };
                let drained = stream.drain();
                initialized.and(drained)?;
                states.push(RankState { kernel, slots });
            }
            Ok(states)
        })?;
        let reducer = device.run(|| device.library.v41_tp2_expert_reducer())?;
        ensure!(
            output_policy == NativeOutputPolicy::KernelPlanes
                || if geometry.same_shape(&ExpertGeometry::DEEPSEEK_V41) {
                    reducer.supports_route_sums()
                } else {
                    reducer.supports_geometry_route_sums()
                },
            "TP2 ordered FP32 route sums unavailable"
        );
        Ok(Self {
            completion: RankCompletion::new(Event::new(device)?),
            device,
            rank,
            layers,
            geometry,
            max_rows,
            workspace_bytes,
            states,
            selection,
            output_policy,
            nvfp4,
            reduction_plan,
            weights,
            _scratch: scratch,
            output,
            reducer,
        })
    }

    pub fn immutable_weights(&self) -> NativeTp2Weights<'a> {
        NativeTp2Weights {
            device: self.device,
            rank: self.rank,
            layers: self.layers.clone(),
            max_rows: self.max_rows,
            workspace_bytes: self.workspace_bytes,
            weights: self.weights.clone(),
            selection: self.selection,
            output_policy: self.output_policy,
        }
    }

    pub(super) fn allocation(&self) -> &Allocation<'a> {
        &self.output
    }
    pub(super) fn execution_device(&self) -> Device<'a> {
        self.device
    }
    pub(super) fn bytes_per_expert(&self, layer: usize) -> Result<usize> {
        ensure!(
            self.layers.contains(&layer),
            "TP2 weight metadata layer unavailable"
        );
        Ok(self.weights[super::resident_index(&self.layers, layer)?]
            .budget()
            .resident_bytes
            / self.geometry.experts as usize)
    }

    fn execution_index(&self, rows: usize) -> Result<usize> {
        self.selection.execution_index(
            rows,
            rows,
            self.states
                .iter()
                .map(|state| state.kernel.info().capacity_rows as usize),
            || {
                self.reduction_plan
                    .as_ref()
                    .context("missing canonical TP2 plan")?
                    .execution_index(
                        rows,
                        rows,
                        self.states
                            .iter()
                            .map(|state| state.kernel.info().capacity_rows as usize),
                    )
            },
        )
    }
}

impl RtxExpertLayer for NativeTp2<'_> {
    fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        for (index, weight) in self.weights.iter().enumerate() {
            weight.allocation_receipts(inventory, &format!("{name}.weight.{}", self.layers[index]))?;
        }
        inventory.device(&format!("{name}.scratch"), self._scratch.buffer)?;
        inventory.device(&format!("{name}.output"), self.output.buffer)
    }

    fn shard(&self) -> RtxShard {
        RtxShard::Tp2 { rank: self.rank }
    }
    fn partial(&self) -> PartialDtype {
        if self.nvfp4 {
            PartialDtype::Bf16
        } else {
            PartialDtype::F32
        }
    }
    fn uses_fp8_input(&self) -> bool { !self.nvfp4 }
    fn partial_layout(&self, rows: usize) -> Result<PartialLayout> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "invalid TP2 partial rows"
        );
        let kind = self.states[self.execution_index(rows)?]
            .kernel
            .output_kind();
        Ok(
            if self.output_policy == NativeOutputPolicy::TokenSums
                || kind == V41ExpertOutputKind::Fp32Tokens
            {
                PartialLayout::Tokens
            } else {
                PartialLayout::Routes {
                    topk: self.geometry.topk as usize,
                }
            },
        )
    }
    fn layers(&self) -> &[usize] {
        &self.layers
    }
    fn device(&self) -> i32 {
        self.device.id
    }
    fn prime_steps(&self, rows: usize) -> Vec<(UsagePhase, usize)> {
        self.states.iter().map(|state| (UsagePhase::Prefill, rows.min(state.kernel.info().capacity_rows as usize))).collect()
    }
    fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    fn decode_chunk_rows(&self) -> usize {
        self.reduction_plan.as_ref().map_or(usize::MAX, |plan| plan.decode_rows())
    }
    fn group_rows(&self, rows: usize) -> Result<usize> {
        if rows == 0 {
            return Ok(self
                .states
                .last()
                .context("no installed TP2 expert capacity")?
                .kernel
                .group_rows());
        }
        ensure!(rows <= self.max_rows, "invalid TP2 grouping row count");
        let selected = self.execution_index(rows)?;
        self.states[selected].kernel.group_rows_for(rows)
    }
    fn output(&self) -> *mut c_void {
        self.output.buffer.ptr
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
        let result = (|| {
            ensure!(
                self.layers.contains(&layer) && (1..=self.max_rows).contains(&rows),
                "TP2 layer/rows not resident"
            );
            let wire = match (self.nvfp4, input) {
                (false, ExpertInput::Fp8K32(wire)) | (true, ExpertInput::Bf16(wire)) => wire,
                _ => bail!("native TP2 input does not match checkpoint format"),
            };
            ensure!(
                !wire.is_null() && !routes.ids.is_null() && !routes.weights.is_null(),
                "null TP2 input"
            );
            let selected = self.execution_index(rows)?;
            self.device.run(|| {
                let state = &mut self.states[selected];
                // SAFETY: caller retains complete rank-local inputs and owns exclusive stream/output use.
                unsafe {
                    self.weights[super::resident_index(&self.layers, layer)?]
                        .bind(&state.kernel, &mut state.slots)?;
                    state.slots[0] = wire;
                    state.slots[1] = routes.ids;
                    state.slots[2] = routes.weights;
                    let info = state.kernel.info();
                    state.kernel.launch(&V41ExpertLaunchArgs {
                        tensors: state.slots,
                        num_tokens: rows as i32,
                        max_rows: info.max_rows,
                        scatter_rows: rows as i32 * self.geometry.topk as i32,
                        rows_padded: info.rows_padded,
                        max_tasks: info.max_tasks,
                        max_phys_tiles: info.max_phys_tiles,
                        max_active_clusters: info.max_active_clusters,
                        stream,
                    })?;
                    let mut source = CuteafdDeviceBuffer {
                        ptr: state.slots[41],
                        bytes: output_bytes(self.geometry, rows)?,
                        device_id: self.device.id,
                        flags: 0,
                    };
                    match state.kernel.output_kind() {
                        V41ExpertOutputKind::Fp32Routes => {
                            source.bytes *= self.geometry.topk as usize;
                            if self.output_policy == NativeOutputPolicy::KernelPlanes {
                                self.device.library.copy_d2d_async(
                                    self.output.buffer,
                                    source,
                                    source.bytes,
                                    stream,
                                )
                            } else if self.geometry.same_shape(&ExpertGeometry::DEEPSEEK_V41) {
                                self.reducer.sum_routes(
                                    source,
                                    self.output.buffer,
                                    rows as u32,
                                    stream,
                                )
                            } else {
                                self.reducer.sum_routes_geometry(
                                    source,
                                    self.output.buffer,
                                    rows as u32,
                                    self.geometry,
                                    stream,
                                )
                            }
                        }
                        V41ExpertOutputKind::Fp32Tokens => self.device.library.copy_d2d_async(
                            self.output.buffer,
                            source,
                            source.bytes,
                            stream,
                        ),
                        V41ExpertOutputKind::Bf16Routes => {
                            source.bytes = source.bytes / 2 * self.geometry.topk as usize;
                            self.device.library.copy_d2d_async(
                                self.output.buffer,
                                source,
                                source.bytes,
                                stream,
                            )
                        }
                    }
                }
            })
        })();
        self.completion.finish(result, stream, abort)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_absolute_inventory_accepts_sparse_ids_and_rejects_aliases() {
        for rank in 0..2 {
            assert!(validate_layers(&[0, 2, 4], rank).is_ok());
            for invalid in [&[][..], &[2, 2], &[3, 1], &[expert_geometry().layers as usize]] {
                assert!(validate_layers(invalid, rank).is_err());
            }
        }
        assert!(validate_layers(&[0], 2).is_err());
    }

    #[test]
    fn absolute_stages_require_matching_declared_inventory() {
        let geometry = expert_geometry();
        let accepted = [geometry.family().unwrap()];
        let first = geometry.layers as usize;
        for stages in [0, 1, 3, 5] {
            let inventory = StageInventory::new(geometry, &accepted, stages).unwrap();
            for rank in 0..2 {
                let layers: Vec<_> = std::iter::once(0).chain(first..first + stages).collect();
                assert!(validate_layers_for(geometry, Some(inventory), &layers, rank).is_ok());
                assert!(validate_layers_for(geometry, Some(inventory), &[first + stages], rank).is_err());
            }
        }
        assert!(StageInventory::new(geometry, &[], 1).is_err());
        assert!(StageInventory::new(geometry, &accepted, usize::MAX).is_err());
        assert!(validate_layers_for(geometry, None, &[first], 0).is_err());
        let other = ExpertGeometry { layers: geometry.layers + 1, ..geometry };
        let inventory = StageInventory::new(geometry, &accepted, 1).unwrap();
        assert!(validate_layers_for(other, Some(inventory), &[0], 0).is_err());
    }

    #[test]
    fn queued_drop_waits_before_releasing_storage() -> Result<()> {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc, Arc, Condvar, Mutex,
        };
        struct PendingEvent {
            gate: Arc<(Mutex<bool>, Condvar)>,
            waiting: mpsc::Sender<()>,
        }
        impl CompletionEvent for PendingEvent {
            fn record(&self, _: *mut c_void) -> Result<()> {
                Ok(())
            }
            fn drain(&self, _: *mut c_void) -> Result<()> {
                self.wait()
            }
            fn wait(&self) -> Result<()> {
                self.waiting.send(())?;
                let (lock, wake) = &*self.gate;
                let _complete = wake
                    .wait_while(lock.lock().unwrap(), |done| !*done)
                    .unwrap();
                Ok(())
            }
        }
        struct Storage(Arc<AtomicUsize>);
        impl Drop for Storage {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct Executor {
            completion: RankCompletion<PendingEvent>,
            _storage: Storage,
        }
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let freed = Arc::new(AtomicUsize::new(0));
        let (started, waiting) = mpsc::channel();
        let mut executor = Executor {
            completion: RankCompletion::new(PendingEvent {
                gate: gate.clone(),
                waiting: started,
            }),
            _storage: Storage(freed.clone()),
        };
        executor
            .completion
            .finish(Ok(()), std::ptr::null_mut(), &mut || {
                panic!("success must not abort")
            })?;
        let (returned, done) = mpsc::channel();
        let dropper = std::thread::spawn(move || {
            drop(executor);
            returned.send(()).unwrap();
        });
        waiting.recv_timeout(std::time::Duration::from_secs(30))?;
        let released_early = freed.load(Ordering::SeqCst);
        let returned_early = done.try_recv().is_ok();
        // Release before asserting, so a regression never leaves a blocked thread.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        dropper.join().unwrap();
        assert_eq!(released_early, 0);
        assert!(!returned_early);
        assert_eq!(freed.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn rank1_launch_error_aborts_waiting_rank0_before_return_without_inline_drain() -> Result<()> {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc, Arc, Condvar, Mutex,
        };
        use std::time::Duration;
        struct ProbeEvent {
            fail_record: bool,
            gate: Arc<(Mutex<bool>, Condvar)>,
            drains: Arc<AtomicUsize>,
        }
        impl CompletionEvent for ProbeEvent {
            fn record(&self, _: *mut c_void) -> Result<()> {
                ensure!(!self.fail_record, "injected record failure");
                Ok(())
            }
            fn drain(&self, _: *mut c_void) -> Result<()> {
                self.wait()
            }
            fn wait(&self) -> Result<()> {
                self.drains.fetch_add(1, Ordering::SeqCst);
                let (lock, wake) = &*self.gate;
                let _aborted = wake
                    .wait_while(lock.lock().unwrap(), |aborted| !*aborted)
                    .unwrap();
                Ok(())
            }
        }
        for (fail_launch, fail_record) in [(true, false), (false, true), (true, true)] {
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            let peer_gate = gate.clone();
            let (waiting_tx, waiting_rx) = mpsc::channel();
            let (peer_tx, peer_rx) = mpsc::channel();
            let peer = std::thread::spawn(move || {
                let (lock, wake) = &*peer_gate;
                let guard = lock.lock().unwrap();
                waiting_tx.send(()).unwrap();
                let _aborted = wake.wait_while(guard, |aborted| !*aborted).unwrap();
                peer_tx.send(()).unwrap();
            });
            waiting_rx.recv_timeout(Duration::from_secs(30))?;
            let rank_gate = gate.clone();
            let drains = Arc::new(AtomicUsize::new(0));
            let rank_drains = drains.clone();
            let (returned_tx, returned_rx) = mpsc::channel();
            let rank = std::thread::spawn(move || {
                let mut completion = RankCompletion::new(ProbeEvent {
                    fail_record,
                    gate: rank_gate.clone(),
                    drains: rank_drains.clone(),
                });
                let mut abort = || {
                    *rank_gate.0.lock().unwrap() = true;
                    rank_gate.1.notify_all();
                };
                let launch = if fail_launch {
                    Err(anyhow::anyhow!("injected rank1 launch failure"))
                } else {
                    Ok(())
                };
                let result = completion.finish(launch, std::ptr::null_mut(), &mut abort);
                returned_tx
                    .send((
                        result.is_err(),
                        *rank_gate.0.lock().unwrap(),
                        rank_drains.load(Ordering::SeqCst),
                    ))
                    .unwrap();
                drop(completion);
            });
            let returned = returned_rx.recv_timeout(Duration::from_secs(30));
            // Always release before assertions, so a regression cannot hang the suite.
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            peer.join().unwrap();
            rank.join().unwrap();
            assert_eq!(returned?, (true, true, 0));
            assert_eq!(
                drains.load(Ordering::SeqCst),
                1,
                "Drop drains only after abort"
            );
            peer_rx.recv_timeout(Duration::from_secs(30))?;
        }
        Ok(())
    }

    #[test]
    fn capacities_round_up_once() {
        for (rows, expected) in [
            (1, vec![1]),
            (3, vec![1, 16]),
            (80, vec![1, 16, 80]),
            (255, vec![1, 16, 80, 256]),
            (4096, vec![1, 16, 80, 256, 1024, 4096]),
        ] {
            assert_eq!(kernel_capacities(rows, &[1,16,80,256,1024,4096]).unwrap(), expected);
        }
        assert!(kernel_capacities(0, &[1,16,80,256,1024,4096]).is_err());
        assert!(kernel_capacities(4097, &[1,16,80,256,1024,4096]).is_err());
    }
    #[test]
    fn output_extent_uses_each_geometry() {
        for g in [
            ExpertGeometry::DEEPSEEK_V41,
            ExpertGeometry::DEEPSEEK_V4_FLASH,
            ExpertGeometry::DEEPSEEK_V4_PRO,
        ] {
            for rows in [1, 3, 16, 80, 255, 4096] {
                assert_eq!(output_bytes(g, rows).unwrap(), rows * g.hidden as usize * 4);
            }
        }
        assert!(output_bytes(ExpertGeometry::DEEPSEEK_V4_PRO, usize::MAX).is_err());
    }
}

#[cfg(any(test, feature = "test-support"))]
impl NativeTp2Weights<'_> {
    pub fn visit(&self, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        for (layer, w) in self.layers.iter().zip(self.weights.iter()) {
            for (plane, b) in w.buffers.iter().enumerate() {
                f(format!("gpu{}.tp2.layers.{layer}.plane{plane}", self.device.id), b.buffer);
            }
        }
    }
}
