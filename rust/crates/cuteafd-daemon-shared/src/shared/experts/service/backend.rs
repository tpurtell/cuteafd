//! Select expert storage and execution from the checkpoint format at startup.
use super::*;
use crate::shared::experts::execution::ExpertExecution;
use crate::shared::experts::exl3::{execution::Exl3Epilogue, worker::Exl3Worker, Exl3Weights};
use crate::shared::experts::fp8::{worker::Fp8Worker, Fp8Weights};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_placement::OfficialV41Catalog;
use cuteafd_transport::{ExpertProtocolV2DeviceResponseRef, ExpertProtocolV2ResponseRef};
use std::rc::Rc;

pub(super) enum Weights<'a> {
    Full(Vec<ExpertWeights<'a>>),
    Exl3(Rc<Vec<Exl3Weights<'a>>>),
    Fp8(Vec<Rc<Fp8Weights<'a>>>),
    ErgoMxfp4(Vec<super::super::fp8::Fp8Layer<'a>>),
    Pmul1x(Vec<Rc<crate::shared::experts::pmul1x::weights::PmulWeights<'a>>>),
    Exlr8(Vec<crate::shared::experts::exlr8::Exlr8Weights<'a>>),
    Qwen4Moe(super::qwen4_moe::Qwen4MoeWeights<'a>),
}

impl<'a> Weights<'a> {
    pub(super) fn load_inventory(&self) -> Vec<cuteafd_core::expert_geometry::SparkAllocationTerm> {
        let budgets: Vec<_> = match self {
            Self::Qwen4Moe(weights) => return weights.load_inventory(),
            Self::Full(weights) => weights.iter().map(|w| w.budget).collect(),
            Self::Exl3(weights) => weights.iter().map(|w| w.budget).collect(),
            Self::Fp8(_) | Self::ErgoMxfp4(_) => return vec![],
            Self::Pmul1x(weights) => weights.iter().map(|weight| weight.budget).collect(),
            Self::Exlr8(weights) => weights.iter().map(|weight| {
                let mut budget = weight.budget;
                budget.read_scratch_bytes -= weight.layout.host_bytes();
                budget
            }).collect(),
        };
        let terms = [
            ("device", "expert_load_staging", budgets.iter().map(|b| b.device_staging_bytes).max().unwrap_or(0)),
            ("pinned", "expert_load_staging", budgets.iter().map(|b| b.pinned_host_bytes).max().unwrap_or(0)),
            ("host", "expert_load_read_scratch", budgets.iter().map(|b| b.read_scratch_bytes).max().unwrap_or(0)),
        ];
        terms.into_iter().map(|(space, scope, bytes)| cuteafd_core::expert_geometry::SparkAllocationTerm {
            space: space.into(), scope: scope.into(), tensor: None, format: None, bytes: bytes as u64,
            allocations: 0,
            method: "checkpoint loader plan high-water payload; sequential layer maxima; transient, not retained; allocation count not sampled".into(),
        }).collect()
    }

    pub(super) fn retained_host_inventory(&self) -> Result<Vec<cuteafd_core::expert_geometry::SparkAllocationTerm>> {
        match self {
            Self::Exlr8(weights) => retained_host_terms("exlr8", weights.iter().map(|weight| weight.layout.host_bytes())),
            Self::Pmul1x(weights) => retained_host_terms("pmul1x", weights.iter().map(|weight| weight.host_bytes())),
            _ => Ok(vec![]),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Full(weights) => weights.len(),
            Self::ErgoMxfp4(weights) => weights.len(),
            Self::Pmul1x(weights) => weights.len(),
            Self::Exlr8(weights) => weights.len(),
            Self::Exl3(weights) => weights.len(),
            Self::Fp8(experts) => experts.iter().map(|group| group.layers.len()).sum(),
            Self::Qwen4Moe(weights) => weights.len(),
        }
    }
    pub(super) fn layer_ids(&self) -> Result<Vec<usize>> {
        match self {
            Self::Full(weights) => Ok(weights.iter().map(|weight| weight.layer.layer()).collect()),
            Self::ErgoMxfp4(weights) => Ok(weights.iter().map(|weight| weight.layer).collect()),
            Self::Pmul1x(weights) => Ok(weights.iter().map(|weight| weight.layer()).collect()),
            Self::Exlr8(weights) => Ok(weights.iter().map(|weight| weight.layout.layer).collect()),
            Self::Exl3(weights) => weights.iter().map(|weight| match weight.layout.layer {
                cuteafd_loader_placement::V41Exl3Layer::Backbone(layer) => Ok(layer),
                _ => anyhow::bail!("draft layer in resident Spark backbone"),
            }).collect(),
            Self::Fp8(experts) => {
                let mut ids = experts.iter().flat_map(|group| &group.layers).map(|layer| layer.layer).collect::<Vec<_>>();
                ids.sort_unstable();
                Ok(ids)
            },
            Self::Qwen4Moe(weights) => Ok(weights.layer_ids()),
        }
    }

    pub(super) fn loaded_residency(&self, library: &NativeLibrary, capacity: u32)
        -> Result<(u64, Vec<cuteafd_core::RoutedSparkSlice>)> {
        use cuteafd_core::SparkSlice;
        if let Self::Qwen4Moe(weights) = self { return weights.loaded_residency(library); }
        let mut resident = 0u64;
        let mut slices = Vec::<cuteafd_core::RoutedSparkSlice>::with_capacity(self.len());
        match self {
            Self::Full(weights) => for weight in weights {
                let info = weight.layer.select_info(library, capacity, weight.is_nvfp4())?;
                ensure!(weight.intermediate() == info.kernel_intermediate as usize,
                    "native resident carrier width differs from installed kernel");
                resident = resident.checked_add(u64::try_from(weight.resident_bytes()?)?)
                    .context("native resident sum overflow")?;
                slices.push(SparkSlice { unit_map: None, layer: u32::try_from(weight.layer.layer())?,
                    first: u32::try_from(weight.layer.native_shard()?.first)?,
                    width: info.logical_intermediate, stored_width: info.kernel_intermediate,
                    tiers: vec![], projection_counts: vec![] }.into());
            },
            Self::Exl3(weights) => for weight in weights.iter() {
                let plan = &weight.layout;
                let layer = match plan.layer {
                    cuteafd_loader_placement::V41Exl3Layer::Backbone(layer) => layer,
                    _ => anyhow::bail!("draft layer in resident Spark backbone"),
                };
                resident = resident.checked_add(u64::try_from(weight.resident_bytes())?)
                    .context("EXL3 resident sum overflow")?;
                slices.push(SparkSlice { unit_map: plan.unit_map.as_ref().map(|map| map.fingerprint()), layer: u32::try_from(layer)?,
                    first: u32::try_from(plan.intermediate_start)?, width: u32::try_from(plan.intermediate)?,
                    stored_width: u32::try_from(plan.intermediate)?,
                    tiers: plan.tiers.iter().copied().map(u32::try_from).collect::<Result<_, _>>()?,
                    projection_counts: plan.projection_counts.iter().map(|counts| Ok([
                        u32::try_from(counts[0])?, u32::try_from(counts[1])?, u32::try_from(counts[2])?,
                    ])).collect::<Result<_, std::num::TryFromIntError>>()? }.into());
            },
            Self::Pmul1x(weights) => {
                if let Some(first) = weights.first() {
                    let backing = first.backing()?;
                    resident = u64::try_from(backing.bytes)?;
                    for weight in weights {
                        let owner = weight.backing()?;
                        ensure!(owner.ptr == backing.ptr && owner.bytes == backing.bytes && owner.device_id == backing.device_id,
                            "PMUL Spark views do not share one physical rank arena");
                        slices.push(cuteafd_core::RoutedSparkSlice::Pmul1x(weight.spark_slice()?.clone()));
                    }
                }
            },
            Self::Exlr8(weights) => for weight in weights {
                let layout = &weight.layout;
                resident = resident.checked_add(layout.resident_bytes as u64).context("EXLR8 resident sum overflow")?;
                slices.push(layout.spark_slice()?.into());
            },
            Self::ErgoMxfp4(weights) => for weight in weights {
                ensure!(weight.slice.width == weight.slice.stored_width, "Ergo MXFP4 resident width padded");
                for plane in weight.up_down_planes()? {
                    resident = resident.checked_add(u64::try_from(plane.bytes)?)
                        .context("Ergo MXFP4 resident sum overflow")?;
                }
                slices.push(weight.slice.clone().into());
            },
            Self::Fp8(experts) => {
                for group in experts {
                    resident = resident.checked_add(u64::try_from(group.resident_bytes())?)
                        .context("native expert group resident overflow")?;
                    for layer in &group.layers {
                        ensure!(layer.slice.stored_width as usize == group.module.info().slice,
                            "loaded native slice differs from installed package");
                        slices.push(layer.slice.clone().into());
                    }
                }
            }
            Self::Qwen4Moe(_) => unreachable!("reported above"),
        }
        // Payload views omit alignment gaps. Report the retained physical roots
        // once, for both mount arenas and unchanged ReadyArena push owners.
        let physical = [library.cuda_get_device()?];
        let mut inventory = crate::shared::memory::receipts::Inventory::new(
            cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?, "spark",
            cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
            cuteafd_core::memory_layout::Category::Experts, "expert weights");
        match self {
            Self::Full(weights) => for (index, weight) in weights.iter().enumerate() {
                weight.allocation_receipts(&mut inventory, &format!("layer.{index}"))?;
            },
            Self::Exl3(weights) => for (index, weight) in weights.iter().enumerate() {
                weight.allocation_receipts(&mut inventory, &format!("layer.{index}"))?;
            },
            Self::Pmul1x(weights) => for weight in weights {
                weight.allocation_receipts(&mut inventory, &format!("layer.{}", weight.layer()))?;
            },
            Self::Exlr8(weights) => for (index, weight) in weights.iter().enumerate() {
                weight.allocation_receipts(&mut inventory, &format!("layer.{index}"))?;
            },
            Self::ErgoMxfp4(weights) => for weight in weights {
                weight.allocation_receipts(&mut inventory, &format!("layer.{}", weight.layer))?;
            },
            Self::Fp8(groups) => for group in groups {
                for weight in &group.layers {
                    weight.allocation_receipts(&mut inventory, &format!("layer.{}", weight.layer))?;
                }
            },
            Self::Qwen4Moe(_) => unreachable!("reported above"),
        }
        let physical = super::super::weight_layout::backing_bytes(&inventory.receipts)?;
        ensure!(physical >= resident, "Spark physical roots undercount expert payload");
        slices.sort_unstable_by_key(cuteafd_core::RoutedSparkSlice::layer);
        Ok((physical, slices))
    }

    pub(super) fn validate_ingress(&self, library: &NativeLibrary,
        model: &cuteafd_transport::worker_selection::ModelAdmission) -> Result<()> {
        if let Self::Qwen4Moe(_) = self { return super::qwen4_moe::Qwen4MoeWeights::validate_ingress(model); }
        if matches!(self, Self::Pmul1x(_)) { return model.validate_pmul1x(); }
        if matches!(self, Self::Exlr8(_)) {
            ensure!(model.endpoints.iter().all(|endpoint| endpoint.ingress == cuteafd_core::SparkIngress::Fp8K32),
                "EXLR8 backend requires FP8 K32 ingress");
            return Ok(());
        }
        let (fp8, bf16) = match self {
            Self::Full(weights) => {
                let first = weights.first().context("sealed native worker has no weights")?;
                let input = first.layer.select_info(library, model.compiled_capacity(), first.is_nvfp4())?.input_dtype;
                (input == cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32 as u32,
                    input == cuteafd_transport::ExpertV2Dtype::Bf16 as u32)
            }
            Self::ErgoMxfp4(_) => (true, false),
            Self::Exl3(_) => match Exl3Worker::input_format(Some(model))? {
                super::super::exl3::execution::Exl3InputFormat::Bf16 => (false, true),
                super::super::exl3::execution::Exl3InputFormat::Fp8K32 => (true, false),
            },
            Self::Exlr8(_) | Self::Pmul1x(_) | Self::Qwen4Moe(_) => unreachable!("validated above"),
            Self::Fp8(experts) => (
                experts.iter().all(|group| group.wire_input()),
                experts.iter().all(|group| !group.module.info().nvfp4_input
                    && (!group.wire_input() || group.bf16_module.is_some()))),
        };
        let nvfp4 = matches!(self, Self::Fp8(experts) if !experts.is_empty()
            && experts.iter().all(|group| group.module.info().nvfp4_input));
        for endpoint in &model.endpoints {
            let supported = if endpoint.ingress == cuteafd_core::SparkIngress::Nvfp4 { nvfp4 }
            else if endpoint.ingress == cuteafd_core::SparkIngress::Native {
                match self {
                    Self::Fp8(experts) => !experts.is_empty()
                        && experts.iter().all(|group| group.module.info().supports_native_ingress()),
                    _ => false,
                }
            } else { supports_ingress(endpoint.ingress, fp8, bf16) };
            ensure!(supported, "loaded Spark backend does not support sealed ingress {:?}", endpoint.ingress);
        }
        Ok(())
    }

    /// Logical intermediate values this worker loaded per expert, reported as
    /// part of the structured startup evidence. `None` when nothing is resident
    /// (an all-remote worker), where the value would be a claim, not a fact.
    pub(super) fn intermediate(&self) -> Option<usize> {
        match self {
            Self::Full(weights) => weights.first().map(|weight| weight.intermediate()),
            // EXL3 packs its own tiered layout; the logical intermediate is the
            // checkpoint's own value, reported by the EXL3 weights themselves.
            // Qwen4 MoE stores whole units per present expert; its slices report their width.
            Self::Exl3(_) | Self::Exlr8(_) | Self::Pmul1x(_) | Self::Qwen4Moe(_) => None,
            Self::ErgoMxfp4(weights) => weights.first().map(|w| w.slice.width as usize)
                .filter(|width| weights.iter().all(|w| w.slice.width as usize == *width)),
            Self::Fp8(experts) => experts.first().map(|group| group.module.info().slice)
                .filter(|width| experts.iter().all(|group| group.module.info().slice == *width)),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execution<'s>(
        &'s self,
        library: &'a NativeLibrary,
        config: &NativeExpertServiceConfig,
        compiled: u32,
        extent: cuteafd_core::OwnerExtent,
        remaining: usize,
        modules: &mut super::modules::WarmModules<'a>,
        epilogue: Exl3Epilogue,
        directions: Option<&'s super::super::exl3::reply_ref::DirectionTable<'a>>,
    ) -> Result<Execution<'s, 'a>> {
        let staged = match self { Self::Full(weights) => weights.first().is_some_and(|weight| !weight.is_nvfp4()),
            Self::Exlr8(_) | Self::Qwen4Moe(_) => true, _ => false };
        let remaining = if staged {
            let geometry = cuteafd_core::expert_geometry();
            let waves = match self {
                Self::Full(weights) => {
                    let info = weights.first().context("native weights empty")?.layer.select_info(library, compiled, false)?;
                    cuteafd_loader_placement::serving_capacity::spark_waves::staging_for_input(extent, geometry,
                        info.input_row_bytes()?.try_into()?)?
                }
                Self::Qwen4Moe(weights) => super::qwen4_moe::wave_layout(extent, weights.geometry())?,
                _ => cuteafd_loader_placement::serving_capacity::spark_waves::staging(extent, geometry)?,
            };
            // `remaining` is device_budget minus resident weight arena (and
            // retained EXLR8 host descriptors), NOT minus admitted workspace.
            // Reserve future wave allocations here; local.rs later subtracts
            // their measured physical allocations exactly once from its FIFO budget.
            let segments = match self {
                Self::Full(weights) if extent.segment_rows().is_some() => {
                    let path = config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json");
                    let manifest = serde_json::from_reader(std::fs::File::open(path)?)?;
                    let widths = weights.iter().map(|weight| weight.layer.native_shard().map(|shard| shard.width))
                        .collect::<Result<Vec<_>>>()?;
                    cuteafd_loader_placement::serving_capacity::spark_waves::native_scratch(&manifest, extent, geometry, widths)?
                }
                Self::Exlr8(weights) if extent.segment_rows().is_some() && extent.staging_rows > 64 => {
                    let path = config.library.parent().context("EXLR8 library directory")?.join("../share/PROGRAMS.json");
                    let manifest = serde_json::from_reader(std::fs::File::open(path)?)?;
                    let units = weights.iter().map(|weight| weight.layout.compact_unit_limit()).max().context("EXLR8 weights empty")?;
                    cuteafd_loader_placement::serving_capacity::spark_waves::exlr8_scratch(&manifest, extent, geometry, units,
                        config.exlr8_prefill_activations)?
                }
                Self::Qwen4Moe(weights) => u64::try_from(super::qwen4_moe::merged_io_bytes(extent, weights.geometry())?)?,
                _ => 0,
            };
            remaining.checked_sub(usize::try_from(waves.plane_bytes + waves.table_bytes + segments)?)
                .context("staged input plane, tables and merged arena exceed device budget")?
        } else { remaining };
        Ok(match self {
            Self::Qwen4Moe(weights) => Execution::Qwen4Moe(weights.worker(library, config, extent, remaining)?),
            Self::Pmul1x(weights) => Execution::Pmul1x(super::pmul1x::Worker::new(library,
                modules.pmul1x()?, weights, config, extent, remaining)?),
            Self::Exlr8(weights) => Execution::Exlr8(super::exlr8::Worker::new(library,
                modules.exlr8()?, weights, config, remaining)?),
            Self::Full(weights) => {
                let mut execution = ExpertWeights::execution_layers(weights, compiled, config.capacity, remaining)?;
                execution.install_worker_timing(config.rank)?;
                execution.prepare_segments(&config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json"),
                    extent, weights.iter().map(|weight| weight.layer.native_shard().map(|shard| shard.width)).collect::<Result<Vec<_>>>()?.into_iter())?;
                Execution::Full(execution)
            }
            Self::Exl3(weights) if weights.first().is_some_and(|w| w.layout.ergo_unit_major) => {
                Execution::ErgoExl3(super::super::exl3::ergo::SparkWorker::new(
                    modules.ergo_exl3()?, library, weights, config.ergo_replies()?, directions, config.world, extent,
                    ergo_rank_input(config)?, remaining)?)
            }
            Self::Exl3(weights) => {
                if let Some(banks) = modules.exl3_banks() {
                    return Ok(Execution::Exl3(banks.worker(
                        library, weights.clone(), config.capacity as usize, compiled, remaining,
                    )?));
                }
                let first = weights.first().context("EXL3 worker has no resident weights")?;
                let plan = &first.layout;
                if let Some(packages) = modules.fitq2_packages() {
                    let packages = packages.to_vec();
                    let execution = Exl3Worker::with_packages_and_extent(
                        library,
                        weights.clone(),
                        &packages,
                        config.capacity,
                        remaining,
                        config.exl3_exports(plan.codebook)?,
                        epilogue,
                        modules.take_fitq2_modules()?,
                        Exl3Worker::input_format(config.model_admission.as_ref())?,
                        Some(extent),
                    )?
                    .for_rank(config.spark_world()?, config.rank)?;
                    return Ok(Execution::Exl3(execution));
                }
                let directory = modules.exl3_directory(config, plan);
                let execution = Exl3Worker::with_modules_and_extent(
                    library,
                    weights.clone(),
                    &directory,
                    config.capacity,
                    remaining,
                    config.exl3_exports(plan.codebook)?,
                    epilogue,
                    modules.take_exl3()?,
                    Exl3Worker::input_format(config.model_admission.as_ref())?,
                    Some(extent),
                )?
                .for_rank(config.spark_world()?, config.rank)?;
                Execution::Exl3(execution)
            }
            Self::ErgoMxfp4(weights) => Execution::ErgoMxfp4(super::ergo_mxfp4::Worker::new(
                modules.ergo_mxfp4()?, library, weights, config.ergo_replies()?, config.world, extent, remaining)?),
            Self::Fp8(experts) => {
                let capacity = config.capacity as usize;
                let scratch_bytes = experts.iter().map(|group| group.owner_scratch_bytes(extent))
                    .collect::<Result<Vec<_>>>()?.into_iter().max().context("FP8 owner has no packages")?;
                let workspace = experts.iter().try_fold(scratch_bytes, |total, group| {
                    let segment_io = if group.explicit_capacity().is_some() { 0 } else {
                        Fp8Worker::segment_io_bytes(&group.module, extent, group.bf16_module.is_some())?
                    };
                    total.checked_add(Fp8Worker::io_bytes(group.module.info(), group.bf16_module.is_some(), capacity)?
                        + segment_io)
                        .context("expert group workspace overflow")
                })?;
                ensure!(workspace <= remaining, "expert worker workspace exceeds the device budget");
                let scratch = Rc::new(crate::shared::memory::DeviceAllocation::new(library,
                    scratch_bytes, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/native_scratch"))?);
                let mut workers = Vec::with_capacity(experts.len());
                let mut bindings = Vec::new();
                for (group, experts) in experts.iter().enumerate() {
                    bindings.extend(experts.layers.iter().enumerate().map(|(index, layer)| (layer.layer, group, index)));
                    let mut worker = Fp8Worker::with_extent(library, experts.clone(), config.capacity, Some(scratch.clone()), Some(extent))?;
                    worker.prepare_waves(extent)?;
                    if let Some(first) = workers.first() { worker.share_owner(first); }
                    workers.push(worker);
                }
                let bindings = fp8_bindings(bindings)?;
                Execution::Fp8(Fp8Groups { workers, bindings, selected: 0,
                    read_bytes: experts.iter().map(|group| group.weight_read_bytes()).max().unwrap_or(0), pending_groups: Default::default() })
            }
        })
    }
}

fn fp8_bindings(mut layers: Vec<(usize, usize, usize)>) -> Result<Vec<(usize, usize)>> {
    layers.sort_unstable_by_key(|&(layer, _, _)| layer);
    ensure!(layers.windows(2).all(|pair| pair[0].0 != pair[1].0),
        "native expert groups contain duplicate absolute layers");
    Ok(layers.into_iter().map(|(_, group, index)| (group, index)).collect())
}

fn retained_host_terms(format: &str, mut bytes: impl Iterator<Item = usize>)
    -> Result<Vec<cuteafd_core::expert_geometry::SparkAllocationTerm>> {
    let bytes = bytes.try_fold(0usize, |total, bytes|
        total.checked_add(bytes).context("expert retained host inventory overflow"))?;
    Ok(vec![cuteafd_core::expert_geometry::SparkAllocationTerm {
        space: "host".into(), scope: format!("experts/weights/{format}_plan"),
        tensor: None, format: Some(format.into()), bytes: u64::try_from(bytes)?,
        allocations: 0,
        method: "checkpoint residency host payload; sum across retained layers; admitted separately from native device/pinned workspace; allocation count not sampled".into(),
    }])
}

#[cfg(test)]
#[test]
fn exlr8_retained_host_inventory_sums_layers_instead_of_transient_max() {
    let terms = retained_host_terms("exlr8", [7, 11, 13].into_iter()).unwrap();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].space, "host");
    assert_eq!(terms[0].bytes, 31);
    assert!(terms[0].method.contains("retained layers"));
    assert!(retained_host_terms("exlr8", [usize::MAX, 1].into_iter()).is_err());
}

/// One adapter per homogeneous native package, indexed by absolute layer.
/// Adapters share the owner's stream, scratch and timing; each retains its I/O.
pub(super) struct Fp8Groups<'a> {
    workers: Vec<Fp8Worker<'a>>,
    bindings: Vec<(usize, usize)>,
    selected: usize,
    read_bytes: usize,
    pending_groups: std::collections::VecDeque<(usize, usize)>,
}
impl Drop for Fp8Groups<'_> {
    fn drop(&mut self) {
        if let Some(worker) = self.workers.first() {
            crate::shared::decode_graph::fatal_drain(worker.synchronize(), "FP8 shared execution owner");
        }
    }
}
impl<'a> Fp8Groups<'a> {
    /// Every package retains its own I/O, even when another group is selected.
    pub(super) fn census_views(&self) -> Vec<(String, CuteafdDeviceBuffer)> {
        self.workers.iter().enumerate().flat_map(|(group, worker)| {
            worker.census_views().into_iter().map(move |(name, view)| (format!("group.{group}.{name}"), view))
        }).collect()
    }

    fn bind_layer(&mut self, index: usize) -> Result<()> {
        let &(group, layer) = self.bindings.get(index).context("requested expert layer is not resident")?;
        self.workers[group].bind_layer(layer)?;
        self.selected = group;
        Ok(())
    }
    fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection,
        rank: usize) -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
        if self.workers.len() == 1 { return self.workers[0].installed_grouping(loaded, rank); }
        conservative_grouping(loaded, rank, self.workers.first().context("no expert workers")?.capacity(), self.read_bytes)
    }
    unsafe fn execute_mapped_request(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, slot: CuteafdDeviceBuffer, hidden: Option<CuteafdDeviceBuffer>)
        -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        // SAFETY: the selected worker retains the same input/output and stream contract.
        unsafe { self.workers[self.selected].execute_mapped_request(request, executor_id, exchange, slot, hidden) }
    }
    fn execute_host_chunks<F>(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, row_indices: &mut [u32], max_frame_bytes: usize, sink: F) -> Result<()>
        where F: FnMut(ExpertProtocolV2ResponseRef<'_>) -> Result<()> {
        self.workers[self.selected].execute_host_chunks(request, executor_id, exchange, row_indices, max_frame_bytes, sink)
    }
    fn stream_idle(&self) -> Result<bool> {
        for worker in &self.workers { if !worker.stream_idle()? { return Ok(false); } }
        Ok(true)
    }
}

pub(super) fn conservative_grouping(loaded: cuteafd_transport::worker_selection::WorkerSelection,
    rank: usize, capacity: usize, read_bytes: usize)
    -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
    use cuteafd_transport::worker_selection::{ExpertGroupingSelector, ExpertTrafficContract,
        InstalledExpertGrouping, InstalledExpertVariant};
    // One report spans heterogeneous packages. Charge every routed occurrence
    // at the largest expert extent, explicitly not an installed kernel tile.
    let variant = InstalledExpertVariant::from_piecewise_queries(capacity,
        ExpertTrafficContract::ConservativeRouteUpperBound, |_| Ok(1))?;
    InstalledExpertGrouping::new(loaded, rank, capacity, ExpertGroupingSelector::Fp8Nearest,
        vec![variant])?.with_weight_read_bytes(read_bytes)
}

#[derive(Default)]
pub(super) struct ExpertGroupBytes { pub(super) resident: usize, scratch: usize, pub(super) host: usize, pub(super) pinned: usize }
impl ExpertGroupBytes {
    fn add(&mut self, layer_bytes: usize, layers: usize, scratch: usize) -> Result<()> {
        self.resident = self.resident.checked_add(layer_bytes.checked_mul(layers)
            .context("expert resident overflow")?).context("expert resident sum overflow")?;
        self.scratch = self.scratch.max(scratch);
        Ok(())
    }
    fn load(&mut self, load: cuteafd_loader_placement::formats::fp8_experts::Fp8LayerLoad) {
        self.host = self.host.max(load.host);
        self.pinned = self.pinned.max(load.pinned);
    }
    fn workspace(&self, io: usize) -> Result<usize> {
        io.checked_add(self.scratch).context("expert workspace overflow")
    }
}

pub(super) enum Execution<'w, 'a> {
    Full(ExpertExecution<'w, 'a>),
    Exl3(Exl3Worker<'a>),
    ErgoExl3(super::super::exl3::ergo::SparkWorker<'w, 'a>),
    ErgoMxfp4(super::ergo_mxfp4::Worker<'w, 'a>),
    Fp8(Fp8Groups<'a>),
    Pmul1x(super::pmul1x::Worker<'w, 'a>),
    Exlr8(super::exlr8::Worker<'w, 'a>),
    Qwen4Moe(super::qwen4_moe::Worker<'w, 'a>),
}
impl<'w, 'a> Execution<'w, 'a> {
    /// Allocate a prefill owner's merged-wave staging after `defer` (FP8
    /// prepares its own at construction).
    pub(super) fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        match self {
            Self::ErgoExl3(_) => Ok(()),
            Self::ErgoMxfp4(execution) => execution.prepare_waves(extent),
            Self::Exl3(execution) => execution.prepare_waves(extent),
            Self::Full(execution) => execution.prepare_waves(extent),
            Self::Pmul1x(execution) => execution.prepare_waves(extent),
            Self::Exlr8(execution) => execution.prepare_waves(extent),
            Self::Qwen4Moe(execution) => execution.prepare_waves(extent),
            Self::Fp8(_) => Ok(()),
        }
    }

    /// Launch every staged unit (shared wave staging, `execution::waves`).
    pub(super) fn flush_staged(&mut self) -> Result<()> {
        match self {
            Self::Fp8(groups) => {
                for worker in &mut groups.workers { worker.flush_staged()?; }
                Ok(())
            }
            Self::ErgoExl3(_) => Ok(()),
            Self::ErgoMxfp4(execution) => execution.flush_staged(),
            Self::Exl3(execution) => execution.flush_staged(),
            Self::Full(execution) => execution.flush_staged(),
            Self::Pmul1x(execution) => execution.flush_staged(),
            Self::Exlr8(execution) => execution.flush_staged(),
            Self::Qwen4Moe(execution) => execution.flush_staged(),
        }
    }
    pub(super) fn has_staged(&self) -> bool {
        match self {
            Self::Fp8(groups) => groups.workers.iter().any(|worker| worker.has_staged()),
            Self::ErgoExl3(_) => false,
            Self::ErgoMxfp4(execution) => execution.has_staged(),
            Self::Exl3(execution) => execution.has_staged(),
            Self::Full(execution) => execution.has_staged(),
            Self::Pmul1x(execution) => execution.has_staged(),
            Self::Exlr8(execution) => execution.has_staged(),
            Self::Qwen4Moe(execution) => execution.has_staged(),
        }
    }
    pub(super) fn cancel_staged(&mut self, input_address: usize) -> Result<bool> {
        match self {
            Self::Fp8(groups) => {
                for (index, worker) in groups.workers.iter_mut().enumerate() {
                    if worker.cancel_staged(input_address)? {
                        let position = groups.pending_groups.iter().position(|&(group, address)| group == index && address == input_address)
                            .context("staged group has no owner FIFO entry")?;
                        groups.pending_groups.remove(position);
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::ErgoExl3(_) => Ok(false),
            Self::ErgoMxfp4(execution) => execution.cancel_staged(input_address),
            Self::Exl3(execution) => execution.cancel_staged(input_address),
            Self::Full(execution) => execution.cancel_staged(input_address),
            Self::Pmul1x(execution) => execution.cancel_staged(input_address),
            Self::Exlr8(execution) => execution.cancel_staged(input_address),
            Self::Qwen4Moe(execution) => execution.cancel_staged(input_address),
        }
    }

    pub(super) fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection,
        rank: usize) -> Result<Option<cuteafd_transport::worker_selection::InstalledExpertGrouping>> {
        match self {
            Self::Full(execution) => execution.installed_grouping(loaded, rank).map(Some),
            // The per-expert rank arithmetic has one fixed native M16 route at
            // every row count, not a capacity-tier selector: Ergo publishes no
            // grouping (ExpertGeometry::publishes_installed_grouping).
            Self::ErgoExl3(_) | Self::ErgoMxfp4(_) => Ok(None),
            Self::Exl3(execution) => execution.installed_grouping(loaded, rank).map(Some),
            Self::Fp8(execution) => execution.installed_grouping(loaded, rank).map(Some),
            Self::Pmul1x(execution) => execution.grouping(loaded, rank).map(Some),
            Self::Exlr8(execution) => execution.grouping(loaded, rank).map(Some),
            Self::Qwen4Moe(execution) => execution.installed_grouping(loaded, rank).map(Some),
        }
    }
    /// Mapped requests return queued; each reply waits for its own unit fence.
    pub(super) fn defer(&mut self, units: usize, staging_rows: usize, owner: cuteafd_core::ExecutionOwner) -> Result<()> {
        match self {
            Self::Full(execution) => execution.defer(units, staging_rows, owner)?,
            Self::ErgoExl3(execution) => execution.defer(units, staging_rows, owner)?,
            Self::ErgoMxfp4(execution) => execution.defer(units, staging_rows, owner)?,
            Self::Exl3(execution) => execution.defer(units, staging_rows, owner)?,
            Self::Fp8(groups) => {
                ensure!(groups.pending_groups.is_empty(), "cannot resize an active FP8 owner queue");
                groups.pending_groups = std::collections::VecDeque::with_capacity(units);
                for worker in &mut groups.workers { worker.defer(units, staging_rows, owner)?; }
            },
            Self::Pmul1x(execution) => execution.defer(units, staging_rows, owner)?,
            Self::Exlr8(execution) => execution.defer(units, staging_rows, owner)?,
            Self::Qwen4Moe(execution) => execution.defer(units, staging_rows, owner)?,
        }
        Ok(())
    }
    /// Publish the oldest completed unit's bookkeeping and timing before
    /// emission; returns its measured pace on the owner stream (#762).
    pub(super) fn complete(&mut self) -> Result<Option<crate::shared::experts::execution::timing::UnitPace>> {
        match self {
            Self::Pmul1x(execution) => execution.complete(),
            Self::Exlr8(execution) => execution.complete(),
            Self::ErgoExl3(execution) => execution.complete(),
            Self::ErgoMxfp4(execution) => execution.complete(),
            Self::Qwen4Moe(execution) => execution.complete(),
            Self::Exl3(execution) => execution.complete(),
            Self::Full(execution) => execution.complete(),
            Self::Fp8(groups) => {
                let Some((group, _)) = groups.pending_groups.front().copied() else { return Ok(None) };
                let pace = groups.workers[group].complete()?;
                groups.pending_groups.pop_front();
                Ok(pace)
            },
        }
    }
    /// Whether every request this execution queued has completed.
    pub(super) fn stream_idle(&self) -> Result<bool> {
        match self {
            Self::Full(execution) => execution.stream_idle(),
            Self::ErgoExl3(execution) => execution.stream_idle(),
            Self::ErgoMxfp4(execution) => execution.stream_idle(),
            Self::Exl3(execution) => execution.stream_idle(),
            Self::Fp8(groups) => groups.stream_idle(),
            Self::Pmul1x(execution) => execution.stream_idle(),
            Self::Exlr8(execution) => execution.stream_idle(),
            Self::Qwen4Moe(execution) => execution.stream_idle(),
        }
    }
    /// Blocking teardown/host fallback only; ordinary completion polls unit fences.
    pub(super) fn synchronize(&self) -> Result<()> {
        match self {
            Self::Full(execution) => execution.synchronize(),
            Self::ErgoExl3(execution) => execution.synchronize(),
            Self::ErgoMxfp4(execution) => execution.synchronize(),
            Self::Exl3(execution) => execution.synchronize(),
            Self::Fp8(groups) => groups.workers.first().context("FP8 owner has no groups")?.synchronize(),
            Self::Pmul1x(execution) => execution.synchronize(),
            Self::Exlr8(execution) => execution.synchronize(),
            Self::Qwen4Moe(execution) => execution.synchronize(),
        }
    }
    pub(super) fn unit_ready(&self) -> Result<bool> {
        match self {
            Self::Full(execution) => execution.unit_ready(),
            Self::ErgoExl3(execution) => execution.unit_ready(),
            Self::ErgoMxfp4(execution) => execution.unit_ready(),
            Self::Exl3(execution) => execution.unit_ready(),
            Self::Fp8(groups) => groups.pending_groups.front().map_or(Ok(true),
                |&(group, _)| groups.workers[group].unit_ready()),
            Self::Pmul1x(execution) => execution.unit_ready(),
            Self::Exlr8(execution) => execution.unit_ready(),
            Self::Qwen4Moe(execution) => execution.unit_ready(),
        }
    }
    pub(super) fn bind_layer(&mut self, weights: &'w Weights<'a>, index: usize) -> Result<()> {
        match (self, weights) {
            (Self::Full(execution), Weights::Full(weights)) => execution.bind_layer(
                weights
                    .get(index)
                    .context("requested expert layer is not resident on this Spark")?,
            ),
            (Self::ErgoExl3(execution), Weights::Exl3(_)) => execution.bind_layer(index),
            (Self::ErgoMxfp4(execution), Weights::ErgoMxfp4(_)) => execution.bind_layer(index),
            (Self::Exl3(execution), Weights::Exl3(_)) => execution.bind_layer(index),
            (Self::Fp8(execution), Weights::Fp8(_)) => execution.bind_layer(index),
            (Self::Pmul1x(execution), Weights::Pmul1x(_)) => execution.bind_layer(index),
            (Self::Exlr8(execution), Weights::Exlr8(_)) => execution.bind_layer(index),
            (Self::Qwen4Moe(execution), Weights::Qwen4Moe(_)) => execution.bind_layer(index),
            _ => anyhow::bail!("expert backend/weight mismatch"),
        }
    }
    /// # Safety
    /// The transport retains all mapped views until execution drains and emission completes.
    pub(super) unsafe fn execute_mapped(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, mapped: cuteafd_transport::ProtocolV2RequestDevicePayload)
        -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        match self {
            // SAFETY: the caller retains every mapped owner through the worker drain.
            Self::Pmul1x(execution) => unsafe { execution.execute_mapped_request(request, executor_id, mapped.response_slot, Some(mapped.hidden_payload)) },
            Self::Exlr8(execution) => unsafe { execution.execute_mapped(request, executor_id, exchange, mapped) },
            // SAFETY: the worker queues its copies and launches from this retained frame on its owner stream.
            Self::Qwen4Moe(execution) => unsafe { execution.execute_mapped_payload(request, executor_id, exchange, mapped) },
            // SAFETY: each backend queues copies from this retained frame on its owner stream.
            Self::Full(execution) => unsafe { execution.execute_mapped_payload(request, executor_id, exchange, mapped) },
            Self::ErgoMxfp4(execution) => {
                let Some(slot) = mapped.response_slot else {
                    execution.flush_staged()?;
                    return Ok(None);
                };
                // SAFETY: mapped owners retained through the shared unit fence.
                unsafe { execution.execute_mapped_request(request, executor_id, exchange, slot, Some(mapped.hidden_payload)) }
            }
            Self::ErgoExl3(execution) => {
                let Some(slot) = mapped.response_slot else { return Ok(None); };
                // SAFETY: transport retains both mapped owners until the shared unit fence.
                unsafe { execution.execute_mapped_request(request, executor_id, slot, Some(mapped.hidden_payload)) }
            }
            Self::Exl3(execution) => unsafe { execution.execute_mapped_payload(request, executor_id, exchange, mapped) },
            Self::Fp8(groups) => {
                // A different package cannot overtake a staged predecessor on
                // this shared stream; errors here retain execution-fatal status.
                for (index, worker) in groups.workers.iter_mut().enumerate() {
                    if index != groups.selected { worker.flush_staged()?; }
                }
                // SAFETY: the transport retains every mapped source and destination until its unit fence.
                let response = unsafe { groups.workers[groups.selected].execute_mapped_payload(request, executor_id, exchange, mapped)? };
                if response.is_some() { groups.pending_groups.push_back((groups.selected, mapped.hidden_payload.ptr as usize)); }
                Ok(response)
            }
        }
    }
    pub(super) unsafe fn execute_mapped_request(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        slot: CuteafdDeviceBuffer,
        hidden: Option<CuteafdDeviceBuffer>,
    ) -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        match self {
            Self::Full(execution) => {
                execution.execute_mapped_request(request, executor_id, exchange, slot, hidden)
            }
            Self::ErgoExl3(execution) => unsafe { execution.execute_mapped_request(request, executor_id, slot, hidden) },
            Self::ErgoMxfp4(execution) => unsafe { execution.execute_mapped_request(request, executor_id, exchange, slot, hidden) },
            Self::Exl3(execution) => {
                execution.execute_mapped_request(request, executor_id, exchange, slot, hidden)
            }
            Self::Fp8(execution) => execution.execute_mapped_request(request, executor_id, exchange, slot, hidden),
            Self::Qwen4Moe(execution) => execution.execute_mapped_request(request, executor_id, exchange, slot, hidden),
            Self::Pmul1x(execution) => unsafe { execution.execute_mapped_request(request, executor_id, Some(slot), hidden) },
            Self::Exlr8(_) => Ok(None),
        }
    }
    pub(super) fn execute_host_chunks<F>(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        row_indices: &mut [u32],
        max_frame_bytes: usize,
        sink: F,
    ) -> Result<()>
    where
        F: FnMut(ExpertProtocolV2ResponseRef<'_>) -> Result<()>,
    {
        match self {
            Self::Full(execution) => execution.execute_host_chunks(
                request,
                executor_id,
                exchange,
                row_indices,
                max_frame_bytes,
                sink,
            ),
            Self::ErgoExl3(_) | Self::ErgoMxfp4(_) => anyhow::bail!("Ergo per-expert partial replies require a mapped whole-plane response"),
            Self::Exl3(execution) => execution.execute_host_chunks(
                request,
                executor_id,
                exchange,
                row_indices,
                max_frame_bytes,
                sink,
            ),
            Self::Fp8(execution) => {
                execution.execute_host_chunks(request, executor_id, exchange, row_indices, max_frame_bytes, sink)
            }
            Self::Pmul1x(execution) => execution.execute_host_chunks(request, executor_id, exchange,
                row_indices, max_frame_bytes, sink),
            Self::Exlr8(execution) => execution.execute_host_chunks(request, executor_id, exchange,
                row_indices, max_frame_bytes, sink),
            Self::Qwen4Moe(execution) => execution.execute_host_chunks(request, executor_id, exchange,
                row_indices, max_frame_bytes, sink),
        }
    }
}

fn supports_ingress(ingress: cuteafd_core::SparkIngress, fp8: bool, bf16: bool) -> bool {
    match ingress {
        cuteafd_core::SparkIngress::Fp8K32 => fp8,
        cuteafd_core::SparkIngress::Bf16 => bf16,
        cuteafd_core::SparkIngress::Native => fp8 || bf16,
        // FP8 remains legal at every row count, including the BF16 decode extent.
        cuteafd_core::SparkIngress::Bf16Decode { .. } => fp8 && bf16,
        // Exact NVFP4 rows need the NVFP4-wire package (checked by the caller).
        cuteafd_core::SparkIngress::Nvfp4 => false,
    }
}

#[cfg(test)]
mod admission_tests {
    #[test]
    fn mixed_ingress_requires_both_backends_even_at_full_decode_extent() {
        use cuteafd_core::{SparkEndpoint, SparkIngress};
        for rows in [16, 80] {
            let endpoint = SparkEndpoint { ring_depth: None, capacity: 80, ingress: SparkIngress::Bf16Decode { rows }, partial_reply_bytes: None };
            for (fp8, bf16) in [(false, false), (false, true), (true, false), (true, true)] {
                assert_eq!(super::supports_ingress(endpoint.ingress, fp8, bf16), fp8 && bf16);
            }
        }
        assert!(super::supports_ingress(SparkIngress::Fp8K32, true, false));
        assert!(!super::supports_ingress(SparkIngress::Fp8K32, false, true));
        assert!(super::supports_ingress(SparkIngress::Bf16, false, true));
        assert!(!super::supports_ingress(SparkIngress::Bf16, true, false));
    }

    #[test]
    fn group_admission_sums_retained_storage_but_maxes_load_transients() {
        let mut bytes = super::ExpertGroupBytes::default();
        use cuteafd_loader_placement::formats::fp8_experts::Fp8LayerLoad;
        bytes.add(1000, 3, 100).unwrap();
        bytes.load(Fp8LayerLoad { resident: 1000, host: 2000, pinned: 1000 });
        bytes.add(2000, 2, 500).unwrap();
        bytes.load(Fp8LayerLoad { resident: 2000, host: 1500, pinned: 2000 });
        assert_eq!(bytes.resident, 7000);
        assert_eq!(bytes.scratch, 500);
        assert_eq!((bytes.host, bytes.pinned), (2000, 2000));
        assert_eq!(bytes.workspace(123).unwrap(), 623);
        assert!(bytes.add(usize::MAX, 2, 0).is_err());
    }

    #[test]
    fn step5_mixed_load_projection_owners_fit_unchanged_100_gib_budget() {
        use cuteafd_loader_placement::formats::fp8_experts::Fp8LayerLoad;
        let mut bytes = super::ExpertGroupBytes::default();
        // The rejected max-card receipt: remove only its old fictitious load
        // transient and retain the identical native resident/scratch owners.
        let permanent = 100_826_826_752usize;
        bytes.load(Fp8LayerLoad { resident: 1_107_566_592,
            host: 469_860_352, pinned: 369_098_752 });
        bytes.load(Fp8LayerLoad { resident: 2_214_592_512,
            host: 738_197_504, pinned: 738_197_504 });
        let headroom = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(permanent as u64) as usize;
        let peak = permanent + bytes.host + bytes.pinned + headroom;
        assert_eq!(peak, permanent + 2 * 738_197_504 + headroom);
        assert!(peak < 100 << 30);
        // The pinned owner from the larger group must survive even if a later
        // group has smaller host buffers.
        bytes.load(Fp8LayerLoad { resident: 10, host: 1, pinned: 2 });
        assert_eq!((bytes.host, bytes.pinned), (738_197_504, 738_197_504));
    }
}

pub(super) fn native_slot_io_bytes(info: &cuteafd_ffi::fp8_moe::Fp8MoeInfo,
    bf16_sibling: bool, capacity: usize) -> Result<usize> {
    Fp8Worker::io_bytes(info, bf16_sibling, capacity)
}

// Installation can narrow the checkpoint's qualified recipe, never widen it.
pub(super) fn validate_fp8_recipe(package: &str, intermediate: usize, world: usize,
    directory: &std::path::Path, rank: usize,
    slicing: cuteafd_loader_placement::formats::fp8_experts::Slicing, width: usize) -> Result<()> {
    let recipe = cuteafd_loader_placement::plan::experts_core::spark_serving_recipe(package, intermediate, world)?;
    let root = directory.parent().context("Spark package layout has no package root")?;
    recipe.validate_installed(root, rank, slicing, width)
        .context("installed Spark packages do not match the planner recipe; padded fallback cannot widen rank storage")
}

/// What the FP8 groups of a rank take, before anything is allocated. Loading holds the weights and the largest host and pinned
/// buffers of one projection, serving the weights and the workspace: `local::run` releases the first before it allocates the other.
pub(super) struct Fp8Admission {
    pub(super) totals: ExpertGroupBytes,
    /// The weights of each group.
    budgets: Vec<usize>,
    pub(super) workspace: cuteafd_core::expert_geometry::SparkWorkspaceBytes,
    layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub(super) peak: super::SparkAdmissionBudget,
}

impl Fp8Admission {
    /// Against the configured budget, before anything is allocated. `peak` loads through the mount, which a required push never
    /// does: `push_fp8` checks what that takes.
    pub(super) fn check_budget(&self, config: &NativeExpertServiceConfig, push: bool) -> Result<()> {
        use crate::shared::experts::rtx::push::PushPolicy;
        let (peak, budget) = (&self.peak, config.device_budget);
        let mounts = !push || !matches!(PushPolicy::for_snapshot(&config.snapshot), Ok(PushPolicy::Required));
        ensure!((!mounts || peak.load_peak <= budget) && peak.serve_peak <= budget,
            "native expert groups exceed budget: load {} serve {} budget {budget}", peak.load_peak, peak.serve_peak);
        Ok(())
    }
}

pub(super) fn admit_fp8(config: &NativeExpertServiceConfig, geometry: cuteafd_core::ExpertGeometry, device: i32,
    groups: &[super::modules::Fp8Group]) -> Result<Fp8Admission> {
    let mut totals = ExpertGroupBytes::default();
    let mut budgets = Vec::with_capacity(groups.len());
    for group in groups {
        let mut resident = 0usize;
        for &layer in &group.layers {
            let tensors = group.tensors.for_layer_metadata(layer)?;
            let load = tensors.layer_load(layer, config.world, config.rank, group.slicing)?;
            resident = resident.checked_add(load.resident).context("expert group resident overflow")?;
            totals.load(load);
        }
        // Upload staging survives projection/group boundaries until the worker
        // releases it before execution arenas are allocated.
        totals.add(resident, 1, group.scratch)?;
        budgets.push(resident);
    }
    let workspace = spark_execution_workspace(config, |capacity, _, staging_rows, extent| {
        let (mut scratch, mut io) = (0, 0usize);
        for group in groups {
            let (group_scratch, group_io) = group.modules.as_ref()
                .context("native group modules already consumed")?.owner_workspace_bytes(extent)?;
            scratch = scratch.max(group_scratch);
            io = io.checked_add(group_io).context("native owner I/O overflow")?;
        }
        let pinned = groups.iter().try_fold(0usize, |bytes, group| -> Result<usize> {
            let module = group.modules.as_ref().context("native group modules already consumed")?;
            Ok(bytes + staging_rows as usize * geometry.topk as usize * 8
                + module.segment_pinned_bytes(extent)?)
        })?;
        Ok((scratch, io, pinned))
    })?;
    let regions = groups.iter().map(|group| cuteafd_loader_placement::serving_capacity::fp8_expert_regions(
        &group.tensors, &group.layers, config.world, config.rank, group.slicing))
        .collect::<Result<Vec<_>>>()?.into_iter().flatten().collect::<Vec<_>>();
    let layout = super::super::weight_layout::layout(device, "fp8", regions)?;
    totals.resident = layout.bytes();
    let total = usize::try_from(workspace.total().context("native owner workspace overflow")?)?;
    let peak = super::spark_admission_budget_for_geometry(config, geometry, totals.resident, 0, totals.pinned, totals.host, total)?;
    Ok(Fp8Admission { totals, budgets, workspace, layout, peak })
}

/// The checkpoint's own FP8 experts (E4M3 + FP32 128x128 block scales) for
/// this rank's intermediate slice, run by the `fp8-<family>` package.
pub(super) fn load_fp8<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig,
    mut groups: Vec<super::modules::Fp8Group>,
    push: Option<&mut std::net::TcpStream>,
) -> Result<(Weights<'a>, usize)> {
    ensure!(
        !catalog.per_expert_output_norm() && !cuteafd_core::expert_geometry().partial_replies(),
        "FP8/MXFP4 Spark worker lacks per-expert partial-reply execution; partial replies require EXL3 or a partial-producing MXFP4 epilogue"
    );
    ensure!(!groups.is_empty(), "native expert worker has no resident groups");
    for group in &groups {
        super::super::fp8::validate_reply_formats(group.tensors.format(), cuteafd_core::spark_reply::requested())?;
    }
    let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
    let admission = admit_fp8(config, cuteafd_core::expert_geometry(), device.id, &groups)?;
    admission.check_budget(config, push.is_some())?;
    let Fp8Admission { totals, budgets, workspace, layout, peak } = admission;
    let workspace = workspace.total().context("native owner workspace overflow")?;

    tracing::info!(groups = groups.len(), resident = totals.resident, scratch = totals.scratch,
        host = totals.host, pinned = totals.pinned, workspace, "native expert groups admitted before allocation");
    let mut owners = Vec::with_capacity(groups.len());
    for (group, budget) in groups.iter_mut().zip(budgets) {
        owners.push(Fp8Weights::prepare_with_modules(library, &group.tensors, &group.directory,
            group.bf16_directory.as_deref(), &group.layers, config.world, config.rank,
            config.capacity as usize, budget, Some(group.modules.take()
                .context("native group modules already consumed")?))?);
    }
    let pushed = push.map(|stream| super::push_fp8::load(library, catalog, config, &groups,
        totals.resident, totals.host, &peak, stream)).transpose()?.flatten();
    let mut resident = totals.resident;
    if let Some(layers) = pushed {
        // Match the prepared package groups without ever allocating mount weights.
        for layer in layers {
            let group = groups.iter().position(|group| group.layers.contains(&layer.layer))
                .context("native push layer has no prepared package")?;
            owners[group].layers.push(layer);
        }
    } else {
        // Failed candidates have crossed the all-rank drain barrier. Reuse the
        // original modules; no second package preparation on fallback.
        admit_worker_peak(library, config.rank, super::LoadPath::Mount, peak.load_peak, peak.serve_peak)?;
        resident = layout.bytes();
        let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device, layout, cuteafd_core::memory_layout::ArenaTag::experts("experts/spark-mount"))?;
        for (owner, group) in owners.iter_mut().zip(&groups) {
            owner.load_mount_into(library, &group.tensors, &group.layers, group.slicing, &arena)?;
        }
    }
    Ok((Weights::Fp8(owners.into_iter().map(Rc::new).collect()), config.device_budget - resident))
}

/// The request rows the coordinator admitted for the Ergo EXL3 rank worker.
fn ergo_rank_input(config: &NativeExpertServiceConfig) -> Result<cuteafd_core::ErgoExpertInput> {
    use super::super::exl3::execution::Exl3InputFormat;
    Ok(match Exl3Worker::input_format(config.model_admission.as_ref())? {
        Exl3InputFormat::Bf16 => cuteafd_core::ErgoExpertInput::Bf16,
        Exl3InputFormat::Fp8K32 => cuteafd_core::ErgoExpertInput::Fp8,
    })
}

/// Validate this rank's installed EXL3 package and size the owners of its admitted executions,
/// before any allocation.
pub(super) fn exl3_execution_workspace(catalog: &OfficialV41Catalog, config: &NativeExpertServiceConfig, ergo_grouped: bool)
    -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    let exl3_directory = config.exl3_directory(catalog)?;
    let exports = config.exl3_exports(catalog.exl3().context("EXL3 worker needs its catalog")?.codebook())?;
    tracing::info!(rank = config.rank, prefill = ?exports.prefill,
        package = %exl3_directory.display(), "EXL3 Spark routed prefill");
    Exl3Worker::validate_exports(&exl3_directory, config.capacity, config.rank, exports)?;
    config.validate_exl3_residency(catalog, &exl3_directory)?;

    let epilogue = Exl3Epilogue::for_catalog(catalog);
    let input_format = Exl3Worker::input_format(config.model_admission.as_ref())?;
    let segments = Exl3Worker::segments_directory_for_input(&exl3_directory, epilogue, input_format, exports.prefill);
    spark_execution_workspace(config, |capacity, _, staging_rows, extent| {
        let device = Exl3Worker::plan_for_extent(&exl3_directory, capacity, exports, epilogue, input_format, Some(extent))
            .context("EXL3 checkpoint requires matching native AOT artifacts; set --exl3-aot-dir for a custom export")?;
        let staging = (staging_rows as usize).checked_mul(cuteafd_core::expert_geometry().topk as usize * 8)
            .context("EXL3 route staging overflow")?;
        // A prefill owner's merged waves: segment arena shares backing storage
        // with singleton scratch inside `device`; pinned row-address descriptors
        // stay per queued unit.
        let descriptors = if segments.is_some() && extent.segment_rows().is_some() && extent.staged_rows().is_some() {
            super::super::execution::waves::WaveStaging::pinned_bytes(extent)
        } else {
            0
        };
        let (partial_device, partial_pinned) = if ergo_grouped {
            let owners = cuteafd_loader_placement::serving_capacity::ErgoPartialOwners::new(capacity, extent.buffered_units)?;
            (
                usize::try_from(owners.device_bytes()?)?,
                usize::try_from(owners.pinned_bytes_per_unit()?)?,
            )
        } else if epilogue == Exl3Epilogue::PartialReplies {
            // Muse: one device set of three u32 row maps, pinned maps per queued unit.
            let maps = crate::shared::experts::exl3::partial::muse_staging_bytes(capacity as usize, 1)?;
            (maps, maps)
        } else {
            (0, 0)
        };
        Ok((device, partial_device, staging + descriptors + partial_pinned))
    })
}

pub(super) fn fitq2_workspace(
    config: &NativeExpertServiceConfig,
    prepared: &super::modules::Fitq2PreparedRank,
) -> Result<usize> {
    let input_format = Exl3Worker::input_format(config.model_admission.as_ref())?;
    let selected_layers: Vec<usize> = prepared.staged_layers.iter().map(|(layer, _)| *layer).collect();
    cuteafd_core::ExpertPackage::check_cover(&prepared.packages, &selected_layers)?;
    let active: Vec<&cuteafd_core::ExpertPackage> =
        cuteafd_core::ExpertPackage::held(&prepared.packages, &selected_layers).into_iter().map(|(entry, _)| entry).collect();
    let lead_geometry = prepared.packages[0].geometry;
    let ws = spark_execution_workspace(config, |capacity, _, staging_rows, _| {
        let device = Exl3Worker::plan_for_packages_with_geometry(
            &active,
            lead_geometry,
            capacity,
            prepared.exports,
            Exl3Epilogue::Sum,
            input_format,
        )
        .context("FITQ 2.0 Spark worker requires matching SM121 Option-C AOT artifacts; set --exl3-aot-dir for a custom export")?;
        let staging = (staging_rows as usize)
            .checked_mul(lead_geometry.topk as usize * 8)
            .context("FITQ 2.0 Spark route staging overflow")?;
        Ok((device, 0, staging))
    })?;
    Ok(usize::try_from(ws.total().context("FITQ 2.0 Spark workspace overflow")?)?)
}

pub(super) fn load_fitq2<'a>(
    library: &'a NativeLibrary,
    source: &super::Fitq2SparkSource,
    config: &NativeExpertServiceConfig,
    prepared: super::modules::Fitq2PreparedRank,
    push: Option<&mut std::net::TcpStream>,
) -> Result<(Weights<'a>, usize)> {
    if let Some(stream) = push {
        return super::push_fitq2::load(library, source, config, prepared, stream);
    }
    let workspace = fitq2_workspace(config, &prepared)?;
    let super::modules::Fitq2PreparedRank {
        packages,
        exports: _,
        staged_layers,
        rank_plan,
    } = prepared;

    let resident = usize::try_from(rank_plan.resident_bytes)?;
    let transient = usize::try_from(rank_plan.transient_staging_bytes)?;
    ensure!(
        resident
            .checked_add(workspace)
            .context("FITQ 2.0 Spark worker budget overflow")?
            <= config.device_budget,
        "FITQ 2.0 Spark weights ({resident}) and workspace ({workspace}) exceed device budget ({})",
        config.device_budget
    );
    let peak = spark_admission_budget(config, resident, 0, 0, transient, workspace)?;
    let package_summary = packages
        .iter()
        .map(|entry| entry.package.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        rank = config.rank,
        world = config.world,
        family = source.family,
        layer_count = staged_layers.len(),
        resident_bytes = resident,
        workspace_bytes = workspace,
        transient_staging_bytes = transient,
        load_peak_bytes = peak.load_peak,
        serve_peak_bytes = peak.serve_peak,
        device_budget_bytes = config.device_budget,
        package = %package_summary,
        "FITQ 2.0 Spark residency plan"
    );
    ensure!(
        peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "FITQ 2.0 Spark startup peak (load={}, serve={}) exceeds device budget {}",
        peak.load_peak,
        peak.serve_peak,
        config.device_budget
    );
    admit_worker_peak(
        library,
        config.rank,
        super::LoadPath::Mount,
        peak.load_peak,
        peak.serve_peak,
    )?;
    let remaining = config
        .device_budget
        .checked_sub(resident)
        .context("FITQ 2.0 Spark mount arena exceeds device budget")?;
    let device = crate::shared::memory::device::Device {
        library,
        id: library.cuda_get_device()?,
    };
    let plans_and_residencies: Vec<_> = staged_layers
        .into_iter()
        .zip(rank_plan.residencies.into_iter())
        .map(|((_, staged), residency)| (staged, residency))
        .collect();
    let weights = crate::shared::experts::exl3::fitq2::mount_fitq2_spark_layers(
        device,
        &source.view,
        plans_and_residencies,
        workspace,
        config.device_budget,
    )?;
    Ok((Weights::Exl3(Rc::new(weights)), remaining))
}

pub(super) fn load_exl3<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig,
    modules: &super::modules::WarmModules<'a>,
    push: Option<&mut std::net::TcpStream>,
) -> Result<(Weights<'a>, usize)> {
    let ergo = catalog.routed_experts().geometry()?.family() == Some("ergo");
    let ergo_grouped = super::modules::is_ergo_spark_grouped(catalog, config.world)?;
    let workspace = if let Some(banks) = modules.exl3_banks() {
        spark_execution_workspace(config, |_, compiled, staging_rows, _| {
            let device = banks.device_bytes(config.world, compiled)?;
            let staging = (staging_rows as usize).checked_mul(cuteafd_core::expert_geometry().topk as usize * 8)
                .context("EXL3 route staging overflow")?;
            Ok((device, 0, staging))
        })?
    } else if ergo && !ergo_grouped {
        // The warmup already validated every required source-locked program.
        // Use the identical placement physical owner census, including the
        // entire F32 route plane and the admitted request rows.
        let input = ergo_rank_input(config)?;
        spark_execution_workspace(config, |_, _, _, extent| {
            let bytes = cuteafd_loader_ergo::placement::families::ergo::owner_bytes_for(true, config.world, extent, input)?;
            Ok((bytes.scratch as usize, bytes.io as usize, bytes.pinned_staging as usize))
        })?
    } else {
        exl3_execution_workspace(catalog, config, ergo_grouped)?
    };
    let workspace = usize::try_from(workspace.total().context("EXL3 owner workspace overflow")?)?;
    let layers = config.resident_layers(catalog.routed_experts().layers)?;
    let plans = layers.iter().map(|&layer| {
            Exl3Weights::plan(
                catalog,
                config.exl3_selection(layer)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let resident = plans.iter().try_fold(0usize, |total, p| {
        total
            .checked_add(p.resident_bytes)
            .context("EXL3 resident budget overflow")
    })?;
    ensure!(
        resident
            .checked_add(workspace)
            .context("EXL3 worker budget overflow")?
            <= config.device_budget,
        "compressed EXL3 weights and workspace exceed device budget"
    );
    tracing::info!(rank=config.rank, world=config.world, layer_ids=?config.resident_layers(catalog.routed_experts().layers)?,
        layer_count=plans.len(), resident_bytes=resident, workspace_bytes=workspace,
        device_budget_bytes=config.device_budget, schedule=config.exl3_schedule.name(),
        "EXL3 Spark residency plan");
    let staging = plans.iter().map(|p| p.device_staging_bytes).max().unwrap_or(0);
    let pinned = plans.iter().map(|p| p.pinned_host_bytes).max().unwrap_or(0);
    let scratch = plans.iter().map(|p| p.read_scratch_bytes).max().unwrap_or(0);
    // The reply directions are derived after the weights are resident (RFC #573 C6); charge
    // them here, from the planner's own owners, before anything is allocated.
    let reply_ref = if ergo {
        cuteafd_loader_ergo::placement::families::ergo::ReplyRefOwners::worker(config.ergo_replies()?, config.world)?
    } else { None };
    let reply_ref = reply_ref.map(|owners| -> Result<(usize, usize, usize)> {
        let served = layers.len() as u64;
        Ok((usize::try_from(owners.q(served)?)?, usize::try_from(owners.spark_load(served)?)?,
            usize::try_from(owners.arena(served)?)?))
    }).transpose()?.unwrap_or_default();
    let admit = |resident: usize| spark_admission_budget(config, resident, staging, pinned, scratch, workspace)?
        .with_reply_ref(resident, reply_ref.0, reply_ref.1, reply_ref.2);
    let peak = admit(resident)?;
    tracing::info!(rank=config.rank, resident_bytes=resident, device_staging_bytes=staging,
        reply_ref_steady_bytes=reply_ref.0, reply_ref_load_bytes=reply_ref.1, reply_ref_arena_bytes=reply_ref.2,
        pinned_host_bytes=pinned, read_scratch_bytes=scratch, load_peak_bytes=peak.load_peak,
        serve_peak_bytes=peak.serve_peak, "EXL3 Spark admitted loader peak");
    ensure!(peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "physical expert arena startup peak exceeds configured device budget");

    if let Some(stream) = push {
        if let Some(weights) = super::push::load(library, catalog, config, &layers, &plans, resident, &peak, stream)? {
            return Ok((Weights::Exl3(Rc::new(weights)), config.device_budget - resident));
        }
    }
    let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
    let layout = super::super::weight_layout::layout(device.id, "exl3",
        super::super::exl3::regions(catalog,
            layers.iter().map(|&layer| config.exl3_selection(layer)).collect::<Result<Vec<_>>>()?)?)?;
    let peak = admit(layout.bytes())?;
    ensure!(peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "physical expert arena startup peak exceeds configured device budget");
    admit_worker_peak(library, config.rank, super::LoadPath::Mount, peak.load_peak, peak.serve_peak)?;
    let remaining = config.device_budget.checked_sub(layout.bytes()).context("EXL3 mount arena exceeds budget")?;
    let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device, layout, cuteafd_core::memory_layout::ArenaTag::experts("experts/spark-exl3"))?;
    let weights = crate::shared::experts::load_in_rank_order(&layers, config.rank, |index, layer| {
        let plan = &plans[index];
        let started = std::time::Instant::now();
        let weight = Exl3Weights::load_into(
            library,
            catalog,
            config.exl3_selection(layer)?,
            config.device_budget,
            &arena,
        )?;

        tracing::info!(
            rank = config.rank,
            layer,
            resident_bytes = plan.resident_bytes,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "compressed EXL3 expert layer loaded"
        );
        Ok(weight)
    })?;
    Ok((Weights::Exl3(Rc::new(weights)), remaining))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{formats::fp8_experts::Slicing, plan::experts_core::InstalledSparkRecipeRefusal, plan::experts_core::SparkRecipeRefusal};

    #[test]
    fn rotated_width_groups_bind_in_absolute_layer_order() -> Result<()> {
        let layers = [vec![3, 4, 5, 8, 9], vec![6, 7, 10]];
        let bindings = layers.iter().enumerate().flat_map(|(group, layers)|
            layers.iter().enumerate().map(move |(index, &layer)| (layer, group, index))).collect();
        assert_eq!(fp8_bindings(bindings)?,
            [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (0, 3), (0, 4), (1, 2)]);
        assert!(fp8_bindings(vec![(3, 0, 0), (3, 1, 0)]).is_err());
        Ok(())
    }

    #[test]
    fn fp8_load_recipe_refuses_missing_package_before_installation() -> Result<()> {
        let root = tempfile::tempdir()?;
        let directory = root.path().join("tp3");
        std::fs::create_dir(&directory)?;
        std::fs::write(directory.join("libcuteafd_fp8moe.so"), b"present")?;
        let error = validate_fp8_recipe("qwen4:nvfp4", 640, 7, &directory, 0,
            Slicing::Padded, 128).unwrap_err();
        assert!(matches!(error.downcast_ref::<SparkRecipeRefusal>(),
            Some(SparkRecipeRefusal::MissingPackage { .. })), "{error:#}");
        Ok(())
    }

    #[test]
    fn fp8_load_recipe_requires_installed_artifacts_and_exact_widths() -> Result<()> {
        let root = tempfile::tempdir()?;
        let directory = root.path().join("tp6-w384");
        for (slicing, width, expected) in [
            (Slicing::Padded, 384, "padded"),
            (Slicing::Blocks(128), 256, "width"),
            (Slicing::Blocks(128), 384, "missing"),
        ] {
            let error = validate_fp8_recipe("mimo:fp8", 2048, 6, &directory, 0, slicing, width)
                .unwrap_err();
            let refusal = error.downcast_ref::<InstalledSparkRecipeRefusal>().unwrap();
            assert!(matches!((expected, refusal),
                ("padded", InstalledSparkRecipeRefusal::PaddedExactMismatch)
                | ("width", InstalledSparkRecipeRefusal::WidthMismatch { .. })
                | ("missing", InstalledSparkRecipeRefusal::MissingArtifact(_))), "{error:#}");
        }
        Ok(())
    }
}
