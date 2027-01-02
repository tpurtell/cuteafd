//! Owned compressed EXL3 device residency. The native execution adapter binds
//! these buffers only after loading completes and must retain them for graphs.
use super::layer::{ExpertLayer, ExpertLoadBudget, EXPERT_READ_LANES};
use crate::shared::memory::{DeviceAllocation, HostAllocation, LoadStream, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{OfficialV41Catalog, V41Exl3Layer, V41Exl3Residency};
use std::ffi::c_void;

/// Gate/up/down (or up/down) projections, each with `loads_per_projection`
/// jobs: trellis, suh, svh, plus FITQ's fitq_srow.
fn jobs_per_expert(plan: &V41Exl3Residency) -> usize {
    let projections = if plan.buffers.iter().any(|buffer| buffer.name == "gate_suh") { 3 } else { 2 };
    projections * plan.loads_per_projection()
}
use cuteafd_loader_io::EXL3_READ_BANKS as BANKS;
pub mod execution;
mod native_slots;
pub mod fitq2;
pub(in crate::shared::experts) mod fitq_ws_a8;
pub(super) mod glmf_fitq2;
pub mod partial;
#[cfg(test)]
mod partial_screen;
pub mod worker;
pub mod ergo;
pub mod reply_ref;
pub mod local;

/// Family-qualified package name for one decoder-tier pair and codebook.
pub fn package_name_for(
    family: &str,
    tiers: &[usize],
    codebook: cuteafd_loader_io::Exl3Codebook,
) -> String {
    codebook.package_name(family, tiers)
}

/// Resolve the checkpoint family's exact decoder-tier + codebook package and layout.
pub fn aot_layout_directory_for(
    native_lib: &std::path::Path,
    tiers: &[usize],
    codebook: cuteafd_loader_io::Exl3Codebook,
    layout: &str,
) -> std::path::PathBuf {
    let family = cuteafd_core::expert_geometry().family().unwrap_or("unknown");
    aot_package_layout(native_lib.parent().unwrap_or(std::path::Path::new(".")),
        &package_name_for(family, tiers, codebook), layout)
}

/// `layout` of a named package installed in the native library's directory `root`
/// (a drafter's own tiers and expert geometry ship in a package of their own).
pub fn aot_package_layout(root: &std::path::Path, package: &str, layout: &str) -> std::path::PathBuf {
    root.join("exl3").join(package).join(layout)
}

/// Read an EXL3 export manifest, failing closed with an actionable error when a
/// MUL1 routed checkpoint's `-mul1` package has not been exported (including
/// when only the sibling MCG package is installed).
pub fn read_export_manifest_bytes(
    directory: &std::path::Path,
    required_codebook: Option<cuteafd_loader_io::Exl3Codebook>,
) -> Result<Vec<u8>> {
    let path = directory.join("v41_exl3.json");
    match std::fs::read(&path) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let mul1_package = directory.ancestors().find_map(|ancestor| {
                let name = ancestor.file_name()?.to_str()?;
                name.strip_suffix("-mul1")
                    .filter(|stem| stem.starts_with("exl3-"))
                    .map(|stem| (ancestor, name, stem))
            });
            if let Some((pkg_dir, pkg_name, mcg_name)) = mul1_package {
                let mcg_installed = pkg_dir
                    .parent()
                    .is_some_and(|root| root.join(mcg_name).exists());
                if mcg_installed {
                    anyhow::bail!(
                        "EXL3 MUL1 routed-expert programs are not exported at {} \
                         (only MCG package {mcg_name} is installed; refusing fallback to MCG — \
                         export and install {pkg_name} with --codebook mul1)",
                        path.display()
                    );
                }
                anyhow::bail!(
                    "EXL3 MUL1 routed-expert programs are not exported at {} \
                     (export and install {pkg_name} with --codebook mul1)",
                    path.display()
                );
            }
            if required_codebook.is_some_and(cuteafd_loader_io::Exl3Codebook::is_fitq) {
                anyhow::bail!(
                    "EXL3 FITQ routed-expert programs are not exported at {} \
                     (export with --codebook fitq; refusing fallback to MCG or MUL1)",
                    path.display()
                );
            }
            if required_codebook == Some(cuteafd_loader_io::Exl3Codebook::Mul1) {
                anyhow::bail!(
                    "EXL3 MUL1 routed-expert programs are not exported at {} \
                     (export with --codebook mul1; refusing fallback to MCG)",
                    path.display()
                );
            }
            Err(error).with_context(|| format!("missing EXL3 export manifest {}", path.display()))
        }
        Err(error) => Err(error).with_context(|| format!("reading EXL3 export manifest {}", path.display())),
    }
}

pub struct Exl3Weights<'a> {
    buffers: Vec<WeightBuffer>,
    _arena: ArenaOwner<'a>,
    pub layout: V41Exl3Residency,
    pub budget: ExpertLoadBudget,
    /// FITQ WS A8 `B_eff` of these immutable FC2 scales, certified at the first A8 bind.
    fitq_ws_a8_bound: std::cell::OnceCell<f64>,
    /// Set once the resident gate/up SUH tables are verified uniform: whether both share one row.
    fitq_ws_a8_shared_suh: std::cell::OnceCell<bool>,
    /// Set exactly on partial-residency FITQ 2.0 layers.
    layer_wide: Option<cuteafd_loader_placement::formats::fitq2::LayerWideFacts>,
}

enum ArenaOwner<'a> {
    Fitq2 {
        views: Vec<crate::shared::memory::device::Allocation<'a>>,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        spark: bool,
        global_intermediate: usize,
    },
    Mount(DeviceAllocation<'a>),
    Push { _rank: std::rc::Rc<crate::shared::memory::weight_arena::ReadyArena<'a>> },
}

struct WeightBuffer { buffer: CuteafdDeviceBuffer }

/// One explicitly sized allocation avoids independent CUDA allocation padding
/// for every projection/rotation table. All kernel pointers remain 256B aligned.
fn arena_layout(plan: &V41Exl3Residency) -> Result<(Vec<usize>, usize)> {
    Ok(plan.device_arena_layout()?)
}

fn residency_selection(layer: ExpertLayer) -> Result<(V41Exl3Layer, usize, usize)> {
    Ok(match layer {
        ExpertLayer::Backbone { layer, rank } => (V41Exl3Layer::Backbone(layer), 4, rank),
        ExpertLayer::BackboneFull { layer } => (V41Exl3Layer::Backbone(layer), 1, 0),
        ExpertLayer::BackboneTp2 { layer, rank } => (V41Exl3Layer::Backbone(layer), 2, rank),
        // Declared TP shard on a compressed checkpoint: the shard count
        // rides on the layer, so the whole-block H128 partition drives residency
        // directly. The two- and four-rank native layers stay untouched above.
        ExpertLayer::BackboneExl3Tp { layer, rank, world } => {
            ensure!(
                (1..=8).contains(&world) && rank < world,
                "EXL3 Spark shards require TP1..8 and rank below world, got TP{world} rank {rank}"
            );
            (V41Exl3Layer::Backbone(layer), world, rank)
        }
        ExpertLayer::Dspark { stage } => (V41Exl3Layer::Dspark(stage), 1, 0),
        ExpertLayer::DsparkTp2 { stage, rank } => {
            ensure!(rank < 2, "invalid TP2 dSpark EXL3 rank {rank}");
            (V41Exl3Layer::Dspark(stage), 2, rank)
        }
        // Native Spark TP shards are native-checkpoint only; EXL3 selects
        // `BackboneExl3Tp` before reaching here.
        ExpertLayer::BackboneSparkTp { .. } => anyhow::bail!(
            "native Spark TP shards require a native expert checkpoint"
        ),
    })
}

pub fn planned_residency(catalog: &OfficialV41Catalog, layer: ExpertLayer) -> Result<V41Exl3Residency> {
    let spark = matches!(layer, ExpertLayer::BackboneExl3Tp { .. });
    let (layer, world, rank) = residency_selection(layer)?;
    let manifest = catalog.exl3().context("EXL3 residency requires a routed EXL3 checkpoint")?;
    if spark { catalog.exl3_spark_residency(layer, world, rank) }
        else { manifest.residency(layer, world, rank) }
}

fn budget(catalog: &OfficialV41Catalog, plan: &V41Exl3Residency) -> Result<ExpertLoadBudget> {
    let per_expert = jobs_per_expert(plan);
    ensure!(
        plan.loads.len() == plan.experts * per_expert,
        "EXL3 staging inventory mismatch"
    );
    let staging = plan
        .loads
        .chunks(per_expert)
        .map(|jobs| jobs.iter().map(|j| j.bytes).sum::<usize>())
        .max()
        .unwrap_or(0);
    let init_bytes = plan
        .buffers
        .iter()
        .map(|b| b.initial_words.len() * 4)
        .max()
        .unwrap_or(0);
    // Admit a fabric-bandwidth-delay window in pageable host RAM.
    let scratch = plan
        .scratch_bytes(catalog)?
        .checked_mul(cuteafd_loader_io::EXL3_READ_SCRATCH_FACTOR)
        .context("EXL3 scratch overflow")?
        .max(cuteafd_loader_io::EXPERT_READ_WINDOW_BYTES);
    Ok(ExpertLoadBudget {
        resident_bytes: arena_layout(plan)?.1,
        device_staging_bytes: plan.packing_scratch_bytes(),
        pinned_host_bytes: staging.max(init_bytes) * EXPERT_READ_LANES * BANKS,
        read_scratch_bytes: scratch * EXPERT_READ_LANES * BANKS,
    })
}

/// The shared mount and post-Done paths use the exact same permutation. Each
/// job owns its projection bytes and the scratch is reused on one stream.
pub fn pack_ergo_layer(
    library: &NativeLibrary, layout: &V41Exl3Residency,
    view: impl Fn(usize) -> Result<CuteafdDeviceBuffer>,
    scratch: CuteafdDeviceBuffer, stream: *mut c_void,
) -> Result<()> {
    ensure!(scratch.bytes >= layout.packing_scratch_bytes(), "Ergo resident packing scratch exceeds admission");
    for (buffer, offset, width, down) in layout.packing_jobs()? {
        let parent = view(buffer)?;
        let bytes = cuteafd_ffi::ergo::HIDDEN * width / 2;
        ensure!(offset.checked_add(bytes).is_some_and(|end| end <= parent.bytes),
            "Ergo projection pack view outside resident owner");
        // SAFETY: the loader retains the unpublished weight arena and scratch,
        // and each consecutive permutation/copy is ordered on this device.
        let projection = CuteafdDeviceBuffer {
            ptr: unsafe { parent.ptr.cast::<u8>().add(offset).cast() }, bytes, ..parent
        };
        unsafe {
            library.ergo_exl3_pack_units(projection, scratch, width, down, stream)?;
            library.copy_d2d_async(projection, scratch, bytes, stream)?;
        }
    }
    Ok(())
}

fn pack_mounted_ergo(
    library: &NativeLibrary, layout: &V41Exl3Residency, buffers: &[WeightBuffer],
    scratch: CuteafdDeviceBuffer, stream: *mut c_void,
) -> Result<()> {
    let result = pack_ergo_layer(library, layout, |index| {
        Ok(buffers.get(index).context("Ergo pack buffer missing")?.buffer)
    }, scratch, stream);
    let drained = unsafe { library.cuda_stream_synchronize(stream) };
    if drained.is_err() { library.quarantine_module_after_failed_drain(); }
    result.and(drained)
}

/// Reusable pinned-host, scratch, and stream buffers for multi-layer mounted [`Exl3Weights`] loads.
/// Dropping this value releases all staging memory and streams immediately after load.
pub struct Exl3LoadScratch<'a> {
    // Field drop order is safety-critical: Rust drops struct fields in forward
    // declaration order, so `streams` MUST precede `hosts` (and `scratch`).
    // `LoadStream::drop` synchronizes every bank's stream before destroying it,
    // ensuring all queued `copy_host_buffer_h2d_async` transfers complete before
    // any pinned `HostAllocation` in `hosts` is unpinned/freed.
    streams: Vec<LoadStream<'a>>,
    hosts: Vec<Vec<HostAllocation<'a>>>,
    scratch: Vec<Vec<Vec<u8>>>,
}

impl<'a> Exl3LoadScratch<'a> {
    pub fn new() -> Self {
        Self { streams: Vec::new(), hosts: Vec::new(), scratch: Vec::new() }
    }

    fn ensure_capacity(
        &mut self,
        library: &'a NativeLibrary,
        per_host: usize,
        per_scratch: usize,
    ) -> Result<()> {
        if self.streams.is_empty() {
            self.streams = (0..BANKS)
                .map(|_| Ok(LoadStream { library, raw: library.cuda_stream_create()? }))
                .collect::<Result<Vec<_>>>()?;
        }
        if self.hosts.len() < BANKS {
            self.hosts.resize_with(BANKS, Vec::new);
        }
        let needs_host_growth = self
            .hosts
            .iter()
            .any(|bank| bank.iter().any(|host| host.buffer.bytes < per_host));
        if needs_host_growth {
            // Drain every bank stream before replacing/freeing any pinned `HostAllocation`
            // on growth so no queued async H2D copy can still read from the old buffer.
            for stream in &self.streams {
                // SAFETY: `stream.raw` is owned by `self` on the current device.
                unsafe {
                    library.cuda_stream_synchronize(stream.raw)?;
                }
            }
        }
        for bank in &mut self.hosts {
            while bank.len() < EXPERT_READ_LANES {
                bank.push(HostAllocation::new(library, per_host, Tag::staging("experts/exl3-load"))?);
            }
            for host in bank.iter_mut() {
                if host.buffer.bytes < per_host {
                    *host = HostAllocation::new(library, per_host, Tag::staging("experts/exl3-load"))?;
                }
            }
        }
        if self.scratch.len() < BANKS {
            self.scratch.resize_with(BANKS, Vec::new);
        }
        for bank in &mut self.scratch {
            while bank.len() < EXPERT_READ_LANES {
                bank.push(vec![0; per_scratch]);
            }
            for buf in bank.iter_mut() {
                if buf.len() < per_scratch {
                    buf.resize(per_scratch, 0);
                }
            }
        }
        Ok(())
    }
}

impl Default for Exl3LoadScratch<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Exl3Weights<'a> {
    /// One FITQ 2.0 Spark layer without storage, for tests of what an execution is built from.
    #[cfg(test)]
    pub(crate) fn fitq2_spark_without_storage(layout: V41Exl3Residency,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder) -> Self {
        let global_intermediate = layout.intermediate * layout.world;
        Self { buffers: Vec::new(), layout, _arena: ArenaOwner::Fitq2 { views: Vec::new(), tile_order, spark: true, global_intermediate },
            budget: ExpertLoadBudget { resident_bytes: 0, device_staging_bytes: 0, pinned_host_bytes: 0, read_scratch_bytes: 0 },
            fitq_ws_a8_bound: Default::default(), fitq_ws_a8_shared_suh: Default::default(), layer_wide: None }
    }

    /// Synthetic FITQ 2.0 RTX layer with caller-provided buffer descriptors (pure-CPU tests of
    /// `Fitq2LayerDeviceTarget::from_rtx_weights` across TP1/TP2 even & uneven splits).
    #[cfg(test)]
    pub(crate) fn fitq2_rtx_for_test(
        layout: V41Exl3Residency,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        global_intermediate: usize,
        spark: bool,
        buffers: Vec<CuteafdDeviceBuffer>,
    ) -> Self {
        Self {
            buffers: buffers.into_iter().map(|buffer| WeightBuffer { buffer }).collect(),
            layout,
            _arena: ArenaOwner::Fitq2 {
                views: Vec::new(),
                tile_order,
                spark,
                global_intermediate,
            },
            budget: ExpertLoadBudget {
                resident_bytes: 0,
                device_staging_bytes: 0,
                pinned_host_bytes: 0,
                read_scratch_bytes: 0,
            },
            fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(),
            layer_wide: None,
        }
    }

    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        if let ArenaOwner::Mount(owner) = &self._arena {
            owner.inventory(inventory, name)?;
            if let Some(backing) = owner.backing.as_ref().and_then(|a| a.weight_backing()) {
                for (index, buffer) in self.buffers.iter().enumerate() {
                    inventory.weight_view(&format!("{name}.{index}"), buffer.buffer,
                        crate::shared::memory::device::WeightArenaBacking { id: backing.id, buffer: backing.buffer, kind: backing.kind })?;
                }
                return Ok(());
            }
        }
        let owner = match &self._arena {
            ArenaOwner::Fitq2 { views, .. } => {
                for (index, view) in views.iter().enumerate() {
                    view.inventory(inventory, &format!("{name}.{index}"))?;
                }
                return Ok(());
            }
            ArenaOwner::Mount(owner) => owner.backing.as_ref().and_then(|a| a.weight_backing()).map_or(owner.buffer, |b| b.buffer),
            ArenaOwner::Push { _rank } => _rank.allocation_buffer(),
        };
        for (index, buffer) in self.buffers.iter().enumerate() {
            inventory.backed_device(&format!("{name}.{index}"), buffer.buffer, owner)?;
        }
        Ok(())
    }

    pub fn resident_bytes(&self) -> usize {
        match &self._arena {
            ArenaOwner::Mount(arena) => arena.buffer.bytes,
            ArenaOwner::Push { .. } | ArenaOwner::Fitq2 { .. } => self.budget.resident_bytes,
        }
    }

    /// Routed tile storage order if these weights were mounted via the native
    /// FITQ 2.0 streaming path (`exl3::fitq2`).
    pub fn fitq2_tile_order(&self) -> Option<cuteafd_loader_placement::formats::fitq2::ExpertTileOrder> {
        match &self._arena {
            ArenaOwner::Fitq2 { tile_order, .. } => Some(*tile_order),
            ArenaOwner::Mount(_) | ArenaOwner::Push { .. } => None,
        }
    }

    /// Global (pre-TP) intermediate width of a native FITQ 2.0 routed layer, preserved verbatim
    /// from [`cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging`] so rank 0 of an
    /// uneven TP2 split (`global_intermediate / 128` odd) never conflates `2 * local_intermediate`
    /// with `global_intermediate`.
    pub fn fitq2_global_intermediate(&self) -> Option<usize> {
        match &self._arena {
            ArenaOwner::Fitq2 { global_intermediate, .. } => Some(*global_intermediate),
            ArenaOwner::Mount(_) | ArenaOwner::Push { .. } => None,
        }
    }

    /// True iff this native FITQ 2.0 routed weight set was staged for a Spark worker rank.
    pub fn fitq2_is_spark(&self) -> Option<bool> {
        match &self._arena {
            ArenaOwner::Fitq2 { spark, .. } => Some(*spark),
            ArenaOwner::Mount(_) | ArenaOwner::Push { .. } => None,
        }
    }

    pub fn from_push(
        rank: std::rc::Rc<crate::shared::memory::weight_arena::ReadyArena<'a>>,
        region: usize, layout: V41Exl3Residency, mut budget: ExpertLoadBudget,
    ) -> Result<Self> {
        let owner = rank.region(region)?;
        let (offsets, bytes) = layout.device_arena_layout()?;
        ensure!(bytes == budget.resident_bytes && owner.buffer().bytes == bytes,
            "pushed EXL3 region differs from admission");
        let buffers = layout.buffers.iter().zip(offsets).map(|(spec, offset)| {
            Ok(WeightBuffer { buffer: owner.subregion(offset, spec.bytes.max(16))?.buffer() })
        }).collect::<Result<Vec<_>>>()?;
        // The push ring and validation image are gone before execution inventory.
        budget.device_staging_bytes = 0;
        budget.pinned_host_bytes = 0;
        budget.read_scratch_bytes = 0;
        Ok(Self { buffers, _arena: ArenaOwner::Push { _rank: rank }, layout, budget, fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(), layer_wide: None })
    }

    pub fn plan(
        catalog: &OfficialV41Catalog,
        layer: ExpertLayer,
    ) -> Result<ExpertLoadBudget> {
        budget(catalog, &planned_residency(catalog, layer)?)
    }

    pub fn buffer(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        let index = self
            .layout
            .buffers
            .iter()
            .position(|b| b.name == name)
            .with_context(|| format!("missing EXL3 device buffer {name}"))?;
        Ok(self.buffers[index].buffer)
    }

    /// A full compressed projection bank feeds both GPU slices, including
    /// replicated rotations, with each MCG word validated once per projection.
    pub fn load_tp2_pair(
        devices: [crate::shared::memory::device::Device<'a>; 2],
        catalog: &OfficialV41Catalog,
        layers: &[usize],
        available: [usize; 2],
    ) -> Result<[crate::shared::memory::device::DeviceOwner<'a, Vec<Self>>; 2]> {
        use super::paired_load::{self, Fences, Projection};
        let started = std::time::Instant::now();
        let mut weights = [devices[0].own(|| Ok(Vec::new()))?, devices[1].own(|| Ok(Vec::new()))?];
        let mut remaining = available;
        let layouts = (0..2).map(|rank| {
            let selections = layers.iter().map(|&layer| ExpertLayer::BackboneTp2 { layer, rank }).collect::<Vec<_>>();
            let layout = super::weight_layout::layout(devices[rank].id, "exl3",
                super::exl3::regions(catalog, selections.iter().copied())?)?;
            let staging = selections.into_iter().map(|layer| Self::plan(catalog, layer))
                .collect::<Result<Vec<_>>>()?.iter().map(|p| p.device_staging_bytes).max().unwrap_or(0);
            super::weight_layout::admit(&layout, staging, 0, available[rank])?;
            Ok(layout)
        }).collect::<Result<Vec<_>>>()?;
        let arenas = layouts.into_iter().enumerate().map(|(rank, layout)|
            crate::shared::memory::weight_arena::DeviceWeightArena::new(devices[rank], layout, cuteafd_core::memory_layout::ArenaTag::experts("experts/exl3-tp2")))
            .collect::<Result<Vec<_>>>()?;
        let mut full_bytes = 0;
        let mut pinned_admitted = 0;
        for &layer in layers {
            let mut pinned = 0;
            for rank in 0..2 {
                let plan = planned_residency(catalog, ExpertLayer::BackboneTp2 { layer, rank })?;
                let budget = budget(catalog, &plan)?;
                ensure!(budget.peak_device_bytes()? <= remaining[rank], "paired EXL3 admission exceeded");
                remaining[rank] -= budget.resident_bytes;
                pinned += budget.pinned_host_bytes;
                for jobs in plan.loads.chunks(jobs_per_expert(&plan)) {
                    let bytes = jobs.iter().try_fold(0usize, |total, job|
                        Ok::<_, anyhow::Error>(total + usize::try_from(catalog.tensor(&job.tensor)?.metadata.byte_length)?))?;
                    full_bytes = full_bytes.max(bytes);
                }
                // Initial descriptor tables use this bank too.
                full_bytes = full_bytes.max(plan.buffers.iter().map(|b| b.initial_words.len() * 4).max().unwrap_or(0));
                devices[rank].run(|| {
                    let (offsets, bytes) = arena_layout(&plan)?;
                    let arena = DeviceAllocation::from_allocation(arenas[rank].view(&super::weight_layout::name(ExpertLayer::BackboneTp2 { layer, rank }, 0), bytes)?);
                    let buffers = plan.buffers.iter().zip(offsets).map(|(spec, offset)| {
                        let mut buffer = arena.buffer;
                        // SAFETY: checked arena layout reserves every aligned buffer.
                        unsafe { buffer.ptr = buffer.ptr.cast::<u8>().add(offset).cast(); }
                        buffer.bytes = spec.bytes.max(16);
                        WeightBuffer { buffer }
                    }).collect();
                    weights[rank].push(Self { buffers, _arena: ArenaOwner::Mount(arena), layout: plan, budget,
                        fitq_ws_a8_bound: Default::default(), fitq_ws_a8_shared_suh: Default::default(), layer_wide: None });
                    Ok(())
                })?;
            }
            pinned_admitted = pinned_admitted.max(pinned);
        }
        if super::rtx::dense::is_recording() {
            ensure!(weights.iter().all(|rank| rank.iter().all(|w| !w.layout.ergo_unit_major)),
                "Ergo paired recorded loading needs a post-Done unit-major transform");
            use super::rtx::dense::{DenseLoad, Operand, Rect};
            for rank in 0..2 {
                let load = DenseLoad::mount(devices[rank].library);
                for weight in weights[rank].iter() {
                    for job in &weight.layout.loads {
                        let tensor = catalog.tensor(&job.tensor)?;
                        let slice = catalog.exl3_tensor_slice(&job.tensor, 2, rank)?;
                        let rect = Rect { name: job.tensor.clone(), path: catalog.snapshot().join(&tensor.shard),
                            base: tensor.metadata.byte_offset, row_bytes: slice.source_row_bytes,
                            rows: 0..slice.rows, cols: slice.column_start_bytes..slice.column_start_bytes + slice.selected_row_bytes };
                        ensure!(rect.bytes() == job.bytes, "recorded EXL3 slice differs from upload");
                        for &(buffer, offset) in &job.destinations {
                            let mut destination = weight.buffers[buffer].buffer;
                            ensure!(offset.checked_add(job.bytes).is_some_and(|end| end <= destination.bytes),
                                "recorded EXL3 upload exceeds destination");
                            // SAFETY: checked subregion belongs to this retained weight owner.
                            destination.ptr = unsafe { destination.ptr.cast::<u8>().add(offset).cast() };
                            destination.bytes = job.bytes;
                            load.operand(Operand { device: devices[rank].id, buffer: destination,
                                lands: vec![(rect.clone(), 0)], bytes: job.bytes })?;
                        }
                    }
                }
            }
            return Ok(weights);
        }
        let mut hosts = paired_load::banks(devices[0], EXPERT_READ_LANES, full_bytes, pinned_admitted)?;
        let mut fences = Fences::new(devices)?;
        // Drain before pinned banks and GPU arenas on every error/unwind path.
        let streams = paired_load::streams(devices)?;
        let allocation_seconds = started.elapsed().as_secs_f64();
        for index in 0..weights[0].len() {
            // Initialize each GPU's descriptors using pinned storage only after
            // the previous layer's consumers of this bank have finished.
            for rank in 0..2 {
                for (spec, buffer) in weights[rank][index].layout.buffers.iter().zip(&weights[rank][index].buffers) {
                    if spec.initial_words.is_empty() { continue; }
                    paired_load::drain(&streams)?;
                    for (dst, word) in hosts[0][0].bytes_mut().chunks_exact_mut(4).zip(&spec.initial_words) {
                        dst.copy_from_slice(&word.to_le_bytes());
                    }
                    devices[rank].run(|| {
                        // SAFETY: descriptor source stays alive and unchanged through drain.
                        unsafe { devices[rank].library.copy_host_buffer_h2d_async(buffer.buffer,
                            hosts[0][0].buffer, spec.initial_words.len() * 4, streams[rank].raw)?; }
                        Ok(())
                    })?;
                }
            }
            paired_load::drain(&streams)?;
        }
        let mut group = 0;
        for (index, &layer) in layers.iter().enumerate() {
            let layer_started = std::time::Instant::now();
            let experts = weights[0][index].layout.experts;
            let mut storage_bytes_read = 0;
            let mut read_seconds = 0.;
            let mut bank_wait_seconds = 0.;
            let mut upload_submit_seconds = 0.;
            for first in (0..experts).step_by(EXPERT_READ_LANES) {
                let bank = group % BANKS;
                let wait_started = std::time::Instant::now();
                fences.reuse(bank)?;
                bank_wait_seconds += wait_started.elapsed().as_secs_f64();
                let count = EXPERT_READ_LANES.min(experts - first);
                let per_expert = jobs_per_expert(&weights[0][index].layout);
                let plans = (first..first + count).map(|expert| {
                    let mut offset = 0;
                    (expert * per_expert..(expert + 1) * per_expert).map(|job| {
                        let name = &weights[0][index].layout.loads[job].tensor;
                        ensure!(*name == weights[1][index].layout.loads[job].tensor
                            && weights[0][index].layout.codebook == weights[1][index].layout.codebook
                            && weights[0][index].layout.loads.len() == weights[1][index].layout.loads.len(),
                            "paired EXL3 projection mismatch");
                        let marker = weights[0][index].layout.trellis_marker(&weights[0][index].layout.loads[job])?;
                        ensure!(marker == weights[1][index].layout.trellis_marker(&weights[1][index].layout.loads[job])?,
                            "paired EXL3 codebook marker mismatch");
                        let projection = Projection::new(catalog, name.clone(),
                            Some(weights[0][index].layout.codebook), marker, offset,
                            [catalog.exl3_tensor_slice(name, 2, 0)?, catalog.exl3_tensor_slice(name, 2, 1)?])?;
                        offset += projection.bytes;
                        Ok(projection)
                    }).collect::<Result<Vec<_>>>()
                }).collect::<Result<Vec<_>>>()?;
                paired_load::trace_overlap(&streams, "read_start", layer, first)?;
                let read_started = std::time::Instant::now();
                storage_bytes_read += paired_load::read_group(catalog, &plans, &mut hosts[bank])?;
                read_seconds += read_started.elapsed().as_secs_f64();
                let upload_started = std::time::Instant::now();
                for rank in 0..2 {
                    for (lane, jobs) in plans.iter().enumerate() {
                        for (slot, projection) in jobs.iter().enumerate() {
                            let weight = &weights[rank][index];
                            let job = &weight.layout.loads[(first + lane) * per_expert + slot];
                            ensure!(job.bytes == projection.slices[rank].bytes(), "paired EXL3 slice size mismatch");
                            for &(buffer, offset) in &job.destinations {
                                let mut destination = weight.buffers[buffer].buffer;
                                ensure!(offset.checked_add(job.bytes).is_some_and(|end| end <= destination.bytes),
                                    "paired EXL3 upload exceeds destination");
                                // SAFETY: checked resident destination extent belongs to this GPU.
                                unsafe { destination.ptr = destination.ptr.cast::<u8>().add(offset).cast(); }
                                destination.bytes = job.bytes;
                                projection.upload(devices[rank], rank, hosts[bank][lane].buffer,
                                    destination, &streams[rank])?;
                            }
                        }
                    }
                }
                upload_submit_seconds += upload_started.elapsed().as_secs_f64();
                fences.record(bank, &streams)?;
                paired_load::trace_overlap(&streams, "both_submitted", layer, first)?;
                group += 1;
            }
            tracing::info!(layer, storage_bytes_read, read_seconds, bank_wait_seconds, upload_submit_seconds,
                elapsed_seconds = layer_started.elapsed().as_secs_f64(), "EXL3 TP2 shared-read layer timeline");
        }
        paired_load::drain(&streams)?;
        for rank in 0..2 {
            let bytes = weights[rank].iter().map(|w| w.layout.packing_scratch_bytes()).max().unwrap_or(0);
            if bytes == 0 { continue; }
            devices[rank].run(|| {
                let scratch = DeviceAllocation::new(devices[rank].library, bytes, Tag::workspace("experts/ergo-unit-pack"))?;
                for weight in weights[rank].iter() {
                    pack_mounted_ergo(devices[rank].library, &weight.layout, &weight.buffers, scratch.buffer, streams[rank].raw)?;
                }
                Ok(())
            })?;
        }
        tracing::info!(allocation_seconds, elapsed_seconds = started.elapsed().as_secs_f64(),
            pinned_host_bytes = full_bytes * EXPERT_READ_LANES * BANKS, pinned_admitted,
            read_scratch_bytes = 0, "EXL3 TP2 shared-read load complete");
        Ok(weights)
    }

    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: ExpertLayer,
        available_device_bytes: usize,
    ) -> Result<Self> {
        ensure!(Self::plan(catalog, layer)?.peak_device_bytes()? <= available_device_bytes,
            "EXL3 weights and staging exceed admission");
        let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
        let arena = super::exl3::arena(device, catalog, [layer])?;
        Self::load_into(library, catalog, layer, available_device_bytes, &arena)
    }

    pub fn load_into(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        layer: ExpertLayer, available_device_bytes: usize,
        arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>) -> Result<Self> {
        let mut scratch = Exl3LoadScratch::new();
        Self::load_named_region_with_scratch(library, catalog, layer, available_device_bytes, arena, &super::weight_layout::name(layer, 0), &mut scratch)
    }

    pub fn load_into_with_scratch(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        layer: ExpertLayer, available_device_bytes: usize,
        arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
        load_scratch: &mut Exl3LoadScratch<'a>) -> Result<Self> {
        Self::load_named_region_with_scratch(library, catalog, layer, available_device_bytes, arena, &super::weight_layout::name(layer, 0), load_scratch)
    }

    pub fn load_named_region(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        layer: ExpertLayer, available_device_bytes: usize,
        arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>, region: &str) -> Result<Self> {
        let mut scratch = Exl3LoadScratch::new();
        Self::load_named_region_with_scratch(library, catalog, layer, available_device_bytes, arena, region, &mut scratch)
    }

    pub fn load_named_region_with_scratch(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        layer: ExpertLayer, available_device_bytes: usize,
        arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>, region: &str,
        load_scratch: &mut Exl3LoadScratch<'a>) -> Result<Self> {
        let layout = planned_residency(catalog, layer)?;
        let budget = budget(catalog, &layout)?;
        ensure!(
            budget.peak_device_bytes()? <= available_device_bytes,
            "EXL3 layer needs {} device bytes, budget is {available_device_bytes}",
            budget.resident_bytes
        );
        let (offsets, bytes) = arena_layout(&layout)?;
        let arena = DeviceAllocation::from_allocation(arena.view(region, bytes)?);
        let buffers: Vec<_> = layout.buffers.iter().zip(offsets).map(|(spec, offset)| {
            let mut buffer = arena.buffer;
            buffer.ptr = unsafe { buffer.ptr.cast::<u8>().add(offset).cast() };
            buffer.bytes = spec.bytes.max(16);
            WeightBuffer { buffer }
        }).collect();
        let per_host = budget.pinned_host_bytes / (EXPERT_READ_LANES * BANKS);
        let per_scratch = budget.read_scratch_bytes / (EXPERT_READ_LANES * BANKS);
        load_scratch.ensure_capacity(library, per_host, per_scratch)?;
        let hosts = &mut load_scratch.hosts;
        let scratch = &mut load_scratch.scratch;
        let streams = &load_scratch.streams;
        // Drain every bank stream before returning on error so neither the borrowed
        // weight arena nor reused pinned staging buffers can be freed or overwritten
        // while an earlier bank's async H2D uploads remain in flight.
        struct DrainOnError<'s, 'a> {
            library: &'a NativeLibrary,
            streams: &'s [LoadStream<'a>],
            armed: bool,
        }
        impl Drop for DrainOnError<'_, '_> {
            fn drop(&mut self) {
                if !self.armed || self.library.is_quarantined_after_failed_drain() {
                    return;
                }
                for stream in self.streams {
                    // SAFETY: `stream.raw` belongs to `load_scratch` on the current device;
                    // pinned staging and destination arena remain live until drained.
                    if !crate::shared::decode_graph::fatal_drain_checked(
                        unsafe { self.library.cuda_stream_synchronize(stream.raw) }
                            .map_err(anyhow::Error::from),
                        "EXL3 load stream",
                    ) {
                        self.library.quarantine_module_after_failed_drain();
                        return;
                    }
                }
            }
        }
        let mut drain_on_error = DrainOnError { library, streams, armed: true };
        for (spec, allocation) in layout.buffers.iter().zip(&buffers) {
            if spec.initial_words.is_empty() {
                continue;
            }
            let host = &mut hosts[0][0];
            for (dst, word) in host
                .bytes_mut()
                .chunks_exact_mut(4)
                .zip(&spec.initial_words)
            {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            unsafe {
                library.copy_host_buffer_h2d_async(
                    allocation.buffer,
                    host.buffer,
                    spec.initial_words.len() * 4,
                    streams[0].raw,
                )?;
                library.cuda_stream_synchronize(streams[0].raw)?;
            }
        }
        let load_started = std::time::Instant::now();
        let mut storage_bytes_read = 0;
        let per_expert = jobs_per_expert(&layout);
        for (group, first) in (0..layout.experts).step_by(EXPERT_READ_LANES).enumerate() {
            let bank = group % BANKS;
            let count = (layout.experts - first).min(EXPERT_READ_LANES);
            // Other bank uploads can continue while these CPU readers run.
            unsafe {
                library.cuda_stream_synchronize(streams[bank].raw)?;
            }
            std::thread::scope(|scope| -> Result<()> {
                let mut readers = Vec::with_capacity(count);
                for (lane, (host, scratch)) in hosts[bank]
                    .iter_mut()
                    .zip(&mut scratch[bank])
                    .take(count)
                    .enumerate()
                {
                    let plan = &layout;
                    let bytes = host.bytes_mut();
                    readers.push(scope.spawn(move || OfficialV41Catalog::count_storage_reads(|| {
                        let mut offset = 0;
                        for job in
                            (first + lane) * per_expert..(first + lane + 1) * per_expert
                        {
                            let size = plan.loads[job].bytes;
                            plan.read_into(
                                catalog,
                                job,
                                &mut bytes[offset..offset + size],
                                &mut scratch[..per_scratch],
                            )?;
                            offset += size;
                        }
                        Ok(())
                    })));
                }
                for reader in readers {
                    storage_bytes_read += reader
                        .join()
                        .map_err(|_| anyhow::anyhow!("EXL3 reader panicked"))??.1;
                }
                Ok(())
            })?;
            for (lane, host) in hosts[bank].iter().take(count).enumerate() {
                let mut source_offset = 0;
                for job in &layout.loads
                    [(first + lane) * per_expert..(first + lane + 1) * per_expert]
                {
                    for &(buffer, offset) in &job.destinations {
                        ensure!(
                            offset
                                .checked_add(job.bytes)
                                .is_some_and(|end| end <= buffers[buffer].buffer.bytes),
                            "EXL3 upload exceeds destination"
                        );
                        unsafe {
                            let mut source = host.buffer;
                            source.ptr = source.ptr.cast::<u8>().add(source_offset).cast();
                            source.bytes = job.bytes;
                            let mut destination = buffers[buffer].buffer;
                            destination.ptr = destination.ptr.cast::<u8>().add(offset).cast();
                            destination.bytes = job.bytes;
                            library.copy_host_buffer_h2d_async(
                                destination,
                                source,
                                job.bytes,
                                streams[bank].raw,
                            )?;
                        }
                    }
                    source_offset += job.bytes;
                }
            }
        }
        for stream in streams {
            unsafe {
                library.cuda_stream_synchronize(stream.raw)?;
            }
        }
        drain_on_error.armed = false;
        if layout.ergo_unit_major {
            let scratch = DeviceAllocation::new(library, layout.packing_scratch_bytes(), Tag::workspace("experts/ergo-unit-pack"))?;
            pack_mounted_ergo(library, &layout, &buffers, scratch.buffer, streams[0].raw)?;
        }
        tracing::info!(?layer, storage_bytes_read, elapsed_seconds = load_started.elapsed().as_secs_f64(),
            "EXL3 expert load timeline");
        Ok(Self {
            buffers,
            _arena: ArenaOwner::Mount(arena),
            layout,
            budget,
            fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(),
            layer_wide: None,
        })
    }

    /// The FITQ WS A8 effective FC2 weight-scale bound of this layer, read once
    /// from the resident tables (the device's committed load or push work is
    /// drained first). Precedes every graph capture: it runs at the first A8 bind.
    /// A slot-ABI layer (#1053) has its own 1 to 4 codes and one descriptor row per expert.
    /// A partial-residency layer takes the bound over all its experts from the checkpoint
    /// (#1645): the bind is not repeated when another expert becomes resident.
    pub fn fitq_ws_a8_bound(&self, library: &NativeLibrary, hidden: usize) -> Result<f64> {
        ensure!(self.layout.codebook.is_fitq() && self.layout.projection_counts.len() == self.layout.tiers.len()
            && self.layout.fitq2_abi == cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::Slots
            && (1..=fitq_ws_a8::SLOTS).contains(&self.layout.tiers.len()),
            "FITQ WS A8 needs a slot-ABI FITQ residency");
        let bits = self.layout.tiers.as_slice();
        if let Some(&bound) = self.fitq_ws_a8_bound.get() { return Ok(bound); }
        library.cuda_device_synchronize()?;
        let read = |name: &str| -> Result<Vec<u8>> {
            let spec = self.layout.buffers.iter().find(|buffer| buffer.name == name)
                .with_context(|| format!("FITQ WS A8 residency lacks {name}"))?;
            let mut host = vec![0u8; spec.bytes];
            if spec.bytes > 0 { library.copy_d2h_quiescent(&mut host, self.buffer(name)?)?; }
            Ok(host)
        };
        let halves = |bytes: &[u8]| bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
        let magnitudes = |rows: &[u8]| -> Result<Vec<f32>> {
            ensure!(rows.len() % 4 == 0, "unaligned FITQ WS A8 FC2 scale table");
            rows.chunks_exact(4).map(|word| {
                Ok(f32::from_le_bytes(word.try_into()?))
            }).collect()
        };
        let scales = |tier: usize| -> Result<_> {
            let name = format!("tier{tier}_w2_srow");
            let spec = self.layout.buffers.iter().find(|buffer| buffer.name == name)
                .context("FITQ WS A8 missing FC2 table")?;
            let raw = read(&name)?;
            let (rows, factor) = fitq_ws_a8::w2_rows(bits[tier], spec, &raw, self.layout.projection_counts[tier][2], hidden)?;
            Ok((magnitudes(rows)?, factor))
        };
        let tiers = (0..bits.len()).map(scales).collect::<Result<Vec<_>>>()?;
        let svh = halves(&read("down_svh")?);
        let descriptor = read("descriptor_map")?.chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>();
        let descriptor_bits = if self.layout.experts <= 512 { 9 } else { 10 };
        let tables = fitq_ws_a8::ScaleTables {
            hidden,
            bits: std::array::from_fn(|t| bits.get(t).copied().unwrap_or(fitq_ws_a8::ABSENT_CODE)),
            q_factors: std::array::from_fn(|t| tiers.get(t).and_then(|(_, factor)| *factor)),
            w2_srow: std::array::from_fn(|t| tiers.get(t).map_or(&[][..], |(rows, _)| rows.as_slice())),
            down_svh: &svh, descriptor: &descriptor, total_experts: self.layout.experts, descriptor_bits };
        let bound = if execution::residency_is_ragged(&self.layout) {
            let ragged_map = read("ragged_map")?.chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>();
            let blocks = fitq_ws_a8::expert_blocks_from_ragged_map(&ragged_map, self.layout.experts)?;
            fitq_ws_a8::effective_w2_bound_slots_ragged(&tables, &blocks)?
        } else {
            fitq_ws_a8::effective_w2_bound_slots(&tables)?
        };
        let bound = match self.fitq_ws_a8_layer_wide()? {
            Some(facts) => {
                let whole = fitq_ws_a8::layer_wide_w2_bound(facts, hidden)
                    .with_context(|| format!("layer {:?}", self.layout.layer))?;
                ensure!(bound <= whole, "layer {:?}: resident FC2 scale bound {bound} exceeds the checkpoint's {whole}",
                    self.layout.layer);
                whole
            }
            None => bound,
        };
        Ok(*self.fitq_ws_a8_bound.get_or_init(|| bound))
    }

    /// [`cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging::runs_ws_a8_prefill`] of the mounted layer.
    pub(crate) fn runs_ws_a8_prefill(&self) -> bool {
        !self.layout.partial_residency || self.layer_wide.as_ref().is_some_and(|facts| facts.split_prefill)
    }

    fn fitq_ws_a8_layer_wide(&self) -> Result<Option<&cuteafd_loader_placement::formats::fitq2::LayerWideFacts>> {
        ensure!(self.layout.partial_residency == self.layer_wide.is_some(),
            "layer {:?}: FITQ WS A8 needs the facts of all experts exactly on a partial-residency layer", self.layout.layer);
        Ok(self.layer_wide.as_ref())
    }

    fn fitq_ws_a8_resident_mask(&self) -> Result<Option<&[u64]>> {
        if self.layout.partial_residency {
            let mask = self.layout.resident_bitset.as_deref().with_context(|| {
                format!(
                    "layer {:?}: partial-residency FITQ WS A8 layer lacks resident_bitset",
                    self.layout.layer
                )
            })?;
            Ok(Some(mask))
        } else {
            ensure!(
                self.layout.resident_bitset.is_none(),
                "layer {:?}: full-residency FITQ WS A8 layer unexpectedly carries resident_bitset",
                self.layout.layer
            );
            Ok(None)
        }
    }

    /// A one-SUH A8 export rotates every route with row 0 of each projection's table
    /// (broadcast SUH, #750), or with row 0 of `gate_suh` for both projections (shared FC1
    /// rotation, #622, `shared`): verify once, from the resident tables, that every resident
    /// expert's rows equal it. On partial-residency layers the manifest must name one `sign_in`
    /// for all experts, resident or not (#1645), only the rows of `resident_bitset` are compared
    /// with row 0, and `Exl3Execution` launches FITQ WS A8 only where split prefill was admitted. Ungated
    /// layers carry `up_suh` only and forbid `shared`. Precedes every graph capture: it runs
    /// at the first A8 bind.
    pub fn fitq_ws_a8_one_suh(
        &self,
        library: &NativeLibrary,
        hidden: usize,
        gated: bool,
        shared: bool,
    ) -> Result<()> {
        let resident_mask = self.fitq_ws_a8_resident_mask()?;
        ensure!(self.fitq_ws_a8_layer_wide()?.is_none_or(|facts| facts.one_input_sign),
            "layer {:?}: FITQ WS A8 one-SUH programs need one SUH for every expert, but the experts of this \
             partial-residency layer name different sign_in records; prefill it A16 with EXL3_PREFILL=exact",
            self.layout.layer);
        if !gated {
            ensure!(
                !shared,
                "layer {:?}: ungated FITQ WS A8 does not support shared FC1 rotation",
                self.layout.layer
            );
            ensure!(
                self.buffer("gate_suh").is_err(),
                "layer {:?}: ungated FITQ WS A8 residency unexpectedly contains gate_suh",
                self.layout.layer
            );
            if self.fitq_ws_a8_shared_suh.get().is_none() {
                library.cuda_device_synchronize()?;
                let up = self.read_suh_table(library, "up_suh")?;
                fitq_ws_a8::uniform_single_suh_resident("up", &up, hidden, resident_mask)
                    .with_context(|| format!("layer {:?}", self.layout.layer))?;
                let _ = self.fitq_ws_a8_shared_suh.set(false);
            }
            return Ok(());
        }
        let same = match self.fitq_ws_a8_shared_suh.get() {
            Some(&cached) => cached,
            None => {
                let cached = self.read_uniform_suh(library, hidden, resident_mask)?;
                let _ = self.fitq_ws_a8_shared_suh.set(cached);
                cached
            }
        };
        ensure!(
            same || !shared,
            "layer {:?}: FITQ WS A8 shared rotation needs one SUH for both projections, \
             but up SUH row 0 differs from gate row 0",
            self.layout.layer
        );
        Ok(())
    }

    fn read_uniform_suh(
        &self,
        library: &NativeLibrary,
        hidden: usize,
        resident_mask: Option<&[u64]>,
    ) -> Result<bool> {
        let [gate, up] = self.read_suh_tables(library)?;
        fitq_ws_a8::uniform_suh_resident(&gate, &up, hidden, resident_mask)
            .with_context(|| format!("layer {:?}", self.layout.layer))
    }

    fn read_suh_table(&self, library: &NativeLibrary, name: &str) -> Result<Vec<u16>> {
        let spec = self.layout.buffers.iter().find(|buffer| buffer.name == name)
            .with_context(|| format!("layer {:?} has no resident {name}", self.layout.layer))?;
        let mut host = vec![0u8; spec.bytes];
        if spec.bytes > 0 { library.copy_d2h_quiescent(&mut host, self.buffer(name)?)?; }
        Ok(host.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    }

    /// The resident gate and up sign tables, `[experts, hidden]` FP16 bits each.
    fn read_suh_tables(&self, library: &NativeLibrary) -> Result<[Vec<u16>; 2]> {
        library.cuda_device_synchronize()?;
        Ok([self.read_suh_table(library, "gate_suh")?, self.read_suh_table(library, "up_suh")?])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn arena_mount_exl3_views_preserve_all_tensor_destinations() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(2, 4);
        let tensors = tensors.into_iter().filter(|tensor| !tensor.0.contains(".experts.")
            || tensor.0.contains(".experts.0.")).collect::<Vec<_>>();
        let mut config = qwen4_config(2);
        config["text_config"]["num_experts"] = 1.into();
        config["text_config"]["num_experts_per_tok"] = 1.into();
        write_snapshot(root.path(), &config, &tensors, None);
        let path = root.path().join("model-00001-of-00001.safetensors");
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        use std::os::unix::fs::FileExt;
        for tensor in cuteafd_loader_io::read_safetensors_metadata(&path)? {
            if tensor.name.ends_with(".mcg") {
                file.write_all_at(&0xcbac1fedu32.to_le_bytes(), tensor.byte_offset)?;
            }
        }
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let device = Device { library: &library, id: 1 };
        for world in [1, 2] {
            for rank in 0..world {
                let selections = (0..2).map(|layer| if world == 1 { ExpertLayer::BackboneFull { layer } }
                    else { ExpertLayer::BackboneTp2 { layer, rank } }).collect::<Vec<_>>();
                let before = fixture.events()?.matches('D').count();
                let arena = super::arena(device, &catalog, selections.iter().copied())?;
                let weights = device.run(|| selections.into_iter().map(|selection|
                    Exl3Weights::load_into(&library, &catalog, selection, usize::MAX, &arena))
                    .collect::<Result<Vec<_>>>())?;
                assert_eq!(fixture.events()?.matches('D').count() - before, 1);
                let layout = arena.layout().clone();
                drop(arena);
                let mut inventory = crate::shared::memory::receipts::Inventory::new(
                    cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&[1])?, "fixture",
                    cuteafd_loader_placement::placement::planner::Lifetime::TARGET,
                    cuteafd_core::memory_layout::Category::Experts, "expert fixture");
                for (index, weight) in weights.iter().enumerate() {
                    weight.allocation_receipts(&mut inventory, &format!("layer.{index}"))?;
                }
                super::super::weight_layout::assert_receipts(&inventory.receipts, &[layout])?;
                for weight in &weights {
                    let mut staging = vec![0; weight.layout.staging_bytes()];
                    let mut scratch = vec![0; weight.layout.scratch_bytes(&catalog)? * 64];
                    for index in 0..weight.layout.loads.len() {
                        let bytes = weight.layout.read_into(&catalog, index, &mut staging, &mut scratch)?;
                        for &(buffer, offset) in &weight.layout.loads[index].destinations {
                            let source = weight.buffers[buffer].buffer;
                            ensure!(offset + bytes <= source.bytes, "fixture destination bounds");
                            // SAFETY: checked span belongs to the retained weight backing.
                            let source = CuteafdDeviceBuffer { ptr: unsafe {
                                source.ptr.cast::<u8>().add(offset).cast() }, bytes, ..source };
                            let mut actual = vec![0; bytes];
                            device.run(|| library.copy_d2h_quiescent(&mut actual, source))?;
                            assert_eq!(actual, staging[..bytes]);
                        }
                    }
                }
                drop(weights);
            }
        }
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    use super::*;

    #[test]
    fn larger_read_windows_preserve_device_and_pinned_admission() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(1, 4);
        let tensors: Vec<_> = tensors.into_iter().filter(|tensor| !tensor.0.contains(".experts.")
            || tensor.0.contains(".experts.0.")).collect();
        let mut config = qwen4_config(1);
        config["text_config"]["num_experts"] = serde_json::json!(1);
        config["text_config"]["num_experts_per_tok"] = serde_json::json!(1);
        write_snapshot(root.path(), &config, &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        for rank in 0..2 {
            let plan = planned_residency(&catalog,
                ExpertLayer::BackboneExl3Tp { layer: 0, rank, world: 2 })?;
            let actual = budget(&catalog, &plan)?;
            let per_expert = jobs_per_expert(&plan);
            let staging = plan.loads.chunks(per_expert)
                .map(|jobs| jobs.iter().map(|job| job.bytes).sum::<usize>()).max().unwrap_or(0);
            let init = plan.buffers.iter().map(|buffer| buffer.initial_words.len() * 4).max().unwrap_or(0);
            assert_eq!(actual.resident_bytes, arena_layout(&plan)?.1);
            assert_eq!(actual.device_staging_bytes, 0);
            assert_eq!(actual.pinned_host_bytes, staging.max(init) * EXPERT_READ_LANES * BANKS);
            let previous = plan.scratch_bytes(&catalog)? * 64 * EXPERT_READ_LANES * BANKS;
            assert_eq!(actual.read_scratch_bytes,
                previous.max(cuteafd_loader_io::EXPERT_READ_WINDOW_BYTES * EXPERT_READ_LANES * BANKS));
        }
        Ok(())
    }

    #[test]
    fn ungated_ergo_exl3_residency_plans_six_loads_per_expert() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let layer = ExpertLayer::BackboneExl3Tp { layer: 1, rank: 0, world: 6 };
        let residency = planned_residency(&catalog, layer)?;
        assert_eq!(jobs_per_expert(&residency), 6);
        assert_eq!(residency.loads.len(), residency.experts * 6);
        assert!(residency.buffers.iter().all(|b| b.name != "gate_suh"));
        let b = Exl3Weights::plan(&catalog, layer)?;
        assert_eq!(b.resident_bytes, arena_layout(&residency)?.1);
        Ok(())
    }

    #[test]
    fn declared_shard_residency_selection_admits_whole_experts() -> Result<()> {
        for world in 1..=8 {
            for rank in 0..world {
                let (layer, selected_world, selected_rank) = residency_selection(
                    ExpertLayer::BackboneExl3Tp { layer: 7, rank, world })?;
                assert!(matches!(layer, V41Exl3Layer::Backbone(7)));
                assert_eq!((selected_world, selected_rank), (world, rank));
            }
            assert!(residency_selection(ExpertLayer::BackboneExl3Tp { layer: 7, rank: world, world }).is_err());
        }
        for world in [0, 9] {
            assert!(residency_selection(ExpertLayer::BackboneExl3Tp { layer: 7, rank: 0, world }).is_err());
        }
        for rank in 0..2 {
            let (layer, world, actual) = residency_selection(ExpertLayer::DsparkTp2 { stage: 2, rank })?;
            assert!(matches!(layer, V41Exl3Layer::Dspark(2)));
            assert_eq!((world, actual), (2, rank));
        }
        assert!(residency_selection(ExpertLayer::DsparkTp2 { stage: 2, rank: 2 }).is_err());
        assert!(matches!(residency_selection(ExpertLayer::BackboneTp2 { layer: 7, rank: 1 })?,
                         (V41Exl3Layer::Backbone(7), 2, 1)));
        assert!(matches!(residency_selection(ExpertLayer::Backbone { layer: 7, rank: 3 })?,
                         (V41Exl3Layer::Backbone(7), 4, 3)));
        Ok(())
    }

    #[test]
    fn qwen_coordinator_tp2_keeps_legacy_residency_while_sparks_use_compact() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(1, 4);
        write_snapshot(root.path(), &qwen4_config(1), &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        for rank in 0..2 {
            let coordinator = planned_residency(&catalog, ExpertLayer::BackboneTp2 { layer: 0, rank })?;
            let legacy = catalog.exl3().unwrap().residency(V41Exl3Layer::Backbone(0), 2, rank)?;
            assert_eq!(serde_json::to_value(&coordinator)?, serde_json::to_value(&legacy)?);
            assert!(coordinator.unit_map.is_none());
            let spark = planned_residency(&catalog,
                ExpertLayer::BackboneExl3Tp { layer: 0, rank, world: 2 })?;
            assert!(spark.unit_map.is_some());
            assert_eq!(spark.aot_layout(), format!("tp2-compact-rank{rank}"));
        }
        Ok(())
    }

    #[test]
    fn exl3_load_scratch_drops_streams_before_pinned_hosts() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // Leave `immediate_copies` disabled so async H2D copies stay queued until sync.
        let device = DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?;
        let mut scratch = Exl3LoadScratch::new();
        scratch.ensure_capacity(&library, 256, 64)?;
        let sentinel: Vec<u8> = (0u8..=255).map(|b| b.wrapping_mul(37).wrapping_add(11)).collect();
        scratch.hosts[0][0].bytes_mut().copy_from_slice(&sentinel);
        // SAFETY: both buffers and stream belong to this CPU lifetime fixture.
        unsafe {
            library.copy_host_buffer_h2d_async(
                device.buffer,
                scratch.hosts[0][0].buffer,
                sentinel.len(),
                scratch.streams[0].raw,
            )?;
        }
        let mark = fixture.events()?.len();
        drop(scratch);
        let events = fixture.events()?;
        let tail = &events[mark..];
        let expected_streams = "ST".repeat(BANKS);
        let expected_hosts = "F".repeat(BANKS * EXPERT_READ_LANES);
        assert_eq!(
            tail,
            format!("{expected_streams}{expected_hosts}"),
            "Exl3LoadScratch must synchronize and destroy all streams before freeing pinned hosts"
        );
        let mut actual = vec![0u8; sentinel.len()];
        library.copy_d2h_quiescent(&mut actual, device.buffer)?;
        assert_eq!(actual, sentinel);
        Ok(())
    }

    #[test]
    fn exl3_load_scratch_growth_synchronizes_streams_before_freeing_hosts() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // Leave `immediate_copies` disabled so async H2D copies stay queued until sync.
        let device = DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?;
        let mut scratch = Exl3LoadScratch::new();
        scratch.ensure_capacity(&library, 256, 64)?;
        let sentinel: Vec<u8> = (0u8..=255).map(|b| b.wrapping_mul(53).wrapping_add(7)).collect();
        scratch.hosts[0][0].bytes_mut().copy_from_slice(&sentinel);
        // SAFETY: both buffers and stream belong to this CPU lifetime fixture.
        unsafe {
            library.copy_host_buffer_h2d_async(
                device.buffer,
                scratch.hosts[0][0].buffer,
                sentinel.len(),
                scratch.streams[0].raw,
            )?;
        }
        let mark = fixture.events()?.len();
        scratch.ensure_capacity(&library, 512, 64)?;
        let events = fixture.events()?;
        let growth = &events[mark..];
        let last_sync = growth
            .rfind('S')
            .context("ensure_capacity growth must synchronize streams")?;
        let first_free = growth
            .find('F')
            .context("ensure_capacity growth must replace undersized pinned hosts")?;
        assert!(
            last_sync < first_free,
            "ensure_capacity must sync all streams before freeing old pinned hosts: {growth}"
        );
        assert_eq!(growth.matches('S').count(), BANKS);
        assert_eq!(growth.matches('F').count(), BANKS * EXPERT_READ_LANES);
        let mut actual = vec![0u8; sentinel.len()];
        library.copy_d2h_quiescent(&mut actual, device.buffer)?;
        assert_eq!(actual, sentinel);

        // Steady-state reuse without growth must not emit redundant syncs or reallocations.
        let steady_mark = fixture.events()?.len();
        scratch.ensure_capacity(&library, 512, 64)?;
        assert_eq!(&fixture.events()?[steady_mark..], "");
        Ok(())
    }

    #[test]
    fn exl3_bank1_error_drains_bank0_uploads_before_freeing_hosts_or_arena() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_loader_placement::plan::testing::{exl3, qwen4_config, t, write_snapshot};
        use std::os::unix::fs::FileExt;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // Leave `immediate_copies` disabled so bank 0 async H2D copies remain in flight
        // until an explicit `cuda_stream_synchronize` runs.
        fixture.strict_device_free(&library, true)?;

        let experts = EXPERT_READ_LANES + 1; // bank 0: experts 0..16, bank 1: expert 16
        let root = tempfile::tempdir()?;
        let mut tensors = vec![t(
            "model.language_model.layers.0.mlp.gate.weight",
            "BF16",
            &[experts, 2560],
        )];
        for expert in 0..experts {
            for (proj, n, k) in [
                ("gate_proj", 640, 2560),
                ("up_proj", 640, 2560),
                ("down_proj", 2560, 640),
            ] {
                let name = format!("model.language_model.layers.0.mlp.experts.{expert}.{proj}");
                tensors.extend(exl3(&name, n, k, 4));
            }
        }
        let mut config = qwen4_config(1);
        config["text_config"]["num_experts"] = experts.into();
        config["text_config"]["num_experts_per_tok"] = 1.into();
        write_snapshot(root.path(), &config, &tensors, None);

        let path = root.path().join("model-00001-of-00001.safetensors");
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        let bank1_prefix = format!(".experts.{EXPERT_READ_LANES}.");
        for tensor in cuteafd_loader_io::read_safetensors_metadata(&path)? {
            // Write valid MCG markers for bank 0 experts only; leave bank 1 invalid so
            // bank 1 fails inside `read_into` after bank 0 queues async H2D copies.
            if tensor.name.ends_with(".mcg") && !tensor.name.contains(&bank1_prefix) {
                file.write_all_at(&0xcbac1fedu32.to_le_bytes(), tensor.byte_offset)?;
            }
        }

        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let device = Device { library: &library, id: 1 };
        let selection = ExpertLayer::BackboneTp2 { layer: 0, rank: 0 };

        // Case 1: `load_into` owns `Exl3LoadScratch` locally; on bank 1 error, all
        // queued bank 0 uploads must sync (and streams destroy) before hosts are freed.
        let arena = super::arena(device, &catalog, [selection])?;
        let err = device.run(|| Exl3Weights::load_into(&library, &catalog, selection, usize::MAX, &arena));
        assert!(err.is_err(), "bank 1 invalid MCG marker must fail EXL3 load");
        let events = fixture.events()?;
        let last_queue = events
            .rfind('Q')
            .context("bank 0 must have queued async H2D copies before bank 1 failed")?;
        let after_queue = &events[last_queue + 1..];
        let last_stream_teardown = after_queue
            .rfind(['S', 'T'])
            .context("streams must synchronize/destroy after queued bank 0 copies")?;
        let first_host_free = after_queue
            .find('F')
            .context("pinned hosts must be freed on load_into error exit")?;
        assert!(
            last_stream_teardown < first_host_free,
            "all stream sync/destroy events must precede pinned host frees: {after_queue}"
        );
        drop(arena);

        // Case 2: caller-owned `Exl3LoadScratch` outlives `arena`; on bank 1 error,
        // `load_into_with_scratch` must drain streams before returning so dropping
        // `arena` never frees destination device memory under live bank 0 copies.
        let mut reused_scratch = Exl3LoadScratch::new();
        let arena2 = super::arena(device, &catalog, [selection])?;
        let mark = fixture.events()?.len();
        let err = device.run(|| {
            Exl3Weights::load_into_with_scratch(
                &library,
                &catalog,
                selection,
                usize::MAX,
                &arena2,
                &mut reused_scratch,
            )
        });
        assert!(err.is_err(), "bank 1 invalid MCG marker must fail reused-scratch load");
        let before_arena_drop = &fixture.events()?[mark..];
        let last_queue = before_arena_drop
            .rfind('Q')
            .context("bank 0 must have queued async H2D copies on reused-scratch load")?;
        assert!(
            before_arena_drop[last_queue + 1..].matches('S').count() >= BANKS,
            "load_into_with_scratch must drain all streams before returning Err: {}",
            &before_arena_drop[last_queue + 1..]
        );
        drop(arena2);
        let scratch_drop_mark = fixture.events()?.len();
        drop(reused_scratch);
        let scratch_drop = &fixture.events()?[scratch_drop_mark..];
        assert_eq!(
            scratch_drop,
            format!("{}{}", "ST".repeat(BANKS), "F".repeat(BANKS * EXPERT_READ_LANES)),
            "reused Exl3LoadScratch drop must still teardown streams before freeing hosts"
        );
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    #[test]
    fn shared_exl3_exposes_only_explicit_codebook_package_resolvers() {
        use cuteafd_loader_io::Exl3Codebook;
        assert_eq!(package_name_for("glm", &[4, 5], Exl3Codebook::Mcg), "exl3-glm-k45");
        assert_eq!(package_name_for("glm", &[4, 5], Exl3Codebook::Mul1), "exl3-glm-k45-mul1");
        let source = include_str!("exl3.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(!source.contains("fn package_name("));
        assert!(!source.contains("fn aot_layout_directory("));
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_EXL3_SNAPSHOT and CUDA memory for one TP4 layer"]
    fn compressed_layer_uploads_match_staged_bytes() -> Result<()> {
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let catalog = cuteafd_loader::read_expert_catalog(std::path::Path::new(&std::env::var("CUTEAFD_EXL3_SNAPSHOT")?))?;
        let rank = std::env::var("CUTEAFD_EXL3_TEST_RANK").unwrap_or_else(|_| "2".into()).parse()?;
        let layer = ExpertLayer::Backbone { layer: 0, rank };
        let planned = Exl3Weights::plan(&catalog, layer)?;
        let (free, _) = library.cuda_memory_info()?;
        ensure!(
            free > planned.resident_bytes + 256 * 1024 * 1024,
            "insufficient free GPU memory for bounded residency test: free={free}, payload={}", planned.resident_bytes
        );
        let owned = Exl3Weights::load(&library, &catalog, layer, planned.resident_bytes)?;
        assert_eq!(owned.budget.device_staging_bytes, 0);
        let mut staging = vec![0; owned.layout.staging_bytes()];
        let mut scratch = vec![0; owned.layout.scratch_bytes(&catalog)? * 64];
        let mut checked = 0;
        let per_expert = jobs_per_expert(&owned.layout);
        // Sample first/middle/last experts, all projections, all duplicated destinations.
        for expert in [0, owned.layout.experts / 2, owned.layout.experts - 1] {
            for index in expert * per_expert..(expert + 1) * per_expert {
                let size = owned
                    .layout
                    .read_into(&catalog, index, &mut staging, &mut scratch)?;
                for &(buffer, offset) in &owned.layout.loads[index].destinations {
                    let mut view = owned.buffers[buffer].buffer;
                    view.ptr = unsafe { view.ptr.cast::<u8>().add(offset).cast() };
                    view.bytes = size;
                    let mut actual = vec![0; size];
                    library.copy_d2h_quiescent(&mut actual, view)?;
                    ensure!(actual == staging[..size], "uploaded EXL3 bytes differ for {}", owned.layout.loads[index].tensor);
                    checked += 1;
                }
            }
        }
        for spec in &owned.layout.buffers {
            if spec.initial_words.is_empty() {
                continue;
            }
            let mut actual = vec![0; spec.bytes];
            library.copy_d2h_quiescent(&mut actual, owned.buffer(&spec.name)?)?;
            let expected: Vec<_> = spec
                .initial_words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            assert_eq!(actual, expected);
        }
        println!(
            "EXL3 GPU residency: rank={rank}, width={}, bytes={}, sampled_destinations={checked}, metadata=exact",
            owned.layout.intermediate, owned.budget.resident_bytes
        );
        Ok(())
    }
}

pub fn arena<'a>(device: crate::shared::memory::device::Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    layers: impl IntoIterator<Item = super::layer::ExpertLayer>) -> Result<crate::shared::memory::weight_arena::DeviceWeightArena<'a>> {
    super::weight_layout::arena(device, "exl3", regions(catalog, layers)?)
}

pub fn regions(catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    layers: impl IntoIterator<Item = super::layer::ExpertLayer>) -> Result<Vec<(String, usize)>> {
    layers.into_iter().map(|layer| {
        let layout = super::exl3::planned_residency(catalog, layer)?;
        Ok((super::weight_layout::name(layer, 0), layout.device_arena_layout()?.1))
    }).collect()
}
