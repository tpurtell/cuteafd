//! Shared V4.1 dense-trellis (EXL3) core loading, packed scratch binding, and
//! 8-slice `wo_a` execution helpers reused by backbone core, head, and MTP.
use crate::shared::dense_trellis::{CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::experts::rtx::dense::DenseLoad;
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::weight_arena::{weight_allocation, DeviceWeightArena};
use crate::shared::memory::{DeviceAllocation, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::dense_trellis::{DenseTrellisDispatch, DenseTrellisPolicy, TrellisDType};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps, V41PeerCopy};
use cuteafd_loader_deepseek::serving_capacity::v41_workspace;
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_io::formats::exl3_storage::exl3_module;
use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit, ProjectionScratchLayout};
use cuteafd_loader_placement::plan::{checkpoint::CheckpointTensor, Checkpoint};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

/// Number of independent `[1024, 4096]` EXL3 slices composing V4.1 `attn.wo_a`.
pub const WO_A_SLICES: usize = 8;
/// Input width per `attn.wo_a.slice.{g}` projection (8 head-groups x 512 = 4096).
pub const WO_A_SLICE_IN: usize = 4096;
/// Output width per `attn.wo_a.slice.{g}` projection (8 slices x 1024 = 8192).
pub const WO_A_SLICE_OUT: usize = 1024;
/// Input row byte stride across all 64 heads (`32768 * 2`).
pub const WO_A_FULL_IN_ROW_BYTES: usize = WO_A_SLICES * WO_A_SLICE_IN * 2;
/// Output row byte stride across all 8 concatenated slices (`8192 * 2`).
pub const WO_A_FULL_OUT_ROW_BYTES: usize = WO_A_SLICES * WO_A_SLICE_OUT * 2;
/// Per-slice contiguous input row width (`4096 * 2`).
pub const WO_A_SLICE_IN_ROW_BYTES: usize = WO_A_SLICE_IN * 2;
/// Per-slice contiguous output row width (`1024 * 2`).
pub const WO_A_SLICE_OUT_ROW_BYTES: usize = WO_A_SLICE_OUT * 2;

/// Default installed union manifest path matching the other CuteAFD families.
const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

/// Whether `catalog` stores dense projection `stem` as an EXL3 trellis module.
pub fn has_module(catalog: &OfficialV41Catalog, stem: &str) -> bool {
    catalog.tensor(&format!("{stem}.trellis")).is_ok()
}

/// Whether `catalog` stores grouped `attn.wo_a` as 8 independent EXL3 slices
/// (`{prefix}.slice.0..7`).
pub fn has_grouped_wo_a(catalog: &OfficialV41Catalog, prefix: &str) -> bool {
    has_module(catalog, &format!("{prefix}.slice.0"))
}

/// Whether `catalog` uses EXL3 dense trellis weights for any backbone core,
/// head, or MTP dense projection.
pub fn has_exl3_core(catalog: &OfficialV41Catalog) -> bool {
    has_module(catalog, "layers.0.attn.wq_a")
        || has_module(catalog, "head")
        || has_module(catalog, "mtp.0.main_proj")
}

/// Discover the `PROGRAMS.json` manifest beside `library` or via `CUTEAFD_PROGRAM_MANIFEST`.
pub fn manifest_path(library: &NativeLibrary) -> Result<PathBuf> {
    if let Some(explicit) = std::env::var_os("CUTEAFD_PROGRAM_MANIFEST").filter(|value| !value.is_empty()) {
        let path = PathBuf::from(explicit);
        ensure!(
            path.is_file(),
            "CUTEAFD_PROGRAM_MANIFEST does not point to a file: {}",
            path.display()
        );
        return Ok(path);
    }
    let loaded = library.loaded_path();
    let mut candidates = Vec::new();
    if let Some(dir) = loaded.parent() {
        candidates.push(dir.join("PROGRAMS.json"));
        if let Some(parent) = dir.parent() {
            candidates.push(parent.join("share/PROGRAMS.json"));
            if let Some(grandparent) = parent.parent() {
                candidates.push(grandparent.join("share/PROGRAMS.json"));
            }
        }
    }
    candidates.push(PathBuf::from(INSTALLED_MANIFEST));
    for candidate in &candidates {
        if candidate.is_file() {
            return Ok(candidate.clone());
        }
    }
    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    anyhow::bail!(
        "V4.1 EXL3 dense trellis requires PROGRAMS.json (set CUTEAFD_PROGRAM_MANIFEST; searched: {searched})"
    )
}

/// Open the host-side `Programs` table attached to `PROGRAMS.json`.
pub fn open_programs(library: &NativeLibrary) -> Result<Programs<'_>> {
    let path = manifest_path(library)?;
    open_programs_from(library, &path)
}

/// Open `Programs` from an explicit manifest path.
pub fn open_programs_from<'a>(library: &'a NativeLibrary, manifest: &Path) -> Result<Programs<'a>> {
    library
        .programs()?
        .with_manifest(manifest)
        .with_context(|| format!("loading V4.1 dense-trellis program manifest {}", manifest.display()))
}

/// Open `Programs` only when `catalog` actually contains EXL3 dense modules.
pub fn open_programs_if_exl3<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
) -> Result<Option<Programs<'a>>> {
    if !has_exl3_core(catalog) {
        return Ok(None);
    }
    Ok(Some(open_programs(library)?))
}

/// Inspect the EXL3 module header metadata for `stem` inside `catalog`.
pub fn projection_from_catalog(
    catalog: &OfficialV41Catalog,
    stem: &str,
    split: CoreSplit,
) -> Result<CoreProjection> {
    let mut members = BTreeMap::new();
    for suffix in ["trellis", "suh", "svh", "mul1", "mcg", "fitq", "fitq_srow"] {
        let name = format!("{stem}.{suffix}");
        if let Ok(tensor) = catalog.tensor(&name) {
            members.insert(suffix, &tensor.metadata);
        }
    }
    let suffixes: Vec<&str> = members.keys().copied().collect();
    let module = exl3_module(stem, &suffixes, |suffix| members.get(suffix).copied())
        .with_context(|| format!("{stem}: inspecting V4.1 EXL3 dense module"))?;
    let rotation = module.rotation();
    ensure!(
        rotation[1] == 128,
        "{stem}: unsupported output Hadamard rotation width {}",
        rotation[1]
    );
    let source_bytes = members
        .values()
        .try_fold(0u64, |total, meta| total.checked_add(meta.byte_length))
        .context("EXL3 source byte count overflow")?;
    Ok(CoreProjection {
        stem: stem.to_owned(),
        shape: [module.output_features, module.input_features],
        stored_outputs: module.output_features,
        bits: module.bits,
        codebook: module.codebook,
        rotation: rotation[0],
        split,
        source_bytes,
    })
}

/// Compute the shared [`CoreWeightLayout`] for a V4.1 dense EXL3 module.
///
/// Follows the canonical `dense_trellis` side convention:
/// - `ranks == 1`: ALWAYS `TrellisSide::Output` (`side = 1`), even for `shared_experts.w2`.
/// - `ranks == 2` and `split == CoreSplit::Input`: `TrellisSide::Input` (`side = 2`).
/// - Otherwise: `TrellisSide::Output` (`side = 1`).
pub fn layout_from_catalog(
    catalog: &OfficialV41Catalog,
    stem: &str,
    split: CoreSplit,
    rank: usize,
    ranks: usize,
) -> Result<CoreWeightLayout> {
    let projection = projection_from_catalog(catalog, stem, split)?;
    let side = side_for_split(split, ranks);
    CoreWeightLayout::new(&projection, side, rank, ranks)
}

/// Canonical `TrellisSide` for a given `CoreSplit` and TP rank count.
pub fn side_for_split(split: CoreSplit, ranks: usize) -> TrellisSide {
    if split == CoreSplit::Input && ranks > 1 {
        TrellisSide::Input
    } else {
        TrellisSide::Output
    }
}

/// Device bytes occupied by packed `trellis + suh + svh` for `stem` at `(rank, ranks)`.
pub fn module_bytes_from_catalog(
    catalog: &OfficialV41Catalog,
    stem: &str,
    split: CoreSplit,
    rank: usize,
    ranks: usize,
) -> Result<usize> {
    Ok(layout_from_catalog(catalog, stem, split, rank, ranks)?.bytes)
}

/// Total device bytes across all 8 `attn.wo_a.slice.{0..7}` EXL3 modules.
pub fn grouped_wo_a_bytes(catalog: &OfficialV41Catalog, prefix: &str) -> Result<usize> {
    let mut total = 0usize;
    for slice in 0..WO_A_SLICES {
        let stem = format!("{prefix}.slice.{slice}");
        let layout = layout_from_catalog(catalog, &stem, CoreSplit::Whole, 0, 1)?;
        ensure!(
            layout.shape == [WO_A_SLICE_OUT, WO_A_SLICE_IN],
            "{stem}: expected [{WO_A_SLICE_OUT}, {WO_A_SLICE_IN}] EXL3 wo_a slice, got {:?}",
            layout.shape
        );
        total = total
            .checked_add(layout.bytes)
            .context("EXL3 grouped wo_a weight bytes overflow")?;
    }
    Ok(total)
}

/// Construct a minimal sorted `Checkpoint` view covering only `stem`'s EXL3 members
/// in O(1) without re-reading any shard headers from disk.
fn module_checkpoint(catalog: &OfficialV41Catalog, layout: &CoreWeightLayout) -> Result<Checkpoint> {
    let mut suffixes = vec!["trellis", "suh", "svh", layout.codebook.marker()];
    if layout.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq {
        suffixes.push("fitq_srow");
    }
    let mut weight_map = BTreeMap::new();
    let mut tensors = Vec::with_capacity(suffixes.len());
    for suffix in suffixes {
        let name = format!("{}.{suffix}", layout.stem);
        let entry = catalog.tensor(&name)?;
        weight_map.insert(name, entry.shard.clone());
        tensors.push(CheckpointTensor {
            shard: entry.shard.clone(),
            meta: entry.metadata.clone(),
        });
    }
    tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    Ok(Checkpoint {
        view: None,
        snapshot: catalog.snapshot().to_path_buf(),
        config: serde_json::Value::Null,
        quantize_config: None,
        weight_map,
        tensors,
        missing_shards: Vec::new(),
        shard_bytes: 0,
    })
}

/// Reusable per-loader mount + CUDA stream session so multi-module EXL3 loads
/// (8-slice `wo_a`, attention projections, shared experts, and MTP stages) share
/// one `DenseLoad::mount` and one stream instead of creating one per module.
pub struct ModuleLoader<'a> {
    device: Device<'a>,
    dense: DenseLoad<'a>,
    stream: *mut c_void,
}

impl<'a> ModuleLoader<'a> {
    pub fn new(device: Device<'a>) -> Result<Self> {
        let stream = device.run(|| device.library.cuda_stream_create())?;
        Ok(Self {
            device,
            dense: DenseLoad::mount(device.library),
            stream,
        })
    }

    fn drain_stream(&self) -> Result<()> {
        if self.stream.is_null() {
            return Ok(());
        }
        self.device
            .run(|| unsafe { self.device.library.cuda_stream_synchronize(self.stream) })
    }

    /// Enqueue one V4.1 EXL3 dense module load onto this loader's shared stream.
    ///
    /// Supports both mount and coordinator-push recording transparently. On error,
    /// drains the shared stream BEFORE returning so any previously loaded weights
    /// in the caller unwind only after all queued device copies have completed.
    /// Call [`Self::finish`] once all modules on this loader have been enqueued.
    pub fn load_module_in(
        &self,
        catalog: &OfficialV41Catalog,
        stem: &str,
        split: CoreSplit,
        rank: usize,
        ranks: usize,
        arena: Option<&DeviceWeightArena<'a>>,
        tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    ) -> Result<CoreWeights<'a>> {
        let result = (|| {
            let layout = layout_from_catalog(catalog, stem, split, rank, ranks)?;
            let checkpoint = module_checkpoint(catalog, &layout)?;
            self.device.run(|| {
                layout.load_recorded_with(self.device, &checkpoint, &self.dense, self.stream, |name, bytes| {
                    weight_allocation(self.device, arena, name, bytes, tag)
                })
            })
        })();
        if result.is_err() {
            let _ = self.drain_stream();
        }
        result
    }

    /// Enqueue all 8 `attn.wo_a.slice.{0..7}` EXL3 modules in exact output-concatenation
    /// order on this loader's shared stream. On error, drains the shared stream before
    /// any earlier slice allocation drops.
    pub fn load_grouped_wo_a_in(
        &self,
        catalog: &OfficialV41Catalog,
        prefix: &str,
        arena: Option<&DeviceWeightArena<'a>>,
        tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    ) -> Result<[CoreWeights<'a>; WO_A_SLICES]> {
        let mut slices = Vec::with_capacity(WO_A_SLICES);
        for slice in 0..WO_A_SLICES {
            let stem = format!("{prefix}.slice.{slice}");
            let weights = self.load_module_in(catalog, &stem, CoreSplit::Whole, 0, 1, arena, tag)?;
            if weights.shape != [WO_A_SLICE_OUT, WO_A_SLICE_IN] || weights.side != TrellisSide::Output {
                let _ = self.drain_stream();
                anyhow::bail!(
                    "{stem}: unexpected wo_a EXL3 slice shape {:?} or side {:?}",
                    weights.shape,
                    weights.side
                );
            }
            slices.push(weights);
        }
        slices
            .try_into()
            .ok()
            .context("expected eight EXL3 wo_a slices")
    }

    /// Drain and destroy the shared CUDA stream, returning any synchronization error.
    pub fn finish(mut self) -> Result<()> {
        let stream = std::mem::replace(&mut self.stream, std::ptr::null_mut());
        if stream.is_null() {
            return Ok(());
        }
        self.device.run(|| unsafe {
            let sync = self.device.library.cuda_stream_synchronize(stream);
            let destroy = self.device.library.cuda_stream_destroy(stream);
            sync.and(destroy)
        })
    }
}

impl Drop for ModuleLoader<'_> {
    fn drop(&mut self) {
        let stream = std::mem::replace(&mut self.stream, std::ptr::null_mut());
        if !stream.is_null() {
            let _ = self.device.run(|| unsafe {
                let sync = self.device.library.cuda_stream_synchronize(stream);
                let destroy = self.device.library.cuda_stream_destroy(stream);
                sync.and(destroy)
            });
        }
    }
}

/// Load one V4.1 EXL3 dense module into `arena` (or standalone tagged allocation)
/// through the shared [`CoreWeightLayout::load_recorded_with`] recipe.
///
/// Supports both mount and coordinator-push recording transparently.
pub fn load_module_in<'a>(
    device: Device<'a>,
    catalog: &OfficialV41Catalog,
    stem: &str,
    split: CoreSplit,
    rank: usize,
    ranks: usize,
    arena: Option<&DeviceWeightArena<'a>>,
    tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
) -> Result<CoreWeights<'a>> {
    let loader = ModuleLoader::new(device)?;
    let loaded = loader.load_module_in(catalog, stem, split, rank, ranks, arena, tag);
    let drained = loader.finish();
    drained.and(loaded)
}

/// Load all 8 `attn.wo_a.slice.{0..7}` EXL3 modules in exact output-concatenation order
/// over a single shared [`ModuleLoader`].
pub fn load_grouped_wo_a_in<'a>(
    device: Device<'a>,
    catalog: &OfficialV41Catalog,
    prefix: &str,
    arena: Option<&DeviceWeightArena<'a>>,
    tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
) -> Result<[CoreWeights<'a>; WO_A_SLICES]> {
    let loader = ModuleLoader::new(device)?;
    let loaded = loader.load_grouped_wo_a_in(catalog, prefix, arena, tag);
    let drained = loader.finish();
    drained.and(loaded)
}

/// Load an exact-row [`Projection`] matching `weights` on `device` for up to `rows` live rows.
///
/// V4.1 runs exact-row dense projections inside bucketed decode graphs (matching native FP8),
/// so this uses [`DenseTrellisDispatch::load_base_only`] without probing optional `*_live` twins.
pub fn load_projection<'a>(
    device: Device<'a>,
    programs: &'a Programs<'a>,
    weights: &CoreWeights<'_>,
    rows: usize,
    output_dtype: TrellisDType,
) -> Result<Projection<'a>> {
    let side = match weights.side {
        TrellisSide::Output => 1,
        TrellisSide::Input => 2,
    };
    let book = weights.codebook.native_name(weights.bits);
    device.run(|| {
        let policy = DenseTrellisPolicy::from_package_rotated(
            programs,
            weights.shape[1],
            weights.shape[0],
            side,
            weights.width(),
            book,
            weights.rotation,
        )?;
        Ok(Projection {
            program: DenseTrellisDispatch::load_base_only(programs, policy, rows, output_dtype)?,
        })
    })
}

/// Physical `cudaMalloc` byte extent for a standalone 64 KiB-aligned [`Projection`] scratch
/// at `rows` live rows (`packed_rotated_first_bytes() + 65_536`).
pub fn packed_scratch_bytes(projection: &Projection<'_>, rows: usize) -> Result<usize> {
    let layout = ProjectionLayout::new(&projection.program, rows)?;
    let scratch_layout = ProjectionScratchLayout {
        extents: layout.extents,
        rows: layout.rows,
    };
    scratch_layout.packed_aligned_64k_bytes()
}

/// Interior view byte extent for a rotated-first [`Projection`] scratch bound inside an
/// already 64 KiB-aligned `v41_workspace` arena (`packed_rotated_first_bytes()`).
pub fn arena_packed_scratch_bytes(projection: &Projection<'_>, rows: usize) -> Result<usize> {
    let layout = ProjectionLayout::new(&projection.program, rows)?;
    let scratch_layout = ProjectionScratchLayout {
        extents: layout.extents,
        rows: layout.rows,
    };
    scratch_layout.packed_rotated_first_bytes()
}

/// Compute the exact standalone 64 KiB-aligned packed scratch byte extent from offline header
/// metadata alone (matching [`packed_scratch_bytes`] without requiring loaded GPU programs).
#[cfg(test)]
pub(crate) fn scratch_bytes_for_layout(layout: &CoreWeightLayout, rows: usize) -> Result<usize> {
    let side = match layout.side {
        TrellisSide::Output => 1,
        TrellisSide::Input => 2,
    };
    let fused = ProjectionScratchLayout::has_fused_k8_route(
        layout.shape[1],
        layout.shape[0],
        side,
        layout.width(),
    );
    ProjectionScratchLayout::for_exact_core(
        layout.shape[1],
        layout.shape[0],
        rows,
        fused,
        layout.codebook.native_name(layout.bits),
        layout.width(),
    )?
    .packed_aligned_64k_bytes()
}

/// Compute the exact standalone 64 KiB-aligned packed scratch byte extent for `weights` at `rows`
/// using `programs` without allocating GPU scratch.
pub fn scratch_bytes_for_weights(
    device: Device<'_>,
    programs: &Programs<'_>,
    weights: &CoreWeights<'_>,
    rows: usize,
    output_dtype: TrellisDType,
) -> Result<usize> {
    let projection = load_projection(device, programs, weights, rows, output_dtype)?;
    packed_scratch_bytes(&projection, rows)
}

/// Compute the interior packed scratch byte extent for `weights` at `rows` when bound inside an
/// already 64 KiB-aligned `v41_workspace` arena.
pub fn arena_scratch_bytes_for_weights(
    device: Device<'_>,
    programs: &Programs<'_>,
    weights: &CoreWeights<'_>,
    rows: usize,
    output_dtype: TrellisDType,
) -> Result<usize> {
    let projection = load_projection(device, programs, weights, rows, output_dtype)?;
    arena_packed_scratch_bytes(&projection, rows)
}

/// Allocate a single standalone 64 KiB-aligned [`ProjectionScratch`] (`rotated.ptr % 65_536 == 0`)
/// for `projection` at `rows` live rows.
#[track_caller]
pub fn allocate_packed_scratch<'a>(
    device: Device<'a>,
    projection: &Projection<'_>,
    rows: usize,
    tag: Tag,
) -> Result<ProjectionScratch<'a>> {
    ProjectionLayout::new(&projection.program, rows)?.allocate_packed_aligned_64k(device, tag)
}

/// Bind a rotated-first [`ProjectionScratch`] directly onto a 64 KiB-aligned caller-owned
/// `backing` allocation (for example a `"scratch"` view carved out of a `v41_workspace` arena),
/// delegating directly to [`ProjectionLayout::bind_packed_aligned_64k`] with zero extra device
/// allocations.
pub fn bind_packed_scratch<'a>(
    device: Device<'a>,
    layout: &ProjectionLayout,
    backing: Allocation<'a>,
) -> Result<ProjectionScratch<'a>> {
    layout.bind_packed_aligned_64k(device, backing)
}

/// Record `trellis`, `suh`, and `svh` into `inventory` under `{stem}.{trellis,suh,svh}`.
pub fn weights_inventory(
    weights: &CoreWeights<'_>,
    stem: &str,
    inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
) -> Result<()> {
    weights.payload.inventory(inventory, &format!("{stem}.trellis"))?;
    weights.suh.inventory(inventory, &format!("{stem}.suh"))?;
    weights.svh.inventory(inventory, &format!("{stem}.svh"))
}

/// Resident weight buffers in decode read order for L2 prefetch.
pub fn weights_decode_reads(weights: &CoreWeights<'_>) -> [CuteafdDeviceBuffer; 3] {
    [weights.payload.buffer, weights.suh.buffer, weights.svh.buffer]
}

/// Total device bytes held by one [`CoreWeights`] owner (`trellis + suh + svh`).
pub fn weights_bytes(weights: &CoreWeights<'_>) -> usize {
    weights.payload.buffer.bytes + weights.suh.buffer.bytes + weights.svh.buffer.bytes
}

/// Verify two [`CoreWeights`] share the exact same geometry, side, width, codebook,
/// rotation, and device (required before rebinding a cached projection wave).
pub fn ensure_compatible_weights(a: &CoreWeights<'_>, b: &CoreWeights<'_>, label: &str) -> Result<()> {
    ensure!(
        a.shape == b.shape
            && a.side == b.side
            && a.bits == b.bits
            && a.codebook == b.codebook
            && a.rotation == b.rotation
            && a.payload.buffer.device_id == b.payload.buffer.device_id,
        "{label}: rebound EXL3 trellis weights differ in geometry, width, codebook, rotation, or device"
    );
    Ok(())
}

/// Byte offset and remaining extent for slice `slice_idx` (`0..8`) of a pitched row plane.
pub fn wo_a_slice_view(
    buffer: CuteafdDeviceBuffer,
    slice_idx: usize,
    slice_width: usize,
) -> Result<CuteafdDeviceBuffer> {
    ensure!(slice_idx < WO_A_SLICES, "wo_a slice index {slice_idx} out of range");
    let offset = slice_idx
        .checked_mul(slice_width)
        .context("wo_a slice offset overflow")?;
    ensure!(
        offset < buffer.bytes,
        "wo_a slice {slice_idx} offset {offset} exceeds buffer bytes {}",
        buffer.bytes
    );
    Ok(CuteafdDeviceBuffer {
        ptr: buffer.ptr.wrapping_byte_add(offset),
        bytes: buffer.bytes - offset,
        ..buffer
    })
}

/// Where the eight slices of one `attn.wo_a` lie, for programs that run them together: I64 `[8]` device tables of their
/// payloads, `suh` and `svh`. Written once, before any launch or capture; the weights must not move afterwards.
pub struct WoATables<'a> { tables: DeviceAllocation<'a> }

impl<'a> WoATables<'a> {
    const TABLE_BYTES: usize = WO_A_SLICES * 8;
    pub const BYTES: usize = 3 * Self::TABLE_BYTES;

    pub fn new(device: Device<'a>, slices: &[CoreWeights<'_>; WO_A_SLICES], tag: Tag) -> Result<Self> {
        ensure!(slices.iter().all(|slice| slice.payload.buffer.device_id == device.id), "wo_a slices lie on another GPU");
        let tables = DeviceAllocation::new(device.library, Self::BYTES, tag)?;
        device.run(|| device.library.copy_h2d(tables.buffer, &Self::contents(
            slices.each_ref().map(|slice| [&slice.payload, &slice.suh, &slice.svh].map(|plane| plane.buffer.ptr as u64)))))?;
        Ok(Self { tables })
    }
    /// Table by table, slice by slice.
    fn contents(slices: [[u64; 3]; WO_A_SLICES]) -> Vec<u8> {
        (0..3).flat_map(|plane| slices.map(|slice| slice[plane])).flat_map(u64::to_le_bytes).collect()
    }
    fn table(&self, plane: usize) -> Result<CuteafdDeviceBuffer> {
        crate::shared::prefix::view(self.tables.buffer, plane * Self::TABLE_BYTES, Self::TABLE_BYTES)
    }
    pub fn payloads(&self) -> Result<CuteafdDeviceBuffer> { self.table(0) }
    pub fn suh(&self) -> Result<CuteafdDeviceBuffer> { self.table(1) }
    pub fn svh(&self) -> Result<CuteafdDeviceBuffer> { self.table(2) }
}

/// The eight EXL3 slices of `attn.wo_a` at work: their program and the device memory it runs on, for units of up to
/// a fixed number of rows. The backbone's output storage and every drafter stage own one.
pub struct GroupedWoA<'a> {
    projection: Projection<'a>,
    scratch: ProjectionScratch<'a>,
    row_copy: V41PeerCopy<'a>,
    /// The rows after the inverse RoPE (BF16 `[rows, 32768]`).
    rotated: DeviceAllocation<'a>,
    /// One slice's gathered input and its output.
    slice_in: DeviceAllocation<'a>,
    slice_out: DeviceAllocation<'a>,
}

impl<'a> GroupedWoA<'a> {
    /// Device bytes of [`Self::new`], without allocating them.
    pub fn device_bytes(device: Device<'_>, programs: &Programs<'_>, slices: &[CoreWeights<'_>; WO_A_SLICES],
        rows: usize) -> Result<usize> {
        v41_workspace::grouped_wo_a_planes(rows).into_iter().try_fold(
            scratch_bytes_for_weights(device, programs, &slices[0], rows, TrellisDType::Bf16)?,
            |sum, plane| Ok(sum + plane.allocated()?))
    }

    pub fn new(device: Device<'a>, programs: &'a Programs<'a>, slices: &[CoreWeights<'_>; WO_A_SLICES], rows: usize,
        tag: Tag) -> Result<Self> {
        let projection = load_projection(device, programs, &slices[0], rows, TrellisDType::Bf16)?;
        let scratch = allocate_packed_scratch(device, &projection, rows, tag)?;
        let plane = |plane: v41_workspace::WoABuffer| if plane.aligned_64k {
            DeviceAllocation::aligned_64k(device.library, plane.bytes, tag)
        } else {
            DeviceAllocation::new(device.library, plane.bytes, tag)
        };
        let [rotated, slice_in, slice_out] = v41_workspace::grouped_wo_a_planes(rows);
        Ok(Self {
            projection,
            scratch,
            row_copy: device.library.v41_peer_copy()?,
            rotated: plane(rotated)?,
            slice_in: plane(slice_in)?,
            slice_out: plane(slice_out)?,
        })
    }

    /// Inverse RoPE of `input` (`[rows, 32768]`), then the eight `[1024, 4096]` slices, concatenated into `output`
    /// (`[rows, 8192]`). Graph-safe: no host synchronization, and `input` stays as it is, so a replay over it
    /// repeats the result.
    ///
    /// # Safety
    /// All buffers live on the stream's device and stay live through its completion and every captured graph's
    /// replay. `output` aliases neither `input` nor this owner's memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(
        &self,
        norm: &V41AttentionOps<'_>,
        slices: &[CoreWeights<'_>; WO_A_SLICES],
        input: CuteafdDeviceBuffer,
        frequencies: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let rows_usize = rows as usize;
        ensure!(
            rows_usize > 0 && rows_usize <= self.scratch.rows,
            "EXL3 grouped wo_a live rows {rows} outside scratch capacity {}",
            self.scratch.rows
        );
        ensure!(
            input.bytes >= rows_usize * WO_A_FULL_IN_ROW_BYTES && output.bytes >= rows_usize * WO_A_FULL_OUT_ROW_BYTES,
            "EXL3 grouped wo_a input or output too small for {rows} rows"
        );
        let (rotated, slice_in, slice_out) = (self.rotated.buffer, self.slice_in.buffer, self.slice_out.buffer);
        unsafe {
            norm.rope(input, frequencies, rotated, rows, 64, true, stream)?;
        }
        for (g, weights) in slices.iter().enumerate() {
            let src = wo_a_slice_view(rotated, g, WO_A_SLICE_IN_ROW_BYTES)?;
            let dst = wo_a_slice_view(output, g, WO_A_SLICE_OUT_ROW_BYTES)?;
            unsafe {
                self.row_copy.launch_rows(slice_in, src, WO_A_SLICE_IN_ROW_BYTES, rows_usize,
                    WO_A_SLICE_IN_ROW_BYTES, WO_A_FULL_IN_ROW_BYTES, stream)?;
            }
            self.projection.local(rows_usize, slice_in, weights, &self.scratch, slice_out, stream)?;
            unsafe {
                self.row_copy.launch_rows(dst, slice_out, WO_A_SLICE_OUT_ROW_BYTES, rows_usize,
                    WO_A_FULL_OUT_ROW_BYTES, WO_A_SLICE_OUT_ROW_BYTES, stream)?;
            }
        }
        Ok(())
    }
}

/// Exact EXL3 dense weight bundle for V4.1 dSpark MTP stages `0..3` (`K4` on MIN,
/// `K3` on MAX), keeping all MTP dense trellis matrices inside the draft weight arena
/// so `dspark.rs` can attach it with a single field once WS5a lands.
pub struct DsparkDenseTrellisWeights<'a> {
    pub programs: &'a Programs<'a>,
    pub main_proj: CoreWeights<'a>,
    pub stages: [DsparkStageTrellisWeights<'a>; 3],
}

/// One MTP stage's dense EXL3 projections.
pub struct DsparkStageTrellisWeights<'a> {
    pub wq_a: CoreWeights<'a>,
    pub wq_b: CoreWeights<'a>,
    pub wkv: CoreWeights<'a>,
    pub wo_a: [CoreWeights<'a>; WO_A_SLICES],
    pub wo_b: CoreWeights<'a>,
    pub shared: [CoreWeights<'a>; 3],
}

impl<'a> DsparkDenseTrellisWeights<'a> {
    /// Whether `catalog` stores the MTP drafter's dense matrices in EXL3 format.
    pub fn is_exl3(catalog: &OfficialV41Catalog) -> bool {
        has_module(catalog, "mtp.0.main_proj")
    }

    /// Total device bytes across all MTP dense EXL3 weights (`main_proj`, 3 stages of
    /// `wq_a`/`wq_b`/`wkv`/`wo_a.slice.0..7`/`wo_b`/`shared_experts.{w1,w3,w2}`).
    pub fn device_bytes(catalog: &OfficialV41Catalog) -> Result<usize> {
        let mut total = module_bytes_from_catalog(catalog, "mtp.0.main_proj", CoreSplit::Whole, 0, 1)?;
        for stage in 0..3 {
            for stem in [
                format!("mtp.{stage}.attn.wq_a"),
                format!("mtp.{stage}.attn.wq_b"),
                format!("mtp.{stage}.attn.wkv"),
                format!("mtp.{stage}.attn.wo_b"),
                format!("mtp.{stage}.ffn.shared_experts.w1"),
                format!("mtp.{stage}.ffn.shared_experts.w3"),
                format!("mtp.{stage}.ffn.shared_experts.w2"),
            ] {
                total = total
                    .checked_add(module_bytes_from_catalog(catalog, &stem, CoreSplit::Whole, 0, 1)?)
                    .context("dSpark EXL3 dense weight bytes overflow")?;
            }
            total = total
                .checked_add(grouped_wo_a_bytes(catalog, &format!("mtp.{stage}.attn.wo_a"))?)
                .context("dSpark EXL3 wo_a weight bytes overflow")?;
        }
        Ok(total)
    }

    /// Load all MTP `0..3` dense EXL3 weights into `arena` on `device` over one shared [`ModuleLoader`].
    pub fn load_in(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        catalog: &OfficialV41Catalog,
        arena: Option<&DeviceWeightArena<'a>>,
    ) -> Result<Self> {
        let tag = ArenaTag::weights("v41/dspark");
        let loader = ModuleLoader::new(device)?;
        let main_proj = loader.load_module_in(catalog, "mtp.0.main_proj", CoreSplit::Whole, 0, 1, arena, tag)?;
        let mut stages = Vec::with_capacity(3);
        for stage in 0..3 {
            let wq_a = loader.load_module_in(catalog, &format!("mtp.{stage}.attn.wq_a"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let wq_b = loader.load_module_in(catalog, &format!("mtp.{stage}.attn.wq_b"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let wkv = loader.load_module_in(catalog, &format!("mtp.{stage}.attn.wkv"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let wo_a = loader.load_grouped_wo_a_in(catalog, &format!("mtp.{stage}.attn.wo_a"), arena, tag)?;
            let wo_b = loader.load_module_in(catalog, &format!("mtp.{stage}.attn.wo_b"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let w1 = loader.load_module_in(catalog, &format!("mtp.{stage}.ffn.shared_experts.w1"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let w3 = loader.load_module_in(catalog, &format!("mtp.{stage}.ffn.shared_experts.w3"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let w2 = loader.load_module_in(catalog, &format!("mtp.{stage}.ffn.shared_experts.w2"), CoreSplit::Whole, 0, 1, arena, tag)?;
            stages.push(DsparkStageTrellisWeights {
                wq_a,
                wq_b,
                wkv,
                wo_a,
                wo_b,
                shared: [w1, w3, w2],
            });
        }
        // Drain and destroy the shared stream BEFORE validating shapes so any error
        // unwinds only after all queued device copies have completed.
        loader.finish()?;
        ensure!(main_proj.shape == [5120, 15360], "mtp.0.main_proj EXL3 shape differs: {:?}", main_proj.shape);
        for (stage, s) in stages.iter().enumerate() {
            ensure!(
                s.wq_a.shape == [1280, 5120]
                    && s.wq_b.shape == [32768, 1280]
                    && s.wkv.shape == [512, 5120]
                    && s.wo_b.shape == [5120, 8192]
                    && s.shared[0].shape == [2304, 5120]
                    && s.shared[1].shape == [2304, 5120]
                    && s.shared[2].shape == [5120, 2304],
                "mtp.{stage} EXL3 dense shape differs"
            );
        }
        Ok(Self {
            programs,
            main_proj,
            stages: stages.try_into().ok().context("expected three MTP stages")?,
        })
    }

    /// Borrow the resident EXL3 weights for any `dspark::ProjectionKind`.
    pub fn projection(&self, kind: super::v41_experts::dspark::ProjectionKind) -> Result<&CoreWeights<'a>> {
        use super::v41_experts::dspark::ProjectionKind;
        match kind {
            ProjectionKind::Main => Ok(&self.main_proj),
            ProjectionKind::QueryA(s) => Ok(&self.stage(s)?.wq_a),
            ProjectionKind::QueryB(s) => Ok(&self.stage(s)?.wq_b),
            ProjectionKind::Kv(s) => Ok(&self.stage(s)?.wkv),
            ProjectionKind::OutputB(s) => Ok(&self.stage(s)?.wo_b),
        }
    }

    pub fn stage(&self, stage: usize) -> Result<&DsparkStageTrellisWeights<'a>> {
        self.stages.get(stage).context("invalid dSpark EXL3 stage")
    }

    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        weights_inventory(&self.main_proj, "mtp.0.main_proj", inventory)?;
        for (stage, s) in self.stages.iter().enumerate() {
            weights_inventory(&s.wq_a, &format!("mtp.{stage}.attn.wq_a"), inventory)?;
            weights_inventory(&s.wq_b, &format!("mtp.{stage}.attn.wq_b"), inventory)?;
            weights_inventory(&s.wkv, &format!("mtp.{stage}.attn.wkv"), inventory)?;
            for (g, slice) in s.wo_a.iter().enumerate() {
                weights_inventory(slice, &format!("mtp.{stage}.attn.wo_a.slice.{g}"), inventory)?;
            }
            weights_inventory(&s.wo_b, &format!("mtp.{stage}.attn.wo_b"), inventory)?;
            for (name, w) in ["w1", "w3", "w2"].into_iter().zip(&s.shared) {
                weights_inventory(w, &format!("mtp.{stage}.ffn.shared_experts.{name}"), inventory)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;

    #[test]
    fn side_for_split_keeps_tp1_output_and_tp2_input_for_w2() {
        assert_eq!(side_for_split(CoreSplit::Whole, 1), TrellisSide::Output);
        assert_eq!(side_for_split(CoreSplit::Output, 1), TrellisSide::Output);
        assert_eq!(side_for_split(CoreSplit::Input, 1), TrellisSide::Output);
        assert_eq!(side_for_split(CoreSplit::Output, 2), TrellisSide::Output);
        assert_eq!(side_for_split(CoreSplit::Input, 2), TrellisSide::Input);
    }

    #[test]
    fn wo_a_8_slice_geometry_and_bounds_cover_every_group_at_full_capacity() -> Result<()> {
        assert_eq!(WO_A_SLICES, 8);
        assert_eq!(WO_A_SLICE_IN * WO_A_SLICES, 32768);
        assert_eq!(WO_A_SLICE_OUT * WO_A_SLICES, 8192);
        assert_eq!(WO_A_FULL_IN_ROW_BYTES, 65536);
        assert_eq!(WO_A_FULL_OUT_ROW_BYTES, 16384);
        assert_eq!(WO_A_SLICE_IN_ROW_BYTES, 8192);
        assert_eq!(WO_A_SLICE_OUT_ROW_BYTES, 2048);
        // The tables hold all payloads first, then every `suh`, then every `svh`, in slice order.
        let tables = WoATables::contents(std::array::from_fn(|slice| [0, 1, 2].map(|plane| 100 * plane + slice as u64)));
        assert_eq!(tables.len(), WoATables::BYTES);
        assert_eq!(tables.chunks(8).map(|entry| u64::from_le_bytes(entry.try_into().unwrap())).collect::<Vec<_>>(),
            [0, 100, 200].into_iter().flat_map(|first| first..first + 8).collect::<Vec<_>>());
        assert_eq!(v41_workspace::grouped_wo_a_planes(1).map(|plane| (plane.bytes, plane.aligned_64k)),
            [(WO_A_FULL_IN_ROW_BYTES, false), (WO_A_SLICE_IN_ROW_BYTES, true), (WO_A_SLICE_OUT_ROW_BYTES, false)]);

        for unit in [1usize, 16, 64, 256, 2048] {
            let rope_rotated = CuteafdDeviceBuffer {
                ptr: 0x10000usize as *mut c_void,
                bytes: unit * WO_A_FULL_IN_ROW_BYTES,
                device_id: 0,
                flags: 0,
            };
            let grouped_out = CuteafdDeviceBuffer {
                ptr: 0x1000_0000usize as *mut c_void,
                bytes: unit * WO_A_FULL_OUT_ROW_BYTES,
                device_id: 0,
                flags: 0,
            };
            for g in 0..WO_A_SLICES {
                let src = wo_a_slice_view(rope_rotated, g, WO_A_SLICE_IN_ROW_BYTES)?;
                let dst = wo_a_slice_view(grouped_out, g, WO_A_SLICE_OUT_ROW_BYTES)?;
                assert_eq!(src.ptr as usize - rope_rotated.ptr as usize, g * WO_A_SLICE_IN_ROW_BYTES);
                assert_eq!(dst.ptr as usize - grouped_out.ptr as usize, g * WO_A_SLICE_OUT_ROW_BYTES);
                // Matches `V41PeerCopy::launch_rows` exact extent check for every row count 1..=unit:
                // `(rows - 1) * pitch + width <= buffer.bytes`.
                let need_src = (unit - 1) * WO_A_FULL_IN_ROW_BYTES + WO_A_SLICE_IN_ROW_BYTES;
                let need_dst = (unit - 1) * WO_A_FULL_OUT_ROW_BYTES + WO_A_SLICE_OUT_ROW_BYTES;
                assert!(need_src <= src.bytes, "unit={unit} g={g}: src {need_src} > {}", src.bytes);
                assert!(need_dst <= dst.bytes, "unit={unit} g={g}: dst {need_dst} > {}", dst.bytes);
                if g == WO_A_SLICES - 1 {
                    assert_eq!(need_src, src.bytes);
                    assert_eq!(need_dst, dst.bytes);
                }
            }
            assert!(wo_a_slice_view(rope_rotated, WO_A_SLICES, WO_A_SLICE_IN_ROW_BYTES).is_err());
        }
        Ok(())
    }

    #[test]
    fn bind_packed_scratch_matches_allocate_packed_and_initializes_pointer_table() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 256 << 20)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        for (k, n, rows) in [(5120usize, 512usize, 16usize), (15360, 5120, 32), (4096, 1024, 64)] {
            let shared = ProjectionScratchLayout::new(k, n, rows)?;
            let layout = ProjectionLayout {
                extents: shared.extents.clone(),
                rows: shared.rows,
            };
            let packed_bytes = shared.packed_rotated_first_bytes()?;
            let ws_layout = cuteafd_loader_deepseek::serving_capacity::v41_workspace::projection(
                rows,
                k,
                n,
                packed_bytes,
                true,
            )?;
            let arena = crate::shared::memory::weight_arena::workspace_arena(
                &library,
                ws_layout,
                ArenaTag::workspace("v41/test-trellis-scratch"),
            )?;
            let scratch_view = arena.view("scratch", packed_bytes)?;
            let expected_base = scratch_view.buffer.ptr as usize;
            assert_eq!(expected_base % cuteafd_core::aligned_device::DEVICE_ALIGN_64K, 0);
            let scratch = bind_packed_scratch(device, &layout, scratch_view)?;
            assert_eq!(scratch._owners.len(), 1);
            assert_eq!(scratch.rows, rows);
            assert_eq!(scratch._owners["projection arena"].buffer.ptr as usize, expected_base);
            assert_eq!(scratch.buffers["rotated"].ptr as usize, expected_base);
            assert_eq!(scratch.buffers["rotated"].ptr as usize % cuteafd_core::aligned_device::DEVICE_ALIGN_64K, 0);

            let mut table_bytes = vec![0u8; 8];
            device.run(|| library.copy_d2h_quiescent(&mut table_bytes, scratch.buffers["table"]))?;
            let rotated_ptr = u64::from_le_bytes(table_bytes.try_into().unwrap());
            assert_eq!(rotated_ptr, scratch.buffers["rotated"].ptr as u64);
        }
        Ok(())
    }

    #[test]
    fn core_weight_layout_matches_mia_shapes_for_tp1_and_tp2() -> Result<()> {
        let check = |stem: &str, shape: [usize; 2], bits: usize, split: CoreSplit, rank: usize, ranks: usize, expected_shape: [usize; 2], expected_side: TrellisSide| -> Result<()> {
            let proj = CoreProjection {
                stem: stem.into(),
                shape,
                stored_outputs: shape[0],
                bits,
                codebook: Exl3Codebook::Mul1,
                rotation: 128,
                split,
                source_bytes: 0,
            };
            let side = side_for_split(split, ranks);
            let layout = CoreWeightLayout::new(&proj, side, rank, ranks)?;
            assert_eq!(layout.shape, expected_shape, "{stem}");
            assert_eq!(layout.side, expected_side, "{stem}");
            assert_eq!(layout.width(), bits, "{stem}");
            let names: Vec<String> = layout
                .shared_layout()
                .arena_tensors(stem)?
                .into_iter()
                .map(|(n, _)| n)
                .collect();
            assert_eq!(
                names,
                vec![format!("{stem}.trellis"), format!("{stem}.suh"), format!("{stem}.svh")]
            );
            Ok(())
        };
        // K6 head TP1 & TP2, K6 indexer.wq_b
        check("head", [129280, 5120], 6, CoreSplit::Output, 0, 1, [129280, 5120], TrellisSide::Output)?;
        check("head", [129280, 5120], 6, CoreSplit::Output, 0, 2, [64640, 5120], TrellisSide::Output)?;
        check("head", [129280, 5120], 6, CoreSplit::Output, 1, 2, [64640, 5120], TrellisSide::Output)?;
        check("layers.2.attn.indexer.wq_b", [4096, 1280], 6, CoreSplit::Whole, 0, 1, [4096, 1280], TrellisSide::Output)?;
        // K5 backbone core including 8-slice wo_a and TP1/TP2 shared experts
        check("layers.0.attn.wo_a.slice.0", [1024, 4096], 5, CoreSplit::Whole, 0, 1, [1024, 4096], TrellisSide::Output)?;
        check("layers.0.ffn.shared_experts.w2", [5120, 2304], 5, CoreSplit::Input, 0, 1, [5120, 2304], TrellisSide::Output)?;
        check("layers.0.ffn.shared_experts.w2", [5120, 2304], 5, CoreSplit::Input, 0, 2, [5120, 1152], TrellisSide::Input)?;
        check("layers.0.ffn.shared_experts.w1", [2304, 5120], 5, CoreSplit::Output, 1, 2, [1152, 5120], TrellisSide::Output)?;
        // K4 (MIN) & K3 (MAX) MTP
        check("mtp.0.main_proj", [5120, 15360], 4, CoreSplit::Whole, 0, 1, [5120, 15360], TrellisSide::Output)?;
        check("mtp.0.main_proj", [5120, 15360], 3, CoreSplit::Whole, 0, 1, [5120, 15360], TrellisSide::Output)?;
        Ok(())
    }

    #[test]
    fn wo_a_8_slice_concatenation_order_matches_block_diagonal_grouped_projection() {
        // Verify exact 8-slice gather/project/scatter row concatenation order against
        // a monolithic block-diagonal [8 * 1024, 8 * 4096] grouped projection across
        // multiple rows using scaled-down deterministic block dimensions preserving the
        // exact 8-slice indexing formulas (`g * slice_in`, `g * slice_out`).
        let rows = 3usize;
        let in_per_slice = 4usize;
        let out_per_slice = 2usize;
        let full_in = WO_A_SLICES * in_per_slice;
        let full_out = WO_A_SLICES * out_per_slice;

        let x: Vec<f32> = (0..rows * full_in)
            .map(|i| ((i * 13 + 7) % 29) as f32 * 0.125 - 1.5)
            .collect();
        // Eight independent slice weight matrices [out_per_slice, in_per_slice].
        let slices: Vec<Vec<f32>> = (0..WO_A_SLICES)
            .map(|g| {
                (0..out_per_slice * in_per_slice)
                    .map(|idx| (((g + 1) * 17 + idx * 5) % 23) as f32 * 0.25 - 2.0)
                    .collect()
            })
            .collect();

        // Reference monolithic grouped projection y[r, g*out + o] = sum_k x[r, g*in + k] * W_g[o, k].
        let mut expected = vec![0.0f32; rows * full_out];
        for r in 0..rows {
            for g in 0..WO_A_SLICES {
                for o in 0..out_per_slice {
                    let mut acc = 0.0f32;
                    for k in 0..in_per_slice {
                        acc += x[r * full_in + g * in_per_slice + k]
                            * slices[g][o * in_per_slice + k];
                    }
                    expected[r * full_out + g * out_per_slice + o] = acc;
                }
            }
        }

        // Simulate our exact gather -> slice GEMM -> scatter sequence from `GroupedWoA::enqueue`.
        let mut actual = vec![0.0f32; rows * full_out];
        let mut slice_in = vec![0.0f32; rows * in_per_slice];
        let mut slice_out = vec![0.0f32; rows * out_per_slice];
        for g in 0..WO_A_SLICES {
            for r in 0..rows {
                slice_in[r * in_per_slice..(r + 1) * in_per_slice]
                    .copy_from_slice(&x[r * full_in + g * in_per_slice..r * full_in + (g + 1) * in_per_slice]);
            }
            for r in 0..rows {
                for o in 0..out_per_slice {
                    let mut acc = 0.0f32;
                    for k in 0..in_per_slice {
                        acc += slice_in[r * in_per_slice + k] * slices[g][o * in_per_slice + k];
                    }
                    slice_out[r * out_per_slice + o] = acc;
                }
            }
            for r in 0..rows {
                actual[r * full_out + g * out_per_slice..r * full_out + (g + 1) * out_per_slice]
                    .copy_from_slice(&slice_out[r * out_per_slice..(r + 1) * out_per_slice]);
            }
        }
        assert_eq!(actual, expected);
    }

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn f32_to_bf16(value: f32) -> u16 {
        crate::families::deepseek_v41::v41_tensors::f32_to_bf16_rne(value)
    }

    /// IEEE-754 binary64 -> binary16 round-to-nearest-even (matching `tp_reference.rs` / `hfma`).
    fn round_f64_to_f16(value: f64) -> f64 {
        use crate::families::deepseek_v41::v41_tensors::f16_bits_to_f32;
        let bits = value.to_bits();
        let sign = ((bits >> 48) & 0x8000) as u16;
        let exp64 = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let mant64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        if (bits & !(1u64 << 63)) == 0 || exp64 < -26 {
            return f64::from(f16_bits_to_f32(sign));
        }
        if exp64 < -14 {
            let shift = (-14 - exp64) as u32 + 42;
            let q = if shift >= 64 { 0 } else { mant64 >> shift };
            let half = 1u64 << (shift - 1);
            let rem = if shift >= 64 { mant64 } else { mant64 & ((1u64 << shift) - 1) };
            let round_up = rem > half || (rem == half && (q & 1) == 1);
            return f64::from(f16_bits_to_f32(sign | ((q as u16) + u16::from(round_up))));
        }
        let q = (mant64 >> 42) & 0x3ff;
        let rem = mant64 & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let mut frac = q as u16;
        let mut biased = (exp64 + 15) as u16;
        if rem > half || (rem == half && (frac & 1) == 1) {
            frac += 1;
            if frac == 1024 {
                frac = 0;
                biased += 1;
            }
        }
        f64::from(f16_bits_to_f32(sign | (biased << 10) | frac))
    }

    /// Exact EXL3 MUL1 16-bit state decode (`codebook.cuh`: byte-sum + single-rounded FP16 FMA).
    fn mul1_decode_code(code: u16) -> f64 {
        use crate::families::deepseek_v41::v41_tensors::f16_bits_to_f32;
        let raw = u32::from(code).wrapping_mul(0x83dc_d12d);
        let byte_sum = (raw & 0xff) + ((raw >> 8) & 0xff) + ((raw >> 16) & 0xff) + ((raw >> 24) & 0xff);
        let h = f64::from(f16_bits_to_f32((0x6400u32 + byte_sum) as u16));
        let kinv = f64::from(f16_bits_to_f32(0x1eee));
        let kbias = f64::from(f16_bits_to_f32(0xc931));
        round_f64_to_f16(h.mul_add(kinv, kbias))
    }

    /// Normalized blockwise Sylvester H128 transform in F64 along `values` (length multiple of 128).
    fn hadamard128_in_place(values: &mut [f64]) {
        assert_eq!(values.len() % 128, 0);
        let scale = 1.0f64 / (128.0f64).sqrt();
        for block in values.chunks_exact_mut(128) {
            let mut step = 1usize;
            while step < 128 {
                for base in (0..128).step_by(step * 2) {
                    for i in 0..step {
                        let a = block[base + i];
                        let b = block[base + i + step];
                        block[base + i] = a + b;
                        block[base + i + step] = a - b;
                    }
                }
                step *= 2;
            }
            for v in block.iter_mut() {
                *v *= scale;
            }
        }
    }

    /// Decode a checkpoint trellis tile of `bits` per weight (`16 * bits` u16 words) into its `[16, 16]` (`[k, n]`)
    /// inner F64 matrix.
    fn decode_mul1_tile(tile_words: &[u16], bits: usize) -> [[f64; 16]; 16] {
        assert_eq!(tile_words.len(), 16 * bits);
        // Tensor-core lane-to-tile inverse permutation (matches `_tile_permutation`).
        let mut perm = [0usize; 256];
        for lane in 0..32usize {
            let row = (lane % 4) * 2;
            let col = lane / 4;
            let entries = [
                row * 16 + col,
                (row + 1) * 16 + col,
                (row + 8) * 16 + col,
                (row + 9) * 16 + col,
                row * 16 + col + 8,
                (row + 1) * 16 + col + 8,
                (row + 8) * 16 + col + 8,
                (row + 9) * 16 + col + 8,
            ];
            for (j, pos) in entries.into_iter().enumerate() {
                perm[pos] = lane * 8 + j;
            }
        }
        // Pair-swap adjacent u16 words to match checkpoint -> bit-stream word order.
        let mut words = vec![0u32; tile_words.len()];
        for i in (0..tile_words.len()).step_by(2) {
            words[i] = u32::from(tile_words[i + 1]);
            words[i + 1] = u32::from(tile_words[i]);
        }
        let mask = (1u32 << bits) - 1;
        let mut symbols = [0u32; 256];
        for grp in 0..16usize {
            let w = &words[grp * bits..(grp + 1) * bits];
            for pos in 0..16usize {
                let word = (pos * bits) / 16;
                let shift = (pos * bits) % 16;
                let value = if shift + bits <= 16 {
                    w[word] >> (16 - shift - bits)
                } else {
                    let second = shift + bits - 16;
                    (w[word] << second) | (w[word + 1] >> (16 - second))
                };
                symbols[grp * 16 + pos] = value & mask;
            }
        }
        let warmup = 16usize.div_ceil(bits) - 1; // 5 for K3, 3 for K4 and K5
        let mut decoded_flat = [0.0f64; 256];
        for i in 0..256usize {
            let mut code = 0u32;
            for step in 0..=warmup {
                let src_idx = (i + 256 - warmup + step) % 256;
                code |= symbols[src_idx] << (bits * (warmup - step));
            }
            decoded_flat[i] = mul1_decode_code((code & 0xffff) as u16);
        }
        let mut out = [[0.0f64; 16]; 16];
        for idx in 0..256usize {
            out[idx / 16][idx % 16] = decoded_flat[perm[idx]];
        }
        out
    }

    /// Independent host inverse (or forward) RoPE + 8-slice EXL3 MUL1 reference matching
    /// `v41_attention_ops.cu:23-26, 73-84` and `exllamav3_torch._forward_chunked`.
    fn reference_grouped_wo_a(
        input_bf16: &[u16],
        freqs_f32: &[f32],
        bits: usize,
        slices_tiles: &[Vec<Vec<u16>>; WO_A_SLICES],
        slices_suh: &[Vec<f64>; WO_A_SLICES],
        slices_svh: &[Vec<f64>; WO_A_SLICES],
        rows: usize,
        inverse_rope: bool,
        slice_order: [usize; WO_A_SLICES],
    ) -> Vec<f32> {
        // 1. Host RoPE on dims 448..512 of each of the 64 heads (512 dims/head = 32768/row).
        let mut rotated = vec![0.0f64; rows * WO_A_SLICES * WO_A_SLICE_IN];
        for r in 0..rows {
            for h in 0..64usize {
                let base = (r * 64 + h) * 512;
                for i in 0..448usize {
                    rotated[base + i] = f64::from(bf16_to_f32(input_bf16[base + i]));
                }
                for pair in 0..32usize {
                    let i = 448 + pair * 2;
                    let x = bf16_to_f32(input_bf16[base + i]);
                    let y = bf16_to_f32(input_bf16[base + i + 1]);
                    let c = freqs_f32[r * 64 + pair * 2];
                    let s = if inverse_rope {
                        -freqs_f32[r * 64 + pair * 2 + 1]
                    } else {
                        freqs_f32[r * 64 + pair * 2 + 1]
                    };
                    let rx = bf16_to_f32(f32_to_bf16(x.mul_add(c, -(y * s))));
                    let ry = bf16_to_f32(f32_to_bf16(y.mul_add(c, x * s)));
                    rotated[base + i] = f64::from(rx);
                    rotated[base + i + 1] = f64::from(ry);
                }
            }
        }
        // 2. For each of the 8 slices: y_g = H128(H128(x_g * suh_g) @ inner_g) * svh_g.
        let mut out = vec![0.0f32; rows * WO_A_SLICES * WO_A_SLICE_OUT];
        let k16 = WO_A_SLICE_IN / 16; // 256
        let n16 = WO_A_SLICE_OUT / 16; // 64
        for (g, &w_idx) in slice_order.iter().enumerate() {
            // Decode unique tile prototypes once (indexed by tile_idx % tiles.len()).
            let decoded_tiles: Vec<[[f64; 16]; 16]> =
                slices_tiles[w_idx].iter().map(|words| decode_mul1_tile(words, bits)).collect();
            let suh = &slices_suh[w_idx];
            let svh = &slices_svh[w_idx];
            for r in 0..rows {
                let x_src = &rotated[r * 32768 + g * WO_A_SLICE_IN..r * 32768 + (g + 1) * WO_A_SLICE_IN];
                let mut xh = vec![0.0f64; WO_A_SLICE_IN];
                for k in 0..WO_A_SLICE_IN {
                    xh[k] = x_src[k] * suh[k];
                }
                hadamard128_in_place(&mut xh);
                let mut acc = vec![0.0f64; WO_A_SLICE_OUT];
                for kt in 0..k16 {
                    let x_blk = &xh[kt * 16..(kt + 1) * 16];
                    for nt in 0..n16 {
                        let tile = &decoded_tiles[(kt * n16 + nt) % decoded_tiles.len()];
                        let acc_blk = &mut acc[nt * 16..(nt + 1) * 16];
                        for ki in 0..16 {
                            let xv = x_blk[ki];
                            let row = &tile[ki];
                            for ni in 0..16 {
                                acc_blk[ni] += xv * row[ni];
                            }
                        }
                    }
                }
                hadamard128_in_place(&mut acc);
                let dst = &mut out[r * 8192 + g * WO_A_SLICE_OUT..r * 8192 + (g + 1) * WO_A_SLICE_OUT];
                for n in 0..WO_A_SLICE_OUT {
                    dst[n] = (acc[n] * svh[n]) as f32;
                }
            }
        }
        out
    }

    /// Deterministic 17-tile prototype bank for slice `g in 0..8` shared between the
    /// CPU decoder cross-check test and the SM120 GPU `GroupedWoA` oracle.
    fn wo_a_test_tile_bank(g: usize, bits: usize) -> Vec<Vec<u16>> {
        let mut tile_bank = Vec::with_capacity(17);
        for t in 0..17usize {
            let mut words = vec![0u16; 16 * bits];
            for (w_idx, slot) in words.iter_mut().enumerate() {
                let v = ((g + 1) as u64)
                    .wrapping_mul(0x9e37_79b9)
                    ^ ((t + 3) as u64).wrapping_mul(0xbf58_476d)
                    ^ ((w_idx + 11) as u64).wrapping_mul(0x94d0_49bb);
                *slot = (v ^ (v >> 16)) as u16;
            }
            tile_bank.push(words);
        }
        tile_bank
    }

    #[test]
    fn decode_mul1_tile_matches_tp_reference_at_every_wo_a_width() -> Result<()> {
        for bits in [3, 4, 5] {
            for g in 0..WO_A_SLICES {
                for (t, words) in wo_a_test_tile_bank(g, bits).iter().enumerate() {
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let reference = crate::shared::experts::reference_trellis_tile(&bytes, bits, Exl3Codebook::Mul1)?;
                    let decoded = decode_mul1_tile(words, bits);
                    for row in 0..16 {
                        for col in 0..16 {
                            assert_eq!(
                                decoded[row][col].to_bits(),
                                reference[row * 16 + col].to_bits(),
                                "K{bits} slice {g} tile {t} ({row}, {col}): decode_mul1_tile drifted from tp_reference"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// One way to build the owner, so that every implementation of the slices answers to the same reference.
    type Build = for<'a> fn(Device<'a>, &'a Programs<'a>, &[CoreWeights<'_>; WO_A_SLICES], usize, Tag) -> Result<GroupedWoA<'a>>;

    /// Runs every implementation on an SM120 at the widths V4.1 stores: K5 in the backbone, K4 and K3 in the drafter.
    ///
    /// Needs `CUTEAFD_NATIVE_LIBRARY` and `CUTEAFD_PROGRAM_MANIFEST` (or an installed `/opt/cuteafd/share/PROGRAMS.json`):
    /// `cargo test -p cuteafd-family-deepseek-v41 --lib grouped_wo_a_gpu_matches_decoded_reference_with_rope_and_graph_replay -- --ignored --nocapture`
    #[test]
    #[ignore = "requires SM120 GPU with V4.1 dense-trellis 4096x1024 K3, K4 and K5 cubins"]
    fn grouped_wo_a_gpu_matches_decoded_reference_with_rope_and_graph_replay() -> Result<()> {
        let lib_path = std::env::var("CUTEAFD_NATIVE_LIBRARY")
            .unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
        // SAFETY: integration test loads operator-supplied or installed native library.
        let library = unsafe { NativeLibrary::load(Path::new(&lib_path))? };
        let programs = open_programs(&library)?;
        let builds: [(&str, Build); 1] = [("slices", |device, programs, slices, rows, tag|
            GroupedWoA::new(device, programs, slices, rows, tag))];
        for (name, build) in builds {
            for (bits, rows) in [(5, 1), (5, 3), (5, 17), (4, 3), (3, 3)] {
                let error = check_grouped_wo_a(&library, &programs, build, bits, rows)
                    .with_context(|| format!("{name} K{bits} {rows} rows"))?;
                println!("{name} K{bits} {rows} rows: relative L2 {error:.6}");
            }
        }
        Ok(())
    }

    /// GPU oracle for one implementation of [`GroupedWoA`]. Returns its relative L2 error.
    /// - 8 distinguishable MUL1 `[1024, 4096]` slices (distinct trellis patterns, `suh`, `svh`)
    /// - Nonzero distinct positions with non-trivial RoPE angles in dims `448..512`
    /// - Compares GPU eager output against independent host decoded reference (inverse RoPE + MUL1)
    /// - Proves `input` buffer is not mutated in place
    /// - Captures it into a CUDA graph, zeroes output, replays, and asserts bit-exactness
    /// - Negative controls verify swapped slices AND flipped RoPE sign both fail the reference bar.
    fn check_grouped_wo_a(library: &NativeLibrary, programs: &Programs<'_>, build: Build, bits: usize, rows: usize) -> Result<f64> {
        use crate::families::deepseek_v41::v41_tensors::f16_bits_to_f32;
        use cuteafd_core::DType;
        use cuteafd_loader_io::formats::exl3_storage::exl3_module;
        use cuteafd_loader_io::{LoadedTensor, SafetensorsTensorMetadata};

        let device = Device { library, id: 0 };
        device.run(|| library.cuda_set_device(0))?;

        let positions = (0..rows).map(|row| [7, 42, 137][row % 3] + 200 * (row / 3)).collect::<Vec<_>>();
        // Build 64-float RoPE (cos, sin) frequency table per row for dims 448..512 (32 complex pairs).
        let mut freqs_f32 = vec![0.0f32; rows * 64];
        for (r, &pos) in positions.iter().enumerate() {
            for pair in 0..32usize {
                let theta = (pos as f64) * 10_000.0f64.powf(-((2 * pair) as f64) / 64.0);
                freqs_f32[r * 64 + pair * 2] = theta.cos() as f32;
                freqs_f32[r * 64 + pair * 2 + 1] = theta.sin() as f32;
            }
        }
        // Build deterministic BF16 input [rows, 32768] with strong signal across both unrotated
        // (0..448) and RoPE-rotated (448..512) dims of all 64 heads.
        let mut input_bf16 = vec![0u16; rows * 32768];
        for r in 0..rows {
            for h in 0..64usize {
                for d in 0..512usize {
                    let seed = ((r * 65537 + h * 1009 + d * 37 + 13) % 199) as f32 / 99.5 - 1.0;
                    // Amplify rotated tail dims so flipping RoPE sign causes large divergence.
                    let amp = if d >= 448 { 2.5 } else { 0.35 };
                    input_bf16[(r * 64 + h) * 512 + d] = f32_to_bf16(seed * amp);
                }
            }
        }
        let input_bytes: Vec<u8> = input_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let freq_bytes: Vec<u8> = freqs_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Build 8 distinguishable MUL1 [1024, 4096] slices with distinct trellis tile banks,
        // distinct `suh` sign vectors, and distinct `svh` FP16 scale/sign vectors.
        let k16 = WO_A_SLICE_IN / 16; // 256
        let n16 = WO_A_SLICE_OUT / 16; // 64
        let mut slices_tiles: Vec<Vec<Vec<u16>>> = Vec::with_capacity(WO_A_SLICES);
        let mut slices_suh: Vec<Vec<f64>> = Vec::with_capacity(WO_A_SLICES);
        let mut slices_svh: Vec<Vec<f64>> = Vec::with_capacity(WO_A_SLICES);
        let mut gpu_slices: Vec<CoreWeights<'_>> = Vec::with_capacity(WO_A_SLICES);

        // FP16 constants covering distinct magnitudes/signs per slice (exact binary16 encodings).
        const SLICE_SVH_F16: [u16; 8] = [
            0x3400, // +0.25
            0xb600, // -0.375
            0x3800, // +0.50
            0xba00, // -0.625
            0x3a00, // +0.75
            0xbb00, // -0.875
            0x3c00, // +1.00
            0xbd00, // -1.25
        ];

        for g in 0..WO_A_SLICES {
            // 17 distinct non-trivial tile prototypes per slice, tiled cyclically across 256*64 tiles.
            let tile_bank = wo_a_test_tile_bank(g, bits);
            let mut trellis_bytes = Vec::with_capacity(k16 * n16 * 16 * bits * 2);
            for tile_idx in 0..(k16 * n16) {
                for &w in &tile_bank[tile_idx % tile_bank.len()] {
                    trellis_bytes.extend_from_slice(&w.to_le_bytes());
                }
            }
            let mut suh_bytes = Vec::with_capacity(WO_A_SLICE_IN * 2);
            let mut suh_f64 = Vec::with_capacity(WO_A_SLICE_IN);
            for k in 0..WO_A_SLICE_IN {
                let neg = ((k * 7 + g * 13 + 3) % 5) < 2;
                let bits = if neg { 0xbc00u16 } else { 0x3c00u16 }; // -1.0 / +1.0
                suh_bytes.extend_from_slice(&bits.to_le_bytes());
                suh_f64.push(f64::from(f16_bits_to_f32(bits)));
            }
            let mut svh_bytes = Vec::with_capacity(WO_A_SLICE_OUT * 2);
            let mut svh_f64 = Vec::with_capacity(WO_A_SLICE_OUT);
            for n in 0..WO_A_SLICE_OUT {
                let base = SLICE_SVH_F16[g];
                let flip = if ((n * 11 + g * 5) % 3) == 0 { 0x8000u16 } else { 0 };
                let bits = base ^ flip;
                svh_bytes.extend_from_slice(&bits.to_le_bytes());
                svh_f64.push(f64::from(f16_bits_to_f32(bits)));
            }
            let mul1_bytes = 0x83dc_d12du32.to_le_bytes().to_vec();
            let stem = format!("layers.0.attn.wo_a.slice.{g}");
            let meta = |suffix: &str, dtype: DType, shape: Vec<usize>, bytes: usize| SafetensorsTensorMetadata {
                name: format!("{stem}.{suffix}"),
                dtype,
                shape,
                byte_offset: 0,
                byte_length: bytes as u64,
            };
            let metas = BTreeMap::from([
                ("trellis", meta("trellis", DType::I16, vec![k16, n16, 16 * bits], trellis_bytes.len())),
                ("suh", meta("suh", DType::F16, vec![WO_A_SLICE_IN], suh_bytes.len())),
                ("svh", meta("svh", DType::F16, vec![WO_A_SLICE_OUT], svh_bytes.len())),
                ("mul1", meta("mul1", DType::I32, vec![1], mul1_bytes.len())),
            ]);
            let suffixes: Vec<&str> = metas.keys().copied().collect();
            let module = exl3_module(&stem, &suffixes, |s| metas.get(s))?;
            let proj = CoreProjection {
                stem: stem.clone(),
                shape: [WO_A_SLICE_OUT, WO_A_SLICE_IN],
                stored_outputs: WO_A_SLICE_OUT,
                bits,
                codebook: Exl3Codebook::Mul1,
                rotation: 128,
                split: CoreSplit::Whole,
                source_bytes: (trellis_bytes.len() + suh_bytes.len() + svh_bytes.len() + mul1_bytes.len()) as u64,
            };
            let layout = CoreWeightLayout::new(&proj, TrellisSide::Output, 0, 1)?;
            let loaded = layout.pack(&module, |name| {
                let (suffix, bytes) = if name.ends_with(".trellis") {
                    ("trellis", trellis_bytes.clone())
                } else if name.ends_with(".suh") {
                    ("suh", suh_bytes.clone())
                } else if name.ends_with(".svh") {
                    ("svh", svh_bytes.clone())
                } else if name.ends_with(".mul1") {
                    ("mul1", mul1_bytes.clone())
                } else {
                    anyhow::bail!("unexpected tensor {name}");
                };
                let m = &metas[suffix];
                Ok(LoadedTensor {
                    info: cuteafd_core::TensorInfo {
                        name: m.name.clone(),
                        file: "synthetic.safetensors".into(),
                        dtype: m.dtype.clone(),
                        shape: m.shape.clone(),
                        byte_offset: 0,
                        byte_length: m.byte_length,
                        role: cuteafd_core::TensorRole::Other,
                        layer_id: Some(0),
                        expert_id: None,
                        is_quantization_metadata: false,
                    },
                    source_path: PathBuf::from("synthetic.safetensors"),
                    bytes,
                    elapsed_micros: 0,
                    sha256: String::new(),
                })
            })?;
            gpu_slices.push(layout.upload(device, loaded)?);
            slices_tiles.push(tile_bank);
            slices_suh.push(suh_f64);
            slices_svh.push(svh_f64);
        }
        let slices_tiles: [Vec<Vec<u16>>; WO_A_SLICES] = slices_tiles.try_into().unwrap();
        let slices_suh: [Vec<f64>; WO_A_SLICES] = slices_suh.try_into().unwrap();
        let slices_svh: [Vec<f64>; WO_A_SLICES] = slices_svh.try_into().unwrap();
        let gpu_slices: [CoreWeights<'_>; WO_A_SLICES] = gpu_slices.try_into().ok().context("8 slices")?;

        // Independent host decoded reference (inverse RoPE + exact 0..8 slice order).
        let expected = reference_grouped_wo_a(
            &input_bf16,
            &freqs_f32,
            bits,
            &slices_tiles,
            &slices_suh,
            &slices_svh,
            rows,
            true,
            [0, 1, 2, 3, 4, 5, 6, 7],
        );
        // Non-vacuity negative controls: swapped slice order & flipped RoPE sign must diverge sharply.
        let swapped = reference_grouped_wo_a(
            &input_bf16,
            &freqs_f32,
            bits,
            &slices_tiles,
            &slices_suh,
            &slices_svh,
            rows,
            true,
            [1, 0, 2, 3, 4, 5, 6, 7],
        );
        let flipped_rope = reference_grouped_wo_a(
            &input_bf16,
            &freqs_f32,
            bits,
            &slices_tiles,
            &slices_suh,
            &slices_svh,
            rows,
            false,
            [0, 1, 2, 3, 4, 5, 6, 7],
        );
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let mut diff2 = 0.0f64;
            let mut ref2 = 0.0f64;
            for (&x, &y) in a.iter().zip(b) {
                let d = f64::from(x) - f64::from(y);
                diff2 += d * d;
                ref2 += f64::from(y) * f64::from(y);
            }
            (diff2 / ref2.max(1e-30)).sqrt()
        };
        assert!(rel_l2(&swapped, &expected) > 0.25, "negative control: swapped slices must diverge");
        assert!(rel_l2(&flipped_rope, &expected) > 0.15, "negative control: flipped RoPE sign must diverge");

        // Allocate GPU buffers + projection + scratch.
        let norm = library.v41_attention_ops()?;
        let grouped = build(device, programs, &gpu_slices, rows, Tag::workspace("v41/test-wo-a"))?;
        let d_input = Allocation::new(device, rows * WO_A_FULL_IN_ROW_BYTES, Tag::workspace("v41/test-wo-a"))?;
        let d_freq = Allocation::new(device, rows * 256, Tag::workspace("v41/test-wo-a"))?;
        let d_out = Allocation::new(device, rows * WO_A_FULL_OUT_ROW_BYTES, Tag::workspace("v41/test-wo-a"))?;
        device.run(|| library.copy_h2d(d_input.buffer, &input_bytes))?;
        device.run(|| library.copy_h2d(d_freq.buffer, &freq_bytes))?;
        let stream = device.run(|| library.cuda_stream_create())?;

        let run_res = (|| -> Result<f64> {
            // 1. Eager launch.
            unsafe {
                grouped.enqueue(&norm, &gpu_slices, d_input.buffer, d_freq.buffer, d_out.buffer, rows as u32, stream)?;
                library.cuda_stream_synchronize(stream)?;
            }
            let mut eager_bytes = vec![0u8; rows * WO_A_FULL_OUT_ROW_BYTES];
            let mut input_after = vec![0u8; input_bytes.len()];
            device.run(|| library.copy_d2h_quiescent(&mut eager_bytes, d_out.buffer))?;
            device.run(|| library.copy_d2h_quiescent(&mut input_after, d_input.buffer))?;
            assert_eq!(input_after, input_bytes, "GroupedWoA must not mutate its input");

            // 2. CUDA graph capture + zero output + replay.
            unsafe {
                library.cuda_graph_begin_capture(stream)?;
                grouped.enqueue(&norm, &gpu_slices, d_input.buffer, d_freq.buffer, d_out.buffer, rows as u32, stream)?;
            }
            let (exec, nodes, _, _, _) = unsafe { library.cuda_graph_end_capture_topology(stream)? };
            let replay_res = (|| -> Result<Vec<u8>> {
                assert!(nodes > 0, "nothing captured");
                let zeros = vec![0u8; rows * WO_A_FULL_OUT_ROW_BYTES];
                device.run(|| library.copy_h2d(d_out.buffer, &zeros))?;
                unsafe {
                    library.cuda_graph_launch(exec, stream)?;
                    library.cuda_stream_synchronize(stream)?;
                }
                let mut replay_bytes = vec![0u8; rows * WO_A_FULL_OUT_ROW_BYTES];
                device.run(|| library.copy_d2h_quiescent(&mut replay_bytes, d_out.buffer))?;
                Ok(replay_bytes)
            })();
            unsafe { library.cuda_graph_exec_destroy(exec)? };
            let replay_bytes = replay_res?;
            assert_eq!(replay_bytes, eager_bytes, "captured graph replay must match eager output bit-for-bit");

            let gpu_f32: Vec<f32> = eager_bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            assert!(gpu_f32.iter().all(|v| v.is_finite()), "GPU wo_a output must be finite");
            let err = rel_l2(&gpu_f32, &expected);
            assert!(
                err < 0.02,
                "GPU GroupedWoA relative L2 error vs decoded host reference too high: {err:.6}"
            );
            Ok(err)
        })();
        let drained = device.run(|| unsafe {
            let sync = library.cuda_stream_synchronize(stream);
            let destroy = library.cuda_stream_destroy(stream);
            sync.and(destroy)
        });
        drained.and(run_res)
    }
}
