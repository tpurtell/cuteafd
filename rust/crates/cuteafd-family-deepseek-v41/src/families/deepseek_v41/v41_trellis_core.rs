//! Shared V4.1 dense-trellis (EXL3) core loading, packed scratch binding, and
//! 8-slice `wo_a` execution helpers reused by backbone core, head, and MTP.
use crate::shared::dense_trellis::{CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::experts::rtx::dense::DenseLoad;
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::weight_arena::{weight_allocation, DeviceWeightArena};
use crate::shared::memory::Tag;
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::dense_trellis::{DenseTrellisDispatch, DenseTrellisPolicy, GroupedWorkspace, TrellisDType, GROUPS};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps, V41PeerCopy};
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
/// Per-row extra device staging for non-mutating inverse RoPE + 8-slice gather/scatter:
/// `rope_rotated` (65536 B) + `slice_in` (8192 B) + `slice_out` (2048 B) = 75776 B/row.
pub const WO_A_SLICE_STAGING_ROW_BYTES: usize =
    WO_A_FULL_IN_ROW_BYTES + WO_A_SLICE_IN_ROW_BYTES + WO_A_SLICE_OUT_ROW_BYTES;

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
    let layout = layout_from_catalog(catalog, stem, split, rank, ranks)?;
    let checkpoint = module_checkpoint(catalog, &layout)?;
    let dense = DenseLoad::mount(device.library);
    let stream = device.run(|| device.library.cuda_stream_create())?;
    let loaded = device.run(|| {
        layout.load_recorded_with(device, &checkpoint, &dense, stream, |name, bytes| {
            weight_allocation(device, arena, name, bytes, tag)
        })
    });
    let drained = device.run(|| unsafe {
        let sync = device.library.cuda_stream_synchronize(stream);
        let destroy = device.library.cuda_stream_destroy(stream);
        sync.and(destroy)
    });
    drained.and(loaded)
}

/// Load all 8 `attn.wo_a.slice.{0..7}` EXL3 modules in exact output-concatenation order.
pub fn load_grouped_wo_a_in<'a>(
    device: Device<'a>,
    catalog: &OfficialV41Catalog,
    prefix: &str,
    arena: Option<&DeviceWeightArena<'a>>,
    tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
) -> Result<[CoreWeights<'a>; WO_A_SLICES]> {
    let mut slices = Vec::with_capacity(WO_A_SLICES);
    for slice in 0..WO_A_SLICES {
        let stem = format!("{prefix}.slice.{slice}");
        let weights = load_module_in(device, catalog, &stem, CoreSplit::Whole, 0, 1, arena, tag)?;
        ensure!(
            weights.shape == [WO_A_SLICE_OUT, WO_A_SLICE_IN] && weights.side == TrellisSide::Output,
            "{stem}: unexpected wo_a EXL3 slice shape {:?} or side {:?}",
            weights.shape,
            weights.side
        );
        slices.push(weights);
    }
    slices
        .try_into()
        .ok()
        .context("expected eight EXL3 wo_a slices")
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

/// Packed scratch byte extent for a [`Projection`] at `rows` live rows.
pub fn packed_scratch_bytes(projection: &Projection<'_>, rows: usize) -> Result<usize> {
    let layout = ProjectionLayout::new(&projection.program, rows)?;
    let scratch_layout = ProjectionScratchLayout {
        extents: layout.extents,
        rows: layout.rows,
    };
    scratch_layout.packed_bytes()
}

/// Compute the exact packed scratch byte extent for `weights` at `rows` using `programs`
/// without allocating GPU scratch.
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

/// Allocate a single packed [`ProjectionScratch`] for `projection` at `rows` live rows.
pub fn allocate_packed_scratch<'a>(
    device: Device<'a>,
    projection: &Projection<'_>,
    rows: usize,
    tag: Tag,
) -> Result<ProjectionScratch<'a>> {
    ProjectionLayout::new(&projection.program, rows)?.allocate_packed(device, tag)
}

/// Bind a [`ProjectionScratch`] directly onto a caller-owned `backing` allocation
/// (for example a `"scratch"` view carved out of a `v41_workspace` arena), initializing
/// its rotated-input pointer table on `device` with zero extra device allocations.
pub fn bind_packed_scratch<'a>(
    device: Device<'a>,
    layout: &ProjectionLayout,
    backing: Allocation<'a>,
) -> Result<ProjectionScratch<'a>> {
    let scratch_layout = ProjectionScratchLayout {
        extents: layout.extents.clone(),
        rows: layout.rows,
    };
    let storage = scratch_layout.storage()?;
    let packed = scratch_layout.packed()?;
    ensure!(
        backing.buffer.bytes >= packed.bytes && backing.device.id == device.id,
        "packed trellis scratch backing ({} B on GPU {}) differs from required {} B on GPU {}",
        backing.buffer.bytes,
        backing.device.id,
        packed.bytes,
        device.id,
    );
    let owner_regions: BTreeMap<&'static str, _> = storage
        .owners
        .keys()
        .copied()
        .zip(packed.regions)
        .collect();
    let buffers = layout
        .extents
        .iter()
        .map(|(&name, &bytes)| {
            let (owner, offset) = if let Some(&offset) = storage.route_offsets.get(name) {
                ("route arena", offset)
            } else {
                (name, 0)
            };
            let region = &owner_regions[owner];
            Ok((
                name,
                crate::shared::prefix::view(backing.buffer, region.start + offset, bytes)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    if let Some(&table_bytes) = layout.extents.get("table") {
        let pointer = if table_bytes >= GROUPS * 8 {
            GroupedWorkspace::pointer_table(buffers["rotated"])?
        } else {
            (buffers["rotated"].ptr as u64).to_le_bytes().to_vec()
        };
        device.run(|| device.library.copy_h2d(buffers["table"], &pointer))?;
    }
    Ok(ProjectionScratch {
        _owners: BTreeMap::from([("projection arena", backing)]),
        buffers,
        rows: layout.rows,
    })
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

/// Execute non-mutating inverse RoPE followed by 8 independent `[1024, 4096]` EXL3
/// projections (`attn.wo_a.slice.{0..7}`) concatenated along the 8192 output axis into
/// `grouped_output` (`[rows, 8192]`), strictly CUDA-graph-safe with zero host syncs.
///
/// `input` (`[rows, 32768]`) is NEVER modified in place so `capture()` + `replay()`
/// over the same input buffer remain bit-identical.
///
/// # Safety
/// All buffers live on the active stream's device, remain live through stream completion
/// and any captured graph replay, and `rope_rotated`, `slice_in`, `slice_out`, and
/// `grouped_output` do not alias `input` or each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn enqueue_grouped_wo_a(
    norm: &V41AttentionOps<'_>,
    row_copy: &V41PeerCopy<'_>,
    projection: &Projection<'_>,
    scratch: &ProjectionScratch<'_>,
    slices: &[CoreWeights<'_>; WO_A_SLICES],
    input: CuteafdDeviceBuffer,
    frequencies: CuteafdDeviceBuffer,
    rope_rotated: CuteafdDeviceBuffer,
    slice_in: CuteafdDeviceBuffer,
    slice_out: CuteafdDeviceBuffer,
    grouped_output: CuteafdDeviceBuffer,
    rows: u32,
    stream: *mut c_void,
) -> Result<()> {
    let rows_usize = rows as usize;
    ensure!(
        rows_usize > 0 && rows_usize <= scratch.rows,
        "EXL3 grouped wo_a live rows {rows} outside scratch capacity {}",
        scratch.rows
    );
    ensure!(
        input.bytes >= rows_usize * WO_A_FULL_IN_ROW_BYTES
            && rope_rotated.bytes >= rows_usize * WO_A_FULL_IN_ROW_BYTES
            && slice_in.bytes >= rows_usize * WO_A_SLICE_IN_ROW_BYTES
            && slice_out.bytes >= rows_usize * WO_A_SLICE_OUT_ROW_BYTES
            && grouped_output.bytes >= rows_usize * WO_A_FULL_OUT_ROW_BYTES,
        "EXL3 grouped wo_a staging or plane buffer too small for {rows} rows"
    );
    ensure!(
        input.ptr != rope_rotated.ptr,
        "EXL3 grouped wo_a inverse RoPE must not mutate input in place"
    );
    // 1. Non-mutating inverse RoPE: [rows, 64, 512] -> rope_rotated [rows, 64, 512].
    unsafe {
        norm.rope(input, frequencies, rope_rotated, rows, 64, true, stream)?;
    }
    // 2. For each of the 8 head-groups g in 0..8:
    //    gather [rows, 4096] (pitch 65536) -> slice_in [rows, 4096],
    //    project 4096 -> 1024 via slices[g],
    //    scatter slice_out [rows, 1024] -> grouped_output + g * 2048 (pitch 16384).
    for (g, slice_weights) in slices.iter().enumerate() {
        let src = wo_a_slice_view(rope_rotated, g, WO_A_SLICE_IN_ROW_BYTES)?;
        let dst = wo_a_slice_view(grouped_output, g, WO_A_SLICE_OUT_ROW_BYTES)?;
        unsafe {
            row_copy.launch_rows(
                slice_in,
                src,
                WO_A_SLICE_IN_ROW_BYTES,
                rows_usize,
                WO_A_SLICE_IN_ROW_BYTES,
                WO_A_FULL_IN_ROW_BYTES,
                stream,
            )?;
        }
        projection.local(rows_usize, slice_in, slice_weights, scratch, slice_out, stream)?;
        unsafe {
            row_copy.launch_rows(
                dst,
                slice_out,
                WO_A_SLICE_OUT_ROW_BYTES,
                rows_usize,
                WO_A_FULL_OUT_ROW_BYTES,
                WO_A_SLICE_OUT_ROW_BYTES,
                stream,
            )?;
        }
    }
    Ok(())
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

    /// Load all MTP `0..3` dense EXL3 weights into `arena` on `device`.
    pub fn load_in(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        catalog: &OfficialV41Catalog,
        arena: Option<&DeviceWeightArena<'a>>,
    ) -> Result<Self> {
        let tag = ArenaTag::weights("v41/dspark");
        let main_proj = load_module_in(device, catalog, "mtp.0.main_proj", CoreSplit::Whole, 0, 1, arena, tag)?;
        ensure!(main_proj.shape == [5120, 15360], "mtp.0.main_proj EXL3 shape differs: {:?}", main_proj.shape);
        let mut stages = Vec::with_capacity(3);
        for stage in 0..3 {
            let wq_a = load_module_in(device, catalog, &format!("mtp.{stage}.attn.wq_a"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let wq_b = load_module_in(device, catalog, &format!("mtp.{stage}.attn.wq_b"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let wkv = load_module_in(device, catalog, &format!("mtp.{stage}.attn.wkv"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let wo_a = load_grouped_wo_a_in(device, catalog, &format!("mtp.{stage}.attn.wo_a"), arena, tag)?;
            let wo_b = load_module_in(device, catalog, &format!("mtp.{stage}.attn.wo_b"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let w1 = load_module_in(device, catalog, &format!("mtp.{stage}.ffn.shared_experts.w1"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let w3 = load_module_in(device, catalog, &format!("mtp.{stage}.ffn.shared_experts.w3"), CoreSplit::Whole, 0, 1, arena, tag)?;
            let w2 = load_module_in(device, catalog, &format!("mtp.{stage}.ffn.shared_experts.w2"), CoreSplit::Whole, 0, 1, arena, tag)?;
            ensure!(
                wq_a.shape == [1280, 5120]
                    && wq_b.shape == [32768, 1280]
                    && wkv.shape == [512, 5120]
                    && wo_b.shape == [5120, 8192]
                    && w1.shape == [2304, 5120]
                    && w3.shape == [2304, 5120]
                    && w2.shape == [5120, 2304],
                "mtp.{stage} EXL3 dense shape differs"
            );
            stages.push(DsparkStageTrellisWeights {
                wq_a,
                wq_b,
                wkv,
                wo_a,
                wo_b,
                shared: [w1, w3, w2],
            });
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
        assert_eq!(WO_A_SLICE_STAGING_ROW_BYTES, 75776);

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
            let packed_bytes = shared.packed_bytes()?;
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
            let scratch = bind_packed_scratch(device, &layout, scratch_view)?;
            assert_eq!(scratch._owners.len(), 1);
            assert_eq!(scratch.rows, rows);
            assert_eq!(scratch._owners["projection arena"].buffer.ptr as usize, expected_base);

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

        // Simulate our exact gather -> slice GEMM -> scatter sequence from `enqueue_grouped_wo_a`.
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
}
