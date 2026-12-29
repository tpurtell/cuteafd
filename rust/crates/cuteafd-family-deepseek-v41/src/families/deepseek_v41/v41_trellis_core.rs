//! Shared V4.1 dense-trellis (EXL3) core loading, packed scratch binding, and
//! 8-slice `wo_a` execution helpers reused by backbone core, head, and MTP.
use super::v41_core_matrix::WoAWeights;
use crate::shared::dense_trellis::{CoreWeightLayout, CoreWeights, Projection};
use crate::shared::experts::rtx::dense::DenseLoad;
use crate::shared::memory::device::Device;
use crate::shared::memory::weight_arena::{weight_allocation, DeviceWeightArena};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::dense_trellis::{DenseTrellisDispatch, DenseTrellisPolicy, TrellisDType};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout;
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_io::formats::exl3_storage::exl3_module;
use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit};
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

/// Default installed union manifest path matching the other CuteAFD families.
const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

/// Whether `catalog` stores dense projection `stem` as an EXL3 or FITQ 2.0 dense trellis module.
pub fn has_module(catalog: &OfficialV41Catalog, stem: &str) -> bool {
    catalog.tensor(&format!("{stem}.trellis")).is_ok()
        || catalog.fitq2().is_some_and(|fitq2| fitq2.dense.contains_key(stem))
}

/// Whether `catalog` stores grouped `attn.wo_a` as 8 independent EXL3/FITQ 2.0 slices
/// (`{prefix}.slice.0..7`).
pub fn has_grouped_wo_a(catalog: &OfficialV41Catalog, prefix: &str) -> bool {
    has_module(catalog, &format!("{prefix}.slice.0"))
}

/// Whether `catalog` uses EXL3 or FITQ 2.0 dense trellis weights for any backbone core,
/// head, or MTP dense projection.
pub fn has_exl3_core(catalog: &OfficialV41Catalog) -> bool {
    catalog.fitq2().is_some()
        || has_module(catalog, "layers.0.attn.wq_a")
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

/// Inspect the EXL3 or FITQ 2.0 dense module metadata for `stem` inside `catalog`.
pub fn projection_from_catalog(
    catalog: &OfficialV41Catalog,
    stem: &str,
    split: CoreSplit,
) -> Result<CoreProjection> {
    if let Some(proj) = catalog.exl3_core().get(stem).filter(|proj| proj.codebook.is_fitq()) {
        return Ok(CoreProjection { split, ..proj.clone() });
    }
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

/// Total device bytes across all 8 `attn.wo_a.slice.{0..7}` EXL3/FITQ 2.0 modules (plus the
/// MUL1 address tables when `catalog` is EXL3; FITQ 2.0 launches each slice via `dense_trellis_k6`
/// directly and allocates no address table).
pub fn grouped_wo_a_bytes(catalog: &OfficialV41Catalog, prefix: &str) -> Result<usize> {
    let mut total = if catalog.fitq2().is_some() { 0 } else { weight_layout::WO_A_TABLE_BYTES };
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
    if layout.codebook.is_fitq() {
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

/// Record one standalone FITQ 2.0 dense projection into `arena` (or standalone allocation)
/// over `dense`, sharing the exact mount and SparkNest coordinator-push path.
pub fn record_fitq2_dense_projection<'a>(
    device: Device<'a>,
    snapshot: &Path,
    staged: &cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging,
    dense: &DenseLoad<'a>,
    stream: *mut c_void,
    mut allocate: impl FnMut(&str, usize) -> Result<crate::shared::memory::device::Allocation<'a>>,
) -> Result<CoreWeights<'a>> {
    use crate::shared::experts::rtx::dense::{Job, Operand, Rect, Step, TRANSFORM_BYTES};
    use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;

    let layout = staged.core_weight_layout();
    staged.validate_against_core_layout(&layout)?;
    let [global_n, global_k] = staged.global_shape;
    let [local_n, local_k] = staged.local_shape;
    let tbytes = staged.tile_bytes;
    let is_plain8 = staged.marker == 8;

    let payload = allocate(&format!("{}.trellis", staged.stem), staged.payload_bytes)?;
    let suh = allocate(&format!("{}.suh", staged.stem), staged.input_signs_bytes)?;
    let svh = allocate(&format!("{}.svh", staged.stem), staged.output_signs_bytes)?;

    match staged.side {
        TrellisSide::Output => {
            let one_n128_bytes = (128usize / 16)
                .checked_mul(local_k / 16)
                .and_then(|t| t.checked_mul(tbytes))
                .context("FITQ 2.0 dense output N128 block overflow")?;
            let per_n128 = (TRANSFORM_BYTES / one_n128_bytes).max(1);
            let mut band_offset = 0usize;
            for band in &staged.output_bands {
                ensure!(
                    !band.is_empty() && band.start % 128 == 0 && band.end % 128 == 0 && band.end <= global_n,
                    "{}: invalid FITQ 2.0 output band {band:?}",
                    staged.stem
                );
                let band_n128 = band.len() / 128;
                for nb0 in (0..band_n128).step_by(per_n128) {
                    let chunk_n128 = per_n128.min(band_n128 - nb0);
                    let chunk_n = chunk_n128 * 128;
                    let chunk_bytes = chunk_n128 * one_n128_bytes;
                    let row_start = band.start + nb0 * 128;
                    let row_end = row_start + chunk_n;
                    let rect = if is_plain8 {
                        Rect::from_fitq2_part(
                            snapshot,
                            &staged.weights_part,
                            global_k,
                            row_start..row_end,
                            staged.input_range.clone(),
                        )?
                    } else {
                        Rect::from_fitq2_part(
                            snapshot,
                            &staged.weights_part,
                            (global_n / 16) * tbytes,
                            (staged.input_range.start / 16)..(staged.input_range.end / 16),
                            (row_start / 16 * tbytes)..(row_end / 16 * tbytes),
                        )?
                    };
                    let dst = crate::shared::prefix::view(
                        payload.buffer,
                        band_offset + nb0 * one_n128_bytes,
                        chunk_bytes,
                    )?;
                    dense.step(
                        Step {
                            device: device.id,
                            rects: vec![rect],
                            jobs: vec![Job::Fitq2DenseTiles {
                                marker: staged.marker,
                                side: TrellisSide::Output,
                                rows: chunk_n,
                                cols: local_k,
                                dst,
                            }],
                        },
                        stream,
                    )?;
                }
                band_offset += band_n128 * one_n128_bytes;
            }
            ensure!(
                band_offset == staged.tiles_bytes,
                "{}: FITQ 2.0 output tiles offset {band_offset} != {}",
                staged.stem,
                staged.tiles_bytes
            );
        }
        TrellisSide::Input => {
            ensure!(
                staged.output_bands.len() == 1
                    && staged.output_bands[0] == (0..local_n)
                    && local_n == global_n,
                "{}: FITQ 2.0 input-split requires full output span 0..{global_n}",
                staged.stem
            );
            let one_k128_bytes = (local_n / 16)
                .checked_mul(128 / 16)
                .and_then(|t| t.checked_mul(tbytes))
                .context("FITQ 2.0 dense input K128 block overflow")?;
            let local_k128 = local_k / 128;
            let per_k128 = (TRANSFORM_BYTES / one_k128_bytes).max(1);
            for kb0 in (0..local_k128).step_by(per_k128) {
                let chunk_k128 = per_k128.min(local_k128 - kb0);
                let chunk_k = chunk_k128 * 128;
                let chunk_bytes = chunk_k128 * one_k128_bytes;
                let col_start = staged.input_range.start + kb0 * 128;
                let col_end = col_start + chunk_k;
                let rect = if is_plain8 {
                    Rect::from_fitq2_part(
                        snapshot,
                        &staged.weights_part,
                        global_k,
                        0..local_n,
                        col_start..col_end,
                    )?
                } else {
                    Rect::from_fitq2_part(
                        snapshot,
                        &staged.weights_part,
                        (global_n / 16) * tbytes,
                        (col_start / 16)..(col_end / 16),
                        0..(local_n / 16 * tbytes),
                    )?
                };
                let dst = crate::shared::prefix::view(
                    payload.buffer,
                    kb0 * one_k128_bytes,
                    chunk_bytes,
                )?;
                dense.step(
                    Step {
                        device: device.id,
                        rects: vec![rect],
                        jobs: vec![Job::Fitq2DenseTiles {
                            marker: staged.marker,
                            side: TrellisSide::Input,
                            rows: local_n,
                            cols: chunk_k,
                            dst,
                        }],
                    },
                    stream,
                )?;
            }
        }
    }

    // Trailing FP32 row scales `s_row` follow tiles directly in the payload owner.
    let mut srow_lands = Vec::with_capacity(staged.output_bands.len());
    let mut srow_bytes = 0usize;
    for band in &staged.output_bands {
        let rect = Rect::from_fitq2_part(
            snapshot,
            &staged.s_row_part,
            global_n * 4,
            0..1,
            (band.start * 4)..(band.end * 4),
        )?;
        let len = rect.bytes();
        srow_lands.push((rect, srow_bytes));
        srow_bytes += len;
    }
    ensure!(
        srow_bytes == staged.row_scales_bytes
            && staged.tiles_bytes + srow_bytes == payload.buffer.bytes,
        "{}: FITQ 2.0 s_row extent mismatch",
        staged.stem
    );
    let tail = crate::shared::prefix::view(payload.buffer, staged.tiles_bytes, srow_bytes)?;
    dense.operand(Operand {
        device: device.id,
        buffer: tail,
        lands: srow_lands,
        bytes: srow_bytes,
    })?;

    // Unpack 1-bit input signs to F16 `suh`.
    let in_len = usize::try_from(staged.in_signs_part.byte_length)?;
    let in_rect = Rect::from_fitq2_part(snapshot, &staged.in_signs_part, in_len, 0..1, 0..in_len)?;
    dense.step(
        Step {
            device: device.id,
            rects: vec![in_rect],
            jobs: vec![Job::Fitq2SignsF16 {
                range: staged.input_range.clone(),
                total: global_k,
                dst: suh.buffer,
            }],
        },
        stream,
    )?;

    // Unpack 1-bit output signs to F16 `svh` across all output bands in one step.
    let out_len = usize::try_from(staged.out_signs_part.byte_length)?;
    let out_rect = Rect::from_fitq2_part(snapshot, &staged.out_signs_part, out_len, 0..1, 0..out_len)?;
    let mut svh_jobs = Vec::with_capacity(staged.output_bands.len());
    let mut svh_offset = 0usize;
    for band in &staged.output_bands {
        let len = band.len() * 2;
        let dst = crate::shared::prefix::view(svh.buffer, svh_offset, len)?;
        svh_jobs.push(Job::Fitq2SignsF16 {
            range: band.clone(),
            total: global_n,
            dst,
        });
        svh_offset += len;
    }
    ensure!(
        svh_offset == svh.buffer.bytes,
        "{}: FITQ 2.0 svh extent mismatch",
        staged.stem
    );
    dense.step(
        Step {
            device: device.id,
            rects: vec![out_rect],
            jobs: svh_jobs,
        },
        stream,
    )?;

    ensure!(
        payload.buffer.bytes + suh.buffer.bytes + svh.buffer.bytes == staged.resident_bytes,
        "{}: FITQ 2.0 dense shard differs from admitted bytes",
        staged.stem
    );
    Ok(CoreWeights {
        payload,
        suh,
        svh,
        shape: staged.local_shape,
        side: staged.side,
        bits: staged.marker as usize,
        codebook: Exl3Codebook::FitqF32,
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
            if let Some(fitq2) = catalog.fitq2() {
                let side = side_for_split(split, ranks);
                let staged = if ranks == 1 && rank == 0 && side == TrellisSide::Output {
                    fitq2
                        .dense
                        .get(stem)
                        .cloned()
                        .with_context(|| format!("missing V4.1 FITQ 2.0 dense projection {stem}"))?
                } else {
                    let manifest = catalog
                        .fitq2_manifest()
                        .context("V4.1 FITQ 2.0 TP2 dense load requires full catalog manifest")?;
                    fitq2.dense_for_rank(manifest, stem, side, rank, ranks)?
                };
                return self.device.run(|| {
                    record_fitq2_dense_projection(
                        self.device,
                        catalog.snapshot(),
                        &staged,
                        &self.dense,
                        self.stream,
                        |name, bytes| weight_allocation(self.device, arena, name, bytes, tag),
                    )
                });
            }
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
    /// order on this loader's shared stream, and write the tables of their addresses. On error, drains the shared stream before
    /// any earlier slice allocation drops.
    pub fn load_grouped_wo_a_in(
        &self,
        catalog: &OfficialV41Catalog,
        prefix: &str,
        arena: Option<&DeviceWeightArena<'a>>,
        tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    ) -> Result<WoAWeights<'a>> {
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
        let slices = slices.try_into().ok().context("expected eight EXL3 wo_a slices")?;
        let wo_a = if catalog.fitq2().is_some() {
            WoAWeights::new_fitq2(self.device, slices)
        } else {
            weight_allocation(
                self.device,
                arena,
                &weight_layout::wo_a_tables_name(prefix),
                weight_layout::WO_A_TABLE_BYTES,
                tag,
            )
            .and_then(|tables| WoAWeights::new(self.device, slices, tables))
        };
        if wo_a.is_err() { let _ = self.drain_stream(); }
        wo_a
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
) -> Result<WoAWeights<'a>> {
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
    prefill_bytes: Option<usize>,
    a8_bytes: Option<usize>,
) -> Result<Projection<'a>> {
    let layout = super::v41_core_matrix::core_weight_layout_of("", weights);
    device.run(|| bind_projection(programs, &layout, rows, output_dtype, prefill_bytes, a8_bytes))
}

/// Bind on the current device. Pre-weight inventory uses the same policy and exact-row
/// programs as the lane, with the host Programs table retaining the loaded kernels.
pub(super) fn bind_projection<'a>(
    programs: &'a Programs<'a>,
    weights: &cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout,
    rows: usize,
    output_dtype: TrellisDType,
    prefill_bytes: Option<usize>,
    a8_bytes: Option<usize>,
) -> Result<Projection<'a>> {
    let side = match weights.side {
        TrellisSide::Output => 1,
        TrellisSide::Input => 2,
    };
    let book = weights.codebook.native_name(weights.bits);
    let policy = DenseTrellisPolicy::from_package_geometry_bits(
        programs, weights.shape[1], weights.shape[0], side, weights.width(), book,
    )?;
    let mut projection = Projection {
        program: DenseTrellisDispatch::load_base_only(programs, policy, rows, output_dtype)?,
    };
    if let Some(bytes) = prefill_bytes {
        projection.program.bind_a8(programs)
            .with_context(|| format!("V4.1 FITQ INT8 prefill {:?} side {side} {book}", weights.shape))?;
        ensure!(projection.program.a8_scratch_bytes().is_some_and(|need| need <= bytes),
            "V4.1 FITQ INT8 prefill {:?} exceeds admitted {bytes} bytes", weights.shape);
    }
    if let Some(bytes) = a8_bytes {
        projection.bind_a8_decode(programs)
            .with_context(|| format!("V4.1 FITQ INT8 decode {:?} side {side} {book}", weights.shape))?;
        ensure!(projection.program.a8_decode_scratch_bytes().is_some_and(|need| need <= bytes),
            "V4.1 FITQ INT8 decode {:?} exceeds admitted {bytes} bytes", weights.shape);
    }
    Ok(projection)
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

/// [`weights_inventory`] of the eight slices, and the MUL1 address tables when present.
pub fn wo_a_inventory(weights: &WoAWeights<'_>, stem: &str, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
    for (slice, weights) in weights.slices.iter().enumerate() { weights_inventory(weights, &format!("{stem}.slice.{slice}"), inventory)?; }
    if let Some(tables) = weights.tables() {
        tables.inventory(inventory, &weight_layout::wo_a_tables_name(stem))?;
    }
    Ok(())
}

/// Resident weight buffers in decode read order for L2 prefetch.
pub fn weights_decode_reads(weights: &CoreWeights<'_>) -> [CuteafdDeviceBuffer; 3] {
    [weights.payload.buffer, weights.suh.buffer, weights.svh.buffer]
}

/// Total device bytes held by one [`CoreWeights`] owner (`trellis + suh + svh`).
pub fn weights_bytes(weights: &CoreWeights<'_>) -> usize {
    weights.payload.buffer.bytes + weights.suh.buffer.bytes + weights.svh.buffer.bytes
}

/// Verify two [`CoreWeights`] share the exact same geometry, side, codebook, and device
/// (plus exact `bits` for MUL1; standalone FITQ 2.0 permits mixed dense bitwidths across layers
/// over the same invariant `ProjectionScratch`).
pub fn ensure_compatible_weights(a: &CoreWeights<'_>, b: &CoreWeights<'_>, label: &str) -> Result<()> {
    let bits_ok = (a.codebook.is_fitq() && b.codebook.is_fitq()) || a.bits == b.bits;
    ensure!(
        a.shape == b.shape
            && a.side == b.side
            && bits_ok
            && a.codebook == b.codebook
            && a.payload.buffer.device_id == b.payload.buffer.device_id,
        "{label}: rebound dense trellis weights differ in geometry, width, codebook, or device"
    );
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
    pub wo_a: WoAWeights<'a>,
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
            wo_a_inventory(&s.wo_a, &format!("mtp.{stage}.attn.wo_a"), inventory)?;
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
    use crate::families::deepseek_v41::v41_core_matrix::{CoreMatrix, CoreScratch, Step};
    use cuteafd_loader_deepseek::serving_capacity::v41_routes::Rows;
    use crate::shared::memory::{device::Allocation, Tag};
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
    fn core_weight_layout_matches_mia_shapes_for_tp1_and_tp2() -> Result<()> {
        let check = |stem: &str, shape: [usize; 2], bits: usize, split: CoreSplit, rank: usize, ranks: usize, expected_shape: [usize; 2], expected_side: TrellisSide| -> Result<()> {
            let proj = CoreProjection {
                stem: stem.into(),
                shape,
                stored_outputs: shape[0],
                bits,
                codebook: Exl3Codebook::Mul1,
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
    /// CPU decoder cross-check test and the SM120 GPU `wo_a` oracle.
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

    /// Every `wo_a` route on an SM120 at the widths V4.1 stores: K5 in the backbone, K4 and K3 in the drafter,
    /// which only decodes: no package has prefill programs of those two.
    ///
    /// Needs `CUTEAFD_NATIVE_LIBRARY` and `CUTEAFD_PROGRAM_MANIFEST` (or an installed `/opt/cuteafd/share/PROGRAMS.json`):
    /// `cargo test -p cuteafd-family-deepseek-v41 --lib wo_a_gpu_matches_decoded_reference_on_every_route -- --ignored --nocapture`
    #[test]
    #[ignore = "requires SM120 GPU with V4.1's own dense-trellis programs"]
    fn wo_a_gpu_matches_decoded_reference_on_every_route() -> Result<()> {
        let lib_path = std::env::var("CUTEAFD_NATIVE_LIBRARY")
            .unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
        // SAFETY: integration test loads operator-supplied or installed native library.
        let library = unsafe { NativeLibrary::load(Path::new(&lib_path))? };
        let programs = open_programs(&library)?;
        for (bits, prefills) in [(5, true), (4, false), (3, false)] { check_wo_a(&library, &programs, bits, prefills).with_context(|| format!("K{bits}"))?; }
        Ok(())
    }

    /// GPU oracle of [`CoreMatrix::launch_wo_a`], over one scratch that starts as garbage, through decode, prefill (of an owner
    /// that `prefills`) and back:
    /// - 8 distinguishable MUL1 `[1024, 4096]` slices (distinct trellis patterns, `suh`, `svh`)
    /// - Nonzero distinct positions with non-trivial RoPE angles in dims `448..512`
    /// - Compares every row against an independent host decoded reference (inverse RoPE + MUL1); the rows repeat in threes
    /// - Proves `input` is not mutated in place, and that the counters are zero after every launch
    /// - Captures each into a CUDA graph, zeroes output, replays, and asserts bit-exactness
    /// - Negative controls verify swapped slices AND flipped RoPE sign both fail the reference bar.
    fn check_wo_a(library: &NativeLibrary, programs: &Programs<'_>, bits: usize, prefills: bool) -> Result<()> {
        // Decode up to 128 rows, then chunks of 768 on 16 bits, then unpacked weights. 769 to 895 and 1537 to 1663 rows leave
        // a last chunk of fewer than 128.
        const ROUTE_ROWS: [usize; 13] = [3, 17, 128, 129, 769, 847, 895, 1023, 1537, 1663, 2048, 3, 128];
        use crate::families::deepseek_v41::v41_tensors::f16_bits_to_f32;
        use cuteafd_core::DType;
        use cuteafd_loader_io::formats::exl3_storage::exl3_module;
        use cuteafd_loader_io::{LoadedTensor, SafetensorsTensorMetadata};

        let device = Device { library, id: 0 };
        library.cuda_set_device(0)?;
        // Different rows; wider launches repeat them.
        let rows = 3;
        let positions = [7, 42, 137];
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

        // Allocate GPU buffers, tables and one scratch for every route.
        let (widest, tag) = (*ROUTE_ROWS.iter().max().unwrap(), Tag::workspace("v41/test-wo-a"));
        let wo_a = WoAWeights::new(device, gpu_slices, Allocation::new(device, weight_layout::WO_A_TABLE_BYTES, tag)?)?;
        let shared = CoreScratch::new(library, &[wo_a.matrix()?], Rows { prefill: if prefills { widest } else { 0 }, ..Rows::lane(widest, Step::Decode) }, tag)?;
        library.copy_h2d(shared.scratch(), &vec![0xa5u8; shared.scratch().bytes])?;
        let matrix = CoreMatrix::wo_a(programs, &wo_a, &shared)?;
        let d_input = Allocation::new(device, widest * 65536, tag)?;
        let d_freq = Allocation::new(device, widest * 256, tag)?;
        let d_out = Allocation::new(device, widest * 16384, tag)?;
        let repeated = |bytes: &[u8], row: usize| (0..widest).flat_map(|r| &bytes[r % rows * row..][..row]).copied().collect::<Vec<u8>>();
        let (input_bytes, freq_bytes) = (repeated(&input_bytes, 65536), repeated(&freq_bytes, 256));
        library.copy_h2d(d_input.buffer, &input_bytes)?;
        library.copy_h2d(d_freq.buffer, &freq_bytes)?;
        let stream = device.run(|| library.cuda_stream_create())?;

        let run_res = (|| -> Result<()> {
            let read = |buffer: CuteafdDeviceBuffer, bytes: usize| -> Result<Vec<u8>> {
                let mut host = vec![0u8; bytes];
                library.copy_d2h_quiescent(&mut host, crate::shared::prefix::view(buffer, 0, bytes)?)?;
                Ok(host)
            };
            let zero_counters = |rows: usize| -> Result<()> {
                let counters = shared.counters()?;
                ensure!(read(counters, counters.bytes)?.iter().all(|&byte| byte == 0), "{rows} rows left counters behind");
                Ok(())
            };
            // Decode steps of more than 128 rows run in pieces, so their first rows are those of a narrower step.
            let mut decoded = Vec::<u8>::new();
            for (rows, decode) in ROUTE_ROWS.into_iter().flat_map(|rows| [(rows, true), (rows, false)])
                .filter(|&(_, decode)| decode || prefills) {
                // SAFETY: every buffer holds `widest` rows and outlives the drained stream.
                let launch = || unsafe { matrix.launch_wo_a(rows, d_input.buffer, d_freq.buffer, &wo_a, d_out.buffer, stream) };
                // Rows a launch skips must not keep the values of an earlier one: NaN.
                let stale = [0xc0u8, 0x7f].repeat(rows * 8192);
                let clear = || library.copy_h2d(crate::shared::prefix::view(d_out.buffer, 0, stale.len())?, &stale);
                // 1. Eager launch.
                matrix.begin_step(stream, if decode { Step::Decode } else { Step::Prefill });
                clear()?;
                launch()?;
                unsafe { library.cuda_stream_synchronize(stream)?; }
                let eager = read(d_out.buffer, rows * 16384)?;
                ensure!(read(d_input.buffer, input_bytes.len())? == input_bytes, "wo_a changed its input at {rows} rows");
                zero_counters(rows)?;
                for repeat in 1..if decode { 1 } else { 40 } {
                    clear()?;
                    launch()?;
                    unsafe { library.cuda_stream_synchronize(stream)?; }
                    ensure!(read(d_out.buffer, rows * 16384)? == eager, "{rows} rows: repeat {repeat} differs");
                    zero_counters(rows)?;
                }
                if decode {
                    let common = decoded.len().min(eager.len());
                    ensure!(eager[..common] == decoded[..common], "a decoded row depends on the {rows} rows of its step");
                    if eager.len() > decoded.len() { decoded = eager.clone(); }
                }

                // 2. CUDA graph capture + zero output + replay.
                unsafe { library.cuda_graph_begin_capture(stream)?; }
                launch()?;
                // Decode is a single launch; the engine's own captures refuse so small a graph.
                let exec = unsafe { library.cuda_graph_end_capture_for_test(stream)? };
                let replayed = (|| -> Result<Vec<u8>> {
                    library.copy_h2d(d_out.buffer, &vec![0u8; d_out.buffer.bytes])?;
                    unsafe {
                        library.cuda_graph_launch(exec, stream)?;
                        library.cuda_stream_synchronize(stream)?;
                    }
                    read(d_out.buffer, rows * 16384)
                })();
                unsafe { library.cuda_graph_exec_destroy(exec)? };
                ensure!(replayed? == eager, "graph replay differs from the eager output at {rows} rows");
                zero_counters(rows)?;

                let actual: Vec<f32> = eager.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                ensure!(actual.iter().all(|v| v.is_finite()), "{rows} rows: non-finite output");
                let worst = actual.chunks_exact(8192).enumerate()
                    .map(|(row, values)| rel_l2(values, &expected[row % 3 * 8192..][..8192])).fold(0.0, f64::max);
                println!("wo_a K{bits} {rows} rows: worst relative L2 of a row {worst:.6}");
                ensure!(worst < 0.02, "{rows} rows: relative L2 {worst:.6} against the decoded reference");
            }
            Ok(())
        })();
        let drained = device.run(|| unsafe {
            let sync = library.cuda_stream_synchronize(stream);
            let destroy = library.cuda_stream_destroy(stream);
            sync.and(destroy)
        });
        drained.and(run_res)
    }
}
