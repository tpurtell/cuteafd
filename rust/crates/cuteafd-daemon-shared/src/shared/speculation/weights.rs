//! Header-only drafter sources and bounded dense load records, shared by block drafters.
use crate::shared::{experts::rtx::dense::{DenseLoad, Finish, Job, Operand, Rect, Step, STEP_BYTES},
    fp8_linear::{Fp8Scales, Fp8Weight}, memory::{DeviceAllocation, device::{Allocation, Device}}};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_io::{read_safetensors_metadata, SafetensorsTensorMetadata};
use std::{borrow::Cow, collections::HashMap, ffi::c_void, path::{Path, PathBuf}};
use crate::shared::memory::Tag;

pub use cuteafd_loader_plan::draft_physical::{
    ShardAxis, gqa_weight_recipe, gqa_weight_recipe_with_kind,
    gqa_checkpoint_arena_requests as gqa_arena_requests,
    mla_weight_recipe, mla_checkpoint_arena_requests as mla_arena_requests, absorb_geometry,
};

fn shard(rect: Rect, axis: ShardAxis, rank: usize, ranks: usize) -> Result<Rect> {
    shard_with_col_unit(rect, axis, rank, ranks, 2)
}

fn shard_with_col_unit(
    mut rect: Rect,
    axis: ShardAxis,
    rank: usize,
    ranks: usize,
    col_unit_bytes: usize,
) -> Result<Rect> {
    ensure!(matches!(ranks, 1 | 2) && rank < ranks, "drafter shard rank {rank} of {ranks}");
    let range = match axis { ShardAxis::Rows => &mut rect.rows, ShardAxis::Columns => &mut rect.cols };
    let units = match axis { ShardAxis::Rows => 1, ShardAxis::Columns => col_unit_bytes };
    ensure!(units > 0 && range.len() % (ranks * units) == 0,
        "{}: drafter shard cuts an indivisible {units}-byte unit", rect.name);
    let local = range.len() / ranks;
    let start = range.start + rank * local;
    *range = start..start + local;
    Ok(rect)
}

/// Rows of the q/k projections and entries of the q/k norms that land in another order than the checkpoint stores
/// them: each head's dimensions in [`GlmDflashConfig::rope_source`] order, one row or one entry per rectangle.
/// The kernels then rotate the pairs the checkpoint was trained with.
pub struct RowOrder {
    matrices: std::collections::HashSet<String>,
    vectors: std::collections::HashSet<String>,
    order: Vec<usize>,
}

impl RowOrder {
    pub fn rope(cfg: &cuteafd_loader_plan::draft_physical::GlmDflashConfig) -> Option<Self> {
        let (matrices, vectors) = cfg.rope_ordered()?;
        Some(Self { matrices: matrices.into_iter().collect(), vectors: vectors.into_iter().collect(),
            order: (0..cfg.head_dim).map(|i| cfg.rope_source(i)).collect() })
    }

    fn touches(&self, name: &str) -> bool { self.matrices.contains(name) || self.vectors.contains(name) }

    /// `rect` as the rectangles that land in its place, in landing order. A rank's row shard holds whole heads.
    fn apply(&self, rect: Rect) -> Result<Vec<Rect>> {
        let dim = self.order.len();
        if self.matrices.contains(&rect.name) {
            ensure!(rect.rows.start % dim == 0 && rect.rows.len() % dim == 0,
                "{}: rows {:?} do not hold whole {dim}-wide heads", rect.name, rect.rows);
            Ok((0..rect.rows.len()).map(|row| {
                let source = row / dim * dim + self.order[row % dim];
                rect.sub(source..source + 1)
            }).collect())
        } else if self.vectors.contains(&rect.name) {
            ensure!(rect.rows.len() == 1 && rect.width() == 2 * dim,
                "{}: not one BF16 norm vector of {dim} entries", rect.name);
            Ok(self.order.iter().map(|&source| {
                let at = rect.cols.start + 2 * source;
                Rect { cols: at..at + 2, ..rect.clone() }
            }).collect())
        } else {
            Ok(vec![rect])
        }
    }
}

/// The checkpoint names of `rects` joined by `+`, each run of rectangles of one tensor named once.
fn joined_names(rects: &[Rect]) -> String {
    let mut names: Vec<&str> = rects.iter().map(|rect| rect.name.as_str()).collect();
    names.dedup();
    names.join("+")
}

fn prefetched_rect<'b>(bytes: &'b [u8], base: usize, rect: &Rect) -> Result<Cow<'b, [u8]>> {
    let start = base.checked_add(rect.rows.start.checked_mul(rect.row_bytes)
        .context("drafter prefetched row overflow")?).context("drafter prefetched extent overflow")?;
    let end = base.checked_add(rect.rows.end.checked_mul(rect.row_bytes)
        .context("drafter prefetched row overflow")?).context("drafter prefetched extent overflow")?;
    ensure!(!rect.rows.is_empty() && !rect.cols.is_empty() && rect.cols.end <= rect.row_bytes,
        "{}: invalid prefetched rectangle", rect.name);
    let rows = bytes.get(start..end).context("drafter tensor lies past prefetched source")?;
    if rect.width() == rect.row_bytes { return Ok(Cow::Borrowed(rows)); }
    let mut out = Vec::with_capacity(rect.bytes());
    for row in rows.chunks_exact(rect.row_bytes) { out.extend_from_slice(&row[rect.cols.clone()]); }
    Ok(Cow::Owned(out))
}

pub struct Source {
    path: PathBuf,
    tensors: HashMap<String, SafetensorsTensorMetadata>,
    file_bytes: u64,
    indexed: Option<cuteafd_loader_placement::plan::Checkpoint>,
}

impl Source {
    pub fn open(snapshot: &Path) -> Result<Self> {
        if snapshot.join("model.safetensors").is_file() {
            return Self::open_file(&snapshot.join("model.safetensors"));
        }
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(snapshot)?;
        let tensors = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.meta.clone())).collect();
        Ok(Self { path: snapshot.to_owned(), tensors, file_bytes: 0, indexed: Some(checkpoint) })
    }

    pub fn open_file(path: &Path) -> Result<Self> {
        let path = path.canonicalize()?;
        let tensors = read_safetensors_metadata(&path)?.into_iter().map(|t| (t.name.clone(), t)).collect();
        let file_bytes = std::fs::metadata(&path)?.len();
        Ok(Self { path, tensors, file_bytes, indexed: None })
    }

    fn parts(&self, parts: &[(&str, usize)], cols: usize) -> Result<Vec<Rect>> {
        parts.iter().map(|(name, rows)| self.rect(name, &[*rows, cols])).collect()
    }

    pub fn rect(&self, name: &str, shape: &[usize]) -> Result<Rect> {
        self.native_rect(name, shape, DType::Bf16)
    }

    pub fn native_rect(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Rect> {
        let tensor = self.tensors.get(name).with_context(|| format!("drafter checkpoint has no {name}"))?;
        ensure!(tensor.dtype == dtype, "{name}: expected {dtype:?}, found {:?}", tensor.dtype);
        let width = match dtype { DType::Bf16 => 2, DType::F8E4M3 | DType::U8 => 1, DType::F32 => 4,
            _ => anyhow::bail!("unsupported native drafter encoding {dtype:?}") };
        let bytes = shape.iter().try_fold(width, |n: usize, &d| n.checked_mul(d))
            .with_context(|| format!("{name}: native tensor byte count overflow"))?;
        ensure!(tensor.shape == shape && tensor.byte_length == bytes as u64,
            "{name}: shape {:?}/{} bytes, expected {dtype:?} {shape:?}/{bytes} bytes", tensor.shape, tensor.byte_length);
        if let Some(checkpoint) = &self.indexed {
            return Rect::tensor(checkpoint, name, None, None);
        }
        ensure!(tensor.byte_offset.checked_add(tensor.byte_length).is_some_and(|end| end <= self.file_bytes),
            "{name} lies past the drafter checkpoint file");
        let rows = if shape.len() >= 2 { shape[0] } else { 1 };
        ensure!(rows > 0 && bytes > 0 && bytes % rows == 0, "{name}: invalid tensor row extent");
        Ok(Rect { name: name.into(), path: self.path.clone(), base: tensor.byte_offset,
            row_bytes: bytes / rows, rows: 0..rows, cols: 0..bytes / rows })
    }

    pub fn f32_scalar_rect(&self, name: &str) -> Result<Rect> {
        let tensor = self.tensors.get(name).with_context(|| format!("drafter checkpoint has no {name}"))?;
        ensure!(tensor.dtype == DType::F32, "{name}: expected F32 scalar, found {:?}", tensor.dtype);
        ensure!(
            (tensor.shape.is_empty() || tensor.shape == [1]) && tensor.byte_length == 4,
            "{name}: shape {:?}/{} bytes, expected scalar F32 ([] or [1], 4 bytes)",
            tensor.shape,
            tensor.byte_length
        );
        if let Some(checkpoint) = &self.indexed {
            return Rect::tensor(checkpoint, name, None, None);
        }
        ensure!(
            tensor.byte_offset.checked_add(tensor.byte_length).is_some_and(|end| end <= self.file_bytes),
            "{name} lies past the drafter checkpoint file"
        );
        Ok(Rect {
            name: name.into(),
            path: self.path.clone(),
            base: tensor.byte_offset,
            row_bytes: 4,
            rows: 0..1,
            cols: 0..4,
        })
    }

    pub fn validate_gqa(
        &self,
        cfg: &cuteafd_loader_plan::draft_physical::GlmDflashConfig,
        representation: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation,
    ) -> Result<()> {
        use cuteafd_loader_plan::draft_representation::{
            gqa_matrix_storage, GlmDraftRepresentation, GqaMatrixStorage,
        };
        if representation != GlmDraftRepresentation::Nvfp4W4a16 {
            for (name, shape) in cfg.tensor_shapes() {
                self.rect(&name, &shape)?;
            }
            return Ok(());
        }
        gqa_weight_recipe_with_kind(
            cfg,
            0,
            1,
            |name, shape| {
                self.rect(name, shape)?;
                Ok(())
            },
            |parts, cols, _axis, kind| {
                match gqa_matrix_storage(representation, kind) {
                    GqaMatrixStorage::Bf16 => {
                        for &(name, part_rows) in parts {
                            self.rect(name, &[part_rows, cols])?;
                        }
                    }
                    GqaMatrixStorage::Nvfp4W4a16 => {
                        ensure!(cols > 0 && cols % 128 == 0, "NVFP4 W4A16 matrix K={cols} must be a positive multiple of 128");
                        for &(name, part_rows) in parts {
                            let stem = name.strip_suffix(".weight")
                                .with_context(|| format!("{name}: expected .weight suffix for NVFP4 matrix"))?;
                            self.native_rect(name, &[part_rows, cols / 2], DType::U8)?;
                            self.native_rect(&format!("{stem}.weight_scale"), &[part_rows, cols / 16], DType::F8E4M3)?;
                            self.f32_scalar_rect(&format!("{stem}.weight_scale_2"))?;
                            ensure!(
                                !self.tensors.contains_key(&format!("{stem}.input_scale")),
                                "{stem}.input_scale: W4A16_NVFP4 drafter does not accept W4A4 input_scale"
                            );
                        }
                    }
                    GqaMatrixStorage::Fp8 => unreachable!("Nvfp4W4a16 never selects Fp8 storage"),
                }
                Ok(())
            },
        )?;
        Ok(())
    }
}

/// One logical row partition inside an [`Nvfp4Weight`].
///
/// When concatenated sibling matrices (`q/k/v` or `gate/up`) share bit-identical
/// 4-byte `weight_scale_2` payloads at load time, they collapse to a single fused
/// partition covering `0..rows` with `scale2_byte_offset = 0`. If sibling
/// `weight_scale_2` payloads differ, each sibling keeps its own 4-byte slot in the
/// 256-byte `weight_scale_2` allocation and launches directly into its output slice
/// via `out_stride` (zero staging copies, identical arena footprint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4Part {
    pub row_offset: usize,
    pub rows: usize,
    pub scale2_byte_offset: usize,
}

/// Checked byte offsets for one `nvfp4_w4a16_linear` kernel launch covering a row slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4LaunchSlice {
    pub weight_byte_offset: usize,
    pub scale_byte_offset: usize,
    pub scale2_byte_offset: usize,
    pub out_byte_offset: usize,
    pub n: usize,
}

/// Validate and visit exact packed weight (`first * (k / 2)`), group-scale (`first * (k / 16)`),
/// scalar `weight_scale_2`, and BF16 output byte offsets for `rows[first..first + n]` with zero
/// heap allocation. Always validates complete contiguous coverage before invoking `visit`.
pub fn visit_nvfp4_slices(
    parts: &[Nvfp4Part],
    total_rows: usize,
    k: usize,
    first: usize,
    n: usize,
    mut visit: impl FnMut(Nvfp4LaunchSlice) -> Result<()>,
) -> Result<()> {
    ensure!(k > 0 && k % 128 == 0, "NVFP4 W4A16 K={k} must be a positive multiple of 128");
    ensure!(
        n > 0 && first.checked_add(n).is_some_and(|end| end <= total_rows),
        "NVFP4 W4A16 row slice {first}..+{n} outside {total_rows} rows"
    );
    ensure!(!parts.is_empty(), "NVFP4 W4A16 weight has no parts");
    let weight_row_bytes = k / 2;
    let scale_row_bytes = k / 16;
    let end = first + n;
    // Common fused fast path: one partition covering the whole matrix.
    if let [part] = parts {
        ensure!(
            part.row_offset == 0 && part.rows == total_rows,
            "NVFP4 weight single part {}..+{} does not cover 0..{total_rows}",
            part.row_offset,
            part.rows
        );
        let weight_byte_offset = first
            .checked_mul(weight_row_bytes)
            .context("NVFP4 weight byte offset overflow")?;
        let scale_byte_offset = first
            .checked_mul(scale_row_bytes)
            .context("NVFP4 scale byte offset overflow")?;
        return visit(Nvfp4LaunchSlice {
            weight_byte_offset,
            scale_byte_offset,
            scale2_byte_offset: part.scale2_byte_offset,
            out_byte_offset: 0,
            n,
        });
    }
    // Multi-part path: validate complete contiguous coverage and arithmetic before visiting.
    let mut covered = first;
    for part in parts {
        let part_end = part.row_offset.checked_add(part.rows).context("NVFP4 part row overflow")?;
        let lo = first.max(part.row_offset);
        let hi = end.min(part_end);
        if lo < hi {
            ensure!(lo == covered, "NVFP4 weight parts have a gap or overlap at row {lo}");
            lo.checked_mul(weight_row_bytes)
                .context("NVFP4 weight byte offset overflow")?;
            lo.checked_mul(scale_row_bytes)
                .context("NVFP4 scale byte offset overflow")?;
            (lo - first)
                .checked_mul(2)
                .context("NVFP4 output byte offset overflow")?;
            covered = hi;
        }
    }
    ensure!(covered == end, "NVFP4 weight parts did not cover requested slice {first}..{end}");
    for part in parts {
        let part_end = part.row_offset + part.rows;
        let lo = first.max(part.row_offset);
        let hi = end.min(part_end);
        if lo < hi {
            visit(Nvfp4LaunchSlice {
                weight_byte_offset: lo * weight_row_bytes,
                scale_byte_offset: lo * scale_row_bytes,
                scale2_byte_offset: part.scale2_byte_offset,
                out_byte_offset: (lo - first) * 2,
                n: hi - lo,
            })?;
        }
    }
    Ok(())
}

/// Collect checked [`Nvfp4LaunchSlice`] plans for `rows[first..first + n]`.
pub fn plan_nvfp4_slices(
    parts: &[Nvfp4Part],
    total_rows: usize,
    k: usize,
    first: usize,
    n: usize,
) -> Result<Vec<Nvfp4LaunchSlice>> {
    let mut slices = Vec::with_capacity(parts.len());
    visit_nvfp4_slices(parts, total_rows, k, first, n, |slice| {
        slices.push(slice);
        Ok(())
    })?;
    Ok(slices)
}

/// Persistent quantized ModelOpt `W4A16_NVFP4` matrix straight from safetensors
/// (zero host repack, zero expanded weight cache, zero runtime scratch).
pub struct Nvfp4Weight<'a> {
    pub weight: DeviceAllocation<'a>,
    pub weight_scale: DeviceAllocation<'a>,
    pub weight_scale_2: DeviceAllocation<'a>,
    pub rows: usize,
    pub cols: usize,
    pub parts: Vec<Nvfp4Part>,
}

impl Nvfp4Weight<'_> {
    pub fn inventory(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        self.weight.inventory(inventory, &format!("{name}.weight"))?;
        self.weight_scale.inventory(inventory, &format!("{name}.weight_scale"))?;
        self.weight_scale_2.inventory(inventory, &format!("{name}.weight_scale_2"))?;
        Ok(())
    }

    pub fn is_fused(&self) -> bool {
        self.parts.len() == 1
    }

    pub fn buffers(&self) -> (CuteafdDeviceBuffer, CuteafdDeviceBuffer, CuteafdDeviceBuffer) {
        (self.weight.buffer, self.weight_scale.buffer, self.weight_scale_2.buffer)
    }

    /// Launch eager (`live_rows_ptr = null`) or bucketed live-rows (`live_rows_ptr != null`)
    /// `W4A16_NVFP4` projection over output rows `first..first + n`.
    ///
    /// # Safety
    /// `x` (`[rows, k]` BF16) and `out` (`[rows, n]` BF16) are non-overlapping device
    /// buffers on `stream`'s device surviving all queued work; a non-null `live_rows_ptr`
    /// points to a 4-byte-aligned device `u32 <= rows` surviving all queued/graphed replays.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_rows(
        &self,
        program: &cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear<'_>,
        x: *const c_void,
        first: usize,
        out: *mut c_void,
        rows: usize,
        k: usize,
        n: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            k == self.cols,
            "NVFP4 W4A16 weight input width {} differs from call K={k}",
            self.cols
        );
        let check_slice_bounds = |slice: Nvfp4LaunchSlice| -> Result<()> {
            ensure!(
                slice.weight_byte_offset.checked_add(slice.n * (k / 2)).is_some_and(|e| e <= self.weight.buffer.bytes)
                    && slice.scale_byte_offset.checked_add(slice.n * (k / 16)).is_some_and(|e| e <= self.weight_scale.buffer.bytes)
                    && slice.scale2_byte_offset.checked_add(4).is_some_and(|e| e <= self.weight_scale_2.buffer.bytes),
                "NVFP4 W4A16 slice exceeds allocated weight buffers"
            );
            Ok(())
        };
        if self.parts.len() > 1 {
            // Fail closed on any out-of-bounds slice before dispatching the first launch.
            visit_nvfp4_slices(&self.parts, self.rows, k, first, n, check_slice_bounds)?;
        }
        let w_base = self.weight.buffer.ptr.cast::<u8>();
        let s_base = self.weight_scale.buffer.ptr.cast::<u8>();
        let s2_base = self.weight_scale_2.buffer.ptr.cast::<u8>();
        let o_base = out.cast::<u8>();
        visit_nvfp4_slices(&self.parts, self.rows, k, first, n, |slice| {
            if self.parts.len() == 1 {
                check_slice_bounds(slice)?;
            }
            // SAFETY: offsets and byte ranges were checked against the retained weight allocations above.
            let w_ptr = unsafe { w_base.add(slice.weight_byte_offset) }.cast();
            let s_ptr = unsafe { s_base.add(slice.scale_byte_offset) }.cast();
            let s2_ptr = unsafe { s2_base.add(slice.scale2_byte_offset) }.cast();
            let o_ptr = unsafe { o_base.add(slice.out_byte_offset) }.cast();
            // SAFETY: forwarded caller contract; `out_stride = n` writes directly into `[rows, n]`.
            unsafe {
                program.launch_live(
                    x,
                    w_ptr,
                    s_ptr,
                    s2_ptr,
                    o_ptr,
                    rows,
                    k,
                    slice.n,
                    n,
                    live_rows_ptr,
                    stream,
                )?;
            }
            Ok(())
        })
    }
}

/// One resident representation; FP8 conversion stages bounded source windows,
/// NVFP4 consumes raw safetensors directly with zero expanded weight cache.
pub enum Weight<'a> {
    Bf16(DeviceAllocation<'a>),
    Fp8(Fp8Weight<'a>),
    Nvfp4(Nvfp4Weight<'a>),
}

impl Weight<'_> {
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        match self {
            Self::Bf16(owner) => owner.inventory(inventory, name),
            Self::Fp8(owner) => owner.inventory(inventory, name),
            Self::Nvfp4(owner) => owner.inventory(inventory, name),
        }
    }
}

/// Row-major E4M3 operands for native MLA wrappers, distinct from the legacy
/// MMA-fragment-packed FP8 linear weights. Scales live in the same weight arena.
pub struct MlaFp8Matrix<'a> {
    pub values: DeviceAllocation<'a>,
    pub scales: DeviceAllocation<'a>,
}

pub enum MlaMatrix<'a> { Bf16(DeviceAllocation<'a>), Fp8(MlaFp8Matrix<'a>) }
impl<'a> MlaMatrix<'a> {
    pub fn into_parts(self) -> (DeviceAllocation<'a>, Option<DeviceAllocation<'a>>) {
        match self { Self::Bf16(values) => (values, None), Self::Fp8(matrix) => (matrix.values, Some(matrix.scales)) }
    }
}

/// One projection dispatch shared by block backbones; storage stays with its owner.
pub trait Projection {
    /// # Safety
    /// The device spans hold BF16 [rows,k] input and [rows,n] output, do not
    /// overlap, and survive all queued work on `stream`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn project(&self, x: *const c_void, first: usize, out: *mut c_void,
        rows: usize, k: usize, n: usize, stream: *mut c_void) -> Result<()>;
}

pub struct LegacyProjection<'w, 'a> {
    pub weight: &'w Weight<'a>,
    pub library: &'a NativeLibrary,
    pub programs: &'w cuteafd_ffi::draft_projection::DraftProjections<'a>,
    pub nvfp4: Option<&'w cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear<'a>>,
    pub scratch: Option<&'w DeviceAllocation<'a>>,
    pub mode: crate::shared::fp8_linear::Fp8Rows,
}

impl LegacyProjection<'_, '_> {
    /// Launch eager (`live_rows_ptr = null`) or bucketed live-rows (`live_rows_ptr != null`)
    /// projection for BF16 or NVFP4 weights (FP8 supports exact rows only).
    ///
    /// # Safety
    /// As [`Projection::project`], plus any non-null `live_rows_ptr` is a 4-byte-aligned
    /// device `u32 <= rows` surviving all queued/graphed replays.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn project_live(
        &self,
        x: *const c_void,
        first: usize,
        out: *mut c_void,
        rows: usize,
        k: usize,
        n: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        match self.weight {
            Weight::Bf16(weight) => {
                // SAFETY: the caller retains input/output and the selected weight rows.
                let source = unsafe { weight.buffer.ptr.cast::<u8>().add(first * k * 2) }.cast();
                if live_rows_ptr.is_null() {
                    // SAFETY: the selected matrix and spans satisfy the caller's contract.
                    unsafe { Ok(self.programs.launch(x, source, out, rows, k, n, stream)?) }
                } else {
                    let out_buf = CuteafdDeviceBuffer {
                        ptr: out,
                        bytes: rows.checked_mul(n).and_then(|v| v.checked_mul(2)).context("BF16 projection out overflow")?,
                        device_id: weight.buffer.device_id,
                        flags: 0,
                    };
                    // SAFETY: the selected matrix, spans, and live_rows_ptr satisfy the caller's contract.
                    unsafe { Ok(self.programs.launch_live(x, source, out_buf, rows, k, n, live_rows_ptr, stream)?) }
                }
            }
            Weight::Fp8(weight) => {
                ensure!(live_rows_ptr.is_null(), "FP8 legacy draft projection has no live_rows_ptr twin");
                let scratch = self.scratch.context("FP8 dSpark scratch was not admitted")?;
                // SAFETY: mode and scratch capacity were checked during admission.
                unsafe {
                    weight.apply_rows(self.library, x, out, false, rows, first, n, scratch, stream, self.mode)
                }
            }
            Weight::Nvfp4(weight) => {
                let program = self.nvfp4.context("NVFP4 W4A16 linear program was not admitted")?;
                // SAFETY: caller's contract; `apply_rows` shifts both weight and weight_scale for `first > 0`.
                unsafe { weight.apply_rows(program, x, first, out, rows, k, n, live_rows_ptr, stream) }
            }
        }
    }
}

impl Projection for LegacyProjection<'_, '_> {
    unsafe fn project(&self, x: *const c_void, first: usize, out: *mut c_void,
        rows: usize, k: usize, n: usize, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract with null `live_rows_ptr` (exact-row dispatch).
        unsafe { self.project_live(x, first, out, rows, k, n, std::ptr::null(), stream) }
    }
}

/// Serial native MXFP8 projections reuse one admitted record/output owner.
/// Inputs are copied to its stable producer destination before quantization.
pub struct NativeProjectionWorkspace<'a> {
    library: &'a NativeLibrary,
    activation: DeviceAllocation<'a>,
    inputs: DeviceAllocation<'a>,
    records: DeviceAllocation<'a>,
    output: DeviceAllocation<'a>,
    rows: usize,
    width: usize,
}

impl<'a> NativeProjectionWorkspace<'a> {
    pub fn bytes(shapes: &[(usize, usize)], rows: usize) -> Result<[usize; 4]> {
        ensure!(!shapes.is_empty() && (1..=4096).contains(&rows), "invalid native draft projection admission");
        let mut sizes = [0usize, 8, 0, 0];
        for &(k, n) in shapes {
            ensure!(k > 0 && k % 128 == 0 && n > 0 && n % 32 == 0, "invalid native draft MXFP8 geometry");
            sizes[0] = sizes[0].max(rows.checked_mul(k.max(n)).and_then(|n| n.checked_mul(2)).context("draft activation overflow")?);
            sizes[2] = sizes[2].max(rows.div_ceil(16).checked_mul(k / 32)
                .and_then(|n| n.checked_mul(528)).context("draft MXFP8 records overflow")?);
            sizes[3] = sizes[3].max(rows.checked_mul(n).and_then(|n| n.checked_mul(4)).context("draft output overflow")?);
        }
        Ok(sizes)
    }
    pub fn new(library: &'a NativeLibrary, shapes: &[(usize, usize)], rows: usize) -> Result<Self> {
        let [a, i, r, o] = Self::bytes(shapes, rows)?;
        let alloc = |bytes:usize, name| DeviceAllocation::new(library, bytes.max(256), Tag::drafter_workspace(name));
        let owner = Self { library, activation: alloc(a, "shared/draft-native/activation")?,
            inputs: alloc(i, "shared/draft-native/inputs")?, records: alloc(r, "shared/draft-native/records")?,
            output: alloc(o, "shared/draft-native/output")?, rows,
            width: shapes.iter().map(|&(k, _)| k).max().unwrap() };
        library.copy_h2d(owner.inputs.buffer, &(owner.activation.buffer.ptr as u64).to_le_bytes())?;
        Ok(owner)
    }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        for (part, owner) in [("activation", &self.activation), ("inputs", &self.inputs),
            ("records", &self.records), ("output", &self.output)] {
            owner.inventory(inventory, &format!("{name}.{part}"))?;
        }
        Ok(())
    }
}

pub struct NativeProjectionPart<'a> {
    payload: DeviceAllocation<'a>,
    scales: DeviceAllocation<'a>,
    linear: cuteafd_ffi::native_dense::Mxfp8A8<'a>,
    rows: usize,
    columns: usize,
}

/// Separate matrices keep the checkpoint's per-role encoding; concatenation
/// changes only the destination layout, never scales or numerical format.
pub struct NativeProjection<'a> {
    parts: Vec<NativeProjectionPart<'a>>,
    workspace: std::rc::Rc<NativeProjectionWorkspace<'a>>,
}
impl<'a> NativeProjection<'a> {
    pub fn load(load: &Load<'a, '_>, programs: &'a cuteafd_ffi::programs::Programs<'a>,
        parts: &[(&str, usize)], columns: usize, workspace: std::rc::Rc<NativeProjectionWorkspace<'a>>) -> Result<Self> {
        let parts = parts.iter().map(|&(name, rows)| {
            let payload = load.native_tensor(name, &[rows, columns], DType::F8E4M3)?;
            let scales = load.native_tensor(&format!("{name}_scale_inv"), &[rows, columns / 32], DType::U8)?;
            let linear = cuteafd_ffi::native_dense::Mxfp8A8::bind(programs,
                &format!("exlr8_dense_mxfp8_k{columns}_n{rows}_s1_a8"),
                &format!("exlr8_dense_quant_k{columns}_bf16_a8"))?;
            Ok(NativeProjectionPart { payload, scales, linear, rows, columns })
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { parts, workspace })
    }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        for (index, part) in self.parts.iter().enumerate() {
            part.payload.inventory(inventory, &format!("{name}.{index}.payload"))?;
            part.scales.inventory(inventory, &format!("{name}.{index}.scales"))?;
        }
        Ok(())
    }
}
impl Projection for NativeProjection<'_> {
    unsafe fn project(&self, x: *const c_void, first: usize, out: *mut c_void,
        rows: usize, k: usize, n: usize, stream: *mut c_void) -> Result<()> {
        let owner = &self.workspace;
        let outputs: usize = self.parts.iter().map(|part| part.rows).sum();
        ensure!(rows > 0 && rows <= owner.rows && k <= owner.width && !self.parts.is_empty()
            && self.parts.iter().all(|part| part.columns == k)
            && first.checked_add(n).is_some_and(|end| end <= outputs), "native draft projection outside admission");
        let device = owner.activation.buffer.device_id;
        let input = CuteafdDeviceBuffer { ptr: x.cast_mut(), bytes: rows * k * 2, device_id: device, ..Default::default() };
        let destination = CuteafdDeviceBuffer { ptr: out, bytes: rows * n * 2, device_id: device, ..Default::default() };
        // SAFETY: caller retains its disjoint input/output, and this serial owner
        // survives all queued operations on the issuing stream.
        unsafe { owner.library.copy_d2d_async(owner.activation.buffer, input, input.bytes, stream)?; }
        self.parts[0].linear.quantize(rows as u32, owner.inputs.buffer, owner.activation.buffer, owner.records.buffer, stream)?;
        let mut offset = 0;
        for part in &self.parts {
            let start = first.max(offset);
            let end = (first + n).min(offset + part.rows);
            if start < end {
                part.linear.project(rows as u32, owner.inputs.buffer, part.payload.buffer, part.scales.buffer,
                    owner.records.buffer, owner.output.buffer, stream)?;
                // Narrow the complete part in reusable activation storage, then
                // pack selected columns into the original concatenated result.
                part.linear.narrow(rows as u32, owner.output.buffer, owner.activation.buffer, stream)?;
                let source = CuteafdDeviceBuffer { ptr: owner.activation.buffer.ptr.wrapping_byte_add((start - offset) * 2),
                    bytes: owner.activation.buffer.bytes - (start - offset) * 2, ..owner.activation.buffer };
                let target = CuteafdDeviceBuffer { ptr: destination.ptr.wrapping_byte_add((start - first) * 2),
                    bytes: destination.bytes - (start - first) * 2, ..destination };
                // SAFETY: selected columns and row pitches lie in retained spans.
                unsafe { owner.library.copy_d2d_2d_async(target, n * 2, source, part.rows * 2,
                    (end - start) * 2, rows, stream)?; }
            }
            offset += part.rows;
        }
        Ok(())
    }
}

pub type WeightAllocator<'a, 'b> = dyn FnMut(i32, &str, usize) -> Result<Allocation<'a>> + 'b;

pub fn standalone<'a>(library: &'a NativeLibrary, device: i32, _: &str, bytes: usize) -> Result<Allocation<'a>> {
    Allocation::new(Device { library, id: device }, bytes, Tag::drafter_weights("shared/drafter"))
}

pub fn checked_allocation<'a>(library: &'a NativeLibrary, name: &str, bytes: usize,
    allocate: &mut WeightAllocator<'a, '_>) -> Result<DeviceAllocation<'a>> {
    let device = library.cuda_get_device()?;
    let owner = allocate(device, name, bytes)?;
    ensure!(library.cuda_get_device()? == device && std::ptr::eq(owner.device.library, library)
        && owner.device.id == device && owner.buffer.device_id == device && owner.buffer.bytes == bytes
        && !owner.buffer.ptr.is_null(), "drafter allocation differs from {device}:{name}/{bytes}");
    Ok(DeviceAllocation::from_allocation(owner))
}

pub struct Load<'a, 'b> {
    library: &'a NativeLibrary,
    source: Source,
    dense: DenseLoad<'a>,
    prefetched: Option<Prefetched>,
    allocate: Option<std::cell::RefCell<&'b mut WeightAllocator<'a, 'b>>>,
    order: Option<RowOrder>,
}

enum Prefetched {
    File(std::rc::Rc<Vec<u8>>),
    Tensors(HashMap<String, Vec<u8>>),
}

impl<'a, 'b> Load<'a, 'b> {
    pub fn with_allocator(mut self, allocate: &'b mut WeightAllocator<'a, 'b>) -> Self {
        self.allocate = Some(std::cell::RefCell::new(allocate));
        self
    }

    /// Land the tensors `order` names in its order. `None` leaves every tensor as the checkpoint stores it.
    pub fn with_row_order(mut self, order: Option<RowOrder>) -> Self {
        self.order = order;
        self
    }

    fn ordered(&self, rects: Vec<Rect>) -> Result<Vec<Rect>> {
        let Some(order) = &self.order else { return Ok(rects) };
        let mut out = Vec::with_capacity(rects.len());
        for rect in rects { out.extend(order.apply(rect)?); }
        Ok(out)
    }

    pub fn allocation(&self, name: &str, bytes: usize) -> Result<DeviceAllocation<'a>> {
        if let Some(allocate) = &self.allocate {
            checked_allocation(self.library, name, bytes, &mut **allocate.borrow_mut())
        } else {
            DeviceAllocation::new(self.library, bytes, Tag::drafter_weights("shared/drafter"))
        }
    }
    pub fn open(library: &'a NativeLibrary, snapshot: &Path) -> Result<Self> {
        Ok(Self { library, source: Source::open(snapshot)?, dense: DenseLoad::mount(library),
            prefetched: None, allocate: None, order: None })
    }

    pub fn open_file(library: &'a NativeLibrary, path: &Path) -> Result<Self> {
        Ok(Self { library, source: Source::open_file(path)?, dense: DenseLoad::mount(library), prefetched: None, allocate: None, order: None })
    }

    /// Preserve the existing overlapped mount read when no Recorder is active.
    pub fn with_prefetched(library: &'a NativeLibrary, snapshot: &Path, bytes: Vec<u8>) -> Result<Self> {
        Self::with_prefetched_file(library, &snapshot.join("model.safetensors"), bytes)
    }

    pub fn with_prefetched_file(library: &'a NativeLibrary, path: &Path, bytes: Vec<u8>) -> Result<Self> {
        Self::with_shared_prefetched_file(library, path, std::rc::Rc::new(bytes))
    }

    pub fn with_shared_prefetched_file(library: &'a NativeLibrary, path: &Path, bytes: std::rc::Rc<Vec<u8>>) -> Result<Self> {
        let mut load = Self { library, source: Source::open_file(path)?, dense: DenseLoad::mount(library), prefetched: None, allocate: None, order: None };
        if !crate::shared::experts::rtx::dense::is_recording() { load.prefetched = Some(Prefetched::File(bytes)); }
        Ok(load)
    }

    pub fn with_tensors(library: &'a NativeLibrary, snapshot: &Path, tensors: HashMap<String, Vec<u8>>) -> Result<Self> {
        let mut load = Self::open(library, snapshot)?;
        if !crate::shared::experts::rtx::dense::is_recording() { load.prefetched = Some(Prefetched::Tensors(tensors)); }
        Ok(load)
    }

    pub fn row_norms(&self, source: CuteafdDeviceBuffer, norms: CuteafdDeviceBuffer, rows: usize,
        cols: usize, stream: *mut c_void) -> Result<()> {
        self.dense.finish(Finish::RowNorms { source, norms, rows, cols }, stream)
    }

    pub fn validate(&self, shapes: impl IntoIterator<Item = (String, Vec<usize>)>) -> Result<()> {
        for (name, shape) in shapes { self.source.rect(&name, &shape)?; }
        Ok(())
    }

    pub fn validate_gqa(
        &self,
        cfg: &cuteafd_loader_plan::draft_physical::GlmDflashConfig,
        representation: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation,
    ) -> Result<()> {
        self.source.validate_gqa(cfg, representation)
    }

    fn read_rect_bytes(&self, rect: &Rect) -> Result<Vec<u8>> {
        if let Some(prefetched) = &self.prefetched {
            let data = match prefetched {
                Prefetched::File(bytes) => prefetched_rect(bytes, usize::try_from(rect.base)?, rect)?,
                Prefetched::Tensors(tensors) => {
                    let bytes = tensors.get(&rect.name).with_context(|| format!("{} was not prefetched", rect.name))?;
                    let tensor = self.source.tensors.get(&rect.name).context("drafter source metadata disappeared")?;
                    ensure!(bytes.len() as u64 == tensor.byte_length,
                        "{}: prefetched tensor extent differs from its header", rect.name);
                    prefetched_rect(bytes, 0, rect)?
                }
            };
            return Ok(data.into_owned());
        }
        let mut out = vec![0u8; rect.bytes()];
        rect.read(&mut out)?;
        Ok(out)
    }

    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<DeviceAllocation<'a>> {
        self.operand(self.ordered(vec![self.source.rect(name, shape)?])?)
    }

    pub fn native_tensor(&self, name: &str, shape: &[usize], dtype: DType) -> Result<DeviceAllocation<'a>> {
        self.operand(vec![self.source.native_rect(name, shape, dtype)?])
    }

    pub fn tensor_parts(&self, parts: &[(&str, Vec<usize>)]) -> Result<DeviceAllocation<'a>> {
        self.operand(parts.iter().map(|(name, shape)| self.source.rect(name, shape)).collect::<Result<_>>()?)
    }

    pub fn tensor_shard(&self, name: &str, shape: &[usize], axis: ShardAxis,
        rank: usize, ranks: usize) -> Result<DeviceAllocation<'a>> {
        self.operand(vec![shard(self.source.rect(name, shape)?, axis, rank, ranks)?])
    }

    fn operand(&self, rects: Vec<Rect>) -> Result<DeviceAllocation<'a>> {
        let name = joined_names(&rects);
        let bytes = rects.iter().try_fold(0usize, |n, r| n.checked_add(r.bytes())).context("drafter operand overflow")?;
        self.land_operand(rects, self.allocation(&name, bytes.max(256))?)
    }

    fn land_operand(&self, rects: Vec<Rect>, allocation: DeviceAllocation<'a>) -> Result<DeviceAllocation<'a>> {
        let bytes = rects.iter().try_fold(0usize, |n, r| n.checked_add(r.bytes())).context("drafter operand overflow")?;
        let mut at = 0;
        let lands: Vec<_> = rects.into_iter().map(|rect| { let offset = at; at += rect.bytes(); (rect, offset) }).collect();
        if let Some(prefetched) = &self.prefetched {
            for (rect, offset) in &lands {
                let data = match prefetched {
                    Prefetched::File(bytes) => prefetched_rect(bytes, usize::try_from(rect.base)?, rect)?,
                    Prefetched::Tensors(tensors) => {
                        let bytes = tensors.get(&rect.name).with_context(|| format!("{} was not prefetched", rect.name))?;
                        let tensor = self.source.tensors.get(&rect.name).context("drafter source metadata disappeared")?;
                        ensure!(bytes.len() as u64 == tensor.byte_length,
                            "{}: prefetched tensor extent differs from its header", rect.name);
                        prefetched_rect(bytes, 0, rect)?
                    }
                };
                self.library.copy_h2d(view(allocation.buffer, *offset, data.len())?, &data)?;
            }
        } else {
            self.dense.operand(Operand { device: allocation.buffer.device_id, buffer: allocation.buffer, lands, bytes })?;
        }
        Ok(allocation)
    }

    pub fn absorb(&self, name: &str, heads: usize, nope: usize, value: usize, latent: usize,
        stream: *mut c_void) -> Result<(DeviceAllocation<'a>, DeviceAllocation<'a>)> {
        let (rows, _, uk_head, uv_head) = absorb_geometry(heads, nope, value, latent)?;
        let source = self.source.rect(name, &[heads * rows, latent])?;
        let uk = self.allocation(&format!("{name}.uk"), heads * uk_head)?;
        let uv = self.allocation(&format!("{name}.uv"), heads * uv_head)?;
        absorb_into(&self.dense, source, heads, nope, value, latent, uk.buffer, uv.buffer, stream)?;
        Ok((uk, uv))
    }

    /// Bounded native RowQuant jobs write final row-major values/scales. This
    /// is shared by MLA attention projections; no full BF16 device copy remains.
    pub fn mla_fp8_matrix(&self, parts: &[(&str, usize)], cols: usize, rule: Fp8Scales,
        stream: *mut c_void) -> Result<MlaFp8Matrix<'a>> {
        let rects = self.parts(parts, cols)?;
        let name = parts.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("+");
        let rows = parts.iter().try_fold(0usize, |n, (_, rows)| n.checked_add(*rows)).context("MLA FP8 rows overflow")?;
        ensure!(rows > 0 && cols % 128 == 0, "MLA FP8 row quant requires complete K128 units");
        let values = self.allocation(&format!("{name}.payload"), rows.checked_mul(cols).context("MLA FP8 values overflow")?)?;
        let scales = self.allocation(&format!("{name}.scales"), rows * (cols / 128) * 4)?;
        let window = (STEP_BYTES / (cols * 2)).max(1);
        let mut first = 0usize;
        for rect in rects {
            for start in (0..rect.rows.len()).step_by(window) {
                let count = window.min(rect.rows.len() - start);
                self.dense.step(Step { device: values.buffer.device_id, rects: vec![rect.sub(start..start + count)],
                    jobs: vec![Job::RowQuant { rows: count, cols, rule,
                        q: view(values.buffer, first * cols, count * cols)?,
                        scale: view(scales.buffer, first * (cols / 128) * 4, count * (cols / 128) * 4)?,
                        block: false, scale_repeat: Default::default() }] }, stream)?;
                first += count;
            }
        }
        ensure!(first == rows, "MLA FP8 row source differs from allocation");
        Ok(MlaFp8Matrix { values, scales })
    }

    pub fn mla_fp8_absorb(&self, name: &str, heads: usize, nope: usize, value: usize, latent: usize,
        rule: Fp8Scales, stream: *mut c_void) -> Result<(MlaFp8Matrix<'a>, MlaFp8Matrix<'a>)> {
        let (head_rows, source_bytes, uk_bytes, uv_bytes) = absorb_geometry(heads, nope, value, latent)?;
        let matrix = |part: &str, values| -> Result<MlaFp8Matrix<'a>> {
            Ok(MlaFp8Matrix { values: self.allocation(&format!("{name}.{part}.payload"), values)?,
                scales: self.allocation(&format!("{name}.{part}.scales"), values / 64 * 4)? })
        };
        let uk = matrix("uk", heads * uk_bytes / 2)?;
        let uv = matrix("uv", heads * uv_bytes / 2)?;
        let source = self.source.rect(name, &[heads * head_rows, latent])?;
        let chunk = (STEP_BYTES / source_bytes).max(1).min(heads);
        for first in (0..heads).step_by(chunk) {
            let count = chunk.min(heads - first);
            self.dense.step(Step { device: uk.values.buffer.device_id,
                rects: vec![source.sub(first * head_rows..(first + count) * head_rows)],
                jobs: vec![Job::AbsorbQuant { heads: count, nope, v: value, lat: latent, rule,
                    uk: view(uk.values.buffer, first * uk_bytes / 2, count * uk_bytes / 2)?,
                    uk_scale: view(uk.scales.buffer, first * uk_bytes / 2 / 64 * 4, count * uk_bytes / 2 / 64 * 4)?,
                    uv: view(uv.values.buffer, first * uv_bytes / 2, count * uv_bytes / 2)?,
                    uv_scale: view(uv.scales.buffer, first * uv_bytes / 2 / 64 * 4, count * uv_bytes / 2 / 64 * 4)? }] }, stream)?;
        }
        Ok((uk, uv))
    }

    pub fn concat(&self, parts: &[(&str, usize)], cols: usize) -> Result<DeviceAllocation<'a>> {
        self.operand(self.ordered(self.parts(parts, cols)?)?)
    }

    fn parts(&self, parts: &[(&str, usize)], cols: usize) -> Result<Vec<Rect>> {
        parts.iter().map(|(name, rows)| self.source.rect(name, &[*rows, cols])).collect()
    }

    pub fn matrix(&self, parts: &[(&str, usize)], cols: usize, fp8: bool, scales: Fp8Scales,
        stream: *mut c_void) -> Result<Weight<'a>> {
        self.matrix_rects(self.ordered(self.parts(parts, cols)?)?, fp8, scales, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matrix_shard(&self, parts: &[(&str, usize)], cols: usize, axis: ShardAxis,
        rank: usize, ranks: usize, fp8: bool, scales: Fp8Scales, stream: *mut c_void) -> Result<Weight<'a>> {
        let rects = self.parts(parts, cols)?.into_iter().map(|rect| shard(rect, axis, rank, ranks))
            .collect::<Result<Vec<_>>>()?;
        self.matrix_rects(self.ordered(rects)?, fp8, scales, stream)
    }

    /// Load a matrix using the shared representation-specific [`GqaMatrixStorage`] recipe.
    #[allow(clippy::too_many_arguments)]
    pub fn matrix_with_storage(
        &self,
        parts: &[(&str, usize)],
        cols: usize,
        axis: Option<ShardAxis>,
        rank: usize,
        ranks: usize,
        storage: cuteafd_loader_plan::draft_representation::GqaMatrixStorage,
        scales: Fp8Scales,
        stream: *mut c_void,
    ) -> Result<Weight<'a>> {
        use cuteafd_loader_plan::draft_representation::GqaMatrixStorage;
        match storage {
            GqaMatrixStorage::Bf16 => match axis {
                Some(axis) => self.matrix_shard(parts, cols, axis, rank, ranks, false, scales, stream),
                None => self.matrix(parts, cols, false, scales, stream),
            },
            GqaMatrixStorage::Fp8 => match axis {
                Some(axis) => self.matrix_shard(parts, cols, axis, rank, ranks, true, scales, stream),
                None => self.matrix(parts, cols, true, scales, stream),
            },
            GqaMatrixStorage::Nvfp4W4a16 => self.nvfp4_matrix(parts, cols, axis, rank, ranks).map(Weight::Nvfp4),
        }
    }

    /// Zero-copy push-load of a ModelOpt `W4A16_NVFP4` matrix (TP1 or TP2).
    ///
    /// Compares the 4-byte `weight_scale_2` payloads of sibling parts (`q/k/v`, `gate/up`)
    /// at load time: bit-identical siblings fuse into a single partition sharing `weight_scale_2`
    /// at offset 0; distinct sibling scales pack sequentially (`0, 4, 8, ...`) inside the same
    /// 256-byte `weight_scale_2` allocation and dispatch per-slice via `out_stride`.
    pub fn nvfp4_matrix(
        &self,
        parts: &[(&str, usize)],
        cols: usize,
        axis: Option<ShardAxis>,
        rank: usize,
        ranks: usize,
    ) -> Result<Nvfp4Weight<'a>> {
        ensure!(!parts.is_empty() && cols > 0 && parts.len() <= 64, "invalid NVFP4 W4A16 matrix parts");
        ensure!(!self.order.as_ref().is_some_and(|order| parts.iter().any(|(name, _)| order.touches(name))),
            "NVFP4 W4A16 drafter matrices land in checkpoint row order only");
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "drafter NVFP4 shard rank {rank} of {ranks}");
        let local_cols = if matches!(axis, Some(ShardAxis::Columns)) {
            ensure!(cols % ranks == 0, "NVFP4 W4A16 column shard cuts K={cols}");
            cols / ranks
        } else {
            cols
        };
        ensure!(local_cols > 0 && local_cols % 128 == 0, "NVFP4 W4A16 local K={local_cols} must be a positive multiple of 128");
        let mut weight_rects = Vec::with_capacity(parts.len());
        let mut scale_rects = Vec::with_capacity(parts.len());
        let mut scale2_rects = Vec::with_capacity(parts.len());
        let mut scale2_raw = Vec::with_capacity(parts.len());
        let mut local_part_rows = Vec::with_capacity(parts.len());
        let mut total_rows = 0usize;
        for &(weight_name, part_rows) in parts {
            let stem = weight_name
                .strip_suffix(".weight")
                .with_context(|| format!("{weight_name}: expected .weight suffix for NVFP4 matrix"))?;
            ensure!(
                !self.source.tensors.contains_key(&format!("{stem}.input_scale")),
                "{stem}.input_scale: W4A16_NVFP4 drafter does not accept W4A4 input_scale"
            );
            let mut w_rect = self.source.native_rect(weight_name, &[part_rows, cols / 2], DType::U8)?;
            let mut s_rect = self.source.native_rect(&format!("{stem}.weight_scale"), &[part_rows, cols / 16], DType::F8E4M3)?;
            let s2_rect = self.source.f32_scalar_rect(&format!("{stem}.weight_scale_2"))?;
            if let Some(axis) = axis {
                w_rect = shard_with_col_unit(w_rect, axis, rank, ranks, 64)?;
                s_rect = shard_with_col_unit(s_rect, axis, rank, ranks, 8)?;
            }
            ensure!(
                w_rect.rows.len() == s_rect.rows.len()
                    && w_rect.width() == local_cols / 2
                    && s_rect.width() == local_cols / 16,
                "{stem}: sharded NVFP4 weight/scale geometry mismatch"
            );
            let raw: [u8; 4] = self
                .read_rect_bytes(&s2_rect)?
                .try_into()
                .map_err(|_| anyhow::anyhow!("{stem}.weight_scale_2: expected 4 bytes"))?;
            ensure!(
                f32::from_le_bytes(raw).is_finite(),
                "{stem}.weight_scale_2 must be finite FP32"
            );
            let local_rows = w_rect.rows.len();
            total_rows = total_rows.checked_add(local_rows).context("NVFP4 W4A16 row count overflow")?;
            local_part_rows.push(local_rows);
            weight_rects.push(w_rect);
            scale_rects.push(s_rect);
            scale2_rects.push(s2_rect);
            scale2_raw.push(raw);
        }
        ensure!(
            total_rows > 0 && total_rows <= cuteafd_ffi::nvfp4_w4a16_linear::MAX_N,
            "NVFP4 W4A16 total rows {total_rows} outside 1..={}",
            cuteafd_ffi::nvfp4_w4a16_linear::MAX_N
        );
        let name = parts.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("+");
        let weight_bytes = total_rows
            .checked_mul(local_cols / 2)
            .context("NVFP4 W4A16 weight extent overflow")?
            .max(256);
        let scale_bytes = total_rows
            .checked_mul(local_cols / 16)
            .context("NVFP4 W4A16 scale extent overflow")?
            .max(256);
        let weight = self.land_operand(weight_rects, self.allocation(&format!("{name}.weight"), weight_bytes)?)?;
        let weight_scale = self.land_operand(scale_rects, self.allocation(&format!("{name}.weight_scale"), scale_bytes)?)?;
        let all_identical = scale2_raw.windows(2).all(|pair| pair[0] == pair[1]);
        let (landed_scale2_rects, nvfp4_parts) = if all_identical {
            (
                vec![scale2_rects.into_iter().next().context("empty NVFP4 scale2")?],
                vec![Nvfp4Part { row_offset: 0, rows: total_rows, scale2_byte_offset: 0 }],
            )
        } else {
            let mut row_offset = 0usize;
            let mut nvfp4_parts = Vec::with_capacity(local_part_rows.len());
            for (index, &part_rows) in local_part_rows.iter().enumerate() {
                nvfp4_parts.push(Nvfp4Part {
                    row_offset,
                    rows: part_rows,
                    scale2_byte_offset: index * 4,
                });
                row_offset += part_rows;
            }
            (scale2_rects, nvfp4_parts)
        };
        let weight_scale_2 = self.land_operand(
            landed_scale2_rects,
            self.allocation(&format!("{name}.weight_scale_2"), 256)?,
        )?;
        Ok(Nvfp4Weight {
            weight,
            weight_scale,
            weight_scale_2,
            rows: total_rows,
            cols: local_cols,
            parts: nvfp4_parts,
        })
    }

    fn matrix_rects(&self, rects: Vec<Rect>, fp8: bool, scales: Fp8Scales,
        stream: *mut c_void) -> Result<Weight<'a>> {
        if !fp8 { return self.operand(rects).map(Weight::Bf16); }
        let cols = rects.first().context("drafter matrix has no source parts")?.width() / 2;
        ensure!(cols > 0 && rects.iter().all(|rect| rect.width() == cols * 2), "drafter matrix source widths differ");
        let rows = rects.iter().try_fold(0usize, |n, rect| n.checked_add(rect.rows.len())).context("drafter matrix overflow")?;
        let name = joined_names(&rects);
        let mut plane = |name: &str, bytes| -> Result<Allocation<'a>> {
            if let Some(allocator) = &self.allocate {
                let device = self.library.cuda_get_device()?;
                (**allocator.borrow_mut())(device, name, bytes)
            } else {
                standalone(self.library, self.library.cuda_get_device()?, name, bytes)
            }
        };
        if self.prefetched.is_some() {
            let bytes = rows.checked_mul(cols).and_then(|n| n.checked_mul(2)).context("drafter source extent overflow")?;
            // Conversion sources retire after packing and never belong to the immutable arena.
            let source = self.land_operand(rects, DeviceAllocation::new(self.library, bytes.max(256), Tag::staging("shared/drafter-source"))?)?;
            let packed = Fp8Weight::pack_with(self.library, source.buffer.ptr, rows, cols, scales, stream, &name, &mut plane);
            // SAFETY: source and pack destinations remain owned until this load stream drains.
            if let Err(error) = unsafe { self.library.cuda_stream_synchronize(stream) } {
                self.library.quarantine_module_after_failed_drain();
                std::mem::forget(source);
                if let Ok(packed) = packed { packed.quarantine(); }
                return Err(error.context("drafter pack owners quarantined after failed drain"));
            }
            return packed.map(Weight::Fp8);
        }
        let packed = Fp8Weight::allocate_with(self.library, rows, cols, &name, &mut plane)?;
        let (values, scale) = packed.buffers();
        for step in pack_steps(rects, cols, scales, values, scale)? { self.dense.step(step, stream)?; }
        Ok(Weight::Fp8(packed))
    }
}

/// The parts of the checkpoint that one destination of the recipe is made of.
fn recipe_sources(weight: &cuteafd_loader_plan::formats::dflash::MlaDraftWeight, source: &dyn Fn(&str, &[usize]) -> Result<Rect>)
    -> Result<Vec<Rect>> {
    use cuteafd_loader_plan::formats::dflash::{MlaDraftShard, MlaDraftShardAxis};
    weight.sources.iter().map(|(name, shape)| {
        let rect = source(name, shape)?;
        match weight.shard {
            Some(MlaDraftShard { axis: MlaDraftShardAxis::Rows, rank, ranks }) => shard(rect, ShardAxis::Rows, rank, ranks),
            Some(MlaDraftShard { axis: MlaDraftShardAxis::Columns, rank, ranks }) => shard(rect, ShardAxis::Columns, rank, ranks),
            None => Ok(rect),
        }
    }).collect()
}

/// What a push of [`mla_weights_into`]'s weights stages in main memory, from the checkpoint's headers alone. Only the
/// absorbed Uk sources are transformed on the way; every other tensor lands where it stays.
pub fn mla_push_staging(weights: &[cuteafd_loader_plan::formats::dflash::MlaDraftWeight],
    geometry: &cuteafd_loader_io::formats::mla::MlaGeometry, source: &dyn Fn(&str, &[usize]) -> Result<Rect>)
    -> Result<crate::shared::experts::rtx::dense::HostStaging> {
    use cuteafd_loader_plan::formats::dflash::MlaDraftPacking;
    let mut steps = Vec::new();
    for weight in weights.iter().filter(|weight| weight.packing == MlaDraftPacking::Uk) {
        let rect = recipe_sources(weight, source)?.into_iter().next().context("draft Uk source missing")?;
        steps.extend(absorb_sources(&rect, geometry.heads, geometry.nope, geometry.value, geometry.kv_rank)?.map(|(_, _, rect)| vec![rect]));
    }
    crate::shared::experts::rtx::dense::HostStaging::for_steps(steps.iter().map(Vec::as_slice), 0)
}

/// Source-backed destinations from the admitted MLA recipe; synthetic scales
/// are initialized separately and Uv shares its Uk source staging.
pub fn mla_weights_into(
    dense: &DenseLoad<'_>,
    weights: &[cuteafd_loader_plan::formats::dflash::MlaDraftWeight],
    geometry: &cuteafd_loader_io::formats::mla::MlaGeometry,
    destination: impl Fn(&str) -> Result<CuteafdDeviceBuffer>,
    source: &dyn Fn(&str, &[usize]) -> Result<Rect>,
    stream: *mut c_void,
) -> Result<()> {
    use cuteafd_loader_plan::formats::dflash::MlaDraftPacking;
    for weight in weights {
        if matches!(weight.packing, MlaDraftPacking::UnitScale | MlaDraftPacking::Uv) { continue; }
        let buffer = destination(&weight.owner)?;
        let rects = recipe_sources(weight, source)?;
        if weight.packing == MlaDraftPacking::Uk {
            let uv_id = weight.owner.strip_suffix(".uk").context("draft Uk owner suffix")?.to_owned() + ".uv";
            absorb_into(dense, rects.into_iter().next().context("draft Uk source missing")?,
                geometry.heads, geometry.nope, geometry.value, geometry.kv_rank,
                buffer, destination(&uv_id)?, stream)?;
        } else {
            let mut bytes = 0usize;
            let mut lands = Vec::with_capacity(rects.len());
            for rect in rects {
                let at = bytes;
                bytes = bytes.checked_add(rect.bytes()).context("draft weight extent overflow")?;
                lands.push((rect, at));
            }
            ensure!(buffer.bytes == bytes.max(256), "draft weight owner extent differs from packing");
            dense.operand(Operand { device: buffer.device_id, buffer, lands, bytes })?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn absorb_into(dense: &DenseLoad<'_>, source: Rect, heads: usize, nope: usize, value: usize, latent: usize,
    uk: CuteafdDeviceBuffer, uv: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
    let (_, _, uk_head, uv_head) = absorb_geometry(heads, nope, value, latent)?;
    ensure!(uk.device_id == uv.device_id && !uk.ptr.is_null() && !uv.ptr.is_null()
        && uk.bytes >= heads * uk_head && uv.bytes >= heads * uv_head,
        "draft absorption geometry differs from destination");
    for (first, count, rect) in absorb_sources(&source, heads, nope, value, latent)? {
        dense.step(Step { device: uk.device_id, rects: vec![rect],
            jobs: vec![Job::Absorb { heads: count, nope, v: value, lat: latent,
                uk: view(uk, first * uk_head, count * uk_head)?,
                uv: view(uv, first * uv_head, count * uv_head)? }] }, stream)?;
    }
    Ok(())
}

/// The steps that absorb `source`: the first head of each, how many heads, and their part of the source.
fn absorb_sources(source: &Rect, heads: usize, nope: usize, value: usize, latent: usize)
    -> Result<impl Iterator<Item = (usize, usize, Rect)> + '_> {
    let (rows, head_bytes, ..) = absorb_geometry(heads, nope, value, latent)?;
    ensure!(source.rows.len() == heads * rows && source.width() == latent * 2, "draft absorption geometry differs from source");
    let per = STEP_BYTES / head_bytes;
    Ok((0..heads).step_by(per).map(move |first| {
        let count = per.min(heads - first);
        (first, count, source.sub(first * rows..(first + count) * rows))
    }))
}


fn view(buffer: CuteafdDeviceBuffer, at: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(at.checked_add(bytes).is_some_and(|end| end <= buffer.bytes), "drafter pack destination out of bounds");
    // SAFETY: the checked byte range stays in the loader-owned allocation.
    Ok(CuteafdDeviceBuffer { ptr: unsafe { buffer.ptr.cast::<u8>().add(at) }.cast(), bytes, ..buffer })
}

/// A run of rectangles of one tensor (its rows in another order, [`RowOrder`]) is one source like a whole tensor:
/// its own sequence of whole tiles.
fn pack_steps(rects: Vec<Rect>, cols: usize, rule: Fp8Scales, packed: CuteafdDeviceBuffer,
    scale: CuteafdDeviceBuffer) -> Result<Vec<Step>> {
    let mut first = 0usize;
    let mut steps = Vec::new();
    let (row_bytes, window) = cuteafd_loader_plan::draft_physical::fp8_pack_window(cols)?;
    let scale_cols = cols / 128 * 4;
    for source in rects.chunk_by(|a, b| a.name == b.name) {
        let total = source.iter().map(|rect| rect.rows.len()).sum::<usize>();
        ensure!(total % 16 == 0 && source.iter().all(|rect| rect.width() == row_bytes),
            "drafter FP8 source must hold whole 16-row tiles");
        // The next row to stage: a rectangle of the source and a row of it.
        let (mut at, mut row) = (0usize, 0usize);
        for start in (0..total).step_by(window) {
            let rows = window.min(total - start);
            let mut staged = Vec::new();
            let mut left = rows;
            while left > 0 {
                let take = left.min(source[at].rows.len() - row);
                staged.push(source[at].sub(row..row + take));
                left -= take;
                row += take;
                if row == source[at].rows.len() { at += 1; row = 0; }
            }
            let values_at = first.checked_mul(cols).context("drafter FP8 value offset overflow")?;
            let scales_at = first.checked_mul(scale_cols).context("drafter FP8 scale offset overflow")?;
            let job = Job::W8a16Pack { n: rows, k: cols, rule,
                packed: view(packed, values_at, rows * cols)?,
                scale: view(scale, scales_at, rows * scale_cols)? };
            steps.push(Step { device: packed.device_id, rects: staged, jobs: vec![job] });
            first = first.checked_add(rows).context("drafter FP8 row count overflow")?;
        }
    }
    ensure!(first.checked_mul(cols) == Some(packed.bytes) && first.checked_mul(scale_cols) == Some(scale.bytes),
        "drafter FP8 packing footprint differs from its resident allocation");
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::rtx::dense::{self, RankLayout};
    use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors};
    use std::os::unix::fs::FileExt;

    #[test]
    fn native_projection_workspace_covers_input_output_and_records() -> Result<()> {
        let shapes = [(6144, 8192), (6144, 512), (8192, 6144), (6144, 12288), (12288, 6144)];
        let [activation, inputs, records, output] = NativeProjectionWorkspace::bytes(&shapes, 224)?;
        assert_eq!(activation, 224 * 12288 * 2);
        assert_eq!(inputs, 8);
        assert_eq!(records, 14 * 384 * 528);
        assert_eq!(output, 224 * 12288 * 4);
        assert!(NativeProjectionWorkspace::bytes(&shapes, 4097).is_err());
        assert!(NativeProjectionWorkspace::bytes(&[], 1).is_err());
        assert!(NativeProjectionWorkspace::bytes(&[(6145, 8192)], 1).is_err());
        assert!(NativeProjectionWorkspace::bytes(&[(usize::MAX - 127, 8192)], 4096).is_err());
        Ok(())
    }

    #[test]
    fn indexed_native_drafter_source_preserves_header_payload_and_scale_bytes() -> Result<()> {
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), "{}")?;
        let name = "language_model.model.dspark.layers.0.decoder_layer.self_attn.q_proj.weight";
        let scales = format!("{name}_scale_inv");
        let file = root.path().join("model-dspark-00001.safetensors");
        write_safetensors(&file, &[t(name, "F8_E4M3", &[32, 128]), t(&scales, "U8", &[32, 4]),
            t("language_model.model.dspark.fc.weight", "BF16", &[32, 128])]);
        std::fs::write(root.path().join("model.safetensors.index.json"), serde_json::to_vec(
            &serde_json::json!({"weight_map": {name: "model-dspark-00001.safetensors",
                scales.clone(): "model-dspark-00001.safetensors",
                "language_model.model.dspark.fc.weight":"model-dspark-00001.safetensors"}}))?)?;
        let source = Source::open(root.path())?;
        for (name, shape, dtype, fill) in [(name, vec![32, 128], DType::F8E4M3, 31u8),
            (scales.as_str(), vec![32, 4], DType::U8, 127),
            ("language_model.model.dspark.fc.weight", vec![32, 128], DType::Bf16, 93)] {
            let rect = source.native_rect(name, &shape, dtype.clone())?;
            let bytes = shape.iter().product::<usize>() * if dtype == DType::Bf16 { 2 } else { 1 };
            assert_eq!(rect.bytes(), bytes);
            let file = std::fs::OpenOptions::new().write(true).open(&rect.path)?;
            file.write_all_at(&vec![fill; bytes], rect.base)?;
            let mut actual = vec![0; bytes];
            rect.read(&mut actual)?;
            assert_eq!(actual, vec![fill; bytes]);
        }
        assert!(source.rect(name, &[32, 128]).is_err());
        assert!(source.native_rect(&scales, &[32, 128], DType::U8).is_err());
        Ok(())
    }

    #[test]
    fn draft_shards_select_exact_rows_and_strided_bf16_columns() -> Result<()> {
        let rect = Rect { name: "weight".into(), path: PathBuf::new(), base: 7,
            row_bytes: 8, rows: 0..4, cols: 0..8 };
        let data: Vec<u8> = (0..32).collect();
        let mut file = vec![255; 7];
        file.extend_from_slice(&data);
        for rank in 0..2 {
            let rows = shard(rect.clone(), ShardAxis::Rows, rank, 2)?;
            assert_eq!(prefetched_rect(&file, 7, &rows)?.as_ref(), &data[rank * 16..(rank + 1) * 16]);
            let columns = shard(rect.clone(), ShardAxis::Columns, rank, 2)?;
            let expected: Vec<u8> = data.chunks_exact(8).flat_map(|row| row[rank * 4..(rank + 1) * 4].iter().copied()).collect();
            assert_eq!(prefetched_rect(&file, 7, &columns)?.as_ref(), expected);
            assert_eq!(prefetched_rect(&data, 0, &columns)?.as_ref(), expected);
        }
        assert!(shard(rect.clone(), ShardAxis::Rows, 2, 2).is_err());
        assert!(shard(rect.clone(), ShardAxis::Rows, 0, 0).is_err());
        assert!(shard(Rect { cols: 0..6, ..rect.clone() }, ShardAxis::Columns, 0, 2).is_err());
        assert!(prefetched_rect(&data[..31], 0, &rect).is_err());
        Ok(())
    }

    fn config() -> super::super::dflash::DflashConfig {
        super::super::dflash::DflashConfig { hidden: 128, intermediate: 128, layers: 2,
            heads: 1, kv_heads: 1, head_dim: 128, eps: 1e-6, theta: 10000., block: 8,
            group: 16, mask_token: 0, rank: 256, taps: vec![0], vocab: 16,
            window: 2048, row_window: true, sample_from_anchor: false, post_selector_softcap: None, head_logit_multiplier: None, causal: false,
            names: cuteafd_loader_plan::draft_physical::DraftTensorNames::Qwen3, interleaved_rope: false }
    }

    fn write_drafter(root: &Path) -> Result<()> {
        std::fs::create_dir_all(root)?;
        let tensors = config().tensor_shapes().into_iter().map(|(name, shape)| t(name, "BF16", &shape)).collect::<Vec<_>>();
        let path = root.join("model.safetensors");
        write_safetensors(&path, &tensors);
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        for tensor in read_safetensors_metadata(&path)? {
            let seed = tensor.name.bytes().fold(0xcbf29ce484222325u64,
                |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)).to_le_bytes();
            let bytes = (0..tensor.byte_length).map(|i| (i as u8).wrapping_mul(29) ^ seed[i as usize % seed.len()]).collect::<Vec<_>>();
            file.write_all_at(&bytes, tensor.byte_offset)?;
        }
        Ok(())
    }

    /// A drafter the checkpoint stores with interleaved rotary pairs: two heads, so a head offset shows.
    fn interleaved() -> super::super::dflash::DflashConfig {
        super::super::dflash::DflashConfig { hidden: 256, intermediate: 256, layers: 1, heads: 2, kv_heads: 1,
            names: cuteafd_loader_plan::draft_physical::DraftTensorNames::Native, interleaved_rope: true, ..config() }
    }

    /// Element `i` of every tensor is a different small multiple of 1/16, so sums of squares are exact.
    fn dyadic(name: &str, i: u64) -> u16 {
        let seed = name.bytes().fold(7u64, |hash, byte| hash.wrapping_mul(31).wrapping_add(u64::from(byte)));
        let value = ((i.wrapping_mul(37).wrapping_add(seed) % 47) as f32 - 23.0) / 16.0;
        (value.to_bits() >> 16) as u16
    }

    /// Writes the drafter with its q/k rows and norm entries in checkpoint order, or already in the order `order` lands.
    fn write_ordered(root: &Path, cfg: &super::super::dflash::DflashConfig, landed: bool) -> Result<()> {
        std::fs::create_dir_all(root)?;
        let path = root.join("model.safetensors");
        write_safetensors(&path, &cfg.tensor_shapes().iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
        let (matrices, vectors) = cfg.rope_ordered().context("interleaved drafter")?;
        let dim = cfg.head_dim;
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        for tensor in read_safetensors_metadata(&path)? {
            let cols = *tensor.shape.last().context("shape")? as u64;
            let bytes = (0..tensor.byte_length / 2).flat_map(|i| {
                let source = if !landed { i } else if matrices.contains(&tensor.name) {
                    let (row, col) = ((i / cols) as usize, i % cols);
                    (row / dim * dim + cfg.rope_source(row % dim)) as u64 * cols + col
                } else if vectors.contains(&tensor.name) { cfg.rope_source(i as usize) as u64 } else { i };
                dyadic(&tensor.name, source).to_le_bytes()
            }).collect::<Vec<_>>();
            file.write_all_at(&bytes, tensor.byte_offset)?;
        }
        Ok(())
    }

    #[test]
    fn rope_row_order_names_one_row_per_head_dimension_and_keeps_rank_shards_whole() -> Result<()> {
        let cfg = interleaved();
        let order = RowOrder::rope(&cfg).context("interleaved drafter")?;
        assert!(RowOrder::rope(&config()).is_none());
        let rect = |name: &str, rows: std::ops::Range<usize>, row_bytes| Rect { name: name.into(), path: "draft".into(), base: 64,
            row_bytes, rows, cols: 0..row_bytes };
        let q = "layers.0.self_attn.q_proj.weight";
        let rows = |rects: &[Rect]| rects.iter().map(|rect| { assert_eq!(rect.rows.len(), 1); rect.rows.start }).collect::<Vec<_>>();
        let landed = order.apply(rect(q, 0..256, 512))?;
        assert_eq!(rows(&landed)[..3], [0, 2, 4]);
        assert_eq!(rows(&landed)[63..66], [126, 1, 3]);
        assert_eq!(rows(&landed)[127..130], [127, 128, 130]);
        assert_eq!(rows(&landed)[255], 255);
        // The second rank's rows of a two-head projection are the second head, in the same order.
        let peer = order.apply(shard(rect(q, 0..256, 512), ShardAxis::Rows, 1, 2)?)?;
        assert_eq!(rows(&peer), rows(&landed)[128..]);
        assert!(order.apply(rect(q, 0..192, 512)).is_err());
        let norm = order.apply(rect("layers.0.self_attn.q_layernorm.weight", 0..1, 256))?;
        assert_eq!(norm.iter().map(|rect| (rect.rows.clone(), rect.cols.clone())).take(2).collect::<Vec<_>>(),
            [(0..1, 0..2), (0..1, 4..6)]);
        assert_eq!(norm[64].cols, 2..4);
        // Values and every other tensor land as stored.
        assert_eq!(order.apply(rect("layers.0.self_attn.v_proj.weight", 0..128, 512))?.len(), 1);
        assert_eq!(joined_names(&[landed, vec![rect("k", 0..16, 512)]].concat()), format!("{q}+k"));
        // FP8 packs the ordered rows as one source: whole tiles, staged in landing order.
        let mut values = vec![0u8; 256 * 256];
        let mut scales = vec![0u8; 256 * 256 / 128 * 4];
        let buffer = |data: &mut [u8]| CuteafdDeviceBuffer { ptr: data.as_mut_ptr().cast(),
            bytes: data.len(), device_id: 1, ..Default::default() };
        let steps = pack_steps(order.apply(rect(q, 0..256, 512))?, 256, Fp8Scales::Amax, buffer(&mut values), buffer(&mut scales))?;
        let staged: Vec<usize> = steps.iter().flat_map(|step| step.rects.iter().flat_map(|rect| rect.rows.clone())).collect();
        assert_eq!(staged, rows(&order.apply(rect(q, 0..256, 512))?));
        assert!(steps.iter().all(|step| matches!(step.jobs[0], Job::W8a16Pack { n, .. } if n % 16 == 0)));
        Ok(())
    }

    /// The loader's order is the checkpoint's rotation: the kernels rotate dimension `i` with `i + 64`, the
    /// checkpoint `2i` with `2i + 1`, and landing the even dimensions first makes them the same pairs.
    #[test]
    fn rope_row_order_lands_the_checkpoint_rotation_for_the_rotate_half_kernels() -> Result<()> {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        let device = Device { library: &library, id: 1 };
        let root = tempfile::tempdir_in(fixture.directory())?;
        let cfg = interleaved();
        let plain = super::super::dflash::DflashConfig { interleaved_rope: false, ..cfg.clone() };
        let (stored, landed) = (root.path().join("stored"), root.path().join("landed"));
        write_ordered(&stored, &cfg, false)?;
        write_ordered(&landed, &cfg, true)?;
        let load = |snapshot: &Path, cfg: &super::super::dflash::DflashConfig, representation, prefetched: bool|
            -> Result<std::collections::BTreeMap<String, Vec<u8>>> { device.run(|| {
            let bytes = std::fs::read(snapshot.join("model.safetensors"))?;
            let load = if prefetched { Load::with_prefetched(&library, snapshot, bytes)? } else { Load::open(&library, snapshot)? }
                .with_row_order(RowOrder::rope(cfg));
            let owners = std::cell::RefCell::new(Vec::new());
            gqa_weight_recipe(cfg, 0, 1,
                |name, shape| { owners.borrow_mut().push((name.to_owned(), Weight::Bf16(load.tensor(name, shape)?))); Ok(()) },
                |parts, cols, _| {
                    let value = load.matrix(parts, cols, representation == GlmDraftRepresentation::Fp8Only,
                        Fp8Scales::Best, std::ptr::null_mut())?;
                    owners.borrow_mut().push((parts.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("+"), value));
                    Ok(())
                })?;
            let mut out = std::collections::BTreeMap::new();
            for (name, owner) in owners.into_inner() {
                let buffers = match &owner {
                    Weight::Bf16(owner) => vec![(name.clone(), owner.buffer)],
                    Weight::Fp8(owner) => { let (payload, scales) = owner.buffers();
                        vec![(format!("{name}.payload"), payload), (format!("{name}.scales"), scales)] },
                    Weight::Nvfp4(_) => anyhow::bail!("no NVFP4 here"),
                };
                for (name, buffer) in buffers {
                    let mut data = vec![0; buffer.bytes];
                    library.copy_d2h_quiescent(&mut data, buffer)?;
                    out.insert(name, data);
                }
            }
            Ok(out)
        }) };
        let mut q_norm = Vec::new();
        for representation in [GlmDraftRepresentation::Bf16Only, GlmDraftRepresentation::Fp8Only] {
            let expected = load(&landed, &plain, representation, true)?;
            assert_ne!(expected, load(&stored, &plain, representation, true)?);
            for prefetched in [true, false] {
                assert_eq!(load(&stored, &cfg, representation, prefetched)?, expected, "{representation:?} {prefetched}");
            }
            q_norm = expected["layers.0.self_attn.q_layernorm.weight"].clone();
        }

        // One row of q/k/v activations in the checkpoint's dimension order, and the reference rotation on it.
        let (dim, heads, kv) = (cfg.head_dim, cfg.heads, cfg.kv_heads);
        let bf16 = |bits: u16| f32::from_bits(u32::from(bits) << 16);
        let narrow = |v: f32| { let bits = v.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 };
        let round = |v: f32| bf16(narrow(v));
        let stored_norm = |name: &str, e: usize| bf16(dyadic(name, e as u64));
        let x: Vec<u16> = (0..(heads + 2 * kv) * dim).map(|i| dyadic("activation", i as u64)).collect();
        let position = 5i64;
        let reference = |head: usize, name: &str| -> Vec<u16> {
            let v: Vec<f32> = (0..dim).map(|e| bf16(x[head * dim + e])).collect();
            let inv = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / dim as f32 + cfg.eps).sqrt();
            let n: Vec<f32> = (0..dim).map(|e| round(round(v[e] * inv) * stored_norm(name, e))).collect();
            let mut y = vec![0u16; dim];
            for i in 0..dim / 2 {
                let angle = position as f32 / cfg.theta.powf((2 * i) as f32 / dim as f32);
                let (c, s) = (round(angle.cos()), round(angle.sin()));
                y[2 * i] = narrow(round(round(n[2 * i] * c) - round(n[2 * i + 1] * s)));
                y[2 * i + 1] = narrow(round(round(n[2 * i + 1] * c) + round(n[2 * i] * s)));
            }
            y
        };
        // What the landed projections produce: the q and k heads in landing order; values as stored.
        let landed_x: Vec<u16> = (0..x.len()).map(|i| {
            let (head, e) = (i / dim, i % dim);
            if head < heads + kv { x[head * dim + cfg.rope_source(e)] } else { x[i] }
        }).collect();
        let k_norm: Vec<u8> = (0..dim).flat_map(|e| dyadic("layers.0.self_attn.k_layernorm.weight",
            cfg.rope_source(e) as u64).to_le_bytes()).collect();
        let (q, k) = device.run(|| {
            let put = |bytes: &[u8]| -> Result<DeviceAllocation<'_>> {
                let owner = DeviceAllocation::new(&library, bytes.len().max(256), Tag::staging("test/rope-order"))?;
                library.copy_h2d(view(owner.buffer, 0, bytes.len())?, bytes)?;
                Ok(owner)
            };
            let bytes = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            let (qkv, qn, kn) = (put(&bytes(&landed_x))?, put(&q_norm)?, put(&k_norm)?);
            let positions = put(&position.to_le_bytes())?;
            let slots = put(&0i32.to_le_bytes())?;
            let (q_out, k_out, v_out) = (put(&vec![0; heads * dim * 2])?, put(&vec![0; kv * dim * 2])?, put(&vec![0; kv * dim * 2])?);
            // SAFETY: every operand is a live allocation of the extent the kernel reads or writes for one row.
            unsafe {
                library.glm_dflash_qk_rope(qkv.buffer.ptr, qn.buffer.ptr, kn.buffer.ptr, positions.buffer.ptr, slots.buffer.ptr,
                    q_out.buffer.ptr, k_out.buffer.ptr, v_out.buffer.ptr, 1, heads, kv, cfg.theta, cfg.eps,
                    cuteafd_core::WindowedPlaneKvLayout::Bf16, dim, std::ptr::null_mut())?;
            }
            let read = |owner: &DeviceAllocation<'_>, n: usize| -> Result<Vec<u16>> {
                let mut data = vec![0u8; n * 2];
                library.copy_d2h_quiescent(&mut data, view(owner.buffer, 0, n * 2)?)?;
                Ok(data.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
            };
            Ok((read(&q_out, heads * dim)?, read(&k_out, kv * dim)?))
        })?;
        for head in 0..heads + kv {
            let (name, got) = if head < heads { ("layers.0.self_attn.q_layernorm.weight", &q[head * dim..][..dim]) }
                else { ("layers.0.self_attn.k_layernorm.weight", &k[(head - heads) * dim..][..dim]) };
            let want = reference(head, name);
            for e in 0..dim {
                assert_eq!(got[e], want[cfg.rope_source(e)], "head {head} landed dimension {e}");
            }
        }
        Ok(())
    }

    #[test]
    fn gqa_final_arena_planes_match_standalone_mount_and_record_bytes() -> Result<()> {
        use crate::shared::memory::{weight_arena::{DeviceWeightArena, weight_allocation}, receipts::Inventory};
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        use cuteafd_loader_placement::{serving_capacity::WeightArenaLayout, placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Phase};
        use cuteafd_core::memory_layout::Category;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        let device = Device { library: &library, id: 1 };
        let root = tempfile::tempdir_in(fixture.directory())?;
        let snapshot = root.path().join("draft");
        std::fs::create_dir_all(&snapshot)?;
        let cfg = super::super::dflash::DflashConfig { hidden: 256, intermediate: 256,
            heads: 2, kv_heads: 2, ..config() };
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&serde_json::json!({
            "hidden_size":cfg.hidden, "intermediate_size":cfg.intermediate,
            "num_hidden_layers":cfg.layers, "num_attention_heads":cfg.heads,
            "num_key_value_heads":cfg.kv_heads, "head_dim":cfg.head_dim,
            "rms_norm_eps":cfg.eps, "rope_theta":cfg.theta, "sliding_window":cfg.window,
            "vocab_size":cfg.vocab, "dflash_config":{"block_size":cfg.block,
                "conv_group_size":cfg.group, "conv_kernel_size":2, "mask_token_id":0,
                "selector_rank":cfg.rank, "selector_top_k":16, "target_layer_ids":cfg.taps}
        }))?)?;
        let path = snapshot.join("model.safetensors");
        write_safetensors(&path, &cfg.tensor_shapes().iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        for tensor in read_safetensors_metadata(&path)? {
            let bytes = (0..tensor.byte_length / 2).flat_map(|i| {
                let value = (i % 127) as f32 * 0.015625 - 0.75;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            }).collect::<Vec<_>>();
            file.write_all_at(&bytes, tensor.byte_offset)?;
        }
        for representation in [GlmDraftRepresentation::Bf16Only, GlmDraftRepresentation::Fp8Only] {
            for ranks in [1, 2] { for rank in 0..ranks {
                let expected = cuteafd_loader_plan::draft_physical::gqa_checkpoint_arena_requests(
                    &snapshot, representation, rank, ranks)?;
                assert_eq!(expected, cuteafd_loader_plan::draft_physical::gqa_arena_requests(
                    &cfg, representation, rank, ranks)?);
                #[allow(clippy::too_many_arguments)]
                fn run<'a>(device: Device<'a>, snapshot: &Path, cfg: &super::super::dflash::DflashConfig,
                    rank: usize, ranks: usize, representation: GlmDraftRepresentation,
                    expected: &[(String, usize)], arena: Option<&DeviceWeightArena<'a>>)
                    -> Result<std::collections::BTreeMap<String, Weight<'a>>> {
                    let library = device.library;
                    let path = snapshot.join("model.safetensors");
                    device.run(|| {
                    let requested = std::cell::RefCell::new(Vec::new());
                    let mut end = 0usize;
                    let mut base = None;
                    let mut allocate = |id, name: &str, bytes| {
                        assert_eq!(id, device.id);
                        requested.borrow_mut().push((name.to_owned(), bytes));
                        let owner = weight_allocation(device, arena, name, bytes, crate::shared::memory::TEST_ARENA)?;
                        if let Some(arena) = arena {
                            let offset = end.div_ceil(256) * 256;
                            let root = *base.get_or_insert(owner.buffer.ptr as usize);
                            assert_eq!(owner.buffer.ptr as usize - root, offset);
                            let view = arena.layout().view(name).expect("GQA planned view");
                            assert_eq!((view.offset(), view.bytes()), (offset, bytes));
                            end = offset + bytes;
                        }
                        Ok(owner)
                    };
                    let bytes = if dense::is_recording() { Vec::new() } else { std::fs::read(&path)? };
                    let load = Load::with_prefetched(&library, &snapshot, bytes)?.with_allocator(&mut allocate);
                    let owners = std::cell::RefCell::new(std::collections::BTreeMap::new());
                    gqa_weight_recipe(&cfg, rank, ranks,
                        |name, shape| { owners.borrow_mut().insert(name.to_owned(), Weight::Bf16(load.tensor(name, shape)?)); Ok(()) },
                        |parts, cols, axis| {
                            let value = match axis {
                                Some(axis) => load.matrix_shard(parts, cols, axis, rank, ranks,
                                    representation == GlmDraftRepresentation::Fp8Only, Fp8Scales::Best, std::ptr::null_mut())?,
                                None => load.matrix(parts, cols,
                                    representation == GlmDraftRepresentation::Fp8Only, Fp8Scales::Best, std::ptr::null_mut())?,
                            };
                            owners.borrow_mut().insert(parts.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("+"), value);
                            Ok(())
                        })?;
                    drop(load);
                    drop(allocate);
                    assert_eq!(requested.into_inner(), expected);
                    if let Some(arena) = arena {
                        assert_eq!(end, arena.layout().bytes());
                        assert_eq!(expected.len(), arena.layout().views().len());
                    }
                    Ok(owners.into_inner())
                    })
                }
                let baseline = run(device, &snapshot, &cfg, rank, ranks, representation, &expected, None)?;
                let digest = |owners: &std::collections::BTreeMap<String, Weight<'_>>| device.run(|| {
                    let mut bytes = std::collections::BTreeMap::new();
                    for (name, owner) in owners {
                        let buffers = match owner {
                            Weight::Bf16(owner) => vec![(name.clone(), owner.buffer)],
                            Weight::Fp8(owner) => { let (payload, scales) = owner.buffers();
                                vec![(format!("{name}.payload"), payload), (format!("{name}.scales"), scales)] },
                            Weight::Nvfp4(owner) => { let (w, s, s2) = owner.buffers();
                                vec![(format!("{name}.weight"), w), (format!("{name}.weight_scale"), s),
                                    (format!("{name}.weight_scale_2"), s2)] },
                        };
                        for (name, buffer) in buffers {
                            let mut data = vec![0; buffer.bytes];
                            library.copy_d2h_quiescent(&mut data, buffer)?;
                            assert!(data.iter().any(|&value| value != 0), "unfilled {name}");
                            bytes.insert(name, data);
                        }
                    }
                    Ok(bytes)
                });
                let baseline_bytes = digest(&baseline)?;
                library.release_sync_h2d_staging()?;
                for recorded in [false, true] {
                    let load = cuteafd_loader_plan::draft_physical::GqaLoad::new(&snapshot, &cfg, representation, rank, ranks, recorded)?;
                    assert_eq!(load.mount_column_bytes, if !recorded && ranks == 2 { 256 * 128 * 2 } else { 0 });
                    let arena = DeviceWeightArena::new(device, WeightArenaLayout::new("test/draft", expected.clone())?, crate::shared::memory::TEST_ARENA)?;
                    let owners = if recorded {
                        let (owners, records) = dense::recording(|| run(device, &snapshot, &cfg, rank, ranks, representation, &expected, Some(&arena)))?;
                        assert!(!records.operands.is_empty());
                        let layout = RankLayout::new(records.operands.clone(), records.steps.clone(), device.id)?;
                        assert_eq!(load.push_staging_bytes, layout.host_staging.bytes()?);
                        // The nested DSO fixture path exceeds Unix socket path limits.
                        let sockets = tempfile::tempdir()?;
                        crate::shared::experts::rtx::push::tests::receive_pushed(device, None, root.path(), sockets.path(),
                            &records, None, 6, 1)?;
                        owners
                    } else { run(device, &snapshot, &cfg, rank, ranks, representation, &expected, Some(&arena))? };
                    assert_eq!(library.release_sync_h2d_staging()?, load.sync_upload_bytes,
                        "{representation:?} TP{ranks} rank{rank} record={recorded}");
                    drop(arena);
                    assert_eq!(digest(&owners)?, baseline_bytes, "{representation:?} TP{ranks} rank{rank} record={recorded}");
                    let mut inventory = Inventory::new(CoordinatorDevices::new(&[1])?, "draft",
                        Lifetime { first: Phase::DraftLoad, last: Phase::Growth }, Category::Drafter, "draft owners");
                    for (name, owner) in &owners { owner.allocation_receipts(&mut inventory, name)?; }
                    assert_eq!(inventory.receipts.iter().filter(|receipt| receipt.allocation.view.is_none()).count(), 1);
                    assert_eq!(inventory.receipts.iter().filter(|receipt| receipt.allocation.view.is_some()).count(), expected.len());
                }
            }}
        }
        Ok(())
    }

    #[test]
    fn drafter_and_target_repositories_share_one_namespace_plan() -> Result<()> {
        let root = tempfile::tempdir()?;
        let target = root.path().join("hf-home/hub/models--target/snapshots/a");
        let draft = root.path().join("hf-home/hub/models--draft/snapshots/b");
        write_drafter(&target)?;
        write_drafter(&draft)?;
        let mut operands = Vec::new();
        for snapshot in [&target, &draft] {
            let source = Source::open(snapshot)?;
            for (name, shape) in config().tensor_shapes() {
                let rect = source.rect(&name, &shape)?;
                let bytes = rect.bytes();
                operands.push(Operand { device: 1, bytes, lands: vec![(rect, 0)],
                    buffer: CuteafdDeviceBuffer { bytes, device_id: 1, ..Default::default() } });
            }
        }
        let layout = RankLayout::new(operands, Vec::new(), 1)?;
        let plan = layout.checked(root.path(), 8, 7)?;
        assert_eq!(plan.plan.files.len(), 2);
        assert!(plan.plan.files.iter().any(|file| file.contains("models--target/")));
        assert!(plan.plan.files.iter().any(|file| file.contains("models--draft/")));
        assert!(plan.plan.entries.iter().all(|entry| entry.rank == 7));
        let bytes = config().tensor_shapes().iter().map(|(_, s)| s.iter().product::<usize>() * 2).sum::<usize>();
        assert_eq!(plan.totals.rank_bytes[7], (2 * bytes) as u64);
        assert!(layout.checked(&target, 8, 7).is_err(), "snapshot root must not masquerade as namespace root");
        Ok(())
    }

    #[test]
    fn kimi_mla_drafter_joins_target_namespace_at_one_and_two_coordinator_ranks() -> Result<()> {
        use cuteafd_loader_io::formats::mla::MlaGeometry;
        use cuteafd_loader_plan::{formats::dflash::MlaDflashConfig, formats::block_dspark::DsparkRotaryPlan};
        let cfg = MlaDflashConfig { hidden_stream: Default::default(), mla: MlaGeometry { hidden: 128, heads: 2,
            q_rank: 128, kv_rank: 128, nope: 64, rope: 64, value: 64 },
            intermediate: 128, eps: 1e-5, block: 8, group: 16, selector_rank: 256,
            selector_top_k: 16, taps: vec![0, 1], vocab: 32, mask_token: 0,
            max_context: 8192, windows: vec![Some(4096), Some(4096), Some(4096), Some(4096), None],
            rotary: DsparkRotaryPlan { inv_freq: vec![1.; 32], attention_factor: 1., softmax_factor: 1. },
            kind: cuteafd_core::coordinator_programs::MlaDraftKind::Dflash2, markov_rank: 0 };
        let root = tempfile::tempdir()?;
        let target = root.path().join("hf-home/hub/models--target/snapshots/a");
        let draft = root.path().join("hf-home/hub/models--lightseekorg--kimi-k3-dflash2/snapshots/b");
        write_drafter(&target)?;
        std::fs::create_dir_all(&draft)?;
        let shapes = cfg.tensor_shapes();
        let tensors = shapes.iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>();
        write_safetensors(&draft.join("model.safetensors"), &tensors);
        let source = Source::open(&draft)?;
        source.rect("fc.weight", &[128, 256])?;
        let expected = shapes.iter().map(|(_, shape)| shape.iter().product::<usize>() * 2).sum::<usize>();
        for ranks in [1, 2] {
            let device = ranks as i32 - 1;
            let mut operands = shapes.iter().map(|(name, shape)| -> Result<_> {
                let rect = source.rect(name, shape)?;
                Ok(Operand { device, bytes: rect.bytes(), lands: vec![(rect.clone(), 0)],
                    buffer: CuteafdDeviceBuffer { bytes: rect.bytes(), device_id: device, ..Default::default() } })
            }).collect::<Result<Vec<_>>>()?;
            let target_source = Source::open(&target)?;
            let rect = target_source.rect("norm.weight", &[128])?;
            let target_bytes = rect.bytes();
            operands.push(Operand { device, bytes: target_bytes, lands: vec![(rect, 0)],
                buffer: CuteafdDeviceBuffer { bytes: target_bytes, device_id: device, ..Default::default() } });
            let layout = RankLayout::new(operands, Vec::new(), device)?;
            let plan = layout.checked(root.path(), 6 + ranks, 6 + ranks - 1)?;
            assert_eq!(plan.plan.files.len(), 2);
            assert!(plan.plan.files.iter().any(|file| file.contains("models--lightseekorg--kimi-k3-dflash2/")));
            assert!(plan.plan.files.iter().any(|file| file.contains("models--target/")));
            assert!(plan.plan.entries.iter().all(|entry| entry.rank as usize == 6 + ranks - 1));
            assert_eq!(plan.totals.rank_bytes[6 + ranks - 1], (expected + target_bytes) as u64);
            assert!(layout.checked(&target, 6 + ranks, 6 + ranks - 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn fp8_concat_steps_cover_disjoint_tiles_without_bf16_residency() -> Result<()> {
        let cols = 128;
        let per = STEP_BYTES / (cols * 2);
        let rect = |name: &str, rows| Rect { name: name.into(), path: "draft".into(), base: 0,
            row_bytes: cols * 2, rows: 0..rows, cols: 0..cols * 2 };
        let rows = per + 32;
        let mut values = vec![0u8; 2 * rows * cols];
        let mut scales = vec![0u8; 2 * rows * cols / 128 * 4];
        let buffer = |data: &mut [u8]| CuteafdDeviceBuffer { ptr: data.as_mut_ptr().cast(),
            bytes: data.len(), device_id: 1, ..Default::default() };
        let steps = pack_steps(vec![rect("gate", rows), rect("up", rows)], cols, Fp8Scales::Amax,
            buffer(&mut values), buffer(&mut scales))?;
        assert_eq!(steps.len(), 4);
        assert!(steps.iter().all(|step| step.device == 1 && step.bytes() <= STEP_BYTES));
        let mut packed_bytes = 0;
        for step in steps {
            let Job::W8a16Pack { n, k, packed, scale, .. } = step.jobs[0] else { panic!("pack job") };
            assert_eq!(n % 16, 0);
            assert_eq!(packed.ptr as usize - values.as_ptr() as usize, packed_bytes);
            assert_eq!(scale.ptr as usize - scales.as_ptr() as usize, packed_bytes / 128 * 4);
            packed_bytes += n * k;
        }
        assert_eq!(packed_bytes, 2 * rows * cols);
        Ok(())
    }

    #[test]
    fn fp8_sharded_steps_preserve_source_windows_and_local_destinations() -> Result<()> {
        let cols = 128;
        let rows = STEP_BYTES / (cols * 2) + 32;
        let source = Rect { name: "down".into(), path: "draft".into(), base: 31,
            row_bytes: cols * 4, rows: 16..16 + rows * 2, cols: 0..cols * 4 };
        let selected = shard(shard(source.clone(), ShardAxis::Rows, 1, 2)?, ShardAxis::Columns, 1, 2)?;
        let mut values = vec![0u8; rows * cols];
        let mut scales = vec![0u8; rows * cols / 128 * 4];
        let buffer = |data: &mut [u8]| CuteafdDeviceBuffer { ptr: data.as_mut_ptr().cast(),
            bytes: data.len(), device_id: 3, ..Default::default() };
        let steps = pack_steps(vec![selected.clone()], cols, Fp8Scales::Amax,
            buffer(&mut values), buffer(&mut scales))?;
        assert_eq!(steps.len(), 2);
        let mut completed = 0;
        for step in steps {
            assert_eq!(step.device, 3);
            assert!(step.bytes() <= STEP_BYTES);
            assert_eq!(step.rects.len(), 1);
            let rect = &step.rects[0];
            let Job::W8a16Pack { n, k, packed, scale, .. } = step.jobs[0] else { panic!("pack job") };
            assert_eq!((rect.base, rect.row_bytes, rect.cols.clone()),
                (source.base, source.row_bytes, cols * 2..cols * 4));
            assert_eq!(rect.rows, selected.rows.start + completed..selected.rows.start + completed + n);
            assert_eq!((n % 16, k), (0, cols));
            assert_eq!(packed.ptr as usize - values.as_ptr() as usize, completed * cols);
            assert_eq!(scale.ptr as usize - scales.as_ptr() as usize, completed * cols / 128 * 4);
            assert_eq!((packed.bytes, scale.bytes), (n * cols, n * cols / 128 * 4));
            completed += n;
        }
        assert_eq!(completed, rows);
        Ok(())
    }

    #[test]
    fn absorption_geometry_rejects_empty_overflow_and_oversized_heads() {
        for (heads, nope, value, latent) in [(0, 192, 256, 512), (1, 0, 256, 512),
            (1, 192, 0, 512), (1, 192, 256, 0), (1, usize::MAX, 1, 512),
            (1, 192, 256, usize::MAX), (usize::MAX, 192, 256, 512), (1, 192, 256, STEP_BYTES)] {
            assert!(absorb_geometry(heads, nope, value, latent).is_err());
        }
        assert_eq!(absorb_geometry(8, 192, 256, 512).unwrap(), (448, 458752, 196608, 262144));
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn mla_absorption_and_deferred_norms_match_mount_after_push_commit() -> Result<()> {
        use crate::shared::memory::device::Device;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        let path = root.path().join("draft.bin");
        let (heads, nope, value, latent) = (80usize, 192usize, 256usize, 512usize);
        let (rows, _, uk_head, uv_head) = absorb_geometry(heads, nope, value, latent)?;
        let source = (0..heads * rows * latent).flat_map(|i|
            ((i as u16).wrapping_mul(29) ^ ((i >> 16) as u16)).to_le_bytes()).collect::<Vec<_>>();
        std::fs::write(&path, &source)?;
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        let mut at = source.len();
        let mut norms = Vec::new();
        for cols in [256usize, 512] {
            let bytes = (0..3 * cols).flat_map(|i| {
                let row = i / cols;
                let value = if row == 0 { 0.0f32 } else if row == 1 { 1.0 } else { ((i % 7) as f32 - 3.0) * 0.25 };
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            }).collect::<Vec<_>>();
            file.write_all_at(&bytes, at as u64)?;
            norms.push(Rect { name: format!("markov-{cols}"), path: path.clone(), base: at as u64,
                row_bytes: cols * 2, rows: 0..3, cols: 0..cols * 2 });
            at += bytes.len();
        }
        let device = Device { library: &library, id: 1 };
        let load = || device.run(|| {
            let dense = DenseLoad::mount(&library);
            let uk = DeviceAllocation::new(&library, heads * uk_head, crate::shared::memory::TEST)?;
            let uv = DeviceAllocation::new(&library, heads * uv_head, crate::shared::memory::TEST)?;
            absorb_into(&dense, Rect { name: "kv_b".into(), path: path.clone(), base: 0,
                row_bytes: latent * 2, rows: 0..heads * rows, cols: 0..latent * 2 },
                heads, nope, value, latent, uk.buffer, uv.buffer, std::ptr::null_mut())?;
            let mut owners = vec![uk, uv];
            for rect in &norms {
                let values = DeviceAllocation::new(&library, rect.bytes(), crate::shared::memory::TEST)?;
                let output = DeviceAllocation::new(&library, 3 * 4, crate::shared::memory::TEST)?;
                // Poison output to prove recording does not run a Finish early.
                library.copy_h2d(output.buffer, &[0xff; 12])?;
                dense.operand(Operand { device: 1, bytes: rect.bytes(), buffer: values.buffer,
                    lands: vec![(rect.clone(), 0)] })?;
                dense.finish(Finish::RowNorms { source: values.buffer, norms: output.buffer,
                    rows: 3, cols: rect.width() / 2 }, std::ptr::null_mut())?;
                owners.extend([values, output]);
            }
            Ok(owners)
        });
        let mounted = load()?;
        let (pushed, records) = dense::recording(load)?;
        assert_eq!((records.operands.len(), records.steps.len(), records.finishes.len()), (2, 2, 2));
        assert!(records.steps.iter().all(|step| step.bytes() <= STEP_BYTES));
        let read = |owner: &DeviceAllocation<'_>| device.run(|| {
            let mut bytes = vec![0; owner.buffer.bytes];
            library.copy_d2h_quiescent(&mut bytes, owner.buffer)?;
            Ok(bytes)
        });
        for index in [3, 5] { assert_eq!(read(&pushed[index])?, [0xff; 12]); }
        let sockets = tempfile::tempdir_in(fixture.directory())?;
        crate::shared::experts::rtx::push::tests::receive_pushed(device, None, root.path(), sockets.path(),
            &records, None, 6, 1)?;
        for (index, (expected, actual)) in mounted.iter().zip(&pushed).enumerate() {
            assert_eq!(read(expected)?, read(actual)?, "owner {index}");
        }
        let (uk, uv) = (read(&pushed[0])?, read(&pushed[1])?);
        for h in 0..heads {
            for c in 0..latent {
                for r in 0..nope {
                    let src = ((h * rows + r) * latent + c) * 2;
                    let dst = ((h * latent + c) * nope + r) * 2;
                    assert_eq!(&uk[dst..dst + 2], &source[src..src + 2]);
                }
            }
            let start = (h * rows + nope) * latent * 2;
            assert_eq!(&uv[h * uv_head..(h + 1) * uv_head], &source[start..start + uv_head]);
        }
        for (index, cols) in [(3, 256usize), (5, 512)] {
            let bytes = read(&pushed[index])?;
            let floats = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
            let expected = if cols == 256 { [0.0f32, 16.0] } else { [1e-6f32, (cols as f32).sqrt().mul_add(1.0001, 1e-6)] };
            assert_eq!(floats[0].to_bits(), expected[0].to_bits());
            assert_eq!(floats[1].to_bits(), expected[1].to_bits());
            assert!(floats[2].is_finite() && floats[2] > 0.0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn ml4_recipe_joins_target_rank_and_matches_mount_after_commit() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation::Bf16Only};
        use cuteafd_loader_io::formats::mla::MlaGeometry;
        use cuteafd_loader_plan::{formats::dflash::MlaDflashConfig, formats::block_dspark::DsparkRotaryPlan};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        let snapshot = root.path().join("models--ml4/snapshots/test");
        std::fs::create_dir_all(&snapshot)?;
        // Scaled source dimensions retain the native packing/rank/window recipe;
        // no target or drafter execution programs are needed for load replay.
        let cfg = MlaDflashConfig { hidden_stream: Default::default(), mla: MlaGeometry { hidden: 128, heads: 2, q_rank: 0,
            kv_rank: 128, nope: 64, rope: 64, value: 128 }, intermediate: 128, eps: 1e-5,
            block: 3, group: 0, selector_rank: 512, selector_top_k: 0, taps: vec![0, 1],
            vocab: 16, mask_token: 0, max_context: 4096, windows: vec![Some(2048); 2],
            rotary: DsparkRotaryPlan { inv_freq: vec![1.; 32], attention_factor: 1., softmax_factor: 1. },
            kind: cuteafd_core::coordinator_programs::MlaDraftKind::Ml4Dspark, markov_rank: 512 };
        let shapes = cfg.tensor_shapes();
        let tensors = shapes.iter().map(|(name, shape)| t(name.clone(), "BF16", shape))
            .chain(std::iter::once(t("model.norm.weight", "BF16", &[128]))).collect::<Vec<_>>();
        let path = snapshot.join("model.safetensors");
        write_safetensors(&path, &tensors);
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        for tensor in read_safetensors_metadata(&path)? {
            let bytes = (0..tensor.byte_length / 2).flat_map(|i|
                (((i % 7) as f32 * 0.25).to_bits().wrapping_shr(16) as u16).to_le_bytes()).collect::<Vec<_>>();
            file.write_all_at(&bytes, tensor.byte_offset)?;
        }
        let layout = cfg.runtime_layout(Bf16Only, GlmDraftCapacity::new(1, 1, 3)?,
            4096, 4096, 1, 0, cuteafd_core::MlaKvLayout::Fp8)?;
        let source = Source::open(&snapshot)?;
        let device = Device { library: &library, id: 1 };
        let load = || device.run(|| {
            let dense = DenseLoad::mount(&library);
            let mut owners = std::collections::BTreeMap::new();
            for weight in layout.weight_destinations() {
                let owner = DeviceAllocation::new(&library, (weight.shape.iter().product::<usize>() * 2).max(256), crate::shared::memory::TEST)?;
                if weight.packing == cuteafd_loader_plan::formats::dflash::MlaDraftPacking::UnitScale {
                    library.copy_h2d(owner.buffer, &weight.pack(&mut |_, _| unreachable!())?)?;
                }
                owners.insert(weight.owner.clone(), owner);
            }
            mla_weights_into(&dense, layout.weight_destinations(), &cfg.mla,
                |name| Ok(owners.get(name).context("fixture destination")?.buffer),
                &|name, shape| source.rect(name, shape), std::ptr::null_mut())?;
            let norms = DeviceAllocation::new(&library, cfg.vocab * 4, crate::shared::memory::TEST)?;
            dense.finish(Finish::RowNorms { source: owners["weight.autoregressive_head.output.weight"].buffer,
                norms: norms.buffer, rows: cfg.vocab, cols: cfg.markov_rank }, std::ptr::null_mut())?;
            owners.insert("markov_norms".into(), norms);
            let target = DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?;
            dense.operand(Operand { device: 1, buffer: target.buffer, bytes: 256,
                lands: vec![(source.rect("model.norm.weight", &[128])?, 0)] })?;
            owners.insert("target.norm".into(), target);
            Ok(owners)
        });
        let mounted = load()?;
        let (pushed, records) = dense::recording(load)?;
        let rank = RankLayout::new(records.operands.clone(), records.steps.clone(), 1)?.with_finishes(&records.finishes);
        let plan = rank.checked(root.path(), 8, 7)?;
        let bytes = shapes.iter().map(|(_, shape)| shape.iter().product::<usize>() * 2).sum::<usize>();
        assert_eq!(plan.totals.rank_bytes[7], (bytes + 256) as u64);
        assert_eq!(plan.plan.files.len(), 1);
        assert!(plan.plan.entries.iter().all(|entry| entry.rank == 7));
        assert_eq!(records.finishes.len(), 1);
        let names = records.operands.iter().flat_map(|o| o.lands.iter().map(|(r, _)| &r.name))
            .chain(records.steps.iter().flat_map(|s| s.rects.iter().map(|r| &r.name)))
            .collect::<std::collections::BTreeSet<_>>();
        for (name, _) in &shapes { assert!(names.contains(name), "missing draft source {name}"); }
        assert!(names.contains(&"model.norm.weight".to_owned()));
        let sockets = tempfile::tempdir_in(fixture.directory())?;
        crate::shared::experts::rtx::push::tests::receive_pushed(device, None, root.path(), sockets.path(),
            &records, None, 6, 1)?;
        for (name, expected) in &mounted {
            let actual = &pushed[name];
            let read = |owner: &DeviceAllocation<'_>| device.run(|| {
                let mut bytes = vec![0; owner.buffer.bytes];
                library.copy_d2h_quiescent(&mut bytes, owner.buffer)?;
                Ok(bytes)
            });
            // Sub-256-byte allocation padding is not checkpoint state.
            let bytes = layout.weight_destinations().iter().find(|w| w.owner == *name)
                .map_or(expected.buffer.bytes, |w| w.shape.iter().product::<usize>() * 2);
            assert_eq!(&read(expected)?[..bytes], &read(actual)?[..bytes], "{name}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn muse_drafter_all_tensor_bytes_match_mount_after_push_commit() -> Result<()> {
        use crate::shared::memory::device::Device;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        let snapshot = root.path().join("models--muse-draft/snapshots/test");
        write_drafter(&snapshot)?;
        let device = Device { library: &library, id: 1 };
        let shapes = config().tensor_shapes();
        // Fuse the production GQA destinations: Q/K/V and gate/up share owners;
        // every other source keeps its native shape, including the 3-D bases.
        let mut groups = shapes.iter().map(|(name, shape)| vec![(name.clone(), shape.clone())]).collect::<Vec<_>>();
        for layer in 0..config().layers {
            for suffixes in [vec!["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
                vec!["mlp.gate_proj.weight", "mlp.up_proj.weight"]] {
                let mut fused = Vec::new();
                for suffix in suffixes {
                    let name = format!("layers.{layer}.{suffix}");
                    let at = groups.iter().position(|group| group[0].0 == name).context("fused source")?;
                    fused.extend(groups.remove(at));
                }
                groups.push(fused);
            }
        }
        let load = || device.run(|| {
            // Mount keeps its existing full-file prefetch; recording must ignore it.
            let bytes = if dense::is_recording() { Vec::new() } else { std::fs::read(snapshot.join("model.safetensors"))? };
            let load = Load::with_prefetched(&library, &snapshot, bytes)?;
            load.validate(shapes.clone())?;
            groups.iter().map(|group| {
                if group.len() == 1 { return load.tensor(&group[0].0, &group[0].1); }
                let cols = group[0].1[1];
                let parts = group.iter().map(|(name, shape)| (name.as_str(), shape[0])).collect::<Vec<_>>();
                let Weight::Bf16(owner) = load.matrix(&parts, cols, false, Fp8Scales::Amax, std::ptr::null_mut())?
                    else { unreachable!("BF16 fixture") };
                Ok(owner)
            }).collect::<Result<Vec<_>>>()
        });
        let mounted = load()?;
        let (pushed, records) = dense::recording(load)?;
        assert_eq!(records.operands.len(), shapes.len() - 3 * config().layers);
        assert_eq!(records.operands.iter().map(|operand| operand.lands.len()).sum::<usize>(), shapes.len());
        let layout = RankLayout::new(records.operands.clone(), Vec::new(), 1)?;
        let plan = layout.checked(root.path(), 8, 7)?;
        let source_bytes = shapes.iter().map(|(_, shape)| shape.iter().product::<usize>() * 2).sum::<usize>();
        assert_eq!(plan.totals.rank_bytes[7], source_bytes as u64);
        assert_eq!(plan.plan.files.len(), 1);
        assert!(plan.plan.files[0].contains("models--muse-draft/"));
        assert!(records.steps.is_empty() && records.finishes.is_empty());
        assert!(records.operands.iter().all(|operand| operand.device == 1));
        let sockets = tempfile::tempdir_in(fixture.directory())?;
        // The same receive_rank completion/commit protocol as serving, no GPU.
        crate::shared::experts::rtx::push::tests::receive_pushed(device, None, root.path(), sockets.path(),
            &records, None, 6, 1)?;
        for (((group, expected), actual), operand) in groups.iter().zip(&mounted).zip(&pushed).zip(&records.operands) {
            let bytes = operand.bytes;
            let read = |owner: &DeviceAllocation<'_>| device.run(|| {
                let mut out = vec![0u8; bytes];
                library.copy_d2h_quiescent(&mut out, owner.buffer)?;
                Ok(out)
            });
            let expected_bytes = read(expected)?;
            assert_eq!(expected_bytes, read(actual)?, "{group:?}");
            let source = Source::open(&snapshot)?;
            let native = group.iter().map(|(name, shape)| {
                let rect = source.rect(name, shape)?;
                let mut bytes = vec![0; rect.bytes()];
                rect.read(&mut bytes)?;
                Ok(bytes)
            }).collect::<Result<Vec<_>>>()?.into_iter().flatten().collect::<Vec<_>>();
            assert_eq!(expected_bytes, native, "mount concatenation {group:?}");
        }
        Ok(())
    }

    #[test]
    fn nvfp4_context_kv_suffix_offsets_and_sibling_scale_fusion() -> Result<()> {
        // Muse-Glimmer TP1 fused qkv: q=4096, k=1024, v=1024, K=6656.
        let fused_tp1 = [Nvfp4Part { row_offset: 0, rows: 6144, scale2_byte_offset: 0 }];
        assert_eq!(
            plan_nvfp4_slices(&fused_tp1, 6144, 6656, 0, 6144)?,
            vec![Nvfp4LaunchSlice {
                weight_byte_offset: 0,
                scale_byte_offset: 0,
                scale2_byte_offset: 0,
                out_byte_offset: 0,
                n: 6144,
            }]
        );
        // Context K/V suffix (`first = q_rows = 4096`, `n = 2 * kv = 2048`) MUST shift BOTH
        // weight by `first * (k / 2)` AND weight_scale by `first * (k / 16)`, leaving scale2 unchanged.
        assert_eq!(
            plan_nvfp4_slices(&fused_tp1, 6144, 6656, 4096, 2048)?,
            vec![Nvfp4LaunchSlice {
                weight_byte_offset: 4096 * (6656 / 2),
                scale_byte_offset: 4096 * (6656 / 16),
                scale2_byte_offset: 0,
                out_byte_offset: 0,
                n: 2048,
            }]
        );

        // Muse-Glimmer TP2 fused qkv: q=2048, k=512, v=512, K=6656.
        let fused_tp2 = [Nvfp4Part { row_offset: 0, rows: 3072, scale2_byte_offset: 0 }];
        assert_eq!(
            plan_nvfp4_slices(&fused_tp2, 3072, 6656, 2048, 1024)?,
            vec![Nvfp4LaunchSlice {
                weight_byte_offset: 2048 * (6656 / 2),
                scale_byte_offset: 2048 * (6656 / 16),
                scale2_byte_offset: 0,
                out_byte_offset: 0,
                n: 1024,
            }]
        );

        // Unfused qkv (distinct sibling weight_scale_2 packed at offsets 0, 4, 8):
        // full qkv dispatches 3 slices with BF16 out_byte_offsets 0, 4096*2, 5120*2;
        // context K/V suffix dispatches 2 slices (k and v) with out_byte_offsets 0 and 1024*2!
        let unfused = [
            Nvfp4Part { row_offset: 0, rows: 4096, scale2_byte_offset: 0 },
            Nvfp4Part { row_offset: 4096, rows: 1024, scale2_byte_offset: 4 },
            Nvfp4Part { row_offset: 5120, rows: 1024, scale2_byte_offset: 8 },
        ];
        assert_eq!(
            plan_nvfp4_slices(&unfused, 6144, 6656, 0, 6144)?,
            vec![
                Nvfp4LaunchSlice {
                    weight_byte_offset: 0,
                    scale_byte_offset: 0,
                    scale2_byte_offset: 0,
                    out_byte_offset: 0,
                    n: 4096,
                },
                Nvfp4LaunchSlice {
                    weight_byte_offset: 4096 * (6656 / 2),
                    scale_byte_offset: 4096 * (6656 / 16),
                    scale2_byte_offset: 4,
                    out_byte_offset: 4096 * 2,
                    n: 1024,
                },
                Nvfp4LaunchSlice {
                    weight_byte_offset: 5120 * (6656 / 2),
                    scale_byte_offset: 5120 * (6656 / 16),
                    scale2_byte_offset: 8,
                    out_byte_offset: 5120 * 2,
                    n: 1024,
                },
            ]
        );
        assert_eq!(
            plan_nvfp4_slices(&unfused, 6144, 6656, 4096, 2048)?,
            vec![
                Nvfp4LaunchSlice {
                    weight_byte_offset: 4096 * (6656 / 2),
                    scale_byte_offset: 4096 * (6656 / 16),
                    scale2_byte_offset: 4,
                    out_byte_offset: 0,
                    n: 1024,
                },
                Nvfp4LaunchSlice {
                    weight_byte_offset: 5120 * (6656 / 2),
                    scale_byte_offset: 5120 * (6656 / 16),
                    scale2_byte_offset: 8,
                    out_byte_offset: 1024 * 2,
                    n: 1024,
                },
            ]
        );

        // Invalid K alignment and out-of-range slices fail closed.
        assert!(plan_nvfp4_slices(&fused_tp1, 6144, 192, 0, 6144).is_err());
        assert!(plan_nvfp4_slices(&fused_tp1, 6144, 6656, 4096, 2049).is_err());
        assert!(plan_nvfp4_slices(&fused_tp1, 6144, 6656, 0, 0).is_err());
        Ok(())
    }

    #[test]
    fn nvfp4_gqa_arena_push_load_and_sibling_scale_comparison() -> Result<()> {
        use crate::shared::memory::{
            receipts::Inventory,
            weight_arena::{weight_allocation, DeviceWeightArena},
        };
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_plan::draft_representation::{
            gqa_matrix_storage, GlmDraftRepresentation, GqaMatrixStorage,
        };
        use cuteafd_loader_placement::{
            placement::planner::{CoordinatorDevices, Lifetime, Phase},
            serving_capacity::WeightArenaLayout,
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        let device = Device { library: &library, id: 1 };
        let root = tempfile::tempdir_in(fixture.directory())?;
        let snapshot = root.path().join("nvfp4-draft");
        std::fs::create_dir_all(&snapshot)?;
        // Small valid geometry with TP2 column-shardable K % 128 == 0 (`heads=2*128=256`, `inter=256`).
        let cfg = super::super::dflash::DflashConfig {
            hidden: 256,
            intermediate: 256,
            heads: 2,
            kv_heads: 2,
            layers: 1,
            ..config()
        };
        std::fs::write(
            snapshot.join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "hidden_size": cfg.hidden,
                "intermediate_size": cfg.intermediate,
                "num_hidden_layers": cfg.layers,
                "num_attention_heads": cfg.heads,
                "num_key_value_heads": cfg.kv_heads,
                "head_dim": cfg.head_dim,
                "rms_norm_eps": cfg.eps,
                "rope_theta": cfg.theta,
                "sliding_window": cfg.window,
                "vocab_size": cfg.vocab,
                "dflash_config": {
                    "block_size": cfg.block,
                    "conv_group_size": cfg.group,
                    "conv_kernel_size": 2,
                    "mask_token_id": 0,
                    "selector_rank": cfg.rank,
                    "selector_top_k": 16,
                    "target_layer_ids": cfg.taps
                },
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16
                }
            }))?,
        )?;

        let write_nvfp4_checkpoint = |distinct_siblings: bool| -> Result<PathBuf> {
            let entries = std::cell::RefCell::new(Vec::new());
            gqa_weight_recipe_with_kind(
                &cfg,
                0,
                1,
                |name, shape| {
                    entries.borrow_mut().push(t(name, "BF16", shape));
                    Ok(())
                },
                |parts, cols, _axis, kind| {
                    match gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, kind) {
                        GqaMatrixStorage::Bf16 => {
                            for &(name, rows) in parts {
                                entries.borrow_mut().push(t(name, "BF16", &[rows, cols]));
                            }
                        }
                        GqaMatrixStorage::Nvfp4W4a16 => {
                            for &(name, rows) in parts {
                                let stem = name.strip_suffix(".weight").unwrap();
                                entries.borrow_mut().push(t(name, "U8", &[rows, cols / 2]));
                                entries.borrow_mut().push(t(format!("{stem}.weight_scale"), "F8_E4M3", &[rows, cols / 16]));
                                entries.borrow_mut().push(t(format!("{stem}.weight_scale_2"), "F32", &[]));
                            }
                        }
                        GqaMatrixStorage::Fp8 => unreachable!(),
                    }
                    Ok(())
                },
            )?;
            let path = snapshot.join("model.safetensors");
            write_safetensors(&path, &entries.into_inner());
            let file = std::fs::OpenOptions::new().write(true).open(&path)?;
            for (idx, tensor) in read_safetensors_metadata(&path)?.into_iter().enumerate() {
                let bytes = if tensor.name.ends_with(".weight_scale_2") {
                    let scale: f32 = if !distinct_siblings {
                        // Match real Muse-Glimmer: identical scale2 across q/k/v and across gate/up.
                        if tensor.name.contains("self_attn.q_proj")
                            || tensor.name.contains("self_attn.k_proj")
                            || tensor.name.contains("self_attn.v_proj")
                        {
                            0.00025
                        } else if tensor.name.contains("gate_proj") || tensor.name.contains("up_proj") {
                            0.00050
                        } else {
                            0.00075
                        }
                    } else {
                        // Distinct 4-byte scalar per tensor!
                        0.0001 * ((idx + 1) as f32)
                    };
                    scale.to_le_bytes().to_vec()
                } else {
                    (0..tensor.byte_length)
                        .map(|i| (((i as usize + idx * 17) % 251) + 1) as u8)
                        .collect::<Vec<_>>()
                };
                file.write_all_at(&bytes, tensor.byte_offset)?;
            }
            Ok(path)
        };

        for distinct_siblings in [false, true] {
            let path = write_nvfp4_checkpoint(distinct_siblings)?;
            for ranks in [1usize, 2] {
                for rank in 0..ranks {
                    let expected = cuteafd_loader_plan::draft_physical::gqa_checkpoint_arena_requests(
                        &snapshot,
                        GlmDraftRepresentation::Nvfp4W4a16,
                        rank,
                        ranks,
                    )?;
                    assert_eq!(
                        expected,
                        cuteafd_loader_plan::draft_physical::gqa_arena_requests(
                            &cfg,
                            GlmDraftRepresentation::Nvfp4W4a16,
                            rank,
                            ranks,
                        )?
                    );
                    #[allow(clippy::too_many_arguments)]
                    fn run<'a>(
                        device: Device<'a>,
                        snapshot: &Path,
                        path: &Path,
                        cfg: &super::super::dflash::DflashConfig,
                        rank: usize,
                        ranks: usize,
                        expected: &[(String, usize)],
                        arena: Option<&DeviceWeightArena<'a>>,
                    ) -> Result<std::collections::BTreeMap<String, Weight<'a>>> {
                        device.run(|| {
                            let requested = std::cell::RefCell::new(Vec::new());
                            let mut end = 0usize;
                            let mut base = None;
                            let mut allocate = |id, name: &str, bytes| {
                                assert_eq!(id, device.id);
                                requested.borrow_mut().push((name.to_owned(), bytes));
                                let owner = weight_allocation(device, arena, name, bytes, crate::shared::memory::TEST_ARENA)?;
                                if let Some(arena) = arena {
                                    let offset = end.div_ceil(256) * 256;
                                    let root_ptr = *base.get_or_insert(owner.buffer.ptr as usize);
                                    assert_eq!(owner.buffer.ptr as usize - root_ptr, offset);
                                    let view = arena.layout().view(name).expect("NVFP4 GQA planned view");
                                    assert_eq!((view.offset(), view.bytes()), (offset, bytes));
                                    end = offset + bytes;
                                }
                                Ok(owner)
                            };
                            let bytes = if dense::is_recording() { Vec::new() } else { std::fs::read(path)? };
                            let load = Load::with_prefetched(device.library, snapshot, bytes)?.with_allocator(&mut allocate);
                            load.validate_gqa(cfg, GlmDraftRepresentation::Nvfp4W4a16)?;
                            let owners = std::cell::RefCell::new(std::collections::BTreeMap::new());
                            gqa_weight_recipe_with_kind(
                                cfg,
                                rank,
                                ranks,
                                |name, shape| {
                                    owners.borrow_mut().insert(name.to_owned(), Weight::Bf16(load.tensor(name, shape)?));
                                    Ok(())
                                },
                                |parts, cols, axis, kind| {
                                    let storage = gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, kind);
                                    let value = load.matrix_with_storage(
                                        parts, cols, axis, rank, ranks, storage, Fp8Scales::Best, std::ptr::null_mut(),
                                    )?;
                                    let key = parts.iter().map(|(n, _)| *n).collect::<Vec<_>>().join("+");
                                    owners.borrow_mut().insert(key, value);
                                    Ok(())
                                },
                            )?;
                            drop(load);
                            drop(allocate);
                            assert_eq!(requested.into_inner(), expected);
                            if let Some(arena) = arena {
                                assert_eq!(end, arena.layout().bytes());
                                assert_eq!(expected.len(), arena.layout().views().len());
                            }
                            Ok(owners.into_inner())
                        })
                    }

                    let read_all = |owners: &std::collections::BTreeMap<String, Weight<'_>>| -> Result<std::collections::BTreeMap<String, Vec<u8>>> {
                        device.run(|| {
                            let mut out = std::collections::BTreeMap::new();
                            for (name, owner) in owners {
                                match owner {
                                    Weight::Bf16(alloc) => {
                                        let mut buf = vec![0u8; alloc.buffer.bytes];
                                        library.copy_d2h_quiescent(&mut buf, alloc.buffer)?;
                                        out.insert(name.clone(), buf);
                                    }
                                    Weight::Nvfp4(nv) => {
                                        let (w, s, s2) = nv.buffers();
                                        let w_len = nv.rows * (nv.cols / 2);
                                        let mut wb = vec![0u8; w_len];
                                        library.copy_d2h_quiescent(&mut wb, view(w, 0, w_len)?)?;
                                        let s_len = nv.rows * (nv.cols / 16);
                                        let mut sb = vec![0u8; s_len];
                                        library.copy_d2h_quiescent(&mut sb, view(s, 0, s_len)?)?;
                                        let s2_len = nv.parts.len() * 4;
                                        let mut s2b = vec![0u8; s2_len];
                                        library.copy_d2h_quiescent(&mut s2b, view(s2, 0, s2_len)?)?;
                                        out.insert(format!("{name}.weight"), wb);
                                        out.insert(format!("{name}.weight_scale"), sb);
                                        out.insert(format!("{name}.weight_scale_2"), s2b);
                                    }
                                    Weight::Fp8(_) => panic!("unexpected FP8 weight in Nvfp4W4a16 fixture"),
                                }
                            }
                            Ok(out)
                        })
                    };

                    let baseline = run(device, &snapshot, &path, &cfg, rank, ranks, &expected, None)?;
                    // Check fusion decision from 4-byte sibling scalar comparison!
                    let qkv_key = "layers.0.self_attn.q_proj.weight+layers.0.self_attn.k_proj.weight+layers.0.self_attn.v_proj.weight";
                    let gate_up_key = "layers.0.mlp.gate_proj.weight+layers.0.mlp.up_proj.weight";
                    let Weight::Nvfp4(qkv) = &baseline[qkv_key] else { panic!("qkv must be Nvfp4") };
                    let Weight::Nvfp4(gate_up) = &baseline[gate_up_key] else { panic!("gate_up must be Nvfp4") };
                    if !distinct_siblings {
                        assert!(qkv.is_fused(), "identical q/k/v weight_scale_2 must fuse");
                        assert!(gate_up.is_fused(), "identical gate/up weight_scale_2 must fuse");
                    } else {
                        assert!(!qkv.is_fused() && qkv.parts.len() == 3, "distinct q/k/v weight_scale_2 must stay unfused");
                        assert_eq!(qkv.parts.iter().map(|p| p.scale2_byte_offset).collect::<Vec<_>>(), vec![0, 4, 8]);
                        assert!(!gate_up.is_fused() && gate_up.parts.len() == 2, "distinct gate/up weight_scale_2 must stay unfused");
                        assert_eq!(gate_up.parts.iter().map(|p| p.scale2_byte_offset).collect::<Vec<_>>(), vec![0, 4]);
                    }
                    // Conv and selector stay BF16; fc is NVFP4 on BOTH ranks!
                    assert!(matches!(baseline["layers.0.attention_conv.kernel_projection.weight"], Weight::Bf16(_)));
                    assert!(matches!(baseline["fc.weight"], Weight::Nvfp4(_)));
                    if rank == 0 {
                        assert!(matches!(baseline["candidate_selector.hidden_projection.weight"], Weight::Bf16(_)));
                    }

                    let baseline_bytes = read_all(&baseline)?;
                    let arena = DeviceWeightArena::new(
                        device,
                        WeightArenaLayout::new("test/nvfp4-draft", expected.clone())?,
                        crate::shared::memory::TEST_ARENA,
                    )?;
                    let (pushed, records) = dense::recording(|| {
                        run(device, &snapshot, &path, &cfg, rank, ranks, &expected, Some(&arena))
                    })?;
                    // Zero-copy push-load: class-2 operands ONLY, ZERO steps, ZERO finishes!
                    assert!(!records.operands.is_empty());
                    assert!(records.steps.is_empty(), "NVFP4 push-load must not stage/repack steps");
                    assert!(records.finishes.is_empty(), "NVFP4 push-load must not run finish transforms");
                    let sockets = tempfile::tempdir()?;
                    crate::shared::experts::rtx::push::tests::receive_pushed(
                        device, None, root.path(), sockets.path(), &records, None, 6, 1,
                    )?;
                    drop(arena);
                    assert_eq!(
                        read_all(&pushed)?,
                        baseline_bytes,
                        "distinct={distinct_siblings} TP{ranks} rank{rank}"
                    );
                    let mut inventory = Inventory::new(
                        CoordinatorDevices::new(&[1])?,
                        "draft",
                        Lifetime { first: Phase::DraftLoad, last: Phase::Growth },
                        Category::Drafter,
                        "draft owners",
                    );
                    for (name, owner) in &pushed {
                        owner.allocation_receipts(&mut inventory, name)?;
                    }
                    assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_none()).count(), 1);
                    assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_some()).count(), expected.len());
                }
            }
        }

        // Non-finite (NaN) weight_scale_2 must fail closed at load time.
        let path = write_nvfp4_checkpoint(false)?;
        let fc_s2 = read_safetensors_metadata(&path)?
            .into_iter()
            .find(|t| t.name == "fc.weight_scale_2")
            .unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        file.write_all_at(&f32::NAN.to_le_bytes(), fc_s2.byte_offset)?;
        let err = device.run(|| {
            let load = Load::open(&library, &snapshot)?;
            load.nvfp4_matrix(&[("fc.weight", cfg.hidden)], cfg.hidden * cfg.taps.len(), None, 0, 1).map(|_| ())
        });
        assert!(err.is_err(), "NaN weight_scale_2 must fail closed during load");
        Ok(())
    }

    #[test]
    fn nvfp4_distinct_sibling_scales_tp1_and_tp2_kv_suffix_match_independent_projections() -> Result<()> {
        // Regression (#4091 Finding #6): exercise actual `Nvfp4Weight::apply_rows` launches
        // through `Nvfp4W4a16Linear` with distinct sibling `weight_scale_2` scalars on TP1 and
        // TP2 (both exact-row and `_live` paths), executing exact ModelOpt W4A16 E2M1 + E4M3FN +
        // scale2 dequant-dot arithmetic directly over the captured FFI pointers and `out_stride`.
        fn decode_bf16(bits: u16) -> f32 {
            f32::from_bits(u32::from(bits) << 16)
        }
        fn encode_bf16(val: f32) -> u16 {
            let bits = val.to_bits();
            if val.is_nan() {
                return ((bits >> 16) as u16) | 0x0040;
            }
            let lsb = (bits >> 16) & 1;
            let rounding_bias = 0x7FFF + lsb;
            (bits.wrapping_add(rounding_bias) >> 16) as u16
        }
        fn decode_e2m1(nibble: u8) -> f32 {
            const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let m = MAG[(nibble & 0x7) as usize];
            if (nibble & 0x8) != 0 { -m } else { m }
        }
        fn decode_e4m3fn(byte: u8) -> f32 {
            let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (byte >> 3) & 0x0F;
            let mant = byte & 0x07;
            if exp == 15 && mant == 7 {
                return f32::NAN;
            }
            if exp == 0 {
                return sign * (mant as f32 / 8.0) * 2.0f32.powi(-6);
            }
            sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
        }
        // Execute captured FFI `nvfp4_w4a16_linear_bf16[_live]` launches directly against the
        // host-backed fixture buffers using exact W4A16 dequantization and `out_stride` writes.
        fn execute_captured_nvfp4_launches(
            launches: &[cuteafd_ffi::native_library_lifetime_fixture::RecordedProgramLaunch],
            expect_live: bool,
        ) {
            assert!(!launches.is_empty(), "expected at least one NVFP4 launch");
            for launch in launches {
                assert_eq!(launch.index, if expect_live { 1 } else { 0 });
                assert_eq!(launch.ptrs.len(), if expect_live { 6 } else { 5 });
                assert_eq!(launch.scalars.len(), 4);
                let rows = launch.scalars[0] as usize;
                let k = launch.scalars[1] as usize;
                let n = launch.scalars[2] as usize;
                let out_stride = launch.scalars[3] as usize;
                assert!(rows > 0 && k > 0 && k % 128 == 0 && n > 0 && out_stride >= n);
                let x_ptr = launch.ptrs[0] as *const u16;
                let w_ptr = launch.ptrs[1] as *const u8;
                let s_ptr = launch.ptrs[2] as *const u8;
                let s2_ptr = launch.ptrs[3] as *const f32;
                let out_ptr = launch.ptrs[4] as *mut u16;
                let active_rows = if expect_live {
                    // SAFETY: live_rows_ptr points to host-backed fixture device allocation.
                    let live = unsafe { *(launch.ptrs[5] as *const u32) } as usize;
                    assert!(live <= rows);
                    live
                } else {
                    rows
                };
                // SAFETY: all pointers come from live `immediate_copies` allocations retained by test.
                let scale2 = unsafe { *s2_ptr };
                assert!(scale2.is_finite());
                for r in 0..active_rows {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for col in 0..k {
                            let x_val = decode_bf16(unsafe { *x_ptr.add(r * k + col) });
                            let packed = unsafe { *w_ptr.add(c * (k / 2) + col / 2) };
                            let nibble = if col % 2 == 0 { packed & 0x0F } else { packed >> 4 };
                            let group_scale = decode_e4m3fn(unsafe { *s_ptr.add(c * (k / 16) + col / 16) });
                            acc += x_val * (decode_e2m1(nibble) * group_scale * scale2);
                        }
                        unsafe {
                            *out_ptr.add(r * out_stride + c) = encode_bf16(acc);
                        }
                    }
                }
            }
        }

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        let device = Device { library: &library, id: 1 };
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/nvfp4_w4a16_linear_sm120.json"
        ))?;
        let entries = manifest["programs"].as_array().unwrap();
        fixture.register_programs(&library, entries)?;
        fixture.accept_program_launches(&library)?;
        let manifest_path = fixture.directory().join("nvfp4_launch_ref.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;
        let nvfp4_program = cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear::load(&programs, 4096)?;
        assert!(nvfp4_program.has_live());

        // Geometry: K=128, Q=32, K_out=16, V_out=16 (divisible across TP1 and TP2).
        let (k, q_rows, kv_rows, rows) = (128usize, 32usize, 16usize, 3usize);
        let q_name = "layers.0.self_attn.q_proj.weight";
        let k_name = "layers.0.self_attn.k_proj.weight";
        let v_name = "layers.0.self_attn.v_proj.weight";
        let scales2 = [(q_name, 0.25f32), (k_name, 0.125f32), (v_name, 0.75f32)];
        let root = tempfile::tempdir_in(fixture.directory())?;
        let st_path = root.path().join("model.safetensors");
        let mut specs = Vec::new();
        for &(w_name, _) in &scales2 {
            let n = if w_name == q_name { q_rows } else { kv_rows };
            let stem = w_name.strip_suffix(".weight").unwrap();
            specs.push(t(w_name, "U8", &[n, k / 2]));
            specs.push(t(format!("{stem}.weight_scale"), "F8_E4M3", &[n, k / 16]));
            specs.push(t(format!("{stem}.weight_scale_2"), "F32", &[]));
        }
        write_safetensors(&st_path, &specs);
        let file = std::fs::OpenOptions::new().write(true).open(&st_path)?;
        // Valid positive E4M3FN exponents (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) so no NaNs/zeros.
        const VALID_E4M3: [u8; 7] = [0x28, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x44];
        for (tensor_idx, meta) in read_safetensors_metadata(&st_path)?.into_iter().enumerate() {
            let bytes = if meta.name.ends_with(".weight_scale_2") {
                let s2 = scales2
                    .iter()
                    .find(|(w, _)| meta.name == format!("{}.weight_scale_2", w.strip_suffix(".weight").unwrap()))
                    .unwrap()
                    .1;
                s2.to_le_bytes().to_vec()
            } else if meta.name.ends_with(".weight_scale") {
                (0..meta.byte_length as usize)
                    .map(|i| VALID_E4M3[(i * 3 + tensor_idx * 5) % VALID_E4M3.len()])
                    .collect()
            } else {
                // Non-zero nibbles in both lo and hi halves.
                (0..meta.byte_length as usize)
                    .map(|i| {
                        let lo = (((i + tensor_idx * 7) % 15) + 1) as u8;
                        let hi = (((i * 3 + tensor_idx * 11) % 15) + 1) as u8;
                        (hi << 4) | lo
                    })
                    .collect()
            };
            file.write_all_at(&bytes, meta.byte_offset)?;
        }

        // Non-trivial BF16 activations `[rows, k]`.
        let x_bf16: Vec<u16> = (0..rows * k)
            .map(|i| {
                let r = i / k;
                let c = i % k;
                let v = (((r * 19 + c * 7) % 23) as f32 - 11.0) * 0.0625;
                encode_bf16(v)
            })
            .collect();
        let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|u| u.to_le_bytes()).collect();

        let run_rank = |ranks: usize, rank: usize, live_rows: Option<u32>| -> Result<(Vec<u16>, Vec<u16>, Vec<u16>)> {
            device.run(|| {
                let load = Load::open(&library, root.path())?;
                let qkv = load.nvfp4_matrix(
                    &[(q_name, q_rows), (k_name, kv_rows), (v_name, kv_rows)],
                    k,
                    Some(ShardAxis::Rows),
                    rank,
                    ranks,
                )?;
                assert!(!qkv.is_fused() && qkv.parts.len() == 3);
                assert_eq!(qkv.parts.iter().map(|p| p.scale2_byte_offset).collect::<Vec<_>>(), vec![0, 4, 8]);
                let k_indep = load.nvfp4_matrix(&[(k_name, kv_rows)], k, Some(ShardAxis::Rows), rank, ranks)?;
                let v_indep = load.nvfp4_matrix(&[(v_name, kv_rows)], k, Some(ShardAxis::Rows), rank, ranks)?;
                assert!(k_indep.is_fused() && v_indep.is_fused());

                let local_q = q_rows / ranks;
                let local_kv = kv_rows / ranks;
                let local_qkv = local_q + 2 * local_kv;

                let x_dev = DeviceAllocation::new(&library, x_bytes.len().max(256), crate::shared::memory::TEST)?;
                library.copy_h2d(view(x_dev.buffer, 0, x_bytes.len())?, &x_bytes)?;

                let live_dev = if let Some(lr) = live_rows {
                    let alloc = DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?;
                    library.copy_h2d(view(alloc.buffer, 0, 4)?, &lr.to_le_bytes())?;
                    Some(alloc)
                } else {
                    None
                };
                let live_ptr = live_dev
                    .as_ref()
                    .map_or(std::ptr::null(), |a| a.buffer.ptr.cast::<u32>());

                let alloc_poisoned = |elems: usize| -> Result<DeviceAllocation<'_>> {
                    let alloc = DeviceAllocation::new(&library, (elems * 2).max(256), crate::shared::memory::TEST)?;
                    let poison: Vec<u8> = (0..elems).flat_map(|_| 0xBEEFu16.to_le_bytes()).collect();
                    library.copy_h2d(view(alloc.buffer, 0, elems * 2)?, &poison)?;
                    Ok(alloc)
                };
                let read_bf16 = |alloc: &DeviceAllocation<'_>, elems: usize| -> Result<Vec<u16>> {
                    let mut raw = vec![0u8; elems * 2];
                    library.copy_d2h_quiescent(&mut raw, view(alloc.buffer, 0, elems * 2)?)?;
                    Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
                };

                let out_qkv = alloc_poisoned(rows * local_qkv)?;
                let out_kv_suffix = alloc_poisoned(rows * 2 * local_kv)?;
                let out_k = alloc_poisoned(rows * local_kv)?;
                let out_v = alloc_poisoned(rows * local_kv)?;

                // 1. Launch context K/V suffix (`first = local_q, n = 2 * local_kv`) -> 2 slices with out_stride = 2 * local_kv.
                fixture.record_program_launches(&library)?;
                unsafe {
                    qkv.apply_rows(
                        &nvfp4_program,
                        x_dev.buffer.ptr,
                        local_q,
                        out_kv_suffix.buffer.ptr,
                        rows,
                        k,
                        2 * local_kv,
                        live_ptr,
                        std::ptr::null_mut(),
                    )?;
                }
                let kv_launches = fixture.program_launches(&library)?;
                assert_eq!(kv_launches.len(), 2, "distinct K/V weight_scale_2 must dispatch 2 slices");
                assert_eq!(kv_launches[0].scalars, vec![rows as u64, k as u64, local_kv as u64, (2 * local_kv) as u64]);
                assert_eq!(kv_launches[1].scalars, vec![rows as u64, k as u64, local_kv as u64, (2 * local_kv) as u64]);
                assert_eq!(kv_launches[1].ptrs[4] - kv_launches[0].ptrs[4], local_kv * 2, "V destination shifted by local_kv BF16 elems");
                assert_eq!(kv_launches[1].ptrs[3] - kv_launches[0].ptrs[3], 4, "V uses next FP32 weight_scale_2 slot");
                execute_captured_nvfp4_launches(&kv_launches, live_rows.is_some());

                // 2. Launch full QKV (`first = 0, n = local_qkv`) -> 3 slices with out_stride = local_qkv.
                fixture.record_program_launches(&library)?;
                unsafe {
                    qkv.apply_rows(
                        &nvfp4_program,
                        x_dev.buffer.ptr,
                        0,
                        out_qkv.buffer.ptr,
                        rows,
                        k,
                        local_qkv,
                        live_ptr,
                        std::ptr::null_mut(),
                    )?;
                }
                let qkv_launches = fixture.program_launches(&library)?;
                assert_eq!(qkv_launches.len(), 3, "distinct Q/K/V weight_scale_2 must dispatch 3 slices");
                execute_captured_nvfp4_launches(&qkv_launches, live_rows.is_some());

                // 3. Launch independent K and V projections (`first = 0, n = local_kv`, out_stride = local_kv).
                fixture.record_program_launches(&library)?;
                unsafe {
                    k_indep.apply_rows(
                        &nvfp4_program,
                        x_dev.buffer.ptr,
                        0,
                        out_k.buffer.ptr,
                        rows,
                        k,
                        local_kv,
                        live_ptr,
                        std::ptr::null_mut(),
                    )?;
                    v_indep.apply_rows(
                        &nvfp4_program,
                        x_dev.buffer.ptr,
                        0,
                        out_v.buffer.ptr,
                        rows,
                        k,
                        local_kv,
                        live_ptr,
                        std::ptr::null_mut(),
                    )?;
                }
                let indep_launches = fixture.program_launches(&library)?;
                assert_eq!(indep_launches.len(), 2);
                execute_captured_nvfp4_launches(&indep_launches, live_rows.is_some());

                let got_qkv = read_bf16(&out_qkv, rows * local_qkv)?;
                let got_kv = read_bf16(&out_kv_suffix, rows * 2 * local_kv)?;
                let got_k = read_bf16(&out_k, rows * local_kv)?;
                let got_v = read_bf16(&out_v, rows * local_kv)?;

                let active = live_rows.map_or(rows, |v| v as usize);
                for r in 0..active {
                    let kv_row = &got_kv[r * 2 * local_kv..(r + 1) * 2 * local_kv];
                    let qkv_row = &got_qkv[r * local_qkv..(r + 1) * local_qkv];
                    let k_row = &got_k[r * local_kv..(r + 1) * local_kv];
                    let v_row = &got_v[r * local_kv..(r + 1) * local_kv];
                    // Context K/V suffix matches independent K and V projections bit-for-bit.
                    assert_eq!(&kv_row[..local_kv], k_row, "TP{ranks} rank {rank} row {r} K mismatch");
                    assert_eq!(&kv_row[local_kv..], v_row, "TP{ranks} rank {rank} row {r} V mismatch");
                    // Full QKV's K/V tail also matches context K/V suffix bit-for-bit.
                    assert_eq!(&qkv_row[local_q..], kv_row, "TP{ranks} rank {rank} row {r} QKV tail mismatch");
                    // Non-trivial outputs and sensitivity to distinct K (0.125) vs V (0.75) weight_scale_2.
                    assert!(k_row.iter().any(|&b| b != 0 && b != 0xBEEF));
                    assert!(v_row.iter().any(|&b| b != 0 && b != 0xBEEF));
                    assert_ne!(k_row, v_row);
                }
                for r in active..rows {
                    // Inactive bucket rows stay untouched under `_live`.
                    let kv_row = &got_kv[r * 2 * local_kv..(r + 1) * 2 * local_kv];
                    assert!(kv_row.iter().all(|&b| b == 0xBEEF), "inactive live row {r} was overwritten");
                }
                Ok((got_kv, got_k, got_v))
            })
        };

        for live_rows in [None, Some(2u32)] {
            let (_tp1_kv, tp1_k, tp1_v) = run_rank(1, 0, live_rows)?;
            let (_tp2_r0_kv, tp2_r0_k, tp2_r0_v) = run_rank(2, 0, live_rows)?;
            let (_tp2_r1_kv, tp2_r1_k, tp2_r1_v) = run_rank(2, 1, live_rows)?;
            // TP2 rank 0 + rank 1 shards reconstruct TP1 K and V bit-for-bit across every active row.
            let half = kv_rows / 2;
            let active = live_rows.map_or(rows, |v| v as usize);
            for r in 0..active {
                let tp1_k_row = &tp1_k[r * kv_rows..(r + 1) * kv_rows];
                assert_eq!(&tp1_k_row[..half], &tp2_r0_k[r * half..(r + 1) * half]);
                assert_eq!(&tp1_k_row[half..], &tp2_r1_k[r * half..(r + 1) * half]);
                let tp1_v_row = &tp1_v[r * kv_rows..(r + 1) * kv_rows];
                assert_eq!(&tp1_v_row[..half], &tp2_r0_v[r * half..(r + 1) * half]);
                assert_eq!(&tp1_v_row[half..], &tp2_r1_v[r * half..(r + 1) * half]);
            }
        }
        Ok(())
    }
}
