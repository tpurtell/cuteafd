//! V4.1's dense EXL3 matrices at work: the one scratch buffer an owner's matrices share, and the launches
//! `serving_capacity::v41_routes` lists for each of them.
use crate::families::deepseek_v41::v41_trellis_core::{load_projection, WO_A_SLICES};
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::{DeviceAllocation, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::WO_A_TABLE_BYTES;
use cuteafd_loader_deepseek::serving_capacity::v41_routes::{self, Matrix, Rows};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::rc::Rc;

/// The matrix that `weights`, stored as `stem`, are.
pub fn matrix(stem: &str, weights: &CoreWeights<'_>) -> Result<Matrix> {
    Matrix::new(stem, weights.shape, weights.side, weights.bits, weights.codebook, weights.rotation)
}

/// The eight EXL3 slices of one `attn.wo_a`, and where they lie: I64 `[8]` device tables of their payloads, `suh` and
/// `svh`, for the programs that run all slices together. The slices must not move.
pub struct WoAWeights<'a> {
    pub slices: [CoreWeights<'a>; WO_A_SLICES],
    tables: Allocation<'a>,
}
impl<'a> WoAWeights<'a> {
    /// `tables` holds [`WO_A_TABLE_BYTES`]. They are written here, before any launch or capture.
    pub fn new(device: Device<'a>, slices: [CoreWeights<'a>; WO_A_SLICES], tables: Allocation<'a>) -> Result<Self> {
        ensure!(tables.buffer.bytes == WO_A_TABLE_BYTES, "wo_a tables of {} bytes", tables.buffer.bytes);
        ensure!(slices.iter().all(|slice| slice.payload.buffer.device_id == device.id) && tables.buffer.device_id == device.id,
            "wo_a slices lie on another GPU");
        let addresses = slices.each_ref().map(|slice| [&slice.payload, &slice.suh, &slice.svh].map(|plane| plane.buffer.ptr as u64));
        device.run(|| device.library.copy_h2d(tables.buffer, &Self::contents(addresses)))?;
        Ok(Self { slices, tables })
    }
    /// Table by table, slice by slice.
    fn contents(slices: [[u64; 3]; WO_A_SLICES]) -> Vec<u8> {
        (0..3).flat_map(|plane| slices.map(|slice| slice[plane])).flat_map(u64::to_le_bytes).collect()
    }
    pub fn matrix(&self) -> Result<Matrix> {
        let matrix = matrix("wo_a.slice.0", &self.slices[0])?;
        for slice in &self.slices[1..] {
            ensure!(self::matrix("wo_a.slice.0", slice)? == matrix, "wo_a slices differ in geometry or bits");
        }
        Ok(matrix)
    }
    pub fn tables(&self) -> &Allocation<'a> { &self.tables }
}

/// The device memory the EXL3 matrices of one owner share. They run one after another on one stream, and nothing in the
/// scratch survives a matrix. What has to survive lies beside it: the counters, zero between launches, and the exact
/// programs' pointer table.
///
/// Only the order of that stream keeps two matrices apart. So the owner names the stream of each step ([`Self::begin`]),
/// and a matrix launched on another one is an error: an owner whose matrices move to streams or GPUs of their own needs a
/// scratch for each.
///
/// [`Rows`] says whether the owner decodes or runs prefill units, which decides the programs, not only the sizes.
pub struct CoreScratch<'a> {
    device: Device<'a>,
    scratch: DeviceAllocation<'a>,
    fixed: DeviceAllocation<'a>,
    rows: Rows,
    sms: usize,
    fused_decode_counters_bytes: usize,
    /// The running step's stream, and whether it decodes.
    step: Cell<Option<(*mut c_void, bool)>>,
}
impl<'a> CoreScratch<'a> {
    /// Device bytes of [`Self::new`].
    pub fn device_bytes(library: &NativeLibrary, matrices: &[Matrix], rows: Rows) -> Result<usize> {
        Ok(v41_routes::owner_bytes(matrices, rows, library.sm_count()?)?.into_iter().sum())
    }
    /// On the current device.
    pub fn new(library: &'a NativeLibrary, matrices: &[Matrix], rows: Rows, tag: Tag) -> Result<Rc<Self>> {
        let (device, sms) = (Device { library, id: library.cuda_get_device()? }, library.sm_count()?);
        let scratch = DeviceAllocation::aligned_64k(library, v41_routes::scratch_bytes(matrices, rows, sms)?, tag)?;
        let fused_decode_counters_bytes = v41_routes::fused_decode_counter_bytes(matrices, rows);
        let fixed_len = v41_routes::fixed_bytes(matrices, rows, sms);
        let fixed = DeviceAllocation::new(library, fixed_len, tag)?;
        let table_at = v41_routes::table_offset(sms);
        if fused_decode_counters_bytes > 0 {
            let fused_at = v41_routes::fused_decode_counters_offset(sms);
            ensure!(fused_at >= table_at + 8 && fused_at + fused_decode_counters_bytes == fixed_len,
                "fused-decode counters region overlaps fixed layout or disagrees with fixed_bytes");
        }
        // Zero-initialize the entire fixed allocation: prefill/`wo_a` counters at [0..table_at), exact pointer table at
        // [table_at..table_at+8), and (when 1 <= rows.decode <= 64) fused decode's separate zero_on_create, non-aliased
        // counters at [fused_decode_counters_offset..fixed_len).
        let mut contents = vec![0u8; fixed_len];
        contents[table_at..table_at + 8].copy_from_slice(&(scratch.buffer.ptr as u64).to_le_bytes());
        library.copy_h2d(fixed.buffer, &contents)?;
        Ok(Rc::new(Self { device, scratch, fixed, rows, sms, fused_decode_counters_bytes, step: Cell::new(None) }))
    }
    /// A step of the owner starts: until the next one its matrices run on `stream`. Work of earlier steps that still runs
    /// elsewhere is ordered before this stream's.
    ///
    /// A scratch for decode and prefill takes every step for a prefill unit but those that [`Self::begin_decode`] starts.
    pub fn begin(&self, stream: *mut c_void) { self.step.set(Some((stream, self.rows.prefill == 0))); }
    pub fn begin_decode(&self, stream: *mut c_void) { self.step.set(Some((stream, true))); }
    /// Whether the running step decodes. It runs on `stream`, and `rows` fit.
    fn step(&self, rows: usize, stream: *mut c_void) -> Result<bool> {
        let step = self.step.get();
        let Some((_, decode)) = step.filter(|step| step.0 == stream) else {
            anyhow::bail!("EXL3 matrices that share one scratch run on one stream per step: {} {stream:p}",
                step.map_or("no step begun, launched on".into(), |step| format!("step on {:p}, launched on", step.0)));
        };
        ensure!(rows > 0 && rows <= if decode { self.rows.decode } else { self.rows.prefill },
            "{rows} {} rows outside a scratch for {:?}", if decode { "decode" } else { "prefill" }, self.rows);
        Ok(decode)
    }
    fn view(&self, at: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> { crate::shared::prefix::view(self.scratch.buffer, at, bytes) }
    /// Separate, non-aliased, zero-on-create counters buffer for fused-decode programs (`1 <= rows.decode <= 64`).
    pub fn fused_decode_counters(&self) -> Result<CuteafdDeviceBuffer> {
        ensure!(self.fused_decode_counters_bytes > 0,
            "fused-decode counters requested on an EXL3 owner without a fused-decode counter region ({:?})", self.rows);
        crate::shared::prefix::view(self.fixed.buffer, v41_routes::fused_decode_counters_offset(self.sms), self.fused_decode_counters_bytes)
    }
    #[cfg(test)]
    pub fn counters(&self) -> Result<CuteafdDeviceBuffer> {
        crate::shared::prefix::view(self.fixed.buffer, 0, v41_routes::counter_words(self.sms) * 4)
    }
    #[cfg(test)]
    pub fn scratch(&self) -> CuteafdDeviceBuffer { self.scratch.buffer }
    #[cfg(test)]
    pub fn fixed(&self) -> CuteafdDeviceBuffer { self.fixed.buffer }
}

/// Every operand name a program of `v41_routes` may have beside its scratch planes.
const OPERANDS: [&str; 11] = [
    "x", "output", "counter", "counters", "frequencies", "payload", "suh", "svh", "payload_ptrs", "suh_ptrs", "svh_ptrs",
];

/// A decode step in launches of at most [`v41_routes::DECODE_ROWS`] rows, over planes of so many bytes a row.
fn pieces<const N: usize>(rows: usize, planes: [(CuteafdDeviceBuffer, usize); N],
    mut launch: impl FnMut(usize, [CuteafdDeviceBuffer; N]) -> Result<()>) -> Result<()> {
    for first in (0..rows).step_by(v41_routes::DECODE_ROWS) {
        let count = v41_routes::DECODE_ROWS.min(rows - first);
        let mut views = planes.map(|plane| plane.0);
        for (view, (plane, row)) in views.iter_mut().zip(planes) {
            *view = crate::shared::prefix::view(plane, first * row, count * row)?;
        }
        launch(count, views)?;
    }
    Ok(())
}

/// What a launch reads and writes outside the scratch.
struct Operands {
    input: CuteafdDeviceBuffer,
    output: CuteafdDeviceBuffer,
    frequencies: Option<CuteafdDeviceBuffer>,
    /// Payload, `suh` and `svh`, or the three `wo_a` tables.
    weights: [CuteafdDeviceBuffer; 3],
    slices: Option<[CuteafdDeviceBuffer; WO_A_SLICES]>,
}

/// One matrix's programs over its owner's scratch, for the weights of any layer. A plain matrix decodes with the exact
/// programs all families share, and more than [`v41_routes::DECODE_ROWS`] rows in pieces, so a decoded row never depends on
/// the rows beside it. `wo_a` and every prefill unit run V4.1's own programs.
pub struct CoreMatrix<'a> {
    matrix: Matrix,
    exact: Option<(Projection<'a>, ProjectionScratch<'a>)>,
    programs: BTreeMap<String, BoundProgram<'a>>,
    shared: Rc<CoreScratch<'a>>,
}
impl<'a> CoreMatrix<'a> {
    pub fn new(programs: &'a Programs<'a>, stem: &str, weights: &CoreWeights<'_>, shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        let matrix = matrix(stem, weights)?;
        ensure!(weights.payload.buffer.device_id == shared.device.id, "{stem}: weights and scratch lie on different GPUs");
        let Matrix::Dense { f32, .. } = matrix else { anyhow::bail!("{stem}: wo_a slices run together") };
        if matrix.uses_fused_decode(shared.rows) {
            let need_counters = matrix.fused_decode_counter_bytes(shared.rows);
            ensure!(need_counters > 0 && shared.fused_decode_counters_bytes >= need_counters,
                "{stem}: fused decode needs {need_counters} B non-aliased zero_on_create counters, owner has {} B",
                shared.fused_decode_counters_bytes);
            return Self::bind(programs, matrix, None, shared);
        }
        let Some(planes) = matrix.exact_scratch(shared.rows)? else { return Self::bind(programs, matrix, None, shared) };
        let rows = shared.rows.piece();
        let projection = load_projection(shared.device, programs, weights, rows, if f32 { TrellisDType::F32 } else { TrellisDType::Bf16 })?;
        let mut buffers = planes.into_iter().map(|(name, at, bytes)| Ok((name, shared.view(at, bytes)?))).collect::<Result<BTreeMap<_, _>>>()?;
        buffers.insert("table", crate::shared::prefix::view(shared.fixed.buffer, v41_routes::table_offset(shared.sms), 8)?);
        let stated = ProjectionLayout::new(&projection.program, rows)?.extents;
        ensure!(buffers.iter().map(|(&name, plane)| (name, plane.bytes)).eq(stated),
            "{stem}: the exact programs' scratch differs from the planned planes");
        Self::bind(programs, matrix, Some((projection, ProjectionScratch { _owners: BTreeMap::new(), buffers, rows })), shared)
    }
    pub fn wo_a(programs: &'a Programs<'a>, weights: &WoAWeights<'_>, shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        ensure!(weights.tables.buffer.device_id == shared.device.id, "wo_a weights and scratch lie on different GPUs");
        Self::bind(programs, weights.matrix()?, None, shared)
    }
    fn validate_fused_decode_spec(matrix: Matrix, full: &str, spec: &cuteafd_ffi::programs::ProgramSpec, shared: &CoreScratch<'_>) -> Result<()> {
        let Matrix::Dense { k, n, bits, side, f32 } = matrix else {
            anyhow::bail!("{full}: fused decode applies only to plain dense matrices");
        };
        let policy = matrix.fused_decode_policy().with_context(|| format!("{full}: missing fused-decode policy for {matrix:?}"))?;
        let g = &spec.geometry;
        ensure!(g["abi_version"].as_u64() == Some(16),
            "{full}: expected fused-decode abi_version=16, got {}", g["abi_version"]);
        ensure!(g["exact_row_cap"].as_u64() == Some(v41_routes::FUSED_DECODE_ROWS as u64),
            "{full}: expected exact_row_cap={}, got {}", v41_routes::FUSED_DECODE_ROWS, g["exact_row_cap"]);
        ensure!(g["input_features"].as_u64() == Some(k as u64)
            && g["output_features"].as_u64() == Some(n as u64)
            && g["bits"].as_u64() == Some(bits as u64)
            && g["sharded_side"].as_u64() == Some(side as u64)
            && g["output_dtype"].as_str() == Some(if f32 { "f32" } else { "bf16" }),
            "{full}: fused-decode geometry mismatch for {matrix:?}: {g}");
        ensure!(g["splits"].as_u64() == Some(policy.splits as u64),
            "{full}: expected splits={}, got {}", policy.splits, g["splits"]);
        ensure!(g["k_granularity"].as_u64() == Some(policy.k_granularity as u64),
            "{full}: expected k_granularity={}, got {}", policy.k_granularity, g["k_granularity"]);
        ensure!(g["pre_rot_thresh"].as_u64() == Some(policy.pre_rot_thresh as u64),
            "{full}: expected pre_rot_thresh={}, got {}", policy.pre_rot_thresh, g["pre_rot_thresh"]);
        ensure!(g["mma_mode"].as_str() == Some(policy.mma_mode),
            "{full}: expected mma_mode={}, got {}", policy.mma_mode, g["mma_mode"]);
        ensure!(g["x_rot_dtype"].as_str() == Some(policy.x_rot_dtype()),
            "{full}: expected x_rot_dtype={}, got {}", policy.x_rot_dtype(), g["x_rot_dtype"]);
        ensure!(g["counters_zero_on_create"].as_bool() == Some(true),
            "{full}: fused decode requires counters_zero_on_create=true, got {}", g["counters_zero_on_create"]);
        for required in ["x", "suh", "x_rot", "payload", "svh", "partial", "counters", "output"] {
            ensure!(spec.pointers.iter().any(|p| p == required),
                "{full}: fused-decode ABI v16 missing required pointer {required}");
        }
        ensure!(spec.scalar_kinds == b"ii",
            "{full}: fused-decode ABI v16 expects 2 int32 scalars (rows, cta_limit), got {:?}", spec.scalar_kinds);
        let need_counters = policy.counter_bytes(n);
        ensure!(shared.fused_decode_counters_bytes >= need_counters,
            "{full}: owner fused-decode counters ({} B) smaller than required {need_counters} B", shared.fused_decode_counters_bytes);
        let manifest_counters = spec.scratch.get("counters").copied()
            .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.counters"))?;
        ensure!(manifest_counters == need_counters as u64 && manifest_counters <= shared.fused_decode_counters_bytes as u64,
            "{full}: manifest counters ({manifest_counters} B) disagrees with planned {need_counters} B / owner {} B",
            shared.fused_decode_counters_bytes);
        let manifest_xrot = spec.scratch.get("x_rot").copied()
            .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.x_rot"))?;
        let planned_xrot = policy.x_rot_bytes(v41_routes::FUSED_DECODE_ROWS, k) as u64;
        ensure!(manifest_xrot == planned_xrot,
            "{full}: manifest x_rot ({manifest_xrot} B) differs from planned {planned_xrot} B");
        let manifest_partial = spec.scratch.get("partial").copied()
            .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.partial"))?;
        let planned_partial = policy.partial_bytes(v41_routes::FUSED_DECODE_ROWS, n) as u64;
        ensure!(manifest_partial == planned_partial,
            "{full}: manifest partial ({manifest_partial} B) differs from planned {planned_partial} B");
        Ok(())
    }
    fn bind(programs: &'a Programs<'a>, matrix: Matrix, exact: Option<(Projection<'a>, ProjectionScratch<'a>)>,
        shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        let fused_name = matrix.uses_fused_decode(shared.rows).then(|| matrix.fused_decode_program()).flatten();
        let planes = matrix.all_launches(shared.rows, shared.sms).fold(BTreeMap::<String, Vec<&'static str>>::new(), |mut planes, launch| {
            planes.entry(launch.program).or_insert_with(|| launch.scratch.iter().map(|plane| plane.0).collect());
            planes
        });
        let bound = shared.device.run(|| planes.into_iter().map(|(name, planes)| {
            let full = format!("{}{name}", cuteafd_ffi::v41_core::PREFIX);
            let spec = programs.spec(&full)?;
            if fused_name.as_deref() == Some(name.as_str()) {
                Self::validate_fused_decode_spec(matrix, &full, spec, shared)?;
            }
            let pointers = spec.pointers.clone();
            for pointer in &pointers {
                ensure!(planes.contains(&pointer.as_str()) || OPERANDS.contains(&pointer.as_str()), "{full}: unknown operand {pointer}");
            }
            Ok((name, programs.bound(&full, &pointers.iter().map(String::as_str).collect::<Vec<_>>())?))
        }).collect::<Result<BTreeMap<_, _>>>())?;
        Ok(Self { matrix, exact, programs: bound, shared: Rc::clone(shared) })
    }
    /// [`CoreScratch::begin`] of the scratch this matrix shares.
    pub fn begin(&self, stream: *mut c_void) { self.shared.begin(stream); }
    pub fn begin_decode(&self, stream: *mut c_void) { self.shared.begin_decode(stream); }

    /// `rows` rows of `input` through `weights` into `output`, which an input half of a TP2 split leaves as this rank's
    /// partial sum. Enqueues only, so it can be captured.
    ///
    /// # Safety
    /// All buffers live on the stream's device and stay live through its completion and every captured graph's replay.
    /// `output` aliases neither `input` nor the scratch.
    pub unsafe fn launch(&self, rows: usize, input: CuteafdDeviceBuffer, weights: &CoreWeights<'_>,
        output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        let Matrix::Dense { k, n, side, f32, .. } = self.matrix else { anyhow::bail!("wo_a runs through launch_wo_a") };
        ensure!(matrix(if f32 { "head" } else { "" }, weights)? == self.matrix, "EXL3 weights are not a {:?}", self.matrix);
        let decode = self.check(rows, input, output, stream)?;
        if decode {
            if let Some((projection, scratch)) = self.exact.as_ref() {
                return pieces(rows, [(input, k * 2), (output, n * if f32 { 4 } else { 2 })], |rows, [input, output]|
                    if side == 2 { projection.local_partial(rows, input, weights, scratch, output, stream) }
                    else { projection.local(rows, input, weights, scratch, output, stream) });
            }
            ensure!(self.matrix.uses_fused_decode(self.shared.rows) && rows <= v41_routes::FUSED_DECODE_ROWS,
                "{:?}: decode step of {rows} rows requires fused decode (cap {}) or exact fallback",
                self.matrix, v41_routes::FUSED_DECODE_ROWS);
            let launch = self.matrix.fused_decode_launch(rows, self.shared.sms)
                .with_context(|| format!("{:?}: missing fused-decode launch for {rows} rows", self.matrix))?;
            let weights = [weights.payload.buffer, weights.suh.buffer, weights.svh.buffer];
            return unsafe {
                self.run_launches(&[launch], &Operands { input, output, frequencies: None, weights, slices: None }, stream)
            };
        }
        let weights = [weights.payload.buffer, weights.suh.buffer, weights.svh.buffer];
        unsafe { self.run(rows, &Operands { input, output, frequencies: None, weights, slices: None }, stream) }
    }
    /// The inverse RoPE of `input` (`[rows, 32768]`), then the eight slices, concatenated into `output` (`[rows, 8192]`).
    /// `input` stays as it is, so a replay over it repeats the result.
    ///
    /// # Safety
    /// As [`Self::launch`].
    pub unsafe fn launch_wo_a(&self, rows: usize, input: CuteafdDeviceBuffer, frequencies: CuteafdDeviceBuffer,
        weights: &WoAWeights<'_>, output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        ensure!(weights.matrix()? == self.matrix, "EXL3 weights are not a {:?}", self.matrix);
        let decode = self.check(rows, input, output, stream)?;
        ensure!(frequencies.bytes >= rows * 256, "wo_a frequencies of {} bytes for {rows} rows", frequencies.bytes);
        let table = |plane: usize| crate::shared::prefix::view(weights.tables.buffer, plane * WO_A_SLICES * 8, WO_A_SLICES * 8);
        let tables = [table(0)?, table(1)?, table(2)?];
        let slices = weights.slices.each_ref().map(|slice| slice.payload.buffer);
        let launch = |rows, [input, frequencies, output]: [CuteafdDeviceBuffer; 3]| unsafe {
            self.run(rows, &Operands { input, output, frequencies: Some(frequencies), weights: tables, slices: Some(slices) }, stream)
        };
        if !decode { return launch(rows, [input, frequencies, output]); }
        pieces(rows, [(input, 65536), (frequencies, 256), (output, 16384)], launch)
    }
    /// [`CoreScratch::step`], and that the rows fit their planes.
    fn check(&self, rows: usize, input: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<bool> {
        let decode = self.shared.step(rows, stream).with_context(|| format!("{:?}", self.matrix))?;
        let [k, n, width] = match self.matrix {
            Matrix::WoA { .. } => [v41_routes::SLICE[1] * WO_A_SLICES, v41_routes::SLICE[0] * WO_A_SLICES, 2],
            Matrix::Dense { k, n, f32, .. } => [k, n, if f32 { 4 } else { 2 }],
        };
        ensure!(input.bytes >= rows * k * 2 && output.bytes >= rows * n * width && [input, output].iter()
            .all(|plane| plane.device_id == self.shared.device.id), "{:?}: input or output too small for {rows} rows, or on another GPU", self.matrix);
        Ok(decode)
    }
    unsafe fn run(&self, rows: usize, operands: &Operands, stream: *mut c_void) -> Result<()> {
        let launches = self.matrix.launches(rows, self.shared.sms);
        unsafe { self.run_launches(&launches, operands, stream) }
    }
    unsafe fn run_launches(&self, launches: &[v41_routes::Launch], operands: &Operands, stream: *mut c_void) -> Result<()> {
        for launch in launches {
            let program = self.programs.get(&launch.program).with_context(|| format!("{} is not bound", launch.program))?;
            let pointers = program.spec().pointers.iter().map(|name| {
                if let Some(&(_, at, bytes)) = launch.scratch.iter().find(|plane| plane.0 == name.as_str()) {
                    ensure!(at + bytes <= self.shared.scratch.buffer.bytes, "{}: {name} ends outside the scratch", launch.program);
                    return Ok(self.shared.scratch.buffer.ptr.wrapping_byte_add(at));
                }
                Ok(match (name.as_str(), launch.slice) {
                    ("x", _) => operands.input,
                    ("output", _) => operands.output,
                    ("counter", _) => self.shared.fixed.buffer,
                    ("counters", _) => {
                        let need = self.matrix.fused_decode_counter_bytes(self.shared.rows);
                        ensure!(need > 0 && self.shared.fused_decode_counters_bytes >= need,
                            "{}: fused-decode counters ({} B) smaller than required {need} B",
                            launch.program, self.shared.fused_decode_counters_bytes);
                        self.shared.fused_decode_counters()?
                    }
                    ("frequencies", _) => operands.frequencies.context("inverse RoPE frequencies")?,
                    ("payload", Some(slice)) => operands.slices.context("wo_a slices")?[slice],
                    ("payload" | "payload_ptrs", None) => operands.weights[0],
                    ("suh" | "suh_ptrs", _) => operands.weights[1],
                    ("svh" | "svh_ptrs", _) => operands.weights[2],
                    _ => anyhow::bail!("{}: unknown operand {name}", launch.program),
                }.ptr)
            }).collect::<Result<Vec<_>>>()?;
            let scalars = launch.scalars.iter().copied().map(Scalar::I32).collect::<Vec<_>>();
            // SAFETY: the caller keeps every buffer live; the scratch covers each plane the rule places.
            unsafe { program.launch(&pointers, &scalars, stream)?; }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
    use serde_json::json;

    /// The package entries of V4.1's own programs for `matrices`: each takes the planes its launches place, and the operands it
    /// names here. Includes both fused-decode programs (`<= 64`) and prefill/`wo_a` programs (`rows`).
    pub(crate) fn entries(matrices: &[Matrix], rows: Rows, sms: usize) -> Vec<serde_json::Value> {
        let mut fused_meta = BTreeMap::<String, Matrix>::new();
        let mut launches = BTreeMap::<String, v41_routes::Launch>::new();
        for &matrix in matrices {
            for launch in matrix.all_launches(rows, sms) {
                launches.entry(launch.program.clone()).or_insert(launch);
            }
            if rows.decode > 0 {
                if let Some(launch) = matrix.fused_decode_launch(v41_routes::FUSED_DECODE_ROWS, sms) {
                    fused_meta.insert(launch.program.clone(), matrix);
                    launches.entry(launch.program.clone()).or_insert(launch);
                }
            }
        }
        launches.into_values().map(|launch| {
            if let Some(&Matrix::Dense { k, n, bits, side, f32 }) = fused_meta.get(&launch.program) {
                let policy = v41_routes::fused_decode_policy(k, n, bits, side, f32).expect("fused-decode policy");
                let cap = v41_routes::FUSED_DECODE_ROWS;
                let pointers = ["x", "suh", "x_rot", "payload", "svh", "partial", "counters", "output"]
                    .into_iter().map(|name| json!({"name": name})).collect::<Vec<_>>();
                return json!({
                    "name": format!("dense_trellis_k6_{}", launch.program),
                    "capacity_rows": cap,
                    "pointers": pointers,
                    "scalars": vec![json!({"type": "int32"}); 2],
                    "scratch_bytes_at_capacity": {
                        "x_rot": policy.x_rot_bytes(cap, k),
                        "partial": policy.partial_bytes(cap, n),
                        "counters": policy.counter_bytes(n),
                    },
                    "geometry": {
                        "abi_version": 16,
                        "v41_mul1_fused": true,
                        "input_features": k,
                        "output_features": n,
                        "bits": bits,
                        "codebook": "mul1",
                        "sharded_side": side,
                        "output_dtype": if f32 { "f32" } else { "bf16" },
                        "max_rows": cap,
                        "exact_row_cap": cap,
                        "decode_route_thresholds": [],
                        "splits": policy.splits,
                        "k_granularity": policy.k_granularity,
                        "pre_rot_thresh": policy.pre_rot_thresh,
                        "par_red_thresh": policy.par_red_thresh,
                        "mma_mode": policy.mma_mode,
                        "x_rot_dtype": policy.x_rot_dtype(),
                        "counters_zero_on_create": true,
                        "neighbour_fusion": null,
                    }
                });
            }
            let own: &[&str] = match launch.program.as_str() {
                name if name.contains("wo_a_decode") => &["x", "frequencies", "payload_ptrs", "suh_ptrs", "svh_ptrs", "output", "counter"],
                name if name.contains("ingress") => &["x"],
                name if name.contains("unpack_k") => &["payload"],
                name if name.ends_with("_wo_a") => &["payload_ptrs", "svh_ptrs", "output", "counter"],
                _ => &["output"],
            };
            let pointers = own.iter().copied().chain(launch.scratch.iter().map(|plane| plane.0)).map(|name| json!({"name": name})).collect::<Vec<_>>();
            json!({"name": format!("dense_trellis_k6_{}", launch.program), "pointers": pointers,
                "scalars": vec![json!({"type": "int32"}); launch.scalars.len()]})
        }).collect()
    }

    fn weights<'a>(device: Device<'a>, [n, k]: [usize; 2], bits: usize) -> Result<CoreWeights<'a>> {
        weights_with_side(device, [n, k], bits, TrellisSide::Output)
    }

    fn weights_with_side<'a>(device: Device<'a>, [n, k]: [usize; 2], bits: usize, side: TrellisSide) -> Result<CoreWeights<'a>> {
        let plane = |bytes| Allocation::new(device, bytes, crate::shared::memory::TEST);
        Ok(CoreWeights { payload: plane(n * k * bits / 8)?, suh: plane(k * 2)?, svh: plane(n * 2)?, shape: [n, k],
            side, bits, codebook: Exl3Codebook::Mul1, rotation: 128 })
    }

    /// One scratch for two matrices is only safe on one stream: a matrix that moves to a stream of its own must fail here.
    #[test]
    fn matrices_of_one_owner_run_on_the_stream_their_step_began_on() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
        fixture.accept_program_launches(&library)?;
        let (device, sms) = (Device { library: &library, id: library.cuda_get_device()? }, library.sm_count()?);
        let slices = (0..WO_A_SLICES).map(|_| weights(device, v41_routes::SLICE, 5)).collect::<Result<Vec<_>>>()?;
        let wo_a = WoAWeights::new(device, slices.try_into().ok().context("slices")?,
            Allocation::new(device, WO_A_TABLE_BYTES, crate::shared::memory::TEST)?)?;
        let matrix = wo_a.matrix()?;
        let rows = 200;
        let both = Rows { decode: rows, prefill: rows };
        let entries = entries(&[matrix], both, sms);
        fixture.register_programs(&library, &entries)?;
        let home = tempfile::tempdir()?;
        let path = home.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": entries}))?)?;
        let programs = library.programs()?.with_manifest(&path)?;

        // Two owners of one matrix each could be apart; here both share one scratch.
        let shared = CoreScratch::new(&library, &[matrix], both, crate::shared::memory::TEST)?;
        let (first, second) = (CoreMatrix::wo_a(&programs, &wo_a, &shared)?, CoreMatrix::wo_a(&programs, &wo_a, &shared)?);
        let plane = |bytes| Allocation::new(device, bytes, crate::shared::memory::TEST);
        let (input, frequencies, output) = (plane(rows * 65536)?, plane(rows * 256)?, plane(rows * 16384)?);
        let streams = [library.cuda_stream_create()?, library.cuda_stream_create()?];
        let launch = |matrix: &CoreMatrix<'_>, rows, stream: usize| unsafe {
            matrix.launch_wo_a(rows, input.buffer, frequencies.buffer, &wo_a, output.buffer, streams[stream]) };
        assert!(format!("{:#}", launch(&first, 1, 0).unwrap_err()).contains("no step begun"));
        for (step, rows) in [(0, 1), (1, 128), (0, 129), (1, 200)] {
            first.begin(streams[step]);
            launch(&first, rows, step)?;
            launch(&second, rows, step)?;
            let error = format!("{:#}", launch(&second, rows, 1 - step).unwrap_err());
            assert!(error.contains("one stream per step"), "{error}");
        }
        assert!(launch(&first, 201, 1).is_err(), "more rows than the scratch holds");
        // What reaches the kernels is the rule's list: programs, scalars, and every scratch plane inside the scratch. A decode
        // step of more than 128 rows is two of at most 128, each over its own rows.
        for (rows, decode) in [1, 16, 17, 128, 129, 200].into_iter().flat_map(|rows| [(rows, true), (rows, false)]) {
            fixture.record_program_launches(&library)?;
            if decode { first.begin_decode(streams[0]) } else { first.begin(streams[0]) }
            launch(&first, rows, 0)?;
            let wanted = if !decode { matrix.launches(rows, sms).into_iter().map(|launch| (0, launch)).collect::<Vec<_>>() }
                else { (0..rows).step_by(128).flat_map(|at| matrix.launches(128.min(rows - at), sms).into_iter().map(move |launch| (at, launch))).collect() };
            let recorded = fixture.program_launches(&library)?;
            assert_eq!(recorded.len(), wanted.len());
            for (recorded, (at, wanted)) in recorded.iter().zip(&wanted) {
                let entry = &entries[recorded.index as usize];
                assert_eq!(entry["name"], format!("dense_trellis_k6_{}", wanted.program));
                assert_eq!(recorded.scalars.iter().map(|&value| value as i32).collect::<Vec<_>>(), wanted.scalars);
                for (pointer, &address) in entry["pointers"].as_array().unwrap().iter().zip(&recorded.ptrs) {
                    let base = shared.scratch().ptr as usize;
                    let expected = match pointer["name"].as_str().unwrap() {
                        "x" => input.buffer.ptr as usize + at * 65536, "output" => output.buffer.ptr as usize + at * 16384,
                        "frequencies" => frequencies.buffer.ptr as usize + at * 256, "counter" => shared.counters()?.ptr as usize,
                        "payload_ptrs" => wo_a.tables.buffer.ptr as usize, "suh_ptrs" => wo_a.tables.buffer.ptr as usize + 64,
                        "svh_ptrs" => wo_a.tables.buffer.ptr as usize + 128,
                        plane => base + wanted.scratch.iter().find(|given| given.0 == plane).unwrap().1,
                    };
                    assert_eq!(address, expected, "{} {}", wanted.program, pointer["name"]);
                }
            }
        }
        for stream in streams { unsafe { library.cuda_stream_destroy(stream)?; } }
        Ok(())
    }

    /// The tables hold all payloads first, then every `suh`, then every `svh`, in slice order.
    #[test]
    fn wo_a_tables_list_plane_by_plane() {
        let tables = WoAWeights::contents(std::array::from_fn(|slice| [0, 1, 2].map(|plane| 100 * plane + slice as u64)));
        assert_eq!(tables.len(), WO_A_TABLE_BYTES);
        assert_eq!(tables.chunks(8).map(|entry| u64::from_le_bytes(entry.try_into().unwrap())).collect::<Vec<_>>(),
            [0, 100, 200].into_iter().flat_map(|first| first..first + 8).collect::<Vec<_>>());
    }

    /// Build a manifest covering both the exact 3-program chain (used when decode > 64) and V4.1's own fused-decode and prefill programs.
    fn dense_manifest(matrices: &[Matrix], rows: Rows, sms: usize) -> (serde_json::Value, Vec<serde_json::Value>) {
        let mut policies = Vec::new();
        let mut all_entries = Vec::new();
        let int = |count: usize| vec![json!({"type": "int32"}); count];
        let ptrs = |names: &[&str]| names.iter().map(|name| json!({"name": name})).collect::<Vec<_>>();
        for (idx, &m) in matrices.iter().enumerate() {
            let Matrix::Dense { k, n, bits, side, f32 } = m else { continue };
            let dtype = if f32 { "f32" } else { "bf16" };
            let stem = |step: &str| format!("{step}_{idx}_{dtype}");
            all_entries.push(json!({"name": format!("dense_trellis_k6_{}", stem("in")), "capacity_rows": 4096,
                "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]), "scalars": int(2),
                "scratch_bytes_at_capacity": {},
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}}));
            all_entries.push(json!({"name": format!("dense_trellis_k6_{}", stem("core")), "capacity_rows": 4096,
                "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]), "scalars": int(3),
                "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": bits, "codebook": "mul1",
                    "sharded_side": side, "rotation_count": 1, "max_rows": 4096, "split_k_blocks": 8,
                    "splits": k.div_ceil(1024), "input_dtype": "bf16", "ctas_per_sm": 4}}));
            all_entries.push(json!({"name": format!("dense_trellis_k6_{}", stem("out")), "capacity_rows": 4096,
                "pointers": ptrs(&["input", "svh", "output"]), "scalars": int(2), "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": dtype, "max_rows": 4096}}));
            policies.push(json!({"shape": format!("g{idx}"), "input_features": k, "output_features": n,
                "sharded_side": side, "bits": bits, "codebook": "mul1",
                "native_input": stem("in"), "native_program": stem("core"), "output_program": stem("out")}));
        }
        let own = entries(matrices, rows, sms);
        let v41_names: Vec<String> = own.iter()
            .map(|e| e["name"].as_str().unwrap().strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap().to_owned())
            .collect();
        all_entries.extend(own);
        let manifest = json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies, "v41_programs": v41_names}},
            "programs": all_entries,
        });
        (manifest, all_entries)
    }

    /// Capacity-gated fused-decode dispatch:
    /// - `decode_rows <= 64`: binds fused decode (K=3/4/5/6, side=1/2, bf16/f32, both exact widths and bucketed
    ///   `DECODE_GRAPH_BUCKETS=on` widths), places `x_rot` + 64 KiB-aligned `partial` in `shared.scratch`, and
    ///   allocates `counters` in a separate, non-aliased, zero-initialized region of `shared.fixed`.
    /// - Mixed `{decode: 64, prefill: 2048}`: `begin_decode` runs fused decode, `begin` runs prefill programs.
    /// - `decode_rows > 64` (e.g. `DECODE_ROWS=128`): keeps existing exact 3-program decode for ALL rows `1..=128`
    ///   (never mixing fused decode and exact across 64/65, never routing decode to prefill), with zero fused counters.
    #[test]
    fn fused_decode_dispatches_for_decode_capacity_le_64_and_keeps_exact_above_64() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.accept_program_launches(&library)?;
        let (device, sms) = (Device { library: &library, id: library.cuda_get_device()? }, library.sm_count()?);
        let cases: &[(&str, usize, usize, usize, TrellisSide, bool)] = &[
            ("mtp_k3", 5120, 1280, 3, TrellisSide::Output, false),
            ("mtp_k4", 5120, 2304, 4, TrellisSide::Output, false),
            ("backbone_k5_s1", 5120, 1280, 5, TrellisSide::Output, false),
            ("shared_down_tp2_k5_s2", 1152, 5120, 5, TrellisSide::Input, false),
            ("head", 5120, 129280, 6, TrellisSide::Output, true),
            ("head_tp2", 5120, 64640, 6, TrellisSide::Output, true),
        ];
        let matrices: Vec<Matrix> = cases.iter().map(|&(_, k, n, bits, side, f32)| Matrix::Dense {
            k, n, bits, side: if side == TrellisSide::Input { 2 } else { 1 }, f32,
        }).collect();
        let (manifest, all_entries) = dense_manifest(&matrices, Rows { decode: 128, prefill: 2048 }, sms);
        fixture.register_programs(&library, &all_entries)?;
        let home = tempfile::tempdir()?;
        let path = home.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let stream = library.cuda_stream_create()?;

        // 1. decode <= 64 (and mixed decode=64 / prefill=2048): fused decode active for decode, separate zero_on_create counters.
        for (&(stem, k, n, bits, side, f32), &matrix) in cases.iter().zip(&matrices) {
            let w = weights_with_side(device, [n, k], bits, side)?;
            let mixed = Rows { decode: 64, prefill: if f32 { 0 } else { 2048 } };
            let shared = CoreScratch::new(&library, &[matrix], mixed, crate::shared::memory::TEST)?;
            let cm = CoreMatrix::new(&programs, if f32 { "head" } else { stem }, &w, &shared)?;
            assert!(cm.exact.is_none(), "{stem}: decode <= 64 must bind fused decode instead of exact");

            // Counters must be strictly separate from scratch, prefill counter, and exact table, and zero-initialized.
            let fused_counters = shared.fused_decode_counters()?;
            let expected_cnt = matrix.fused_decode_counter_bytes(mixed);
            assert_eq!(fused_counters.bytes, expected_cnt);
            let cnt_addr = fused_counters.ptr as usize;
            let scratch_lo = shared.scratch().ptr as usize;
            let scratch_hi = scratch_lo + shared.scratch().bytes;
            assert!(cnt_addr + expected_cnt <= scratch_lo || cnt_addr >= scratch_hi,
                "{stem}: fused-decode counters aliased with shared scratch");
            let fixed_lo = shared.fixed().ptr as usize;
            let table_end = fixed_lo + v41_routes::table_offset(sms) + 8;
            assert!(cnt_addr >= table_end && cnt_addr % v41_routes::FUSED_DECODE_COUNTER_STRIDE_BYTES == 0,
                "{stem}: fused-decode counters must sit 256 B-aligned behind prefill counter & exact table");
            let mut zero_check = vec![0xAAu8; expected_cnt];
            library.copy_d2h_quiescent(&mut zero_check, fused_counters)?;
            assert!(zero_check.iter().all(|&b| b == 0), "{stem}: fused-decode counters must be zero_on_create");

            let out_elem = if f32 { 4 } else { 2 };
            let input = Allocation::new(device, 64 * k * 2, crate::shared::memory::TEST)?;
            let output = Allocation::new(device, 64 * n * out_elem, crate::shared::memory::TEST)?;
            let expected_prog = format!("dense_trellis_k6_{}", matrix.fused_decode_program().unwrap());
            // Exercise both unbucketed exact widths (1, 2, 7, 40) and bucketed graph widths (1, 4, 8, 16, 32, 48, 64).
            for rows in [1, 2, 4, 7, 8, 16, 32, 40, 48, 64] {
                fixture.record_program_launches(&library)?;
                cm.begin_decode(stream);
                unsafe { cm.launch(rows, input.buffer, &w, output.buffer, stream)?; }
                let launches = fixture.program_launches(&library)?;
                assert_eq!(launches.len(), 1, "{stem} rows={rows}: fused decode must emit 1 fused launch");
                let entry = &all_entries[launches[0].index as usize];
                assert_eq!(entry["name"], expected_prog);
                assert_eq!(launches[0].scalars, vec![rows as u64, (4 * sms) as u64]);
                let wanted = matrix.fused_decode_launch(rows, sms).unwrap();
                for (ptr_meta, &addr) in entry["pointers"].as_array().unwrap().iter().zip(&launches[0].ptrs) {
                    let expected_addr = match ptr_meta["name"].as_str().unwrap() {
                        "x" => input.buffer.ptr as usize,
                        "suh" => w.suh.buffer.ptr as usize,
                        "payload" => w.payload.buffer.ptr as usize,
                        "svh" => w.svh.buffer.ptr as usize,
                        "output" => output.buffer.ptr as usize,
                        "counters" => cnt_addr,
                        plane => {
                            let &(_, off, _) = wanted.scratch.iter().find(|s| s.0 == plane).unwrap();
                            if plane == "partial" { assert_eq!(off % v41_routes::FUSED_DECODE_SCRATCH_ALIGN, 0); }
                            scratch_lo + off
                        }
                    };
                    assert_eq!(addr, expected_addr, "{stem} rows={rows} ptr {}", ptr_meta["name"]);
                }
            }
            // In mixed mode, prefill still launches prefill programs (never fused decode).
            if mixed.prefill > 0 {
                let pre_in = Allocation::new(device, 256 * k * 2, crate::shared::memory::TEST)?;
                let pre_out = Allocation::new(device, 256 * n * out_elem, crate::shared::memory::TEST)?;
                fixture.record_program_launches(&library)?;
                cm.begin(stream);
                unsafe { cm.launch(256, pre_in.buffer, &w, pre_out.buffer, stream)?; }
                let launches = fixture.program_launches(&library)?;
                assert!(!launches.is_empty());
                for launch in &launches {
                    let name = all_entries[launch.index as usize]["name"].as_str().unwrap();
                    assert!(!name.contains("v41_mul1_decode"), "{stem}: prefill must never launch fused decode ({name})");
                }
            }
        }

        // 2. decode > 64 (DECODE_ROWS=128): ZERO fused-decode counters allocated; ALL rows 1..=128 use exact 3-program chain.
        let wide_matrix = Matrix::Dense { k: 5120, n: 1280, bits: 5, side: 1, f32: false };
        let wide_rows = Rows::of(128, true);
        let wide_shared = CoreScratch::new(&library, &[wide_matrix], wide_rows, crate::shared::memory::TEST)?;
        assert_eq!(wide_shared.fixed().bytes, v41_routes::table_offset(sms) + 8,
            "decode > 64 must allocate ZERO fused-decode counters");
        assert!(wide_shared.fused_decode_counters().is_err());
        let w = weights_with_side(device, [1280, 5120], 5, TrellisSide::Output)?;
        let cm = CoreMatrix::new(&programs, "backbone_k5_s1", &w, &wide_shared)?;
        assert!(cm.exact.is_some(), "decode > 64 must bind exact dense decode for the entire range");
        let input = Allocation::new(device, 128 * 5120 * 2, crate::shared::memory::TEST)?;
        let output = Allocation::new(device, 128 * 1280 * 2, crate::shared::memory::TEST)?;
        for rows in [1, 64, 65, 128] {
            fixture.record_program_launches(&library)?;
            cm.begin_decode(stream);
            unsafe { cm.launch(rows, input.buffer, &w, output.buffer, stream)?; }
            let launches = fixture.program_launches(&library)?;
            assert_eq!(launches.len(), 3, "decode_rows=128 rows={rows} must run exact 3-program chain");
            for launch in &launches {
                let name = all_entries[launch.index as usize]["name"].as_str().unwrap();
                assert!(!name.contains("v41_mul1_decode") && !name.contains("v41_prefill"),
                    "decode_rows=128 rows={rows} must never launch fused decode or prefill, got {name}");
            }
        }
        unsafe { library.cuda_stream_destroy(stream)?; }
        Ok(())
    }

    /// Real V4.1 owner matrix groups exercised through CoreScratch + CoreMatrix at decode capacities
    /// `8, 64, 65, and 128`: `8` and `64` run fused decode with exact scratch/counters (including safe
    /// `x_rot` reservation at `8` rows), while `65` and `128` run exact 3-program decode with `0 B` fused counters.
    #[test]
    fn real_v41_owners_run_fused_decode_at_8_and_64_and_exact_at_65_and_128() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.accept_program_launches(&library)?;
        let (device, sms) = (Device { library: &library, id: library.cuda_get_device()? }, library.sm_count()?);
        let dense = |k, n, bits, side, f32| Matrix::Dense { k, n, bits, side, f32 };
        let owners: &[(&str, &[Matrix])] = &[
            ("query", &[dense(5120, 1280, 5, 1, false), dense(1280, 32768, 5, 1, false)]),
            ("output", &[Matrix::WoA { bits: 5 }, dense(8192, 5120, 5, 1, false)]),
            ("shared_ffn", &[dense(5120, 2304, 5, 1, false), dense(2304, 5120, 5, 1, false)]),
            ("shared_half", &[dense(5120, 1152, 5, 1, false), dense(1152, 5120, 5, 2, false)]),
            ("window", &[dense(5120, 512, 5, 1, false)]),
            ("index_query", &[dense(1280, 4096, 6, 1, false)]),
            ("head", &[dense(5120, 129280, 6, 1, true)]),
            ("head_tp2", &[dense(5120, 64640, 6, 1, true)]),
            ("main_context", &[dense(15360, 5120, 4, 1, false), dense(5120, 512, 4, 1, false)]),
        ];
        let all_matrices: Vec<Matrix> = owners.iter().flat_map(|(_, ms)| ms.iter().copied()).collect();
        let (manifest, all_entries) = dense_manifest(&all_matrices, Rows::of(128, true), sms);
        fixture.register_programs(&library, &all_entries)?;
        let home = tempfile::tempdir()?;
        let path = home.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let stream = library.cuda_stream_create()?;

        for cap in [8usize, 64, 65, 128] {
            let rows = Rows::of(cap, true);
            let expect_fused = cap <= v41_routes::FUSED_DECODE_ROWS;
            for &(owner_name, mats) in owners {
                let shared = CoreScratch::new(&library, mats, rows, crate::shared::memory::TEST)?;
                let planned = v41_routes::owner_bytes(mats, rows, sms)?;
                assert_eq!(CoreScratch::device_bytes(&library, mats, rows)?, planned[0] + planned[1]);
                assert_eq!(shared.fixed().bytes, planned[1], "{owner_name} cap={cap}");
                if expect_fused {
                    let expected_cnt = v41_routes::fused_decode_counter_bytes(mats, rows);
                    assert_eq!(shared.fused_decode_counters()?.bytes, expected_cnt, "{owner_name} cap={cap}");
                } else {
                    assert_eq!(shared.fixed().bytes, v41_routes::table_offset(sms) + 8, "{owner_name} cap={cap}");
                    assert!(shared.fused_decode_counters().is_err(), "{owner_name} cap={cap} must have 0 B fused counters");
                }
                for &m in mats {
                    let Matrix::Dense { k, n, bits, side, f32 } = m else {
                        let slices = (0..WO_A_SLICES).map(|_| weights(device, v41_routes::SLICE, 5)).collect::<Result<Vec<_>>>()?;
                        let wo_a = WoAWeights::new(device, slices.try_into().ok().context("slices")?,
                            Allocation::new(device, WO_A_TABLE_BYTES, crate::shared::memory::TEST)?)?;
                        let cm = CoreMatrix::wo_a(&programs, &wo_a, &shared)?;
                        let inp = Allocation::new(device, cap * 65536, crate::shared::memory::TEST)?;
                        let freq = Allocation::new(device, cap * 256, crate::shared::memory::TEST)?;
                        let out = Allocation::new(device, cap * 16384, crate::shared::memory::TEST)?;
                        fixture.record_program_launches(&library)?;
                        cm.begin_decode(stream);
                        unsafe { cm.launch_wo_a(cap, inp.buffer, freq.buffer, &wo_a, out.buffer, stream)?; }
                        let launches = fixture.program_launches(&library)?;
                        assert_eq!(launches.len(), 1);
                        assert_eq!(all_entries[launches[0].index as usize]["name"], "dense_trellis_k6_v41_wo_a_decode_k5_s8");
                        continue;
                    };
                    let trellis_side = if side == 2 { TrellisSide::Input } else { TrellisSide::Output };
                    let w = weights_with_side(device, [n, k], bits, trellis_side)?;
                    let cm = CoreMatrix::new(&programs, if f32 { "head" } else { owner_name }, &w, &shared)?;
                    assert_eq!(cm.exact.is_none(), expect_fused, "{owner_name} {m:?} cap={cap}");
                    let inp = Allocation::new(device, cap * k * 2, crate::shared::memory::TEST)?;
                    let out = Allocation::new(device, cap * n * if f32 { 4 } else { 2 }, crate::shared::memory::TEST)?;
                    fixture.record_program_launches(&library)?;
                    cm.begin_decode(stream);
                    unsafe { cm.launch(cap, inp.buffer, &w, out.buffer, stream)?; }
                    let launches = fixture.program_launches(&library)?;
                    if expect_fused {
                        assert_eq!(launches.len(), 1, "{owner_name} {m:?} cap={cap}");
                        let expected_name = format!("dense_trellis_k6_{}", m.fused_decode_program().unwrap());
                        assert_eq!(all_entries[launches[0].index as usize]["name"], expected_name);
                    } else {
                        assert_eq!(launches.len(), 3, "{owner_name} {m:?} cap={cap} must run exact 3-program decode");
                        for launch in &launches {
                            let name = all_entries[launch.index as usize]["name"].as_str().unwrap();
                            assert!(!name.contains("v41_mul1_decode"), "{owner_name} cap={cap}: unexpected {name}");
                        }
                    }
                }
            }
        }
        unsafe { library.cuda_stream_destroy(stream)?; }
        Ok(())
    }

    /// Fused-decode binding fails closed on ABI version, policy parameters (`splits`, `k_granularity`,
    /// `pre_rot_thresh`, `mma_mode` — mismatched or missing), `x_rot_dtype`, `zero_on_create`,
    /// missing pointer, or scratch/counter byte drift.
    #[test]
    fn fused_decode_fails_closed_on_bad_abi_or_policy_drift() -> Result<()> {
        let matrix = Matrix::Dense { k: 5120, n: 1280, bits: 5, side: 1, f32: false };
        let rows = Rows::of(64, true);
        let mutations: &[(&str, fn(&mut serde_json::Value))] = &[
            ("bad_abi", |e| { e["geometry"]["abi_version"] = json!(15); }),
            ("bad_cap", |e| { e["geometry"]["exact_row_cap"] = json!(128); }),
            ("bad_splits", |e| { e["geometry"]["splits"] = json!(20); }),
            ("missing_splits", |e| { e["geometry"].as_object_mut().unwrap().remove("splits"); }),
            ("bad_k_granularity", |e| { e["geometry"]["k_granularity"] = json!(128); }),
            ("missing_k_granularity", |e| { e["geometry"].as_object_mut().unwrap().remove("k_granularity"); }),
            ("bad_pre_rot_thresh", |e| { e["geometry"]["pre_rot_thresh"] = json!(8); }),
            ("missing_pre_rot_thresh", |e| { e["geometry"].as_object_mut().unwrap().remove("pre_rot_thresh"); }),
            ("bad_mma_mode", |e| { e["geometry"]["mma_mode"] = json!("bf16_f32"); }),
            ("missing_mma_mode", |e| { e["geometry"].as_object_mut().unwrap().remove("mma_mode"); }),
            ("bad_xrot_dtype", |e| { e["geometry"]["x_rot_dtype"] = json!("bfloat16"); }),
            ("not_zero_on_create", |e| { e["geometry"]["counters_zero_on_create"] = json!(false); }),
            ("missing_counters_ptr", |e| {
                e["pointers"].as_array_mut().unwrap().retain(|p| p["name"] != "counters");
            }),
            ("bad_counters_bytes", |e| { e["scratch_bytes_at_capacity"]["counters"] = json!(1024); }),
            ("bad_xrot_bytes", |e| { e["scratch_bytes_at_capacity"]["x_rot"] = json!(64); }),
            ("bad_partial_bytes", |e| { e["scratch_bytes_at_capacity"]["partial"] = json!(64); }),
        ];
        for &(case, mutate) in mutations {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
            let (device, sms) = (Device { library: &library, id: library.cuda_get_device()? }, library.sm_count()?);
            let mut entries = entries(&[matrix], rows, sms);
            assert_eq!(entries.len(), 1);
            mutate(&mut entries[0]);
            fixture.register_programs(&library, &entries)?;
            let home = tempfile::tempdir()?;
            let path = home.path().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&json!({"programs": entries}))?)?;
            let programs = library.programs()?.with_manifest(&path)?;
            let shared = CoreScratch::new(&library, &[matrix], rows, crate::shared::memory::TEST)?;
            let w = weights_with_side(device, [1280, 5120], 5, TrellisSide::Output)?;
            let err = CoreMatrix::new(&programs, "wq_a", &w, &shared).err()
                .with_context(|| format!("expected fail-closed error for {case}"))?;
            assert!(err.to_string().contains("v41_mul1_decode"), "{case}: {err:#}");
        }
        Ok(())
    }
}
