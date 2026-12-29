//! V4.1's dense EXL3 matrices at work: the one scratch buffer an owner's matrices share, and the launches
//! `serving_capacity::v41_routes` lists for each of them.
use crate::families::deepseek_v41::v41_trellis_core::{load_projection, WO_A_SLICES};
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::{DeviceAllocation, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners;
use cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::WO_A_TABLE_BYTES;
use cuteafd_loader_deepseek::serving_capacity::v41_routes::{self, DecodePrograms, Matrix, Rows};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::rc::Rc;

/// The matrix that `weights`, stored as `stem`, are.
pub fn matrix(stem: &str, weights: &CoreWeights<'_>) -> Result<Matrix> {
    Matrix::new(stem, weights.shape, weights.side, weights.bits, weights.codebook)
}

pub(super) fn core_weight_layout_of(stem: &str, weights: &CoreWeights<'_>) -> CoreWeightLayout {
    CoreWeightLayout {
        stem: stem.to_owned(),
        side: weights.side,
        rank: 0,
        ranks: if weights.side == TrellisSide::Input { 2 } else { 1 },
        shape: weights.shape,
        bytes: weights.payload.buffer.bytes + weights.suh.buffer.bytes + weights.svh.buffer.bytes,
        bits: weights.bits,
        codebook: weights.codebook,
    }
}

/// Dense core matrix descriptor accepted by [`CoreScratch::new_for`] and
/// [`CoreScratch::device_bytes_for`]: either EXL3 MUL1 (`v41_routes::Matrix`) or standalone
/// FITQ 2.0 (`CoreWeightLayout`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreSpec {
    Mul1(Matrix),
    Fitq2(CoreWeightLayout),
}

impl CoreSpec {
    pub fn of(stem: &str, weights: &CoreWeights<'_>) -> Result<Self> {
        if weights.codebook.is_fitq() {
            Ok(Self::Fitq2(core_weight_layout_of(stem, weights)))
        } else {
            Ok(Self::Mul1(matrix(stem, weights)?))
        }
    }

    pub fn wo_a(weights: &WoAWeights<'_>) -> Result<Self> {
        weights.core_spec()
    }
}

/// The eight EXL3 or FITQ 2.0 slices of one `attn.wo_a`. MUL1 checkpoints also hold I64 `[8]`
/// device tables of their payloads, `suh` and `svh` for the fused grouped-slice programs; FITQ 2.0
/// launches each slice through `dense_trellis_k6` directly and allocates no address tables.
pub struct WoAWeights<'a> {
    pub slices: [CoreWeights<'a>; WO_A_SLICES],
    tables: Option<Allocation<'a>>,
}
impl<'a> WoAWeights<'a> {
    /// `tables` holds [`WO_A_TABLE_BYTES`]. They are written here, before any launch or capture.
    pub fn new(device: Device<'a>, slices: [CoreWeights<'a>; WO_A_SLICES], tables: Allocation<'a>) -> Result<Self> {
        ensure!(tables.buffer.bytes == WO_A_TABLE_BYTES, "wo_a tables of {} bytes", tables.buffer.bytes);
        ensure!(slices.iter().all(|slice| slice.payload.buffer.device_id == device.id) && tables.buffer.device_id == device.id,
            "wo_a slices lie on another GPU");
        let addresses = slices.each_ref().map(|slice| [&slice.payload, &slice.suh, &slice.svh].map(|plane| plane.buffer.ptr as u64));
        device.run(|| device.library.copy_h2d(tables.buffer, &Self::contents(addresses)))?;
        Ok(Self { slices, tables: Some(tables) })
    }
    /// Standalone FITQ 2.0 `wo_a` slices (no MUL1 address tables allocated).
    pub fn new_fitq2(device: Device<'a>, slices: [CoreWeights<'a>; WO_A_SLICES]) -> Result<Self> {
        for (idx, slice) in slices.iter().enumerate() {
            ensure!(
                slice.payload.buffer.device_id == device.id
                    && slice.codebook.is_fitq()
                    && slice.shape == [1024, 4096]
                    && slice.side == TrellisSide::Output,
                "FITQ 2.0 wo_a slice {idx} invalid device/codebook/geometry"
            );
        }
        Ok(Self { slices, tables: None })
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
    pub fn core_spec(&self) -> Result<CoreSpec> {
        if self.slices[0].codebook.is_fitq() {
            let device = self.slices[0].payload.buffer.device_id;
            for (idx, slice) in self.slices.iter().enumerate() {
                ensure!(
                    slice.codebook.is_fitq()
                        && slice.shape == [1024, 4096]
                        && slice.side == TrellisSide::Output
                        && slice.payload.buffer.device_id == device,
                    "FITQ 2.0 wo_a slice {idx} invalid codebook/geometry/device"
                );
            }
            return Ok(CoreSpec::Fitq2(core_weight_layout_of("wo_a.slice.0", &self.slices[0])));
        }
        Ok(CoreSpec::Mul1(self.matrix()?))
    }
    pub fn tables(&self) -> Option<&Allocation<'a>> { self.tables.as_ref() }
    pub fn device_id(&self) -> i32 { self.slices[0].payload.buffer.device_id }
}

thread_local! {
    // The dedicated CUDA worker constructs both ranks' owners. Each owner copies
    // this once at construction, so graph replay never reads mutable policy.
    static FITQ_DECODE: RefCell<owners::FitqDecode> = RefCell::default();
    static DENSE_PREFILL: Cell<v41_routes::Precision> = const { Cell::new(v41_routes::Precision::A16) };
}

pub(super) fn set_fitq_decode(plan: owners::FitqDecode) { FITQ_DECODE.replace(plan); }
pub(super) fn fitq_decode() -> owners::FitqDecode { FITQ_DECODE.with_borrow(Clone::clone) }

pub(super) fn set_dense_prefill(precision: v41_routes::Precision) { DENSE_PREFILL.set(precision); }
pub(super) fn dense_prefill() -> v41_routes::Precision { DENSE_PREFILL.get() }

/// An owner of this server: `rows` of decode steps or of prefill units. What it decodes with follows from the server's decode
/// rows, so every owner, however wide, runs the same programs.
pub fn owner_rows(rows: usize, step: Step) -> Rows {
    Rows::of(rows, step, DecodePrograms::of_server(super::graph_policy::max_decode_rows() as usize))
        .with_prefill_precision(dense_prefill())
}

pub use cuteafd_loader_deepseek::serving_capacity::v41_routes::Step;

fn fitq2_step_rows(rows: Rows) -> (usize, Step) {
    if rows.prefill > 0 {
        (rows.prefill.max(rows.decode), Step::Prefill)
    } else {
        (rows.decode, Step::Decode)
    }
}

enum CoreScratchInner<'a> {
    Mul1 {
        scratch: DeviceAllocation<'a>,
        fixed: DeviceAllocation<'a>,
        sms: usize,
        fused_decode_counters_bytes: usize,
    },
    Fitq2 {
        scratch: ProjectionScratch<'a>,
        /// `[inv_rope (rows*65536), slice_in (rows*8192), slice_out (rows*2048)]` when this owner
        /// executes grouped `attn.wo_a` slices.
        wo_a: Option<[DeviceAllocation<'a>; 3]>,
    },
}

/// The device memory the EXL3 or FITQ 2.0 matrices of one owner share. They run one after another on
/// one stream, and nothing in the scratch survives a matrix. What has to survive lies beside it:
/// the counters, zero between launches, and the exact programs' pointer table.
///
/// Only the order of that stream keeps two matrices apart. So the owner names the stream of each step ([`Self::begin`]),
/// and a matrix launched on another one is an error: an owner whose matrices move to streams or GPUs of their own needs a
/// scratch for each.
///
/// [`Rows`] says whether the owner decodes or runs prefill units, which decides the programs, not only the sizes. An owner
/// that does both names the [`Step`] each time.
pub struct CoreScratch<'a> {
    device: Device<'a>,
    inner: CoreScratchInner<'a>,
    rows: Rows,
    /// The running step's stream, and what it is for.
    step: Cell<Option<(*mut c_void, Step)>>,
}
impl<'a> CoreScratch<'a> {
    /// Device bytes of [`Self::new`] for EXL3 MUL1 matrices.
    pub fn device_bytes(library: &NativeLibrary, matrices: &[Matrix], rows: Rows) -> Result<usize> {
        Ok(v41_routes::owner_bytes(matrices, rows, library.sm_count()?)?.into_iter().sum())
    }
    /// Device bytes of [`Self::new_for`] for either EXL3 MUL1 or standalone FITQ 2.0 dense matrices.
    pub fn device_bytes_for(library: &NativeLibrary, specs: &[CoreSpec], rows: Rows) -> Result<usize> {
        ensure!(!specs.is_empty(), "empty dense core scratch specification");
        if matches!(specs[0], CoreSpec::Fitq2(_)) {
            let layouts = specs
                .iter()
                .map(|spec| match spec {
                    CoreSpec::Fitq2(layout) => Ok(layout),
                    CoreSpec::Mul1(_) => anyhow::bail!("one owner cannot mix FITQ 2.0 and MUL1 dense specs"),
                })
                .collect::<Result<Vec<_>>>()?;
            let (max_rows, step) = fitq2_step_rows(rows);
            let total: u64 = fitq_decode().owner_requests(&layouts, max_rows, step)?
                .into_iter()
                .try_fold(0u64, |sum, b| sum.checked_add(b).context("FITQ 2.0 dense scratch bytes overflow"))?;
            return usize::try_from(total).context("FITQ 2.0 dense scratch bytes exceed usize");
        }
        let matrices = specs
            .iter()
            .map(|spec| match spec {
                CoreSpec::Mul1(matrix) => Ok(*matrix),
                CoreSpec::Fitq2(_) => anyhow::bail!("one owner cannot mix MUL1 and FITQ 2.0 dense specs"),
            })
            .collect::<Result<Vec<_>>>()?;
        Self::device_bytes(library, &matrices, rows)
    }
    /// On the current device (EXL3 MUL1).
    pub fn new(library: &'a NativeLibrary, matrices: &[Matrix], rows: Rows, tag: Tag) -> Result<Rc<Self>> {
        Self::with_sms(library, matrices, rows, library.sm_count()?, tag)
    }
    /// On the current device for either EXL3 MUL1 or standalone FITQ 2.0 dense matrices.
    pub fn new_for(library: &'a NativeLibrary, specs: &[CoreSpec], rows: Rows, tag: Tag) -> Result<Rc<Self>> {
        ensure!(!specs.is_empty(), "empty dense core scratch specification");
        if matches!(specs[0], CoreSpec::Fitq2(_)) {
            let layouts = specs
                .iter()
                .map(|spec| match spec {
                    CoreSpec::Fitq2(layout) => Ok(layout),
                    CoreSpec::Mul1(_) => anyhow::bail!("one owner cannot mix FITQ 2.0 and MUL1 dense specs"),
                })
                .collect::<Result<Vec<_>>>()?;
            let device = Device { library, id: library.cuda_get_device()? };
            let (max_rows, step) = fitq2_step_rows(rows);
            let effective_rows = if step == Step::Decode {
                max_rows.min(v41_routes::DECODE_ROWS)
            } else {
                max_rows
            };
            let merged = fitq_decode().merged_scratch(&layouts, max_rows, step)?;
            let layout = ProjectionLayout { extents: merged.extents, rows: merged.rows };
            let scratch = layout.allocate_packed_aligned_64k(device, tag)?;
            let wo_a = if layouts.iter().any(|layout| layout.stem.contains(".slice.")) {
                Some([
                    DeviceAllocation::new(library, effective_rows * 65536, tag)?,
                    DeviceAllocation::new(library, effective_rows * 8192, tag)?,
                    DeviceAllocation::new(library, effective_rows * 2048, tag)?,
                ])
            } else {
                None
            };
            return Ok(Rc::new(Self {
                device,
                inner: CoreScratchInner::Fitq2 { scratch, wo_a },
                rows,
                step: Cell::new(None),
            }));
        }
        let matrices = specs
            .iter()
            .map(|spec| match spec {
                CoreSpec::Mul1(matrix) => Ok(*matrix),
                CoreSpec::Fitq2(_) => anyhow::bail!("one owner cannot mix MUL1 and FITQ 2.0 dense specs"),
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(library, &matrices, rows, tag)
    }
    /// With the launches of a card of `sms` SMs (EXL3 MUL1).
    fn with_sms(library: &'a NativeLibrary, matrices: &[Matrix], rows: Rows, sms: usize, tag: Tag) -> Result<Rc<Self>> {
        let device = Device { library, id: library.cuda_get_device()? };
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
        // [table_at..table_at+8), and (where they decode) the fused programs' separate zero_on_create, non-aliased
        // counters at [fused_decode_counters_offset..fixed_len).
        let mut contents = vec![0u8; fixed_len];
        contents[table_at..table_at + 8].copy_from_slice(&(scratch.buffer.ptr as u64).to_le_bytes());
        library.copy_h2d(fixed.buffer, &contents)?;
        Ok(Rc::new(Self {
            device,
            inner: CoreScratchInner::Mul1 { scratch, fixed, sms, fused_decode_counters_bytes },
            rows,
            step: Cell::new(None),
        }))
    }
    fn a8_bytes(&self, plane: &str) -> Option<usize> {
        match &self.inner {
            CoreScratchInner::Fitq2 { scratch, .. } => scratch.buffers.get(plane).map(|b| b.bytes),
            CoreScratchInner::Mul1 { .. } => None,
        }
    }
    fn fitq2_projection_rows(&self) -> usize {
        let (max_rows, step) = fitq2_step_rows(self.rows);
        if step == Step::Decode {
            max_rows.min(v41_routes::DECODE_ROWS)
        } else {
            max_rows
        }
    }
    fn mul1(&self) -> Result<(&DeviceAllocation<'a>, &DeviceAllocation<'a>, usize, usize)> {
        match &self.inner {
            CoreScratchInner::Mul1 { scratch, fixed, sms, fused_decode_counters_bytes } => {
                Ok((scratch, fixed, *sms, *fused_decode_counters_bytes))
            }
            CoreScratchInner::Fitq2 { .. } => {
                anyhow::bail!("MUL1 scratch requested on a FITQ 2.0 CoreScratch owner")
            }
        }
    }
    /// A step of the owner starts: until the next one its matrices run on `stream`. Work of earlier steps that still runs
    /// elsewhere is ordered before this stream's.
    ///
    /// For an owner that only decodes or only runs prefill units. One that does both has to say which
    /// ([`Self::begin_step`]): here it starts no step, and its next launch is an error.
    pub fn begin(&self, stream: *mut c_void) {
        self.step.set(match (self.rows.decode, self.rows.prefill) {
            (_, 0) => Some((stream, Step::Decode)),
            (0, _) => Some((stream, Step::Prefill)),
            _ => None,
        });
    }
    pub fn begin_step(&self, stream: *mut c_void, step: Step) { self.step.set(Some((stream, step))); }
    /// What the running step is for. It runs on `stream`, and `rows` fit.
    fn step(&self, rows: usize, stream: *mut c_void) -> Result<Step> {
        let begun = self.step.get();
        let Some((_, step)) = begun.filter(|begun| begun.0 == stream) else {
            anyhow::bail!("dense trellis matrices that share one scratch run on one stream per step: {} {stream:p}",
                begun.map_or("no step begun, launched on".into(), |begun| format!("step on {:p}, launched on", begun.0)));
        };
        let most = match step { Step::Decode => self.rows.decode, Step::Prefill => self.rows.prefill };
        ensure!(rows > 0 && rows <= most, "a {step:?} step of {rows} rows outside a scratch for {:?}", self.rows);
        Ok(step)
    }
    fn view(&self, at: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
        let (scratch, _, _, _) = self.mul1()?;
        crate::shared::prefix::view(scratch.buffer, at, bytes)
    }
    /// Separate, non-aliased, zero-on-create counters buffer for fused-decode programs.
    pub fn fused_decode_counters(&self) -> Result<CuteafdDeviceBuffer> {
        let (_, fixed, sms, fused_decode_counters_bytes) = self.mul1()?;
        ensure!(fused_decode_counters_bytes > 0,
            "fused-decode counters requested on an EXL3 owner without a fused-decode counter region ({:?})", self.rows);
        crate::shared::prefix::view(fixed.buffer, v41_routes::fused_decode_counters_offset(sms), fused_decode_counters_bytes)
    }
    #[cfg(test)]
    pub fn fused_decode_counters_bytes(&self) -> usize {
        match &self.inner {
            CoreScratchInner::Mul1 { fused_decode_counters_bytes, .. } => *fused_decode_counters_bytes,
            CoreScratchInner::Fitq2 { .. } => 0,
        }
    }
    #[cfg(test)]
    pub fn counters(&self) -> Result<CuteafdDeviceBuffer> {
        let (_, fixed, sms, _) = self.mul1()?;
        crate::shared::prefix::view(fixed.buffer, 0, v41_routes::counter_words(sms) * 4)
    }
    #[cfg(test)]
    pub fn scratch(&self) -> CuteafdDeviceBuffer {
        match &self.inner {
            CoreScratchInner::Mul1 { scratch, .. } => scratch.buffer,
            CoreScratchInner::Fitq2 { scratch, .. } => scratch._owners["projection arena"].buffer,
        }
    }
    #[cfg(test)]
    pub fn fixed(&self) -> CuteafdDeviceBuffer {
        let (_, fixed, _, _) = self.mul1().expect("MUL1 fixed buffer");
        fixed.buffer
    }
}

/// Every operand name a program of `v41_routes` may have beside its scratch planes.
const OPERANDS: [&str; 11] = [
    "x", "output", "counter", "counters", "frequencies", "payload", "suh", "svh", "payload_ptrs", "suh_ptrs", "svh_ptrs",
];

/// Expected ordered operand (pointer) names for every V4.1 fused-decode program (ABI v16).
pub const FUSED_DECODE_POINTERS: [&str; 8] = [
    "x", "suh", "x_rot", "payload", "svh", "partial", "counters", "output",
];
/// Expected ordered scalar names for every V4.1 fused-decode program (ABI v16, all `int32`).
pub const FUSED_DECODE_SCALARS: [&str; 2] = ["rows", "cta_limit"];

/// The ABI table every V4.1-ABI core program is checked against, shared with the other families' MUL1 prefill
/// (`dense_trellis/v41_core_abi.json`).
use crate::shared::dense_trellis::mul1_prefill::core_abi;

fn scalar_kind_name(kind: u8) -> &'static str {
    match kind {
        b'i' => "int32",
        b'l' => "int64",
        b'f' => "float32",
        _ => "unknown",
    }
}

fn validate_operands(full: &str, expected: &[&str], actual: &[&str]) -> Result<()> {
    let missing: Vec<&str> = expected.iter().copied().filter(|name| !actual.contains(name)).collect();
    let unexpected: Vec<&str> = actual.iter().copied().filter(|name| !expected.contains(name)).collect();
    match (missing.is_empty(), unexpected.is_empty()) {
        (false, false) => anyhow::bail!(
            "{full}: operand mismatch: unknown operand(s) {} (missing pointer(s) {}; expected {expected:?}, got {actual:?})",
            unexpected.join(", "),
            missing.join(", "),
        ),
        (false, true) => anyhow::bail!(
            "{full}: missing required pointer {} (expected {expected:?}, got {actual:?})",
            missing.join(", "),
        ),
        (true, false) => anyhow::bail!(
            "{full}: unknown operand {} (expected {expected:?}, got {actual:?})",
            unexpected.join(", "),
        ),
        (true, true) => {}
    }
    ensure!(
        actual.len() == expected.len(),
        "{full}: duplicate operands: expected {expected:?}, got {actual:?}",
    );
    if let Some((idx, (&exp, &got))) = expected.iter().zip(actual).enumerate().find(|(_, (e, g))| e != g) {
        anyhow::bail!(
            "{full}: operand order mismatch at #{idx}: expected {exp}, got {got} (expected {expected:?}, got {actual:?})",
        );
    }
    Ok(())
}

fn validate_scalars(
    full: &str,
    expected: &[&str],
    scalar_kinds: &[u8],
    scalar_names: Option<&[&str]>,
) -> Result<()> {
    if let Some(actual_names) = scalar_names {
        ensure!(
            actual_names.len() == scalar_kinds.len(),
            "{full}: scalar names ({}) and types ({}) length mismatch",
            actual_names.len(),
            scalar_kinds.len(),
        );
        for (&name, &kind) in actual_names.iter().zip(scalar_kinds) {
            ensure!(
                kind == b'i',
                "{full}: scalar {name} has type {}, expected int32",
                scalar_kind_name(kind),
            );
        }
        if actual_names.len() == expected.len() {
            if let Some((idx, (&exp, &got))) = expected.iter().zip(actual_names).enumerate().find(|(_, (e, g))| e != g) {
                anyhow::bail!(
                    "{full}: scalar #{idx} mismatch: expected {exp}, got {got} (expected {expected:?}, got {actual_names:?})",
                );
            }
        } else {
            let missing: Vec<&str> = expected.iter().copied().filter(|name| !actual_names.contains(name)).collect();
            let unexpected: Vec<&str> = actual_names.iter().copied().filter(|name| !expected.contains(name)).collect();
            anyhow::bail!(
                "{full}: scalar count/name mismatch: expected {expected:?}, got {actual_names:?} (missing {missing:?}, unexpected {unexpected:?})",
            );
        }
    }
    ensure!(
        scalar_kinds.len() == expected.len() && scalar_kinds.iter().all(|&k| k == b'i'),
        "{full}: expected {} int32 scalars ({}), got {:?}",
        expected.len(),
        expected.join(", "),
        scalar_kinds,
    );
    Ok(())
}

fn validate_v41_core_contract(
    stem: &str,
    full: &str,
    pointers: &[&str],
    scalar_kinds: &[u8],
    scalar_names: Option<&[&str]>,
) -> Result<()> {
    let abi = core_abi()
        .get(stem)
        .with_context(|| format!("{full}: unknown V4.1 core program `{stem}`"))?;
    let expected_ptrs: Vec<&str> = abi.pointers.iter().map(String::as_str).collect();
    let expected_scalars: Vec<&str> = abi.scalars.iter().map(String::as_str).collect();
    validate_operands(full, &expected_ptrs, pointers)?;
    validate_scalars(full, &expected_scalars, scalar_kinds, scalar_names)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_fused_decode_contract(
    matrix: Matrix,
    full: &str,
    geometry: &serde_json::Value,
    capacity_rows: u32,
    pointers: &[&str],
    scalar_kinds: &[u8],
    scalar_names: Option<&[&str]>,
    scratch: &HashMap<String, u64>,
) -> Result<usize> {
    let Matrix::Dense { k, n, bits, side, f32 } = matrix else {
        anyhow::bail!("{full}: fused decode applies only to plain dense matrices");
    };
    let policy = matrix.fused_decode_policy()
        .with_context(|| format!("{full}: missing fused-decode policy for {matrix:?}"))?;
    let g = geometry;
    ensure!(g["abi_version"].as_u64() == Some(16),
        "{full}: expected fused-decode abi_version=16, got {}", g["abi_version"]);
    ensure!(capacity_rows == v41_routes::FUSED_DECODE_ROWS as u32,
        "{full}: expected fused-decode capacity_rows={}, got {capacity_rows}", v41_routes::FUSED_DECODE_ROWS);
    ensure!(g["exact_row_cap"].as_u64() == Some(v41_routes::FUSED_DECODE_ROWS as u64),
        "{full}: expected exact_row_cap={}, got {}", v41_routes::FUSED_DECODE_ROWS, g["exact_row_cap"]);
    ensure!(g["input_features"].as_u64() == Some(k as u64)
        && g["output_features"].as_u64() == Some(n as u64)
        && g["bits"].as_u64() == Some(bits as u64)
        && g["sharded_side"].as_u64() == Some(side as u64)
        && g["codebook"].as_str() == Some("mul1")
        && g["output_dtype"].as_str() == Some(if f32 { "f32" } else { "bf16" }),
        "{full}: fused-decode geometry mismatch for {matrix:?}: {g}");
    ensure!(g["splits"].as_u64() == Some(policy.splits as u64),
        "{full}: expected splits={}, got {}", policy.splits, g["splits"]);
    ensure!(g["k_granularity"].as_u64() == Some(policy.k_granularity as u64),
        "{full}: expected k_granularity={}, got {}", policy.k_granularity, g["k_granularity"]);
    ensure!(g["pre_rot_thresh"].as_u64() == Some(policy.pre_rot_thresh as u64),
        "{full}: expected pre_rot_thresh={}, got {}", policy.pre_rot_thresh, g["pre_rot_thresh"]);
    ensure!(g["par_red_thresh"].as_u64() == Some(policy.par_red_thresh as u64),
        "{full}: expected par_red_thresh={}, got {}", policy.par_red_thresh, g["par_red_thresh"]);
    ensure!(g["mma_mode"].as_str() == Some(policy.mma_mode),
        "{full}: expected mma_mode={}, got {}", policy.mma_mode, g["mma_mode"]);
    ensure!(g["x_rot_dtype"].as_str() == Some(policy.x_rot_dtype()),
        "{full}: expected x_rot_dtype={}, got {}", policy.x_rot_dtype(), g["x_rot_dtype"]);
    ensure!(g["counters_zero_on_create"].as_bool() == Some(true),
        "{full}: fused decode requires counters_zero_on_create=true, got {}", g["counters_zero_on_create"]);
    validate_operands(full, &FUSED_DECODE_POINTERS, pointers)?;
    validate_scalars(full, &FUSED_DECODE_SCALARS, scalar_kinds, scalar_names)?;
    let need_counters = policy.counter_bytes(n);
    let manifest_counters = scratch.get("counters").copied()
        .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.counters"))?;
    ensure!(manifest_counters == need_counters as u64,
        "{full}: manifest counters ({manifest_counters} B) disagrees with planned {need_counters} B");
    let manifest_xrot = scratch.get("x_rot").copied()
        .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.x_rot"))?;
    let planned_xrot = policy.x_rot_bytes(v41_routes::FUSED_DECODE_ROWS, k) as u64;
    ensure!(manifest_xrot == planned_xrot,
        "{full}: manifest x_rot ({manifest_xrot} B) differs from planned {planned_xrot} B");
    let manifest_partial = scratch.get("partial").copied()
        .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.partial"))?;
    let planned_partial = policy.partial_bytes(v41_routes::FUSED_DECODE_ROWS, n) as u64;
    ensure!(manifest_partial == planned_partial,
        "{full}: manifest partial ({manifest_partial} B) differs from planned {planned_partial} B");
    Ok(need_counters)
}

fn parse_manifest_entry_abi<'a>(
    full: &str,
    entry: &'a serde_json::Value,
) -> Result<(Vec<&'a str>, Vec<&'a str>, Vec<u8>)> {
    let pointers = entry["pointers"]
        .as_array()
        .with_context(|| format!("{full}: missing or non-array pointers"))?
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p["name"]
                .as_str()
                .with_context(|| format!("{full}: pointer #{i} missing string name"))
        })
        .collect::<Result<Vec<_>>>()?;
    let scalars_arr = entry["scalars"]
        .as_array()
        .with_context(|| format!("{full}: missing or non-array scalars"))?;
    let mut scalar_names = Vec::with_capacity(scalars_arr.len());
    let mut scalar_kinds = Vec::with_capacity(scalars_arr.len());
    for (i, s) in scalars_arr.iter().enumerate() {
        let name = s["name"]
            .as_str()
            .with_context(|| format!("{full}: scalar #{i} missing string name"))?;
        let kind = match s["type"].as_str() {
            Some("int32") => b'i',
            Some("int64") => b'l',
            Some("float32") => b'f',
            other => anyhow::bail!("{full}: scalar {name} has unsupported type {other:?}"),
        };
        scalar_names.push(name);
        scalar_kinds.push(kind);
    }
    Ok((pointers, scalar_names, scalar_kinds))
}

fn parse_manifest_scratch(full: &str, entry: &serde_json::Value) -> Result<HashMap<String, u64>> {
    let map = entry["scratch_bytes_at_capacity"]
        .as_object()
        .with_context(|| format!("{full}: missing or non-object scratch_bytes_at_capacity"))?;
    map.iter()
        .map(|(k, v)| {
            let bytes = v.as_u64()
                .with_context(|| format!("{full}: scratch_bytes_at_capacity.{k} must be an unsigned integer"))?;
            Ok((k.clone(), bytes))
        })
        .collect()
}

/// Validate every V4.1 dense EXL3 program (`families.dense_trellis_k6.v41_programs`) in a
/// packaged `PROGRAMS.json` against the engine's own ABI contracts (both `v41_core` Duel C
/// programs from `dense_trellis/v41_core_abi.json` and `v41_mul1_decode` Duel B fused-decode
/// programs from `v41_routes::fused_decode_policy`).
///
/// Manifests without `v41_programs` (and with no `dense_trellis_k6_v41_*` entries) pass through
/// cleanly; any present V4.1 entry fails closed on missing entries, unknown stems, mismatched
/// operand/scalar names or types, or fused-decode ABI/policy/scratch drift.
pub fn validate_manifest_v41_programs(manifest: &serde_json::Value) -> Result<()> {
    validate_v41_programs_inner(manifest, None)
}

/// Like [`validate_manifest_v41_programs`], and additionally verifies every listed program's
/// linked native [`cuteafd_ffi::programs::ProgramSpec`] (`pointers`, `scalar_kinds`, `geometry`,
/// `capacity_rows`, and `scratch`) in `programs` for explicit SM count `sms` via
/// [`Programs::spec_for_sms`] (never querying the current GPU device).
pub fn validate_loaded_v41_programs(
    manifest: &serde_json::Value,
    programs: &Programs<'_>,
    sms: usize,
) -> Result<()> {
    validate_v41_programs_inner(manifest, Some((programs, sms)))
}

fn validate_v41_programs_inner(
    manifest: &serde_json::Value,
    loaded: Option<(&Programs<'_>, usize)>,
) -> Result<()> {
    const V41_PROGRAM_PREFIX: &str = "dense_trellis_k6_v41_";
    let core = &manifest["families"]["dense_trellis_k6"];
    let stated = cuteafd_ffi::v41_core::only_v41(core)?;
    if let Some(raw_list) = core.get("v41_programs").and_then(|v| v.as_array()) {
        if raw_list.len() != stated.len() {
            let mut seen = BTreeSet::new();
            for item in raw_list {
                let stem = item.as_str().context("v41_programs name")?;
                ensure!(seen.insert(stem), "duplicate v41_programs entry {stem}");
            }
        }
    }
    if stated.is_empty() {
        if let Some(entries) = manifest.get("programs").and_then(|v| v.as_array()) {
            for entry in entries {
                if let Some(name) = entry["name"].as_str() {
                    ensure!(
                        !name.starts_with(V41_PROGRAM_PREFIX),
                        "{name}: V4.1 dense program present in manifest programs but missing from families.dense_trellis_k6.v41_programs",
                    );
                }
            }
        }
        return Ok(());
    }
    let entries = manifest["programs"].as_array().context("manifest programs")?;
    let mut by_name: BTreeMap<&str, &serde_json::Value> = BTreeMap::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str() else { continue };
        if name.starts_with(V41_PROGRAM_PREFIX) && !stated.contains(name) {
            anyhow::bail!(
                "{name}: V4.1 dense program present in manifest programs but missing from families.dense_trellis_k6.v41_programs",
            );
        }
        if stated.contains(name) {
            ensure!(by_name.insert(name, entry).is_none(), "{name}: duplicate manifest program entry");
        }
    }
    for full in &stated {
        let stem = full
            .strip_prefix(cuteafd_ffi::v41_core::PREFIX)
            .with_context(|| format!("{full}: missing {} prefix", cuteafd_ffi::v41_core::PREFIX))?;
        let entry = by_name
            .get(full.as_str())
            .copied()
            .with_context(|| format!("{full}: listed in families.dense_trellis_k6.v41_programs but missing from manifest programs"))?;
        let (pointers, scalar_names, scalar_kinds) = parse_manifest_entry_abi(full, entry)?;
        if core_abi().contains_key(stem) {
            validate_v41_core_contract(stem, full, &pointers, &scalar_kinds, Some(&scalar_names))?;
            if let Some((programs, sms)) = loaded {
                let spec = programs.spec_for_sms(full, sms)?;
                let spec_ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
                validate_v41_core_contract(stem, full, &spec_ptrs, &spec.scalar_kinds, None)?;
            }
        } else if let Some(matrix) = Matrix::from_fused_decode_program(stem) {
            let capacity_rows = entry["capacity_rows"]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .with_context(|| format!("{full}: missing or invalid capacity_rows"))?;
            let scratch = parse_manifest_scratch(full, entry)?;
            validate_fused_decode_contract(
                matrix,
                full,
                &entry["geometry"],
                capacity_rows,
                &pointers,
                &scalar_kinds,
                Some(&scalar_names),
                &scratch,
            )?;
            if let Some(plans) = entry.get("card_plans") {
                let plans = plans
                    .as_array()
                    .with_context(|| format!("{full}: card_plans must be an array"))?;
                ensure!(
                    plans.len() == 2,
                    "{full}: expected 2 card_plans (170 and 188 SM), got {}",
                    plans.len(),
                );
                for expected_sms in [170u64, 188] {
                    let plan = plans
                        .iter()
                        .find(|p| p["sm_count"].as_u64() == Some(expected_sms))
                        .with_context(|| format!("{full}: missing {expected_sms}-SM entry in card_plans"))?;
                    let plan_scratch = parse_manifest_scratch(full, plan)?;
                    validate_fused_decode_contract(
                        matrix,
                        full,
                        &plan["geometry"],
                        capacity_rows,
                        &pointers,
                        &scalar_kinds,
                        Some(&scalar_names),
                        &plan_scratch,
                    )?;
                }
            }
            if let Some((programs, sms)) = loaded {
                let spec = programs.spec_for_sms(full, sms)?;
                let spec_ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
                validate_fused_decode_contract(
                    matrix,
                    full,
                    &spec.geometry,
                    spec.capacity_rows,
                    &spec_ptrs,
                    &spec.scalar_kinds,
                    None,
                    &spec.scratch,
                )?;
            }
        } else {
            anyhow::bail!(
                "{full}: unknown v41_programs entry `{stem}` (not in V4.1 core ABI table or fused-decode policy)",
            );
        }
    }
    Ok(())
}

/// A decode step in launches of at most `widest` rows, over planes of so many bytes a row.
fn pieces<const N: usize>(rows: usize, widest: usize, planes: [(CuteafdDeviceBuffer, usize); N],
    mut launch: impl FnMut(usize, [CuteafdDeviceBuffer; N]) -> Result<()>) -> Result<()> {
    for first in (0..rows).step_by(widest) {
        let count = widest.min(rows - first);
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

enum CoreMatrixInner<'a> {
    Mul1 {
        matrix: Matrix,
        exact: Option<(Projection<'a>, ProjectionScratch<'a>)>,
        programs: BTreeMap<String, BoundProgram<'a>>,
    },
    Fitq2 {
        programs: &'a Programs<'a>,
        shape: [usize; 2],
        side: TrellisSide,
        f32: bool,
        is_wo_a: bool,
        rope: Option<V41AttentionOps<'a>>,
        /// Bound `dense_trellis_k6` projections keyed by `weights.bits` (storage marker).
        /// Populated before graph capture (`new`/`wo_a`/`ensure_bound`); read-only during launch.
        bank: RefCell<BTreeMap<usize, Projection<'a>>>,
    },
}

/// One matrix's programs over its owner's scratch, for the weights of any layer. A plain matrix decodes with the
/// server's [`DecodePrograms`], V4.1's fused ones or the exact ones all families share, and wider steps in pieces, so a decoded
/// row never depends on the rows beside it. `wo_a` and every prefill unit run V4.1's own programs (for EXL3 MUL1)
/// or standard `dense_trellis_k6` programs over the invariant FITQ 2.0 `ProjectionScratch`.
pub struct CoreMatrix<'a> {
    inner: CoreMatrixInner<'a>,
    shared: Rc<CoreScratch<'a>>,
}
impl<'a> CoreMatrix<'a> {
    pub fn new(programs: &'a Programs<'a>, stem: &str, weights: &CoreWeights<'_>, shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        ensure!(weights.payload.buffer.device_id == shared.device.id, "{stem}: weights and scratch lie on different GPUs");
        if weights.codebook.is_fitq() {
            ensure!(
                matches!(shared.inner, CoreScratchInner::Fitq2 { .. }),
                "{stem}: FITQ 2.0 weights require a FITQ 2.0 CoreScratch owner"
            );
            ensure!(!stem.contains(".slice."), "{stem}: wo_a slices run together via CoreMatrix::wo_a");
            let f32 = stem == "head";
            let dtype = if f32 { TrellisDType::F32 } else { TrellisDType::Bf16 };
            let projection = load_projection(shared.device, programs, weights, shared.fitq2_projection_rows(), dtype, shared.a8_bytes("a8"), shared.a8_bytes("a8_decode"))?;
            let bank = RefCell::new(BTreeMap::from([(weights.bits, projection)]));
            return Ok(Self {
                inner: CoreMatrixInner::Fitq2 {
                    programs,
                    shape: weights.shape,
                    side: weights.side,
                    f32,
                    is_wo_a: false,
                    rope: None,
                    bank,
                },
                shared: Rc::clone(shared),
            });
        }
        let (_, fixed, sms, fused_decode_counters_bytes) = shared.mul1()?;
        let matrix = matrix(stem, weights)?;
        let Matrix::Dense { f32, .. } = matrix else { anyhow::bail!("{stem}: wo_a slices run together") };
        if matrix.uses_fused_decode(shared.rows) {
            let need_counters = matrix.fused_decode_counter_bytes(shared.rows);
            ensure!(need_counters > 0 && fused_decode_counters_bytes >= need_counters,
                "{stem}: fused decode needs {need_counters} B non-aliased zero_on_create counters, owner has {} B",
                fused_decode_counters_bytes);
            return Self::bind(programs, matrix, None, shared);
        }
        let Some(planes) = matrix.exact_scratch(shared.rows)? else { return Self::bind(programs, matrix, None, shared) };
        let rows = matrix.piece(shared.rows);
        let projection = load_projection(shared.device, programs, weights, rows, if f32 { TrellisDType::F32 } else { TrellisDType::Bf16 }, None, None)?;
        let mut buffers = planes.into_iter().map(|(name, at, bytes)| Ok((name, shared.view(at, bytes)?))).collect::<Result<BTreeMap<_, _>>>()?;
        buffers.insert("table", crate::shared::prefix::view(fixed.buffer, v41_routes::table_offset(sms), 8)?);
        let stated = ProjectionLayout::new(&projection.program, rows)?.extents;
        ensure!(buffers.iter().map(|(&name, plane)| (name, plane.bytes)).eq(stated),
            "{stem}: the exact programs' scratch differs from the planned planes");
        Self::bind(programs, matrix, Some((projection, ProjectionScratch { _owners: BTreeMap::new(), buffers, rows })), shared)
    }
    pub fn wo_a(programs: &'a Programs<'a>, weights: &WoAWeights<'_>, shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        ensure!(weights.device_id() == shared.device.id, "wo_a weights and scratch lie on different GPUs");
        if weights.slices[0].codebook.is_fitq() {
            ensure!(
                matches!(shared.inner, CoreScratchInner::Fitq2 { wo_a: Some(_), .. }),
                "FITQ 2.0 wo_a requires a FITQ 2.0 CoreScratch owner with wo_a staging"
            );
            let max_rows = shared.fitq2_projection_rows();
            let rope = shared.device.run(|| shared.device.library.v41_attention_ops())?;
            let mut bank = BTreeMap::new();
            for slice in &weights.slices {
                ensure!(
                    slice.codebook.is_fitq()
                        && slice.shape == [1024, 4096]
                        && slice.side == TrellisSide::Output
                        && slice.payload.buffer.device_id == shared.device.id,
                    "FITQ 2.0 wo_a slice geometry/codebook/device mismatch"
                );
                if !bank.contains_key(&slice.bits) {
                    let proj = load_projection(shared.device, programs, slice, max_rows, TrellisDType::Bf16, shared.a8_bytes("a8"), shared.a8_bytes("a8_decode"))?;
                    bank.insert(slice.bits, proj);
                }
            }
            return Ok(Self {
                inner: CoreMatrixInner::Fitq2 {
                    programs,
                    shape: [1024, 4096],
                    side: TrellisSide::Output,
                    f32: false,
                    is_wo_a: true,
                    rope: Some(rope),
                    bank: RefCell::new(bank),
                },
                shared: Rc::clone(shared),
            });
        }
        Self::bind(programs, weights.matrix()?, None, shared)
    }
    /// Pre-bind any new FITQ 2.0 dense codebook encountered when rebinding a wave across layers
    /// (always called BEFORE graph capture; no-op for EXL3 MUL1).
    pub fn ensure_bound(&self, weights: &CoreWeights<'_>) -> Result<()> {
        let CoreMatrixInner::Fitq2 { programs, shape, side, f32, is_wo_a, bank, .. } = &self.inner else {
            return Ok(());
        };
        ensure!(
            !*is_wo_a
                && weights.codebook.is_fitq()
                && weights.shape == *shape
                && weights.side == *side
                && weights.payload.buffer.device_id == self.shared.device.id,
            "FITQ 2.0 rebound weights differ in geometry, side, codebook, or device"
        );
        if !bank.borrow().contains_key(&weights.bits) {
            let dtype = if *f32 { TrellisDType::F32 } else { TrellisDType::Bf16 };
            let proj = load_projection(self.shared.device, programs, weights, self.shared.fitq2_projection_rows(), dtype, self.shared.a8_bytes("a8"), self.shared.a8_bytes("a8_decode"))?;
            bank.borrow_mut().insert(weights.bits, proj);
        }
        Ok(())
    }
    /// Pre-bind any new FITQ 2.0 dense codebooks across all 8 `wo_a` slices on rebind (no-op for EXL3 MUL1).
    pub fn ensure_wo_a_bound(&self, weights: &WoAWeights<'_>) -> Result<()> {
        let CoreMatrixInner::Fitq2 { programs, shape, is_wo_a, bank, .. } = &self.inner else {
            return Ok(());
        };
        ensure!(*is_wo_a && weights.device_id() == self.shared.device.id, "FITQ 2.0 wo_a rebind mismatch");
        for slice in &weights.slices {
            ensure!(
                slice.codebook.is_fitq()
                    && slice.shape == *shape
                    && slice.side == TrellisSide::Output
                    && slice.payload.buffer.device_id == self.shared.device.id,
                "FITQ 2.0 wo_a rebound slice differs in geometry, side, codebook, or device"
            );
            if !bank.borrow().contains_key(&slice.bits) {
                let proj = load_projection(
                    self.shared.device,
                    programs,
                    slice,
                    self.shared.fitq2_projection_rows(),
                    TrellisDType::Bf16,
                    self.shared.a8_bytes("a8"), self.shared.a8_bytes("a8_decode"),
                )?;
                bank.borrow_mut().insert(slice.bits, proj);
            }
        }
        Ok(())
    }
    fn validate_fused_decode_spec(matrix: Matrix, full: &str, spec: &cuteafd_ffi::programs::ProgramSpec, shared: &CoreScratch<'_>) -> Result<()> {
        let (_, _, _, fused_decode_counters_bytes) = shared.mul1()?;
        let pointers: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
        let need_counters = validate_fused_decode_contract(
            matrix,
            full,
            &spec.geometry,
            spec.capacity_rows,
            &pointers,
            &spec.scalar_kinds,
            None,
            &spec.scratch,
        )?;
        ensure!(fused_decode_counters_bytes >= need_counters,
            "{full}: owner fused-decode counters ({} B) smaller than required {need_counters} B", fused_decode_counters_bytes);
        Ok(())
    }
    fn bind(programs: &'a Programs<'a>, matrix: Matrix, exact: Option<(Projection<'a>, ProjectionScratch<'a>)>,
        shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        let (_, _, sms, _) = shared.mul1()?;
        let fused_name = matrix.uses_fused_decode(shared.rows).then(|| matrix.fused_decode_program()).flatten();
        let planes = matrix.all_launches(shared.rows, sms).fold(BTreeMap::<String, Vec<&'static str>>::new(), |mut planes, launch| {
            planes.entry(launch.program).or_insert_with(|| launch.scratch.iter().map(|plane| plane.0).collect());
            planes
        });
        let bound = shared.device.run(|| planes.into_iter().map(|(name, planes)| {
            let full = format!("{}{name}", cuteafd_ffi::v41_core::PREFIX);
            let spec = programs.spec(&full)?;
            if fused_name.as_deref() == Some(name.as_str()) {
                Self::validate_fused_decode_spec(matrix, &full, spec, shared)?;
            } else {
                let ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
                validate_v41_core_contract(&name, &full, &ptrs, &spec.scalar_kinds, None)?;
            }
            let pointers = spec.pointers.clone();
            for pointer in &pointers {
                ensure!(planes.contains(&pointer.as_str()) || OPERANDS.contains(&pointer.as_str()), "{full}: unknown operand {pointer}");
            }
            Ok((name, programs.bound(&full, &pointers.iter().map(String::as_str).collect::<Vec<_>>())?))
        }).collect::<Result<BTreeMap<_, _>>>())?;
        Ok(Self { inner: CoreMatrixInner::Mul1 { matrix, exact, programs: bound }, shared: Rc::clone(shared) })
    }
    #[cfg(test)]
    fn has_exact(&self) -> bool {
        matches!(&self.inner, CoreMatrixInner::Mul1 { exact: Some(_), .. })
    }
    /// [`CoreScratch::begin`] of the scratch this matrix shares.
    pub fn begin(&self, stream: *mut c_void) { self.shared.begin(stream); }
    pub fn begin_step(&self, stream: *mut c_void, step: Step) { self.shared.begin_step(stream, step); }

    /// `rows` rows of `input` through `weights` into `output`, which an input half of a TP2 split leaves as this rank's
    /// partial sum. Enqueues only, so it can be captured.
    ///
    /// # Safety
    /// All buffers live on the stream's device and stay live through its completion and every captured graph's replay.
    /// `output` aliases neither `input` nor the scratch.
    pub unsafe fn launch(&self, rows: usize, input: CuteafdDeviceBuffer, weights: &CoreWeights<'_>,
        output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        match &self.inner {
            CoreMatrixInner::Fitq2 { shape, side, f32, is_wo_a, bank, .. } => {
                ensure!(!*is_wo_a, "FITQ 2.0 wo_a runs through launch_wo_a");
                ensure!(
                    weights.codebook.is_fitq()
                        && weights.shape == *shape
                        && weights.side == *side
                        && weights.payload.buffer.device_id == self.shared.device.id,
                    "FITQ 2.0 weights do not match bound CoreMatrix geometry/side/device"
                );
                let step = self.check(rows, input, output, stream)?;
                let CoreScratchInner::Fitq2 { scratch, .. } = &self.shared.inner else {
                    anyhow::bail!("FITQ 2.0 CoreMatrix missing FITQ 2.0 CoreScratch");
                };
                let bank = bank.borrow();
                let projection = bank.get(&weights.bits).with_context(|| {
                    format!(
                        "FITQ 2.0 dense projection width {} not pre-bound before launch (call ensure_bound on rebind)",
                        weights.bits
                    )
                })?;
                if step == Step::Decode {
                    let out_width = if *f32 { 4 } else { 2 };
                    return pieces(
                        rows,
                        v41_routes::DECODE_ROWS,
                        [(input, shape[1] * 2), (output, shape[0] * out_width)],
                        |count, [input, output]| {
                            if projection.has_a8_decode() {
                                if *side == TrellisSide::Input {
                                    // TP2 sums BF16 partials after the rank-local H128 egress.
                                    let sum = scratch.buffers["accumulator"];
                                    projection.program.preflight_output_live(count, sum, weights.svh.buffer, output, None)?;
                                    projection.core_a8_decode_into(count, input, weights, scratch, sum, stream)?;
                                    projection.program.output(count, sum, weights.svh.buffer, output, stream)?;
                                    Ok(())
                                } else {
                                    projection.local_a8_decode(count, input, weights, scratch, output, stream)
                                }
                            } else if *side == TrellisSide::Input {
                                projection.local_partial(count, input, weights, scratch, output, stream)
                            } else {
                                projection.local(count, input, weights, scratch, output, stream)
                            }
                        },
                    );
                }
                if projection.has_a8() {
                    if *side == TrellisSide::Input {
                        // As in decode, TP2 exchanges BF16 partials after rank-local egress.
                        let sum = scratch.buffers["accumulator"];
                        projection.program.preflight_output_live(rows, sum, weights.svh.buffer, output, None)?;
                        projection.core_a8_into(rows, input, weights, scratch, sum, stream)?;
                        projection.program.output(rows, sum, weights.svh.buffer, output, stream)?;
                        Ok(())
                    } else {
                        projection.local_a8(rows, input, weights, scratch, output, stream)
                    }
                } else if *side == TrellisSide::Input {
                    projection.local_partial(rows, input, weights, scratch, output, stream)
                } else {
                    projection.local_prefill(rows, input, weights, scratch, output, stream)
                }
            }
            CoreMatrixInner::Mul1 { matrix: this, exact, .. } => {
                let Matrix::Dense { k, n, side, f32, .. } = *this else { anyhow::bail!("wo_a runs through launch_wo_a") };
                ensure!(matrix(if f32 { "head" } else { "" }, weights)? == *this, "EXL3 weights are not a {this:?}");
                let step = self.check(rows, input, output, stream)?;
                let planes = [weights.payload.buffer, weights.suh.buffer, weights.svh.buffer];
                let (_, _, sms, _) = self.shared.mul1()?;
                if step == Step::Decode {
                    return pieces(rows, this.piece(self.shared.rows), [(input, k * 2), (output, n * if f32 { 4 } else { 2 })], |rows, [input, output]| {
                        let Some((projection, scratch)) = exact.as_ref() else {
                            let launch = this.fused_decode_launch(rows, sms)
                                .with_context(|| format!("{this:?}: no fused decode of {rows} rows"))?;
                            return unsafe { self.run_launches(&[launch], &Operands { input, output, frequencies: None, weights: planes, slices: None }, stream) };
                        };
                        if side == 2 { projection.local_partial(rows, input, weights, scratch, output, stream) }
                        else { projection.local(rows, input, weights, scratch, output, stream) }
                    });
                }
                unsafe { self.run(step, rows, &Operands { input, output, frequencies: None, weights: planes, slices: None }, stream) }
            }
        }
    }
    /// The inverse RoPE of `input` (`[rows, 32768]`), then the eight slices, concatenated into `output` (`[rows, 8192]`).
    /// `input` stays as it is, so a replay over it repeats the result.
    ///
    /// # Safety
    /// As [`Self::launch`].
    pub unsafe fn launch_wo_a(&self, rows: usize, input: CuteafdDeviceBuffer, frequencies: CuteafdDeviceBuffer,
        weights: &WoAWeights<'_>, output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        match &self.inner {
            CoreMatrixInner::Fitq2 { shape, is_wo_a, rope, bank, .. } => {
                ensure!(*is_wo_a, "FITQ 2.0 launch_wo_a called on non-wo_a CoreMatrix");
                ensure!(weights.device_id() == self.shared.device.id, "FITQ 2.0 wo_a device mismatch");
                let step = self.check(rows, input, output, stream)?;
                ensure!(frequencies.bytes >= rows * 256, "wo_a frequencies of {} bytes for {rows} rows", frequencies.bytes);
                let CoreScratchInner::Fitq2 { scratch, wo_a: Some([inv_rope, slice_in, slice_out]) } = &self.shared.inner else {
                    anyhow::bail!("FITQ 2.0 launch_wo_a missing wo_a staging buffers");
                };
                let rope = rope.as_ref().context("missing V4.1 attention RoPE ops for FITQ 2.0 wo_a")?;
                let bank = bank.borrow();
                for (g, slice) in weights.slices.iter().enumerate() {
                    ensure!(
                        slice.codebook.is_fitq()
                            && slice.shape == *shape
                            && slice.side == TrellisSide::Output
                            && slice.payload.buffer.device_id == self.shared.device.id,
                        "FITQ 2.0 wo_a slice {g} geometry/codebook/device mismatch"
                    );
                    ensure!(
                        bank.contains_key(&slice.bits),
                        "FITQ 2.0 wo_a slice {g} width {} not pre-bound before launch (call ensure_wo_a_bound on rebind)",
                        slice.bits
                    );
                }
                let run_chunk = |count: usize, [input, frequencies, output]: [CuteafdDeviceBuffer; 3]| -> Result<()> {
                    let inv = crate::shared::prefix::view(inv_rope.buffer, 0, count * 65536)?;
                    let sin = crate::shared::prefix::view(slice_in.buffer, 0, count * 8192)?;
                    let sout = crate::shared::prefix::view(slice_out.buffer, 0, count * 2048)?;
                    // SAFETY: all scratch and caller buffers are live, disjoint, and sized for `count` rows on `stream`.
                    unsafe {
                        rope.rope(input, frequencies, inv, u32::try_from(count)?, 64, true, stream)?;
                    }
                    for (g, slice) in weights.slices.iter().enumerate() {
                        let proj = &bank[&slice.bits];
                        let src_g = crate::shared::prefix::view(inv, g * 8192, inv.bytes - g * 8192)?;
                        // SAFETY: disjoint pitched copy of slice `g`'s `[count, 4096]` BF16 inputs on `stream`.
                        unsafe {
                            self.shared.device.library.copy_device_rows_async(
                                sin, src_g, 8192, count, 8192, 65536, stream,
                            )?;
                        }
                        if step == Step::Decode && proj.has_a8_decode() {
                            proj.local_a8_decode(count, sin, slice, scratch, sout, stream)?;
                        } else if step == Step::Decode {
                            proj.local(count, sin, slice, scratch, sout, stream)?;
                        } else if proj.has_a8() {
                            proj.local_a8(count, sin, slice, scratch, sout, stream)?;
                        } else {
                            proj.local_prefill(count, sin, slice, scratch, sout, stream)?;
                        }
                        let dst_g = crate::shared::prefix::view(output, g * 2048, output.bytes - g * 2048)?;
                        // SAFETY: disjoint pitched copy of slice `g`'s `[count, 1024]` BF16 outputs into `output`.
                        unsafe {
                            self.shared.device.library.copy_device_rows_async(
                                dst_g, sout, 2048, count, 16384, 2048, stream,
                            )?;
                        }
                    }
                    Ok(())
                };
                if step == Step::Prefill {
                    return run_chunk(rows, [input, frequencies, output]);
                }
                pieces(rows, v41_routes::DECODE_ROWS, [(input, 65536), (frequencies, 256), (output, 16384)], run_chunk)
            }
            CoreMatrixInner::Mul1 { matrix: this, .. } => {
                ensure!(weights.matrix()? == *this, "EXL3 weights are not a {this:?}");
                let step = self.check(rows, input, output, stream)?;
                ensure!(frequencies.bytes >= rows * 256, "wo_a frequencies of {} bytes for {rows} rows", frequencies.bytes);
                let tables_alloc = weights.tables().context("MUL1 wo_a missing address tables")?;
                let table = |plane: usize| crate::shared::prefix::view(tables_alloc.buffer, plane * WO_A_SLICES * 8, WO_A_SLICES * 8);
                let tables = [table(0)?, table(1)?, table(2)?];
                let slices = weights.slices.each_ref().map(|slice| slice.payload.buffer);
                let launch = |rows, [input, frequencies, output]: [CuteafdDeviceBuffer; 3]| unsafe {
                    self.run(step, rows, &Operands { input, output, frequencies: Some(frequencies), weights: tables, slices: Some(slices) }, stream)
                };
                if step == Step::Prefill { return launch(rows, [input, frequencies, output]); }
                pieces(rows, this.piece(self.shared.rows), [(input, 65536), (frequencies, 256), (output, 16384)], launch)
            }
        }
    }
    /// [`CoreScratch::step`], and that the rows fit their planes.
    fn check(&self, rows: usize, input: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<Step> {
        let step = self.shared.step(rows, stream)?;
        let [k, n, width] = match &self.inner {
            CoreMatrixInner::Mul1 { matrix: Matrix::WoA { .. }, .. }
            | CoreMatrixInner::Fitq2 { is_wo_a: true, .. } => {
                [v41_routes::SLICE[1] * WO_A_SLICES, v41_routes::SLICE[0] * WO_A_SLICES, 2]
            }
            CoreMatrixInner::Mul1 { matrix: Matrix::Dense { k, n, f32, .. }, .. } => {
                [*k, *n, if *f32 { 4 } else { 2 }]
            }
            CoreMatrixInner::Fitq2 { shape, f32, is_wo_a: false, .. } => {
                [shape[1], shape[0], if *f32 { 4 } else { 2 }]
            }
        };
        ensure!(input.bytes >= rows * k * 2 && output.bytes >= rows * n * width && [input, output].iter()
            .all(|plane| plane.device_id == self.shared.device.id), "dense trellis input or output too small for {rows} rows, or on another GPU");
        Ok(step)
    }
    unsafe fn run(&self, step: Step, rows: usize, operands: &Operands, stream: *mut c_void) -> Result<()> {
        let CoreMatrixInner::Mul1 { matrix: this, .. } = &self.inner else {
            anyhow::bail!("MUL1 run called on FITQ 2.0 CoreMatrix");
        };
        let (_, _, sms, _) = self.shared.mul1()?;
        let launches = match step {
            Step::Decode => this.launches(rows, sms),
            Step::Prefill => this.prefill_launches(rows, sms, self.shared.rows.prefill_precision),
        };
        unsafe { self.run_launches(&launches, operands, stream) }
    }
    unsafe fn run_launches(&self, launches: &[v41_routes::Launch], operands: &Operands, stream: *mut c_void) -> Result<()> {
        let CoreMatrixInner::Mul1 { matrix: this, programs, .. } = &self.inner else {
            anyhow::bail!("MUL1 run_launches called on FITQ 2.0 CoreMatrix");
        };
        let (scratch, fixed, _, fused_decode_counters_bytes) = self.shared.mul1()?;
        for launch in launches {
            let program = programs.get(&launch.program).with_context(|| format!("{} is not bound", launch.program))?;
            let pointers = program.spec().pointers.iter().map(|name| {
                if let Some(&(_, at, bytes)) = launch.scratch.iter().find(|plane| plane.0 == name.as_str()) {
                    ensure!(at + bytes <= scratch.buffer.bytes, "{}: {name} ends outside the scratch", launch.program);
                    return Ok(scratch.buffer.ptr.wrapping_byte_add(at));
                }
                Ok(match (name.as_str(), launch.slice) {
                    ("x", _) => operands.input,
                    ("output", _) => operands.output,
                    ("counter", _) => fixed.buffer,
                    ("counters", _) => {
                        let need = this.fused_decode_counter_bytes(self.shared.rows);
                        ensure!(need > 0 && fused_decode_counters_bytes >= need,
                            "{}: fused-decode counters ({} B) smaller than required {need} B",
                            launch.program, fused_decode_counters_bytes);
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
mod card_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
    use serde_json::json;

    /// The package entries of V4.1's own programs for `matrices`. What the kernels do not export is missing here too.
    pub(crate) fn entries(matrices: &[Matrix], rows: Rows, sms: usize) -> Vec<serde_json::Value> {
        let programs = matrices.iter().flat_map(|matrix| matrix.programs(rows, sms)).collect::<BTreeSet<_>>();
        let fused = matrices.iter().filter(|_| rows.decode > 0)
            .filter_map(|&matrix| Some((matrix.fused_decode_launch(v41_routes::FUSED_DECODE_ROWS, sms)?.program, matrix))).collect::<BTreeMap<_, _>>();
        core_abi().iter().filter(|(name, _)| programs.contains(*name)).map(|(name, abi)| {
            json!({"name": format!("dense_trellis_k6_{name}"),
                "pointers": abi.pointers.iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
                "scalars": abi.scalars.iter().map(|name| json!({"name": name, "type": "int32"})).collect::<Vec<_>>()})
        }).chain(fused.into_iter().map(|(name, matrix)| {
            let Matrix::Dense { k, n, bits, side, f32 } = matrix else { unreachable!("wo_a has no fused decode program") };
            let policy = v41_routes::fused_decode_policy(k, n, bits, side, f32).expect("fused-decode policy");
            let cap = v41_routes::FUSED_DECODE_ROWS;
            let pointers = FUSED_DECODE_POINTERS.map(|name| json!({"name": name}));
            let scalars = FUSED_DECODE_SCALARS.map(|name| json!({"name": name, "type": "int32"}));
            json!({
                "name": format!("dense_trellis_k6_{name}"),
                "capacity_rows": cap,
                "pointers": pointers,
                "scalars": scalars,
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
            })
        })).collect()
    }

    /// Every launch of every matrix V4.1 stores finds each operand of its program, and passes as many scalars as it takes.
    #[test]
    fn every_launch_names_the_operands_the_kernels_declare() {
        let dense = |k, n, bits, side| Matrix::Dense { k, n, bits, side, f32: false };
        let matrices = [Matrix::WoA { bits: 5 }, dense(1280, 4096, 6, 1), dense(5120, 1280, 5, 1), dense(5120, 512, 5, 1),
            dense(1280, 32768, 5, 1), dense(8192, 5120, 5, 1), dense(5120, 2304, 5, 1), dense(5120, 1152, 5, 1), dense(2304, 5120, 5, 1),
            dense(1152, 5120, 5, 2), dense(15360, 5120, 4, 1), dense(15360, 5120, 3, 1), dense(5120, 512, 4, 1), dense(5120, 512, 3, 1)];
        let (abi, both) = (core_abi(), Rows { prefill: 4096, ..Rows::of(128, Step::Decode, DecodePrograms::Exact) });
        let drafts = [3, 4].map(|bits| (Matrix::WoA { bits }, Rows { prefill: 0, ..Rows::of(128, Step::Decode, DecodePrograms::Exact) }));
        let mut seen = BTreeSet::new();
        for (matrix, rows) in matrices.into_iter().flat_map(|m| [(m, both), (m, both.with_prefill_precision(v41_routes::Precision::A8))]).chain(drafts) {
            for launch in [170, 188].into_iter().flat_map(|sms| matrix.all_launches(rows, sms)) {
                let program = abi.get(&launch.program).unwrap_or_else(|| panic!("{} is not exported", launch.program));
                let pointers: Vec<&str> = program.pointers.iter().map(String::as_str).collect();
                assert_eq!(launch.scalars.len(), program.scalars.len(), "{}", launch.program);
                for pointer in pointers.iter().filter(|pointer| !OPERANDS.contains(pointer)) {
                    assert!(launch.scratch.iter().any(|plane| plane.0 == *pointer), "{}: nothing to pass as {pointer}", launch.program);
                }
                for plane in &launch.scratch { assert!(pointers.contains(&plane.0), "{} takes no {}", launch.program, plane.0); }
                seen.insert(launch.program);
            }
        }
        // V4.1 runs every program of its own (wo_a) and a subset of the generic MUL1 prefill ones; the shared owner's
        // test (`shared::dense_trellis::mul1_prefill`) runs every generic one.
        assert!(seen.iter().all(|program| abi.contains_key(program)), "{seen:?}");
        assert!(abi.keys().filter(|name| name.contains("wo_a")).all(|name| seen.contains(name)), "{seen:?}");
        // Verify fused-decode launches across 1..=FUSED_DECODE_ROWS match FUSED_DECODE_POINTERS and FUSED_DECODE_SCALARS.
        for matrix in matrices.into_iter().filter(|m| m.fused_decode_policy().is_some()) {
            for rows in [1, 64, 65, v41_routes::FUSED_DECODE_ROWS] {
                let launch = matrix.fused_decode_launch(rows, 188).expect("fused decode launch");
                assert_eq!(launch.scalars.len(), FUSED_DECODE_SCALARS.len(), "{}", launch.program);
                for pointer in FUSED_DECODE_POINTERS.iter().filter(|pointer| !OPERANDS.contains(pointer)) {
                    assert!(launch.scratch.iter().any(|plane| plane.0 == *pointer), "{}: nothing to pass as {pointer}", launch.program);
                }
                for plane in &launch.scratch {
                    assert!(FUSED_DECODE_POINTERS.contains(&plane.0), "{} takes no {}", launch.program, plane.0);
                }
            }
        }
    }

    fn weights<'a>(device: Device<'a>, [n, k]: [usize; 2], bits: usize) -> Result<CoreWeights<'a>> {
        weights_with_side(device, [n, k], bits, TrellisSide::Output)
    }

    fn weights_with_side<'a>(device: Device<'a>, [n, k]: [usize; 2], bits: usize, side: TrellisSide) -> Result<CoreWeights<'a>> {
        let plane = |bytes| Allocation::new(device, bytes, crate::shared::memory::TEST);
        Ok(CoreWeights { payload: plane(n * k * bits / 8)?, suh: plane(k * 2)?, svh: plane(n * 2)?, shape: [n, k],
            side, bits, codebook: Exl3Codebook::Mul1 })
    }

    /// One scratch for two matrices is only safe on one stream: a matrix that moves to a stream of its own must fail here.
    #[test]
    fn matrices_of_one_owner_run_on_the_stream_their_step_began_on() -> Result<()> {
        check_wo_a_steps(v41_routes::Precision::A16)?;
        check_wo_a_steps(v41_routes::Precision::A8)
    }

    fn check_wo_a_steps(precision: v41_routes::Precision) -> Result<()> {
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
        let both = Rows { prefill: rows, ..Rows::lane(rows, Step::Decode) }.with_prefill_precision(precision);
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
            assert!(format!("{:#}", launch(&first, rows, step).unwrap_err()).contains("no step begun"), "an owner of both names its steps");
            first.begin_step(streams[step], Step::Prefill);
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
            first.begin_step(streams[0], if decode { Step::Decode } else { Step::Prefill });
            launch(&first, rows, 0)?;
            let wanted = if !decode { matrix.prefill_launches(rows, sms, precision).into_iter().map(|launch| (0, launch)).collect::<Vec<_>>() }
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
                        "payload_ptrs" => wo_a.tables().unwrap().buffer.ptr as usize, "suh_ptrs" => wo_a.tables().unwrap().buffer.ptr as usize + 64,
                        "svh_ptrs" => wo_a.tables().unwrap().buffer.ptr as usize + 128,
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

    /// Build a manifest covering both the retained exact 3-program chain and V4.1's own fused-decode and prefill programs.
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

    /// Fused-decode dispatch across 1..=128 single-launch decode and 129..=256 bounded `<=128`-row pieces:
    /// - `decode_rows <= 128`: binds fused decode (K=3/4/5/6, side=1/2, bf16/f32, both exact widths and bucketed
    ///   widths up to 128), places `x_rot` + 64 KiB-aligned `partial` in `shared.scratch`, and allocates `counters`
    ///   in a separate, non-aliased, zero-initialized region of `shared.fixed`.
    /// - Mixed `{decode: 128, prefill: 2048}`: [`Step::Decode`] runs fused decode, [`Step::Prefill`] prefill programs.
    /// - Wide servers (`129`, `255`, `256`): bind fused decode with cap-128 scratch/counters, launch short replays
    ///   (`rows <= 128`) as 1 fused launch, and split `129`, `255`, `256` into 2 bounded fused pieces
    ///   (`128 + 1`, `128 + 127`, `128 + 128`) with exact input/output row-stride offsets and non-aliased counters.
    /// - Explicit `DecodePrograms::Exact` stays functional with `0 B` fused counters while the 28 exact exports remain.
    #[test]
    fn fused_decode_dispatches_up_to_128_and_splits_129_255_256_into_bounded_pieces() -> Result<()> {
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
        let (manifest, all_entries) = dense_manifest(&matrices, Rows { prefill: 2048, ..Rows::lane(256, Step::Decode) }, sms);
        fixture.register_programs(&library, &all_entries)?;
        let home = tempfile::tempdir()?;
        let path = home.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let stream = library.cuda_stream_create()?;

        // 1. decode <= 128 (and mixed decode=128 / prefill=2048): fused decode active for decode, separate zero_on_create counters.
        for (&(stem, k, n, bits, side, f32), &matrix) in cases.iter().zip(&matrices) {
            let w = weights_with_side(device, [n, k], bits, side)?;
            let mixed = Rows { prefill: if f32 { 0 } else { 2048 }, ..Rows::lane(128, Step::Decode) };
            let shared = CoreScratch::new(&library, &[matrix], mixed, crate::shared::memory::TEST)?;
            let cm = CoreMatrix::new(&programs, if f32 { "head" } else { stem }, &w, &shared)?;
            assert!(!cm.has_exact(), "{stem}: decode <= 128 must bind fused decode instead of exact");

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
            let input = Allocation::new(device, 128 * k * 2, crate::shared::memory::TEST)?;
            let output = Allocation::new(device, 128 * n * out_elem, crate::shared::memory::TEST)?;
            let expected_prog = format!("dense_trellis_k6_{}", matrix.fused_decode_program().unwrap());
            // Exercise both unbucketed exact widths and bucketed graph widths across 1..=128.
            for rows in [1, 2, 4, 7, 8, 16, 32, 40, 48, 64, 65, 96, 127, 128] {
                fixture.record_program_launches(&library)?;
                cm.begin_step(stream, Step::Decode);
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
                cm.begin_step(stream, Step::Prefill);
                unsafe { cm.launch(256, pre_in.buffer, &w, pre_out.buffer, stream)?; }
                let launches = fixture.program_launches(&library)?;
                assert!(!launches.is_empty());
                for launch in &launches {
                    let name = all_entries[launch.index as usize]["name"].as_str().unwrap();
                    assert!(!name.contains("v41_mul1_decode"), "{stem}: prefill must never launch fused decode ({name})");
                }
            }
        }

        // 2. Wide decode servers (129, 255, 256): bounded <=128-row fused pieces with cap-128 scratch/counters,
        //    single-launch short replays (rows <= 128), and exact row-offset splitting on partial final pieces.
        for (&(stem, k, n, bits, side, f32), &matrix) in cases.iter().zip(&matrices) {
            let w = weights_with_side(device, [n, k], bits, side)?;
            let out_elem = if f32 { 4 } else { 2 };
            let cap128_planned = v41_routes::owner_bytes(&[matrix], Rows::lane(128, Step::Decode), sms)?;
            let expected_prog = format!("dense_trellis_k6_{}", matrix.fused_decode_program().unwrap());
            for server_cap in [129usize, 255, 256] {
                let wide_rows = Rows::lane(server_cap, Step::Decode);
                assert_eq!(v41_routes::owner_bytes(&[matrix], wide_rows, sms)?, cap128_planned, "{stem} cap={server_cap}");
                let shared = CoreScratch::new(&library, &[matrix], wide_rows, crate::shared::memory::TEST)?;
                let cm = CoreMatrix::new(&programs, if f32 { "head" } else { stem }, &w, &shared)?;
                assert!(!cm.has_exact(), "{stem} cap={server_cap}: wide decode must bind fused decode");
                let cnt_addr = shared.fused_decode_counters()?.ptr as usize;
                let scratch_lo = shared.scratch().ptr as usize;
                let input = Allocation::new(device, server_cap * k * 2, crate::shared::memory::TEST)?;
                let output = Allocation::new(device, server_cap * n * out_elem, crate::shared::memory::TEST)?;

                // Test short replays (rows <= 128) plus wide steps up to server_cap (129, 255, 256).
                let test_rows: Vec<usize> = [1, 7, 64, 65, 128, 129, 255, 256]
                    .into_iter()
                    .filter(|&r| r <= server_cap)
                    .collect();
                for rows in test_rows {
                    fixture.record_program_launches(&library)?;
                    cm.begin_step(stream, Step::Decode);
                    unsafe { cm.launch(rows, input.buffer, &w, output.buffer, stream)?; }
                    let launches = fixture.program_launches(&library)?;
                    let expected_pieces: Vec<(usize, usize)> = if rows <= 128 {
                        vec![(0, rows)]
                    } else {
                        vec![(0, 128), (128, rows - 128)]
                    };
                    assert_eq!(launches.len(), expected_pieces.len(), "{stem} cap={server_cap} rows={rows}");
                    for (launch, (first, count)) in launches.iter().zip(expected_pieces) {
                        let entry = &all_entries[launch.index as usize];
                        assert_eq!(entry["name"], expected_prog, "{stem} cap={server_cap} rows={rows}");
                        assert_eq!(launch.scalars, vec![count as u64, (4 * sms) as u64], "{stem} cap={server_cap} rows={rows} first={first}");
                        let wanted = matrix.fused_decode_launch(count, sms).unwrap();
                        for (ptr_meta, &addr) in entry["pointers"].as_array().unwrap().iter().zip(&launch.ptrs) {
                            let expected_addr = match ptr_meta["name"].as_str().unwrap() {
                                "x" => input.buffer.ptr as usize + first * k * 2,
                                "suh" => w.suh.buffer.ptr as usize,
                                "payload" => w.payload.buffer.ptr as usize,
                                "svh" => w.svh.buffer.ptr as usize,
                                "output" => output.buffer.ptr as usize + first * n * out_elem,
                                "counters" => cnt_addr,
                                plane => {
                                    let &(_, off, _) = wanted.scratch.iter().find(|s| s.0 == plane).unwrap();
                                    scratch_lo + off
                                }
                            };
                            assert_eq!(addr, expected_addr, "{stem} cap={server_cap} rows={rows} first={first} ptr {}", ptr_meta["name"]);
                        }
                    }
                }
            }
        }

        // 3. Explicit `DecodePrograms::Exact` still binds the retained 3-program exact chain with ZERO fused counters.
        let exact_matrix = Matrix::Dense { k: 5120, n: 1280, bits: 5, side: 1, f32: false };
        let exact_rows = Rows::of(128, Step::Decode, DecodePrograms::Exact);
        let exact_shared = CoreScratch::new(&library, &[exact_matrix], exact_rows, crate::shared::memory::TEST)?;
        assert_eq!(exact_shared.fixed().bytes, v41_routes::table_offset(sms) + 8,
            "explicit Exact decode must allocate ZERO fused-decode counters");
        assert!(exact_shared.fused_decode_counters().is_err());
        let w = weights_with_side(device, [1280, 5120], 5, TrellisSide::Output)?;
        let cm = CoreMatrix::new(&programs, "backbone_k5_s1", &w, &exact_shared)?;
        assert!(cm.has_exact(), "explicit Exact decode must bind exact 3-program chain");
        let input = Allocation::new(device, 128 * 5120 * 2, crate::shared::memory::TEST)?;
        let output = Allocation::new(device, 128 * 1280 * 2, crate::shared::memory::TEST)?;
        for rows in [1, 64, 65, 128] {
            fixture.record_program_launches(&library)?;
            cm.begin_step(stream, Step::Decode);
            unsafe { cm.launch(rows, input.buffer, &w, output.buffer, stream)?; }
            let launches = fixture.program_launches(&library)?;
            assert_eq!(launches.len(), 3, "explicit Exact rows={rows} must run exact 3-program chain");
            for launch in &launches {
                let name = all_entries[launch.index as usize]["name"].as_str().unwrap();
                assert!(!name.contains("v41_mul1_decode") && !name.contains("v41_prefill"),
                    "explicit Exact rows={rows} must never launch fused decode or prefill, got {name}");
            }
        }
        unsafe { library.cuda_stream_destroy(stream)?; }
        Ok(())
    }

    /// Real V4.1 owner matrix groups exercised through CoreScratch + CoreMatrix at decode capacities
    /// `8, 64, 65, 128, 129, 255, and 256`: all capacities run fused decode with exact planner == runtime
    /// scratch/counters; capacities `<= 128` run 1 fused launch and `129/255/256` run 2 bounded `<=128`-row
    /// fused pieces (`128 + 1`, `128 + 127`, `128 + 128`) plus 1-piece short replays.
    #[test]
    fn real_v41_owners_run_fused_decode_across_8_to_256_in_bounded_128_row_pieces() -> Result<()> {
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
        let (manifest, all_entries) = dense_manifest(&all_matrices, Rows::lane(256, Step::Decode), sms);
        fixture.register_programs(&library, &all_entries)?;
        let home = tempfile::tempdir()?;
        let path = home.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let stream = library.cuda_stream_create()?;

        for cap in [8usize, 64, 65, 128, 129, 255, 256] {
            let rows = Rows::lane(cap, Step::Decode);
            let expected_pieces = if cap <= v41_routes::FUSED_DECODE_ROWS { 1 } else { 2 };
            for &(owner_name, mats) in owners {
                let shared = CoreScratch::new(&library, mats, rows, crate::shared::memory::TEST)?;
                let planned = v41_routes::owner_bytes(mats, rows, sms)?;
                assert_eq!(CoreScratch::device_bytes(&library, mats, rows)?, planned[0] + planned[1]);
                assert_eq!(shared.fixed().bytes, planned[1], "{owner_name} cap={cap}");
                let expected_cnt = v41_routes::fused_decode_counter_bytes(mats, rows);
                assert_eq!(shared.fused_decode_counters()?.bytes, expected_cnt, "{owner_name} cap={cap}");
                if cap > v41_routes::FUSED_DECODE_ROWS {
                    assert_eq!(planned, v41_routes::owner_bytes(mats, Rows::lane(128, Step::Decode), sms)?,
                        "{owner_name} cap={cap} must match cap=128 planner bytes");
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
                        cm.begin_step(stream, Step::Decode);
                        unsafe { cm.launch_wo_a(cap, inp.buffer, freq.buffer, &wo_a, out.buffer, stream)?; }
                        let launches = fixture.program_launches(&library)?;
                        let expected_wo_a: Vec<(usize, usize)> = if cap <= v41_routes::DECODE_ROWS {
                            vec![(0, cap)]
                        } else {
                            vec![(0, v41_routes::DECODE_ROWS), (v41_routes::DECODE_ROWS, cap - v41_routes::DECODE_ROWS)]
                        };
                        assert_eq!(launches.len(), expected_wo_a.len(), "wo_a cap={cap}");
                        for (launch, (first, count)) in launches.iter().zip(expected_wo_a) {
                            let entry = &all_entries[launch.index as usize];
                            assert_eq!(entry["name"], "dense_trellis_k6_v41_wo_a_decode_k5_s8");
                            assert_eq!(launch.scalars[0], count as u64, "wo_a cap={cap} first={first}");
                            let manifest_ptrs = entry["pointers"].as_array().unwrap();
                            assert_eq!(launch.ptrs.len(), manifest_ptrs.len(), "wo_a cap={cap} first={first} ptr count");
                            let (mut seen_x, mut seen_freq, mut seen_out) = (false, false, false);
                            for (ptr_meta, &addr) in manifest_ptrs.iter().zip(&launch.ptrs) {
                                match ptr_meta["name"].as_str().unwrap() {
                                    "x" => {
                                        assert_eq!(addr, inp.buffer.ptr as usize + first * 65536, "wo_a cap={cap} first={first} x");
                                        seen_x = true;
                                    }
                                    "frequencies" => {
                                        assert_eq!(addr, freq.buffer.ptr as usize + first * 256, "wo_a cap={cap} first={first} frequencies");
                                        seen_freq = true;
                                    }
                                    "output" => {
                                        assert_eq!(addr, out.buffer.ptr as usize + first * 16384, "wo_a cap={cap} first={first} output");
                                        seen_out = true;
                                    }
                                    _ => {}
                                }
                            }
                            assert!(seen_x && seen_freq && seen_out, "wo_a cap={cap} first={first} missing required pointer");
                        }
                        continue;
                    };
                    let trellis_side = if side == 2 { TrellisSide::Input } else { TrellisSide::Output };
                    let w = weights_with_side(device, [n, k], bits, trellis_side)?;
                    let cm = CoreMatrix::new(&programs, if f32 { "head" } else { owner_name }, &w, &shared)?;
                    assert!(!cm.has_exact(), "{owner_name} {m:?} cap={cap}");
                    let inp = Allocation::new(device, cap * k * 2, crate::shared::memory::TEST)?;
                    let out = Allocation::new(device, cap * n * if f32 { 4 } else { 2 }, crate::shared::memory::TEST)?;
                    let expected_name = format!("dense_trellis_k6_{}", m.fused_decode_program().unwrap());
                    // Full-cap launch: 1 piece for <=128, 2 pieces (128 + remainder) for 129/255/256.
                    fixture.record_program_launches(&library)?;
                    cm.begin_step(stream, Step::Decode);
                    unsafe { cm.launch(cap, inp.buffer, &w, out.buffer, stream)?; }
                    let launches = fixture.program_launches(&library)?;
                    assert_eq!(launches.len(), expected_pieces, "{owner_name} {m:?} cap={cap}");
                    let launched_rows: Vec<u64> = launches.iter().map(|l| l.scalars[0]).collect();
                    let expected_rows: Vec<u64> = if cap <= 128 { vec![cap as u64] } else { vec![128, (cap - 128) as u64] };
                    assert_eq!(launched_rows, expected_rows, "{owner_name} {m:?} cap={cap}");
                    for launch in &launches {
                        assert_eq!(all_entries[launch.index as usize]["name"], expected_name);
                    }
                    // Short replay on wide servers runs as a single <=128-row fused launch.
                    if cap > v41_routes::FUSED_DECODE_ROWS {
                        for short in [1usize, 64, 128] {
                            fixture.record_program_launches(&library)?;
                            cm.begin_step(stream, Step::Decode);
                            unsafe { cm.launch(short, inp.buffer, &w, out.buffer, stream)?; }
                            let short_launches = fixture.program_launches(&library)?;
                            assert_eq!(short_launches.len(), 1, "{owner_name} cap={cap} short={short}");
                            assert_eq!(short_launches[0].scalars[0], short as u64);
                            assert_eq!(all_entries[short_launches[0].index as usize]["name"], expected_name);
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
        let rows = Rows::lane(128, Step::Decode);
        let mutations: &[(&str, &str, fn(&mut serde_json::Value))] = &[
            ("bad_abi", "abi_version", |e| { e["geometry"]["abi_version"] = json!(15); }),
            ("bad_capacity_rows", "capacity_rows=128", |e| { e["capacity_rows"] = json!(64); }),
            ("bad_cap", "exact_row_cap", |e| { e["geometry"]["exact_row_cap"] = json!(64); }),
            ("bad_splits", "splits=", |e| { e["geometry"]["splits"] = json!(20); }),
            ("missing_splits", "splits=", |e| { e["geometry"].as_object_mut().unwrap().remove("splits"); }),
            ("bad_k_granularity", "k_granularity=", |e| { e["geometry"]["k_granularity"] = json!(128); }),
            ("missing_k_granularity", "k_granularity=", |e| { e["geometry"].as_object_mut().unwrap().remove("k_granularity"); }),
            ("bad_pre_rot_thresh", "pre_rot_thresh=", |e| { e["geometry"]["pre_rot_thresh"] = json!(8); }),
            ("missing_pre_rot_thresh", "pre_rot_thresh=", |e| { e["geometry"].as_object_mut().unwrap().remove("pre_rot_thresh"); }),
            ("bad_mma_mode", "mma_mode=", |e| { e["geometry"]["mma_mode"] = json!("bf16_f32"); }),
            ("missing_mma_mode", "mma_mode=", |e| { e["geometry"].as_object_mut().unwrap().remove("mma_mode"); }),
            ("bad_xrot_dtype", "x_rot_dtype=", |e| { e["geometry"]["x_rot_dtype"] = json!("bfloat16"); }),
            ("not_zero_on_create", "counters_zero_on_create=", |e| { e["geometry"]["counters_zero_on_create"] = json!(false); }),
            ("missing_counters_ptr", "pointer counters", |e| {
                e["pointers"].as_array_mut().unwrap().retain(|p| p["name"] != "counters");
            }),
            ("bad_counters_bytes", "manifest counters", |e| { e["scratch_bytes_at_capacity"]["counters"] = json!(1024); }),
            ("bad_xrot_bytes", "manifest x_rot", |e| { e["scratch_bytes_at_capacity"]["x_rot"] = json!(64); }),
            ("bad_partial_bytes", "manifest partial", |e| { e["scratch_bytes_at_capacity"]["partial"] = json!(64); }),
        ];
        for &(case, field, mutate) in mutations {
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
            assert!(["v41_mul1_decode", field].iter().all(|part| err.to_string().contains(part)), "{case}: {err:#}");
        }
        Ok(())
    }

    #[test]
    fn manifest_and_loaded_v41_programs_validation_catches_operand_scalar_and_abi_drift() -> Result<()> {
        let all_matrices = [
            Matrix::WoA { bits: 3 }, Matrix::WoA { bits: 4 }, Matrix::WoA { bits: 5 },
            Matrix::Dense { k: 5120, n: 129280, bits: 6, side: 1, f32: true },
            Matrix::Dense { k: 5120, n: 64640, bits: 6, side: 1, f32: true },
            Matrix::Dense { k: 1280, n: 4096, bits: 6, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 1280, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 512, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 1280, n: 32768, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 8192, n: 5120, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 2304, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 1152, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 2304, n: 5120, bits: 5, side: 1, f32: false },
            Matrix::Dense { k: 1152, n: 5120, bits: 5, side: 2, f32: false },
            Matrix::Dense { k: 15360, n: 5120, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 1280, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 512, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 1280, n: 32768, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 8192, n: 5120, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 2304, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 2304, n: 5120, bits: 4, side: 1, f32: false },
            Matrix::Dense { k: 15360, n: 5120, bits: 3, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 1280, bits: 3, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 512, bits: 3, side: 1, f32: false },
            Matrix::Dense { k: 1280, n: 32768, bits: 3, side: 1, f32: false },
            Matrix::Dense { k: 8192, n: 5120, bits: 3, side: 1, f32: false },
            Matrix::Dense { k: 5120, n: 2304, bits: 3, side: 1, f32: false },
            Matrix::Dense { k: 2304, n: 5120, bits: 3, side: 1, f32: false },
        ];
        let mut all_entries = entries(&all_matrices, Rows { prefill: 4096, ..Rows::lane(64, Step::Decode) }, 188);
        // 19 Duel C + 25 Duel B entries, and the F32 heads' two generic prefill programs (#1025) the shared table
        // declares now.
        assert_eq!(all_entries.len(), 46, "expected 19 Duel C + 25 Duel B V4.1 entries and 2 F32 prefill programs");
        let stems: Vec<String> = all_entries.iter()
            .map(|e| e["name"].as_str().unwrap().strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap().to_owned())
            .collect();
        let valid = json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "v41_programs": stems}},
            "programs": all_entries,
        });
        validate_manifest_v41_programs(&valid)?;

        // Non-V4.1 / Spark manifests without v41_programs pass cleanly.
        validate_manifest_v41_programs(&json!({
            "families": {"ergo_exl3": {}, "qwen4moe": {}},
            "programs": [{"name": "ergo_exl3_grouped_4096", "geometry": {}}],
        }))?;

        fn find_entry<'a>(manifest: &'a mut serde_json::Value, full: &str) -> &'a mut serde_json::Value {
            manifest["programs"].as_array_mut().unwrap().iter_mut()
                .find(|p| p["name"].as_str() == Some(full)).unwrap()
        }

        // Duel C operand rename: rot -> rot_chunk on v41_wo_a_ingress_bf16 (#913 repro).
        let mut bad_core_op = valid.clone();
        let entry = find_entry(&mut bad_core_op, "dense_trellis_k6_v41_wo_a_ingress_bf16");
        for ptr in entry["pointers"].as_array_mut().unwrap() {
            if ptr["name"] == "rot" { ptr["name"] = json!("rot_chunk"); }
        }
        let err = format!("{:#}", validate_manifest_v41_programs(&bad_core_op).unwrap_err());
        assert!(err.contains("v41_wo_a_ingress_bf16") && err.contains("rot_chunk") && err.contains("rot"), "{err}");

        // Duel B fused decode operand rename: x_rot -> x_rot_chunk.
        let fused_full = "dense_trellis_k6_v41_mul1_decode_k5_s1_i5120_o1280_bf16";
        let mut bad_fused_op = valid.clone();
        let entry = find_entry(&mut bad_fused_op, fused_full);
        for ptr in entry["pointers"].as_array_mut().unwrap() {
            if ptr["name"] == "x_rot" { ptr["name"] = json!("x_rot_chunk"); }
        }
        let err = format!("{:#}", validate_manifest_v41_programs(&bad_fused_op).unwrap_err());
        assert!(err.contains(fused_full) && err.contains("x_rot_chunk") && err.contains("x_rot"), "{err}");

        // Duel C scalar rename: cur_rows -> chunk_rows on v41_wo_a_ingress_bf16.
        let mut bad_core_scalar = valid.clone();
        let entry = find_entry(&mut bad_core_scalar, "dense_trellis_k6_v41_wo_a_ingress_bf16");
        for s in entry["scalars"].as_array_mut().unwrap() {
            if s["name"] == "cur_rows" { s["name"] = json!("chunk_rows"); }
        }
        let err = format!("{:#}", validate_manifest_v41_programs(&bad_core_scalar).unwrap_err());
        assert!(err.contains("v41_wo_a_ingress_bf16") && err.contains("chunk_rows") && err.contains("cur_rows"), "{err}");

        // Duel B scalar rename: cta_limit -> max_ctas.
        let mut bad_fused_scalar = valid.clone();
        let entry = find_entry(&mut bad_fused_scalar, fused_full);
        for s in entry["scalars"].as_array_mut().unwrap() {
            if s["name"] == "cta_limit" { s["name"] = json!("max_ctas"); }
        }
        let err = format!("{:#}", validate_manifest_v41_programs(&bad_fused_scalar).unwrap_err());
        assert!(err.contains(fused_full) && err.contains("max_ctas") && err.contains("cta_limit"), "{err}");

        // Non-int32 scalar type fails closed.
        let mut bad_scalar_type = valid.clone();
        find_entry(&mut bad_scalar_type, "dense_trellis_k6_v41_wo_a_ingress_bf16")["scalars"][0]["type"] = json!("int64");
        let err = format!("{:#}", validate_manifest_v41_programs(&bad_scalar_type).unwrap_err());
        assert!(err.contains("v41_wo_a_ingress_bf16") && err.contains("m_off") && err.contains("int64"), "{err}");

        // Swapped operand order fails closed.
        let mut swapped_op = valid.clone();
        let ptrs = find_entry(&mut swapped_op, "dense_trellis_k6_v41_h128_ingress_bf16")["pointers"].as_array_mut().unwrap();
        ptrs.swap(1, 2);
        let err = format!("{:#}", validate_manifest_v41_programs(&swapped_op).unwrap_err());
        assert!(err.contains("v41_h128_ingress_bf16") && err.contains("suh") && err.contains("rot"), "{err}");

        // Unknown v41_programs stem fails closed.
        let mut unknown_stem = valid.clone();
        unknown_stem["families"]["dense_trellis_k6"]["v41_programs"].as_array_mut().unwrap().push(json!("v41_nonexistent"));
        unknown_stem["programs"].as_array_mut().unwrap().push(json!({
            "name": "dense_trellis_k6_v41_nonexistent", "pointers": [], "scalars": [],
        }));
        let err = format!("{:#}", validate_manifest_v41_programs(&unknown_stem).unwrap_err());
        assert!(err.contains("v41_nonexistent") && err.contains("unknown v41_programs"), "{err}");

        // Loaded DSO validation passes on matching table and fails closed when DSO scalar ABI drifts.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, valid["programs"].as_array().unwrap())?;
        let programs = library.programs()?.with_manifest_value_for_sms(valid.clone(), 188)?;
        validate_loaded_v41_programs(&valid, &programs, 188)?;

        // Single-card validate_loaded_v41_programs(..., sms) must still validate ALL declared
        // card_plans in the manifest, rejecting a malformed plan for the other card too.
        let mut with_card_plans = valid.clone();
        let fused_entry = find_entry(&mut with_card_plans, fused_full);
        let fused_geom = fused_entry["geometry"].clone();
        let fused_scratch = fused_entry["scratch_bytes_at_capacity"].clone();
        fused_entry["card_plans"] = json!([
            {"sm_count": 170, "geometry": fused_geom.clone(), "scratch_bytes_at_capacity": fused_scratch.clone()},
            {"sm_count": 188, "geometry": fused_geom, "scratch_bytes_at_capacity": fused_scratch},
        ]);
        validate_manifest_v41_programs(&with_card_plans)?;
        for sms in [170usize, 188] {
            let p = library.programs()?.with_manifest_value_for_sms(with_card_plans.clone(), sms)?;
            validate_loaded_v41_programs(&with_card_plans, &p, sms)?;
        }

        let mut bad_sm170_plan = with_card_plans.clone();
        let sm170_plan = find_entry(&mut bad_sm170_plan, fused_full)["card_plans"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["sm_count"] == 170)
            .unwrap();
        sm170_plan["geometry"]["abi_version"] = json!(15);
        let p_188_with_bad_170 = library.programs()?.with_manifest_value_for_sms(bad_sm170_plan.clone(), 188)?;
        let err = format!("{:#}", validate_loaded_v41_programs(&bad_sm170_plan, &p_188_with_bad_170, 188).unwrap_err());
        assert!(err.contains(fused_full) && err.contains("abi_version"), "{err}");

        let mut bad_sm188_plan = with_card_plans;
        let sm188_plan = find_entry(&mut bad_sm188_plan, fused_full)["card_plans"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["sm_count"] == 188)
            .unwrap();
        sm188_plan["geometry"]["splits"] = json!(99);
        let p_170_with_bad_188 = library.programs()?.with_manifest_value_for_sms(bad_sm188_plan.clone(), 170)?;
        let err = format!("{:#}", validate_loaded_v41_programs(&bad_sm188_plan, &p_170_with_bad_188, 170).unwrap_err());
        assert!(err.contains(fused_full) && err.contains("splits="), "{err}");

        // Mutate the registered DSO's scalar signature (int64 instead of int32) while keeping manifest valid.
        all_entries.iter_mut()
            .find(|e| e["name"] == "dense_trellis_k6_v41_wo_a_ingress_bf16").unwrap()["scalars"][0]["type"] = json!("int64");
        fixture.register_programs(&library, &all_entries)?;
        let stale_programs = library.programs()?.with_manifest_value_for_sms(valid.clone(), 188)?;
        let err = format!("{:#}", validate_loaded_v41_programs(&valid, &stale_programs, 188).unwrap_err());
        assert!(err.contains("v41_wo_a_ingress_bf16") && err.contains("int32 scalars"), "{err}");
        Ok(())
    }

    /// Positive and negative validation of the bind-time fused-decode ABI contract
    /// (`codebook`, pointer list order, scalar schema, `abi_version`, policy, scratch)
    /// against **real exported metadata** from the installed placement manifest
    /// (`CUTEAFD_DEPLOYMENT_TEST_PROGRAMS`), never a synthetic fixture built from
    /// `FUSED_DECODE_POINTERS`. Skips cleanly when `CUTEAFD_DEPLOYMENT_TEST_PROGRAMS`
    /// is unset so plain source-checkout `cargo test` passes without deployment
    /// artifacts; `cpu-gate` / `cpu-gate --full` sets it and runs unconditionally.
    #[test]
    fn real_exported_v41_fused_decode_metadata_binds_and_rejects_codebook_pointer_scalar_and_abi_drift() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
        else {
            eprintln!(
                "skip real_exported_v41_fused_decode_metadata_binds_and_rejects_codebook_pointer_scalar_and_abi_drift: CUTEAFD_DEPLOYMENT_TEST_PROGRAMS unset"
            );
            return Ok(());
        };
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path)
                .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?,
        )?;

        // Full real manifest passes manifest-level V4.1 validation verbatim.
        validate_manifest_v41_programs(&manifest)?;

        // V4.1 adds six INT8 programs beyond #1025 (H128 and K6 side 1 already shared).
        let stated = cuteafd_ffi::v41_core::only_v41(&manifest["families"]["dense_trellis_k6"])?;
        ensure!(
            stated.len() == 62,
            "expected 62 real v41_programs in {}, got {}",
            path.display(),
            stated.len(),
        );
        let real_entries: Vec<serde_json::Value> = manifest["programs"]
            .as_array()
            .context("manifest programs")?
            .iter()
            .filter(|entry| entry["name"].as_str().is_some_and(|name| stated.contains(name)))
            .cloned()
            .collect();
        ensure!(
            real_entries.len() == 62,
            "expected 62 real dense_trellis_k6_v41_* program entries in {}, got {}",
            path.display(),
            real_entries.len(),
        );
        let real_fused_entries: Vec<&serde_json::Value> = real_entries
            .iter()
            .filter(|entry| {
                entry["name"]
                    .as_str()
                    .and_then(|n| n.strip_prefix(cuteafd_ffi::v41_core::PREFIX))
                    .and_then(Matrix::from_fused_decode_program)
                    .is_some()
            })
            .collect();
        assert_eq!(real_fused_entries.len(), 25, "expected 25 real exported fused-decode entries");
        assert_eq!(real_entries.len() - real_fused_entries.len(), 37, "expected 37 real exported core entries");

        let real_stems: Vec<String> = manifest["families"]["dense_trellis_k6"]["v41_programs"]
            .as_array()
            .context("v41_programs array")?
            .iter()
            .map(|s| Ok(s.as_str().context("v41_programs stem")?.to_owned()))
            .collect::<Result<_>>()?;
        let real_subset = json!({
            "families": {
                "dense_trellis_k6": {
                    "abi_version": manifest["families"]["dense_trellis_k6"]["abi_version"].clone(),
                    "v41_programs": real_stems,
                }
            },
            "programs": &real_entries,
        });

        // Positive check 1: attach the real exported entries through Programs::attach and validate
        // both SM counts without querying a GPU, then bind every one of the 25 real fused-decode
        // entries through CoreMatrix::new.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.register_programs(&library, real_subset["programs"].as_array().unwrap())?;
        fixture.configure_device_identity(&library, 0, 12, 0, "")?;
        assert!(library.sm_count().is_err(), "CPU-only check must not query a GPU");
        for sms in [170usize, 188] {
            let programs = library.programs()?.with_manifest_value_for_sms(real_subset.clone(), sms)?;
            validate_loaded_v41_programs(&real_subset, &programs, sms)?;
        }

        fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
        let device = Device { library: &library, id: library.cuda_get_device()? };
        let programs = library.programs()?.with_manifest_value(real_subset.clone())?;
        let decode_rows = Rows::lane(v41_routes::FUSED_DECODE_ROWS, Step::Decode);
        for entry in &real_fused_entries {
            let full = entry["name"].as_str().unwrap();
            let stem = full.strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
            let matrix = Matrix::from_fused_decode_program(stem).expect("real fused decode matrix");
            let Matrix::Dense { k, n, bits, side, f32 } = matrix else { unreachable!() };
            let trellis_side = if side == 2 { TrellisSide::Input } else { TrellisSide::Output };
            let w = weights_with_side(device, [n, k], bits, trellis_side)?;
            let shared = CoreScratch::new(&library, &[matrix], decode_rows, crate::shared::memory::TEST)?;
            let cm = CoreMatrix::new(&programs, if f32 { "head" } else { stem }, &w, &shared)
                .with_context(|| format!("real exported fused-decode entry {full} must bind cleanly"))?;
            assert!(!cm.has_exact(), "{full}: must bind fused decode");
        }

        // Negative checks on a real exported fused-decode entry taken verbatim from PROGRAMS.json.
        let target_full = "dense_trellis_k6_v41_mul1_decode_k5_s1_i5120_o1280_bf16";
        let target_stem = target_full.strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
        let target_matrix = Matrix::from_fused_decode_program(target_stem).unwrap();
        let target_entry = real_entries
            .iter()
            .find(|e| e["name"].as_str() == Some(target_full))
            .with_context(|| format!("missing real entry {target_full}"))?
            .clone();

        // Mutations that must fail closed in BOTH validate_manifest_v41_programs AND CoreMatrix::new
        // (through Programs::attach).
        let bind_and_manifest_mutations: &[(&str, &[&str], fn(&mut serde_json::Value))] = &[
            ("omit_codebook", &["v41_mul1_decode", "fused-decode geometry mismatch"], |e| {
                assert!(e["geometry"].as_object_mut().unwrap().remove("codebook").is_some());
            }),
            ("wrong_codebook", &["v41_mul1_decode", "fused-decode geometry mismatch"], |e| {
                e["geometry"]["codebook"] = json!("mcg");
            }),
            ("reordered_pointers", &["v41_mul1_decode", "operand order mismatch", "x_rot", "payload"], |e| {
                e["pointers"].as_array_mut().unwrap().swap(2, 3);
            }),
            ("renamed_pointer", &["v41_mul1_decode", "x_rot_chunk", "x_rot"], |e| {
                for ptr in e["pointers"].as_array_mut().unwrap() {
                    if ptr["name"] == "x_rot" {
                        ptr["name"] = json!("x_rot_chunk");
                    }
                }
            }),
            ("bad_abi_version", &["v41_mul1_decode", "abi_version"], |e| {
                e["geometry"]["abi_version"] = json!(15);
            }),
            ("bad_scalar_type", &["v41_mul1_decode", "int32"], |e| {
                e["scalars"][1]["type"] = json!("int64");
            }),
            ("extra_scalar", &["v41_mul1_decode"], |e| {
                e["scalars"].as_array_mut().unwrap().push(json!({"name": "extra", "type": "int32"}));
            }),
        ];
        for &(case, expected_parts, mutate) in bind_and_manifest_mutations {
            let mut mutated_entry = target_entry.clone();
            mutate(&mut mutated_entry);

            let single_manifest = json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "v41_programs": [target_stem]}},
                "programs": [mutated_entry.clone()],
            });
            let manifest_err = format!(
                "{:#}",
                validate_manifest_v41_programs(&single_manifest)
                    .err()
                    .with_context(|| format!("expected manifest validation failure for {case}"))?
            );
            for part in expected_parts {
                assert!(manifest_err.contains(part), "{case} manifest err missing `{part}`: {manifest_err}");
            }

            // Exercise the real Programs::attach -> CoreMatrix::new bind-time path on the mutated real entry.
            let neg_fixture = Fixture::build_for_tests()?;
            let neg_lib = neg_fixture.load()?;
            neg_fixture.configure_memory(&neg_lib, 0, 1 << 30)?;
            neg_fixture.immediate_copies(&neg_lib)?;
            neg_fixture.configure_device_identity(&neg_lib, 188, 12, 0, "fixture")?;
            neg_fixture.register_programs(&neg_lib, std::slice::from_ref(&mutated_entry))?;
            let neg_programs = neg_lib.programs()?.with_manifest_value(single_manifest)?;
            let neg_device = Device { library: &neg_lib, id: neg_lib.cuda_get_device()? };
            let shared = CoreScratch::new(&neg_lib, &[target_matrix], decode_rows, crate::shared::memory::TEST)?;
            let w = weights_with_side(neg_device, [1280, 5120], 5, TrellisSide::Output)?;
            let bind_err = format!(
                "{:#}",
                CoreMatrix::new(&neg_programs, "wq_a", &w, &shared)
                    .err()
                    .with_context(|| format!("expected bind-time failure for {case}"))?
            );
            for part in expected_parts {
                assert!(bind_err.contains(part), "{case} bind err missing `{part}`: {bind_err}");
            }
        }

        // Scalar rename in a real exported entry fails closed in manifest and loaded validation.
        let mut renamed_scalar = target_entry;
        renamed_scalar["scalars"][1]["name"] = json!("max_ctas");
        let renamed_manifest = json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "v41_programs": [target_stem]}},
            "programs": [renamed_scalar.clone()],
        });
        let err = format!("{:#}", validate_manifest_v41_programs(&renamed_manifest).unwrap_err());
        assert!(err.contains(target_full) && err.contains("max_ctas") && err.contains("cta_limit"), "{err}");
        let neg_fixture = Fixture::build_for_tests()?;
        let neg_lib = neg_fixture.load()?;
        neg_fixture.register_programs(&neg_lib, &[renamed_scalar])?;
        let neg_programs = neg_lib.programs()?.with_manifest_value_for_sms(renamed_manifest.clone(), 188)?;
        let err = format!("{:#}", validate_loaded_v41_programs(&renamed_manifest, &neg_programs, 188).unwrap_err());
        assert!(err.contains(target_full) && err.contains("max_ctas") && err.contains("cta_limit"), "{err}");

        Ok(())
    }
}
