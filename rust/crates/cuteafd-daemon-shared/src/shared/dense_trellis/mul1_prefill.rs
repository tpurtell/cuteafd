//! Shared SM120 MUL1 dense prefill (Duel #898 C, #912 Track 2): the programs of
//! [`cuteafd_loader_placement::formats::mul1_prefill`] over one scratch per owner.
//!
//! An owner is a prefill slot of one GPU: its plain MUL1 matrices run one after another on one stream and share one
//! 64 KiB-aligned scratch, sized by the plan's rule for its row capacity, and one zeroed counter buffer the GEMMs leave
//! zero. Nothing of a launch outlives it but the caller's output, so a route launch leaves no rotated rows behind for the
//! next matrix to reuse.
use super::CoreWeights;
use crate::shared::memory::{device::{Allocation, Device}, receipts::Inventory, Tag};
use crate::shared::prefix;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::formats::mul1_prefill::{self, Dense, Launch, OwnerLayout, Output, Precision};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Package prefix of every dense trellis program.
pub const PREFIX: &str = "dense_trellis_k6_";

/// Operands and scalars of every V4.1-ABI core program (V4.1's own and the generic MUL1 prefill ones), as the SparkInfer
/// kernels declare them. `python/tests/test_dense_trellis_k6_exports.py::test_v41s_abi_tables_are_what_the_engines_tests_run_on`
/// pins this table to SparkInfer's source and to the exporter's list.
#[derive(Debug, serde::Deserialize)]
pub struct CoreProgramAbi {
    pub pointers: Vec<String>,
    pub scalars: Vec<String>,
}

pub fn core_abi() -> &'static BTreeMap<String, CoreProgramAbi> {
    static ABI: OnceLock<BTreeMap<String, CoreProgramAbi>> = OnceLock::new();
    ABI.get_or_init(|| serde_json::from_str(include_str!("v41_core_abi.json")).expect("embedded v41_core_abi.json must be valid JSON"))
}

/// A bound program declares exactly the operands and int32 scalars of [`core_abi`], in order.
pub fn validate_core_program(stem: &str, full: &str, pointers: &[&str], scalar_kinds: &[u8]) -> Result<()> {
    let abi = core_abi().get(stem).with_context(|| format!("{full}: unknown V4.1-ABI core program `{stem}`"))?;
    ensure!(abi.pointers.iter().map(String::as_str).eq(pointers.iter().copied()),
        "{full}: operands {pointers:?}, the kernels declare {:?}", abi.pointers);
    ensure!(scalar_kinds.len() == abi.scalars.len() && scalar_kinds.iter().all(|&kind| kind == b'i'),
        "{full}: expected {} int32 scalars ({}), got {scalar_kinds:?}", abi.scalars.len(), abi.scalars.join(", "));
    Ok(())
}

/// The plain MUL1 matrix `weights` are, writing `output`. `None`: they are not MUL1 over 128-wide rotations.
pub fn matrix(weights: &CoreWeights<'_>, output: Output) -> Option<Dense> {
    if weights.codebook != Exl3Codebook::Mul1 || weights.rotation != 128 { return None; }
    let [n, k] = weights.shape;
    let side = if weights.side == TrellisSide::Input { 2 } else { 1 };
    Dense::new(k, n, weights.width(), side, output).ok()
}

/// The device memory one owner's matrices share: exactly the plan's [`OwnerLayout`].
pub struct Mul1PrefillScratch<'a> {
    device: Device<'a>,
    scratch: Allocation<'a>,
    counters: Allocation<'a>,
    /// The F32 rows of the owner's [`Output::RawF32`] matrices.
    result: Option<Allocation<'a>>,
    layout: OwnerLayout,
}

impl<'a> Mul1PrefillScratch<'a> {
    /// The admitted `layout` on `device`, whose SM count must be the one the plan sized it for.
    pub fn allocate(device: Device<'a>, layout: &OwnerLayout, tag: Tag) -> Result<Self> {
        let sms = device.run(|| device.library.sm_count())?;
        ensure!(sms == layout.sms, "MUL1 prefill owner admitted for {} SMs on a GPU of {sms}", layout.sms);
        let bytes = layout.bytes()?;
        let size = |name| bytes.iter().find(|(owner, _)| *owner == name).map(|&(_, bytes)| bytes);
        let scratch = Allocation::aligned_64k(device,
            mul1_prefill::scratch_bytes(&layout.matrices, layout.capacity, sms, layout.precision)?, tag.clone())?;
        ensure!(size(mul1_prefill::SCRATCH) == Some(cuteafd_core::aligned_device::aligned_64k_raw_bytes(scratch.buffer.bytes)?),
            "MUL1 prefill scratch differs from its admission");
        let counters = Allocation::new(device, size(mul1_prefill::COUNTERS).context("MUL1 prefill counters")?, tag.clone())?;
        // The GEMMs find their split-K counters zero and leave them so.
        let zeros = vec![0u8; counters.buffer.bytes];
        device.run(|| device.library.copy_h2d(counters.buffer, &zeros))?;
        let result = size(mul1_prefill::RESULT).map(|bytes| Allocation::new(device, bytes, tag)).transpose()?;
        Ok(Self { device, scratch, counters, result, layout: layout.clone() })
    }

    pub fn layout(&self) -> &OwnerLayout { &self.layout }

    /// Receipts `{prefix_id}.mul1-prefill.{scratch,counters,result}`, the names the plan charges.
    pub fn inventory(&self, inventory: &mut Inventory<'_>, prefix_id: &str) -> Result<()> {
        self.scratch.inventory(inventory, &format!("{prefix_id}.{}", mul1_prefill::SCRATCH))?;
        self.counters.inventory(inventory, &format!("{prefix_id}.{}", mul1_prefill::COUNTERS))?;
        if let Some(result) = &self.result { result.inventory(inventory, &format!("{prefix_id}.{}", mul1_prefill::RESULT))?; }
        Ok(())
    }
}

/// The programs an owner's matrices run, bound once, over its scratch.
pub struct Mul1Prefill<'a> {
    programs: BTreeMap<String, BoundProgram<'a>>,
    scratch: Mul1PrefillScratch<'a>,
}

impl<'a> Mul1Prefill<'a> {
    /// Binds every program the launch lists of the owner's matrices name up to its capacity. A package that lacks one is
    /// refused here, before any launch.
    pub fn new(programs: &'a Programs<'a>, scratch: Mul1PrefillScratch<'a>) -> Result<Self> {
        let names = scratch.layout.programs();
        let bound = scratch.device.run(|| names.into_iter().map(|name| {
            let full = format!("{PREFIX}{name}");
            let spec = programs.spec(&full).with_context(|| format!("the dense trellis package has no {full}; \
                MUL1 prefill needs the generic v41 programs of this geometry"))?;
            let pointers: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
            validate_core_program(&name, &full, &pointers, &spec.scalar_kinds)?;
            Ok((name, programs.bound(&full, &pointers)?))
        }).collect::<Result<BTreeMap<_, _>>>())?;
        Ok(Self { programs: bound, scratch })
    }

    pub fn scratch(&self) -> &Mul1PrefillScratch<'a> { &self.scratch }
    pub fn precision(&self) -> Precision { self.scratch.layout.precision }

    /// Whether this owner runs `matrix` in a prefill unit of `rows` rows ([`Dense::routes`]); the exact chain otherwise.
    pub fn runs(&self, matrix: Dense, rows: usize) -> bool {
        self.scratch.layout.matrices.binary_search(&matrix).is_ok() && matrix.routes(self.scratch.layout.precision, rows)
    }

    /// A prefill unit of `rows` rows of `input` through `weights` into `output`: rows with the output transform applied
    /// for [`Output::Bf16`]/[`Output::F32`], this rank's raw F32 partial for [`Output::RawF32`]. Enqueues only.
    ///
    /// # Safety
    /// `input`, `output` and the weights live on the owner's device through the stream's completion and every captured
    /// replay; `output` aliases neither `input` nor the scratch; no other matrix of the owner runs on another stream
    /// meanwhile.
    pub unsafe fn launch(&self, matrix: Dense, rows: usize, input: Buffer, weights: &CoreWeights<'_>, output: Buffer,
        stream: *mut c_void) -> Result<()> {
        ensure!(self.runs(matrix, rows), "{matrix:?} at {rows} rows does not run on this MUL1 prefill owner");
        ensure!(self::matrix(weights, matrix.output) == Some(matrix), "MUL1 weights are not a {matrix:?}");
        ensure!((1..=self.scratch.layout.capacity).contains(&rows), "a prefill unit of {rows} rows outside an owner of {}",
            self.scratch.layout.capacity);
        let device = self.scratch.device.id;
        ensure!(input.bytes >= rows * matrix.k * 2 && output.bytes >= rows * matrix.n * matrix.output.bytes()
            && [input, output, weights.payload.buffer].iter().all(|plane| plane.device_id == device),
            "{matrix:?}: input or output too small for {rows} rows, or on another GPU");
        let launches = matrix.launches(rows, self.scratch.layout.sms, self.scratch.layout.precision);
        unsafe { self.run(&launches, input, weights, output, stream) }
    }

    /// [`Self::launch`] of an [`Output::RawF32`] matrix into the owner's result rows, which it returns: this rank's raw
    /// partial, valid until the owner's next launch on the stream.
    ///
    /// # Safety
    /// As [`Self::launch`]; the caller consumes the result on the same stream before the owner's next launch.
    pub unsafe fn launch_raw(&self, matrix: Dense, rows: usize, input: Buffer, weights: &CoreWeights<'_>,
        stream: *mut c_void) -> Result<Buffer> {
        ensure!(matrix.output == Output::RawF32, "{matrix:?} writes no raw partial");
        let result = self.scratch.result.as_ref().context("MUL1 prefill owner without result rows")?.buffer;
        let result = prefix::view(result, 0, rows * matrix.n * 4)?;
        unsafe { self.launch(matrix, rows, input, weights, result, stream)? };
        Ok(result)
    }

    unsafe fn run(&self, launches: &[Launch], input: Buffer, weights: &CoreWeights<'_>, output: Buffer,
        stream: *mut c_void) -> Result<()> {
        let scratch = self.scratch.scratch.buffer;
        for launch in launches {
            let program = self.programs.get(&launch.program).with_context(|| format!("{} is not bound", launch.program))?;
            let pointers = program.spec().pointers.iter().map(|name| {
                if let Some(&(_, at, bytes)) = launch.scratch.iter().find(|plane| plane.0 == name.as_str()) {
                    return Ok(prefix::view(scratch, at, bytes)?.ptr);
                }
                Ok(match name.as_str() {
                    "x" => input.ptr,
                    "output" => output.ptr,
                    "counter" => self.scratch.counters.buffer.ptr,
                    "payload" => weights.payload.buffer.ptr,
                    "suh" => weights.suh.buffer.ptr,
                    "svh" => weights.svh.buffer.ptr,
                    other => anyhow::bail!("{}: operand {other} has no place", launch.program),
                })
            }).collect::<Result<Vec<_>>>()?;
            let scalars = launch.scalars.iter().copied().map(Scalar::I32).collect::<Vec<_>>();
            // SAFETY: the caller keeps every buffer live; the scratch covers each plane the rule places.
            unsafe { program.launch(&pointers, &scalars, stream)?; }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every launch of every precision names only operands this runtime places, its programs are in the ABI table, and
    /// they run every generic program of it (V4.1's own wo_a ones are its test's).
    #[test]
    fn every_launch_names_operands_the_kernels_declare() {
        let mut seen = std::collections::BTreeSet::new();
        let shapes = [(2048, 8192), (8192, 4096), (4096, 1536), (16384, 4096)];
        let outputs = [Output::Bf16, Output::F32, Output::RawF32];
        for (&(k, n), bits, side, output) in shapes.iter().flat_map(|shape| [3, 4, 5, 6, 8].into_iter()
            .flat_map(move |bits| [1, 2].into_iter().flat_map(move |side| outputs.map(|output| (shape, bits, side, output))))) {
            let matrix = Dense { k, n, bits, side, output };
            for precision in [Precision::A16, Precision::A8] {
                for rows in [1, 64, 127, 128, 129, 192, 1024, 2048, 4096] {
                    for launch in matrix.launches(rows, 188, precision) {
                        seen.insert(launch.program.clone());
                        let abi = core_abi().get(&launch.program).unwrap_or_else(|| panic!("{} not in the ABI table", launch.program));
                        assert_eq!(abi.scalars.len(), launch.scalars.len(), "{launch:?}");
                        for pointer in &abi.pointers {
                            assert!(launch.scratch.iter().any(|plane| plane.0 == pointer)
                                || ["x", "output", "counter", "payload", "suh", "svh"].contains(&pointer.as_str()),
                                "{}: {pointer}", launch.program);
                        }
                        for (plane, ..) in &launch.scratch {
                            assert!(abi.pointers.iter().any(|pointer| pointer == plane), "{}: {plane}", launch.program);
                        }
                    }
                }
            }
        }
        let generic = core_abi().keys().filter(|name| !name.contains("wo_a")).cloned().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(seen, generic);
    }
}
