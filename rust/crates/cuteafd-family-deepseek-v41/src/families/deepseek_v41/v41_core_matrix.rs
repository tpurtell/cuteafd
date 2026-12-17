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
        let fixed = DeviceAllocation::new(library, v41_routes::fixed_bytes(sms), tag)?;
        // The rotated rows of the exact programs start the scratch.
        let mut contents = vec![0u8; v41_routes::table_offset(sms)];
        contents.extend((scratch.buffer.ptr as u64).to_le_bytes());
        library.copy_h2d(fixed.buffer, &contents)?;
        Ok(Rc::new(Self { device, scratch, fixed, rows, sms, step: Cell::new(None) }))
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
    #[cfg(test)]
    pub fn counters(&self) -> Result<CuteafdDeviceBuffer> {
        crate::shared::prefix::view(self.fixed.buffer, 0, v41_routes::counter_words(self.sms) * 4)
    }
    #[cfg(test)]
    pub fn scratch(&self) -> CuteafdDeviceBuffer { self.scratch.buffer }
}

/// Every operand name a program of `v41_routes` may have beside its scratch planes.
const OPERANDS: [&str; 10] = ["x", "output", "counter", "frequencies", "payload", "suh", "svh", "payload_ptrs", "suh_ptrs", "svh_ptrs"];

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
    fn bind(programs: &'a Programs<'a>, matrix: Matrix, exact: Option<(Projection<'a>, ProjectionScratch<'a>)>,
        shared: &Rc<CoreScratch<'a>>) -> Result<Self> {
        let planes = matrix.all_launches(shared.rows, shared.sms).fold(BTreeMap::<String, Vec<&'static str>>::new(), |mut planes, launch| {
            planes.entry(launch.program).or_insert_with(|| launch.scratch.iter().map(|plane| plane.0).collect());
            planes
        });
        let bound = shared.device.run(|| planes.into_iter().map(|(name, planes)| {
            let full = format!("{}{name}", cuteafd_ffi::v41_core::PREFIX);
            let pointers = programs.spec(&full)?.pointers.clone();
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
        if self.check(rows, input, output, stream)? {
            let (projection, scratch) = self.exact.as_ref().context("exact EXL3 programs")?;
            return pieces(rows, [(input, k * 2), (output, n * if f32 { 4 } else { 2 })], |rows, [input, output]|
                if side == 2 { projection.local_partial(rows, input, weights, scratch, output, stream) }
                else { projection.local(rows, input, weights, scratch, output, stream) });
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
        for launch in self.matrix.launches(rows, self.shared.sms) {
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
    /// names here.
    pub(crate) fn entries(matrices: &[Matrix], rows: Rows, sms: usize) -> Vec<serde_json::Value> {
        let launches = matrices.iter().flat_map(|matrix| matrix.all_launches(rows, sms)).map(|launch| (launch.program.clone(), launch))
            .collect::<BTreeMap<_, _>>();
        launches.into_values().map(|launch| {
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
        let plane = |bytes| Allocation::new(device, bytes, crate::shared::memory::TEST);
        Ok(CoreWeights { payload: plane(n * k * bits / 8)?, suh: plane(k * 2)?, svh: plane(n * 2)?, shape: [n, k],
            side: TrellisSide::Output, bits, codebook: Exl3Codebook::Mul1, rotation: 128 })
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
}
