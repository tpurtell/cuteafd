//! V4.1's dense EXL3 matrices on an SM120: which rows a decoded row depends on, and what a step leaves behind.
//!
//! Needs `CUTEAFD_NATIVE_LIBRARY` and `CUTEAFD_PROGRAM_MANIFEST` (or an installed image):
//! `cargo test -p cuteafd-family-deepseek-v41 --lib v41_core_matrix::card_tests -- --ignored --nocapture --test-threads 1`
use super::*;
use crate::families::deepseek_v41::v41_trellis_core::open_programs;
use crate::shared::memory::TEST;
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};

/// `[k, n, bits, side, f32]` of every matrix with a fused decode program.
const SHAPES: [(usize, usize, usize, usize, bool); 25] = [
    (5120, 129280, 6, 1, true), (5120, 64640, 6, 1, true), (1280, 4096, 6, 1, false), (5120, 1280, 5, 1, false),
    (5120, 512, 5, 1, false), (1280, 32768, 5, 1, false), (8192, 5120, 5, 1, false), (5120, 2304, 5, 1, false),
    (5120, 1152, 5, 1, false), (2304, 5120, 5, 1, false), (1152, 5120, 5, 2, false), (15360, 5120, 4, 1, false),
    (5120, 1280, 4, 1, false), (5120, 512, 4, 1, false), (1280, 32768, 4, 1, false), (8192, 5120, 4, 1, false),
    (5120, 2304, 4, 1, false), (2304, 5120, 4, 1, false), (15360, 5120, 3, 1, false), (5120, 1280, 3, 1, false),
    (5120, 512, 3, 1, false), (1280, 32768, 3, 1, false), (8192, 5120, 3, 1, false), (5120, 2304, 3, 1, false),
    (2304, 5120, 3, 1, false),
];
/// The widest step: `V41_VOCAB_ROWS` (256), covering 129/224/255/256 bounded `<=128`-row pieces.
const DECODE: usize = 256;
const PREFILL: usize = 2048;

/// Repeatable pseudo-random words, a block of them repeated to `bytes`.
fn noise(seed: u64, bytes: usize, word: impl Fn(u16) -> u16) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let block = (0..bytes.min(2 * 524_287) / 2).flat_map(|_| {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        word((state >> 24) as u16).to_le_bytes()
    }).collect::<Vec<_>>();
    block.iter().copied().cycle().take(bytes).collect()
}

struct Card<'a> { library: &'a NativeLibrary, device: Device<'a> }
impl<'a> Card<'a> {
    fn plane(&self, contents: &[u8]) -> Result<Allocation<'a>> {
        let plane = Allocation::new(self.device, contents.len(), TEST)?;
        self.library.copy_h2d(plane.buffer, contents)?;
        Ok(plane)
    }
    fn read(&self, buffer: CuteafdDeviceBuffer, at: usize, bytes: usize) -> Result<Vec<u8>> {
        let mut host = vec![0u8; bytes];
        self.library.copy_d2h_quiescent(&mut host, crate::shared::prefix::view(buffer, at, bytes)?)?;
        Ok(host)
    }
    /// Any payload decodes to codebook values; `suh` and `svh` are signs of one and of a sixteenth.
    fn weights(&self, (k, n, bits, side, _): (usize, usize, usize, usize, bool)) -> Result<CoreWeights<'a>> {
        let seed = (k * 31 + n * 7 + bits) as u64;
        Ok(CoreWeights { payload: self.plane(&noise(seed, k * n * bits / 8, |word| word))?,
            suh: self.plane(&noise(seed + 1, k * 2, |word| 0x3c00 | word & 0x8000))?,
            svh: self.plane(&noise(seed + 2, n * 2, |word| 0x2c00 | word & 0x8000))?, shape: [n, k],
            side: if side == 2 { TrellisSide::Input } else { TrellisSide::Output }, bits, codebook: Exl3Codebook::Mul1 })
    }
    /// BF16 rows of values between a half and two.
    fn rows(&self, seed: u64, rows: usize, k: usize) -> Result<Allocation<'a>> {
        self.plane(&noise(seed, rows * k * 2, |word| 0x3f00 | word & 0x80ff))
    }
    /// The counters of an owner between two launches.
    fn counters_are_zero(&self, shared: &CoreScratch<'_>) -> Result<()> {
        let mut regions = vec![shared.counters()?];
        if shared.fused_decode_counters_bytes() > 0 { regions.push(shared.fused_decode_counters()?); }
        for region in regions {
            ensure!(self.read(region, 0, region.bytes)?.iter().all(|&byte| byte == 0), "a launch left counters behind");
        }
        Ok(())
    }
}

fn values(bytes: &[u8], f32: bool) -> Vec<f32> {
    if f32 { bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() }
    else { bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect() }
}
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) { off += (f64::from(a) - f64::from(b)).powi(2); all += f64::from(b).powi(2); }
    (off / all).sqrt()
}

/// One matrix with its planes, on one stream.
struct Bench<'a> { card: &'a Card<'a>, weights: CoreWeights<'a>, input: Allocation<'a>, output: Allocation<'a>, matrix: CoreMatrix<'a>,
    shared: Rc<CoreScratch<'a>>, stream: *mut c_void, input_row: usize, output_row: usize }
impl Bench<'_> {
    fn views(&self, first: usize, rows: usize) -> Result<[CuteafdDeviceBuffer; 2]> {
        Ok([crate::shared::prefix::view(self.input.buffer, first * self.input_row, rows * self.input_row)?,
            crate::shared::prefix::view(self.output.buffer, first * self.output_row, rows * self.output_row)?])
    }
    fn launch(&self, first: usize, rows: usize, step: Step) -> Result<()> {
        self.matrix.begin_step(self.stream, step);
        let [input, output] = self.views(first, rows)?;
        // SAFETY: every plane outlives the stream, which `drain` empties before they are read.
        unsafe { self.matrix.launch(rows, input, &self.weights, output, self.stream) }
    }
    fn drain(&self) -> Result<()> { unsafe { self.card.library.cuda_stream_synchronize(self.stream) } }
    /// The bytes of `rows` rows and of those up to a row behind them.
    fn extent(&self, rows: usize) -> (usize, usize) {
        let at = rows * self.output_row;
        (at, at + (self.output.buffer.bytes - at).min(self.output_row))
    }
    /// Overwrites what an earlier launch left in the output, or a launch that skips rows would pass for a right one.
    fn clear(&self, rows: usize) -> Result<()> {
        let (_, end) = self.extent(rows);
        self.card.library.copy_h2d(crate::shared::prefix::view(self.output.buffer, 0, end)?, &vec![0xa5; end])
    }
    /// `rows` rows as one step, which must not write beyond them.
    fn step(&self, rows: usize, step: Step) -> Result<Vec<u8>> {
        self.clear(rows)?;
        self.launch(0, rows, step)?;
        self.finish(rows)
    }
    /// The output of the step launched after [`Self::clear`].
    fn finish(&self, rows: usize) -> Result<Vec<u8>> {
        self.drain()?;
        let (at, end) = self.extent(rows);
        let out = self.card.read(self.output.buffer, 0, end)?;
        ensure!(out[at..].iter().all(|&byte| byte == 0xa5), "{rows} rows wrote beyond their output");
        self.card.counters_are_zero(&self.shared)?;
        Ok(out[..at].to_vec())
    }
}

/// Every row alone, then every step from 1 to 128 rows and wider ones (129, 224, 255, 256) in pieces: the same bits. So a verified row equals the
/// decoded one whatever runs beside it, also in a captured graph of a bucket's width whose other rows are stale. The exact
/// programs of wider servers hold the same among themselves. Prefill units of any width agree with both within rounding, over
/// the same scratch.
#[test]
#[ignore = "requires an SM120 GPU with V4.1's own dense-trellis programs"]
fn a_decoded_row_depends_on_no_other() -> Result<()> {
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: the operator's or the image's native library.
    let library = unsafe { NativeLibrary::load(std::path::Path::new(&path))? };
    let programs = open_programs(&library)?;
    library.cuda_set_device(0)?;
    let card = Card { library: &library, device: Device { library: &library, id: 0 } };
    for shape in SHAPES {
        // The launches of an RTX PRO 6000 and, run on it, those of an RTX 5090.
        for sms in [188, 170] {
            check_shape(&card, &programs, shape, sms).with_context(|| format!("{shape:?} with the launches of {sms} SMs"))?;
        }
    }
    Ok(())
}

fn check_shape<'a>(card: &'a Card<'a>, programs: &'a Programs<'a>, shape: (usize, usize, usize, usize, bool), sms: usize) -> Result<()> {
    let ((k, n, _, _, f32), started) = (shape, std::time::Instant::now());
    let (input_row, output_row) = (k * 2, n * if f32 { 4 } else { 2 });
    let prefill = if f32 { 0 } else { PREFILL };
    let bench = |kind| -> Result<Bench<'a>> {
        let weights = card.weights(shape)?;
        let rows = Rows { prefill, ..Rows::of(DECODE, Step::Decode, kind) };
        let stem = if f32 { "head" } else { "" };
        let shared = CoreScratch::with_sms(card.library, &[matrix(stem, &weights)?], rows, sms, TEST)?;
        card.library.copy_h2d(shared.scratch(), &vec![0xa5; shared.scratch().bytes])?;
        Ok(Bench { card, input: card.rows(3, DECODE.max(prefill), k)?, output: Allocation::new(card.device, DECODE.max(prefill) * output_row, TEST)?,
            matrix: CoreMatrix::new(programs, stem, &weights, &shared)?, weights, shared, stream: card.library.cuda_stream_create()?, input_row, output_row })
    };
    let mut kinds = Vec::new();
    for kind in [DecodePrograms::Fused, DecodePrograms::Exact] {
        let bench = bench(kind)?;
        for row in 0..DECODE { bench.launch(row, 1, Step::Decode)?; }
        bench.drain()?;
        let alone = card.read(bench.output.buffer, 0, DECODE * output_row)?;
        ensure!(values(&alone[..output_row], f32).iter().all(|value| value.is_finite()), "a row is not finite");
        let widest = kind.widest();
        for rows in (1..=128).chain([129, 224, 255, DECODE]) {
            ensure!(bench.step(rows, Step::Decode)? == alone[..rows * output_row], "{kind:?}: a decoded row depends on the {rows} rows of its step");
        }
        for rows in if prefill == 0 { vec![] } else { vec![1, 2, 17, 64, 128, 129, 767, 1023, 1024, PREFILL] } {
            let unit = bench.step(rows, Step::Prefill)?;
            let same = rows.min(16) * output_row;
            let off = distance(&values(&unit[..same], f32), &values(&alone[..same], f32));
            ensure!(off < 0.02, "{kind:?}: a unit of {rows} rows is {off:.5} off the decoded rows");
            ensure!(bench.step(17, Step::Decode)? == alone[..17 * output_row], "{kind:?}: a decoded row depends on the unit before it");
        }
        for width in [1, 4, 8, 16, 32, 48, 64, 128].into_iter().filter(|&width| width <= widest) {
            unsafe { card.library.cuda_graph_begin_capture(bench.stream)?; }
            bench.launch(0, width, Step::Decode)?;
            // One launch; the engine's own captures refuse so small a graph.
            let graph = unsafe { card.library.cuda_graph_end_capture_for_test(bench.stream)? };
            let replays = (|| -> Result<()> {
                for live in [1, width.div_ceil(2), width] {
                    // Rows of an earlier step, here the worst there are: NaN.
                    let fresh = card.read(bench.input.buffer, 0, width * input_row)?;
                    let stale = [&fresh[..live * input_row], &[0xc0, 0x7f].repeat((width - live) * k)].concat();
                    card.library.copy_h2d(bench.views(0, width)?[0], &stale)?;
                    card.library.copy_h2d(bench.views(0, width)?[1], &vec![0; width * output_row])?;
                    unsafe { card.library.cuda_graph_launch(graph, bench.stream)?; }
                    bench.drain()?;
                    let out = card.read(bench.output.buffer, 0, live * output_row)?;
                    card.library.copy_h2d(bench.views(0, width)?[0], &fresh)?;
                    ensure!(out == alone[..live * output_row], "{kind:?}: {live} live rows in a graph of {width} depend on the stale ones");
                    card.counters_are_zero(&bench.shared)?;
                }
                Ok(())
            })();
            unsafe { card.library.cuda_graph_exec_destroy(graph)? };
            replays?;
        }
        kinds.push(values(&alone[..16 * output_row], f32));
        unsafe { card.library.cuda_stream_destroy(bench.stream)?; }
    }
    let off = distance(&kinds[0], &kinds[1]);
    println!("{shape:?} {sms} SMs: fused and exact {off:.6} apart, {:.1} s", started.elapsed().as_secs_f32());
    ensure!(off < 0.02, "fused and exact decode are {off:.5} apart");
    Ok(())
}

/// Short prefill units, and the long ones of the narrow window matrix: every row agrees with the exact programs' decode, every
/// repeat is the same bits, whatever the scratch held before, and nothing is written behind the output or the planned scratch.
/// Then the same units once more beside prefill units of another owner on a second stream. That load doesn't bring out every
/// race: see [`a_prefill_unit_repeats_beside_the_routed_experts`].
#[test]
#[ignore = "requires an SM120 GPU with V4.1's own dense-trellis programs"]
fn a_prefill_unit_is_right_and_repeats() -> Result<()> {
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: as above.
    let library = unsafe { NativeLibrary::load(std::path::Path::new(&path))? };
    let (programs, sms) = (open_programs(&library)?, library.sm_count()?);
    library.cuda_set_device(0)?;
    let card = Card { library: &library, device: Device { library: &library, id: 0 } };
    let mut failed = Vec::new();
    let (loaded, busy) = ((8192, 5120, 5, 1, false), 1024);
    let weights = card.weights(loaded)?;
    let shared = CoreScratch::with_sms(&library, &[matrix("", &weights)?], Rows::of(busy, Step::Prefill, DecodePrograms::Exact), sms, TEST)?;
    let load = Bench { card: &card, input: card.rows(5, busy, loaded.0)?, output: Allocation::new(card.device, busy * loaded.1 * 2, TEST)?,
        matrix: CoreMatrix::new(&programs, "", &weights, &shared)?, weights, shared, stream: library.cuda_stream_create()?,
        input_row: loaded.0 * 2, output_row: loaded.1 * 2 };
    for shape in SHAPES.into_iter().filter(|shape| !shape.4) {
        let mut units = vec![1, 17, 47, 64, 79, 112, 127, 128, 200, 850, 1000, 1600];
        if shape.1 == 512 { units.extend([963, 1340, 2048, 3008]); }
        let widest = *units.iter().max().unwrap();
        let (k, n) = (shape.0, shape.1);
        let weights = card.weights(shape)?;
        let owner = matrix("", &weights)?;
        let shared = CoreScratch::with_sms(&library, &[owner], Rows { prefill: 4096, ..Rows::of(widest, Step::Decode, DecodePrograms::Exact) }, sms, TEST)?;
        let bench = Bench { card: &card, input: card.rows(3, widest, k)?, output: Allocation::new(card.device, (widest + 1) * n * 2, TEST)?,
            matrix: CoreMatrix::new(&programs, "", &weights, &shared)?, weights, shared, stream: library.cuda_stream_create()?,
            input_row: k * 2, output_row: n * 2 };
        bench.launch(0, widest, Step::Decode)?;
        bench.drain()?;
        let decoded = values(&card.read(bench.output.buffer, 0, widest * n * 2)?, false);
        for rows in units {
            let scratch = bench.shared.scratch();
            let end = owner.launches(rows, sms).iter().flat_map(|launch| &launch.scratch).map(|plane| plane.1 + plane.2).max().unwrap_or(0);
            let behind = (scratch.bytes - end).min(1 << 20);
            let mut first = Vec::new();
            let mut other = 0;
            let repeats = match rows { ..=128 => 100, 963 | 1340 | 2048 | 3008 => 300, _ => 10 };
            for repeat in 0..repeats {
                // NaN, then large numbers: nothing of it may reach a live row.
                if repeat < 4 {
                    let stale = if repeat % 2 == 0 { [0xc0, 0x7f] } else { [0x80, 0x47] };
                    library.copy_h2d(scratch, &stale.repeat(scratch.bytes / 2))?;
                }
                let unit = bench.step(rows, Step::Prefill)?;
                if repeat < 4 {
                    let stale = if repeat % 2 == 0 { [0xc0, 0x7f] } else { [0x80, 0x47] };
                    ensure!(card.read(scratch, end, behind)?.chunks_exact(2).all(|word| word == stale), "{shape:?}: {rows} rows wrote behind their scratch");
                }
                if repeat == 0 { first = unit; } else { other += usize::from(unit != first); }
            }
            let unit = values(&first, false);
            let worst = (0..rows).map(|row| distance(&unit[row * n..][..n], &decoded[row * n..][..n])).fold(0.0, f64::max);
            let finite = unit.iter().all(|value| value.is_finite());
            let mut beside = 0;
            for _ in 0..repeats {
                bench.clear(rows)?;
                for _ in 0..3 { load.launch(0, busy, Step::Prefill)?; }
                bench.launch(0, rows, Step::Prefill)?;
                beside += usize::from(bench.finish(rows)? != first);
                load.drain()?;
            }
            println!("{shape:?} {rows} rows: worst row {worst:.6} off the decoded one, {other} of {} repeats differ, {beside} of {repeats} under load", repeats - 1);
            other += beside;
            if other > 0 || !finite || !(worst < 0.01) { failed.push(format!("{shape:?} at {rows} rows: {worst:.6} off, {other} repeats differ")); }
        }
        unsafe { library.cuda_stream_destroy(bench.stream)?; }
    }
    unsafe { library.cuda_stream_destroy(load.stream)?; }
    ensure!(failed.is_empty(), "{}", failed.join("\n"));
    Ok(())
}

/// A backbone layer submits its routed experts first and the shared FFN right behind, on another stream. Here every plain 5-bit
/// and 6-bit matrix runs its prefill units behind a layer of a checkpoint's real experts and must give the bits it gives alone.
/// This is the load that brings out a TMA slot refilled while it is still read: SparkInfer before acfab445, tiles of 64 rows.
///
/// Beside the environment of the other tests it needs `CUTEAFD_SNAPSHOT`, an EXL3 checkpoint, and the native library's own
/// `rtx-tp1` expert package.
#[test]
#[ignore = "requires an SM120 GPU with V4.1's own dense-trellis programs, its rtx-tp1 expert package and an EXL3 CUTEAFD_SNAPSHOT"]
fn a_prefill_unit_repeats_beside_the_routed_experts() -> Result<()> {
    check_prefill_beside_experts(v41_routes::Precision::A16)
}

#[test]
#[ignore = "requires SM120 V4.1 A8 programs, rtx-tp1 experts and an EXL3 CUTEAFD_SNAPSHOT"]
fn a_dense_int8_prefill_unit_repeats_beside_the_routed_experts() -> Result<()> {
    check_prefill_beside_experts(v41_routes::Precision::A8)
}

fn check_prefill_beside_experts(precision: v41_routes::Precision) -> Result<()> {
    use crate::families::deepseek_v41::v41_experts::{exl3::execution::Exl3Prefill, exl3_package, local::LocalExpertWave};
    use crate::shared::{experts::rtx::{ExpertInput, Routes, RtxExpertLayer}, memory::LoadStream};
    const REPEATS: usize = 400;
    const EXPERT_ROWS: usize = 1024;
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: as above.
    let library = unsafe {
        NativeLibrary::load_for_experts(std::path::Path::new(&path), cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    };
    let (programs, sms) = (open_programs(&library)?, library.sm_count()?);
    library.cuda_set_device(0)?;
    let card = Card { library: &library, device: Device { library: &library, id: 0 } };
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
    let package = exl3_package(library.artifact_root(), &catalog, 1)?;
    let mut experts = LocalExpertWave::load_exl3_weights(card.device, &catalog, &package, 1, EXPERT_ROWS as u32, 8 << 30, Exl3Prefill::A16)?
        .execution()?;
    // FP8 rows with their K32 scales, six routes a row over all experts.
    let wire = (0..EXPERT_ROWS).flat_map(|row| (0..5280).map(move |i| if i < 5120 {
        let mixed = (row * 5120 + i).wrapping_mul(2_654_435_761) >> 7;
        (0x28 + (mixed % 24) as u8) | ((mixed >> 5) as u8 & 1) << 7
    } else { 127 })).collect::<Vec<u8>>();
    let ids = (0..EXPERT_ROWS * 6).flat_map(|i| ((i / 6 * 37 + i % 6 * 61) as i32 % 384).to_ne_bytes()).collect::<Vec<_>>();
    let routing = (0..EXPERT_ROWS * 6).flat_map(|i| (0.05 + (i % 6) as f32 * 0.04).to_ne_bytes()).collect::<Vec<_>>();
    let routed = [card.plane(&wire)?, card.plane(&ids)?, card.plane(&routing)?];
    let beside = LoadStream { library: &library, raw: library.cuda_stream_create()? };
    let mut failed = Vec::new();
    for shape in SHAPES.into_iter().filter(|shape| !shape.4 && shape.2 >= 5) {
        let mut units = vec![17, 64, 79, 112, 127, 128, 1000];
        if shape.1 == 512 { units.push(3008); }
        let widest = *units.iter().max().unwrap();
        let weights = card.weights(shape)?;
        let rows = Rows::of(4096, Step::Prefill, DecodePrograms::Exact).with_prefill_precision(precision);
        let shared = CoreScratch::with_sms(&library, &[matrix("", &weights)?], rows, sms, TEST)?;
        let bench = Bench { card: &card, input: card.rows(3, widest, shape.0)?, output: Allocation::new(card.device, (widest + 1) * shape.1 * 2, TEST)?,
            matrix: CoreMatrix::new(&programs, "", &weights, &shared)?, weights, shared, stream: library.cuda_stream_create()?,
            input_row: shape.0 * 2, output_row: shape.1 * 2 };
        for rows in units {
            let alone = bench.step(rows, Step::Prefill)?;
            let mut counts = Vec::new();
            // The unit's own rows, as in a layer, and many, whose launch outlasts the unit.
            for expert_rows in [rows.min(EXPERT_ROWS), EXPERT_ROWS] {
                let mut other = 0;
                for _ in 0..REPEATS {
                    bench.clear(rows)?;
                    // SAFETY: the planes outlive the stream, which is drained before the next launch.
                    unsafe {
                        experts.enqueue(0, expert_rows, ExpertInput::Fp8K32(routed[0].buffer.ptr),
                            Routes { ids: routed[1].buffer.ptr, weights: routed[2].buffer.ptr }, beside.raw, &mut || {})?;
                    }
                    bench.launch(0, rows, Step::Prefill)?;
                    other += usize::from(bench.finish(rows)? != alone);
                    unsafe { library.cuda_stream_synchronize(beside.raw)?; }
                }
                counts.push((expert_rows, other));
            }
            println!("{shape:?} {rows} rows: of {REPEATS} repeats beside the routed experts, (expert rows, differing) {counts:?}");
            if counts.iter().any(|count| count.1 > 0) { failed.push(format!("{shape:?} at {rows} rows: {counts:?} of {REPEATS} repeats differ")); }
        }
        unsafe { library.cuda_stream_destroy(bench.stream)?; }
    }
    ensure!(failed.is_empty(), "{}", failed.join("\n"));
    Ok(())
}

/// Two decode lanes replay their graphs side by side while prefill units run on a third stream, for `ROUNDS` rounds. Each owner
/// has its matrices on one scratch. Nothing is drained in between; at the end every output is what it was alone and no counter
/// is left.
#[test]
#[ignore = "requires an SM120 GPU with V4.1's own dense-trellis programs"]
fn two_lanes_and_prefill_leave_no_counters_behind() -> Result<()> {
    const ROUNDS: usize = 2000;
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: as above.
    let library = unsafe { NativeLibrary::load(std::path::Path::new(&path))? };
    let (programs, sms) = (open_programs(&library)?, library.sm_count()?);
    library.cuda_set_device(0)?;
    let card = &Card { library: &library, device: Device { library: &library, id: 0 } };
    // What a backbone layer runs on one RTX.
    let shapes = SHAPES.into_iter().filter(|shape| shape.2 == 5 && shape.3 == 1 && shape.1 != 1152).collect::<Vec<_>>();
    let weights = shapes.iter().map(|&shape| card.weights(shape)).collect::<Result<Vec<_>>>()?;
    let matrices = weights.iter().map(|weights| matrix("", weights)).collect::<Result<Vec<_>>>()?;
    for kind in [DecodePrograms::Fused, DecodePrograms::Exact] {
        struct Owner<'a> { shared: Rc<CoreScratch<'a>>, matrices: Vec<CoreMatrix<'a>>, planes: Vec<[Allocation<'a>; 2]>, stream: *mut c_void, rows: usize }
        let owner = |step: Step, rows: usize| -> Result<Owner<'_>> {
            let shared = CoreScratch::with_sms(&library, &matrices, Rows::of(rows, step, kind), sms, TEST)?;
            Ok(Owner { matrices: weights.iter().map(|weights| CoreMatrix::new(&programs, "", weights, &shared)).collect::<Result<_>>()?, shared,
                planes: shapes.iter().map(|shape| Ok([card.rows(rows as u64, rows, shape.0)?, Allocation::new(card.device, rows * shape.1 * 2, TEST)?]))
                    .collect::<Result<_>>()?, stream: library.cuda_stream_create()?, rows })
        };
        let run = |owner: &Owner<'_>| -> Result<()> {
            owner.shared.begin(owner.stream);
            for ((matrix, weights), [input, output]) in owner.matrices.iter().zip(&weights).zip(&owner.planes) {
                // SAFETY: all planes outlive the streams, which are drained below.
                unsafe { matrix.launch(owner.rows, input.buffer, weights, output.buffer, owner.stream)?; }
            }
            Ok(())
        };
        let drain = |owner: &Owner<'_>| unsafe { library.cuda_stream_synchronize(owner.stream) };
        let outputs = |owner: &Owner<'_>| owner.planes.iter().map(|[_, output]| card.read(output.buffer, 0, output.buffer.bytes)).collect::<Result<Vec<_>>>();
        let owners = [owner(Step::Decode, kind.widest())?, owner(Step::Decode, 7)?, owner(Step::Prefill, PREFILL)?];
        let mut alone = Vec::new();
        for owner in &owners { run(owner)?; drain(owner)?; alone.push(outputs(owner)?); card.counters_are_zero(&owner.shared)?; }
        let mut graphs = Vec::new();
        for lane in &owners[..2] {
            unsafe { library.cuda_graph_begin_capture(lane.stream)?; }
            run(lane)?;
            graphs.push(unsafe { library.cuda_graph_end_capture_topology(lane.stream)? }.0);
        }
        let started = std::time::Instant::now();
        for round in 0..ROUNDS {
            for (lane, &graph) in owners[..2].iter().zip(&graphs) {
                // Now and then an eager step between the replays.
                if round % 10 == 9 { run(lane)? } else { unsafe { library.cuda_graph_launch(graph, lane.stream)? } }
            }
            if round % 4 == 0 { run(&owners[2])?; }
            if round % 200 == 199 { for owner in &owners { drain(owner)?; card.counters_are_zero(&owner.shared)?; } }
        }
        for (owner, alone) in owners.iter().zip(&alone) {
            drain(owner)?;
            card.counters_are_zero(&owner.shared)?;
            ensure!(outputs(owner)? == *alone, "{kind:?}: {} rows differ after {ROUNDS} rounds beside the other owners", owner.rows);
        }
        println!("{kind:?}: {ROUNDS} rounds of two lanes and prefill, {:.1} s", started.elapsed().as_secs_f32());
        for graph in graphs { unsafe { library.cuda_graph_exec_destroy(graph)?; } }
        for owner in &owners { unsafe { library.cuda_stream_destroy(owner.stream)?; } }
    }
    Ok(())
}

/// Exercise both dense sides and the inverse-RoPE quantizer with checkpoint weights. This
/// checks the device kernels only. Generated-row fidelity still gates serving.
#[test]
#[ignore = "requires SM120 V4.1 A8 programs and a MUL1 K5 CUTEAFD_SNAPSHOT"]
fn checkpoint_dense_int8_matches_decode() -> Result<()> {
    use crate::families::deepseek_v41::v41_trellis_core as core;
    use crate::shared::memory::{LoadStream, TEST_ARENA, weight_arena::DeviceWeightArena};
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::wo_a_tables_name;
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::core_layout;
    use cuteafd_loader_placement::{formats::trellis_core::CoreSplit, serving_capacity::WeightArenaLayout};

    const QUERY: &str = "layers.0.attn.wq_a";
    const DOWN: &str = "layers.0.ffn.shared_experts.w2";
    const OUT: &str = "layers.0.attn.wo_a";
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: the operator's or the image's native library.
    let library = unsafe { NativeLibrary::load(std::path::Path::new(&path))? };
    library.cuda_set_device(0)?;
    let programs = open_programs(&library)?;
    let device = Device { library: &library, id: 0 };
    let card = Card { library: &library, device };

    // The second TP2 down-projection shard runs locally, without a collective.
    let mut requests = vec![(wo_a_tables_name(OUT), WO_A_TABLE_BYTES)];
    let mut add = |stem: &str, split, rank, ranks| -> Result<()> {
        let layout = core_layout(&core::projection_from_catalog(&catalog, stem, split)?, rank, ranks)?;
        requests.extend(layout.arena_tensors(stem)?);
        Ok(())
    };
    add(QUERY, CoreSplit::Whole, 0, 1)?;
    add(DOWN, CoreSplit::Input, 1, 2)?;
    for slice in 0..WO_A_SLICES { add(&format!("{OUT}.slice.{slice}"), CoreSplit::Whole, 0, 1)?; }
    let arena = DeviceWeightArena::new(device, WeightArenaLayout::new("test/v41-dense", requests)?, TEST_ARENA)?;
    let query = core::load_module_in(device, &catalog, QUERY, CoreSplit::Whole, 0, 1, Some(&arena), TEST_ARENA)?;
    let down = core::load_module_in(device, &catalog, DOWN, CoreSplit::Input, 1, 2, Some(&arena), TEST_ARENA)?;
    let out = core::load_grouped_wo_a_in(device, &catalog, OUT, Some(&arena), TEST_ARENA)?;

    // Include a one-row tail after the 1024-row wo_a chunk. Vary the angle
    // across rows so reusing the first chunk's frequency offset is observable.
    const MAX: usize = 2049;
    let freqs = card.plane(&(0..MAX * 32).flat_map(|i| {
        let angle = (i / 32 + 7) as f32 * 10000f32.powf(-((i % 32) as f32) / 32.);
        [angle.cos(), angle.sin()].into_iter().flat_map(f32::to_le_bytes)
    }).collect::<Vec<_>>())?;
    let capacity = Rows { prefill: MAX, ..Rows::of(MAX, Step::Decode, DecodePrograms::Exact) }
        .with_prefill_precision(v41_routes::Precision::A8);
    for (stem, plain) in [(QUERY, Some(&query)), (DOWN, Some(&down)), (OUT, None)] {
        let owner = match plain { Some(w) => matrix(stem, w)?, None => out.matrix()? };
        let [n, k] = plain.map_or([8192, 32768], |w| w.shape);
        let shared = CoreScratch::new(&library, &[owner], capacity, TEST)?;
        let projection = match plain {
            Some(w) => CoreMatrix::new(&programs, stem, w, &shared)?,
            None => CoreMatrix::wo_a(&programs, &out, &shared)?,
        };
        let input = card.rows(7, MAX, k)?;
        let output = Allocation::new(device, (MAX + 1) * n * 2, TEST)?;
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let run = |rows, step| -> Result<Vec<u8>> {
            library.copy_h2d(output.buffer, &vec![0xff; output.buffer.bytes])?;
            projection.begin_step(stream.raw, step);
            // SAFETY: all planes are disjoint on device zero, and the stream drops first on error.
            unsafe {
                match plain {
                    Some(w) => projection.launch(rows, input.buffer, w, output.buffer, stream.raw)?,
                    None => projection.launch_wo_a(rows, input.buffer, freqs.buffer, &out, output.buffer, stream.raw)?,
                }
            }
            // SAFETY: the stream is live and belongs to this device.
            unsafe { library.cuda_stream_synchronize(stream.raw)?; }
            card.counters_are_zero(&shared)?;
            let mut bytes = card.read(output.buffer, 0, (rows + 1) * n * 2)?;
            ensure!(bytes[rows * n * 2..].iter().all(|&b| b == 0xff), "{stem}: overrun at {rows}");
            bytes.truncate(rows * n * 2);
            Ok(bytes)
        };
        let reference = run(MAX, Step::Decode)?;
        let decoded = values(&reference, false);
        for rows in [1, 127, 128, 129, 1024, 1025, MAX] {
            let first = run(rows, Step::Prefill)?;
            ensure!(run(rows, Step::Prefill)? == first, "{stem}: A8 changed on repeat at {rows}");
            let mut worst = 0.0f64;
            for (row, (actual, expected)) in values(&first, false).chunks_exact(n).zip(decoded.chunks_exact(n)).enumerate() {
                let off = distance(actual, expected);
                ensure!(off < 0.02, "{stem}: A8 row {row}/{rows} relative L2 {off:.6}");
                worst = worst.max(off);
            }
            println!("{stem} {rows} rows: worst A8 vs decode relative L2 {worst:.6}");
        }
        ensure!(run(MAX, Step::Decode)? == reference, "{stem}: A8 changed subsequent decode");
    }
    Ok(())
}
