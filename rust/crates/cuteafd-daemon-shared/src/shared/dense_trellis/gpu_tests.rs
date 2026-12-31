//! One dense core package on a real GPU, from its files to the rows a layer writes: the storage map's
//! code, the recorded loader, and the decode, A16 prefill and INT8 prefill programs the package binds.
//! The expected rows come from a decoder that shares no code with the engine or the quantizer.
use super::*;
use std::io::Write;
use crate::shared::{checkpoint_read::read_tensor, experts::rtx::dense::DenseLoad, memory::{LoadStream, TEST}};
use cuteafd_loader_placement::{formats::trellis_core::{read_projections, CoreContract, CoreSplit},
    plan::checkpoint::{Checkpoint, CheckpointView, CoreView}};

/// Relative L2 bars: three BF16 roundings (input, rotated input, output), and INT8 steps per (row, K128).
const EXACT_BAR: f64 = 0.005;
const INT8_BAR: f64 = 0.01;
const DECODE_ROWS: usize = 64;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn relative_error(actual: &[u8], dtype: TrellisDType, expected: &[f32]) -> f64 {
    let actual = match dtype {
        TrellisDType::F32 => f32s(actual),
        _ => actual.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect(),
    };
    assert_eq!(actual.len(), expected.len());
    let (error, norm) = actual.iter().zip(expected).fold((0.0, 0.0), |(error, norm), (&a, &e)|
        (error + (f64::from(a) - f64::from(e)).powi(2), norm + f64::from(e).powi(2)));
    (error / norm).sqrt()
}

/// CUTEAFD_DENSE_PACKAGE is a checkpoint folder, opened in the core view CUTEAFD_DENSE_VIEW (default `original`);
/// CUTEAFD_DENSE_ORACLE one with `<stem>.x` (BF16 `[rows, K]`) and `<stem>.y` (F32 `[rows, N]`) for each matrix
/// to run. CUTEAFD_DENSE_CODE is the code every one of them must load as.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAM_MANIFEST, CUTEAFD_DENSE_PACKAGE, CUTEAFD_DENSE_ORACLE, CUTEAFD_DENSE_CODE and one CUDA GPU"]
fn dense_package_rows_match_an_independent_decode() -> Result<()> {
    let var = |key: &str| std::env::var(key).with_context(|| format!("{key} is not set"));
    let library = cuteafd_ffi::test_support::load_sealed_library(var("CUTEAFD_NATIVE_LIB")?.as_ref())?;
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    let programs = library.programs()?.with_manifest(var("CUTEAFD_PROGRAM_MANIFEST")?.as_ref())?;
    let view: CoreView = std::env::var("CUTEAFD_DENSE_VIEW").as_deref().unwrap_or("original").parse().map_err(anyhow::Error::msg)?;
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(var("CUTEAFD_DENSE_PACKAGE")?.as_ref(), view)?)?;
    let oracle = Checkpoint::open(var("CUTEAFD_DENSE_ORACLE")?.as_ref())?;
    let code = var("CUTEAFD_DENSE_CODE")?;
    let features = |name: String| Ok::<_, anyhow::Error>(read_tensor(&oracle, &name)?.info.shape[1]);
    let expected = oracle.tensors.iter().filter_map(|t| t.meta.name.strip_suffix(".x"))
        .map(|stem| Ok((stem.to_owned(), vec![features(format!("{stem}.y"))?, features(format!("{stem}.x"))?])))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let select = |name: &str| name.rsplit_once('.').is_some_and(|(stem, _)| expected.contains_key(stem));
    let projections = read_projections(&checkpoint, &expected, select, |_| Some(CoreContract { family: "test package",
        widths: &[4, 6, 8], split: CoreSplit::Whole, padded_outputs: false, view_varying: true }))?;
    ensure!(!expected.is_empty() && projections.len() == expected.len(), "the package lacks a matrix with expected rows");
    let device = Device { library: &library, id: 0 };
    let dense = DenseLoad::mount(&library);
    for (stem, projection) in &projections {
        let [n, k] = projection.shape;
        let book = projection.codebook.native_name(projection.bits);
        assert_eq!(book, code, "{stem}");
        let (x, y) = (read_tensor(&oracle, &format!("{stem}.x"))?, read_tensor(&oracle, &format!("{stem}.y"))?);
        let total = x.info.shape[0];
        assert_eq!((&x.info.shape, &y.info.shape), (&vec![total, k], &vec![total, n]), "{stem}");
        let y = f32s(&y.bytes);
        let layout = CoreWeightLayout::new(projection, TrellisSide::Output, 0, 1)?;
        let dtype = if DenseTrellisPolicy::from_package_geometry_bits(&programs, k, n, 1, projection.width(), book)?
            .output_program.ends_with("_f32") { TrellisDType::F32 } else { TrellisDType::Bf16 };
        let mut program = Projection::load_geometry_bits(&programs, k, n, 1, projection.width(), book,
            total.max(DECODE_ROWS), dtype)?;
        let head = dtype == TrellisDType::F32;
        if !head { program.program.bind_a8(&programs)?; }
        let bytes = if head { 4 } else { 2 };
        let (input, output) = (Allocation::new(device, total * k * 2, TEST)?, Allocation::new(device, total * n * bytes, TEST)?);
        device.run(|| library.copy_h2d(input.buffer, &x.bytes))?;
        let scratch = |layout: ProjectionScratchLayout| ProjectionLayout { rows: layout.rows, extents: layout.extents }
            .allocate(device, TEST);
        let exact = |rows: usize| scratch(ProjectionScratchLayout::for_exact_core(k, n, rows, program.program.has_fused(),
            book, projection.width())?);
        // Declared after the operands: it drains before any of them is released.
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let weights = layout.load_recorded(device, &checkpoint, &dense, stream.raw)?;
        let run = |label: &str, rows: usize, bar: f64, scratch: &ProjectionScratch<'_>, int8: bool| -> Result<()> {
            let mut actual = vec![0u8; rows * n * bytes];
            device.run(|| {
                library.copy_h2d(output.buffer, &vec![0xffu8; output.buffer.bytes])?;
                if int8 { program.local_a8(rows, input.buffer, &weights, scratch, output.buffer, stream.raw)?; }
                else { program.local(rows, input.buffer, &weights, scratch, output.buffer, stream.raw)?; }
                stream.copy_d2h(&mut actual, Buffer { bytes: rows * n * bytes, ..output.buffer })
            })?;
            let error = relative_error(&actual, dtype, &y[..rows * n]);
            println!("{stem} {book} K{k} N{n} {label} rows={rows} relative error {error:.5} (bar {bar})");
            ensure!(error <= bar, "{stem} {label} at {rows} rows: relative error {error} over {bar}");
            Ok(())
        };
        let decode = exact(DECODE_ROWS.min(total))?;
        for rows in [1, 4, 8, DECODE_ROWS].into_iter().filter(|&rows| rows <= total) { run("decode", rows, EXACT_BAR, &decode, false)?; }
        // Rows taken from the launch before and the live programs give the bits of a launch that rotates for itself.
        let header = Allocation::new(device, 16, TEST)?;
        let launch = |rows: usize, step: InputStep, live: Option<usize>| -> Result<Vec<u8>> {
            let mut actual = vec![0u8; live.unwrap_or(rows) * n * bytes];
            device.run(|| {
                library.copy_h2d(output.buffer, &vec![0xffu8; output.buffer.bytes])?;
                let header = live.map(|live| {
                    let value = cuteafd_ffi::DecodeStepHeader::new(live, rows, false)?;
                    let words = [value.live_rows, value.bucket_rows, value.flags, value.stripe2_live_rows];
                    library.copy_h2d(header.buffer, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
                    anyhow::Ok(cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(header.buffer)?)
                }).transpose()?;
                program.local_from(rows, input.buffer, &weights, &decode, step,
                    cuteafd_ffi::dense_trellis::DispatchStep::Decode, output.buffer, header, stream.raw)?;
                stream.copy_d2h(&mut actual, Buffer { bytes: live.unwrap_or(rows) * n * bytes, ..output.buffer })
            })?;
            Ok(actual)
        };
        for rows in [1, 4, 8, DECODE_ROWS].into_iter().filter(|&rows| rows <= total
            && program.local_rotates_first(rows, false, cuteafd_ffi::dense_trellis::DispatchStep::Decode)) {
            let alone = launch(rows, InputStep::Rotate, None)?;
            ensure!(launch(rows, InputStep::Reuse, None)? == alone, "{stem}: reused rows at {rows}");
            let bucket = DECODE_ROWS.min(total);
            if program.local_rotates_first(bucket, true, cuteafd_ffi::dense_trellis::DispatchStep::Decode) {
                ensure!(launch(bucket, InputStep::Rotate, Some(rows))? == alone, "{stem}: live launch at {rows} of {bucket}");
                ensure!(launch(bucket, InputStep::Reuse, Some(rows))? == alone, "{stem}: live reuse at {rows} of {bucket}");
            }
            println!("{stem} {book} shared input at rows={rows}: equal bits");
        }
        if total > DECODE_ROWS {
            run("A16 prefill", total, EXACT_BAR, &exact(total)?, false)?;
            if let Some(bytes) = program.program.a8_scratch_bytes() {
                let prefill = scratch(ProjectionScratchLayout::new_with_fused(k, n, total, program.program.has_fused())?.with_a8(bytes)?)?;
                run("INT8 prefill", total, INT8_BAR, &prefill, true)?;
            }
        }
    }
    println!("PASS {} modules in {code}", projections.len());
    Ok(())
}

/// The relative error of the outputs `[rows, N]` against rows that repeat `expected`, over all of them and in the
/// worst rotation block of 128 outputs, with that block's start and the row and output of its largest error.
fn block_errors(actual: &[f32], expected: &[f32], n: usize) -> (f64, f64, usize, [usize; 2]) {
    let mut blocks = vec![(0f64, 0f64); n / 128];
    let rows = || actual.chunks_exact(n).zip(expected.chunks_exact(n).cycle());
    for (actual, expected) in rows() {
        for ((block, a), e) in blocks.iter_mut().zip(actual.chunks_exact(128)).zip(expected.chunks_exact(128)) {
            for (&a, &e) in a.iter().zip(e) {
                block.0 += (f64::from(a) - f64::from(e)).powi(2);
                block.1 += f64::from(e).powi(2);
            }
        }
    }
    let ratio = |(error, norm): (f64, f64)| (error / norm).sqrt();
    let all = ratio(blocks.iter().fold((0.0, 0.0), |sum, block| (sum.0 + block.0, sum.1 + block.1)));
    // A NaN counts as the worst.
    let largest = |errors: &mut dyn Iterator<Item = f64>| errors.map(|e| if e.is_nan() { f64::INFINITY } else { e }).enumerate()
        .fold((0, 0.0), |worst, error| if error.1 > worst.1 { error } else { worst });
    let (worst, error) = largest(&mut blocks.into_iter().map(ratio));
    let start = worst * 128;
    let (at, _) = largest(&mut rows().flat_map(|(a, e)| a[start..][..128].iter().zip(&e[start..][..128]))
        .map(|(&a, &e)| (f64::from(a) - f64::from(e)).abs()));
    (all, error, start, [at / 128, start + at % 128])
}

#[test]
fn block_errors_name_the_row_and_output_of_the_largest_error() {
    let expected: Vec<f32> = (0..2 * 256).map(|i| (i % 7) as f32 + 1.0).collect();
    // Six rows that repeat the two expected ones; the first ones of the bad block are right.
    let mut actual = expected.repeat(3);
    assert_eq!(block_errors(&actual, &expected, 256).1, 0.0);
    (actual[3 * 256 + 140], actual[5 * 256 + 200]) = (9.0, 100.0);
    let (all, worst, block, at) = block_errors(&actual, &expected, 256);
    assert!(all > 0.0 && worst > all && (block, at) == (128, [5, 200]), "{all} {worst} {block} {at:?}");
    actual[2 * 256 + 3] = f32::NAN;
    let (_, worst, block, at) = block_errors(&actual, &expected, 256);
    assert_eq!((worst, block, at), (f64::INFINITY, 0, [2, 3]));
}

/// The FITQ 2.0 dense codes CUTEAFD_DENSE_CODES lists, with their markers.
fn asked_codes() -> Result<Vec<(String, usize)>> {
    dense_codes(&std::env::var("CUTEAFD_DENSE_CODES").context("CUTEAFD_DENSE_CODES is not set")?)
}

fn dense_codes(list: &str) -> Result<Vec<(String, usize)>> {
    use cuteafd_loader_io::formats::fitq2::slots::FITQ2_CODE_LADDER;
    list.split([';', ',']).filter(|name| !name.is_empty()).map(|name| {
        // plain8 is a code of the core only, so the routed ladder does not include it.
        let marker = if name == "plain8" { Some(8) } else {
            FITQ2_CODE_LADDER.iter().find_map(|&(kind, marker)| (kind == name).then_some(marker))
        };
        Ok((name.to_owned(), marker.with_context(|| format!("{name} is no FITQ 2.0 dense code"))?))
    }).collect()
}

#[test]
fn dense_codes_takes_every_code_a_core_can_have() {
    use cuteafd_loader_io::formats::exl3_storage::fitq_dense_code;
    let codes = dense_codes(
        "fq0p5;fq0p75;fq1;fq1p25;fq1p5;fq1p75;fq2;fq2p5;fq3;fq3p5;fq4;fq4p5,fq5;fq5p5;fq6;plain8"
    ).unwrap();
    assert_eq!(codes.len(), 16);
    assert!(codes.iter().all(|&(_, marker)| fitq_dense_code(marker)), "{codes:?}");
    for name in ["fq0p25", "packed", "8"] { assert!(dense_codes(name).is_err(), "{name}"); }
}

/// Every FITQ 2.0 dense program of a build in the codes CUTEAFD_DENSE_CODES (such as `fq5p5;fq5`), at the shapes its
/// manifest lists, from staged package bytes to outputs: decode with 16 bits and INT8, both also with live rows where the
/// build has those programs, and both prefills. The expected rows come from the host decoder. Both halves of a matrix
/// with split inputs run on the one card. A program that differs is reported with its largest error, and the others
/// still run.
/// Run it with 24 GB of free host memory and one build's CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAM_MANIFEST.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAM_MANIFEST, CUTEAFD_DENSE_CODES and one CUDA GPU"]
fn fitq2_dense_programs_match_the_host_decoder() -> Result<()> {
    use crate::shared::{fitq2_staging::stage_dense_projections_to_device_arena, memory::weight_arena::DeviceWeightArena};
    use cuteafd_ffi::{dense_trellis::TrellisRoute, DecodeStepHeader, DecodeStepHeaderDeviceRef};
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_outputs, linear_record, open_package, payload_word, signs_record,
        write_package, EVERY_FORM};
    use cuteafd_loader_placement::formats::fitq2::{dense_staging_arena_layout, plan_dense_projection};
    #[derive(Clone, Copy)]
    enum Step { Decode, Prefill, Int8Prefill, Int8Decode }
    const NAME: &str = "model.layers.0.test.weight";
    const PREFILL_ROWS: usize = 4096;
    /// Different input rows; a launch with more repeats them.
    const ROWS: usize = 72;
    const SEEDS: [u32; 2] = [21, 22];

    let var = |key: &str| std::env::var(key).with_context(|| format!("{key} is not set"));
    let library = cuteafd_ffi::test_support::load_sealed_library(var("CUTEAFD_NATIVE_LIB")?.as_ref())?;
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    let programs = library.programs()?.with_manifest(var("CUTEAFD_PROGRAM_MANIFEST")?.as_ref())?;
    let policies = programs.family_metadata("dense_trellis_k6")?["row_policies"].as_array().context("no row policies")?
        .iter().map(DenseTrellisPolicy::parse).collect::<Result<Vec<_>, _>>()?;
    let device = Device { library: &library, id: 0 };
    let (mut checked, wrong) = (0, std::cell::RefCell::new(Vec::<String>::new()));
    for (name, marker) in &asked_codes()? {
        let marker = *marker;
        let book = Exl3Codebook::FitqF32.native_name(marker);
        let width = core_width(marker);
        let shapes = policies.iter().filter(|p| p.codebook == book && p.bits == width).collect::<Vec<_>>();
        ensure!(!shapes.is_empty(), "the build has no dense program in {name}");
        for policy in shapes {
            let label = format!("{name} {} K{} N{} side {}", policy.shape, policy.input, policy.output, policy.side);
            let report = |problem: String| {
                println!("WRONG {label} {problem}");
                wrong.borrow_mut().push(format!("{label} {problem}"));
            };
            let run = || -> Result<()> {
                let (n, k, cards) = (policy.output, policy.input, policy.side);
                // The head returns F32 rows and runs only as many as decode does.
                let head = policy.output_program.ends_with("_f32");
                let rows = if head { DECODE_ROWS } else { PREFILL_ROWS };
                let (package, reference) = (tempfile::tempdir()?, tempfile::tempdir()?);
                let shape = [n, k * cards];
                write_package(package.path(), serde_json::json!({}), vec![
                    ("test.in", -1, signs_record(shape[1], 128, SEEDS[0])),
                    (NAME, 0, linear_record(name, shape, [128, 128], "test.in", SEEDS[1])),
                ], |_| {});
                let manifest = open_package(package.path(), EVERY_FORM)?;
                // Whole numbers below 128: exact in BF16.
                let x: Vec<f32> = (0..ROWS * shape[1]).map(|i| (payload_word(5, i as u32) % 255) as f32 - 127.0).collect();
                let expected = linear_outputs(reference.path(), name, shape, SEEDS, &x)?;

                let dtype = if head { TrellisDType::F32 } else { TrellisDType::Bf16 };
                let load = || Projection::load_geometry_bits(&programs, k, n, cards, width, book, rows, dtype);
                let mut projection = load()?;
                let route = if cards == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
                let live = projection.bind_live(&programs, route, &[DECODE_ROWS], cards == 2).is_empty();
                let mut scratch = ProjectionScratchLayout::for_exact_core(k, n, rows, projection.program.has_fused(), book, width)?;
                let int8 = policy.a8_program.is_some();
                // Once bound, INT8 decode serves every decode launch of its projection: 16-bit decode needs one without it.
                let int8_decode = policy.a8_decode.as_ref().map(|_| -> Result<_> {
                    let mut int8 = load()?;
                    int8.bind_a8_decode(&programs)?;
                    let live = int8.bind_a8_decode_live(&programs, route, &[DECODE_ROWS], cards == 2).is_empty();
                    let (exact, int8_input) = (projection.program.input_program(DispatchStep::Decode), int8.program.input_program(DispatchStep::Decode));
                    ensure!(exact == projection.program.policy().native_input
                        && int8.program.policy().a8_decode.as_ref().is_some_and(|names| int8_input == names.input),
                        "decode runs the wrong programs: {exact} at 16 bits, {int8_input} in INT8");
                    scratch = scratch.clone().with_a8_decode(int8.program.a8_decode_scratch_bytes().context("no INT8 decode scratch")?)?;
                    Ok((int8, live))
                }).transpose()?;
                if int8 {
                    projection.program.bind_a8(&programs)?;
                    scratch = scratch.with_a8(projection.program.a8_scratch_bytes().context("no INT8 scratch")?)?;
                }
                let scratch = ProjectionLayout { rows: scratch.rows, extents: scratch.extents }.allocate(device, TEST)?;
                let mut shares = Vec::new();
                for card in 0..cards {
                    let side = if cards == 2 { TrellisSide::Input } else { TrellisSide::Output };
                    let plan = [plan_dense_projection(&manifest, NAME, side, card, cards, None)?];
                    let arena = DeviceWeightArena::new(device, dense_staging_arena_layout("test/dense", &plan)?, ArenaTag::weights("test/dense"))?;
                    let (mut weights, _) = stage_dense_projections_to_device_arena(device, package.path(), &arena, &plan)?;
                    let weights = weights.remove(&plan[0].stem).context("the matrix was not staged")?;
                    let bytes: Vec<u8> = x.chunks_exact(shape[1]).cycle().take(rows).flat_map(|row| &row[card * k..][..k])
                        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
                    let (input, plane) = (Allocation::new(device, bytes.len(), TEST)?, Allocation::new(device, rows * n * 4, TEST)?);
                    device.run(|| library.copy_h2d(input.buffer, &bytes))?;
                    shares.push((weights, input, plane, arena));
                }
                let output = Allocation::new(device, rows * n * if head { 4 } else { 2 }, TEST)?;
                let header = Allocation::new(device, 16, TEST)?;
                // Declared after the operands: it drains before any of them is released.
                let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };

                // `bucket` rows are launched, of which `live` (if any) count; returns the bytes of those that count.
                let launch = |bucket: usize, live: Option<usize>, step: Step| -> Result<Vec<u8>> {
                    let rows = live.unwrap_or(bucket);
                    device.run(|| library.copy_h2d(output.buffer, &vec![0xff; output.buffer.bytes]))?;
                    let header = live.map(|live| {
                        let value = DecodeStepHeader::new(live, bucket, false)?;
                        let words = [value.live_rows, value.bucket_rows, value.flags, value.stripe2_live_rows];
                        device.run(|| library.copy_h2d(header.buffer, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()))?;
                        anyhow::Ok(DecodeStepHeaderDeviceRef::from_buffer(header.buffer)?)
                    }).transpose()?;
                    let mut actual = vec![0; rows * output.buffer.bytes / scratch.rows];
                    let projection = match (step, &int8_decode) { (Step::Int8Decode, Some((int8, _))) => int8, _ => &projection };
                    if let [(weights, input, ..)] = shares.as_slice() {
                        let (input, output) = (input.buffer, output.buffer);
                        device.run(|| match step {
                            Step::Decode => projection.local_live(bucket, input, weights, &scratch, output, header, stream.raw),
                            Step::Prefill => projection.local_prefill(bucket, input, weights, &scratch, output, stream.raw),
                            Step::Int8Prefill => projection.local_a8(bucket, input, weights, &scratch, output, stream.raw),
                            Step::Int8Decode => projection.local_a8_decode_live(bucket, input, weights, &scratch, output, header, stream.raw),
                        })?;
                    } else {
                        // The sum of both halves, as the cards exchange it, then the output step.
                        let mut sum = Vec::<f32>::new();
                        for (weights, input, plane, _) in &shares {
                            let mut part = vec![0; rows * n * 4];
                            device.run(|| {
                                match step {
                                    Step::Decode | Step::Prefill =>
                                        projection.core_into_live(bucket, input.buffer, weights, &scratch, plane.buffer, header, stream.raw)?,
                                    Step::Int8Prefill => projection.core_a8_into(bucket, input.buffer, weights, &scratch, plane.buffer, stream.raw)?,
                                    Step::Int8Decode =>
                                        projection.core_a8_decode_into_live(bucket, input.buffer, weights, &scratch, plane.buffer, header, stream.raw)?,
                                }
                                stream.copy_d2h(&mut part, Buffer { bytes: rows * n * 4, ..plane.buffer })
                            })?;
                            let part = f32s(&part);
                            if sum.is_empty() { sum = part; } else { sum.iter_mut().zip(part).for_each(|(sum, part)| *sum += part); }
                        }
                        let (weights, _, plane, _) = &shares[0];
                        let bytes: Vec<u8> = sum.iter().flat_map(|v| v.to_le_bytes()).collect();
                        device.run(|| {
                            library.copy_h2d(Buffer { bytes: bytes.len(), ..plane.buffer }, &bytes)?;
                            projection.program.output_live(bucket, plane.buffer, weights.svh.buffer, output.buffer, header, stream.raw)?;
                            Ok(())
                        })?;
                    }
                    let bytes = actual.len();
                    device.run(|| stream.copy_d2h(&mut actual, Buffer { bytes, ..output.buffer }))?;
                    Ok(actual)
                };
                let values = |bytes: &[u8]| -> Vec<f32> {
                    if head { return f32s(bytes); }
                    bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
                };
                let check = |step: &str, actual: &[u8], bar: f64| {
                    let actual = values(actual);
                    let (all, worst, block, [row, at]) = block_errors(&actual, &expected, n);
                    println!("{label} {step} rows={} relative error {all:.5}, worst block {worst:.5} (bar {bar})", actual.len() / n);
                    if worst > bar {
                        report(format!("{step}: relative error {worst} over {bar} at outputs {block}..{}; the largest is row {row} output {at}: {:e}, not {:e}",
                            block + 128, actual[row * n + at], expected[row % ROWS * n + at]));
                    }
                };
                // Decoded rows against the same rows of the launch with DECODE_ROWS.
                let same = |step: String, actual: &[u8], want: &[u8]| {
                    let (actual, want) = (values(actual), values(want));
                    if let Some(at) = (0..actual.len()).find(|&i| actual[i].to_bits() != want[i].to_bits()) {
                        report(format!("{step}: other bits from row {} output {}: {:e}, not {:e}", at / n, at % n, actual[at], want[at]));
                    }
                };
                // How many rows a step decodes must not change a bit of any of them.
                let decoded = launch(DECODE_ROWS, None, Step::Decode)?;
                check("16-bit decode", &decoded, EXACT_BAR);
                let row = decoded.len() / DECODE_ROWS;
                for few in [1, 4, 8, 16, 32, 48] {
                    same(format!("{few} rows"), &launch(few, None, Step::Decode)?, &decoded[..few * row]);
                    if live { same(format!("{few} live rows"), &launch(DECODE_ROWS, Some(few), Step::Decode)?, &decoded[..few * row]); }
                }
                if !head { check("16-bit prefill", &launch(rows, None, Step::Prefill)?, EXACT_BAR); }
                if int8 { check("INT8 prefill", &launch(rows, None, Step::Int8Prefill)?, INT8_BAR); }
                if let Some((_, live)) = int8_decode {
                    // Above DECODE_ROWS the launch has a second stripe.
                    let decoded = launch(2 * DECODE_ROWS, None, Step::Int8Decode)?;
                    check("INT8 decode", &decoded, INT8_BAR);
                    for few in [1, 4, 8, 16, 32, 48, DECODE_ROWS, 96] {
                        same(format!("INT8 decode of {few} rows"), &launch(few, None, Step::Int8Decode)?, &decoded[..few * row]);
                        if live && few <= DECODE_ROWS {
                            same(format!("INT8 decode of {few} live rows"), &launch(DECODE_ROWS, Some(few), Step::Int8Decode)?, &decoded[..few * row]);
                        }
                    }
                }
                let state = |checked: bool| if checked { "checked" } else { "not in this build" };
                println!("{label}: 16-bit decode ran {}, live rows {}, INT8 prefill {}, INT8 decode {}, its live rows {}", policy.native,
                    state(live), state(int8), policy.a8_decode.as_ref().map_or("not in this build", |names| &names.core),
                    state(int8_decode.is_some_and(|(_, live)| live)));
                Ok(())
            };
            if let Err(error) = run() { report(format!("did not run: {error:#}")); }
            checked += 1;
        }
    }
    let wrong = wrong.into_inner();
    ensure!(wrong.is_empty(), "{} problems in {checked} dense shapes:\n{}", wrong.len(), wrong.join("\n"));
    println!("PASS {checked} dense shapes");
    Ok(())
}

/// Every INT8 decode launch of several matrices in a build, in the codes CUTEAFD_DENSE_CODES: each matrix gets the bits
/// of its own launch, which `fitq2_dense_programs_match_the_host_decoder` checks, at every number of rows. The same with
/// the INT8 rows that a matrix in any of the codes left in the scratch, for the stack and for each matrix alone. Same keys.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAM_MANIFEST, CUTEAFD_DENSE_CODES and one CUDA GPU"]
fn fitq2_stacked_int8_decode_has_the_bits_of_single_launches() -> Result<()> {
    use crate::shared::{fitq2_staging::stage_dense_projections_to_device_arena, memory::weight_arena::DeviceWeightArena, prefix::view};
    use cuteafd_ffi::dense_trellis::{A8Stack, A8StackBuffers, A8StackKey};
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, open_package, payload_word, signs_record, write_package, EVERY_FORM};
    use cuteafd_loader_placement::formats::fitq2::{dense_staging_arena_layout, plan_dense_projection};

    let var = |key: &str| std::env::var(key).with_context(|| format!("{key} is not set"));
    let library = cuteafd_ffi::test_support::load_sealed_library(var("CUTEAFD_NATIVE_LIB")?.as_ref())?;
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    let programs = library.programs()?.with_manifest(var("CUTEAFD_PROGRAM_MANIFEST")?.as_ref())?;
    let stacks = programs.family_metadata("dense_trellis_k6")?["a8_decode_stacks"].as_array().context("no stacks in this build")?;
    let device = Device { library: &library, id: 0 };
    let (mut checked, mut reused) = (0, 0);
    for (code, marker) in asked_codes()? {
        let (book, width) = (Exl3Codebook::FitqF32.native_name(marker), core_width(marker));
        let stacks = stacks.iter().filter(|stack| stack["codebook"] == book).collect::<Vec<_>>();
        ensure!(!stacks.is_empty(), "the build has no stack in {code}");
        for stack in stacks {
            let number = |value: &serde_json::Value| value.as_u64().map(|n| n as usize).context("stack record");
            let k = number(&stack["input_features"])?;
            let widths = stack["output_widths"].as_array().context("stack record")?.iter().map(number).collect::<Result<Vec<_>>>()?;
            let (label, total) = (format!("{code} {} K{k} N{widths:?}", stack["stack"]), widths.iter().sum::<usize>());
            let names = (0..widths.len()).map(|i| format!("model.layers.0.test_{i}.weight")).collect::<Vec<_>>();
            let package = tempfile::tempdir()?;
            let records = names.iter().zip(&widths).enumerate()
                .map(|(i, (name, &n))| (name.as_str(), 0, linear_record(&code, [n, k], [128, 128], "test.in", 31 + i as u32)));
            // One matrix in each code, to convert the rows for the others.
            let codes = asked_codes()?;
            let before = codes.iter().map(|(code, _)| format!("model.layers.0.before_{code}.weight")).collect::<Vec<_>>();
            let records = records.chain(before.iter().zip(&codes).map(|(name, (code, _))|
                (name.as_str(), 0, linear_record(code, [widths[0], k], [128, 128], "test.in", 41))));
            write_package(package.path(), serde_json::json!({}),
                [("test.in", -1, signs_record(k, 128, 30))].into_iter().chain(records).collect(), |_| {});
            let manifest = open_package(package.path(), EVERY_FORM)?;
            let plans = names.iter().chain(&before).map(|name| plan_dense_projection(&manifest, name, TrellisSide::Output, 0, 1, None))
                .collect::<Result<Vec<_>>>()?;
            let arena = DeviceWeightArena::new(device, dense_staging_arena_layout("test/stack", &plans)?, ArenaTag::weights("test/stack"))?;
            let (weights, _) = stage_dense_projections_to_device_arena(device, package.path(), &arena, &plans)?;
            let weights = plans.iter().map(|plan| &weights[&plan.stem]).collect::<Vec<_>>();
            let (weights, before) = weights.split_at(names.len());

            let stacked = device.run(|| Ok(A8Stack::load(&programs, A8StackKey::new(k, widths.clone(), width, book)
                .context("stack geometry")?, DECODE_ROWS)?))?;
            let bytes: Vec<u8> = (0..DECODE_ROWS * k).flat_map(|i| (((payload_word(6, i as u32) % 255) as f32 - 127.0).to_bits() >> 16)
                .to_le_bytes().into_iter().take(2)).collect();
            let input = Allocation::new(device, bytes.len(), TEST)?;
            device.run(|| library.copy_h2d(input.buffer, &bytes))?;
            let output = Allocation::new(device, DECODE_ROWS * total * 2, TEST)?;
            let accumulator = Allocation::new(device, DECODE_ROWS * total * 4, TEST)?;
            let scratch = Allocation::new(device, stacked.scratch_bytes(), TEST)?;
            // Declared after the operands: it drains before any of them is released.
            let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
            let read = |buffer: Buffer, bytes: usize| -> Result<Vec<u8>> {
                let mut actual = vec![0; bytes];
                device.run(|| stream.copy_d2h(&mut actual, view(buffer, 0, bytes)?))?;
                Ok(actual)
            };
            let mut alone = Vec::new();
            for (weights, &n) in weights.iter().zip(&widths) {
                let mut single = Projection::load_geometry_bits(&programs, k, n, 1, width, book, DECODE_ROWS, TrellisDType::Bf16)?;
                single.bind_a8_decode(&programs)?;
                let layout = ProjectionScratchLayout::for_exact_core(k, n, DECODE_ROWS, single.program.has_fused(), book, width)?
                    .with_a8_decode(single.program.a8_decode_scratch_bytes().context("no INT8 decode scratch")?)?;
                let own = ProjectionLayout { rows: layout.rows, extents: layout.extents }.allocate(device, TEST)?;
                device.run(|| single.local_a8_decode(DECODE_ROWS, input.buffer, weights, &own, output.buffer, stream.raw))?;
                alone.push(read(output.buffer, DECODE_ROWS * n * 2)?);
            }
            let (payloads, svhs) = (weights.iter().map(|w| w.payload.buffer).collect::<Vec<_>>(), weights.iter().map(|w| w.svh.buffer).collect::<Vec<_>>());
            for rows in [1, 4, 8, 16, 32, 48, DECODE_ROWS] {
                device.run(|| {
                    library.copy_h2d(output.buffer, &vec![0xff; output.buffer.bytes])?;
                    stacked.launch(rows, A8StackBuffers { input: input.buffer, suh: weights[0].suh.buffer, payloads: &payloads, svhs: &svhs,
                        scratch: scratch.buffer, accumulator: accumulator.buffer, output: output.buffer }, stream.raw)?;
                    Ok(())
                })?;
                let joined = read(output.buffer, rows * total * 2)?;
                for (row, joined) in joined.chunks_exact(total * 2).enumerate() {
                    let mut start = 0;
                    for (i, (&n, alone)) in widths.iter().zip(&alone).enumerate() {
                        ensure!(joined[start..][..n * 2] == alone[row * n * 2..][..n * 2], "{label}: matrix {i} has other bits in row {row} of {rows}");
                        start += n * 2;
                    }
                }
            }
            if stacked.reuses_input() {
                for (before, (from, other)) in before.iter().zip(&codes) {
                    let load = |n: usize, marker: usize| -> Result<Projection<'_>> {
                        let mut single = Projection::load_geometry_bits(&programs, k, n, 1, core_width(marker),
                            Exl3Codebook::FitqF32.native_name(marker), DECODE_ROWS, TrellisDType::Bf16)?;
                        single.bind_a8_decode(&programs)?;
                        Ok(single)
                    };
                    let first = load(widths[0], *other)?;
                    let singles = widths.iter().map(|&n| load(n, marker)).collect::<Result<Vec<_>>>()?;
                    let bytes = singles.iter().chain([&first]).filter_map(|single| single.program.a8_decode_scratch_bytes())
                        .chain([stacked.scratch_bytes()]).max().context("no INT8 decode scratch")?;
                    let layout = ProjectionScratchLayout::for_exact_core(k, total, DECODE_ROWS, false, book, width)?.with_a8_decode(bytes)?;
                    let own = ProjectionLayout { rows: layout.rows, extents: layout.extents }.allocate(device, TEST)?;
                    let converted = Allocation::new(device, DECODE_ROWS * widths[0] * 2, TEST)?;
                    for rows in [1, 16, DECODE_ROWS] {
                        device.run(|| {
                            library.copy_h2d(output.buffer, &vec![0xff; output.buffer.bytes])?;
                            first.local_a8_decode(rows, input.buffer, before, &own, converted.buffer, stream.raw)?;
                            stacked.launch_from(rows, A8StackBuffers { input: input.buffer, suh: weights[0].suh.buffer, payloads: &payloads,
                                svhs: &svhs, scratch: own.buffers["a8_decode"], accumulator: accumulator.buffer, output: output.buffer },
                                InputStep::Reuse, stream.raw)?;
                            Ok(())
                        })?;
                        for (row, joined) in read(output.buffer, rows * total * 2)?.chunks_exact(total * 2).enumerate() {
                            let mut start = 0;
                            for (&n, alone) in widths.iter().zip(&alone) {
                                ensure!(joined[start..][..n * 2] == alone[row * n * 2..][..n * 2], "{label}: other bits after {from}, row {row} of {rows}");
                                start += n * 2;
                            }
                        }
                        for (((single, weights), &n), alone) in singles.iter().zip(weights).zip(&widths).zip(&alone) {
                            device.run(|| single.local_a8_decode_from_live(rows, input.buffer, weights, &own, InputStep::Reuse, output.buffer, None, stream.raw))?;
                            ensure!(read(output.buffer, rows * n * 2)? == alone[..rows * n * 2], "{label}: N{n} alone has other bits after {from}, {rows} rows");
                        }
                    }
                }
                reused += 1;
            }
            println!("{label}: equal bits{}", if stacked.reuses_input() { ", also on converted rows" } else { "" });
            checked += 1;
        }
    }
    println!("PASS {checked} stacks, {reused} of them on converted rows");
    Ok(())
}

/// The relative L2 error of every row.
fn row_errors(actual: &[f32], expected: &[f32], columns: usize) -> Vec<f64> {
    assert_eq!(actual.len(), expected.len());
    actual.chunks_exact(columns).zip(expected.chunks_exact(columns)).map(|(actual, expected)| {
        let (error, norm) = actual.iter().zip(expected).fold((0.0, 0.0), |(error, norm), (&a, &e)|
            (error + (f64::from(a) - f64::from(e)).powi(2), norm + f64::from(e).powi(2)));
        (error / norm).sqrt()
    }).collect()
}

/// Matrices as their source has them, in FP8 with block scales, against the same ones rounded to BF16, each by the programs that
/// the engine runs it with (#1666). CUTEAFD_FP8_PACKAGE and CUTEAFD_BF16_PACKAGE have `<stem>.weight`, the first one also
/// `<stem>.weight_scale_inv`; CUTEAFD_FP8_ORACLE has `<stem>.x`, BF16 inputs of `[rows, K]`, and `<stem>.y`, their FP32 products
/// with the source's values. Every row's error of both forms goes to the new file CUTEAFD_FP8_REPORT.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAM_MANIFEST, CUTEAFD_FP8_PACKAGE, CUTEAFD_BF16_PACKAGE, CUTEAFD_FP8_ORACLE, CUTEAFD_FP8_REPORT and one CUDA GPU"]
fn fp8_matrices_are_as_close_to_their_source_as_bf16_ones() -> Result<()> {
    use cuteafd_ffi::{draft_projection::{DraftProjections, ProjectionOutput, ProjectionSchedule}, native_attention::Fp8Projections};
    let var = |key: &str| std::env::var(key).with_context(|| format!("{key} is not set"));
    let library = cuteafd_ffi::test_support::load_sealed_library(var("CUTEAFD_NATIVE_LIB")?.as_ref())?;
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    let programs = library.programs()?.with_manifest(var("CUTEAFD_PROGRAM_MANIFEST")?.as_ref())?;
    let open = |key: &str| Checkpoint::open(var(key)?.as_ref());
    let (fp8, bf16, oracle) = (open("CUTEAFD_FP8_PACKAGE")?, open("CUTEAFD_BF16_PACKAGE")?, open("CUTEAFD_FP8_ORACLE")?);
    let mut report = std::io::BufWriter::new(std::fs::File::create_new(var("CUTEAFD_FP8_REPORT")?)?);
    let stems = oracle.tensors.iter().filter_map(|t| t.meta.name.strip_suffix(".x").map(str::to_owned)).collect::<std::collections::BTreeSet<_>>();
    ensure!(!stems.is_empty(), "no inputs");
    let device = Device { library: &library, id: 0 };
    let header = Allocation::new(device, 16, TEST)?;
    let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
    let mut all = BTreeMap::<(&str, &str), Vec<f64>>::new();
    for stem in &stems {
        let (x, y) = (read_tensor(&oracle, &format!("{stem}.x"))?, read_tensor(&oracle, &format!("{stem}.y"))?);
        let (rows, k, n) = (x.info.shape[0], x.info.shape[1], y.info.shape[1]);
        ensure!(rows <= DECODE_ROWS && y.info.shape[0] == rows, "{stem}: {rows} rows");
        let y = f32s(&y.bytes);
        let name = format!("{stem}.weight");
        let [weight, scales, rounded] = [read_tensor(&fp8, &name)?, read_tensor(&fp8, &format!("{name}_scale_inv"))?, read_tensor(&bf16, &name)?];
        ensure!(weight.bytes.len() == n * k && scales.bytes.len() == n.div_ceil(128) * k.div_ceil(128) * 4 && rounded.bytes.len() == n * k * 2, "{name}");
        let prefill = Fp8Projections::load_scheduled_base_only(&programs, &[(k, n)], 4096, ProjectionOutput::Bf16, ProjectionSchedule::Static)?;
        let mut decode = Fp8Projections::load_decode_base_only(&programs, &[(k, n)], DECODE_ROWS, ProjectionOutput::Bf16)?;
        let mut plain = DraftProjections::load_base_only(&programs, &[(k, n)], 4096)?;
        ensure!(decode.bind_live(&programs).is_empty() && plain.bind_live(&programs).is_empty(), "no live twins for K{k} N{n}");
        let on_card = |bytes: &[u8]| -> Result<_> {
            let owner = Allocation::new(device, bytes.len(), TEST)?;
            device.run(|| library.copy_h2d(owner.buffer, bytes))?;
            Ok(owner)
        };
        // A decode step has the rows of its bucket, and the count says which of them are its own.
        let mut padded = x.bytes.clone();
        padded.resize(DECODE_ROWS * k * 2, 0);
        let (input, weight, scales, rounded) = (on_card(&padded)?, on_card(&weight.bytes)?, on_card(&scales.bytes)?, on_card(&rounded.bytes)?);
        let scratch = Allocation::new(device, prefill.scratch_bytes(k, n)?.max(decode.scratch_bytes(k, n)?), TEST)?;
        let output = Allocation::new(device, DECODE_ROWS * n * 2, TEST)?;
        let count = cuteafd_ffi::DecodeStepHeader::new(rows, DECODE_ROWS, false)?;
        let words = [count.live_rows, count.bucket_rows, count.flags, count.stripe2_live_rows];
        device.run(|| library.copy_h2d(header.buffer, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()))?;
        let live = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(header.buffer)?.live_rows_ptr();
        for form in ["fp8", "bf16"] {
            for phase in ["prefill", "decode"] {
                let mut actual = vec![0u8; rows * n * 2];
                device.run(|| {
                    library.copy_h2d(output.buffer, &vec![0xffu8; output.buffer.bytes])?;
                    let (x, w, out) = (input.buffer.ptr.cast_const(), if form == "fp8" { weight.buffer } else { rounded.buffer }, output.buffer);
                    // SAFETY: every buffer is an allocation of this device that outlives the copy below, which waits for the stream.
                    unsafe {
                        match (form, phase) {
                            ("fp8", "prefill") => prefill.launch(x, w.ptr, scales.buffer.ptr, out, scratch.buffer, rows, k, n, stream.raw)?,
                            ("fp8", _) => decode.launch_live(x, w.ptr, scales.buffer.ptr, out, scratch.buffer, DECODE_ROWS, k, n, live, stream.raw)?,
                            (_, "prefill") => plain.launch_checked(x, w.ptr, out, rows, k, n, stream.raw)?,
                            _ => plain.launch_live(x, w.ptr, out, DECODE_ROWS, k, n, live, stream.raw)?,
                        }
                    }
                    stream.copy_d2h(&mut actual, Buffer { bytes: rows * n * 2, ..output.buffer })
                })?;
                let actual = actual.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect::<Vec<_>>();
                let errors = row_errors(&actual, &y, n);
                writeln!(report, "{}", serde_json::json!({"stem": stem, "form": form, "phase": phase, "errors": errors}))?;
                ensure!(errors.iter().all(|error| error.is_finite()), "{stem} {form} {phase}: {errors:?}");
                all.entry((form, phase)).or_default().extend(errors);
            }
        }
        // What the output's own BF16 costs, whatever the matrix.
        let best = y.iter().map(|value| f32::from_bits(u32::from(crate::shared::activation_trace::bf16_rne(value.to_bits())) << 16)).collect::<Vec<_>>();
        all.entry(("rounded product", "")).or_default().extend(row_errors(&best, &y, n));
    }
    report.flush()?;
    for ((form, phase), errors) in &mut all {
        errors.sort_unstable_by(f64::total_cmp);
        println!("{form} {phase}: {} rows of {} matrices, median {:.6}, worst {:.6}", errors.len(), stems.len(), errors[errors.len() / 2], errors[errors.len() - 1]);
    }
    let worst = |form, phase| all[&(form, phase)].last().copied().unwrap();
    for phase in ["prefill", "decode"] { ensure!(worst("fp8", phase) <= EXACT_BAR, "FP8 {phase}: a row with an error of {}", worst("fp8", phase)); }
    Ok(())
}
