//! One dense core package on a real GPU, from its files to the rows a layer writes: the storage map's
//! code, the recorded loader, and the decode, A16 prefill and INT8 prefill programs the package binds.
//! The expected rows come from a decoder that shares no code with the engine or the quantizer.
use super::*;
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
        widths: &[4, 6, 8], split: CoreSplit::Whole, padded_outputs: false, view_varying: true, wide_inputs: true }))?;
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
        let dtype = if DenseTrellisPolicy::from_package_rotated(&programs, k, n, 1, projection.width(), book,
            projection.rotation)?
            .output_program.ends_with("_f32") { TrellisDType::F32 } else { TrellisDType::Bf16 };
        let mut program = Projection::load_rotated(&programs, k, n, 1, projection.width(), book, projection.rotation,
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
                if int8 { program.local_a8(rows, input.buffer, &weights, scratch, false, output.buffer, stream.raw)?; }
                else { program.local(rows, input.buffer, &weights, scratch, output.buffer, stream.raw)?; }
                stream.copy_d2h(&mut actual, Buffer { bytes: rows * n * bytes, ..output.buffer })
            })?;
            let error = relative_error(&actual, dtype, &y[..rows * n]);
            println!("{stem} {book} K{k} N{n} rotation {} {label} rows={rows} relative error {error:.5} (bar {bar})",
                projection.rotation);
            ensure!(error <= bar, "{stem} {label} at {rows} rows: relative error {error} over {bar}");
            Ok(())
        };
        let decode = exact(DECODE_ROWS.min(total))?;
        for rows in [1, 4, 8, DECODE_ROWS].into_iter().filter(|&rows| rows <= total) { run("decode", rows, EXACT_BAR, &decode, false)?; }
        // Rows taken from the launch before, rows rotated beside the routed experts' mix, and the live programs give the
        // bits of a launch that rotates for itself.
        let (mixed, header) = (Allocation::new(device, total * k * 2, TEST)?, Allocation::new(device, 16, TEST)?);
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
            if program.has_input_mix() {
                ensure!(launch(rows, InputStep::RotateAndMix(mixed.buffer), None)? == alone, "{stem}: mixing launch at {rows}");
            }
            let bucket = DECODE_ROWS.min(total);
            if program.local_rotates_first(bucket, true, cuteafd_ffi::dense_trellis::DispatchStep::Decode) {
                ensure!(launch(bucket, InputStep::Rotate, Some(rows))? == alone, "{stem}: live launch at {rows} of {bucket}");
                ensure!(launch(bucket, InputStep::Reuse, Some(rows))? == alone, "{stem}: live reuse at {rows} of {bucket}");
            }
            println!("{stem} {book} rotation {} shared input at rows={rows}: equal bits", projection.rotation);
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
