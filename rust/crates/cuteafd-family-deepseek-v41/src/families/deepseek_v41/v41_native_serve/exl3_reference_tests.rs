//! One dense block at a time: an EXL3 quant against the official checkpoint it was made from. Both go through the
//! production loaders and waves with the same rows, so a swapped slice or rank, or a rotation applied at the wrong
//! place, stands far outside the quantization error that each test prints.
//!
//! `CUTEAFD_SNAPSHOT` is the quant and `CUTEAFD_REFERENCE_SNAPSHOT` the official checkpoint.
use crate::families::deepseek_v41::{v41_attention_output::AttentionOutputWeights,
    v41_backbone_shared::{tp2, BackboneSharedWeights}, v41_tensors::f32_to_bf16_rne, v41_trellis_core::open_programs};
use crate::shared::memory::device::{Allocation, Device, Stream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{read_official_v41_catalog, OfficialV41Catalog};
use std::rc::Rc;

/// The prefill unit of a two-card start.
const CAPACITY: u32 = 2048;
/// One decode row, one row more than a whole number of 128-row tiles would need, a full unit.
const ROWS: [u32; 3] = [1, 136, CAPACITY];
/// Relative L2 error: far above K5 quantization, far below what a wiring error gives.
const QUANTIZED: f64 = 0.2;
const MISWIRED: f64 = 0.5;

fn setup() -> Result<(NativeLibrary, OfficialV41Catalog, OfficialV41Catalog)> {
    let open = |name: &str| -> Result<OfficialV41Catalog> {
        read_official_v41_catalog(std::path::Path::new(&std::env::var(name).with_context(|| name.to_owned())?))
    };
    // SAFETY: the operator names the installed native library.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    let (quant, official) = (open("CUTEAFD_SNAPSHOT")?, open("CUTEAFD_REFERENCE_SNAPSHOT")?);
    ensure!(!quant.exl3_core().is_empty() && official.exl3_core().is_empty(), "need an EXL3 quant and its official source");
    Ok((library, quant, official))
}

fn noise(values: usize, scale: impl Fn(usize) -> f32) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..values).flat_map(|i| {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        f32_to_bf16_rne(((state >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale(i)).to_ne_bytes()
    }).collect()
}

fn read(device: Device<'_>, buffer: CuteafdDeviceBuffer) -> Result<Vec<f32>> {
    let mut bytes = vec![0; buffer.bytes];
    device.run(|| device.library.copy_d2h_quiescent(&mut bytes, buffer))?;
    Ok(bytes.chunks_exact(2).map(|v| f32::from_bits(u32::from(u16::from_ne_bytes([v[0], v[1]])) << 16)).collect())
}

fn error(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (off, all) = actual.iter().zip(expected).fold((0f64, 0f64), |(off, all), (&a, &e)|
        (off + f64::from(a - e).powi(2), all + f64::from(e).powi(2)));
    assert!(all > 0.0 && off.is_finite(), "reference is zero or the output is not finite");
    (off / all).sqrt()
}

#[test]
#[ignore = "requires an RTX PRO 6000, CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT and CUTEAFD_REFERENCE_SNAPSHOT"]
fn exl3_attention_output_follows_the_official_checkpoint() -> Result<()> {
    let (library, quant, official) = setup()?;
    let programs = open_programs(&library)?;
    let device = Device { library: &library, id: 0 };
    // Heads are 512 wide and only their last 64 values rotate: make those dominate.
    let input = noise(CAPACITY as usize * 32768, |i| if i % 512 >= 448 { 4.0 } else { 1.0 });
    // Layers 0 and 1 rotate with base 10000, the rest with 160000.
    for layer in [0, 1, 2, 19, 20, 39] {
        let load = |catalog: &OfficialV41Catalog, programs| device.own(|| AttentionOutputWeights::load_in_with_programs(&library,
            catalog, layer, usize::MAX, 1 << 20, false, None, programs));
        let (expected, actual) = (load(&official, None)?, load(&quant, Some(&programs))?);
        let mut waves = [device.own(|| expected.wave(CAPACITY, usize::MAX))?, device.own(|| actual.wave(CAPACITY, usize::MAX))?];
        for rows in ROWS {
            let mut run = |wave: usize, step: u64| -> Result<[Vec<f32>; 2]> {
                let wave = &mut waves[wave];
                let positions: Vec<u8> = (0..u64::from(rows)).flat_map(|row| ((step + row * 7919) % 1_000_000).to_ne_bytes()).collect();
                let bytes = rows as usize * 65536;
                device.run(|| {
                    library.copy_h2d(CuteafdDeviceBuffer { bytes, ..wave.input() }, &input[..bytes])?;
                    library.copy_h2d(CuteafdDeviceBuffer { bytes: positions.len(), ..wave.positions() }, &positions)
                })?;
                // SAFETY: both copies are complete and nothing else uses the wave.
                let output = device.run(|| unsafe { wave.execute(rows) })?;
                Ok([read(device, output.grouped)?, read(device, output.projected)?])
            };
            let (want, got, elsewhere) = (run(0, 65_537)?, run(1, 65_537)?, run(1, 3)?);
            // What exchanged slices of `wo_a` would give: every slice writes 1024 of the 8192 values.
            let exchanged: Vec<f32> = got[0].chunks_exact(8192).flat_map(|row| row[1024..].iter().chain(&row[..1024]).copied()).collect();
            let (grouped, projected) = (error(&got[0], &want[0]), error(&got[1], &want[1]));
            let (moved, exchanged) = (error(&elsewhere[0], &want[0]), error(&exchanged, &want[0]));
            println!("layer {layer} rows {rows}: wo_a {grouped:.4}, wo_b {projected:.4}; other positions {moved:.4}, exchanged slices {exchanged:.4}");
            ensure!(grouped < QUANTIZED && projected < QUANTIZED, "layer {layer}, {rows} rows: EXL3 attention output differs");
            ensure!(moved > MISWIRED && exchanged > MISWIRED, "layer {layer}, {rows} rows: the comparison cannot see a wiring error");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires two RTX PRO 6000, CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT and CUTEAFD_REFERENCE_SNAPSHOT"]
fn split_exl3_shared_experts_follow_the_official_checkpoint() -> Result<()> {
    let (library, quant, official) = setup()?;
    let programs = open_programs(&library)?;
    library.cuda_set_device(0)?;
    let devices = [0, 1].map(|id| Device { library: &library, id });
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let input = noise(CAPACITY as usize * 5120, |_| 1.0);
    // A wave finds its layer by position, so both cards hold every layer, as in serving.
    let half = |device| anyhow::Ok(Rc::new((0..40).map(|layer| tp2::Weights::load_in_with_programs(device, &quant, layer, usize::MAX,
        None, Some(&programs))).collect::<Result<Vec<_>>>()?));
    let mut split = tp2::Wave::new([half(devices[0])?, half(devices[1])?], CAPACITY)?;
    for layer in [0, 2, 20, 39] {
        let expected = devices[0].own(|| BackboneSharedWeights::load_in_with_programs(&library, &official, layer, usize::MAX,
            1 << 20, None, None))?;
        let mut reference = devices[0].own(|| expected.wave(CAPACITY, usize::MAX))?;
        let rank = |device| Allocation::new(device, input.len(), crate::shared::memory::TEST);
        let inputs = [rank(devices[0])?, rank(devices[1])?];
        for plane in &inputs { plane.device.run(|| library.copy_h2d(plane.buffer, &input))?; }
        let producers = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        for rows in ROWS {
            let bytes = rows as usize * 10240;
            // SAFETY: every copy is complete and nothing else uses the waves.
            let want = devices[0].run(|| unsafe {
                library.copy_h2d(CuteafdDeviceBuffer { bytes, ..reference.input() }, &input[..bytes])?;
                reference.execute(rows)
            })?.values;
            let want = read(devices[0], want)?;
            for destination in 0..2 {
                let values = runtime.block_on(unsafe { split.execute(layer, rows, destination, inputs.each_ref().map(|plane| plane.buffer),
                    producers.each_ref()) })?;
                let off = error(&read(devices[destination], CuteafdDeviceBuffer { bytes, ..values })?, &want);
                println!("layer {layer} rows {rows} card {destination}: split shared experts {off:.4}");
                ensure!(off < QUANTIZED, "layer {layer}, {rows} rows on card {destination}: split EXL3 shared experts differ");
            }
        }
    }
    Ok(())
}
