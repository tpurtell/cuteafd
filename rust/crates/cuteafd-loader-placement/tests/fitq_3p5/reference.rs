//! Independent CPU reference for fitq_q2k3p5. Source: GPTQModel 81a86d202,
//! docs/exl3-fitq-layout.md §§1–4. This test has no serving registration.
use std::{fs, path::PathBuf};

#[path = "half.rs"]
mod half;

const MARKER: i32 = 10235;
pub(crate) const K1: [u32; 4] = [0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37];
const TILE_BYTES: usize = 112;
pub(crate) const K0: [u32; 4] = [0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423];

// The 3.5-bit physical word order lives here. Return logical streams in bit order.
pub(crate) fn streams(tile: &[u8; TILE_BYTES]) -> ([u32; 12], [u32; 16]) {
    let word = |i: usize| u32::from_le_bytes(tile[4 * i..4 * i + 4].try_into().unwrap());
    (
        std::array::from_fn(word),
        std::array::from_fn(|i| word(12 + i)),
    )
}

fn codes(tile: &[u8; TILE_BYTES]) -> [u8; 256] {
    let (coarse, fine) = streams(tile);
    let mut q = [0; 256];
    for t in 0..64 {
        // Read the ring bit by bit, including the three wraparound windows.
        let mut state = 0u32;
        for k in 0..24 {
            let pos = (384 + 6 * t + k - 18) % 384;
            state = (state << 1) | ((coarse[pos / 32] >> (31 - pos % 32)) & 1);
        }
        let product = state.wrapping_mul(K0[t % 4]);
        for v in 0..4 {
            let a = (product >> (8 * v)) as u8;
            let f = (fine[t / 4] >> (8 * v + 2 * (t % 4))) as u8 & 3;
            q[4 * t + v] = (a & 15) + (a >> 4) + 4 * f;
        }
    }
    q
}

// Published Qwen4 K3 and K4 controls, sections 3.5 and 3.2. Both
// use Q3's 32-bit window, with different coarse and fine word order.
fn q3_codes(marker: i32, tile: &[u8]) -> [u8; 256] {
    let word = |i: usize| u32::from_le_bytes(tile[4 * i..4 * i + 4].try_into().unwrap());
    let coarse = |j: usize| {
        word(match marker {
            1033 => 3 * (j / 2) + 2 * (j % 2),
            4 => 2 * j,
            _ => unreachable!(),
        })
    };
    let mut q = [0; 256];
    for t in 0..64 {
        let (j, i) = (t / 4, t % 4);
        let pair = (u64::from(coarse((j + 15) % 16)) << 32) | u64::from(coarse(j));
        let state = (pair >> (8 * (3 - i))) as u32;
        let a = state.wrapping_mul(K0[i]);
        let b = state.wrapping_mul(K1[i]);
        let (fine, mask, delta) = match marker {
            1033 => (word(3 * (t / 8) + 1) >> (t % 8), 1, 8),
            4 => (word(2 * j + 1) >> (2 * i), 3, 4),
            _ => unreachable!(),
        };
        for v in 0..4 {
            let nibble = |value: u32| ((value >> (8 * v)) & 15) as u8;
            q[4 * t + v] = nibble(a) + nibble(a >> 4) + nibble(b) + delta * (nibble(fine) & mask);
        }
    }
    q
}

fn coordinates(p: usize) -> (usize, usize) {
    let r = 8 * ((p >> 1) & 1) + 2 * ((p >> 3) & 3) + (p & 1);
    let c = 8 * ((p >> 2) & 1) + (p >> 5);
    (r, c)
}

pub(crate) fn decode(marker: i32, tiles: &[u8], inputs: usize, scales: &[f32]) -> Vec<f32> {
    let (bytes, centre, unit) = match marker {
        half::Q3 => (80, 22.5, 0x3e05617a),
        10345 => (144, 28.5, 0x3dfce181),
        1035 => (160, 114.5, 0x3d073d59),
        10355 => (176, 97.5, 0x3d1ddc2b),
        half::SYAV => (80, 32347.0 / 256.0, 0x3ca84241),
        MARKER => (TILE_BYTES, 21.0, 0x3e14f4b8),
        1033 => (96, 26.5, 0x3df515b1),
        4 => (128, 28.5, 0x3df62acf),
        _ => panic!("unsupported reference marker {marker}"),
    };
    let outputs = scales.len();
    assert!(inputs > 0 && outputs > 0 && inputs % 16 == 0 && outputs % 16 == 0);
    assert!(scales.iter().all(|&s| s.is_finite() && s > 0.0));
    assert_eq!(tiles.len(), (inputs / 16) * (outputs / 16) * bytes);
    let mut wr = vec![f32::NAN; inputs * outputs];
    for (tile_idx, tile) in tiles.chunks_exact(bytes).enumerate() {
        let ti = tile_idx / (outputs / 16);
        let tj = tile_idx % (outputs / 16);
        let values = if marker == MARKER {
            codes(tile.try_into().unwrap())
        } else if matches!(marker, half::Q3 | half::SYAV | 10345 | 1035 | 10355) {
            half::codes(marker, tile)
        } else {
            q3_codes(marker, tile)
        };
        for (p, q) in values.into_iter().enumerate() {
            let (r, c) = coordinates(p);
            let col = tj * 16 + c;
            let unit = f32::from_bits(unit);
            let value = (f32::from(q) - centre) * unit;
            wr[(ti * 16 + r) * outputs + col] = value * scales[col];
        }
    }
    wr
}

// Normalized Sylvester butterflies. Stride selects an input column or
// output row. Scaling once per block fixes this reference's summation order.
fn hadamard(data: &mut [f32], width: usize, stride: usize) {
    assert!(width >= 128 && width.is_power_of_two());
    let mut half = 1;
    while half < width {
        for start in (0..width).step_by(2 * half) {
            for i in start..start + half {
                let (a, b) = (i * stride, (i + half) * stride);
                let (x, y) = (data[a], data[b]);
                data[a] = x + y;
                data[b] = x - y;
            }
        }
        half *= 2;
    }
    let scale = (width as f32).sqrt().recip();
    for i in 0..width {
        data[i * stride] *= scale;
    }
}

pub(crate) fn rotate(w: &mut [f32], suh: &[f32], svh: &[f32], rin: usize, rout: usize) {
    let (inputs, outputs) = (suh.len(), svh.len());
    assert_eq!(w.len(), inputs * outputs);
    assert!(inputs % rin == 0 && outputs % rout == 0);
    assert!(suh.iter().all(|&v| v.abs() == 1.0));
    assert!(svh.iter().all(|&v| matches!(v, -1.0 | 0.0 | 1.0)));
    for first in (0..inputs).step_by(rin) {
        for col in 0..outputs {
            hadamard(&mut w[first * outputs + col..], rin, outputs);
        }
    }
    for (row, &input) in w.chunks_exact_mut(outputs).zip(suh) {
        for block in row.chunks_exact_mut(rout) {
            hadamard(block, rout, 1);
        }
        for (value, &output) in row.iter_mut().zip(svh) {
            *value = (*value * input) * output;
        }
    }
}

pub(crate) fn samples(name: &str) -> Vec<u8> {
    let root = if name.starts_with("matrix.") || name == "index.json" {
        PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap())
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fitq_3p5/goldens")
    };
    fs::read(root.join(name)).unwrap()
}

pub(crate) fn halves(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    raw.chunks_exact(2)
        .map(|bytes| {
            let h = u16::from_le_bytes(bytes.try_into().unwrap());
            let exponent = (h >> 10) & 31;
            let mantissa = h & 1023;
            assert_ne!(exponent, 31, "nonfinite binary16");
            let magnitude = if exponent == 0 {
                f32::from(mantissa) * f32::from_bits((127 - 24) << 23)
            } else {
                f32::from_bits(((u32::from(exponent) + 112) << 23) | (u32::from(mantissa) << 13))
            };
            if h >> 15 == 0 { magnitude } else { -magnitude }
        })
        .collect()
}

fn floats(name: &str) -> Vec<f32> {
    let raw = samples(name);
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn exact(actual: &[f32], name: &str) {
    let expected = floats(name);
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name} index {i}");
    }
    println!("{name}: {} bit-exact f32 values", actual.len());
}

#[test]
fn tensor_core_order_is_bijective() {
    let mut seen = [false; 256];
    for p in 0..256 {
        let (r, c) = coordinates(p);
        assert!(r < 16 && c < 16 && !seen[16 * r + c]);
        seen[16 * r + c] = true;
    }
}

#[test]
fn reference_tiles() {
    let raw = samples("tiles.trellis.i16");
    let expected = samples("tiles.q.u8");
    assert_eq!(raw.len(), 16 * TILE_BYTES);
    assert_eq!(expected.len(), 4096);
    for (i, tile) in raw.chunks_exact(TILE_BYTES).enumerate() {
        assert_eq!(
            codes(tile.try_into().unwrap()).as_slice(),
            &expected[i * 256..(i + 1) * 256],
            "tile {i}"
        );
    }
    println!("16 tiles: 4096 bit-exact integer codes");
    let wr = decode(MARKER, &raw, 32, &halves(&samples("tiles.srow.f16")));
    exact(&wr, "tiles.rotated.f32");
}

#[test]
#[ignore = "requires FITQ_3P5_SAMPLES from the reference encoder"]
fn encoded_matrix() {
    // Sign-record row widths in the supplied index.json.
    check_matrix(256, 256, [256, 128], |suffix| {
        let dtype = match suffix {
            "fitq" => "i32",
            "trellis" => "i16",
            _ => "f16",
        };
        samples(&format!("matrix.{suffix}.{dtype}"))
    });
}

// The package harness supplies only the validated stored ranges. Expected
// values remain independent of the package reader.
pub(crate) fn check_matrix(
    inputs: usize,
    outputs: usize,
    [rin, rout]: [usize; 2],
    read: impl Fn(&str) -> Vec<u8>,
) {
    let marker = i32::from_le_bytes(read("fitq").try_into().unwrap());
    let scales = halves(&read("fitq_srow"));
    assert_eq!(scales.len(), outputs);
    let mut w = decode(marker, &read("trellis"), inputs, &scales);
    exact(&w, "matrix.rotated.f32");
    let suh = halves(&read("suh"));
    let svh = halves(&read("svh"));
    assert_eq!((inputs, outputs), (256, 256));
    assert_eq!((suh.len(), svh.len()), (inputs, outputs));
    assert!(svh[192..].iter().all(|&s| s == 0.0));
    rotate(&mut w, &suh, &svh, rin, rout);
    let expected = floats("matrix.weight.f32");
    let source = floats("matrix.source.f32");
    assert_eq!(w.len(), expected.len());
    assert_eq!(source.len(), 192 * 256);
    let (mut changed, mut max_abs, mut delta, mut norm) = (0usize, 0f64, 0f64, 0f64);
    let (mut source_error, mut source_norm) = (0f64, 0f64);
    for (i, (&a, &b)) in w.iter().zip(&expected).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        if i % 256 >= 192 {
            assert_eq!((a, b), (0.0, 0.0));
            continue;
        }
        changed += usize::from(a.to_bits() != b.to_bits());
        let (x, y) = (f64::from(a), f64::from(b));
        max_abs = max_abs.max((x - y).abs());
        delta += (x - y).powi(2);
        norm += y * y;
        let z = f64::from(source[(i % 256) * 256 + i / 256]);
        source_error += (x - z).powi(2);
        source_norm += z * z;
    }
    let rel = (delta / norm).sqrt();
    println!(
        "rotation: active={} bitwise_mismatches={changed} max_abs={max_abs:e} rms={:e} relative_l2={rel:e} padded_zero={} source_relative_squared_error={:.12}",
        source.len(),
        (delta / source.len() as f64).sqrt(),
        w.len() - source.len(),
        source_error / source_norm
    );
    assert!((source_error / source_norm - 0.012171902863).abs() < 1e-6);
    // Local regression bound for this sample, independent of serving policy.
    assert!(
        rel < 1e-5,
        "rotation differs from reference beyond fp32 summation noise"
    );
}
