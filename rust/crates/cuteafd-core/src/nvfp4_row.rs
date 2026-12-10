//! The row-scaled NVFP4 partial reply record, and its CPU reference codec.
//!
//! A Spark that cannot sum its routed experts (a per-expert norm follows the
//! reply) returns one record per expert. Such a partial can be arbitrarily
//! small, and plain NVFP4's E4M3 block scale has full mantissas only down to
//! 2^-6 and nothing below 2^-9. The record adds one row scale:
//!
//! ```text
//! [width / 2]   E2M1 values, two per byte, low nibble first
//! [width / 16]  one E4M3 scale per 16 values
//! [16]          the row scale as little-endian F32, then 12 zero bytes
//! ```
//!
//! `value = E2M1 * E4M3 scale * row scale`. The row scale is the power of two
//! `2^(e - 10)` for a row maximum in `[2^e, 2^(e + 1))`, with the biased
//! exponent clamped to `1..=253`, and `0.0` for an all-zero row. Dividing by it
//! is exact and puts the row maximum in `[1024, 2048)`, so every block scale is
//! at most 352 and the only rounding is NVFP4's own: the error of a row
//! relative to its size does not depend on that size.
//!
//! The kernels are SparkInfer's `expert_partial` writer and `_tp_partials`
//! reader (format `nvfp4r`). This module is the byte-exact reference they are
//! tested against, not a serving path.

/// The row scale and its zero padding, which keep the record 16-byte aligned.
pub const ROW_SCALE_BYTES: usize = 16;
const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const SCALE_FLOOR: f32 = 1.0 / 512.0;

/// Bytes of one `width`-wide record (`8192` -> `4624`), or `None` unless
/// `width` is a positive multiple of 1024 (the writer's block geometry).
pub const fn record_bytes(width: usize) -> Option<usize> {
    if width == 0 || width % 1024 != 0 {
        return None;
    }
    Some(width / 2 + width / 16 + ROW_SCALE_BYTES)
}

/// The row scale for a row maximum (`amax >= 0`).
pub fn row_scale(amax: f32) -> f32 {
    if amax.to_bits() == 0 {
        return 0.0;
    }
    let exponent = ((amax.to_bits() >> 23) & 255) as i32 - 10;
    f32::from_bits((exponent.clamp(1, 253) as u32) << 23)
}

fn e4m3(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    }
}

/// Nearest positive E4M3 code, ties to the even code, saturating at 448.
fn e4m3_code(value: f32) -> u8 {
    let mut best = 0u8;
    for code in 1..=0x7eu8 {
        let (new, old) = ((e4m3(code) - value).abs(), (e4m3(best) - value).abs());
        if new < old || (new == old && code % 2 == 0) {
            best = code;
        }
    }
    best
}

/// Nearest E2M1 magnitude code, ties to the even code, saturating at 6.
fn e2m1_code(value: f32) -> u8 {
    let magnitude = value.abs().min(6.0);
    let mut best = 0usize;
    for code in 1..8 {
        let (new, old) = ((GRID[code] - magnitude).abs(), (GRID[best] - magnitude).abs());
        if new < old || (new == old && code % 2 == 0 && best % 2 == 1) {
            best = code;
        }
    }
    best as u8 | u8::from(value.is_sign_negative()) << 3
}

/// Encodes one row into one record. Panics unless `record` is
/// `record_bytes(row.len())` long.
pub fn encode(row: &[f32], record: &mut [u8]) {
    let width = row.len();
    assert_eq!(Some(record.len()), record_bytes(width), "row-scaled NVFP4 record size");
    let scale = row_scale(row.iter().fold(0f32, |amax, value| amax.max(value.abs())));
    let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let (values, tail) = record.split_at_mut(width / 2);
    let (scales, trailer) = tail.split_at_mut(width / 16);
    for (block, source) in row.chunks_exact(16).enumerate() {
        let scaled: [f32; 16] = std::array::from_fn(|i| source[i] * inverse);
        let amax = scaled.iter().fold(0f32, |amax, value| amax.max(value.abs()));
        let block_scale = e4m3(e4m3_code(amax / 6.0)).max(SCALE_FLOOR);
        scales[block] = if amax == 0.0 { 0 } else { e4m3_code(block_scale) };
        for pair in 0..8 {
            let code = |i: usize| e2m1_code(scaled[i] / block_scale);
            values[block * 8 + pair] =
                if amax == 0.0 { 0 } else { code(2 * pair) | code(2 * pair + 1) << 4 };
        }
    }
    trailer.fill(0);
    trailer[..4].copy_from_slice(&scale.to_le_bytes());
}

/// Decodes one record into one row. Every product is exact in F32.
pub fn decode(record: &[u8], row: &mut [f32]) {
    let width = row.len();
    assert_eq!(Some(record.len()), record_bytes(width), "row-scaled NVFP4 record size");
    let (values, tail) = record.split_at(width / 2);
    let (scales, trailer) = tail.split_at(width / 16);
    let scale = f32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    for (col, value) in row.iter_mut().enumerate() {
        let code = values[col / 2] >> (col % 2 * 4) & 15;
        let magnitude = GRID[usize::from(code & 7)] * e4m3(scales[col / 16]) * scale;
        *value = if code & 8 != 0 { -magnitude } else { magnitude };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 1024;

    /// Exactly representable inputs from a 64-bit LCG: `rows` rows peaking near `2^peak`.
    fn rows(rows: usize, peak: impl Fn(usize) -> i32) -> Vec<Vec<f32>> {
        let mut state = 540u64;
        (0..rows)
            .map(|row| {
                (0..WIDTH)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((state >> 40) as i64 - (1 << 23)) as f32 * 2f32.powi(peak(row) - 23)
                    })
                    .collect()
            })
            .collect()
    }

    fn roundtrip(row: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let mut record = vec![0xa5; record_bytes(row.len()).unwrap()];
        encode(row, &mut record);
        let mut decoded = vec![f32::NAN; row.len()];
        decode(&record, &mut decoded);
        (record, decoded)
    }

    fn relative_error(row: &[f32], decoded: &[f32]) -> f64 {
        let square = |values: &mut dyn Iterator<Item = f64>| values.map(|v| v * v).sum::<f64>();
        let error = square(&mut row.iter().zip(decoded).map(|(a, b)| f64::from(*a) - f64::from(*b)));
        (error / square(&mut row.iter().map(|v| f64::from(*v)))).sqrt()
    }

    #[test]
    fn record_layout_and_row_scale() {
        assert_eq!(record_bytes(8192), Some(4624));
        assert_eq!(record_bytes(4096), Some(2320));
        assert_eq!((record_bytes(0), record_bytes(512), record_bytes(8200)), (None, None, None));
        for (amax, scale) in [(1.0f32, 2f32.powi(-10)), (1.9999999, 2f32.powi(-10)), (2.0, 2f32.powi(-9)),
            (0.06, 2f32.powi(-15)), (f32::MAX, 2f32.powi(117)), (2f32.powi(-116), 2f32.powi(-126)),
            (2f32.powi(-130), 2f32.powi(-126)), (f32::from_bits(1), 2f32.powi(-126)), (0.0, 0.0)] {
            assert_eq!(row_scale(amax), scale, "{amax}");
            if scale != 0.0 {
                assert!((1.0 / scale).is_normal());
            }
        }
        // The row maximum divided by the scale is in [1024, 2048): block scales stay at most 352.
        for row in rows(8, |row| 3 - 7 * row as i32) {
            let (record, _) = roundtrip(&row);
            let scale = f32::from_le_bytes(record[WIDTH * 9 / 16..][..4].try_into().unwrap());
            let peak = row.iter().fold(0f32, |a, v| a.max(v.abs())) / scale;
            assert!((1024.0..2048.0).contains(&peak), "{peak}");
            assert!(record[WIDTH / 2..WIDTH * 9 / 16].iter().all(|&code| e4m3(code) <= 352.0));
            assert!(record[WIDTH * 9 / 16 + 4..].iter().all(|&byte| byte == 0));
        }
    }

    /// The same bytes as SparkInfer's Python reference (`_encode(x, "nvfp4r")` in
    /// tests/integration/test_cuteafd_tp_replies.py) for the same LCG rows.
    #[test]
    fn matches_the_python_reference_bytes() {
        let mut hash = 0xcbf29ce484222325u64;
        for row in rows(12, |row| 5 - 4 * row as i32) {
            for byte in roundtrip(&row).0 {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(hash, PYTHON_REFERENCE_FNV1A, "{hash:#x}");
    }
    const PYTHON_REFERENCE_FNV1A: u64 = 0xb50f_c603_dd11_64ad;

    #[test]
    fn error_is_bounded_and_independent_of_the_row_magnitude() {
        let base = rows(16, |_| 0);
        for row in &base {
            let (_, decoded) = roundtrip(row);
            let error = relative_error(row, &decoded);
            assert!(error < 0.12, "{error}");
            // Per value: at most 3/16 of its block maximum (half the top E2M1 step, with
            // the E4M3 scale within 1/16 of amax / 6).
            for (source, got) in row.chunks_exact(16).zip(decoded.chunks_exact(16)) {
                let amax = source.iter().fold(0f32, |a, v| a.max(v.abs()));
                assert!(source.iter().zip(got).all(|(a, b)| (a - b).abs() <= amax * 3.0 / 16.0));
            }
            // A power-of-two multiple of a row decodes to the same multiple, bit for bit.
            for power in [-100, -40, -17, -9, -4, 3, 60] {
                let shifted: Vec<f32> = row.iter().map(|v| v * 2f32.powi(power)).collect();
                let expected: Vec<f32> = decoded.iter().map(|v| v * 2f32.powi(power)).collect();
                assert_eq!(roundtrip(&shifted).1, expected, "2^{power}");
            }
        }
    }

    #[test]
    fn zero_rows_and_zero_records() {
        for zero in [0.0f32, -0.0] {
            let (record, decoded) = roundtrip(&vec![zero; WIDTH]);
            assert!(record.iter().all(|&byte| byte == 0) && decoded.iter().all(|&v| v == 0.0));
        }
        let mut row = vec![0.0; WIDTH];
        row[100] = -0.07;
        let (record, decoded) = roundtrip(&row);
        assert!(record[..48].iter().all(|&b| b == 0) && record[WIDTH / 2..][..6].iter().all(|&b| b == 0));
        assert!((decoded[100] + 0.07).abs() <= 0.07 / 16.0);
        assert!(decoded.iter().enumerate().all(|(i, &v)| i == 100 || v == 0.0));
    }
}
