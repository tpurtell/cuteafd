//! The `i6` partial reply record, and its CPU reference codec.
//!
//! A row-scaled signed 6-bit record for partials that are normalized after the
//! reply. At `width = 8192` it is always 6,416 bytes, with or without a reference
//! direction (`cuteafd_core::reply_ref`):
//!
//! ```text
//! [width * 6 / 8]  codes: four 6-bit two's-complement codes per three bytes
//! [width / 32]     one E5M3 scale per 32 values
//! [16]             trailer: row scale F32 LE, gain F32 LE (0.0 without a reference), 8 zero bytes
//! ```
//!
//! - **Row scale** `s_row = 2^e` with `max|v| / s_row` in `[1, 2)`: the row maximum's
//!   own exponent, the biased exponent clamped to `1..=253` (as `nvfp4_row`). An
//!   all-zero row stores `0.0`, zero codes and zero scales, and decodes to `0.0`.
//! - **Group scale** `sigma`, one byte per 32 values: E5M3 with a 5-bit exponent of bias
//!   15 and a 3-bit mantissa; field 0 is subnormal (`m / 8 * 2^-14`), and there is no
//!   Inf or NaN. `sigma = round_up_e5m3((amax_g / s_row) / 31)`, raised to the smallest
//!   subnormal `2^-17` when below it. Dividing by the power of two `s_row` first is exact
//!   and gives the same F32 result as `amax_g / (31 * s_row)` wherever `31 * s_row` is
//!   finite (`s_row <= 2^123`), and stays finite where it is not (rows at or above `2^124`).
//!   `amax_g / s_row < 4` (below 2 unless the exponent clamp at 253 applies) keeps `sigma`
//!   far below the top.
//! - **Codes** `c = clamp(rne(v / (sigma * s_row)), -31, 31)`; `-32` is never written.
//! - **Packing**: codes `c0..c3` form the little-endian 24-bit word
//!   `c0 | c1 << 6 | c2 << 12 | c3 << 18`; a group of 32 codes takes 24 bytes, and
//!   groups follow column order.
//! - **Decode**: `v = c * sigma * s_row` in F32 (both products are exact).
//!
//! The kernels are SparkInfer's (format `i6`); this module is the byte-exact reference
//! they are tested against, not a serving path.

/// Values sharing one E5M3 scale.
pub const GROUP: usize = 32;
/// The trailer: row scale, gain and padding to a 16-byte record.
pub const TRAILER_BYTES: usize = 16;
/// Byte offset of the gain inside the trailer.
pub const GAIN_OFFSET: usize = 4;
/// Largest code magnitude.
pub const CODE_MAX: i32 = 31;
/// The smallest E5M3 subnormal, the group scale floor.
pub const SCALE_FLOOR: f32 = 1.0 / 131_072.0;

/// Bytes of one `width`-value record (`8192` -> `6416`), or `None` unless `width` is a
/// positive multiple of 1024 (the writer's block geometry).
pub const fn record_bytes(width: usize) -> Option<usize> {
    if width == 0 || width % 1024 != 0 {
        return None;
    }
    Some(width * 6 / 8 + width / GROUP + TRAILER_BYTES)
}

/// Byte offset of the trailer in a `width`-value record.
pub const fn trailer_offset(width: usize) -> usize {
    width * 6 / 8 + width / GROUP
}

/// The value of an E5M3 scale byte.
pub fn e5m3(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3), f32::from(code & 7));
    if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-14)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 15)
    }
}

/// The smallest E5M3 code whose value is at least `value` (saturating at the top code).
/// Codes are ordered by value, so this is a search over the byte.
pub fn round_up_e5m3(value: f32) -> u8 {
    let (mut lo, mut hi) = (0u16, 255u16);
    if e5m3(255) < value {
        return 255;
    }
    while lo < hi {
        let mid = (lo + hi) / 2;
        if e5m3(mid as u8) >= value { hi = mid } else { lo = mid + 1 }
    }
    lo as u8
}

/// The row scale for a row maximum (`amax >= 0`): `2^e` with `amax / 2^e` in `[1, 2)`.
pub fn row_scale(amax: f32) -> f32 {
    if amax.to_bits() == 0 {
        return 0.0;
    }
    let exponent = ((amax.to_bits() >> 23) & 255) as i32;
    f32::from_bits((exponent.clamp(1, 253) as u32) << 23)
}

/// The group scale byte for a group maximum under a row scale (`s_row > 0`, a power of
/// two). `amax / s_row` is exact, so normalizing first rounds once, like
/// `amax / (31 * s_row)`, and never forms `31 * s_row`, which is not finite from `2^124`.
pub fn group_scale(amax: f32, s_row: f32) -> u8 {
    let code = round_up_e5m3((amax / s_row) / CODE_MAX as f32);
    if e5m3(code) < SCALE_FLOOR { 1 } else { code }
}

/// One code: `clamp(rne(value / step), -31, 31)`.
pub fn quantize(value: f32, step: f32) -> i32 {
    ((value / step).round_ties_even() as i32).clamp(-CODE_MAX, CODE_MAX)
}

fn pack(codes: &[i32; 4]) -> [u8; 3] {
    let word = codes.iter().enumerate().fold(0u32, |word, (i, &c)| word | ((c as u32) & 63) << (6 * i));
    [word as u8, (word >> 8) as u8, (word >> 16) as u8]
}

fn unpack(bytes: &[u8]) -> [i32; 4] {
    let word = u32::from(bytes[0]) | u32::from(bytes[1]) << 8 | u32::from(bytes[2]) << 16;
    std::array::from_fn(|i| {
        let field = (word >> (6 * i)) & 63;
        if field & 32 != 0 { field as i32 - 64 } else { field as i32 }
    })
}

/// Encodes one finite row into one record with `gain` in the trailer (0.0 for a record
/// without a reference). Panics unless `record` is `record_bytes(row.len())` long.
pub fn encode(row: &[f32], gain: f32, record: &mut [u8]) {
    let width = row.len();
    assert_eq!(Some(record.len()), record_bytes(width), "i6 record size");
    debug_assert!(row.iter().all(|v| v.is_finite()), "i6 rows are finite");
    let s_row = row_scale(row.iter().fold(0f32, |amax, value| amax.max(value.abs())));
    let (codes, tail) = record.split_at_mut(width * 6 / 8);
    let (scales, trailer) = tail.split_at_mut(width / GROUP);
    for (group, values) in row.chunks_exact(GROUP).enumerate() {
        let out = &mut codes[group * 24..group * 24 + 24];
        if s_row == 0.0 {
            out.fill(0);
            scales[group] = 0;
            continue;
        }
        let amax = values.iter().fold(0f32, |amax, value| amax.max(value.abs()));
        scales[group] = group_scale(amax, s_row);
        let step = e5m3(scales[group]) * s_row;
        for (quad, chunk) in values.chunks_exact(4).enumerate() {
            let quad_codes = std::array::from_fn(|i| quantize(chunk[i], step));
            out[quad * 3..quad * 3 + 3].copy_from_slice(&pack(&quad_codes));
        }
    }
    trailer.fill(0);
    trailer[..4].copy_from_slice(&s_row.to_le_bytes());
    trailer[GAIN_OFFSET..GAIN_OFFSET + 4].copy_from_slice(&gain.to_le_bytes());
}

/// Decodes one record into one row (the gain is not applied; see `reply_ref`).
pub fn decode(record: &[u8], row: &mut [f32]) {
    let width = row.len();
    assert_eq!(Some(record.len()), record_bytes(width), "i6 record size");
    let (codes, tail) = record.split_at(width * 6 / 8);
    let (scales, trailer) = tail.split_at(width / GROUP);
    let s_row = f32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    for (group, values) in row.chunks_exact_mut(GROUP).enumerate() {
        let sigma = e5m3(scales[group]);
        for (quad, chunk) in values.chunks_exact_mut(4).enumerate() {
            let at = group * 24 + quad * 3;
            for (value, code) in chunk.iter_mut().zip(unpack(&codes[at..at + 3])) {
                *value = code as f32 * sigma * s_row;
            }
        }
    }
}

/// The trailer gain of a record.
pub fn gain(record: &[u8], width: usize) -> f32 {
    let at = trailer_offset(width) + GAIN_OFFSET;
    f32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(seed: u64, width: usize) -> Vec<f32> {
        let mut state = seed;
        (0..width).map(|i| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            // Spread magnitudes over many octaves, with some all-small groups.
            unit * 2f32.powi((i / 32 % 13) as i32 - 9)
        }).collect()
    }

    #[test]
    fn stride_is_6416_at_8192_and_16_byte_aligned() {
        assert_eq!(record_bytes(8192), Some(6416));
        assert_eq!(trailer_offset(8192), 6400);
        for width in (1024..=16384).step_by(1024) {
            assert_eq!(record_bytes(width).unwrap() % 16, 0);
        }
        assert_eq!((record_bytes(0), record_bytes(512), record_bytes(1088)), (None, None, None));
    }

    #[test]
    fn e5m3_grid_round_up_and_floor() {
        assert_eq!(e5m3(0), 0.0);
        assert_eq!(e5m3(1), SCALE_FLOOR);
        assert_eq!(e5m3(7), 7.0 / 8.0 * 2f32.powi(-14));
        assert_eq!(e5m3(8), 2f32.powi(-14));
        assert_eq!(e5m3(15 << 3), 1.0);
        assert_eq!(e5m3(255), 1.875 * 65536.0);
        assert!((1..=255u8).all(|c| e5m3(c) > e5m3(c - 1)), "codes are ordered by value");
        // Round up: exact values keep their code; anything above goes to the next.
        assert_eq!(round_up_e5m3(1.0), 15 << 3);
        assert_eq!(round_up_e5m3(f32::from_bits(1.0f32.to_bits() + 1)), (15 << 3) | 1);
        assert_eq!(round_up_e5m3(1.1), (15 << 3) | 1);
        assert_eq!(round_up_e5m3(1.126), (15 << 3) | 2);
        assert_eq!(round_up_e5m3(0.0), 0);
        assert_eq!(round_up_e5m3(1e-30), 1);
        // The floor: a tiny group maximum still gets the smallest subnormal, never 0.
        assert_eq!(group_scale(0.0, 1.0), 1);
        assert_eq!(group_scale(1e-9, 1.0), 1);
        assert_eq!(e5m3(group_scale(1.9, 1.0)), e5m3(round_up_e5m3(1.9 / 31.0)));
        assert!(e5m3(group_scale(1.9, 1.0)) * 31.0 >= 1.9);
    }

    #[test]
    fn codes_round_half_even_and_never_reach_minus_32() {
        assert_eq!([quantize(0.5, 1.0), quantize(1.5, 1.0), quantize(2.5, 1.0), quantize(-0.5, 1.0), quantize(-2.5, 1.0)],
            [0, 2, 2, 0, -2]);
        assert_eq!((quantize(40.0, 1.0), quantize(-40.0, 1.0)), (31, -31));
        assert_eq!(unpack(&pack(&[-31, 31, 0, -1])), [-31, 31, 0, -1]);
        // c0 | c1 << 6 | c2 << 12 | c3 << 18, little-endian, two's complement.
        assert_eq!(pack(&[1, 2, 3, -1]), [0x81, 0x30, 0xFC]);
        assert_eq!(pack(&[-31, 0, 0, 0]), [33, 0, 0]);
    }

    #[test]
    fn layout_is_bit_exact_on_a_hand_built_row() {
        let width = 1024;
        let mut row = vec![0.0f32; width];
        // Group 0: maximum 1.5 sets s_row = 1; sigma = round_up(1.5 / 31) = 1.625 * 2^-5 (code 0x55).
        row[0] = 1.5;
        row[1] = -0.75;
        row[2] = 0.025390625; // exactly half a step: rounds to the even code 0
        row[3] = 0.076171875; // one and a half steps: rounds to 2
        let mut record = vec![0u8; record_bytes(width).unwrap()];
        encode(&row, 0.0, &mut record);
        let sigma = e5m3(record[width * 6 / 8]);
        assert_eq!(record[width * 6 / 8], round_up_e5m3(1.5 / 31.0));
        assert_eq!(record[width * 6 / 8], 0x55);
        assert_eq!(sigma, 0.05078125);
        assert_eq!(unpack(&record[..3]), [quantize(1.5, sigma), quantize(-0.75, sigma), 0, 2]);
        assert_eq!(quantize(1.5, sigma), 30);
        let trailer = &record[trailer_offset(width)..];
        assert_eq!(f32::from_le_bytes(trailer[..4].try_into().unwrap()), 1.0);
        assert!(trailer[4..].iter().all(|&b| b == 0), "no gain without a reference");
        // Groups 1.. are all-zero inside a nonzero row: floor scale, zero codes.
        assert!(record[width * 6 / 8 + 1..trailer_offset(width)].iter().all(|&s| s == 1));
        assert!(record[24..width * 6 / 8].iter().all(|&b| b == 0));
        let mut back = vec![1.0f32; width];
        decode(&record, &mut back);
        assert_eq!(&back[..4], &[30.0 * sigma, -15.0 * sigma, 0.0, 2.0 * sigma]);
        assert!(back[4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn all_zero_row_is_all_zero_bytes_except_the_gain_and_decodes_to_zero() {
        let width = 8192;
        let mut record = vec![7u8; 6416];
        encode(&vec![0.0; width], 0.0, &mut record);
        assert!(record.iter().all(|&b| b == 0));
        encode(&vec![0.0; width], -2.5, &mut record);
        assert_eq!(gain(&record, width), -2.5);
        let mut back = vec![1.0f32; width];
        decode(&record, &mut back);
        assert!(back.iter().all(|&v| v == 0.0 && v.is_sign_positive()));
    }

    #[test]
    fn round_trip_error_is_bounded_by_half_a_step_and_independent_of_magnitude() {
        let width = 8192;
        let base = rows(17, width);
        let mut record = vec![0u8; 6416];
        let mut back = vec![0f32; width];
        let mut relative = Vec::new();
        for shift in [-60, -20, 0, 20, 60] {
            let row: Vec<f32> = base.iter().map(|v| v * 2f32.powi(shift)).collect();
            encode(&row, 0.0, &mut record);
            decode(&record, &mut back);
            let s_row = row_scale(row.iter().fold(0f32, |m, v| m.max(v.abs())));
            for (group, (values, decoded)) in row.chunks(GROUP).zip(back.chunks(GROUP)).enumerate() {
                let step = e5m3(record[width * 6 / 8 + group]) * s_row;
                for (v, d) in values.iter().zip(decoded) {
                    // Half a step, plus the F32 rounding of v / step.
                    assert!((v - d).abs() <= step / 2.0 * (1.0 + 2f32.powi(-20)), "group {group}: {v} -> {d}, step {step}");
                }
            }
            let error: f64 = row.iter().zip(&back).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            let energy: f64 = row.iter().map(|a| f64::from(*a).powi(2)).sum();
            relative.push((error / energy).sqrt());
        }
        // Power-of-two scaling is exact, so the relative error does not move.
        assert!(relative.windows(2).all(|w| w[0] == w[1]), "{relative:?}");
        assert!(relative[0] < 0.02, "{relative:?}");
    }

    #[test]
    fn group_scale_is_finite_up_to_f32_max_and_unchanged_below() {
        // From row scale 2^124 up, 31 * s_row is not finite; normalizing first keeps the
        // scale finite for every finite group maximum.
        let top = row_scale(f32::MAX);
        assert_eq!(top, 2f32.powi(126));
        assert!((31.0 * 2f32.powi(123)).is_finite() && (31.0 * 2f32.powi(124)).is_infinite());
        for s_row in [2f32.powi(124), 2f32.powi(125), top] {
            for amax in [f32::MAX, 2f32.powi(127), 1.5 * 2f32.powi(126), 2f32.powi(126), 2f32.powi(124), 1.0] {
                if amax / s_row >= 4.0 { continue; }
                let code = group_scale(amax, s_row);
                assert!(code > 1 || amax < 2f32.powi(110), "{amax} / {s_row}: code {code}");
                assert!(e5m3(code) * 31.0 >= amax / s_row, "{amax} / {s_row}: the group fits its codes");
            }
        }
        // Wherever 31 * s_row is finite, the result equals the old amax / (31 * s_row).
        let mut state = 5u64;
        for exponent in -126..=123 {
            let s_row = 2f32.powi(exponent);
            for _ in 0..64 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let amax = f32::from_bits(((state >> 41) as u32) | 0x3F80_0000) * s_row / (1 << (state & 15)) as f32;
                assert_eq!(group_scale(amax, s_row),
                    { let c = round_up_e5m3(amax / (31.0 * s_row)); if e5m3(c) < SCALE_FLOOR { 1 } else { c } },
                    "amax {amax} s_row {s_row}");
            }
        }
        // Rows reaching F32's top round-trip finitely, within half a step.
        let width = 1024;
        let mut row = rows(23, width);
        let peak = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        for target in [f32::MAX, 2f32.powi(127), 1.5 * 2f32.powi(126), 1.5 * 2f32.powi(124), 1.75 * 2f32.powi(125)] {
            for v in row.iter_mut() {
                *v = (*v / peak * (target / 2.0)) * 2.0;
            }
            let mut record = vec![0u8; record_bytes(width).unwrap()];
            let mut back = vec![0f32; width];
            encode(&row, 0.0, &mut record);
            decode(&record, &mut back);
            let s_row = row_scale(row.iter().fold(0f32, |m, v| m.max(v.abs())));
            assert!(s_row >= 2f32.powi(124), "{target}: s_row {s_row}");
            for (group, (values, decoded)) in row.chunks(GROUP).zip(back.chunks(GROUP)).enumerate() {
                let step = e5m3(record[width * 6 / 8 + group]) * s_row;
                assert!(step.is_finite() && step > 0.0, "group {group}");
                for (v, d) in values.iter().zip(decoded) {
                    assert!(d.is_finite(), "group {group}: {v} -> {d}");
                    assert!((v - d).abs() <= step / 2.0 * (1.0 + 2f32.powi(-20)), "group {group}: {v} -> {d}, step {step}");
                }
            }
            row = rows(23, width);
        }
    }
}
