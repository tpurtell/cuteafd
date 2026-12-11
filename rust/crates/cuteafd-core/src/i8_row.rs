//! The integer partial reply record: K1 v1 asymmetric per-64 `i8` groups over one row.
//!
//! ```text
//! [width]      u8 codes
//! [width/32]   one FP16 scale per 64 values, little-endian
//! [width/64]   one u8 zero point per 64 values
//! ```
//!
//! `value = (code - zero point) * scale`. The writer is SparkInfer's `expert_partial`
//! "i8" epilogue on the KV quantizer (`kv_int_quant`: zero-included group range, scale
//! rounded up to FP16); this module is the layout and the reader's arithmetic.

/// Values sharing one scale and zero point.
pub const GROUP: usize = 64;

/// Bytes of one `width`-value record, for whole groups that keep the record 16-byte aligned.
pub const fn record_bytes(width: usize) -> Option<usize> {
    if width == 0 || width % 1024 != 0 { None } else { Some(width + width / 32 + width / 64) }
}

fn f16(bits: u16) -> f32 {
    let (sign, exponent, fraction) = (bits >> 15, (bits >> 10) & 31, (bits & 1023) as f32);
    let magnitude = match exponent {
        0 => fraction * (-24f32).exp2(),
        31 => if fraction == 0.0 { f32::INFINITY } else { f32::NAN },
        e => (1.0 + fraction / 1024.0) * (e as f32 - 15.0).exp2(),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// The smallest FP16 at least `value` (`cvt.rp.f16.f32` for a positive `value` already
/// clamped to `[2^-24, 65504]`).
fn f16_round_up(value: f32) -> u16 {
    let (mut lo, mut hi) = (1u16, 0x7BFFu16);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if f16(mid) >= value { hi = mid } else { lo = mid + 1 }
    }
    lo
}

/// NaN and -0.0 to +0.0, then clamp to `[-2^126, 2^126]` (`sanitize_f32_for_kv_quant`).
fn sanitize(value: f32) -> f32 {
    if value.is_nan() || value == 0.0 { 0.0 } else { value.clamp(-(126f32.exp2()), 126f32.exp2()) }
}

/// Encode one row into one record (the CPU reference of the SparkInfer "i8" writer):
/// a zero-included group range, the scale `span / 255` clamped to `[2^-24, 65504]` and
/// rounded up to FP16, the zero point `rne(clamp(-lo / scale, 0, 255))`, and codes
/// `clamp(rne(clamp(v / scale, -255, 255)) + zero point, 0, 255)`.
pub fn encode(row: &[f32], record: &mut [u8]) {
    let width = row.len();
    assert_eq!(Some(record.len()), record_bytes(width), "i8 record length differs from its width");
    let (codes, rest) = record.split_at_mut(width);
    let (scales, zeros) = rest.split_at_mut(width / 32);
    for (group, values) in row.chunks_exact(GROUP).enumerate() {
        let values: [f32; GROUP] = std::array::from_fn(|i| sanitize(values[i]));
        let (lo, hi) = values.iter().fold((0f32, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let span = hi - lo;
        let (mut bits, mut scale, mut zero) = (0u16, 0f32, 0i32);
        if span > 0.0 {
            bits = f16_round_up((span / 255.0).clamp((-24f32).exp2(), 65504.0));
            scale = f16(bits);
            zero = ((0.0 - lo) / scale).clamp(0.0, 255.0).round_ties_even() as i32;
        }
        for (code, &value) in codes[group * GROUP..(group + 1) * GROUP].iter_mut().zip(&values) {
            *code = if scale > 0.0 {
                ((value / scale).clamp(-255.0, 255.0).round_ties_even() as i32 + zero).clamp(0, 255) as u8
            } else {
                0
            };
        }
        scales[2 * group..2 * group + 2].copy_from_slice(&bits.to_le_bytes());
        zeros[group] = zero as u8;
    }
}

/// Decode one record into `row` (`record.len() == record_bytes(row.len())`).
pub fn decode(record: &[u8], row: &mut [f32]) {
    let width = row.len();
    assert_eq!(Some(record.len()), record_bytes(width), "i8 record length differs from its width");
    let (codes, rest) = record.split_at(width);
    let (scales, zeros) = rest.split_at(width / 32);
    for (group, values) in row.chunks_exact_mut(GROUP).enumerate() {
        let scale = f16(u16::from_le_bytes([scales[2 * group], scales[2 * group + 1]]));
        let zero = f32::from(zeros[group]);
        for (value, &code) in values.iter_mut().zip(&codes[group * GROUP..]) {
            *value = (f32::from(code) - zero) * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_layout_and_decode() {
        assert_eq!(record_bytes(8192), Some(8576));
        assert_eq!(record_bytes(8192).unwrap() % 16, 0);
        assert_eq!((record_bytes(0), record_bytes(512), record_bytes(1088)), (None, None, None));
        let width = 1024;
        let mut record = vec![0u8; record_bytes(width).unwrap()];
        let mut row = vec![1.0; width];
        decode(&record, &mut row);
        assert!(row.iter().all(|&value| value == 0.0), "an all-zero record is a zero row");
        // Group 1: scale 0.5 (FP16 0x3800), zero point 3; group 15: the smallest FP16 subnormal.
        record[64] = 0;
        record[65] = 255;
        record[66] = 3;
        record[width + 2..width + 4].copy_from_slice(&0x3800u16.to_le_bytes());
        record[width + width / 32 + 1] = 3;
        record[15 * 64] = 2;
        record[width + 30..width + 32].copy_from_slice(&1u16.to_le_bytes());
        decode(&record, &mut row);
        assert_eq!(&row[64..68], &[-1.5, 126.0, 0.0, -1.5]);
        assert_eq!(row[15 * 64], 2.0 * (-24f32).exp2());
        assert_eq!((f16(0x3C00), f16(0xC000), f16(0x7BFF)), (1.0, -2.0, 65504.0));
    }

    #[test]
    fn encoder_rounds_the_scale_up_and_keeps_zero_exact() {
        assert_eq!((f16_round_up(1.0), f16_round_up(1.0001), f16_round_up((-24f32).exp2())), (0x3C00, 0x3C01, 1));
        let width = 1024;
        let row: Vec<f32> = (0..width)
            .map(|i| if i % 64 == 5 { 0.0 } else { (i as f32 * 0.37).sin() * (i / 64 + 1) as f32 })
            .collect();
        let mut record = vec![0u8; record_bytes(width).unwrap()];
        encode(&row, &mut record);
        let mut back = vec![0f32; width];
        decode(&record, &mut back);
        for (group, (values, decoded)) in row.chunks(GROUP).zip(back.chunks(GROUP)).enumerate() {
            let scale = f16(u16::from_le_bytes([record[width + 2 * group], record[width + 2 * group + 1]]));
            let (lo, hi) = values.iter().fold((0f32, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            assert!(scale * 255.0 >= hi - lo, "group {group}: the scale covers the zero-included range");
            assert_eq!(decoded[5], 0.0, "group {group}: zero is a code");
            for (v, d) in values.iter().zip(decoded) {
                // Half a step, or one where the zero point and the code both round outward and clamp.
                assert!((v - d).abs() <= scale, "group {group}: {v} -> {d}");
            }
        }
        encode(&vec![0.0; width], &mut record);
        assert!(record.iter().all(|&b| b == 0));
    }
}
