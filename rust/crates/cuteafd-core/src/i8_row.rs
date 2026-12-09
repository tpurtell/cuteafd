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
}
