//! The reply-wire reference transform: CPU reference codec and record trailers.
//!
//! A Spark rank sends a partial `y` (F32, one row of `width` values) against a canonical
//! BF16 unit direction `q` for its (layer, expert, rank):
//!
//! 1. `g = sum_i y_i * q_i` in the canonical reduction order (`gain`);
//! 2. `rho_i = fma(-g, q_i, y_i)`;
//! 3. the record encodes `rho` with its scales computed on `rho`, and carries `g` as an
//!    exact F32 in its trailer.
//!
//! The coordinator adds `g * q` back per rank. Every record is first dequantized to F32
//! (`decode_r[i]`, its codes times its scales); all accumulation is F32 arithmetic on those
//! dequantized values, never on codes. Two locked orders, one per format, with `s` the F32
//! column accumulator and ranks in index order:
//!
//! - interleaved (`fp8`, `nvfp4r`, `i6`): per rank `s = s + decode_r[i]`, then
//!   `s = fma(g_r, q_r[i], s)`;
//! - ranks first (`i8`): the dequantized ranks are summed first (`s = s + decode_r[i]`
//!   for every rank), then per rank `s = fma(g_r, q_r[i], s)`.
//!
//! Against the exact value `sum_r (decode_r[i] + g_r q_r[i])` both satisfy
//! `|s - exact| <= gamma_{2R} * sum_r (|decode_r[i]| + |g_r q_r[i]|)`, `gamma_n = n u / (1 - n u)`,
//! `u = 2^-24`. The result is not bitwise transform-off arithmetic; bitwise parity holds
//! only against this order.
//!
//! **Records** (`width = 8192`; `reference` is the request flag `PARTIAL_REFERENCE`):
//!
//! | format | without | with | gain |
//! |---|---|---|---|
//! | `fp8` | 8448 | 8464 | a new 16-byte trailer: `g` F32, then 12 zero bytes |
//! | `i8` | 8576 | 8592 | the same |
//! | `nvfp4r` | 4624 | 4624 | its trailer bytes 4..8 (the row scale is at 0..4) |
//! | `i6` | 6416 | 6416 | its trailer bytes 4..8 (0.0 without the flag) |
//!
//! BF16 and plain NVFP4 never carry a reference. The kernels are SparkInfer's; this
//! module is the reference they are tested against, not a serving path.

use crate::{i6_row, i8_row, nvfp4_row};

/// The appended trailer of a referenced `fp8` or `i8` record.
pub const TRAILER_BYTES: usize = 16;
/// Threads of the canonical gain reduction (eight warps of 32).
pub const THREADS: usize = 256;
const WARP: usize = 32;

/// The partial record formats a reference can ride on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReferenceFormat {
    /// E4M3 values with a power-of-two (UE8M0) scale per 32.
    Fp8,
    /// The row-scaled NVFP4 record (`nvfp4_row`).
    Nvfp4Row,
    /// K1 v1 per-64 `i8` groups (`i8_row`).
    I8,
    /// The `i6` record (`i6_row`).
    I6,
}

impl ReferenceFormat {
    pub const ALL: [Self; 4] = [Self::Fp8, Self::Nvfp4Row, Self::I8, Self::I6];

    /// Bytes of a record without the reference: the transform-off record.
    pub fn plain_bytes(self, width: usize) -> Option<usize> {
        match self {
            Self::Fp8 => (width > 0 && width % 1024 == 0).then(|| width + width / 32),
            Self::Nvfp4Row => nvfp4_row::record_bytes(width),
            Self::I8 => i8_row::record_bytes(width),
            Self::I6 => i6_row::record_bytes(width),
        }
    }

    /// Bytes of one record, with or without the reference.
    pub fn record_bytes(self, width: usize, reference: bool) -> Option<usize> {
        let appended = if reference && self.appends_trailer() { TRAILER_BYTES } else { 0 };
        Some(self.plain_bytes(width)? + appended)
    }

    /// Whether the reference appends a trailer (`fp8`, `i8`) rather than using the record's own.
    pub const fn appends_trailer(self) -> bool {
        matches!(self, Self::Fp8 | Self::I8)
    }

    /// Whether the receiver sums every rank's dequantized F32 values before any add-back
    /// (`i8`, the "ranks first" order), rather than adding each rank's `g * q` after it.
    pub const fn sums_ranks_first(self) -> bool {
        matches!(self, Self::I8)
    }

    /// Byte offset of the trailer gain in a referenced record.
    pub fn gain_offset(self, width: usize) -> Option<usize> {
        let plain = self.plain_bytes(width)?;
        Some(match self {
            Self::Fp8 | Self::I8 => plain,
            Self::Nvfp4Row => plain - nvfp4_row::ROW_SCALE_BYTES + 4,
            Self::I6 => i6_row::trailer_offset(width) + i6_row::GAIN_OFFSET,
        })
    }

    /// Encodes `row` as the transform-off record into `record[..plain_bytes]`.
    pub fn encode(self, row: &[f32], record: &mut [u8]) {
        let plain = self.plain_bytes(row.len()).expect("reference record width");
        let record = &mut record[..plain];
        match self {
            Self::Fp8 => fp8_encode(row, record),
            Self::Nvfp4Row => nvfp4_row::encode(row, record),
            Self::I8 => i8_row::encode(row, record),
            Self::I6 => i6_row::encode(row, 0.0, record),
        }
    }

    /// Decodes `record[..plain_bytes]` into `row` (the gain is not applied).
    pub fn decode(self, record: &[u8], row: &mut [f32]) {
        let plain = self.plain_bytes(row.len()).expect("reference record width");
        let record = &record[..plain];
        match self {
            Self::Fp8 => fp8_decode(record, row),
            Self::Nvfp4Row => nvfp4_row::decode(record, row),
            Self::I8 => i8_row::decode(record, row),
            Self::I6 => i6_row::decode(record, row),
        }
    }
}

/// A BF16 value's F32.
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// F32 to BF16, round to nearest even (finite inputs).
pub fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16) as u16
}

/// The canonical gain `sum_i y_i * q_i`: thread `t` of 256 sums columns `t + 256 i` in
/// ascending `i` (rounded multiply, then rounded add), each warp reduces by butterfly
/// (`v = v + shfl_xor(v, 1 << s)`, `s = 0..5`), and lane 0 of warps 0..7 are added in
/// order from 0.0: the RMS tree of SparkInfer's Ergo TP combine.
pub fn gain(y: &[f32], q: &[u16]) -> f32 {
    assert_eq!(y.len(), q.len(), "partial and direction widths differ");
    assert!(y.len() % THREADS == 0, "the canonical gain needs whole 256-column passes");
    let mut lanes = [0f32; THREADS];
    for (thread, lane) in lanes.iter_mut().enumerate() {
        for column in (thread..y.len()).step_by(THREADS) {
            *lane = *lane + y[column] * bf16(q[column]);
        }
    }
    for warp in lanes.chunks_exact_mut(WARP) {
        for shift in 0..5 {
            let before: [f32; WARP] = warp.try_into().unwrap();
            for (lane, value) in warp.iter_mut().enumerate() {
                *value = before[lane] + before[lane ^ (1 << shift)];
            }
        }
    }
    lanes.iter().step_by(WARP).fold(0.0, |total, &warp| total + warp)
}

/// `rho_i = fma(-g, q_i, y_i)`.
pub fn residual(y: &[f32], q: &[u16], gain: f32) -> Vec<f32> {
    assert_eq!(y.len(), q.len(), "partial and direction widths differ");
    y.iter().zip(q).map(|(&y, &q)| (-gain).mul_add(bf16(q), y)).collect()
}

/// Sends `y` against `q` with an explicit gain: encodes `fma(-g, q, y)` and writes `g`.
/// `record` is `record_bytes(width, true)` long.
pub fn send_with_gain(format: ReferenceFormat, y: &[f32], q: &[u16], gain: f32, record: &mut [u8]) {
    let width = y.len();
    assert_eq!(Some(record.len()), format.record_bytes(width, true), "referenced record size");
    format.encode(&residual(y, q, gain), record);
    let plain = format.plain_bytes(width).unwrap();
    if format.appends_trailer() {
        record[plain..].fill(0);
    }
    let at = format.gain_offset(width).unwrap();
    record[at..at + 4].copy_from_slice(&gain.to_le_bytes());
}

/// Sends one row: with `q`, the referenced record (`record_bytes(width, true)`); without,
/// the transform-off record (`record_bytes(width, false)`).
pub fn send(format: ReferenceFormat, y: &[f32], q: Option<&[u16]>, record: &mut [u8]) {
    match q {
        Some(q) => send_with_gain(format, y, q, gain(y, q), record),
        None => {
            assert_eq!(Some(record.len()), format.record_bytes(y.len(), false), "record size");
            format.encode(y, record);
        }
    }
}

/// The trailer gain of a referenced record.
pub fn read_gain(format: ReferenceFormat, record: &[u8], width: usize) -> f32 {
    let at = format.gain_offset(width).expect("reference record width");
    f32::from_le_bytes(record[at..at + 4].try_into().unwrap())
}

/// The coordinator's F32 rank sum of one (row, route) before the BF16 pack, in the
/// format's locked order: each record is dequantized to F32, then accumulated in F32.
/// `directions` is `Some(q_r per rank)` for referenced records, each `sum.len()` wide.
pub fn combine(format: ReferenceFormat, records: &[&[u8]], directions: Option<&[&[u16]]>, sum: &mut [f32]) {
    let width = sum.len();
    if let Some(q) = directions {
        assert_eq!(q.len(), records.len(), "one direction per rank");
        assert!(q.iter().all(|q| q.len() == width), "every direction is as wide as the sum");
    }
    sum.fill(0.0);
    let mut decoded = vec![0f32; width];
    let gains: Vec<f32> = records.iter()
        .map(|record| if directions.is_some() { read_gain(format, record, width) } else { 0.0 })
        .collect();
    for (rank, record) in records.iter().enumerate() {
        format.decode(record, &mut decoded);
        for (s, &d) in sum.iter_mut().zip(&decoded) {
            *s = *s + d;
        }
        if let (Some(q), false) = (directions, format.sums_ranks_first()) {
            add_back(sum, gains[rank], q[rank]);
        }
    }
    if let (Some(q), true) = (directions, format.sums_ranks_first()) {
        for (rank, q) in q.iter().enumerate() {
            add_back(sum, gains[rank], q);
        }
    }
}

fn add_back(sum: &mut [f32], gain: f32, q: &[u16]) {
    assert_eq!(sum.len(), q.len(), "sum and direction widths differ");
    for (s, &q) in sum.iter_mut().zip(q) {
        *s = gain.mul_add(bf16(q), *s);
    }
}

fn e4m3(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    if code & 0x80 != 0 { -magnitude } else { magnitude }
}

/// `cvt.rn.satfinite.e4m3`: nearest, ties to the even code, saturating at 448.
fn e4m3_code(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = value.abs();
    let code = if magnitude >= 448.0 {
        0x7E
    } else if magnitude < 2f32.powi(-6) {
        (magnitude * 512.0).round_ties_even() as u8
    } else {
        let exponent = ((magnitude.to_bits() >> 23) & 255) as i32 - 127;
        let mantissa = ((magnitude / 2f32.powi(exponent) - 1.0) * 8.0).round_ties_even() as i32;
        (((exponent + 7) << 3) + mantissa).min(0x7E) as u8
    };
    sign | code
}

/// The UE8M0 scale of a 32-value group maximum (`fp8_scale` in SparkInfer's partial
/// writer): the power of two that brings the maximum to at most 448; `(scale, byte)`.
fn fp8_scale(amax: f32) -> (f32, u8) {
    let tiny = amax < 2f32.powi(-126);
    let x = if tiny { amax * 2f32.powi(24) } else { amax };
    let bits = x.to_bits();
    let mut exponent = ((bits >> 23) & 255) as i32 - 135 - if tiny { 24 } else { 0 };
    if bits & 0x7F_FFFF > 0x60_0000 {
        exponent += 1;
    }
    let byte = (exponent.clamp(-127, 127) + 127) as u8;
    let scale = if byte == 0 { f32::from_bits(0x40_0000) } else { f32::from_bits(u32::from(byte) << 23) };
    (scale, byte)
}

fn fp8_encode(row: &[f32], record: &mut [u8]) {
    let width = row.len();
    let (values, scales) = record.split_at_mut(width);
    for (group, source) in row.chunks_exact(32).enumerate() {
        let amax = source.iter().fold(0f32, |amax, v| amax.max(v.abs()));
        let (scale, byte) = if amax > 0.0 { fp8_scale(amax) } else { (1.0, 0) };
        for (out, &v) in values[group * 32..(group + 1) * 32].iter_mut().zip(source) {
            *out = if amax == 0.0 { 0 } else { e4m3_code(v / scale) };
        }
        scales[group] = byte;
    }
}

fn fp8_decode(record: &[u8], row: &mut [f32]) {
    let width = row.len();
    let (values, scales) = record.split_at(width);
    for (column, value) in row.iter_mut().enumerate() {
        *value = e4m3(values[column]) * (f32::from(scales[column / 32]) - 127.0).exp2();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 8192;

    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        }
    }

    /// A partial with a strong component along `q` plus small, multi-octave noise.
    fn partial(rng: &mut Lcg, q: &[u16], along: f32) -> Vec<f32> {
        (0..WIDTH).map(|i| along * bf16(q[i]) + rng.unit() * 2f32.powi((i / 32 % 7) as i32 - 9)).collect()
    }

    fn direction(rng: &mut Lcg) -> Vec<u16> {
        let raw: Vec<f32> = (0..WIDTH).map(|_| rng.unit()).collect();
        let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
        raw.iter().map(|v| to_bf16(v / norm)).collect()
    }

    fn gamma(n: usize) -> f64 {
        let u = 2f64.powi(-24);
        n as f64 * u / (1.0 - n as f64 * u)
    }

    #[test]
    fn record_strides_with_and_without_the_flag() {
        use ReferenceFormat::*;
        let table = [(Fp8, 8448, 8464), (Nvfp4Row, 4624, 4624), (I8, 8576, 8592), (I6, 6416, 6416)];
        for (format, off, on) in table {
            assert_eq!(format.record_bytes(WIDTH, false), Some(off), "{format:?}");
            assert_eq!(format.record_bytes(WIDTH, true), Some(on), "{format:?}");
            assert_eq!(on % 16, 0);
        }
        assert_eq!((Fp8.gain_offset(WIDTH), I8.gain_offset(WIDTH)), (Some(8448), Some(8576)));
        assert_eq!((Nvfp4Row.gain_offset(WIDTH), I6.gain_offset(WIDTH)), (Some(4612), Some(6404)));
        assert_eq!(Fp8.record_bytes(1000, true), None);
    }

    #[test]
    fn gain_follows_the_canonical_tree_not_column_order() {
        // Columns 2 and 3 meet in the first butterfly round (1 + 1 = 2, exact), then join
        // column 0's 2^24: 2^24 + 2. Column order would lose both ones to ties-to-even.
        let mut y = vec![0f32; 1024];
        let q = vec![to_bf16(1.0); 1024];
        y[0] = 2f32.powi(24);
        y[2] = 1.0;
        y[3] = 1.0;
        assert_eq!(gain(&y, &q), 2f32.powi(24) + 2.0);
        let sequential = y.iter().fold(0f32, |s, v| s + v);
        assert_eq!(sequential, 2f32.powi(24));
        // Thread t owns columns t + 256 i: column 256 adds into thread 0 before the tree.
        let mut y = vec![0f32; 1024];
        y[0] = 2f32.powi(24);
        y[256] = 1.0;
        y[1] = 1.0;
        assert_eq!(gain(&y, &q), 2f32.powi(24));
    }

    #[test]
    fn transform_with_a_zero_direction_or_gain_passes_through_byte_identical() {
        let mut rng = Lcg(5);
        let q = direction(&mut rng);
        let y = partial(&mut rng, &q, 3.0);
        let zero = vec![0u16; WIDTH];
        for format in ReferenceFormat::ALL {
            let plain_len = format.record_bytes(WIDTH, false).unwrap();
            let mut off = vec![0u8; plain_len];
            send(format, &y, None, &mut off);
            for (q, g) in [(&zero, None), (&q, Some(0.0f32))] {
                let mut on = vec![0xAAu8; format.record_bytes(WIDTH, true).unwrap()];
                match g {
                    None => send(format, &y, Some(q), &mut on),
                    Some(g) => send_with_gain(format, &y, q, g, &mut on),
                }
                assert_eq!(read_gain(format, &on, WIDTH).to_bits(), 0, "{format:?}");
                assert_eq!(&on[..plain_len], &off[..], "{format:?}: the payload is transform-off's");
                assert!(on[plain_len..].iter().all(|&b| b == 0), "{format:?}: an empty trailer");
            }
            // The coordinator's add-back of a zero gain changes no sum.
            let records = [&off[..]];
            let mut plain = vec![0f32; WIDTH];
            combine(format, &records, None, &mut plain);
            let mut on = vec![0u8; format.record_bytes(WIDTH, true).unwrap()];
            send(format, &y, Some(&zero), &mut on);
            let mut referenced = vec![0f32; WIDTH];
            combine(format, &[&on[..]], Some(&[&zero[..]]), &mut referenced);
            assert_eq!(plain, referenced, "{format:?}");
        }
    }

    #[test]
    fn identity_codec_round_trip_is_within_one_ulp_pair() {
        let mut rng = Lcg(11);
        for along in [0.0, 1e-3, 1.0, 37.0, -5e4] {
            let q = direction(&mut rng);
            let y = partial(&mut rng, &q, along);
            let g = gain(&y, &q);
            for ((&y, &q), rho) in y.iter().zip(&q).zip(residual(&y, &q, g)) {
                let back = g.mul_add(bf16(q), rho);
                let bound = 2f64.powi(-23) * ((f64::from(g) * f64::from(bf16(q))).abs() + f64::from(y).abs());
                assert!((f64::from(back) - f64::from(y)).abs() <= bound, "{y} -> {rho} -> {back} (g {g})");
            }
        }
    }

    #[test]
    fn transform_lowers_the_error_of_a_row_along_its_direction() {
        let mut rng = Lcg(23);
        let q = direction(&mut rng);
        let y = partial(&mut rng, &q, 40.0);
        let error = |reference: bool, format: ReferenceFormat| {
            let mut record = vec![0u8; format.record_bytes(WIDTH, reference).unwrap()];
            send(format, &y, reference.then_some(&q[..]), &mut record);
            let mut sum = vec![0f32; WIDTH];
            combine(format, &[&record[..]], reference.then_some(&[&q[..]][..]), &mut sum);
            y.iter().zip(&sum).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
        };
        for format in ReferenceFormat::ALL {
            assert!(error(true, format) < error(false, format) / 4.0, "{format:?}");
        }
    }

    #[test]
    fn rank_sums_meet_the_locked_order_bound_for_one_to_eight_ranks() {
        let mut rng = Lcg(31);
        for format in ReferenceFormat::ALL {
            for ranks in 1..=8 {
                let q: Vec<Vec<u16>> = (0..ranks).map(|_| direction(&mut rng)).collect();
                let records: Vec<Vec<u8>> = q.iter().enumerate().map(|(rank, q)| {
                    let y = partial(&mut rng, q, (rank as f32 - 3.5) * 9.0);
                    let mut record = vec![0u8; format.record_bytes(WIDTH, true).unwrap()];
                    send(format, &y, Some(q), &mut record);
                    record
                }).collect();
                let views: Vec<&[u8]> = records.iter().map(Vec::as_slice).collect();
                let directions: Vec<&[u16]> = q.iter().map(Vec::as_slice).collect();
                let mut sum = vec![0f32; WIDTH];
                combine(format, &views, Some(&directions), &mut sum);
                let decoded: Vec<Vec<f32>> = views.iter().map(|record| {
                    let mut row = vec![0f32; WIDTH];
                    format.decode(record, &mut row);
                    row
                }).collect();
                let gains: Vec<f64> = views.iter().map(|r| f64::from(read_gain(format, r, WIDTH))).collect();
                for i in 0..WIDTH {
                    let (mut exact, mut magnitude) = (0f64, 0f64);
                    for rank in 0..ranks {
                        let (d, back) = (f64::from(decoded[rank][i]), gains[rank] * f64::from(bf16(q[rank][i])));
                        exact += d + back;
                        magnitude += d.abs() + back.abs();
                    }
                    assert!((f64::from(sum[i]) - exact).abs() <= gamma(2 * ranks) * magnitude,
                        "{format:?} R={ranks} column {i}: {} vs {exact}", sum[i]);
                }
            }
        }
    }

    #[test]
    fn ranks_first_records_add_back_after_the_rank_sum_and_interleaved_records_inside_it() {
        // Two ranks whose decoded values cancel exactly expose the order: the integer
        // order sums the decodes first (exact zero), then adds both gains.
        let mut rng = Lcg(41);
        let q = direction(&mut rng);
        let y = partial(&mut rng, &q, 12.0);
        let negated: Vec<f32> = y.iter().map(|v| -v).collect();
        for format in [ReferenceFormat::I8, ReferenceFormat::Fp8] {
            let mut a = vec![0u8; format.record_bytes(WIDTH, true).unwrap()];
            let mut b = a.clone();
            send(format, &y, Some(&q), &mut a);
            send(format, &negated, Some(&q), &mut b);
            let mut sum = vec![0f32; WIDTH];
            combine(format, &[&a[..], &b[..]], Some(&[&q[..], &q[..]]), &mut sum);
            let (ga, gb) = (read_gain(format, &a, WIDTH), read_gain(format, &b, WIDTH));
            let mut first = vec![0f32; WIDTH];
            let mut second = vec![0f32; WIDTH];
            format.decode(&a, &mut first);
            format.decode(&b, &mut second);
            for i in 0..WIDTH {
                let q = bf16(q[i]);
                let expected = if format.sums_ranks_first() {
                    gb.mul_add(q, ga.mul_add(q, (0.0 + first[i]) + second[i]))
                } else {
                    gb.mul_add(q, ga.mul_add(q, 0.0 + first[i]) + second[i])
                };
                assert_eq!(sum[i].to_bits(), expected.to_bits(), "{format:?} column {i}");
            }
        }
    }

    #[test]
    fn a_row_has_the_same_bytes_in_a_prefill_unit_and_a_decode_step() {
        let mut rng = Lcg(53);
        let q = direction(&mut rng);
        let rows: Vec<Vec<f32>> = (0..3).map(|k| partial(&mut rng, &q, k as f32 * 2.0 - 1.0)).collect();
        for format in ReferenceFormat::ALL {
            let bytes = format.record_bytes(WIDTH, true).unwrap();
            let mut unit = vec![0u8; 3 * bytes];
            for (row, record) in rows.iter().zip(unit.chunks_exact_mut(bytes)) {
                send(format, row, Some(&q), record);
            }
            let mut step = vec![0u8; bytes];
            send(format, &rows[1], Some(&q), &mut step);
            assert_eq!(&unit[bytes..2 * bytes], &step[..], "{format:?}");
        }
    }

    #[test]
    fn fp8_codec_matches_its_scale_rule() {
        assert_eq!(fp8_scale(448.0), (1.0, 127));
        assert_eq!(fp8_scale(449.0), (2.0, 128));
        assert_eq!(fp8_scale(1.75), (2f32.powi(-8), 119));
        assert_eq!(fp8_scale(1.7500001).1, 120);
        assert_eq!(fp8_scale(1e-40).1, 0);
        assert_eq!((e4m3_code(448.0), e4m3_code(1000.0), e4m3_code(-1.0)), (0x7E, 0x7E, 0xB8));
        assert_eq!((e4m3_code(1.0625), e4m3_code(1.1875)), (0x38, 0x3A), "ties to the even mantissa");
        assert_eq!(e4m3_code(2f32.powi(-10)), 0, "half the smallest subnormal rounds to even zero");
        for code in 0..=0x7Eu8 {
            assert_eq!(e4m3_code(e4m3(code)), code);
        }
        let mut rng = Lcg(3);
        let row: Vec<f32> = (0..1024).map(|i| rng.unit() * 2f32.powi((i / 32) as i32 - 16)).collect();
        let mut record = vec![0u8; 1056];
        fp8_encode(&row, &mut record);
        let mut back = vec![0f32; 1024];
        fp8_decode(&record, &mut back);
        for (values, decoded) in row.chunks(32).zip(back.chunks(32)) {
            // Half a 3-bit mantissa ulp, or half an E4M3 subnormal step (2^-10 of a scale
            // that is at least amax / 448).
            let amax = values.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (v, d) in values.iter().zip(decoded) {
                assert!((v - d).abs() <= v.abs() / 16.0 + amax * 2f32.powi(-10) / 224.0, "{v} -> {d}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "every direction is as wide as the sum")]
    fn combine_refuses_a_direction_narrower_than_the_sum() {
        let width = 1024;
        let format = ReferenceFormat::I6;
        let record = vec![0u8; format.record_bytes(width, true).unwrap()];
        let short = vec![0u16; width - 256];
        let mut sum = vec![0f32; width];
        combine(format, &[&record], Some(&[&short]), &mut sum);
    }

    #[test]
    #[should_panic(expected = "partial and direction widths differ")]
    fn residual_refuses_mismatched_widths() {
        residual(&[0.0; 512], &[0; 256], 1.0);
    }
}
