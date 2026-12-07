//! The BMS block-mean header codec, `sealkv_i4` (RFC #402 R3 C9), and its byte layout. This is
//! the reference the B2/B3 writer, seal and oracle kernels match byte for byte.
//!
//! One header stores the means of one 16-token block. Each head's means are one symmetric
//! INT4 group: signed codes `q` in `-7..=7` with one FP16 scale `s` rounded up, read back as
//! `q * s`. A plane of `heads` heads of `dims` means is every head's packed codes (head
//! major, `dims / 2` bytes each, the low nibble is the even channel), then every head's FP16
//! scale (little endian), then zero padding to [`KV_INT_RECORD_ALIGN`]. A stored nibble is
//! `q & 0xF` (two's complement), so an all-zero header decodes to exact `+0.0` everywhere
//! (`q = 0`, `s = +0.0`): an open page needs no special initialization. Kernels may XOR a
//! word with `0x8888_8888` to get offset-binary nibbles (`q + 8`).
//!
//! | Header | Planes | 8 x 128 GQA / 512 MLA |
//! |---|---|---|
//! | GQA `i4m` | K plane, then V plane, each 16 B aligned | 528 + 528 = 1,056 B |
//! | GQA `i8:i4m` | V plane | 528 B |
//! | GQA plane pages | the K or V plane page's own plane (`i8:i4m` K: none) | 528 B |
//! | MLA `i4m` / `i4m:i8` / NoPE | the 512-dim latent as one head | 256 + 2 -> 272 B |
use super::format::MLA_LATENT_DIMS;
use super::int_format::{check_dims, GqaBmsKvLayout, KvByteRange, KV_BMS_BLOCK_ROWS, KV_INT_RECORD_ALIGN};

/// Bytes of one FP16 header scale.
const SCALE_BYTES: usize = 2;
/// Sanitization bound, exact `2^126` (K1 `KV_INT_MAX_ABS_INPUT`).
const MAX_ABS_INPUT: f32 = f32::from_bits(0x7E80_0000);
/// Smallest FP16 subnormal, `2^-24`: the floor of a nonzero scale.
const FP16_MIN_SUBNORMAL: f32 = f32::from_bits(0x3380_0000);
/// Largest finite FP16: the ceiling of a scale.
const FP16_MAX: f32 = 65_504.0;

const fn align_up(value: usize, align: usize) -> usize { value.div_ceil(align) * align }

/// The `sealkv_i4` header codec (RFC C9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SealKvI4 {}

impl SealKvI4 {
    pub const LABEL: &'static str = "sealkv_i4";
    /// Largest code magnitude; `-8` (nibble `0x8`) is never written.
    pub const QMAX: i8 = 7;

    /// K1's write sanitization: NaN and `-0.0` become `+0.0`, then clamp to `[-2^126, 2^126]`.
    pub fn sanitize(x: f32) -> f32 {
        if x.is_nan() || x == 0.0 { 0.0 } else { x.clamp(-MAX_ABS_INPUT, MAX_ABS_INPUT) }
    }

    /// FP16 bits of the scale of a head whose largest sanitized `|mean|` is `max_abs`: `+0`
    /// when it is 0, else `cvt.rp.f16(clamp(div.rn(max_abs, 7), 2^-24, 65504))`.
    pub fn scale_bits(max_abs: f32) -> u16 {
        if max_abs == 0.0 { return 0; }
        f32_to_f16_bits_rp((max_abs / 7.0).clamp(FP16_MIN_SUBNORMAL, FP16_MAX))
    }

    /// The signed code of `x` at `scale`: `cvt.rni(clamp(div.rn(sanitize(x), scale), -7, 7))`.
    pub fn code(x: f32, scale: f32) -> i8 {
        if scale == 0.0 { return 0; }
        (Self::sanitize(x) / scale).clamp(-7.0, 7.0).round_ties_even() as i8
    }

    /// The stored nibble of code `q` (two's complement).
    pub const fn nibble(q: i8) -> u8 { (q as u8) & 0xF }

    /// The signed code a stored nibble holds (sign extension).
    pub const fn value(nibble: u8) -> i8 { ((nibble << 4) as i8) >> 4 }

    /// Encodes one head's `means` (an even count) into `codes` (`means.len() / 2` bytes, low
    /// nibble the even channel) and returns its FP16 scale bits.
    pub fn encode_head(means: &[f32], codes: &mut [u8]) -> u16 {
        assert!(codes.len() * 2 == means.len(), "two means per code byte");
        let max_abs = means.iter().map(|&x| Self::sanitize(x).abs()).fold(0.0, f32::max);
        let bits = Self::scale_bits(max_abs);
        let scale = f16_bits_to_f32(bits);
        for (byte, pair) in codes.iter_mut().zip(means.as_chunks::<2>().0) {
            *byte = Self::nibble(Self::code(pair[0], scale)) | Self::nibble(Self::code(pair[1], scale)) << 4;
        }
        bits
    }

    /// Decodes one head: `out[i] = value(nibble i) * s` (exact in FP32: a 4-bit code times an
    /// 11-bit FP16 significand), so all-zero bytes give `+0.0`.
    pub fn decode_head(codes: &[u8], scale_bits: u16, out: &mut [f32]) {
        assert_eq!(codes.len() * 2, out.len(), "two means per code byte");
        let scale = f16_bits_to_f32(scale_bits);
        for (pair, &byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
            pair[0] = f32::from(Self::value(byte & 0xF)) * scale;
            pair[1] = f32::from(Self::value(byte >> 4)) * scale;
        }
    }
}

/// One `sealkv_i4` plane of a header record: `heads` heads of `dims` means. Offsets are within
/// the header record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BmsHeaderPlane {
    pub heads: usize,
    pub dims: usize,
    /// The plane's bytes, zero padding included (16 B aligned start and length).
    pub span: KvByteRange,
    /// Every head's codes, head `h` at `codes.offset + h * dims / 2`.
    pub codes: KvByteRange,
    /// Every head's FP16 scale, head `h` at `scales.offset + 2 h`.
    pub scales: KvByteRange,
}

impl BmsHeaderPlane {
    /// The plane at `offset` (16 B aligned) of a header record.
    pub const fn at(offset: usize, heads: usize, dims: usize) -> Self {
        assert!(heads > 0, "a header plane holds at least one head");
        assert!(offset.is_multiple_of(KV_INT_RECORD_ALIGN), "header planes are 16 B aligned");
        check_dims(dims);
        let codes = KvByteRange { offset, bytes: heads * dims / 2 };
        let scales = KvByteRange { offset: codes.end(), bytes: heads * SCALE_BYTES };
        let span = KvByteRange { offset, bytes: align_up(codes.bytes + scales.bytes, KV_INT_RECORD_ALIGN) };
        Self { heads, dims, span, codes, scales }
    }

    /// The MLA header: the 512-dim latent as one head, 272 B.
    pub const fn mla() -> Self { Self::at(0, 1, MLA_LATENT_DIMS) }

    /// Head `head`'s code bytes.
    pub const fn head_codes(self, head: usize) -> KvByteRange {
        assert!(head < self.heads, "head out of range");
        KvByteRange { offset: self.codes.offset + head * self.dims / 2, bytes: self.dims / 2 }
    }

    /// Head `head`'s FP16 scale bytes.
    pub const fn head_scale(self, head: usize) -> KvByteRange {
        assert!(head < self.heads, "head out of range");
        KvByteRange { offset: self.scales.offset + head * SCALE_BYTES, bytes: SCALE_BYTES }
    }

    /// Writes the plane's whole span of `record` (padding zeroed) from head-major `means`.
    pub fn encode(self, means: &[f32], record: &mut [u8]) {
        assert_eq!(means.len(), self.heads * self.dims, "one mean per head channel");
        record[self.span.offset..self.span.end()].fill(0);
        for (head, means) in means.chunks_exact(self.dims).enumerate() {
            let codes = self.head_codes(head);
            let bits = SealKvI4::encode_head(means, &mut record[codes.offset..codes.end()]);
            let scale = self.head_scale(head);
            record[scale.offset..scale.end()].copy_from_slice(&bits.to_le_bytes());
        }
    }

    /// Reads the plane's head-major means from `record`.
    pub fn decode(self, record: &[u8], out: &mut [f32]) {
        assert_eq!(out.len(), self.heads * self.dims, "one mean per head channel");
        for (head, out) in out.chunks_exact_mut(self.dims).enumerate() {
            let codes = self.head_codes(head);
            let scale = self.head_scale(head);
            let bits = u16::from_le_bytes([record[scale.offset], record[scale.offset + 1]]);
            SealKvI4::decode_head(&record[codes.offset..codes.end()], bits, out);
        }
    }
}

/// A GQA row page's header record: `i4m` stores the K plane then the V plane, `i8:i4m` the V
/// plane alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GqaBmsHeader {
    pub k: Option<BmsHeaderPlane>,
    pub v: BmsHeaderPlane,
    pub record_bytes: usize,
}

impl GqaBmsHeader {
    pub const fn new(layout: GqaBmsKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize) -> Self {
        let (k, v_offset) = match layout {
            GqaBmsKvLayout::I4m => {
                let k = BmsHeaderPlane::at(0, kv_heads, k_dim);
                (Some(k), k.span.end())
            }
            GqaBmsKvLayout::I8I4m => (None, 0),
        };
        let v = BmsHeaderPlane::at(v_offset, kv_heads, v_dim);
        Self { k, v, record_bytes: v.span.end() }
    }
}

/// The RFC C1 (R3) mean of one channel over one 16-token block of BF16 rows: each value is
/// rounded to BF16 (RNE, as the Torch oracle's `.to(bfloat16)`; a no-op on BF16 rows),
/// sanitized like K1 and scaled by an exact `2^-4` *first*, then the 16 scaled values are summed
/// in FP32 (`add.rn`, no FMA, no reassociation, no FTZ) by the balanced pairwise tree in index
/// order, `(((y0+y1)+(y2+y3))+((y4+y5)+(y6+y7))) + (((y8+y9)+(y10+y11))+((y12+y13)+(y14+y15)))`,
/// and the sum is sanitized once more (as the oracle and kernels do). Scaling first keeps every
/// partial sum within `2^126` (16 x `2^126` would overflow), so `|mean| <= 2^126`. On BF16 rows
/// every `y` is exact (8 significant bits, so even a subnormal `y` is a multiple of `2^-137`)
/// and subnormal sums are exact, so the tree equals sum-then-scale whenever that does not
/// overflow; the tree is still the definition, and kernels match it exactly.
pub fn bms_block_mean(x: &[f32; KV_BMS_BLOCK_ROWS]) -> f32 {
    let y = x.map(|v| SealKvI4::sanitize(round_bf16(v)) * 0.0625);
    let pair = |t: usize| y[t] + y[t + 1];
    let quad = |t: usize| pair(t) + pair(t + 2);
    let oct = |t: usize| quad(t) + quad(t + 4);
    SealKvI4::sanitize(oct(0) + oct(8))
}

/// FP32 -> BF16 -> FP32 with round to nearest even; NaN stays NaN.
fn round_bf16(x: f32) -> f32 {
    if x.is_nan() { return x; }
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// `cvt.rp.f16.f32` (round toward `+inf`) of a finite `x` in `[2^-24, 65504]`.
fn f32_to_f16_bits_rp(x: f32) -> u16 {
    assert!((FP16_MIN_SUBNORMAL..=FP16_MAX).contains(&x), "scales are clamped to the FP16 range");
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let significand = (bits & 0x7F_FFFF) | 0x80_0000;
    // Normal FP16 keeps 11 significant bits (the implicit 1 lands on the exponent field's low
    // bit, hence the `exp + 14` base); a subnormal keeps the multiples of 2^-24.
    let (base, shift) = if exp >= -14 { ((exp + 14) as u32, 13) } else { (0, (-1 - exp) as u32) };
    let kept = (base << 10) + (significand >> shift);
    let inexact = significand & ((1 << shift) - 1) != 0;
    (kept + u32::from(inexact)) as u16
}

/// Exact FP16 -> FP32 widening (`cvt.f32.f16`, no `.ftz`).
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from(h >> 10) & 0x1F;
    let mantissa = u32::from(h & 0x3FF);
    let magnitude = match exp {
        0 => (mantissa as f32 * FP16_MIN_SUBNORMAL).to_bits(),
        31 => 0x7F80_0000 | mantissa << 13,
        _ => (exp + 112) << 23 | mantissa << 13,
    };
    f32::from_bits(sign | magnitude)
}

#[cfg(test)]
#[path = "bms_header_tests.rs"]
mod tests;
