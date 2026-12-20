//! Shared FITQ 2.0 streaming load transforms (pure CPU, bounded transient buffers, zero extra resident bytes).
//!
//! All layouts match SparkInfer `origin/master` (`b12x/gemm/trellis_linear/_fitq2.py`,
//! `tests/_reference/fitq2_trellis.py`, and C6 routed `prepare.py`) and `#1060`
//! (`DESIGN-lowbit.md` N64-major routed restaging).
use crate::formats::{
    dense_trellis::TrellisSide,
    exl3_storage::{
        fitq_dense_code, tile_bytes, FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5,
        FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6,
    },
};
use std::{collections::BTreeMap, ops::Range};
use thiserror::Error;

/// Native 16-bit F16 `+1.0` bit pattern (`suh`/`svh` sign bit 0).
pub const SIGN_POS_F16_BITS: u16 = 0x3C00;
/// Native 16-bit F16 `-1.0` bit pattern (`suh`/`svh` sign bit 1).
pub const SIGN_NEG_F16_BITS: u16 = 0xBC00;

/// U32 word count of one 16x16 `fq6` (`fitq_q4k6`, marker 1046) tile.
pub const FITQ2_FQ6_TILE_WORDS: usize = 48;
/// Byte count of one 16x16 `fq6` tile (`48 * 4 = 192` bytes).
pub const FITQ2_FQ6_TILE_BYTES: usize = FITQ2_FQ6_TILE_WORDS * 4;
/// U32 word count of one 16x16 `fq4` (`fitq_t4`, marker 4) tile.
pub const FITQ2_FQ4_TILE_WORDS: usize = 32;
/// Byte count of one 16x16 `fq4` tile (`32 * 4 = 128` bytes).
pub const FITQ2_FQ4_TILE_BYTES: usize = FITQ2_FQ4_TILE_WORDS * 4;
/// Byte count of one 16x16 `plain8` tile (`16 * 16 = 256` bytes).
pub const FITQ2_PLAIN8_TILE_BYTES: usize = 256;
/// Number of adjacent N16 tiles in one N64-major routed group (`4 * 16 = 64` outputs).
pub const N64_TILES_PER_GROUP: usize = 4;

/// Canonical FITQ 2.0 sub-2-bit low-code markers (`20000 + 100K`, `#1051`/`#1052`).
/// Low codes remain planar on disk and at load (no word interleave restaging).
pub const FITQ2_FQ0P5_MARKER: u32 = 20050;
pub const FITQ2_FQ0P75_MARKER: u32 = 20075;
pub const FITQ2_FQ1_MARKER: u32 = 20100;
pub const FITQ2_FQ1P25_MARKER: u32 = 20125;
pub const FITQ2_FQ1P5_MARKER: u32 = 20150;
pub const FITQ2_FQ1P75_MARKER: u32 = 20175;

/// Exact whole-word interleave for planar FITQ 2.0 `fq6` tiles (`[C0..15][F0..31]`),
/// matching SparkInfer `b12x/gemm/trellis_linear/_fitq2.py:FITQ2_FQ6_STAGED_ORDER`.
///
/// For each lane group `g in 0..8`, staged words `6*g .. 6*g+6` hold planar words
/// `(2*g, 2*g+1, 16+4*g, 18+4*g, 17+4*g, 19+4*g)` so each lane loads its coarse
/// pair and fine pair with two aligned 8-byte loads.
///
/// CuteAFD's streaming loader is the SOLE authoritative owner of this transform
/// for both dense `fq6` and routed `fq6` (single-code and mixed-tier).
pub const FITQ2_FQ6_STAGED_ORDER: [usize; FITQ2_FQ6_TILE_WORDS] = [
    0, 1, 16, 18, 17, 19,
    2, 3, 20, 22, 21, 23,
    4, 5, 24, 26, 25, 27,
    6, 7, 28, 30, 29, 31,
    8, 9, 32, 34, 33, 35,
    10, 11, 36, 38, 37, 39,
    12, 13, 40, 42, 41, 43,
    14, 15, 44, 46, 45, 47,
];

/// Exact whole-word reorder for planar FITQ 2.0 `fq4` tiles (`[C0..15][F0..15]`),
/// matching SparkInfer `#1056` (`b12x/gemm/trellis_linear/_fitq2.py:FITQ2_FQ4_STAGED_ORDER`).
///
/// For each lane group `g in 0..8`, staged words `4*g .. 4*g+4` hold planar words
/// `(2*g, 2*g+1, 16+2*g, 17+2*g)` so each lane group's four words are 16 contiguous bytes.
///
/// CuteAFD's streaming loader is the SOLE authoritative owner of this transform
/// for both dense `fq4` and routed `fq4` (single-code and mixed-tier).
pub const FITQ2_FQ4_STAGED_ORDER: [usize; FITQ2_FQ4_TILE_WORDS] = [
    0, 1, 16, 17,
    2, 3, 18, 19,
    4, 5, 20, 21,
    6, 7, 22, 23,
    8, 9, 24, 25,
    10, 11, 26, 27,
    12, 13, 28, 29,
    14, 15, 30, 31,
];

/// Per-tile word transform applied at load time to packed FITQ 2.0 trellis streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileWordTransform {
    /// Keep planar `[C][F]` words verbatim (all sub-2-bit low codes `fq0p5..fq1p75`,
    /// `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4p5`, `fq5`, `fq5p5`).
    Planar,
    /// Apply [`FITQ2_FQ4_STAGED_ORDER`] once (`fq4`, marker `4`).
    Fq4StagedOrder,
    /// Apply [`FITQ2_FQ6_STAGED_ORDER`] once (`fq6`, marker `1046`).
    Fq6StagedOrder,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Fitq2TransformError {
    #[error("FITQ 2.0 transform: empty {0}")]
    EmptyExtent(&'static str),
    #[error("FITQ 2.0 transform: {axis} = {size} must be a positive multiple of {multiple}")]
    MisalignedDimension {
        axis: &'static str,
        size: usize,
        multiple: usize,
    },
    #[error("FITQ 2.0 transform: {what} extent mismatch (expected {expected} bytes, got {actual})")]
    ExtentMismatch {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("FITQ 2.0 transform: sign bitset for n={n} has nonzero unused high bits {trailing_bits:#010x}")]
    NonZeroUnusedSignBits { n: usize, trailing_bits: u32 },
    #[error("FITQ 2.0 transform: F16 sign[{index}] = {bits:#06x} is not +-1.0 (0x3c00 / 0xbc00)")]
    InvalidSignValue { index: usize, bits: u16 },
    #[error("FITQ 2.0 transform: range {start}..{end} out of bounds for length {total}")]
    RangeOutOfBounds {
        start: usize,
        end: usize,
        total: usize,
    },
    #[error("FITQ 2.0 transform: unsupported FITQ 2.0 code marker {marker}")]
    UnsupportedCode { marker: u32 },
    #[error("FITQ 2.0 transform: invalid TP shard rank {rank} for world {ranks}")]
    InvalidShard { rank: usize, ranks: usize },
    #[error("FITQ 2.0 transform: arithmetic overflow computing {0}")]
    Overflow(&'static str),
}

/// Canonical 16x16 tile byte width for every FITQ 2.0 code name (`fq0p5`..`fq6` and `plain8`).
///
/// Includes sub-2-bit codes (`fq0p5`..`fq1p75`) so shared staging transforms (such as
/// N64-major expert restaging in `#1060`) can validate tile widths across the full spec.
pub const fn fitq2_code_tile_bytes(code: &str) -> Option<usize> {
    match code.as_bytes() {
        b"fq0p5" => Some(16),
        b"fq0p75" => Some(24),
        b"fq1" => Some(32),
        b"fq1p25" => Some(40),
        b"fq1p5" => Some(48),
        b"fq1p75" => Some(56),
        b"fq2" => Some(64),
        b"fq2p5" => Some(80),
        b"fq3" => Some(96),
        b"fq3p5" => Some(112),
        b"fq4" => Some(128),
        b"fq4p5" => Some(144),
        b"fq5" => Some(160),
        b"fq5p5" => Some(176),
        b"fq6" => Some(192),
        b"plain8" => Some(256),
        _ => None,
    }
}

/// Whether `marker` is one of the six FITQ 2.0 sub-2-bit low-code markers (`20000 + 100K`).
pub const fn is_low_fitq2_marker(marker: u32) -> bool {
    matches!(
        marker,
        FITQ2_FQ0P5_MARKER
            | FITQ2_FQ0P75_MARKER
            | FITQ2_FQ1_MARKER
            | FITQ2_FQ1P25_MARKER
            | FITQ2_FQ1P5_MARKER
            | FITQ2_FQ1P75_MARKER
    )
}

/// Canonical `(marker, u32_words_per_tile)` for a FITQ 2.0 sub-2-bit low-code name.
pub const fn fitq2_low_code_marker(code: &str) -> Option<(u32, usize)> {
    match code.as_bytes() {
        b"fq0p5" => Some((FITQ2_FQ0P5_MARKER, 4)),
        b"fq0p75" => Some((FITQ2_FQ0P75_MARKER, 6)),
        b"fq1" => Some((FITQ2_FQ1_MARKER, 8)),
        b"fq1p25" => Some((FITQ2_FQ1P25_MARKER, 10)),
        b"fq1p5" => Some((FITQ2_FQ1P5_MARKER, 12)),
        b"fq1p75" => Some((FITQ2_FQ1P75_MARKER, 14)),
        _ => None,
    }
}

/// Exact 16x16 tile byte width for any FITQ 2.0 internal marker (including sub-2-bit low codes
/// `20050..20175`, standard packed codes `fq2..fq6`, and `plain8 = 8`).
pub const fn fitq2_marker_tile_bytes(marker: u32) -> Option<usize> {
    match marker {
        FITQ2_FQ0P5_MARKER => Some(16),
        FITQ2_FQ0P75_MARKER => Some(24),
        FITQ2_FQ1_MARKER => Some(32),
        FITQ2_FQ1P25_MARKER => Some(40),
        FITQ2_FQ1P5_MARKER => Some(48),
        FITQ2_FQ1P75_MARKER => Some(56),
        _ if is_standard_packed_fitq2_marker(marker) => Some(tile_bytes(marker as usize)),
        8 => Some(FITQ2_PLAIN8_TILE_BYTES),
        _ => None,
    }
}

const fn is_standard_packed_fitq2_marker(marker: u32) -> bool {
    matches!(
        marker as usize,
        FITQ_FQ2
            | FITQ_Q3K2P5
            | FITQ_FQ3
            | FITQ_Q2K3P5
            | 4
            | FITQ_Q3K4P5
            | FITQ_Q3K5
            | FITQ_Q3K5P5
            | FITQ_Q4K6
    )
}

/// Whether packed 16x16 tiles for `marker` require `FITQ2_FQ6_STAGED_ORDER` on load.
pub const fn tile_needs_fq6_interleave(marker: u32) -> bool {
    marker as usize == FITQ_Q4K6
}

/// Whether packed 16x16 tiles for `marker` require `FITQ2_FQ4_STAGED_ORDER` on load (`#1056`).
pub const fn tile_needs_fq4_interleave(marker: u32) -> bool {
    marker == 4
}

/// Load-time per-tile word transform for a packed FITQ 2.0 trellis marker.
///
/// - `fq4` (`4`): [`TileWordTransform::Fq4StagedOrder`] (`#1056`)
/// - `fq6` (`1046`): [`TileWordTransform::Fq6StagedOrder`]
/// - All other packed codes including sub-2-bit low codes (`20050..20175`): [`TileWordTransform::Planar`]
pub const fn tile_word_transform(marker: u32) -> Option<TileWordTransform> {
    if !is_packed_fitq2_marker(marker) {
        return None;
    }
    Some(match marker as usize {
        4 => TileWordTransform::Fq4StagedOrder,
        FITQ_Q4K6 => TileWordTransform::Fq6StagedOrder,
        _ => TileWordTransform::Planar,
    })
}

/// Whether a packed trellis marker is one of the 15 FITQ 2.0 packed codes (`fq0p5`..`fq6`).
pub const fn is_packed_fitq2_marker(marker: u32) -> bool {
    is_low_fitq2_marker(marker) || is_standard_packed_fitq2_marker(marker)
}

/// Exact U32-bitset byte length (`ceil(n / 32) * 4`) for `n` 1-bit signs.
pub fn sign_bitset_bytes(n: usize) -> Result<usize, Fitq2TransformError> {
    if n == 0 {
        return Err(Fitq2TransformError::EmptyExtent("sign count"));
    }
    n.div_ceil(32)
        .checked_mul(4)
        .ok_or(Fitq2TransformError::Overflow("sign bitset byte length"))
}

/// Validate a FITQ 2.0 1-bit LSB-first U32 sign bitset for `n` signs.
///
/// Fails closed on zero `n`, wrong byte length, or any nonzero unused high bits
/// in the final U32 word when `n % 32 != 0`.
pub fn validate_sign_bitset(bits: &[u8], n: usize) -> Result<(), Fitq2TransformError> {
    let expected = sign_bitset_bytes(n)?;
    if bits.len() != expected {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "sign bitset",
            expected,
            actual: bits.len(),
        });
    }
    let rem = n % 32;
    if rem != 0 {
        let last = u32::from_le_bytes(
            bits[expected - 4..expected]
                .try_into()
                .expect("checked 4-byte tail"),
        );
        let unused = last & !((1u32 << rem) - 1);
        if unused != 0 {
            return Err(Fitq2TransformError::NonZeroUnusedSignBits {
                n,
                trailing_bits: unused,
            });
        }
    }
    Ok(())
}

/// Unpack a sub-range `range` of an `n`-element U32 LSB-first sign bitset into native F16 `+-1.0`
/// (`0x3c00` for bit 0 => `+1.0`, `0xbc00` for bit 1 => `-1.0`).
///
/// Always validates the full bitset (including zero unused high bits).
pub fn unpack_signs_f16_range_into(
    bits: &[u8],
    total_n: usize,
    range: Range<usize>,
    dst: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    validate_sign_bitset(bits, total_n)?;
    if range.start > range.end || range.end > total_n {
        return Err(Fitq2TransformError::RangeOutOfBounds {
            start: range.start,
            end: range.end,
            total: total_n,
        });
    }
    let expected_dst = range
        .len()
        .checked_mul(2)
        .ok_or(Fitq2TransformError::Overflow("unpacked F16 sign bytes"))?;
    if dst.len() != expected_dst {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "unpacked F16 signs",
            expected: expected_dst,
            actual: dst.len(),
        });
    }
    for (out_idx, bit_idx) in range.enumerate() {
        let bit = (bits[bit_idx / 8] >> (bit_idx % 8)) & 1;
        let half = if bit == 0 {
            SIGN_POS_F16_BITS
        } else {
            SIGN_NEG_F16_BITS
        };
        dst[out_idx * 2..out_idx * 2 + 2].copy_from_slice(&half.to_le_bytes());
    }
    Ok(())
}

/// Unpack an entire `n`-element U32 LSB-first sign bitset into native F16 `+-1.0` bytes.
pub fn unpack_signs_f16_into(
    bits: &[u8],
    n: usize,
    dst: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    unpack_signs_f16_range_into(bits, n, 0..n, dst)
}

/// Convenience allocating wrapper around [`unpack_signs_f16_into`].
///
/// Validates the source bitset and output extent before allocating the `2 * n` byte buffer.
pub fn unpack_signs_f16(bits: &[u8], n: usize) -> Result<Vec<u8>, Fitq2TransformError> {
    validate_sign_bitset(bits, n)?;
    let len = n
        .checked_mul(2)
        .ok_or(Fitq2TransformError::Overflow("unpacked F16 sign bytes"))?;
    let mut out = vec![0u8; len];
    unpack_signs_f16_into(bits, n, &mut out)?;
    Ok(out)
}

/// Exact inverse of [`unpack_signs_f16_into`]: pack native F16 `+-1.0` signs into a U32 LSB-first
/// bitset with unused high bits zeroed. Fails closed on any non-`+-1.0` F16 bit pattern.
pub fn pack_signs_f16_into(
    signs_f16: &[u8],
    n: usize,
    dst: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    let expected_dst = sign_bitset_bytes(n)?;
    let expected_src = n
        .checked_mul(2)
        .ok_or(Fitq2TransformError::Overflow("F16 sign byte extent"))?;
    if signs_f16.len() != expected_src {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "F16 signs",
            expected: expected_src,
            actual: signs_f16.len(),
        });
    }
    if dst.len() != expected_dst {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "sign bitset destination",
            expected: expected_dst,
            actual: dst.len(),
        });
    }
    dst.fill(0);
    for (i, pair) in signs_f16.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        match bits {
            SIGN_POS_F16_BITS => {}
            SIGN_NEG_F16_BITS => dst[i / 8] |= 1u8 << (i % 8),
            _ => {
                return Err(Fitq2TransformError::InvalidSignValue { index: i, bits });
            }
        }
    }
    Ok(())
}

/// Transient load-session cache for unpacked F16 input signs, keyed strictly by
/// `sign_in` manifest record identity (never by value comparison).
///
/// Projections sharing a `sign_in` record (e.g., Q/K/V or gate/up) read and unpack
/// its bitset once. Callers should evict each record via [`Self::evict`] immediately
/// after its last planned use and drop the cache as soon as staging completes.
#[derive(Debug, Default)]
pub struct SignUnpackCache {
    entries: BTreeMap<String, Vec<u8>>,
    unique_unpacks: usize,
    cache_hits: usize,
    cached_bytes: usize,
    live_capacity_bytes: usize,
    peak_live_bytes: usize,
}

impl SignUnpackCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn insert_entry(
        &mut self,
        record_key: String,
        unpacked: Vec<u8>,
    ) -> Result<(), Fitq2TransformError> {
        let new_len = unpacked.len();
        let new_cap = unpacked.capacity();
        let (prev_len, prev_cap) = self
            .entries
            .get(&record_key)
            .map_or((0, 0), |v| (v.len(), v.capacity()));
        let next_cached = (self.cached_bytes - prev_len)
            .checked_add(new_len)
            .ok_or(Fitq2TransformError::Overflow("cached sign bytes"))?;
        let next_cap = (self.live_capacity_bytes - prev_cap)
            .checked_add(new_cap)
            .ok_or(Fitq2TransformError::Overflow("live sign capacity bytes"))?;
        self.entries.insert(record_key, unpacked);
        self.cached_bytes = next_cached;
        self.live_capacity_bytes = next_cap;
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_capacity_bytes);
        debug_assert!(self.cached_bytes <= self.live_capacity_bytes);
        debug_assert!(self.peak_live_bytes >= self.live_capacity_bytes);
        Ok(())
    }

    /// Whether `record_key` is currently retained in the cache.
    pub fn contains(&self, record_key: &str) -> bool {
        self.entries.contains_key(record_key)
    }

    /// Return the unpacked F16 bytes for `record_key`, invoking `load_bits` and
    /// unpacking only on the first request for this record identity.
    pub fn get_or_unpack<B: AsRef<[u8]>>(
        &mut self,
        record_key: &str,
        n: usize,
        load_bits: impl FnOnce() -> anyhow::Result<B>,
    ) -> anyhow::Result<&[u8]> {
        let expected_bytes = n
            .checked_mul(2)
            .ok_or(Fitq2TransformError::Overflow("cached F16 sign extent"))?;
        if self.entries.contains_key(record_key) {
            let existing = &self.entries[record_key];
            anyhow::ensure!(
                existing.len() == expected_bytes,
                "sign record {record_key} length mismatch: cached {} bytes, requested {expected_bytes}",
                existing.len()
            );
            self.cache_hits += 1;
            return Ok(self.entries[record_key].as_slice());
        }
        let bits = load_bits()?;
        let unpacked = unpack_signs_f16(bits.as_ref(), n)?;
        self.insert_entry(record_key.to_owned(), unpacked)?;
        self.unique_unpacks += 1;
        Ok(self.entries[record_key].as_slice())
    }

    /// Return the unpacked F16 slice covering `range` of `record_key`.
    pub fn get_or_unpack_range<B: AsRef<[u8]>>(
        &mut self,
        record_key: &str,
        total_n: usize,
        range: Range<usize>,
        load_bits: impl FnOnce() -> anyhow::Result<B>,
    ) -> anyhow::Result<&[u8]> {
        if range.start > range.end || range.end > total_n {
            return Err(Fitq2TransformError::RangeOutOfBounds {
                start: range.start,
                end: range.end,
                total: total_n,
            }
            .into());
        }
        let full = self.get_or_unpack(record_key, total_n, load_bits)?;
        Ok(&full[range.start * 2..range.end * 2])
    }

    /// Evict `record_key` immediately after its last planned use, freeing its unpacked vector.
    pub fn evict(&mut self, record_key: &str) -> bool {
        if let Some(removed) = self.entries.remove(record_key) {
            self.cached_bytes -= removed.len();
            self.live_capacity_bytes -= removed.capacity();
            debug_assert!(self.cached_bytes <= self.live_capacity_bytes);
            if self.entries.is_empty() {
                debug_assert_eq!(self.cached_bytes, 0);
                debug_assert_eq!(self.live_capacity_bytes, 0);
            }
            true
        } else {
            false
        }
    }

    pub fn unique_unpacks(&self) -> usize {
        self.unique_unpacks
    }

    pub fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    pub fn cached_records(&self) -> usize {
        self.entries.len()
    }

    /// Total logical F16 byte length across all currently live cached sign vectors (O(1)).
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    /// Total allocated heap capacity across all currently live cached sign vectors (O(1)).
    pub fn live_capacity_bytes(&self) -> usize {
        self.live_capacity_bytes
    }

    /// Alias for [`Self::live_capacity_bytes`]: real live transient bytes held by this cache (O(1)).
    pub fn live_bytes(&self) -> usize {
        self.live_capacity_bytes
    }

    /// Peak live heap byte capacity observed across this cache's lifetime.
    pub fn peak_live_bytes(&self) -> usize {
        self.peak_live_bytes
    }

    /// Explicitly release all transient unpacked sign vectors.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.cached_bytes = 0;
        self.live_capacity_bytes = 0;
    }

    #[cfg(test)]
    pub(crate) fn insert_raw_for_test(
        &mut self,
        record_key: impl Into<String>,
        unpacked: Vec<u8>,
    ) -> Result<(), Fitq2TransformError> {
        self.insert_entry(record_key.into(), unpacked)
    }

    #[cfg(test)]
    pub(crate) fn assert_running_counters_match_entries(&self) {
        let sum_len: usize = self.entries.values().map(Vec::len).sum();
        let sum_cap: usize = self.entries.values().map(Vec::capacity).sum();
        assert_eq!(self.cached_bytes, sum_len);
        assert_eq!(self.live_capacity_bytes, sum_cap);
        assert_eq!(self.cached_bytes(), sum_len);
        assert_eq!(self.live_capacity_bytes(), sum_cap);
        assert_eq!(self.live_bytes(), sum_cap);
        assert!(self.peak_live_bytes >= sum_cap);
    }
}

/// Apply `FITQ2_FQ6_STAGED_ORDER` to one planar 192-byte (48-word) `fq6` tile.
pub fn stage_fq6_tile_bytes(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.len() != FITQ2_FQ6_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "planar fq6 tile",
            expected: FITQ2_FQ6_TILE_BYTES,
            actual: src.len(),
        });
    }
    if dst.len() != FITQ2_FQ6_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "staged fq6 tile",
            expected: FITQ2_FQ6_TILE_BYTES,
            actual: dst.len(),
        });
    }
    for (dst_word, &src_word) in FITQ2_FQ6_STAGED_ORDER.iter().enumerate() {
        let s = src_word * 4;
        let d = dst_word * 4;
        dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
    }
    Ok(())
}

/// Exact inverse of [`stage_fq6_tile_bytes`]: restore planar `[C][F]` order from one staged `fq6` tile.
pub fn unstage_fq6_tile_bytes(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.len() != FITQ2_FQ6_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "staged fq6 tile",
            expected: FITQ2_FQ6_TILE_BYTES,
            actual: src.len(),
        });
    }
    if dst.len() != FITQ2_FQ6_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "planar fq6 tile",
            expected: FITQ2_FQ6_TILE_BYTES,
            actual: dst.len(),
        });
    }
    for (src_word, &dst_word) in FITQ2_FQ6_STAGED_ORDER.iter().enumerate() {
        let s = src_word * 4;
        let d = dst_word * 4;
        dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
    }
    Ok(())
}

/// Apply `FITQ2_FQ6_STAGED_ORDER` across a contiguous slice of planar `fq6` tiles.
pub fn stage_fq6_tiles_into(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.is_empty() || src.len() % FITQ2_FQ6_TILE_BYTES != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "fq6 payload bytes",
            size: src.len(),
            multiple: FITQ2_FQ6_TILE_BYTES,
        });
    }
    if dst.len() != src.len() {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "staged fq6 tiles",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    for (src_tile, dst_tile) in src
        .chunks_exact(FITQ2_FQ6_TILE_BYTES)
        .zip(dst.chunks_exact_mut(FITQ2_FQ6_TILE_BYTES))
    {
        stage_fq6_tile_bytes(src_tile, dst_tile)?;
    }
    Ok(())
}

/// Exact inverse of [`stage_fq6_tiles_into`].
pub fn unstage_fq6_tiles_into(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.is_empty() || src.len() % FITQ2_FQ6_TILE_BYTES != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "staged fq6 payload bytes",
            size: src.len(),
            multiple: FITQ2_FQ6_TILE_BYTES,
        });
    }
    if dst.len() != src.len() {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "planar fq6 tiles",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    for (src_tile, dst_tile) in src
        .chunks_exact(FITQ2_FQ6_TILE_BYTES)
        .zip(dst.chunks_exact_mut(FITQ2_FQ6_TILE_BYTES))
    {
        unstage_fq6_tile_bytes(src_tile, dst_tile)?;
    }
    Ok(())
}

/// Apply `FITQ2_FQ4_STAGED_ORDER` (`#1056`) to one planar 128-byte (32-word) `fq4` tile.
pub fn stage_fq4_tile_bytes(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.len() != FITQ2_FQ4_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "planar fq4 tile",
            expected: FITQ2_FQ4_TILE_BYTES,
            actual: src.len(),
        });
    }
    if dst.len() != FITQ2_FQ4_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "staged fq4 tile",
            expected: FITQ2_FQ4_TILE_BYTES,
            actual: dst.len(),
        });
    }
    for (dst_word, &src_word) in FITQ2_FQ4_STAGED_ORDER.iter().enumerate() {
        let s = src_word * 4;
        let d = dst_word * 4;
        dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
    }
    Ok(())
}

/// Exact inverse of [`stage_fq4_tile_bytes`]: restore planar `[C][F]` order from one staged `fq4` tile.
pub fn unstage_fq4_tile_bytes(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.len() != FITQ2_FQ4_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "staged fq4 tile",
            expected: FITQ2_FQ4_TILE_BYTES,
            actual: src.len(),
        });
    }
    if dst.len() != FITQ2_FQ4_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "planar fq4 tile",
            expected: FITQ2_FQ4_TILE_BYTES,
            actual: dst.len(),
        });
    }
    for (src_word, &dst_word) in FITQ2_FQ4_STAGED_ORDER.iter().enumerate() {
        let s = src_word * 4;
        let d = dst_word * 4;
        dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
    }
    Ok(())
}

/// Apply `FITQ2_FQ4_STAGED_ORDER` across a contiguous slice of planar `fq4` tiles.
pub fn stage_fq4_tiles_into(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.is_empty() || src.len() % FITQ2_FQ4_TILE_BYTES != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "fq4 payload bytes",
            size: src.len(),
            multiple: FITQ2_FQ4_TILE_BYTES,
        });
    }
    if dst.len() != src.len() {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "staged fq4 tiles",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    for (src_tile, dst_tile) in src
        .chunks_exact(FITQ2_FQ4_TILE_BYTES)
        .zip(dst.chunks_exact_mut(FITQ2_FQ4_TILE_BYTES))
    {
        stage_fq4_tile_bytes(src_tile, dst_tile)?;
    }
    Ok(())
}

/// Exact inverse of [`stage_fq4_tiles_into`].
pub fn unstage_fq4_tiles_into(src: &[u8], dst: &mut [u8]) -> Result<(), Fitq2TransformError> {
    if src.is_empty() || src.len() % FITQ2_FQ4_TILE_BYTES != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "staged fq4 payload bytes",
            size: src.len(),
            multiple: FITQ2_FQ4_TILE_BYTES,
        });
    }
    if dst.len() != src.len() {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "planar fq4 tiles",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    for (src_tile, dst_tile) in src
        .chunks_exact(FITQ2_FQ4_TILE_BYTES)
        .zip(dst.chunks_exact_mut(FITQ2_FQ4_TILE_BYTES))
    {
        unstage_fq4_tile_bytes(src_tile, dst_tile)?;
    }
    Ok(())
}

/// Stage one 16x16 packed FITQ 2.0 trellis tile into its kernel word order.
///
/// - `fq6` (`marker == 1046`): applies [`FITQ2_FQ6_STAGED_ORDER`] once.
/// - `fq4` (`marker == 4`): applies [`FITQ2_FQ4_STAGED_ORDER`] once (`#1056`).
/// - All other packed FITQ 2.0 codes (including sub-2-bit low codes `20050..20175`
///   and `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4p5`, `fq5`, `fq5p5`): copies planar words verbatim.
/// - Shared by both dense and routed loaders so `fq4`/`fq6` staging has one authoritative path.
pub fn stage_tile_words_into(
    marker: u32,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    let Some(transform) = tile_word_transform(marker) else {
        return Err(Fitq2TransformError::UnsupportedCode { marker });
    };
    let width = fitq2_marker_tile_bytes(marker)
        .ok_or(Fitq2TransformError::UnsupportedCode { marker })?;
    if src.len() != width {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "packed FITQ 2.0 tile source",
            expected: width,
            actual: src.len(),
        });
    }
    if dst.len() != width {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "packed FITQ 2.0 tile destination",
            expected: width,
            actual: dst.len(),
        });
    }
    match transform {
        TileWordTransform::Fq6StagedOrder => stage_fq6_tile_bytes(src, dst),
        TileWordTransform::Fq4StagedOrder => stage_fq4_tile_bytes(src, dst),
        TileWordTransform::Planar => {
            dst.copy_from_slice(src);
            Ok(())
        }
    }
}

/// Extract one 16x16 `plain8` tile at `(n_start..n_start+16, k_start..k_start+16)` from a
/// row-major strip with row stride `row_stride_k` into `#1056` MC n-order lane layout (`256` bytes).
///
/// Matches SparkInfer `#1056` (`work/claude/fitq2-dense-opt-1056 @ c57f424d`,
/// `b12x/gemm/trellis_linear/_fitq2.py` & `tests/_reference/fitq2_trellis.py:PLAIN8_LANE_STEPS`):
/// byte `8*l + 4*h + v` of the tile is `rows[(n_start + 8*h + g) * row_stride_k + (k_start + 4*c + v)]`
/// where `g = l >> 2`, `c = l & 3`, `h in 0..2`, `v in 0..4` (equivalently staged U32 word
/// `2*l + h` is 2.0 step word `32*h + l`).
pub fn retile_plain8_tile_from_rows(
    rows: &[u8],
    row_stride_k: usize,
    n_start: usize,
    k_start: usize,
    dst_tile: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    if dst_tile.len() != FITQ2_PLAIN8_TILE_BYTES {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 tile",
            expected: FITQ2_PLAIN8_TILE_BYTES,
            actual: dst_tile.len(),
        });
    }
    let k_end = k_start
        .checked_add(16)
        .ok_or(Fitq2TransformError::Overflow("plain8 tile k_end"))?;
    if k_end > row_stride_k {
        return Err(Fitq2TransformError::RangeOutOfBounds {
            start: k_start,
            end: k_end,
            total: row_stride_k,
        });
    }
    let n_end = n_start
        .checked_add(16)
        .ok_or(Fitq2TransformError::Overflow("plain8 tile n_end"))?;
    let required_bytes = n_end
        .checked_mul(row_stride_k)
        .ok_or(Fitq2TransformError::Overflow("plain8 strip extent"))?;
    if rows.len() < required_bytes {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 row strip",
            expected: required_bytes,
            actual: rows.len(),
        });
    }
    for lane in 0..32 {
        let g = lane >> 2;
        let c = lane & 3;
        let row0 = n_start + g;
        let row1 = n_start + 8 + g;
        let col0 = k_start + 4 * c;
        let base = lane * 8;
        let s0 = row0 * row_stride_k + col0;
        let s1 = row1 * row_stride_k + col0;
        dst_tile[base..base + 4].copy_from_slice(&rows[s0..s0 + 4]);
        dst_tile[base + 4..base + 8].copy_from_slice(&rows[s1..s1 + 4]);
    }
    Ok(())
}

/// Validate `plain8` geometry (`n > 0`, `k > 0`, both multiples of 16, checked product).
pub fn check_plain8_geometry(n: usize, k: usize) -> Result<usize, Fitq2TransformError> {
    if n == 0 || n % 16 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "N",
            size: n,
            multiple: 16,
        });
    }
    if k == 0 || k % 16 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "K",
            size: k,
            multiple: 16,
        });
    }
    n.checked_mul(k)
        .ok_or(Fitq2TransformError::Overflow("plain8 matrix byte extent"))
}

/// Transform row-major `plain8` `u8 [N, K]` into `[K/16, N/16, 256]` Option-C lane-order tiles.
///
/// Fails closed if `N == 0`, `K == 0`, `N % 16 != 0`, `K % 16 != 0`, or buffer lengths mismatch.
pub fn retile_plain8_into(
    rows: &[u8],
    n: usize,
    k: usize,
    dst: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    let total = check_plain8_geometry(n, k)?;
    if rows.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 row-major input",
            expected: total,
            actual: rows.len(),
        });
    }
    if dst.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 lane-order destination",
            expected: total,
            actual: dst.len(),
        });
    }
    let n_tiles = n / 16;
    let k_tiles = k / 16;
    for kt in 0..k_tiles {
        for nt in 0..n_tiles {
            let tile_idx = kt * n_tiles + nt;
            let dst_off = tile_idx * FITQ2_PLAIN8_TILE_BYTES;
            retile_plain8_tile_from_rows(
                rows,
                k,
                nt * 16,
                kt * 16,
                &mut dst[dst_off..dst_off + FITQ2_PLAIN8_TILE_BYTES],
            )?;
        }
    }
    Ok(())
}

/// Exact inverse of [`retile_plain8_into`]: Option-C lane-order tiles `[K/16, N/16, 256]`
/// back to row-major `u8 [N, K]`.
pub fn untile_plain8_into(
    tiled: &[u8],
    n: usize,
    k: usize,
    dst: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    let total = check_plain8_geometry(n, k)?;
    if tiled.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 lane-order input",
            expected: total,
            actual: tiled.len(),
        });
    }
    if dst.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 row-major destination",
            expected: total,
            actual: dst.len(),
        });
    }
    let n_tiles = n / 16;
    let k_tiles = k / 16;
    for kt in 0..k_tiles {
        for nt in 0..n_tiles {
            let tile_off = (kt * n_tiles + nt) * FITQ2_PLAIN8_TILE_BYTES;
            let tile = &tiled[tile_off..tile_off + FITQ2_PLAIN8_TILE_BYTES];
            for lane in 0..32 {
                let g = lane >> 2;
                let c = lane & 3;
                let row0 = nt * 16 + g;
                let row1 = nt * 16 + 8 + g;
                let col0 = kt * 16 + 4 * c;
                let base = lane * 8;
                let d0 = row0 * k + col0;
                let d1 = row1 * k + col0;
                dst[d0..d0 + 4].copy_from_slice(&tile[base..base + 4]);
                dst[d1..d1 + 4].copy_from_slice(&tile[base + 4..base + 8]);
            }
        }
    }
    Ok(())
}

/// Validate geometry for N64-major routed expert restaging (`#1060` / `DESIGN-lowbit.md`).
///
/// **Fails closed if `N % 64 != 0` — never pads!**
pub fn check_n64_major_geometry(
    n: usize,
    k: usize,
    tile_width_bytes: usize,
) -> Result<usize, Fitq2TransformError> {
    if tile_width_bytes == 0 {
        return Err(Fitq2TransformError::EmptyExtent("tile_bytes"));
    }
    if n == 0 || n % 64 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "N",
            size: n,
            multiple: 64,
        });
    }
    if k == 0 || k % 16 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "K",
            size: k,
            multiple: 16,
        });
    }
    (k / 16)
        .checked_mul(n / 16)
        .and_then(|tiles| tiles.checked_mul(tile_width_bytes))
        .ok_or(Fitq2TransformError::Overflow("N64-major expert byte extent"))
}

/// Reorder one routed expert's tile bytes from FITQ 2.0 input-major `[K/16, N/16, tile_bytes]`
/// into N64-major `[N/64, K/16, 4, tile_bytes]` (loader half of `#1060`).
///
/// Exact byte permutation: zero extra resident bytes, no file-format change, and
/// fails closed if `N % 64 != 0` (never pads).
pub fn restage_expert_n64_major_into(
    src_input_major: &[u8],
    n: usize,
    k: usize,
    tile_width_bytes: usize,
    dst_n64_major: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    let total = check_n64_major_geometry(n, k, tile_width_bytes)?;
    if src_input_major.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "input-major expert tiles",
            expected: total,
            actual: src_input_major.len(),
        });
    }
    if dst_n64_major.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "N64-major expert tiles",
            expected: total,
            actual: dst_n64_major.len(),
        });
    }
    let k_tiles = k / 16;
    let n_groups = n / 64;
    let group_bytes = N64_TILES_PER_GROUP * tile_width_bytes;
    let src_row_bytes = n_groups * group_bytes;
    for kt in 0..k_tiles {
        let src_row = &src_input_major[kt * src_row_bytes..(kt + 1) * src_row_bytes];
        for ng in 0..n_groups {
            let src_off = ng * group_bytes;
            let dst_off = (ng * k_tiles + kt) * group_bytes;
            dst_n64_major[dst_off..dst_off + group_bytes]
                .copy_from_slice(&src_row[src_off..src_off + group_bytes]);
        }
    }
    Ok(())
}

/// Exact inverse of [`restage_expert_n64_major_into`]: N64-major `[N/64, K/16, 4, tile_bytes]`
/// back to FITQ 2.0 input-major `[K/16, N/16, tile_bytes]`.
pub fn restage_expert_n64_major_to_input_major_into(
    src_n64_major: &[u8],
    n: usize,
    k: usize,
    tile_width_bytes: usize,
    dst_input_major: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    let total = check_n64_major_geometry(n, k, tile_width_bytes)?;
    if src_n64_major.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "N64-major expert tiles",
            expected: total,
            actual: src_n64_major.len(),
        });
    }
    if dst_input_major.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "input-major expert tiles",
            expected: total,
            actual: dst_input_major.len(),
        });
    }
    let k_tiles = k / 16;
    let n_groups = n / 64;
    let group_bytes = N64_TILES_PER_GROUP * tile_width_bytes;
    let dst_row_bytes = n_groups * group_bytes;
    for kt in 0..k_tiles {
        let dst_row = &mut dst_input_major[kt * dst_row_bytes..(kt + 1) * dst_row_bytes];
        for ng in 0..n_groups {
            let src_off = (ng * k_tiles + kt) * group_bytes;
            let dst_off = ng * group_bytes;
            dst_row[dst_off..dst_off + group_bytes]
                .copy_from_slice(&src_n64_major[src_off..src_off + group_bytes]);
        }
    }
    Ok(())
}

/// Stream one `kt` row of an expert slice (`[N/16, tile_bytes]`) directly into the
/// transient per-expert N64-major destination buffer (`[N/64, K/16, 4, tile_bytes]`),
/// applying `word_transform` (`Planar`, `Fq4StagedOrder`, or `Fq6StagedOrder`) once per tile.
pub fn restage_expert_k16_row_n64_major_into(
    src_k16_row: &[u8],
    kt: usize,
    k_tiles: usize,
    n: usize,
    tile_width_bytes: usize,
    word_transform: TileWordTransform,
    dst_expert_n64_major: &mut [u8],
) -> Result<(), Fitq2TransformError> {
    if k_tiles == 0 || kt >= k_tiles {
        return Err(Fitq2TransformError::RangeOutOfBounds {
            start: kt,
            end: kt.saturating_add(1),
            total: k_tiles,
        });
    }
    let k = k_tiles
        .checked_mul(16)
        .ok_or(Fitq2TransformError::Overflow("expert K"))?;
    let total = check_n64_major_geometry(n, k, tile_width_bytes)?;
    match word_transform {
        TileWordTransform::Fq6StagedOrder if tile_width_bytes != FITQ2_FQ6_TILE_BYTES => {
            return Err(Fitq2TransformError::ExtentMismatch {
                what: "fq6 tile width",
                expected: FITQ2_FQ6_TILE_BYTES,
                actual: tile_width_bytes,
            });
        }
        TileWordTransform::Fq4StagedOrder if tile_width_bytes != FITQ2_FQ4_TILE_BYTES => {
            return Err(Fitq2TransformError::ExtentMismatch {
                what: "fq4 tile width",
                expected: FITQ2_FQ4_TILE_BYTES,
                actual: tile_width_bytes,
            });
        }
        _ => {}
    }
    let n_groups = n / 64;
    let group_bytes = N64_TILES_PER_GROUP * tile_width_bytes;
    let row_bytes = n_groups * group_bytes;
    if src_k16_row.len() != row_bytes {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "expert k16 row",
            expected: row_bytes,
            actual: src_k16_row.len(),
        });
    }
    if dst_expert_n64_major.len() != total {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "N64-major expert buffer",
            expected: total,
            actual: dst_expert_n64_major.len(),
        });
    }
    for ng in 0..n_groups {
        let src_group = &src_k16_row[ng * group_bytes..(ng + 1) * group_bytes];
        let dst_off = (ng * k_tiles + kt) * group_bytes;
        let dst_group = &mut dst_expert_n64_major[dst_off..dst_off + group_bytes];
        match word_transform {
            TileWordTransform::Fq6StagedOrder => {
                for sub in 0..N64_TILES_PER_GROUP {
                    let off = sub * FITQ2_FQ6_TILE_BYTES;
                    stage_fq6_tile_bytes(
                        &src_group[off..off + FITQ2_FQ6_TILE_BYTES],
                        &mut dst_group[off..off + FITQ2_FQ6_TILE_BYTES],
                    )?;
                }
            }
            TileWordTransform::Fq4StagedOrder => {
                for sub in 0..N64_TILES_PER_GROUP {
                    let off = sub * FITQ2_FQ4_TILE_BYTES;
                    stage_fq4_tile_bytes(
                        &src_group[off..off + FITQ2_FQ4_TILE_BYTES],
                        &mut dst_group[off..off + FITQ2_FQ4_TILE_BYTES],
                    )?;
                }
            }
            TileWordTransform::Planar => {
                dst_group.copy_from_slice(src_group);
            }
        }
    }
    Ok(())
}

/// Reorder and stage a FITQ 2.0 packed dense matrix (`[K/16, N/16, W]`) into a TP1/TP2 native
/// dense shard (`Output`: `[local_n/128, local_k/16, 8, tile_bytes]`, `Input`:
/// `[local_k/128, local_n/128, 8, 8, tile_bytes]`), applying [`FITQ2_FQ6_STAGED_ORDER`] once
/// for `fq6` (`marker == 1046`) and keeping all other planar dense codes planar.
pub fn stage_dense_packed_shard_into(
    marker: u32,
    src_streams: &[u8],
    shape: [usize; 2],
    side: TrellisSide,
    rank: usize,
    ranks: usize,
    dst_tiles: &mut [u8],
) -> Result<[usize; 2], Fitq2TransformError> {
    if !is_packed_fitq2_marker(marker) || !fitq_dense_code(marker as usize) {
        return Err(Fitq2TransformError::UnsupportedCode { marker });
    }
    if !matches!(ranks, 1 | 2) || rank >= ranks {
        return Err(Fitq2TransformError::InvalidShard { rank, ranks });
    }
    let [n, k] = shape;
    for (axis, size) in [("N", n), ("K", k)] {
        if size == 0 || size % 128 != 0 {
            return Err(Fitq2TransformError::MisalignedDimension {
                axis,
                size,
                multiple: 128,
            });
        }
    }
    let (local_n, local_k) = match side {
        TrellisSide::Output => (n / ranks, k),
        TrellisSide::Input => (n, k / ranks),
    };
    if local_n % 128 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "local N",
            size: local_n,
            multiple: 128,
        });
    }
    if local_k % 128 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "local K",
            size: local_k,
            multiple: 128,
        });
    }
    let tbytes = tile_bytes(marker as usize);
    let total_src = (k / 16)
        .checked_mul(n / 16)
        .and_then(|t| t.checked_mul(tbytes))
        .ok_or(Fitq2TransformError::Overflow("packed dense source bytes"))?;
    let total_dst = total_src / ranks;
    if src_streams.len() != total_src {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "packed dense source",
            expected: total_src,
            actual: src_streams.len(),
        });
    }
    if dst_tiles.len() != total_dst {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "packed dense shard destination",
            expected: total_dst,
            actual: dst_tiles.len(),
        });
    }
    let (n0, k0) = match side {
        TrellisSide::Output => (rank * local_n / 16, 0),
        TrellisSide::Input => (0, rank * local_k / 16),
    };
    let n_tiles_global = n / 16;
    let mut cursor = 0usize;
    let mut write_tile = |ki: usize, ni: usize| -> Result<(), Fitq2TransformError> {
        let src_off = ((k0 + ki) * n_tiles_global + n0 + ni) * tbytes;
        stage_tile_words_into(
            marker,
            &src_streams[src_off..src_off + tbytes],
            &mut dst_tiles[cursor..cursor + tbytes],
        )?;
        cursor += tbytes;
        Ok(())
    };
    match side {
        TrellisSide::Output => {
            for nb in 0..local_n / 128 {
                for ki in 0..local_k / 16 {
                    for ni in 0..8 {
                        write_tile(ki, nb * 8 + ni)?;
                    }
                }
            }
        }
        TrellisSide::Input => {
            for kb in 0..local_k / 128 {
                for nb in 0..local_n / 128 {
                    for ki in 0..8 {
                        for ni in 0..8 {
                            write_tile(kb * 8 + ki, nb * 8 + ni)?;
                        }
                    }
                }
            }
        }
    }
    Ok([local_n, local_k])
}

/// Transform and shard a row-major `plain8` dense matrix (`u8 [N, K]`) directly into the
/// native dense shard layout (`Output`: `[local_n/128, local_k/16, 8, 256]`, `Input`:
/// `[local_k/128, local_n/128, 8, 8, 256]`) in Option-C lane order.
pub fn stage_dense_plain8_shard_into(
    src_rows: &[u8],
    shape: [usize; 2],
    side: TrellisSide,
    rank: usize,
    ranks: usize,
    dst_tiles: &mut [u8],
) -> Result<[usize; 2], Fitq2TransformError> {
    if !matches!(ranks, 1 | 2) || rank >= ranks {
        return Err(Fitq2TransformError::InvalidShard { rank, ranks });
    }
    let [n, k] = shape;
    for (axis, size) in [("N", n), ("K", k)] {
        if size == 0 || size % 128 != 0 {
            return Err(Fitq2TransformError::MisalignedDimension {
                axis,
                size,
                multiple: 128,
            });
        }
    }
    let (local_n, local_k) = match side {
        TrellisSide::Output => (n / ranks, k),
        TrellisSide::Input => (n, k / ranks),
    };
    if local_n % 128 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "local N",
            size: local_n,
            multiple: 128,
        });
    }
    if local_k % 128 != 0 {
        return Err(Fitq2TransformError::MisalignedDimension {
            axis: "local K",
            size: local_k,
            multiple: 128,
        });
    }
    let total_src = n
        .checked_mul(k)
        .ok_or(Fitq2TransformError::Overflow("plain8 source bytes"))?;
    let total_dst = total_src / ranks;
    if src_rows.len() != total_src {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 dense source",
            expected: total_src,
            actual: src_rows.len(),
        });
    }
    if dst_tiles.len() != total_dst {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 dense shard destination",
            expected: total_dst,
            actual: dst_tiles.len(),
        });
    }
    let (n0, k0) = match side {
        TrellisSide::Output => (rank * local_n, 0),
        TrellisSide::Input => (0, rank * local_k),
    };
    let mut cursor = 0usize;
    let mut write_tile = |ki: usize, ni: usize| -> Result<(), Fitq2TransformError> {
        retile_plain8_tile_from_rows(
            src_rows,
            k,
            n0 + ni * 16,
            k0 + ki * 16,
            &mut dst_tiles[cursor..cursor + FITQ2_PLAIN8_TILE_BYTES],
        )?;
        cursor += FITQ2_PLAIN8_TILE_BYTES;
        Ok(())
    };
    match side {
        TrellisSide::Output => {
            for nb in 0..local_n / 128 {
                for ki in 0..local_k / 16 {
                    for ni in 0..8 {
                        write_tile(ki, nb * 8 + ni)?;
                    }
                }
            }
        }
        TrellisSide::Input => {
            for kb in 0..local_k / 128 {
                for nb in 0..local_n / 128 {
                    for ki in 0..8 {
                        for ni in 0..8 {
                            write_tile(kb * 8 + ki, nb * 8 + ni)?;
                        }
                    }
                }
            }
        }
    }
    Ok([local_n, local_k])
}
