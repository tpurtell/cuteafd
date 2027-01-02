//! Matrices the engine has no program for, decoded to BF16 rows on the host while loading: an `int8row`
//! embedding, an encoded head without output rotation (`rot_out` 1), and what a family names in [`Forms::decoded`].
use super::*;
use cuteafd_core::reply_ref::to_bf16;
use std::{fs::File, ops::Range, os::unix::fs::FileExt};

/// Rows read and decoded at once: whole tiles and rotation blocks. Bounds the host memory of one [`Bf16Rows::read_into`] call.
pub const DECODE_ROWS: usize = 1024;
/// The most threads a loader decodes one matrix with, each [`DECODE_ROWS`] rows at once.
pub const DECODE_THREADS: usize = 16;
/// SparkInfer internal marker for FITQ 2.0 `fq6` (Q4 coarse + 4-bit planar fine).
pub const FITQ2_FQ6_MARKER: u32 = 1046;
/// Normative FP32 quantization step (`0.0354977548122406`) for FITQ 2.0 `fq6`.
pub const FITQ2_FQ6_UNIT_BITS: u32 = 0x3d11_6618;
#[cfg(any(test, feature = "test-support"))]
const FITQ2_FQ6_CENTRE: f32 = 120.0;
#[cfg(any(test, feature = "test-support"))]
const PACKEDROW_PIECE: usize = 256;
#[cfg(any(test, feature = "test-support"))]
const PACKEDROW_FQ6_PIECE_WORDS: usize = 48;
const TILE: usize = 16;

const K0: [u32; 4] = [0xa4b0_a0d3, 0x56a3_8bfb, 0x67bc_822d, 0xed74_4423];
const K1: [u32; 4] = [0xca26_0199, 0xe0a3_bae7, 0x3054_1ca5, 0x6764_aa37];
const NIBBLES: u32 = 0x0f0f_0f0f;

/// The value function of a code's coarse bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Coarse {
    Q3,
    Q4,
}

/// A code of four values per step: `q = scale * coarse + delta * fine`.
#[derive(Debug, Clone, Copy)]
struct TileCode {
    words: usize,
    step_bits: usize,
    window: usize,
    coarse: Coarse,
    fine_bits: usize,
    scale: u32,
    delta: u32,
    centre: f32,
}

/// The codes a decoded matrix can have: those the engine also knows in a dense core.
fn tile_code(marker: u32) -> Option<TileCode> {
    let code = |step_bits, window, coarse, fine_bits, scale, delta, centre| TileCode {
        words: 2 * step_bits + 8 * fine_bits,
        step_bits,
        window,
        coarse,
        fine_bits,
        scale,
        delta,
        centre,
    };
    Some(match marker {
        4 => code(8, 32, Coarse::Q3, 2, 1, 4, 28.5),
        10345 => code(10, 32, Coarse::Q3, 2, 1, 4, 28.5),
        1035 => code(8, 32, Coarse::Q3, 3, 4, 7, 114.5),
        10355 => code(6, 24, Coarse::Q3, 4, 3, 4, 97.5),
        1046 => code(8, 32, Coarse::Q4, 4, 3, 4, 120.0),
        _ => return None,
    })
}

/// Whether [`Bf16Rows`] decodes `marker` (`plain8` is 8).
pub(super) fn decodes(marker: u32) -> bool {
    marker == 8 || tile_code(marker).is_some()
}

/// The FP32 step of `marker`; the reader accepts no other in a record.
fn unit(marker: u32) -> Option<f32> {
    ["fq4", "fq4p5", "fq5", "fq5p5", "fq6"].iter().filter_map(|name| code(name).ok())
        .find(|(found, ..)| *found == marker).map(|(.., bits)| f32::from_bits(bits))
}

fn nibble_sum(x: u32) -> u32 {
    x.wrapping_sub(15u32.wrapping_mul((x >> 4) & NIBBLES))
}

/// The four fine values of step `t`, one per byte.
fn fine(words: &[u32], bits: usize, t: usize) -> u32 {
    match bits {
        2 => (words[t / 4] >> (2 * (t % 4))) & 0x0303_0303,
        3 => {
            let group = &words[t / 8 * 3..][..3];
            match t % 8 {
                6 => ((group[0] >> 6) & 0x0303_0303) | ((group[1] >> 4) & 0x0404_0404),
                7 => ((group[1] >> 7) & 0x0101_0101) | ((group[2] >> 5) & 0x0606_0606),
                s => (group[s / 2] >> (3 * (s % 2))) & 0x0707_0707,
            }
        }
        _ => (words[t / 2] >> (4 * (t % 2))) & NIBBLES,
    }
}

/// One tile to its values, output-major: value `p` is output `p / 16`, input `p % 16`.
fn decode_tile(code: TileCode, words: &[u32]) -> [u8; TILE * TILE] {
    let (ring, fine_words) = words.split_at(2 * code.step_bits);
    let ring_bits = ring.len() * 32;
    let mut out = [0; TILE * TILE];
    for (t, values) in out.chunks_exact_mut(4).enumerate() {
        // The state is the `window` ring bits that end with this step's, most significant bit first.
        let start = (code.step_bits * (t + 1) + ring_bits - code.window) % ring_bits;
        let (word, shift) = (start / 32, start % 32);
        let pair = u64::from(ring[word]) << 32 | u64::from(ring[(word + 1) % ring.len()]);
        let state = ((pair << shift) >> (64 - code.window)) as u32;
        let (a, b) = (state.wrapping_mul(K0[t % 4]), state.wrapping_mul(K1[t % 4]));
        let coarse = nibble_sum(a).wrapping_add(match code.coarse {
            Coarse::Q3 => b & NIBBLES,
            Coarse::Q4 => nibble_sum(b),
        });
        let q = code.scale.wrapping_mul(coarse)
            .wrapping_add(code.delta.wrapping_mul(fine(fine_words, code.fine_bits, t)));
        values.copy_from_slice(&q.to_le_bytes());
    }
    out
}

/// One stored tile in steps of its code's unit, for tests that compute with a matrix: value `p` is output `p / 16`, input `p % 16`.
#[cfg(any(test, feature = "test-support"))]
pub fn tile_steps(marker: u32, bytes: &[u8]) -> Result<[f32; TILE * TILE]> {
    let code = tile_code(marker).with_context(|| format!("code {marker} is not decoded on the host"))?;
    ensure!(bytes.len() == code.words * 4, "a tile of {} bytes, expected {}", bytes.len(), code.words * 4);
    Ok(decode_tile(code, &words(bytes)).map(|value| f32::from(value) - code.centre))
}

/// The input and output blocks that FITQ writes for the matrices decoded here. An output block of 1 is no rotation.
pub(super) fn rotates([rot_in, rot_out]: [usize; 2]) -> bool {
    matches!(rot_in, 16 | 128) && matches!(rot_out, 1 | 64)
}

/// The rotation of one side of a matrix: the size of its blocks, 1 for none, and the values with a negative sign.
#[derive(Debug)]
struct Side {
    block: usize,
    flips: Vec<bool>,
}

impl Side {
    /// `bits` are the stored signs of all `size` values, in whole words. A side without a rotation has none.
    fn new(block: usize, size: usize, bits: &[u8]) -> Result<Self> {
        let size = if block == 1 { 0 } else { size };
        ensure!(bits.len() == size.div_ceil(32) * 4, "{} bytes of signs for {size} rotated values", bits.len());
        Ok(Self { block, flips: (0..size).map(|i| bits[i / 8] >> (i % 8) & 1 == 1).collect() })
    }

    /// Undo the rotation of values that lie in runs of `run`: whole blocks from value `first` of this side.
    fn undo(&self, first: usize, values: &mut [f64], run: usize) {
        if self.block == 1 {
            return;
        }
        let norm = (self.block as f64).sqrt();
        let flips = self.flips[first..].chunks_exact(self.block);
        for (block, flips) in values.chunks_exact_mut(self.block * run).zip(flips) {
            // The Sylvester Hadamard transform.
            let mut half = run;
            while half < block.len() {
                for pair in block.chunks_exact_mut(2 * half) {
                    let (low, high) = pair.split_at_mut(half);
                    for (a, b) in low.iter_mut().zip(high) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                half *= 2;
            }
            for (run, flip) in block.chunks_exact_mut(run).zip(flips) {
                for x in run {
                    *x = if *flip { -(*x / norm) } else { *x / norm };
                }
            }
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let (exponent, mantissa) = (u32::from(bits >> 10) & 31, u32::from(bits) & 1023);
    let magnitude = match exponent {
        0 => mantissa as f32 * 2f32.powi(-24),
        31 => f32::from_bits(0x7f80_0000 | mantissa << 13),
        _ => f32::from_bits((exponent + 112) << 23 | mantissa << 13),
    };
    if bits >> 15 == 0 { magnitude } else { -magnitude }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Write one row of the matrix. A scale can be finite and its values, or their BF16 rounding, still not be.
fn write_row(row: usize, values: impl Iterator<Item = f32>, out: &mut [u8]) -> Result<()> {
    const INFINITE: u16 = 0x7f80;
    let mut overflow = false;
    for (value, out) in values.zip(out.chunks_exact_mut(2)) {
        let half = to_bf16(value);
        overflow |= half & INFINITE == INFINITE;
        out.copy_from_slice(&half.to_le_bytes());
    }
    ensure!(!overflow, "row {row} has values outside the range of BF16");
    Ok(())
}

fn int8_scale(name: &str, row: usize, bytes: &[u8]) -> Result<f32> {
    let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
    ensure!(scale.is_finite() && scale != 0.0, "{name}: the scale of row {row} is {scale}");
    Ok(scale)
}

fn write_int8(row: usize, scale: f32, bytes: &[u8], out: &mut [u8]) -> Result<()> {
    write_row(row, bytes.iter().map(|u| scale * (f32::from(*u) - 128.0)), out)
}

/// Number of little-endian `u32` words stored per `packedrow (fq6)` row of width `cols`.
///
/// FITQ 2.0 splits each row into `cols / 256` full 256-value pieces (`48` `u32` words each:
/// `16` coarse ring words + `32` planar 4-bit fine words) plus an optional tail ring of
/// `r = cols % 256` values (`r % 32 == 0`, `r / 16` coarse words + `r / 8` fine words,
/// zero padding bits). Both pieces simplify to `(cols / 16) * 3` words (`192 B` at `cols = 256`).
pub fn packedrow_fq6_row_words(cols: usize) -> Result<usize> {
    ensure!(
        cols > 0 && cols % 32 == 0,
        "packedrow fq6 width {cols} must be a positive multiple of 32"
    );
    (cols / 16)
        .checked_mul(3)
        .context("packedrow fq6 row word count overflow")
}

/// Byte width of one `packedrow (fq6)` stream row of width `cols` (`192` bytes for `cols = 256`).
pub fn packedrow_fq6_row_bytes(cols: usize) -> Result<usize> {
    packedrow_fq6_row_words(cols)?
        .checked_mul(4)
        .context("packedrow fq6 row byte width overflow")
}

/// Returns `true` iff `bits` is a valid little-endian IEEE 754 binary16 scale for a FITQ 2.0
/// mapped lookup table (`role: "table"`, `int8row` or `packedrow`).
///
/// Upstream `fitq/format/tables.py` (`_floor_scale` + `_check_scale`) enforces strictly positive
/// finite F16 scales (`0x0001..=0x7bff`): exact underflow to zero is floored to `2^-14`
/// (`0x0400`), while tiny non-zero rows with `absmax / 127` in `[2^-24, 2^-14)` legitimately
/// retain positive F16 subnormals. Zero (`+0.0`/`-0.0`), negative values, infinities, and NaNs
/// are rejected fail-closed on gather (never by scanning 768M scales eagerly at load).
#[inline]
pub const fn is_valid_fitq2_table_f16_scale(bits: u16) -> bool {
    let sign = bits & 0x8000;
    let mag = bits & 0x7fff;
    let exp = bits & 0x7c00;
    sign == 0 && mag != 0 && exp != 0x7c00
}

/// Validate a 2-byte little-endian F16 row scale for a FITQ 2.0 mapped lookup table on gather.
#[inline]
pub fn validate_fitq2_table_f16_scale(name: &str, row: u64, scale_f16_le: &[u8]) -> Result<u16> {
    ensure!(
        scale_f16_le.len() == 2,
        "{name}: invalid F16 scale slice length {} for row {row}",
        scale_f16_le.len()
    );
    let bits = u16::from_le_bytes([scale_f16_le[0], scale_f16_le[1]]);
    ensure!(
        is_valid_fitq2_table_f16_scale(bits),
        "{name}: invalid FITQ 2.0 table F16 scale 0x{bits:04x} ({}) at row {row}",
        f16_to_f32(bits)
    );
    Ok(bits)
}

/// TEST-ONLY CPU reference decoder for one `packedrow (fq6)` piece (a full 256-value piece or a
/// tail ring of `32..=224` values, multiple of 32) from `words` into quantized `u8` indices
/// `out_q` (`0..=240`).
///
/// Production serving MUST NOT decode mapped lookup tables on CPU; rows remain quantized in
/// `RowCache`, pinned staging, and Spark RemoteArena and are decoded on GPU.
/// Matches upstream `fitq.format.header.split_rings_to_states` + `CodeChoice.qbytes_cpu` bit-for-bit.
#[cfg(any(test, feature = "test-support"))]
pub fn decode_packedrow_fq6_piece(words: &[u32], out_q: &mut [u8]) -> Result<()> {
    let piece_cols = out_q.len();
    ensure!(
        piece_cols > 0 && piece_cols <= PACKEDROW_PIECE && piece_cols % 32 == 0,
        "packedrow fq6 piece width {piece_cols} must be in 32..=256 and a multiple of 32"
    );
    let expected_words = packedrow_fq6_row_words(piece_cols)?;
    ensure!(
        words.len() == expected_words,
        "packedrow fq6 piece has {} words, expected {expected_words}",
        words.len()
    );
    let w_c = piece_cols / 16;
    let (ring, fine_words) = words.split_at(w_c);
    let ring_bits = w_c * 32;
    for (t, values) in out_q.chunks_exact_mut(4).enumerate() {
        let start = (8 * (t + 1) + ring_bits - 32) % ring_bits;
        let (word, shift) = (start / 32, start % 32);
        let pair = (u64::from(ring[word]) << 32) | u64::from(ring[(word + 1) % w_c]);
        let state = ((pair << shift) >> 32) as u32;
        let (a, b) = (state.wrapping_mul(K0[t % 4]), state.wrapping_mul(K1[t % 4]));
        let coarse = nibble_sum(a).wrapping_add(nibble_sum(b));
        let fine_val = (fine_words[t / 2] >> (4 * (t % 2))) & NIBBLES;
        let q = 3u32
            .wrapping_mul(coarse)
            .wrapping_add(4u32.wrapping_mul(fine_val));
        values.copy_from_slice(&q.to_le_bytes());
    }
    Ok(())
}

/// TEST-ONLY CPU reference decoder for one full `packedrow (fq6)` row from little-endian stream
/// bytes into quantized `u8` indices `out_q` (`0..=240`) with zero heap allocation.
///
/// Production serving MUST NOT decode mapped lookup tables on CPU.
#[cfg(any(test, feature = "test-support"))]
pub fn decode_packedrow_fq6_qvalues(stream_bytes: &[u8], out_q: &mut [u8]) -> Result<()> {
    let cols = out_q.len();
    let expected_bytes = packedrow_fq6_row_bytes(cols)?;
    ensure!(
        stream_bytes.len() == expected_bytes,
        "packedrow fq6 row has {} stream bytes, expected {expected_bytes} for width {cols}",
        stream_bytes.len()
    );
    let mut word_buf = [0u32; PACKEDROW_FQ6_PIECE_WORDS];
    let mut byte_pos = 0usize;
    for q_chunk in out_q.chunks_mut(PACKEDROW_PIECE) {
        let piece_words = packedrow_fq6_row_words(q_chunk.len())?;
        let piece_bytes = piece_words * 4;
        for (dst, raw) in word_buf[..piece_words]
            .iter_mut()
            .zip(stream_bytes[byte_pos..byte_pos + piece_bytes].chunks_exact(4))
        {
            *dst = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        }
        decode_packedrow_fq6_piece(&word_buf[..piece_words], q_chunk)?;
        byte_pos += piece_bytes;
    }
    Ok(())
}

/// TEST-ONLY CPU reference decoder for one FITQ 2.0 `int8row` table row (`u8` payload + 2-byte
/// little-endian F16 scale) into little-endian BF16 (`RNE`) with zero heap allocation.
///
/// Production serving MUST NOT call this as a runtime fallback; rows remain quantized until GPU
/// dequantization. Validates the F16 scale on demand (`validate_fitq2_table_f16_scale`).
/// Formula: `bf16_rn(f16_to_f32(scale) * (f32::from(u8[c]) - 128.0))`.
#[cfg(any(test, feature = "test-support"))]
pub fn decode_int8row_row(
    name: &str,
    row: u64,
    scale_f16_le: &[u8],
    u8_row: &[u8],
    out_bf16: &mut [u8],
) -> Result<()> {
    ensure!(
        scale_f16_le.len() == 2 && !u8_row.is_empty() && u8_row.len().checked_mul(2) == Some(out_bf16.len()),
        "{name}: invalid int8row row buffers (scale={}, u8={}, out={})",
        scale_f16_le.len(),
        u8_row.len(),
        out_bf16.len()
    );
    let bits = validate_fitq2_table_f16_scale(name, row, scale_f16_le)?;
    let scale = f16_to_f32(bits);
    write_int8(usize::try_from(row).unwrap_or(usize::MAX), scale, u8_row, out_bf16)
}

/// TEST-ONLY CPU reference decoder for one FITQ 2.0 `packedrow (fq6)` table row (`U32` stream
/// bytes + 2-byte little-endian F16 scale + manifest FP32 `unit_bits`) into little-endian BF16
/// (`RNE`) with zero heap allocation.
///
/// Production serving MUST NOT call this as a runtime fallback; rows remain quantized until GPU
/// dequantization. Validates both the canonical manifest `unit_bits` and the F16 scale on demand.
/// Matches upstream `fitq.format.tables.rows_values` / `header.dequant_packed` bit-for-bit:
/// `bf16_rn(((f32::from(q[c]) - 120.0) * f32::from_bits(unit_bits)) * f16_to_f32(scale))`.
#[cfg(any(test, feature = "test-support"))]
pub fn decode_packedrow_fq6_row(
    name: &str,
    row: u64,
    unit_bits: u32,
    scale_f16_le: &[u8],
    stream_bytes: &[u8],
    out_bf16: &mut [u8],
) -> Result<()> {
    ensure!(
        unit_bits == FITQ2_FQ6_UNIT_BITS,
        "{name}: non-canonical fq6 unit 0x{unit_bits:08x} (expected 0x{FITQ2_FQ6_UNIT_BITS:08x})"
    );
    ensure!(
        scale_f16_le.len() == 2 && out_bf16.len() % 2 == 0 && !out_bf16.is_empty(),
        "{name}: invalid packedrow fq6 row buffers (scale={}, out={})",
        scale_f16_le.len(),
        out_bf16.len()
    );
    let cols = out_bf16.len() / 2;
    let expected_bytes = packedrow_fq6_row_bytes(cols)?;
    ensure!(
        stream_bytes.len() == expected_bytes,
        "{name}: packedrow fq6 row has {} stream bytes, expected {expected_bytes} for width {cols}",
        stream_bytes.len()
    );
    let bits = validate_fitq2_table_f16_scale(name, row, scale_f16_le)?;
    let scale = f16_to_f32(bits);
    let unit = f32::from_bits(unit_bits);
    let row_idx = usize::try_from(row).unwrap_or(usize::MAX);
    let mut word_buf = [0u32; PACKEDROW_FQ6_PIECE_WORDS];
    let mut q_buf = [0u8; PACKEDROW_PIECE];
    let mut byte_pos = 0usize;
    for out_chunk in out_bf16.chunks_mut(PACKEDROW_PIECE * 2) {
        let piece_cols = out_chunk.len() / 2;
        let piece_words = packedrow_fq6_row_words(piece_cols)?;
        let piece_bytes = piece_words * 4;
        for (dst, raw) in word_buf[..piece_words]
            .iter_mut()
            .zip(stream_bytes[byte_pos..byte_pos + piece_bytes].chunks_exact(4))
        {
            *dst = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        }
        decode_packedrow_fq6_piece(&word_buf[..piece_words], &mut q_buf[..piece_cols])?;
        write_row(
            row_idx,
            q_buf[..piece_cols]
                .iter()
                .map(|&q| ((f32::from(q) - FITQ2_FQ6_CENTRE) * unit) * scale),
            out_chunk,
        )?;
        byte_pos += piece_bytes;
    }
    Ok(())
}

#[derive(Debug)]
enum Form {
    Int8Row { u8: u64, scales: Vec<f32> },
    Rotated { data: u64, decoder: RotatedRows, s_row: Vec<f32>, sides: [Side; 2] },
}

/// One matrix of a package as BF16 rows, `[rows, cols]` row-major. It holds the row scales and signs; the
/// matrix itself is read as rows are asked for, so several threads can decode disjoint rows.
#[derive(Debug)]
pub struct Bf16Rows {
    name: String,
    rows: usize,
    cols: usize,
    file: File,
    form: Form,
}

impl Bf16Rows {
    /// Decode a delivered block using the mounted reader's scale checks and BF16 rounding.
    /// Both input slices cover exactly this row range. No decoded scale table is needed.
    pub fn decode_int8_block(name: &str, rows: Range<usize>, cols: usize, scales: &[u8],
        packed: &[u8], out: &mut [u8]) -> Result<()> {
        ensure!((1..=DECODE_ROWS).contains(&rows.len()) && cols > 0
            && scales.len() == 2 * rows.len() && rows.len().checked_mul(cols) == Some(packed.len())
            && packed.len().checked_mul(2) == Some(out.len()), "{name}: invalid int8row block");
        for (row, ((scale, bytes), dst)) in rows.zip(scales.chunks_exact(2)
            .zip(packed.chunks_exact(cols)).zip(out.chunks_exact_mut(cols * 2))) {
            write_int8(row, int8_scale(name, row, scale)?, bytes, dst)?;
        }
        Ok(())
    }

    /// Open the record `name`, a matrix of [`Kind::Int8Row`] or with an [`Kind::encoding`].
    pub fn open(snapshot: &Path, manifest: &Manifest, name: &str) -> Result<Self> {
        let record = manifest.records.get(name).with_context(|| format!("missing FITQ tensor {name}"))?;
        let &[rows, cols] = record.shape.as_slice() else { bail!("{name}: expected a matrix") };
        let part = |record: &Record, field: &str| {
            record.parts.get(field).cloned().with_context(|| format!("{name}: missing part {field}"))
        };
        let open = |record: &Record| File::open(snapshot.join(&record.shard)).with_context(|| record.shard.clone());
        let read = |file: &File, meta: &SafetensorsTensorMetadata| -> Result<Vec<u8>> {
            let mut bytes = vec![0; usize::try_from(meta.byte_length)?];
            file.read_exact_at(&mut bytes, meta.byte_offset).with_context(|| meta.name.clone())?;
            Ok(bytes)
        };
        let file = open(record)?;
        let read_scales = |field: &str, width: usize| -> Result<Vec<u8>> {
            let meta = part(record, field)?;
            ensure!(rows.checked_mul(width) == Some(usize::try_from(meta.byte_length)?),
                "{name}: invalid {field} byte length {} for {rows} rows", meta.byte_length);
            read(&file, &meta)
        };
        let form = match &record.kind {
            Kind::Int8Row => {
                let raw = read_scales("scale", 2)?;
                let mut scales = Vec::with_capacity(rows);
                for (row, bytes) in raw.chunks_exact(2).enumerate() {
                    scales.push(int8_scale(name, row, bytes)?);
                }
                Form::Int8Row { u8: part(record, "u8")?.byte_offset, scales }
            }
            kind => {
                let encoding = kind.encoding().with_context(|| format!("{name}: {kind:?} is not decoded to BF16 rows"))?;
                let decoder = RotatedRows::new(encoding, [rows, cols]).with_context(|| name.to_owned())?;
                let s_row = row_scales(name, 0, &read_scales("s_row", 4)?)?;
                let link = encoding.sign_in;
                let signs = manifest.records.get(link).with_context(|| format!("{name}: missing {link}"))?;
                let inputs = read(&open(signs)?, &part(signs, "bits")?)?;
                let outputs = if encoding.rot_out > 1 { read(&file, &part(record, "out_signs")?)? } else { Vec::new() };
                let sides = decoder.sides(&inputs, &outputs).with_context(|| name.to_owned())?;
                Form::Rotated { data: part(record, decoder.field())?.byte_offset, decoder, s_row, sides }
            }
        };
        Ok(Self { name: name.to_owned(), rows, cols, file, form })
    }

    /// The most host memory that loading a `rows` x `cols` matrix of this kind takes: while opening it the FP32 scales
    /// beside the forms they are read in, then the FP32 scales with, for every thread, the bytes read, the BF16 rows
    /// and the FP64 rows of a rotation. It needs the header only.
    pub fn host_bytes(kind: &Kind, [rows, cols]: [usize; 2]) -> Result<usize> {
        // Bytes per scale beside its FP32 value, read and unpacked bytes of 32 values, FP64 rows per thread, and flags of
        // the signs, one per value.
        let (stored, read, rotated, flags) = match (kind, kind.encoding()) {
            (Kind::Int8Row, _) => (2, 32, 0, 0),
            (_, Some(encoding)) => {
                let decoder = RotatedRows::new(encoding, [rows, cols])?;
                // A tile of 256 values has `words` words, held as bytes and as words.
                (8, decoder.packed.map_or(32, |(code, _)| code.words), decoder.row_step(), decoder.flags())
            }
            _ => bail!("{kind:?} is not decoded to BF16 rows"),
        };
        let decode = rows.min(DECODE_THREADS * DECODE_ROWS).checked_mul(cols)
            .and_then(|values| (values / 32).checked_mul(64 + read).zip((values % 32).checked_mul(3)))
            .and_then(|(whole, rest)| whole.checked_add(rest)?.checked_add(DECODE_THREADS * rotated * 8 * cols));
        let kept = rows.checked_mul(4).and_then(|scales| scales.checked_add(flags));
        rows.checked_mul(stored).zip(decode).zip(kept)
            .and_then(|((open, decode), kept)| kept.checked_add(open.max(decode)))
            .context("BF16 row buffers overflow")
    }

    /// Compare admission against the scale buffer retained by an open reader.
    #[cfg(feature = "test-support")]
    pub fn retained_scale_bytes(&self) -> usize {
        let scales = match &self.form {
            Form::Int8Row { scales, .. } => scales,
            Form::Rotated { s_row, .. } => s_row,
        };
        scales.capacity() * size_of::<f32>()
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// The rows a range of [`Self::read_into`] must start and end on.
    pub fn row_step(&self) -> usize {
        match &self.form {
            Form::Int8Row { .. } => 1,
            Form::Rotated { decoder, .. } => decoder.row_step(),
        }
    }

    /// Decode `range` into `out`, little-endian BF16, rounded to nearest even from the exact FP32 value.
    pub fn read_into(&self, range: Range<usize>, out: &mut [u8]) -> Result<()> {
        let (name, step) = (&self.name, self.row_step());
        ensure!(
            range.start <= range.end && range.end <= self.rows && range.start % step == 0 && range.end % step == 0,
            "{name}: invalid rows {range:?} of {}", self.rows
        );
        ensure!(out.len() == range.len() * self.cols * 2, "{name}: {} output bytes for rows {range:?}", out.len());
        let mut start = range.start;
        for out in out.chunks_mut(DECODE_ROWS * self.cols * 2) {
            let end = start + out.len() / (self.cols * 2);
            self.chunk(start..end, out).with_context(|| format!("{name}: rows {start}..{end}"))?;
            start = end;
        }
        Ok(())
    }

    fn chunk(&self, range: Range<usize>, out: &mut [u8]) -> Result<()> {
        let cols = self.cols;
        let read_u8 = |offset: u64| -> Result<Vec<u8>> {
            let mut bytes = vec![0; range.len() * cols];
            self.file.read_exact_at(&mut bytes, offset + (range.start * cols) as u64)?;
            Ok(bytes)
        };
        let rows = range.clone();
        match &self.form {
            Form::Int8Row { u8, scales } => {
                let bytes = read_u8(*u8)?;
                let scaled = rows.zip(&scales[range]).zip(bytes.chunks_exact(cols));
                for (((row, scale), bytes), out) in scaled.zip(out.chunks_exact_mut(cols * 2)) {
                    write_int8(row, *scale, bytes, out)?;
                }
            }
            Form::Rotated { data, decoder, s_row, sides } => {
                let bytes = if let Some(tile_bytes) = decoder.tile_bytes() {
                    // Tiles lie input-major, `[cols / 16, rows / 16]`: these rows are one run per input tile.
                    let run = range.len() / TILE * tile_bytes;
                    let mut tiles = vec![0; cols / TILE * run];
                    for (column, tiles) in tiles.chunks_exact_mut(run).enumerate() {
                        let tile = column * (self.rows / TILE) + range.start / TILE;
                        self.file.read_exact_at(tiles, data + (tile * tile_bytes) as u64)?;
                    }
                    tiles
                } else {
                    read_u8(*data)?
                };
                decoder.rows(range.clone(), &s_row[range], sides, &bytes, out)?;
            }
        }
        Ok(())
    }
}

fn row_scales(name: &str, start: usize, bytes: &[u8]) -> Result<Vec<f32>> {
    bytes.chunks_exact(4).enumerate().map(|(i, b)| {
        let scale = f32::from_le_bytes(b.try_into()?);
        ensure!(scale.is_normal(), "{name}: the scale of row {} is {scale}", start + i);
        Ok(scale)
    }).collect()
}

/// The decoder of one encoded matrix, for rows that lie in memory. The mounted reader and the push receiver use it, so
/// both give the same bytes. A packed block has one run of tiles per 16 inputs, in increasing input order.
#[derive(Debug)]
pub struct RotatedRows {
    rows: usize,
    cols: usize,
    /// Sizes of the input and the output blocks.
    blocks: [usize; 2],
    packed: Option<(TileCode, f32)>,
}

impl RotatedRows {
    pub fn new(encoding: Encoding<'_>, [rows, cols]: [usize; 2]) -> Result<Self> {
        let Encoding { marker, rot_in, rot_out, .. } = encoding;
        ensure!(rows > 0 && cols > 0 && rotates([rot_in, rot_out]) && cols % rot_in == 0 && rows % rot_out == 0,
            "no BF16 decoder for [{rows}, {cols}] with rot_in={rot_in} rot_out={rot_out}");
        let packed = if marker == 8 { None } else {
            ensure!(rows % TILE == 0, "{rows} rows are no whole tiles");
            Some((tile_code(marker).with_context(|| format!("no BF16 decoder for code {marker}"))?,
                unit(marker).context("missing FITQ unit")?))
        };
        Ok(Self { rows, cols, blocks: [rot_in, rot_out], packed })
    }

    /// The part that holds the values.
    pub fn field(&self) -> &'static str {
        if self.packed.is_some() { "streams" } else { "u8" }
    }

    pub fn tile_bytes(&self) -> Option<usize> {
        self.packed.map(|(code, _)| code.words * 4)
    }

    /// Rows that are decoded together. A range starts and ends on a multiple of it, and [`DECODE_ROWS`] is one.
    pub fn row_step(&self) -> usize {
        self.blocks[1].max(if self.packed.is_some() { TILE } else { 1 })
    }

    /// Bytes of the unpacked signs.
    fn flags(&self) -> usize {
        self.cols + if self.blocks[1] > 1 { self.rows } else { 0 }
    }

    fn sides(&self, inputs: &[u8], outputs: &[u8]) -> Result<[Side; 2]> {
        let [rot_in, rot_out] = self.blocks;
        Ok([Side::new(rot_in, self.cols, inputs).context("input signs")?,
            Side::new(rot_out, self.rows, outputs).context("output signs")?])
    }

    pub fn encoded_bytes(&self, rows: usize) -> Result<usize> {
        let values = rows.checked_mul(self.cols).context("FITQ matrix size overflow")?;
        if let Some(width) = self.tile_bytes() {
            ensure!(rows % TILE == 0, "incomplete FITQ tiles");
            Ok(values / (TILE * TILE) * width)
        } else {
            Ok(values)
        }
    }

    /// Live heap of [`Self::decode`] beyond the delivered byte slices and output.
    pub fn scratch_bytes(&self) -> Result<usize> {
        let rows = self.rows.min(DECODE_ROWS);
        let words = if self.packed.is_some() { self.encoded_bytes(rows)? } else { 0 };
        self.cols.checked_mul(self.row_step() * 8)
            .and_then(|n| n.checked_add(self.flags())?.checked_add(words)?.checked_add(4 * rows))
            .context("FITQ decoder scratch overflow")
    }

    /// Decode a delivered block of whole [`Self::row_step`]s, at most [`DECODE_ROWS`]. `scales` and `bytes` cover these
    /// rows; `signs` are those of all inputs and all outputs, empty without an output rotation.
    pub fn decode(&self, name: &str, rows: Range<usize>, scales: &[u8], signs: [&[u8]; 2],
        bytes: &[u8], out: &mut [u8]) -> Result<()> {
        ensure!((1..=DECODE_ROWS).contains(&rows.len()) && scales.len() == 4 * rows.len()
            && rows.start % self.row_step() == 0 && rows.end % self.row_step() == 0 && rows.end <= self.rows
            && self.encoded_bytes(rows.len())? == bytes.len()
            && rows.len().checked_mul(self.cols).and_then(|n| n.checked_mul(2)) == Some(out.len()),
            "{name}: invalid rotated block");
        let s_row = row_scales(name, rows.start, scales)?;
        let sides = self.sides(signs[0], signs[1]).with_context(|| name.to_owned())?;
        self.rows(rows, &s_row, &sides, bytes, out)
    }

    /// `W = diag(s_out) H_out W~ H_in diag(s_in)` in FP64, rounded to FP32 as FITQ defines the matrix, then to BF16.
    fn rows(&self, range: Range<usize>, s_row: &[f32], [inputs, outputs]: &[Side; 2], bytes: &[u8], out: &mut [u8])
        -> Result<()> {
        let (cols, step, bands) = (self.cols, self.row_step(), range.len() / TILE);
        let tiles = if self.packed.is_some() { words(bytes) } else { Vec::new() };
        let mut values = vec![0f64; step * cols];
        for (index, out) in out.chunks_exact_mut(step * cols * 2).enumerate() {
            let local = index * step;
            if let Some((code, unit)) = self.packed {
                for (band, values) in values.chunks_exact_mut(TILE * cols).enumerate() {
                    let first = local + band * TILE;
                    let scales = &s_row[first..][..TILE];
                    for column in 0..cols / TILE {
                        let tile = &tiles[(column * bands + first / TILE) * code.words..][..code.words];
                        for (p, q) in decode_tile(code, tile).into_iter().enumerate() {
                            let (row, k) = (p / TILE, column * TILE + p % TILE);
                            values[row * cols + k] = f64::from((f32::from(q) - code.centre) * unit * scales[row]);
                        }
                    }
                }
            } else {
                let rows = values.chunks_exact_mut(cols).zip(bytes[local * cols..].chunks_exact(cols));
                for ((values, bytes), scale) in rows.zip(&s_row[local..]) {
                    for (value, u) in values.iter_mut().zip(bytes) {
                        *value = f64::from(scale * (f32::from(*u) - 128.0));
                    }
                }
            }
            for values in values.chunks_exact_mut(cols) {
                inputs.undo(0, values, 1);
            }
            let first = range.start + local;
            outputs.undo(first, &mut values, cols);
            for ((row, values), out) in (first..).zip(values.chunks_exact(cols)).zip(out.chunks_exact_mut(cols * 2)) {
                write_row(row, values.iter().map(|v| *v as f32), out)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
