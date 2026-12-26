//! Matrices the engine has no program for, decoded to BF16 rows on the host while loading: an `int8row`
//! embedding, and an encoded head without output rotation (`rot_out` 1).
use super::*;
use cuteafd_core::reply_ref::to_bf16;
use std::{fs::File, ops::Range, os::unix::fs::FileExt};

/// Rows read and decoded at once: whole tiles of every code. Bounds the host memory of one [`Bf16Rows::read_into`] call.
pub const DECODE_ROWS: usize = 1024;
/// The most threads a loader decodes one matrix with, each [`DECODE_ROWS`] rows at once.
pub const DECODE_THREADS: usize = 16;
const TILE: usize = 16;
const BLOCK: usize = 128;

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

/// The codes a head can have: those the engine also knows in a dense core.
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

/// The normalized Sylvester Hadamard transform of each 128-wide block, then the input signs.
fn unrotate_input(row: &mut [f64], flips: &[bool]) {
    let norm = (BLOCK as f64).sqrt();
    for (block, flips) in row.chunks_exact_mut(BLOCK).zip(flips.chunks_exact(BLOCK)) {
        let mut half = 1;
        while half < BLOCK {
            for pair in block.chunks_exact_mut(2 * half) {
                let (low, high) = pair.split_at_mut(half);
                for (a, b) in low.iter_mut().zip(high) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            half *= 2;
        }
        for (x, flip) in block.iter_mut().zip(flips) {
            *x = if *flip { -(*x / norm) } else { *x / norm };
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

#[derive(Debug)]
enum Form {
    Int8Row { u8: u64, scales: Vec<f32> },
    Plain8 { u8: u64, s_row: Vec<f32>, flips: Vec<bool> },
    Packed { streams: u64, code: TileCode, unit: f32, s_row: Vec<f32>, flips: Vec<bool> },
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

    /// Open the record `name`, a [`Kind::Int8Row`] or [`Kind::InputRotated`] matrix.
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
            Kind::InputRotated { marker, sign_in } => {
                let s_row = row_scales(name, 0, &read_scales("s_row", 4)?)?;
                let signs = manifest.records.get(sign_in).with_context(|| format!("{name}: missing {sign_in}"))?;
                let flips = unpack_signs(&read(&open(signs)?, &part(signs, "bits")?)?, cols)?
                    .into_iter().map(|sign| sign < 0).collect();
                if *marker == 8 {
                    Form::Plain8 { u8: part(record, "u8")?.byte_offset, s_row, flips }
                } else {
                    let code = tile_code(*marker).with_context(|| format!("{name}: no BF16 decoder for code {marker}"))?;
                    Form::Packed { streams: part(record, "streams")?.byte_offset, code,
                        unit: unit(*marker).context("missing FITQ unit")?, s_row, flips }
                }
            }
            kind => bail!("{name}: {kind:?} is not decoded to BF16 rows"),
        };
        Ok(Self { name: name.to_owned(), rows, cols, file, form })
    }

    /// The most host memory that loading a `rows` x `cols` matrix of this kind takes: while opening it the FP32 scales
    /// beside the forms they are read in, then the FP32 scales with, for every thread, the bytes read, the BF16 rows
    /// and the FP64 rows of a rotation. It needs the header only.
    pub fn host_bytes(kind: &Kind, [rows, cols]: [usize; 2]) -> Result<usize> {
        // Bytes per scale beside its FP32 value, read and unpacked bytes of 32 values, and FP64 rows per thread.
        let (stored, read, rotated) = match kind {
            Kind::Int8Row => (2, 32, 0),
            Kind::InputRotated { marker: 8, .. } => (8, 32, 1),
            // A tile of 256 values has `words` words, held as bytes and as words.
            Kind::InputRotated { marker, .. } =>
                (8, tile_code(*marker).with_context(|| format!("no BF16 decoder for code {marker}"))?.words, TILE),
            kind => bail!("{kind:?} is not decoded to BF16 rows"),
        };
        let decode = rows.min(DECODE_THREADS * DECODE_ROWS).checked_mul(cols)
            .and_then(|values| (values / 32).checked_mul(64 + read).zip((values % 32).checked_mul(3)))
            .and_then(|(whole, rest)| whole.checked_add(rest)?.checked_add(DECODE_THREADS * rotated * 8 * cols));
        // One flag per input for the signs.
        let kept = rows.checked_mul(4).and_then(|scales| scales.checked_add(if rotated > 0 { cols } else { 0 }));
        rows.checked_mul(stored).zip(decode).zip(kept)
            .and_then(|((open, decode), kept)| kept.checked_add(open.max(decode)))
            .context("BF16 row buffers overflow")
    }

    /// Compare admission against the scale buffer retained by an open reader.
    #[cfg(feature = "test-support")]
    pub fn retained_scale_bytes(&self) -> usize {
        let scales = match &self.form {
            Form::Int8Row { scales, .. } => scales,
            Form::Plain8 { s_row, .. } | Form::Packed { s_row, .. } => s_row,
        };
        scales.capacity() * size_of::<f32>()
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// The rows a range of [`Self::read_into`] must start and end on.
    pub fn row_step(&self) -> usize {
        if matches!(self.form, Form::Packed { .. }) { TILE } else { 1 }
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
            Form::Plain8 { u8, s_row, flips } => {
                let bytes = read_u8(*u8)?;
                decode_plain(range.clone(), cols, &s_row[range], flips, &bytes, out)?;
            }
            Form::Packed { streams, code, unit, s_row, flips } => {
                // Tiles lie input-major, `[cols / 16, rows / 16]`: these rows are one run per input tile.
                let (tile_bytes, bands) = (code.words * 4, range.len() / TILE);
                let run = bands * tile_bytes;
                let mut tiles = vec![0; cols / TILE * run];
                for (column, tiles) in tiles.chunks_exact_mut(run).enumerate() {
                    let tile = column * (self.rows / TILE) + range.start / TILE;
                    self.file.read_exact_at(tiles, streams + (tile * tile_bytes) as u64)?;
                }
                decode_packed(range.clone(), cols, &s_row[range], flips, &tiles, out, *code, *unit)?;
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

fn decode_plain(range: Range<usize>, cols: usize, s_row: &[f32], flips: &[bool],
    bytes: &[u8], out: &mut [u8]) -> Result<()> {
    let mut values = vec![0f64; cols];
    let scaled = range.zip(s_row).zip(bytes.chunks_exact(cols));
    for (((row, scale), bytes), out) in scaled.zip(out.chunks_exact_mut(cols * 2)) {
        for (value, u) in values.iter_mut().zip(bytes) {
            *value = f64::from(scale * (f32::from(*u) - 128.0));
        }
        unrotate_input(&mut values, flips);
        write_row(row, values.iter().map(|v| *v as f32), out)?;
    }
    Ok(())
}

fn decode_packed(range: Range<usize>, cols: usize, s_row: &[f32], flips: &[bool],
    tiles: &[u8], out: &mut [u8], code: TileCode, unit: f32) -> Result<()> {
    let bands = range.len() / TILE;
    let tiles = words(tiles);
    let mut values = vec![0f64; TILE * cols];
    for (band, out) in out.chunks_exact_mut(TILE * cols * 2).enumerate() {
        let scales = &s_row[band * TILE..][..TILE];
        for column in 0..cols / TILE {
            let tile = &tiles[(column * bands + band) * code.words..][..code.words];
            for (p, q) in decode_tile(code, tile).into_iter().enumerate() {
                let (row, k) = (p / TILE, column * TILE + p % TILE);
                values[row * cols + k] = f64::from((f32::from(q) - code.centre) * unit * scales[row]);
            }
        }
        let rows = (range.start + band * TILE..).zip(values.chunks_exact_mut(cols));
        for ((row, values), out) in rows.zip(out.chunks_exact_mut(cols * 2)) {
            unrotate_input(values, flips);
            write_row(row, values.iter().map(|v| *v as f32), out)?;
        }
    }
    Ok(())
}

/// A checked input-rotated head. Packed blocks contain one contiguous run per
/// input tile, in increasing input order, exactly as in the mounted reader.
pub struct RotatedRows {
    cols: usize,
    packed: Option<(TileCode, f32)>,
}

impl RotatedRows {
    pub fn new(marker: u32, cols: usize) -> Result<Self> {
        ensure!(cols > 0 && cols % BLOCK == 0, "invalid FITQ head width");
        let packed = if marker == 8 { None } else {
            Some((tile_code(marker).context("unsupported FITQ head code")?,
                unit(marker).context("missing FITQ unit")?))
        };
        Ok(Self { cols, packed })
    }

    pub fn tile_bytes(&self) -> Option<usize> {
        self.packed.map(|(code, _)| code.words * 4)
    }

    pub fn encoded_bytes(&self, rows: usize) -> Result<usize> {
        let values = rows.checked_mul(self.cols).context("FITQ head size overflow")?;
        if let Some(width) = self.tile_bytes() {
            ensure!(rows % TILE == 0, "incomplete FITQ head tiles");
            Ok(values / (TILE * TILE) * width)
        } else {
            Ok(values)
        }
    }

    /// Live heap beyond the delivered byte slices and output. The temporary
    /// unpacked signs are gone before the FP64 rows and tile words are allocated.
    pub fn scratch_bytes(&self, rows: usize) -> Result<usize> {
        let rows = rows.min(DECODE_ROWS);
        let (values, words) = if self.packed.is_some() {
            (TILE, self.encoded_bytes(rows)?)
        } else { (1, 0) };
        self.cols.checked_mul(1 + values * 8)
            .and_then(|n| n.checked_add(words)?.checked_add(4 * rows))
            .context("FITQ decoder scratch overflow")
    }

    pub fn decode(&self, name: &str, rows: Range<usize>, scales: &[u8], signs: &[u8],
        bytes: &[u8], out: &mut [u8]) -> Result<()> {
        ensure!((1..=DECODE_ROWS).contains(&rows.len()) && scales.len() == 4 * rows.len()
            && (self.packed.is_none() || rows.start % TILE == 0)
            && self.encoded_bytes(rows.len())? == bytes.len()
            && rows.len().checked_mul(self.cols).and_then(|n| n.checked_mul(2)) == Some(out.len()),
            "{name}: invalid rotated block");
        let s_row = row_scales(name, rows.start, scales)?;
        let flips: Vec<bool> = unpack_signs(signs, self.cols)?.into_iter().map(|sign| sign < 0).collect();
        match self.packed {
            None => decode_plain(rows, self.cols, &s_row, &flips, bytes, out),
            Some((code, unit)) => decode_packed(rows, self.cols, &s_row, &flips, bytes, out, code, unit),
        }
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
