//! V4.1's dense EXL3 matrices (MUL1) on SM120: which programs run one at a given row count, and the scratch they take.
//! The plan and the runtime both read these functions. They port SparkInfer's `trellis_linear/_v41_routes.py`, which the
//! kernels are tested with; `tests::the_port_launches_what_sparkinfer_does` pins the two together.
//!
//! The matrices of one owner run one after another on one stream and share one scratch buffer ([`scratch_bytes`]). What has
//! to survive a launch lies outside it ([`fixed_bytes`]).
use anyhow::{ensure, Result};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::formats::trellis_core::{CoreWeightLayout, ProjectionScratchLayout};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The widest decode launch: `wo_a` runs its decode program, every other matrix the exact programs all families share.
pub const DECODE_ROWS: usize = 128;
pub const MAX_ROWS: usize = 4096;
const WO_A_CHUNK_ROWS: usize = 768;
const WO_A_UNPACKED_MIN_ROWS: usize = 2048;
const UNPACKED_MIN_ROWS: usize = 1024;
/// Unpacked weights of one launch, to stay inside L2 with the input.
const UNPACKED_BAND_BYTES: usize = 64 << 20;
const ALIGN: usize = 256;
/// The eight `[1024, 4096]` slices of `attn.wo_a`.
pub const SLICES: usize = 8;
pub const SLICE: [usize; 2] = [1024, 4096];

/// One program launch. `scratch` places its scratch operands: name, byte offset, bytes. `slice` names the `wo_a` slice
/// whose payload it reads by itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub program: String,
    pub scalars: Vec<i32>,
    pub scratch: Vec<(&'static str, usize, usize)>,
    pub slice: Option<usize>,
}

/// What an owner runs: decode steps of up to `decode` rows and prefill units of up to `prefill` rows, 0 for none.
///
/// A decoded row must not depend on how many rows ran with it. So decode keeps to one program per matrix, and a step of
/// more than [`DECODE_ROWS`] rows launches it piece by piece. Prefill has no such rule and takes the route of its row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rows { pub decode: usize, pub prefill: usize }
impl Rows {
    pub fn of(rows: usize, decode: bool) -> Self {
        if decode { Self { decode: rows, prefill: 0 } } else { Self { decode: 0, prefill: rows } }
    }
    /// The widest decode launch.
    pub fn piece(self) -> usize { self.decode.min(DECODE_ROWS) }
}

fn align(bytes: usize) -> usize { bytes.next_multiple_of(ALIGN) }

fn pack<const N: usize>(operands: [(&'static str, usize); N]) -> Vec<(&'static str, usize, usize)> {
    let mut at = 0;
    operands.into_iter().map(|(name, bytes)| { let start = at; at += align(bytes); (name, start, bytes) }).collect()
}

/// Split-K slots the prefill GEMM writes: two per CTA that works on the split last wave.
fn partial_bytes(k: usize, blocks: usize, rows: usize, tile: usize, sms: usize) -> usize {
    let (inputs, total) = (k / 128, rows.div_ceil(tile) * blocks);
    let (waves, tail) = (total / sms, total % sms);
    let split = if tail == 0 || inputs < 2 { 0 }
        else if waves == 0 { if 4 * tail < 3 * sms { total } else { 0 } }
        else if (inputs >= 32 && waves <= 4 && 4 * tail < 3 * sms) || (inputs >= 24 && 2 * tail < sms) { tail }
        else { 0 };
    2 * sms.min(split * inputs.min(6)) * tile * 128 * 4
}

/// The scalar is negative for block-major order.
fn swizzle(blocks: usize, tiles: usize, sms: usize) -> usize {
    if blocks <= 12 { blocks.clamp(1, 4) } else { (sms / tiles).clamp(4, 16) }
}

/// Tile mode, swizzle and split-K bytes of the 16-bit prefill GEMM.
fn prefill_tiles(k: usize, blocks: usize, rows: usize, sms: usize, wo_a: bool) -> (usize, i64, usize) {
    if rows < 128 { return (2, 4, 0); }
    let (wide, narrow) = (rows.div_ceil(256), rows.div_ceil(128));
    let partial = partial_bytes(k, blocks, rows, 256, sms);
    let order = |tiles| -(if wo_a { 8 } else { swizzle(blocks, tiles, sms) } as i64);
    if rows >= 256 && 5 * (256 * wide - rows) <= rows && wide * blocks >= sms
        && (k >= 2304 || wo_a || wide * blocks >= 4 * sms)
        // Never more split-K scratch than tiles of 128 rows can take.
        && partial <= 2 * sms * 128 * 128 * 4 {
        return (0, order(wide), partial);
    }
    if narrow * blocks < sms && blocks <= 8 && rows.div_ceil(64) * blocks <= sms {
        return (2, -(blocks.clamp(1, 4) as i64), 0);
    }
    (1, order(narrow), partial_bytes(k, blocks, rows, 128, sms))
}

/// `(first output block, blocks)` per launch: equal bands, each at most one wave of tiles and the weight budget.
fn unpacked_bands(k: usize, n: usize, rows: usize, sms: usize) -> Vec<(usize, usize)> {
    let blocks = n / 128;
    let most = (sms / rows.div_ceil(256)).min(UNPACKED_BAND_BYTES / (320 * k)).max(1);
    let count = blocks.div_ceil(blocks.div_ceil(most));
    (0..blocks).step_by(count).map(|first| (first, count.min(blocks - first))).collect()
}

/// `wo_a` slices per launch on unpacked weights: two if their tiles fit one wave, else one. 0: another route.
fn wo_a_unpacked_slices(rows: usize, sms: usize) -> usize {
    if rows < WO_A_UNPACKED_MIN_ROWS { return 0; }
    [2, 1].into_iter().find(|slices| slices * SLICES * rows.div_ceil(256) <= sms).unwrap_or(0)
}

/// One dense EXL3 matrix on one GPU, as the programs see it. `WoA` is all eight slices with the inverse RoPE in front.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Matrix {
    WoA { bits: usize },
    /// `side` 2 is the input half of a TP2 split. `f32` writes FP32 outputs (the vocabulary) instead of BF16.
    Dense { k: usize, n: usize, bits: usize, side: usize, f32: bool },
}

impl Matrix {
    /// The matrix `weight` is a shard of.
    pub fn of(weight: &CoreWeightLayout) -> Result<Self> {
        Self::new(&weight.stem, weight.shape, weight.side, weight.bits, weight.codebook, weight.rotation)
    }
    pub fn new(stem: &str, shape: [usize; 2], side: TrellisSide, bits: usize, codebook: Exl3Codebook, rotation: usize)
        -> Result<Self> {
        ensure!(codebook == Exl3Codebook::Mul1 && rotation == 128,
            "{stem}: V4.1's dense programs run MUL1 over 128-wide rotations, not {} over {rotation}", codebook.marker());
        let [n, k] = shape;
        if stem.contains(".slice.") {
            ensure!(shape == SLICE && side == TrellisSide::Output, "{stem}: a wo_a slice of {shape:?}");
            return Ok(Self::WoA { bits });
        }
        Ok(Self::Dense { k, n, bits, side: if side == TrellisSide::Input { 2 } else { 1 }, f32: stem == "head" })
    }

    /// The launches of a prefill unit of `rows` rows, in order. Those of `wo_a` up to [`DECODE_ROWS`] also decode.
    pub fn launches(self, rows: usize, sms: usize) -> Vec<Launch> {
        match self {
            Self::WoA { bits } => wo_a_launches(bits, rows, sms),
            Self::Dense { k, n, bits, side, f32 } => dense_launches(k, n, bits, side, rows, sms, f32),
        }
    }
    /// Every launch of an owner of `rows`, but those of the exact programs.
    pub fn all_launches(self, rows: Rows, sms: usize) -> impl Iterator<Item = Launch> {
        let decode = if matches!(self, Self::WoA { .. }) { rows.piece() } else { 0 };
        (1..=rows.prefill.max(decode)).flat_map(move |rows| self.launches(rows, sms))
    }

    /// Every program [`Self::all_launches`] names.
    pub fn programs(self, rows: Rows, sms: usize) -> BTreeSet<String> {
        self.all_launches(rows, sms).map(|launch| launch.program).collect()
    }

    /// The exact programs' operands in the shared scratch: the rotated rows first, at offset 0. Their pointer table has to
    /// survive other launches and lies outside ([`fixed_bytes`]). `None` for `wo_a` and without decode steps: those run none.
    pub fn exact_scratch(self, rows: Rows) -> Result<Option<Vec<(&'static str, usize, usize)>>> {
        let Self::Dense { k, n, .. } = self else { return Ok(None) };
        if rows.decode == 0 { return Ok(None); }
        let mut extents = ProjectionScratchLayout::new(k, n, rows.piece())?.extents;
        extents.remove("table");
        let mut at = 0;
        let mut place = |(name, bytes)| { let start = at; at += align(bytes); (name, start, bytes) };
        let rotated = extents.remove_entry("rotated").map(&mut place);
        Ok(Some(rotated.into_iter().chain(extents.into_iter().map(&mut place)).collect()))
    }

    /// Scratch that serves every step of an owner of `rows`.
    pub fn scratch_bytes(self, rows: Rows, sms: usize) -> Result<usize> {
        ensure!((1..=MAX_ROWS).contains(&rows.decode.max(rows.prefill)) && sms > 0, "{self:?}: scratch for {rows:?} on {sms} SMs");
        // Plans ask for the same few owners over and over.
        static SEEN: Mutex<BTreeMap<(Matrix, Rows, usize), usize>> = Mutex::new(BTreeMap::new());
        let key = (self, rows, sms);
        if let Some(&bytes) = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(&key) { return Ok(bytes); }
        let end = |operands: &[(&str, usize, usize)]| operands.iter().map(|&(_, at, bytes)| at + align(bytes)).max().unwrap_or(0);
        let exact = self.exact_scratch(rows)?.map_or(0, |operands| end(&operands));
        let bytes = self.all_launches(rows, sms).map(|launch| end(&launch.scratch)).fold(exact, usize::max);
        SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(key, bytes);
        Ok(bytes)
    }
}

/// The one scratch buffer of an owner that runs `matrices` one after another on one stream.
pub fn scratch_bytes(matrices: &[Matrix], rows: Rows, sms: usize) -> Result<usize> {
    ensure!(!matrices.is_empty(), "a scratch owner without matrices");
    matrices.iter().try_fold(0, |most, matrix| Ok(most.max(matrix.scratch_bytes(rows, sms)?)))
}

/// Int32 counters of one owner. They are zeroed once, and every launch list leaves them zero.
pub fn counter_words(sms: usize) -> usize { DECODE_ROWS.max(sms) }
/// Where the exact programs' pointer table starts behind the counters.
pub fn table_offset(sms: usize) -> usize { align(counter_words(sms) * 4) }
/// What an owner keeps outside its scratch: the counters, and the pointer table with the address of the rotated rows.
pub fn fixed_bytes(sms: usize) -> usize { table_offset(sms) + 8 }

/// Device bytes of an owner's two allocations: its 64 KiB-aligned scratch and [`fixed_bytes`].
pub fn owner_bytes(matrices: &[Matrix], rows: Rows, sms: usize) -> Result<[usize; 2]> {
    Ok([cuteafd_core::aligned_device::aligned_64k_raw_bytes(scratch_bytes(matrices, rows, sms)?)?, fixed_bytes(sms)])
}

fn launch(program: impl Into<String>, scalars: &[usize], scratch: Vec<(&'static str, usize, usize)>) -> Launch {
    Launch { program: program.into(), scalars: scalars.iter().map(|&value| value as i32).collect(), scratch, slice: None }
}

/// The 16-bit prefill GEMM over rows its input program just rotated.
#[allow(clippy::too_many_arguments)]
fn prefill(program: String, [k, n]: [usize; 2], first: usize, rows: usize, sms: usize, (mode, swizzle, _): (usize, i64, usize),
    scratch: Vec<(&'static str, usize, usize)>) -> Launch {
    let mut gemm = launch(program, &[rows, k, n, first, sms, 4 * sms, mode], scratch);
    gemm.scalars.push(swizzle as i32);
    gemm
}

fn wo_a_launches(bits: usize, rows: usize, sms: usize) -> Vec<Launch> {
    let (limit, [slice_n, slice_k]) = (4 * sms, SLICE);
    if rows <= DECODE_ROWS {
        let scratch = if rows <= 16 { vec![("rot", 0, 0), ("partial", 0, 64 * 8 * rows * 128 * 4)] } else {
            pack([("rot", SLICES * rows * slice_k * 2), ("partial", rows.div_ceil(64) * 64 * 4 * 64 * 128 * 4)])
        };
        return vec![launch(format!("v41_wo_a_decode_k{bits}_s8"), &[rows, limit], scratch)];
    }
    let mut out = Vec::new();
    let slices = wo_a_unpacked_slices(rows, sms);
    if slices > 0 {
        let planes = pack([("a", slices * rows.div_ceil(256) * 640 * slice_k), ("w", slices * 8 * 320 * slice_k),
            ("svh", SLICES * slice_n * 2)]);
        let [a, w, svh] = [planes[0], planes[1], planes[2]];
        for first in (0..SLICES).step_by(slices) {
            out.push(launch("v41_wo_a_staged_ingress", &[rows, first, slices, slices, limit], vec![a, ("svh_cat", svh.1, svh.2)]));
            out.extend((0..slices).map(|j| Launch { slice: Some(first + j),
                ..launch(format!("v41_mul1_unpack_k{bits}_s1"), &[slice_k, slice_n, 0, 8, 8 * j, limit], vec![w]) }));
            out.push(launch("v41_prefill_unpacked_bf16",
                &[rows, slice_k, 8 * first, 8 * slices, 0, 8, slices, SLICES * slice_n, limit], planes.clone()));
        }
        return out;
    }
    for first in (0..rows).step_by(WO_A_CHUNK_ROWS) {
        let chunk = WO_A_CHUNK_ROWS.min(rows - first);
        let tiles = prefill_tiles(slice_k, SLICES * slice_n / 128, chunk, sms, true);
        let scratch = pack([("rot", SLICES * chunk * slice_k * 2), ("partial", tiles.2)]);
        out.push(launch("v41_wo_a_ingress_bf16", &[first, chunk, limit], vec![("rot_chunk", scratch[0].1, scratch[0].2)]));
        out.push(prefill(format!("v41_prefill_a16_k{bits}_wo_a"), [slice_k, SLICES * slice_n], first, chunk, sms, tiles, scratch));
    }
    out
}

fn dense_launches(k: usize, n: usize, bits: usize, side: usize, rows: usize, sms: usize, f32: bool) -> Vec<Launch> {
    let (limit, dtype, blocks) = (4 * sms, if f32 { "f32" } else { "bf16" }, n / 128);
    if rows >= UNPACKED_MIN_ROWS {
        let bands = unpacked_bands(k, n, rows, sms);
        // At least 0.6 of the SMs busy per launch.
        if 5 * blocks * rows.div_ceil(256) >= 3 * sms * bands.len() {
            let scratch = pack([("a", rows.div_ceil(256) * 640 * k), ("w", bands[0].1 * 320 * k)]);
            let mut out = vec![launch("v41_staged_ingress", &[rows, k, limit], vec![scratch[0]])];
            for (first, count) in bands {
                out.push(launch(format!("v41_mul1_unpack_k{bits}_s{side}"), &[k, n, first, count, 0, limit], vec![scratch[1]]));
                out.push(launch(format!("v41_prefill_unpacked_{dtype}"),
                    &[rows, k, first, count, first, blocks, 1, n, limit], scratch.clone()));
            }
            return out;
        }
    }
    let tiles = prefill_tiles(k, blocks, rows, sms, false);
    let scratch = pack([("rot", rows * k * 2), ("partial", tiles.2)]);
    vec![launch("v41_h128_ingress_bf16", &[rows, k, limit], vec![scratch[0]]),
        prefill(format!("v41_prefill_a16_k{bits}_s{side}_{dtype}"), [k, n], 0, rows, sms, tiles, scratch)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(k: usize, n: usize, bits: usize, side: usize) -> Matrix { Matrix::Dense { k, n, bits, side, f32: n >= 64640 } }
    /// `[K, N, bits, side]` of every plain V4.1 matrix, as SparkInfer's test lists them.
    const DENSE: [[usize; 4]; 13] = [[5120, 129280, 6, 1], [5120, 64640, 6, 1], [1280, 4096, 6, 1], [5120, 1280, 5, 1],
        [5120, 512, 5, 1], [1280, 32768, 5, 1], [8192, 5120, 5, 1], [5120, 2304, 5, 1], [5120, 1152, 5, 1],
        [2304, 5120, 5, 1], [1152, 5120, 5, 2], [15360, 5120, 4, 1], [15360, 5120, 3, 1]];

    /// Programs, scalars and scratch of every launch at every row count: one digest, which `test_v41_mul1_routes.py` in
    /// the SparkInfer tree computes from the Python rule.
    #[test]
    fn the_port_launches_what_sparkinfer_does() {
        let (mut digest, mut lines) = (0xcbf2_9ce4_8422_2325u64, 0);
        for sms in [188, 170] {
            for rows in 1..=MAX_ROWS {
                let plain = DENSE.iter().filter(|_| rows > DECODE_ROWS).map(|&[k, n, bits, side]| dense(k, n, bits, side));
                for launch in std::iter::once(Matrix::WoA { bits: 5 }).chain(plain).flat_map(|matrix| matrix.launches(rows, sms)) {
                    let mut line = launch.program.clone();
                    for scalar in &launch.scalars { line += &format!(" {scalar}"); }
                    // The input program calls the plane it fills by its own name.
                    for (name, at, bytes) in &launch.scratch { line += &format!(" {}@{at}+{bytes}", name.trim_end_matches("_chunk")); }
                    line += &launch.slice.map_or(" None\n".into(), |slice| format!(" {slice}\n"));
                    for byte in line.bytes() { digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3); }
                    lines += 1;
                }
            }
        }
        assert_eq!((lines, digest), (1_789_386, 0xb555_3654_e3fb_d9f7));
    }

    #[test]
    fn one_scratch_serves_every_matrix_of_an_owner() -> Result<()> {
        let query = [dense(5120, 1280, 5, 1), dense(1280, 32768, 5, 1)];
        let output = [Matrix::WoA { bits: 5 }, dense(8192, 5120, 5, 1)];
        for (rows, bytes) in [(64, 12582912), (128, 25165824), (2048, 66519040), (2752, 78659584), (4096, 78659584)] {
            assert_eq!(output[0].scratch_bytes(Rows::of(rows, false), 188)?, bytes, "wo_a at {rows} rows");
            assert_eq!(output[0].scratch_bytes(Rows::of(rows, true), 188)?, bytes.min(25165824), "wo_a decoding {rows} rows");
        }
        for owner in [query, output] {
            for rows in [1, 64, 128, 129, 2048, 4096].into_iter().flat_map(|rows| [Rows::of(rows, true), Rows::of(rows, false),
                Rows { decode: 64, prefill: rows }]) {
                let whole = scratch_bytes(&owner, rows, 188)?;
                for matrix in owner {
                    assert!(matrix.scratch_bytes(rows, 188)? <= whole);
                    for (_, at, bytes) in matrix.exact_scratch(rows)?.into_iter().flatten()
                        .chain(matrix.all_launches(rows, 188).flat_map(|launch| launch.scratch)) {
                        assert!(at % ALIGN == 0 && at + bytes <= whole, "{matrix:?} {rows:?}");
                    }
                }
            }
        }
        // Decode steps above 128 rows run in pieces, so they take no more than 128. Prefill owes the exact programs nothing.
        let exact = align(128 * 1280 * 2) + align(20) + 128 * 2 * 32768 * 4 + 128 * 32768 * 4;
        for rows in [128, 129, 256] { assert_eq!(query[1].scratch_bytes(Rows::of(rows, true), 188)?, exact); }
        assert!(query[1].exact_scratch(Rows::of(2048, false))?.is_none());
        assert!(query[1].scratch_bytes(Rows::of(2048, false), 188)? < exact);
        assert_eq!((fixed_bytes(188), fixed_bytes(170)), (776, 776));
        assert!(output[0].scratch_bytes(Rows::of(4097, false), 188).is_err() && output[0].scratch_bytes(Rows::of(0, true), 188).is_err()
            && scratch_bytes(&[], Rows::of(64, true), 188).is_err());
        Ok(())
    }

    #[test]
    fn a_matrix_names_its_programs_and_refuses_another_code() -> Result<()> {
        let names = |matrix: Matrix, rows| matrix.programs(rows, 188).into_iter().collect::<Vec<_>>();
        assert!(names(dense(5120, 1280, 5, 1), Rows::of(256, true)).is_empty());
        assert_eq!(names(dense(5120, 64640, 6, 1), Rows::of(64, false)), ["v41_h128_ingress_bf16", "v41_prefill_a16_k6_s1_f32"]);
        assert_eq!(names(Matrix::WoA { bits: 3 }, Rows::of(256, true)), ["v41_wo_a_decode_k3_s8"]);
        assert_eq!(names(Matrix::WoA { bits: 5 }, Rows::of(4096, false)), ["v41_mul1_unpack_k5_s1", "v41_prefill_a16_k5_wo_a",
            "v41_prefill_unpacked_bf16", "v41_wo_a_decode_k5_s8", "v41_wo_a_ingress_bf16", "v41_wo_a_staged_ingress"]);
        let matrix = |stem, shape, codebook, rotation| Matrix::new(stem, shape, TrellisSide::Output, 5, codebook, rotation);
        assert_eq!(matrix("layers.0.attn.wo_a.slice.3", SLICE, Exl3Codebook::Mul1, 128)?, Matrix::WoA { bits: 5 });
        for bad in [matrix("layers.0.attn.wq_a", [1280, 5120], Exl3Codebook::Mcg, 128),
            matrix("layers.0.attn.wq_a", [1280, 5120], Exl3Codebook::Mul1, 4096),
            matrix("layers.0.attn.wo_a.slice.3", [4096, 1024], Exl3Codebook::Mul1, 128)] { assert!(bad.is_err()); }
        Ok(())
    }
}
