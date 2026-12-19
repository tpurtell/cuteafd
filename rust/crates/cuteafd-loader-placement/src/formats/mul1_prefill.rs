//! SM120 MUL1 dense prefill (Duel #898 C, #912 Track 2): which programs a prefill unit of a plain MUL1 matrix runs
//! at a given row count, and the one scratch buffer the matrices of an owner share. The plan and the runtime of every
//! family read these functions. They port SparkInfer's `trellis_linear/_v41_routes.py` (`dense_launches`,
//! `dense_launches_a8`), which the kernels are tested with; the digest tests pin the two together.
//!
//! The programs take `k` and `n` as scalars, so one set serves every geometry of a package: a 16-bit (A16) or INT8
//! (A8) GEMM over rows its input program rotated (and quantized), or, from [`UNPACKED_MIN_ROWS`] where it fills the
//! card, the same GEMM over weights unpacked per band. The output transform runs inside the GEMM, so nothing beside the
//! caller's output and the owner's scratch holds a row. What has to survive a launch lies outside the scratch: the
//! split-K counters ([`counter_bytes`]), zeroed once and zero again after every launch list.
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The widest prefill unit.
pub const MAX_ROWS: usize = 4096;
/// From here a matrix may run on unpacked weights: only whole 4096-row units, since below that the packed GEMM is as
/// fast or faster on every measured shape (#1025 rule study, job #28755).
pub const UNPACKED_MIN_ROWS: usize = 4096;
/// The same for [`KRange::Split`] (the rule before #1025).
pub const SPLIT_UNPACKED_MIN_ROWS: usize = 1024;
/// Unpacked weights of one launch, to stay inside L2 with the input.
pub const UNPACKED_BAND_BYTES: usize = 64 << 20;
/// Placement of every scratch operand.
pub const ALIGN: usize = 256;
/// Int32 counters of one owner cover this many words at least (SparkInfer `counter_words`: `max(128, sms)`).
pub const COUNTER_MIN_WORDS: usize = 128;

/// One program launch. `scratch` places its scratch operands: name, byte offset, bytes. `slice` names the V4.1 `wo_a`
/// slice whose payload it reads by itself (never set for a plain matrix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub program: String,
    pub scalars: Vec<i32>,
    pub scratch: Vec<(&'static str, usize, usize)>,
    pub slice: Option<usize>,
}

/// What the GEMM writes: BF16 or F32 rows with the output transform and `svh` applied, or the raw F32 accumulator of an
/// input half of a TP2 split that reduces in F32 before its output transform (`trellis_output`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Output { Bf16, F32, RawF32 }
impl Output {
    pub const fn as_str(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::F32 => "f32", Self::RawF32 => "raw_f32" }
    }
    /// Bytes of one output element.
    pub const fn bytes(self) -> usize { match self { Self::Bf16 => 2, Self::F32 | Self::RawF32 => 4 } }
}

/// The activations of a prefill unit: 16-bit, or INT8 per (row, K128) (`EXL3_PREFILL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Precision { A16, A8 }

/// One plain MUL1 matrix (128-wide rotations) on one GPU. `side` 2 is the input half of a TP2 split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Dense { pub k: usize, pub n: usize, pub bits: usize, pub side: usize, pub output: Output }

pub fn align(bytes: usize) -> usize { bytes.next_multiple_of(ALIGN) }

pub fn pack<const N: usize>(operands: [(&'static str, usize); N]) -> Vec<(&'static str, usize, usize)> {
    let mut at = 0;
    operands.into_iter().map(|(name, bytes)| { let start = at; at += align(bytes); (name, start, bytes) }).collect()
}

pub fn launch(program: impl Into<String>, scalars: &[usize], scratch: Vec<(&'static str, usize, usize)>) -> Launch {
    Launch { program: program.into(), scalars: scalars.iter().map(|&value| value as i32).collect(), scratch, slice: None }
}

/// How a prefill GEMM spreads each output tile's K range over CTAs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KRange {
    /// One CTA a tile, whole K in order ([`unsplit_sms`]): a row's result never depends on the rows beside it.
    Whole,
    /// The GEMM's Stream-K rule on every SM: a split last wave keeps small units fast, but which tiles split depends on
    /// the row count, so a row's result depends on its batch (#1025). Unpacked weights from 1024 rows.
    Split,
}

/// Split-K slots the prefill GEMM writes on `sms` CTAs: two per CTA that works on the split last wave.
pub fn partial_bytes(k: usize, blocks: usize, rows: usize, tile: usize, sms: usize) -> usize {
    let (inputs, total) = (k / 128, rows.div_ceil(tile) * blocks);
    let (waves, tail) = (total / sms, total % sms);
    let split = if !splits(inputs, total, sms) { 0 } else if waves == 0 { total } else { tail };
    2 * sms.min(split * inputs.min(6)) * tile * 128 * 4
}

/// Whether the prefill GEMM splits the K range of its last wave's tiles over `total` tiles on `ctas` CTAs
/// (`_v41_routes._splits`, the rule of its run()). `inputs` is K / 128.
pub fn splits(inputs: usize, total: usize, ctas: usize) -> bool {
    let (waves, tail) = (total / ctas, total % ctas);
    if tail == 0 || inputs < 2 { return false; }
    if waves == 0 { return 4 * tail < 3 * ctas; }
    inputs >= 24 && ((waves <= 4 && inputs >= 32 && 4 * tail < 3 * ctas) || 2 * tail < ctas)
}

/// The prefill GEMM's `sms` scalar (`_v41_routes._unsplit_sms`): the most CTAs, at most `sms`, on which it splits no
/// tile's K range. Every tile then accumulates its whole K in order whatever the row count, so a row's result never
/// depends on the rows that share its launch (a split last wave rounds differently, #1025), and no split-K slot is
/// written.
pub fn unsplit_sms(inputs: usize, blocks: usize, rows: usize, tile: usize, sms: usize) -> usize {
    let total = rows.div_ceil(tile) * blocks;
    (1..=sms.min(total)).rev().find(|&ctas| !splits(inputs, total, ctas)).unwrap_or(1)
}

/// The swizzle magnitude; the GEMM takes it negated for block-major order.
fn swizzle(blocks: usize, tiles: usize, sms: usize) -> usize {
    if blocks <= 12 { blocks.clamp(1, 4) } else { (sms / tiles).clamp(4, 16) }
}

/// Tile mode (0: 256 rows a tile, 1: 128), swizzle, `sms` scalar and split-K bytes of the 16-bit prefill GEMM
/// (`_v41_routes._prefill_tiles`; [`KRange::Split`]: its rule before #1025).
pub fn prefill_tiles(k: usize, blocks: usize, rows: usize, sms: usize, wo_a: bool, range: KRange) -> (usize, i64, usize, usize) {
    let (wide, narrow) = (rows.div_ceil(256), rows.div_ceil(128));
    let order = |tiles| -(if wo_a { 8 } else { swizzle(blocks, tiles, sms) } as i64);
    let tiles = |tile| match range {
        KRange::Whole => (unsplit_sms(k / 128, blocks, rows, tile, sms), 0),
        KRange::Split => (sms, partial_bytes(k, blocks, rows, tile, sms)),
    };
    if rows >= 256 && 5 * (256 * wide - rows) <= rows && wide * blocks >= sms
        && (k >= 2304 || wo_a || wide * blocks >= 4 * sms)
        // Never more split-K scratch than tiles of 128 rows can take.
        && tiles(256).1 <= 2 * sms * 128 * 128 * 4 {
        let (ctas, partial) = tiles(256);
        return (0, order(wide), ctas, partial);
    }
    let (ctas, partial) = tiles(128);
    (1, order(narrow), ctas, partial)
}

/// Tile mode (0: 192 rows a tile, the fixed `192x128_sk`; 1: 128; 2: 64 below 128 rows, which never splits), swizzle
/// and `sms` scalar ([`unsplit_sms`]) of the INT8 prefill GEMM (`_v41_routes._prefill_tiles_a8`).
pub fn prefill_tiles_a8(k: usize, blocks: usize, rows: usize, bits: usize, sms: usize, wo_a: bool) -> (usize, i64, usize) {
    if rows < 128 { return (2, 4, sms); }
    let (m192, m128) = (rows.div_ceil(192), rows.div_ceil(128));
    let wide = !wo_a && bits >= 5 && rows >= 192 && 100 * (192 * m192 - rows) <= 8 * rows
        && m192 * blocks >= 2 * sms && (k >= 4096 || m192 * blocks >= 4 * sms);
    let (mode, tiles, tile) = if wide { (0, m192, 192) } else { (1, m128, 128) };
    (mode, -(if wo_a { 8 } else { swizzle(blocks, tiles, sms) } as i64), unsplit_sms(k / 128, blocks, rows, tile, sms))
}

/// `(first output block, blocks)` per launch: equal bands, each at most one wave of tiles and the weight budget.
pub fn unpacked_bands(k: usize, n: usize, rows: usize, sms: usize) -> Vec<(usize, usize)> {
    let blocks = n / 128;
    let most = (sms / rows.div_ceil(256)).min(UNPACKED_BAND_BYTES / (320 * k)).max(1);
    let count = blocks.div_ceil(blocks.div_ceil(most));
    (0..blocks).step_by(count).map(|first| (first, count.min(blocks - first))).collect()
}

/// The GEMM over rows its input program prepared, on the CTAs of its tile choice (`ctas`, at most `sms`).
pub fn gemm(program: String, [k, n]: [usize; 2], first: usize, rows: usize, sms: usize, (mode, swizzle, ctas): (usize, i64, usize),
    scratch: Vec<(&'static str, usize, usize)>) -> Launch {
    let mut out = launch(program, &[rows, k, n, first, ctas, 4 * sms, mode], scratch);
    out.scalars.push(swizzle as i32);
    out
}

impl Dense {
    pub fn new(k: usize, n: usize, bits: usize, side: usize, output: Output) -> Result<Self> {
        ensure!(k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0 && matches!(bits, 3 | 4 | 5 | 6 | 8) && matches!(side, 1 | 2),
            "MUL1 dense prefill takes 128-multiple K{k} N{n}, 3/4/5/6/8 bits and side 1 or 2 (bits {bits}, side {side})");
        Ok(Self { k, n, bits, side, output })
    }

    /// Whether this matrix prefills on these programs rather than on the exact chain: one fixed choice per shape and
    /// precision, never by row count, because the two never agree bit for bit (each is invariant to the rows beside a
    /// row on its own). INT8 always wins (#1025: 28-42% a layer at 4096 rows on the RTX PRO 6000). At 16 bits the
    /// programs win where the output is at least as wide as the input; the exact chain's split-K wins on the tall
    /// matrices (o, down, q_a, kv_a: up to 21% slower here at 4096 rows), measured with no split-K on 188 SMs.
    pub fn routes(self, precision: Precision) -> bool {
        precision == Precision::A8 || self.n >= self.k
    }

    /// The launches of a prefill unit of `rows` rows, in order.
    pub fn launches(self, rows: usize, sms: usize, precision: Precision) -> Vec<Launch> {
        match precision { Precision::A16 => self.launches_a16(rows, sms, KRange::Whole), Precision::A8 => self.launches_a8(rows, sms) }
    }

    /// The 16-bit launches of a prefill unit with the GEMM's K ranges spread as `range` says.
    pub fn launches_a16(self, rows: usize, sms: usize, range: KRange) -> Vec<Launch> {
        let Self { k, n, bits, side, output } = self;
        let (limit, dtype, blocks) = (4 * sms, output.as_str(), n / 128);
        if rows >= if range == KRange::Split { SPLIT_UNPACKED_MIN_ROWS } else { UNPACKED_MIN_ROWS } {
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
        let (mode, swizzle, ctas, partial) = prefill_tiles(k, blocks, rows, sms, false, range);
        let scratch = pack([("rot", rows * k * 2), ("partial", partial)]);
        vec![launch("v41_h128_ingress_bf16", &[rows, k, limit], vec![scratch[0]]),
            gemm(format!("v41_prefill_a16_k{bits}_s{side}_{dtype}"), [k, n], 0, rows, sms, (mode, swizzle, ctas), scratch)]
    }

    fn launches_a8(self, rows: usize, sms: usize) -> Vec<Launch> {
        let Self { k, n, bits, side, output } = self;
        let tiles = prefill_tiles_a8(k, n / 128, rows, bits, sms, false);
        let scratch = pack([("aq", rows * k), ("asc", rows * k / 128 * 4), ("partial", 0)]);
        vec![launch("v41_h128_quant_a8", &[rows, k, 4 * sms], scratch[..2].to_vec()),
            gemm(format!("v41_prefill_a8_k{bits}_s{side}_{}", output.as_str()), [k, n], 0, rows, sms, tiles, scratch)]
    }

    /// Every program a prefill owner of up to `capacity` rows binds for this matrix.
    pub fn programs(self, capacity: usize, sms: usize, precision: Precision) -> BTreeSet<String> {
        (1..=capacity).flat_map(|rows| self.launches(rows, sms, precision)).map(|launch| launch.program).collect()
    }

    /// Scratch that serves every prefill unit of `1..=capacity` rows.
    pub fn scratch_bytes(self, capacity: usize, sms: usize, precision: Precision) -> Result<usize> {
        ensure!((1..=MAX_ROWS).contains(&capacity) && sms > 0, "{self:?}: prefill scratch for {capacity} rows on {sms} SMs");
        // Plans ask for the same few matrices over and over.
        static SEEN: Mutex<BTreeMap<(Dense, usize, usize, Precision), usize>> = Mutex::new(BTreeMap::new());
        let key = (self, capacity, sms, precision);
        if let Some(&bytes) = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(&key) { return Ok(bytes); }
        let bytes = (1..=capacity).flat_map(|rows| self.launches(rows, sms, precision))
            .flat_map(|launch| launch.scratch).map(|(_, at, bytes)| at + align(bytes)).max().unwrap_or(0);
        SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(key, bytes);
        Ok(bytes)
    }
}

/// Int32 counters one owner keeps for all its launches.
pub fn counter_words(sms: usize) -> usize { COUNTER_MIN_WORDS.max(sms) }
/// Bytes of the zeroed counter backing of one owner.
pub fn counter_bytes(sms: usize) -> usize { align(counter_words(sms) * 4) }

/// The one scratch buffer of an owner whose `matrices` run one after another on one stream.
pub fn scratch_bytes(matrices: &[Dense], capacity: usize, sms: usize, precision: Precision) -> Result<usize> {
    ensure!(!matrices.is_empty(), "a MUL1 prefill owner without matrices");
    matrices.iter().try_fold(0, |most, matrix| Ok(most.max(matrix.scratch_bytes(capacity, sms, precision)?)))
}

/// Bytes of the F32 rows a [`Output::RawF32`] matrix of the owner leaves for its caller to reduce across ranks: the
/// widest such matrix at the row capacity (0 without one).
pub fn result_bytes(matrices: &[Dense], capacity: usize) -> Result<usize> {
    matrices.iter().filter(|matrix| matrix.output == Output::RawF32).try_fold(0, |most, matrix| Ok(most.max(
        align(capacity.checked_mul(matrix.n).and_then(|n| n.checked_mul(4)).context("MUL1 prefill result overflow")?))))
}

/// Receipt names of an owner's allocations, below its slot's name.
pub const SCRATCH: &str = "mul1-prefill.scratch";
pub const COUNTERS: &str = "mul1-prefill.counters";
pub const RESULT: &str = "mul1-prefill.result";

/// An owner's device allocations by receipt name: its 64 KiB-aligned scratch, its zeroed counters and, with a
/// [`Output::RawF32`] matrix, the result rows.
pub fn owner_bytes(matrices: &[Dense], capacity: usize, sms: usize, precision: Precision) -> Result<Vec<(&'static str, usize)>> {
    let mut owners = vec![(SCRATCH, cuteafd_core::aligned_device::aligned_64k_raw_bytes(scratch_bytes(matrices, capacity, sms, precision)?)?),
        (COUNTERS, counter_bytes(sms))];
    let result = result_bytes(matrices, capacity)?;
    if result > 0 { owners.push((RESULT, result)); }
    Ok(owners)
}

/// Every program an owner of `matrices` binds.
pub fn programs(matrices: &[Dense], capacity: usize, sms: usize, precision: Precision) -> BTreeSet<String> {
    matrices.iter().flat_map(|matrix| matrix.programs(capacity, sms, precision)).collect()
}

/// One prefill owner as the plan prices it and the runtime allocates it: its matrices, the widest prefill unit, the SM
/// count of its GPU (the routes depend on it) and the activations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerLayout {
    pub matrices: Vec<Dense>,
    pub capacity: usize,
    pub sms: usize,
    pub precision: Precision,
}

impl OwnerLayout {
    pub fn new(mut matrices: Vec<Dense>, capacity: usize, sms: usize, precision: Precision) -> Result<Self> {
        matrices.sort();
        matrices.dedup();
        let layout = Self { matrices, capacity, sms, precision };
        layout.bytes()?;
        Ok(layout)
    }
    /// The owner's allocations by receipt name, in physical bytes ([`owner_bytes`]).
    pub fn bytes(&self) -> Result<Vec<(&'static str, usize)>> { owner_bytes(&self.matrices, self.capacity, self.sms, self.precision) }
    /// The programs the owner binds.
    pub fn programs(&self) -> BTreeSet<String> { programs(&self.matrices, self.capacity, self.sms, self.precision) }
}

/// The V4.1-ABI core programs a dense trellis package states (`families.dense_trellis_k6.v41_programs`).
pub fn package_programs(manifest: &serde_json::Value) -> BTreeSet<String> {
    manifest["families"]["dense_trellis_k6"]["v41_programs"].as_array().into_iter().flatten()
        .filter_map(|name| name.as_str().map(str::to_owned)).collect()
}

/// Whether a package states every program `layout` binds. A package exported before these programs runs the exact
/// chain; [`Precision::A8`] has no such fallback (the caller refuses).
pub fn package_has(manifest: &serde_json::Value, layout: &OwnerLayout) -> bool {
    let stated = package_programs(manifest);
    layout.programs().iter().all(|name| stated.contains(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(lines: impl Iterator<Item = Launch>) -> (usize, u64) {
        let (mut digest, mut count) = (0xcbf2_9ce4_8422_2325u64, 0);
        for launch in lines {
            let mut line = launch.program.clone();
            for scalar in &launch.scalars { line += &format!(" {scalar}"); }
            for (name, at, bytes) in &launch.scratch { line += &format!(" {name}@{at}+{bytes}"); }
            line += &launch.slice.map_or(" None\n".into(), |slice| format!(" {slice}\n"));
            for byte in line.bytes() { digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3); }
            count += 1;
        }
        (count, digest)
    }

    /// `[K, N, bits, side, output]` across the families wired so far: Qwen4 MoE, GLM 5.3 Flash TP1 and TP2.
    pub(crate) const MATRICES: [(usize, usize, usize, usize, Output); 14] = [
        (2048, 8192, 6, 1, Output::Bf16), (2048, 4096, 8, 1, Output::Bf16), (4096, 2048, 6, 1, Output::Bf16),
        (2048, 512, 6, 1, Output::Bf16), (512, 2048, 4, 1, Output::Bf16), (4096, 8192, 6, 1, Output::Bf16),
        (1536, 16384, 6, 1, Output::Bf16), (16384, 4096, 6, 1, Output::Bf16), (4096, 12288, 3, 1, Output::Bf16),
        (8192, 4096, 6, 2, Output::RawF32), (6144, 4096, 5, 2, Output::RawF32), (1024, 4096, 8, 2, Output::RawF32),
        (4096, 1536, 6, 1, Output::F32), (4096, 4096, 6, 2, Output::Bf16)];

    /// Programs, scalars and scratch of every launch at every row count on both SM counts, A16 and A8: digests of
    /// SparkInfer's Python rule (`_v41_routes.dense_launches` / `dense_launches_a8` with no split-K, SparkInfer 595f6e0453), same line format.
    #[test]
    fn the_port_launches_what_sparkinfer_does() {
        for (precision, expected) in [(Precision::A16, PYTHON_A16), (Precision::A8, PYTHON_A8)] {
            let launches = [188, 170].into_iter().flat_map(|sms| (1..=MAX_ROWS).flat_map(move |rows|
                MATRICES.iter().flat_map(move |&(k, n, bits, side, output)| Dense { k, n, bits, side, output }.launches(rows, sms, precision))));
            assert_eq!(digest(launches), expected, "{precision:?}");
        }
    }
    const PYTHON_A16: (usize, u64) = (229_592, 0x3a22_0993_91a0_d843);
    const PYTHON_A8: (usize, u64) = (229_376, 0xea9b_3a46_2515_0f22);

    #[test]
    fn one_scratch_serves_every_launch_of_every_matrix_of_an_owner() -> Result<()> {
        let owner: Vec<Dense> = MATRICES.iter().map(|&(k, n, bits, side, output)| Dense::new(k, n, bits, side, output)).collect::<Result<_>>()?;
        for precision in [Precision::A16, Precision::A8] {
            for capacity in [1, 127, 128, 129, 1023, 1024, 2048, 2752, 4096] {
                let whole = scratch_bytes(&owner, capacity, 188, precision)?;
                for matrix in &owner {
                    for rows in 1..=capacity {
                        for launch in matrix.launches(rows, 188, precision) {
                            for (_, at, bytes) in launch.scratch {
                                assert!(at % ALIGN == 0 && at + bytes <= whole, "{matrix:?} {rows} {precision:?}");
                            }
                        }
                    }
                }
                let owners = owner_bytes(&owner, capacity, 188, precision)?;
                let [(SCRATCH, scratch), (COUNTERS, counters), rest @ ..] = owners.as_slice() else { panic!("{owners:?}") };
                assert!(*scratch >= whole && *counters == counter_bytes(188) && *counters >= 188 * 4);
                // The widest raw partial at the capacity, for the caller's reduction.
                let raw = owner.iter().filter(|m| m.output == Output::RawF32).map(|m| align(capacity * m.n * 4)).max();
                assert_eq!(rest, raw.map(|bytes| (RESULT, bytes)).as_slice());
            }
        }
        assert!(scratch_bytes(&[], 64, 188, Precision::A16).is_err());
        assert!(owner[0].scratch_bytes(MAX_ROWS + 1, 188, Precision::A16).is_err());
        assert!(Dense::new(2048, 8000, 6, 1, Output::Bf16).is_err() && Dense::new(2048, 8192, 7, 1, Output::Bf16).is_err());
        Ok(())
    }

    #[test]
    fn a8_takes_the_fixed_192_row_tile_where_it_fills_the_card_and_64_rows_below_128() {
        let wide = Dense { k: 16384, n: 4096, bits: 6, side: 1, output: Output::Bf16 };
        let gemm = |rows| wide.launches(rows, 188, Precision::A8).pop().unwrap();
        assert_eq!(gemm(4032).program, "v41_prefill_a8_k6_s1_bf16");
        assert_eq!(gemm(4032).scalars[6], 0);
        assert_eq!(gemm(64).scalars[6..], [2, 4]);
        assert_eq!(Dense { bits: 4, ..wide }.launches(4032, 188, Precision::A8)[1].scalars[6], 1, "bits below 5 keep 128 rows");
        let names = |precision| Dense { k: 4096, n: 8192, bits: 6, side: 1, output: Output::Bf16 }
            .programs(4096, 188, precision).into_iter().collect::<Vec<_>>();
        assert_eq!(names(Precision::A8), ["v41_h128_quant_a8", "v41_prefill_a8_k6_s1_bf16"]);
        assert_eq!(names(Precision::A16), ["v41_h128_ingress_bf16", "v41_mul1_unpack_k6_s1", "v41_prefill_a16_k6_s1_bf16",
            "v41_prefill_unpacked_bf16", "v41_staged_ingress"]);
    }
}
