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

/// The widest launch of `wo_a`'s decode program and of the exact programs; a wider step runs in pieces.
pub const DECODE_ROWS: usize = 128;
/// The widest launch of a fused decode program (`v41_mul1_decode`, ABI v16): up to here a row does not depend on the rows
/// beside it; wider decode steps (`129..=256`) run in bounded `<=128`-row pieces.
pub const FUSED_DECODE_ROWS: usize = 128;
pub const MAX_ROWS: usize = 4096;
const WO_A_CHUNK_ROWS: usize = 768;
const WO_A_UNPACKED_MIN_ROWS: usize = 2048;
const UNPACKED_MIN_ROWS: usize = 1024;
/// Unpacked weights of one launch, to stay inside L2 with the input.
const UNPACKED_BAND_BYTES: usize = 64 << 20;
const ALIGN: usize = 256;
/// Alignment of fused-decode scratch planes (`x_rot` and `partial`) inside the 64 KiB-aligned shared scratch (`#727`).
pub const FUSED_DECODE_SCRATCH_ALIGN: usize = cuteafd_core::aligned_device::DEVICE_ALIGN_64K;
/// Stride per output block in fused decode's `counters` buffer (`_COUNTER_STRIDE_INTS = 64` int32 words = 256 B).
pub const FUSED_DECODE_COUNTER_STRIDE_BYTES: usize = 256;
/// The eight `[1024, 4096]` slices of `attn.wo_a`.
pub const SLICES: usize = 8;
pub const SLICE: [usize; 2] = [1024, 4096];

/// What every matrix of a server but `wo_a` decodes with. The fused and the exact programs agree only within rounding, so one
/// server takes one kind for all its owners: its lanes, the first prefill slot's head and the drafter.
///
/// Since Stage 1 (`#912`), every server decode width (`1..=256`, including `129..=256` wide lanes) selects [`Self::Fused`]
/// and runs steps wider than [`FUSED_DECODE_ROWS`] (`128`) in bounded `<=128`-row fused pieces. [`Self::Exact`] is kept
/// through PR 1 hardware verification so comparative tests can still bind the retained 28 exact exports explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DecodePrograms { Fused, Exact }
impl DecodePrograms {
    pub const fn of_server(_decode_rows: usize) -> Self { Self::Fused }
    /// The widest launch. A step of more rows runs in pieces.
    pub const fn widest(self) -> usize { match self { Self::Fused => FUSED_DECODE_ROWS, Self::Exact => DECODE_ROWS } }
}

/// Whether an owner of `rows` runs fused decode programs and keeps counters for them.
pub const fn uses_fused_decode(rows: Rows) -> bool { rows.decode > 0 && matches!(rows.programs, DecodePrograms::Fused) }

/// Static SM120 fused-decode policy for one plain V4.1 MUL1 matrix.
/// Mirrors `b12x/integration/cuteafd/v41_mul1_decode.py` (`V41_MUL1_DECODE_POLICY`, ABI v16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedDecodePolicy {
    pub splits: usize,
    pub k_granularity: usize,
    pub pre_rot_thresh: usize,
    pub par_red_thresh: usize,
    /// MMA dispatch mode recorded in ABI v16 geometry (`"bf16_f32"` for `v41_head`, `"f16_f16_k128"` otherwise).
    pub mma_mode: &'static str,
}

impl FusedDecodePolicy {
    /// `true` (`bfloat16`) only for `v41_head` (`bf16_f32`); `false` (`float16`) for all other shapes.
    pub const fn x_rot_bf16(self) -> bool {
        matches!(self.mma_mode.as_bytes(), b"bf16_f32")
    }
    /// Byte size reserved for `x_rot`: `2` B only when pre-rotation is disabled across the entire
    /// `1..=FUSED_DECODE_ROWS` decode range (`pre_rot_thresh >= FUSED_DECODE_ROWS`), otherwise `rows * k * 2`.
    /// At capacity 128 this matches `v41_fused_xrot_elems(128, k, pre_rot_thresh) * 2` identically (`0 B` delta),
    /// while eliminating any sub-capacity `x_rot`/`partial` overlap hazard.
    pub const fn x_rot_bytes(self, rows: usize, k: usize) -> usize {
        if self.pre_rot_thresh >= FUSED_DECODE_ROWS { 2 } else { rows * k * 2 }
    }
    /// Exact byte size of `partial` (`v41_fused_partial_floats(rows, n, splits, 8, 8) * 4`).
    pub const fn partial_bytes(self, rows: usize, n: usize) -> usize {
        if self.splits <= 1 { 4 } else { (n / 128) * rows * self.splits * 128 * 4 }
    }
    /// Exact byte size of `counters` (`v41_fused_counter_ints(n, splits, 8, 8, max_ms) * 4`).
    pub const fn counter_bytes(self, n: usize) -> usize {
        if self.splits <= 1 {
            4
        } else {
            let max_ms = if FUSED_DECODE_ROWS > 64 && self.par_red_thresh >= 65 { 2 } else { 1 };
            (n / 128) * max_ms * FUSED_DECODE_COUNTER_STRIDE_BYTES
        }
    }
    /// Expected `x_rot` dtype string recorded in the ABI v16 manifest geometry.
    pub const fn x_rot_dtype(self) -> &'static str {
        if self.x_rot_bf16() { "bfloat16" } else { "float16" }
    }
}

/// Static SM120 fused-decode policy lookup for the 25 plain V4.1 MUL1 dense matrices.
pub const fn fused_decode_policy(k: usize, n: usize, bits: usize, side: usize, f32: bool) -> Option<FusedDecodePolicy> {
    const fn p(splits: usize, k_granularity: usize, pre_rot_thresh: usize, par_red_thresh: usize, mma_mode: &'static str) -> Option<FusedDecodePolicy> {
        Some(FusedDecodePolicy { splits, k_granularity, pre_rot_thresh, par_red_thresh, mma_mode })
    }
    match (k, n, bits, side, f32) {
        // Backbone K6
        (5120, 129280, 6, 1, true) => p(1, 128, 2, 64, "bf16_f32"),
        (5120, 64640, 6, 1, true) => p(2, 128, 0, 64, "f16_f16_k128"),
        (1280, 4096, 6, 1, false) => p(10, 128, 32, 4, "f16_f16_k128"),
        // Backbone K5
        (5120, 1280, 5, 1, false) => p(16, 64, 16, 4, "f16_f16_k128"),
        (5120, 512, 5, 1, false) => p(40, 128, 64, 2, "f16_f16_k128"),
        (1280, 32768, 5, 1, false) => p(1, 128, 2, 64, "f16_f16_k128"),
        (8192, 5120, 5, 1, false) => p(8, 128, 2, 1, "f16_f16_k128"),
        (5120, 2304, 5, 1, false) => p(20, 128, 8, 1, "f16_f16_k128"),
        (5120, 1152, 5, 1, false) => p(40, 128, 32, 2, "f16_f16_k128"),
        (2304, 5120, 5, 1, false) => p(9, 128, 8, 2, "f16_f16_k128"),
        (1152, 5120, 5, 2, false) => p(9, 128, 32, 4, "f16_f16_k128"),
        // MTP K4 (MIN 2.9bpw)
        (15360, 5120, 4, 1, false) => p(8, 128, 4, 1, "f16_f16_k128"),
        (5120, 1280, 4, 1, false) => p(16, 64, 16, 4, "f16_f16_k128"),
        (5120, 512, 4, 1, false) => p(40, 128, 64, 2, "f16_f16_k128"),
        (1280, 32768, 4, 1, false) => p(1, 128, 2, 64, "f16_f16_k128"),
        (8192, 5120, 4, 1, false) => p(8, 128, 2, 1, "f16_f16_k128"),
        (5120, 2304, 4, 1, false) => p(20, 128, 8, 1, "f16_f16_k128"),
        (2304, 5120, 4, 1, false) => p(9, 128, 8, 2, "f16_f16_k128"),
        // MTP K3 (MAX 2xRTX)
        (15360, 5120, 3, 1, false) => p(8, 128, 4, 1, "f16_f16_k128"),
        (5120, 1280, 3, 1, false) => p(20, 128, 16, 2, "f16_f16_k128"),
        (5120, 512, 3, 1, false) => p(40, 128, 64, 2, "f16_f16_k128"),
        (1280, 32768, 3, 1, false) => p(1, 128, 2, 64, "f16_f16_k128"),
        (8192, 5120, 3, 1, false) => p(8, 128, 2, 1, "f16_f16_k128"),
        (5120, 2304, 3, 1, false) => p(20, 128, 8, 1, "f16_f16_k128"),
        (2304, 5120, 3, 1, false) => p(9, 128, 8, 2, "f16_f16_k128"),
        _ => None,
    }
}

/// One program launch. `scratch` places its scratch operands: name, byte offset, bytes. `slice` names the `wo_a` slice
/// whose payload it reads by itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub program: String,
    pub scalars: Vec<i32>,
    pub scratch: Vec<(&'static str, usize, usize)>,
    pub slice: Option<usize>,
}

pub use cuteafd_loader_placement::families::deepseek_v41::Step;

/// What an owner runs: decode steps of up to `decode` rows with the server's `programs`, and prefill units of up to `prefill`
/// rows, 0 for none.
///
/// A decoded row must not depend on how many rows ran with it. So decode keeps to one program per matrix, and a wider step
/// launches it piece by piece. Prefill has no such rule and takes the route of its row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rows { pub decode: usize, pub prefill: usize, pub programs: DecodePrograms }
impl Rows {
    pub fn of(rows: usize, step: Step, programs: DecodePrograms) -> Self {
        match step {
            Step::Decode => Self { decode: rows, prefill: 0, programs },
            Step::Prefill => Self { decode: 0, prefill: rows, programs },
        }
    }
    /// An owner as wide as its server's decode steps, or one that only prefills.
    pub fn lane(rows: usize, step: Step) -> Self { Self::of(rows, step, DecodePrograms::of_server(rows)) }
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

/// Tile mode (0: 256 rows a tile, 1: 128), swizzle and split-K bytes of the 16-bit prefill GEMM.
///
/// Matches SparkInfer's `_v41_routes._prefill_tiles` verbatim (tile mode 2 was removed in `#938`).
fn prefill_tiles(k: usize, blocks: usize, rows: usize, sms: usize, wo_a: bool) -> (usize, i64, usize) {
    let (wide, narrow) = (rows.div_ceil(256), rows.div_ceil(128));
    let partial = partial_bytes(k, blocks, rows, 256, sms);
    let order = |tiles| -(if wo_a { 8 } else { swizzle(blocks, tiles, sms) } as i64);
    if rows >= 256 && 5 * (256 * wide - rows) <= rows && wide * blocks >= sms
        && (k >= 2304 || wo_a || wide * blocks >= 4 * sms)
        // Never more split-K scratch than tiles of 128 rows can take.
        && partial <= 2 * sms * 128 * 128 * 4 {
        return (0, order(wide), partial);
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

    /// Fused-decode policy for this matrix, if it is a supported plain dense V4.1 shape.
    pub const fn fused_decode_policy(self) -> Option<FusedDecodePolicy> {
        match self {
            Self::WoA { .. } => None,
            Self::Dense { k, n, bits, side, f32 } => fused_decode_policy(k, n, bits, side, f32),
        }
    }

    /// Whether an owner with `rows` uses fused decode for this matrix's decode steps.
    pub const fn uses_fused_decode(self, rows: Rows) -> bool {
        uses_fused_decode(rows) && self.fused_decode_policy().is_some()
    }

    /// Stem of this matrix's fused-decode program (without the `dense_trellis_k6_` prefix).
    pub fn fused_decode_program(self) -> Option<String> {
        let Self::Dense { k, n, bits, side, f32 } = self else { return None };
        self.fused_decode_policy()?;
        let dtype = if f32 { "f32" } else { "bf16" };
        Some(format!("v41_mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}"))
    }

    /// Parse a fused-decode program stem (`v41_mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}`)
    /// back into the supported [`Matrix::Dense`] it belongs to, verifying round-trip identity
    /// against [`fused_decode_policy`].
    pub fn from_fused_decode_program(stem: &str) -> Option<Self> {
        let rest = stem.strip_prefix("v41_mul1_decode_k")?;
        let mut parts = rest.split('_');
        let bits = parts.next()?.parse::<usize>().ok()?;
        let side = parts.next()?.strip_prefix('s')?.parse::<usize>().ok()?;
        let k = parts.next()?.strip_prefix('i')?.parse::<usize>().ok()?;
        let n = parts.next()?.strip_prefix('o')?.parse::<usize>().ok()?;
        let f32 = match parts.next()? {
            "f32" => true,
            "bf16" => false,
            _ => return None,
        };
        if parts.next().is_some() {
            return None;
        }
        let matrix = Self::Dense { k, n, bits, side, f32 };
        (matrix.fused_decode_program().as_deref() == Some(stem)).then_some(matrix)
    }

    /// Dedicated non-aliased `counters` bytes fused decode needs for this matrix (`0` when fused decode is inactive).
    pub const fn fused_decode_counter_bytes(self, rows: Rows) -> usize {
        if !uses_fused_decode(rows) {
            return 0;
        }
        match (self, self.fused_decode_policy()) {
            (Self::Dense { n, .. }, Some(policy)) => policy.counter_bytes(n),
            _ => 0,
        }
    }

    /// Single-launch fused-decode plan at `rows` (`1..=FUSED_DECODE_ROWS`, i.e. `1..=128`), placing `x_rot` at
    /// offset `0` and `partial` at `x_rot.next_multiple_of(64 KiB)` inside the owner's 64 KiB-aligned shared scratch.
    pub fn fused_decode_launch(self, rows: usize, sms: usize) -> Option<Launch> {
        if !(1..=FUSED_DECODE_ROWS).contains(&rows) {
            return None;
        }
        let Self::Dense { k, n, .. } = self else { return None };
        let policy = self.fused_decode_policy()?;
        let x_rot = policy.x_rot_bytes(rows, k);
        let partial_off = x_rot.next_multiple_of(FUSED_DECODE_SCRATCH_ALIGN);
        let partial = policy.partial_bytes(rows, n);
        Some(launch(
            self.fused_decode_program()?,
            &[rows, 4 * sms],
            vec![("x_rot", 0, x_rot), ("partial", partial_off, partial)],
        ))
    }

    /// The launches of a prefill unit of `rows` rows, in order. Those of `wo_a` up to [`DECODE_ROWS`] also decode.
    pub fn launches(self, rows: usize, sms: usize) -> Vec<Launch> {
        match self {
            Self::WoA { bits } => wo_a_launches(bits, rows, sms),
            Self::Dense { k, n, bits, side, f32 } => dense_launches(k, n, bits, side, rows, sms, f32),
        }
    }
    /// The widest decode launch of an owner of `rows`.
    pub fn piece(self, rows: Rows) -> usize {
        rows.decode.min(if matches!(self, Self::WoA { .. }) { DECODE_ROWS } else { rows.programs.widest() })
    }
    /// Every V4.1-own launch of an owner of `rows`: its decode pieces, unless the exact programs run them, and its units.
    pub fn all_launches(self, rows: Rows, sms: usize) -> impl Iterator<Item = Launch> {
        let prefill_max = if matches!(self, Self::WoA { .. }) { rows.prefill.max(self.piece(rows)) } else { rows.prefill };
        let fused_max = if self.uses_fused_decode(rows) { self.piece(rows) } else { 0 };
        let prefill = (1..=prefill_max).flat_map(move |r| self.launches(r, sms));
        let fused = (1..=fused_max).flat_map(move |r| self.fused_decode_launch(r, sms));
        prefill.chain(fused)
    }

    /// Every V4.1-own program an owner of `rows` binds.
    pub fn programs(self, rows: Rows, sms: usize) -> BTreeSet<String> {
        self.all_launches(rows, sms).map(|launch| launch.program).collect()
    }

    /// Every V4.1-own program a package must carry for this matrix, whichever programs a server decodes with.
    pub fn package_programs(self, rows: Rows, sms: usize) -> BTreeSet<String> {
        let mut names = self.programs(rows, sms);
        if rows.decode > 0 {
            if let Some(program) = self.fused_decode_program() {
                names.insert(program);
            }
        }
        names
    }

    /// The exact programs' operands in the shared scratch: the rotated rows first, at offset 0. Their pointer table has to
    /// survive other launches and lies outside ([`fixed_bytes`]). `None` for `wo_a`, without decode steps, and where
    /// the fused programs decode.
    pub fn exact_scratch(self, rows: Rows) -> Result<Option<Vec<(&'static str, usize, usize)>>> {
        let Self::Dense { k, n, .. } = self else { return Ok(None) };
        if rows.decode == 0 || self.uses_fused_decode(rows) { return Ok(None); }
        let mut extents = ProjectionScratchLayout::new(k, n, self.piece(rows))?.extents;
        extents.remove("table");
        let mut at = 0;
        let mut place = |(name, bytes)| { let start = at; at += align(bytes); (name, start, bytes) };
        let rotated = extents.remove_entry("rotated").map(&mut place);
        Ok(Some(rotated.into_iter().chain(extents.into_iter().map(&mut place)).collect()))
    }

    /// Scratch that serves every step of an owner of `rows`.
    pub fn scratch_bytes(self, rows: Rows, sms: usize) -> Result<usize> {
        ensure!((1..=MAX_ROWS).contains(&rows.decode.max(rows.prefill)) && sms > 0, "{self:?}: scratch for {rows:?} on {sms} SMs");
        // Plans ask for the same few owners over and over. Key includes every parameter that alters
        // the launch list (`Matrix`, `Rows` including `DecodePrograms`, `sms`; extend with resolved
        // prefill precision if dense INT8 changes the launch list in later stages, `#3280`).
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

/// Int32 counters of one owner for `wo_a` and prefill programs. Zeroed once; every launch list leaves them zero.
pub fn counter_words(sms: usize) -> usize { DECODE_ROWS.max(sms) }
/// Where the exact programs' pointer table starts behind the prefill/`wo_a` counters.
pub fn table_offset(sms: usize) -> usize { align(counter_words(sms) * 4) }
/// Where fused decode's dedicated `zero_on_create`, non-aliased `counters` region starts behind the pointer table.
pub fn fused_decode_counters_offset(sms: usize) -> usize { align(table_offset(sms) + 8) }
/// Byte size of fused decode's dedicated `counters` region for `matrices` at `rows` (0 without fused decode).
pub fn fused_decode_counter_bytes(matrices: &[Matrix], rows: Rows) -> usize {
    matrices.iter().map(|matrix| matrix.fused_decode_counter_bytes(rows)).max().unwrap_or(0)
}
/// What an owner keeps outside its scratch: prefill/`wo_a` counters, the exact pointer table, and (where the fused
/// programs decode) their separate `zero_on_create`, non-aliased `counters` region.
pub fn fixed_bytes(matrices: &[Matrix], rows: Rows, sms: usize) -> usize {
    let fused = fused_decode_counter_bytes(matrices, rows);
    if fused == 0 {
        table_offset(sms) + 8
    } else {
        fused_decode_counters_offset(sms) + fused
    }
}

/// Device bytes of an owner's two allocations: its 64 KiB-aligned scratch and [`fixed_bytes`].
pub fn owner_bytes(matrices: &[Matrix], rows: Rows, sms: usize) -> Result<[usize; 2]> {
    Ok([
        cuteafd_core::aligned_device::aligned_64k_raw_bytes(scratch_bytes(matrices, rows, sms)?)?,
        fixed_bytes(matrices, rows, sms),
    ])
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
        out.push(launch("v41_wo_a_ingress_bf16", &[first, chunk, limit], vec![("rot", scratch[0].1, scratch[0].2)]));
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

    /// Programs, scalars and scratch of every launch at every row count: one digest, matching SparkInfer's Python rule
    /// (`_v41_routes.py`) verbatim (`#938` removed tile mode 2 from `_prefill_tiles`).
    #[test]
    fn the_port_launches_what_sparkinfer_does() {
        let (mut digest, mut lines) = (0xcbf2_9ce4_8422_2325u64, 0);
        for sms in [188, 170] {
            for rows in 1..=MAX_ROWS {
                let plain = DENSE.iter().filter(|_| rows > DECODE_ROWS).map(|&[k, n, bits, side]| dense(k, n, bits, side));
                for launch in std::iter::once(Matrix::WoA { bits: 5 }).chain(plain).flat_map(|matrix| matrix.launches(rows, sms)) {
                    let mut line = launch.program.clone();
                    for scalar in &launch.scalars { line += &format!(" {scalar}"); }
                    for (name, at, bytes) in &launch.scratch { line += &format!(" {name}@{at}+{bytes}"); }
                    line += &launch.slice.map_or(" None\n".into(), |slice| format!(" {slice}\n"));
                    for byte in line.bytes() { digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3); }
                    lines += 1;
                }
            }
        }
        assert_eq!((lines, digest), (1_789_386, 0xdaef_1957_0486_9b73));
    }

    /// What every launch tells the 16-bit prefill GEMM, whichever rule chose it.
    #[test]
    fn no_prefill_launch_asks_for_tiles_of_64_rows() {
        let mut seen = BTreeSet::new();
        let wo_a = [3, 4, 5].map(|bits| Matrix::WoA { bits });
        // Every block count V4.1 has and some it doesn't, so that a new narrow matrix can't bring the mode back.
        let plain = [1152, 1280, 2304, 5120, 8192, 15360].into_iter().flat_map(|k| [1, 2, 4, 8, 9, 10, 18, 32, 40, 256, 505, 1010]
            .map(|blocks| Matrix::Dense { k, n: blocks * 128, bits: 5, side: 1, f32: false }));
        for matrix in wo_a.into_iter().chain(DENSE.map(|[k, n, bits, side]| dense(k, n, bits, side))).chain(plain) {
            for (sms, rows) in [188, 170].into_iter().flat_map(|sms| (1..=MAX_ROWS).map(move |rows| (sms, rows))) {
                for launch in matrix.launches(rows, sms).iter().filter(|launch| launch.program.starts_with("v41_prefill_a16_")) {
                    assert!(matches!(launch.scalars[6], 0 | 1), "{matrix:?} at {rows} rows on {sms} SMs: {launch:?}");
                    seen.insert(launch.scalars[6]);
                }
            }
        }
        assert_eq!(seen, BTreeSet::from([0, 1]));
    }

    #[test]
    fn one_scratch_serves_every_matrix_of_an_owner() -> Result<()> {
        let query = [dense(5120, 1280, 5, 1), dense(1280, 32768, 5, 1)];
        let output = [Matrix::WoA { bits: 5 }, dense(8192, 5120, 5, 1)];
        for (rows, bytes) in [(64, 12582912), (128, 25165824), (2048, 66519040), (2752, 78659584), (4096, 78659584)] {
            assert_eq!(output[0].scratch_bytes(Rows::lane(rows, Step::Prefill), 188)?, bytes, "wo_a at {rows} rows");
            assert_eq!(output[0].scratch_bytes(Rows::lane(rows, Step::Decode), 188)?, bytes.min(25165824), "wo_a decoding {rows} rows");
        }
        for owner in [query, output] {
            for rows in [1, 64, 128, 129, 2048, 4096].into_iter().flat_map(|rows| [Rows::lane(rows, Step::Decode), Rows::lane(rows, Step::Prefill),
                Rows { prefill: rows, ..Rows::lane(64, Step::Decode) }]) {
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
        // Explicit Exact decode steps above 128 rows run in pieces, so they take no more than 128. Prefill owes exact nothing.
        let exact = align(128 * 1280 * 2) + align(20) + 128 * 2 * 32768 * 4 + 128 * 32768 * 4;
        for rows in [128, 129, 255, 256] {
            assert_eq!(query[1].scratch_bytes(Rows::of(rows, Step::Decode, DecodePrograms::Exact), 188)?, exact);
        }
        // Fused decode steps above 128 rows also run in bounded <=128-row pieces and stay capped at 128 rows of scratch.
        let fused_q_b = query[1].scratch_bytes(Rows::lane(128, Step::Decode), 188)?;
        for rows in [128, 129, 255, 256] {
            assert_eq!(query[1].scratch_bytes(Rows::lane(rows, Step::Decode), 188)?, fused_q_b);
        }
        assert!(fused_q_b < exact, "fused decode scratch ({fused_q_b}) must beat exact ({exact})");
        assert!(query[1].exact_scratch(Rows::lane(2048, Step::Prefill))?.is_none());
        assert!(query[1].scratch_bytes(Rows::lane(2048, Step::Prefill), 188)? < exact);
        // Zero fused-decode counters when decode == 0 (prefill-only), Explicit Exact, or wo_a-only.
        let exact_128 = Rows::of(128, Step::Decode, DecodePrograms::Exact);
        assert_eq!((fixed_bytes(&query, exact_128, 188), fixed_bytes(&query, exact_128, 170)), (776, 776));
        assert_eq!(fixed_bytes(&query, Rows::lane(2048, Step::Prefill), 188), 776);
        assert_eq!(fixed_bytes(&[Matrix::WoA { bits: 5 }], Rows::lane(128, Step::Decode), 188), 776);
        assert_eq!(fused_decode_counter_bytes(&query, exact_128), 0);
        // Across 1..=256 decode rows (including bounded-piece 129/255/256), fused-decode counters sit in their own
        // non-aliased region behind the pointer table.
        for decode_rows in [64, 128, 129, 255, 256] {
            assert_eq!(fused_decode_counter_bytes(&query, Rows::lane(decode_rows, Step::Decode)), 2560);
            assert_eq!(fixed_bytes(&query, Rows::lane(decode_rows, Step::Decode), 188), fused_decode_counters_offset(188) + 2560);
        }
        assert_eq!(fixed_bytes(&query, Rows { prefill: 2048, ..Rows::lane(128, Step::Decode) }, 188), fused_decode_counters_offset(188) + 2560);
        assert!(output[0].scratch_bytes(Rows::lane(4097, Step::Prefill), 188).is_err() && output[0].scratch_bytes(Rows::lane(0, Step::Decode), 188).is_err()
            && scratch_bytes(&[], Rows::lane(64, Step::Decode), 188).is_err());
        Ok(())
    }

    #[test]
    fn the_fused_decode_port_matches_sparkinfer_policy_and_scratch() -> Result<()> {
        // Every one of the 25 plain dense V4.1 shapes (3 K6, 8 K5, 7 K4, 7 K3) matches SparkInfer's
        // V41_MUL1_DECODE_POLICY and capacity-128 v41_mul1_decode_scratch_bytes, and reserves safe
        // x_rot bytes across all rows 1..=128.
        let mut all_shapes = vec![
            (5120, 129280, 6, 1, true), (5120, 64640, 6, 1, true), (1280, 4096, 6, 1, false),
            (5120, 1280, 5, 1, false), (5120, 512, 5, 1, false), (1280, 32768, 5, 1, false),
            (8192, 5120, 5, 1, false), (5120, 2304, 5, 1, false), (5120, 1152, 5, 1, false),
            (2304, 5120, 5, 1, false), (1152, 5120, 5, 2, false),
            (15360, 5120, 4, 1, false), (5120, 1280, 4, 1, false), (5120, 512, 4, 1, false),
            (1280, 32768, 4, 1, false), (8192, 5120, 4, 1, false), (5120, 2304, 4, 1, false),
            (2304, 5120, 4, 1, false),
            (15360, 5120, 3, 1, false), (5120, 1280, 3, 1, false), (5120, 512, 3, 1, false),
            (1280, 32768, 3, 1, false), (8192, 5120, 3, 1, false), (5120, 2304, 3, 1, false),
            (2304, 5120, 3, 1, false),
        ];
        all_shapes.sort();
        let (mut digest, mut lines) = (0xcbf2_9ce4_8422_2325u64, 0usize);
        let mut cap128_digest = 0xcbf2_9ce4_8422_2325u64;
        for &(k, n, bits, side, f32) in &all_shapes {
            let m = Matrix::Dense { k, n, bits, side, f32 };
            let policy = m.fused_decode_policy().expect("missing fused decode policy");
            for decode_rows in [1, 64, 65, 128, 129, 255, 256] {
                assert!(m.uses_fused_decode(Rows::lane(decode_rows, Step::Decode)));
                assert!(m.exact_scratch(Rows::lane(decode_rows, Step::Decode))?.is_none());
            }
            assert!(m.uses_fused_decode(Rows { prefill: 2048, ..Rows::lane(128, Step::Decode) }));
            assert!(!m.uses_fused_decode(Rows::lane(2048, Step::Prefill)));
            assert!(!m.uses_fused_decode(Rows::of(128, Step::Decode, DecodePrograms::Exact)));
            assert_eq!(m.fused_decode_counter_bytes(Rows::lane(2048, Step::Prefill)), 0);
            assert_eq!(m.fused_decode_counter_bytes(Rows::of(128, Step::Decode, DecodePrograms::Exact)), 0);
            let cnt = m.fused_decode_counter_bytes(Rows::lane(128, Step::Decode));
            assert_eq!(m.fused_decode_counter_bytes(Rows::lane(256, Step::Decode)), cnt);
            let name = m.fused_decode_program().expect("fused decode program stem");
            assert_eq!(Matrix::from_fused_decode_program(&name), Some(m), "round-trip parse {name}");
            assert!(!name.contains("_trellis_"), "must stay distinct from Kimi DecodeBuckets filter: {name}");
            assert!(format!("dense_trellis_k6_{name}").len() < 128);
            let x128 = policy.x_rot_bytes(FUSED_DECODE_ROWS, k);
            let p128 = policy.partial_bytes(FUSED_DECODE_ROWS, n);
            let cap128_line = format!(
                "{name} {} {} {} {} {} {x128} {p128} {cnt}\n",
                policy.splits, policy.k_granularity, policy.pre_rot_thresh, policy.par_red_thresh, policy.mma_mode,
            );
            for byte in cap128_line.bytes() {
                cap128_digest = (cap128_digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
            for rows in 1..=FUSED_DECODE_ROWS {
                let launch = m.fused_decode_launch(rows, 188).expect("fused decode launch");
                assert_eq!(launch.program, name);
                assert_eq!(launch.scalars, vec![rows as i32, 4 * 188]);
                assert_eq!(launch.scratch.len(), 2);
                let (x_name, x_off, x_bytes) = launch.scratch[0];
                let (p_name, p_off, p_bytes) = launch.scratch[1];
                assert_eq!((x_name, x_off, p_name), ("x_rot", 0, "partial"));
                assert_eq!(p_off % FUSED_DECODE_SCRATCH_ALIGN, 0, "partial must be 64 KiB aligned");
                assert!(x_off + x_bytes <= p_off, "x_rot and partial must not overlap");
                let line = format!(
                    "{name} {rows} {} {} {} {} {} {x_bytes} {p_bytes} {cnt}\n",
                    policy.splits, policy.k_granularity, policy.pre_rot_thresh, policy.par_red_thresh,
                    usize::from(policy.x_rot_bf16()),
                );
                for byte in line.bytes() {
                    digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                }
                lines += 1;
            }
            assert!(m.fused_decode_launch(0, 188).is_none());
            assert!(m.fused_decode_launch(FUSED_DECODE_ROWS + 1, 188).is_none());
            assert!(m.exact_scratch(Rows { prefill: 2048, ..Rows::lane(128, Step::Decode) })?.is_none());
            assert!(m.exact_scratch(Rows::of(128, Step::Decode, DecodePrograms::Exact))?.is_some());
        }
        assert_eq!(cap128_digest, 0x437f_885f_5b85_3e3d);
        assert_eq!((lines, digest), (3200, 0xf38c_371a_c1c0_befb));
        for bad in [
            "v41_wo_a_ingress_bf16",
            "v41_mul1_decode_k05_s1_i5120_o1280_bf16",
            "v41_mul1_decode_k5_s1_i5120_o1280_f32",
            "v41_mul1_decode_k5_s1_i5120_o1280_bf16_extra",
            "v41_mul1_decode_k7_s1_i5120_o1280_bf16",
        ] {
            assert_eq!(Matrix::from_fused_decode_program(bad), None, "must reject {bad}");
        }
        // At DECODE_ROWS=128:
        // - TP1 head (`splits=1`, bf16_f32) drops scratch from 398,459,136 B (380.00 MiB) to 1,310,976 B (1.25 MiB)
        //   (-397,148,160 B = -378.75 MiB), with 4 B counters;
        // - TP2 head (`splits=2`, f16_f16_k128) drops from 199,885,056 B (190.63 MiB) to 67,502,080 B (64.38 MiB)
        //   (-132,382,976 B = -126.25 MiB/rank, -252.50 MiB total across TP2), with 129,280 B counters.
        let head = Matrix::Dense { k: 5120, n: 129280, bits: 6, side: 1, f32: true };
        let head_tp2 = Matrix::Dense { k: 5120, n: 64640, bits: 6, side: 1, f32: true };
        assert_eq!(head.scratch_bytes(Rows::of(128, Step::Decode, DecodePrograms::Exact), 188)?, 398_459_136);
        assert_eq!(head.scratch_bytes(Rows::lane(128, Step::Decode), 188)?, 1_310_976);
        assert_eq!(head.fused_decode_counter_bytes(Rows::lane(128, Step::Decode)), 4);
        assert_eq!(head_tp2.scratch_bytes(Rows::of(128, Step::Decode, DecodePrograms::Exact), 188)?, 199_885_056);
        assert_eq!(head_tp2.scratch_bytes(Rows::lane(128, Step::Decode), 188)?, 67_502_080);
        assert_eq!(head_tp2.fused_decode_counter_bytes(Rows::lane(128, Step::Decode)), 129_280);
        // Output owner (wo_a + wo_b) at decode 128 fits inside wo_a's exact 24 MiB (zero +64 KiB pad!).
        let output = [Matrix::WoA { bits: 5 }, dense(8192, 5120, 5, 1)];
        assert_eq!(scratch_bytes(&output, Rows::lane(128, Step::Decode), 188)?, 24 << 20);
        assert_eq!(owner_bytes(&output, Rows::lane(128, Step::Decode), 188)?[0], 24 << 20);
        Ok(())
    }

    /// Owners wider or narrower than their server's decode steps decode with its programs: the drafter's chain and head, and
    /// the 64-row head of the first prefill slot. All server caps 1..=256 use fused decode in bounded <=128-row pieces,
    /// while explicit `Exact` stays distinct in `SEEN`.
    #[test]
    fn an_owner_decodes_with_the_programs_of_its_server() -> Result<()> {
        use DecodePrograms::{Exact, Fused};
        assert_eq!(
            [1, 8, 64, 65, 128, 129, 224, 255, 256].map(DecodePrograms::of_server),
            [Fused; 9],
        );
        let (head, chain, wo_a) = (Matrix::Dense { k: 5120, n: 129280, bits: 6, side: 1, f32: true }, dense(8192, 5120, 4, 1), Matrix::WoA { bits: 4 });
        for matrix in [head, chain] {
            for rows in [1, 64, 65, 128, 129, 224, 255, 256] {
                let (fused, exact) = (Rows::of(rows, Step::Decode, Fused), Rows::of(rows, Step::Decode, Exact));
                assert_eq!((matrix.piece(fused), matrix.piece(exact)), (rows.min(128), rows.min(128)));
                assert!(matrix.exact_scratch(fused)?.is_none() && matrix.exact_scratch(exact)?.is_some());
                assert_eq!(matrix.programs(fused, 188), BTreeSet::from([matrix.fused_decode_program().unwrap()]));
                assert!(matrix.programs(exact, 188).is_empty() && matrix.fused_decode_counter_bytes(exact) == 0);
                assert_eq!(matrix.scratch_bytes(fused, 188)?, matrix.scratch_bytes(Rows::of(rows.min(128), Step::Decode, Fused), 188)?);
                // `SEEN` cache must keep Fused and Exact scratch sizes distinct for identical (matrix, rows, sms).
                assert_ne!(matrix.scratch_bytes(fused, 188)?, matrix.scratch_bytes(exact, 188)?);
            }
        }
        // `wo_a` has one decode program for both, in pieces of up to 128 rows.
        for rows in [64, 128, 129, 224, 255, 256] {
            assert_eq!(wo_a.scratch_bytes(Rows::of(rows, Step::Decode, Fused), 188)?, wo_a.scratch_bytes(Rows::of(rows, Step::Decode, Exact), 188)?);
        }
        Ok(())
    }

    #[test]
    fn wide_decode_129_255_256_uses_bounded_128_row_fused_pieces_and_keeps_a8_guard() -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        let head = Matrix::Dense { k: 5120, n: 129280, bits: 6, side: 1, f32: true };
        let head_tp2 = Matrix::Dense { k: 5120, n: 64640, bits: 6, side: 1, f32: true };
        let shared_down_tp2 = Matrix::Dense { k: 1152, n: 5120, bits: 5, side: 2, f32: false };
        let wkv = dense(5120, 512, 5, 1);
        let mtp_main = dense(15360, 5120, 4, 1);
        for cap in [129usize, 255, 256] {
            let rows = Rows::lane(cap, Step::Decode);
            assert_eq!(DecodePrograms::of_server(cap), DecodePrograms::Fused);
            for m in [head, head_tp2, shared_down_tp2, wkv, mtp_main] {
                assert_eq!(m.piece(rows), FUSED_DECODE_ROWS);
                assert!(m.uses_fused_decode(rows));
                assert!(m.exact_scratch(rows)?.is_none());
                assert_eq!(m.scratch_bytes(rows, 188)?, m.scratch_bytes(Rows::lane(128, Step::Decode), 188)?);
                assert_eq!(m.fused_decode_counter_bytes(rows), m.fused_decode_counter_bytes(Rows::lane(128, Step::Decode)));
                assert_eq!(m.programs(rows, 188), BTreeSet::from([m.fused_decode_program().unwrap()]));
                assert_eq!(owner_bytes(&[m], rows, 188)?, owner_bytes(&[m], Rows::lane(128, Step::Decode), 188)?);
            }
            // Wide-lane routed A8 guard (`fitq_prefill.rs:49-57`) stays strictly enforced above 128 rows.
            assert_eq!(Request::Auto.for_decode_rows(cap as u32)?, Request::Exact);
            assert_eq!(Request::Exact.for_decode_rows(cap as u32)?, Request::Exact);
            assert!(Request::Int8.for_decode_rows(cap as u32).is_err());
        }
        // Up to 128 decode rows, routed A8 requests pass through unchanged.
        for cap in [64u32, 128] {
            for req in [Request::Auto, Request::Int8, Request::Exact] {
                assert_eq!(req.for_decode_rows(cap)?, req);
            }
        }
        Ok(())
    }

    #[test]
    fn x_rot_bytes_reserves_full_rows_whenever_pre_rot_thresh_below_cap() {
        // Every V4.1 shape now has pre_rot_thresh < 128 (including wkv with pre_rot_thresh=64),
        // reserving rows * k * 2 across 1..=128 (at cap 128, wkv x_rot rises from 2 B to 1.25 MiB).
        for (k, n, bits, side, f32, expected_prt) in [
            (5120, 1280, 5, 1, false, 16),   // wq_a K5
            (5120, 512, 5, 1, false, 64),    // wkv K5 (pre_rot_thresh=64 < cap=128)
            (5120, 512, 4, 1, false, 64),    // wkv K4
            (5120, 512, 3, 1, false, 64),    // wkv K3
            (1280, 4096, 6, 1, false, 32),   // indexer_q_b K6
            (1152, 5120, 5, 2, false, 32),   // shared_down_tp2 K5
            (5120, 2304, 5, 1, false, 8),    // shared_gate_up K5
            (5120, 129280, 6, 1, true, 2),   // head K6
            (5120, 64640, 6, 1, true, 0),    // head_tp2 K6
        ] {
            let m = Matrix::Dense { k, n, bits, side, f32 };
            let policy = m.fused_decode_policy().expect("fused decode policy");
            assert_eq!(policy.pre_rot_thresh, expected_prt);
            assert!(policy.pre_rot_thresh < FUSED_DECODE_ROWS);
            for rows in [8, 12, 16, 64, 65, 128] {
                assert_eq!(policy.x_rot_bytes(rows, k), rows * k * 2, "{m:?} rows={rows}");
                let launch = m.fused_decode_launch(rows, 188).expect("launch");
                let (_, x_off, x_bytes) = launch.scratch[0];
                let (_, p_off, _) = launch.scratch[1];
                assert_eq!((x_off, x_bytes), (0, rows * k * 2));
                assert!(p_off >= rows * k * 2 && p_off % FUSED_DECODE_SCRATCH_ALIGN == 0);
            }
        }
        // Only a policy with pre_rot_thresh >= FUSED_DECODE_ROWS (128) uses the 2 B dummy x_rot buffer.
        let no_prerot = FusedDecodePolicy { splits: 40, k_granularity: 128, pre_rot_thresh: FUSED_DECODE_ROWS, par_red_thresh: 2, mma_mode: "f16_f16_k128" };
        assert_eq!(no_prerot.x_rot_bytes(128, 5120), 2);
        // counter_bytes mirrors v41_mul1_decode.py max_ms=2 whenever cap > 64 and par_red_thresh >= 65.
        let wide_par_red = FusedDecodePolicy { splits: 2, k_granularity: 128, pre_rot_thresh: 0, par_red_thresh: 65, mma_mode: "f16_f16_k128" };
        assert_eq!(wide_par_red.counter_bytes(512), (512 / 128) * 2 * FUSED_DECODE_COUNTER_STRIDE_BYTES);
    }

    #[test]
    fn a_matrix_names_its_programs_and_refuses_another_code() -> Result<()> {
        let names = |matrix: Matrix, rows| matrix.programs(rows, 188).into_iter().collect::<Vec<_>>();
        assert_eq!(names(dense(5120, 1280, 5, 1), Rows::lane(64, Step::Decode)), ["v41_mul1_decode_k5_s1_i5120_o1280_bf16"]);
        assert_eq!(names(dense(5120, 1280, 5, 1), Rows::lane(128, Step::Decode)), ["v41_mul1_decode_k5_s1_i5120_o1280_bf16"]);
        assert_eq!(names(dense(5120, 1280, 5, 1), Rows::lane(256, Step::Decode)), ["v41_mul1_decode_k5_s1_i5120_o1280_bf16"]);
        assert!(names(dense(5120, 1280, 5, 1), Rows::of(256, Step::Decode, DecodePrograms::Exact)).is_empty());
        assert_eq!(names(dense(5120, 64640, 6, 1), Rows::lane(64, Step::Prefill)), ["v41_h128_ingress_bf16", "v41_prefill_a16_k6_s1_f32"]);
        assert_eq!(
            dense(5120, 64640, 6, 1).package_programs(Rows { prefill: 64, ..Rows::lane(256, Step::Decode) }, 188).into_iter().collect::<Vec<_>>(),
            ["v41_h128_ingress_bf16", "v41_mul1_decode_k6_s1_i5120_o64640_f32", "v41_prefill_a16_k6_s1_f32"],
        );
        assert_eq!(names(Matrix::WoA { bits: 3 }, Rows::lane(256, Step::Decode)), ["v41_wo_a_decode_k3_s8"]);
        assert_eq!(names(Matrix::WoA { bits: 5 }, Rows::lane(4096, Step::Prefill)), ["v41_mul1_unpack_k5_s1", "v41_prefill_a16_k5_wo_a",
            "v41_prefill_unpacked_bf16", "v41_wo_a_decode_k5_s8", "v41_wo_a_ingress_bf16", "v41_wo_a_staged_ingress"]);
        let matrix = |stem, shape, codebook, rotation| Matrix::new(stem, shape, TrellisSide::Output, 5, codebook, rotation);
        assert_eq!(matrix("layers.0.attn.wo_a.slice.3", SLICE, Exl3Codebook::Mul1, 128)?, Matrix::WoA { bits: 5 });
        for bad in [matrix("layers.0.attn.wq_a", [1280, 5120], Exl3Codebook::Mcg, 128),
            matrix("layers.0.attn.wq_a", [1280, 5120], Exl3Codebook::Mul1, 4096),
            matrix("layers.0.attn.wo_a.slice.3", [4096, 1024], Exl3Codebook::Mul1, 128)] { assert!(bad.is_err()); }
        Ok(())
    }
}
