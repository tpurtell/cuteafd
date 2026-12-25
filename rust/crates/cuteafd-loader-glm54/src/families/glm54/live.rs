//! Expert inputs and their host reference for the tests on cards and Sparks. A package written by
//! [`super::testing::write_live`] has real codes in [`EXPERTS`] of some layers, and zeros in every other expert.
use super::{catalog::Operand, routed::GEOMETRY};
use anyhow::{ensure, Result};
use cuteafd_loader_io::formats::fitq2::fixture::linear_outputs;
use std::path::Path;

const HIDDEN: usize = GEOMETRY.hidden as usize;
const TOPK: usize = GEOMETRY.topk as usize;
/// FP8 values, then one scale per 32 of them.
const PITCH: usize = HIDDEN + HIDDEN / 32;

/// The experts with weights: both codes, both ends of the range and both sides of its middle.
pub const EXPERTS: [usize; 8] = [0, 1, 37, 90, 127, 128, 200, 255];
/// Experts the rows are routed to as well. They hold zeros, so a wrong expert index shows.
const EMPTY: [usize; 8] = [2, 3, 50, 91, 126, 129, 201, 254];

/// The code of an expert's matrices, two per layer. The host can decode both; class H serves them.
pub fn code(expert: usize) -> &'static str {
    if expert % 2 == 0 { "fq4" } else { "fq4p5" }
}

/// The one code of the package for one card and two Sparks, which class M serves. The host has no reader for it.
pub fn three_bits(_: usize) -> &'static str { "fq3" }

/// The same matrices as [`three_bits`] in every expert with weights. The others make it a package of class H.
pub fn three_bits_in_class_h(expert: usize) -> &'static str {
    if EXPERTS.contains(&expert) { "fq3" } else { "fq4" }
}

/// The largest error of a row, relative to its length, that INT8 activations may cause. Measured with SparkInfer
/// 12dfcc9d on one RTX card and on 2 and 4 Sparks: at most 0.0123, and at least 0.72 with any [`Mistake`].
pub const LIMIT: f64 = 0.05;

/// What a compressed decode reply of the Sparks may add to the sum of the BF16 replies, as [`error`] measures it. Measured
/// with SparkInfer f2bd84d1 on 2 and 4 Sparks: `fp8` adds at most 0.0274, and a reader's mistake at least 0.45; `nvfp4`
/// adds at most 0.146, and a mistake at least 0.28. A third of the 0.146 comes from values above 2688, where the scale of
/// `nvfp4` ends.
pub const FP8_REPLY_LIMIT: f64 = 0.05;
pub const NVFP4_REPLY_LIMIT: f64 = 0.2;

/// Seeds of the input signs a layer's matrices of `k` inputs share, and of one matrix.
pub(super) fn sign_seed(layer: usize, k: usize) -> u32 { (2 * layer + usize::from(k == HIDDEN)) as u32 }

pub(super) fn seed(layer: usize, expert: usize, operand: Operand) -> u32 {
    let matrix = match operand { Operand::Gate => 0, Operand::Up => 1, Operand::Down => 2, _ => unreachable!("{operand:?} of an expert") };
    // The matrix's output signs take the next seed.
    (1000 + 2 * (3 * (256 * layer + expert) + matrix)) as u32
}

/// Rows in the coordinator's wire format, their values, and their routes.
#[derive(Clone)]
pub struct Rows { pub wire: Vec<u8>, pub values: Vec<f32>, pub ids: Vec<u32>, pub weights: Vec<f32> }

impl Rows {
    /// `rows` rows that `set` tells from other sets. Every row goes to 8 of the 16 experts above.
    pub fn new(rows: usize, set: usize) -> Self {
        let mut out = Self { wire: vec![0; rows * PITCH], values: vec![0.0; rows * HIDDEN], ids: Vec::new(), weights: Vec::new() };
        for (row, (wire, values)) in out.wire.chunks_exact_mut(PITCH).zip(out.values.chunks_exact_mut(HIDDEN)).enumerate() {
            let (codes, scales) = wire.split_at_mut(HIDDEN);
            let mut state = (0x9e37_79b9_7f4a_7c15u64.wrapping_mul((row + 4096 * set + 1) as u64)) | 1;
            for (group, scale) in scales.iter_mut().enumerate() { *scale = 124 + ((row + group + set) % 3) as u8; }
            for (column, (code, value)) in codes.iter_mut().zip(values).enumerate() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // E4M3 with exponents of 1/8 to 1.
                let (sign, exponent, mantissa) = ((state >> 63) as u8, 4 + (state >> 40) as u8 % 4, (state >> 50) as u8 % 8);
                *code = sign << 7 | exponent << 3 | mantissa;
                let scale = i32::from(scales[column / 32]) - 127;
                *value = (1.0 + f32::from(mantissa) / 8.0) * 2f32.powi(i32::from(exponent) - 7 + scale) * if sign == 1 { -1.0 } else { 1.0 };
            }
            for slot in 0..TOPK {
                let candidate = (row * 5 + slot * 3 + set) % 16;
                let expert = if candidate % 2 == 0 { EXPERTS[candidate / 2] } else { EMPTY[candidate / 2] };
                out.ids.push(expert as u32);
                out.weights.push((1 + (row + slot * 3) % 8) as f32 / 36.0);
            }
        }
        out
    }

    /// Rows whose sums are zero or tiny, down to the smallest BF16 values: weights of zero, or far below what a model has.
    pub fn faint() -> Self {
        let mut out = Self::new(16, 0);
        for (weights, power) in out.weights.chunks_exact_mut(TOPK).zip([None, Some(118), Some(122), Some(126), Some(130), Some(132), Some(134), Some(138)].into_iter().cycle()) {
            for weight in weights { *weight = power.map_or(0.0, |power| (f64::from(*weight) * 2f64.powi(-power)) as f32); }
        }
        out
    }

    pub fn count(&self) -> usize { self.values.len() / HIDDEN }

    /// The rows of `range` alone.
    pub fn part(&self, range: std::ops::Range<usize>) -> Self {
        fn cut<T: Clone>(values: &[T], width: usize, range: &std::ops::Range<usize>) -> Vec<T> { values[range.start * width..range.end * width].to_vec() }
        Self { wire: cut(&self.wire, PITCH, &range), values: cut(&self.values, HIDDEN, &range), ids: cut(&self.ids, TOPK, &range),
            weights: cut(&self.weights, TOPK, &range) }
    }

    /// These rows again and again until there are `rows`.
    pub fn repeated(&self, rows: usize) -> Self {
        fn repeat<T: Clone>(values: &[T], width: usize, rows: usize) -> Vec<T> { values.iter().cycle().take(rows * width).cloned().collect() }
        Self { wire: repeat(&self.wire, PITCH, rows), values: repeat(&self.values, HIDDEN, rows),
            ids: repeat(&self.ids, TOPK, rows), weights: repeat(&self.weights, TOPK, rows) }
    }
}

/// What a loader or a dispatch can get wrong without an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistake {
    /// The weights of the layer that runs before this one.
    OtherLayer,
    GateForUp,
    /// The routes' weights belong to the next slot.
    ShiftedWeights,
    /// The second half of the 2048 columns is missing, as when one card's part is not added.
    HalfTheColumns,
    /// The first half is added twice, as when both cards hold it.
    FirstHalfTwice,
}

impl Mistake {
    pub const ALL: [Self; 5] = [Self::OtherLayer, Self::GateForUp, Self::ShiftedWeights, Self::HalfTheColumns, Self::FirstHalfTwice];
}

/// The routed sums `[rows, 6144]` of `layer` in FP32, from the matrices the package's codes stand for and no program
/// of a card. `dir` is an empty folder.
pub fn reference(dir: &Path, layer: usize, rows: &Rows, mistake: Option<Mistake>) -> Result<Vec<f32>> {
    let width = GEOMETRY.intermediate as usize;
    let layer = if mistake == Some(Mistake::OtherLayer) { layer - 1 } else { layer };
    let mut out = vec![0f32; rows.values.len()];
    for expert in EXPERTS {
        let routes: Vec<(usize, f32)> = rows.ids.iter().enumerate().filter(|(_, &id)| id as usize == expert).map(|(at, _)| {
            let (row, slot) = (at / TOPK, at % TOPK);
            let slot = if mistake == Some(Mistake::ShiftedWeights) { (slot + 1) % TOPK } else { slot };
            (row, rows.weights[row * TOPK + slot])
        }).collect();
        if routes.is_empty() { continue; }
        let x: Vec<f32> = routes.iter().flat_map(|&(row, _)| rows.values[row * HIDDEN..][..HIDDEN].iter().copied()).collect();
        let run = |operand, shape: [usize; 2], x: &[f32]| -> Result<Vec<f32>> {
            let folder = dir.join(format!("{layer}-{expert}-{operand:?}"));
            std::fs::create_dir(&folder)?;
            let out = linear_outputs(&folder, code(expert), shape, [sign_seed(layer, shape[1]), seed(layer, expert, operand)], x)?;
            std::fs::remove_dir_all(&folder)?;
            Ok(out)
        };
        let (mut gate, mut up) = (run(Operand::Gate, [width, HIDDEN], &x)?, run(Operand::Up, [width, HIDDEN], &x)?);
        if mistake == Some(Mistake::GateForUp) { std::mem::swap(&mut gate, &mut up); }
        let mut hidden: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
        for row in hidden.chunks_exact_mut(width) {
            match mistake {
                Some(Mistake::HalfTheColumns) => row[width / 2..].fill(0.0),
                Some(Mistake::FirstHalfTwice) => { row[width / 2..].fill(0.0); for v in &mut row[..width / 2] { *v *= 2.0; } }
                _ => {}
            }
        }
        for (down, &(row, weight)) in run(Operand::Down, [HIDDEN, width], &hidden)?.chunks_exact(HIDDEN).zip(&routes) {
            for (out, v) in out[row * HIDDEN..][..HIDDEN].iter_mut().zip(down) { *out += weight * v; }
        }
    }
    ensure!(out.iter().all(|v| v.is_finite()), "the reference isn't finite");
    Ok(out)
}

/// The largest distance of a row from its reference, relative to the reference's length. The rows of `got` repeat those
/// of `want`.
pub fn error(got: &[f32], want: &[f32]) -> f64 {
    let square = |values: &mut dyn Iterator<Item = f64>| values.map(|v| v * v).sum::<f64>();
    got.chunks_exact(HIDDEN).zip(want.chunks_exact(HIDDEN).cycle()).map(|(got, want)| {
        let distance = square(&mut got.iter().zip(want).map(|(&g, &w)| f64::from(g) - f64::from(w)));
        // NaN must not pass a comparison with the limit.
        let error = (distance / square(&mut want.iter().map(|&w| f64::from(w)))).sqrt();
        if error.is_nan() { f64::INFINITY } else { error }
    }).fold(0.0, f64::max)
}

/// Refuse rows further from the reference than INT8 activations explain. Returns the largest error.
pub fn check(what: &str, got: &[f32], want: &[f32]) -> Result<f64> {
    let error = error(got, want);
    ensure!(error <= LIMIT, "{what}: a row is {error:.3} of its length away from the reference, more than {LIMIT}");
    Ok(error)
}
