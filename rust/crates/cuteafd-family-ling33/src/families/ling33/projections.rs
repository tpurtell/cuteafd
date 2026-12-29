//! The matrices of Ling-3.3's launch list, for the shared code that runs them in the form the package stores them.
use super::{layers::{Matrix, Op, Schedule}, owners::Owner, weights::{matrix, Weights}};
use crate::shared::{dense_trellis::projections::{self as shared, Plan}, memory::{device::Device, Tag}};
use anyhow::Result;
use cuteafd_ffi::programs::Programs;
use cuteafd_loader_ling33::families::ling33::{dense::{DenseCard, DensePrecision}, Ling33Attention, Ling33Config};
use cuteafd_ffi::dense_trellis::A8StackKey;
use std::{collections::{BTreeMap, BTreeSet}, ops::Deref};

pub use shared::Live;

/// Inputs and outputs of a matrix on one of `gpus` GPUs. A KDA layer's heads and an MLP's inner width are shared out
/// between two; an MLA layer is whole on its own.
pub fn matrix_shape(cfg: &Ling33Config, layer: usize, matrix: Matrix, gpus: usize) -> [usize; 2] {
    let kda = cfg.kda_width() / gpus;
    let inner = if cfg.is_moe(layer) { cfg.shared_intermediate } else { cfg.dense_intermediate } / gpus;
    let mla = cfg.attention[layer] == Ling33Attention::SparseMla;
    match matrix {
        Matrix::Q | Matrix::K | Matrix::V | Matrix::Decay | Matrix::OutGate => [cfg.hidden, kda],
        Matrix::Beta => [cfg.hidden, cfg.heads / gpus],
        Matrix::QA => [cfg.hidden, cfg.q_lora_rank],
        Matrix::KvA => [cfg.hidden, cfg.kv_lora_rank + cfg.qk_rope_dim],
        Matrix::QB => [cfg.q_lora_rank, cfg.heads * (cfg.qk_nope_dim + cfg.qk_rope_dim)],
        Matrix::HeadGate => [cfg.hidden, cfg.heads],
        Matrix::O if mla => [cfg.heads * cfg.v_head_dim, cfg.hidden],
        Matrix::O => [kda, cfg.hidden],
        Matrix::Gate | Matrix::Up => [cfg.hidden, inner],
        Matrix::Down => [inner, cfg.hidden],
    }
}

fn own(schedule: &Schedule, gpu: usize) -> impl Iterator<Item = &Op> {
    schedule.ops.iter().enumerate().filter(move |&(at, _)| schedule.runs_on(at, gpu)).map(|(_, op)| op)
}

/// Every matrix that GPU `gpu` projects, by layer.
pub fn used(schedule: &Schedule, gpu: usize) -> Vec<(usize, Matrix)> {
    own(schedule, gpu).flat_map(|op| match *op {
        Op::Project { layer, matrix, .. } | Op::ProjectHalf { layer, matrix, .. } => vec![(layer, matrix)],
        Op::ProjectStack { layer, ref matrices, .. } => matrices.iter().map(|&matrix| (layer, matrix)).collect(),
        _ => Vec::new(),
    }).collect()
}

/// INT8 decode of Q+K or gate+up in one launch. The plan keys each pair by its first matrix.
pub fn stacks(cfg: &Ling33Config, schedule: &Schedule, gpu: usize, card: &DenseCard) -> BTreeMap<(usize, Matrix), A8StackKey> {
    own(schedule, gpu).filter_map(|op| {
        let Op::ProjectStack { layer, matrices, .. } = op else { return None };
        Some(((*layer, matrices[0]), card.stacks.get(matrix(cfg, *layer, matrices[0]).trim_end_matches(".weight"))?.clone()))
    }).collect()
}

pub struct Projections<'a>(shared::Projections<'a, Matrix>);

impl<'a> Deref for Projections<'a> {
    type Target = shared::Projections<'a, Matrix>;

    fn deref(&self) -> &Self::Target { &self.0 }
}

impl<'a> Projections<'a> {
    /// `rows` is the larger of the decode rows and a prefill unit, `buckets` the rows that decode steps run with. The programs are
    /// loaded on `device`, which is GPU `gpu` of `gpus`: it has the weights of its own launches only.
    #[allow(clippy::too_many_arguments)]
    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, cfg: &Ling33Config, schedule: &Schedule, weights: &Weights<'a>,
        [gpu, gpus]: [usize; 2], card: &DenseCard, precision: DensePrecision, rows: usize, buckets: &[usize]) -> Result<Self> {
        let stacks = stacks(cfg, schedule, gpu, card);
        Ok(Self(shared::Projections::load(device, programs, weights, Plan {
            family: "Ling-3.3", stacked: "stacked matrices", scratch_tag: Tag::workspace("ling33/dense"), joined_tag: Tag::workspace("ling33/joined"),
            matrices: used(schedule, gpu).into_iter().map(|(layer, matrix)| ((layer, matrix), matrix_shape(cfg, layer, matrix, gpus))).collect(), stacks,
            scratch: card.scratch.as_ref(), fp8_scratch: card.fp8_scratch, plain8_rot64_scratch: card.plain8_rot64_scratch, joined_bytes: card.joined_bytes, prefill: precision.prefill, decode: precision.decode, gpus, rows, buckets,
            optional_bf16_live: BTreeSet::new(),
        })?))
    }

    /// What it has allocated on GPU `gpu`.
    pub fn owners(&self, gpu: usize) -> Vec<Owner> {
        self.allocated().map(|(part, buffer)| Owner::device(format!("ling33.dense.{gpu}.{part}"), buffer)).collect()
    }
}
