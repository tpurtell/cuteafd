//! The matrices of GLM-5.4's launch list, for the shared code that runs them in the form the package stores them.
use super::{owners::Owner, schedule::{Matrix, Op, Schedule}, weights::{matrix, matrix_shape, Weights}};
use crate::shared::{dense_trellis::projections::{self as shared, Plan}, memory::{device::Device, Tag}};
use anyhow::Result;
use cuteafd_ffi::programs::Programs;
use cuteafd_loader_glm54::families::glm54::{dense::{DenseCard, DensePrecision}, GlmLoopConfig};
use std::{collections::BTreeSet, ops::Deref};

pub use shared::Live;

pub struct Projections<'a>(shared::Projections<'a, Matrix>);

impl<'a> Deref for Projections<'a> {
    type Target = shared::Projections<'a, Matrix>;

    fn deref(&self) -> &Self::Target { &self.0 }
}

impl<'a> Projections<'a> {
    /// `rows` is the larger of the decode rows and a prefill unit, `buckets` the rows that decode steps run with. The programs are
    /// loaded on `device`.
    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, cfg: &GlmLoopConfig, schedule: &Schedule, weights: &Weights<'a>,
        gpus: usize, card: &DenseCard, precision: DensePrecision, rows: usize, buckets: &[usize]) -> Result<Self> {
        let used: Vec<_> = schedule.ops.iter().flat_map(|op| match *op {
            Op::Project { layer, matrix, .. } | Op::ProjectHalf { layer, matrix, .. } => vec![(layer, matrix)],
            Op::ProjectPair { layer, matrices, .. } => matrices.map(|matrix| (layer, matrix)).into(),
            _ => Vec::new(),
        }).collect();
        // INT8 decode of `gate` and `up` in one launch.
        let stacks = schedule.ops.iter().filter_map(|op| {
            let Op::ProjectPair { layer, matrices: [Matrix::Gate, Matrix::Up], .. } = *op else { return None };
            Some(((layer, Matrix::Gate), card.stacks.get(matrix(cfg, layer, Matrix::Gate).trim_end_matches(".weight"))?.clone()))
        }).collect();
        // TP2 input-split BF16 matrices (`down_proj`, `o_proj`): union builds export their `_live`
        // twins, while standalone `glm54` builds ship the exact-row ordered-K16 base program.
        let optional_bf16_live: BTreeSet<(usize, usize)> = if gpus == 2 {
            used.iter()
                .filter(|(_, m)| matches!(m, Matrix::Down | Matrix::O))
                .map(|&(layer, m)| {
                    let [k, n] = matrix_shape(cfg, layer, m, gpus);
                    (k, n)
                })
                .collect()
        } else {
            BTreeSet::new()
        };
        Ok(Self(shared::Projections::load(device, programs, weights, Plan {
            family: "GLM-5.4", stacked: "gate and up", scratch_tag: Tag::workspace("glm54/dense"), joined_tag: Tag::workspace("glm54/joined"),
            matrices: used.into_iter().map(|(layer, matrix)| ((layer, matrix), matrix_shape(cfg, layer, matrix, gpus))).collect(), stacks,
            scratch: card.scratch.as_ref(), fp8_scratch: 0, plain8_rot64_scratch: card.plain8_rot64_scratch, joined_bytes: card.joined_bytes, prefill: precision.prefill, decode: precision.decode, gpus, rows, buckets,
            optional_bf16_live,
        })?))
    }

    /// What it has allocated on GPU `gpu`.
    pub fn owners(&self, gpu: usize) -> Vec<Owner> {
        self.allocated().map(|(part, buffer)| Owner::device(format!("glm54.dense.{gpu}.{part}"), buffer)).collect()
    }

    /// Fills what the launches keep between their steps. Nothing of it outlives a matrix but the address of the rotated rows,
    /// which is written once, when the scratch is made.
    #[cfg(test)]
    pub(super) fn poison(&self, device: Device<'_>, value: u8) -> Result<()> {
        self.scratch_parts().into_iter().filter(|(name, _)| *name != "table").map(|(_, buffer)| buffer).chain(self.joined())
            .try_for_each(|buffer| super::engine::poison(device, buffer, value))
    }
}
