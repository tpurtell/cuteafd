//! Exact-row dense INT8 decode shared by the target and the independent NextN lane.
pub(crate) use crate::shared::dense_trellis::a8_pairs::{Stacks, launch};
use crate::shared::dense_trellis::{CoreWeights, Projection, codebook};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{dense_trellis::FITQ_A8_DECODE_MAX_ROWS as STRIPE, programs::Programs};
use cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::stack_key;
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use std::collections::BTreeMap;

pub(crate) fn bind<'a>(
    projection: &mut Projection<'a>,
    programs: &'a Programs<'a>,
    rows: usize,
) -> Result<()> {
    projection
        .bind_a8_decode(programs)
        .context("GLM Flash needs INT8 decode programs, set EXL3_DECODE=exact")?;
    ensure!(
        projection
            .program
            .a8_decode_max_rows()
            .is_some_and(|n| n >= rows.min(STRIPE)),
        "GLM Flash INT8 input program does not cover a decode stripe"
    );
    Ok(())
}

/// Bind the pair of `weights` in `stacks`, unless their codes differ.
pub(crate) fn bind_group<'a>(
    stacks: &mut Stacks<'a>,
    programs: &'a Programs<'a>,
    rows: usize,
    weights: &[&CoreWeights<'_>],
    classes: &BTreeMap<usize, usize>,
) -> Result<()> {
    let matrices = weights
        .iter()
        .map(|w| {
            (
                w.shape,
                w.width(),
                codebook(w),
                classes
                    .get(&(w.suh.buffer.ptr as usize))
                    .filter(|_| w.side == TrellisSide::Output),
            )
        })
        .collect::<Vec<_>>();
    let Some(key) = stack_key(&matrices)? else {
        return Ok(());
    };
    stacks.bind_pair(programs, rows, key, [weights[0], weights[1]])
}
