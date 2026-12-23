//! Exact-row dense INT8 decode shared by the target and the independent NextN lane.
use crate::shared::{
    dense_trellis::{CoreWeights, Projection, ProjectionScratch, codebook},
    prefix::view,
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    dense_trellis::{A8Stack, A8StackBuffers, A8StackKey, FITQ_A8_DECODE_MAX_ROWS as STRIPE},
    programs::Programs,
};
use cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::{cover_stack, stack_key};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use std::{collections::BTreeMap, ffi::c_void};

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

/// Distinct layers share programs by geometry. An ordered list of resident
/// payloads identifies a bound group without reading signs during decode.
#[derive(Default)]
pub(crate) struct Stacks<'a> {
    programs: BTreeMap<A8StackKey, A8Stack<'a>>,
    groups: BTreeMap<Vec<usize>, A8StackKey>,
}

impl<'a> Stacks<'a> {
    pub(crate) fn bind_group(
        &mut self,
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
        let payloads = weights
            .iter()
            .map(|w| w.payload.buffer.ptr as usize)
            .collect();
        self.groups.insert(payloads, key.clone());
        if let std::collections::btree_map::Entry::Vacant(entry) = self.programs.entry(key.clone())
        {
            entry.insert(A8Stack::load(programs, key, rows.min(STRIPE))?);
        }
        Ok(())
    }

    pub(crate) fn cover(&self, layout: &mut ProjectionScratchLayout) -> Result<()> {
        for (key, stack) in &self.programs {
            cover_stack(layout, key, stack.scratch_bytes())?;
        }
        Ok(())
    }

    pub(crate) fn get(&self, group: &[(&CoreWeights<'_>, Buffer)]) -> Option<&A8Stack<'a>> {
        let mut payloads = [0; 3];
        let ordered = payloads.get_mut(..group.len())?;
        for (slot, (weight, _)) in ordered.iter_mut().zip(group) {
            *slot = weight.payload.buffer.ptr as usize;
        }
        self.programs.get(self.groups.get(&*ordered)?)
    }
}

pub(crate) fn launch(
    stack: &A8Stack<'_>,
    matrices: &[(&CoreWeights<'_>, Buffer)],
    rows: usize,
    input: Buffer,
    scratch: &ProjectionScratch<'_>,
    stream: *mut c_void,
) -> Result<()> {
    let key = stack.key();
    let pitch = key.output() * 2;
    let input_pitch = key.input() * 2;
    ensure!(
        (1..=2 * STRIPE).contains(&rows)
            && rows <= scratch.rows
            && input.bytes >= rows * input_pitch
            && matrices.len() == key.widths().len(),
        "GLM Flash INT8 stack row or input extent"
    );
    let joined = view(scratch.buffers["rotated"], 0, rows * pitch)?;
    let mut payloads = [Buffer::default(); 3];
    let mut svhs = [Buffer::default(); 3];
    ensure!(
        matrices.len() <= payloads.len(),
        "unexpected GLM Flash stack"
    );
    for (i, (&(w, dst), &width)) in matrices.iter().zip(key.widths()).enumerate() {
        ensure!(
            w.shape == [width, key.input()]
                && codebook(w) == key.codebook()
                && dst.device_id == input.device_id
                && dst.bytes >= rows * width * 2
                && !dst.ptr.is_null(),
            "GLM Flash INT8 stack matrix or output extent"
        );
        payloads[i] = w.payload.buffer;
        svhs[i] = w.svh.buffer;
    }
    let first = matrices[0].0;
    for start in (0..rows).step_by(STRIPE) {
        let count = (rows - start).min(STRIPE);
        stack.launch(
            count,
            A8StackBuffers {
                input: view(input, start * input_pitch, count * input_pitch)?,
                suh: first.suh.buffer,
                payloads: &payloads[..matrices.len()],
                svhs: &svhs[..matrices.len()],
                scratch: scratch.buffers["a8_decode"],
                accumulator: scratch.buffers["accumulator"],
                output: view(joined, start * pitch, count * pitch)?,
            },
            stream,
        )?;
    }
    let mut offset = 0;
    for (&(_, dst), &n) in matrices.iter().zip(key.widths()) {
        let width = n * 2;
        let src = view(joined, offset, joined.bytes - offset)?;
        // SAFETY: the checked stage destinations and the joined projection
        // plane are disjoint and retained through completion on this stream.
        unsafe {
            first
                .payload
                .device
                .library
                .copy_d2d_2d_async(dst, width, src, pitch, width, rows, stream)?;
        }
        offset += width;
    }
    Ok(())
}
