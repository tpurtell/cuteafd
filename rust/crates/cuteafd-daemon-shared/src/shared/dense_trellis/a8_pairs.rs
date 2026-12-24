//! INT8 decode of two matrices that read the same rows with the same signs, in one launch (#1119), at exact row counts.
//! Each matrix gets its own output buffer.
use super::{CoreWeights, ProjectionScratch, codebook};
use crate::shared::prefix::view;
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    dense_trellis::{A8Stack, A8StackBuffers, A8StackKey, FITQ_A8_DECODE_MAX_ROWS as STRIPE, InputStep},
    programs::Programs,
};
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use std::{collections::BTreeMap, ffi::c_void};

pub struct Stack<'a> {
    programs: A8Stack<'a>,
    /// A non-counter V may consume the preceding QK activation only if
    /// this is also its own input program.
    pub input_program: String,
}

/// Distinct layers share programs by geometry. An ordered list of resident
/// payloads identifies a bound group without reading signs during decode.
#[derive(Default)]
pub struct Stacks<'a> {
    programs: BTreeMap<A8StackKey, Stack<'a>>,
    groups: BTreeMap<[usize; 2], A8StackKey>,
}

impl Stack<'_> {
    /// Whether the pair can read the INT8 rows that a program for up to `capacity` rows left in the scratch
    /// ([`A8Stack::reuses_input`]). They lie where the pair looks for them only if both have one capacity.
    pub fn reuses_rows_of(&self, capacity: Option<usize>) -> bool {
        self.programs.reuses_input() && capacity == Some(self.programs.max_rows())
    }
}

impl<'a> Stacks<'a> {
    /// Bind the programs of `key` for two matrices, in the order they are launched in. The caller has checked that
    /// `key` is theirs and that they share their input signs.
    pub fn bind_pair(
        &mut self,
        programs: &'a Programs<'a>,
        rows: usize,
        key: A8StackKey,
        weights: [&CoreWeights<'_>; 2],
    ) -> Result<()> {
        let payloads = [0, 1].map(|i| weights[i].payload.buffer.ptr as usize);
        self.groups.insert(payloads, key.clone());
        if let std::collections::btree_map::Entry::Vacant(entry) = self.programs.entry(key.clone())
        {
            let stack = A8Stack::load(programs, key, rows.min(STRIPE))?;
            // A8Stack::load validated this unique record and its three linked programs.
            // The single-matrix policy need not name the stack's input program.
            let key = stack.key();
            let widths = serde_json::json!(key.widths());
            let input = programs.family_metadata("dense_trellis_k6")?["a8_decode_stacks"]
                .as_array()
                .and_then(|stacks| {
                    stacks.iter().find(|s| {
                        s["input_features"] == key.input()
                            && s["output_widths"] == widths
                            && s["bits"] == weights[0].width()
                            && s["codebook"] == key.codebook()
                    })
                })
                .and_then(|s| s["input_program"].as_str())
                .context("INT8 stack input program")?;
            entry.insert(Stack {
                programs: stack,
                input_program: format!("dense_trellis_k6_{input}"),
            });
        }
        Ok(())
    }

    /// Room for every bound pair at up to `rows` rows ([`ProjectionScratchLayout::cover_joined_a8_decode_stack`]).
    pub fn cover(&self, rows: usize, layout: &mut ProjectionScratchLayout) -> Result<()> {
        for (key, stack) in &self.programs {
            layout.cover_joined_a8_decode_stack(rows, key.output(), stack.programs.scratch_bytes())?;
        }
        Ok(())
    }

    pub fn get(&self, pair: [&CoreWeights<'_>; 2]) -> Option<&Stack<'a>> {
        let ordered = pair.map(|w| w.payload.buffer.ptr as usize);
        self.programs.get(self.groups.get(&ordered)?)
    }
}

pub fn launch(
    stack: &Stack<'_>,
    matrices: &[(&CoreWeights<'_>, Buffer); 2],
    rows: usize,
    input: Buffer,
    scratch: &ProjectionScratch<'_>,
    stream: *mut c_void,
) -> Result<()> {
    launch_from(stack, matrices, rows, input, InputStep::Rotate, scratch, stream)
}

/// The pair's rows go to the BF16 rotation plane, which is idle during INT8 decode, and from there to the two outputs.
/// [`InputStep::Reuse`] is that of [`A8Stack::launch_from`], for a pair that [`Stack::reuses_rows_of`] the launch before;
/// only a launch of one stripe leaves its INT8 rows behind.
pub fn launch_from(
    stack: &Stack<'_>,
    matrices: &[(&CoreWeights<'_>, Buffer); 2],
    rows: usize,
    input: Buffer,
    step: InputStep,
    scratch: &ProjectionScratch<'_>,
    stream: *mut c_void,
) -> Result<()> {
    ensure!(matches!(step, InputStep::Rotate) || rows <= STRIPE, "INT8 stack rows outlive one stripe only");
    let stack = &stack.programs;
    let key = stack.key();
    let pitch = key.output() * 2;
    let input_pitch = key.input() * 2;
    ensure!(
        (1..=2 * STRIPE).contains(&rows)
            && rows <= scratch.rows
            && input.bytes >= rows * input_pitch
            && matrices.len() == key.widths().len(),
        "INT8 stack row or input extent"
    );
    let joined = view(scratch.buffers["rotated"], 0, rows * pitch)?;
    let mut payloads = [Buffer::default(); 2];
    let mut svhs = [Buffer::default(); 2];
    for (i, (&(w, dst), &width)) in matrices.iter().zip(key.widths()).enumerate() {
        ensure!(
            w.shape == [width, key.input()]
                && codebook(w) == key.codebook()
                && dst.device_id == input.device_id
                && dst.bytes >= rows * width * 2
                && !dst.ptr.is_null(),
            "INT8 stack matrix or output extent"
        );
        payloads[i] = w.payload.buffer;
        svhs[i] = w.svh.buffer;
    }
    let first = matrices[0].0;
    for start in (0..rows).step_by(STRIPE) {
        let count = (rows - start).min(STRIPE);
        stack.launch_from(
            count,
            A8StackBuffers {
                input: view(input, start * input_pitch, count * input_pitch)?,
                suh: first.suh.buffer,
                payloads: &payloads,
                svhs: &svhs,
                scratch: scratch.buffers["a8_decode"],
                accumulator: scratch.buffers["accumulator"],
                output: view(joined, start * pitch, count * pitch)?,
            },
            step,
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
