//! Rank-local forward operators. TP reduction takes place between a partial
//! projection and the replicated post-operator RMS/residual on both ranks.
use super::{
    batch::{attention_runs, Tables},
    programs::RankPrograms,
    storage::Cache,
    weights::{Block, Operator, Target},
    workspace::Workspace,
};
use crate::shared::{memory::device::Stream, prefix::view};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    programs::{BoundProgram, Scalar},
    CuteafdDeviceBuffer as B,
};
use cuteafd_loader::families::lfm3::Config;
use std::{ops::Range, rc::Rc};

/// Fixed KV splits used by decode/verify full-GQA steps so graph keys do not
/// expand combinatorially over per-row context split counts (program max = 32).
pub(crate) const DECODE_SPLITS: i32 = 16;

pub struct Rank<'a> {
    pub stream: Rc<Stream<'a>>,
    pub cache: Rc<Cache<'a>>,
    pub work: Workspace<'a>,
    pub weights: Target<'a>,
    pub programs: RankPrograms<BoundProgram<'a>>,
    pub index: usize,
}
impl Rank<'_> {
    fn launch(&self, op: &BoundProgram<'_>, operands: &[B], scalars: &[Scalar]) -> Result<()> {
        let stream = &self.stream;
        ensure!(
            operands
                .iter()
                .all(|p| p.device_id == stream.device.id && p.bytes > 0 && !p.ptr.is_null()),
            "LFM3 operand belongs to another device"
        );
        let pointers = operands.iter().map(|p| p.ptr).collect::<Vec<_>>();
        // SAFETY: only the checked rank binding and the named, bounded views of this rank's
        // retained target, lane and cache can reach this helper. Their owners outlive queued work.
        stream
            .device
            .run(|| unsafe { op.launch(&pointers, scalars, stream.raw) })
    }
    fn rows(&self, rows: usize) -> Result<Scalar> {
        ensure!(
            rows > 0 && rows <= self.work.capacity,
            "LFM3 forward rows exceed admission"
        );
        Ok(Scalar::I32(i32::try_from(rows)?))
    }
    fn projection(
        &self,
        op: &BoundProgram<'_>,
        x: B,
        weight: B,
        out: B,
        rows: usize,
    ) -> Result<()> {
        self.launch(op, &[x, weight, out], &[self.rows(rows)?])
    }
    fn norm(&self, op: &BoundProgram<'_>, x: B, weight: B, out: B, rows: usize) -> Result<()> {
        // The common affine program has no bias or fused RoPE in these bound variants.
        // Its optional slots use already-live buffers of the documented type.
        self.launch(
            op,
            &[
                x,
                weight,
                weight,
                self.work.global_cos,
                self.work.global_sin,
                self.work.positions,
                out,
            ],
            &[self.rows(rows)?],
        )
    }

    pub fn initialize_rope(&self, cfg: &Config) -> Result<()> {
        ensure!(
            self.work.context <= cfg.max_position_embeddings,
            "LFM3 RoPE table exceeds checkpoint context"
        );
        for (cos, sin, rotary) in [
            (
                self.work.global_cos,
                self.work.global_sin,
                &cfg.rope_parameters.full_attention,
            ),
            (
                self.work.sliding_cos,
                self.work.sliding_sin,
                &cfg.rope_parameters.sliding_attention,
            ),
        ] {
            self.launch(
                &self.programs.tables,
                &[cos, sin],
                &[
                    Scalar::I32(i32::try_from(self.work.context)?),
                    Scalar::F32(rotary.rope_theta as f32),
                    Scalar::F32(1.0),
                    Scalar::F32(1.0),
                    Scalar::F32(1.0),
                    Scalar::F32(1.0),
                ],
            )?;
        }
        Ok(())
    }

    pub fn embed(&self, rows: usize, output: B) -> Result<()> {
        let vocab_local = 128000 * self.work.kv_heads / 4;
        self.launch(
            &self.programs.embed,
            &[self.weights.embed.buffer, self.work.tokens, output],
            &[
                self.rows(rows)?,
                Scalar::I32(i32::try_from(self.index * vocab_local)?),
            ],
        )
    }

    pub fn operator_partial(&self, index: usize, tables: &Tables) -> Result<()> {
        let w = &self.work;
        let p = &self.programs;
        let block = self
            .weights
            .blocks
            .get(index)
            .context("invalid LFM3 block")?;
        let rows = tables.positions.len();
        let count = self.rows(rows)?;
        let cache = self.cache.layer(index)?;
        self.norm(&p.rms, w.hidden, block.pre.buffer, w.norm, rows)?;
        match &block.operator {
            Operator::Conv {
                projection,
                taps,
                output,
            } => {
                self.projection(&p.conv_in, w.norm, projection.buffer, w.projection, rows)?;
                self.launch(
                    &p.conv,
                    &[
                        w.projection,
                        taps.buffer,
                        cache,
                        w.first,
                        w.state_slots,
                        w.op,
                    ],
                    &[count, Scalar::I64(7 * (w.heads as i64) * 128)],
                )?;
                self.projection(&p.output, w.op, output.buffer, w.delta, rows)
            }
            Operator::Gqa {
                sliding,
                q,
                k,
                v,
                q_norm,
                k_norm,
                gate,
                output,
            } => {
                let [qr, kr, vr] = w.qkv(rows)?;
                self.projection(&p.q, w.norm, q.buffer, qr, rows)?;
                self.projection(&p.kv, w.norm, k.buffer, kr, rows)?;
                self.projection(&p.kv, w.norm, v.buffer, vr, rows)?;
                self.norm(&p.q_norm, qr, q_norm.buffer, qr, rows)?;
                self.norm(&p.k_norm, kr, k_norm.buffer, kr, rows)?;
                let (att, cos, sin) = if *sliding {
                    (&p.sliding, w.sliding_cos, w.sliding_sin)
                } else {
                    (&p.global, w.global_cos, w.global_sin)
                };
                self.launch(&att.q_rotary, &[qr, cos, sin, w.positions, qr], &[count])?;
                self.launch(&att.k_rotary, &[kr, cos, sin, w.positions, kr], &[count])?;
                if *sliding {
                    self.launch(&att.pack, &[kr, vr, w.step_slots, w.step], &[count])?;
                    self.launch(
                        &att.attend,
                        &[qr, w.step, cache, w.positions, w.ring_slots, w.first, w.op],
                        &[
                            count,
                            Scalar::I32(i32::try_from(self.cache.layout.ring.rows)?),
                        ],
                    )?;
                } else {
                    self.launch(&att.pack, &[kr, vr, w.full_slots, cache], &[count])?;
                    let stride = tables.table_stride;
                    let width = w.heads * 128 * 2;
                    let split_cap = w.capacity.max(32);
                    let runs = if tables.decode {
                        let max_chunk = (split_cap / DECODE_SPLITS as usize).max(1);
                        (0..rows)
                            .step_by(max_chunk)
                            .map(|start| {
                                let end = (start + max_chunk).min(rows);
                                (start..end, DECODE_SPLITS.min(i32::try_from(split_cap / (end - start)).unwrap_or(1)))
                            })
                            .collect()
                    } else {
                        attention_runs(&tables.positions, split_cap)?
                    };
                    for (group, splits) in runs {
                        let slice = |buffer, element| {
                            view(buffer, group.start * element, group.len() * element)
                        };
                        let page_offset = group.start * stride * 4;
                        let table = view(w.pages, page_offset, w.pages.bytes - page_offset)?;
                        self.launch(
                            &att.attend,
                            &[
                                slice(qr, width)?,
                                cache,
                                slice(w.positions, 8)?,
                                table,
                                slice(w.op, width)?,
                                w.scratch,
                            ],
                            &[
                                self.rows(group.len())?,
                                Scalar::I32(i32::try_from(stride)?),
                                Scalar::I32(splits),
                            ],
                        )?;
                    }
                }
                self.projection(&p.gate_logits, w.norm, gate.buffer, w.gate, rows)?;
                self.launch(&p.gate, &[w.op, w.gate, w.op], &[count])?;
                self.projection(&p.output, w.op, output.buffer, w.delta, rows)
            }
        }
    }

    fn residual(&self, input: B, weight: B, rows: usize) -> Result<()> {
        let w = &self.work;
        self.norm(&self.programs.rms, input, weight, w.norm, rows)?;
        self.launch(
            &self.programs.residual,
            &[w.hidden, w.norm, w.hidden],
            &[self.rows(rows)?],
        )
    }

    pub fn ffn_partial(&self, index: usize, rows: usize, operator_sum: B) -> Result<()> {
        let w = &self.work;
        let block = self
            .weights
            .blocks
            .get(index)
            .context("invalid LFM3 FFN index")?;
        self.residual(operator_sum, block.post.buffer, rows)?;
        self.norm(
            &self.programs.rms,
            w.hidden,
            block.ffn_pre.buffer,
            w.norm,
            rows,
        )?;
        self.ffn(block, rows)
    }

    pub(super) fn ffn(&self, block: &Block<'_>, rows: usize) -> Result<()> {
        let w = &self.work;
        let [w1, s1, w3, s3, w2, s2] = &block.ffn;
        self.launch(
            &self.programs.ffn,
            &[
                w.norm,
                w.ids,
                w.probabilities,
                w1.buffer,
                s1.buffer,
                w3.buffer,
                s3.buffer,
                w2.buffer,
                s2.buffer,
                w.delta,
                w.scratch,
            ],
            &[self.rows(rows)?],
        )
    }

    pub fn finish_block(&self, index: usize, rows: usize, ffn_sum: B) -> Result<()> {
        let block = self
            .weights
            .blocks
            .get(index)
            .context("invalid LFM3 residual index")?;
        self.residual(ffn_sum, block.ffn_post.buffer, rows)
    }

    pub fn logits(&self, selected: Range<usize>, live_rows: usize) -> Result<B> {
        let w = &self.work;
        let rows = selected.len();
        ensure!(
            rows > 0 && rows <= w.head_rows && selected.end <= live_rows && live_rows <= w.capacity,
            "LFM3 head rows exceed live hidden state"
        );
        let h = view(w.hidden, selected.start * 4096, rows * 4096)?;
        self.norm(
            &self.programs.rms,
            h,
            self.weights.final_norm.buffer,
            w.norm,
            rows,
        )?;
        self.projection(
            &self.programs.head,
            w.norm,
            self.weights.embed.buffer,
            w.logits,
            rows,
        )?;
        view(w.logits, 0, rows * (128000 * w.kv_heads / 4) * 2)
    }
}
