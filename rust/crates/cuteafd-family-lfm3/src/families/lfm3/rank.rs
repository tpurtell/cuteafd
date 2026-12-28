//! Rank-local forward operators. TP reduction takes place between a partial
//! projection and the replicated post-operator RMS/residual on both ranks.
use super::{
    batch::{attention_runs, Tables},
    bms::PreparedStep,
    programs::{RankPrograms, Twin},
    storage::Cache,
    weights::{Block, Operator, Target},
    workspace::Workspace,
};
use crate::shared::{
    bms_kernels::{self, PreparedRankSealer, SealPrograms},
    bms_seal::BmsPageSealer,
    memory::device::Stream,
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::Scalar, CuteafdDeviceBuffer as B};
use cuteafd_loader_lfm3::families::lfm3::Config;
use std::{ops::Range, rc::Rc};

/// Fixed KV splits used by decode/verify full-GQA steps so graph keys do not
/// expand combinatorially over per-row context split counts (program max = 32).
pub const DECODE_SPLITS: i32 = 16;

/// Verify that the validated manifest `split_row_capacity` fits within the
/// rank's allocated `scratch_bytes` for its head count, without letting a
/// larger unrelated FFN scratch allocation inflate the compiled split-row bound.
pub fn validate_full_attention_split_capacity(
    split_row_capacity: usize,
    heads: usize,
    scratch_bytes: usize,
) -> Result<usize> {
    ensure!(
        matches!(heads, 8 | 16) && split_row_capacity >= cuteafd_ffi::lfm3::MAX_SPLITS,
        "inconsistent LFM3 full-attention geometry (heads={heads}, split_row_capacity={split_row_capacity})"
    );
    let required = cuteafd_ffi::lfm3::checked_full_attention_scratch_bytes(split_row_capacity, heads)?;
    ensure!(
        scratch_bytes >= required,
        "LFM3 full-attention scratch ({scratch_bytes} B) is smaller than required aligned UV/LSE extent ({required} B) for split_row_capacity={split_row_capacity}, heads={heads}"
    );
    Ok(split_row_capacity)
}

/// Partition full-attention rows into bounded launches using the validated
/// manifest `split_row_capacity` (never `unit_capacity` and never inferred back
/// from unrelated FFN scratch). Decode chunks by `floor(split_cap / S)` while
/// preserving each row's exact fixed scalar `S`; prefill delegates to
/// `attention_runs` under the same `split_cap`.
pub fn full_attention_runs(
    decode: bool,
    positions: &[i64],
    unit_capacity: usize,
    split_row_capacity: usize,
    heads: usize,
    scratch_bytes: usize,
    decode_splits: i32,
) -> Result<Vec<(Range<usize>, i32)>> {
    let rows = positions.len();
    ensure!(
        rows > 0 && rows <= unit_capacity,
        "LFM3 full-attention rows ({rows}) exceed unit capacity ({unit_capacity})"
    );
    let split_cap =
        validate_full_attention_split_capacity(split_row_capacity, heads, scratch_bytes)?;
    if decode {
        ensure!(
            positions.iter().all(|&p| p >= -1),
            "invalid LFM3 query position"
        );
        let splits = usize::try_from(decode_splits)
            .ok()
            .filter(|&s| (1..=cuteafd_ffi::lfm3::MAX_SPLITS).contains(&s))
            .with_context(|| format!("invalid LFM3 decode splits {decode_splits}"))?;
        ensure!(
            splits <= split_cap,
            "LFM3 decode splits ({splits}) exceed split_row_capacity ({split_cap})"
        );
        let max_chunk = split_cap / splits;
        Ok((0..rows)
            .step_by(max_chunk)
            .map(|start| (start..(start + max_chunk).min(rows), decode_splits))
            .collect())
    } else {
        attention_runs(positions, split_cap)
    }
}

pub struct Rank<'a> {
    pub stream: Rc<Stream<'a>>,
    pub cache: Rc<Cache<'a>>,
    pub work: Workspace<'a>,
    pub weights: Target<'a>,
    pub programs: RankPrograms<Twin<'a>>,
    pub index: usize,
    /// The drafter and the recording convolution, on the one card that drafts. `None`: the target alone, and no
    /// launch of this file differs from a build without them.
    pub spec: Option<super::draft::Speculation<'a>>,
}
/// Rank-local ungraphed candidate sealer. This contains exactly one
/// RankSealer, so rank 0 can never seal rank 1 before rank 1's writer.
pub(super) struct RankBms<'r, 'a> {
    rank: &'r Rank<'a>,
    poisoned: bool,
}

pub(super) struct RankBmsStep<'s, 'r, 'a, 't> {
    owner: &'s mut RankBms<'r, 'a>,
    step: &'s PreparedStep<'t>,
    next_layer: usize,
    failed: bool,
    finished: bool,
}

impl<'r, 'a> RankBms<'r, 'a> {
    /// Upload one immutable prepared unit and its stage-slot table to the
    /// same stream. Borrowing the owner mutably prevents a later unit from
    /// replacing the tables while this step is still being submitted.
    pub fn begin<'s, 't>(
        &'s mut self,
        step: &'s PreparedStep<'t>,
        tokens: &[u32],
    ) -> Result<RankBmsStep<'s, 'r, 'a, 't>> {
        ensure!(
            !self.poisoned,
            "LFM3 BMS rank requires terminal retirement after incomplete work"
        );
        let rank = self.rank;
        // Any partial upload failure poisons this owner. A new unit may not
        // proceed until the submitted work has been retired by the outer runner.
        self.poisoned = true;
        rank.work.upload(&rank.stream, step.tables(), tokens)?;
        rank.work
            .upload_bms_slots(&rank.stream, step.staging_slots(), rank.cache.layout.slots)?;
        Ok(RankBmsStep {
            owner: self,
            step,
            next_layer: 0,
            failed: false,
            finished: false,
        })
    }
}

impl RankBmsStep<'_, '_, '_, '_> {
    /// Existing rank-local operator path, called once per model layer in order.
    /// The outer eager runner must complete reductions/FFN as usual, and
    /// cannot use CUDA graph capture around this private step.
    pub fn operator_partial(&mut self, layer: usize, prev_ffn_sum: Option<B>, sealer: Option<&dyn BmsPageSealer>) -> Result<()> {
        ensure!(
            !self.failed && layer == self.next_layer,
            "LFM3 BMS operator submitted out of order"
        );
        match self.owner.rank.operator_partial_inner(
            layer,
            self.step.tables(),
            prev_ffn_sum,
            Some((self.step, sealer)),
        ) {
            Ok(()) => {
                self.next_layer += 1;
                Ok(())
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }

    fn operators_complete(&self) -> Result<()> {
        ensure!(
            !self.failed && self.next_layer == self.owner.rank.weights.blocks.len(),
            "LFM3 BMS append did not finish all rank operators"
        );
        Ok(())
    }

    /// Prefill seals run around attention; this is only a completion check.
    pub fn finish_prefill(mut self) -> Result<()> {
        self.operators_complete()?;
        ensure!(
            self.step.is_prefill(),
            "LFM3 BMS decode requires a successful commit"
        );
        self.finished = true;
        Ok(())
    }

    /// Call only after the complete eager append (including FFN/reductions
    /// and any head work) succeeds and the scheduler commits all prepared
    /// target rows. No speculation, partial acceptance or captured seal.
    pub fn commit_decode(mut self, committed: &[(i32, usize)]) -> Result<()> {
        self.operators_complete()?;
        self.step.validate_commit(committed)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for RankBmsStep<'_, '_, '_, '_> {
    fn drop(&mut self) {
        // Never issue another writer after a dropped/failed append or a
        // decode that did not seal its committed frontier.
        self.owner.poisoned = !self.finished;
    }
}

impl<'a> Rank<'a> {
    /// Prepare the private local sealer from prebound r5 modules.
    ///
    /// # Safety
    /// Programs were bound on this rank's device. The caller keeps the rank
    /// and its stream/backings live through all submitted work, drains before
    /// retirement, and never invokes the candidate path in a CUDA capture.
    pub(super) unsafe fn prepare_bms_rank(
        &self,
        programs: SealPrograms<'a>,
    ) -> Result<(RankBms<'_, 'a>, PreparedRankSealer<'a>)> {
        let plan = self
            .cache
            .layout
            .bms
            .as_ref()
            .context("LFM3 candidate has no BMS storage")?;
        ensure!(
            self.programs.bms_full == Some(plan.full_layout())
                && self.work.bms_staging_slots.is_some(),
            "LFM3 candidate writer, metadata and cache layout disagree"
        );
        // SAFETY: same rank's stable stream and admitted backings; caller drains before retirement.
        let sealer = unsafe { self.cache.rank_sealer(&self.stream, programs)? };
        Ok((RankBms {
            rank: self,
            poisoned: false,
        }, sealer))
    }

    fn launch(&self, op: &Twin<'_>, operands: &[B], scalars: &[Scalar]) -> Result<()> {
        let stream = &self.stream;
        let live = super::live_rows::active();
        let (program, header) = if live {
            let twin = op.live().context("bucketed LFM3 decode launched a program without its bound _live twin")?;
            (twin, Some(self.work.step_header))
        } else {
            (&op.exact, None)
        };
        ensure!(
            operands
                .iter()
                .chain(&header)
                .all(|p| p.device_id == stream.device.id && p.bytes > 0 && !p.ptr.is_null()),
            "LFM3 operand belongs to another device"
        );
        let pointers = operands.iter().chain(&header).map(|p| p.ptr).collect::<Vec<_>>();
        // SAFETY: only the checked rank binding and the named, bounded views of this rank's
        // retained target, lane and cache can reach this helper. Their owners outlive queued work.
        stream
            .device
            .run(|| unsafe { program.launch(&pointers, scalars, stream.raw) })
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
        op: &Twin<'_>,
        x: B,
        weight: B,
        out: B,
        rows: usize,
    ) -> Result<()> {
        self.launch(op, &[x, weight, out], &[self.rows(rows)?])
    }
    fn rms_norm(&self, x: B, weight: B, out: B, rows: usize) -> Result<()> {
        self.launch(
            &self.programs.rms_norm,
            &[x, weight, out],
            &[self.rows(rows)?],
        )
    }
    fn post_norm_residual(&self, branch: B, post_weight: B, rows: usize) -> Result<()> {
        let w = &self.work;
        self.launch(
            &self.programs.post_norm_residual,
            &[w.hidden, branch, post_weight, w.hidden],
            &[self.rows(rows)?],
        )
    }
    fn post_norm_residual_pre_norm(
        &self,
        branch: B,
        post_weight: B,
        pre_weight: B,
        rows: usize,
    ) -> Result<()> {
        let w = &self.work;
        // Both `hidden_out == hidden` and TP2's `norm_out == branch` (`w.norm`) are
        // race-free: the kernel reads `branch` into per-thread registers before two CTA
        // barriers prior to writing `norm_out`.
        self.launch(
            &self.programs.post_norm_residual_pre_norm,
            &[w.hidden, branch, post_weight, pre_weight, w.hidden, w.norm],
            &[self.rows(rows)?],
        )
    }

    pub fn validate_full_attention_scratch(&self) -> Result<()> {
        validate_full_attention_split_capacity(
            self.programs.full_split_row_capacity,
            self.work.heads,
            self.work.scratch.bytes,
        )?;
        Ok(())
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

    pub fn operator_partial(
        &self,
        index: usize,
        tables: &Tables,
        prev_ffn_sum: Option<B>,
    ) -> Result<()> {
        if self.programs.bms_full.is_some() || self.cache.layout.bms.is_some() {
            ensure!(
                self.programs.bms_full.is_some() && self.cache.layout.bms.is_some(),
                "LFM3 BMS program and cache layout mismatch"
            );
            ensure!(
                tables.decode,
                "LFM3 BMS prefill must run through operator_partial_bms with its prepared sealer"
            );
        }
        self.operator_partial_inner(index, tables, prev_ffn_sum, None)
    }

    pub(super) fn operator_partial_bms(
        &self,
        index: usize,
        tables: &Tables,
        prev_ffn_sum: Option<B>,
        step: &PreparedStep<'_>,
        sealer: &dyn BmsPageSealer,
    ) -> Result<()> {
        self.operator_partial_inner(index, tables, prev_ffn_sum, Some((step, Some(sealer))))
    }

    fn operator_partial_inner(
        &self,
        index: usize,
        tables: &Tables,
        prev_ffn_sum: Option<B>,
        bms: Option<(&PreparedStep<'_>, Option<&dyn BmsPageSealer>)>,
    ) -> Result<()> {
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
        if let Some(prev_sum) = prev_ffn_sum {
            let prev = index
                .checked_sub(1)
                .and_then(|i| self.weights.blocks.get(i))
                .context("invalid LFM3 previous FFN block")?;
            self.post_norm_residual_pre_norm(
                prev_sum,
                prev.ffn_post.buffer,
                block.pre.buffer,
                rows,
            )?;
        } else {
            self.rms_norm(w.hidden, block.pre.buffer, w.norm, rows)?;
        }
        if let (Some(spec), Some(_), Some(layer)) = (&self.spec, prev_ffn_sum, index.checked_sub(1)) {
            // The stream now holds the previous layer's output.
            spec.tap(layer, w.hidden)?;
        }
        match &block.operator {
            Operator::Conv {
                projection,
                taps,
                output,
            } => {
                self.projection(&p.conv_in, w.norm, projection.buffer, w.projection, rows)?;
                let operands = [w.projection, taps.buffer, cache, w.first, w.state_slots, w.op];
                let scalars = [count, Scalar::I64(7 * (w.heads as i64) * 128)];
                match self.spec.as_ref().filter(|spec| spec.recording()) {
                    // The same convolution; the rows' gated inputs go to the record and the history stays.
                    Some(spec) => {
                        ensure!(tables.decode, "only an LFM3 decode step records its convolutions");
                        let mut recorded = operands.to_vec();
                        recorded.push(spec.replay(index, rows)?);
                        self.launch(&spec.programs.record, &recorded, &scalars)?
                    }
                    None => self.launch(&p.conv, &operands, &scalars)?,
                }
                self.projection(&p.output, w.op, output.buffer, w.delta, rows)
            }
            Operator::Gqa {
                sliding,
                qkvg,
                q_norm,
                k_norm,
                output,
            } => {
                let [qkvg_buf, qr] = w.qkvg_and_query(rows)?;
                self.projection(&p.qkvg, w.norm, qkvg.buffer, qkvg_buf, rows)?;
                let (att, cos, sin) = if *sliding {
                    (&p.sliding, w.sliding_cos, w.sliding_sin)
                } else {
                    (&p.global, w.global_cos, w.global_sin)
                };
                if *sliding {
                    self.launch(
                        &att.qkvg_post,
                        &[
                            qkvg_buf,
                            q_norm.buffer,
                            k_norm.buffer,
                            cos,
                            sin,
                            w.positions,
                            w.step_slots,
                            qr,
                            w.step,
                            w.gate,
                        ],
                        &[count],
                    )?;
                    self.launch(
                        &att.attend,
                        &[
                            qr,
                            w.step,
                            cache,
                            w.positions,
                            w.ring_slots,
                            w.first,
                            w.gate,
                            w.op,
                        ],
                        &[
                            count,
                            Scalar::I32(i32::try_from(self.cache.layout.ring.rows)?),
                        ],
                    )?;
                } else {
                    let base = [
                        qkvg_buf,
                        q_norm.buffer,
                        k_norm.buffer,
                        cos,
                        sin,
                        w.positions,
                        w.full_slots,
                        qr,
                        cache,
                        w.gate,
                    ];
                    if self.programs.bms_full.is_some() {
                        let plan = self
                            .cache
                            .layout
                            .bms
                            .as_ref()
                            .context("missing LFM3 BMS plan")?;
                        let storage = self
                            .cache
                            .bms
                            .as_ref()
                            .context("missing LFM3 BMS storage")?;
                        let range = plan.staging_layer(0, index)?;
                        // The native slot-stride addresses all request slots; pass the interior
                        // view through the end of the retained backing, not just slot zero.
                        let staging = view(
                            storage.staging.buffer,
                            range.start,
                            storage.staging.buffer.bytes - range.start,
                        )?;
                        let staging_slots = w
                            .bms_staging_slots
                            .context("missing LFM3 BMS stage slots")?;
                        let is_prefill = bms.is_some_and(|(step, _)| step.is_prefill());
                        ensure!(
                            is_prefill || tables.decode,
                            "LFM3 BMS non-decode launch requires prepared prefill sealer"
                        );
                        let mut operands = base.to_vec();
                        operands.extend([staging, staging_slots, storage.launch_rows.buffer]);
                        let mut scalars = vec![count];
                        scalars.extend(bms_kernels::writer_scalars(
                            plan.staging(),
                            is_prefill,
                        )?);
                        self.launch(&att.qkvg_post, &operands, &scalars)?;
                        // Only the prefill interior seals run here. Both sealer and writer
                        // are on this rank's stream before any split attention reads.
                        if let Some((step, sealer)) = bms {
                            if step.is_prefill() {
                                step.before_attention(
                                    sealer.context("missing prepared LFM3 prefill sealer")?,
                                    index,
                                )?;
                            }
                        }
                    } else {
                        self.launch(&att.qkvg_post, &base, &[count])?;
                    }
                    let stride = tables.table_stride;
                    let width = w.heads * 128 * 2;
                    let gate_width = w.heads * 2;
                    let runs = full_attention_runs(
                        tables.decode,
                        &tables.positions,
                        w.capacity,
                        self.programs.full_split_row_capacity,
                        w.heads,
                        w.scratch.bytes,
                        DECODE_SPLITS,
                    )?;
                    // A live twin bounds its rows by the step's live count from row 0
                    // (`live_rows::ineligible` admits only one-group buckets).
                    ensure!(
                        !super::live_rows::active() || runs.len() == 1,
                        "bucketed LFM3 full attention must run its rows as one group"
                    );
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
                                slice(w.gate, gate_width)?,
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
                    if let Some((step, sealer)) = bms {
                        // Call-terminal page seals only after every split reader of this layer.
                        if step.is_prefill() { step.after_attention(sealer.context("missing prepared LFM3 prefill sealer")?, index)?; }
                    }
                }
                self.projection(&p.output, w.op, output.buffer, w.delta, rows)
            }
        }
    }

    pub fn ffn_partial(&self, index: usize, rows: usize, operator_sum: B) -> Result<()> {
        let block = self
            .weights
            .blocks
            .get(index)
            .context("invalid LFM3 FFN index")?;
        self.post_norm_residual_pre_norm(
            operator_sum,
            block.post.buffer,
            block.ffn_pre.buffer,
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
        self.post_norm_residual(ffn_sum, block.ffn_post.buffer, rows)
    }

    pub fn finish_block_and_logits(&self, index: usize, rows: usize, ffn_sum: B) -> Result<B> {
        let w = &self.work;
        ensure!(
            rows > 0 && rows <= w.head_rows && rows <= w.capacity,
            "LFM3 head rows exceed live hidden state"
        );
        let block = self
            .weights
            .blocks
            .get(index)
            .context("invalid LFM3 residual index")?;
        self.post_norm_residual_pre_norm(
            ffn_sum,
            block.ffn_post.buffer,
            self.weights.final_norm.buffer,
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

    pub fn logits(&self, selected: Range<usize>, live_rows: usize) -> Result<B> {
        let w = &self.work;
        let rows = selected.len();
        ensure!(
            rows > 0 && rows <= w.head_rows && selected.end <= live_rows && live_rows <= w.capacity,
            "LFM3 head rows exceed live hidden state"
        );
        let h = view(w.hidden, selected.start * 4096, rows * 4096)?;
        self.rms_norm(h, self.weights.final_norm.buffer, w.norm, rows)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::lfm3::{checked_full_attention_scratch_bytes, full_attention_scratch_bytes};

    const TP1_FFN_SCRATCH: usize = 39_924_736;
    const TP2_FFN_SCRATCH: usize = 30_800_896;
    const TP1_FULL_SCRATCH_4096: usize = 33_816_576;
    const TP2_FULL_SCRATCH_4096: usize = 16_908_288;

    #[test]
    fn manifest_split_row_capacity_prevents_fragmentation_across_unit_capacities() -> Result<()> {
        assert_eq!(full_attention_scratch_bytes(4096, 16), TP1_FULL_SCRATCH_4096);
        assert_eq!(full_attention_scratch_bytes(4096, 8), TP2_FULL_SCRATCH_4096);

        for (heads, scratch) in [(16usize, TP1_FFN_SCRATCH), (8, TP2_FFN_SCRATCH)] {
            for unit_capacity in [64usize, 512, 4096] {
                // Regression: previously w.capacity.max(32) fragmented 64-row decode into
                // 16/32 launches at --prefill-rows 64 and 2/4 launches at --prefill-rows 512.
                let decode_positions = vec![8192i64; 64];
                for splits in [8i32, 16, 32] {
                    let runs = full_attention_runs(
                        true,
                        &decode_positions,
                        unit_capacity,
                        4096,
                        heads,
                        scratch,
                        splits,
                    )?;
                    assert_eq!(
                        runs,
                        vec![(0..64, splits)],
                        "heads={heads} unit={unit_capacity} splits={splits}"
                    );
                }

                // Prefill long-context rows also bound by manifest split_row_capacity=4096
                // (<= 128 rows/chunk at S=32), never fragmented by small unit_capacity=64/512.
                let long_prefill: Vec<i64> = (8192..8192 + unit_capacity as i64).collect();
                let prefill_runs = full_attention_runs(
                    false,
                    &long_prefill,
                    unit_capacity,
                    4096,
                    heads,
                    scratch,
                    DECODE_SPLITS,
                )?;
                let expected_chunks = unit_capacity.div_ceil(128);
                assert_eq!(
                    prefill_runs.len(),
                    expected_chunks,
                    "heads={heads} unit={unit_capacity}"
                );
                for (range, splits) in &prefill_runs {
                    assert_eq!(*splits, 32);
                    assert!(range.len() <= 128 && range.len() * 32 <= 4096);
                }
            }

            // Boundary around floor(4096 / 32) = 128 rows/chunk at S=32.
            let pos_128 = vec![16384i64; 128];
            assert_eq!(
                full_attention_runs(true, &pos_128, 512, 4096, heads, scratch, 32)?,
                vec![(0..128, 32)]
            );
            let pos_129 = vec![16384i64; 129];
            assert_eq!(
                full_attention_runs(true, &pos_129, 512, 4096, heads, scratch, 32)?,
                vec![(0..128, 32), (128..129, 32)]
            );
            let pos_512 = vec![16384i64; 512];
            assert_eq!(
                full_attention_runs(true, &pos_512, 512, 4096, heads, scratch, 32)?,
                vec![(0..128, 32), (128..256, 32), (256..384, 32), (384..512, 32)]
            );
            let pos_4096 = vec![16384i64; 4096];
            let runs_4096 = full_attention_runs(true, &pos_4096, 4096, 4096, heads, scratch, 32)?;
            assert_eq!(runs_4096.len(), 32);
            assert!(runs_4096.iter().all(|(r, s)| r.len() == 128 && *s == 32));
        }
        Ok(())
    }

    #[test]
    fn larger_ffn_scratch_does_not_inflate_compiled_split_row_capacity() -> Result<()> {
        let huge_scratch = 256usize << 20;
        // Compiled split_row_capacity=4096 must keep S=32 capped at 128 rows/chunk.
        let runs = full_attention_runs(true, &vec![4096; 256], 256, 4096, 16, huge_scratch, 32)?;
        assert_eq!(runs, vec![(0..128, 32), (128..256, 32)]);

        // A smaller compiled split_row_capacity=64 keeps S=32 capped at 2 rows/chunk even with
        // TP1 FFN scratch (39.9 MiB).
        let small = full_attention_runs(true, &vec![4096; 64], 64, 64, 16, TP1_FFN_SCRATCH, 32)?;
        assert_eq!(small.len(), 32);
        assert!(small.iter().all(|(r, s)| r.len() == 2 && *s == 32));
        Ok(())
    }

    #[test]
    fn insufficient_scratch_and_inconsistent_geometry_fail_closed() -> Result<()> {
        // Exact aligned UV/LSE boundary succeeds; 1 byte short fails closed for TP1 and TP2.
        for (heads, exact) in [
            (16usize, TP1_FULL_SCRATCH_4096),
            (8usize, TP2_FULL_SCRATCH_4096),
        ] {
            assert_eq!(validate_full_attention_split_capacity(4096, heads, exact)?, 4096);
            assert!(validate_full_attention_split_capacity(4096, heads, exact - 1).is_err());
            assert!(full_attention_runs(true, &[0; 4], 64, 4096, heads, exact - 1, 16).is_err());
            assert!(full_attention_runs(false, &[0; 4], 64, 4096, heads, exact - 1, 16).is_err());
        }

        // Inconsistent geometry, invalid split_row_capacity, invalid decode_splits, bad rows,
        // bad positions, and overflow all fail closed (never silently lowering S).
        assert!(validate_full_attention_split_capacity(31, 16, TP1_FFN_SCRATCH).is_err());
        assert!(validate_full_attention_split_capacity(0, 16, TP1_FFN_SCRATCH).is_err());
        assert!(validate_full_attention_split_capacity(4096, 4, TP1_FFN_SCRATCH).is_err());
        assert!(validate_full_attention_split_capacity(4096, 32, TP1_FFN_SCRATCH).is_err());
        assert!(validate_full_attention_split_capacity(usize::MAX, 16, usize::MAX).is_err());

        assert!(full_attention_runs(true, &[], 64, 4096, 16, TP1_FFN_SCRATCH, 16).is_err());
        assert!(full_attention_runs(false, &[], 64, 4096, 16, TP1_FFN_SCRATCH, 16).is_err());
        assert!(full_attention_runs(true, &[0; 65], 64, 4096, 16, TP1_FFN_SCRATCH, 16).is_err());
        assert!(full_attention_runs(true, &[0; 4], 64, 4096, 16, TP1_FFN_SCRATCH, 0).is_err());
        assert!(full_attention_runs(true, &[0; 4], 64, 4096, 16, TP1_FFN_SCRATCH, -1).is_err());
        assert!(full_attention_runs(true, &[0; 4], 64, 4096, 16, TP1_FFN_SCRATCH, 33).is_err());
        assert!(full_attention_runs(true, &[-2], 64, 4096, 16, TP1_FFN_SCRATCH, 16).is_err());
        assert!(full_attention_runs(false, &[-2], 64, 4096, 16, TP1_FFN_SCRATCH, 16).is_err());
        Ok(())
    }

    #[test]
    fn prefill_vs_decode_split_parity_and_scalar_invariance() -> Result<()> {
        // Mixed positions across split boundaries: padded (-1), 1-split (0, 255),
        // 2-split (256), 16-split (3840, 4095), and 32-split (8192, 262143).
        let positions = [-1i64, 0, 255, 256, 3840, 4095, 8192, 262_143];
        let decode = full_attention_runs(
            true,
            &positions,
            64,
            4096,
            16,
            TP1_FFN_SCRATCH,
            DECODE_SPLITS,
        )?;
        assert_eq!(decode, vec![(0..positions.len(), DECODE_SPLITS)]);

        let prefill = full_attention_runs(
            false,
            &positions,
            64,
            4096,
            16,
            TP1_FFN_SCRATCH,
            DECODE_SPLITS,
        )?;
        assert_eq!(
            prefill,
            vec![(0..3, 1), (3..4, 2), (4..6, 16), (6..8, 32)]
        );
        // Every prefill row matches its singleton split count regardless of batch context.
        for (range, splits) in &prefill {
            for &pos in &positions[range.clone()] {
                let single = full_attention_runs(
                    false,
                    &[pos],
                    64,
                    4096,
                    16,
                    TP1_FFN_SCRATCH,
                    DECODE_SPLITS,
                )?;
                assert_eq!(single, vec![(0..1, *splits)]);
            }
        }
        Ok(())
    }

    #[test]
    fn split_chunking_stress_sweep_preserves_scalar_and_bounds() -> Result<()> {
        for heads in [8usize, 16] {
            for split_cap in [32usize, 64, 512, 4096] {
                let scratch = checked_full_attention_scratch_bytes(split_cap, heads)?;
                for unit_cap in [64usize, 512, 4096] {
                    for &rows in &[1usize, 2, 3, 4, 16, 17, 63, 64, 127, 128, 129, 255, 256, 257, 511, 512, 4096] {
                        if rows > unit_cap {
                            continue;
                        }
                        let positions: Vec<i64> = (0..rows as i64).map(|i| i * 37).collect();
                        for splits in [1i32, 8, 16, 32] {
                            let runs = full_attention_runs(
                                true,
                                &positions,
                                unit_cap,
                                split_cap,
                                heads,
                                scratch,
                                splits,
                            )?;
                            let mut cursor = 0usize;
                            for (range, s) in runs {
                                assert_eq!(range.start, cursor);
                                assert!(!range.is_empty());
                                assert_eq!(s, splits, "decode scalar S must never change with row count");
                                assert!(range.len() * (s as usize) <= split_cap);
                                cursor = range.end;
                            }
                            assert_eq!(cursor, rows);
                        }
                        let prefill = full_attention_runs(
                            false,
                            &positions,
                            unit_cap,
                            split_cap,
                            heads,
                            scratch,
                            DECODE_SPLITS,
                        )?;
                        let mut cursor = 0usize;
                        for (range, s) in prefill {
                            assert_eq!(range.start, cursor);
                            assert!(!range.is_empty());
                            assert!((1..=32).contains(&s));
                            assert!(range.len() * (s as usize) <= split_cap);
                            cursor = range.end;
                        }
                        assert_eq!(cursor, rows);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rank_programs_load_carries_manifest_split_cap_for_small_unit_rows() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_lfm3::{families::lfm3::cache::KvFormats, families::lfm3::programs::synthetic_fused_manifest, families::lfm3::programs::RankPrograms};

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let manifest = synthetic_fused_manifest(64, 4096);
        let entries = manifest["programs"].as_array().context("missing programs")?;
        fixture.register_programs(&library, entries)?;
        let manifest_path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        for (world, heads, expected_scratch) in [
            (1usize, 16usize, TP1_FFN_SCRATCH),
            (2usize, 8usize, TP2_FFN_SCRATCH),
        ] {
            for unit_rows in [64usize, 512, 4096] {
                let (bound, scratch) =
                    RankPrograms::load(&programs, world, KvFormats::default(), unit_rows, 262_144)?;
                assert_eq!(bound.full_split_row_capacity, 4096);
                assert_eq!(scratch, expected_scratch);
                let runs = full_attention_runs(
                    true,
                    &vec![32768i64; 64],
                    unit_rows,
                    bound.full_split_row_capacity,
                    heads,
                    scratch,
                    32,
                )?;
                assert_eq!(runs, vec![(0..64, 32)]);
            }
        }
        Ok(())
    }
}
