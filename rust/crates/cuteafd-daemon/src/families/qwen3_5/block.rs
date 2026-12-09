//! Dense block math over admitted buffers and the shared Qwen recurrent bank.
//! No allocation, host copies or private cache lifecycle occurs in a block.
use super::{bms::DenseBms, programs::DensePrograms, weights::DenseLayer};
use crate::shared::qwen::{GdnBank, LayerStateMap, REPLAY_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::{Programs, Scalar}, CuteafdDeviceBuffer};
use cuteafd_loader::families::{qwen::HybridAttention, qwen3_5::Qwen35Config};
use std::ffi::c_void;

#[derive(Clone, Copy)]
pub(crate) struct Planes {
    pub(crate) residual: CuteafdDeviceBuffer,
    pub(crate) norm: CuteafdDeviceBuffer,
    pub(crate) delta: CuteafdDeviceBuffer,
    pub(crate) query: CuteafdDeviceBuffer,
    pub(crate) gate: CuteafdDeviceBuffer,
    pub(crate) attention: CuteafdDeviceBuffer,
    pub(crate) scratch: CuteafdDeviceBuffer,
    pub(crate) slots: CuteafdDeviceBuffer,
    pub(crate) seq_first: CuteafdDeviceBuffer,
    pub(crate) rope_positions: CuteafdDeviceBuffer,
    pub(crate) kv_slots: CuteafdDeviceBuffer,
    pub(crate) positions: CuteafdDeviceBuffer,
    pub(crate) page_table: CuteafdDeviceBuffer,
}

pub(crate) struct Step {
    pub(crate) rows: usize,
    pub(crate) capacity: usize,
    pub(crate) table_stride: usize,
    pub(crate) splits: usize,
    pub(crate) speculative: bool,
}

impl Planes {
    pub(crate) fn segment(self, first: usize, rows: usize, hidden: usize, query: usize) -> Result<Self> {
        let view = crate::shared::prefix::view;
        let h = hidden * 2;
        let q = query * 2;
        Ok(Self {
            residual: view(self.residual, first * h, rows * h)?,
            norm: view(self.norm, first * h, rows * h)?,
            delta: view(self.delta, first * h, rows * h)?,
            query: view(self.query, first * q, rows * q)?,
            gate: view(self.gate, first * q, rows * q)?,
            attention: view(self.attention, first * q, rows * q)?,
            ..self
        })
    }
}

impl Step {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(matches!(self.capacity, 64 | 4096) && self.rows > 0 && self.rows <= self.capacity,
            "dense step rows exceed native export capacity");
        ensure!(!self.speculative || self.capacity == REPLAY_ROWS, "dense verify requires replay export");
        let max_splits = if cuteafd_loader::placement::families::qwen3_5::capacity_allows_decode_splits(self.capacity) {
            cuteafd_loader::placement::families::qwen3_5::DECODE_MAX_SPLITS
        } else {
            1
        };
        ensure!((1..=max_splits).contains(&self.splits),
            "dense attention splits {} outside 1..={max_splits} for capacity {}", self.splits, self.capacity);
        i32::try_from(self.rows)?;
        i32::try_from(self.table_stride)?;
        i32::try_from(self.splits)?;
        Ok(())
    }
}

pub(crate) struct Blocks<'p, 'a> {
    pub(crate) programs: &'p Programs<'a>,
    pub(crate) admitted: &'p DensePrograms,
    pub(crate) cfg: &'p Qwen35Config,
    pub(crate) homes: &'p LayerStateMap,
    pub(crate) bank: &'p GdnBank<'a>,
    pub(crate) bms: Option<(&'p DenseBms<'a>, usize)>,
    pub(crate) stream: *mut c_void,
}

impl Blocks<'_, '_> {
    fn launch(&self, op: &str, capacity: Option<usize>, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        let prefix = self.admitted.prefix;
        let name = cuteafd_loader::placement::families::qwen3_5::native_program_name(prefix, op, capacity.unwrap_or(0), self.admitted.kv_format, self.admitted.format.fp8());
        let names: Vec<_> = pointers.iter().map(|&(name, _)| name).collect();
        let values: Vec<_> = pointers.iter().map(|&(_, ptr)| ptr).collect();
        let program = self.programs.program(&name, &names)?;
        // SAFETY: run validates plane extents; operands and bank remain owned by the enclosing engine.
        unsafe { program.launch(&values, scalars, self.stream) }
    }

    /// Enqueue one post-norm residual block. The caller retains all supplied
    /// planes, weights, page records and tables until the stream drains.
    pub(crate) fn run(&self, index: usize, layer: &DenseLayer<'_>, p: Planes,
        kv: Option<CuteafdDeviceBuffer>, step: &Step) -> Result<()> {
        self.attention(index, layer, p, kv, step)?;
        self.ffn(layer, p, step)
    }

    pub(super) fn run_prefill(&self, index: usize, layer: &DenseLayer<'_>, p: Planes,
        kv: Option<CuteafdDeviceBuffer>, step: &Step,
        prepared: Option<(&crate::shared::bms_seal::PrefillSealer, &crate::shared::bms_kernels::PreparedScope<'_, '_>)>,
    ) -> Result<()> {
        ensure!(prepared.is_some() == self.bms.is_some(), "dense Qwen BMS prefill must use prepared scope");
        self.attention_prepared(index, layer, p, kv, step, prepared)?;
        self.ffn(layer, p, step)
    }

    pub(crate) fn attention(&self, index: usize, layer: &DenseLayer<'_>, p: Planes,
        kv: Option<CuteafdDeviceBuffer>, step: &Step) -> Result<()> {
        self.attention_prepared(index, layer, p, kv, step, None)
    }

    fn attention_prepared(&self, index: usize, layer: &DenseLayer<'_>, p: Planes,
        kv: Option<CuteafdDeviceBuffer>, step: &Step,
        prepared: Option<(&crate::shared::bms_seal::PrefillSealer, &crate::shared::bms_kernels::PreparedScope<'_, '_>)>,
    ) -> Result<()> {
        step.validate()?;
        let expected_splits = self.admitted.splits_for_capacity(step.capacity);
        ensure!(step.splits == expected_splits,
            "dense attention split depth {} differs from bound program max_splits {expected_splits} at capacity {}",
            step.splits, step.capacity);
        ensure!(self.cfg.attention.get(index) == Some(&layer.attention), "dense layer/checkpoint type mismatch");
        let home = self.homes.layers.get(index).ok_or_else(|| anyhow::anyhow!("dense layer has no state owner"))?;
        ensure!(home.owner < self.homes.gdn_layers.len(), "dense block has no admitted state owner");
        let bytes = step.rows * self.cfg.hidden * 2;
        let query = step.rows * self.cfg.heads * self.cfg.head_dim * 2;
        for buffer in [p.residual, p.norm, p.delta] {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= bytes, "dense hidden plane too small");
        }
        for buffer in [p.query, p.gate, p.attention] {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= query, "dense attention plane too small");
        }
        ensure!(p.scratch.bytes >= self.admitted.scratch_bytes, "dense scratch exceeds admission");
        for (buffer, width) in [(p.slots, 4), (p.seq_first, 4), (p.rope_positions, 12),
            (p.kv_slots, 8), (p.positions, 8)] {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= step.rows * width, "dense row table too small");
        }
        let kv = match layer.attention {
            HybridAttention::Gdn => {
                ensure!(home.gdn_ordinal.is_some(), "GDN layer has no owner-local ordinal");
                None
            }
            HybridAttention::Full => {
                let kv = kv.ok_or_else(|| anyhow::anyhow!("full GQA lacks admitted records"))?;
                ensure!(!kv.ptr.is_null() && kv.bytes >= self.admitted.kv_format.page_bytes(self.cfg.kv_heads, self.cfg.head_dim, 64),
                    "full GQA record pool too small");
                let tables = if step.table_stride == 0 { 1 } else { step.rows };
                ensure!(!p.page_table.ptr.is_null() && p.page_table.bytes >= tables * step.table_stride.max(1) * 4,
                    "dense attention page table too small");
                Some(kv)
            }
        };
        let rows = [Scalar::I32(i32::try_from(step.rows)?)];
        self.launch("norm", None, &[("x", p.residual.ptr), ("weight", layer.ptr("attn.norm")?),
            ("out", p.norm.ptr)], &rows)?;
        match layer.attention {
            HybridAttention::Gdn => {
                let [conv, state, replay] = self.bank.pools(home.gdn_ordinal.unwrap())?;
                let mut pointers = vec![("x", p.norm.ptr)];
                if self.admitted.format.fp8() {
                    for name in ["w_qkvz_fp8", "w_qkvz_scale", "w_ba"] { pointers.push((name, layer.ptr(name)?)); }
                } else { pointers.push(("w_in", layer.ptr("w_in")?)); }
                for name in ["conv_w", "a_log", "dt_bias", "norm_w"] { pointers.push((name, layer.ptr(name)?)); }
                if self.admitted.format.fp8() {
                    for name in ["w_out_fp8", "w_out_scale"] { pointers.push((name, layer.ptr(name)?)); }
                } else { pointers.push(("w_out", layer.ptr("w_out")?)); }
                pointers.extend([("conv_state", conv), ("state", state), ("slots", p.slots.ptr),
                    ("seq_first", p.seq_first.ptr), ("out", p.delta.ptr)]);
                let mut scalars = rows.to_vec();
                if step.capacity == REPLAY_ROWS {
                    pointers.push(("replay", replay));
                    scalars.push(Scalar::I32(i32::from(step.speculative)));
                }
                pointers.push(("scratch", p.scratch.ptr));
                self.launch("gdn", Some(step.capacity), &pointers, &scalars)?;
            }
            HybridAttention::Full => {
                let kv = kv.unwrap();
                let mut pointers = vec![("x", p.norm.ptr)];
                if self.admitted.format.fp8() {
                    for name in ["w_in_fp8", "w_in_scale"] { pointers.push((name, layer.ptr(name)?)); }
                } else { pointers.push(("w_in", layer.ptr("w_in")?)); }
                pointers.push(("scratch", p.scratch.ptr));
                self.launch("attn_projection", Some(step.capacity), &pointers, &rows)?;
                // The native projection writes BF16 into the same scratch prefix
                // read by the writer on this stream before GQA reuses scratch.
                let mut post_pointers = vec![
                    ("proj", p.scratch.ptr),
                    ("q_norm", layer.ptr("q_norm")?),
                    ("k_norm", layer.ptr("k_norm")?),
                    ("rope_positions", p.rope_positions.ptr),
                    ("kv_slots", p.kv_slots.ptr),
                    ("kv_cache", kv.ptr),
                    ("query", p.query.ptr),
                    ("gate", p.gate.ptr),
                ];
                if let Some((bms, rank)) = self.bms {
                    let rank_storage = bms.rank(rank).context("dense BMS missing rank storage")?;
                    let layer_staging = rank_storage.layer_staging_ptr(index)?;
                    let is_prefill = prepared.is_some();
                    let launch_stride = if is_prefill { rank_storage.launch_rows_stride } else { 0i64 };
                    post_pointers.extend([
                        ("staging", layer_staging),
                        ("staging_slots", rank_storage.staging_slots.buffer.ptr),
                        ("launch_rows", rank_storage.launch_rows.buffer.ptr),
                    ]);
                    if self.admitted.kv_format == cuteafd_core::GqaRowServingLayout::I4mr {
                        let ptrs = rank_storage.rht128.layer_ptrs(index)?;
                        post_pointers.push(("k_signs", ptrs.require_k(index)? as *mut std::ffi::c_void));
                        post_pointers.push(("v_signs", ptrs.require_v(index)? as *mut std::ffi::c_void));
                    }
                    self.launch(
                        "attn_post",
                        None,
                        &post_pointers,
                        &[rows[0], Scalar::I64(rank_storage.slot_stride), Scalar::I64(launch_stride)],
                    )?;
                    if let Some((plan, scope)) = prepared {
                        plan.before_attention(&scope.rank_member(bms.prepared_rank(rank)?, 0)?, index)?;
                    }
                } else {
                    self.launch("attn_post", None, &post_pointers, &rows)?;
                }
                let mut gqa_pointers = vec![
                    ("query", p.query.ptr),
                    ("kv_cache", kv.ptr),
                    ("positions", p.positions.ptr),
                    ("page_table", p.page_table.ptr),
                    ("out", p.attention.ptr),
                    ("scratch", p.scratch.ptr),
                ];
                if self.admitted.kv_format == cuteafd_core::GqaRowServingLayout::I4mr {
                    let (bms, rank) = self.bms.context("dense Qwen i4mr requires BMS runtime state")?;
                    let rank_storage = bms.rank(rank).context("dense BMS missing rank storage")?;
                    gqa_pointers.push(("v_signs", rank_storage.rht128.require_v_ptr(index)? as *mut std::ffi::c_void));
                }
                self.launch("full_gqa", Some(step.capacity), &gqa_pointers,
                    &[rows[0], Scalar::I32(i32::try_from(step.table_stride)?), Scalar::I32(i32::try_from(step.splits)?)])?;
                if let (Some((bms, rank)), Some((plan, scope))) = (self.bms, prepared) {
                    plan.after_attention(&scope.rank_member(bms.prepared_rank(rank)?, 0)?, index)?;
                }
                let mut pointers = vec![("attn", p.attention.ptr), ("gate", p.gate.ptr)];
                if self.admitted.format.fp8() {
                    for name in ["w_o_fp8", "w_o_scale"] { pointers.push((name, layer.ptr(name)?)); }
                } else { pointers.push(("w_o", layer.ptr("w_o")?)); }
                pointers.extend([("out", p.delta.ptr), ("scratch", p.scratch.ptr)]);
                let mut scalars = rows.to_vec();
                if self.admitted.format.fp8() && step.capacity > REPLAY_ROWS { scalars.push(Scalar::I32(255)); }
                self.launch("attn_o", Some(step.capacity), &pointers, &scalars)?;
            }
        }
        self.launch("add", None, &[("a", p.residual.ptr), ("b", p.delta.ptr), ("out", p.residual.ptr)], &rows)
    }

    pub(crate) fn ffn(&self, layer: &DenseLayer<'_>, p: Planes, step: &Step) -> Result<()> {
        step.validate()?;
        let rows = [Scalar::I32(i32::try_from(step.rows)?)];
        self.launch("norm", None, &[("x", p.residual.ptr), ("weight", layer.ptr("ffn.norm")?), ("out", p.norm.ptr)], &rows)?;
        let mut pointers = vec![("x", p.norm.ptr)];
        if self.admitted.format.fp8() {
            for (name, operand) in [("w_gate_up_fp8", "ffn.w_gate_up_fp8"), ("w_gate_up_scale", "ffn.w_gate_up_scale"),
                ("w_down_fp8", "ffn.w_down_fp8"), ("w_down_scale", "ffn.w_down_scale")] {
                pointers.push((name, layer.ptr(operand)?));
            }
        } else {
            pointers.extend([("w_gate_up", layer.ptr("ffn.w_gate_up")?), ("w_down", layer.ptr("ffn.w_down")?)]);
        }
        pointers.extend([("out", p.delta.ptr), ("scratch", p.scratch.ptr)]);
        self.launch("ffn", Some(step.capacity), &pointers, &rows)?;
        self.launch("add", None, &[("a", p.residual.ptr), ("b", p.delta.ptr), ("out", p.residual.ptr)], &rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_and_causal_attention_capacities_fail_before_launch() {
        for (rows, capacity, speculative, splits, valid) in [
            (64, 64, true, 1, true),
            (64, 64, true, 32, true),
            (64, 64, false, 2, true),
            (64, 64, false, 32, true),
            (64, 64, false, 0, false),
            (65, 64, false, 1, false),
            (4096, 4096, false, 1, true),
            (4096, 4096, false, 2, false),
            (1, 4096, true, 1, false),
            (1, 64, false, 33, false),
            (0, 64, false, 1, false),
        ] {
            assert_eq!(Step { rows, capacity, speculative, splits, table_stride: 4096 }.validate().is_ok(), valid,
                "rows={rows} capacity={capacity} speculative={speculative} splits={splits}");
        }
    }
}
