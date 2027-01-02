//! DFlash2 block drafters (GQA and MLA, including Kimi context-split and GQA TP2)
//! behind the shared [`DraftSteps`] interface.
use super::*;
use crate::shared::memory::receipts::Inventory;
use crate::shared::speculation::weights;
use cuteafd_ffi::mla_draft::{MlaDraft, MlaDraftBatch, MlaDraftScales, MlaDraftWeights, MlaDraftWindow};
use cuteafd_loader_plan::formats::dflash::{MlaDflashConfig, MlaDraftCacheBatch, MlaDraftRuntimeLayout};

/// Per-layer two-tap grouped dynamic convolutions surrounding DFlash2 attention and MLP.
struct DflashConvLayer<'a> {
    attn_conv: DraftWeight<'a>,
    attn_base: Dev<'a>,
    mlp_conv: DraftWeight<'a>,
    mlp_base: Dev<'a>,
}

impl<'a> DflashConvLayer<'a> {
    fn pre_attention(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, rows: usize)
        -> Result<CuteafdDeviceBuffer> {
        let c = &drafter.cfg;
        let d = work.dflash()?;
        // SAFETY: workspace and layer weights cover `rows` rows of `c.hidden` / `c.conv_width()`.
        unsafe {
            drafter.linear(work.n.buffer.ptr, &self.attn_conv, 0, d.dynamic.buffer.ptr,
                rows, c.hidden, c.conv_width())?;
            drafter.library.glm_dflash_conv(work.n.buffer.ptr, d.dynamic.buffer.ptr,
                self.attn_base.buffer.ptr, d.conv.buffer.ptr, rows, c.block, c.hidden, c.group,
                drafter.stream)?;
        }
        Ok(d.conv.buffer)
    }

    fn post_attention_and_mlp(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        layer: usize, rows: usize) -> Result<()> {
        let c = &drafter.cfg;
        let (l, s) = (drafter.library, drafter.stream);
        let (h, block, group, inter, eps) = (c.hidden, c.block, c.group, c.intermediate, c.eps);
        let shared = &drafter.layers[layer];
        let next = drafter.layers.get(layer + 1).map_or(drafter.norm.buffer.ptr, |n| n.input_norm.buffer.ptr);
        let d = work.dflash()?;
        // SAFETY: workspace buffers cover `rows` rows; the drafter's stream orders every stage.
        unsafe {
            l.glm_dflash_conv_residual_norm(work.delta.buffer.ptr, d.dynamic.buffer.ptr,
                self.attn_base.buffer.ptr, work.h.buffer.ptr, shared.post_norm.buffer.ptr,
                work.h.buffer.ptr, work.n.buffer.ptr, rows, block, h, group, eps, s)?;
            drafter.linear(work.n.buffer.ptr, &self.mlp_conv, 0, d.dynamic.buffer.ptr,
                rows, h, c.conv_width())?;
            l.glm_dflash_conv(work.n.buffer.ptr, d.dynamic.buffer.ptr, self.mlp_base.buffer.ptr,
                d.conv.buffer.ptr, rows, block, h, group, s)?;
            drafter.linear(d.conv.buffer.ptr, &shared.gate_up, 0, work.gate_up.buffer.ptr,
                rows, h, 2 * inter)?;
            l.glm_dflash_silu_mul(work.gate_up.buffer.ptr, work.act.buffer.ptr, rows, inter, s)?;
            drafter.linear(work.act.buffer.ptr, &shared.down, 0, work.delta.buffer.ptr, rows, inter, h)?;
            l.glm_dflash_conv_residual_norm(work.delta.buffer.ptr, d.dynamic.buffer.ptr,
                self.mlp_base.buffer.ptr, work.h.buffer.ptr, next, work.h.buffer.ptr,
                work.n.buffer.ptr, rows, block, h, group, eps, s)
        }
    }

    fn allocation_receipts(&self, inventory: &mut Inventory<'_>, index: usize) -> Result<()> {
        let prefix = format!("layer.{index}");
        self.attn_conv.allocation_receipts(inventory, &format!("{prefix}.attn_conv"))?;
        self.mlp_conv.allocation_receipts(inventory, &format!("{prefix}.mlp_conv"))?;
        self.attn_base.inventory(inventory, &format!("{prefix}.attn_base"))?;
        self.mlp_base.inventory(inventory, &format!("{prefix}.mlp_base"))?;
        Ok(())
    }
}

/// DFlash2 top-k candidate selector head (shared by GQA and MLA DFlash2, unpacked and packed depths).
struct SelectorHead<'a> {
    projection: DraftWeight<'a>,
    predecessor: Dev<'a>,
    successor: Dev<'a>,
    top_k: usize,
}

impl<'a> SelectorHead<'a> {
    #[allow(clippy::too_many_arguments)]
    fn run_head(&self, drafter: &DflashDrafter<'a>, work: &mut Workspace<'a>, sequences: usize,
        packed_offsets: Option<&[u32]>, target_head: &HeadCall<'_>, serving: bool,
        landing_guard: &mut LandingDmaGuard<'a>) -> Result<HeadOutput> {
        let (l, s, c) = (drafter.library, drafter.stream, &drafter.cfg);
        let (block, h) = (c.block, c.hidden);
        let drafted = if let Some(offsets) = packed_offsets {
            let total_drafted = *offsets.last().unwrap() as usize;
            // Upload packed offsets asynchronously via pinned `head.landing` into dead
            // `head.ids` before `head_topk`/`selector_confidence` (zero `copy_h2d_ordered`
            // event sync on `head.ids`, which was already written at step entry for embed IDs).
            stage_packed_offsets(l, work.head_mut()?, offsets, s, landing_guard)?;
            let head_span = drafter.timing.begin("head_topk", None, total_drafted, s)?;
            // Compact only the live draft positions `1..=depth` per sequence from `w.n` into
            // dead `w.delta` (zero anchor rows, zero discarded tail rows; bit-identical to
            // full-block head/topk/select for fixed-route heads on positions `1..=depth`).
            let row_bytes = h * 2;
            let mut regions = Vec::with_capacity(sequences);
            for seq_idx in 0..sequences {
                let first = offsets[seq_idx] as usize;
                let count = offsets[seq_idx + 1] as usize - first;
                regions.push((
                    work.delta.buffer.ptr.wrapping_byte_add(first * row_bytes),
                    work.n.buffer.ptr.wrapping_byte_add((seq_idx * block + 1) * row_bytes).cast_const(),
                    (count * row_bytes) as u64,
                ));
            }
            // SAFETY: disjoint admitted `w.n` and dead `w.delta` extents on `s`.
            unsafe {
                for chunk in regions.chunks(cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS) {
                    l.sm_copy_regions(chunk, s)?;
                }
            }
            drafter.launch_target_head(work, target_head, work.delta.buffer.ptr, total_drafted, serving)?;
            let (logits, unary, candidates, scratch) = (work.head()?.logits.buffer.ptr,
                work.head()?.unary.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.candidates.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.topk_workspace.as_ref().context("selector workspace missing")?.buffer.ptr);
            // SAFETY: admitted selector buffers cover `total_drafted` rows on `s`.
            unsafe {
                l.dflash_topk_packed(logits, unary, candidates, scratch, total_drafted,
                    drafter.valid_vocab, c.vocab, self.top_k, s)?;
            }
            drafter.timing.end(head_span, s)?;
            let select_span = drafter.timing.begin("selector_confidence", None, total_drafted, s)?;
            let (projected, anchors, tokens, features, offsets_dev) = (
                work.head()?.projected.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.anchors.buffer.ptr, work.head()?.tokens.buffer.ptr,
                work.head()?.features.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.ids.buffer.ptr);
            // SAFETY: admitted selector weights and buffers survive `s`.
            unsafe {
                drafter.linear(work.delta.buffer.ptr, &self.projection, 0, projected, total_drafted, h, c.rank)?;
                l.dflash_select_packed(self.predecessor.buffer.ptr, self.successor.buffer.ptr, projected,
                    candidates, unary, anchors, offsets_dev, tokens, features,
                    sequences, c.rank, self.top_k, c.post_selector_softcap, s)?;
            }
            drafter.timing.end(select_span, s)?;
            total_drafted
        } else {
            let rows = sequences * block;
            let head_span = drafter.timing.begin("head_topk", None, rows, s)?;
            drafter.launch_target_head(work, target_head, work.n.buffer.ptr, rows, serving)?;
            let (logits, unary, candidates, scratch) = (work.head()?.logits.buffer.ptr,
                work.head()?.unary.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.candidates.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.topk_workspace.as_ref().context("selector workspace missing")?.buffer.ptr);
            // SAFETY: admitted selector buffers cover `rows` rows on `s`.
            unsafe {
                if drafter.valid_vocab == c.vocab {
                    l.dflash_topk_width(logits, unary, candidates, scratch, sequences, block,
                        c.drafts(), c.vocab, self.top_k, s)?;
                } else {
                    l.dflash_topk_valid(logits, unary, candidates, scratch, sequences, block,
                        c.drafts(), drafter.valid_vocab, c.vocab, self.top_k, s)?;
                }
            }
            drafter.timing.end(head_span, s)?;
            let select_span = drafter.timing.begin("selector_confidence", None, rows, s)?;
            let (projected, anchors, tokens, features) = (
                work.head()?.projected.as_ref().context("selector workspace missing")?.buffer.ptr,
                work.head()?.anchors.buffer.ptr, work.head()?.tokens.buffer.ptr,
                work.head()?.features.as_ref().context("selector workspace missing")?.buffer.ptr);
            // SAFETY: admitted selector weights and buffers survive `s`.
            unsafe {
                drafter.linear(work.n.buffer.ptr, &self.projection, 0, projected, rows, h, c.rank)?;
                if let Some(cap) = c.post_selector_softcap {
                    l.dflash_select_post_softcap(self.predecessor.buffer.ptr, self.successor.buffer.ptr,
                        projected, candidates, unary, anchors, tokens, features, sequences, block,
                        c.drafts(), c.rank, self.top_k, cap, s)?;
                } else {
                    l.dflash_select_width(self.predecessor.buffer.ptr, self.successor.buffer.ptr,
                        projected, candidates, unary, anchors, tokens, features, sequences, block,
                        c.drafts(), c.rank, self.top_k, s)?;
                }
            }
            drafter.timing.end(select_span, s)?;
            sequences * c.drafts()
        };
        Ok(HeadOutput { drafted, scores: None })
    }

    fn allocation_receipts(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        self.projection.allocation_receipts(inventory, "head.projection")?;
        self.predecessor.inventory(inventory, "head.predecessor")?;
        self.successor.inventory(inventory, "head.successor")?;
        Ok(())
    }
}

/// DFlash2 context fusion: FC (BF16/FP8/NVFP4 linear) then RMSNorm into `fused_norm`.
fn dflash_fuse(drafter: &DflashDrafter<'_>, first: usize, rows: usize) -> Result<()> {
    ensure!(rows > 0 && first.checked_add(rows).is_some_and(|end| end <= TAP_ROWS),
        "draft context projection tap extent");
    let (h, width) = (drafter.cfg.hidden, drafter.cfg.taps.len() * drafter.cfg.hidden);
    let x = draft_view(drafter.taps.buffer, first * width * 2, rows * width * 2)?;
    let out = draft_view(drafter.fused.buffer, 0, rows * h * 2)?;
    // SAFETY: checked tap/output views and immutable loaded FC shape; stream orders linear -> norm.
    unsafe {
        drafter.linear(x.ptr, &drafter.fc, 0, out.ptr, rows, width, h)?;
        drafter.library.glm_dflash_rmsnorm(drafter.fused.buffer.ptr, drafter.hidden_norm.buffer.ptr,
            drafter.fused_norm.buffer.ptr, rows, h, drafter.cfg.eps, drafter.stream)
    }
}

fn dflash_mla_weights(a: &MlaAttention<'_>) -> MlaDraftWeights {
    MlaDraftWeights {
        qkv_a: a.qkv_a.buffer, q_a_norm: a.q_norm.buffer, kv_a_norm: a.kv_norm.buffer,
        q_b: a.q_b.buffer, uk: a.uk.buffer, uv: a.uv.buffer, output: a.output.buffer,
        fp8_scales: a.fp8_scales.as_ref().map(|scales| MlaDraftScales {
            qkv_a: scales[0].buffer, q_b: scales[1].buffer, uk: scales[2].buffer,
            uv: scales[3].buffer, output: scales[4].buffer,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn dflash_mla_batch(context: &MlaContext<'_>, layer: &MlaAttention<'_>, work: &MlaWorkspace<'_>,
    program: &MlaDraft<'_>, rows: usize, requests: usize, page_table_width: usize,
    x: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
    slots: CuteafdDeviceBuffer, positions: CuteafdDeviceBuffer) -> MlaDraftBatch {
    MlaDraftBatch {
        rows, requests, page_table_width,
        cache_pages: layer.cache.buffer.bytes / (64 * program.cache_format().record_bytes()),
        active_splits: program.splits(),
        rotary_factor: context.cfg.rotary.attention_factor,
        attention_scale: context.cfg.attention_scale(),
        x, slots, positions, inv_freq: work.inverse_frequencies.buffer,
        cache: layer.cache.buffer, page_table: layer.page_table.buffer,
        lengths: work.lengths.buffer, query_offsets: work.query_offsets.buffer,
        query: work.query.buffer,
        q_resid: work.q_residual.as_ref().map_or_else(Default::default, |b| b.buffer),
        attention: work.attention.buffer, lse: work.lse.buffer, output,
        producer_scratch: work.scratch.buffer,
        attention_scratch: work.scratch.buffer,
        output_scratch: work.scratch.buffer,
    }
}

/// DFlash2 MLA drafter steps (Kimi K3, Kimi K3.1 CausalDflash2, including Kimi context split).
pub(super) struct Dflash2MlaSteps<'a> {
    programs: Vec<MlaDraft<'a>>,
    layers: Vec<DflashConvLayer<'a>>,
    head: SelectorHead<'a>,
}

impl<'a> Dflash2MlaSteps<'a> {
    fn mla<'d>(drafter: &'d DflashDrafter<'a>, layer: usize) -> Result<&'d MlaAttention<'a>> {
        match &drafter.layers.get(layer).context("draft layer outside the drafter")?.attention {
            DraftAttention::Mla(attention) => Ok(attention),
            DraftAttention::Gqa(_) => anyhow::bail!("MLA draft layer mismatch"),
        }
    }

    fn mla_work<'d>(work: &'d Workspace<'a>) -> Result<&'d MlaWorkspace<'a>> {
        match &work.attention {
            AttentionWorkspace::Mla(attention) => Ok(attention),
            AttentionWorkspace::Gqa(_) => anyhow::bail!("MLA draft workspace mismatch"),
        }
    }

    fn context_batch(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>,
        work: &Workspace<'a>, layer: usize, offset: usize, rows: usize) -> Result<MlaDraftBatch> {
        let a = Self::mla(drafter, layer)?;
        let attention = Self::mla_work(work)?;
        let program = self.programs.get(layer).context("DFlash2 MLA program missing")?;
        let views = context.layout.context_views(offset, rows)?;
        let batch = dflash_mla_batch(context, a, attention, program, rows, 0, 0,
            bind_draft_view(drafter.fused_norm.buffer, &views[0])?, work.delta.buffer,
            bind_draft_view(context.slots.buffer, &views[1])?,
            bind_draft_view(drafter.context_positions.buffer, &views[2])?);
        if let Some(split) = &context.split { split.producer(batch) } else { Ok(batch) }
    }
}

impl<'a> DraftSteps<'a> for Dflash2MlaSteps<'a> {
    fn score(&self) -> cuteafd_core::HeadScore { cuteafd_core::HeadScore::CandidateProbability }
    fn supports_packed_depths(&self) -> bool { true }
    fn rotary_axes(&self) -> usize { 1 }

    fn fuse(&self, drafter: &DflashDrafter<'a>, first: usize, rows: usize) -> Result<()> {
        dflash_fuse(drafter, first, rows)
    }

    fn check_context(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>, rows: usize) -> Result<()> {
        let workspace = drafter.workspace.borrow();
        let w = workspace.as_ref().context("MLA draft requires admitted workspace")?;
        for layer in 0..drafter.layers.len() {
            let a = Self::mla(drafter, layer)?;
            let program = self.programs.get(layer).context("DFlash2 MLA program missing")?;
            for offset in (0..rows).step_by(64) {
                let chunk_rows = (rows - offset).min(64);
                let batch = self.context_batch(drafter, context, w, layer, offset, chunk_rows)?;
                program.check_produce(dflash_mla_weights(a), batch)?;
            }
        }
        Ok(())
    }

    // Required by DraftSteps; callers invoke `write_context_slots` directly.
    fn write_context(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>, layer: usize, rows: usize) -> Result<()> {
        ensure!(context.split.is_none(), "context-split MLA update requires physical slot indices");
        self.write_context_slots(drafter, context, layer, rows, &[])
    }

    fn write_context_slots(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>,
        layer: usize, rows: usize, slots: &[i64]) -> Result<()> {
        let workspace = drafter.workspace.borrow();
        let w = workspace.as_ref().context("MLA draft requires admitted workspace")?;
        let a = Self::mla(drafter, layer)?;
        let program = self.programs.get(layer).context("DFlash2 MLA program missing")?;
        let weights = dflash_mla_weights(a);
        for offset in (0..rows).step_by(64) {
            let chunk_rows = (rows - offset).min(64);
            let batch = self.context_batch(drafter, context, w, layer, offset, chunk_rows)?;
            if let Some(split) = &context.split { split.producer_slots(chunk_rows)?; }
            program.produce(weights, batch, drafter.stream)?;
            if let Some(split) = &context.split {
                split.scatter_update(layer, a.cache.buffer, &slots[offset..offset + chunk_rows], &drafter.timing)?;
            }
        }
        Ok(())
    }

    fn check_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize,
        chunk: &MlaDraftCacheBatch) -> Result<()> {
        let DraftContext::Mla(context) = &drafter.context else { anyhow::bail!("MLA draft context mismatch") };
        let a = Self::mla(drafter, layer)?;
        let attention = Self::mla_work(work)?;
        let program = self.programs.get(layer).context("DFlash2 MLA program missing")?;
        let chunk_rows = chunk.positions.len();
        let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
        let batch = dflash_mla_batch(context, a, attention, program, chunk_rows, chunk.lengths.len(),
            chunk.page_table_width, block_input(work, &views[0])?, bind_draft_view(work.delta.buffer, &views[1])?,
            attention.slots.buffer, attention.positions.buffer);
        let weights = dflash_mla_weights(a);
        if let Some(split) = &context.split {
            split.preflight(layer, a, attention, chunk, context.cfg.windows[layer],
                context.layout.paged_cache().layer_bytes[layer] / (64 * context.layout.paged_cache().record_bytes),
                context.cfg.attention_scale(), program.splits())?;
            program.check_produce(weights, split.producer(batch)?)?;
            program.check_output(weights, batch)?;
        } else {
            program.check_launch(weights, batch)?;
        }
        Ok(())
    }

    fn layer(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _layer: usize,
        _chunk: &MlaDraftCacheBatch) -> Result<()> {
        anyhow::bail!("DFlash2 MLA layers execute full-batch convolutions via mla_layer")
    }

    fn mla_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize, rows: usize,
        chunks: &[MlaDraftCacheBatch]) -> Result<()> {
        let DraftContext::Mla(context) = &drafter.context else { anyhow::bail!("MLA draft context mismatch") };
        let a = Self::mla(drafter, layer)?;
        let attention = Self::mla_work(work)?;
        let program = self.programs.get(layer).context("DFlash2 MLA program missing")?;
        let conv = self.layers.get(layer).context("DFlash2 conv layer missing")?;
        if layer == 0 {
            // SAFETY: workspace `h` and `n` cover `rows` rows on `drafter.stream`.
            unsafe {
                drafter.library.glm_dflash_rmsnorm(work.h.buffer.ptr, drafter.layers[0].input_norm.buffer.ptr,
                    work.n.buffer.ptr, rows, drafter.cfg.hidden, drafter.cfg.eps, drafter.stream)?;
            }
        }
        let attention_input = conv.pre_attention(drafter, work, rows)?;
        let weights = dflash_mla_weights(a);
        for chunk in chunks {
            // ordered copy fence, not a compute drain; m64 scratch is reused after each ordered launch.
            drafter.put(&attention.positions, bytes_of(&chunk.positions))?;
            drafter.put(&attention.slots, bytes_of(&chunk.slots))?;
            drafter.put(&attention.lengths, bytes_of(&chunk.lengths))?;
            drafter.put(&attention.query_offsets, bytes_of(&chunk.query_offsets))?;
            drafter.put(&a.page_table, bytes_of(&chunk.page_table))?;
            let chunk_rows = chunk.positions.len();
            let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
            ensure!(block_input(work, &context.layout.block_views(0, 1)?[0])?.ptr == attention_input.ptr,
                "MLA draft body differs from admitted input backing");
            let batch = dflash_mla_batch(context, a, attention, program, chunk_rows, chunk.lengths.len(),
                chunk.page_table_width, block_input(work, &views[0])?, bind_draft_view(work.delta.buffer, &views[1])?,
                attention.slots.buffer, attention.positions.buffer);
            if let Some(split) = &context.split {
                split.producer_slots(chunk_rows)?;
                program.produce(weights, split.producer(batch)?, drafter.stream)?;
                split.attend(layer, a, attention, chunk, context.cfg.windows[layer],
                    context.layout.paged_cache().layer_bytes[layer] / (64 * context.layout.paged_cache().record_bytes),
                    context.cfg.attention_scale(), program.splits(), &drafter.timing)?;
                program.output(weights, batch, drafter.stream)?;
            } else {
                program.launch(weights, batch, drafter.stream)?;
            }
        }
        conv.post_attention_and_mlp(drafter, work, layer, rows)
    }

    fn head(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _sequences: usize)
        -> Result<Option<CuteafdDeviceBuffer>> {
        anyhow::bail!("DFlash2 MLA selector executes via run_head")
    }

    fn run_head(&self, drafter: &DflashDrafter<'a>, work: &mut Workspace<'a>, sequences: usize,
        packed_offsets: Option<&[u32]>, target_head: &HeadCall<'_>, serving: bool,
        landing_guard: &mut LandingDmaGuard<'a>) -> Result<HeadOutput> {
        self.head.run_head(drafter, work, sequences, packed_offsets, target_head, serving, landing_guard)
    }

    fn allocation_receipts(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        self.head.allocation_receipts(inventory)?;
        for (index, layer) in self.layers.iter().enumerate() {
            layer.allocation_receipts(inventory, index)?;
        }
        Ok(())
    }
}

/// DFlash2 GQA drafter steps (GLM 5.3, GLM Flash, GLM-5.4, Qwen4, Muse, Inkling; TP1 and TP2 lead/peer).
pub(super) struct Dflash2GqaSteps<'a> {
    layers: Vec<DflashConvLayer<'a>>,
    head: Option<SelectorHead<'a>>,
}

impl<'a> DraftSteps<'a> for Dflash2GqaSteps<'a> {
    fn score(&self) -> cuteafd_core::HeadScore {
        if self.head.is_some() { cuteafd_core::HeadScore::CandidateProbability }
        else { cuteafd_core::HeadScore::None }
    }
    fn is_peer(&self) -> bool { self.head.is_none() }
    fn supports_packed_depths(&self) -> bool { self.head.is_some() }
    fn rotary_axes(&self) -> usize { 1 }

    fn fuse(&self, drafter: &DflashDrafter<'a>, first: usize, rows: usize) -> Result<()> {
        dflash_fuse(drafter, first, rows)
    }

    fn write_context(&self, _drafter: &DflashDrafter<'a>, _context: &MlaContext<'a>, _layer: usize, _rows: usize) -> Result<()> {
        anyhow::bail!("GQA drafter has no MLA context")
    }

    fn write_gqa_context(&self, drafter: &DflashDrafter<'a>, context: &GqaContext<'a>, layer: usize, rows: usize) -> Result<()> {
        let a = drafter.layers.get(layer).context("draft layer outside the drafter")?.attention.gqa()?;
        let c = &drafter.cfg;
        let q_rows = c.heads * c.head_dim;
        // SAFETY: every buffer holds TAP_ROWS rows of its width; the stream orders the chain.
        unsafe {
            drafter.linear(drafter.fused_norm.buffer.ptr, &a.qkv, q_rows,
                context.kv.buffer.ptr, rows, c.hidden, 2 * c.kv_width())?;
            drafter.library.glm_dflash_qk_rope(context.kv.buffer.ptr, a.q_norm.buffer.ptr,
                a.k_norm.buffer.ptr, drafter.context_positions.buffer.ptr, context.slots.buffer.ptr,
                std::ptr::null_mut(), a.k_ring.buffer.ptr, a.v_ring.buffer.ptr, rows, 0, c.kv_heads,
                c.theta, c.eps, context.kv_cache, c.head_dim, drafter.stream)
        }
    }

    fn check_layer(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _layer: usize,
        _chunk: &MlaDraftCacheBatch) -> Result<()> {
        anyhow::bail!("GQA drafter has no MLA layers")
    }

    fn layer(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _layer: usize,
        _chunk: &MlaDraftCacheBatch) -> Result<()> {
        anyhow::bail!("GQA drafter has no MLA layers")
    }

    fn gqa_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, context: &GqaContext<'a>,
        layer: usize, sequences: usize, max_keys: usize) -> Result<()> {
        let c = &drafter.cfg;
        let (l, s) = (drafter.library, drafter.stream);
        let rows = sequences * c.block;
        let a = drafter.layers.get(layer).context("draft layer outside the drafter")?.attention.gqa()?;
        let attention = work.attention.gqa()?;
        let conv = self.layers.get(layer).context("DFlash2 conv layer missing")?;
        if layer == 0 {
            // SAFETY: workspace `h` and `n` cover `rows` rows on `s`.
            unsafe {
                l.glm_dflash_rmsnorm(work.h.buffer.ptr, drafter.layers[0].input_norm.buffer.ptr,
                    work.n.buffer.ptr, rows, c.hidden, c.eps, s)?;
            }
        }
        let conv_buf = conv.pre_attention(drafter, work, rows)?;
        // SAFETY: workspace and ring buffers cover `rows` rows on `s`.
        unsafe {
            drafter.linear(conv_buf.ptr, &a.qkv, 0, attention.qkv.buffer.ptr, rows, c.hidden, c.qkv_width())?;
            l.glm_dflash_qk_rope(attention.qkv.buffer.ptr, a.q_norm.buffer.ptr, a.k_norm.buffer.ptr,
                work.positions.buffer.ptr, std::ptr::null(), attention.q.buffer.ptr, attention.k.buffer.ptr,
                attention.v.buffer.ptr, rows, c.heads, c.kv_heads, c.theta, c.eps,
                cuteafd_core::WindowedPlaneKvLayout::Bf16, c.head_dim, s)?;
            l.glm_dflash_attention(attention.q.buffer.ptr, attention.k.buffer.ptr, attention.v.buffer.ptr,
                a.k_ring.buffer.ptr, a.v_ring.buffer.ptr, attention.tables.buffer.ptr,
                at(&attention.tables, sequences * 4), at(&attention.tables, 2 * sequences * 4),
                attention.attn.buffer.ptr, attention.scratch.buffer.ptr, sequences, c.block, c.heads, c.kv_heads,
                RING, max_keys, if c.row_window { c.window } else { 0 }, c.causal,
                1.0 / (c.head_dim as f32).sqrt(), context.kv_cache, c.head_dim, s)?;
            drafter.linear(attention.attn.buffer.ptr, &a.o, 0, work.delta.buffer.ptr,
                rows, c.heads * c.head_dim, c.hidden)?;
        }
        conv.post_attention_and_mlp(drafter, work, layer, rows)
    }

    fn forward_tp2(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        split: &GqaHeadSplit<'a, DflashDrafter<'a>>, input: Tp2Input<'_, 'a>) -> Result<()> {
        let Tp2Input::Gqa { positions, tables, sequences, max_keys } = input else {
            anyhow::bail!("GQA TP2 forward received non-GQA input");
        };
        let rows = sequences * drafter.cfg.block;
        let h = drafter.cfg.hidden;
        let elements = rows * h;
        let bytes = elements.checked_mul(2).context("draft TP2 reduction extent overflow")?;
        let layers = drafter.layers.len();
        let peer_work = split.peer.workspace.borrow();
        let pw = peer_work.as_ref().context("TP2 draft workspace not primed")?;
        let exchange = &split.exchange;
        let lead_rank = split.lead;
        let peer_rank = 1 - split.lead;
        if layers == 0 || bytes > exchange.slot_bytes() {
            // Multi-window (or degenerate 0-layer) fallback keeps the exact existing handshake.
            // SAFETY: lead residual and normalized arenas cover this admitted block.
            unsafe {
                drafter.library.glm_dflash_rmsnorm(work.h.buffer.ptr, drafter.layers[0].input_norm.buffer.ptr,
                    work.n.buffer.ptr, rows, h, drafter.cfg.eps, drafter.stream)?;
            }
            {
                let _peer = exchange.batch(peer_rank)?;
                split.peer.put(&pw.positions, bytes_of(positions))?;
                split.peer.put(&pw.attention.gqa()?.tables, bytes_of(tables))?;
            }
            exchange.push_to(lead_rank, DIRECT, work.h.buffer.ptr, pw.h.buffer.ptr, bytes)?;
            {
                let peer = exchange.batch(peer_rank)?;
                peer.wait(DIRECT)?;
                // SAFETY: peer residual and normalized arenas cover this admitted block.
                unsafe {
                    drafter.library.glm_dflash_rmsnorm(pw.h.buffer.ptr, split.peer.layers[0].input_norm.buffer.ptr,
                        pw.n.buffer.ptr, rows, h, drafter.cfg.eps, split.peer.stream)?;
                }
            }
            for index in 0..layers {
                self.tp2_attention_partial_gqa(drafter, work, index, sequences, max_keys)?;
                {
                    let _peer = exchange.batch(peer_rank)?;
                    split.peer.steps.tp2_attention_partial_gqa(&split.peer, pw, index, sequences, max_keys)?;
                }
                DflashDrafter::reduce_gqa(split, [work, pw], elements)?;
                self.tp2_ffn_partial(drafter, work, index, rows, split.reduced.buffer.ptr)?;
                {
                    let _peer = exchange.batch(peer_rank)?;
                    split.peer.steps.tp2_ffn_partial(&split.peer, pw, index, rows, split.peer_reduced.buffer.ptr)?;
                }
                DflashDrafter::reduce_gqa(split, [work, pw], elements)?;
                self.tp2_finish_layer(drafter, work, index, rows, split.reduced.buffer.ptr)?;
                {
                    let _peer = exchange.batch(peer_rank)?;
                    split.peer.steps.tp2_finish_layer(&split.peer, pw, index, rows, split.peer_reduced.buffer.ptr)?;
                }
            }
            exchange.signal(peer_rank, DIRECT)?;
            return exchange.wait(lead_rank, DIRECT);
        }
        // Single-window pipelined schedule:
        // - Batches per-rank launches into one `RankBatch` per half-layer (11 peer round trips vs 59).
        // - Defers each `DIRECT` slot-free ack wait until after the next half-layer's compute,
        //   overlapping 9 of 10 ack round-trips with GPU compute while keeping every `wait` strictly
        //   after its matching `push`/`signal` in host order and leaving zero pending flags on exit.
        let lead_recv = exchange.recv(lead_rank, 0)?;
        let peer_recv = exchange.recv(peer_rank, 0)?;
        ensure!(
            work.delta.buffer.device_id == exchange.device(lead_rank)
                && pw.delta.buffer.device_id == exchange.device(peer_rank)
                && work.delta.buffer.bytes >= bytes
                && pw.delta.buffer.bytes >= bytes
                && split.reduced.buffer.bytes >= bytes
                && split.peer_reduced.buffer.bytes >= bytes,
            "GQA TP2 reduction exceeds retained owners"
        );
        {
            let lead = exchange.batch(lead_rank)?;
            // SAFETY: lead residual and normalized arenas cover this admitted block.
            unsafe {
                drafter.library.glm_dflash_rmsnorm(work.h.buffer.ptr, drafter.layers[0].input_norm.buffer.ptr,
                    work.n.buffer.ptr, rows, h, drafter.cfg.eps, drafter.stream)?;
            }
            lead.push_to(DIRECT, work.h.buffer.ptr, pw.h.buffer.ptr, bytes)?;
            self.tp2_attention_partial_gqa(drafter, work, 0, sequences, max_keys)?;
            lead.push(0, work.delta.buffer.ptr, bytes)?;
        }
        {
            let peer = exchange.batch(peer_rank)?;
            split.peer.put(&pw.positions, bytes_of(positions))?;
            split.peer.put(&pw.attention.gqa()?.tables, bytes_of(tables))?;
            peer.wait(DIRECT)?;
            // SAFETY: peer residual and normalized arenas cover this admitted block.
            unsafe {
                drafter.library.glm_dflash_rmsnorm(pw.h.buffer.ptr, split.peer.layers[0].input_norm.buffer.ptr,
                    pw.n.buffer.ptr, rows, h, drafter.cfg.eps, split.peer.stream)?;
            }
            split.peer.steps.tp2_attention_partial_gqa(&split.peer, pw, 0, sequences, max_keys)?;
            peer.push(0, pw.delta.buffer.ptr, bytes)?;
        }
        let steps = 2 * layers;
        for step in 0..steps {
            let layer = step / 2;
            let is_ffn = step % 2 == 1;
            {
                let lead = exchange.batch(lead_rank)?;
                if step > 0 {
                    // Consumes previous step's peer `signal(DIRECT)` before reusing peer's slot 0.
                    lead.wait(DIRECT)?;
                    lead.push(0, work.delta.buffer.ptr, bytes)?;
                }
                lead.wait(0)?;
                lead.add(work.delta.buffer.ptr, lead_recv, split.reduced.buffer.ptr, elements)?;
                lead.signal(DIRECT)?;
                if !is_ffn {
                    self.tp2_ffn_partial(drafter, work, layer, rows, split.reduced.buffer.ptr)?;
                } else {
                    self.tp2_finish_layer(drafter, work, layer, rows, split.reduced.buffer.ptr)?;
                    if layer + 1 < layers {
                        self.tp2_attention_partial_gqa(drafter, work, layer + 1, sequences, max_keys)?;
                    }
                }
            }
            {
                let peer = exchange.batch(peer_rank)?;
                peer.wait(0)?;
                peer.add(pw.delta.buffer.ptr, peer_recv, split.peer_reduced.buffer.ptr, elements)?;
                if step + 1 < steps {
                    peer.signal(DIRECT)?;
                    if !is_ffn {
                        split.peer.steps.tp2_ffn_partial(&split.peer, pw, layer, rows, split.peer_reduced.buffer.ptr)?;
                    } else {
                        split.peer.steps.tp2_finish_layer(&split.peer, pw, layer, rows, split.peer_reduced.buffer.ptr)?;
                        split.peer.steps.tp2_attention_partial_gqa(&split.peer, pw, layer + 1, sequences, max_keys)?;
                    }
                    // Consumes lead's `signal(DIRECT)` above before reusing lead's slot 0.
                    peer.wait(DIRECT)?;
                    peer.push(0, pw.delta.buffer.ptr, bytes)?;
                } else {
                    split.peer.steps.tp2_finish_layer(&split.peer, pw, layer, rows, split.peer_reduced.buffer.ptr)?;
                    // Final handshake: confirms lead released slot 0 and signals peer finished layer N-1.
                    peer.wait(DIRECT)?;
                    peer.signal(DIRECT)?;
                }
            }
        }
        let lead = exchange.batch(lead_rank)?;
        lead.wait(DIRECT)
    }

    fn tp2_attention_partial_gqa(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        layer: usize, sequences: usize, max_keys: usize) -> Result<()> {
        let c = &drafter.cfg;
        let rows = sequences * c.block;
        let a = drafter.layers[layer].attention.gqa()?;
        let attention = work.attention.gqa()?;
        let DraftContext::Gqa(gqa) = &drafter.context else { anyhow::bail!("head-split GQA requires GQA context"); };
        let conv = self.layers.get(layer).context("DFlash2 conv layer missing")?;
        let conv_buf = conv.pre_attention(drafter, work, rows)?;
        // SAFETY: rank-local projections and KV share the checked local geometry.
        unsafe {
            drafter.linear(conv_buf.ptr, &a.qkv, 0, attention.qkv.buffer.ptr, rows, c.hidden, c.qkv_width())?;
            drafter.library.glm_dflash_qk_rope(attention.qkv.buffer.ptr, a.q_norm.buffer.ptr, a.k_norm.buffer.ptr,
                work.positions.buffer.ptr, std::ptr::null(), attention.q.buffer.ptr, attention.k.buffer.ptr,
                attention.v.buffer.ptr, rows, c.heads, c.kv_heads, c.theta, c.eps,
                cuteafd_core::WindowedPlaneKvLayout::Bf16, c.head_dim, drafter.stream)?;
            drafter.library.glm_dflash_attention(attention.q.buffer.ptr, attention.k.buffer.ptr, attention.v.buffer.ptr,
                a.k_ring.buffer.ptr, a.v_ring.buffer.ptr, attention.tables.buffer.ptr,
                at(&attention.tables, sequences * 4), at(&attention.tables, sequences * 8),
                attention.attn.buffer.ptr, attention.scratch.buffer.ptr, sequences, c.block, c.heads, c.kv_heads,
                RING, max_keys, if c.row_window { c.window } else { 0 }, c.causal,
                1.0 / (c.head_dim as f32).sqrt(), gqa.kv_cache, c.head_dim, drafter.stream)?;
            drafter.linear(attention.attn.buffer.ptr, &a.o, 0, work.delta.buffer.ptr, rows, c.heads * c.head_dim, c.hidden)
        }
    }

    fn tp2_ffn_partial(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        layer: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &drafter.cfg;
        let shared = &drafter.layers[layer];
        let conv = self.layers.get(layer).context("DFlash2 conv layer missing")?;
        let d = work.dflash()?;
        // SAFETY: reduced full-hidden attention feeds replicated convolution and rank-local MLP.
        unsafe {
            drafter.library.glm_dflash_conv_residual_norm(delta, d.dynamic.buffer.ptr, conv.attn_base.buffer.ptr,
                work.h.buffer.ptr, shared.post_norm.buffer.ptr, work.h.buffer.ptr, work.n.buffer.ptr,
                rows, c.block, c.hidden, c.group, c.eps, drafter.stream)?;
            drafter.linear(work.n.buffer.ptr, &conv.mlp_conv, 0, d.dynamic.buffer.ptr, rows, c.hidden, c.conv_width())?;
            drafter.library.glm_dflash_conv(work.n.buffer.ptr, d.dynamic.buffer.ptr, conv.mlp_base.buffer.ptr,
                d.conv.buffer.ptr, rows, c.block, c.hidden, c.group, drafter.stream)?;
            drafter.linear(d.conv.buffer.ptr, &shared.gate_up, 0, work.gate_up.buffer.ptr,
                rows, c.hidden, 2 * c.intermediate)?;
            drafter.library.glm_dflash_silu_mul(work.gate_up.buffer.ptr, work.act.buffer.ptr, rows, c.intermediate, drafter.stream)?;
            drafter.linear(work.act.buffer.ptr, &shared.down, 0, work.delta.buffer.ptr, rows, c.intermediate, c.hidden)
        }
    }

    fn tp2_finish_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        layer: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &drafter.cfg;
        let conv = self.layers.get(layer).context("DFlash2 conv layer missing")?;
        let next = drafter.layers.get(layer + 1).map_or(drafter.norm.buffer.ptr, |layer| layer.input_norm.buffer.ptr);
        // SAFETY: reduced full-hidden MLP and replicated residual/norm have matching extents.
        unsafe {
            drafter.library.glm_dflash_conv_residual_norm(delta, work.dflash()?.dynamic.buffer.ptr,
                conv.mlp_base.buffer.ptr, work.h.buffer.ptr, next, work.h.buffer.ptr, work.n.buffer.ptr,
                rows, c.block, c.hidden, c.group, c.eps, drafter.stream)
        }
    }

    fn head(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _sequences: usize)
        -> Result<Option<CuteafdDeviceBuffer>> {
        anyhow::bail!("DFlash2 GQA selector executes via run_head")
    }

    fn run_head(&self, drafter: &DflashDrafter<'a>, work: &mut Workspace<'a>, sequences: usize,
        packed_offsets: Option<&[u32]>, target_head: &HeadCall<'_>, serving: bool,
        landing_guard: &mut LandingDmaGuard<'a>) -> Result<HeadOutput> {
        self.head.as_ref().context("peer drafter cannot launch selection")?
            .run_head(drafter, work, sequences, packed_offsets, target_head, serving, landing_guard)
    }

    fn allocation_receipts(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        if let Some(head) = &self.head {
            head.allocation_receipts(inventory)?;
        }
        for (index, layer) in self.layers.iter().enumerate() {
            layer.allocation_receipts(inventory, index)?;
        }
        Ok(())
    }
}

impl<'a> DflashDrafter<'a> {
    /// Loads the drafter's weights from `file` (its safetensors bytes, see
    /// [`prefetch`]) and allocates `slots` ring contexts; draft steps take up
    /// to `max_sequences` sequences. `mask_row` is the target embedding of
    /// the mask token. `fp8_rows` is how the FP8 GEMMs run (their scratch serves
    /// it and the modes before it, see [`Self::set_draft_linear`]).
    #[allow(clippy::too_many_arguments)]
    pub fn load(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection, snapshot: &Path, file: Vec<u8>, stream: *mut c_void, slots: usize,
        max_sequences: usize, mask_row: Vec<u8>, row_window: bool, representation: GlmDraftRepresentation,
        scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>) -> Result<Self> {
        Self::load_with(library, programs, target_projection, snapshot, file, stream, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache,
            |device, name, bytes| weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, stream: *mut c_void, slots: usize, max_sequences: usize,
        mask_row: Vec<u8>, row_window: bool, representation: GlmDraftRepresentation,
        scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows,
        kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let config = DflashConfig::read(snapshot)?;
        Self::load_with_config(library, programs, target_projection, snapshot, &config, file, stream, slots,
            max_sequences, mask_row, row_window, representation, scales, fp8_rows, kv_cache, allocate)
    }

    /// A caller that already selected its programs and owner budget from this config
    /// must not reload config.json when installing the actual executor.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_config(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>,
        target_projection: TargetProjection, snapshot: &Path, config: &DflashConfig, file: Vec<u8>,
        stream: *mut c_void, slots: usize, max_sequences: usize, mask_row: Vec<u8>, row_window: bool,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows,
        kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        Self::load_rank(library, programs, target_projection, snapshot, config, Some(Rc::new(file)), stream,
            slots, max_sequences, mask_row, row_window, representation, scales, fp8_rows, kv_cache.into(), 0, 1, &mut allocate)
    }

    /// Header-only requests use the same immutable-weight traversal as `load_with`.
    /// `devices` are physical exchange devices; logical selector rank zero follows the head.
    pub fn arena_requests(snapshot: &Path, representation: GlmDraftRepresentation,
        devices: &[i32], head_rank: usize) -> Result<std::collections::BTreeMap<i32, Vec<(String, usize)>>> {
        ensure!(matches!(devices.len(), 1 | 2) && head_rank < devices.len()
            && devices.iter().all(|&id| id >= 0)
            && (devices.len() == 1 || devices[0] != devices[1]), "invalid DFlash arena devices/head rank");
        let mut requests = std::collections::BTreeMap::new();
        for rank in 0..devices.len() {
            let exchange_rank = if rank == 0 { head_rank } else { 1 - head_rank };
            requests.insert(devices[exchange_rank],
                weights::gqa_arena_requests(snapshot, representation, rank, devices.len())?);
        }
        Ok(requests)
    }

    /// Shared header-only MLA requests; all immutable weights live on the head
    /// device even when the mutable context cache is split across two devices.
    pub fn mla_arena_requests(snapshot: &Path, representation: GlmDraftRepresentation,
        device: i32) -> Result<std::collections::BTreeMap<i32, Vec<(String, usize)>>> {
        ensure!(device >= 0, "invalid MLA DFlash arena device");
        Ok(std::collections::BTreeMap::from([(device,
            weights::mla_arena_requests(snapshot, representation)?)]))
    }

    /// Reuses the target's peer exchange and cooperative streams; no extra transport owners.
    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>) -> Result<Self> {
        Self::load_tp2_on(library, programs, target_projection, snapshot, file, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache, exchange, 0)
    }

    /// The target head may live on either exchange rank; keep its selector local.
    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_on(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>, head_rank: usize) -> Result<Self> {
        Self::load_tp2_on_with(library, programs, target_projection, snapshot, file, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache, exchange, head_rank,
            |device, name, bytes| weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>,
        allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        Self::load_tp2_on_with(library, programs, target_projection, snapshot, file, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache, exchange, 0, allocate)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_on_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>, head_rank: usize,
        allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let config = DflashConfig::read(snapshot)?;
        Self::load_tp2_on_with_config(library, programs, target_projection, snapshot, &config, file,
            slots, max_sequences, mask_row, row_window, representation, scales, fp8_rows,
            kv_cache, exchange, head_rank, allocate)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_on_with_config(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, config: &DflashConfig, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>, head_rank: usize,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let kv_cache = kv_cache.into();
        ensure!(head_rank < 2 && library.cuda_get_device()? == exchange.device(head_rank),
            "invalid DFlash head rank or current device");
        let file = Rc::new(file);
        let mut lead = Self::load_rank(library, programs, target_projection, snapshot, config, Some(file.clone()), exchange.stream(head_rank), slots,
            max_sequences, mask_row.clone(), row_window, representation, scales, fp8_rows, kv_cache, 0, 2, &mut allocate)?;
        let device = Device { library, id: exchange.device(1 - head_rank) };
        let peer = device.own(|| Self::load_rank(library, programs, target_projection, snapshot, config, Some(file), exchange.stream(1 - head_rank), slots,
            max_sequences, mask_row, row_window, representation, scales, fp8_rows, kv_cache, 1, 2, &mut allocate).map(Box::new))?;
        let bytes = max_sequences * lead.cfg.block * lead.cfg.hidden * 2;
        lead.head_split = Some(GqaHeadSplit::new(peer, exchange, head_rank, bytes,
            [Tag::drafter_workspace("shared/dflash-reduce"), Tag::transport("shared/dflash-reduce")])?);
        Ok(lead)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_rank(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection, snapshot: &Path,
        config: &DflashConfig, file: Option<Rc<Vec<u8>>>, stream: *mut c_void, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: cuteafd_core::WindowedPlaneKvLayout,
        rank: usize, ranks: usize, allocate: &mut weights::WeightAllocator<'a, '_>) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("drafter");
        let source_cfg = DflashConfig { row_window, ..config.clone() };
        if target_projection == TargetProjection::Bf16 {
            source_cfg.require_bf16_head_supported()?;
        }
        let cfg = source_cfg.for_tp(ranks)?;
        let proj_shapes = match representation {
            GlmDraftRepresentation::Bf16Only => cfg.projection_shapes().to_vec(),
            GlmDraftRepresentation::Fp8Only => Vec::new(),
            GlmDraftRepresentation::Nvfp4W4a16 => cfg.bf16_projection_shapes(representation),
        };
        let projections = Self::load_projections_for(programs, &proj_shapes, cfg.block, max_sequences)?;
        let nvfp4_linear = if representation == GlmDraftRepresentation::Nvfp4W4a16 {
            let max_rows = cuteafd_ffi::draft_projection::batch_rows(
                TAP_ROWS, cfg.block, max_sequences, programs.capacities().decode_rows.unwrap_or(0),
            );
            Some(cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear::load(programs, max_rows)?)
        } else { None };
        let capacity = GlmDraftCapacity::new(slots, max_sequences, cfg.block)?;
        let layout = cfg.runtime_layout(representation, capacity)?;
        let physical = cuteafd_loader_plan::draft_physical::GlmDflashPhysicalLayout::read_tp_with_config(
            snapshot, &source_cfg, representation, capacity, library.sm_count()?, fp8_rows.code() as u8, kv_cache, rank, ranks)?;
        tracing::info!(rank, ranks, resident_bytes = physical.owners().iter()
            .map(|owner| owner.bytes).sum::<u64>(), resident_weight_bytes = physical.resident_weights().0,
            kv_cache = kv_cache.label(), "DFlash shared readiness inventory");
        ensure!(mask_row.len() == cfg.hidden * 2, "DFlash BF16 mask row has wrong hidden width");
        let checkpoint = match file {
            Some(file) => weights::Load::with_shared_prefetched_file(library, &snapshot.join("model.safetensors"), file)?,
            None => weights::Load::open(library, snapshot)?,
        }.with_allocator(allocate).with_row_order(weights::RowOrder::rope(&source_cfg));
        checkpoint.validate_gqa(&source_cfg, representation)?;
        let zeroed = |id: &str, tag: Tag| -> Result<Dev<'a>> {
            let allocation = DeviceAllocation::new(library, physical.owner_bytes(id)?, tag)?;
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        let fp8_workspace = layout.fp8_scratch.as_ref().map(|scratch| {
            let shapes: Vec<_> = scratch.shapes.iter().map(|shape|
                Ok((usize::try_from(shape.k)?, usize::try_from(shape.n)?))).collect::<Result<_>>()?;
            fp8_linear::scratch_rows(library, scratch.rows, &shapes, fp8_rows)
        }).transpose()?;
        let weights = weights::gqa_weight_recipe_with_kind(&source_cfg, rank, ranks,
            |name, shape| checkpoint.tensor(name, shape),
            |parts, cols, axis, kind| {
                let storage = cuteafd_loader_plan::draft_representation::gqa_matrix_storage(representation, kind);
                checkpoint.matrix_with_storage(parts, cols, axis, rank, ranks, storage, scales, stream)
            })?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut conv_layers = Vec::with_capacity(weights.layers.len());
        for (l, weight) in weights.layers.into_iter().enumerate() {
            conv_layers.push(DflashConvLayer {
                attn_conv: weight.attn_conv, attn_base: weight.attn_base,
                mlp_conv: weight.mlp_conv, mlp_base: weight.mlp_base,
            });
            layers.push(DraftLayer {
                input_norm: weight.input_norm, post_norm: weight.post_norm,
                attention: DraftAttention::Gqa(GqaAttention { qkv: weight.qkv,
                    q_norm: weight.q_norm, k_norm: weight.k_norm, o: weight.o,
                    k_ring: zeroed(&format!("layer.{l}.k_ring"), Tag::drafter_kv("shared/dflash-rings"))?,
                    v_ring: zeroed(&format!("layer.{l}.v_ring"), Tag::drafter_kv("shared/dflash-rings"))?,
                }),
                gate_up: weight.gate_up, down: weight.down,
            });
        }
        let steps = Dflash2GqaSteps {
            layers: conv_layers,
            head: weights.selector.map(|(projection, predecessor, successor)| SelectorHead {
                projection, predecessor, successor, top_k: 16,
            }),
        };
        tracing::info!(?representation, context_slots = slots, max_batch_sequences = max_sequences,
            own_weight_bytes = physical.resident_weights().0, max_load_staging = layout.weights.max_load_staging,
            "DFlash single-copy storage admitted; vocabulary head borrowed from target");
        Ok(Self {
            library,
            stream,
            slots,
            max_sequences,
            fc: weights.fc, steps: Box::new(steps), projections, nvfp4_linear,
            hidden_norm: weights.hidden_norm, norm: weights.norm,
            layers,
            taps: zeroed("taps", Tag::drafter_workspace("shared/dflash-taps"))?,
            fused: zeroed("fused", Tag::drafter_workspace("shared/dflash-context-update"))?,
            fused_norm: zeroed("fused_norm", Tag::drafter_workspace("shared/dflash-context-update"))?,
            context_positions: zeroed("context_positions", Tag::drafter_workspace("shared/dflash-context-update"))?,
            context: DraftContext::Gqa(GqaContext {
                graph_profile: None,
                kv: zeroed("context.kv", Tag::drafter_workspace("shared/dflash-context-update"))?,
                slots: zeroed("context.slots", Tag::drafter_workspace("shared/dflash-context-update"))?,
                kv_cache,
                spans: RingSpans::new(slots, RING),
            }),
            mask_row,
            target_projection, workspace: RefCell::new(None),
            startup_primed: Cell::new(false), trace_features: Cell::new(false), policy_scores: Cell::new(false),
            representation,
            fp8_workspace,
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "glm-dflash")?,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
            head_mode: Cell::new(DraftHead::Exact),
            fp8_rows: Cell::new(fp8_rows),
            fp8_admitted: fp8_rows,
            physical: Some(physical), head_split: None,
            valid_vocab: cfg.vocab,
            cfg,
        })
    }

    /// Called inside the one admitted `device.own` callback, before target weights.
    /// Programs and headers are checked before the exact arenas are allocated.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn load_mla(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        program_namespace: &str, snapshot: &Path, stream: *mut c_void,
        layout: MlaDraftRuntimeLayout,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows,
        split: Option<context_split::ContextOwner<'a>>) -> Result<Self> {
        Self::load_mla_with(library, programs, target_projection, program_namespace, snapshot, stream, layout,
            representation, scales, fp8_rows, split,
            |device, name, bytes| weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_mla_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        program_namespace: &str, snapshot: &Path, stream: *mut c_void,
        layout: MlaDraftRuntimeLayout,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, split: Option<context_split::ContextOwner<'a>>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let _scope = cuteafd_ffi::memory_ledger::scope("drafter");
        let native = MlaDflashConfig::read(snapshot)?;
        let admitted_source = if layout.complete_fp8_body() {
            ensure!(representation == GlmDraftRepresentation::Fp8Only, "complete MLA body requires FP8 representation");
            native.complete_fp8_runtime_layout(layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, fp8_rows.code() as u8, layout.cache_format())?
        } else {
            native.runtime_layout(representation, layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, fp8_rows.code() as u8, layout.cache_format())?
        };
        ensure!(admitted_source.with_context_split(layout.context_split())? == layout && layout.context_split() == split.is_some(),
            "MLA draft checkpoint/runtime differs from admitted immutable layout");
        let cfg = DflashConfig::mla(&native);
        let proj_shapes = match representation {
            GlmDraftRepresentation::Bf16Only => vec![
                (cfg.hidden, 2 * cfg.intermediate), (cfg.intermediate, cfg.hidden),
                (cfg.hidden * cfg.taps.len(), cfg.hidden), (cfg.hidden, cfg.conv_width()),
                (cfg.hidden, cfg.rank),
            ],
            GlmDraftRepresentation::Fp8Only => Vec::new(),
            GlmDraftRepresentation::Nvfp4W4a16 => anyhow::bail!("NVFP4 W4A16 drafter requires standard GQA DFlash2"),
        };
        let projections = Self::load_projections_for(programs, &proj_shapes, cfg.block,
            layout.capacity().max_batch_sequences)?;
        let load = weights::Load::open(library, snapshot)?.with_allocator(&mut allocate);
        load.validate(native.tensor_shapes())?;
        let layer_programs = native.windows.iter().map(|window| -> Result<_> {
            let window = match window { Some(1024) => MlaDraftWindow::CausalSliding1024,
                Some(4096) => MlaDraftWindow::Sliding4096, None => MlaDraftWindow::Full,
                _ => anyhow::bail!("unsupported checkpoint MLA draft window") };
            let program = if layout.complete_fp8_body() {
                MlaDraft::load_fp8_weights(programs, program_namespace, window, layout.cache_format())?
            } else { MlaDraft::load(programs, program_namespace, window, layout.cache_format())? };
            ensure!(program.max_context() >= layout.program().context
                && program.splits() == layout.program().splits
                && program.scratch_bytes() == layout.program().scratch,
                "MLA draft program differs from admitted scratch/context");
            Ok(program)
        }).collect::<Result<Vec<_>>>()?;
        let mut owners = MlaDraftStorage::allocate(library, layout.clone())?.into_owners()?;
        use weights::MlaMatrix;
        let weights = cuteafd_loader_plan::draft_physical::mla_weight_recipe_with_attention(&native,
            |parts| load.tensor_parts(parts),
            |parts, cols| load.matrix(parts, cols, representation == GlmDraftRepresentation::Fp8Only, scales, stream),
            |parts, cols| if layout.complete_fp8_body() {
                load.mla_fp8_matrix(parts, cols, scales, stream).map(MlaMatrix::Fp8)
            } else { load.concat(parts, cols).map(MlaMatrix::Bf16) },
            |name| if layout.complete_fp8_body() {
                let (uk, uv) = load.mla_fp8_absorb(name, native.mla.heads, native.mla.nope,
                    native.mla.value, native.mla.kv_rank, scales, stream)?;
                Ok((MlaMatrix::Fp8(uk), MlaMatrix::Fp8(uv)))
            } else {
                let (uk, uv) = load.absorb(name, native.mla.heads, native.mla.nope,
                    native.mla.value, native.mla.kv_rank, stream)?;
                Ok((MlaMatrix::Bf16(uk), MlaMatrix::Bf16(uv)))
            })?;
        drop(load);
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut conv_layers = Vec::with_capacity(cfg.layers);
        for (index, weight) in weights.layers.into_iter().enumerate() {
            let (qkv_a, sqkv) = weight.qkv_a.into_parts();
            let (q_b, sqb) = weight.q_b.into_parts();
            let (uk, suk) = weight.uk.into_parts();
            let (uv, suv) = weight.uv.into_parts();
            let (output, so) = weight.output.into_parts();
            let fp8_scales = if layout.complete_fp8_body() {
                Some([sqkv.context("MLA qkv scale missing")?, sqb.context("MLA query scale missing")?,
                    suk.context("MLA UK scale missing")?, suv.context("MLA UV scale missing")?, so.context("MLA output scale missing")?])
            } else { None };
            conv_layers.push(DflashConvLayer {
                attn_conv: weight.attn_conv, attn_base: weight.attn_base,
                mlp_conv: weight.mlp_conv, mlp_base: weight.mlp_base,
            });
            layers.push(DraftLayer {
                input_norm: weight.input_norm, post_norm: weight.post_norm,
                attention: DraftAttention::Mla(MlaAttention { qkv_a,
                    q_norm: weight.q_norm, kv_norm: weight.kv_norm, q_b,
                    uk, uv, output, fp8_scales,
                    cache: owners.take(&format!("layer.{index}.cache"))?,
                    page_table: owners.take(&format!("layer.{index}.page_table"))?,
                }),
                gate_up: weight.gate_up, down: weight.down,
            });
        }
        let workspace = Workspace::admitted_mla(library, &cfg, layout.capacity().max_batch_sequences, target_projection, &layout, &mut owners)?;
        let AttentionWorkspace::Mla(attention) = &workspace.attention else { unreachable!() };
        library.copy_h2d(draft_view(attention.inverse_frequencies.buffer, 0,
            native.rotary.inv_freq.len() * 4)?, bytes_of(&native.rotary.inv_freq))?;
        let steps = Dflash2MlaSteps {
            programs: layer_programs,
            layers: conv_layers,
            head: SelectorHead {
                projection: weights.selector.0, predecessor: weights.selector.1,
                successor: weights.selector.2, top_k: native.selector_top_k,
            },
        };
        let result = Self { library, stream, slots: layout.capacity().context_slots,
            max_sequences: layout.capacity().max_batch_sequences,
            fc: weights.fc, steps: Box::new(steps), physical: None, head_split: None, projections, nvfp4_linear: None,
            hidden_norm: weights.hidden_norm, norm: weights.norm, layers,
            taps: owners.take("taps")?, fused: owners.take("fused")?, fused_norm: owners.take("fused_norm")?,
            context_positions: owners.take("context_positions")?,
            context: DraftContext::Mla(MlaContext { cfg: native, state: RefCell::new(MlaPagedState::new(&layout)?),
                split, layout, slots: owners.take("context_slots")? }),
            mask_row: Vec::new(), target_projection, workspace: RefCell::new(Some(workspace)),
            startup_primed: Cell::new(false), trace_features: Cell::new(false), policy_scores: Cell::new(false),
            representation,
            fp8_workspace: if representation == GlmDraftRepresentation::Fp8Only { Some(owners.take("fp8_scratch")?) } else { None },
            head_mode: Cell::new(DraftHead::Exact), fp8_rows: Cell::new(fp8_rows), fp8_admitted: fp8_rows,
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "mla-dflash")?, valid_vocab: cfg.vocab, cfg,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
        };
        owners.finish()?;
        Ok(result)
    }
}
