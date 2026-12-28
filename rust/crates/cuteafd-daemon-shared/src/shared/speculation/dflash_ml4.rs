//! Mistral Large 4's bundled mtp_dspark drafter (whole 64-head and TP2 32-head/rank)
//! behind the shared [`DraftSteps`] interface.
use super::*;
use crate::shared::memory::receipts::Inventory;
use crate::shared::speculation::weights;
use cuteafd_ffi::mla_draft::{Ml4ContextProjection, Ml4Draft, Ml4DraftBatch, Ml4DraftWeights};
use cuteafd_loader_plan::formats::dflash::{
    MlaDflashConfig, MlaDraftCacheBatch, MlaDraftCacheRequest, MlaDraftPacking, MlaDraftRuntimeLayout,
};

struct Ml4MarkovHead<'a> {
    softcap: f32,
    embedding: Dev<'a>,
    joint_w: Dev<'a>,
    joint_b: Dev<'a>,
    output: Dev<'a>,
    norms: Dev<'a>,
    workspace: Dev<'a>,
    rank: usize,
}

/// Mistral Large 4's bundled mtp_dspark steps: canonical K16 TMA context FC,
/// `Ml4Draft` producer/attention/output, plain pre-norm SwiGLU layers,
/// position-specific mask rows, and softcap + RNN Markov head (or peer on TP2 rank 1).
pub(super) struct Ml4Steps<'a> {
    context_fc: Ml4ContextProjection<'a>,
    programs: Vec<Ml4Draft<'a>>,
    /// Position-specific mask rows `[block - 1, hidden]` BF16 (`None` on TP2 peer).
    mask_rows: Option<Dev<'a>>,
    /// Recurrent Markov head (`None` on TP2 peer).
    head: Option<Ml4MarkovHead<'a>>,
}

impl<'a> Ml4Steps<'a> {
    fn mla<'d>(drafter: &'d DflashDrafter<'a>, layer: usize) -> Result<&'d MlaAttention<'a>> {
        match &drafter.layers.get(layer).context("draft layer outside the drafter")?.attention {
            DraftAttention::Mla(attention) => Ok(attention),
            DraftAttention::Gqa(_) => anyhow::bail!("ML4 draft layer mismatch"),
        }
    }

    fn mla_work<'d>(work: &'d Workspace<'a>) -> Result<&'d MlaWorkspace<'a>> {
        match &work.attention {
            AttentionWorkspace::Mla(attention) => Ok(attention),
            AttentionWorkspace::Gqa(_) => anyhow::bail!("ML4 draft workspace mismatch"),
        }
    }

    fn weights(a: &MlaAttention<'_>) -> Ml4DraftWeights {
        Ml4DraftWeights {
            wq: a.qkv_a.buffer, unit_scale: a.q_norm.buffer, kv_a_norm: a.kv_norm.buffer,
            wkv_a: a.q_b.buffer, uk: a.uk.buffer, uv: a.uv.buffer, wo: a.output.buffer,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn batch(context: &MlaContext<'_>, layer: &MlaAttention<'_>, work: &MlaWorkspace<'_>,
        program: &Ml4Draft<'_>, rows: usize, requests: usize, page_table_width: usize,
        x: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        slots: CuteafdDeviceBuffer, positions: CuteafdDeviceBuffer) -> Ml4DraftBatch {
        Ml4DraftBatch {
            rows, requests, page_table_width,
            cache_pages: layer.cache.buffer.bytes / (64 * program.cache_format().record_bytes()),
            active_splits: program.splits(),
            attention_scale: context.cfg.attention_scale(),
            x, slots, positions, cos_sin: work.inverse_frequencies.buffer,
            cache: layer.cache.buffer, page_table: layer.page_table.buffer,
            lengths: work.lengths.buffer, query_offsets: work.query_offsets.buffer,
            query: work.query.buffer, attention: work.attention.buffer,
            lse: work.lse.buffer, output,
            producer_scratch: work.scratch.buffer,
            attention_scratch: work.scratch.buffer,
            output_scratch: work.scratch.buffer,
        }
    }

    fn context_batch(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>,
        work: &Workspace<'a>, layer: usize, offset: usize, rows: usize) -> Result<Ml4DraftBatch> {
        let a = Self::mla(drafter, layer)?;
        let attention = Self::mla_work(work)?;
        let program = self.programs.get(layer).context("ML4 draft program missing")?;
        let views = context.layout.context_views(offset, rows)?;
        Ok(Self::batch(context, a, attention, program, rows, 0, 0,
            bind_draft_view(drafter.fused_norm.buffer, &views[0])?, work.delta.buffer,
            bind_draft_view(context.slots.buffer, &views[1])?,
            bind_draft_view(drafter.context_positions.buffer, &views[2])?))
    }
}

impl<'a> DraftSteps<'a> for Ml4Steps<'a> {
    fn score(&self) -> cuteafd_core::HeadScore { cuteafd_core::HeadScore::None }
    fn token_only(&self) -> bool { self.head.is_some() }
    fn is_peer(&self) -> bool { self.head.is_none() }
    fn rotary_axes(&self) -> usize { 1 }

    fn fuse(&self, drafter: &DflashDrafter<'a>, first: usize, rows: usize) -> Result<()> {
        ensure!(rows > 0 && first.checked_add(rows).is_some_and(|end| end <= TAP_ROWS),
            "draft context projection tap extent");
        let (h, width) = (drafter.cfg.hidden, drafter.cfg.taps.len() * drafter.cfg.hidden);
        let x = draft_view(drafter.taps.buffer, first * width * 2, rows * width * 2)?;
        let out = draft_view(drafter.fused.buffer, 0, rows * h * 2)?;
        let DraftWeight::Bf16(weight) = &drafter.fc else {
            anyhow::bail!("ML4 context FC requires BF16 weights");
        };
        self.context_fc.launch(x, weight.buffer, out, rows, drafter.stream)?;
        // SAFETY: checked tap/output views and admitted norm weight on the drafter's stream.
        unsafe {
            drafter.library.glm_dflash_rmsnorm(drafter.fused.buffer.ptr, drafter.hidden_norm.buffer.ptr,
                drafter.fused_norm.buffer.ptr, rows, h, drafter.cfg.eps, drafter.stream)
        }
    }

    fn check_context(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>, rows: usize) -> Result<()> {
        let workspace = drafter.workspace.borrow();
        let w = workspace.as_ref().context("MLA draft requires admitted workspace")?;
        for layer in 0..drafter.layers.len() {
            let a = Self::mla(drafter, layer)?;
            let program = self.programs.get(layer).context("ML4 draft program missing")?;
            let weights = Self::weights(a);
            for offset in (0..rows).step_by(64) {
                let chunk_rows = (rows - offset).min(64);
                let batch = self.context_batch(drafter, context, w, layer, offset, chunk_rows)?;
                program.check_produce(weights, batch)?;
            }
        }
        Ok(())
    }

    fn write_context(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>, layer: usize, rows: usize) -> Result<()> {
        let workspace = drafter.workspace.borrow();
        let w = workspace.as_ref().context("MLA draft requires admitted workspace")?;
        let a = Self::mla(drafter, layer)?;
        let program = self.programs.get(layer).context("ML4 draft program missing")?;
        let weights = Self::weights(a);
        for offset in (0..rows).step_by(64) {
            let chunk_rows = (rows - offset).min(64);
            let batch = self.context_batch(drafter, context, w, layer, offset, chunk_rows)?;
            program.produce(weights, batch, drafter.stream)?;
        }
        Ok(())
    }

    fn prepare_block_input(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, sequences: usize) -> Result<()> {
        let Some(masks) = &self.mask_rows else { return Ok(()); };
        // Position-specific masks (mtp_dspark): block row k > 0 of every sequence is
        // mask_embedding[k - 1], replacing the placeholder token's embedding.
        let DraftContext::Mla(context) = &drafter.context else { anyhow::bail!("position-specific masks require MLA") };
        let bytes = (drafter.cfg.block - 1) * drafter.cfg.hidden * 2;
        for i in 0..sequences {
            let to = bind_draft_view(work.h.buffer, &context.layout.mask_view(i)?)?;
            // SAFETY: both ranges are checked views of live owners; the drafter stream orders them.
            unsafe { drafter.library.copy_d2d_async(to, masks.buffer, bytes, drafter.stream)?; }
        }
        Ok(())
    }

    fn check_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize,
        chunk: &MlaDraftCacheBatch) -> Result<()> {
        let DraftContext::Mla(context) = &drafter.context else { anyhow::bail!("MLA draft context mismatch") };
        let a = Self::mla(drafter, layer)?;
        let attention = Self::mla_work(work)?;
        let program = self.programs.get(layer).context("ML4 draft program missing")?;
        let chunk_rows = chunk.positions.len();
        let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
        let batch = Self::batch(context, a, attention, program, chunk_rows, chunk.lengths.len(),
            chunk.page_table_width, block_input(work, &views[0])?, bind_draft_view(work.delta.buffer, &views[1])?,
            attention.slots.buffer, attention.positions.buffer);
        program.check_launch(Self::weights(a), batch)?;
        Ok(())
    }

    fn layer(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _layer: usize,
        _chunk: &MlaDraftCacheBatch) -> Result<()> {
        anyhow::bail!("ML4 dSpark layers execute full-batch FFN via mla_layer")
    }

    fn mla_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize, rows: usize,
        chunks: &[MlaDraftCacheBatch]) -> Result<()> {
        let DraftContext::Mla(context) = &drafter.context else { anyhow::bail!("MLA draft context mismatch") };
        let c = &drafter.cfg;
        let (l, s, h, inter, eps) = (drafter.library, drafter.stream, c.hidden, c.intermediate, c.eps);
        let shared = &drafter.layers[layer];
        if layer == 0 {
            // SAFETY: workspace `h` and `n` cover `rows` rows on `s`.
            unsafe { l.glm_dflash_rmsnorm(work.h.buffer.ptr, shared.input_norm.buffer.ptr, work.n.buffer.ptr, rows, h, eps, s)?; }
        }
        ensure!(block_input(work, &context.layout.block_views(0, 1)?[0])?.ptr == work.n.buffer.ptr,
            "MLA draft body differs from admitted input backing");
        self.tp2_attention_partial_mla(drafter, work, context, layer, chunks)?;
        let next = drafter.layers.get(layer + 1).map_or(drafter.norm.buffer.ptr, |n| n.input_norm.buffer.ptr);
        // h += attn; n = ffn_norm(h); h += w2(silu(w1 n) * w3 n); n = next norm(h).
        // SAFETY: workspace buffers and weights cover `rows` rows on `s`.
        unsafe {
            l.glmf_dspark_add_rmsnorm(work.h.buffer.ptr, work.delta.buffer.ptr, shared.post_norm.buffer.ptr,
                work.h.buffer.ptr, work.n.buffer.ptr, rows, h, eps, s)?;
            drafter.linear(work.n.buffer.ptr, &shared.gate_up, 0, work.gate_up.buffer.ptr, rows, h, 2 * inter)?;
            l.glm_dflash_silu_mul(work.gate_up.buffer.ptr, work.act.buffer.ptr, rows, inter, s)?;
            drafter.linear(work.act.buffer.ptr, &shared.down, 0, work.delta.buffer.ptr, rows, inter, h)?;
            l.glmf_dspark_add_rmsnorm(work.h.buffer.ptr, work.delta.buffer.ptr, next,
                work.h.buffer.ptr, work.n.buffer.ptr, rows, h, eps, s)
        }
    }

    fn forward_tp2(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        split: &GqaHeadSplit<'a, DflashDrafter<'a>>, input: Tp2Input<'_, 'a>) -> Result<()> {
        let Tp2Input::Mla { context, lead_batches, sequences } = input else {
            anyhow::bail!("ML4 TP2 forward received non-MLA input");
        };
        let rows = sequences.len() * drafter.cfg.block;
        let h = drafter.cfg.hidden;
        let peer_work = split.peer.workspace.borrow();
        let pw = peer_work.as_ref().context("TP2 MLA draft workspace not primed")?;
        let DraftContext::Mla(peer_context) = &split.peer.context else {
            anyhow::bail!("TP2 MLA peer has non-MLA context");
        };
        // Preflight peer frontiers and every layer/chunk before mutating either cache.
        let requests = sequences.iter().map(|seq| MlaDraftCacheRequest {
            slot: seq.slot, position: seq.position, valid_from: seq.valid_from,
        }).collect::<Vec<_>>();
        let peer_batches = {
            let state = peer_context.state.borrow();
            let mut all = Vec::with_capacity(split.peer.layers.len());
            for index in 0..split.peer.layers.len() {
                let chunks = state.block_batches(index, &requests, &[], false)?;
                for chunk in &chunks {
                    split.peer.steps.check_layer(&split.peer, pw, index, chunk)?;
                }
                all.push(chunks);
            }
            all
        };
        // SAFETY: lead residual and normalized arenas cover this admitted block.
        unsafe {
            drafter.library.glm_dflash_rmsnorm(work.h.buffer.ptr, drafter.layers[0].input_norm.buffer.ptr,
                work.n.buffer.ptr, rows, h, drafter.cfg.eps, drafter.stream)?;
        }
        split.exchange.push_to(split.lead, DIRECT, work.h.buffer.ptr, pw.h.buffer.ptr, rows * h * 2)?;
        split.exchange.wait(1 - split.lead, DIRECT)?;
        split.peer.device.run(|| {
            // SAFETY: peer residual and normalized arenas cover this admitted block.
            unsafe {
                drafter.library.glm_dflash_rmsnorm(pw.h.buffer.ptr, split.peer.layers[0].input_norm.buffer.ptr,
                    pw.n.buffer.ptr, rows, h, drafter.cfg.eps, split.peer.stream)
            }
        })?;
        for index in 0..drafter.layers.len() {
            let layer_span = drafter.timing.begin("layer", Some(index), rows, drafter.stream)?;
            self.tp2_attention_partial_mla(drafter, work, context, index, &lead_batches[index])?;
            split.peer.device.run(|| split.peer.steps.tp2_attention_partial_mla(&split.peer, pw, peer_context, index, &peer_batches[index]))?;
            DflashDrafter::reduce_gqa(split, [work, pw], rows * h)?;
            self.tp2_ffn_partial(drafter, work, index, rows, split.reduced.buffer.ptr)?;
            split.peer.device.run(|| split.peer.steps.tp2_ffn_partial(&split.peer, pw, index, rows, split.peer_reduced.buffer.ptr))?;
            DflashDrafter::reduce_gqa(split, [work, pw], rows * h)?;
            self.tp2_finish_layer(drafter, work, index, rows, split.reduced.buffer.ptr)?;
            split.peer.device.run(|| split.peer.steps.tp2_finish_layer(&split.peer, pw, index, rows, split.peer_reduced.buffer.ptr))?;
            drafter.timing.end(layer_span, drafter.stream)?;
        }
        split.exchange.signal(1 - split.lead, DIRECT)?;
        split.exchange.wait(split.lead, DIRECT)
    }

    fn tp2_attention_partial_mla(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        context: &MlaContext<'a>, layer: usize, chunks: &[MlaDraftCacheBatch]) -> Result<()> {
        let a = Self::mla(drafter, layer)?;
        let attention = Self::mla_work(work)?;
        let program = self.programs.get(layer).context("ML4 draft program missing")?;
        let weights = Self::weights(a);
        for chunk in chunks {
            drafter.put(&attention.positions, bytes_of(&chunk.positions))?;
            drafter.put(&attention.slots, bytes_of(&chunk.slots))?;
            drafter.put(&attention.lengths, bytes_of(&chunk.lengths))?;
            drafter.put(&attention.query_offsets, bytes_of(&chunk.query_offsets))?;
            drafter.put(&a.page_table, bytes_of(&chunk.page_table))?;
            let chunk_rows = chunk.positions.len();
            let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
            let batch = Self::batch(context, a, attention, program, chunk_rows, chunk.lengths.len(),
                chunk.page_table_width, block_input(work, &views[0])?, bind_draft_view(work.delta.buffer, &views[1])?,
                attention.slots.buffer, attention.positions.buffer);
            program.launch(weights, batch, drafter.stream)?;
        }
        Ok(())
    }

    fn tp2_ffn_partial(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        layer: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &drafter.cfg;
        let shared = &drafter.layers[layer];
        // SAFETY: reduced full-hidden attention feeds replicated residual/norm and rank-local SwiGLU MLP.
        unsafe {
            drafter.library.glmf_dspark_add_rmsnorm(work.h.buffer.ptr, delta, shared.post_norm.buffer.ptr,
                work.h.buffer.ptr, work.n.buffer.ptr, rows, c.hidden, c.eps, drafter.stream)?;
            drafter.linear(work.n.buffer.ptr, &shared.gate_up, 0, work.gate_up.buffer.ptr,
                rows, c.hidden, 2 * c.intermediate)?;
            drafter.library.glm_dflash_silu_mul(work.gate_up.buffer.ptr, work.act.buffer.ptr,
                rows, c.intermediate, drafter.stream)?;
            drafter.linear(work.act.buffer.ptr, &shared.down, 0, work.delta.buffer.ptr, rows, c.intermediate, c.hidden)
        }
    }

    fn tp2_finish_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>,
        layer: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &drafter.cfg;
        let next = drafter.layers.get(layer + 1).map_or(drafter.norm.buffer.ptr, |layer| layer.input_norm.buffer.ptr);
        // SAFETY: reduced full-hidden MLP and replicated residual/norm have matching extents.
        unsafe {
            drafter.library.glmf_dspark_add_rmsnorm(work.h.buffer.ptr, delta, next,
                work.h.buffer.ptr, work.n.buffer.ptr, rows, c.hidden, c.eps, drafter.stream)
        }
    }

    fn head(&self, _drafter: &DflashDrafter<'a>, _work: &Workspace<'a>, _sequences: usize)
        -> Result<Option<CuteafdDeviceBuffer>> {
        anyhow::bail!("ML4 RNN Markov head executes via run_head")
    }

    fn run_head(&self, drafter: &DflashDrafter<'a>, work: &mut Workspace<'a>, sequences: usize,
        _packed_offsets: Option<&[u32]>, target_head: &HeadCall<'_>, serving: bool,
        _landing_guard: &mut LandingDmaGuard<'a>) -> Result<HeadOutput> {
        let markov = self.head.as_ref().context("peer drafter cannot launch selection")?;
        let (l, s, c) = (drafter.library, drafter.stream, &drafter.cfg);
        let rows = sequences * c.block;
        let head_span = drafter.timing.begin("head_topk", None, rows, s)?;
        drafter.launch_target_head(work, target_head, work.n.buffer.ptr, rows, serving)?;
        // The target's soft cap on the base logits, then the recurrent Markov
        // head draws every block row greedily (its bias is not capped).
        // SAFETY: admitted logits and Markov weights/workspace survive `s`.
        unsafe {
            l.cuda_logits_softcap_f32_async(work.head()?.logits.buffer.ptr, rows, c.vocab, c.vocab, markov.softcap, s)?;
        }
        drafter.timing.end(head_span, s)?;
        let markov_span = drafter.timing.begin("markov", None, rows, s)?;
        // SAFETY: admitted logits, hidden, Markov weights and workspace survive `s`.
        unsafe {
            l.ml4_dspark_markov(work.head()?.logits.buffer.ptr, work.n.buffer.ptr, markov.embedding.buffer.ptr,
                markov.joint_w.buffer.ptr, markov.joint_b.buffer.ptr, markov.output.buffer.ptr,
                markov.norms.buffer.ptr, work.head()?.anchors.buffer.ptr, work.head()?.tokens.buffer.ptr,
                markov.workspace.buffer.ptr, sequences, c.block, c.vocab, markov.rank, c.hidden, s)?;
        }
        drafter.timing.end(markov_span, s)?;
        Ok(HeadOutput { drafted: sequences * c.drafts(), scores: None })
    }

    fn allocation_receipts(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        if let Some(masks) = &self.mask_rows {
            masks.inventory(inventory, "mask_rows")?;
        }
        if let Some(head) = &self.head {
            head.workspace.inventory(inventory, "markov_workspace")?;
            for (name, owner) in [("embedding", &head.embedding), ("joint_w", &head.joint_w),
                ("joint_b", &head.joint_b), ("output", &head.output), ("norms", &head.norms)] {
                owner.inventory(inventory, &format!("head.{name}"))?;
            }
        }
        Ok(())
    }
}

impl<'a> DflashDrafter<'a> {
    /// Mistral Large 4's bundled mtp_dspark on the shared MLA block-draft path,
    /// called inside the admitted `device.own` callback like [`Self::load_mla`].
    /// `source(name)` selects a BF16 rectangle of the target checkpoint (the drafter
    /// ships under `mtp_dspark.*`); `embedding`/head stay the target's. Plain
    /// pre-norm layers (attention_norm, MLA, ffn_norm, SwiGLU), position-specific
    /// mask rows, the target's soft-capped head and the RNN Markov head.
    #[allow(clippy::too_many_arguments)]
    pub fn load_ml4(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32, stream: *mut c_void,
        layout: MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>) -> Result<Self> {
        Self::load_ml4_with(library, programs, target_projection, native, target, softcap, stream, layout, source,
            |device, name, bytes| weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_ml4_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32, stream: *mut c_void,
        layout: MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let (drafter, reduced) = Self::load_ml4_rank(library, programs, target_projection, native, target, softcap,
            stream, layout, source, &mut allocate)?;
        ensure!(reduced.is_none(), "whole mtp_dspark must not allocate a TP2 reduction buffer");
        Ok(drafter)
    }

    /// Two-GPU tensor-parallel mtp_dspark (32 heads and half dense FFN per rank,
    /// RNN Markov head and masks on GPU0, reusing the target's peer exchange).
    #[allow(clippy::too_many_arguments)]
    pub fn load_ml4_tp2_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32,
        layouts: [MlaDraftRuntimeLayout; 2],
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>,
        exchange: Rc<PeerExchange<'a>>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        ensure!(native.kind == cuteafd_core::coordinator_programs::MlaDraftKind::Ml4DsparkTp2
            && library.cuda_get_device()? == exchange.device(0),
            "load_ml4_tp2 requires Ml4DsparkTp2 on the lead exchange device");
        let [lead_layout, peer_layout] = layouts;
        let (mut lead, lead_reduced) = Self::load_ml4_rank(library, programs, target_projection, native.clone(),
            target, softcap, exchange.stream(0), lead_layout, source, &mut allocate)?;
        let lead_reduced = lead_reduced.context("ML4 TP2 lead reduced buffer missing")?;
        let device = Device { library, id: exchange.device(1) };
        let peer_pair = device.own(|| {
            let (peer, reduced) = Self::load_ml4_rank(library, programs, target_projection, native,
                target, softcap, exchange.stream(1), peer_layout, source, &mut allocate)?;
            Ok((Box::new(peer), reduced.context("ML4 TP2 peer reduced buffer missing")?))
        })?;
        let (peer_box, peer_red) = peer_pair.into_inner();
        let peer_reduced = device.own(|| Ok(peer_red))?;
        let peer = device.own(|| Ok(peer_box))?;
        lead.head_split = Some(GqaHeadSplit::from_buffers(peer, exchange, 0, lead_reduced, peer_reduced)?);
        Ok(lead)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_ml4_rank(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32, stream: *mut c_void,
        layout: MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>,
        allocate: &mut weights::WeightAllocator<'a, '_>) -> Result<(Self, Option<Dev<'a>>)> {
        use cuteafd_core::coordinator_programs::MlaDraftKind;
        use crate::shared::experts::rtx::dense::{DenseLoad, Finish};
        let _scope = cuteafd_ffi::memory_ledger::scope("drafter");
        ensure!(native.kind == layout.kind() && native.kind.is_ml4(),
            "load_ml4 takes the mtp_dspark draft kind");
        let tp2 = layout.kind() == MlaDraftKind::Ml4DsparkTp2;
        let expected_layout = match layout.tp2_rank() {
            Some(rank) => native.ml4_tp2_runtime_layout(rank, layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, layout.cache_format())?,
            None => native.runtime_layout(GlmDraftRepresentation::Bf16Only, layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, 0, layout.cache_format())?,
        };
        ensure!(expected_layout == layout,
            "mtp_dspark checkpoint/runtime differs from admitted immutable layout");
        let cfg = DflashConfig::mla(&native);
        let projections = Self::load_projections_for(programs,
            &[(cfg.hidden, 2 * cfg.intermediate), (cfg.intermediate, cfg.hidden)],
            cfg.block, layout.capacity().max_batch_sequences)?;
        let context_fc = Ml4ContextProjection::load(programs)?;
        let mut owners = MlaDraftStorage::allocate_with(library, layout.clone(), allocate)?.into_owners()?;
        let dense = DenseLoad::mount(library);
        // Destination owners and source rectangles both come from the admitted recipe.
        for weight in layout.weight_destinations().iter().filter(|w| w.packing == MlaDraftPacking::UnitScale) {
            let owner = owners.owners.get(&weight.owner).context("draft weight owner missing")?;
            library.copy_h2d(owner.buffer, &weight.pack(&mut |_, _| unreachable!("synthetic unit scale"))?)?;
        }
        weights::mla_weights_into(&dense, layout.weight_destinations(), &native.mla,
            |name| Ok(owners.owners.get(name).context("draft weight owner missing")?.buffer), source, stream)?;
        let tensor = |owners: &mut AdmittedBuffers<Dev<'a>>, name: &str, shape: &[usize]| -> Result<Dev<'a>> {
            let id = format!("weight.{name}");
            let recipe = layout.weight_destinations().iter().find(|w| w.owner == id)
                .context("draft tensor destination missing")?;
            ensure!(recipe.shape == shape, "draft tensor shape differs from recipe: {name}");
            owners.take(&id)
        };
        let (h, inter, heads) = (cfg.hidden, cfg.intermediate, native.mla.heads);
        let (nope, v, c) = (native.mla.nope, native.mla.value, native.mla.kv_rank);
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut layer_programs = Vec::with_capacity(cfg.layers);
        for index in 0..cfg.layers {
            let p = format!("backbone.layers.{index}");
            let a = format!("{p}.attention");
            let program = if tp2 { Ml4Draft::load_tp2(programs, layout.cache_format())? }
                else { Ml4Draft::load(programs, layout.cache_format())? };
            ensure!(program.max_context() >= layout.program().context && program.splits() == layout.program().splits
                && program.scratch_bytes() == layout.program().scratch,
                "mtp_dspark draft program differs from admitted scratch/context");
            layer_programs.push(program);
            layers.push(DraftLayer {
                input_norm: tensor(&mut owners, &format!("{p}.attention_norm.weight"), &[h])?,
                post_norm: tensor(&mut owners, &format!("{p}.ffn_norm.weight"), &[h])?,
                attention: DraftAttention::Mla(MlaAttention {
                    qkv_a: tensor(&mut owners, &format!("{a}.wq.weight"), &[heads * (nope + native.mla.rope), h])?,
                    q_norm: owners.take(&format!("weight.{a}.unit_scale"))?,
                    kv_norm: tensor(&mut owners, &format!("{a}.kv_a_norm.weight"), &[c])?,
                    q_b: tensor(&mut owners, &format!("{a}.wkv_a_with_mqa.weight"), &[c + native.mla.rope, h])?,
                    uk: owners.take(&format!("weight.{a}.wkv_b.weight.uk"))?,
                    uv: owners.take(&format!("weight.{a}.wkv_b.weight.uv"))?,
                    output: tensor(&mut owners, &format!("{a}.wo.weight"), &[h, heads * v])?,
                    fp8_scales: None,
                    cache: owners.take(&format!("layer.{index}.cache"))?,
                    page_table: owners.take(&format!("layer.{index}.page_table"))?,
                }),
                gate_up: DraftWeight::Bf16(owners.take(&format!("weight.{p}.feed_forward.w1.weight.gate_up"))?),
                down: DraftWeight::Bf16(tensor(&mut owners, &format!("{p}.feed_forward.w2.weight"), &[h, inter])?),
            });
        }
        let reduced = if tp2 { Some(owners.take("reduced")?) } else { None };
        let workspace = Workspace::admitted_mla(library, &cfg, layout.capacity().max_batch_sequences, target_projection, &layout, &mut owners)?;
        let AttentionWorkspace::Mla(attention) = &workspace.attention else { unreachable!() };
        // The draft's FP32 cos|sin table (YaRN, no LeRoPE) in the producer's rotary slot.
        let table = target.rope_table(&vec![0.0; native.mla.rope / 2], layout.program().context)?;
        library.copy_h2d(draft_view(attention.inverse_frequencies.buffer, 0, table.len() * 4)?, bytes_of(&table))?;
        let (head, mask_rows) = if layout.has_head() {
            let rank = native.markov_rank;
            let output = tensor(&mut owners, "autoregressive_head.output.weight", &[cfg.vocab, rank])?;
            let norms = owners.take("markov_norms")?;
            dense.finish(Finish::RowNorms { source: output.buffer, norms: norms.buffer, rows: cfg.vocab, cols: rank }, stream)?;
            let markov_workspace = owners.take("markov_workspace")?;
            ensure!(markov_workspace.buffer.bytes >= library.ml4_dspark_markov_workspace(
                layout.capacity().max_batch_sequences, cfg.block)?, "mtp_dspark Markov workspace below its native size");
            let masks = tensor(&mut owners, "backbone.mask_embedding", &[cfg.block - 1, h])?;
            (Some(Ml4MarkovHead { softcap,
                embedding: tensor(&mut owners, "autoregressive_head.embedding.weight", &[cfg.vocab, rank])?,
                joint_w: tensor(&mut owners, "autoregressive_head.joint_proj.weight", &[3 * rank, h + 2 * rank])?,
                joint_b: tensor(&mut owners, "autoregressive_head.joint_proj.bias", &[3 * rank])?,
                output, norms, workspace: markov_workspace, rank }), Some(masks))
        } else {
            (None, None)
        };
        let steps = Ml4Steps { context_fc, programs: layer_programs, mask_rows, head };
        let result = Self { library, stream,
            slots: layout.capacity().context_slots, max_sequences: layout.capacity().max_batch_sequences,
            fc: DraftWeight::Bf16(tensor(&mut owners, "backbone.target_projection.weight", &[h, cfg.taps.len() * h])?),
            steps: Box::new(steps), physical: None, head_split: None, projections, nvfp4_linear: None,
            hidden_norm: tensor(&mut owners, "backbone.target_norm.weight", &[h])?,
            norm: tensor(&mut owners, "backbone.final_norm.weight", &[h])?,
            layers,
            taps: owners.take("taps")?, fused: owners.take("fused")?, fused_norm: owners.take("fused_norm")?,
            context_positions: owners.take("context_positions")?,
            context: DraftContext::Mla(MlaContext { cfg: native, state: RefCell::new(MlaPagedState::new(&layout)?),
                split: None, layout, slots: owners.take("context_slots")? }),
            mask_row: Vec::new(), target_projection, workspace: RefCell::new(Some(workspace)),
            startup_primed: Cell::new(false), trace_features: Cell::new(false), policy_scores: Cell::new(false),
            representation: GlmDraftRepresentation::Bf16Only, fp8_workspace: None,
            head_mode: Cell::new(DraftHead::Exact), fp8_rows: Cell::new(fp8_linear::Fp8Rows::default()),
            fp8_admitted: fp8_linear::Fp8Rows::default(),
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "ml4-dspark")?, valid_vocab: cfg.vocab, cfg,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
        };
        // SAFETY: absorption/norms launches were queued on this live stream above.
        unsafe { library.cuda_stream_synchronize(stream)?; }
        owners.finish()?;
        Ok((result, reduced))
    }
}
