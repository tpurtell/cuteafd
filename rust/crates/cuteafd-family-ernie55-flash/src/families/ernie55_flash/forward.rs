//! Ordinary target projection chains. No DSA substitute and no scheduler
//! registration. Per-unit owners must retain scratch across asynchronous calls.
use super::projections::ProjectionScratch;
use super::{
    StepPhase,
    cache::{CacheRank, HcaBatch},
    mla::{MlaNative, AttentionUnit},
    native::{HcaOperands, NativeTarget, TargetHead},
    projections::RankProjections,
};
use crate::shared::{
    memory::device::{Device, Stream},
    peer_split::PeerExchange,
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::ErnieTargetOps};

pub(super) fn view(buffer: Buffer, offset: usize) -> Result<Buffer> {
    ensure!(offset < buffer.bytes, "ERNIE row slice extent");
    Ok(Buffer {
        ptr: buffer.ptr.wrapping_byte_add(offset),
        bytes: buffer.bytes - offset,
        ..buffer
    })
}

/// Gather four mHC copies from either a target shard or the whole lead's
/// independently admitted draft table.
pub(super) unsafe fn embed_table(table: Buffer, width: usize, tokens: Buffer, residual: Buffer,
    rows: usize, stream: &Stream<'_>) -> Result<()> {
    ensure!(matches!(width, 2048 | 4096) && (1..=4096).contains(&rows)
        && table.bytes == 201216 * width * 2 && tokens.bytes >= rows * 4
        && residual.bytes >= rows * 4 * width * 2
        && [table, tokens, residual].iter().all(|b| b.device_id == stream.device.id),
        "ERNIE embedding table extent/device");
    stream.device.run(|| unsafe {
        stream.device.library.cuda_embed_gather_bf16_async(
            table.ptr, 201216, width, tokens.ptr, std::ptr::null(), rows, 4,
            std::ptr::null(), residual.ptr, stream.raw)
    })
}

/// Per-device ordinary producers. Projection scratch is lane-local and
/// serialized; persistent rank weights live behind `RankProjections`.
pub struct Forward<'w, 'a> {
    pub weights: &'w RankProjections<'a>,
    pub native: &'w NativeTarget<'a>,
    device: Device<'a>,
    rowwise: ErnieTargetOps<'a>,
    live_block: super::block::LiveBlock<'a>,
    query: cuteafd_ffi::programs::BoundProgram<'a>,
    query_rows: usize,
    mla: MlaNative<'a>,
    rank: usize,
    ranks: usize,
}

pub struct HcaInput {
    pub q_down: Buffer,
    pub q_latent: Buffer,
    pub q_raw: Buffer,
    pub query: Buffer,
    pub kv: Buffer,
    pub compress_kv: Buffer,
    pub compress_gate: Buffer,
    pub positions: Buffer,
    pub phase: Buffer,
}
pub struct HcaMetadata {
    pub sequence_ids: Buffer,
    pub compressed_pages: Buffer,
    pub compressor: Buffer,
    pub swa_write_slots: Buffer,
    pub swa_read_slots: Buffer,
}
pub struct HcaOutput {
    /// Already VHA-mixed and inverse-target-YaRN rotated.
    pub mixed: Buffer,
    pub q_latent: Buffer,
    pub group_in: Buffer,
    pub group_out: Buffer,
    pub grouped: Buffer,
    pub gate_logits: Buffer,
    pub gated: Buffer,
    /// TP1 BF16, TP2 F32 partial before collective and egress.
    pub output: Buffer,
}
pub struct FfnBuffers {
    pub gate: Buffer,
    pub up: Buffer,
    pub activated: Buffer,
    pub output: Buffer,
}

impl<'w, 'a> Forward<'w, 'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weights: &'w RankProjections<'a>,
        native: &'w NativeTarget<'a>,
        device: Device<'a>,
        rank: usize,
        ranks: usize,
        rows: usize,
        decode_rows: usize,
        programs: &cuteafd_ffi::programs::Programs<'a>,
        cfg: &cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig,
        format: cuteafd_core::MlaKvLayout,
        context_split: bool,
    ) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "ERNIE forward rank");
        let rowwise = device.run(|| device.library.ernie_target_ops())?;
        // Candidate E2 DSA worker owns the forward query producer too. This
        // resolves its real ABI, not a second local HCA implementation.
        let query = super::block::load_query(device, programs, ranks, rows)?;
        let mut strides = cfg.mla_layers().into_iter()
            .filter(|&layer| cfg.mla_owner(layer, ranks) == Some(rank))
            .map(|layer| weights.layout(&format!("model.layers.{layer}.self_attn.kv_a_proj_with_mqa"))
                .map(|l| l.shape[0]));
        let stride = strides.next().ok_or_else(|| anyhow::anyhow!("ERNIE rank has no MLA layer"))??;
        for other in strides {
            ensure!(other? == stride, "ERNIE MLA checkpoint stride must be uniform on the rank");
        }
        let mla = device.run(|| MlaNative::load(programs, rows, decode_rows, native.context(), format, stride, context_split))?;
        Ok(Self {
            weights,
            native,
            device,
            rowwise,
            live_block: super::block::LiveBlock::new(),
            query,
            query_rows: rows,
            mla,
            rank,
            ranks,
        })
    }

    pub(super) fn missing_native_live(&self, programs: &cuteafd_ffi::programs::Programs<'a>) -> Vec<String> {
        let mut missing = self.native.missing_live(programs);
        missing.extend(self.mla.missing_live(programs));
        missing.extend(self.live_block.missing_live(programs, self.ranks));
        missing
    }

    /// Bind only after the complete family live ABI and owner probe passes.
    pub(super) fn bind_native_live(&self, programs: &cuteafd_ffi::programs::Programs<'a>) -> Result<()> {
        self.device.run(|| {
            self.native.bind_live(programs)?;
            self.mla.bind_live(programs)?;
            self.live_block.bind(programs, self.ranks)
        })
    }

    /// # Safety
    /// Caller has admitted every captured consumer, including shared
    /// projections, and retains the section header through graph retirement.
    pub(super) unsafe fn with_native_live<T>(&self, header: Buffer,
        work: impl FnOnce() -> Result<T>) -> Result<T> {
        let step_header = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(header)?;
        let ptr = step_header.live_rows_ptr();
        unsafe { self.native.with_live(ptr, || self.mla.with_live(ptr, ||
            self.weights.with_live(step_header, || self.live_block.scoped(header, work)))) }
    }

    fn target_block(&self, phase: StepPhase) -> super::block::BlockOps<'_, 'a> {
        super::block::BlockOps { weights: self.weights, native: self.native, device: self.device, rowwise: &self.rowwise, live: Some(&self.live_block),
            query: &self.query, rank: self.rank, ranks: self.ranks, rows: self.query_rows, phase, namespace: "model.layers" }
    }

    /// # Safety
    /// All views are retained on this stream, tokens are valid vocabulary IDs.
    /// TP2 holds equal BF16 column shards. Each local gather writes its
    /// four mHC copies contiguously before the pair interleaves rank halves.
    pub unsafe fn embed(
        &self,
        tokens: Buffer,
        residual: Buffer,
        rows: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            self.rank < self.ranks
                && rows > 0
                && rows <= 4096
                && tokens.bytes >= rows * 4
                && residual.bytes >= rows * 4 * (4096 / self.ranks) * 2
                && [tokens.device_id, residual.device_id, stream.device.id]
                    .iter()
                    .all(|&id| id == self.device.id),
            "ERNIE embedding extent/device"
        );
        let table = self.weights.tensor("model.embed_tokens.weight")?;
        let width = 4096 / self.ranks;
        ensure!(table.bytes == 201216 * width * 2, "ERNIE native embedding shard extent");
        // SAFETY: same retained table, valid IDs and four output copies.
        unsafe { embed_table(table, width, tokens, residual, rows, stream) }
    }

    /// Native MLA KV-A is projected with its physical stride (576 BF16
    /// original or 640 compact/derived), then consumed by the corresponding
    /// candidate rank-pack ABI, which reads only columns [0,576).
    /// # Safety
    /// Retain the input and projected row-strided destination through pack.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_kv_a(
        &self,
        layer: usize,
        rows: usize,
        phase: StepPhase,
        x: Buffer,
        out: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<usize> {
        let stem = format!("model.layers.{layer}.self_attn.kv_a_proj_with_mqa");
        let l = self.weights.layout(&stem)?;
        ensure!(
            l.logical_outputs == 576 && matches!(l.shape[0], 576 | 640) && !l.partial,
            "ERNIE MLA KV-A ABI stride"
        );
        unsafe {
            self.weights.project(&stem, rows, phase, x, out, scratch, stream)?;
        }
        Ok(l.shape[0])
    }

    pub fn mla_native(&self) -> &MlaNative<'a> { &self.mla }

    /// Full native whole-owned MLA attention, including both cache producers,
    /// exact DSA, absorbed attention, VHA, gate and native output projection.
    /// Same entry for prefill and decode; width is a covering scan extent,
    /// not a kernel selection policy.
    ///
    /// # Safety
    /// Stage metadata was uploaded from this ordinary batch; all earlier
    /// visible records are initialized. The caller orders the layer against
    /// the shared unit chain and retains the cache, weights and row views.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_attention(
        &self,
        layer: usize,
        owned_layer: usize,
        rows: usize,
        step_phase: StepPhase,
        width: usize,
        table_stride: usize,
        x: Buffer,
        output: Buffer,
        cache: &CacheRank<'_>,
        phase: Buffer,
        unit: &AttentionUnit<'_>,
        scratch: Option<&ProjectionScratch<'_>>,
    ) -> Result<()> {
        unsafe {
            self.mla_pre_select(layer, owned_layer, rows, step_phase, x, cache, phase, unit, scratch)?;
            self.mla_select(owned_layer, rows, step_phase, width, table_stride, cache, unit)?;
            self.mla_post_select(layer, owned_layer, rows, step_phase, output, cache, unit, scratch)
        }
    }

    /// Rank-local MLA pre-selector operations (`q_a`, `kv_a`, `rank_pack`,
    /// `q_b`, `q_absorb`, `index_project`, `index_post`), safe for capture.
    ///
    /// # Safety
    /// All metadata planes (`positions`, `slots`, `sequence_ids`, `pages`)
    /// are pre-uploaded on `unit.stream()`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_pre_select(
        &self,
        layer: usize,
        owned_layer: usize,
        rows: usize,
        step_phase: StepPhase,
        x: Buffer,
        cache: &CacheRank<'_>,
        phase: Buffer,
        unit: &AttentionUnit<'_>,
        scratch: Option<&ProjectionScratch<'_>>,
    ) -> Result<()> {
        let stream = unit.stream();
        let a = format!("model.layers.{layer}.self_attn");
        let i = format!("{a}.core_attention.indexer");
        let b = |name| unit.buffer(name);
        let bms = self.mla.format().is_bms();
        let (slots, kv, index) = if cache.context_rank().is_some() {
            (b("pack_slots")?, b("packed_mla")?, b("packed_index")?)
        } else {
            let (kv, index) = cache.mla_banks(owned_layer)?;
            (b("slots")?, kv, index)
        };
        ensure!(cache.mla_format() == self.mla.format() && unit.context() == self.mla.context()
            && stream.device.id == self.device.id && rows > 0 && rows <= self.query_rows
            && phase.bytes >= self.mla.context() * 64 * 4, "ERNIE MLA rank geometry");
        ensure!(self.weights.layout(&format!("{a}.kv_a_proj_with_mqa"))?.shape[0] == self.mla.stride(),
            "ERNIE MLA KV-A stride differs from bound producer");
        let t = |suffix: &str| self.weights.tensor(&format!("{a}.{suffix}"));
        self.device.run(|| unsafe {
            self.weights.project(&format!("{a}.q_a_proj"), rows, step_phase, x, b("q_a")?, scratch, stream)?;
            self.mla_kv_a(layer, rows, step_phase, x, b("kv_a")?, scratch, stream)?;
            let (q_w, kv_w) = (t("q_a_layernorm.weight")?, t("kv_a_layernorm.weight")?);
            if bms {
                // BMS pages (RFC #402 C4): the pre-pass leaves BF16 latent and RoPE rows, and the
                // open-page writer stores the records and stages the rows of each open page; the
                // latent rows stay for this layer's launch-row seals.
                self.mla.bms_latent([b("q_a")?, b("kv_a")?, q_w, kv_w, b("positions")?, phase, b("q_c")?,
                    b("bms_latent")?, b("bms_rope")?], rows, stream)?;
                // Under ContextSplit the owner writes both parity banks after the release
                // handshake (`context::attend`), not inside this captured section.
                if cache.context_rank().is_none() {
                    cache.bms_open_write(owned_layer, [b("bms_latent")?, b("bms_rope")?, b("bms_slots")?, b("staging_slots")?],
                        rows, stream)?;
                }
            } else {
                self.mla.rank_pack([b("q_a")?, b("kv_a")?, q_w, kv_w, b("positions")?, slots, phase, b("q_c")?, kv],
                    rows, stream)?;
            }
            self.weights.project(&format!("{a}.q_b_proj"), rows, step_phase, b("q_c")?, b("q_b")?, scratch, stream)?;
            self.mla.row_launch("ernie55_mla_q_absorb", [
                b("q_b")?, t("kv_b_proj.uk")?, b("positions")?, phase, b("query")?,
            ], rows, stream)?;
            self.mla.row_launch("ernie55_index_project", [
                x, b("q_c")?, self.weights.tensor(&format!("{i}.wq_b.weight"))?,
                self.weights.tensor(&format!("{i}.wk.weight"))?,
                self.weights.tensor(&format!("{i}.weights_proj.weight"))?,
                b("iq")?, b("ik")?, b("iw")?,
            ], rows, stream)?;
            self.mla.row_launch("ernie55_index_post", [
                b("iq")?, b("ik")?, b("iw")?, self.weights.tensor(&format!("{i}.k_norm.weight"))?,
                self.weights.tensor(&format!("{i}.k_norm.bias"))?,
                b("positions")?, slots, phase, b("index_query")?, b("index_weights")?, index,
            ], rows, stream)
        })
    }

    /// Dynamic-width index selection outside graph capture.
    ///
    /// # Safety
    /// Follows `mla_pre_select` on `unit.stream()` for matching `owned_layer`/`rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_select(
        &self,
        owned_layer: usize,
        rows: usize,
        phase: StepPhase,
        width: usize,
        table_stride: usize,
        cache: &CacheRank<'_>,
        unit: &AttentionUnit<'_>,
    ) -> Result<()> {
        let (_, index) = cache.mla_banks(owned_layer)?;
        unsafe { self.mla_select_from(index, rows, phase, width, table_stride, unit) }
    }

    pub(super) unsafe fn mla_select_from(&self, index: Buffer, rows: usize, phase: StepPhase, width: usize,
        table_stride: usize, unit: &AttentionUnit<'_>) -> Result<()> {
        let stream = unit.stream();
        let b = |name| unit.buffer(name);
        self.device.run(|| unsafe {
            self.mla.select([
                b("index_query")?, b("index_weights")?, index, b("positions")?, b("sequence_ids")?,
                b("pages")?, b("logits")?, b("prefix")?, b("values")?, b("indices")?,
                b("values_alt")?, b("indices_alt")?, b("selected")?, b("lengths")?,
            ], rows, phase, width, table_stride, stream)
        })
    }

    /// Rank-local MLA post-selector operations (`attention..o_proj`), safe for capture.
    ///
    /// # Safety
    /// Follows `mla_select` on `unit.stream()` for matching `layer`/`rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mla_post_select(
        &self,
        layer: usize,
        owned_layer: usize,
        rows: usize,
        phase: StepPhase,
        output: Buffer,
        cache: &CacheRank<'_>,
        unit: &AttentionUnit<'_>,
        scratch: Option<&ProjectionScratch<'_>>,
    ) -> Result<()> {
        let (kv, _) = cache.mla_banks(owned_layer)?;
        unsafe {
            self.mla_attend_from(layer, kv, rows, phase, unit)?;
            self.mla_finish(layer, rows, phase, unit.buffer("latent")?, output, unit, scratch)
        }
    }

    pub(super) unsafe fn mla_attend_from(&self, layer: usize, kv: Buffer, rows: usize, phase: StepPhase,
        unit: &AttentionUnit<'_>) -> Result<()> {
        let stream = unit.stream();
        let b = |name| unit.buffer(name);
        let sink = self.weights.tensor(&format!("model.layers.{layer}.self_attn.core_attention.softmax_offset"))?;
        self.device.run(|| unsafe {
            self.mla.attention([b("query")?, kv, b("selected")?, b("lengths")?, sink,
                b("latent")?, b("lse")?, b("attn_scratch")?], rows, phase, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn mla_finish(&self, layer: usize, rows: usize, phase: StepPhase, latent: Buffer, output: Buffer,
        unit: &AttentionUnit<'_>, scratch: Option<&ProjectionScratch<'_>>) -> Result<()> {
        let stream = unit.stream();
        let a = format!("model.layers.{layer}.self_attn");
        let b = |name| unit.buffer(name);
        let t = |suffix: &str| self.weights.tensor(&format!("{a}.{suffix}"));
        self.device.run(|| unsafe {
            self.mla.row_launch("ernie55_mla_uv", [latent, t("kv_b_proj.uv")?, b("uv")?], rows, stream)?;
            self.native.vha_partial(true, b("uv")?, t("vha_postmix_U")?, b("vha")?, rows, stream)?;
            self.native.mla_vha_apply([b("uv")?, t("vha_postmix_V")?, b("vha")?, b("mixed")?], rows, stream)?;
            self.weights.project(&format!("{a}.gate_proj"), rows, phase, b("q_c")?, b("gate_logits")?, scratch, stream)?;
            self.native.output_gate(true, [b("mixed")?, b("gate_logits")?, b("gated")?], rows, stream)?;
            self.weights.project(&format!("{a}.o_proj"), rows, phase, b("gated")?, output, scratch, stream)
        })
    }

    /// # Safety
    /// Scratch/inputs belong to this unit and survive the queued producer and
    /// E2 HCA operation. `positions` address the same absolute phase table.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hca_input(
        &self,
        layer: usize,
        rows: usize,
        phase: StepPhase,
        context: usize,
        x: Buffer,
        b: &HcaInput,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let a = format!("model.layers.{layer}.self_attn");
        self.device.run(|| unsafe {
            self.target_block(phase).query(layer, rows, context, x, b.q_down, b.q_latent, b.q_raw, b.query,
                b.positions, b.phase, scratch, stream)?;
            // SWA E2 owns KV norm + rotation + native record packing. Compressor
            // E2 owns its independent norm and phase after pooling.
            self.weights.project(
                &format!("{a}.linear_kv_proj"),
                rows,
                phase,
                x,
                b.kv,
                scratch,
                stream,
            )?;
            self.weights.project(
                &format!("{a}.core_attention.compressor.linear_wkv"),
                rows,
                phase,
                x,
                b.compress_kv,
                scratch,
                stream,
            )?;
            self.weights.project(
                &format!("{a}.core_attention.compressor.linear_wgate"),
                rows,
                phase,
                x,
                b.compress_gate,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// `meta` is the uploaded device representation of the batch at `(rows, table_stride)`
    /// with the same absolute positions as `input`. Cache readers own the views.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hca_read_extent(
        &self,
        layer: usize,
        hca_index: usize,
        input: &HcaInput,
        meta: &HcaMetadata,
        rows: usize,
        phase: StepPhase,
        table_stride: usize,
        cache: &CacheRank<'_>,
        out: Buffer,
        lse: Buffer,
        attn_scratch: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let a = format!("model.layers.{layer}.self_attn");
        let cp = format!("{a}.core_attention.compressor");
        let (pending_kv, pending_score) = cache.pending_planes(hca_index)?;
        cache.check_stage_rows(rows)?;
        self.device.run(|| unsafe {
            self.native.hca(
                HcaOperands {
                    swa_projection: input.kv,
                    swa_norm: self.weights.tensor(&format!("{a}.kv_layernorm.weight"))?,
                    phase: input.phase,
                    positions: input.positions,
                    swa_write_slots: meta.swa_write_slots,
                    swa_cache: cache.swa_bank(hca_index)?,
                    compress_kv: input.compress_kv,
                    compress_gate: input.compress_gate,
                    ape: self.weights.tensor(&format!("{cp}.ape"))?,
                    compress_norm: self.weights.tensor(&format!("{cp}.norm.weight"))?,
                    meta: meta.compressor,
                    pending_kv,
                    pending_score,
                    compressed_cache: cache.compressed_bank(hca_index)?,
                    query: input.query,
                    sequence_ids: meta.sequence_ids,
                    compressed_pages: meta.compressed_pages,
                    swa_read_slots: meta.swa_read_slots,
                    sink: self
                        .weights
                        .tensor(&format!("{a}.core_attention.attn_sink"))?,
                    out,
                    lse,
                    scratch: attn_scratch,
                },
                rows,
                phase,
                table_stride,
                stream,
            )
        })
    }

    /// # Safety
    /// `meta` is the uploaded device representation of `batch`, with the same
    /// absolute positions as `input`; this layer's unit is ordered after its
    /// previous unit by the shared prefill chain. Cache readers own the views.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hca_read(
        &self,
        layer: usize,
        hca_index: usize,
        input: &HcaInput,
        meta: &HcaMetadata,
        batch: &HcaBatch,
        cache: &CacheRank<'_>,
        out: Buffer,
        lse: Buffer,
        attn_scratch: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        unsafe {
            self.hca_read_extent(
                layer,
                hca_index,
                input,
                meta,
                batch.positions.len(),
                StepPhase::from_prefill(batch.prefill),
                batch.table_stride,
                cache,
                out,
                lse,
                attn_scratch,
                stream,
            )
        }
    }

    /// # Safety
    /// Projection views, metadata and cache are live on the rank's retained
    /// stream. Ordinary decode calls immediately; speculative verify passes
    /// the accepted per-span ends after all target readers finish.
    pub(super) unsafe fn commit_hca(&self, layer: usize, ordinal: usize, projections: [Buffer;2],
        meta: Buffer, rows: usize, swa: &[(i32,i32)], cache: &CacheRank<'_>, stream: &Stream<'_>) -> Result<()> {
        let ape = self.weights.tensor(&format!("model.layers.{layer}.self_attn.core_attention.compressor.ape"))?;
        let (kv, score) = cache.pending_planes(ordinal)?;
        ensure!(stream.device.id == self.device.id && [projections[0], projections[1], meta, ape, kv, score].iter()
            .all(|b| b.device_id == self.device.id), "ERNIE HCA commit rank");
        self.device.run(|| unsafe {
            self.native.commit_hca([projections[0], projections[1], ape, meta, kv, score], rows, stream)?;
            cache.commit_swa(ordinal, swa, stream)
        })
    }

    /// # Safety
    /// Retained final mHC residual and head feature output on the device.
    pub unsafe fn head_features(
        &self,
        rows: usize,
        residual: Buffer,
        collapsed: Buffer,
        features: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        self.device.run(|| unsafe {
            self.native.head_features(
                [
                    residual,
                    self.weights.tensor("model.mhc_contract.hc_head_fn")?,
                    self.weights.tensor("model.mhc_contract.hc_head_scale")?,
                    self.weights.tensor("model.mhc_contract.hc_head_base")?,
                    self.weights.tensor("model.norm.weight")?,
                    collapsed,
                    features,
                ],
                rows,
                stream,
            )
        })
    }

    /// # Safety
    /// F32 logits from this native BF16 vocabulary shard are retained until
    /// the shared head gather has consumed them (or TP1 multimax).
    pub unsafe fn head_project(
        &self,
        head: &TargetHead<'_>,
        rows: usize,
        features: Buffer,
        logits: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        self.device.run(|| unsafe {
            head.project(
                features,
                self.weights.tensor("lm_head.weight")?,
                logits,
                rows,
                stream,
            )
        })
    }

    /// # Safety
    /// The full vocabulary is gathered; multimax never sees rank fragments.
    pub unsafe fn head_finish(
        &self,
        rows: usize,
        full: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            rows > 0
                && rows <= 4096
                && full.bytes >= rows * 201216 * 4
                && out.bytes >= rows * 201216 * 4,
            "ERNIE full vocabulary extent"
        );
        self.device.run(|| unsafe {
            self.native.multimax(
                full,
                self.weights.tensor("model.lm_head.multimax_ranges")?,
                self.weights.tensor("model.lm_head.multimax_ts")?,
                out,
                rows,
                stream,
            )
        })
    }


}

/// Ordinary layer executor inputs. Both prefill Units and decode appends
/// arrive through HcaBatch; the MLA owner derives its exact page/phase metadata
/// from there. Residual and output views belong to the scheduled unit, while
/// the attention section scratch is stream-serialized across units.
pub struct OrdinaryRank<'r, 'w, 'a> {
    pub forward: &'r Forward<'w, 'a>,
    pub cache: &'r CacheRank<'a>,
    pub phases: &'r super::mla::TargetPhases<'a>,
    pub section: &'r AttentionUnit<'a>,
    pub ordinary: &'r OrdinaryUnit<'a>,
    pub scratch: Option<&'r ProjectionScratch<'a>>,
    pub residual: Buffer,
    pub output: Buffer,
    pub graphs: &'r super::graphs::TargetGraphs<'a>,
    pub slot: usize,
    pub flipped: bool,
    pub phase: StepPhase,
}

/// Native routed operands; TP1 emits the complete F32 sum directly, while
/// TP2 emits its rank-local F32 partial into a distinct named buffer.
pub struct RouteViews {
    pub latent: Buffer,
    pub ids: Buffer,
    pub weights: Buffer,
    pub sum: Buffer,
}

impl OrdinaryRank<'_, '_, '_> {
    pub(super) fn b(&self, name: &str) -> Result<Buffer> {
        self.section.ordinary_compute(name).unwrap_or_else(|| self.ordinary.buffer(name))
    }

    pub(super) unsafe fn pre(&self, layer: usize, rows: usize) -> Result<()> {
        self.validate_rows(rows)?;
        unsafe { self.forward.target_block(self.phase).mhc_pre(layer, false, rows, self.residual, self.b("post")?,
            self.b("comb")?, self.b("normalized")?, self.b("mhc_scratch")?, self.section.stream()) }
    }

    fn validate_rows(&self, rows: usize) -> Result<()> {
        let device = self.section.stream().device.id;
        ensure!(rows > 0 && rows <= self.forward.query_rows
            && self.residual.bytes >= rows * 4 * 4096 * 2
            && self.output.bytes >= rows * 4 * 4096 * 2
            && self.b("residual")?.bytes >= rows * 4 * 4096 * 2
            && self.residual.device_id == device && self.output.device_id == device
            && self.forward.device.id == device && self.residual.ptr != self.output.ptr,
            "ERNIE ordinary unit residual extent");
        Ok(())
    }

    fn opposite(&self) -> Self {
        Self {
            residual: self.output,
            output: self.residual,
            flipped: !self.flipped,
            ..*self
        }
    }

    pub(super) unsafe fn post(&self, rows: usize, delta: Buffer) -> Result<()> {
        unsafe { self.forward.target_block(self.phase).mhc_post(rows, delta, self.residual, self.b("post")?,
            self.b("comb")?, self.output, self.section.stream()) }
    }

    pub(super) unsafe fn receive_remote_delta(&self, remote: Buffer, bytes: usize) -> Result<()> {
        let delta = self.b("delta")?;
        let stream = self.section.stream();
        stream.device.run(|| unsafe {
            stream.device.library.copy_d2d_async(delta, remote, bytes, stream.raw)
        })
    }

    pub(super) unsafe fn post_pre(&self, layer: usize, ffn: bool, rows: usize, delta: Buffer) -> Result<()> {
        self.validate_rows(rows)?;
        unsafe {
            self.forward.target_block(self.phase).mhc_post_pre(
                layer,
                ffn,
                rows,
                delta,
                self.residual,
                self.b("post")?,
                self.b("comb")?,
                self.output,
                self.b("normalized")?,
                self.b("mhc_scratch")?,
                self.section.stream(),
            )
        }
    }

    /// The stable route planes produced by a captured frontend; retrieving
    /// views does not launch kernels. This is safe on graph cache hits too.
    pub(super) fn route_views(&self) -> Result<RouteViews> {
        Ok(RouteViews {
            latent: self.b("latent")?,
            ids: self.b("route_ids")?,
            weights: self.b("route_weights")?,
            sum: self.b(if self.forward.ranks == 2 { "latent_partial" } else { "latent_sum" })?,
        })
    }

    /// Pure rank-local FFN routing frontend consuming an already-populated
    /// `normalized` buffer (`latent_route + shared_ffn`).
    pub(super) unsafe fn route_after_pre(&self, layer: usize, rows: usize) -> Result<RouteViews> {
        self.validate_rows(rows)?;
        let b = |name| self.b(name);
        let tp2 = self.forward.ranks == 2;
        let stream = self.section.stream();
        let views = self.route_views()?;
        unsafe {
            self.forward.target_block(self.phase).latent_route(layer, rows, b("normalized")?, views.latent, views.ids,
                views.weights, b("router_scratch")?, self.scratch, stream)?;
            self.forward.target_block(self.phase).ffn(layer, true, rows, b("normalized")?, &FfnBuffers {
                gate: b("ffn_gate")?, up: b("ffn_up")?, activated: b("ffn_activated")?,
                output: b(if tp2 { "partial" } else { "shared_output" })?,
            }, self.scratch, stream)?;
        }
        Ok(views)
    }

    /// Pure rank-local dense FFN compute consuming an already-populated
    /// `normalized` buffer (`gate + up + situ + down`), leaving post-mix
    /// deferred into the next sublayer's `mhc_post_pre` or terminal `Tail`.
    pub(super) unsafe fn dense_ffn_after_pre(&self, layer: usize, rows: usize) -> Result<()> {
        self.validate_rows(rows)?;
        let b = |name| self.b(name);
        let tp2 = self.forward.ranks == 2;
        let stream = self.section.stream();
        unsafe {
            self.forward.target_block(self.phase).ffn(layer, false, rows, b("normalized")?, &FfnBuffers {
                gate: b("ffn_gate")?, up: b("ffn_up")?, activated: b("ffn_activated")?,
                output: b(if tp2 { "partial" } else { "delta" })?,
            }, self.scratch, stream)
        }
    }

    /// Pure rank-local post-FFN completion (`latent_finish + moe_post`).
    pub(super) unsafe fn land_local(&self, layer: usize, rows: usize) -> Result<()> {
        let b = |name| self.b(name);
        let stream = self.section.stream();
        unsafe {
            self.forward.target_block(self.phase).latent_finish(layer, rows, b("latent_sum")?, b("latent_norm")?,
                b("latent_output")?, self.scratch, stream)?;
            self.forward.target_block(self.phase).moe_post(rows, b("latent_output")?, b("shared_output")?,
                self.residual, b("post")?, b("comb")?, self.output, stream)
        }
    }

    /// Begin attention for `next_layer`, completing any preceding deferred FFN
    /// (`residual_next -> residual`). Fuses deferred dense FFN post-mix with
    /// `next_layer` attention pre-norm via `mhc_post_pre`.
    pub(super) unsafe fn finish_deferred_ffn_before_attn(
        &self,
        prev: Option<(usize, bool)>,
        next_layer: usize,
        rows: usize,
        attn: &Self,
    ) -> Result<()> {
        match prev {
            Some((p_layer, true)) => {
                debug_assert!(self.flipped, "ERNIE finish_deferred_ffn_before_attn requires flipped == true");
                if self.forward.ranks == 2 {
                    self.forward.weights.egress(
                        &format!("model.layers.{p_layer}.mlp.down_proj"),
                        rows,
                        self.b("sum")?,
                        self.b("delta")?,
                        self.section.stream(),
                    )?;
                }
                unsafe { self.post_pre(next_layer, false, rows, self.b("delta")?) }
            }
            Some((p_layer, false)) => unsafe {
                self.finish_deferred_ffn(p_layer, false, rows)?;
                attn.pre(next_layer, rows)
            },
            None => unsafe { attn.pre(next_layer, rows) },
        }
    }

    /// Finish a previously deferred dense or routed FFN layer.
    ///
    /// # Safety
    /// Must be called with `self.flipped == true` (so the residual stream is
    /// read from `residual_next` and written into `residual`), after the
    /// preceding layer's FFN partials (`sum` / `latent_sum` / `shared_output`)
    /// have landed on `self.section.stream()`.
    pub(super) unsafe fn finish_deferred_ffn(&self, prev_layer: usize, dense: bool, rows: usize) -> Result<()> {
        debug_assert!(self.flipped, "ERNIE finish_deferred_ffn requires flipped == true");
        let tp2 = self.forward.ranks == 2;
        let stream = self.section.stream();
        if dense {
            if tp2 {
                self.forward.weights.egress(&format!("model.layers.{prev_layer}.mlp.down_proj"),
                    rows, self.b("sum")?, self.b("delta")?, stream)?;
            }
            unsafe { self.post(rows, self.b("delta")?) }
        } else {
            if tp2 {
                self.forward.weights.egress(&format!("model.layers.{prev_layer}.block_sparse_moe.shared_experts.w2"),
                    rows, self.b("sum")?, self.b("shared_output")?, stream)?;
            }
            unsafe { self.land_local(prev_layer, rows) }
        }
    }

    /// Pre-uploaded HCA operands on this section stream.
    fn hca_meta(&self) -> Result<HcaMetadata> {
        Ok(HcaMetadata {
            sequence_ids: self.section.buffer("sequence_ids")?,
            compressed_pages: self.section.buffer("pages")?,
            compressor: self.section.buffer("compressor")?,
            swa_write_slots: self.section.buffer("swa_write_slots")?,
            swa_read_slots: self.section.buffer("swa_read_slots")?,
        })
    }

    pub(super) unsafe fn hca_pre_commit(
        &self,
        layer: usize,
        hca_index: usize,
        compress: [Buffer; 2],
        rows: usize,
        table_stride: usize,
    ) -> Result<()> {
        let b = |n| self.b(n);
        let stream = self.section.stream();
        let input = HcaInput {
            q_down: b("q_down")?, q_latent: b("q_latent")?, q_raw: b("q_raw")?,
            query: b("query")?, kv: b("kv")?, compress_kv: compress[0], compress_gate: compress[1],
            positions: self.section.buffer("positions")?, phase: self.phases.hca.buffer,
        };
        let meta = self.hca_meta()?;
        unsafe {
            self.forward.hca_input(layer, rows, self.phase, self.section.context(), b("normalized")?, &input, self.scratch, stream)?;
            self.forward.hca_read_extent(layer, hca_index, &input, &meta, rows, self.phase, table_stride, self.cache,
                b("attention")?, b("lse")?, b("attn_scratch")?, stream)
        }
    }

    pub(super) unsafe fn hca_commit(
        &self,
        layer: usize,
        hca_index: usize,
        compress: [Buffer; 2],
        actual_rows: usize,
        swa: &[(i32, i32)],
    ) -> Result<()> {
        let compressor = self.section.buffer("compressor")?;
        unsafe {
            self.forward.commit_hca(layer, hca_index, compress, compressor, actual_rows, swa, self.cache, self.section.stream())
        }
    }

    pub(super) unsafe fn hca_vha_partial_local(&self, layer: usize, rows: usize) -> Result<()> {
        unsafe {
            self.forward.target_block(self.phase).hca_vha_partial(layer, rows, self.b("attention")?, self.b("vha_partial")?, self.section.stream())
        }
    }

    pub(super) unsafe fn hca_finish_local(&self, layer: usize, rows: usize, vha: Buffer, output: Buffer) -> Result<()> {
        unsafe { self.hca_finish(layer, rows, vha, output) }
    }

    pub(super) unsafe fn tp2_o_proj_egress(&self, layer: usize, rows: usize) -> Result<()> {
        unsafe {
            self.forward.weights.egress(&format!("model.layers.{layer}.self_attn.o_proj"), rows,
                self.b("sum")?, self.b("delta")?, self.section.stream())
        }
    }

    pub(super) unsafe fn mla_pre(&self, layer: usize, owned_layer: usize, rows: usize) -> Result<()> {
        unsafe {
            self.forward.mla_pre_select(layer, owned_layer, rows, self.phase, self.b("normalized")?, self.cache,
                self.phases.mla.buffer, self.section, self.scratch)
        }
    }

    pub(super) unsafe fn mla_select(&self, owned_layer: usize, rows: usize, width: usize, table_stride: usize) -> Result<()> {
        unsafe {
            self.forward.mla_select(owned_layer, rows, self.phase, width, table_stride, self.cache, self.section)
        }
    }

    pub(super) unsafe fn mla_post(&self, layer: usize, owned_layer: usize, rows: usize, output: Buffer) -> Result<()> {
        unsafe {
            self.forward.mla_post_select(layer, owned_layer, rows, self.phase, output, self.cache, self.section, self.scratch)
        }
    }

    /// # Safety
    /// Attention has completed into `delta` for the unflipped residual, and
    /// this unit's retained routing operands survive through landing.
    pub(super) unsafe fn route(&self, layer: usize, rows: usize) -> Result<RouteViews> {
        debug_assert!(self.flipped, "ERNIE route expects flipped FFN view after attention");
        unsafe {
            self.opposite().post_pre(layer, true, rows, self.b("delta")?)?;
            self.route_after_pre(layer, rows)
        }
    }

    /// # Safety
    /// Both the complete FP32 routed sum and final BF16 shared expert output
    /// are ordered on the retained stream. No partial can enter latent_norm.
    pub(super) unsafe fn land(&self, layer: usize, rows: usize) -> Result<()> {
        unsafe { self.land_local(layer, rows) }
    }

    unsafe fn hca_produce(&self, layer: usize, hca_index: usize, batch: &HcaBatch,
        deferred: Option<&mut super::deferred::DeferredHca<'_>>) -> Result<()> {
        self.section.upload_hca(batch)?;
        let b = |n| self.b(n);
        let stream = self.section.stream();
        let immediate = deferred.is_none();
        let [compress_kv, compress_gate] = match deferred {
            Some(owner) => owner.producer(hca_index, batch.positions.len(), stream)?,
            None => [b("compress_kv")?, b("compress_gate")?],
        };
        let input = HcaInput {
            q_down: b("q_down")?, q_latent: b("q_latent")?, q_raw: b("q_raw")?,
            query: b("query")?, kv: b("kv")?, compress_kv, compress_gate, positions: self.section.buffer("positions")?,
            phase: self.phases.hca.buffer,
        };
        let meta = HcaMetadata {
            sequence_ids: self.section.buffer("sequence_ids")?,
            compressed_pages: self.section.buffer("pages")?,
            compressor: self.section.buffer("compressor")?,
            swa_write_slots: self.section.buffer("swa_write_slots")?,
            swa_read_slots: self.section.buffer("swa_read_slots")?,
        };
        let rows = batch.positions.len();
        let phase = StepPhase::from_prefill(batch.prefill);
        unsafe {
            self.forward.hca_input(layer, rows, phase, self.section.context(), b("normalized")?, &input, self.scratch, stream)?;
            self.forward.hca_read(layer, hca_index, &input, &meta, batch, self.cache, b("attention")?, b("lse")?, b("attn_scratch")?, stream)?;
            if immediate {
                self.forward.commit_hca(layer, hca_index, [compress_kv, compress_gate], meta.compressor, rows,
                    &batch.swa_commit, self.cache, stream)?;
            }
            self.forward.target_block(phase).hca_vha_partial(layer, rows, b("attention")?, b("vha_partial")?, stream)
        }
    }

    unsafe fn hca_finish(&self, layer: usize, rows: usize, vha: Buffer, output: Buffer) -> Result<()> {
        let b = |n| self.b(n);
        let stream = self.section.stream();
        unsafe {
            self.forward.target_block(self.phase).hca_vha_apply(layer, rows, b("attention")?, vha, self.section.buffer("positions")?,
                self.phases.hca.buffer, b("mixed")?, stream)?;
            self.forward.target_block(self.phase).hca_output(layer, rows, &HcaOutput {
                mixed: b("mixed")?, q_latent: b("q_latent")?, group_in: b("group_in")?,
                group_out: b("group_out")?, grouped: b("grouped")?, gate_logits: b("gate_logits")?,
                gated: b("gated")?, output,
            }, self.scratch, stream)
        }
    }
}

/// Execute the real attention half of an ordinary target layer on TP1 or
/// TP2. Both ranks use their existing mHC adapters; whole-owned MLA returns
/// one BF16 delta, not two partials. HCA keeps its two F32 meets. No private
/// batching or collective protocol.
///
/// # Safety
/// Caller retains all owners until the shared stage chain has completed;
/// exchange slots belong to this in-flight unit until both ranks consume them.
/// Cache pages were admitted/COWed for the absolute spans and all earlier
/// layer records are initialized. No prefix publication until full layer and
/// request completion.
pub unsafe fn ordinary_attention(
    cfg: &cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig,
    layer: usize,
    batch: &HcaBatch,
    ranks: &[OrdinaryRank<'_, '_, '_>],
    exchange: Option<(&PeerExchange<'_>, &F32Meet<'_>, [usize; 2])>,
) -> Result<()> {
    unsafe { attention_with_commits(cfg, layer, batch, ranks, exchange, None, None) }
}

/// # Safety
/// Same contract as ordinary_attention. For a deferred wave the exclusive
/// lanes retain all per-layer staging, across every layer and through accept.
pub(super) unsafe fn attention_with_commits(
    cfg: &cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig, layer: usize,
    batch: &HcaBatch, ranks: &[OrdinaryRank<'_, '_, '_>],
    exchange: Option<(&PeerExchange<'_>, &F32Meet<'_>, [usize; 2])>,
    mut deferred: Option<&mut [&mut super::deferred::DeferredHca<'_>]>,
    off_home: Option<usize>,
) -> Result<()> {
    ensure!(deferred.as_ref().is_none_or(|d| d.len() == ranks.len()), "ERNIE deferred rank count");
    let rows = batch.positions.len();
    ensure!(!batch.positions.is_empty() && matches!(ranks.len(), 1|2)
        && ranks.iter().enumerate().all(|(i, r)| r.forward.rank == i && r.forward.ranks == ranks.len()),
        "ERNIE ordinary attention rank geometry");
    if ranks.len() == 2 {
        let (peer, _, slots) = exchange.ok_or_else(|| anyhow::anyhow!("ERNIE TP2 attention exchange"))?;
        ensure!(slots[0] != slots[1], "ERNIE TP2 VHA and output require distinct receive slots");
        ensure!(ranks.iter().enumerate().all(|(i,r)| peer.device(i) == r.forward.device.id
            && peer.stream(i) == r.section.stream().raw), "ERNIE attention exchange stream");
    }
    for r in ranks {
        unsafe {
            if r.flipped {
                r.post_pre(layer, false, rows, r.b("delta")?)?;
            } else {
                r.pre(layer, rows)?;
            }
        }
    }
    if let Some(owner) = cfg.mla_owner(layer, ranks.len()) {
        let ordinal = cfg.mla_layers().iter().position(|&l| l == layer)
            .ok_or_else(|| anyhow::anyhow!("ERNIE MLA layer ordinal"))? / ranks.len();
        let r = &ranks[owner];
        let mla = r.cache.mla_batch(batch, r.section.context())?;
        r.section.upload(&mla)?;
        let delta = r.b("delta")?;
        // BMS pages: a prefill unit seals the pages it completes around this layer's attention.
        let seals = if r.cache.mla_format().is_bms() { batch.prefill_seals()? } else { Default::default() };
        let phase = StepPhase::from_prefill(batch.prefill);
        unsafe {
            if seals.is_empty() {
                r.forward.mla_attention(layer, ordinal, rows, phase, mla.width, mla.table_stride,
                    r.b("normalized")?, delta, r.cache, r.phases.mla.buffer, r.section, r.scratch)?;
            } else {
                let sealer = r.cache.bms_sealer().context("ERNIE BMS prefill seal without a bound sealer")?;
                r.forward.mla_pre_select(layer, ordinal, rows, phase, r.b("normalized")?, r.cache, r.phases.mla.buffer, r.section, r.scratch)?;
                seals.before_attention(sealer, ordinal)?;
                r.forward.mla_select(ordinal, rows, phase, mla.width, mla.table_stride, r.cache, r.section)?;
                r.forward.mla_post_select(layer, ordinal, rows, phase, delta, r.cache, r.section, r.scratch)?;
                seals.after_attention(sealer, ordinal)?;
            }
        }
        if ranks.len() == 2 {
            let (peer, _, [_, slot]) = exchange.unwrap();
            let bytes = rows * 4096 * 2;
            let other = 1 - owner;
            // Only the layer owner publishes; the peer copies its BF16 delta
            // out of the OUTPUT receive plane before leaving Shape::mla so the
            // FFN section can fuse mhc_post + mhc_pre in slot order.
            peer.push(owner, slot, delta.ptr, bytes)?;
            peer.wait(other, slot)?;
            let remote = Buffer { ptr: peer.recv(other, slot)?, bytes, device_id: peer.device(other), flags: 0 };
            unsafe { ranks[other].receive_remote_delta(remote, bytes)?; }
        }
    } else {
        let hca_index = cfg.hca_layers().iter().position(|&l| l == layer)
            .ok_or_else(|| anyhow::anyhow!("ERNIE HCA layer ordinal"))?;
        for (index, r) in ranks.iter().enumerate() {
            let owner = deferred.as_deref_mut().map(|owners| &mut *owners[index]);
            unsafe { r.hca_produce(layer, hca_index, batch, owner)?; }
        }
        if ranks.len() == 1 {
            let r = &ranks[0];
            unsafe {
                r.hca_finish(layer, rows, r.b("vha_partial")?, r.b("delta")?)?;
            }
        } else {
            let (peer, meet, [vha_slot, output_slot]) = exchange.unwrap();
            let a = &ranks[0];
            let b = &ranks[1];
            unsafe {
                meet.sum(peer, vha_slot, rows * 16 * 512,
                    [a.b("vha_partial")?, b.b("vha_partial")?], [a.b("vha_sum")?, b.b("vha_sum")?])?;
                for r in ranks { r.hca_finish(layer, rows, r.b("vha_sum")?, r.b("partial")?)?; }
                let o_stem = format!("model.layers.{layer}.self_attn.o_proj");
                if let Some(home) = off_home {
                    meet.sum_egress_off_home(peer, output_slot, rows, home, &o_stem, ranks, "partial", "sum", "delta")?;
                } else {
                    meet.sum(peer, output_slot, rows * 4096,
                        [a.b("partial")?, b.b("partial")?], [a.b("sum")?, b.b("sum")?])?;
                    for r in ranks {
                        r.forward.weights.egress(&o_stem, rows,
                            r.b("sum")?, r.b("delta")?, r.section.stream())?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Dense layers use the same ordinary mHC/FFN buffers and rank-ordered
/// exchange as routed layers will use for their shared expert. Fuses the
/// preceding attention post-mix with this dense FFN's mhc_pre and defers its
/// output residual mix into the next attention layer (or terminal head).
///
/// # Safety
/// Attention left pre-attention state in `residual` and its output in `delta`.
/// `ranks` carry the flipped FFN view (`residual_next` / `residual`). The
/// exchange slot must be exclusive until both rank consumers complete.
pub unsafe fn ordinary_local_ffn(
    cfg: &cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig,
    layer: usize,
    rows: usize,
    ranks: &[OrdinaryRank<'_, '_, '_>],
    exchange: Option<(&PeerExchange<'_>, &F32Meet<'_>, usize)>,
) -> Result<()> {
    ensure!(layer < cfg.first_dense && rows > 0 && matches!(ranks.len(), 1|2)
        && ranks.iter().enumerate().all(|(i,r)| r.forward.rank == i && r.forward.ranks == ranks.len()),
        "ERNIE local dense FFN geometry");
    if ranks.len() == 2 {
        let (peer, _, _) = exchange.ok_or_else(|| anyhow::anyhow!("ERNIE TP2 dense FFN exchange"))?;
        ensure!(ranks.iter().enumerate().all(|(i,r)| peer.device(i) == r.forward.device.id
            && peer.stream(i) == r.section.stream().raw), "ERNIE dense FFN exchange stream");
    }
    for r in ranks {
        ensure!(r.flipped, "ERNIE dense FFN expects flipped view");
        r.validate_rows(rows)?;
        unsafe {
            r.opposite().post_pre(layer, true, rows, r.b("delta")?)?;
            r.dense_ffn_after_pre(layer, rows)?;
        }
    }
    if ranks.len() == 2 {
        let (peer, meet, slot) = exchange.unwrap();
        unsafe {
            meet.sum(peer, slot, rows * 4096, [ranks[0].b("partial")?, ranks[1].b("partial")?],
                [ranks[0].b("sum")?, ranks[1].b("sum")?])?;
            for r in ranks {
                r.forward.weights.egress(&format!("model.layers.{layer}.mlp.down_proj"), rows,
                    r.b("sum")?, r.b("delta")?, r.section.stream())?;
            }
        }
    }
    Ok(())
}

/// Execute both halves of a resident routed layer on the ordinary TP2
/// section. Each rank owns half of each EXL3 expert; the two independent
/// meets are the shared expert K-split projection and routed FP32 latent sum.
///
/// # Safety
/// Both rank views are admitted, and their attention outputs have reached
/// the same residual frontier. The pair owner retains these exclusive slots
/// and aborts/drains both streams on error, including any outstanding earlier
/// waits, before reusing or retiring the rank and expert allocations. The
/// abort callback publishes terminal ownership before any local teardown.
pub unsafe fn ordinary_resident_pair_ffn(
    cfg: &cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig,
    layer: usize, rows: usize,
    ranks: &[OrdinaryRank<'_, '_, '_>; 2],
    experts: &mut [crate::shared::experts::rtx::exl3::Exl3Tp2<'_>; 2],
    peer: &PeerExchange<'_>, meet: &F32Meet<'_>, slots: [usize; 2],
    abort: &mut dyn FnMut(),
) -> Result<()> {
    use crate::shared::experts::rtx::{RtxExpertLayer, RtxShard};
    ensure!(layer >= cfg.first_dense && layer < cfg.layers && rows > 0 && slots[0] != slots[1]
        && ranks.iter().enumerate().all(|(i, r)| r.forward.rank == i && r.forward.ranks == 2
            && peer.device(i) == r.forward.device.id && peer.stream(i) == r.section.stream().raw
            && experts[i].device() == r.forward.device.id && experts[i].shard() == RtxShard::Tp2 { rank: i as u8 }
            && experts[i].layers().contains(&layer)), "ERNIE TP2 resident routed geometry");
    peer.require_live()?;
    ensure!(peer.abort_word(0)?.is_some() && peer.abort_word(1)?.is_some(), "ERNIE TP2 exchange must be terminal-abortable");
    let [shared_slot, latent_slot] = slots;
    let [a, b] = ranks;
    // Each rank stream: route, shared push, experts, shared wait/add, latent
    // push, shared egress, latent wait/add, land. The shared partial is final
    // after the route section, so its copy is queued ahead of the experts and
    // the peer's arrives while both halves run; the shared egress then runs
    // while the latent copies cross. Arithmetic and rank order are unchanged.
    // Native EXL3 retains BF16 ingress and F32 token sums.
    unsafe {
        let route = [a.route(layer, rows)?, b.route(layer, rows)?];
        let shared = [a.b("partial")?, b.b("partial")?];
        meet.publish(peer, shared_slot, rows * 4096, shared)?;
        super::experts::enqueue_resident_pair(experts, layer, rows, route,
            [a.section.stream(), b.section.stream()], abort)?;
        for (rank, r) in ranks.iter().enumerate() {
            meet.land(peer, rank, shared_slot, rows * 4096, shared[rank], r.b("sum")?)?;
        }
        let latent = [a.b("latent_partial")?, b.b("latent_partial")?];
        meet.publish(peer, latent_slot, rows * 2048, latent)?;
        for r in ranks {
            r.forward.weights.egress(&format!("model.layers.{layer}.block_sparse_moe.shared_experts.w2"),
                rows, r.b("sum")?, r.b("shared_output")?, r.section.stream())?;
        }
        for (rank, r) in ranks.iter().enumerate() {
            meet.land(peer, rank, latent_slot, rows * 2048, latent[rank], r.b("latent_sum")?)?;
            r.land(layer, rows)?;
        }
    }
    Ok(())
}

/// Finish the TP2 shared expert after both rank-local route producers.
/// The complete shared output remains in each in-flight slot until land.
pub(super) unsafe fn ordinary_pair_shared_ffn(layer: usize, rows: usize,
    ranks: &[OrdinaryRank<'_, '_, '_>; 2], peer: &PeerExchange<'_>,
    meet: &F32Meet<'_>, slot: usize, off_home: Option<usize>) -> Result<()> {
    let stem = format!("model.layers.{layer}.block_sparse_moe.shared_experts.w2");
    if let Some(home) = off_home {
        unsafe {
            meet.sum_egress_off_home(peer, slot, rows, home, &stem, ranks, "partial", "sum", "shared_output")?;
        }
        return Ok(());
    }
    let [a, b] = ranks;
    unsafe {
        meet.sum(peer, slot, rows * 4096, [a.b("partial")?, b.b("partial")?],
            [a.b("sum")?, b.b("sum")?])?;
        for r in ranks {
            r.forward.weights.egress(&stem, rows, r.b("sum")?, r.b("shared_output")?, r.section.stream())?;
        }
    }
    Ok(())
}

/// One step of a TP2 FP32-half exchange whose reduced result narrows to BF16 (#842).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExchangeStep {
    /// Copy this rank's FP32 half (`rows * 4096 * 4`) into the peer's receive slot.
    PushHalf,
    /// Hold this rank's stream until the peer's push into this slot lands.
    Wait,
    /// Add both FP32 halves in rank order `(rank0, rank1)` and egress/narrow once to BF16.
    Sum,
    /// Copy the BF16 sum (`rows * 4096 * 2`) into the Spark home's receive slot.
    PushSum,
    /// Copy the received BF16 sum out of the Spark home's receive slot into its destination plane.
    TakeSum,
}

impl ExchangeStep {
    pub(super) const fn row_bytes(self) -> usize {
        match self {
            Self::PushHalf => 4096 * 4,
            Self::PushSum => 4096 * 2,
            Self::Wait | Self::Sum | Self::TakeSum => 0,
        }
    }
}

/// Spark home whose FP32 halves add on the peer rank (#842): prefill waves of Spark layers only.
/// Decode, local/dense/resident RTX layers, and 1-RTX keep the two-way exchange (`None`).
pub(super) fn sum_off_home(kind: cuteafd_transport::ExpertV2SourceKind, spark_layer: bool) -> Option<usize> {
    (kind == cuteafd_transport::ExpertV2SourceKind::Prefill && spark_layer).then_some(0)
}

/// Both ranks' steps in queue order for an off-home exchange (`#842`):
/// `home` pushes its FP32 half, `1 - home` adds in rank order `(0, 1)` + egresses to BF16
/// and pushes the BF16 sum (half the bytes) back to `home`.
pub(super) const fn exchange_steps(home: usize) -> [(usize, ExchangeStep); 6] {
    use ExchangeStep::{PushHalf, PushSum, Sum, TakeSum, Wait};
    let other = 1 - home;
    [(home, PushHalf), (other, Wait), (other, Sum), (other, PushSum), (home, Wait), (home, TakeSum)]
}

/// Full-precision TP2 meet for HCA VHA z, K-split linear cores, or routed
/// latent partials. Queue both producers before either wait; use the shared
/// device exchange's terminal ownership. An execution unit owns the slot
/// until both consumers have finished (the shared stage chain orders reuse).
pub struct F32Meet<'a> {
    adds: [cuteafd_ffi::F32Add<'a>; 2],
}
impl<'a> F32Meet<'a> {
    pub fn new(devices: [Device<'a>; 2]) -> Result<Self> {
        Ok(Self {
            adds: [
                devices[0].run(|| devices[0].library.f32_add())?,
                devices[1].run(|| devices[1].library.f32_add())?,
            ],
        })
    }
    /// # Safety
    /// Both rank producers are queued on exchange streams. Slot is exclusive
    /// until the later consumers complete. Inputs/output owners stay live.
    pub unsafe fn sum(
        &self,
        exchange: &PeerExchange<'_>,
        slot: usize,
        count: usize,
        local: [Buffer; 2],
        out: [Buffer; 2],
    ) -> Result<()> {
        unsafe {
            self.publish(exchange, slot, count, local)?;
            for rank in 0..2 {
                self.land(exchange, rank, slot, count, local[rank], out[rank])?;
            }
        }
        Ok(())
    }

    fn bytes(exchange: &PeerExchange<'_>, rank: usize, count: usize, views: &[Buffer]) -> Result<usize> {
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("ERNIE F32 meet extent"))?;
        ensure!(
            rank < 2 && bytes > 0 && bytes <= exchange.slot_bytes(),
            "ERNIE F32 meet slot extent"
        );
        ensure!(
            views.iter().all(|b| b.device_id == exchange.device(rank) && b.bytes >= bytes && !b.ptr.is_null()),
            "ERNIE F32 meet rank views"
        );
        Ok(bytes)
    }

    /// First half of `sum`: queue both ranks' partials into the other
    /// rank's receive slot, before either rank waits.
    ///
    /// # Safety
    /// Both partials are final on their rank streams; each is left unchanged
    /// until its `land`. The slot is exclusive until both lands complete.
    pub unsafe fn publish(&self, exchange: &PeerExchange<'_>, slot: usize, count: usize,
        local: [Buffer; 2]) -> Result<()> {
        let bytes = Self::bytes(exchange, 0, count, &local[..1])?;
        Self::bytes(exchange, 1, count, &local[1..])?;
        for rank in 0..2 {
            exchange.push(rank, slot, local[rank].ptr, bytes)?;
        }
        Ok(())
    }

    /// Second half of `sum` on one rank: wait for the peer's partial, then
    /// add in rank order (rank 0 first), so the bits match `sum`.
    ///
    /// # Safety
    /// `publish` for this slot was queued on both ranks; `local` is the
    /// rank's published partial and `out` survives the queued add.
    pub unsafe fn land(&self, exchange: &PeerExchange<'_>, rank: usize, slot: usize, count: usize,
        local: Buffer, out: Buffer) -> Result<()> {
        let bytes = Self::bytes(exchange, rank, count, &[local, out])?;
        exchange.wait(rank, slot)?;
        let peer = Buffer {
            ptr: exchange.recv(rank, slot)?,
            bytes,
            device_id: exchange.device(rank),
            flags: 0,
        };
        let (a, b) = if rank == 0 { (local, peer) } else { (peer, local) };
        // SAFETY: matching device wait precedes the rank-ordered add.
        exchange.on(rank, || unsafe {
            self.adds[rank].launch(a, b, out, count, exchange.stream(rank))
        })
    }

    /// Off-home 4096-wide F32 reduction + BF16 egress (`#842`): `home` pushes its FP32 half
    /// into `slot`, `1 - home` adds in rank order `(0, 1)` and egresses to BF16 once, then
    /// returns the BF16 sum (half the bytes) into `home`'s `slot`, which `home` copies into its
    /// destination buffer inside this section.
    ///
    /// # Safety
    /// Both rank partials are ready on their exchange streams and stay live through `Sum`.
    /// `slot` is exclusive to this section per `receive::Ledger`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn sum_egress_off_home(
        &self,
        exchange: &PeerExchange<'_>,
        slot: usize,
        rows: usize,
        home: usize,
        stem: &str,
        ranks: &[OrdinaryRank<'_, '_, '_>],
        partial_name: &str,
        sum_name: &str,
        out_name: &str,
    ) -> Result<()> {
        ensure!(ranks.len() == 2 && home < 2, "ERNIE off-home meet rank geometry");
        let other = 1 - home;
        let count = rows.checked_mul(4096).ok_or_else(|| anyhow::anyhow!("ERNIE off-home meet extent"))?;
        let f32_bytes = Self::bytes(exchange, home, count, &[ranks[home].b(partial_name)?])?;
        Self::bytes(exchange, other, count, &[ranks[other].b(partial_name)?, ranks[other].b(sum_name)?])?;
        let bf16_bytes = rows
            .checked_mul(ExchangeStep::PushSum.row_bytes())
            .ok_or_else(|| anyhow::anyhow!("ERNIE off-home BF16 extent"))?;
        ensure!(
            f32_bytes == rows.checked_mul(ExchangeStep::PushHalf.row_bytes()).unwrap_or(0),
            "ERNIE off-home FP32 extent"
        );
        for rank in 0..2 {
            let out = ranks[rank].b(out_name)?;
            ensure!(out.device_id == exchange.device(rank) && out.bytes >= bf16_bytes && !out.ptr.is_null(),
                "ERNIE off-home BF16 destination view");
        }
        for (rank, step) in exchange_steps(home) {
            match step {
                ExchangeStep::PushHalf => {
                    exchange.push(rank, slot, ranks[rank].b(partial_name)?.ptr, rows * step.row_bytes())?;
                }
                ExchangeStep::Wait => exchange.wait(rank, slot)?,
                ExchangeStep::Sum => {
                    let local = ranks[rank].b(partial_name)?;
                    let sum = ranks[rank].b(sum_name)?;
                    let out = ranks[rank].b(out_name)?;
                    let peer = Buffer {
                        ptr: exchange.recv(rank, slot)?,
                        bytes: f32_bytes,
                        device_id: exchange.device(rank),
                        flags: 0,
                    };
                    let (a, b) = if rank == 0 { (local, peer) } else { (peer, local) };
                    exchange.on(rank, || unsafe {
                        self.adds[rank].launch(a, b, sum, count, exchange.stream(rank))
                    })?;
                    unsafe {
                        ranks[rank].forward.weights.egress(stem, rows, sum, out, ranks[rank].section.stream())?;
                    }
                }
                ExchangeStep::PushSum => {
                    exchange.push(rank, slot, ranks[rank].b(out_name)?.ptr, rows * step.row_bytes())?;
                }
                ExchangeStep::TakeSum => {
                    let remote = Buffer {
                        ptr: exchange.recv(rank, slot)?,
                        bytes: bf16_bytes,
                        device_id: exchange.device(rank),
                        flags: 0,
                    };
                    let dst = ranks[rank].b(out_name)?;
                    let stream = ranks[rank].section.stream();
                    stream.device.run(|| unsafe {
                        stream.device.library.copy_d2d_async(dst, remote, bf16_bytes, stream.raw)
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// TP2 vocabulary exchange uses the shared event-ordered head handoff; only
/// the lead holds full logits and runs multimax. Scratch belongs to this
/// head batch and the handoff orders its reuse after the pitched gather.
pub struct HeadPairBuffers {
    pub features: Buffer,
    pub remote_features: Buffer,
    pub shard: [Buffer; 2],
    pub full: Buffer,
    pub transformed: Buffer,
}
/// # Safety
/// Lead and peer heads/streams match the handoff's device owners. All views
/// survive the head projection, pitched gather and subsequent multimax.
pub unsafe fn head_pair(
    lead: &Forward<'_, '_>,
    peer: &Forward<'_, '_>,
    heads: [&TargetHead<'_>; 2],
    streams: [&Stream<'_>; 2],
    handoff: &crate::shared::distributed_head::Handoff<'_>,
    rows: usize,
    b: &HeadPairBuffers,
) -> Result<()> {
    ensure!(
        lead.rank == 0
            && peer.rank == 1
            && lead.ranks == 2
            && peer.ranks == 2
            && rows > 0
            && rows <= 4096,
        "ERNIE vocabulary pair geometry"
    );
    let width = 100608 * 4;
    let live = rows * 4096 * 2;
    ensure!(
        b.features.bytes >= live
            && b.remote_features.bytes >= live
            && b.full.bytes >= rows * width * 2
            && b.transformed.bytes >= rows * width * 2
            && b.shard.iter().all(|s| s.bytes >= rows * width),
        "ERNIE head pair extents"
    );
    let features = Buffer {
        bytes: live,
        ..b.features
    };
    let remote = Buffer {
        bytes: live,
        ..b.remote_features
    };
    handoff.project(
        features,
        remote,
        || unsafe { lead.head_project(heads[0], rows, features, b.shard[0], streams[0]) },
        || unsafe { peer.head_project(heads[1], rows, remote, b.shard[1], streams[1]) },
        || {
            // SAFETY: Handoff ordered both shards before the gather; local
            // and remote column slices are disjoint and row-major F32.
            unsafe {
                lead.device.library.copy_d2d_2d_async(
                    b.full,
                    width * 2,
                    b.shard[0],
                    width,
                    width,
                    rows,
                    streams[0].raw,
                )?;
            }
            handoff.copy_columns(
                view(b.full, width)?,
                b.shard[1],
                rows,
                width * 2,
                width,
                width,
            )
        },
    )?;
    unsafe { lead.head_finish(rows, b.full, b.transformed, streams[0]) }
}

/// One named packed backing per resident ordinary unit. The unit executor
/// retains this owner across hooks; it is never resized around a graph replay.
pub struct OrdinaryUnit<'a> {
    arena: crate::shared::memory::weight_arena::DeviceArena<
        'a,
        cuteafd_core::memory_layout::arena_class::ReadWrite,
    >,
}
impl<'a> OrdinaryUnit<'a> {
    pub fn allocate(
        device: Device<'a>,
        layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
        admitted: usize,
        owner: &'static str,
    ) -> Result<Self> {
        ensure!(
            layout.bytes() == admitted,
            "ERNIE ordinary unit workspace admission"
        );
        let arena = device.run(|| {
            crate::shared::memory::weight_arena::workspace_arena(
                device.library,
                layout,
                cuteafd_core::memory_layout::ArenaTag::workspace(owner),
            )
        })?;
        Ok(Self { arena })
    }
    pub fn buffer(&self, name: &str) -> Result<Buffer> {
        let bytes = self
            .arena
            .layout()
            .view(name)
            .ok_or_else(|| anyhow::anyhow!("ERNIE ordinary unit lacks {name}"))?
            .bytes();
        Ok(self.arena.view(name, bytes)?.buffer)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn ernie55_fuses_consecutive_local_mhc_post_pre_and_preserves_entry_and_tail_fallbacks() {
        let block = include_str!("block.rs").split("#[cfg(test)]").next().unwrap();
        let stage = include_str!("stage.rs").split("#[cfg(test)]").next().unwrap();
        let forward = include_str!("forward.rs").split("#[cfg(test)]").next().unwrap();
        let executor = include_str!("executor.rs").split("#[cfg(test)]").next().unwrap();
        let spark = include_str!("executor/spark.rs").split("#[cfg(test)]").next().unwrap();

        // Layer 0 entry and routed post-MoE boundaries keep standalone mhc_pre and moe_post;
        // terminal dense fallback preserves standalone mhc_post.
        assert!(block.contains("pub unsafe fn mhc_pre(") && block.contains("pub unsafe fn mhc_post_pre(")
            && block.contains("pub unsafe fn mhc_post("));
        assert!(forward.contains("pub(super) unsafe fn finish_deferred_ffn("));
        assert!(forward.contains("self.post(rows, self.b(\"delta\")?)"));

        // dSpark stages fuse attention post + FFN pre in Stages::route while keeping entry mhc_pre
        // and final moe_post.
        let stage_route = stage.split("unsafe fn route(").nth(1).unwrap().split("unsafe fn finish(").next().unwrap();
        assert!(stage_route.contains("ops.mhc_post_pre("));
        assert!(!stage_route.contains("ops.mhc_post("));
        assert!(!stage_route.contains("ops.mhc_pre("));
        assert!(stage.contains("ops.mhc_pre(") && stage.contains("ops.moe_post("));

        // Eager/prefill ordinary attention + dense FFN + routed FFN defer mhc_post to the next
        // sublayer's mhc_post_pre.
        let attn = forward.split("pub(super) unsafe fn attention_with_commits(").nth(1).unwrap()
            .split("pub unsafe fn ordinary_local_ffn(").next().unwrap();
        assert!(attn.contains("r.post_pre(layer, false,") && attn.contains("r.pre(layer, rows)"));
        assert!(!attn.contains(".post("));
        let dense = forward.split("pub unsafe fn ordinary_local_ffn(").nth(1).unwrap()
            .split("pub unsafe fn ordinary_resident_pair_ffn(").next().unwrap();
        assert!(dense.contains("r.opposite().post_pre(layer, true,") && dense.contains("r.dense_ffn_after_pre("));
        assert!(!dense.contains(".post(") && !dense.contains("mhc_pre("));
        let pair_attn = executor.split("unsafe fn attention_resident_mode(").nth(1).unwrap()
            .split("unsafe fn ffn_resident(").next().unwrap();
        assert!(pair_attn.contains("let prev_dense = layer > 0 && layer - 1 < cfg.first_dense;"));
        assert!(pair_attn.contains("r.post_pre(layer, false,") && !pair_attn.contains(".post("));

        // Graphed TP1, TP2, and Spark paths use post_pre across attn->ffn and dense(0)->attn(1).
        for (label, section) in [
            ("execute_local_unit_graphed", executor.split("unsafe fn execute_local_unit_graphed(").nth(1).unwrap()
                .split("impl Drop for RankExecutor").next().unwrap()),
            ("execute_resident_graphed", executor.split("unsafe fn execute_resident_graphed(").nth(1).unwrap()
                .split("fn remote_layer(").next().unwrap()),
            ("spark::unit_graphed", spark.split("unsafe fn unit_graphed(").nth(1).unwrap()
                .split("pub unsafe fn prefill(").next().unwrap()),
        ] {
            assert!(section.contains("finish_deferred_ffn_before_attn("), "{label}");
            assert!(section.contains("attn.post_pre(layer, true,"), "{label}");
            assert!(!section.contains("attn.post("), "{label}");
        }
    }

    #[test]
    #[ignore = "reads the separately compiled DSA candidate receipt; no CUDA launch"]
    fn hca_query_matches_candidate_receipt() -> anyhow::Result<()> {
        let path = std::env::var("CUTEAFD_ERNIE_DSA_RECEIPT")?;
        let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let programs = receipt["programs"].as_array().unwrap();
        for heads in [32, 64] {
            let name = format!("ernie55_hca_query_h{heads}");
            let p = programs.iter().find(|p| p["name"] == name).unwrap();
            let pointers = p["abi"]["pointers"].as_array().unwrap();
            assert!(pointers.iter().map(|p| p[0].as_str().unwrap()).eq([
                "raw",
                "positions",
                "phase",
                "query"
            ]));
            assert_eq!(pointers[0][2], format!("[rows,{heads},512]"));
            assert_eq!(pointers[3][2], format!("[rows,{heads},512]"));
            assert_eq!(
                p["geometry"],
                serde_json::json!({"heads":heads,"dim":512,"eps":1e-6,"rope":64})
            );
            assert_eq!(p["abi"]["scalars"], serde_json::json!([["rows", "int32"]]));
            assert_eq!(p["scratch_bytes_at_capacity"], serde_json::json!({}));
        }
        Ok(())
    }

    #[test]
    fn ernie_prefill_spark_layers_send_no_f32_half_into_spark_home() {
        use super::{exchange_steps, sum_off_home};
        use cuteafd_transport::ExpertV2SourceKind;

        assert_eq!(sum_off_home(ExpertV2SourceKind::Prefill, true), Some(0));
        for (kind, spark_layer) in [
            (ExpertV2SourceKind::Prefill, false),
            (ExpertV2SourceKind::Decode, true),
            (ExpertV2SourceKind::Decode, false),
        ] {
            assert_eq!(sum_off_home(kind, spark_layer), None);
        }

        let into = |home: usize, card: usize| -> Vec<usize> {
            exchange_steps(home)
                .iter()
                .filter(|(from, _)| *from != card)
                .map(|(_, step)| step.row_bytes())
                .filter(|&bytes| bytes > 0)
                .collect()
        };
        for home in [0, 1] {
            assert_eq!(into(home, home), [4096 * 2]);
            assert_eq!(into(home, 1 - home), [4096 * 4]);
        }
    }

    #[test]
    fn sum_off_home_matches_two_way_bits_for_both_homes_and_every_interleaving() {
        use super::{exchange_steps, ExchangeStep};

        // IEEE round-to-nearest-even F32 -> BF16 narrowing (preserving signed zero/NaN payload).
        fn narrow_bf16(value: f32) -> u16 {
            let bits = value.to_bits();
            if bits & 0x7fff_ffff > 0x7f80_0000 {
                return ((bits >> 16) | 0x0040) as u16;
            }
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7fff + lsb);
            (rounded >> 16) as u16
        }
        fn egress_scale(col: usize) -> f32 {
            // Non-trivial signed scales in [1.0, 2.0) matching FP16 svh output scaling.
            let mag = 1.0 + ((col * 37) % 1024) as f32 / 1024.0;
            if (col * 5) & 1 == 1 { -mag } else { mag }
        }
        fn egress_bf16(col: usize, sum_f32: f32) -> u16 {
            narrow_bf16(sum_f32 * egress_scale(col))
        }
        // Two-way reference (`F32Meet::sum` + `egress`): each rank adds in rank order `(0, 1)`
        // and runs egress/narrow independently.
        fn two_way(h0: &[f32], h1: &[f32], cols: usize) -> [Vec<u16>; 2] {
            let mut out = [vec![0u16; h0.len()], vec![0u16; h0.len()]];
            for rank in 0..2 {
                for (at, (&a, &b)) in h0.iter().zip(h1).enumerate() {
                    let (own, remote) = if rank == 0 { (a, b) } else { (b, a) };
                    let (lhs, rhs) = if rank == 0 { (own, remote) } else { (remote, own) };
                    out[rank][at] = egress_bf16(at % cols, lhs + rhs);
                }
            }
            out
        }

        // Part 1: Deterministic edge-case & multi-row tail bit-equality against two-way for
        // both `home = 0` and `home = 1` (covers signed zeros, subnormals, BF16 half-way ties
        // on even/odd mantissas, negative/positive values, and full/odd/1-row shapes).
        let edge_pairs: [(f32, f32); 12] = [
            (0.0, -0.0),
            (-0.0, 0.0),
            (-0.0, -0.0),
            (1.0, -1.0),
            (f32::from_bits(0x3f80_8000), 0.0),           // exact tie -> even mantissa
            (f32::from_bits(0x3f81_8000), 0.0),           // exact tie -> odd mantissa
            (f32::from_bits(0x0000_0001), f32::from_bits(0x0000_0002)), // subnormals
            (1e-30, -1e-30),
            (1234.5, -0.000_122_070_31),
            (-65504.0, 0.25),
            (3.141_592_7, -2.718_281_7),
            (f32::from_bits(0xbf81_8000), f32::from_bits(0x3f00_0000)),
        ];
        const COLS: usize = 8;
        for rows in [1usize, 2, 3, 7, 17] {
            let n = rows * COLS;
            let mut h0 = Vec::with_capacity(n);
            let mut h1 = Vec::with_capacity(n);
            for at in 0..n {
                if at < edge_pairs.len() {
                    h0.push(edge_pairs[at].0);
                    h1.push(edge_pairs[at].1);
                } else {
                    let a = ((at * 7919 + 1) as f32 * 0.618_034).fract() * 5.0 - 2.5;
                    let b = ((at * 104_729 + 3) as f32 * 0.414_213).fract() * 5.0 - 2.5;
                    h0.push(a);
                    h1.push(b);
                }
            }
            let want = two_way(&h0, &h1, COLS);
            assert_eq!(want[0], want[1], "{rows} rows: two-way cards differ");
            assert!(want[0].iter().any(|&b| b != 0 && b != 0x8000), "{rows} rows: trivial sum");
            for home in [0usize, 1] {
                let mut recv_f32 = [vec![0u32; n], vec![0u32; n]];
                let mut recv_bf16 = [vec![0u16; n], vec![0u16; n]];
                let mut got = [vec![0u16; n], vec![0u16; n]];
                let halves = [&h0, &h1];
                for (rank, step) in exchange_steps(home) {
                    match step {
                        ExchangeStep::PushHalf => {
                            recv_f32[1 - rank] = halves[rank].iter().map(|v| v.to_bits()).collect();
                        }
                        ExchangeStep::Wait => {}
                        ExchangeStep::Sum => {
                            for at in 0..n {
                                let own = halves[rank][at];
                                let remote = f32::from_bits(recv_f32[rank][at]);
                                let (a, b) = if rank == 0 { (own, remote) } else { (remote, own) };
                                got[rank][at] = egress_bf16(at % COLS, a + b);
                            }
                        }
                        ExchangeStep::PushSum => recv_bf16[1 - rank] = got[rank].clone(),
                        ExchangeStep::TakeSum => got[rank] = recv_bf16[rank].clone(),
                    }
                }
                assert_eq!(got[0], want[0], "{rows} rows, home {home}, card 0");
                assert_eq!(got[1], want[1], "{rows} rows, home {home}, card 1");
            }
        }

        // Part 2: Exhaustive stream-interleaving check across consecutive off-home exchanges on
        // one slot for both `home = 0` and `home = 1`, verifying bit identity with two-way on
        // both cards across full, odd, and 1-row tail waves.
        fn half(k: usize, rank: usize, at: usize) -> f32 {
            let x = (k * 7919 + rank * 104_729 + at * 31 + 1) as f32;
            (x * 0.618_034).fract() * 3.0 - 1.5 + x * 1e-5
        }
        const H: usize = 4;
        const MAX_ROWS: usize = 3;
        const STALE: u32 = 0x7fc0_dead;
        #[derive(Clone, Copy)]
        enum Op {
            Produce(usize),
            Copy { from_sum: bool, range: (usize, usize), last: bool },
            Wait,
            Sum(usize),
            Take { rows: usize },
            Use { k: usize, rows: usize },
        }
        #[derive(Clone, PartialEq, Eq, Hash)]
        struct Card {
            half: Vec<u32>,
            sum: Vec<u32>,
            recv: Vec<u32>,
            published: usize,
            taken: usize,
            at: usize,
        }
        let check = |exchanges: &[(usize, usize)]| -> Result<usize, String> {
            let mut streams: [Vec<Op>; 2] = Default::default();
            for (k, &(home, rows)) in exchanges.iter().enumerate() {
                for stream in &mut streams { stream.push(Op::Produce(k)); }
                for (rank, step) in exchange_steps(home) {
                    let words = rows * H;
                    match step {
                        ExchangeStep::PushHalf | ExchangeStep::PushSum => {
                            let from_sum = step == ExchangeStep::PushSum;
                            for (range, last) in [((0, words / 2), false), ((words / 2, words), true)] {
                                streams[rank].push(Op::Copy { from_sum, range, last });
                            }
                        }
                        ExchangeStep::Wait => streams[rank].push(Op::Wait),
                        ExchangeStep::Sum => {
                            streams[rank].push(Op::Sum(rows));
                            streams[rank].push(Op::Use { k, rows });
                        }
                        ExchangeStep::TakeSum => {
                            streams[rank].push(Op::Take { rows });
                            streams[rank].push(Op::Use { k, rows });
                        }
                    }
                }
            }
            let stale = || vec![STALE; MAX_ROWS * H];
            let card = Card { half: stale(), sum: stale(), recv: stale(), published: 0, taken: 0, at: 0 };
            let mut open = vec![[card.clone(), card]];
            let mut seen = std::collections::HashSet::new();
            while let Some(cards) = open.pop() {
                if !seen.insert(cards.clone()) { continue; }
                let mut moved = false;
                for rank in 0..2 {
                    let Some(&op) = streams[rank].get(cards[rank].at) else { continue };
                    let mut next = cards.clone();
                    let [a, b] = &mut next;
                    let (me, peer) = if rank == 0 { (a, b) } else { (b, a) };
                    me.at += 1;
                    match op {
                        Op::Produce(k) => {
                            for (at, w) in me.half.iter_mut().enumerate() { *w = half(k, rank, at).to_bits(); }
                            me.sum = stale();
                        }
                        Op::Copy { from_sum, range: (from, to), last } => {
                            let src = if from_sum { &me.sum } else { &me.half };
                            peer.recv[from..to].copy_from_slice(&src[from..to]);
                            peer.published += usize::from(last);
                        }
                        Op::Wait => {
                            if me.published <= me.taken { continue; }
                            me.taken += 1;
                        }
                        Op::Sum(rows) => {
                            for at in 0..rows * H {
                                let (own, remote) = (f32::from_bits(me.half[at]), f32::from_bits(me.recv[at]));
                                let (a, b) = if rank == 0 { (own, remote) } else { (remote, own) };
                                me.sum[at] = u32::from(egress_bf16(at % H, a + b));
                            }
                        }
                        Op::Take { rows } => me.sum[..rows * H].copy_from_slice(&me.recv[..rows * H]),
                        Op::Use { k, rows } => {
                            let h0: Vec<f32> = (0..rows * H).map(|at| half(k, 0, at)).collect();
                            let h1: Vec<f32> = (0..rows * H).map(|at| half(k, 1, at)).collect();
                            let expected = two_way(&h0, &h1, H);
                            for at in 0..rows * H {
                                let want = u32::from(expected[rank][at]);
                                if me.sum[at] != want {
                                    return Err(format!("exchange {k} card {rank} at {at}: {:#x} != {want:#x}", me.sum[at]));
                                }
                            }
                        }
                    }
                    moved = true;
                    open.push(next);
                }
                if !moved && (0..2).any(|r| cards[r].at < streams[r].len()) {
                    return Err(format!("deadlock at {:?}", [cards[0].at, cards[1].at]));
                }
            }
            Ok(seen.len())
        };
        // Same-home consecutive exchanges on one slot are race-free without a fence for both
        // `home = 0` and `home = 1` across full, odd, and 1-row tail waves.
        assert!(check(&[(0, 3), (0, 3), (0, 2), (0, 1)]).unwrap() > 4);
        assert!(check(&[(0, 1), (0, 3), (0, 1), (0, 2)]).unwrap() > 4);
        assert!(check(&[(1, 3), (1, 3), (1, 2), (1, 1)]).unwrap() > 4);
        assert!(check(&[(1, 1), (1, 3), (1, 1), (1, 2)]).unwrap() > 4);
        // Non-vacuity: flipping `home` mid-slot without a fence lets the new home overwrite
        // the old home's receive slot before `TakeSum` finishes, and the checker catches it.
        assert!(check(&[(0, 1), (1, 3)]).is_err());
    }
}
