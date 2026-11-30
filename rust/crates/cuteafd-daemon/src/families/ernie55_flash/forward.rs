//! Ordinary target projection chains. No DSA substitute and no scheduler
//! registration. Per-unit owners must retain scratch across asynchronous calls.
use super::{
    cache::{CacheRank, HcaBatch},
    mla::{MlaNative, AttentionUnit},
    native::{HcaOperands, NativeTarget, TargetHead},
    projections::TargetProjections,
};
use crate::shared::{
    dense_trellis::ProjectionScratch,
    memory::device::{Device, Stream},
    peer_split::PeerExchange,
};
use anyhow::{Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::ErnieTargetOps};

fn view(buffer: Buffer, offset: usize) -> Result<Buffer> {
    ensure!(offset < buffer.bytes, "ERNIE row slice extent");
    Ok(Buffer {
        ptr: buffer.ptr.wrapping_byte_add(offset),
        bytes: buffer.bytes - offset,
        ..buffer
    })
}

/// Per-device ordinary producers. Projection scratch is lane-local and
/// serialized; persistent rank weights live behind `TargetProjections`.
pub(crate) struct Forward<'w, 'a> {
    pub weights: &'w TargetProjections<'a>,
    pub native: &'w NativeTarget<'a>,
    device: Device<'a>,
    rowwise: ErnieTargetOps<'a>,
    query: cuteafd_ffi::programs::BoundProgram<'a>,
    query_rows: usize,
    mla: MlaNative<'a>,
    add: cuteafd_ffi::Bf16Add<'a>,
    rank: usize,
    ranks: usize,
}

pub(crate) struct HcaInput {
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
pub(crate) struct HcaMetadata {
    pub sequence_ids: Buffer,
    pub compressed_pages: Buffer,
    pub compressor: Buffer,
    pub swa_write_slots: Buffer,
    pub swa_read_slots: Buffer,
}
pub(crate) struct HcaOutput {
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
pub(crate) struct FfnBuffers {
    pub gate: Buffer,
    pub up: Buffer,
    pub activated: Buffer,
    pub output: Buffer,
}

impl<'w, 'a> Forward<'w, 'a> {
    pub fn new(
        weights: &'w TargetProjections<'a>,
        native: &'w NativeTarget<'a>,
        device: Device<'a>,
        rank: usize,
        ranks: usize,
        rows: usize,
        programs: &cuteafd_ffi::programs::Programs<'a>,
        cfg: &cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig,
        format: cuteafd_core::MlaKvLayout,
    ) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "ERNIE forward rank");
        let rowwise = device.run(|| device.library.ernie_target_ops())?;
        // Candidate E2 DSA worker owns the forward query producer too. This
        // resolves its real ABI, not a second local HCA implementation.
        let heads = 64 / ranks;
        let name = format!("ernie55_hca_query_h{heads}");
        let pointers = ["raw", "positions", "phase", "query"];
        let spec = programs.spec(&name)?;
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == b"i"
                && spec.scratch.is_empty()
                && spec.geometry["heads"] == heads
                && spec.geometry["dim"] == 512
                && spec.geometry["eps"] == 1e-6
                && spec.geometry["rope"] == 64,
            "ERNIE candidate HCA query ABI"
        );
        let query = device.run(|| programs.bound(&name, &pointers))?;
        let add = device.run(|| device.library.bf16_add())?;
        let mut strides = cfg.mla_layers().into_iter()
            .filter(|&layer| cfg.mla_owner(layer, ranks) == Some(rank))
            .map(|layer| weights.layout(&format!("model.layers.{layer}.self_attn.kv_a_proj_with_mqa"))
                .map(|l| l.shape[0]));
        let stride = strides.next().ok_or_else(|| anyhow::anyhow!("ERNIE rank has no MLA layer"))??;
        for other in strides {
            ensure!(other? == stride, "ERNIE MLA checkpoint stride must be uniform on the rank");
        }
        let mla = device.run(|| MlaNative::load(programs, rows, native.context(), format, stride))?;
        Ok(Self {
            weights,
            native,
            device,
            rowwise,
            query,
            query_rows: rows,
            mla,
            add,
            rank,
            ranks,
        })
    }

    /// # Safety
    /// All views are retained on this stream, tokens are valid vocabulary IDs.
    /// Only entry rank owns the embedding. Its peer receives the same rows
    /// through the shared exchange before the first mHC block.
    pub unsafe fn embed(
        &self,
        tokens: Buffer,
        residual: Buffer,
        rows: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            self.rank == 0
                && rows > 0
                && rows <= 4096
                && tokens.bytes >= rows * 4
                && residual.bytes >= rows * 4 * 4096 * 2
                && [tokens.device_id, residual.device_id, stream.device.id]
                    .iter()
                    .all(|&id| id == self.device.id),
            "ERNIE embedding extent/device"
        );
        let table = self.weights.tensor("model.embed_tokens.weight")?;
        // SAFETY: caller retains entry table, valid ids and four-stream residual.
        self.device.run(|| unsafe {
            self.device.library.cuda_embed_gather_bf16_async(
                table.ptr,
                201216,
                4096,
                tokens.ptr,
                std::ptr::null(),
                rows,
                4,
                std::ptr::null(),
                residual.ptr,
                stream.raw,
            )
        })
    }

    /// Native MLA KV-A is projected with its physical stride (576 BF16
    /// original or 640 compact/derived), then consumed by the corresponding
    /// candidate rank-pack ABI, which reads only columns [0,576).
    /// # Safety
    /// Retain the input and projected row-strided destination through pack.
    pub unsafe fn mla_kv_a(
        &self,
        layer: usize,
        rows: usize,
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
            self.weights.project(&stem, rows, x, out, scratch, stream)?;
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
    pub unsafe fn mla_attention(
        &self,
        layer: usize,
        owned_layer: usize,
        rows: usize,
        width: usize,
        table_stride: usize,
        x: Buffer,
        output: Buffer,
        cache: &CacheRank<'_>,
        phase: Buffer,
        unit: &AttentionUnit<'_>,
        scratch: Option<&ProjectionScratch<'_>>,
    ) -> Result<()> {
        let stream = unit.stream();
        let a = format!("model.layers.{layer}.self_attn");
        let i = format!("{a}.core_attention.indexer");
        let b = |name| unit.buffer(name);
        let (kv, index) = cache.mla_banks(owned_layer)?;
        ensure!(cache.mla_format() == self.mla.format() && unit.context() == self.mla.context()
            && stream.device.id == self.device.id && rows > 0 && rows <= self.query_rows
            && phase.bytes >= self.mla.context() * 64 * 4, "ERNIE MLA rank geometry");
        ensure!(self.weights.layout(&format!("{a}.kv_a_proj_with_mqa"))?.shape[0] == self.mla.stride(),
            "ERNIE MLA KV-A stride differs from bound producer");
        let t = |suffix: &str| self.weights.tensor(&format!("{a}.{suffix}"));
        self.device.run(|| unsafe {
            self.weights.project(&format!("{a}.q_a_proj"), rows, x, b("q_a")?, scratch, stream)?;
            self.mla_kv_a(layer, rows, x, b("kv_a")?, scratch, stream)?;
            self.mla.rank_pack([
                b("q_a")?, b("kv_a")?, t("q_a_layernorm.weight")?, t("kv_a_layernorm.weight")?,
                b("positions")?, b("slots")?, phase, b("q_c")?, kv,
            ], rows, stream)?;
            self.weights.project(&format!("{a}.q_b_proj"), rows, b("q_c")?, b("q_b")?, scratch, stream)?;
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
                b("positions")?, b("slots")?, phase, b("index_query")?, b("index_weights")?, index,
            ], rows, stream)?;
            self.mla.select([
                b("index_query")?, b("index_weights")?, index, b("positions")?, b("sequence_ids")?,
                b("pages")?, b("logits")?, b("prefix")?, b("values")?, b("indices")?,
                b("values_alt")?, b("indices_alt")?, b("selected")?, b("lengths")?,
            ], rows, width, table_stride, stream)?;
            self.mla.attention([
                b("query")?, kv, b("selected")?, b("lengths")?, t("core_attention.softmax_offset")?,
                b("latent")?, b("lse")?,
            ], rows, stream)?;
            self.mla.row_launch("ernie55_mla_uv", [b("latent")?, t("kv_b_proj.uv")?, b("uv")?], rows, stream)?;
            self.native.vha_partial(true, b("uv")?, t("vha_postmix_U")?, b("vha")?, rows, stream)?;
            self.native.mla_vha_apply([b("uv")?, t("vha_postmix_V")?, b("vha")?, b("mixed")?], rows, stream)?;
            self.weights.project(&format!("{a}.gate_proj"), rows, b("q_c")?, b("gate_logits")?, scratch, stream)?;
            self.native.output_gate(true, [b("mixed")?, b("gate_logits")?, b("gated")?], rows, stream)?;
            self.weights.project(&format!("{a}.o_proj"), rows, b("gated")?, output, scratch, stream)
        })
    }

    /// # Safety
    /// Scratch/inputs belong to this unit and survive the queued producer and
    /// E2 HCA operation. `positions` address the same absolute phase table.
    pub unsafe fn hca_input(
        &self,
        layer: usize,
        rows: usize,
        context: usize,
        x: Buffer,
        b: &HcaInput,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let a = format!("model.layers.{layer}.self_attn");
        let norm = self.weights.tensor(&format!("{a}.q_layernorm.weight"))?;
        ensure!(
            self.weights
                .layout(&format!("{a}.linear_q_down_proj"))?
                .shape
                == [1024, 4096],
            "HCA query down shape"
        );
        self.device.run(|| unsafe {
            self.weights.project(
                &format!("{a}.linear_q_down_proj"),
                rows,
                x,
                b.q_down,
                scratch,
                stream,
            )?;
            self.device.library.cuda_ds4_rmsnorm_bf16_rne_async(
                b.q_down,
                norm,
                b.q_latent,
                rows as i32,
                1024,
                1e-6,
                stream.raw,
            )?;
            self.weights.project(
                &format!("{a}.linear_q_up_proj"),
                rows,
                b.q_latent,
                b.q_raw,
                scratch,
                stream,
            )?;
            ensure!(
                rows > 0
                    && rows <= self.query_rows
                    && b.positions.bytes >= rows * 4
                    && b.phase.bytes >= context * 64 * 4
                    && b.query.bytes >= rows * (64 / self.ranks) * 512 * 2,
                "ERNIE HCA query extent"
            );
            self.query.launch(
                &[b.q_raw.ptr, b.positions.ptr, b.phase.ptr, b.query.ptr],
                &[cuteafd_ffi::programs::Scalar::I32(i32::try_from(rows)?)],
                stream.raw,
            )?;
            // SWA E2 owns KV norm + rotation + native record packing. Compressor
            // E2 owns its independent norm and phase after pooling.
            self.weights.project(
                &format!("{a}.linear_kv_proj"),
                rows,
                x,
                b.kv,
                scratch,
                stream,
            )?;
            self.weights.project(
                &format!("{a}.core_attention.compressor.linear_wkv"),
                rows,
                x,
                b.compress_kv,
                scratch,
                stream,
            )?;
            self.weights.project(
                &format!("{a}.core_attention.compressor.linear_wgate"),
                rows,
                x,
                b.compress_gate,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// `meta` is the uploaded device representation of `batch`, with the same
    /// absolute positions as `input`; this layer's unit is ordered after its
    /// previous unit by the shared prefill chain. Cache readers own the views.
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
        stream: &Stream<'_>,
    ) -> Result<()> {
        let a = format!("model.layers.{layer}.self_attn");
        let cp = format!("{a}.core_attention.compressor");
        let (pending_kv, pending_score) = cache.pending_planes(hca_index)?;
        let rows = batch.positions.len();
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
                },
                rows,
                batch.table_stride,
                stream,
            )?;
            cache.commit_swa(hca_index, batch, stream)
        })
    }

    /// # Safety
    /// Caller retains admitted mHC buffers. Alpha weights are packed in the
    /// exact E2 order during arena loading, not recomputed per row.
    pub unsafe fn mhc_pre(
        &self,
        layer: usize,
        ffn: bool,
        rows: usize,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        y: Buffer,
        scratch: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let tag = if ffn {
            "mlp_hyper_connection"
        } else {
            "self_attention_hyper_connection"
        };
        let p = format!("model.layers.{layer}.{tag}");
        let norm = format!(
            "model.layers.{layer}.{}.weight",
            if ffn {
                "post_attention_layernorm"
            } else {
                "input_layernorm"
            }
        );
        self.device.run(|| unsafe {
            self.native.mhc_pre(
                [
                    residual,
                    self.weights.tensor(&format!("{p}.mapping_proj.weight"))?,
                    self.weights.tensor(&format!("{p}.scale"))?,
                    self.weights.tensor(&format!("{p}.bias"))?,
                    self.weights.tensor(&norm)?,
                    post,
                    comb,
                    y,
                    scratch,
                ],
                rows,
                stream,
            )
        })
    }

    /// # Safety
    /// Ordinary complete output, not a partial rank output. The existing E2
    /// post mixer owns the residual combination arithmetic.
    pub unsafe fn mhc_post(
        &self,
        rows: usize,
        x: Buffer,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        self.device.run(|| unsafe {
            self.native
                .mhc_post([x, residual, post, comb, out], rows, stream)
        })
    }

    /// # Safety
    /// The E2 low-rank output is F32 and remains owned through the TP2 meet.
    pub unsafe fn hca_vha_partial(
        &self,
        layer: usize,
        rows: usize,
        o: Buffer,
        z: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let u = self
            .weights
            .tensor(&format!("model.layers.{layer}.self_attn.vha_postmix_U"))?;
        self.device
            .run(|| unsafe { self.native.vha_partial(false, o, u, z, rows, stream) })
    }

    /// # Safety
    /// `z` is complete across all heads, with phase and position views retained.
    pub unsafe fn hca_vha_apply(
        &self,
        layer: usize,
        rows: usize,
        o: Buffer,
        z: Buffer,
        positions: Buffer,
        phase: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let v = self
            .weights
            .tensor(&format!("model.layers.{layer}.self_attn.vha_postmix_V"))?;
        self.device.run(|| unsafe {
            self.native
                .hca_vha_apply([o, v, z, positions, phase, out], rows, stream)
        })
    }

    /// # Safety
    /// `mixed` is the E2 HCA apply result with the complete FP32 VHA meet.
    /// Group planes are independent, nonaliasing scratch; input/output rows
    /// and lane storage survive until this stream drains.
    pub unsafe fn hca_output(
        &self,
        layer: usize,
        rows: usize,
        b: &HcaOutput,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let a = format!("model.layers.{layer}.self_attn");
        let count = 8 / self.ranks;
        ensure!(
            rows > 0
                && rows <= 4096
                && stream.device.id == self.device.id
                && b.mixed.bytes >= rows * count * 4096 * 2
                && b.group_in.bytes >= rows * 4096 * 2
                && b.group_out.bytes >= rows * 1024 * 2
                && b.grouped.bytes >= rows * count * 1024 * 2,
            "ERNIE HCA group views"
        );
        self.device.run(|| unsafe {
            for local in 0..count {
                let g = self.rank * count + local;
                let stem = format!("{a}.linear_o_group_proj.groups.{g}");
                ensure!(
                    self.weights.layout(&stem)?.shape == [1024, 4096],
                    "HCA group geometry"
                );
                self.device.library.copy_d2d_2d_async(
                    b.group_in,
                    8192,
                    view(b.mixed, local * 8192)?,
                    count * 8192,
                    8192,
                    rows,
                    stream.raw,
                )?;
                self.weights
                    .project(&stem, rows, b.group_in, b.group_out, scratch, stream)?;
                self.device.library.copy_d2d_2d_async(
                    view(b.grouped, local * 2048)?,
                    count * 2048,
                    b.group_out,
                    2048,
                    2048,
                    rows,
                    stream.raw,
                )?;
            }
            self.weights.project(
                &format!("{a}.gate_proj"),
                rows,
                b.q_latent,
                b.gate_logits,
                scratch,
                stream,
            )?;
            self.native
                .output_gate(false, [b.grouped, b.gate_logits, b.gated], rows, stream)?;
            self.weights.project(
                &format!("{a}.o_proj"),
                rows,
                b.gated,
                b.output,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// Scratch is lane-local and all views are retained; TP2 downstream
    /// completes the F32 partial and applies one egress before residual use.
    pub unsafe fn ffn(
        &self,
        layer: usize,
        shared: bool,
        rows: usize,
        x: Buffer,
        b: &FfnBuffers,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let (base, gate, up, down) = if shared {
            (
                format!("model.layers.{layer}.block_sparse_moe.shared_experts"),
                "w1",
                "w3",
                "w2",
            )
        } else {
            (
                format!("model.layers.{layer}.mlp"),
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        };
        let width = self.weights.layout(&format!("{base}.{gate}"))?.shape[0];
        self.device.run(|| unsafe {
            self.weights
                .project(&format!("{base}.{gate}"), rows, x, b.gate, scratch, stream)?;
            self.weights
                .project(&format!("{base}.{up}"), rows, x, b.up, scratch, stream)?;
            self.rowwise
                .situ(b.gate, b.up, b.activated, rows, width, stream.raw)?;
            self.weights.project(
                &format!("{base}.{down}"),
                rows,
                b.activated,
                b.output,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// The expert execution owner consumes the retained BF16 latent and route
    /// views. Routing weights are F32 and only the E2 router selects IDs.
    pub unsafe fn latent_route(
        &self,
        layer: usize,
        rows: usize,
        x: Buffer,
        latent: Buffer,
        ids: Buffer,
        probs: Buffer,
        router_scratch: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let p = format!("model.layers.{layer}.block_sparse_moe");
        self.device.run(|| unsafe {
            self.native.router(
                [
                    x,
                    self.weights.tensor(&format!("{p}.gate.weight"))?,
                    self.weights.tensor(&format!("{p}.gate.weight_1"))?,
                    self.weights
                        .tensor(&format!("{p}.e_score_correction_bias"))?,
                    self.weights
                        .tensor(&format!("{p}.gate.routed_scaling_factor_param"))?,
                    ids,
                    probs,
                    router_scratch,
                ],
                rows,
                stream,
            )?;
            self.weights.project(
                &format!("{p}.fc1_latent_proj"),
                rows,
                x,
                latent,
                scratch,
                stream,
            )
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

    /// # Safety
    /// Both outputs are complete (shared K-split egress and replicated latent
    /// expansion), with disjoint output retained through the E2 mHC post.
    pub unsafe fn join_moe(
        &self,
        rows: usize,
        routed: Buffer,
        shared: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= 4096 && stream.device.id == self.device.id,
            "ERNIE MoE join geometry"
        );
        self.device.run(|| unsafe {
            self.add
                .launch(routed, shared, out, rows * 4096, stream.raw)
        })
    }

    /// # Safety
    /// `routed_sum` is the complete F32 weighted sum across workers/devices.
    /// In particular no rank-local `latent_norm` is allowed before the meet.
    pub unsafe fn latent_finish(
        &self,
        layer: usize,
        rows: usize,
        routed_sum: Buffer,
        normalized: Buffer,
        output: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let p = format!("model.layers.{layer}.block_sparse_moe");
        let weight = self.weights.tensor(&format!("{p}.latent_norm.weight"))?;
        self.device.run(|| unsafe {
            self.rowwise
                .latent_norm(routed_sum, weight, normalized, rows, stream.raw)?;
            self.weights.project(
                &format!("{p}.fc2_latent_proj"),
                rows,
                normalized,
                output,
                scratch,
                stream,
            )
        })
    }
}

/// Ordinary layer executor inputs. Both prefill Units and decode appends
/// arrive through HcaBatch; the MLA owner derives its exact page/phase metadata
/// from there. Residual and output views belong to the scheduled unit, while
/// the attention section scratch is stream-serialized across units.
pub(crate) struct OrdinaryRank<'r, 'w, 'a> {
    pub forward: &'r Forward<'w, 'a>,
    pub cache: &'r CacheRank<'a>,
    pub phases: &'r super::mla::TargetPhases<'a>,
    pub section: &'r AttentionUnit<'a>,
    pub ordinary: &'r OrdinaryUnit<'a>,
    pub scratch: Option<&'r ProjectionScratch<'a>>,
    pub residual: Buffer,
    pub output: Buffer,
}

impl OrdinaryRank<'_, '_, '_> {
    fn b(&self, name: &str) -> Result<Buffer> { self.ordinary.buffer(name) }

    unsafe fn pre(&self, layer: usize, rows: usize) -> Result<()> {
        self.validate_rows(rows)?;
        unsafe { self.forward.mhc_pre(layer, false, rows, self.residual, self.b("post")?,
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

    unsafe fn post(&self, rows: usize, delta: Buffer) -> Result<()> {
        unsafe { self.forward.mhc_post(rows, delta, self.residual, self.b("post")?,
            self.b("comb")?, self.output, self.section.stream()) }
    }

    unsafe fn hca_produce(&self, layer: usize, hca_index: usize, batch: &HcaBatch) -> Result<()> {
        self.section.upload_hca(batch)?;
        let b = |n| self.b(n);
        let input = HcaInput {
            q_down: b("q_down")?, q_latent: b("q_latent")?, q_raw: b("q_raw")?,
            query: b("query")?, kv: b("kv")?, compress_kv: b("compress_kv")?,
            compress_gate: b("compress_gate")?, positions: self.section.buffer("positions")?,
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
        let stream = self.section.stream();
        unsafe {
            self.forward.hca_input(layer, rows, self.section.context(), b("normalized")?, &input, self.scratch, stream)?;
            self.forward.hca_read(layer, hca_index, &input, &meta, batch, self.cache, b("attention")?, b("lse")?, stream)?;
            self.forward.hca_vha_partial(layer, rows, b("attention")?, b("vha_partial")?, stream)
        }
    }

    unsafe fn hca_finish(&self, layer: usize, rows: usize, vha: Buffer, output: Buffer) -> Result<()> {
        let b = |n| self.b(n);
        let stream = self.section.stream();
        unsafe {
            self.forward.hca_vha_apply(layer, rows, b("attention")?, vha, self.section.buffer("positions")?,
                self.phases.hca.buffer, b("mixed")?, stream)?;
            self.forward.hca_output(layer, rows, &HcaOutput {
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
pub(crate) unsafe fn ordinary_attention(
    cfg: &cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig,
    layer: usize,
    batch: &HcaBatch,
    ranks: &[OrdinaryRank<'_, '_, '_>],
    exchange: Option<(&PeerExchange<'_>, &F32Meet<'_>, [usize; 2])>,
) -> Result<()> {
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
        unsafe { r.pre(layer, rows)?; }
    }
    if let Some(owner) = cfg.mla_owner(layer, ranks.len()) {
        let ordinal = cfg.mla_layers().iter().position(|&l| l == layer)
            .ok_or_else(|| anyhow::anyhow!("ERNIE MLA layer ordinal"))? / ranks.len();
        let r = &ranks[owner];
        let mla = r.cache.mla_batch(batch, r.section.context())?;
        r.section.upload(&mla)?;
        let delta = r.b("delta")?;
        unsafe {
            r.forward.mla_attention(layer, ordinal, rows, mla.width, mla.table_stride,
                r.b("normalized")?, delta, r.cache, r.phases.mla.buffer, r.section, r.scratch)?;
        }
        if ranks.len() == 2 {
            let (peer, _, [_, slot]) = exchange.unwrap();
            let bytes = rows * 4096 * 2;
            let other = 1 - owner;
            // Only the layer owner publishes; peer consumes the BF16 delta
            // after the matching shared wait, without an extra reduction.
            peer.push(owner, slot, delta.ptr, bytes)?;
            peer.wait(other, slot)?;
            let remote = Buffer { ptr: peer.recv(other, slot)?, bytes, device_id: peer.device(other), flags: 0 };
            unsafe { ranks[other].post(rows, remote)?; }
        }
        unsafe { r.post(rows, delta)?; }
    } else {
        let hca_index = cfg.hca_layers().iter().position(|&l| l == layer)
            .ok_or_else(|| anyhow::anyhow!("ERNIE HCA layer ordinal"))?;
        for r in ranks {
            unsafe { r.hca_produce(layer, hca_index, batch)?; }
        }
        if ranks.len() == 1 {
            let r = &ranks[0];
            unsafe {
                r.hca_finish(layer, rows, r.b("vha_partial")?, r.b("delta")?)?;
                r.post(rows, r.b("delta")?)?;
            }
        } else {
            let (peer, meet, [vha_slot, output_slot]) = exchange.unwrap();
            let a = &ranks[0];
            let b = &ranks[1];
            unsafe {
                meet.sum(peer, vha_slot, rows * 16 * 512,
                    [a.b("vha_partial")?, b.b("vha_partial")?], [a.b("vha_sum")?, b.b("vha_sum")?])?;
                for r in ranks { r.hca_finish(layer, rows, r.b("vha_sum")?, r.b("partial")?)?; }
                meet.sum(peer, output_slot, rows * 4096,
                    [a.b("partial")?, b.b("partial")?], [a.b("sum")?, b.b("sum")?])?;
                for r in ranks {
                    r.forward.weights.egress(&format!("model.layers.{layer}.self_attn.o_proj"), rows,
                        r.b("sum")?, r.b("delta")?, r.section.stream())?;
                    r.post(rows, r.b("delta")?)?;
                }
            }
        }
    }
    Ok(())
}

/// Dense layers use the same ordinary mHC/FFN buffers and rank-ordered
/// exchange as routed layers will use for their shared expert. This is a
/// complete local FFN section, not a substitute for routed experts.
///
/// # Safety
/// The caller orders this section after attention, with residual/output
/// supplied from the unit's alternating residual views. The exchange slot
/// must be exclusive until both rank consumers complete.
pub(crate) unsafe fn ordinary_local_ffn(
    cfg: &cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig,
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
        r.validate_rows(rows)?;
        let stream = r.section.stream();
        unsafe {
            r.forward.mhc_pre(layer, true, rows, r.residual, r.b("post")?,
                r.b("comb")?, r.b("normalized")?, r.b("mhc_scratch")?, stream)?;
            r.forward.ffn(layer, false, rows, r.b("normalized")?, &FfnBuffers {
                gate: r.b("ffn_gate")?, up: r.b("ffn_up")?, activated: r.b("ffn_activated")?,
                output: r.b(if ranks.len() == 2 { "partial" } else { "delta" })?,
            }, r.scratch, stream)?;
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
    for r in ranks { unsafe { r.post(rows, r.b("delta")?)?; } }
    Ok(())
}

/// Full-precision TP2 meet for HCA VHA z, K-split linear cores, or routed
/// latent partials. Queue both producers before either wait; use the shared
/// device exchange's terminal ownership. An execution unit owns the slot
/// until both consumers have finished (the shared stage chain orders reuse).
pub(crate) struct F32Meet<'a> {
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
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("ERNIE F32 meet extent"))?;
        ensure!(
            bytes > 0 && bytes <= exchange.slot_bytes(),
            "ERNIE F32 meet slot extent"
        );
        for rank in 0..2 {
            ensure!(
                [local[rank], out[rank]]
                    .iter()
                    .all(|b| b.device_id == exchange.device(rank)
                        && b.bytes >= bytes
                        && !b.ptr.is_null()),
                "ERNIE F32 meet rank views"
            );
        }
        for rank in 0..2 {
            exchange.push(rank, slot, local[rank].ptr, bytes)?;
        }
        for rank in 0..2 {
            exchange.wait(rank, slot)?;
            let peer = Buffer {
                ptr: exchange.recv(rank, slot)?,
                bytes,
                device_id: exchange.device(rank),
                flags: 0,
            };
            let (a, b) = if rank == 0 {
                (local[rank], peer)
            } else {
                (peer, local[rank])
            };
            // SAFETY: matching device wait precedes the rank-ordered add.
            exchange.on(rank, || unsafe {
                self.adds[rank].launch(a, b, out[rank], count, exchange.stream(rank))
            })?;
        }
        Ok(())
    }
}

/// TP2 vocabulary exchange uses the shared event-ordered head handoff; only
/// the lead holds full logits and runs multimax. Scratch belongs to this
/// head batch and the handoff orders its reuse after the pitched gather.
pub(crate) struct HeadPairBuffers {
    pub features: Buffer,
    pub remote_features: Buffer,
    pub shard: [Buffer; 2],
    pub full: Buffer,
    pub transformed: Buffer,
}
/// # Safety
/// Lead and peer heads/streams match the handoff's device owners. All views
/// survive the head projection, pitched gather and subsequent multimax.
pub(crate) unsafe fn head_pair(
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
pub(crate) struct OrdinaryUnit<'a> {
    arena: crate::shared::memory::weight_arena::DeviceArena<
        'a,
        cuteafd_core::memory_layout::arena_class::ReadWrite,
    >,
}
impl<'a> OrdinaryUnit<'a> {
    pub fn allocate(
        device: Device<'a>,
        layout: cuteafd_loader::serving_capacity::WeightArenaLayout,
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
}
