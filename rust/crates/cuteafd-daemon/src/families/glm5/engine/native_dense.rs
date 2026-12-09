//! GLM 5.3 attention producers, o_proj and dense FFNs over an EXLR8 checkpoint's
//! own dense operands (`weights::GlmLayer::native`), composed from the shared
//! native dense linears and the format-neutral GLM attention stages. The
//! official fused programs are untouched; a native layer replaces exactly the
//! four entry points (`producer`, `index_producer`, `o_proj`, `ffn_on`) and
//! writes the same outputs (KV record, `query`, `q_resid`, FP8 index query and
//! head weights, `delta`, FFN output) into the same workspace buffers.
//!
//! Trellis dense prefill uses BF16 activations/MMA over exact E4M3 weights;
//! MXFP8 and int4 retain their native BF16-activation kernels. No activation
//! quantization records are admitted unless A8 prefill is explicitly selected.
//!
//! Trellis transforms: `rotated = H128(x * suh)` before the core, `H128(acc) *
//! svh` after. Split projections apply svh per rank (o by input columns, down
//! by intermediate) before the existing BF16 partial exchange, the order the
//! shared trellis ABI permits ("transform each rank then reduce BF16 outputs").
use super::*;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
pub(crate) use crate::shared::experts::exlr8::dense_execution::NativePrograms;
use crate::shared::experts::exlr8::dense_execution::{NativeOut, ScratchOwner};
pub(super) use crate::shared::experts::exlr8::dense_execution::DECODE_ROWS as NATIVE_DECODE_ROWS;

/// Per-lane native scratch: one rotated input, the trellis core's pointer
/// table/scales/partials, an F32 accumulator and BF16 intermediates.
pub(crate) struct NativeScratch<'a> {
    linear: ScratchOwner<'a>,
    qkv: Dev<'a>,
    q: Dev<'a>,
    gate: Dev<'a>,
    up: Dev<'a>,
    hidden: Dev<'a>,
    kw: Dev<'a>,
    iq: Dev<'a>,
    values: Dev<'a>,
}

impl<'a> NativeScratch<'a> {
    pub(crate) fn new(engine: &GlmEngine<'a>,
        layout: &cuteafd_loader::families::glm5::native::ScratchLayout) -> Result<Self> {
        let _scope = cuteafd_ffi::memory_ledger::scope("native-dense-scratch");
        let device = crate::shared::memory::device::Device {
            library: engine.library, id: engine.library.cuda_get_device()? };
        let stage = |name| engine.alloc(*layout.stages.get(name).context("GLM native stage layout")?);
        Ok(Self { linear: ScratchOwner::new(device, &layout.linear)?,
            qkv: stage("qkv")?, q: stage("q")?, gate: stage("gate")?, up: stage("up")?,
            hidden: stage("hidden")?, kw: stage("kw")?, iq: stage("iq")?, values: stage("values")? })
    }
}

impl NativeScratch<'_> {
    /// Actual retained owners, independent of requested scratch extents.
    pub(super) fn allocation_buffers(&self) -> Vec<(&'static str, Buffer)> {
        let linear = self.linear.view();
        let mut out = vec![
            ("linear.rotated", linear.rotated), ("linear.table", linear.table),
            ("linear.block_scales", linear.block_scales), ("linear.partial", linear.partial),
            ("linear.acc", linear.acc), ("stage.qkv", self.qkv.buffer), ("stage.q", self.q.buffer),
            ("stage.gate", self.gate.buffer), ("stage.up", self.up.buffer),
            ("stage.hidden", self.hidden.buffer), ("stage.kw", self.kw.buffer),
            ("stage.iq", self.iq.buffer), ("stage.values", self.values.buffer),
        ];
        if let Some(records) = linear.records { out.push(("linear.records", records)); }
        out
    }
}

/// A buffer's first `bytes`.
fn head(buffer: Buffer, bytes: usize) -> Result<Buffer> {
    ensure!(bytes <= buffer.bytes, "native view of {bytes} B past a {} B buffer", buffer.bytes);
    Ok(Buffer { bytes, ..buffer })
}

impl<'a> GlmEngine<'a> {
    fn native_programs(&self, rank: usize) -> Result<&NativePrograms<'a>> {
        self.native_dense.get(rank).and_then(Option::as_ref).context("native dense programs on this rank")
    }

    fn native_scratch<'w>(&self, _rank: usize, w: &'w Workspace<'_>) -> Result<&'w NativeScratch<'w>> {
        w.native_dense.as_deref().context("prefill native dense scratch")
    }

    /// `out = x @ W^T` (F32 `[rows, N]`) for native projection `projection` of
    /// `layer` on `rank`, the trellis transforms included (`out_bf16`: the
    /// output transform's BF16 rows; else F32 core output for MXFP8/int4).
    /// Returns which buffer holds the result: F32 accumulator or BF16 `bf16_out`.
    #[allow(clippy::too_many_arguments)]
    fn native_linear(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, projection: &str,
        x: Buffer, rows: usize, bf16_out: Buffer) -> Result<NativeOut> {
        let programs = self.native_programs(rank)?;
        let s = self.native_scratch(rank, w)?;
        let projection_geometry = layer.native_projections.get(projection).context("native projection geometry")?;
        self.on(rank, || programs.linear(projection_geometry,
            |component| layer.native(&cuteafd_loader::plan::exlr8::dense::requests::key(projection, component)),
            s.linear.view(),
            x, rows, bf16_out, self.exlr8_prefill_activations == super::super::Exlr8PrefillActivations::A8,
            self.stream_of(rank)))
    }

    /// F32 accumulator rows narrowed (RNE) into BF16 `out` (contiguous `[rows, n]`).
    fn native_narrow(&self, rank: usize, w: &Workspace<'_>, rows: usize, n: usize, out: Buffer) -> Result<()> {
        let s = self.native_scratch(rank, w)?;
        // SAFETY: acc holds rows x n F32, out rows x n BF16, both on this rank's stream.
        self.on(rank, || unsafe { self.library.cuda_f32_to_bf16_async(head(s.linear.view().acc, rows * n * 4)?,
            head(out, rows * n * 2)?, rows * n, self.stream_of(rank)) })
    }

    /// Native MLA producer: q_a | kv_a -> rank_pack (KV record, q_resid) ->
    /// q_b -> absorb + query RoPE into `query` (rows `query_pitch` apart under context).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn native_producer(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize,
        cap: &str, kv: Buffer, query: *mut c_void, context: bool) -> Result<()> {
        let s = self.native_scratch(rank, w)?;
        let programs = self.native_programs(rank)?;
        let stream = self.stream_of(rank);
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        let heads = self.cfg.heads / if layer.attention_split { 2 } else { 1 };
        let prefix = if layer.attention_split { "glm2" } else { "glm" };
        let suffix = if context { "_context" } else { "" };
        let chunk_max = if is_decode_cap(cap) { NATIVE_DECODE_ROWS } else { rows.max(1) };
        let stage_cap = if is_decode_cap(cap) && rows > NATIVE_DECODE_ROWS { "m64" } else { cap };
        let query_row_bytes = (if context { self.cfg.heads } else { heads }) * 576 * 2;
        for first in (0..rows).step_by(chunk_max) {
            let count = (rows - first).min(chunk_max);
            let x = crate::shared::prefix::view(w.x.buffer, first * self.cfg.hidden * 2, count * self.cfg.hidden * 2)?;
            for (projection, pack) in [("q_a", "exlr8_dense_f32_narrow_pack_n2048_p2624"), ("kv_a", "exlr8_dense_f32_narrow_pack_n576_p2624")] {
                self.native_linear(rank, w, layer, projection, x, count, s.q.buffer)?;
                let c0 = if projection == "q_a" { 0 } else { self.cfg.q_lora_rank as u32 };
                // SAFETY: acc holds the projection's F32 rows; qkv holds count x 2624 BF16.
                self.on(rank, || unsafe { programs.companion(pack)?.launch(&[s.linear.view().acc.ptr, s.qkv.buffer.ptr],
                    count as u32, c0, stream).map_err(anyhow::Error::from) })?;
            }
            let positions = crate::shared::prefix::view(w.positions.buffer, first * 8, count * 8)?;
            let slots = crate::shared::prefix::view(w.slots.buffer, first * 8, count * 8)?;
            let q_resid = crate::shared::prefix::view(w.q_resid.buffer, first * self.cfg.q_lora_rank * 2, count * self.cfg.q_lora_rank * 2)?;
            // SAFETY: caller owns `rows` rows of `query` at `query_row_bytes` pitch.
            let query_chunk = unsafe { query.cast::<u8>().add(first * query_row_bytes).cast::<c_void>() };
            self.run_on(rank, &format!("{prefix}_stage_rank_pack_{stage_cap}"), &[("qkv", s.qkv.buffer.ptr),
                ("q_norm", layer.ptr("q_a_norm")?), ("kv_norm", layer.ptr("kv_a_norm")?),
                ("positions", positions.ptr), ("slots", slots.ptr), ("cos_sin", cos_sin.buffer.ptr),
                ("q_resid", q_resid.ptr), ("cache", kv.ptr)], &[Scalar::I32(count as i32)])?;
            let q_bytes = count * heads * 256 * 2;
            match self.native_linear(rank, w, layer, "q_b", q_resid, count, s.q.buffer)? {
                NativeOut::F32 { n } => self.native_narrow(rank, w, count, n, head(s.q.buffer, q_bytes)?)?,
                NativeOut::Bf16 { .. } => {}
            }
            self.run_on(rank, &format!("{prefix}_stage_absorb{suffix}_{stage_cap}"), &[("a", s.q.buffer.ptr),
                ("w", layer.ptr("w_uk_fp8")?), ("scale", layer.ptr("w_uk_scale")?), ("out", query_chunk)], &[Scalar::I32(count as i32)])?;
            self.run_on(rank, &format!("{prefix}_stage_query_rope{suffix}_{stage_cap}"), &[("q", s.q.buffer.ptr),
                ("positions", positions.ptr), ("cos_sin", cos_sin.buffer.ptr), ("query", query_chunk)], &[Scalar::I32(count as i32)])?;
        }
        Ok(())
    }

    /// Native DSA index producer: index_q over q_resid, index_k | weights over x,
    /// then index_post (keys into `index_cache`, FP8 query, head weights).
    pub(super) fn native_index_producer(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize,
        cap: &str, index_cache: Buffer) -> Result<()> {
        let s = self.native_scratch(rank, w)?;
        let programs = self.native_programs(rank)?;
        let stream = self.stream_of(rank);
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        let ih = self.cfg.index_heads;
        let chunk_max = if is_decode_cap(cap) { NATIVE_DECODE_ROWS } else { rows.max(1) };
        let stage_cap = if is_decode_cap(cap) && rows > NATIVE_DECODE_ROWS { "m64" } else { cap };
        let q_fp8_row = ih * self.cfg.index_head_dim;
        for first in (0..rows).step_by(chunk_max) {
            let count = (rows - first).min(chunk_max);
            let q_resid = crate::shared::prefix::view(w.q_resid.buffer, first * self.cfg.q_lora_rank * 2, count * self.cfg.q_lora_rank * 2)?;
            let n = match self.native_linear(rank, w, layer, "index_q", q_resid, count, s.iq.buffer)? {
                NativeOut::F32 { n } => n, NativeOut::Bf16 { .. } => anyhow::bail!("index_q is MXFP8") };
            self.native_narrow(rank, w, count, n, s.iq.buffer)?;
            let x = crate::shared::prefix::view(w.x.buffer, first * self.cfg.hidden * 2, count * self.cfg.hidden * 2)?;
            self.native_linear(rank, w, layer, "index_k", x, count, s.q.buffer)?;
            // SAFETY (both): acc holds the F32 rows; kw holds count x (128 + I) BF16; weights_proj is resident.
            self.on(rank, || unsafe { programs.companion("exlr8_dense_f32_narrow_pack_n128_p160")?
                .launch(&[s.linear.view().acc.ptr, s.kw.buffer.ptr], count as u32, 0, stream).map_err(anyhow::Error::from) })?;
            self.on(rank, || unsafe { programs.companion("exlr8_dense_bf16_index_weights")?
                .launch(&[x.ptr, layer.native(&cuteafd_loader::plan::exlr8::dense::requests::key("index_w", "bf16"))?.ptr, s.linear.view().acc.ptr],
                    count as u32, 0, stream)?;
                programs.companion("exlr8_dense_f32_narrow_pack_n32_p160")?
                    .launch(&[s.linear.view().acc.ptr, s.kw.buffer.ptr], count as u32, 128, stream).map_err(anyhow::Error::from) })?;
            let positions = crate::shared::prefix::view(w.positions.buffer, first * 8, count * 8)?;
            let slots = crate::shared::prefix::view(w.slots.buffer, first * 8, count * 8)?;
            let q_fp8 = crate::shared::prefix::view(w.q_fp8.buffer, first * q_fp8_row, count * q_fp8_row)?;
            let head_weights = crate::shared::prefix::view(w.head_weights.buffer, first * ih * 4, count * ih * 4)?;
            self.run_on(rank, &format!("glm_stage_index_post_{stage_cap}"), &[("iq", s.iq.buffer.ptr), ("kw", s.kw.buffer.ptr),
                ("positions", positions.ptr), ("slots", slots.ptr), ("cos_sin", cos_sin.buffer.ptr),
                ("k_weight", layer.ptr("k_norm_w")?), ("k_bias", layer.ptr("k_norm_b")?), ("q_fp8", q_fp8.ptr),
                ("head_weights", head_weights.ptr), ("cache", index_cache.ptr)], &[Scalar::I32(count as i32)])?;
        }
        Ok(())
    }

    /// Native W_UV + o_proj of this rank's heads over `attn` into `delta` (BF16;
    /// a rank's svh-transformed partial under a head split).
    pub(super) fn native_o_proj(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize, cap: &str)
        -> Result<()> {
        let s = self.native_scratch(rank, w)?;
        let prefix = if layer.attention_split { "glm2" } else { "glm" };
        let heads = self.cfg.heads / if layer.attention_split { 2 } else { 1 };
        let chunk_max = if is_decode_cap(cap) { NATIVE_DECODE_ROWS } else { rows.max(1) };
        let stage_cap = if is_decode_cap(cap) && rows > NATIVE_DECODE_ROWS { "m64" } else { cap };
        for first in (0..rows).step_by(chunk_max) {
            let count = (rows - first).min(chunk_max);
            let attn = crate::shared::prefix::view(w.attn.buffer, first * heads * 512 * 2, count * heads * 512 * 2)?;
            let delta = crate::shared::prefix::view(w.delta.buffer, first * self.cfg.hidden * 2, count * self.cfg.hidden * 2)?;
            self.run_on(rank, &format!("{prefix}_stage_values_{stage_cap}"), &[("a", attn.ptr),
                ("w", layer.ptr("w_uv_fp8")?), ("scale", layer.ptr("w_uv_scale")?), ("out", s.values.buffer.ptr)],
                &[Scalar::I32(count as i32)])?;
            let values = head(s.values.buffer, count * heads * self.cfg.v_head_dim * 2)?;
            match self.native_linear(rank, w, layer, "o", values, count, delta)? {
                NativeOut::F32 { n } => self.native_narrow(rank, w, count, n, delta)?,
                NativeOut::Bf16 { .. } => {}
            }
        }
        Ok(())
    }

    /// Native dense SwiGLU MLP (layers before the first MoE layer) into `out`.
    pub(super) fn native_ffn(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize, decode: bool, out: Buffer)
        -> Result<()> {
        let s = self.native_scratch(rank, w)?;
        let programs = self.native_programs(rank)?;
        let inter = self.cfg.dense_intermediate / if layer.split { 2 } else { 1 };
        let chunk_max = if decode { NATIVE_DECODE_ROWS } else { rows.max(1) };
        for first in (0..rows).step_by(chunk_max) {
            let count = (rows - first).min(chunk_max);
            let x = crate::shared::prefix::view(w.x.buffer, first * self.cfg.hidden * 2, count * self.cfg.hidden * 2)?;
            let out_chunk = crate::shared::prefix::view(out, first * self.cfg.hidden * 2, count * self.cfg.hidden * 2)?;
            for (projection, dst) in [("gate", s.gate.buffer), ("up", s.up.buffer)] {
                match self.native_linear(rank, w, layer, projection, x, count, dst)? {
                    NativeOut::Bf16 { .. } => {}
                    NativeOut::F32 { .. } => anyhow::bail!("dense {projection} is trellis"),
                }
            }
            // SAFETY: gate/up/hidden hold count x inter BF16 on this rank's stream.
            self.on(rank, || unsafe { programs.companion(&format!("exlr8_dense_swiglu_split_i{inter}"))?
                .launch(&[s.gate.buffer.ptr, s.up.buffer.ptr, s.hidden.buffer.ptr], count as u32, 0, self.stream_of(rank))
                .map_err(anyhow::Error::from) })?;
            match self.native_linear(rank, w, layer, "down", head(s.hidden.buffer, count * inter * 2)?, count, out_chunk)? {
                NativeOut::Bf16 { .. } => {}
                NativeOut::F32 { .. } => anyhow::bail!("dense down is trellis"),
            }
        }
        Ok(())
    }
}

impl<'a> GlmEngine<'a> {
    fn core_programs(&self, rank: usize) -> Result<&super::super::core_runtime::CorePrograms<'a>> {
        self.core_programs.get(rank).and_then(Option::as_ref).context("GLM K6 programs not bound")
    }

    fn core_scratch<'w>(&self, w: &'w Workspace<'_>) -> Result<&'w super::super::core_runtime::CoreScratch<'w>> {
        w.core.as_deref().context("GLM K6 scratch not admitted")
    }

    fn core_shape(layer: &GlmLayer<'_>, key: &str) -> Result<[usize; 2]> {
        layer.core.get(key).map(|w| w.shape).or_else(|| layer.attention_native.get(key).map(|w| w.layout.shape))
            .with_context(|| format!("GLM missing staged projection {key}"))
    }

    /// True when an input-split projection requires a dedicated core exchange
    /// before the next norm (`o` and dense `down`). MoE `shared_experts.down`
    /// (`!layer.dense`) writes each rank's BF16 partial directly into `w.shared`
    /// so the regular FFN exchange (`tp2_publish` / Spark `ffn_norm`) sums once
    /// without a redundant mid-FFN transfer, barrier, or pre-egress narrowing.
    pub(super) fn core_split(layer: &GlmLayer<'_>, key: &str) -> bool {
        if !layer.dense && key == "down" {
            return false;
        }
        layer.core.get(key).is_some_and(|weight|
            weight.side == cuteafd_loader::formats::dense_trellis::TrellisSide::Input)
            || layer.attention_native.get(key).is_some_and(|w| w.layout.ranks > 1
                && w.layout.split == cuteafd_loader::formats::trellis_core::CoreSplit::Input)
    }

    /// Native cores occupy a disjoint partition of each existing receive slot:
    /// the following routed/BF16 publication must not overwrite a live core.
    fn core_received(&self, rank: usize, slot: usize, rows: usize, element_bytes: usize) -> Result<Buffer> {
        let exchange = self.exchange()?;
        let offset = self.prefill_rows.max(self.decode_rows) * self.cfg.hidden * self.tp2_exchange.element_bytes();
        let bytes = rows * self.cfg.hidden * element_bytes;
        ensure!(offset + bytes <= exchange.slot_bytes(), "GLM K6 peer core exceeds admitted receive slot");
        let base = Buffer { ptr: exchange.recv(rank, slot)?, bytes: exchange.slot_bytes(),
            device_id: exchange.device(rank), flags: 0 };
        crate::shared::prefix::view(base, offset, bytes)
    }

    pub(super) fn publish_projection(&self, rank: usize, index: usize, lane: usize,
        w: &Workspace<'_>, layer: &GlmLayer<'_>, key: &str, rows: usize) -> Result<()> {
        let at = slot(index, key == "down", lane);
        if Self::core_split(layer, key) {
            let core = &w.core_rows.as_ref().context("GLM K6 retained core rows")?[usize::from(key == "down")];
            let dst = self.core_received(1 - rank, at, rows, 2)?;
            if layer.attention_native.contains_key(key) {
                let live_ptr = self.active_live_rows(rank);
                if !live_ptr.is_null() {
                    self.exchange()?.push_partial_to_live(rank, at, core.buffer, w.delta.buffer, dst.ptr,
                        rows, self.cfg.hidden, live_ptr)
                } else {
                    self.exchange()?.push_partial_to(rank, at, core.buffer, w.delta.buffer, dst.ptr, rows * self.cfg.hidden)
                }
            } else {
                self.exchange()?.push_to(rank, at, core.buffer.ptr, dst.ptr, rows * self.cfg.hidden * 2)
            }
        } else {
            self.exchange()?.push(rank, at, w.delta.buffer.ptr, rows * self.cfg.hidden * 2)
        }
    }

    pub(super) fn reduce_projection(&self, rank: usize, index: usize, lane: usize, w: &Workspace<'_>,
        layer: &GlmLayer<'_>, key: &str, rows: usize, output: Buffer) -> Result<()> {
        let programs = self.core_programs(rank)?;
        let retained = w.core_rows.as_ref().context("GLM K6 retained core rows")?;
        let local = retained[usize::from(key == "down")].buffer;
        let peer = self.core_received(rank, slot(index, key == "down", lane), rows, 2)?;
        let step_header = self.active_step_header(rank);
        let live_ptr = step_header.map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr);
        if layer.attention_native.contains_key(key) {
            return if !live_ptr.is_null() {
                self.exchange()?.reduce_partial_narrow_on_live(
                    rank, w.delta.buffer, peer.ptr, retained[2].buffer, output,
                    rows, self.cfg.hidden, live_ptr, self.stream_of(rank),
                )
            } else {
                self.exchange()?.reduce_partial_narrow_on(
                    rank, w.delta.buffer, peer.ptr, retained[2].buffer, output, rows * self.cfg.hidden, self.stream_of(rank),
                )
            };
        }
        // Trellis projections widen retained BF16 cores before the complete H128/svh egress.
        let (first, second) = if rank == 0 { (local, peer) } else { (peer, local) };
        let weights = layer.core.get(key).context("GLM K6 split weights")?;
        self.on(rank, || {
            if step_header.is_some() {
                programs.projection(weights)?.reduced_live(&programs.add, rows,
                    first, second, retained[2].buffer, weights, output, step_header, self.stream_of(rank))
            } else {
                programs.projection(weights)?.reduced(&programs.add, rows,
                    first, second, retained[2].buffer, weights, output, self.stream_of(rank))
            }
        })
    }

    /// The caller has consumed the projection's publication on this stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn projection_norm(&self, rank: usize, index: usize, lane: usize, w: &Workspace<'_>,
        layer: &GlmLayer<'_>, key: &str, weight: *mut c_void, rows: Scalar,
        first: *mut c_void, second: *mut c_void) -> Result<()> {
        if Self::core_split(layer, key) {
            self.reduce_projection(rank, index, lane, w, layer, key, scalar_rows(rows)?, w.delta.buffer)?;
            self.norm_full(rank, w, weight, 1, rows, w.delta.buffer.ptr, w.delta.buffer.ptr)
        } else if self.cfg.variant.is_glm() {
            self.run_on(rank, "glm_norm_head_split", &[("residual", w.h.buffer.ptr),
                ("delta0", first), ("delta1", second), ("weight", weight), ("out", w.x.buffer.ptr)],
                &[rows, Scalar::I32(2)])
        } else { self.norm_full(rank, w, weight, 2, rows, first, second) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ffn_norm(&self, rank: usize, index: usize, lane: usize, w: &Workspace<'_>,
        layer: &GlmLayer<'_>, weight: *mut c_void, rows: Scalar,
        first: *mut c_void, second: *mut c_void) -> Result<()> {
        if layer.dense { self.projection_norm(rank, index, lane, w, layer, "down", weight, rows, first, second) }
        else { self.norm_full(rank, w, weight, 2, rows, first, second) }
    }

    /// Rank-local shared FFN without peer meet (capture-safe). Each rank writes
    /// its BF16 partial into `w.shared`; TP2 combine or Spark `ffn_norm` sums
    /// both ranks' contributions in the regular FFN exchange.
    pub(super) fn shared_on_local(&self, rank: usize, index: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>,
        rows: Scalar, cap: &str) -> Result<()> {
        self.shared_on(rank, index, w, layer, rows, cap)
    }

    /// Input-side split projections (`o` and dense `down`) retain partials for
    /// their caller's meet (F32 for native, BF16 for trellis). MoE shared
    /// `down` writes each rank's BF16 partial directly into `output` (`w.shared`).
    fn core_linear(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, key: &str,
        input: Buffer, output: Buffer, rows: usize, retained: Option<Buffer>) -> Result<()> {
        let step_header = self.active_step_header(rank);
        let live_ptr = step_header.map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr);
        if let Some(weights) = layer.attention_native.get(key) {
            let output = if Self::core_split(layer, key) {
                retained.context("GLM native split projection has no retained F32 storage")?
            } else { output };
            return self.on(rank, || self.core_programs(rank)?.native_live(weights,
                self.core_scratch(w)?, input, output, rows, live_ptr, self.stream_of(rank)));
        }
        let weights = layer.core.get(key).with_context(|| format!("GLM K6 missing {key}"))?;
        let programs = self.core_programs(rank)?;
        let scratch = self.core_scratch(w)?;
        let projection = programs.projection(weights)?;
        let stream = self.stream_of(rank);
        let trellis_scratch = scratch.projection.as_ref().context("GLM trellis scratch missing")?;
        self.on(rank, || {
            if Self::core_split(layer, key) {
                let retained = retained.context("GLM K6 split core has no retained row storage")?;
                if let Some(header) = step_header {
                    let core = projection.core_live(rows, input, weights, trellis_scratch, Some(header), stream)?;
                    // SAFETY: `core`, `retained`, and `stream` belong to this rank's active
                    // device and outlive the ordered stream; `header` owns this rank's
                    // persistent 16-byte aligned `DecodeStepHeader`.
                    unsafe {
                        crate::shared::dense_trellis::retain_partial_live(
                            &programs.narrow, core, retained, rows, weights.shape[0], header.live_rows_ptr(), stream,
                        )
                    }
                } else {
                    let core = projection.core(rows, input, weights, trellis_scratch, stream)?;
                    crate::shared::dense_trellis::retain_partial(&programs.narrow, core, retained,
                        rows * weights.shape[0], stream)
                }
            } else if weights.side == cuteafd_loader::formats::dense_trellis::TrellisSide::Input {
                if step_header.is_some() {
                    projection.local_partial_live(rows, input, weights, trellis_scratch, output, step_header, stream)
                } else {
                    projection.local_partial(rows, input, weights, trellis_scratch, output, stream)
                }
            } else if step_header.is_some() {
                projection.local_live(rows, input, weights, trellis_scratch, output, step_header, stream)
            } else {
                projection.local(rows, input, weights, trellis_scratch, output, stream)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>, rows: usize,
        cap: &str, kv: Buffer, query: *mut c_void, context: bool) -> Result<()> {
        let scratch = self.core_scratch(w)?;
        let programs = self.core_programs(rank)?;
        let (q, qkv) = (scratch.stage("q")?, scratch.stage("qkv")?);
        let stream = self.stream_of(rank);
        let pitch = self.cfg.q_lora_rank + self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
        for (key, logical, column) in [("q_a", self.cfg.q_lora_rank, 0),
            ("kv_a", self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim, self.cfg.q_lora_rank)] {
            let stored = Self::core_shape(layer, key)?[0];
            self.core_linear(rank, w, layer, key, w.x.buffer, q, rows, None)?;
            let (source_pitch, destination_pitch, width, offset) = super::super::core_runtime::pack_layout(
                rows, stored, logical, pitch, column)?;
            let destination = crate::shared::prefix::view(qkv, offset, qkv.bytes - offset)?;
            // SAFETY: the complete stored-N output transform precedes this
            // logical crop, with checked disjoint rank-local pitched extents.
            self.on(rank, || unsafe { programs.copy.launch_rows(destination, q, width, rows,
                destination_pitch, source_pitch, stream) })?;
        }
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        let prefix = if layer.attention_split { "glm2" } else { "glm" };
        let row = Scalar::I32(rows as i32);
        let mut pack = vec![("qkv", qkv.ptr),
            ("q_norm", layer.ptr("q_a_norm")?), ("kv_norm", layer.ptr("kv_a_norm")?),
            ("positions", w.positions.buffer.ptr), ("slots", w.slots.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr),
            ("q_resid", w.q_resid.buffer.ptr), ("cache", kv.ptr)];
        let mut scalars = vec![row];
        self.bms_writer(index, &mut pack, &mut scalars)?;
        self.run_on(rank, &format!("{prefix}_stage_rank_pack_{cap}"), &pack, &scalars)?;
        self.core_linear(rank, w, layer, "q_b", w.q_resid.buffer, q, rows, None)?;
        let suffix = if context { "_context" } else { "" };
        self.run_on(rank, &format!("{prefix}_stage_absorb_bf16{suffix}_{cap}"), &[("a", q.ptr),
            ("w", layer.ptr("w_uk")?), ("out", query)], &[row])?;
        self.run_on(rank, &format!("{prefix}_stage_query_rope{suffix}_{cap}"), &[("q", q.ptr),
            ("positions", w.positions.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr), ("query", query)], &[row])
    }

    /// Mistral Large 4's K6 producer: the direct query `wq(x)` scaled per head
    /// (RoPE on RoPE layers, the rotated tail written into the absorbed query),
    /// its nope part absorbed through W_UK; on latent owners `wkv_a(x)` cropped
    /// from its padded store and packed into the layer's FP8 record.
    #[allow(clippy::too_many_arguments)]
    /// `query` receives the rows' absorbed query of this rank's heads: `w.query` itself, or
    /// (`context`) its share of the combined two-GPU query, token rows 2 x heads apart.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ml4_core_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>,
        rows: usize, cap: &str, kv: Buffer, query: *mut c_void, context: bool) -> Result<()> {
        let scratch = self.core_scratch(w)?;
        let programs = self.core_programs(rank)?;
        let (q, qkv) = (scratch.stage("q")?, scratch.stage("qkv")?);
        let stream = self.stream_of(rank);
        let rope = self.cfg.rope(index);
        let tag = if rope { "" } else { "_nope" };
        let row = Scalar::I32(rows as i32);
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        // A head split's share runs its 32-head programs (`ml42_*`); `_context` places it in
        // the combined query (NoPE query scale writes no tail, so it never needs one).
        let family = self.ml4_attention_family(layer);
        ensure!(!context || layer.attention_split, "a context query share needs a head-split layer");
        let placed = if context { "_context" } else { "" };
        let scale_placed = if context && rope { "_context" } else { "" };
        self.core_linear(rank, w, layer, "q_b", w.x.buffer, q, rows, None)?;
        self.run_on(rank, &format!("{family}_query_scale{tag}{scale_placed}_{cap}"), &[("q", q.ptr),
            ("positions", w.positions.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr),
            ("s", layer.ptr("query_scale_s")?), ("b", layer.ptr("query_scale_b")?), ("query", query)], &[row])?;
        self.run_on(rank, &format!("{family}_absorb{tag}{placed}_{cap}"), &[("a", q.ptr), ("w", layer.ptr("w_uk")?),
            ("out", query)], &[row])?;
        if layer.core.contains_key("kv_a") || layer.attention_native.contains_key("kv_a") {
            let width = self.cfg.kv_lora_rank + if rope { self.cfg.qk_rope_head_dim } else { 0 };
            let stored = Self::core_shape(layer, "kv_a")?[0];
            self.core_linear(rank, w, layer, "kv_a", w.x.buffer, q, rows, None)?;
            let (source_pitch, destination_pitch, bytes, _) = super::super::core_runtime::pack_layout(
                rows, stored, width, width, 0)?;
            // SAFETY: the complete stored-N output transform precedes this crop
            // into the packed `[rows, width]` kv rows, rank-local and disjoint.
            self.on(rank, || unsafe { programs.copy.launch_rows(qkv, q, bytes, rows,
                destination_pitch, source_pitch, stream) })?;
            let mut pack = vec![("kv", qkv.ptr),
                ("kv_a_norm", layer.ptr("kv_a_norm")?), ("positions", w.positions.buffer.ptr),
                ("slots", w.slots.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr), ("cache", kv.ptr)];
            let mut scalars = vec![row];
            // Over BMS pages the latent owner's pack stages the rows of its open page.
            self.bms_writer(index, &mut pack, &mut scalars)?;
            self.run_on(rank, &format!("ml4_rank_pack{tag}_{cap}"), &pack, &scalars)?;
        }
        Ok(())
    }

    /// Mistral Large 4's index producer: `wq_b(LayerNorm(x))` scaled per index
    /// head, `[wk(x) | weights_proj(x)]`, then the shared epilogue (RoPE skipped
    /// on NoPE layers) into the index cache, the FP8 query and head weights.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ml4_core_index_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmLayer<'_>,
        rows: usize, cap: &str, index_cache: Buffer) -> Result<()> {
        // The K6 core's own stages (no EXLR8 native scratch exists on this path).
        let scratch = self.core_scratch(w)?;
        let (iq, kw) = (scratch.stage("iq")?, scratch.stage("kw")?);
        let row = Scalar::I32(rows as i32);
        let (_, _, cos_sin) = self.rank_caches(rank, 0);
        let rope = self.cfg.rope(index);
        // LayerNorm(x) into the q stage, then wq_b over it.
        let normed = scratch.stage("q")?;
        self.run_on(rank, &format!("ml4_index_layer_norm_{cap}"), &[("x", w.x.buffer.ptr),
            ("weight", layer.ptr("index_q_norm_w")?), ("bias", layer.ptr("index_q_norm_b")?),
            ("out", normed.ptr)], &[row])?;
        // wq_b in the checkpoint's own form: the K6 core (the shared trellis path), or
        // the shipped FP8 block-128 weight through its native projection (never re-quantized).
        if layer.core.contains_key("index_q") {
            self.core_linear(rank, w, layer, "index_q", normed, iq, rows, None)?;
        } else {
            let fp8 = [("x", normed.ptr), ("w_iq_fp8", layer.ptr("w_iq_fp8")?),
                ("w_iq_scale", layer.ptr("w_iq_scale")?), ("out", iq.ptr), ("scratch", w.scratch.buffer.ptr)];
            self.run_on(rank, &format!("ml4_index_q_{cap}"), &fp8, &self.projection_scalars(row, cap, "index"))?;
        }
        self.run_on(rank, &format!("ml4_index_query_scale_{cap}"), &[("q", iq.ptr),
            ("positions", w.positions.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr),
            ("s", layer.ptr("index_scale_s")?), ("b", layer.ptr("index_scale_b")?),
            ("query", iq.ptr)], &[row])?;
        // [wk | weights_proj](x), BF16 [rows, 128 + I], both BF16 as shipped.
        self.run_on(rank, "ml4_index_kw", &[("x", w.x.buffer.ptr), ("w", layer.ptr("w_ik")?),
            ("out", kw.ptr)], &[row])?;
        let tag = if rope { "" } else { "_nope" };
        self.run_on(rank, &format!("ml4_index_post{tag}_{cap}"), &[
            ("iq", iq.ptr), ("kw", kw.ptr), ("positions", w.positions.buffer.ptr),
            ("slots", w.slots.buffer.ptr), ("cos_sin", cos_sin.buffer.ptr), ("k_weight", layer.ptr("k_norm_w")?),
            ("k_bias", layer.ptr("k_norm_b")?), ("q_fp8", w.q_fp8.buffer.ptr),
            ("head_weights", w.head_weights.buffer.ptr), ("cache", index_cache.ptr)], &[row])
    }

    pub(super) fn ml4_core_o_proj(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize,
        cap: &str) -> Result<()> {
        let values = self.core_scratch(w)?.stage("values")?;
        self.run_on(rank, &format!("{}_values_{cap}", self.ml4_attention_family(layer)), &[("a", w.attn.buffer.ptr),
            ("w", layer.ptr("w_uv")?), ("out", values.ptr)], &[Scalar::I32(rows as i32)])?;
        self.core_linear(rank, w, layer, "o", values, w.delta.buffer, rows,
            w.core_rows.as_ref().map(|rows| rows[0].buffer))
    }

    pub(super) fn core_o_proj(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize,
        cap: &str) -> Result<()> {
        let values = self.core_scratch(w)?.stage("values")?;
        let prefix = if layer.attention_split { "glm2" } else { "glm" };
        self.run_on(rank, &format!("{prefix}_stage_values_bf16_{cap}"), &[("a", w.attn.buffer.ptr),
            ("w", layer.ptr("w_uv")?), ("out", values.ptr)], &[Scalar::I32(rows as i32)])?;
        self.core_linear(rank, w, layer, "o", values, w.delta.buffer, rows,
            w.core_rows.as_ref().map(|rows| rows[0].buffer))
    }

    pub(super) fn core_ffn(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>, rows: usize,
        out: Buffer) -> Result<()> {
        let scratch = self.core_scratch(w)?;
        let (gate, up, hidden) = (scratch.stage("gate")?, scratch.stage("up")?, scratch.stage("hidden")?);
        self.core_linear(rank, w, layer, "gate", w.x.buffer, gate, rows, None)?;
        self.core_linear(rank, w, layer, "up", w.x.buffer, up, rows, None)?;
        let intermediate = Self::core_shape(layer, "gate")?[0];
        let name = match self.cfg.variant.ml4() {
            // Mistral Large 4's format-neutral SwiGLU (whole and two-GPU widths).
            Some(_) => format!("ml4_swiglu_i{intermediate}"),
            None => format!("{}_stage_swiglu_i{intermediate}", if layer.split { "glm2" } else { "glm" }),
        };
        self.run_on(rank, &name, &[("gate", gate.ptr),
            ("up", up.ptr), ("hidden", hidden.ptr)], &[Scalar::I32(rows as i32)])?;
        self.core_linear(rank, w, layer, "down", hidden, out, rows,
            w.core_rows.as_ref().map(|rows| rows[1].buffer))
    }
}

#[cfg(test)]
mod charge_tests {
    use super::*;

    /// GLM 5.3 head split: the split-K partials are decode-sized at every lane
    /// width, so a 4096-row prefill lane charges no gigabyte-class partials.
    #[test]
    fn prefill_lane_scratch_charges_decode_sized_partials() {
        use cuteafd_loader::families::glm5::GlmIndexer;
        let cfg = GlmDsaConfig { vocab_size: 154880, hidden: 6144, layers: 78, heads: 64, q_lora_rank: 2048,
            kv_lora_rank: 512, qk_nope_head_dim: 192, qk_rope_head_dim: 64, v_head_dim: 256,
            index_heads: 32, index_head_dim: 128, index_topk: 2048, indexers: vec![GlmIndexer::Full; 78],
            first_moe_layer: 3, dense_intermediate: 12288, experts: 256, topk: 8, moe_intermediate: 2048,
            shared_experts: 1, routed_scale: 2.5, rope_theta: 8000000.0, rms_norm_eps: 1e-5,
            mtp_layers: 1, eos_tokens: vec![154820], variant: cuteafd_loader::families::glm5::GlmVariant::Glm,
            kv_cache: cuteafd_core::MlaKvLayout::Fp8 };
        let root = tempfile::tempdir().unwrap();
        cuteafd_loader::plan::testing::exlr8::glm_snapshot(root.path());
        let records = cuteafd_loader::plan::exlr8::dense::DenseRecord::inventory(root.path()).unwrap();
        let plan = cuteafd_loader::plan::exlr8::dense::DensePlan::for_rank(&records, 2, 0).unwrap();
        let layouts = cuteafd_loader::families::glm5::native::scratch_layouts(&cfg, &records, &plan,
            NATIVE_DECODE_ROWS, 4096, false).unwrap();
        let (decode, prefill) = (layouts[0].bytes().unwrap(), layouts[1].bytes().unwrap());
        // Rows-proportional terms only: no 1 GiB (4096 x 8 x 8192 x 4) partial.
        assert!(prefill < 640 << 20, "prefill lane scratch {prefill}");
        assert!(decode < 32 << 20, "decode scratch {decode}");
        let wide = cuteafd_loader::families::glm5::native::scratch_layouts(&cfg, &records, &plan,
            NATIVE_DECODE_ROWS, 4096, true).unwrap();
        let a8 = wide[1].linear.records.unwrap();
        assert_eq!(a8, 256 * (128 / 32) * 528);
        assert!(wide[0].linear.records.is_none());
        assert!(prefill + a8 < 640 << 20);
    }
}
