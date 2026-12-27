//! GLM 5.x K6/K8 compact core & Mistral Large 4 (`ml4_*`) staged dense linear
//! execution, composed from the shared trellis/native attention cores and the
//! format-neutral GLM/ML4 attention stages.
use super::*;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;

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
            weight.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input)
            || layer.attention_native.get(key).is_some_and(|w| w.layout.ranks > 1
                && w.layout.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input)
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
            } else if weights.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input {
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
        // The K6 core's own stages.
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
