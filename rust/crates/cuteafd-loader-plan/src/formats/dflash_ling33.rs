//! The layout of Ling-3.3-flash's official dSpark drafter (`inclusionAI/Ling-3.3-flash-dspark`) as a kind of the
//! shared MLA drafter: what it has, its buffers, and where each of the checkpoint's 1,204 tensors goes.
//!
//! The drafter's structs hold the weights they have a place for (the FC and its norm, the layers' norms, attention
//! weights and shared expert, the final norm); the kind's steps hold the head gate, the router, the routed experts and
//! the Markov and confidence heads. Every program's scratch has an owner here: `fused` is the fuse's, `gate_up` the
//! shared expert's (its gate|up rows, then their activation), `act` the routed experts' (the grouped program's), and
//! `native_scratch` covers the others, which run one after the other.
use super::*;
use crate::draft_representation::{GlmDraftCapacity, GlmDraftWeightLayout};
use crate::formats::ling33_dspark::{validate_ling33_dspark_kv_layout, Ling33DsparkConfig, LING33_DSPARK_PREFIX};
use cuteafd_core::coordinator_programs::{MlaDraftKind, MlaDraftProgramLayout};
use cuteafd_loader_placement::placement::ResidentWeights;

/// Most requests one Markov or confidence launch takes (`ling33_dspark_markov_greedy_s64`, `_confidence_s64`).
pub const LING33_DRAFT_SEQUENCES: usize = 64;
/// Vocabulary rows the Markov program reduces at a time (`_MARKOV_VOCAB_CHUNK`).
const MARKOV_VOCAB_CHUNK: usize = 512;

fn align(bytes: usize) -> usize { bytes.div_ceil(1024) * 1024 }

impl Ling33DsparkConfig {
    /// The shared drafter's view of this checkpoint: geometry, block, taps, windows and rotary plan. What only Ling
    /// has (experts, router groups, the Markov and confidence heads) stays in this config.
    pub fn draft_config(&self) -> Result<MlaDflashConfig> {
        Ok(MlaDflashConfig { hidden_stream: Default::default(),
            mla: MlaGeometry { hidden: self.hidden, heads: self.heads, q_rank: self.q_lora_rank,
                kv_rank: self.kv_lora_rank, nope: self.qk_nope_head_dim, rope: self.qk_rope_head_dim,
                value: self.v_head_dim },
            intermediate: self.shared_expert_intermediate_size, eps: self.rms_norm_eps, block: self.block_size,
            group: 0, selector_rank: 0, selector_top_k: 0, taps: self.taps.clone(), vocab: self.vocab_size,
            mask_token: self.mask_token_id, max_context: self.max_position_embeddings,
            windows: vec![Some(self.swa_window_size); self.layers],
            rotary: DsparkRope::Default { rope_theta: self.rope_theta }.plan(self.qk_rope_head_dim)?,
            kind: MlaDraftKind::Ling33Dspark, markov_rank: self.markov_rank })
    }

    /// Where every tensor of the checkpoint goes: one destination a device owner, its sources by their names in
    /// `draft_model.safetensors`, in the order they are packed.
    pub fn weight_destinations(&self) -> Vec<MlaDraftWeight> {
        use MlaDraftPacking::{Concat, Direct, GateUp, Uk, Uv, F32};
        let source = |name: &str| format!("{LING33_DSPARK_PREFIX}{name}");
        let mut out = Vec::new();
        let mut put = |name: String, shape: Vec<usize>, sources: Vec<(String, Vec<usize>)>, packing| {
            out.push(MlaDraftWeight { owner: format!("weight.{name}"), shape, sources, packing, shard: None });
        };
        let (h, heads, rank) = (self.hidden, self.heads, self.markov_rank);
        let (q_a, kv_a) = (self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim);
        for (name, shape) in [
            ("target_proj.weight", vec![h, self.taps.len() * h]),
            ("target_norm.weight", vec![h]),
            ("final_layernorm.weight", vec![h]),
            ("markov_head.markov_w1.weight", vec![self.vocab_size, rank]),
            ("markov_head.markov_w2.weight", vec![self.vocab_size, rank]),
            ("confidence_head.proj.weight", vec![1, h + rank]),
            ("confidence_head.proj.bias", vec![1]),
        ] { put(name.into(), shape.clone(), vec![(source(name), shape)], Direct); }
        for layer in 0..self.layers {
            let l = |leaf: &str| format!("layers.{layer}.{leaf}");
            let mut direct = |leaf: &str, shape: Vec<usize>, packing| {
                put(l(leaf), shape.clone(), vec![(source(&l(leaf)), shape)], packing);
            };
            direct("input_layernorm.weight", vec![h], Direct);
            direct("post_attention_layernorm.weight", vec![h], Direct);
            direct("attention.q_a_layernorm.weight", vec![q_a], Direct);
            direct("attention.kv_a_layernorm.weight", vec![self.kv_lora_rank], Direct);
            direct("attention.q_b_proj.weight", vec![heads * self.qk_head_dim(), q_a], Direct);
            direct("attention.dense.weight", vec![h, heads * self.v_head_dim], Direct);
            direct("attention.g_proj.weight", vec![heads, h], Direct);
            direct("mlp.shared_experts.down_proj.weight", vec![h, self.shared_expert_intermediate_size], Direct);
            direct("mlp.gate.weight", vec![self.num_experts, h], Direct);
            direct("mlp.gate.expert_bias", vec![self.num_experts], F32);
            put(l("attention.qkv_a"), vec![q_a + kv_a, h], vec![
                (source(&l("attention.q_a_proj.weight")), vec![q_a, h]),
                (source(&l("attention.kv_a_proj_with_mqa.weight")), vec![kv_a, h])], Concat);
            let kv_b = (source(&l("attention.kv_b_proj.weight")),
                vec![heads * (self.qk_nope_head_dim + self.v_head_dim), self.kv_lora_rank]);
            put(l("attention.kv_b_proj.weight.uk"), vec![heads, self.kv_lora_rank, self.qk_nope_head_dim],
                vec![kv_b.clone()], Uk);
            put(l("attention.kv_b_proj.weight.uv"), vec![heads, self.v_head_dim, self.kv_lora_rank], vec![kv_b], Uv);
            let shared = self.shared_expert_intermediate_size;
            put(l("mlp.shared_experts.gate_up"), vec![2 * shared, h], vec![
                (source(&l("mlp.shared_experts.gate_proj.weight")), vec![shared, h]),
                (source(&l("mlp.shared_experts.up_proj.weight")), vec![shared, h])], GateUp);
            let inter = self.moe_intermediate_size;
            let expert = |e: usize, leaf: &str| source(&l(&format!("mlp.experts.{e}.{leaf}.weight")));
            // The grouped program reads an expert's gate, up and down matrices from three stacks.
            for (stack, leaf, shape) in [("gate", "gate_proj", [inter, h]), ("up", "up_proj", [inter, h]),
                ("down", "down_proj", [h, inter])] {
                put(l(&format!("mlp.experts.{stack}")), vec![self.num_experts, shape[0], shape[1]],
                    (0..self.num_experts).map(|e| (expert(e, leaf), shape.to_vec())).collect(), Concat);
            }
        }
        out
    }
}

impl MlaDraftRuntimeLayout {
    /// Ling-3.3-flash's dSpark drafter, whole on one card. `capacity` counts whole blocks; a launch of the block
    /// programs takes the blocks that fit 64 rows.
    pub fn ling33(cfg: &Ling33DsparkConfig, capacity: GlmDraftCapacity, compiled_context: usize,
        target_pool_tokens: usize, sm_count: usize, cache_format: MlaKvLayout) -> Result<Self> {
        use MlaDraftDtype::{Bf16, Bytes, F32, I32, I64, U32};
        let invalid = || unsupported("Ling-3.3 dSpark runtime geometry/capacity outside native limits");
        let native = cfg.draft_config()?;
        if capacity != GlmDraftCapacity::new(capacity.context_slots, capacity.max_batch_sequences, native.block)
            .map_err(|_| invalid())? || capacity.max_batch_sequences > LING33_DRAFT_SEQUENCES
            || !(1..=4096).contains(&sm_count) || validate_ling33_dspark_kv_layout(cache_format).is_err()
            || cfg.vocab_size % MARKOV_VOCAB_CHUNK != 0 {
            return Err(invalid());
        }
        let program = native.program_layout(compiled_context)?;
        let cache = native.cache_layout(capacity.context_slots, compiled_context, cache_format)?;
        let paged_cache = native.paged_cache_layout(capacity.context_slots, compiled_context, target_pool_tokens,
            cache_format)?;
        let (h, heads, rows, seq) = (cfg.hidden, cfg.heads, capacity.block_rows, capacity.max_batch_sequences);
        let latent = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let (shared, inter, top_k) = (cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size,
            cfg.num_experts_per_tok);
        let tap_rows = MlaDraftRuntimeLayout::TAP_ROWS;
        let native_rows = MlaDraftProgramLayout::ROWS;
        // The scratch of each program, as the export computes it. Three of them are buffers of their own below, and
        // those must be exactly what their shapes say.
        let fuse_scratch = align(tap_rows * h * 2);
        let shared_scratch = align(native_rows * 2 * shared * 2) + align(native_rows * shared * 2);
        // `fp8_moe_scratch_bytes` of the grouped decode program: its grouping table, a row and a place for each route,
        // and for each route its input row, its gate|up row and its activation.
        let routes = native_rows * top_k;
        let routed_scratch = align((4 + 3 * cfg.num_experts + 1) * 4) + 2 * align(routes * 4) + align(routes * h * 2)
            + align(routes * 2 * inter * 2) + align(routes * inter * 2);
        if fuse_scratch != tap_rows * h * 2 || shared_scratch != native_rows * 3 * shared * 2 {
            return Err(invalid());
        }
        let markov_scratch = 2 * align(seq * (cfg.vocab_size / MARKOV_VOCAB_CHUNK) * 4);
        let scratch = [program.scratch_bytes(), align(tap_rows * latent * 2),
            align(native_rows * cfg.num_experts * 4), markov_scratch].into_iter().max().unwrap_or(0);
        let mut buffers = Vec::new();
        let mut owners = Vec::new();
        let mut add = |name: String, dimensions: &[usize], dtype: MlaDraftDtype| -> Result<()> {
            let width: usize = match dtype { Bytes => 1, Bf16 => 2, F32 | I32 | U32 => 4, I64 => 8 };
            let bytes = dimensions.iter().try_fold(width, |n, &d| n.checked_mul(d))
                .ok_or_else(|| unsupported("Ling-3.3 dSpark arena multiplication overflow"))?.max(256);
            owners.push(MlaDraftOwner { id: name.clone(), domain: MlaDraftDomain::Device, bytes,
                resident_weights: ResidentWeights::default(), alignment: 256, dtype, shape: dimensions.to_vec(),
                lifetime: MlaDraftLifetime::Runtime, shared_key: None, staging_for: None, on_use: false });
            buffers.push(MlaDraftBuffer::named(name, bytes)?);
            Ok(())
        };
        for (index, layer) in cache.layers.iter().enumerate() {
            add(format!("layer.{index}.cache"), &[paged_cache.layer_bytes[index]], Bytes)?;
            add(format!("layer.{index}.page_table"), &[layer.slots, layer.table_width], I32)?;
        }
        for (name, dims, dtype) in [
            // Context update: tapped rows, the fuse's scratch and output, ring rows and three rotary axes a row.
            ("taps", vec![tap_rows, cfg.taps.len(), h], Bf16),
            ("fused", vec![tap_rows, h], Bf16), ("fused_norm", vec![tap_rows, h], Bf16),
            ("context_positions", vec![tap_rows, 3], I64), ("context_slots", vec![tap_rows], I64),
            ("inverse_frequencies", vec![cfg.qk_rope_head_dim / 2], F32),
            // One launch of the block programs.
            ("query", vec![native_rows, heads, latent], Bf16), ("q_residual", vec![native_rows, cfg.q_lora_rank], Bf16),
            ("gate_logits", vec![native_rows, heads], Bf16),
            ("attention", vec![native_rows, heads, cfg.kv_lora_rank], Bf16), ("lse", vec![native_rows, heads], F32),
            ("native_scratch", vec![scratch], Bytes),
            ("lengths", vec![seq], I32), ("query_offsets", vec![seq + 1], I32),
            ("native_slots", vec![native_rows], I64), ("native_positions", vec![native_rows, 3], I64),
            ("topk_ids", vec![native_rows, top_k], I32), ("topk_weights", vec![native_rows, top_k], F32),
            ("gate_up", vec![native_rows, 3 * shared], Bf16), ("act", vec![routed_scratch], Bytes),
            // All blocks of a round.
            ("h", vec![rows, h], Bf16), ("n", vec![rows, h], Bf16), ("delta", vec![rows, h], Bf16),
            ("routed", vec![rows, h], Bf16), ("positions", vec![rows], I64),
            ("head_workspace", vec![cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE], Bytes),
            ("logits", vec![rows, cfg.vocab_size], F32),
            ("anchors", vec![seq], U32), ("ids", vec![rows], U32), ("tokens", vec![seq, native.drafts()], U32),
            ("confidence", vec![seq, native.drafts()], F32), ("confidence_raw", vec![seq, native.drafts()], F32),
        ] { add(name.into(), &dims, dtype)?; }
        let weight_destinations = cfg.weight_destinations();
        let mut weights = GlmDraftWeightLayout { bf16_values: 0, fp8_values: 0, fp8_scales: 0,
            nvfp4_values: 0, nvfp4_scales: 0, nvfp4_scale2: 0,
            bf16_auxiliary: 0, bf16_codebooks: 0, max_load_staging: 0 };
        for weight in &weight_destinations {
            let bytes = weight.shape.iter().try_fold(weight.packing.element_bytes(), |n, &d| n.checked_mul(d))
                .ok_or_else(|| unsupported("Ling-3.3 dSpark weight destination overflow"))?.max(256);
            owners.push(MlaDraftOwner { id: weight.owner.clone(), domain: MlaDraftDomain::Device, bytes,
                resident_weights: ResidentWeights(bytes as u64), alignment: 256,
                dtype: if weight.packing == MlaDraftPacking::F32 { F32 } else { Bf16 }, shape: weight.shape.clone(),
                lifetime: MlaDraftLifetime::Runtime, shared_key: None, staging_for: None, on_use: false });
            // Norm scales and the router's bias (the one F32 tensor) count as auxiliary; the Markov tables as codebooks.
            let dst = if weight.owner.contains("markov_head.") { &mut weights.bf16_codebooks }
                else if weight.shape.len() == 1 { &mut weights.bf16_auxiliary }
                else { &mut weights.bf16_values };
            *dst = dst.checked_add(bytes as u64)
                .ok_or_else(|| unsupported("Ling-3.3 dSpark weight owner total overflow"))?;
        }
        // Ordered uploads keep one pinned backing per destination until library teardown; host rows and taps only
        // for diagnostics.
        let metadata = ["context_positions", "context_slots", "positions", "anchors", "ids",
            "native_positions", "native_slots", "lengths", "query_offsets"];
        let staging: Vec<_> = owners.iter().filter(|o| metadata.contains(&o.id.as_str())
            || o.id.ends_with(".page_table") || matches!(o.id.as_str(), "h" | "taps"))
            .map(|o| MlaDraftOwner { id: format!("host.ordered.{}", o.id), domain: MlaDraftDomain::HostPinned,
                resident_weights: ResidentWeights::default(), bytes: o.bytes, alignment: 1, dtype: Bytes,
                shape: vec![o.bytes], lifetime: MlaDraftLifetime::Library,
                shared_key: Some(format!("ordered-h2d/{}", o.id)), staging_for: Some(o.id.clone()),
                on_use: matches!(o.id.as_str(), "h" | "taps") }).collect();
        owners.extend(staging);
        // Tokens, and behind them one score a token.
        owners.push(MlaDraftOwner { id: "host.landing".into(), domain: MlaDraftDomain::HostPinned,
            resident_weights: ResidentWeights::default(), bytes: seq * native.drafts() * 8, alignment: 1, dtype: Bytes,
            shape: vec![2, seq, native.drafts(), 4], lifetime: MlaDraftLifetime::Runtime, shared_key: None,
            staging_for: None, on_use: false });
        let mut layout = MlaDraftRuntimeLayout { kind: native.kind, parts: MlaDraftParts::ling33(), tp2_rank: None,
            hidden_stream: native.hidden_stream, complete_fp8_body: false, cache_format, target_hidden: h,
            target_vocab: cfg.vocab_size, target_taps: cfg.taps.clone(), capacity, weights, cache, paged_cache, program,
            fp8_scratch: None, sm_count, fp8_mode: 0, buffers, owners, weight_destinations,
            weight_arena_requests: Vec::new(), context_split: false };
        // The owner is the bank of a mounted load; a plan for a push takes `ling33_upload_bytes(true)` in its place.
        // The mount's own staging is `mount_bank_bytes`, during the load only.
        let upload = layout.ling33_upload_bytes(false).map_err(|_| unsupported("Ling-3.3 dSpark mounted load geometry"))?;
        layout.owners.push(MlaDraftOwner { id: "host.sync_h2d".into(), domain: MlaDraftDomain::HostPinned,
            resident_weights: ResidentWeights::default(), bytes: upload, alignment: 1, dtype: Bytes,
            shape: vec![upload], lifetime: MlaDraftLifetime::Library, shared_key: Some("library/sync-h2d".into()),
            staging_for: None, on_use: false });
        layout.resident_bytes()?;
        Ok(layout)
    }

    /// What the library's bank for synchronous uploads holds once Ling-3.3's drafter is loaded: the largest such upload.
    /// A mounted load reads a source in windows into its pinned staging and uploads each window that way. A push
    /// lands the weights on the card itself, and only the rotary table goes through the bank.
    pub fn ling33_upload_bytes(&self, pushed: bool) -> anyhow::Result<usize> {
        use anyhow::Context;
        let rotary = self.owners.iter().find(|owner| owner.id == "inverse_frequencies")
            .context("the drafter's layout has no rotary table")?.shape.iter().product::<usize>() * 4;
        Ok(if pushed { rotary } else { self.mount_step_bytes()?.max(rotary) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::ling33_dspark::{LING33_DSPARK_CHECKPOINT_BYTES, LING33_DSPARK_TENSOR_COUNT};
    use cuteafd_core::DType;
    use std::collections::BTreeMap;

    const MOUNTED_SNAPSHOT: &str =
        "/mnt/sparknest/hf-home/hub/models--inclusionAI--Ling-3.3-flash-dspark/snapshots/75169994ab632375fed7c84011b090390ab04abc";

    fn config() -> Ling33DsparkConfig {
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/launch-families.json")).unwrap();
        let raw = cases.into_iter().find(|c| c["name"].as_str().unwrap().starts_with("Ling-3.3-flash-dspark @"))
            .unwrap()["config"].take();
        Ling33DsparkConfig::from_hf(&raw).unwrap()
    }

    fn layout(slots: usize, sequences: usize, format: MlaKvLayout) -> Result<MlaDraftRuntimeLayout> {
        let cfg = config();
        MlaDraftRuntimeLayout::ling33(&cfg, GlmDraftCapacity::new(slots, sequences, cfg.block_size).unwrap(),
            262_144, 2_000_000, 148, format)
    }

    /// The attention export splits the keys 16 ways for any length, and its launch passes 16: the scratch is the
    /// export's at every context, also where the ring has fewer than 16 pages.
    #[test]
    fn a_short_context_keeps_the_scratch_of_sixteen_parts() {
        let cfg = config();
        for context in [5usize, 64, 512, 960, 1024, 2048, 262_144] {
            let layout = MlaDraftRuntimeLayout::ling33(&cfg, GlmDraftCapacity::new(1, 1, cfg.block_size).unwrap(), context,
                16_384, 148, MlaKvLayout::Fp8).unwrap();
            assert_eq!((layout.program().splits, layout.program().scratch_bytes()), (16, 67_371_008), "context {context}");
            assert_eq!(layout.buffers().iter().find(|b| b.name == "native_scratch").unwrap().bytes, 67_371_008, "context {context}");
            assert!(layout.program().chunks_per_split >= 1);
            // The rings follow the real context: a request's keys and a block, in whole pages, up to the window's.
            let ring = layout.cache().layers[0].rows_per_slot();
            assert!(ring % 64 == 0 && ring <= 2112 && ring >= context.min(2048), "context {context}: ring {ring}");
            // What a launch is given per request and per row does not depend on the context.
            for (name, bytes) in [("lse", 64 * 64 * 4), ("lengths", 256), ("query_offsets", 256), ("query", 64 * 64 * 576 * 2)] {
                assert_eq!(layout.buffers().iter().find(|b| b.name == name).unwrap().bytes, bytes, "context {context}: {name}");
            }
        }
        // The other kinds split by the context, as before.
        for (context, splits) in [(64usize, 1usize), (512, 8), (960, 15), (1024, 16), (262_144, 16)] {
            for kind in [MlaDraftKind::Dflash2, MlaDraftKind::CausalDflash2, MlaDraftKind::Ml4Dspark, MlaDraftKind::Ml4DsparkTp2] {
                assert_eq!(MlaDraftProgramLayout::for_kind(kind, context).unwrap().splits, splits, "{kind:?} at {context}");
            }
        }
    }

    /// One line a slot: the tensors as `draft_model.safetensors` names them (after `dspark.`), their dtype and shape
    /// in the header, the owner they are packed into, its shape and the packing. `N` is the layer (0..3), `E` the
    /// expert (0..128); several names in a line are packed in that order, for each expert in turn. The comment says
    /// which field of the drafter, or of Ling's steps, takes the owner.
    #[allow(clippy::type_complexity)]
    const TABLE: &[(&[&str], DType, &[usize], &str, &[usize], MlaDraftPacking)] = &[
        // drafter `fc`
        (&["target_proj.weight"], DType::Bf16, &[4096, 12288], "target_proj.weight", &[4096, 12288], MlaDraftPacking::Direct),
        // drafter `hidden_norm`
        (&["target_norm.weight"], DType::Bf16, &[4096], "target_norm.weight", &[4096], MlaDraftPacking::Direct),
        // drafter `norm`
        (&["final_layernorm.weight"], DType::Bf16, &[4096], "final_layernorm.weight", &[4096], MlaDraftPacking::Direct),
        // steps: Markov and confidence
        (&["markov_head.markov_w1.weight"], DType::Bf16, &[157184, 256], "markov_head.markov_w1.weight", &[157184, 256], MlaDraftPacking::Direct),
        (&["markov_head.markov_w2.weight"], DType::Bf16, &[157184, 256], "markov_head.markov_w2.weight", &[157184, 256], MlaDraftPacking::Direct),
        // steps: confidence (4352 = 4096 + 256)
        (&["confidence_head.proj.weight"], DType::Bf16, &[1, 4352], "confidence_head.proj.weight", &[1, 4352], MlaDraftPacking::Direct),
        (&["confidence_head.proj.bias"], DType::Bf16, &[1], "confidence_head.proj.bias", &[1], MlaDraftPacking::Direct),
        // layer `input_norm`, `post_norm`
        (&["layers.N.input_layernorm.weight"], DType::Bf16, &[4096], "layers.N.input_layernorm.weight", &[4096], MlaDraftPacking::Direct),
        (&["layers.N.post_attention_layernorm.weight"], DType::Bf16, &[4096], "layers.N.post_attention_layernorm.weight", &[4096], MlaDraftPacking::Direct),
        // attention `q_norm`, `kv_norm`, `q_b`, `output`
        (&["layers.N.attention.q_a_layernorm.weight"], DType::Bf16, &[1536], "layers.N.attention.q_a_layernorm.weight", &[1536], MlaDraftPacking::Direct),
        (&["layers.N.attention.kv_a_layernorm.weight"], DType::Bf16, &[512], "layers.N.attention.kv_a_layernorm.weight", &[512], MlaDraftPacking::Direct),
        (&["layers.N.attention.q_b_proj.weight"], DType::Bf16, &[12288, 1536], "layers.N.attention.q_b_proj.weight", &[12288, 1536], MlaDraftPacking::Direct),
        (&["layers.N.attention.dense.weight"], DType::Bf16, &[4096, 8192], "layers.N.attention.dense.weight", &[4096, 8192], MlaDraftPacking::Direct),
        // steps: head gate `w_g`
        (&["layers.N.attention.g_proj.weight"], DType::Bf16, &[64, 4096], "layers.N.attention.g_proj.weight", &[64, 4096], MlaDraftPacking::Direct),
        // layer `down`
        (&["layers.N.mlp.shared_experts.down_proj.weight"], DType::Bf16, &[4096, 1280], "layers.N.mlp.shared_experts.down_proj.weight", &[4096, 1280], MlaDraftPacking::Direct),
        // steps: router
        (&["layers.N.mlp.gate.weight"], DType::Bf16, &[128, 4096], "layers.N.mlp.gate.weight", &[128, 4096], MlaDraftPacking::Direct),
        (&["layers.N.mlp.gate.expert_bias"], DType::F32, &[128], "layers.N.mlp.gate.expert_bias", &[128], MlaDraftPacking::F32),
        // attention `qkv_a`: q_a rows, then kv_a rows
        (&["layers.N.attention.q_a_proj.weight"], DType::Bf16, &[1536, 4096], "layers.N.attention.qkv_a", &[2112, 4096], MlaDraftPacking::Concat),
        (&["layers.N.attention.kv_a_proj_with_mqa.weight"], DType::Bf16, &[576, 4096], "layers.N.attention.qkv_a", &[2112, 4096], MlaDraftPacking::Concat),
        // attention `uk` (64 x 256 rows: the first 128 of a head, transposed) and `uv` (the last 128 of a head)
        (&["layers.N.attention.kv_b_proj.weight"], DType::Bf16, &[16384, 512], "layers.N.attention.kv_b_proj.weight.uk", &[64, 512, 128], MlaDraftPacking::Uk),
        (&["layers.N.attention.kv_b_proj.weight"], DType::Bf16, &[16384, 512], "layers.N.attention.kv_b_proj.weight.uv", &[64, 128, 512], MlaDraftPacking::Uv),
        // layer `gate_up`: gate rows, then up rows
        (&["layers.N.mlp.shared_experts.gate_proj.weight", "layers.N.mlp.shared_experts.up_proj.weight"], DType::Bf16, &[1280, 4096], "layers.N.mlp.shared_experts.gate_up", &[2560, 4096], MlaDraftPacking::GateUp),
        // steps: `w1` and `w3`, the experts' gate and up matrices, expert after expert (1.25 GiB a layer each)
        (&["layers.N.mlp.experts.E.gate_proj.weight"], DType::Bf16, &[1280, 4096], "layers.N.mlp.experts.gate", &[128, 1280, 4096], MlaDraftPacking::Concat),
        (&["layers.N.mlp.experts.E.up_proj.weight"], DType::Bf16, &[1280, 4096], "layers.N.mlp.experts.up", &[128, 1280, 4096], MlaDraftPacking::Concat),
        // steps: `w2`
        (&["layers.N.mlp.experts.E.down_proj.weight"], DType::Bf16, &[4096, 1280], "layers.N.mlp.experts.down", &[128, 4096, 1280], MlaDraftPacking::Concat),
    ];

    /// The table written out: for every owner its shape, packing and sources in packing order.
    #[allow(clippy::type_complexity)]
    fn table() -> Vec<(String, Vec<usize>, MlaDraftPacking, Vec<(String, DType, Vec<usize>)>)> {
        let mut out: Vec<(String, Vec<usize>, MlaDraftPacking, Vec<(String, DType, Vec<usize>)>)> = Vec::new();
        for (names, dtype, shape, owner, packed, packing) in TABLE {
            let layers = if owner.contains(".N.") { 0..3 } else { 0..1 };
            for layer in layers {
                let owner = format!("weight.{}", owner.replace(".N.", &format!(".{layer}.")));
                let experts = if names[0].contains(".E.") { 0..128 } else { 0..1 };
                let sources = experts.flat_map(|e| names.iter().map(move |name| (format!("dspark.{}",
                    name.replace(".N.", &format!(".{layer}.")).replace(".E.", &format!(".{e}."))),
                    dtype.clone(), shape.to_vec()))).collect::<Vec<_>>();
                match out.iter_mut().find(|line| line.0 == owner) {
                    Some(line) => {
                        assert_eq!((&line.1, &line.2), (&packed.to_vec(), packing), "{owner}");
                        line.3.extend(sources);
                    }
                    None => out.push((owner, packed.to_vec(), packing.clone(), sources)),
                }
            }
        }
        out
    }

    #[test]
    fn every_checkpoint_tensor_goes_to_the_slot_the_table_names() {
        let cfg = config();
        let layout = layout(16, 16, MlaKvLayout::Fp8).unwrap();
        let table = table();

        // The table's sources are the checkpoint's tensors: names, dtypes and shapes, each once (the one tensor
        // that feeds two owners, kv_b_proj, is counted once).
        let mut sources = BTreeMap::new();
        for (_, _, _, line) in &table {
            for (name, dtype, shape) in line { sources.insert(name.clone(), (dtype.clone(), shape.clone())); }
        }
        let expected: BTreeMap<_, _> = cfg.checkpoint_tensors().into_iter().map(|(n, d, s)| (n, (d, s))).collect();
        assert_eq!(expected.len(), LING33_DSPARK_TENSOR_COUNT);
        assert_eq!(sources, expected);
        // And the header on the mount says the same, where it is mounted.
        let file = std::path::Path::new(MOUNTED_SNAPSHOT).join("draft_model.safetensors");
        if file.is_file() {
            let header: BTreeMap<_, _> = cuteafd_loader_io::read_safetensors_metadata(&file).unwrap().into_iter()
                .map(|t| (t.name, (t.dtype, t.shape))).collect();
            assert_eq!(sources, header, "the table differs from the header of {}", file.display());
        } else {
            eprintln!("Skipping the mounted header of the Ling-3.3 drafter, missing {}", file.display());
        }

        // The layout's destinations are the table's lines: owner, packed shape, packing, sources in packing order.
        let mut destinations: Vec<_> = layout.weight_destinations().iter().map(|w| (w.owner.clone(), w.shape.clone(),
            w.packing.clone(), w.sources.clone())).collect();
        let mut lines: Vec<_> = table.iter().map(|(owner, shape, packing, sources)| (owner.clone(), shape.clone(),
            packing.clone(), sources.iter().map(|(n, _, s)| (n.clone(), s.clone())).collect::<Vec<_>>())).collect();
        destinations.sort_by(|a, b| a.0.cmp(&b.0));
        lines.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(destinations.len(), 7 + 3 * 17);
        for (found, line) in destinations.iter().zip(&lines) { assert_eq!(found, line, "{}", line.0); }
        assert_eq!(destinations.len(), lines.len());
        assert!(layout.weight_destinations().iter().all(|w| w.shard.is_none()));

        // A destination's bytes are its sources' bytes (F32 for the router's bias, BF16 otherwise); nothing grows.
        for (owner, shape, packing, line) in &table {
            let packed = shape.iter().product::<usize>() * packing.element_bytes();
            let read: usize = line.iter().map(|(_, dtype, shape)| shape.iter().product::<usize>()
                * if *dtype == DType::F32 { 4 } else { 2 }).sum();
            let split = matches!(packing, MlaDraftPacking::Uk | MlaDraftPacking::Uv);
            assert_eq!(packed * if split { 2 } else { 1 }, read, "{owner}");
            assert_eq!(*packing == MlaDraftPacking::F32, line[0].1 == DType::F32, "{owner}");
            let owned = layout.owners().iter().find(|o| o.id == *owner).unwrap();
            assert_eq!((owned.bytes, owned.resident_weights.0, &owned.shape), (packed.max(256), packed.max(256) as u64, shape));
            assert_eq!(owned.dtype, if *packing == MlaDraftPacking::F32 { MlaDraftDtype::F32 } else { MlaDraftDtype::Bf16 });
            assert!(layout.is_immutable_buffer(owner));
        }
        // The checkpoint's bytes, and 254 for the confidence bias (2 bytes in the smallest allocation).
        assert_eq!(layout.weights.resident_bytes().unwrap(), LING33_DSPARK_CHECKPOINT_BYTES as u64 + 254);
        assert_eq!(layout.weight_arena_requests().iter().map(|(_, bytes)| *bytes as u64).sum::<u64>(),
            LING33_DSPARK_CHECKPOINT_BYTES as u64 + 254);
        // One recipe for the arena: each request is a weight owner under its name with its allocated bytes, so the
        // arena's exact view check takes what the load asks for. The checkpoint's raw bytes are counted apart.
        let requests = layout.immutable_arena_requests();
        assert_eq!(requests, layout.owners().iter().filter(|o| o.id.starts_with("weight."))
            .map(|o| (o.id.clone(), o.bytes)).collect::<Vec<_>>());
        assert_eq!(requests.iter().find(|(name, _)| name == "weight.confidence_head.proj.bias").unwrap().1, 256);
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("ling33/draft/0", requests.clone()).unwrap();
        assert_eq!(arena.payload_bytes() as u64, LING33_DSPARK_CHECKPOINT_BYTES as u64 + 254);
        assert_eq!(cfg.checkpoint_total_bytes(), LING33_DSPARK_CHECKPOINT_BYTES);
        assert_eq!(layout.weights.bf16_codebooks, 2 * 157_184 * 256 * 2);
        assert_eq!(layout.weights.max_load_staging, 0);
    }

    #[test]
    fn packing_keeps_the_order_of_its_sources() {
        let words = |bytes: Vec<u8>| bytes.chunks_exact(2).map(|w| u16::from_le_bytes([w[0], w[1]])).collect::<Vec<_>>();
        let mut read = |name: &str, shape: &[usize]| -> anyhow::Result<Vec<u8>> {
            let first: u16 = match name { "a" => 0, "b" => 100, "c" => 200, _ => anyhow::bail!("unknown {name}") };
            Ok((0..shape.iter().product::<usize>() as u16).flat_map(|i| (first + i).to_le_bytes()).collect())
        };
        // q_a rows before kv_a rows; an expert's gate rows before its up rows, expert after expert.
        let concat = MlaDraftWeight { owner: "x".into(), shape: vec![3, 2, 1],
            sources: vec![("a".into(), vec![2, 1]), ("b".into(), vec![2, 1]), ("c".into(), vec![2, 1])],
            packing: MlaDraftPacking::Concat, shard: None };
        assert_eq!(words(concat.pack(&mut read).unwrap()), [0, 1, 100, 101, 200, 201]);
        let short = MlaDraftWeight { shape: vec![2, 2, 1], ..concat.clone() };
        assert!(short.pack(&mut read).is_err());
        // The F32 source keeps its four bytes an element.
        let mut bias = |_: &str, shape: &[usize]| -> anyhow::Result<Vec<u8>> {
            Ok((0..shape[0]).flat_map(|i| (i as f32).to_le_bytes()).collect())
        };
        let f32s = MlaDraftWeight { owner: "bias".into(), shape: vec![3], sources: vec![("bias".into(), vec![3])],
            packing: MlaDraftPacking::F32, shard: None };
        assert_eq!(f32s.pack(&mut bias).unwrap(), [0f32, 1.0, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        // A sharded F32 matrix is cut by four bytes an element, by rows and by columns.
        let mut matrix = |_: &str, shape: &[usize]| -> anyhow::Result<Vec<u8>> {
            Ok((0..shape.iter().product::<usize>()).flat_map(|i| (i as f32).to_le_bytes()).collect())
        };
        let floats = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let shard = |axis, shape: Vec<usize>| MlaDraftWeight { owner: "m".into(), shape, sources: vec![("m".into(), vec![2, 4])],
            packing: MlaDraftPacking::F32, shard: Some(MlaDraftShard { axis, rank: 1, ranks: 2 }) };
        assert_eq!(shard(MlaDraftShardAxis::Rows, vec![1, 4]).pack(&mut matrix).unwrap(), floats(&[4.0, 5.0, 6.0, 7.0]));
        assert_eq!(shard(MlaDraftShardAxis::Columns, vec![2, 2]).pack(&mut matrix).unwrap(), floats(&[2.0, 3.0, 6.0, 7.0]));
        // kv_b_proj of a head: the first rows are the keys' (transposed into `uk`), the last the values' (`uv`).
        let kv_b = |packing| MlaDraftWeight { owner: "kv".into(), shape: if packing == MlaDraftPacking::Uk { vec![2, 3, 2] }
            else { vec![2, 1, 3] }, sources: vec![("a".into(), vec![6, 3])], packing, shard: None };
        assert_eq!(words(kv_b(MlaDraftPacking::Uk).pack(&mut read).unwrap()), [0, 3, 1, 4, 2, 5, 9, 12, 10, 13, 11, 14]);
        assert_eq!(words(kv_b(MlaDraftPacking::Uv).pack(&mut read).unwrap()), [6, 7, 8, 15, 16, 17]);
    }

    #[test]
    fn the_buffers_are_what_the_programs_take() {
        let cfg = config();
        let layout = layout(16, 16, MlaKvLayout::Fp8).unwrap();
        let native = cfg.draft_config().unwrap();
        assert_eq!((layout.kind(), layout.parts()), (MlaDraftKind::Ling33Dspark, MlaDraftParts::ling33()));
        assert_eq!((layout.tp2_rank(), layout.has_head(), layout.context_split()), (None, true, false));
        assert_eq!((layout.target_hidden(), layout.target_vocab(), layout.target_taps()), (4096, 157_184, &[55usize, 63, 71][..]));

        // Five drafts a block, from the config and not from the kind's name.
        assert_eq!((cfg.block_size, native.block, native.drafts()), (5, 5, 5));
        let shared = crate::draft_physical::GlmDflashConfig::mla(&native);
        assert_eq!((shared.block, shared.drafts(), shared.sample_from_anchor, shared.mask_token), (5, 5, true, 156_894));
        assert_eq!((shared.hidden, shared.layers, shared.heads, shared.head_dim, shared.intermediate), (4096, 3, 64, 192, 1280));
        assert!((native.attention_scale() - cfg.softmax_scale()).abs() < 1e-9);
        assert_eq!((native.rotary.inv_freq.len(), native.rotary.attention_factor), (32, 1.0));
        assert_eq!(layout.capacity().block_rows, 80);
        assert_eq!(layout.block_views(12, 20).unwrap()[0].backing, "n");
        let [tokens, landing] = layout.result_views(16).unwrap();
        assert_eq!((tokens.bytes, landing.bytes), (16 * 5 * 4, 16 * 5 * 4));
        // Tokens and one score a token.
        assert_eq!(layout.host_owner("host.landing").unwrap().bytes, 16 * 5 * 8);

        // The rings are the ones the checkpoint's own admission describes; the attention splits 16 ways.
        assert_eq!(layout.cache(), &cfg.cache_layout(16, 262_144, MlaKvLayout::Fp8).unwrap());
        assert_eq!((layout.cache().layers.len(), layout.cache().layers[0].rows_per_slot(), layout.cache().layers[0].table_width()),
            (3, 2112, 34));
        assert_eq!((layout.paged_cache().full_layers, layout.paged_cache().window_bytes), (0, 3 * 16 * 2112 * 656));
        assert_eq!((layout.program().splits, layout.program().scratch_bytes()), (16, 67_371_008));

        let buffer = |name: &str| layout.buffers().iter().find(|b| b.name == name).unwrap_or_else(|| panic!("{name}")).bytes;
        let owner = |name: &str| layout.owners().iter().find(|o| o.id == name).unwrap();
        for (name, bytes) in [
            ("layer.0.cache", 16 * 2112 * 656), ("layer.2.page_table", 16 * 34 * 4),
            ("taps", 2048 * 12288 * 2), ("fused", 2048 * 4096 * 2), ("fused_norm", 2048 * 4096 * 2),
            // Three rotary axes a row, eight bytes each; one ring row a row.
            ("context_positions", 2048 * 3 * 8), ("context_slots", 2048 * 8),
            ("native_positions", 64 * 3 * 8), ("native_slots", 64 * 8), ("positions", 80 * 8),
            ("inverse_frequencies", 256), ("query", 64 * 64 * 576 * 2), ("q_residual", 64 * 1536 * 2),
            ("gate_logits", 64 * 64 * 2), ("attention", 64 * 64 * 512 * 2), ("lse", 64 * 64 * 4),
            ("lengths", 256), ("query_offsets", 256), ("topk_ids", 64 * 4 * 4), ("topk_weights", 64 * 4 * 4),
            ("h", 80 * 4096 * 2), ("n", 80 * 4096 * 2), ("delta", 80 * 4096 * 2), ("routed", 80 * 4096 * 2),
            ("head_workspace", 4 << 20), ("logits", 80 * 157_184 * 4), ("anchors", 256), ("ids", 80 * 4),
            ("tokens", 16 * 5 * 4), ("confidence", 16 * 5 * 4), ("confidence_raw", 16 * 5 * 4),
        ] {
            assert_eq!(buffer(name), bytes, "{name}");
            assert_eq!(owner(name).bytes, bytes, "{name}");
        }
        assert_eq!((&owner("context_positions").shape, owner("context_positions").dtype), (&vec![2048, 3], MlaDraftDtype::I64));
        assert_eq!((&owner("native_positions").shape, owner("native_positions").dtype), (&vec![64, 3], MlaDraftDtype::I64));
        // The scratch of each export (`ling33_dspark_*_scratch_bytes`, rounded up to 1,024): the fuse's, the shared
        // expert's and the routed experts' are buffers of their own, the rest fit the one the attention needs.
        let align = |n: usize| n.div_ceil(1024) * 1024;
        assert_eq!(buffer("fused"), align(2048 * 4096 * 2));
        assert_eq!(buffer("gate_up"), align(64 * 2 * 1280 * 2) + align(64 * 1280 * 2));
        assert_eq!(buffer("act"), 2_048 + 2 * 1_024 + 2_097_152 + 1_310_720 + 655_360);
        assert_eq!(buffer("act"), cuteafd_ffi::ling33_draft::moe_scratch(64));
        let scratch = buffer("native_scratch");
        assert_eq!(scratch, 67_371_008);
        for (program, bytes) in [
            ("context_kv", align(2048 * 576 * 2)),
            ("attn_producer", align(64 * 2112 * 2) + align(64 * 64 * 192 * 2)),
            ("attn", align(64 * 64 * 16 * 512 * 2) + align(64 * 64 * 16 * 4)),
            ("attn_output", align(64 * 64 * 128 * 2)), ("router", align(64 * 128 * 4)),
            ("markov_greedy", 2 * align(64 * 307 * 4)),
        ] { assert!(bytes <= scratch, "{program} needs {bytes}"); }
        // Every buffer says what it holds, and nothing is there twice.
        let mut names: Vec<_> = layout.owners().iter().map(|o| o.id.as_str()).collect();
        names.sort_unstable();
        assert!(names.windows(2).all(|pair| pair[0] != pair[1]));
        for buffer in layout.device_buffers() {
            let expected = if buffer.name.starts_with("weight.") { cuteafd_core::memory_layout::MemoryKind::DrafterWeights }
                else { MlaDraftBuffer::kind_of(&buffer.name).unwrap() };
            assert_eq!(buffer.kind, expected, "{}", buffer.name);
        }
        assert!(!layout.buffers().iter().any(|b| matches!(b.name.as_str(), "markov_norms" | "markov_workspace" | "conv" | "candidates")));
        // On the device: buffers and weights, each once.
        let device: u64 = layout.owners().iter().filter(|o| o.domain == MlaDraftDomain::Device).map(|o| o.bytes as u64).sum();
        assert_eq!(device, layout.resident_bytes().unwrap());
        let (itemized, peak) = layout.demands(0).unwrap();
        assert_eq!(peak.bytes, device);
        drop(itemized);
        // Pinned on the host: the ordered uploads of the metadata, the landing, and the synchronous upload's bank. A
        // mounted load uploads a source in windows of at most 32 MiB; a Markov table (80 MB) fills one.
        let step = cuteafd_loader_placement::shared::dense_read::STEP_BYTES;
        assert_eq!((step, layout.mount_step_bytes().unwrap(), layout.mount_bank_bytes().unwrap()), (32 << 20, step, step));
        assert_eq!((owner("host.sync_h2d").bytes, owner("host.sync_h2d").shared_key.as_deref()), (step, Some("library/sync-h2d")));
        // A push uploads only the rotary table that way: 32 frequencies.
        assert_eq!((layout.ling33_upload_bytes(false).unwrap(), layout.ling33_upload_bytes(true).unwrap()), (step, 128));
        assert_eq!(owner("host.ordered.context_positions").bytes, 2048 * 3 * 8);
        assert!(owner("host.ordered.taps").on_use && !owner("host.ordered.native_positions").on_use);
    }

    #[test]
    fn what_the_exports_do_not_take_is_refused() {
        let cfg = config();
        // Markov and confidence are exported for 64 requests.
        assert!(layout(64, 64, MlaKvLayout::Fp8).is_ok());
        assert_eq!(layout(64, 64, MlaKvLayout::Fp8).unwrap().capacity().block_rows, 320);
        assert!(MlaDraftRuntimeLayout::ling33(&cfg, GlmDraftCapacity { context_slots: 128, max_batch_sequences: 65,
            block_rows: 325 }, 262_144, 2_000_000, 148, MlaKvLayout::Fp8).is_err());
        // Whole blocks of five.
        assert!(MlaDraftRuntimeLayout::ling33(&cfg, GlmDraftCapacity { context_slots: 16, max_batch_sequences: 16,
            block_rows: 64 }, 262_144, 2_000_000, 148, MlaKvLayout::Fp8).is_err());
        for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8] {
            let layout = layout(16, 16, format).unwrap();
            assert_eq!(layout.cache_format(), format);
            assert_eq!(layout.window_mark_bytes().unwrap(), 3 * 2112 * format.record_bytes());
            // The weights do not depend on the ring's format.
            assert_eq!(layout.weights.resident_bytes().unwrap(), LING33_DSPARK_CHECKPOINT_BYTES as u64 + 254);
        }
        for format in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4m] {
            assert!(layout(16, 16, format).is_err(), "{format:?}");
        }
        assert!(layout(16, 16, MlaKvLayout::Fp8).unwrap().with_context_split(true).is_err());
        // The shared config cannot build this layout by another road, and has no BF16-only tensor list for it.
        let native = cfg.draft_config().unwrap();
        assert!(native.runtime_layout(crate::draft_representation::GlmDraftRepresentation::Bf16Only,
            GlmDraftCapacity::new(16, 16, 5).unwrap(), 262_144, 2_000_000, 148, 0, MlaKvLayout::Fp8).is_err());
        assert!(native.tensor_shapes().is_empty());
    }
}
