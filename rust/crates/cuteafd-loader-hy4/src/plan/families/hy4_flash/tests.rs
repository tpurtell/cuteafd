use super::*;
#[cfg(test)]
use crate::placement::families::hy4_flash::HY4_FLASH as HY4_EXECUTOR;
use cuteafd_loader_placement::placement::AttentionPlacement;
#[cfg(test)]
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
#[cfg(test)]
use cuteafd_loader_plan::plan::layout::LayoutOptions;
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};

fn hy4_snapshot() -> Option<std::path::PathBuf> {
    let hf = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .map(std::path::PathBuf::from)?;
    let snap = hf.join(
        "hub/models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/snapshots/cc72179113573d751ed3245e3e58d3640694378d",
    );
    snap.is_dir().then_some(snap)
}

#[test]
fn hy4_flash_family_descriptor_invariants() {
    assert_eq!(HY4_FLASH.id(), "hy4_flash");
    assert_eq!(HY4_FLASH.runtime(), RuntimeStatus::Serving);
    assert!(HY4_FLASH.expert_catalog());
    assert!(HY4_FLASH.optional(Component::Vision));
    assert!(HY4_FLASH.optional(Component::Speculator));
    assert!(!HY4_FLASH.optional(Component::Attention));
    assert!(!HY4_FLASH.optional(Component::RoutedExpert));
    assert!(!HY4_FLASH.optional(Component::MappedTable));
    assert_ne!(
        HY4_EXECUTOR.attention,
        AttentionPlacement::Heads,
        "2-GPU default must not replicate DSA KV"
    );
}

#[test]
fn hy4_flash_activation_clamps_routed_experts_only() {
    let mut cfg: serde_json::Value = serde_json::from_str(r#"{
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "image_token_id": 120001,
        "video_token_id": 120002,
        "eos_token_id": 2,
        "text_config": {
            "vocab_size": 120832,
            "hidden_size": 3072,
            "num_hidden_layers": 42,
            "intermediate_size": 13824,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "attention_bias": false,
            "enable_ihc": true,
            "use_mla": true,
            "gated_mla": true,
            "enable_lm_head_fp32": true,
            "moe_router_enable_expert_bias": true,
            "moe_router_use_sigmoid": true,
            "compressed_indexer_key_pooling": "gated",
            "compressed_indexer_skip_fine_select": true,
            "learnable_sink": true,
            "sandwich_norm": true,
            "use_compressed_indexer": true,
            "use_dsa": true,
            "dsa_skip_attn_post_norm": false,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "num_attention_heads": 32,
            "swa_num_attention_heads": 64,
            "swa_qk_nope_head_dim": 192,
            "swa_qk_rope_head_dim": 64,
            "swa_v_head_dim": 256,
            "sliding_window": 512,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_group_topk": 512,
            "compressed_indexer_candidate_topk": 2048,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "moe_intermediate_size": 1536,
            "routed_expert_hidden_size": 1536,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "routed_scaling_factor": 3.998,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 768,
            "engram_n_head_per_ngram": 8,
            "engram_pad_id": 0,
            "engram_seed": 10007,
            "engram_fp8_embedding": true,
            "engram_lookup_table_size": 120818,
            "engram_layer_head_vocab_sizes": {
                "2": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                "12": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                "22": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                "32": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]]
            },
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10000000.0, "mrope_interleaved": true},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": true}
            }
        }
    }"#).expect("valid json");
    cfg["text_config"]["layer_types"] = serde_json::json!(
        (0..42).map(|i| if i % 4 == 0 { "deepseek_sparse_attention" } else { "sliding_attention" }).collect::<Vec<_>>()
    );
    cfg["text_config"]["mlp_layer_types"] = serde_json::json!(
        (0..42).map(|i| if i == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>()
    );
    let parsed = Hy4FlashConfig::from_hf(&cfg).expect("valid Hy4 config");
    assert_eq!(parsed.activation(0, false), cuteafd_core::FfnActivation::SiluBf16Product { limit: None });
    assert_eq!(parsed.activation(1, true), cuteafd_core::FfnActivation::SiluBf16Product { limit: None });
    assert_eq!(parsed.activation(1, false), cuteafd_core::FfnActivation::SiluBf16Product { limit: Some(10.0) });
    assert_eq!(
        crate::families::hy4_flash::weight_layout::core_split("model.layers.0.mlp.gate_proj"),
        cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output
    );
    assert_eq!(
        crate::families::hy4_flash::weight_layout::core_split("model.layers.1.mlp.gate"),
        cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole
    );

    // Hy4.1-flash's tables were trained without FP8 rounding; the engine reads FP8 rows of either model.
    cfg["text_config"]["engram_fp8_embedding"] = serde_json::json!(false);
    assert!(!Hy4FlashConfig::from_hf(&cfg).unwrap().engram_fp8_embedding);
}

/// Synthetic header-only 42-layer Hy4-flash EXL3 K4 MUL1 snapshot + sibling
/// `exl3-hy4f-k45-mul1/rtx-tp{1,2}` manifests for CPU planner matrix tests.
pub fn concurrency_matrix_snapshot() -> (tempfile::TempDir, std::path::PathBuf) {
    use cuteafd_loader_plan::{plan::testing::t, plan::testing::write_snapshot, plan::testing::Tensor};

    let dir = tempfile::tempdir().unwrap();
    cuteafd_loader_plan::plan::testing::snapshot_with_source(
        dir.path(),
        "hy4f-concurrency-matrix-v1",
        include_bytes!("tests.rs"),
        |dest| {
    let mut cfg: serde_json::Value = serde_json::from_str(r#"{
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "image_token_id": 120120,
        "video_token_id": 120124,
        "eos_token_id": 120025,
        "quantization_config": {
            "quant_method": "exl3",
            "format": "exl3",
            "checkpoint_format": "exl3",
            "bits": 4.0,
            "codebook": "mul1",
            "mul1_multiplier": 2212286765,
            "expert_bits": 4.0
        },
        "text_config": {
            "vocab_size": 120832,
            "hidden_size": 3072,
            "num_hidden_layers": 42,
            "intermediate_size": 13824,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "attention_bias": false,
            "enable_ihc": true,
            "use_mla": true,
            "gated_mla": true,
            "enable_lm_head_fp32": true,
            "moe_router_enable_expert_bias": true,
            "moe_router_use_sigmoid": true,
            "compressed_indexer_key_pooling": "gated",
            "compressed_indexer_skip_fine_select": true,
            "learnable_sink": true,
            "sandwich_norm": true,
            "use_compressed_indexer": true,
            "use_dsa": true,
            "dsa_skip_attn_post_norm": false,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "num_attention_heads": 32,
            "swa_num_attention_heads": 64,
            "swa_qk_nope_head_dim": 192,
            "swa_qk_rope_head_dim": 64,
            "swa_v_head_dim": 256,
            "sliding_window": 512,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_group_topk": 512,
            "compressed_indexer_candidate_topk": 2048,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "moe_intermediate_size": 1536,
            "routed_expert_hidden_size": 1536,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "routed_scaling_factor": 3.998,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 768,
            "engram_n_head_per_ngram": 8,
            "engram_pad_id": 120002,
            "engram_seed": 10007,
            "engram_fp8_embedding": true,
            "engram_lookup_table_size": 120818,
            "engram_layer_head_vocab_sizes": {
                "2": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                "12": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                "22": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                "32": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]]
            },
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10000000.0, "mrope_interleaved": true},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": true}
            }
        }
    }"#).unwrap();
    cfg["text_config"]["layer_types"] = serde_json::json!(
        (0..42).map(|i| if i % 4 == 0 { "deepseek_sparse_attention" } else { "sliding_attention" }).collect::<Vec<_>>()
    );
    cfg["text_config"]["mlp_layer_types"] = serde_json::json!(
        (0..42).map(|i| if i == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>()
    );
    let parsed = Hy4FlashConfig::from_hf(&cfg).unwrap();
    let (h, v, hc) = (parsed.hidden, parsed.vocab_size, parsed.hc_mult);
    let mut tensors: Vec<Tensor> = vec![
        t("model.embed_tokens.weight", "BF16", &[v, h]),
        t("lm_head.weight", "BF16", &[v, h]),
        t("model.norm.weight", "BF16", &[h]),
        t("model.hc_head.hc_head_fn", "F32", &[hc, hc * h]),
        t("model.hc_head.hc_head_base", "F32", &[hc]),
        t("model.hc_head.hc_head_scale", "F32", &[1]),
    ];
    for layer in 0..parsed.layers {
        let base = format!("model.layers.{layer}");
        let attn = parsed.attention(layer);
        tensors.push(t(format!("{base}.input_layernorm.weight"), "BF16", &[h]));
        tensors.push(t(format!("{base}.post_attention_layernorm.weight"), "BF16", &[h]));
        for tag in ["hc_attn_layer", "hc_mlp_layer"] {
            let p = format!("{base}.{tag}.hc_pre");
            tensors.push(t(format!("{p}.hc_fn"), "F32", &[2 * hc, hc * h]));
            tensors.push(t(format!("{p}.hc_base"), "F32", &[2 * hc]));
            tensors.push(t(format!("{p}.hc_scale"), "F32", &[2]));
        }
        let a = format!("{base}.self_attn");
        tensors.push(t(format!("{a}.q_a_proj.weight"), "BF16", &[parsed.q_lora_rank, h]));
        tensors.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[parsed.q_lora_rank]));
        tensors.push(t(format!("{a}.q_b_proj.weight"), "BF16", &[attn.heads * attn.qk_head_dim(), parsed.q_lora_rank]));
        tensors.push(t(format!("{a}.kv_a_proj_with_mqa.weight"), "BF16", &[parsed.kv_lora_rank + attn.qk_rope_dim, h]));
        tensors.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[parsed.kv_lora_rank]));
        tensors.push(t(format!("{a}.kv_b_proj.weight"), "BF16", &[attn.heads * (attn.qk_nope_dim + attn.v_head_dim), parsed.kv_lora_rank]));
        tensors.push(t(format!("{a}.linear_gate.weight"), "BF16", &[attn.heads * attn.v_head_dim, h]));
        tensors.push(t(format!("{a}.o_proj.weight"), "BF16", &[h, attn.heads * attn.v_head_dim]));
        tensors.push(t(format!("{a}.post_proj_norm.weight"), "BF16", &[h]));
        tensors.push(t(format!("{a}.learnable_sink_param"), "F32", &[attn.heads]));
        if attn.sparse {
            let (d, n) = (parsed.indexer_head_dim, parsed.indexer_heads);
            let ip = format!("{a}.compressed_indexer");
            tensors.push(t(format!("{ip}.query_projection.weight"), "BF16", &[n * d, parsed.q_lora_rank]));
            tensors.push(t(format!("{ip}.head_weight_projection.weight"), "BF16", &[n, h]));
            tensors.push(t(format!("{ip}.token_key_projection.weight"), "BF16", &[d, h]));
            tensors.push(t(format!("{ip}.token_key_norm.weight"), "BF16", &[d]));
            tensors.push(t(format!("{ip}.key_norm.weight"), "F32", &[d]));
            tensors.push(t(format!("{ip}.key_value_projection.weight"), "F32", &[d, d]));
            tensors.push(t(format!("{ip}.key_gate_projection.weight"), "F32", &[d, d]));
            tensors.push(t(format!("{ip}.intra_group_ape"), "F32", &[parsed.indexer_compress_ratio, d]));
        }
        if parsed.dense_layer[layer] {
            tensors.push(t(format!("{base}.mlp.gate_proj.weight"), "BF16", &[parsed.intermediate, h]));
            tensors.push(t(format!("{base}.mlp.up_proj.weight"), "BF16", &[parsed.intermediate, h]));
            tensors.push(t(format!("{base}.mlp.down_proj.weight"), "BF16", &[h, parsed.intermediate]));
            tensors.push(t(format!("{base}.mlp.post_fc2_norm.weight"), "BF16", &[h]));
        } else {
            let shared = parsed.moe_intermediate * parsed.shared_experts;
            tensors.push(t(format!("{base}.mlp.gate.weight"), "BF16", &[parsed.experts, h]));
            tensors.push(t(format!("{base}.mlp.gate.e_score_correction_bias"), "F32", &[parsed.experts]));
            tensors.push(t(format!("{base}.mlp.routed_expert_down_proj.weight"), "BF16", &[parsed.routed_expert_hidden, h]));
            tensors.push(t(format!("{base}.mlp.routed_expert_up_proj.weight"), "BF16", &[h, parsed.routed_expert_hidden]));
            tensors.push(t(format!("{base}.mlp.combine_output_norm.weight"), "BF16", &[h]));
            tensors.push(t(format!("{base}.mlp.shared_experts.gate_proj.weight"), "BF16", &[shared, h]));
            tensors.push(t(format!("{base}.mlp.shared_experts.up_proj.weight"), "BF16", &[shared, h]));
            tensors.push(t(format!("{base}.mlp.shared_experts.down_proj.weight"), "BF16", &[h, shared]));
            let (eh, ei, bits) = (parsed.routed_expert_hidden, parsed.moe_intermediate, 4usize);
            for expert in 0..parsed.experts {
                for (proj, n, k) in [("gate_proj", ei, eh), ("up_proj", ei, eh), ("down_proj", eh, ei)] {
                    let stem = format!("{base}.mlp.experts.{expert}.{proj}");
                    tensors.push(t(format!("{stem}.trellis"), "I16", &[k / 16, n / 16, 16 * bits]));
                    tensors.push(t(format!("{stem}.suh"), "F16", &[k]));
                    tensors.push(t(format!("{stem}.svh"), "F16", &[n]));
                    tensors.push(t(format!("{stem}.mul1"), "I32", &[]));
                }
            }
        }
        if let Some(rows) = parsed.engram_rows(layer) {
            let ep = format!("{base}.engram_layer");
            let w = parsed.engram_head_width();
            let concat = parsed.engram_concat_width();
            tensors.push(t(format!("{ep}.multi_head_embedding.embedding.weight"), "BF16", &[rows as usize, w]));
            tensors.push(t(format!("{ep}.lookup_table"), "I32", &[parsed.engram_lookup_table_size]));
            tensors.push(t(format!("{ep}.unified_pre_gamma"), "BF16", &[h]));
            tensors.push(t(format!("{ep}.value_proj.weight"), "BF16", &[h, concat]));
            tensors.push(t(format!("{ep}.value_proj.bias"), "BF16", &[h]));
            for j in 0..parsed.engram_total_heads() {
                tensors.push(t(format!("{ep}.lookup_per_head_norms.{j}.weight"), "BF16", &[w]));
            }
            for j in 0..hc {
                tensors.push(t(format!("{ep}.key_projs.{j}.weight"), "BF16", &[h, concat]));
                tensors.push(t(format!("{ep}.key_projs.{j}.bias"), "BF16", &[h]));
                tensors.push(t(format!("{ep}.norm_key.{j}.weight"), "BF16", &[h]));
                tensors.push(t(format!("{ep}.norm_query.{j}.weight"), "BF16", &[h]));
                tensors.push(t(format!("{ep}.unified_per_hc_scales.{j}"), "BF16", &[h]));
            }
        }
    }

    let mut non_engram = Vec::with_capacity(tensors.len());
    let mut weight_map = serde_json::Map::new();
    for tensor in tensors {
        if tensor.0.ends_with(".engram_layer.multi_head_embedding.embedding.weight") {
            let layer: usize = tensor
                .0
                .strip_prefix("model.layers.")
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse().ok())
                .unwrap();
            let shard = format!("engram-bf16-layer-{layer:02}.safetensors");
            cuteafd_loader_plan::plan::testing::write_safetensors(&dest.join(&shard), std::slice::from_ref(&tensor));
            weight_map.insert(tensor.0, serde_json::json!(shard));
        } else {
            weight_map.insert(tensor.0.clone(), serde_json::json!("model-00001-of-00001.safetensors"));
            non_engram.push(tensor);
        }
    }
    write_snapshot(dest, &cfg, &non_engram, None);
    let idx_bytes = serde_json::to_vec(&serde_json::json!({"weight_map": weight_map})).unwrap();
    std::fs::write(dest.join("model.safetensors.index.json"), &idx_bytes).unwrap();
    let mut tensor_storage = serde_json::Map::new();
    for layer in parsed.routed_layers() {
        let base = format!("model.layers.{layer}");
        for expert in 0..parsed.experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let stem = format!("{base}.mlp.experts.{expert}.{proj}");
                tensor_storage.insert(
                    stem.clone(),
                    serde_json::json!({
                        "quant_format": "exl3",
                        "bits_per_weight": 4,
                        "mul1_multiplier": 2212286765u64,
                        "stored_tensors": {
                            format!("{stem}.trellis"): {"dtype": "int16", "shape": [96, 96, 64]},
                            format!("{stem}.suh"): {"dtype": "float16", "shape": [1536]},
                            format!("{stem}.svh"): {"dtype": "float16", "shape": [1536]},
                            format!("{stem}.mul1"): {"dtype": "int32", "shape": []},
                        }
                    }),
                );
            }
        }
    }
    let mut quant_cfg = cfg["quantization_config"].as_object().unwrap().clone();
    quant_cfg.insert("method".to_string(), serde_json::json!("exl3"));
    quant_cfg.insert("out_scales".to_string(), serde_json::json!("auto"));
    quant_cfg.insert("group_size".to_string(), serde_json::json!(-1));
    quant_cfg.insert("desc_act".to_string(), serde_json::json!(false));
    quant_cfg.insert("lm_head".to_string(), serde_json::json!(false));
    quant_cfg.insert("tensor_storage".to_string(), serde_json::Value::Object(tensor_storage));
    let quant_bytes = serde_json::to_vec(&serde_json::Value::Object(quant_cfg)).unwrap();
    std::fs::write(dest.join("quantize_config.json"), &quant_bytes).unwrap();
    let cfg_bytes = std::fs::read(dest.join("config.json")).unwrap();
    {
        use sha2::{Digest, Sha256};
        let core_tensor = "model.layers.0.self_attn.q_a_proj.weight";
        let mut sorted: std::collections::BTreeMap<String, String> = weight_map
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
            .collect();
        sorted.remove(core_tensor);
        let mut sh = Sha256::new();
        for (k, v) in &sorted {
            sh.update(format!("{k}\0{v}\n"));
        }
        let shared_digest = format!("{:x}", sh.finalize());
        let mut metas = std::collections::BTreeMap::new();
        metas.insert("config.json".to_string(), format!("{:x}", Sha256::digest(&cfg_bytes)));
        metas.insert(
            "model.safetensors.index.json".to_string(),
            format!("{:x}", Sha256::digest(&idx_bytes)),
        );
        metas.insert("quantize_config.json".to_string(), format!("{:x}", Sha256::digest(&quant_bytes)));
        let mut fp = Sha256::new();
        fp.update(format!("cuteafd-mc-view-v1\0original\0{shared_digest}\0"));
        for (k, v) in &metas {
            fp.update(format!("{k}\0{v}\n"));
        }
        let fingerprint = format!("{:x}", fp.finalize());
        let k8_idx_bytes = idx_bytes.clone();
        let k8_cfg_bytes = cfg_bytes.clone();
        let k8_quant_bytes = quant_bytes.clone();
        std::fs::write(dest.join("model.k8.safetensors.index.json"), &k8_idx_bytes).unwrap();
        std::fs::write(dest.join("config.k8.json"), &k8_cfg_bytes).unwrap();
        std::fs::write(dest.join("quantize_config.k8.json"), &k8_quant_bytes).unwrap();
        let mut k8_metas = std::collections::BTreeMap::new();
        k8_metas.insert("config.k8.json".to_string(), format!("{:x}", Sha256::digest(&k8_cfg_bytes)));
        k8_metas.insert(
            "model.k8.safetensors.index.json".to_string(),
            format!("{:x}", Sha256::digest(&k8_idx_bytes)),
        );
        k8_metas.insert(
            "quantize_config.k8.json".to_string(),
            format!("{:x}", Sha256::digest(&k8_quant_bytes)),
        );
        let mut k8_fp = Sha256::new();
        k8_fp.update(format!("cuteafd-mc-view-v1\0k8-compact\0{shared_digest}\0"));
        for (k, v) in &k8_metas {
            k8_fp.update(format!("{k}\0{v}\n"));
        }
        let k8_fingerprint = format!("{:x}", k8_fp.finalize());
        let engram_layers: Vec<serde_json::Value> = parsed
            .engram_layers
            .iter()
            .map(|&layer| {
                let rows = parsed.engram_rows(layer).unwrap();
                serde_json::json!({
                    "tensor": format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"),
                    "sha256": "b".repeat(64),
                    "parts": [{
                        "tensor": format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.strided_00000"),
                        "file": format!("engram-fp8-layer-{layer:02}-part-00000.safetensors"),
                        "rows": rows,
                        "sha256": "c".repeat(64),
                    }]
                })
            })
            .collect();
        let manifest_mc = serde_json::json!({
            "schema": "cuteafd-mc-v1",
            "required_features": [],
            "source": {"repo": "synthetic/hy4-flash", "revision": "a".repeat(40)},
            "original_core_dtype": "BF16",
            "shared_inventory_sha256": shared_digest,
            "variants": [
                {
                    "name": "original",
                    "index": "model.safetensors.index.json",
                    "config": "config.json",
                    "quantize": "quantize_config.json",
                    "core_bits": 16,
                    "core_tensors": [core_tensor],
                    "metadata_sha256": metas,
                    "fingerprint": fingerprint,
                },
                {
                    "name": "k8-compact",
                    "index": "model.k8.safetensors.index.json",
                    "config": "config.k8.json",
                    "quantize": "quantize_config.k8.json",
                    "core_bits": 8,
                    "core_tensors": [core_tensor],
                    "metadata_sha256": k8_metas,
                    "fingerprint": k8_fingerprint,
                }
            ],
            "engram_fp8": {
                "layout": cuteafd_loader_placement::plan::checkpoint::mc::ENGRAM_FP8_LAYOUT,
                "row_bytes": cuteafd_loader_placement::plan::checkpoint::mc::ENGRAM_FP8_ROW_BYTES,
                "code_dtype": "F8_E4M3",
                "scale_dtype": "F32",
                "recipe": format!(
                    "vendor BF16 per-row E4M3 round trip, BF16 scale held in F32, decode = BF16(F32 code*scale); reference={}",
                    "a".repeat(40)
                ),
                "layers": engram_layers,
            },
            "exl3_codebook": {"name": "mul1", "multiplier": 2212286765u64},
        });
        std::fs::write(
            dest.join(cuteafd_loader_placement::plan::checkpoint::mc::MC_MANIFEST),
            serde_json::to_vec(&manifest_mc).unwrap(),
        )
        .unwrap();
    }
        },
    );
    let manifest = dir.path().join("share/PROGRAMS.json");
    std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    let mut default_programs = std::collections::BTreeMap::new();
    for scope in [
        crate::families::hy4_records::RecordScope { gpus: 1, context_split: false, draft_tp: Some(1) },
        crate::families::hy4_records::RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
    ] {
        default_programs.extend(crate::families::hy4_flash::records::record_programs(
            crate::families::hy4_flash::records::DEFAULT_KV,
            scope,
        ));
    }
    let default_manifest = crate::families::hy4_records::exported_manifest(&default_programs);
    std::fs::write(&manifest, default_manifest.to_string()).unwrap();
    for (tp, intermediate) in [(1usize, 1536usize), (2, 768)] {
        let root = dir.path().join(format!("lib/exl3/exl3-hy4f-k45-mul1/rtx-tp{tp}"));
        for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
            let path = root.join(format!("m{capacity}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                "capacity": capacity, "hidden": 1536, "experts": 512, "intermediate": intermediate, "top_k": 16,
                "bits": [4, 5], "codebook": "mul1", "activation": "silu_post_clamp", "swiglu_limit": 10.0,
                "input_format": "e4m3_k32", "trellis_lut": {"bytes": 4096}, "buffers": {
                    "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false}}
            })).unwrap()).unwrap();
        }
    }
    (dir, manifest)
}

#[test]
#[ignore = "manual archive check, install retired wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@cc72179113 in CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_hy4_flash_plan_across_all_mc_views_and_two_cards() {
    let snap = hy4_snapshot().expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME missing Hy4-flash snapshot");

    // 1. Verify all 4 MC views classify every single tensor with zero unclassified and zero rejections,
    //    and wire cleanly through the real EXL3 MUL1 expert catalog.
    for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
        let selected = CheckpointView::select(&snap, view).expect("select Hy4 view");
        let input = cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES).expect("open Hy4 view");
        let catalog = input.expert_catalog().expect("real hy4f EXL3 MUL1 expert catalog");
        let exl3 = catalog.exl3().expect("hy4f catalog must be EXL3");
        assert_eq!(exl3.package_name("hy4f"), "exl3-hy4f-k45-mul1");
        let draft_config = Hy4DflyConfig::from_hf(&input.checkpoint().config, &Hy4FlashConfig::read(&snap).unwrap()).unwrap().unwrap();
        assert_eq!(draft_config.target_kv_layers, [25, 29, 33, 37, 41]);
        assert_eq!(draft_config.block_rows(), 6);
        let draft_checkpoint = Checkpoint::open_view_for_role(&selected, "test DFly2", |n| n.starts_with(draft::PREFIX)).unwrap();
        let model = Model::open(input.checkpoint()).unwrap();
        let facts = draft::Admission::new(&draft_checkpoint, &model.cfg, &draft_config, &model.core,
            cuteafd_core::MlaKvLayout::Fp8, 16, 64).unwrap();
        let compact = matches!(view, CoreView::K8Compact | CoreView::K6Compact);
        assert_eq!(facts.ranks.len(), 1);
        assert_eq!(facts.ranks[0].weights.native.len(), if compact { 40 } else { 0 });
        assert_eq!(facts.ranks[0].weights.absorbed.len(), if compact { 5 } else { 0 });
        for stem in facts.ranks[0].weights.absorbed.keys() {
            assert!(facts.ranks[0].weights.arena.view(&format!("{stem}.weight")).is_some());
            assert!(facts.ranks[0].weights.arena.view(&format!("{stem}.trellis")).is_none());
        }
        assert!(facts.backing_bytes(0, model.cfg.sparse_layers().len()).unwrap() > facts.ranks[0].weights.arena.bytes() as u64);
        assert!(facts.backing_bytes(1, model.cfg.sparse_layers().len()).unwrap() < 1 << 22);

        let split = draft::Admission::new_tp(&draft_checkpoint, &model.cfg, &draft_config, &model.core,
            cuteafd_core::MlaKvLayout::Fp8, 16, 64, 2).unwrap();
        assert_eq!(split.ranks.len(), 2);
        assert_eq!(split.ranks[0].weights.arena.id(), "hy4_flash/dfly2/gpu0");
        assert_eq!(split.ranks[1].weights.arena.id(), "hy4_flash/dfly2/gpu1");
        assert_eq!(split.ranks[0].workspace.id(), "hy4_flash/dfly2/workspace/gpu0");
        assert_eq!(split.ranks[1].workspace.id(), "hy4_flash/dfly2/workspace/gpu1");
        assert!(split.ranks[0].weights.arena.bytes() < facts.ranks[0].weights.arena.bytes());
        assert!(split.ranks[1].weights.arena.bytes() > 0);
        assert!(split.ranks[1].weights.arena.view("model.dfly_layers.mtp_fusion.eh_proj.weight").is_none());
        assert!(split.ranks[0].weights.arena.view("model.dfly_layers.mtp_fusion.eh_proj.weight").is_some());
        assert_eq!(split.ranks[0].weights.native.len(), if compact { 40 } else { 0 });
        assert_eq!(split.ranks[1].weights.native.len(), if compact { 40 } else { 0 });
        let report = input.plan(&PlanOptions::default()).expect("plan Hy4 view");
        assert_eq!(report.family.as_deref(), Some("hy4_flash"), "view={view}");
        assert!(report.unclassified.is_empty(), "view={view} unclassified: {:?}", report.unclassified);
        for comp in &report.components {
            assert_eq!(
                comp.rejected, 0,
                "view={view} component {:?} had rejections: {:?}",
                comp.component, comp.rejections
            );
        }
    }

    // 2. Verify honest refusal when no exl3-hy4f-k45-mul1 package is installed beside PROGRAMS.json,
    //    and verify real Spark placement with measured SM121 census + MappedPlacement host Engram.
    let selected = CheckpointView::select(&snap, CoreView::Original).expect("select original");
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES).expect("open original");
    let mut missing_layout = LayoutOptions::default();
    missing_layout.rtx_bytes = vec![96u64 << 30, 96u64 << 30];
    missing_layout.host_memory = Some((512 << 30, 400 << 30));
    missing_layout.workspace_manifest = Some(std::path::PathBuf::from("/nonexistent/PROGRAMS.json"));
    let mut missing_opts = PlanOptions::default();
    missing_opts.placement = ExpertPlacement::Local;
    missing_opts.layout = Some(missing_layout);
    let missing_report = input.plan(&missing_opts).expect("plan missing local package");
    assert!(
        missing_report.solver_placement.is_none(),
        "0-Spark must refuse honestly when exl3-hy4f-k45-mul1 is not installed"
    );

    // 3. Verify 2x RTX + 2 Sparks plans cleanly with real SM121 Spark census, non-replicated 2-GPU
    //    default attention, and 61.47 GiB of mapped FP8 Engram files with no preload.
    let no_local_pkg = tempfile::tempdir().expect("tempdir");
    let no_local_manifest = no_local_pkg.path().join("PROGRAMS.json");
    let default_records = crate::families::hy4_flash::records::record_programs(
        crate::families::hy4_flash::records::DEFAULT_KV,
        crate::families::hy4_records::RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
    );
    std::fs::write(&no_local_manifest, crate::families::hy4_records::exported_manifest(&default_records).to_string())
        .expect("write default Hy4-flash manifest");
    let mut layout = LayoutOptions::default();
    layout.rtx_bytes = vec![96u64 << 30, 96u64 << 30];
    layout.host_memory = Some((512 << 30, 400 << 30));
    layout.workspace_manifest = Some(no_local_manifest);
    let mut opts = PlanOptions::default();
    opts.placement = ExpertPlacement::Sparks { ranks: 2 };
    opts.layout = Some(layout);
    let report = input.plan(&opts).expect("plan 2x+2sparks");
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert_ne!(report.attention_placement, AttentionPlacement::Heads);
    let mem = report.memory_layout.as_ref().expect("memory layout");
    assert!(!mem.devices.is_empty());
    assert!(mem.pool_tokens >= 2_000_000, "pool {} < 2M", mem.pool_tokens);
    let host = report.host_ledger.as_ref().expect("host ledger");
    assert_eq!(report.mapped_placement.table_bytes, 66_000_641_600);
    assert_eq!(report.mapped_placement.mapped, 4);
    assert_eq!(report.mapped_placement.preloaded_bytes, 0);
    assert!(!host.items.iter().any(|item| item.group.contains("mapped-tables/preloaded")));
    for dev in &mem.devices {
        assert!(
            !dev.items.iter().any(|item| item.group.contains("mapped-tables/preloaded")),
            "Engram tables must not be charged to GPU/Spark {}",
            dev.name()
        );
    }
}

#[test]
fn hy4_flash_plan_refuses_checkpoint_without_engram_fp8() {
    let (dir, _manifest) = concurrency_matrix_snapshot();
    // Remove cuteafd-mc.json so no FP8 Engram shards are declared; planning must refuse by name.
    std::fs::remove_file(dir.path().join(cuteafd_loader_placement::plan::checkpoint::mc::MC_MANIFEST)).unwrap();
    let input = cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).expect("open plain snapshot");
    let report = input.plan(&PlanOptions::default()).expect("plan plain snapshot");
    let err = report
        .config_error
        .as_ref()
        .expect("Hy4-flash without engram_fp8 must refuse");
    assert!(
        err.contains("engram-fp8-layer-"),
        "expected refusal naming engram-fp8-layer-* shards, got: {err}"
    );
}

// Consolidated read-only admission, geometry, and wide-decode contracts sharing one concurrency_matrix_snapshot().
#[test]
fn hy4_flash_shared_inventory_admission_and_geometry_contracts() -> anyhow::Result<()> {
    let (dir, manifest) = concurrency_matrix_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
    let input = cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    let report = input.plan(&PlanOptions {
        mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(128 << 30),
        mapped_scale_host_budget_bytes: Some(256 << 30),
        ..Default::default()
    })?;
    let runtime = crate::families::hy4_flash::engram::engram_placement(checkpoint, &model.cfg)?;
    assert_eq!(report.mapped_placement, runtime);
    assert_eq!((runtime.mapped, runtime.table_bytes), (4, 4 * 16 * 10 * 100));
    assert_eq!((runtime.preloaded, runtime.preloaded_bytes), (0, 0));
    check_hy4_flash_planned_and_measured_admission_agree(checkpoint, catalog, &model, &manifest)?;
    check_hy4_flash_admission_refuses_invalid_rtx_expert_layers(checkpoint, catalog, &model, &manifest)?;
    check_hy4_flash_cache_geometry_auto_and_records(&model)?;
    check_hy4_flash_pre_weight_sample_admits_forecast_plan(checkpoint, catalog, &model, &manifest)?;
    check_hy4_flash_integer_plans_admit_unequal_2x_rtx_gpus(dir.path(), input.raw());
    check_hy4_flash_planner_wide_decode_128_refuses_narrow_manifest(dir.path(), input.raw())?;
    Ok(())
}

fn check_hy4_flash_planned_and_measured_admission_agree(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
    manifest: &std::path::Path,
) -> anyhow::Result<()> {
    use crate::{families::hy4_flash::admission, families::hy4_flash::admission::Coordinator, families::hy4_flash::admission::FactsRequest};
    use cuteafd_core::MlaKvLayout;
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_loader_placement::{placement::ArchContext, placement::Onboard};

    let rtx_bytes = 96u64 << 30;
    let arch = ArchContext::for_device("sm_120", rtx_bytes);
    let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
        "hy4_flash",
        "exl3",
        false,
        0,
        arch,
        None,
    )
    .bytes;
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let spark_bytes = vec![120u64 << 30; 4];
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

    let gather = |coordinator, available| admission::gather(&FactsRequest {
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        checkpoint,
        experts: crate::families::hy4_flash::admission::Experts::Exl3(catalog),
        cfg: &model.cfg,
        model_core: &model.core,
        kv_format: MlaKvLayout::Fp8,
        swa_format: MlaKvLayout::Fp8,
        manifest_path: Some(manifest),
        coordinator,
        attention: AttentionPlacement::Heads,
        spark_ranks: 4,
        spark_bytes: spark_bytes.clone(),
        prefill,
        dfly2: false,
        tp2_dflash: false,
        decode_rows: hy4_place::DECODE_ROWS,
        context_tokens: 0,
        pool_tokens: None,
        target_pool_tokens: None,
        sequences: 16,
        host: (512 << 30, available),
        host_cache_bytes: None,
        prefix_entries: 64,
        prefix_mark_budget: 2u64 << 30,
        prefix_slots: None,
        prefix_min_tokens: None,
        replies,
        decode_graphs: true, decode_graph_buckets: Default::default(),
        expert_usage: false,
        resident_weight_limit: None,
        vision: cuteafd_loader_plan::plan::MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        kv_tier: Default::default(),
    });
    let planned = |available| gather(Coordinator::Planned { rtx_bytes: vec![rtx_bytes] }, available);
    let planned_inputs = planned(400 << 30)?;
    let measured_inputs = gather(Coordinator::Measured {
        samples: vec![(rtx_bytes, rtx_bytes, rtx_bytes - arch.context_bytes)],
        loaded_code: vec![code],
    }, 400 << 30)?;

    let req = hy4_place::request(
        planned_inputs.context,
        None,
        Onboard::Auto,
        prefill,
        Operation::Serving,
        None,
        replies,
    );
    let p = planned_inputs.admit(req.clone())?;
    let m = measured_inputs.admit(req.clone())?;
    assert_eq!(planned_inputs.code, [code - arch.cublas_bytes]);
    assert_eq!(measured_inputs.code, planned_inputs.code);
    for head in [cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        cuteafd_loader_placement::placement::planner::serving::BlasHead::Gemm] {
        let mut variant = planned_inputs.clone();
        variant.bf16_target_head = head;
        let plan = variant.admit(req.clone())?.solved;
        let count = plan.facts.allowances.iter().filter(|a| a.source.starts_with("cuBLAS handles:")
            && a.lifetime.contains(cuteafd_loader_placement::placement::planner::Phase::Ready, plan.facts.phase_order)).count();
        assert_eq!(count, usize::from(head.gemm() && variant.targets[0].has_bf16_head()));
    }
    assert_eq!(planned_inputs.engram_mapped, model.engram_mapped);
    assert_eq!(measured_inputs.engram_mapped, model.engram_mapped);
    let quota = planned_inputs.host_prefix.quota_bytes;
    let host = p.host_ledger(quota)?;
    assert_eq!(host, m.host_ledger(quota)?);
    let charged = |group: &str| host.items.iter().filter(|i| i.group == group).map(|i| i.bytes).sum::<u64>();
    assert_eq!(charged("mapped-tables/preloaded (coordinator local)"), 0);
    assert_eq!(charged("workspace/table-read-reactor"),
        cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(4) as u64);
    assert_eq!(charged("hy4_flash/engram-row-cache"), planned_inputs.engram_row_cache_bytes);
    assert_eq!(charged("hy4_flash/engram-staging"), planned_inputs.engram_staging_bytes);
    // With only the measured peak available, every real owner still fits exactly.
    let exact = (400u64 << 30) - host.headroom_bytes;
    let tight = planned(exact)?;
    assert_eq!(tight.engram_mapped, model.engram_mapped);
    assert_eq!(tight.admit(req.clone())?.host_ledger(quota)?.headroom_bytes, 0);
    assert!(planned(exact - 1)?.admit(req).is_err());
    assert_eq!(p.solved.pool_tokens, m.solved.pool_tokens);
    assert_eq!(p.onboard, m.onboard);
    // The measured ledger names its pre-weight sample; every other row matches.
    cuteafd_loader_placement::placement::sampled_baseline::testing::assert_ledger_gains_owner(&p.placement.items, &m.placement.items,
        &[(cuteafd_loader_placement::placement::planner::Location::coordinator(0), arch.context_bytes)]);
    Ok(())
}

fn check_hy4_flash_admission_refuses_invalid_rtx_expert_layers(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
    manifest: &std::path::Path,
) -> anyhow::Result<()> {
    use crate::{families::hy4_flash::admission, families::hy4_flash::admission::Coordinator, families::hy4_flash::admission::FactsRequest};
    use cuteafd_core::MlaKvLayout;
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_loader_placement::placement::Onboard;

    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

    let inputs = admission::gather(&FactsRequest {
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        checkpoint,
        experts: crate::families::hy4_flash::admission::Experts::Exl3(catalog),
        cfg: &model.cfg,
        model_core: &model.core,
        kv_format: MlaKvLayout::Fp8,
        swa_format: MlaKvLayout::Fp8,
        manifest_path: Some(manifest),
        coordinator: Coordinator::Planned { rtx_bytes: vec![96u64 << 30] },
        attention: AttentionPlacement::Heads,
        spark_ranks: 4,
        spark_bytes: vec![120u64 << 30; 4],
        prefill,
        dfly2: false,
        tp2_dflash: false,
        decode_rows: hy4_place::DECODE_ROWS,
        context_tokens: 0,
        pool_tokens: None,
        target_pool_tokens: None,
        sequences: 16,
        host: (512 << 30, 400 << 30),
        host_cache_bytes: None,
        prefix_entries: 64,
        prefix_mark_budget: 2u64 << 30,
        prefix_slots: None,
        prefix_min_tokens: None,
        replies,
        decode_graphs: true, decode_graph_buckets: Default::default(),
        expert_usage: false,
        resident_weight_limit: None,
        vision: cuteafd_loader_plan::plan::MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        kv_tier: Default::default(),
    })?;

    // 41 onboarded layers on a 1x 96 GiB RTX with original view cannot fit and must refuse, never clamp.
    let unfitting = hy4_place::request(
        inputs.context,
        None,
        Onboard::Layers(41),
        prefill,
        Operation::Serving,
        None,
        replies,
    );
    assert!(inputs.admit(unfitting).is_err(), "unfitting RTX_EXPERT_LAYERS=41 must refuse");

    // Out-of-range layer count (> 41) must also refuse.
    let too_many = hy4_place::request(
        inputs.context,
        None,
        Onboard::Layers(99),
        prefill,
        Operation::Serving,
        None,
        replies,
    );
    assert!(inputs.admit(too_many).is_err(), "out-of-range RTX_EXPERT_LAYERS=99 must refuse");
    Ok(())
}

/// DSA pages size from the MLA record and the SWA-512 rings (and their prefix marks) from the
/// SWA record, the `SWA_KV_CACHE` latent with the MLA layers' RoPE key; `None` stores the MLA
/// record on both, as the BF16/FP8 engine does.
fn check_hy4_flash_cache_geometry_auto_and_records(model: &Model) -> anyhow::Result<()> {
    use crate::{families::hy4_flash::execution::CacheLayout, families::hy4_flash::execution::INDEX_GROUP_RECORD_BYTES};
    use crate::families::hy4_flash::records::KvFormats;
    use cuteafd_loader_plan::plan::family::FamilyModel;
    use cuteafd_loader_placement::serving_capacity::CacheGeometryError;
    use cuteafd_loader_placement::{serving_capacity::CacheOptions, serving_capacity::KvPlacement};
    use cuteafd_core::MlaKvLayout::*;

    let two_auto = model
        .cache_geometry(CacheOptions {
            coordinator_ranks: 2,
            attention_placement: None,
            ..CacheOptions::default()
        })?
        .expect("2-GPU auto cache geometry");
    assert_eq!(two_auto.placement, KvPlacement::PartitionedContext);
    assert_eq!(two_auto.logical_unit_rows, 128);

    let heads = |dsa, swa| model.cache_geometry(CacheOptions {
        coordinator_ranks: 2,
        attention_placement: Some(AttentionPlacement::Heads),
        hy4_flash_kv: KvFormats { dsa, swa },
        ..CacheOptions::default()
    });
    for (dsa, swa) in [(I4m, I8), (I4, I8RopeI8), (Fp8, I8), (I8, Bf16)] {
        assert!(matches!(heads(dsa, swa), Err(CacheGeometryError::Unsupported { .. })),
            "2-GPU heads must refuse BMS or mismatched KV {dsa}/{swa}");
    }
    for (dsa, swa) in [(I8, I8), (I4, I8), (I8RopeI8, I8RopeI8), (I4RopeI8, I8RopeI8), (Fp8, Fp8), (Bf16, Bf16)] {
        let geometry = heads(dsa, swa)?.expect("2-GPU heads cache geometry");
        let single = model.cache_geometry(CacheOptions {
            coordinator_ranks: 1,
            hy4_flash_kv: KvFormats { dsa, swa },
            ..CacheOptions::default()
        })?.expect("1-GPU cache geometry");
        assert_eq!(geometry.placement, KvPlacement::Replicated);
        assert_eq!(geometry.logical_unit_rows, 64);
        assert_eq!(geometry.ranks, [single.ranks[0]; 2], "replicated DSA pages, SWA rings and marks for {dsa}/{swa}");
    }

    for (dsa, swa) in [(I4m, I8), (I8, I8), (Fp8, I8), (I8, Bf16), (Fp8, Fp8), (Bf16, Bf16)] {
        let layers = model.cache_geometry(CacheOptions {
            coordinator_ranks: 2,
            attention_placement: Some(AttentionPlacement::Layers),
            hy4_flash_kv: KvFormats { dsa, swa },
            ..CacheOptions::default()
        });
        if dsa.int().is_some() || swa.int().is_some() {
            assert!(matches!(layers, Err(CacheGeometryError::Unsupported { .. })),
                "2-GPU layers must refuse integer KV {dsa}/{swa}");
        } else {
            assert_eq!(layers?.expect("2-GPU layers cache geometry").placement, KvPlacement::PartitionedLayers);
        }
    }

    let one_auto = model
        .cache_geometry(CacheOptions {
            coordinator_ranks: 1,
            attention_placement: None,
            ..CacheOptions::default()
        })?
        .expect("1-GPU auto cache geometry");
    assert_eq!(one_auto.placement, KvPlacement::SingleDevice);
    assert_eq!(one_auto.logical_unit_rows, 64);

    let cfg = &model.cfg;
    let (dsa, swa) = (cfg.sparse_layers().len(), cfg.swa_layers().len());
    let pending = dsa * (cfg.indexer_compress_ratio - 1) * cfg.indexer_head_dim * 4;
    for (mla, ring) in [(Fp8, None), (Bf16, None), (Fp8, Some(I8)), (Fp8, Some(Bf16)), (I8, Some(I8)), (I4, Some(I8)),
        (I4RopeI8, Some(I8RopeI8)), (I8RopeI8, Some(I8RopeI8)), (I4, Some(Bf16)), (I4, None)] {
        let ring = ring.unwrap_or(mla);
        let one = model.cache_geometry(CacheOptions { coordinator_ranks: 1,
            hy4_flash_kv: crate::families::hy4_flash::records::KvFormats { dsa: mla, swa: ring },
            ..CacheOptions::default() })?.expect("1-GPU cache geometry");
        let layout = CacheLayout::for_unit(cfg, mla, ring, 1, dsa, swa, 4096)?;
        assert_eq!(one.ranks[0].persistent_unit_bytes,
            (dsa * (64 * mla.record_bytes() + 64 / cfg.indexer_compress_ratio * INDEX_GROUP_RECORD_BYTES)) as u64, "{mla} {ring}");
        assert_eq!(one.ranks[0].active_state_per_sequence_bytes,
            (swa * layout.swa_ring_rows * ring.record_bytes() + pending) as u64, "{mla} {ring}");
        assert_eq!(one.ranks[0].retained_mark_bytes, (swa * cfg.sliding_window * ring.record_bytes() + pending) as u64,
            "{mla} {ring}");
    }
    // The SWA record keeps the MLA layers' RoPE key.
    assert!(CacheLayout::for_unit(cfg, I8RopeI8, I8, 1, dsa, swa, 0).is_err());
    assert!(CacheLayout::for_unit(cfg, Fp8, I8RopeI8, 1, dsa, swa, 0).is_err());
    Ok(())
}

#[test]
#[ignore = "manual archive check, install retired wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@cc72179113 in CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_hy4_flash_tp2_dfly2_per_rank_arenas_tails_peer_slots_and_burden_table() -> anyhow::Result<()> {
    use crate::{families::hy4_flash::admission, families::hy4_flash::admission::Coordinator, families::hy4_flash::admission::FactsRequest};
    use crate::families::hy4_flash::execution::hy4_peer_slot_sizes;
    use cuteafd_core::MlaKvLayout;
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_loader_placement::{placement::planner::sm120_request_backing, placement::planner::Location, placement::planner::Operation, placement::planner::Phase, placement::planner::PrefillShape, placement::planner::Recipe};
    use cuteafd_loader_placement::placement::Onboard;

    let snap = hy4_snapshot().expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME missing Hy4-flash snapshot");
    let manifest = cuteafd_core::paths::placement_inputs_manifest()
        .expect("CuteAFD builds root unavailable");
    assert!(manifest.is_file(), "missing PROGRAMS.json at {}", manifest.display());

    let rtx_bytes = vec![96u64 << 30, 96u64 << 30];
    let prefill = PrefillShape { rows: 2048, waves: 1 };
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

    for view in [CoreView::Original, CoreView::K6Compact] {
        let selected = CheckpointView::select(&snap, view)?;
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view(&selected)?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&selected, crate::FAMILIES)?;
        let model = Model::open(&checkpoint)?;

        for attention in [AttentionPlacement::Context, AttentionPlacement::Heads] {
        let run_arm = |tp2_dflash: bool| -> anyhow::Result<(hy4_place::Hy4Inputs, hy4_place::AdmittedHy4)> {
            let inputs = admission::gather(&FactsRequest {
                bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                checkpoint: &checkpoint,
                experts: admission::Experts::Exl3(&catalog),
                cfg: &model.cfg,
                model_core: &model.core,
                kv_format: MlaKvLayout::Fp8,
                swa_format: MlaKvLayout::Fp8,
                dfly2: true,
                tp2_dflash,
                manifest_path: Some(&manifest),
                coordinator: Coordinator::Planned { rtx_bytes: rtx_bytes.clone() },
                attention,
                spark_ranks: 0,
                spark_bytes: Vec::new(),
                prefill,
                decode_rows: hy4_place::DECODE_ROWS,
                context_tokens: 0,
                pool_tokens: None,
                target_pool_tokens: None,
                sequences: 16,
                host: (512 << 30, 400 << 30),
                host_cache_bytes: None,
                prefix_entries: 64,
                prefix_mark_budget: 2u64 << 30,
                prefix_slots: None,
                prefix_min_tokens: None,
                replies,
                decode_graphs: true, decode_graph_buckets: Default::default(),
                expert_usage: true,
                resident_weight_limit: None,
                vision: cuteafd_loader_plan::plan::MediaMode::Off,
                vision_replicas: 1,
                media_cache_bytes: None,
                kv_tier: Default::default(),
            })?;
            let req = hy4_place::request(
                inputs.context,
                None,
                Onboard::Auto,
                prefill,
                Operation::Serving,
                None,
                replies,
            );
            let admitted = inputs.admit(req)?;
            Ok((inputs, admitted))
        };

        let (_whole_in, whole) = run_arm(false)?;
        let (split_in, split) = run_arm(true)?;
        if attention == AttentionPlacement::Context {
            let draft = split_in.draft.as_ref().expect("split DFly2 admitted");
            for gpu in 0..2 {
                let ws = &draft.rank(gpu).expect("draft rank").workspace;
                assert!(ws.view("tap_recall_peer").is_some(), "gpu{gpu} missing tap_recall_peer");
                assert!(ws.view("verify_recall_peer").is_some(), "gpu{gpu} missing verify_recall_peer");
            }
        }

        // 1. Per-rank drafter weight, workspace, and trellis arenas admitted on both GPUs.
        let facts = &split.solved.facts;
        for gpu in 0..2 {
            let loc = Location::coordinator(gpu as u8);
            let w_id = format!("hy4_flash/dfly2/gpu{gpu}");
            let ws_id = format!("hy4_flash/dfly2/workspace/gpu{gpu}");
            assert!(
                facts.allocations.iter().any(|a| a.view.is_none() && a.id == w_id && a.location == loc),
                "missing drafter weight arena {w_id}"
            );
            assert!(
                facts.allocations.iter().any(|a| a.view.is_none() && a.id == ws_id && a.location == loc),
                "missing drafter workspace arena {ws_id}"
            );
            // Every standalone DFly2 device backing >= 1 MiB must carry an exact allocation-granularity tail.
            for alloc in facts
                .allocations
                .iter()
                .filter(|a| a.view.is_none() && a.location == loc && a.id.starts_with("hy4_flash/dfly2/"))
            {
                let slack = sm120_request_backing(alloc.bytes)? - alloc.bytes;
                let tails: Vec<_> = facts
                    .allocation_granularity
                    .iter()
                    .filter(|t| t.backings.iter().any(|b| b.backing == alloc.id))
                    .collect();
                assert_eq!(
                    tails.len(),
                    usize::from(slack != 0),
                    "{} bytes={} slack={slack}",
                    alloc.id,
                    alloc.bytes
                );
                for tail in tails {
                    assert_eq!(tail.bytes()?, slack, "{}", alloc.id);
                }
            }
            // PeerExchange slots sized by max(capacity_rows, draft_rows) charged once per rank.
            let expected_peer = hy4_peer_slot_sizes(&model.cfg, 2048);
            for slot in 0..2 {
                let peer_id = format!("hy4_flash.peer.{gpu}.peer.recv.{slot}");
                let matches: Vec<_> = facts
                    .allocations
                    .iter()
                    .filter(|a| a.view.is_none() && a.id == peer_id && a.location == loc)
                    .collect();
                assert_eq!(matches.len(), 1, "peer slot {peer_id} must be charged exactly once");
                assert_eq!(matches[0].bytes, expected_peer[slot] as u64, "{peer_id}");
            }
        }
        // Check small prefill_rows (< draft_rows = 16*6 = 96) sizes peer slots by draft_rows without double charge.
        let mut small_in = split_in.clone();
        small_in.prefill = PrefillShape { rows: 64, waves: 1 };
        let small_req = hy4_place::request(
            small_in.context,
            None,
            Onboard::Auto,
            small_in.prefill,
            Operation::Serving,
            None,
            replies,
        );
        let small_contract = small_in.prepare(&small_req)?;
        let small_expected = hy4_peer_slot_sizes(&model.cfg, 96);
        for gpu in 0..2 {
            for slot in 0..2 {
                let peer_id = format!("hy4_flash.peer.{gpu}.peer.recv.{slot}");
                let bytes: Vec<u64> = small_contract
                    .components
                    .iter()
                    .filter_map(|c| match &c.kind {
                        cuteafd_loader_placement::placement::planner::ComponentKind::Allocation { template, .. }
                            if template.id == peer_id =>
                        {
                            Some(template.bytes)
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(bytes, vec![small_expected[slot] as u64], "{peer_id} small unit");
            }
        }

        // 2. Print per-GPU fixed-burden and KV pool table for reporting.
        let fixed_and_kv = |adm: &hy4_place::AdmittedHy4, gpu: usize| -> (u64, u64, u64) {
            let growth = adm
                .solved
                .phases
                .iter()
                .find(|p| p.budget == format!("rtx{gpu}") && p.phase == Phase::Growth)
                .map_or(0, |p| p.owned + p.opaque);
            let kv: u64 = adm.placement.items[gpu]
                .iter()
                .filter(|item| item.group == "DSA MLA paged KV records" || item.group == "DSA compressed-indexer group cache")
                .map(|item| item.bytes)
                .sum();
            (growth.saturating_sub(kv), kv, adm.solved.pool_tokens)
        };
        let (wf0, wkv0, wpool) = fixed_and_kv(&whole, 0);
        let (wf1, wkv1, _) = fixed_and_kv(&whole, 1);
        let (sf0, skv0, spool) = fixed_and_kv(&split, 0);
        let (sf1, skv1, _) = fixed_and_kv(&split, 1);
        eprintln!(
            "HY4F_BURDEN view={view} attention={attention:?}: whole(gpu0_fixed={:.3}GiB gpu1_fixed={:.3}GiB kv={:.3}/{:.3}GiB pool={wpool}) -> split(gpu0_fixed={:.3}GiB gpu1_fixed={:.3}GiB kv={:.3}/{:.3}GiB pool={spool})",
            wf0 as f64 / (1u64 << 30) as f64,
            wf1 as f64 / (1u64 << 30) as f64,
            wkv0 as f64 / (1u64 << 30) as f64,
            wkv1 as f64 / (1u64 << 30) as f64,
            sf0 as f64 / (1u64 << 30) as f64,
            sf1 as f64 / (1u64 << 30) as f64,
            skv0 as f64 / (1u64 << 30) as f64,
            skv1 as f64 / (1u64 << 30) as f64,
        );
        assert!(sf0 < wf0, "split must reduce GPU0 fixed burden ({sf0} < {wf0})");
        assert!(spool >= wpool, "split must not reduce admitted KV pool ({spool} >= {wpool})");
        }
    }
    Ok(())
}

/// Installed bundled-ViT memory table: tower arena + scratch and KV pool with
/// and without vision on the 0-Spark 1x/2x RTX cards (quiet raptor host, the
/// `cuteafd plan` device-capacity weight budget).
#[test]
#[ignore = "manual archive check, install retired wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@cc72179113 and PROGRAMS via CUTEAFD_DEPLOYMENT_TEST_HF_HOME/_PROGRAMS"]
fn installed_hy4_flash_vision_memory_on_0_spark_cards() {
    use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::MediaMode};
    let snap = hy4_snapshot().expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME missing Hy4-flash snapshot");
    let programs = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
        .expect("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS is required"));
    let mut rows = Vec::new();
    for view in [CoreView::Original, CoreView::K8Compact] {
        let selected = CheckpointView::select(&snap, view).unwrap();
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
        for gpus in [1usize, 2] {
            let plan = |vision: MediaMode| {
                let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
                host.gpu_count = gpus;
                let mut layout = host.layout();
                layout.workspace_manifest = Some(programs.clone());
                let mut opts = PlanOptions::default();
                // `cuteafd plan` defaults the weight budget to the device capacity.
                opts.coordinator_budget_bytes = host.gpu_bytes;
                opts.placement = ExpertPlacement::Local;
                opts.vision = vision;
                opts.layout = Some(layout);
                let report = input.plan(&opts).unwrap();
                assert!(report.config_error.is_none() && report.fits, "{view} {gpus}x {vision:?}: {:?}",
                    report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
                (report.memory_layout.as_ref().unwrap().pool_tokens, report.encoder.clone())
            };
            let (off, _) = plan(MediaMode::Off);
            let (auto, auto_encoder) = plan(MediaMode::Auto);
            let (rtx, encoder) = plan(MediaMode::Rtx(Some(gpus - 1)));
            let encoder = encoder.expect("explicit RTX vision reports its owner");
            assert!(matches!(encoder.kind, EncoderKind::Rtx { .. }), "{view} {gpus}x: {encoder:?}");
            assert!(off >= rtx && off - rtx <= 400_000, "{view} {gpus}x: vision costs {} pool tokens", off - rtx);
            let auto_kind = auto_encoder.map(|e| e.kind);
            // Shared auto rule (#2708): the tower starts unless KV would fall below KV_MIN,
            // and every installed 0-Spark card keeps far more than that with it.
            assert!(matches!(auto_kind, Some(EncoderKind::Rtx { .. })), "{view} {gpus}x auto {auto_kind:?}");
            assert_eq!(auto, rtx, "{view} {gpus}x auto pool");
            rows.push(format!("| {view} | {gpus}x RTX + 0 | {:.3} | {:.3} | {off} | {rtx} | {} | {} |",
                encoder.weights as f64 / (1u64 << 30) as f64, encoder.scratch as f64 / (1u64 << 30) as f64,
                off - rtx, if matches!(auto_kind, Some(EncoderKind::Rtx { .. })) { "on (rtx)" } else { "off" }));
        }
    }
    println!("| View | Card | Tower arena GiB | Scratch GiB | KV vision off | KV vision on | KV tokens lost | VISION=auto |");
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |");
    for row in rows { println!("{row}"); }
}

// Consolidated read-only integer-record and BMS contracts sharing one concurrency_matrix_snapshot().
#[test]
fn hy4_flash_shared_inventory_integer_and_bms_contracts() -> anyhow::Result<()> {
    let (dir, _manifest) = concurrency_matrix_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    check_hy4_flash_integer_plans_need_both_records_installed_programs(dir.path(), &input, checkpoint, catalog, &model);
    check_hy4_flash_bf16_and_fp8_plans_reserve_nothing_for_integer_record_programs(dir.path(), &input);
    check_hy4_flash_bms_plans_charge_open_page_staging(dir.path(), &input, checkpoint, catalog, &model);
    Ok(())
}

fn check_hy4_flash_integer_plans_need_both_records_installed_programs(
    root: &std::path::Path,
    input: &PlanInput,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
) {
    use crate::{families::hy4_flash::records::record_programs, families::hy4_flash::records::KvFormats};
    use crate::{families::hy4_records::exported_manifest, families::hy4_records::RecordScope};
    use cuteafd_core::MlaKvLayout::*;
    let mut seq = 0usize;
    let mut plan_with_attention = |gpus: usize, attention: Option<cuteafd_loader_placement::placement::AttentionPlacement>,
        formats: KvFormats, programs: &serde_json::Value| {
        seq += 1;
        let path = root.join(format!("share/PROGRAMS-int-{seq}.json"));
        std::fs::write(&path, programs.to_string()).unwrap();
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = gpus;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(path);
        layout.hy4_flash_kv = formats;
        let opts = PlanOptions { coordinator_budget_bytes: host.gpu_bytes, placement: ExpertPlacement::Local,
            attention_placement: attention, vision: cuteafd_loader_plan::plan::MediaMode::Off, layout: Some(layout), ..Default::default() };
        let report = input.plan(&opts).unwrap();
        if gpus == 2 && attention == Some(AttentionPlacement::Heads) && report.placement_supported {
            assert!(report.fits, "{formats:?}: {:?}", report.hints);
            assert_eq!(report.attention_placement, AttentionPlacement::Heads);
            for device in &report.memory_layout.as_ref().unwrap().devices {
                assert!(device.items.iter().all(|item| !item.group.eq_ignore_ascii_case("other")), "{}", device.name());
            }
        }
        (report.placement_supported, format!("{:?}", report.hints))
    };
    let empty = serde_json::json!({"programs": []});
    for gpus in [1, 2] {
        let prefix = if gpus == 1 { "hy4f" } else { "hy4f2" };
        // Non-integer matched pairs stay accepted on 1-GPU whole, 2-GPU context, and 2-GPU heads.
        let formats = if gpus == 1 { KvFormats { dsa: Bf16, swa: Bf16 } } else { KvFormats { dsa: Fp8, swa: Fp8 } };
        let (supported, hints) = plan_with_attention(gpus, None, formats, &empty);
        assert!(supported, "{gpus} GPUs {formats:?}: {hints}");
        let (heads_ok, heads_hints) = plan_with_attention(
            gpus, Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads), formats, &empty,
        );
        assert!(heads_ok, "{gpus} GPUs heads {formats:?}: {heads_hints}");

        // All 4 GPU-qualified integer pairs require their installed DSA and SWA programs.
        for (case, (dsa, swa, name)) in [
            (I8, I8, "mla_dsa_decode_i8"),
            (I8RopeI8, I8RopeI8, "mla_rank_norm_pack_i8_i8"),
            (I4, I8, "mla_swa_extend_i8"),
            (I4RopeI8, I8RopeI8, "mla_dsa_decode_i4_i8"),
        ].into_iter().enumerate().filter(|(case, _)| case % 2 + 1 == gpus) {
            let formats = KvFormats { dsa, swa };
            let name = format!("{prefix}_{name}");
            let programs = record_programs(formats, RecordScope { gpus, context_split: gpus == 2, draft_tp: Some(gpus) });
            let complete = exported_manifest(&programs);
            let (supported, hints) = plan_with_attention(gpus, None, formats, &complete);
            assert!(supported, "{gpus} GPUs {dsa:?}/{swa:?}: {hints}");
            // Heads has a complete per-rank DSA cache and needs no context partials or staging gather.
            let heads = exported_manifest(&record_programs(formats, RecordScope { gpus, context_split: false, draft_tp: Some(gpus) }));
            let (heads_ok, heads_hints) = plan_with_attention(
                gpus, Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads), formats, &heads,
            );
            assert!(heads_ok, "{gpus} GPUs heads {dsa:?}/{swa:?}: {heads_hints}");
            let index = complete["programs"].as_array().unwrap().iter().position(|entry| entry["name"] == name.as_str()).unwrap();
            let mut without = complete.clone();
            without["programs"].as_array_mut().unwrap().remove(index);
            let mut wrong = complete.clone();
            wrong["programs"][index]["geometry"]["kv_cache"] = "fp8".into();
            for (programs, message) in [(&empty, "missing"), (&without, "missing"), (&wrong, "was compiled for")].into_iter().skip(usize::from(case >= 2)) {
                let (supported, hints) = plan_with_attention(gpus, None, formats, programs);
                assert!(!supported && hints.contains(&name) && hints.contains(message), "{gpus} GPUs {dsa:?}/{swa:?}: {hints}");
            }
        }
        // Unqualified mixed float (Fp8/Bf16) and mixed integer/non-integer pairs fail closed at admission.
        for (_, (dsa, swa)) in [(Fp8, Bf16), (Bf16, I8), (I8, Fp8), (I4, Bf16)]
            .into_iter().enumerate().filter(|(case, _)| case % 2 + 1 == gpus) {
            let (supported, hints) = plan_with_attention(gpus, None, KvFormats { dsa, swa }, &empty);
            assert!(!supported, "{gpus} GPUs mixed {dsa:?}/{swa:?} must refuse: {hints}");
        }
    }
    // 2-GPU active DFly2 with TP2_DFLASH=off fails closed at admission for every integer KV pair.
    let empty_manifest = root.join("share/PROGRAMS-empty-tp2.json");
    std::fs::write(&empty_manifest, empty.to_string()).unwrap();
    let rtx = 96u64 << 30;
    for formats in [
        KvFormats { dsa: I8, swa: I8 },
        KvFormats { dsa: I8RopeI8, swa: I8RopeI8 },
        KvFormats { dsa: I4, swa: I8 },
        KvFormats { dsa: I4RopeI8, swa: I8RopeI8 },
    ] {
        let err = crate::families::hy4_flash::admission::gather(&crate::families::hy4_flash::admission::FactsRequest {
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            checkpoint,
            experts: crate::families::hy4_flash::admission::Experts::Exl3(catalog),
            cfg: &model.cfg,
            model_core: &model.core,
            kv_format: formats.dsa,
            swa_format: formats.swa,
            manifest_path: Some(&empty_manifest),
            coordinator: crate::families::hy4_flash::admission::Coordinator::Planned { rtx_bytes: vec![rtx, rtx] },
            attention: AttentionPlacement::Context,
            spark_ranks: 0,
            spark_bytes: vec![],
            prefill: cuteafd_loader_placement::placement::planner::PrefillShape { rows: 2048, waves: 1 },
            dfly2: true,
            tp2_dflash: false,
            decode_rows: crate::placement::families::hy4_flash::DECODE_ROWS,
            context_tokens: 0,
            pool_tokens: None,
            target_pool_tokens: None,
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes: None,
            prefix_entries: 64,
            prefix_mark_budget: 2u64 << 30,
            prefix_slots: None,
            prefix_min_tokens: None,
            replies: cuteafd_core::spark_reply::SparkReplyFormats::default(),
            decode_graphs: true, decode_graph_buckets: Default::default(),
            expert_usage: false,
            resident_weight_limit: None,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            kv_tier: Default::default(),
        })
        .unwrap_err();
        assert!(err.what.contains("TP2_DFLASH=off"), "{formats:?}: {err}");
    }
}

fn check_hy4_flash_integer_plans_admit_unequal_2x_rtx_gpus(root: &std::path::Path, input: &PlanInput) {
    use crate::{families::hy4_flash::records::record_programs, families::hy4_flash::records::KvFormats};
    use crate::{families::hy4_records::exported_manifest, families::hy4_records::RecordScope};
    use cuteafd_core::MlaKvLayout::*;
    let pairs = [
        KvFormats { dsa: Fp8, swa: Fp8 },
        KvFormats { dsa: Bf16, swa: Bf16 },
        KvFormats { dsa: I8, swa: I8 },
        KvFormats { dsa: I4RopeI8, swa: I8RopeI8 },
    ];
    let mut all_programs = std::collections::BTreeMap::new();
    for formats in pairs {
        if formats.has_int() {
            all_programs.extend(record_programs(formats, RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) }));
        }
    }
    let manifest = root.join("share/PROGRAMS-unequal.json");
    std::fs::write(&manifest, exported_manifest(&all_programs).to_string()).unwrap();

    // Mirrors real host unequal RTX PRO 6000 totals (#68 / 3 MiB skew) plus a larger 8 GiB skew.
    let totals_by_case = [
        [101_396_774_912u64, 101_393_629_184u64],
        [101_393_629_184u64, 101_396_774_912u64],
        [96u64 << 30, 88u64 << 30],
        [88u64 << 30, 96u64 << 30],
    ];
    for (case, formats) in pairs.into_iter().enumerate() {
        let totals = totals_by_case[case];
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 2;
        let mut layout = host.layout();
        layout.rtx_bytes = totals.to_vec();
        layout.workspace_manifest = Some(manifest.clone());
        layout.hy4_flash_kv = formats;
        let opts = PlanOptions {
            coordinator_budget_bytes: totals[0].min(totals[1]),
            placement: ExpertPlacement::Local,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        };
        let report = input.plan(&opts).unwrap();
        assert!(
            report.placement_supported && report.fits,
            "unequal 2x RTX {totals:?} {formats:?} refused: {:?}",
            report.hints
        );
        let memory = report.memory_layout.as_ref().expect("memory layout");
        assert!(memory.pool_tokens > 0, "{totals:?} {formats:?}");
        let rtx: Vec<_> = memory
            .devices
            .iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
            .collect();
        assert_eq!(rtx.len(), 2);
        for (gpu, device) in rtx.iter().enumerate() {
            assert_eq!(device.capacity_bytes, totals[gpu]);
        }
    }
}

#[test]
fn hy4_flash_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan() {
    const CHILD: &str = "CUTEAFD_TEST_HY4_FLASH_DECODE_GRAPHS_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let (dir, manifest) = concurrency_matrix_snapshot();
        let selected = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
        // The unoverridden on/off arms share one checkpoint inventory;
        // a separate process still isolates the explicit environment override.
        for mode in if mode == "on_off" { vec!["on", "off"] } else { vec![mode.as_str()] } {
            let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
            host.gpu_count = 1;
            let mut layout = host.layout();
            layout.workspace_manifest = Some(manifest.clone());
            layout.decode_graphs = mode != "off";
            let mut opts = PlanOptions::default();
            opts.coordinator_budget_bytes = host.gpu_bytes;
            opts.placement = cuteafd_loader_plan::plan::ExpertPlacement::Local;
            opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
            opts.layout = Some(layout);
            let report = input.plan(&opts).unwrap();
            assert!(report.placement_supported, "{:?}", report.hints);
            let memory = report.memory_layout.unwrap();
            let reserve: u64 = memory.devices.iter()
                .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                .flat_map(|d| d.items.iter().filter(|i| i.group.starts_with("graph reserve")).map(|i| i.bytes))
                .sum();
            if mode == "on" {
                let glayout = crate::serving_capacity::hy4_graphs::Hy4GraphLayout::resolve(1, 0);
                let expected = crate::serving_capacity::hy4_graphs::reserve_policy_for(glayout, 1, 0, false, true).unwrap().bytes;
                assert_eq!(reserve, expected);
                assert!(reserve > 0);
            } else {
                assert_eq!(reserve, 0);
            }
            println!("LAYOUT_{mode}={}", serde_json::to_string(&memory).unwrap());
        }
        return;
    }
    let run = |mode: &str, reserve_env: Option<&str>| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["plan::families::hy4_flash::tests::hy4_flash_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan", "--exact", "--nocapture"])
            .args(["--format", "terse"])
            .env(CHILD, mode)
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP");
        if let Some(value) = reserve_env { cmd.env("CUTEAFD_GPU_GRAPH_RESERVE", value); }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{mode} failed: {}", String::from_utf8_lossy(&out.stderr));
        let output = String::from_utf8(out.stdout).unwrap();
        let layouts = output.lines().filter_map(|line| line.strip_prefix("LAYOUT_")
            .and_then(|line| line.split_once('='))).map(|(mode, layout)| (mode.to_owned(), layout.to_owned()))
            .collect::<std::collections::BTreeMap<_, _>>();
        layouts
    };
    let mut unoverridden = run("on_off", None);
    let on_layout = unoverridden.remove("on").expect("child on layout");
    let off_layout = unoverridden.remove("off").expect("child off layout");
    let zero_reserve_layout = run("zero_reserve", Some("0")).remove("zero_reserve").expect("child zero-reserve layout");
    assert_ne!(on_layout, off_layout);
    assert_eq!(off_layout, zero_reserve_layout, "Hy4-flash decode_graphs=off must match GPU_GRAPH_RESERVE=0 plan");
}

fn check_hy4_flash_bf16_and_fp8_plans_reserve_nothing_for_integer_record_programs(
    root: &std::path::Path,
    input: &PlanInput,
) {
    use crate::{families::hy4_flash::records::tests::integer_programs, families::hy4_records::exported_manifest};
    use cuteafd_core::MlaKvLayout;
    // Every integer program of both layer kinds, each claiming more scratch than any card has.
    let mut integer = exported_manifest(&integer_programs());
    let entries = integer["programs"].as_array_mut().unwrap();
    assert_eq!(entries.len(), 48);
    for entry in entries {
        entry["family"] = entry["name"].as_str().unwrap().split('_').next().unwrap().into();
        entry["scratch_bytes_at_capacity"] = serde_json::json!({"scratch": 1u64 << 40});
    }
    let int_path = root.join("share/PROGRAMS-float-int.json");
    let empty_path = root.join("share/PROGRAMS-float-empty.json");
    std::fs::write(&int_path, integer.to_string()).unwrap();
    std::fs::write(&empty_path, serde_json::json!({"programs": []}).to_string()).unwrap();
    let plan = |gpus: usize, record: MlaKvLayout, path: &std::path::Path| {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = gpus;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(path.to_path_buf());
        layout.hy4_flash_kv = crate::families::hy4_flash::records::KvFormats { dsa: record, swa: record };
        let opts = PlanOptions { coordinator_budget_bytes: host.gpu_bytes, placement: ExpertPlacement::Local,
            vision: cuteafd_loader_plan::plan::MediaMode::Off, layout: Some(layout), ..Default::default() };
        let report = input.plan(&opts).unwrap();
        assert!(report.placement_supported, "{gpus} GPUs {record:?}: {:?}", report.hints);
        serde_json::to_string(&report.memory_layout.unwrap()).unwrap()
    };
    for (gpus, record) in [(1, MlaKvLayout::Bf16), (2, MlaKvLayout::Fp8)] {
        assert_eq!(plan(gpus, record, &int_path), plan(gpus, record, &empty_path),
            "{gpus} GPUs {record:?}");
    }
}

fn check_hy4_flash_pre_weight_sample_admits_forecast_plan(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
    manifest: &std::path::Path,
) -> anyhow::Result<()> {
    use crate::{families::hy4_flash::admission, families::hy4_flash::admission::Coordinator, families::hy4_flash::admission::FactsRequest};
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_loader_placement::{placement::sampled_baseline::testing::assert_charged_once, placement::sampled_baseline::testing::sampled};
    use cuteafd_core::MlaKvLayout;

    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    for (gpus, attention) in [(1usize, AttentionPlacement::Heads), (2, AttentionPlacement::Context)] {
        let planned = admission::gather(&FactsRequest {
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            checkpoint, experts: crate::families::hy4_flash::admission::Experts::Exl3(catalog), cfg: &model.cfg, model_core: &model.core,
            kv_format: MlaKvLayout::Fp8, swa_format: MlaKvLayout::Fp8, manifest_path: Some(manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; gpus] },
            attention, spark_ranks: 4, spark_bytes: vec![120 << 30; 4], prefill, dfly2: false, tp2_dflash: false,
            decode_rows: hy4_place::DECODE_ROWS, context_tokens: 0, pool_tokens: None, target_pool_tokens: None,
            sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64,
            prefix_mark_budget: 2u64 << 30, prefix_slots: None, prefix_min_tokens: None, replies, decode_graphs: true, decode_graph_buckets: Default::default(), expert_usage: false,
            resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1,
            media_cache_bytes: None, kv_tier: Default::default(),
        })?;
        let request = hy4_place::request(planned.context, None, cuteafd_loader_placement::placement::Onboard::Auto, prefill,
            Operation::Serving, planned.resident_weight_limit, replies);
        let (budgets, samples) = sampled(&planned.budgets);
        assert_eq!(samples.len(), gpus);
        let live = hy4_place::Hy4Inputs { budgets, ..planned.clone() };
        let forecast = planned.admit(request.clone())?;
        let measured = live.admit(request)?;
        assert_charged_once(&forecast.solved, &measured.solved, &samples);
        assert_eq!(measured.onboard, forecast.onboard);
        for gpu in 0..gpus as u8 {
            assert!(cuteafd_loader_placement::placement::planner::assert_pooled_small_rounding(&forecast.solved,
                cuteafd_loader_placement::placement::planner::Location::coordinator(gpu)) > 0);
        }
        cuteafd_loader_placement::placement::sampled_baseline::testing::assert_ledger_gains_owner(&forecast.placement.items, &measured.placement.items, &samples);
    }
    Ok(())
}

/// BMS pages (#421, #483): a 1- or 2-GPU (ContextSplit) plan stores i4m DSA pages only with their exported programs,
/// and charges each GPU the open-page staging as one named owner beside its writer and seal
/// operands; the i4 plan of the same launch charges none of them.
fn check_hy4_flash_bms_plans_charge_open_page_staging(
    root: &std::path::Path,
    input: &PlanInput,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
) {
    use crate::{families::hy4_flash::records::record_programs, families::hy4_flash::records::KvFormats};
    use crate::{families::hy4_records::exported_manifest, families::hy4_records::RecordScope};
    use cuteafd_core::MlaKvLayout::*;
    let dsa = model.cfg.sparse_layers().len();
    let mut seq = 0usize;
    for gpus in [1, 2] {
        let scope = RecordScope { gpus, context_split: gpus == 2, draft_tp: Some(gpus) };
        let mut plan = |formats: KvFormats, programs: &serde_json::Value| {
            seq += 1;
            let path = root.join(format!("share/PROGRAMS-bms-plan-{seq}.json"));
            std::fs::write(&path, programs.to_string()).unwrap();
            let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
            host.gpu_count = gpus;
            let mut layout = host.layout();
            layout.workspace_manifest = Some(path);
            layout.hy4_flash_kv = formats;
            input.plan(&PlanOptions { coordinator_budget_bytes: host.gpu_bytes, placement: ExpertPlacement::Local,
                vision: cuteafd_loader_plan::plan::MediaMode::Off, layout: Some(layout), ..Default::default() }).unwrap()
        };
        for (plain, bms, ring) in [(I4, I4m, I8), (I4RopeI8, I4mRopeI8, I8RopeI8)] {
            let formats = KvFormats { dsa: bms, swa: ring };
            let programs = record_programs(formats, scope);
            // Today's builds export the i4 programs only: the BMS launch is refused.
            let today = exported_manifest(&record_programs(KvFormats { dsa: plain, swa: ring }, scope));
            let refused = plan(formats, &today);
            let hints = format!("{:?}", refused.hints);
            assert!(!refused.placement_supported && hints.contains("BMS kernels"), "{gpus} GPUs {bms:?}: {hints}");
            let report = plan(formats, &exported_manifest(&programs));
            assert!(report.placement_supported && report.fits, "{gpus} GPUs {bms:?}: {:?}", report.hints);
            let base = plan(KvFormats { dsa: plain, swa: ring }, &exported_manifest(&record_programs(
                KvFormats { dsa: plain, swa: ring }, scope)));
            for (device, plain_device) in report.memory_layout.as_ref().unwrap().devices.iter()
                .zip(&base.memory_layout.as_ref().unwrap().devices)
                .filter(|(device, _)| device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx) {
                let staged = device.items.iter().filter(|item| item.group == cuteafd_core::KV_BMS_STAGING_OWNER)
                    .map(|item| item.bytes).collect::<Vec<_>>();
                // Every request slot stages a 64-row page of every DSA layer.
                assert_eq!(staged.len(), 1, "{gpus} GPUs {bms:?}: {:?}", device.items);
                assert!(staged[0] > 0 && staged[0] % (64 * 512 * 2 * dsa as u64) == 0, "{gpus} GPUs {bms:?}");
                assert!(device.items.iter().any(|item| item.group == "BMS writer latent, RoPE and staging slots"));
                assert!(plain_device.items.iter().all(|item| item.group != cuteafd_core::KV_BMS_STAGING_OWNER
                    && item.group != "BMS writer latent, RoPE and staging slots"));
            }
        }
    }

    // Public admission on two GPUs (#483): BMS pages run ContextSplit only, so `context` admits
    // them with each GPU's pool and gathered-prefill seal lists and both pinned uploads, and
    // `layers` refuses them; the i4 records keep `layers`.
    use crate::{families::hy4_flash::admission, families::hy4_flash::admission::Coordinator, families::hy4_flash::admission::FactsRequest};
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape};
    let manifest = root.join("share/PROGRAMS-bms-gather.json");
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let gather = |kv_format, swa_format, attention| admission::gather(&FactsRequest {
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        checkpoint, experts: crate::families::hy4_flash::admission::Experts::Exl3(catalog), cfg: &model.cfg, model_core: &model.core,
        kv_format, swa_format, dfly2: false, tp2_dflash: false, manifest_path: Some(&manifest),
        coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; 2] }, attention,
        spark_ranks: 4, spark_bytes: vec![120 << 30; 4], prefill,
        decode_rows: hy4_place::DECODE_ROWS, context_tokens: 0, pool_tokens: None, target_pool_tokens: None,
        sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64,
        prefix_mark_budget: 2 << 30, prefix_slots: None, prefix_min_tokens: None, replies, decode_graphs: true, decode_graph_buckets: Default::default(), expert_usage: false,
        resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
        kv_tier: Default::default(),
    });
    let scope = RecordScope { gpus: 2, context_split: true, draft_tp: None };
    let layers = RecordScope { gpus: 1, context_split: false, draft_tp: None };
    for (plain, bms, ring) in [(I4, I4m, I8), (I4RopeI8, I4mRopeI8, I8RopeI8)] {
        let formats = KvFormats { dsa: bms, swa: ring };
        // A two-device Layers target runs the full-width programs on each owner.
        let target = KvFormats { dsa: plain, swa: ring };
        let split_only = record_programs(target, RecordScope { gpus: 2, ..layers });
        std::fs::write(&manifest, exported_manifest(&split_only).to_string()).unwrap();
        let missing = gather(plain, ring, AttentionPlacement::Layers).unwrap_err().what;
        assert!(missing.contains("missing") && missing.contains("hy4f_"), "{missing}");
        std::fs::write(&manifest, exported_manifest(&record_programs(target, layers)).to_string()).unwrap();
        gather(plain, ring, AttentionPlacement::Layers).unwrap();

        let programs = record_programs(formats, scope);
        std::fs::write(&manifest, exported_manifest(&programs).to_string()).unwrap();
        let refused = gather(bms, ring, AttentionPlacement::Layers).unwrap_err().what;
        assert!(refused.contains("runs ContextSplit only, not ATTENTION_PLACEMENT=layers"), "{bms:?}: {refused}");
        let inputs = gather(bms, ring, AttentionPlacement::Context).unwrap();
        let request = hy4_place::request(inputs.context, None, cuteafd_loader_placement::placement::Onboard::Auto, prefill,
            Operation::Serving, inputs.resident_weight_limit, replies);
        let admitted = inputs.admit(request).unwrap();
        // 16 request slots and the 2048 / 64 pages a launch seals from its own rows, 16 B an
        // entry: each GPU's pool list and gathered-prefill staging list, and four pinned uploads.
        let list = (16 + 32) * 16;
        for gpu in 0..2u8 {
            let lists = admitted.solved.items(Location::coordinator(gpu)).unwrap().iter()
                .filter(|item| item.group == cuteafd_core::KV_BMS_SEAL_LIST_OWNER).map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(lists, [2 * list], "gpu{gpu} {bms:?}");
        }
        let pinned = admitted.solved.items(Location::PINNED).unwrap();
        assert_eq!(pinned.iter().filter(|item| item.group == "BMS seal list upload").map(|item| item.bytes).sum::<u64>(),
            4 * list, "{bms:?}");
    }
}

fn check_hy4_flash_planner_wide_decode_128_refuses_narrow_manifest(
    root: &std::path::Path,
    input: &PlanInput,
) -> anyhow::Result<()> {
    use crate::{families::hy4_flash::records::record_programs_for_rows, families::hy4_flash::records::KvFormats};
    use crate::{families::hy4_records::exported_manifest, families::hy4_records::wide_hy4_flash_manifest, families::hy4_records::RecordScope};
    use cuteafd_core::MlaKvLayout;

    let mut seq = 0usize;
    for (gpus, formats) in [
        (1usize, KvFormats { dsa: MlaKvLayout::Bf16, swa: MlaKvLayout::Bf16 }),
        (1, KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 }),
        (2, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
        (2, KvFormats { dsa: MlaKvLayout::I4, swa: MlaKvLayout::I8 }),
    ] {
        let context_split = gpus == 2;
        let scope = RecordScope { gpus, context_split, draft_tp: None };
        seq += 1;
        let narrow_path = root.join(format!("share/PROGRAMS-narrow-{seq}.json"));
        let narrow_json = exported_manifest(&record_programs_for_rows(formats, scope, 64));
        std::fs::write(&narrow_path, narrow_json.to_string())?;

        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = gpus;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(narrow_path);
        layout.hy4_flash_kv = formats;

        // Narrow (m64-only) manifest accepted at decode_rows=64, refused at decode_rows=128
        // across BF16, FP8, and integer KV (never skipping float formats!).
        let r64 = input.plan(&PlanOptions {
            coordinator_budget_bytes: host.gpu_bytes,
            placement: ExpertPlacement::Local,
            draft_ownership: Some(DraftOwnership::None),
            decode_rows: Some(64),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout.clone()),
            ..Default::default()
        })?;
        assert!(r64.placement_supported && r64.fits, "gpus={gpus} {formats:?} m64: {:?}", r64.hints);

        let r128_narrow = input.plan(&PlanOptions {
            coordinator_budget_bytes: host.gpu_bytes,
            placement: ExpertPlacement::Local,
            draft_ownership: Some(DraftOwnership::None),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout.clone()),
            ..Default::default()
        })?;
        let hints = format!("{:?}", r128_narrow.hints);
        let expected_hint = if formats.has_int() {
            format!("{}_mla_swa_decode_{}_m128", if gpus == 1 { "hy4f" } else { "hy4f2" }, formats.swa.program_tag())
        } else {
            "manifest check refused".to_string()
        };
        assert!(
            !r128_narrow.placement_supported && hints.contains(&expected_hint),
            "gpus={gpus} {formats:?} must refuse narrow manifest at decode_rows=128 ({expected_hint}): {hints}"
        );

        // Complete wide (m128) manifest admitted at decode_rows=128.
        let wide_path = root.join(format!("share/PROGRAMS-wide-{seq}.json"));
        let wide_json = wide_hy4_flash_manifest(formats, scope, &[]);
        std::fs::write(&wide_path, wide_json.to_string())?;
        layout.workspace_manifest = Some(wide_path);
        let r128_wide = input.plan(&PlanOptions {
            coordinator_budget_bytes: host.gpu_bytes,
            placement: ExpertPlacement::Local,
            draft_ownership: Some(DraftOwnership::None),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout.clone()),
            ..Default::default()
        })?;
        assert!(r128_wide.placement_supported && r128_wide.fits, "gpus={gpus} {formats:?} wide m128: {:?}", r128_wide.hints);

        // Dropping the SWA decode m128 symbol specifically must refuse BF16, FP8, and integer KV alike.
        let prefix = if gpus == 1 { "hy4f" } else { "hy4f2" };
        let swa_sym = format!("{prefix}_mla_swa_decode_{}_m128", formats.swa.program_tag());
        let mut without_swa = wide_json.clone();
        without_swa["programs"]
            .as_array_mut()
            .unwrap()
            .retain(|e| e["name"].as_str() != Some(swa_sym.as_str()));
        let no_swa_path = root.join(format!("share/PROGRAMS-noswa-{seq}.json"));
        std::fs::write(&no_swa_path, without_swa.to_string())?;
        layout.workspace_manifest = Some(no_swa_path);
        let r128_no_swa = input.plan(&PlanOptions {
            coordinator_budget_bytes: host.gpu_bytes,
            placement: ExpertPlacement::Local,
            draft_ownership: Some(DraftOwnership::None),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        })?;
        let no_swa_hints = format!("{:?}", r128_no_swa.hints);
        assert!(
            !r128_no_swa.placement_supported && no_swa_hints.contains(&swa_sym),
            "gpus={gpus} {formats:?} missing {swa_sym} must fail closed: {no_swa_hints}"
        );
    }

    // Offline no-manifest estimation still works when no installed manifest is supplied.
    if !std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json").is_file() {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 1;
        let mut offline_layout = host.layout();
        offline_layout.workspace_manifest = None;
        offline_layout.hy4_flash_kv = KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 };
        let offline = input.plan(&PlanOptions {
            coordinator_budget_bytes: host.gpu_bytes,
            placement: ExpertPlacement::from_spark_ranks(4),
            draft_ownership: Some(DraftOwnership::None),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(offline_layout),
            ..Default::default()
        })?;
        assert!(offline.placement_supported && offline.fits, "offline no-manifest m128: {:?}", offline.hints);
    }
    Ok(())
}

#[test]
fn hy4_flash_planner_engram_placement_and_warm_matrix() -> anyhow::Result<()> {
    use crate::families::hy4_flash::engram::{Hy4EngramShape, HY4_ENGRAM_DECODE_LANES};
    use cuteafd_core::memory_layout::DeviceKind;
    use cuteafd_core::remote_arena::{
        EngramPlacementMode, OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION,
        ResolvedEngramPlacement,
    };
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};
    use cuteafd_loader_plan::plan::render;

    let (dir, manifest) = concurrency_matrix_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;

    let plan_opts = |rtx: usize,
                     sparks: usize,
                     onboard: Option<usize>,
                     engram_placement: EngramPlacementMode,
                     engram_warm: bool,
                     spark_bytes: u64,
                     host_available_gib: u64| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![96u64 << 30; rtx];
        layout.host_memory = Some((512u64 << 30, host_available_gib << 30));
        layout.workspace_manifest = Some(manifest.clone());
        layout.hy4_flash_kv = crate::families::hy4_flash::records::KvFormats {
            dsa: cuteafd_core::MlaKvLayout::Fp8,
            swa: cuteafd_core::MlaKvLayout::Fp8,
        };
        layout.spark_bytes = spark_bytes;
        layout.onboard = onboard.map(OnboardSetting::Layers);
        layout.engram_placement = engram_placement;
        layout.engram_warm = engram_warm;
        PlanOptions {
            coordinator_budget_bytes: 96u64 << 30,
            placement: ExpertPlacement::from_spark_ranks(sparks),
            draft_ownership: Some(DraftOwnership::None),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        }
    };

    // 1. Auto + 0 Sparks -> Local, zero scratch, no [UNQUALIFIED_WORK].
    let r0 = input.plan(&plan_opts(2, 0, None, EngramPlacementMode::Auto, false, 128 << 30, 400))?;
    assert!(r0.fits && r0.native_serving_admitted, "{:?}", r0.hints);
    let ep0 = r0.engram_placement.as_ref().expect("engram_placement");
    assert_eq!(ep0.resolved, ResolvedEngramPlacement::Local);
    assert!(ep0.reason.contains("no Spark"), "{}", ep0.reason);
    assert!(r0.unqualified_work_warnings.iter().all(|w| w.area != "engram_placement"));
    let host0 = r0.host_ledger.as_ref().expect("host ledger");
    assert!(host0.items.iter().all(|i| i.group != "remote-arena/engram-scratch"));

    // 2. Auto + 2 Sparks on 2xRTX (table-only: all 41 routed layers fit on 2xRTX via auto OR
    //    explicit onboard=41) -> Spark RemoteArena on table-only Sparks!
    for onboard in [None, Some(41)] {
        let rt = input.plan(&plan_opts(2, 2, onboard, EngramPlacementMode::Auto, false, 128 << 30, 400))?;
        assert!(rt.fits && rt.native_serving_admitted, "onboard={onboard:?}: {:?}", rt.hints);
        assert_eq!(rt.onboard_layers, Some(41), "onboard={onboard:?} must onboard all 41 routed layers");
        let ept = rt.engram_placement.as_ref().expect("engram_placement");
        assert_eq!(ept.resolved, ResolvedEngramPlacement::Spark);
        assert!(rt.spark_remote_arena_plan.as_ref().is_some_and(|p| p.engram_granted()));
        assert_eq!(rt.spark_leftover_bytes.as_ref().map(Vec::len), Some(2));
        assert!(
            rt.unqualified_work_warnings
                .iter()
                .any(|w| w.area == "engram_placement" && w.family == "hy4_flash"),
            "expected [UNQUALIFIED_WORK] warning for hy4_flash auto->spark"
        );
        let mem = rt.memory_layout.as_ref().expect("memory layout");
        let sparks: Vec<_> = mem.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
        assert_eq!(sparks.len(), 2);
        for dev in &sparks {
            assert!(dev.worker_budget_bytes > 0);
            assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
            assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_ENGRAM && i.bytes > 0));
            assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0));
        }

        // DeploymentSpec reports table-only SparkRankRoles { experts: false, engram: true }.
        let dep_opts = DeploymentOptions {
            rtx_gpus: 2,
            peers: vec!["10.0.0.1:19441".into(), "10.0.0.2:19441".into()],
            ..Default::default()
        };
        let dep = DeploymentSpec::from_report(&rt, &dep_opts)?;
        assert_eq!(dep.spark_ranks, 2);
        assert_eq!(dep.spark_expert_world, 0);
        assert!(dep.peers.is_empty(), "table-only Sparks must leave routed-expert --peers empty");
        assert_eq!(dep.spark_roles.len(), 2);
        assert!(dep.spark_roles.iter().all(|r| !r.experts && r.engram && r.layers.is_empty()));

        // Exact 4-layer THP RowCache + 4-layer RegisteredScratchPool host charges (`other_bytes == 0`).
        let host = rt.host_ledger.as_ref().expect("host ledger");
        assert!(host.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
        let shape = Hy4EngramShape::new(
            rt.prefill_unit_rows.unwrap() as usize,
            rt.prefill_waves.unwrap() as usize,
            rt.decode_rows as usize,
            4,
            crate::families::hy4_flash::EngramRows::Fp8,
        )?;
        let cache_bytes: u64 = host
            .items
            .iter()
            .filter(|i| i.group == "hy4_flash/engram-row-cache")
            .map(|i| i.bytes)
            .sum();
        let scratch_bytes: u64 = host
            .items
            .iter()
            .filter(|i| i.group == "remote-arena/engram-scratch")
            .map(|i| i.bytes)
            .sum();
        assert_eq!(cache_bytes, shape.cache_bytes_thp() as u64);
        assert_eq!(scratch_bytes, shape.spark_scratch_total_bytes(HY4_ENGRAM_DECODE_LANES)? as u64);
        assert!(scratch_bytes > 0);
        let rendered = render(&rt);
        assert!(
            rendered.contains("engram     spark (pending live commit) (requested auto;"),
            "{rendered}"
        );
        assert!(rendered.contains("remote-arena/engram-scratch"), "{rendered}");
    }

    // 3. Auto + 4 Sparks hybrid (1xRTX, onboard=0) -> Spark with BOTH experts AND engram roles!
    let rh = input.plan(&plan_opts(1, 4, Some(0), EngramPlacementMode::Auto, false, 128 << 30, 400))?;
    assert!(rh.fits && rh.native_serving_admitted, "{:?}", rh.hints);
    assert_eq!(rh.onboard_layers, Some(0));
    assert_eq!(rh.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Spark);
    let dep_h_opts = DeploymentOptions {
        rtx_gpus: 1,
        peers: (1..=4).map(|i| format!("10.0.0.{i}:19441")).collect(),
        ..Default::default()
    };
    let dep_h = DeploymentSpec::from_report(&rh, &dep_h_opts)?;
    assert_eq!(dep_h.spark_ranks, 4);
    assert_eq!(dep_h.spark_expert_world, 4);
    assert_eq!(dep_h.peers.len(), 4);
    assert_eq!(dep_h.spark_roles.len(), 4);
    assert!(dep_h.spark_roles.iter().all(|r| r.experts && r.engram && !r.layers.is_empty()));

    // 4. Auto + ENGRAM_WARM=on -> Local with explicit reason, zero scratch, non-THP RowCache.
    let rw = input.plan(&plan_opts(2, 2, Some(41), EngramPlacementMode::Auto, true, 128 << 30, 400))?;
    assert!(rw.fits && rw.native_serving_admitted, "{:?}", rw.hints);
    let epw = rw.engram_placement.as_ref().expect("engram_placement");
    assert_eq!(epw.resolved, ResolvedEngramPlacement::Local);
    assert!(epw.reason.contains("ENGRAM_WARM=on"), "{}", epw.reason);
    assert!(rw.host_ledger.as_ref().unwrap().items.iter().all(|i| i.group != "remote-arena/engram-scratch"));

    // 5. Explicit Local keeps zero remote-arena/engram items on Sparks and zero scratch.
    let rl = input.plan(&plan_opts(1, 4, Some(0), EngramPlacementMode::Local, false, 128 << 30, 400))?;
    assert!(rl.fits && rl.native_serving_admitted, "{:?}", rl.hints);
    assert_eq!(rl.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Local);
    let spark0 = rl
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
        .unwrap();
    assert!(spark0.items.iter().all(|i| i.group != OWNER_REMOTE_ARENA_ENGRAM));
    assert!(rl.host_ledger.as_ref().unwrap().items.iter().all(|i| i.group != "remote-arena/engram-scratch"));

    // 6. Explicit Spark refusals: 0 Sparks, spark + warm, insufficient Spark headroom.
    let r_no_spark = input.plan(&plan_opts(2, 0, None, EngramPlacementMode::Spark, false, 128 << 30, 400))?;
    assert!(!r_no_spark.fits && r_no_spark.hints.iter().any(|h| h.what.contains("at least one Spark rank")));

    let r_warm = input.plan(&plan_opts(2, 2, Some(41), EngramPlacementMode::Spark, true, 128 << 30, 400))?;
    assert!(!r_warm.fits && r_warm.hints.iter().any(|h| h.what.contains("ENGRAM_WARM=on")));

    // 1 GiB Spark cannot fit Spark reserve + process baseline + 2 MiB THP Engram arena -> fail closed!
    let r_tight = input.plan(&plan_opts(2, 1, Some(41), EngramPlacementMode::Spark, false, 1 << 30, 400))?;
    assert!(
        !r_tight.fits && r_tight.hints.iter().any(|h| h.what.contains("ENGRAM_PLACEMENT=spark refused")),
        "{:?}",
        r_tight.hints
    );
    Ok(())
}

/// `#1572` Hy4.1-flash (`hy4_flash`) FITQ 2.0 expert paging (`EXPERT_SWAP_BOUNDARY=off|static|on`):
/// - Default `off` identity (zero behavior change, zero `[UNQUALIFIED_WORK]` warnings).
/// - `static` and `on` plan + direct admission across Spark worlds `[1, 2, 4]`, `P == 0` vs `P > 0`,
///   exact `other_bytes == 0` owner accounting (including latent `routed_expert_hidden = 1536` split
///   sizing and 512-expert 8-word bitsets), and `[UNQUALIFIED_WORK]` emission citing `#1573`.
/// - Spark Remote Engram (`ENGRAM_PLACEMENT=spark`) interaction with `on` (`expert_export` and
///   `expert_export_reg` deducted from leftover and preserved alongside Engram items, plus
///   `re_admit_with_spark_engram` preservation of `partial_expert_cache`).
/// - Tight Spark VRAM fallback (`PartialCacheFallback::SparkCapacityShortfall`) and `Onboard::Auto`
///   `P_min` stepping.
/// - Fail-closed refusals on EXL3 / non-FITQ2 checkpoints, TP2, 0 Sparks, 3 Sparks,
///   `RTX_EXPERT_LAYERS=all`, `on` + DFly2 (`static` + DFly2 allowed).
#[test]
fn hy4_flash_expert_swap_boundary_plan_admission_and_fail_closed_matrix() -> anyhow::Result<()> {
    use crate::families::hy4_flash::{
        admission::{self, Coordinator, ExpertSwapOptions, Experts, FactsRequest},
        fitq2::{
            dense::DenseRows,
            fixture,
            launch::{Launch, LaunchRequest},
            Catalog,
        },
        records::KvFormats,
    };
    use crate::placement::families::hy4_flash::{self as hy4_place, PartialCacheFallback};
    use cuteafd_core::{
        expert_cache::{
            ExpertSwapBoundary, OWNER_LANE_META, OWNER_LANE_META_STAGE, OWNER_PULL_AREA,
            OWNER_PULL_WORDS, OWNER_SPLIT_WORK,
        },
        memory_layout::DeviceKind,
        remote_arena::{
            EngramPlacementMode, OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_EXPERT_EXPORT,
            OWNER_REMOTE_ARENA_REGISTRATION,
        },
        MlaKvLayout, SparkReplyFormat,
    };
    use cuteafd_loader_placement::{
        plan::{fitq_decode, fitq_prefill},
        placement::{
            planner::{Location, Operation, PrefillShape},
            Onboard, OnboardSetting,
        },
        serving_capacity::decode_graph_buckets::BucketsMode,
    };
    use cuteafd_loader_plan::plan::MediaMode;
    use std::sync::Arc;

    let fitq_dir = tempfile::tempdir()?;
    let installed = fixture::install(fitq_dir.path(), |_| None);
    let fitq_input = PlanInput::open_view_with_families(&installed.view, crate::FAMILIES)?;

    let make_plan_opts = |rtx: usize,
                          sparks: usize,
                          boundary: ExpertSwapBoundary,
                          onboard: Option<OnboardSetting>,
                          dfly2: bool,
                          engram: EngramPlacementMode,
                          spark_bytes: u64,
                          pool_tokens: Option<u64>| {
        let mut layout = LayoutOptions::default();
        // Too small for every expert, so that `on` has layers to swap in.
        layout.rtx_bytes = vec![64u64 << 30; rtx];
        layout.host_memory = Some((512u64 << 30, 400u64 << 30));
        layout.workspace_manifest = Some(installed.programs.clone());
        layout.hy4_flash_kv = KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 };
        layout.spark_bytes = spark_bytes;
        layout.onboard = onboard;
        layout.hy4_dfly2 = dfly2;
        layout.engram_placement = engram;
        layout.expert_swap_boundary = boundary;
        layout.pool_tokens = pool_tokens;
        PlanOptions {
            coordinator_budget_bytes: 64u64 << 30,
            placement: ExpertPlacement::from_spark_ranks(sparks),
            draft_ownership: Some(if dfly2 { DraftOwnership::BundledDfly2 } else { DraftOwnership::None }),
            vision: MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        }
    };

    // 1) Default `off` identity: zero [UNQUALIFIED_WORK] expert_swap warnings and zero expert_cache owners.
    let default_off = fitq_input.plan(&make_plan_opts(
        1,
        2,
        ExpertSwapBoundary::Off,
        Some(OnboardSetting::Layers(0)),
        false,
        EngramPlacementMode::Local,
        120 << 30,
        Some(512 * 1024),
    ))?;
    assert!(default_off.fits && default_off.placement_supported, "{:?}", default_off.hints);
    assert!(default_off
        .unqualified_work_warnings
        .iter()
        .all(|w| w.area != "expert_swap_boundary"));
    let off_mem = default_off.memory_layout.as_ref().expect("off memory layout");
    assert!(off_mem.notes.iter().all(|n| !n.contains("EXPERT_SWAP_BOUNDARY=")));
    for dev in &off_mem.devices {
        assert!(dev.items.iter().all(|i| i.group != OWNER_LANE_META && i.group != OWNER_SPLIT_WORK && i.group != OWNER_PULL_AREA));
    }

    // 2) `static` and `on` plan across valid Spark worlds [1, 2, 4] with `other_bytes == 0`;
    //    `sparks == 2` (`#1573` qualified) emits ZERO `expert_swap_boundary` warning while
    //    unmeasured Spark counts (`1`, `4`) still emit `[UNQUALIFIED_WORK]` citing `#1573`.
    for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        for sparks in [1usize, 2, 4] {
            let report = fitq_input.plan(&make_plan_opts(
                1,
                sparks,
                mode,
                Some(OnboardSetting::Layers(0)),
                false,
                EngramPlacementMode::Local,
                120 << 30,
                Some(512 * 1024),
            ))?;
            assert!(
                report.fits && report.placement_supported && report.native_serving_admitted,
                "mode={mode} sparks={sparks}: {:?}",
                report.hints
            );
            let warn = report
                .unqualified_work_warnings
                .iter()
                .find(|w| w.area == "expert_swap_boundary");
            if sparks == 2 {
                assert!(
                    warn.is_none(),
                    "qualified 1xRTX+2xSpark (#1573) mode={mode} must emit ZERO expert_swap_boundary warning: {warn:?}"
                );
            } else {
                let warn = warn.with_context(|| {
                    format!("mode={mode} sparks={sparks} missing [UNQUALIFIED_WORK] warning")
                })?;
                assert_eq!(warn.family, "hy4_flash");
                assert!(warn.detail.contains("#1573"), "warning must cite #1573: {}", warn.detail);
            }
            let mem = report.memory_layout.as_ref().expect("memory layout");
            assert!(
                mem.notes.iter().any(|n| n.contains(&format!("EXPERT_SWAP_BOUNDARY={mode}"))),
                "mode={mode} sparks={sparks} missing active note: {:?}",
                mem.notes
            );
            let fitq2_report = report.fitq2.as_ref().expect("fitq2 report");
            assert!(fitq2_report.resident_accounting.as_ref().expect("resident_accounting").total_resident_bytes > 0);
            for dev in &mem.devices {
                assert!(
                    dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")),
                    "mode={mode} sparks={sparks} device {} has other_bytes != 0: {:?}",
                    dev.name(),
                    dev.items
                );
            }
            let host = report.host_ledger.as_ref().expect("host ledger");
            assert!(host.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));

            let rtx0 = mem.devices.iter().find(|d| d.kind == DeviceKind::Rtx && d.index == 0).unwrap();
            assert!(rtx0.items.iter().any(|i| i.group == OWNER_LANE_META && i.bytes > 0));
            assert!(rtx0.items.iter().any(|i| i.group == OWNER_SPLIT_WORK && i.bytes > 0));
            let has_pull_area = rtx0.items.iter().any(|i| i.group == OWNER_PULL_AREA && i.bytes > 0);
            assert_eq!(has_pull_area, mode.is_online(), "mode={mode} sparks={sparks} pull_area mismatch");

            let spark_devs: Vec<_> = mem.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
            assert_eq!(spark_devs.len(), sparks);
            for dev in &spark_devs {
                let has_export = dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT && i.bytes > 0);
                let has_reg = dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0);
                assert_eq!(has_export, mode.is_online(), "mode={mode} sparks={sparks} spark export mismatch");
                assert_eq!(has_reg, mode.is_online(), "mode={mode} sparks={sparks} spark reg mismatch");
            }
            assert_eq!(
                host.items.iter().any(|i| i.group == OWNER_LANE_META_STAGE && i.bytes > 0),
                mode.is_online()
            );
            assert_eq!(
                host.items.iter().any(|i| i.group == OWNER_PULL_WORDS && i.bytes > 0),
                mode.is_online()
            );
        }
    }

    // A card with room for every expert has nothing to swap in `on`, and plans no memory for it (#1775).
    let mut all = make_plan_opts(1, 2, ExpertSwapBoundary::On, Some(OnboardSetting::Layers(0)), false, EngramPlacementMode::Local,
        120 << 30, Some(512 * 1024));
    all.coordinator_budget_bytes = 96 << 30;
    all.layout.as_mut().unwrap().rtx_bytes = vec![96 << 30];
    let all = fitq_input.plan(&all)?;
    let mem = all.memory_layout.as_ref().unwrap();
    assert!(mem.notes.iter().any(|note| note.contains("for prefill: 2752 rows") && note.contains("41 layers of the cache are complete")), "{:?}", mem.notes);
    assert!(mem.devices.iter().flat_map(|dev| &dev.items).all(|i| i.group != OWNER_PULL_AREA && i.group != OWNER_REMOTE_ARENA_EXPERT_EXPORT));

    // 3) `on` + `ENGRAM_PLACEMENT=spark` on a FITQ 2.0 package with its own FP8 Engram tables
    //    preserves BOTH Spark expert_export_reg (Exact) AND Engram items.
    let own_engram_dir = tempfile::tempdir()?;
    let _ = fixture::package_with_source(own_engram_dir.path(), |_| None, false);
    let own_engram_view = fixture::with_own_tables(own_engram_dir.path());
    let own_engram_input = PlanInput::open_view_with_families(&own_engram_view, crate::FAMILIES)?;
    let on_engram = own_engram_input.plan(&make_plan_opts(
        1,
        2,
        ExpertSwapBoundary::On,
        Some(OnboardSetting::Layers(0)),
        false,
        EngramPlacementMode::Spark,
        120 << 30,
        Some(512 * 1024),
    ))?;
    assert!(on_engram.fits && on_engram.placement_supported, "{:?}", on_engram.hints);
    let spark0 = on_engram
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
        .unwrap();
    assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT && i.bytes > 0));
    assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_ENGRAM && i.bytes > 0));
    let reg_items: Vec<_> = spark0
        .items
        .iter()
        .filter(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0)
        .collect();
    assert_eq!(
        reg_items.len(),
        2,
        "Spark 0 must retain BOTH expert_export_reg (Exact) and Engram registration (Formula): {:?}",
        spark0.items
    );

    // 4) Option C3 (`#1520` Step 4, Decision #455): BOTH `static` and `on` admit DFly2 cleanly.
    for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let dfly = fitq_input.plan(&make_plan_opts(
            1,
            2,
            mode,
            Some(OnboardSetting::Layers(0)),
            true,
            EngramPlacementMode::Local,
            120 << 30,
            Some(512 * 1024),
        ))?;
        assert!(
            dfly.fits && dfly.placement_supported,
            "mode={mode} + DFly2 must fit cleanly: {:?}",
            dfly.hints
        );
        let warn = dfly
            .unqualified_work_warnings
            .iter()
            .find(|w| w.area == "expert_swap_boundary");
        if mode.is_online() {
            assert!(
                warn.is_some_and(|w| {
                    w.cell.contains("+dfly2")
                        && w.detail.contains("#1573")
                        && w.detail.contains("#1520")
                        && w.detail.contains("R_t")
                }),
                "on + DFly2 on 1xRTX+2xSpark must emit [UNQUALIFIED_WORK] citing #1520 fixed-snapshot R_t gate: {warn:?}"
            );
            let gpu0 = dfly
                .memory_layout
                .as_ref()
                .unwrap()
                .devices
                .iter()
                .find(|d| d.kind == DeviceKind::Rtx && d.index == 0)
                .unwrap();
            assert!(
                gpu0.items.iter().any(|i| i.group == OWNER_PULL_AREA && i.bytes > 0),
                "on + DFly2 must charge {OWNER_PULL_AREA} on GPU 0"
            );
        } else {
            assert!(
                warn.is_none(),
                "static + DFly2 on qualified 1xRTX+2xSpark (#1573) must emit ZERO warning: {warn:?}"
            );
        }
    }

    // 5) Fail-closed refusals: TP2, 0 Sparks, 3 Sparks, RTX_EXPERT_LAYERS=all / 41, and EXL3 checkpoint.
    for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let tp2 = fitq_input.plan(&make_plan_opts(
            2, 2, mode, None, false, EngramPlacementMode::Local, 120 << 30, None,
        ))?;
        assert!(!tp2.placement_supported && tp2.hints.iter().any(|h| h.what.contains("1 coordinator GPU")), "mode={mode} TP2: {:?}", tp2.hints);

        let no_sparks = fitq_input.plan(&make_plan_opts(
            1, 0, mode, None, false, EngramPlacementMode::Local, 120 << 30, None,
        ))?;
        assert!(
            !no_sparks.placement_supported
                && no_sparks.hints.iter().any(|h| {
                    h.what.contains("Sparks")
                        && h.how.contains("Use 1 to 8 Sparks with --rtx 1, or set EXPERT_SWAP_BOUNDARY=off.")
                }),
            "mode={mode} 0 sparks: {:?}",
            no_sparks.hints
        );

        // #1505: 3 Sparks (EP1xTP3 for I=1536) is valid on Hy4-flash FITQ 2.0 and emits
        // [UNQUALIFIED_WORK], while > 8 Sparks fails closed.
        let three_sparks = fitq_input.plan(&make_plan_opts(
            1, 3, mode, None, false, EngramPlacementMode::Local, 120 << 30, None,
        ))?;
        assert!(
            three_sparks.placement_supported
                && three_sparks
                    .unqualified_work_warnings
                    .iter()
                    .any(|w| w.area == "fitq2_spark_world" && w.family == "hy4_flash"),
            "mode={mode} 3 sparks must admit with fitq2_spark_world warning: hints={:?} warnings={:?}",
            three_sparks.hints,
            three_sparks.unqualified_work_warnings
        );
        let nine_sparks = fitq_input.plan(&make_plan_opts(
            1, 9, mode, None, false, EngramPlacementMode::Local, 120 << 30, None,
        ));
        assert!(
            nine_sparks.is_err() || !nine_sparks.as_ref().unwrap().placement_supported,
            "mode={mode} 9 sparks must fail closed"
        );

        for all_onboard in [OnboardSetting::All, OnboardSetting::Layers(41)] {
            let all = fitq_input.plan(&make_plan_opts(
                1, 2, mode, Some(all_onboard), false, EngramPlacementMode::Local, 120 << 30, None,
            ))?;
            assert!(!all.placement_supported, "mode={mode} {all_onboard:?} must fail closed: {:?}", all.hints);
        }
    }

    // EXL3 / non-FITQ2 checkpoint must fail closed cleanly for both `static` and `on`!
    let (exl3_dir, exl3_manifest) = concurrency_matrix_snapshot();
    let exl3_view = CheckpointView::select(exl3_dir.path(), CoreView::Original)?;
    let exl3_input = PlanInput::open_view_with_families(&exl3_view, crate::FAMILIES)?;
    for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![96u64 << 30];
        layout.host_memory = Some((512u64 << 30, 400u64 << 30));
        layout.workspace_manifest = Some(exl3_manifest.clone());
        layout.expert_swap_boundary = mode;
        let report = exl3_input.plan(&PlanOptions {
            coordinator_budget_bytes: 96u64 << 30,
            placement: ExpertPlacement::Sparks { ranks: 2 },
            draft_ownership: Some(DraftOwnership::None),
            vision: MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        })?;
        assert!(
            !report.placement_supported && report.hints.iter().any(|h| h.what.contains("FITQ 2.0")),
            "EXL3 checkpoint must fail closed for {mode}: {:?}",
            report.hints
        );
    }

    // 6) Direct `admission::admit_with_boundary` contract checks:
    //    - latent `routed_expert_hidden = 1536` sizing (`split_hot_shared_bytes == 64 * 1536 * 2`),
    //    - `P == 0` decode-sized workspace vs `P == 2` full prefill workspace,
    //    - `re_admit_with_spark_engram` preserves `partial_expert_cache`,
    //    - tight Spark VRAM fallback (`SparkCapacityShortfall`).
    let checkpoint = fitq_input.checkpoint();
    let model = Model::open(checkpoint)?;
    let catalog: Arc<Catalog> = model.fitq2.clone().expect("FITQ 2.0 catalog");
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let decode_rows = hy4_place::DECODE_ROWS;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let launch = Launch::open(checkpoint, catalog, &LaunchRequest {
        programs: &installed.programs,
        gpus: 1,
        attention: AttentionPlacement::Heads,
        sparks: 2,
        rows: DenseRows { prefill: 2048, decode: decode_rows as usize },
        prefill: fitq_prefill::Request::Auto,
        decode: fitq_decode::Request::default(),
        buckets: BucketsMode::Off,
        prefill_reply: SparkReplyFormat::Bf16,
    })?;

    let gather_inputs = |spark_bytes: u64, pool_tokens: Option<u64>| {
        admission::gather(&FactsRequest {
            checkpoint,
            experts: Experts::Fitq2(&launch),
            cfg: &model.cfg,
            model_core: &model.core,
            kv_format: MlaKvLayout::Fp8,
            swa_format: MlaKvLayout::Fp8,
            manifest_path: Some(&installed.programs),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30] },
            attention: AttentionPlacement::Heads,
            spark_ranks: 2,
            spark_bytes: vec![spark_bytes; 2],
            prefill,
            dfly2: false,
            tp2_dflash: false,
            decode_rows,
            context_tokens: 0,
            pool_tokens,
            target_pool_tokens: None,
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes: None,
            prefix_entries: 64,
            prefix_mark_budget: 2 << 30,
            prefix_slots: None,
            prefix_min_tokens: None,
            replies,
            decode_graphs: true,
            decode_graph_buckets: BucketsMode::Off,
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            expert_usage: false,
            resident_weight_limit: None,
            vision: MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            kv_tier: Default::default(),
        })
    };

    let base_inputs = gather_inputs(120 << 30, Some(512 * 1024))?;
    let req0 = hy4_place::request(base_inputs.context, Some(512 * 1024), Onboard::Layers(0), prefill, Operation::Serving, None, replies);
    let plain_off = base_inputs.admit(req0.clone())?;
    let (_, boundary_off) = admission::admit_with_boundary(
        Experts::Fitq2(&launch),
        base_inputs.clone(),
        Onboard::Layers(0),
        Some(512 * 1024),
        replies,
        &ExpertSwapOptions::default(),
    )?;
    assert_eq!(boundary_off.placement.pool_tokens, plain_off.placement.pool_tokens);
    assert_eq!(boundary_off.onboard, plain_off.onboard);
    assert!(boundary_off.partial_expert_cache.is_none());
    assert!(boundary_off.partial_cache_fallback.is_none());

    // `P == 0` -> decode-sized workspace (`64`), latent `split_hot_shared = 64 * 1536 * 2`, 512-expert 8-word bitsets.
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let (admitted_inputs, adm) = admission::admit_with_boundary(
            Experts::Fitq2(&launch),
            base_inputs.clone(),
            Onboard::Layers(0),
            Some(512 * 1024),
            replies,
            &ExpertSwapOptions { boundary, budget_bytes: Some(8 << 30), ranking: None, saved_use: None },
        )?;
        let cache = adm.partial_expert_cache.as_ref().expect("partial_expert_cache");
        assert_eq!(adm.onboard, 0);
        assert_eq!(cache.workspace_rows, decode_rows as usize);
        assert_eq!(cache.partial_layer_ids.len(), 41);
        assert_eq!(cache.rtx_layers.len(), 41);
        assert_eq!(cache.split.bitset_stride_bytes, 8 * 8, "512 experts -> 8 u64 words");
        assert_eq!(
            cache.split.split_hot_shared_bytes,
            (decode_rows as u64) * (model.cfg.routed_expert_hidden as u64) * 2,
            "split_hot_shared must size for routed_expert_hidden=1536, not hidden=3072"
        );
        assert_eq!(cache.online.is_some(), boundary.is_online());
        if boundary.is_online() {
            let gpu0_allocs = adm.solved.items(Location::coordinator(0))?;
            assert!(gpu0_allocs.iter().any(|i| i.group == OWNER_PULL_AREA && i.bytes > 0));
            // `re_admit_with_spark_engram` preserves `partial_expert_cache` and locks pool/onboard.
            let (eng_inputs, eng_adm) = admission::re_admit_with_spark_engram(&admitted_inputs, &adm, req0.clone())?;
            assert!(eng_inputs.engram_scratch_bytes > 0);
            assert!(eng_adm.partial_expert_cache.is_some());
            assert_eq!(eng_adm.onboard, adm.onboard);
            assert_eq!(eng_adm.placement.pool_tokens, adm.placement.pool_tokens);
        }
    }

    // The use a server saved fills the partial layers, in `static` and `on` (#1744).
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        use cuteafd_loader_placement::placement::saved_use::testing::{self, check_family};
        let dir = tempfile::tempdir()?;
        check_family(dir.path(), &launch.view, &base_inputs.routed, model.cfg.experts, |saved_use, ranking| {
            let swap = ExpertSwapOptions { boundary, budget_bytes: Some(8 << 30), ranking, saved_use };
            let (_, adm) = admission::admit_with_boundary(Experts::Fitq2(&launch), base_inputs.clone(), Onboard::Layers(0),
                Some(512 * 1024), replies, &swap).unwrap();
            testing::admitted(adm.partial_expert_cache.as_ref().unwrap())
        });
    }

    // `P == 2` -> full prefill workspace (`2048`), 2 whole-pinned + 39 partial layers.
    let (_, adm_p2) = admission::admit_with_boundary(
        Experts::Fitq2(&launch),
        base_inputs.clone(),
        Onboard::Layers(2),
        Some(512 * 1024),
        replies,
        &ExpertSwapOptions { boundary: ExpertSwapBoundary::On, budget_bytes: Some(8 << 30), ranking: None, saved_use: None },
    )?;
    let cache_p2 = adm_p2.partial_expert_cache.as_ref().expect("P=2 partial_expert_cache");
    assert_eq!(adm_p2.onboard, 2);
    assert_eq!(cache_p2.workspace_rows, 2048);
    assert_eq!(cache_p2.partial_layer_ids.len(), 39);
    assert_eq!(cache_p2.rtx_layers.len(), 41);
    assert!(cache_p2.online.is_some());

    // Tight Spark VRAM (just 1 KiB above plain 2-Spark peak, NOT enough for `on` expert_export) ->
    // falls back cleanly to `PartialCacheFallback::SparkCapacityShortfall` without failing `off` admission!
    let pass1_spark_need: u64 = plain_off
        .solved
        .phases
        .iter()
        .filter(|pb| pb.budget == "spark0")
        .map(|pb| pb.owned + pb.opaque)
        .max()
        .unwrap();
    let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
    let tight_spark_total = pass1_spark_need + spark_reserve + 1024;
    let tight_inputs = gather_inputs(tight_spark_total, Some(512 * 1024))?;
    let (_, tight_on) = admission::admit_with_boundary(
        Experts::Fitq2(&launch),
        tight_inputs,
        Onboard::Layers(0),
        Some(512 * 1024),
        replies,
        &ExpertSwapOptions { boundary: ExpertSwapBoundary::On, budget_bytes: Some(8 << 30), ranking: None, saved_use: None },
    )?;
    assert!(
        tight_on.partial_expert_cache.is_none(),
        "tight Spark VRAM ({tight_spark_total}) should not fit online export"
    );
    assert!(
        matches!(
            tight_on.partial_cache_fallback,
            Some(PartialCacheFallback::SparkCapacityShortfall { .. })
        ),
        "tight Spark VRAM must fall back with SparkCapacityShortfall, got: {:?}",
        tight_on.partial_cache_fallback
    );

    // Tight `rtx0` VRAM right above dry-run peak + minimum 1-expert fill (so attempt 0 stages >= 1
    // expert, Pass-2 unified arena + granule/page-table overhead triggers a real `rtx0` capacity
    // refusal, shrinking `cache_budget` makes attempt 1 stage 0 experts): must fall back cleanly to
    // `pass1` while preserving the Pass-2 capacity refusal detail instead of failing startup!
    let dry_inputs = {
        let mut dry = base_inputs.clone();
        let cap_rows = prefill.rows.max(u64::from(decode_rows)) as usize;
        let link_shape = PrefillShape { rows: cap_rows as u64, waves: prefill.waves };
        let [ws_scratch, ws_output] = launch.bank.card_workspace_for_rows(decode_rows as usize)?;
        dry.links = hy4_place::spark_link_with_masks(0, 2, link_shape, replies, true)?;
        dry.partial_expert_cache = Some(hy4_place::PartialCacheContract {
            pinned_layers: 0,
            arena_layout: None,
            workspace_rows: decode_rows as usize,
            card_workspace: [ws_scratch as u64, ws_output as u64],
            card_scratch: launch.bank.card_scratch_for_rows(decode_rows as usize)?,
            split: cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing::compute(
                decode_rows as usize,
                model.cfg.routed_expert_hidden,
                model.cfg.topk,
                model.cfg.experts,
                base_inputs.routed.len(),
            )?,
            online: None,
        });
        dry
    };
    let dry_adm = dry_inputs.admit(req0.clone())?;
    let dry_rtx0_peak: u64 = dry_adm
        .solved
        .phases
        .iter()
        .filter(|pb| pb.budget == "rtx0")
        .map(|pb| pb.owned + pb.opaque)
        .max()
        .unwrap();
    let rtx0_avail_at_96g = dry_adm.solved.budgets[0].available()?;
    let rtx0_overhead_at_96g = (96u64 << 30) - rtx0_avail_at_96g;

    // Find the exact minimum cache_bytes where `plan_balanced_partial_fill` first stages >= 1 expert.
    let empty_pinned = std::collections::BTreeSet::new();
    let stages_any = |bytes: u64| -> anyhow::Result<bool> {
        let fill_budget = cuteafd_core::expert_cache::StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: bytes,
            per_layer_local_cap: cuteafd_core::expert_cache::V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let (_, staged, _) = launch.bank.plan_balanced_partial_fill(
            &launch.view,
            &launch.catalog,
            &empty_pinned,
            &fill_budget,
            None,
        )?;
        Ok(!staged.is_empty())
    };
    let (mut lo, mut hi) = (0u64, 64u64 << 20);
    assert!(stages_any(hi)?, "64 MiB must stage at least one expert");
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if stages_any(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let min_fill_bytes = hi;
    // Choose slack just barely above `min_fill_bytes / 0.995` so attempt 0's `cache_budget`
    // stages >= 1 expert, the real 2 MiB-aligned unified arena + SM120 page-table overhead refuses
    // on `rtx0`, and shrinking by 4% (`* 96 / 100`) drops below `min_fill_bytes` so attempt 1
    // stages zero experts (`EmptyFill`).
    let target_slack = min_fill_bytes.saturating_mul(1000) / 995 + 4096;
    assert!(
        target_slack.saturating_mul(995) / 1000 >= min_fill_bytes
            && (target_slack.saturating_mul(995) / 1000).saturating_mul(96) / 100 < min_fill_bytes,
        "target_slack={target_slack} min_fill_bytes={min_fill_bytes} must cross threshold in one 4% shrink"
    );
    let tight_rtx_total = dry_rtx0_peak + rtx0_overhead_at_96g + target_slack;
    let tight_rtx_inputs = admission::gather(&FactsRequest {
        checkpoint,
        experts: Experts::Fitq2(&launch),
        cfg: &model.cfg,
        model_core: &model.core,
        kv_format: MlaKvLayout::Fp8,
        swa_format: MlaKvLayout::Fp8,
        manifest_path: Some(&installed.programs),
        coordinator: Coordinator::Planned { rtx_bytes: vec![tight_rtx_total] },
        attention: AttentionPlacement::Heads,
        spark_ranks: 2,
        spark_bytes: vec![120 << 30; 2],
        prefill,
        dfly2: false,
        tp2_dflash: false,
        decode_rows,
        context_tokens: 0,
        pool_tokens: Some(512 * 1024),
        target_pool_tokens: None,
        sequences: 16,
        host: (512 << 30, 400 << 30),
        host_cache_bytes: None,
        prefix_entries: 64,
        prefix_mark_budget: 2 << 30,
        prefix_slots: None,
        prefix_min_tokens: None,
        replies,
        decode_graphs: true,
        decode_graph_buckets: BucketsMode::Off,
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        expert_usage: false,
        resident_weight_limit: None,
        vision: MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        kv_tier: Default::default(),
    })?;
    let (_, tight_rtx_fallback) = admission::admit_with_boundary(
        Experts::Fitq2(&launch),
        tight_rtx_inputs,
        Onboard::Layers(0),
        Some(512 * 1024),
        replies,
        &ExpertSwapOptions { boundary: ExpertSwapBoundary::Static, budget_bytes: None, ranking: None, saved_use: None },
    )?;
    assert!(
        tight_rtx_fallback.partial_expert_cache.is_none(),
        "pass-2 rtx0 capacity refusal shrinking to 0 experts must fall back to pass1"
    );
    assert_eq!(tight_rtx_fallback.placement.pool_tokens, plain_off.placement.pool_tokens);
    assert_eq!(tight_rtx_fallback.onboard, plain_off.onboard);
    match &tight_rtx_fallback.partial_cache_fallback {
        Some(PartialCacheFallback::CardVramShortfall { detail }) => {
            assert!(
                detail.contains("rtx0"),
                "fallback must preserve pass-2 rtx0 capacity refusal (not generic no-fill), got: {detail}"
            );
        }
        other => panic!("expected CardVramShortfall preserving pass-2 refusal, got: {other:?}"),
    }
    Ok(())
}

/// Without a layer pinned whole, the card has workspace for prefill only if the cache completes a layer (#1775). Otherwise it is
/// that for decode, and every layer leaves an expert to the Sparks, even where the last one would fit beside it.
#[test]
fn hy4_flash_complete_layers_bring_the_workspace_for_prefill() -> anyhow::Result<()> {
    use crate::families::hy4_flash::{admission::{self, Coordinator, Experts, ExpertSwapOptions, FactsRequest},
        fitq2::{dense::DenseRows, launch::{Launch, LaunchRequest}, Catalog}};
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_core::{expert_cache::ExpertSwapBoundary, spark_reply::{SparkReplyFormat, SparkReplyFormats}, MlaKvLayout};
    use cuteafd_loader_placement::{plan::{fitq_decode, fitq_prefill}, serving_capacity::decode_graph_buckets::BucketsMode};
    use cuteafd_loader_plan::plan::MediaMode;
    use cuteafd_loader_placement::placement::{expert_cache::{complete_layers, workspace_note, CacheWorkspace},
        planner::{serving::BlasHead, PrefillShape}, AttentionPlacement, Onboard};
    use std::{collections::BTreeSet, sync::Arc};

    let dir = tempfile::tempdir()?;
    let installed = crate::families::hy4_flash::fitq2::fixture::install(dir.path(), |_| None);
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let model = Model::open(&checkpoint)?;
    let catalog: Arc<Catalog> = model.fitq2.clone().expect("FITQ 2.0 catalog");
    let (experts, decode_rows) = (model.cfg.experts, hy4_place::DECODE_ROWS as usize);
    let (prefill, replies) = (PrefillShape { rows: 2048, waves: 3 }, SparkReplyFormats::default());
    let launch = Launch::open(&checkpoint, catalog, &LaunchRequest { programs: &installed.programs, gpus: 1, attention: AttentionPlacement::Heads,
        sparks: 2, rows: DenseRows { prefill: 2048, decode: decode_rows }, prefill: fitq_prefill::Request::Auto,
        decode: fitq_decode::Request::default(), buckets: BucketsMode::Off, prefill_reply: SparkReplyFormat::Bf16 })?;
    let gather = |card: u64| admission::gather(&FactsRequest { checkpoint: &checkpoint, experts: Experts::Fitq2(&launch), cfg: &model.cfg,
        model_core: &model.core, kv_format: MlaKvLayout::Fp8, swa_format: MlaKvLayout::Fp8, manifest_path: Some(&installed.programs),
        coordinator: Coordinator::Planned { rtx_bytes: vec![card] }, attention: AttentionPlacement::Heads, spark_ranks: 2,
        spark_bytes: vec![120 << 30; 2], prefill, dfly2: false, tp2_dflash: false, decode_rows: decode_rows as u32, context_tokens: 0,
        pool_tokens: Some(512 * 1024), target_pool_tokens: None, sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes: None,
        prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None, prefix_min_tokens: None, replies, decode_graphs: true,
        decode_graph_buckets: BucketsMode::Off, bf16_target_head: BlasHead::TensorLt, expert_usage: false, resident_weight_limit: None,
        vision: MediaMode::Off, vision_replicas: 1, media_cache_bytes: None, kv_tier: Default::default() });
    let admit = |pinned, boundary, card, budget_bytes| -> anyhow::Result<hy4_place::AdmittedHy4> {
        Ok(admission::admit_with_boundary(Experts::Fitq2(&launch), gather(card)?, Onboard::Layers(pinned), Some(512 * 1024), replies,
            &ExpertSwapOptions { boundary, budget_bytes, ranking: None, saved_use: None })?.1)
    };
    let workspace = |rows| anyhow::Ok(launch.bank.card_workspace_for_rows(rows)?.map(|bytes| bytes as u64));
    // What the card has free at its peak, and its budget without what stays free on any card.
    let free = |admitted: &hy4_place::AdmittedHy4| admitted.solved.phases.iter().filter(|phase| phase.budget == "rtx0")
        .map(|phase| phase.available - phase.owned - phase.opaque).min().unwrap();
    let routed = model.cfg.routed_layers();
    let card = 4096 << 30;

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        // Room for every expert: the card prefills every layer, with the programs of a pinned one.
        let all = admit(0, boundary, card, None)?;
        let cache = all.partial_expert_cache.as_ref().unwrap();
        assert_eq!(complete_layers(&cache.plan).collect::<Vec<_>>(), routed, "{boundary}");
        assert_eq!((CacheWorkspace::of(cache), cache.workspace_rows, cache.card_workspace), (CacheWorkspace::Prefill, 2048, workspace(2048)?));
        assert!(cache.online.is_none() && cache.rtx_layers.iter().all(|(_, plan)| !plan.is_partial_residency()), "{boundary}");
        assert!(workspace_note(cache).contains(&format!("for prefill: 2048 rows, {} bytes; 41 layers", cache.card_workspace.iter().sum::<u64>())));

        // Room for some layers and a part of the others.
        let full = cache.arena_layout.bytes() as u64;
        let expert = full / (routed.len() * experts) as u64;
        let some = admit(0, boundary, card, Some(full - routed.len() as u64 / 2 * expert))?;
        let partly = some.partial_expert_cache.as_ref().unwrap();
        let complete = complete_layers(&partly.plan).collect::<BTreeSet<_>>();
        assert!((1..routed.len()).contains(&complete.len()), "{boundary}: {complete:?}");
        assert_eq!((partly.workspace_rows, partly.card_workspace), (2048, cache.card_workspace), "{boundary}");
        for (layer, plan) in &partly.rtx_layers {
            assert_eq!(plan.is_partial_residency(), !complete.contains(layer), "{boundary}: layer {layer}");
        }
        assert_eq!(partly.online.as_ref().map(|online| online.expert_codes.keys().any(|layer| complete.contains(layer))),
            boundary.is_online().then_some(false));

        // A card whose workspace for prefill leaves room for all but the last expert of every layer, less half of what that
        // workspace takes more. The smaller one has room for some of those experts. The cache leaves 0.5% of the room free.
        let extra = cache.card_workspace.iter().sum::<u64>() - workspace(decode_rows)?.iter().sum::<u64>();
        let usable = all.solved.budgets[0].available()? - free(&all) - full + (full - routed.len() as u64 * expert) * 1000 / 995 - extra / 2;
        let (mut size, mut none) = (usable, None);
        // What a card keeps free grows with its size.
        for _ in 0..4 {
            let admitted = admit(0, boundary, size, None)?;
            size = size + usable - admitted.solved.budgets[0].available()?;
            none = Some(admitted);
        }
        let none = none.unwrap();
        assert!(none.partial_expert_cache.as_ref().unwrap().plan.layers.iter().all(|layer| layer.resident_count == experts - 1), "{boundary}");
        for admitted in [&none, &admit(0, boundary, card, Some(full / 2))?] {
            let cache = admitted.partial_expert_cache.as_ref().unwrap();
            assert_eq!(complete_layers(&cache.plan).count(), 0, "{boundary}");
            assert!(cache.plan.layers.iter().all(|layer| layer.resident_count < experts), "{boundary}");
            assert_eq!((CacheWorkspace::of(cache), cache.workspace_rows, cache.card_workspace), (CacheWorkspace::Decode, decode_rows, workspace(decode_rows)?));
            assert!(workspace_note(cache).contains("for decode: 64 rows"), "{}", workspace_note(cache));
        }

        // A pinned layer brings that workspace whatever the cache does.
        let pinned = admit(1, boundary, card, Some(full / 2))?;
        let cache = pinned.partial_expert_cache.as_ref().unwrap();
        assert_eq!((complete_layers(&cache.plan).count(), CacheWorkspace::of(cache), cache.workspace_rows), (0, CacheWorkspace::Prefill, 2048));
    }
    Ok(())
}

/// `#1521` PR 8: Hy4-flash KV-tiering admission, `dmabuf_kv`, full device mark retention,
/// KV-first Spark coexistence with Remote Engram, and fail-closed guards.
#[test]
fn hy4_flash_kv_tier_admission_spark_and_engram_coexistence_contracts() -> anyhow::Result<()> {
    use crate::families::hy4_flash::admission::{self, Coordinator, Experts, FactsRequest};
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_core::memory_layout::DeviceKind;
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_core::remote_arena::{
        EngramPlacementMode, OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV,
        OWNER_REMOTE_ARENA_REGISTRATION,
    };
    use cuteafd_core::MlaKvLayout;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    use cuteafd_loader_placement::placement::OnboardSetting;

    let (dir, manifest) = concurrency_matrix_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    let prefill = PrefillShape { rows: 2048, waves: 1 };
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

    let gather = |kv_tier: KvTierPlanMode,
                  gpus: usize,
                  attention: AttentionPlacement,
                  sparks: usize,
                  host_cache_bytes: Option<u64>,
                  prefix_entries: u64,
                  prefix_slots: Option<u64>| {
        admission::gather(&FactsRequest {
            checkpoint,
            experts: Experts::Exl3(catalog),
            cfg: &model.cfg,
            model_core: &model.core,
            kv_format: MlaKvLayout::Fp8,
            swa_format: MlaKvLayout::Fp8,
            dfly2: false,
            tp2_dflash: false,
            manifest_path: Some(&manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96u64 << 30; gpus] },
            attention,
            spark_ranks: sparks,
            spark_bytes: vec![120u64 << 30; sparks],
            prefill,
            decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0,
            pool_tokens: None,
            target_pool_tokens: None,
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes,
            prefix_entries,
            prefix_mark_budget: 2u64 << 30,
            prefix_slots,
            prefix_min_tokens: None,
            replies,
            decode_graphs: true,
            decode_graph_buckets: Default::default(),
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            expert_usage: false,
            resident_weight_limit: None,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            kv_tier,
        })
    };

    // 1. Default Off keeps dmabuf_kv=false and shrinks device marks to 2 HostStore staging slots.
    let off = gather(KvTierPlanMode::Off, 1, AttentionPlacement::Heads, 4, None, 64, None)?;
    assert!(!off.dmabuf_kv);
    assert_eq!(off.prefix_mark_slots, 2);

    // 2. HostDdr5 works with 0 Sparks, keeps dmabuf_kv=false, and retains full device mark slots (> 2).
    let ddr5 = gather(KvTierPlanMode::HostDdr5, 1, AttentionPlacement::Heads, 0, None, 64, None)?;
    assert!(!ddr5.dmabuf_kv);
    assert!(ddr5.prefix_mark_slots > 2, "expected full device marks, got {}", ddr5.prefix_mark_slots);
    assert!(ddr5.host_prefix.quota_bytes > 0);

    // 3. Spark & SparkDdr5 set dmabuf_kv=true, retain full device mark slots, and emit exact
    //    component counts across 1-GPU Uniform, 2-GPU ContextSplit (Parity), 2-GPU Heads, and 2-GPU Layers.
    let dsa_total = model.cfg.sparse_layers().len() as u32;
    for (gpus, attn, expected_groups) in [
        (1, AttentionPlacement::Heads, 2usize),   // gpu0: kv + idx
        (2, AttentionPlacement::Context, 2usize), // parity: 1 GPU per page (kv + idx)
        (2, AttentionPlacement::Heads, 4usize),   // uniform replicated: gpu0(kv,idx) + gpu1(kv,idx)
        (2, AttentionPlacement::Layers, 4usize),  // uniform split: gpu0(kv,idx) + gpu1(kv,idx)
    ] {
        let spark = gather(KvTierPlanMode::Spark, gpus, attn, 4, None, 64, None)?;
        assert!(spark.dmabuf_kv);
        assert!(spark.prefix_mark_slots > 2);
        let comps = spark.spark_kv_components()?;
        assert_eq!(comps.len(), expected_groups, "gpus={gpus} attn={attn:?}: {comps:?}");
        let bank_sum: u32 = comps.iter().map(|(b, _)| *b).sum();
        let expected_banks = match (gpus, attn) {
            (2, AttentionPlacement::Heads) => 4 * dsa_total,
            _ => 2 * dsa_total,
        };
        assert_eq!(bank_sum, expected_banks, "gpus={gpus} attn={attn:?}: {comps:?}");
    }

    // 4. Fail-closed admission guards.
    assert!(gather(KvTierPlanMode::HostDdr5, 1, AttentionPlacement::Heads, 0, Some(0), 64, None).is_err());
    assert!(gather(KvTierPlanMode::Spark, 1, AttentionPlacement::Heads, 4, Some(0), 64, None).is_err());
    assert!(gather(KvTierPlanMode::HostDdr5, 1, AttentionPlacement::Heads, 0, None, 0, None).is_err());
    assert!(gather(KvTierPlanMode::HostDdr5, 1, AttentionPlacement::Heads, 0, None, 64, Some(0)).is_err());
    assert!(gather(KvTierPlanMode::Spark, 1, AttentionPlacement::Heads, 0, None, 64, None).is_err());
    assert!(gather(KvTierPlanMode::SparkDdr5, 1, AttentionPlacement::Heads, 0, None, 64, None).is_err());

    // 5. Planner integration: KV_TIER=spark attaches remote-arena/kv + remote-arena/registration
    //    alongside Remote Engram (KV-first), refuses 0 Sparks & RTX_EXPERT_LAYERS=all, and
    //    never silently falls back to a 0-Spark local pass.
    let plan_for = |kv_tier: KvTierPlanMode, sparks: usize, onboard: Option<OnboardSetting>| -> anyhow::Result<cuteafd_loader_plan::plan::PlanReport> {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 1;
        host.spark_count = sparks;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(manifest.clone());
        layout.kv_tier = kv_tier;
        layout.engram_placement = EngramPlacementMode::Auto;
        layout.onboard = onboard;
        Ok(input.plan(&PlanOptions {
            coordinator_budget_bytes: host.gpu_bytes,
            placement: if sparks == 0 {
                ExpertPlacement::Local
            } else {
                ExpertPlacement::from_spark_ranks(sparks)
            },
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        })?)
    };

    let rep_spark = plan_for(KvTierPlanMode::Spark, 4, Some(OnboardSetting::Layers(0)))?;
    assert!(rep_spark.fits && rep_spark.placement_supported, "{:?}", rep_spark.hints);
    let spark0 = rep_spark
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
        .expect("spark0 device");
    assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV && i.bytes > 0));
    assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0));
    // Engram items remain cleanly present when Spark RAM fits both KV-first and Engram.
    let engram_items = spark0.items.iter().filter(|i| i.group == OWNER_REMOTE_ARENA_ENGRAM).count();
    assert!(engram_items <= 1);
    assert!(rep_spark.memory_layout.as_ref().unwrap().notes.iter().any(|n| n.contains("KV_TIER=spark:")));

    let rep_no_sparks = plan_for(KvTierPlanMode::Spark, 0, None)?;
    assert!(!rep_no_sparks.placement_supported);
    let rep_all_onboard = plan_for(KvTierPlanMode::Spark, 4, Some(OnboardSetting::Layers(41)))?;
    assert!(!rep_all_onboard.placement_supported);

    let rep_ddr5 = plan_for(KvTierPlanMode::HostDdr5, 0, None)?;
    assert!(rep_ddr5.fits && rep_ddr5.placement_supported, "{:?}", rep_ddr5.hints);

    // 6. `#1623`: Hy4-flash `KV_TIER=spark` + `auto` pins <= 4 GiB (exact shared plan bytes in
    //    both `report.host_budget_bytes` and `report.host_ledger`), while explicit `12 GiB`
    //    overrides the 4 GiB auto cap.
    assert!(
        rep_spark.host_budget_bytes > 0
            && rep_spark.host_budget_bytes <= cuteafd_core::prefix::AUTO_SPARK_MARK_MAX_BYTES,
        "Hy4-flash Spark auto must stay <= 4 GiB, got {} B",
        rep_spark.host_budget_bytes
    );
    assert_eq!(
        rep_spark.host_ledger.as_ref().unwrap().host_budget_bytes,
        rep_spark.host_budget_bytes
    );
    assert_eq!(
        rep_ddr5.host_ledger.as_ref().unwrap().host_budget_bytes,
        rep_ddr5.host_budget_bytes
    );
    let mut host_exp = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
    host_exp.gpu_count = 1;
    host_exp.spark_count = 4;
    let mut layout_exp = host_exp.layout();
    layout_exp.workspace_manifest = Some(manifest.clone());
    layout_exp.kv_tier = KvTierPlanMode::Spark;
    layout_exp.host_cache_bytes = Some(12 << 30);
    layout_exp.engram_placement = EngramPlacementMode::Auto;
    layout_exp.onboard = Some(OnboardSetting::Layers(0));
    let rep_explicit = input.plan(&PlanOptions {
        coordinator_budget_bytes: host_exp.gpu_bytes,
        placement: ExpertPlacement::from_spark_ranks(4),
        vision: cuteafd_loader_plan::plan::MediaMode::Off,
        layout: Some(layout_exp),
        ..Default::default()
    })?;
    assert!(rep_explicit.fits && rep_explicit.placement_supported, "{:?}", rep_explicit.hints);
    assert!(
        rep_explicit.host_budget_bytes > cuteafd_core::prefix::AUTO_SPARK_MARK_MAX_BYTES
            && rep_explicit.host_budget_bytes <= (12 << 30),
        "Hy4-flash explicit 12 GiB override got {} B",
        rep_explicit.host_budget_bytes
    );
    assert_eq!(
        rep_explicit.host_ledger.as_ref().unwrap().host_budget_bytes,
        rep_explicit.host_budget_bytes
    );
    Ok(())
}

/// `#1623` R2 Findings 1 & 2: verifies Hy4-flash TP2 `Heads` and `Context` host geometry,
/// convergence under small remaining Spark capacity (`finalize_kv_tier_host_with_readmit`), and
/// non-default CLI `prefix_min_tokens = 8192` governing admitted `host.prefix.*` bytes and chunks.
#[test]
fn hy4_flash_kv_tier_tp2_geometry_small_spark_capacity_and_cli_min_tokens_8192() -> anyhow::Result<()> {
    use crate::families::hy4_flash::admission::{self, Coordinator, Experts, FactsRequest};
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_core::MlaKvLayout;
    use cuteafd_loader_placement::placement::planner::{Location, Operation, PrefillShape};
    use cuteafd_loader_placement::placement::Onboard;

    let (dir, manifest) = concurrency_matrix_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    let prefill = PrefillShape { rows: 2048, waves: 1 };
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

    let solved_prefix_chunks = |admitted: &hy4_place::AdmittedHy4| -> Vec<u64> {
        let mut chunks: Vec<u64> = admitted
            .solved
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.view.is_none()
                    && a.location == Location::PINNED
                    && a.id.starts_with("host.prefix.")
            })
            .map(|a| a.bytes)
            .collect();
        chunks.sort_unstable();
        chunks
    };

    let build_req = |gpus: usize,
                     attention: AttentionPlacement,
                     spark_bytes: Vec<u64>,
                     kv_tier: KvTierPlanMode,
                     host_cache_bytes: Option<u64>,
                     prefix_min_tokens: Option<u64>| {
        admission::gather(&FactsRequest {
            checkpoint,
            experts: Experts::Exl3(catalog),
            cfg: &model.cfg,
            model_core: &model.core,
            kv_format: MlaKvLayout::Fp8,
            swa_format: MlaKvLayout::Fp8,
            dfly2: false,
            tp2_dflash: false,
            manifest_path: Some(&manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96u64 << 30; gpus] },
            attention,
            spark_ranks: spark_bytes.len(),
            spark_bytes,
            prefill,
            decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0,
            pool_tokens: None,
            target_pool_tokens: None,
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes,
            prefix_entries: 64,
            prefix_mark_budget: 2u64 << 30,
            prefix_slots: None,
            prefix_min_tokens,
            replies,
            decode_graphs: true,
            decode_graph_buckets: Default::default(),
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            expert_usage: false,
            resident_weight_limit: None,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            kv_tier,
        })
    };

    // 1. TP2 Heads & Context host geometry: Context uses logical 64-row single-rank pages + rank-summed marks;
    //    Heads uses logical 64-row rank-summed pages + rank-summed marks; both differ from 1-GPU marks by 2x!
    let single = build_req(1, AttentionPlacement::Heads, vec![120u64 << 30; 4], KvTierPlanMode::Spark, None, None)?;
    let tp2_heads = build_req(2, AttentionPlacement::Heads, vec![120u64 << 30; 4], KvTierPlanMode::Spark, None, None)?;
    let tp2_ctx = build_req(2, AttentionPlacement::Context, vec![120u64 << 30; 4], KvTierPlanMode::Spark, None, None)?;
    assert_eq!(single.host_geometry.unit_rows, 64);
    assert_eq!(tp2_heads.host_geometry.unit_rows, 64);
    assert_eq!(tp2_ctx.host_geometry.unit_rows, 64);
    assert_eq!(tp2_heads.host_geometry.page_bytes, 2 * single.host_geometry.page_bytes);
    assert_eq!(tp2_ctx.host_geometry.page_bytes, single.host_geometry.page_bytes);
    assert_eq!(tp2_heads.host_geometry.mark_bytes, 2 * single.host_geometry.mark_bytes);
    assert_eq!(tp2_ctx.host_geometry.mark_bytes, 2 * single.host_geometry.mark_bytes);
    assert_eq!(tp2_ctx.page_rows(), 128, "physical paired PoolFacts page_rows remains 128 on ContextSplit");

    // 2. Small remaining Spark capacity: tune Spark capacity to leave only ~1 GiB/rank after
    //    Spark expert + headroom admission so finalized Spark capacity governs admitted host
    //    bytes/chunks (strictly smaller than presolve!).
    for (gpus, attention) in [(2usize, AttentionPlacement::Heads), (2, AttentionPlacement::Context)] {
        let probe_inputs = build_req(gpus, attention, vec![120u64 << 30; 4], KvTierPlanMode::Spark, None, Some(64))?;
        let solve_req = hy4_place::request(
            probe_inputs.context,
            None,
            Onboard::Layers(0),
            prefill,
            Operation::Serving,
            probe_inputs.resident_weight_limit,
            replies,
        );
        let probe_admitted = probe_inputs.admit(solve_req.clone())?;
        let probe_comps = probe_inputs.spark_kv_components()?;
        let probe_kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &probe_admitted.solved,
            4,
            crate::families::hy4_flash::execution::PAGE_ROWS as u16,
            &probe_comps,
            None,
        )?;
        let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
            + probe_kv.spark_plan.per_rank_remaining_bytes[0];
        let tight_spark = (120u64 << 30) - probe_leftover + (64u64 << 20);

        let tight_inputs = build_req(gpus, attention, vec![tight_spark; 4], KvTierPlanMode::Spark, None, Some(64))?;
        let presolve_plan = tight_inputs.kv_tier_host.expect("presolve kv_tier_host");
        let tight_admitted = tight_inputs.admit(solve_req.clone())?;
        let (final_inputs, final_admitted, spark_kv_plan) = admission::finalize_kv_tier_host_with_readmit(
            tight_inputs,
            tight_admitted,
            KvTierPlanMode::Spark,
            false,
            None,
            |refined| {
                let admitted = refined.admit(solve_req.clone())?;
                Ok((refined, admitted))
            },
        )?;
        let spark_kv_plan = spark_kv_plan.expect("finalized SparkKvTierPlan");
        let final_plan = final_inputs.kv_tier_host.expect("finalized kv_tier_host");
        assert!(
            final_plan.total_pinned_bytes < presolve_plan.total_pinned_bytes,
            "gpus={gpus} attn={attention:?}: small Spark capacity must shrink admitted host mark vault ({} vs presolve {})",
            final_plan.total_pinned_bytes,
            presolve_plan.total_pinned_bytes
        );
        let expected_final = final_inputs
            .exact_kv_tier_host_plan(KvTierPlanMode::Spark, false, spark_kv_plan.runtime_capacity_units()?)?
            .expect("exact plan");
        assert_eq!(final_plan, expected_final);
        let admitted_chunks = solved_prefix_chunks(&final_admitted);
        let mut expected_chunks = final_plan.pinned_chunk_sizes();
        expected_chunks.sort_unstable();
        assert_eq!(admitted_chunks, expected_chunks);
        assert_eq!(admitted_chunks.iter().sum::<u64>(), final_plan.total_pinned_bytes);

        // 3. Non-default CLI `min_tokens = 8192` under both HostDdr5 and Spark (using `tight_spark`
        //    under Spark so mark sizing is token-driven rather than host-cap saturated):
        for (mode, sparks) in [
            (KvTierPlanMode::HostDdr5, Vec::new()),
            (KvTierPlanMode::Spark, vec![tight_spark; 4]),
        ] {
            let onboard = if sparks.is_empty() { Onboard::Auto } else { Onboard::Layers(0) };
            let in_64 = build_req(gpus, attention, sparks.clone(), mode, Some(8u64 << 30), Some(64))?;
            let in_8192 = build_req(gpus, attention, sparks, mode, Some(8u64 << 30), Some(8192))?;
            let req_64 = hy4_place::request(in_64.context, None, onboard, prefill, Operation::Serving, in_64.resident_weight_limit, replies);
            let req_8192 = hy4_place::request(in_8192.context, None, onboard, prefill, Operation::Serving, in_8192.resident_weight_limit, replies);
            let adm_64 = in_64.admit(req_64.clone())?;
            let adm_8192 = in_8192.admit(req_8192.clone())?;
            let (fin_64, _, _) = admission::finalize_kv_tier_host_with_readmit(
                in_64, adm_64, mode, true, None, |r| { let a = r.admit(req_64.clone())?; Ok((r, a)) },
            )?;
            let (fin_8192, fin_adm_8192, _) = admission::finalize_kv_tier_host_with_readmit(
                in_8192, adm_8192, mode, true, None, |r| { let a = r.admit(req_8192.clone())?; Ok((r, a)) },
            )?;
            let plan_64 = fin_64.kv_tier_host.expect("min_tokens=64 plan");
            let plan_8192 = fin_8192.kv_tier_host.expect("min_tokens=8192 plan");
            assert_eq!(fin_8192.prefix_min_tokens, Some(8192));
            let expected_units = if mode.uses_spark() {
                let comps = fin_8192.spark_kv_components()?;
                cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                    &fin_adm_8192.solved,
                    4,
                    crate::families::hy4_flash::execution::PAGE_ROWS as u16,
                    &comps,
                    None,
                )?
                .runtime_capacity_units()?
            } else {
                0
            };
            assert_eq!(
                Some(plan_8192),
                fin_8192.exact_kv_tier_host_plan(mode, true, expected_units)?
            );
            if !(attention == AttentionPlacement::Context && mode == KvTierPlanMode::HostDdr5) {
                assert!(
                    plan_8192.effective_tokens_per_mark > plan_64.effective_tokens_per_mark,
                    "attn={attention:?} mode={mode:?}: min_tokens=8192 must raise effective_tokens_per_mark ({} vs {})",
                    plan_8192.effective_tokens_per_mark,
                    plan_64.effective_tokens_per_mark
                );
                assert!(
                    plan_8192.mark_slots() < plan_64.mark_slots(),
                    "attn={attention:?} mode={mode:?}: min_tokens=8192 must shrink mark slots ({} vs {})",
                    plan_8192.mark_slots(),
                    plan_64.mark_slots()
                );
            } else {
                // On TP2 Context HostDdr5, 1x page_bytes + 2x mark_bytes hits the 25% mark share
                // cap just above 8192 tokens/mark; verify min_tokens=16384 strictly shrinks it.
                let in_16384 = build_req(gpus, attention, Vec::new(), mode, Some(8u64 << 30), Some(16384))?;
                let req_16384 = hy4_place::request(in_16384.context, None, onboard, prefill, Operation::Serving, in_16384.resident_weight_limit, replies);
                let adm_16384 = in_16384.admit(req_16384.clone())?;
                let (fin_16384, fin_adm_16384, _) = admission::finalize_kv_tier_host_with_readmit(
                    in_16384, adm_16384, mode, true, None, |r| { let a = r.admit(req_16384.clone())?; Ok((r, a)) },
                )?;
                let plan_16384 = fin_16384.kv_tier_host.expect("min_tokens=16384 plan");
                assert!(plan_16384.mark_slots() < plan_64.mark_slots());
                let chunks_16384 = solved_prefix_chunks(&fin_adm_16384);
                let mut expected_16384 = plan_16384.pinned_chunk_sizes();
                expected_16384.sort_unstable();
                assert_eq!(chunks_16384, expected_16384);
            }
            let chunks_8192 = solved_prefix_chunks(&fin_adm_8192);
            let mut expected_8192 = plan_8192.pinned_chunk_sizes();
            expected_8192.sort_unstable();
            assert_eq!(chunks_8192, expected_8192);
            assert_eq!(chunks_8192.iter().sum::<u64>(), plan_8192.total_pinned_bytes);
        }
    }
    Ok(())
}

/// #1623 R3 regression (Findings 1-5 + hy4_flash audit): `finalize_kv_tier_host_with_readmit`
/// MUST validate the state produced by the 3rd (final) refinement update so a plan stabilizing on
/// the 3rd update succeeds cleanly, and MUST bail without executing a wasted 4th re-admit when the
/// 3rd update still does not converge.
#[test]
fn hy4_flash_kv_tier_refinement_converges_on_third_update_and_bails_without_fourth_readmit() -> anyhow::Result<()> {
    use crate::families::hy4_flash::{
        admission::{self, Coordinator, Experts, FactsRequest},
        execution::PAGE_ROWS,
    };
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_core::{prefix::KvTierPlanMode, MlaKvLayout};
    use cuteafd_loader_placement::placement::{
        attention::AttentionPlacement,
        planner::{Operation, PrefillShape},
        Onboard,
    };

    let (dir, manifest) = concurrency_matrix_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let model = Model::open(checkpoint)?;
    let catalog = input.expert_catalog()?;
    let prefill = PrefillShape { rows: 2048, waves: 1 };
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

    let build_for_spark = |spark_bytes: u64| -> anyhow::Result<(hy4_place::Hy4Inputs, hy4_place::AdmittedHy4)> {
        let inputs = admission::gather(&FactsRequest {
            checkpoint,
            experts: Experts::Exl3(catalog),
            cfg: &model.cfg,
            model_core: &model.core,
            kv_format: MlaKvLayout::Fp8,
            swa_format: MlaKvLayout::Fp8,
            dfly2: false,
            tp2_dflash: false,
            manifest_path: Some(&manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96u64 << 30] },
            attention: AttentionPlacement::Heads,
            spark_ranks: 4,
            spark_bytes: vec![spark_bytes; 4],
            prefill,
            decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0,
            pool_tokens: None,
            target_pool_tokens: None,
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes: None,
            prefix_entries: 64,
            prefix_mark_budget: 2u64 << 30,
            prefix_slots: None,
            prefix_min_tokens: Some(64),
            replies,
            decode_graphs: true,
            decode_graph_buckets: Default::default(),
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            expert_usage: false,
            resident_weight_limit: None,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            kv_tier: KvTierPlanMode::Spark,
        })?;
        let req = hy4_place::request(
            inputs.context,
            None,
            Onboard::Layers(0),
            prefill,
            Operation::Serving,
            inputs.resident_weight_limit,
            replies,
        );
        let admitted = inputs.admit(req)?;
        Ok((inputs, admitted))
    };

    // Find the baseline Spark consumption so we can pick 4 tight Spark capacities that each produce
    // a strictly distinct exact host mark vault plan.
    let (probe_in, probe_adm) = build_for_spark(120u64 << 30)?;
    let probe_comps = probe_in.spark_kv_components()?;
    let probe_kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
        &probe_adm.solved,
        4,
        PAGE_ROWS as u16,
        &probe_comps,
        None,
    )?;
    let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
        + probe_kv.spark_plan.per_rank_remaining_bytes[0];
    let spark_base = (120u64 << 30) - probe_leftover;

    let caps = [
        spark_base + (512u64 << 20),
        spark_base + (256u64 << 20),
        spark_base + (128u64 << 20),
        spark_base + (64u64 << 20),
    ];
    let mut solved_states = Vec::new();
    let mut exact_plans = Vec::new();
    for cap in caps {
        let (inp, adm) = build_for_spark(cap)?;
        let comps = inp.spark_kv_components()?;
        let kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &adm.solved,
            4,
            PAGE_ROWS as u16,
            &comps,
            None,
        )?;
        let exact = inp.exact_kv_tier_host_plan(KvTierPlanMode::Spark, false, kv.runtime_capacity_units()?)?;
        solved_states.push((inp, adm));
        exact_plans.push(exact);
    }
    for i in 0..exact_plans.len() {
        for j in (i + 1)..exact_plans.len() {
            assert_ne!(exact_plans[i], exact_plans[j], "state {i} and {j} must have distinct exact host plans");
        }
    }

    // 1. Stabilizes on the 3rd (final) update -> MUST succeed with exactly 3 readmit calls!
    let mut init_in = solved_states[1].0.clone();
    init_in.kv_tier_host = exact_plans[0];
    let mut calls = 0usize;
    let (final_in, _, spark_kv) = admission::finalize_kv_tier_host_with_readmit(
        init_in,
        solved_states[1].1.clone(),
        KvTierPlanMode::Spark,
        false,
        None,
        |refined| {
            calls += 1;
            let next_adm = match calls {
                1 => solved_states[2].1.clone(),
                2 => solved_states[3].1.clone(),
                3 => solved_states[3].1.clone(), // stabilizes on 3rd update!
                n => panic!("unexpected extra readmit call #{n}"),
            };
            Ok((refined, next_adm))
        },
    )?;
    assert_eq!(calls, 3, "convergence on the 3rd update must run exactly 3 readmits");
    assert_eq!(final_in.kv_tier_host, exact_plans[3]);
    assert!(spark_kv.is_some());

    // 2. Never stabilizes within 3 updates -> MUST fail cleanly with exactly 3 readmits (no wasted 4th!).
    let mut init_fail = solved_states[1].0.clone();
    init_fail.kv_tier_host = exact_plans[0];
    let mut fail_calls = 0usize;
    let err = admission::finalize_kv_tier_host_with_readmit(
        init_fail,
        solved_states[1].1.clone(),
        KvTierPlanMode::Spark,
        false,
        None,
        |refined| {
            fail_calls += 1;
            let next_adm = match fail_calls {
                1 => solved_states[2].1.clone(),
                2 => solved_states[3].1.clone(),
                3 => solved_states[0].1.clone(), // still differs after 3rd update
                n => panic!("must not execute wasted 4th readmit (got call #{n})"),
            };
            Ok((refined, next_adm))
        },
    )
    .expect_err("non-converging refinement must fail after 3 updates");
    assert_eq!(fail_calls, 3, "must not execute a wasted 4th unvalidated readmit");
    assert!(
        format!("{err:#}").contains("failed to converge within 3 refinement passes"),
        "unexpected convergence error: {err:#}"
    );
    Ok(())
}

/// #1623 R3 regression (Finding 7): post-Engram KV-tier refinement with `EXPERT_SWAP_BOUNDARY`
/// enabled (`static` and `on`) MUST re-run boundary-aware `admit_with_boundary` instead of
/// generic `Hy4Inputs::admit`, preserving `partial_expert_cache.is_some()` (and online pull
/// metadata under `on`) alongside Spark Remote Engram and converged `kv_tier_host`.
#[test]
fn hy4_flash_post_engram_kv_tier_refinement_preserves_partial_expert_cache() -> anyhow::Result<()> {
    use crate::families::hy4_flash::{
        admission::{self, Coordinator, ExpertSwapOptions, Experts, FactsRequest},
        execution::PAGE_ROWS,
        fitq2::{
            dense::DenseRows,
            fixture,
            launch::{Launch, LaunchRequest},
            Catalog,
        },
    };
    use crate::placement::families::hy4_flash as hy4_place;
    use cuteafd_core::{
        expert_cache::{ExpertSwapBoundary, OWNER_PULL_AREA},
        prefix::KvTierPlanMode,
        MlaKvLayout, SparkReplyFormat,
    };
    use cuteafd_loader_placement::{
        plan::{fitq_decode, fitq_prefill},
        placement::{
            attention::AttentionPlacement,
            planner::{Location, Operation, PrefillShape},
            Onboard,
        },
        serving_capacity::decode_graph_buckets::BucketsMode,
    };
    use cuteafd_loader_plan::plan::MediaMode;
    use std::sync::Arc;

    let fitq_dir = tempfile::tempdir()?;
    let installed = fixture::install(fitq_dir.path(), |_| None);
    let fitq_input = PlanInput::open_view_with_families(&installed.view, crate::FAMILIES)?;
    let checkpoint = fitq_input.checkpoint();
    let model = Model::open(checkpoint)?;
    let catalog: Arc<Catalog> = model.fitq2.clone().expect("FITQ 2.0 catalog");
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let decode_rows = hy4_place::DECODE_ROWS;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let launch = Launch::open(checkpoint, catalog, &LaunchRequest {
        programs: &installed.programs,
        gpus: 1,
        attention: AttentionPlacement::Heads,
        sparks: 2,
        rows: DenseRows { prefill: 2048, decode: decode_rows as usize },
        prefill: fitq_prefill::Request::Auto,
        decode: fitq_decode::Request::default(),
        buckets: BucketsMode::Off,
        prefill_reply: SparkReplyFormat::Bf16,
    })?;

    let gather_kv_tier = |spark_bytes: u64| {
        admission::gather(&FactsRequest {
            checkpoint,
            experts: Experts::Fitq2(&launch),
            cfg: &model.cfg,
            model_core: &model.core,
            kv_format: MlaKvLayout::Fp8,
            swa_format: MlaKvLayout::Fp8,
            manifest_path: Some(&installed.programs),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30] },
            attention: AttentionPlacement::Heads,
            spark_ranks: 2,
            spark_bytes: vec![spark_bytes; 2],
            prefill,
            dfly2: false,
            tp2_dflash: false,
            decode_rows,
            context_tokens: 0,
            pool_tokens: Some(512 * 1024),
            target_pool_tokens: None,
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes: None,
            prefix_entries: 64,
            prefix_mark_budget: 2 << 30,
            prefix_slots: None,
            prefix_min_tokens: Some(64),
            replies,
            decode_graphs: true,
            decode_graph_buckets: BucketsMode::Off,
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            expert_usage: false,
            resident_weight_limit: None,
            vision: MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            kv_tier: KvTierPlanMode::Spark,
        })
    };

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let swap = ExpertSwapOptions {
            boundary,
            budget_bytes: Some(8 << 30),
            ranking: None,
            saved_use: None,
        };
        // Probe with ample 120 GiB Sparks to measure exact post-admission Spark need, then tighten
        // Spark capacity to leave ~64 MiB/rank for KV vaults so exact Spark capacity strictly
        // shrinks `kv_tier_host` relative to presolve — guaranteeing post-Engram refinement
        // executes `readmit`.
        let probe_base = gather_kv_tier(120 << 30)?;
        let (probe_in, probe_adm) = admission::admit_with_boundary(
            Experts::Fitq2(&launch),
            probe_base,
            Onboard::Layers(0),
            Some(512 * 1024),
            replies,
            &swap,
        )?;
        assert!(probe_adm.partial_expert_cache.is_some());
        let probe_comps = probe_in.spark_kv_components()?;
        let probe_kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &probe_adm.solved,
            2,
            PAGE_ROWS as u16,
            &probe_comps,
            None,
        )?;
        let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
            + probe_kv.spark_plan.per_rank_remaining_bytes[0];
        let tight_spark = (120u64 << 30) - probe_leftover + (64u64 << 20);

        let base_inputs = gather_kv_tier(tight_spark)?;
        let solve_req = hy4_place::request(
            base_inputs.context,
            Some(512 * 1024),
            Onboard::Layers(0),
            prefill,
            Operation::Serving,
            base_inputs.resident_weight_limit,
            replies,
        );
        // Deliberately start post-Engram upgrade with un-finalized presolve `kv_tier_host` so
        // `upgrade_spark_engram_with_kv_tier` MUST detect mismatch and run boundary-aware `readmit`.
        let (pre_inputs, pre_admitted) = admission::admit_with_boundary(
            Experts::Fitq2(&launch),
            base_inputs.clone(),
            Onboard::Layers(0),
            Some(512 * 1024),
            replies,
            &swap,
        )?;
        assert!(pre_admitted.partial_expert_cache.is_some(), "{boundary}: pre-Engram partial cache");
        let presolve_host = pre_inputs.kv_tier_host.expect("presolve kv_tier_host");

        let (final_inputs, final_admitted, spark_kv_plan) = admission::upgrade_spark_engram_with_kv_tier(
            Experts::Fitq2(&launch),
            &base_inputs,
            &pre_inputs,
            &pre_admitted,
            solve_req,
            Onboard::Layers(0),
            Some(512 * 1024),
            replies,
            &swap,
            KvTierPlanMode::Spark,
            false,
            None,
        )?;
        let spark_kv_plan = spark_kv_plan.expect("finalized post-Engram SparkKvTierPlan");
        let final_host = final_inputs.kv_tier_host.expect("finalized kv_tier_host");
        assert!(
            final_host.total_pinned_bytes < presolve_host.total_pinned_bytes,
            "{boundary}: test must actually exercise post-Engram KV-tier readmit ({} vs presolve {})",
            final_host.total_pinned_bytes,
            presolve_host.total_pinned_bytes
        );
        assert_eq!(
            Some(final_host),
            final_inputs.exact_kv_tier_host_plan(
                KvTierPlanMode::Spark,
                false,
                spark_kv_plan.runtime_capacity_units()?,
            )?
        );
        assert!(
            final_inputs.engram_scratch_bytes > 0,
            "{boundary}: Spark Remote Engram scratch must remain admitted"
        );
        assert!(
            final_inputs.partial_expert_cache.is_some(),
            "{boundary}: refined Hy4Inputs must retain PartialCacheContract"
        );
        let cache = final_admitted
            .partial_expert_cache
            .as_ref()
            .expect("post-Engram KV-tier refinement must preserve partial_expert_cache");
        assert_eq!(cache.online.is_some(), boundary.is_online());
        if boundary.is_online() {
            let gpu0 = final_admitted.solved.items(Location::coordinator(0))?;
            assert!(
                gpu0.iter().any(|i| i.group == OWNER_PULL_AREA && i.bytes > 0),
                "online pull area must remain admitted on GPU 0"
            );
        }
        for loc in [Location::coordinator(0), Location::HOST, Location::PINNED] {
            let items = final_admitted.solved.items(loc)?;
            assert!(
                items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")),
                "{boundary}: forbidden other_bytes on {loc:?}"
            );
        }
    }
    Ok(())
}

/// #1619: Hy4.1-flash FITQ 2.0 package (`engram_fp8_embedding=false`, `--vision fq6`, ~0.42 GB)
/// admits `VISION=auto` natively on both RTX (0 Sparks) and Spark (with Sparks) with `other_bytes == 0`
/// and zero BF16 decoded host staging.
#[test]
fn hy41_flash_fitq2_native_fq6_vision_admits_rtx_and_spark_with_zero_other_bytes() -> anyhow::Result<()> {
    use crate::families::hy4_flash::{fitq2::fixture, records::KvFormats, second_source};
    use cuteafd_core::{memory_layout::DeviceKind, remote_arena::EngramPlacementMode, MlaKvLayout};
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::{
        encoder::EncoderKind,
        layout::LayoutOptions,
        MediaMode,
    };

    let dir = tempfile::tempdir()?;
    let installed = fixture::install(dir.path(), |_| None);
    // Turn the installed FITQ 2.0 package into Hy4.1-flash (`engram_fp8_embedding = false`):
    // no companion checkpoint needed, BF16 Engram tables mmap'd, native fq6 vit.* stays in checkpoint.
    let pkg = dir.path().join("package");
    let cfg_path = pkg.join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path)?)?;
    cfg["text_config"]["engram_fp8_embedding"] = serde_json::json!(false);
    std::fs::write(&cfg_path, cfg.to_string())?;
    let alone = CheckpointView::select(&pkg, CoreView::Original)?;
    let view = second_source::with_source(alone, None, MediaMode::Auto)?;
    assert!(view.companion().is_none());
    assert_eq!(second_source::tower(&view)?, second_source::Tower::Checkpoint);

    let input = PlanInput::open_view_with_families(&view, crate::FAMILIES)?;
    let inv = cuteafd_loader_placement::media::still_tower::StillTowerInventory::from_checkpoint(
        input.checkpoint(),
        cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS,
    )?;
    assert_eq!(inv.decoded_host_bytes, 0);
    let expected_arena = inv.arena.bytes() as u64;
    assert!(
        expected_arena > 410_000_000 && expected_arena < 435_000_000,
        "expected ~0.42 GB packed fq6 vision arena, got {expected_arena}"
    );

    let plan_for = |gpus: usize, sparks: usize, onboard: Option<OnboardSetting>| -> anyhow::Result<cuteafd_loader_plan::plan::PlanReport> {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![96u64 << 30; gpus];
        layout.spark_bytes = 120u64 << 30;
        layout.host_memory = Some((512 << 30, 400 << 30));
        layout.workspace_manifest = Some(installed.programs.clone());
        layout.hy4_flash_kv = KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 };
        layout.hy4_dfly2 = false;
        layout.onboard = onboard;
        layout.engram_placement = EngramPlacementMode::Local;
        layout.pool_tokens = Some(512 * 1024);
        Ok(input.plan(&PlanOptions {
            coordinator_budget_bytes: 96u64 << 30,
            placement: if sparks == 0 { ExpertPlacement::Local } else { ExpertPlacement::from_spark_ranks(sparks) },
            draft_ownership: Some(DraftOwnership::None),
            vision: MediaMode::Auto,
            layout: Some(layout),
            ..Default::default()
        })?)
    };

    // 1. 2x RTX (0 Sparks): VISION=auto places native fq6 vision on an RTX card with exact packed arena and other_bytes == 0.
    let rtx_rep = plan_for(2, 0, None)?;
    assert!(rtx_rep.fits && rtx_rep.placement_supported, "{:?}", rtx_rep.hints);
    let rtx_enc = rtx_rep.encoder.as_ref().expect("RTX encoder placement");
    assert!(matches!(rtx_enc.kind, EncoderKind::Rtx { .. }), "expected RTX encoder, got {:?}", rtx_enc.kind);
    assert_eq!(rtx_enc.weights, expected_arena);
    assert_eq!(rtx_enc.scratch, inv.scratch);
    let rtx_mem = rtx_rep.memory_layout.as_ref().unwrap();
    for dev in &rtx_mem.devices {
        assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")), "device {} has other_bytes", dev.name());
    }
    let rtx_host = rtx_rep.host_ledger.as_ref().unwrap();
    assert!(rtx_host.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
    assert!(rtx_host.items.iter().all(|i| i.group != "vision Bf16Rows host decode"));

    // 2. 1x RTX + 2 Sparks: VISION=auto prefers Spark 0 with exact packed arena (~0.42 GB) and other_bytes == 0.
    let spark_rep = plan_for(1, 2, Some(OnboardSetting::Layers(0)))?;
    assert!(spark_rep.fits && spark_rep.placement_supported, "{:?}", spark_rep.hints);
    let spark_enc = spark_rep.encoder.as_ref().expect("Spark encoder placement");
    assert_eq!(spark_enc.kind, EncoderKind::Spark { rank: 0 });
    assert_eq!(spark_enc.weights, expected_arena);
    assert_eq!(spark_enc.scratch, inv.scratch);
    let spark_mem = spark_rep.memory_layout.as_ref().unwrap();
    for dev in &spark_mem.devices {
        assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")), "device {} has other_bytes", dev.name());
        assert!(dev.items.iter().all(|i| i.group != "vision Bf16Rows host decode"), "device {} charged BF16 decode", dev.name());
    }
    let spark0 = spark_mem.devices.iter().find(|d| d.kind == DeviceKind::Spark && d.index == 0).unwrap();
    assert!(spark0.items.iter().any(|i| i.bytes == expected_arena));
    Ok(())
}
