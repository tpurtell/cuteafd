//! Fixtures of the published LFM3 target and of its DFlash2 drafter: the target's headers in memory, and both as
//! snapshots on disk with `config.json` and tensor headers over an empty (sparse, all-zero) payload.
use cuteafd_loader_placement::plan::{testing::{t, write_safetensors}, Checkpoint};
use std::path::{Path, PathBuf};

/// The pad token of the published target, which masks the drafter's block.
pub const PAD_TOKEN: u32 = 124893;

pub fn synthetic_checkpoint() -> Checkpoint {
    use cuteafd_loader_io::catalog::SafetensorsTensorMetadata;
    use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
    use cuteafd_core::DType;
    use serde_json::json;
    use std::collections::BTreeMap;

    // Official LiquidAI/LFM3-1.7B-NVFP4 24-layer hybrid schedule (13 conv, 6 full, 5 sliding).
    let layer_types = [
        "conv",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "full_attention",
    ];
    let config = json!({
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "vocab_size": 128000,
        "hidden_size": 2048,
        "intermediate_size": 7680,
        "num_hidden_layers": layer_types.len(),
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "conv_L_cache": 7,
        "conv_bias": false,
        "use_sandwich_norm": true,
        "norm_eps": 1e-5,
        "tie_word_embeddings": true,
        "max_position_embeddings": 262144,
        "sliding_window": 256,
        "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 100000.0, "partial_rotary_factor": 1.0, "rope_type": "default"}
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "config_groups": {
                "nvfp4": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "group_size": 16},
                    "input_activations": {"num_bits": 4, "group_size": 16}
                }
            }
        }
    });
    let mut tensors = Vec::new();
    let mut offset = 0u64;
    let mut push = |name: String, dtype: DType, shape: Vec<usize>, elem_bytes: usize| {
        let len = shape.iter().product::<usize>() * elem_bytes;
        let start = offset;
        offset += len as u64;
        tensors.push(CheckpointTensor {
            shard: "model.safetensors".into(),
            meta: SafetensorsTensorMetadata {
                name,
                dtype,
                shape,
                byte_offset: start,
                byte_length: len as u64,
            },
        });
    };
    push("model.embed_tokens.weight".into(), DType::Bf16, vec![128000, 2048], 2);
    push("model.embedding_norm.weight".into(), DType::Bf16, vec![2048], 2);
    for (i, kind) in layer_types.iter().enumerate() {
        let p = format!("model.layers.{i}");
        for norm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"] {
            push(format!("{p}.{norm}.weight"), DType::Bf16, vec![2048], 2);
        }
        if *kind == "conv" {
            push(format!("{p}.conv.in_proj.weight"), DType::Bf16, vec![6144, 2048], 2);
            push(format!("{p}.conv.conv.weight"), DType::Bf16, vec![2048, 1, 7], 2);
            push(format!("{p}.conv.out_proj.weight"), DType::Bf16, vec![2048, 2048], 2);
        } else {
            push(format!("{p}.self_attn.q_proj.weight"), DType::Bf16, vec![2048, 2048], 2);
            push(format!("{p}.self_attn.k_proj.weight"), DType::Bf16, vec![512, 2048], 2);
            push(format!("{p}.self_attn.v_proj.weight"), DType::Bf16, vec![512, 2048], 2);
            push(format!("{p}.self_attn.gate_proj.weight"), DType::Bf16, vec![16, 2048], 2);
            push(format!("{p}.self_attn.q_norm.weight"), DType::Bf16, vec![128], 2);
            push(format!("{p}.self_attn.k_norm.weight"), DType::Bf16, vec![128], 2);
            push(format!("{p}.self_attn.o_proj.weight"), DType::Bf16, vec![2048, 2048], 2);
        }
        for (proj, rows, cols) in [("w1", 7680, 2048), ("w3", 7680, 2048), ("w2", 2048, 7680)] {
            push(format!("{p}.feed_forward.{proj}.weight"), DType::U8, vec![rows, cols / 2], 1);
            push(format!("{p}.feed_forward.{proj}.weight_scale"), DType::F8E4M3, vec![rows, cols / 16], 1);
            push(format!("{p}.feed_forward.{proj}.weight_scale_2"), DType::F32, vec![], 4);
            push(format!("{p}.feed_forward.{proj}.input_scale"), DType::F32, vec![], 4);
        }
    }
    tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    Checkpoint {
        view: None,
        snapshot: PathBuf::from("/synthetic/lfm3"),
        config,
        quantize_config: None,
        weight_map: BTreeMap::new(),
        tensors,
        missing_shards: Vec::new(),
        shard_bytes: offset,
    }
}

/// The target as a snapshot in `dir`.
pub fn write_target(dir: &Path) {
    use cuteafd_core::DType;
    let checkpoint = synthetic_checkpoint();
    let mut config = checkpoint.config.clone();
    config["pad_token_id"] = PAD_TOKEN.into();
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    // The fixture lists its tensors by name; the file holds them in that order.
    let tensors: Vec<_> = checkpoint.tensors.iter().map(|tensor| {
        let dtype = match &tensor.meta.dtype {
            DType::Bf16 => "BF16", DType::U8 => "U8", DType::F8E4M3 => "F8_E4M3", DType::F32 => "F32",
            other => panic!("the LFM3 fixture has no {other:?} tensors"),
        };
        t(tensor.meta.name.clone(), dtype, &tensor.meta.shape)
    }).collect();
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

/// The published drafter (`LiquidAI/LFM3-1.7B-DFlash2`) as a snapshot in `dir`, with `config` as its `config.json`.
pub fn write_drafter(dir: &Path, config: &serde_json::Value) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
    let cfg = cuteafd_loader_plan::draft_physical::GlmDflashConfig::from_native_value(
        &cuteafd_loader_plan::draft_physical::lfm3_drafter_config(), 0).unwrap();
    write_safetensors(&dir.join("model.safetensors"),
        &cfg.tensor_shapes().iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
}
