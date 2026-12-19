//! Checkpoint fixtures for planner tests (this crate's and the daemon's CLI
//! tests): headers with the real geometry of each family over sparse,
//! all-zero payloads, so a fixture costs no disk.
pub mod exlr8;
pub mod process;
pub mod header_templates;
pub use header_templates::snapshot_with_source;

use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Derive a fixture's finite pool domain from its simulated budgets and native slopes.
pub fn pool_facts(cards: &[u64], context: impl Into<crate::placement::planner::Context>,
    requested: Option<u64>, unit_rows: u64, rank_unit_bytes: &[u64]) -> crate::placement::PoolFacts {
    assert_eq!(cards.len(), rank_unit_bytes.len(), "one pool slope per simulated card");
    let mut facts = crate::placement::PoolFacts::new(context, requested, unit_rows);
    facts.memory = cards.iter().zip(rank_unit_bytes).map(|(&available_bytes, &bytes_per_unit)|
        crate::placement::PoolMemory { available_bytes, bytes_per_unit }).collect();
    facts
}

/// The most CPU time one plan, or opening one checkpoint, may use. On a Threadripper 9970X, the
/// heaviest plan used 5.2 s with one matrix worker and 8.0 s in a busier run with four. Slower CPUs
/// need more. This catches only very large slowdowns. A plan that becomes twice as slow still passes.
pub const PLAN_CPU_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

pub fn thread_cpu_time() -> std::time::Duration {
    std::time::Duration::from_secs_f64(cuteafd_ffi::thread_cpu_seconds().unwrap())
}

/// Runs `work` and checks how much CPU time this thread used. Time spent waiting (for a CPU, a lock,
/// the disk or another thread) doesn't count. Planning and opening a checkpoint run entirely on the
/// calling thread. If either ever starts threads, their CPU time must be counted too.
#[track_caller]
pub fn within_cpu_limit<T>(limit: std::time::Duration, what: &str, work: impl FnOnce() -> T) -> T {
    let (start, before) = (std::time::Instant::now(), thread_cpu_time());
    let result = work();
    let (used, real) = (thread_cpu_time().saturating_sub(before), start.elapsed());
    eprintln!("{what}: {used:?} CPU, {real:?} real");
    assert!(used < limit, "{what}: used {used:?} of CPU time (limit {limit:?}) in {real:?}");
    result
}

/// Rendered admission must retain exact arena extents and one tail per backing.
#[track_caller]
pub fn assert_weight_arena_items(
    device: &cuteafd_core::memory_layout::DeviceLayout,
    arenas: &[(&crate::serving_capacity::WeightArenaLayout, cuteafd_core::memory_layout::MemoryKind)],
) {
    let roots = device.items.iter().filter(|item| item.group == "weight arena").collect::<Vec<_>>();
    let mut expected = std::collections::BTreeMap::new();
    for (arena, kind) in arenas {
        *expected.entry(kind.category()).or_insert(0u64) += arena.bytes() as u64;
    }
    assert_eq!(roots.len(), expected.len());
    for root in &roots {
        assert_eq!(Some(&root.bytes), expected.get(&root.category));
    }
    let bytes = arenas.iter().map(|(arena, _)| arena.bytes() as u64).sum::<u64>();
    let mut tails = 0;
    for (arena, kind) in arenas {
        let id = format!("{}.tail (", arena.id());
        let owners = device.items.iter().filter(|item| item.group == "allocation granularity"
            && item.format.starts_with(&id)).collect::<Vec<_>>();
        assert_eq!(owners.len(), 1, "{}", arena.id());
        assert_eq!(owners[0].category, kind.category(), "{}", arena.id());
        let extent = arena.bytes() as u64;
        let tail = extent.div_ceil(2 << 20) * (2 << 20) - extent;
        assert_eq!(owners[0].bytes, tail, "{}", arena.id());
        tails += owners[0].bytes;
    }
    assert_eq!(bytes + tails, arenas.iter().map(|(arena, _)|
        (arena.bytes() as u64).div_ceil(2 << 20) * (2 << 20)).sum::<u64>());
}

pub use cuteafd_loader_io::tokenizer::testing::write_kimi_tokenizer;

/// (name, safetensors dtype, shape).
pub type Tensor = (String, &'static str, Vec<usize>);

pub fn t(name: impl Into<String>, dtype: &'static str, shape: &[usize]) -> Tensor {
    (name.into(), dtype, shape.to_vec())
}

/// Native E4M3 expert codes with byte-exact UE8M0 K32 scales.
pub fn mxfp8(name: &str, n: usize, k: usize) -> Vec<Tensor> {
    vec![t(format!("{name}.weight"), "F8_E4M3", &[n, k]),
        t(format!("{name}.weight_scale"), "U8", &[n, k / 32])]
}

fn width(dtype: &str) -> u64 {
    match dtype {
        "BF16" | "F16" | "I16" => 2,
        "F32" | "I32" => 4,
        "I64" => 8,
        _ => 1,
    }
}

/// One safetensors file whose payload is a hole of the right length.
pub fn write_safetensors(path: &Path, tensors: &[Tensor]) {
    use serde::ser::{SerializeMap, Serializer as _};
    // Serialize in the same insertion order as the previous JSON object, but
    // borrow the descriptor fields rather than allocating a Value tree for
    // every tensor in a complete large-model header.
    #[derive(serde::Serialize)]
    struct Header<'a> {
        dtype: &'a str,
        shape: &'a [usize],
        data_offsets: [u64; 2],
    }
    let mut header = Vec::new();
    let mut serializer = serde_json::Serializer::new(&mut header);
    let mut map = serializer.serialize_map(None).unwrap();
    let mut offset = 0u64;
    // Fixtures composed from several generators may declare one tensor twice
    // (e.g. a router both the coordinator and expert fixtures carry): write it
    // once. A conflicting second declaration is a broken fixture, never merged.
    let mut seen = std::collections::HashMap::<&str, (&str, &[usize])>::new();
    for (name, dtype, shape) in tensors {
        if let Some(&(first_dtype, first_shape)) = seen.get(name.as_str()) {
            assert!(first_dtype == *dtype && first_shape == shape.as_slice(),
                "fixture declares {name} twice with different headers");
            continue;
        }
        seen.insert(name.as_str(), (dtype, shape.as_slice()));
        let bytes = shape.iter().product::<usize>() as u64 * width(dtype);
        map.serialize_entry(name, &Header { dtype, shape, data_offsets: [offset, offset + bytes] }).unwrap();
        offset += bytes;
    }
    map.end().unwrap();
    let mut file = fs::File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&header).unwrap();
    file.set_len(8 + header.len() as u64 + offset).unwrap();
}

/// `config.json`, one shard and its index (with `metadata.tp_size` when given).
pub fn write_snapshot(dir: &Path, config: &Value, tensors: &[Tensor], tp_size: Option<usize>) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
    write_safetensors(&dir.join("model-00001-of-00001.safetensors"), tensors);
    let weight_map: serde_json::Map<String, Value> =
        tensors.iter().map(|(name, ..)| (name.clone(), json!("model-00001-of-00001.safetensors"))).collect();
    let mut index = json!({"weight_map": weight_map});
    if let Some(tp) = tp_size {
        index["metadata"] = json!({"tp_size": tp});
    }
    fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
}

/// E4M3 `[n, k]` with FP32 128x128 block scales (`grid_rows` scale rows, by
/// default uniform).
pub fn fp8(name: &str, n: usize, k: usize, grid_rows: Option<usize>) -> Vec<Tensor> {
    vec![
        t(format!("{name}.weight"), "F8_E4M3", &[n, k]),
        t(format!("{name}.weight_scale_inv"), "F32", &[grid_rows.unwrap_or(n.div_ceil(128)), k.div_ceil(128)]),
    ]
}

/// MXFP4 `[n, k]`: packed E2M1 U8 `[n, k/2]`, UE8M0 U8 `[n, k/32]`.
pub fn mxfp4(name: &str, n: usize, k: usize) -> Vec<Tensor> {
    vec![t(format!("{name}.weight"), "U8", &[n, k / 2]), t(format!("{name}.weight_scale"), "U8", &[n, k / 32])]
}

/// ModelOpt NVFP4 `[n, k]`: packed E2M1 U8 `[n, k/2]`, E4M3 `[n, k/16]`, FP32
/// `weight_scale_2` and `input_scale` scalars.
pub fn nvfp4(name: &str, n: usize, k: usize) -> Vec<Tensor> {
    vec![
        t(format!("{name}.weight"), "U8", &[n, k / 2]),
        t(format!("{name}.weight_scale"), "F8_E4M3", &[n, k / 16]),
        t(format!("{name}.weight_scale_2"), "F32", &[]),
        t(format!("{name}.input_scale"), "F32", &[]),
    ]
}

/// A complete EXL3 projection `[n, k]` at `bits`.
pub fn exl3(name: &str, n: usize, k: usize, bits: usize) -> Vec<Tensor> {
    vec![
        t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, 16 * bits]),
        t(format!("{name}.suh"), "F16", &[k]),
        t(format!("{name}.svh"), "F16", &[n]),
        t(format!("{name}.mcg"), "I32", &[]),
    ]
}

/// A complete EXL3 MUL1 projection `[n, k]` at the width key `bits`.
pub fn exl3_mul1(name: &str, n: usize, k: usize, bits: usize) -> Vec<Tensor> {
    vec![
        t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, cuteafd_loader_io::formats::exl3_storage::trellis_width(bits)]),
        t(format!("{name}.suh"), "F16", &[k]),
        t(format!("{name}.svh"), "F16", &[n]),
        t(format!("{name}.mul1"), "I32", &[]),
    ]
}

/// MiMo V2 Flash's config with two layers (full + dense, SWA + MoE) in the
/// hub spelling.
pub fn mimo_flash_config() -> Value {
    let mut config = json!({
        "architectures": ["MiMoV2FlashForCausalLM"], "model_type": "mimo_v2_flash", "vocab_size": 64,
        "hidden_size": 4096, "num_hidden_layers": 2, "max_position_embeddings": 1048576,
        "num_attention_heads": 64, "num_key_value_heads": 4,
        "head_dim": 192, "v_head_dim": 128, "swa_num_attention_heads": 64, "swa_num_key_value_heads": 8,
        "swa_head_dim": 192, "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 5000000,
        "swa_rope_theta": 10000, "sliding_window": 128, "sliding_window_size": 128,
        "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1], "add_swa_attention_sink_bias": true,
        "add_full_attention_sink_bias": false, "intermediate_size": 16384, "n_routed_experts": 256,
        "num_experts_per_tok": 8, "moe_intermediate_size": 2048, "routed_scaling_factor": null,
        "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1, "norm_topk_prob": true,
        "layernorm_epsilon": 1e-5, "attention_value_scale": 0.707
    });
    config["quantization_config"] = FP8_BLOCK.clone();
    config
}

fn mimo_common(h: usize, vocab: usize) -> Vec<Tensor> {
    vec![
        t("lm_head.weight", "BF16", &[vocab, h]),
        t("model.embed_tokens.weight", "BF16", &[vocab, h]),
        t("model.norm.weight", "BF16", &[h]),
    ]
}

// Mount admission reads every routed projection, including the last expert.
fn mimo_expert_headers(out: &mut Vec<Tensor>, count: usize, h: usize,
    projection: fn(&str, usize, usize) -> Vec<Tensor>) {
    for expert in 0..count {
        for (proj, n, k) in [("gate_proj", 2048, h), ("up_proj", 2048, h), ("down_proj", h, 2048)] {
            out.extend(projection(&format!("model.layers.1.mlp.experts.{expert}.{proj}"), n, k));
        }
    }
}

/// Every tensor serve-mimo stages for `mimo_flash_config`.
pub fn mimo_flash_tensors() -> Vec<Tensor> {
    let mut out = mimo_flash_backbone();
    mimo_expert_headers(&mut out, 256, 4096, |name, n, k| fp8(name, n, k, None));
    out
}

fn mimo_flash_backbone() -> Vec<Tensor> {
    let h = 4096;
    let mut out = mimo_common(h, 64);
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        out.push(t(format!("{p}.input_layernorm.weight"), "BF16", &[h]));
        out.push(t(format!("{p}.post_attention_layernorm.weight"), "BF16", &[h]));
        out.extend(fp8(&format!("{p}.self_attn.q_proj"), 64 * 192, h, None));
        out.push(t(format!("{p}.self_attn.o_proj.weight"), "BF16", &[h, 64 * 128]));
        if layer == 0 {
            // Full layer: 4 KV heads; k_proj's grid restarts per 192-row head.
            out.extend(fp8(&format!("{p}.self_attn.k_proj"), 4 * 192, h, Some(8)));
            out.extend(fp8(&format!("{p}.self_attn.v_proj"), 4 * 128, h, None));
            out.extend(fp8(&format!("{p}.mlp.gate_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.up_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.down_proj"), h, 16384, None));
        } else {
            out.extend(fp8(&format!("{p}.self_attn.k_proj"), 8 * 192, h, None));
            out.extend(fp8(&format!("{p}.self_attn.v_proj"), 8 * 128, h, None));
            out.push(t(format!("{p}.self_attn.attention_sink_bias"), "BF16", &[64]));
            out.push(t(format!("{p}.mlp.gate.weight"), "F32", &[256, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
        }
    }
    out
}

/// V2.6 Flash MOPD: Flash shapes with BF16 routing and MXFP4 experts.
pub fn mimo_flash_mopd_config() -> Value {
    let mut config = mimo_flash_config();
    config["architectures"] = json!(["MiMoV2ForCausalLM"]);
    config["model_type"] = json!("mimo_v2");
    config["rope_theta"] = json!(1e7);
    config["layernorm_epsilon"] = json!(1e-6);
    config["moe_router_dtype"] = json!("bfloat16");
    config["attention_projection_layout"] = json!("fused_qkv");
    config["quantization_config"]["store_dtype"] = json!("mxfp4");
    config["quantization_config"]["mxfp4_block_size"] = json!(32);
    config
}

/// TP4 fused QKV: full has one KV head per shard; SWA has two.
pub fn mimo_flash_mopd_tensors() -> Vec<Tensor> {
    let mut out = mimo_flash_backbone();
    out.retain(|(name, ..)| !["q_proj", "k_proj", "v_proj"].iter()
        .any(|proj| name.contains(&format!("self_attn.{proj}."))));
    for layer in 0..2 {
        let (rows, scales) = if layer == 0 { (13568, 108) } else { (14848, 116) };
        out.extend(fp8(&format!("model.layers.{layer}.self_attn.qkv_proj"), rows, 4096, Some(scales)));
    }
    let router = out.iter_mut().find(|(name, ..)| name == "model.layers.1.mlp.gate.weight").unwrap();
    router.1 = "BF16";
    mimo_expert_headers(&mut out, 256, 4096, mxfp4);
    out
}

/// MiMo V2.6 Pro's config with two layers (full + dense, SWA + MoE).
pub fn mimo_pro_config() -> Value {
    let mut config = json!({
        "architectures": ["MiMoV2ForCausalLM"], "model_type": "mimo_v2", "vocab_size": 64, "hidden_size": 6144,
        "num_hidden_layers": 2, "max_position_embeddings": 1048576,
        "num_attention_heads": 128, "num_key_value_heads": 8, "head_dim": 192,
        "v_head_dim": 128, "swa_num_attention_heads": 128, "swa_num_key_value_heads": 8, "swa_head_dim": 192,
        "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 10000000, "swa_rope_theta": 10000,
        "sliding_window": 128, "sliding_window_size": 128, "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1],
        "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false, "intermediate_size": 16384,
        "n_routed_experts": 384, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
        "routed_scaling_factor": null, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1,
        "norm_topk_prob": true, "layernorm_epsilon": 1e-5, "attention_value_scale": 0.612
    });
    config["quantization_config"] = FP8_BLOCK.clone();
    config["quantization_config"]["store_dtype"] = json!("mxfp4");
    config["quantization_config"]["mxfp4_block_size"] = json!(32);
    config
}

/// Every tensor serve-mimo stages for `mimo_pro_config`: fused TP8 qkv
/// (27136 rows over a 216-row grid), MXFP4 experts.
pub fn mimo_pro_tensors() -> Vec<Tensor> {
    let h = 6144;
    let mut out = mimo_common(h, 64);
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        out.push(t(format!("{p}.input_layernorm.weight"), "BF16", &[h]));
        out.push(t(format!("{p}.post_attention_layernorm.weight"), "BF16", &[h]));
        out.extend(fp8(&format!("{p}.self_attn.qkv_proj"), 27136, h, Some(216)));
        out.push(t(format!("{p}.self_attn.o_proj.weight"), "BF16", &[h, 128 * 128]));
        if layer == 0 {
            out.extend(fp8(&format!("{p}.mlp.gate_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.up_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.down_proj"), h, 16384, None));
        } else {
            out.push(t(format!("{p}.self_attn.attention_sink_bias"), "BF16", &[128]));
            out.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[384, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[384]));
        }
    }
    mimo_expert_headers(&mut out, 384, h, mxfp4);
    out
}

/// GLM 5.3's config with two layers (dense, MoE with a shared indexer).
/// [`glm5_config`] with GLM 5.3's real 78 layers, as zai-org/GLM-5.3 and the K4-MC checkpoint
/// list them: 3 dense layers, and 21 full and 57 shared indexers. For tests that read only the config.
pub fn glm5_full_config() -> Value {
    let mut config = glm5_config();
    config["num_hidden_layers"] = 78.into();
    config["first_k_dense_replace"] = 3.into();
    config["mlp_layer_types"] = (0..78).map(|layer| if layer < 3 { "dense" } else { "sparse" }).collect();
    config["indexer_types"] = (0..78).map(|layer| if layer < 3 || (layer - 2) % 4 == 0 { "full" } else { "shared" }).collect();
    config
}

pub fn glm5_config() -> Value {
    json!({
        "architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa", "vocab_size": 64,
        "hidden_size": 6144, "num_hidden_layers": 2, "max_position_embeddings": 1048576,
        "num_attention_heads": 64, "q_lora_rank": 2048,
        "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048, "indexer_types": ["full", "shared"],
        "first_k_dense_replace": 1, "mlp_layer_types": ["dense", "sparse"], "intermediate_size": 12288,
        "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 2048, "n_shared_experts": 1,
        "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1,
        "rope_interleave": true, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"}, "num_nextn_predict_layers": 0,
        "eos_token_id": [154820], "quantization_config": FP8_BLOCK.clone()
    })
}

/// The geometry of GLM 5.3's default DFlash2 drafter (`incoai/GLM-5.3-DFlash2`
/// config.json), so GLM admission tests never read the shared HF home (#35).
pub fn glm5_dflash2_config() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "vocab_size": 154880,
        "hidden_size": 6144, "intermediate_size": 12288, "num_hidden_layers": 6,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "sliding_window": 2048,
        "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 154856, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [5, 19, 33, 47, 61, 75]}
    })
}

/// [`glm5_tensors`] with FP8 experts and BF16 attention weights, as the K4-MC checkpoint's original core has.
pub fn glm5_bf16_attention_tensors() -> Vec<Tensor> {
    let attention = |name: &str| name.contains(".self_attn.") && !name.contains(".indexer.");
    glm5_tensors(|name, n, k| fp8(name, n, k, None)).into_iter()
        .filter(|(name, ..)| !(attention(name) && name.ends_with(".weight_scale_inv")))
        .map(|(name, dtype, shape)| {
            let dtype = if attention(&name) { "BF16" } else { dtype };
            (name, dtype, shape)
        }).collect()
}

/// Every tensor serve-glm stages for `glm5_config`; `expert` supplies layer
/// 1's routed expert 0 (`model.layers.1.mlp.experts.0`).
pub fn glm5_tensors(expert: impl Fn(&str, usize, usize) -> Vec<Tensor>) -> Vec<Tensor> {
    let h = 6144;
    let mut out = vec![
        t("lm_head.weight", "BF16", &[64, h]),
        t("model.embed_tokens.weight", "BF16", &[64, h]),
        t("model.norm.weight", "BF16", &[h]),
    ];
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            out.push(t(format!("{p}.{norm}.weight"), "BF16", &[h]));
        }
        out.push(t(format!("{p}.self_attn.q_a_layernorm.weight"), "BF16", &[2048]));
        out.push(t(format!("{p}.self_attn.kv_a_layernorm.weight"), "BF16", &[512]));
        out.extend(fp8(&format!("{p}.self_attn.q_a_proj"), 2048, h, None));
        out.extend(fp8(&format!("{p}.self_attn.kv_a_proj_with_mqa"), 576, h, None));
        out.extend(fp8(&format!("{p}.self_attn.q_b_proj"), 64 * 256, 2048, None));
        out.extend(fp8(&format!("{p}.self_attn.kv_b_proj"), 64 * 448, 512, None));
        out.extend(fp8(&format!("{p}.self_attn.o_proj"), h, 64 * 256, None));
        if layer == 0 {
            out.extend(fp8(&format!("{p}.self_attn.indexer.wq_b"), 4096, 2048, None));
            out.extend(fp8(&format!("{p}.self_attn.indexer.wk"), 128, h, None));
            out.push(t(format!("{p}.self_attn.indexer.weights_proj.weight"), "BF16", &[32, h]));
            out.push(t(format!("{p}.self_attn.indexer.k_norm.weight"), "BF16", &[128]));
            out.push(t(format!("{p}.self_attn.indexer.k_norm.bias"), "BF16", &[128]));
            out.extend(fp8(&format!("{p}.mlp.gate_proj"), 12288, h, None));
            out.extend(fp8(&format!("{p}.mlp.up_proj"), 12288, h, None));
            out.extend(fp8(&format!("{p}.mlp.down_proj"), h, 12288, None));
        } else {
            out.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[256, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
            out.extend(fp8(&format!("{p}.mlp.shared_experts.gate_proj"), 2048, h, None));
            out.extend(fp8(&format!("{p}.mlp.shared_experts.up_proj"), 2048, h, None));
            out.extend(fp8(&format!("{p}.mlp.shared_experts.down_proj"), h, 2048, None));
            for (proj, n, k) in [("gate_proj", 2048, h), ("up_proj", 2048, h), ("down_proj", h, 2048)] {
                out.extend(expert(&format!("{p}.mlp.experts.0.{proj}"), n, k));
            }
        }
    }
    out
}

/// Compact, constructor-valid GLM weight geometry for CPU allocation tests.
/// Payloads remain sparse zeros until a test explicitly fills them.
pub fn glm5_compact_weights() -> (Value, Vec<Tensor>) {
    let mut config = glm5_config();
    for (key, value) in [("hidden_size", 256), ("num_attention_heads", 2),
        ("q_lora_rank", 256), ("kv_lora_rank", 128), ("qk_nope_head_dim", 64),
        ("v_head_dim", 128), ("index_n_heads", 2), ("intermediate_size", 512),
        ("n_routed_experts", 2), ("num_experts_per_tok", 2), ("moe_intermediate_size", 256)] {
        config[key] = json!(value);
    }
    let mut tensors = vec![t("lm_head.weight", "BF16", &[64, 256]),
        t("model.embed_tokens.weight", "BF16", &[64, 256]), t("model.norm.weight", "BF16", &[256])];
    for layer in 0..2 {
        let root = format!("model.layers.{layer}");
        for (leaf, width) in [("input_layernorm.weight", 256), ("post_attention_layernorm.weight", 256),
            ("self_attn.q_a_layernorm.weight", 256), ("self_attn.kv_a_layernorm.weight", 128)] {
            tensors.push(t(format!("{root}.{leaf}"), "BF16", &[width]));
        }
        for (leaf, n, k) in [("q_a_proj", 256, 256), ("kv_a_proj_with_mqa", 192, 256),
            ("q_b_proj", 256, 256), ("kv_b_proj", 384, 128), ("o_proj", 256, 256)] {
            tensors.extend(fp8(&format!("{root}.self_attn.{leaf}"), n, k, None));
        }
        if layer == 0 {
            tensors.extend(fp8(&format!("{root}.self_attn.indexer.wq_b"), 256, 256, None));
            tensors.extend(fp8(&format!("{root}.self_attn.indexer.wk"), 128, 256, None));
            tensors.push(t(format!("{root}.self_attn.indexer.weights_proj.weight"), "BF16", &[2, 256]));
            for leaf in ["weight", "bias"] {
                tensors.push(t(format!("{root}.self_attn.indexer.k_norm.{leaf}"), "BF16", &[128]));
            }
        } else {
            tensors.push(t(format!("{root}.mlp.gate.weight"), "BF16", &[2, 256]));
            tensors.push(t(format!("{root}.mlp.gate.e_score_correction_bias"), "F32", &[2]));
        }
        let (mlp, intermediate) = if layer == 0 { ("mlp", 512) } else { ("mlp.shared_experts", 256) };
        for (leaf, n, k) in [("gate_proj", intermediate, 256), ("up_proj", intermediate, 256),
            ("down_proj", 256, intermediate)] {
            tensors.extend(fp8(&format!("{root}.{mlp}.{leaf}"), n, k, None));
        }
        if layer == 1 {
            for expert in 0..2 {
                for leaf in ["gate_proj", "up_proj", "down_proj"] {
                    tensors.extend(fp8(&format!("{root}.mlp.experts.{expert}.{leaf}"), 256, 256, None));
                }
            }
        }
    }
    (config, tensors)
}

/// GLM 5.3 Flash's config with `layers` layers (KDA / MLA alternating, the
/// first dense).
pub fn glm5_flash_config(layers: usize) -> Value {
    json!({
        "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
        "quantization_config": FP8_BLOCK.clone(), "text_config": {
            "model_type": "glm5_next_text", "vocab_size": 64, "hidden_size": 4096, "num_hidden_layers": layers,
            "max_position_embeddings": 1048576,
            "layer_types": (0..layers).map(|l| if l % 2 == 1 { "deepseek_sparse_attention" } else { "linear_attention" })
                .collect::<Vec<_>>(),
            "mlp_layer_types": (0..layers).map(|l| if l == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>(),
            "intermediate_size": 12288, "n_routed_experts": 288, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "routed_scaling_factor": 2.5, "swiglu_limit": 10.0, "rms_norm_eps": 1e-5,
            "hc_mult": 4, "hc_sinkhorn_iters": 20, "mla_use_nope": true, "qk_rope_head_dim": 0,
            "num_attention_heads": 64, "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 256,
            "v_head_dim": 256, "index_topk": 2048, "index_kpool": 4, "index_kpool_always_select_tail": true,
            "eos_token_id": [154820],
            "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
                                   "gate_lower_bound": -5.0}}
    })
}

/// Minimal executable FP8 Flash package and step exports for admission fixtures.
pub fn write_glm5_flash_workspaces(root: &Path) -> std::path::PathBuf {
    let share = root.join("share");
    let package = root.join("lib/fp8/fp8-glmf");
    fs::create_dir_all(&share).unwrap();
    fs::create_dir_all(&package).unwrap();
    let layout = json!({"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":4096}]});
    fs::write(package.join("manifest.json"), json!({"layouts":{"tp1":layout,"tp2":layout}}).to_string()).unwrap();
    let programs: Vec<_> = ["mhc_post_pre", "kda", "kda_s16", "kda_s16t", "kda_w8",
        "kda_w8_s16", "kda_w8_s16t", "mla_producer", "o", "ffn_i2048",
        "ffn_i12288", "index_producer"].into_iter().flat_map(|name|
            ["m64", "m4096"].map(move |cap| format!("glmf_{name}_{cap}")))
        .chain(["glmf_mhc_pre", "glmf_sparse_mla_decode_m64", "glmf_sparse_mla_prefill_m4096",
            "glmf_index_topk_decode_m64", "glmf_index_topk_prefill_m4096",
            "glmf2_kda_w8_norm_m64", "glmf2_kda_output_rows_m64",
            "glmf2_kda_w8_norm_m4096", "glmf2_kda_output_rows_m4096",
            "glmf2_kda_w8_norm_expanded_m4096", "glmf2_kda_output_rows_expanded_m4096",
            "glmf2_kda_w8_m64", "glmf2_kda_w8_m4096",
            "glmf2_kda_w8_expanded_m4096"].map(str::to_string))
        .map(|name| json!({"name":name,"scratch_bytes_at_capacity":{"scratch":4096}})).collect();
    let path = share.join("PROGRAMS.json");
    fs::write(&path, json!({"capacities":{"max_context":131072},"programs":programs}).to_string()).unwrap();
    path
}

/// Qwen 3.8 Flash Next's config with `layers` layers (every fourth full attention).
pub fn qwen4_config(layers: usize) -> Value {
    json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
        "quantization_config": exl3_compact(4), "text_config": {
            "model_type": "qwen4_exp_text", "vocab_size": 64, "hidden_size": 2560, "num_hidden_layers": layers,
            "max_position_embeddings": 262144,
            "layer_types": (0..layers).map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
                .collect::<Vec<_>>(),
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640, "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 320,
            "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4, "eos_token_id": 248044, "output_gate_type": "sigmoid",
            "mtp_num_hidden_layers": 0}
    })
}

/// TP1 EXL3 capacity manifests in the installed lib tree; returns PROGRAMS.json.
pub fn write_qwen4_exl3_capacities(dir: &Path, tiers: &str) -> std::path::PathBuf {
    let share = dir.join("share");
    for capacity in crate::placement::inventory::exl3_capacities(4096) {
        let path = dir.join("lib/exl3").join(format!("exl3-qwen4-k{tiers}")).join(format!("rtx-tp1/m{capacity}"));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&json!({
            "capacity": capacity, "hidden": 2560, "experts": 512, "intermediate": 640, "top_k": 10,
            "output_dtype": "fp32", "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 8, "zero_on_create": false}}
        })).unwrap()).unwrap();
    }
    let programs = share.join("PROGRAMS.json");
    fs::create_dir_all(&share).unwrap();
    fs::write(&programs, b"{}").unwrap();
    programs
}

/// The coordinator EXL3 capacity manifests Muse onboarding reads (rtx-tp1 and
/// rtx-tp2 of `exl3-muse-k45`, F32 out) under `share/exl3`, beside a
/// PROGRAMS.json the fixture writes too; returns that PROGRAMS.json.
pub fn write_muse_exl3_capacities(dir: &Path) -> std::path::PathBuf {
    let share = dir.join("share");
    for (layout, intermediate) in [("rtx-tp1", 4096), ("rtx-tp2", 2048)] {
        for capacity in crate::placement::inventory::exl3_capacities(4096) {
            let path = share.join("exl3/exl3-muse-k45").join(format!("{layout}/m{capacity}"));
            fs::create_dir_all(&path).unwrap();
            fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&json!({
                "capacity": capacity, "hidden": 4096, "experts": 256, "intermediate": intermediate, "top_k": 8,
                "bits": [4, 5], "output_dtype": "fp32", "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32},
                "buffers": {"scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 4096 * 8,
                    "zero_on_create": false}}
            })).unwrap()).unwrap();
        }
    }
    let programs = share.join("PROGRAMS.json");
    if !programs.exists() { fs::write(&programs, b"{}").unwrap(); }
    programs
}

/// Every Qwen routed expert of every layer as complete EXL3 projections at
/// `bits`, a BF16 router per layer, and the storage map.
pub fn qwen4_exl3(layers: usize, bits: usize) -> (Vec<Tensor>, Value) {
    let mut out = Vec::new();
    let mut projections = Vec::new();
    for layer in 0..layers {
        out.push(t(format!("model.language_model.layers.{layer}.mlp.gate.weight"), "BF16", &[512, 2560]));
        for expert in 0..512 {
            for (proj, n, k) in [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)] {
                let name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}");
                out.extend(exl3(&name, n, k, bits));
                projections.push((name, bits, k, n));
            }
        }
    }
    (out, exl3_manifest(&exl3_compact(bits), &projections))
}

/// HF block-FP8 quantization (`quant_method: fp8`, 128x128 blocks).
pub static FP8_BLOCK: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    json!({"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]})
});

/// The compact `quantization_config` of a GPTQModel EXL3 publication.
pub fn exl3_compact(bits: usize) -> Value {
    json!({"bits": bits as f64, "checkpoint_format": "exl3", "codebook": "mcg", "desc_act": false, "format": "exl3",
           "group_size": -1, "method": "exl3", "out_scales": "auto", "pack_dtype": "int32", "quant_method": "exl3"})
}

/// `quantize_config.json`: the compact fields plus the storage map of every
/// projection (name, bits, input K, output N).
pub fn exl3_manifest(compact: &Value, projections: &[(String, usize, usize, usize)]) -> Value {
    let marker = compact["codebook"].as_str().unwrap_or("mcg");
    let mut manifest = compact.clone();
    let storage: serde_json::Map<String, Value> = projections
        .iter()
        .map(|(name, bits, k, n)| {
            // Rates are independent of the marker and may be fractional.
            let rate = cuteafd_loader_io::formats::exl3_storage::bits_per_weight(*bits);
            let bits_per_weight = if rate.fract() == 0.0 { json!(rate as usize) } else { json!(rate) };
            let mut entry = json!({"quant_format": "exl3", "bits_per_weight": bits_per_weight, "stored_tensors": {
                format!("{name}.trellis"): {"torch_dtype": "int16", "shape": [k / 16, n / 16,
                    cuteafd_loader_io::formats::exl3_storage::trellis_width(*bits)]},
                format!("{name}.suh"): {"torch_dtype": "float16", "shape": [k]},
                format!("{name}.svh"): {"torch_dtype": "float16", "shape": [n]},
                format!("{name}.{marker}"): {"torch_dtype": "int32", "shape": []}}});
            // FITQ entries name their width's code and store the per-output row scale.
            // FITQ formats 2 and 3 store the signs in rows of their rotation width (128 here) and repeat it.
            if marker == "fitq" {
                let srow_dtype = if compact.get(FITQ_FORMAT_KEY).and_then(Value::as_u64) == Some(FITQ_FORMAT_F32) {
                    "float32"
                } else {
                    "float16"
                };
                entry["codebook"] = json!(cuteafd_loader_io::Exl3Codebook::Fitq.native_name(*bits));
                entry["stored_tensors"][format!("{name}.fitq_srow")] = json!({"torch_dtype": srow_dtype, "shape": [n]});
                entry["stored_tensors"][format!("{name}.suh")]["shape"] = json!([k / 128, 128]);
                entry["stored_tensors"][format!("{name}.svh")]["shape"] = json!([n / 128, 128]);
                entry["rotation"] = json!({"input": 128, "output": 128});
            }
            (name.clone(), entry)
        })
        .collect();
    manifest["tensor_storage"] = Value::Object(storage);
    if marker == "fitq" && manifest.get(FITQ_FORMAT_KEY).is_none() {
        manifest[FITQ_FORMAT_KEY] = json!(FITQ_FORMAT_ROTATION);
    }
    manifest
}

pub fn write_quantize_config(dir: &Path, manifest: &Value) {
    fs::write(dir.join("quantize_config.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
}

/// The fixed official V4.1 header contract over sparse payloads, split into its
/// 48 required shard names. This never reads HF_HOME or allocates tensor data.
pub fn write_v41_snapshot(dir: &Path) {
    write_v41_snapshot_format(dir, false, None);
}

/// ModelOpt's calibrated W4A4 expert headers with the official non-expert tensors.
pub fn write_v41_nvfp4_snapshot(dir: &Path) {
    write_v41_snapshot_format(dir, true, None);
}

/// Raw routed-only EXL3 publication, with source-precision draft experts.
pub fn write_v41_exl3_snapshot(dir: &Path, bits: usize) {
    assert!((2..=5).contains(&bits));
    write_v41_snapshot_format(dir, false, Some(bits));
}

/// Routed-expert width keys of a V4.1 checkpoint quantized to EXL3 throughout, after the two
/// published DeepSeek-V4.1-Flash-1214 ones; attention and shared experts are K5 in the target,
/// the drafter's own width in the drafter, the head K6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V41Exl3Quant { pub name: &'static str, pub backbone: fn(usize) -> usize, pub draft: usize }
/// Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw.
pub const V41_EXL3_MIN: V41Exl3Quant = V41Exl3Quant { name: "min",
    backbone: |layer| if (18..=25).contains(&layer) { 25 } else { 3 }, draft: 4 };
/// Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000.
pub const V41_EXL3_MAX: V41Exl3Quant = V41Exl3Quant { name: "max", backbone: |_| 25, draft: 3 };

fn official_v41_tensors() -> Vec<Tensor> {
    let templates: Vec<Value> = serde_json::from_str(include_str!(
        "../../../cuteafd-loader/src/families/deepseek_v41/official-v41-tensors.json")).unwrap();
    templates.iter().flat_map(|template| {
        let mut names = vec![template["pattern"].as_str().unwrap().to_owned()];
        for axis in template["axes"].as_array().unwrap() {
            names = names.into_iter().flat_map(|name| axis.as_array().unwrap().iter()
                .map(move |i| name.replacen("{}", &i.to_string(), 1))).collect();
        }
        let dtype = ["BF16", "F32", "I8", "F8_E4M3", "F8_E8M0"].into_iter()
            .find(|dtype| template["dtype"] == *dtype).expect("official dtype");
        let shape = template["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect::<Vec<_>>();
        names.into_iter().map(move |name| (name, dtype, shape.clone()))
    }).collect()
}

/// The stored tensors of `quant`, in the published names, dtypes and shapes.
pub fn v41_exl3_tensors(quant: V41Exl3Quant) -> Vec<Tensor> {
    let mut out = Vec::new();
    for (name, dtype, shape) in official_v41_tensors() {
        if name.contains(".engram.embed.") || name.ends_with(".scale") || name.starts_with("mtp.") && name.ends_with(".bias_vl") {
            continue;
        }
        let layer = name.split('.').nth(1).and_then(|layer| layer.parse::<usize>().ok());
        let draft = name.starts_with("mtp.");
        let stem = name.strip_suffix(".weight").unwrap_or(&name);
        if name.contains(".ffn.experts.") {
            let (n, k) = if stem.ends_with(".w2") { (5120, 2304) } else { (2304, 5120) };
            out.extend(exl3_mul1(stem, n, k, if draft { quant.draft } else { (quant.backbone)(layer.unwrap()) }));
        } else if name == "head.weight" || dtype == "F8_E4M3" && !name.contains(".engram.") {
            let bits = if draft { quant.draft } else if name == "head.weight" || name.contains(".indexer.") { 6 } else { 5 };
            if stem.ends_with(".wo_a") {
                for group in 0..8 { out.extend(exl3_mul1(&format!("{stem}.slice.{group}"), shape[0] / 8, shape[1], bits)); }
            } else { out.extend(exl3_mul1(stem, shape[0], shape[1], bits)); }
        } else {
            let half = name.contains(".engram.wkv.") || name.contains(".ffn.gate.") && !name.ends_with("_vl")
                || name.contains(".attn.compressor.w") || name.contains(".attn.indexer.w")
                || name.contains(".confidence_head.") || name.contains(".markov_head.head.");
            let stored = name.replace(".markov_head.embed.", ".markov_head.markov_w1.")
                .replace(".markov_head.head.", ".markov_head.markov_w2.");
            if name.ends_with(".attn.compressor.norm.weight") {
                let ratio = if layer == Some(20) { 1 } else { 2 };
                out.push(t(name.replace(".norm.weight", ".ape"), "F32", &[ratio, 512]));
            }
            out.push((stored, if half { "F16" } else { dtype }, shape));
        }
    }
    out
}

pub fn v41_exl3_shard(name: &str) -> String {
    let shard = name.strip_prefix("layers.").map_or(40, |rest| rest.split('.').next().unwrap().parse::<usize>().unwrap());
    format!("model-{:05}-of-00041.safetensors", shard + 1)
}

pub fn v41_exl3_config(quant: V41Exl3Quant) -> Value {
    let mut config: Value = serde_json::from_str(include_str!(
        "../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
    let original = config["quantization_config"].take();
    config["quantization_config"] = json!({"quant_method": "exl3", "version": "1.7.1", "head_bits": 6,
        "calibration": {"rows": 250, "cols": 2048}, "out_scales": "auto", "codebook": "mul1",
        "original_quantization_config": original, "mtp_bits": quant.draft,
        "avg_bits": if quant.draft == 4 { 2.92 } else { 2.53 }});
    config
}

fn write_sharded(dir: &Path, config: &Value, shards: &std::collections::BTreeMap<String, Vec<Tensor>>) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
    let mut weight_map = serde_json::Map::new();
    for (shard, tensors) in shards {
        for (name, ..) in tensors { weight_map.insert(name.clone(), json!(shard)); }
        write_safetensors(&dir.join(shard), tensors);
    }
    fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&json!({"weight_map": weight_map})).unwrap()).unwrap();
}

/// The published `quantization_config.json`: every EXL3 module of the checkpoint, the drafter's included.
fn v41_exl3_module_map(config: &Value, shards: &std::collections::BTreeMap<String, Vec<Tensor>>) -> Value {
    use cuteafd_loader_io::formats::exl3_storage::EXL3_K2P5;
    let mut modules = Vec::new();
    for (name, _, shape) in shards.values().flatten() {
        let Some(stem) = name.strip_suffix(".trellis") else { continue };
        let bits = if shape[2] == 40 { EXL3_K2P5 } else { shape[2] / 16 };
        modules.push((stem.to_owned(), bits, shape[0] * 16, shape[1] * 16));
    }
    let mut compact = config["quantization_config"].clone();
    let average = compact.as_object_mut().unwrap().remove("avg_bits").unwrap();
    compact["bits"] = average;
    exl3_manifest(&compact, &modules)
}

/// `quant`'s snapshot: one shard per target layer, then everything else.
pub fn write_v41_full_exl3_snapshot(dir: &Path, quant: V41Exl3Quant) {
    header_templates::snapshot_with_source(dir, &format!("v41-full-exl3-{}", quant.name), include_bytes!("testing.rs"), |root| {
        let mut shards = std::collections::BTreeMap::<String, Vec<Tensor>>::new();
        for tensor in v41_exl3_tensors(quant) {
            shards.entry(v41_exl3_shard(&tensor.0)).or_default().push(tensor);
        }
        let config = v41_exl3_config(quant);
        write_sharded(root, &config, &shards);
        fs::write(root.join("quantization_config.json"), serde_json::to_vec(&v41_exl3_module_map(&config, &shards)).unwrap()).unwrap();
    });
}

/// The official checkpoint's Engram shards (47 and 48), all an Engram source needs on disk.
pub fn write_v41_engram_source(dir: &Path) {
    let config: Value = serde_json::from_str(include_str!(
        "../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
    let mut shards = std::collections::BTreeMap::<String, Vec<Tensor>>::new();
    for tensor in official_v41_tensors().into_iter().filter(|(name, ..)| name.contains(".engram.")) {
        let shard = if tensor.0.starts_with("layers.1.") { 47 } else { 48 };
        shards.entry(format!("model-{shard:05}-of-00048.safetensors")).or_default().push(tensor);
    }
    write_sharded(dir, &config, &shards);
}

/// A hub cache holding `quant` and the pinned Engram source; returns `quant`'s snapshot.
pub fn write_v41_exl3_hub(home: &Path, quant: V41Exl3Quant) -> std::path::PathBuf {
    use cuteafd_core::launch_settings::{V41_ENGRAM, V41_ENGRAM_REVISION};
    let source = home.join("hub").join(format!("models--{}", V41_ENGRAM.replace('/', "--"))).join("snapshots").join(V41_ENGRAM_REVISION);
    write_v41_engram_source(&source);
    let snapshot = home.join("hub/models--fixture--v41-exl3").join("snapshots").join(quant.name);
    write_v41_full_exl3_snapshot(&snapshot, quant);
    snapshot
}

/// Manifest-only native segment inventory for synthetic planner snapshots.
pub fn native_segment_programs() -> Vec<Value> {
    let mut segment_programs = Vec::new();
    for (family, geometry) in [("v41", cuteafd_core::ExpertGeometry::DEEPSEEK_V41),
        ("dsv4f", cuteafd_core::ExpertGeometry::DEEPSEEK_V4_FLASH), ("dsv4p", cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO)] {
        let mut widths = std::collections::BTreeSet::new();
        for world in 2..=8 {
            widths.extend(cuteafd_core::tp_units::native_spark_artifacts(geometry.hidden as usize,
                geometry.intermediate as usize, world).unwrap().into_iter().map(|a| a.logical));
        }
        for width in widths {
            segment_programs.push(json!({"name":format!("native_experts_{family}_w{width}_segments"),
                "capacity_rows":8192,"pointers":[],"scalars":[{"type":"int32"}],
                "geometry":{"max_rows":8192,"row_addresses":true,"hidden":geometry.hidden,
                    "intermediate":width,"experts":geometry.experts,"topk":geometry.topk},
                "scratch_bytes_at_capacity":{"meta":4096,"pair_row":196608,"pair_pos":196608,
                    "act":width*128,"grouped_routing":196608,"grouped_route":196608,
                    "partial":8192u64*u64::from(geometry.topk)*u64::from(geometry.hidden)*4}}));
        }
    }
    segment_programs
}

pub fn append_native_segment_programs(manifest: &mut Value) {
    let object = manifest.as_object_mut().expect("fixture manifest object");
    let programs = object.entry("programs").or_insert_with(|| json!([])).as_array_mut().unwrap();
    for entry in native_segment_programs() {
        if !programs.iter().any(|old| old["name"] == entry["name"]) { programs.push(entry); }
    }
}

/// Bounded synthetic published allocation inputs, not performance estimates.
pub fn write_v41_workspaces(dir: &Path) -> std::path::PathBuf {
    let share = dir.join("share");
    fs::create_dir_all(share.join("V41_EXPERT_WORKSPACES")).unwrap();
    let programs = share.join("PROGRAMS.json");
    fs::write(&programs, serde_json::to_vec(&json!({"programs":native_segment_programs()})).unwrap()).unwrap();
    for ranks in [1, 2] {
        let role = if ranks == 1 { "rtx_backbone" } else { "rtx_tp2" };
        for format in ["mxfp4", "nvfp4"] {
            let manifest = json!({"role":role, "decode_capacities":[1,16,64], "geometry":{"hidden":5120,
                "intermediate":2304/ranks,"kernel_intermediate":2304/ranks,
                "experts":384,"topk":6}, "variants":([1,16,64,256,1024,4096].map(|c|
                    json!({"capacity_rows":c,"core_scratch_nbytes":if c==16 {99999}else{c*7}})))});
            fs::write(share.join("V41_EXPERT_WORKSPACES").join(format!("{format}_{role}.json")),
                serde_json::to_vec(&manifest).unwrap()).unwrap();
        }
    }
    let matrices = [(5120,1152),(1152,5120),(5120,1280),(1280,32768),
        (32768,8192),(8192,5120),(5120,2304),(2304,5120),(5120,512),
        (1280,4096),(6144,25600),(15360,5120)];
    let mut variants = Vec::new();
    for (k, n) in matrices {
        let narrow = k == 5120 && matches!(n, 1280 | 512);
        for c in [1,16,64,80,256,1024,4096] {
            let single_decode = narrow && matches!(c, 1 | 16 | 80);
            variants.push(json!({"capacity":c,"input_dim":k,
                "output_dim":n,"label":format!("matrix_{k}_{n}_m{c}"),"scratch_bytes":c+1,
                "expected_m":if single_decode || (!narrow && c<=80) {16} else {c},
                "split_k_slices":if single_decode {4} else {1},
                "all_rows":single_decode || (!narrow && c<=80), "decode_only":false}));
            if narrow && matches!(c, 64 | 256) {
                variants.push(json!({"capacity":c,"input_dim":k,
                    "output_dim":n,"label":format!("matrix_{k}_{n}_m{c}_decode"),"scratch_bytes":c+257,
                    "expected_m":16,"split_k_slices":4,"all_rows":true,"decode_only":true}));
            }
        }
    }
    fs::write(share.join("V41_FP8_AOT.json"), serde_json::to_vec(&json!({"variants":variants})).unwrap()).unwrap();
    fs::write(share.join("V41_EXPERT_AOT.json"), serde_json::to_vec(&json!({
        "role":"coordinator","input_format":"bf16","geometry":{"hidden":5120,
            "intermediate":2304,"kernel_intermediate":2304,"experts":128,"topk":3},
        "variants":([16,40,80,256].map(|c|json!({"capacity_rows":c,"core_scratch_nbytes":c*7})))
    })).unwrap()).unwrap();
    programs
}

/// The dense programs the V4.1 EXL3 export ships (`V41_SHAPES` of export_b12x_dense_trellis_k6_aot.py):
/// `(input, output, sharded side)` with the width keys each is exported at. Listed, not derived from the
/// planner's layouts, so a geometry the planner asks for by mistake is missing here.
const V41_DENSE_TRELLIS: &[(&[usize], &[(usize, usize, usize)])] = &[
    (&[6], &[(5120, 129280, 1), (5120, 64640, 1), (1280, 4096, 1)]),
    (&[5, 4, 3], &[(5120, 1280, 1), (5120, 512, 1), (1280, 32768, 1), (4096, 1024, 1), (8192, 5120, 1),
        (5120, 2304, 1), (2304, 5120, 1)]),
    // The target's shared experts in halves on two RTX; the drafter's main projection.
    (&[5], &[(5120, 1152, 1), (1152, 5120, 2)]),
    (&[4, 3], &[(15360, 5120, 1)]),
];

/// V4.1's own prefill and `wo_a` programs (`V41_PROGRAMS` of the same exporter).
const V41_OWN_PROGRAMS: &str = "v41_h128_ingress_bf16 v41_mul1_unpack_k3_s1 v41_mul1_unpack_k4_s1 v41_mul1_unpack_k5_s1
    v41_mul1_unpack_k5_s2 v41_mul1_unpack_k6_s1 v41_prefill_a16_k3_s1_bf16 v41_prefill_a16_k4_s1_bf16 v41_prefill_a16_k5_s1_bf16
    v41_prefill_a16_k5_s2_bf16 v41_prefill_a16_k5_wo_a v41_prefill_a16_k6_s1_bf16 v41_prefill_unpacked_bf16 v41_staged_ingress
    v41_wo_a_decode_k3_s8 v41_wo_a_decode_k4_s8 v41_wo_a_decode_k5_s8 v41_wo_a_ingress_bf16 v41_wo_a_staged_ingress";

/// Synthetic EXL3 packages beside [`write_v41_workspaces`]' manifest: the exported dense program list, and
/// the routed `packages` (name, experts, top-k) for one and two RTX. Buffer extents follow the MUL1
/// exporter's shapes; they stand in for packages no export has built yet. The target's decode capacities
/// sum FC1 inside the kernel: it splits its input at half width and needs next to no FC1 scratch.
pub fn write_v41_exl3_packages(programs: &Path, packages: &[(&str, usize, usize)]) {
    let mut manifest: Value = serde_json::from_slice(&fs::read(programs).unwrap()).unwrap();
    let chains = V41_DENSE_TRELLIS.iter().flat_map(|(widths, shapes)| widths.iter()
        .flat_map(move |&bits| shapes.iter().map(move |&(k, n, side)| (([n, k], side, bits, "mul1"), matches!(n, 129280 | 64640)))));
    let (mut policies, mut entries) = (Vec::new(), std::collections::BTreeMap::new());
    let mut own = V41_OWN_PROGRAMS.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    let scalars = |count: usize| (0..count).map(|_| json!({"type": "int32"})).collect::<Vec<_>>();
    let pointers = |names: &[&str]| names.iter().map(|name| json!({"name": name})).collect::<Vec<_>>();
    for (([n, k], side, bits, book), head) in chains {
        let dtype = if head { "f32" } else { "bf16" };
        let (input, core, output) = (format!("trellis_input_k{k}_bf16"), format!("trellis_k{k}_n{n}_s{side}_{book}_k{bits}"),
            format!("trellis_output_n{n}_{dtype}"));
        // Every matrix but a `wo_a` slice also has a fused decode program.
        if k != 4096 { own.push(format!("v41_mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}")); }
        policies.push(json!({"shape": core, "input_features": k, "output_features": n, "sharded_side": side, "bits": bits,
            "codebook": book, "native_program": core, "native_input": input, "output_program": output}));
        entries.insert(input, json!({"scalars": scalars(2), "pointers": pointers(&["input", "suh", "rotated", "input_block_scales"]),
            "geometry": {"features": k, "input_dtype": "bf16", "max_rows": 4096}, "scratch_bytes_at_capacity": {}}));
        entries.insert(output, json!({"scalars": scalars(2), "pointers": pointers(&["input", "svh", "output"]),
            "geometry": {"features": n, "output_dtype": dtype, "max_rows": 4096}, "scratch_bytes_at_capacity": {}}));
        entries.insert(core, json!({"scalars": scalars(3),
            "pointers": pointers(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
            "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": bits, "codebook": book,
                "sharded_side": side, "rotation_count": 1, "max_rows": 4096, "split_k_blocks": 8, "splits": k.div_ceil(1024),
                "ctas_per_sm": 4},
            "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4}}));
    }
    manifest["families"]["dense_trellis_k6"] = json!({"abi_version": 1, "row_policies": policies, "v41_programs": own});
    let list = manifest["programs"].as_array_mut().unwrap();
    // Fused V4.1 MUL1 decode programs must record capacity_rows=128 and geometry.exact_row_cap=128 (#912 Stage 1).
    list.extend(own.iter().map(|name| {
        if name.starts_with("v41_mul1_decode_") {
            json!({"name": format!("dense_trellis_k6_{name}"), "capacity_rows": 128,
                "geometry": {"exact_row_cap": 128}})
        } else {
            json!({"name": format!("dense_trellis_k6_{name}")})
        }
    }));
    for (name, mut entry) in entries {
        entry["name"] = json!(format!("dense_trellis_k6_{name}"));
        entry["capacity_rows"] = json!(4096);
        list.push(entry);
    }
    fs::write(programs, serde_json::to_vec(&manifest).unwrap()).unwrap();
    for &(package, experts, top_k) in packages {
        for (world, capacity) in [1, 2].into_iter().flat_map(|world| cuteafd_core::EXL3_CAPACITIES.map(|c| (world, c as usize))) {
            let (routes, width) = (capacity * top_k, 2304 / world);
            let mut buffers = serde_json::Map::new();
            let (split, fc1_scratch, fc2_scratch) = if top_k == 6 && capacity <= 128 {
                let (split, aligned) = (if width <= 1152 { 2 } else { 1 }, |bytes: usize| bytes.next_multiple_of(256));
                (split, 16, aligned(2 * aligned(routes * 4) + aligned(routes * 64) + routes * (2 * split + 81) * 4))
            } else { (1, routes.min(1024) * 48128, routes.min(1024) * 48128) };
            for (name, dtype, bytes) in [("rotation_gate", "f16", routes * 5120 * 2), ("rotation_up", "f16", routes * 5120 * 2),
                ("fc1", "f16", split * routes * width * 4), ("activated", "f16", routes * width * 2), ("output", "f32", capacity * 5120 * 4),
                ("fc1_scratch", "f32", fc1_scratch), ("fc2_scratch", "f32", fc2_scratch)] {
                buffers.insert(name.into(), json!({"allocation": name, "dtype": dtype, "bytes": bytes, "zero_on_create": false}));
            }
            let dir = programs.parent().unwrap().join(format!("exl3/{package}/rtx-tp{world}/m{capacity}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&json!({"codebook": "mul1", "capacity": capacity, "hidden": 5120,
                "experts": experts, "intermediate": width, "top_k": top_k, "trellis_lut": {"bytes": 32}, "buffers": buffers})).unwrap()).unwrap();
        }
    }
}

/// The routed packages [`V41_EXL3_MIN`] and [`V41_EXL3_MAX`] run: target and drafter.
pub const V41_EXL3_PACKAGES: [(&str, usize, usize); 2] = [("exl3-v41-k2p53-mul1", 384, 6), ("exl3-v41_dspark-k34-mul1", 128, 3)];

fn write_v41_snapshot_format(dir: &Path, nvfp4: bool, exl3_bits: Option<usize>) {
    let key = format!("v41-headers-v1-{nvfp4}-{exl3_bits:?}");
    header_templates::snapshot(dir, &key, |root| write_v41_snapshot_uncached(root, nvfp4, exl3_bits));
}

fn write_v41_snapshot_uncached(dir: &Path, nvfp4: bool, exl3_bits: Option<usize>) {
    let mut config: Value = serde_json::from_str(include_str!(
        "../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
    if nvfp4 {
        let layers: serde_json::Map<String, Value> = (0..40).map(|layer|
            (format!("layers.{layer}.ffn.experts"), json!({"group_size":16,"quant_algo":"NVFP4"}))).collect();
        config["quantization_config"] = json!({
            "quant_method":"fp8", "quant_algo":"MIXED_PRECISION", "moe_quant_algo":"NVFP4",
            "expert_dtype":"fp4", "activation_scheme":"dynamic", "group_size":16,
            "scale_fmt":"ue8m0", "weight_block_size":[32,32], "kv_cache_quant_algo":null,
            "ignore":["*.attn.*","*.ffn.shared_experts.*","head","mtp.*"],
            "producer":{"name":"modelopt","version":"fixture"}, "quantized_layers":layers,
            "config_groups":{"group_0":{"targets":["Linear"],
                "weights":{"dynamic":false,"group_size":16,"num_bits":4,"type":"float"},
                "input_activations":{"dynamic":false,"group_size":16,"num_bits":4,"type":"float"}}}
        });
    }
    if let Some(bits) = exl3_bits {
        let native = config["quantization_config"].clone();
        config["quantization_config"] = json!({"quant_method":"exl3","bits":bits,
            "codebook":"mcg","mtp_experts":"source","mtp_experts_start_layer":40,
            "weight_block_size":[32,32],"non_routed_quantization":{
                "quant_method":"deepseek_v4_fp8","fmt":"e4m3",
                "activation_scheme":native["activation_scheme"],"scale_fmt":native["scale_fmt"],
                "weight_block_size":native["weight_block_size"],"expert_dtype":"fp4"}});
    }
    let templates: Vec<Value> = serde_json::from_str(include_str!(
        "../../../cuteafd-loader/src/families/deepseek_v41/official-v41-tensors.json")).unwrap();
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let mut shards: Vec<Vec<Tensor>> = vec![vec![]; 48];
    let mut weight_map = serde_json::Map::new();
    let mut index = 0;
    for template in templates {
        let mut names = vec![template["pattern"].as_str().unwrap().to_owned()];
        for axis in template["axes"].as_array().unwrap() {
            names = names.into_iter().flat_map(|name| axis.as_array().unwrap().iter()
                .map(move |i| name.replacen("{}", &i.to_string(), 1))).collect();
        }
        let dtype = match template["dtype"].as_str().unwrap() {
            "BF16" => "BF16", "F32" => "F32", "I8" => "I8",
            "F8_E4M3" => "F8_E4M3", "F8_E8M0" => "F8_E8M0",
            other => panic!("unexpected official dtype {other}"),
        };
        let shape = template["shape"].as_array().unwrap().iter()
            .map(|n| n.as_u64().unwrap() as usize).collect::<Vec<_>>();
        for name in names {
            let tensors = if let Some(bits) = exl3_bits.filter(|_| name.starts_with("layers.") && name.contains(".ffn.experts.")) {
                if name.ends_with(".scale") { continue; }
                let prefix = name.strip_suffix(".weight").expect("official expert weight");
                let (n,k) = if prefix.ends_with(".w2") { (5120,2304) } else { (2304,5120) };
                exl3(prefix,n,k,bits)
            } else if nvfp4 && name.starts_with("layers.") && name.contains(".ffn.experts.") {
                if name.ends_with(".scale") { continue; }
                let prefix = name.strip_suffix(".weight").expect("official expert weight");
                let (n,k) = if prefix.ends_with(".w2") { (5120,2304) } else { (2304,5120) };
                self::nvfp4(prefix,n,k)
            } else { vec![(name,dtype,shape.clone())] };
            for tensor in tensors {
                let shard = index % 48;
                weight_map.insert(tensor.0.clone(), json!(format!("model-{:05}-of-00048.safetensors", shard + 1)));
                shards[shard].push(tensor);
                index += 1;
            }
        }
    }
    assert_eq!(index, 96085 + if nvfp4 || exl3_bits.is_some() { 40*384*3*2 } else { 0 });
    for (shard, tensors) in shards.iter().enumerate() {
        write_safetensors(&dir.join(format!("model-{:05}-of-00048.safetensors", shard + 1)), tensors);
    }
    fs::write(dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":weight_map})).unwrap()).unwrap();
}

/// Kimi K3's release `config.json` (vision and tokenizer fields elided).
pub fn kimi_k3_config() -> Value {
    let full: Vec<usize> = (1..=23).map(|i| 4 * i).chain([93]).collect();
    let kda: Vec<usize> = (1..=93).filter(|l| !full.contains(l)).collect();
    let linear = json!({"full_attn_layers": full, "kda_layers": kda, "gate_lower_bound": -5.0,
        "head_dim": 128, "num_heads": 96, "short_conv_kernel_size": 4, "use_full_rank_gate": true});
    let mut text = json!({
        "model_type": "kimi_linear", "architectures": ["KimiLinearForCausalLM"],
        "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0, "attn_res_block_size": 12,
        "first_k_dense_replace": 1, "hidden_act": "situ", "hidden_size": 7168, "intermediate_size": 33792,
        "kv_lora_rank": 512, "latent_moe_use_norm": true, "max_position_embeddings": 1048576,
        "mla_use_nope": true, "mla_use_output_gate": true, "moe_intermediate_size": 3072, "moe_layer_freq": 1,
        "moe_renormalize": true, "moe_router_activation_func": "sigmoid", "num_attention_heads": 96,
    });
    let more = json!({
        "num_expert_group": 1, "num_experts": 896, "num_experts_per_token": 16, "num_hidden_layers": 93,
        "num_key_value_heads": 96, "num_nextn_predict_layers": 0, "num_shared_experts": 2, "q_lora_rank": 1536,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "rms_norm_eps": 1e-5, "routed_expert_hidden_size": 3584,
        "routed_scaling_factor": 1.0, "tie_word_embeddings": false, "topk_group": 1, "topk_method": "noaux_tc",
        "use_grouped_topk": true, "v_head_dim": 128, "vocab_size": 163840, "eos_token_id": 163586,
    });
    for (key, value) in more.as_object().unwrap() { text[key] = value.clone(); }
    text["linear_attn_config"] = linear;
    json!({
        "architectures": ["KimiK3ForConditionalGeneration"], "model_type": "kimi_k3",
        "tie_word_embeddings": false,
        "quantization_config": {"bits": 2.0, "checkpoint_format": "exl3", "format": "exl3", "quant_method": "exl3"},
        "text_config": text,
        "vision_config": {
            "vt_hidden_size":1024,"vt_num_hidden_layers":27,"vt_num_attention_heads":12,
            "qkv_hidden_size":1536,"vt_intermediate_size":4096,"patch_size":14,
            "init_pos_emb_height":64,"init_pos_emb_width":64,"init_pos_emb_time":4,
            "mm_hidden_size":1024,"text_hidden_size":7168,"activation_func":"gelu_pytorch_tanh",
            "norm_type":"rmsnorm","mlp_type":"mlp2","pos_emb_type":"divided_fixed",
            "pos_emb_interpolation_mode":"bilinear","merge_type":"sd2_tpool",
            "mm_projector_type":"patchmergerv2","projector_hidden_act":"gelu",
            "attn_bias":false,"linear_bias":false,"patch_embed_proj_bias":false,
            "merge_kernel_size":[2,2],"projector_ln_eps":1e-5},
    })
}

/// Muse Spark Open 816B-A42B `config.json` (meta-models rev 0fb02478) as an
/// EXL3 K4 + Core-K6 publication declares it; towers trimmed to their types.
pub fn muse_spark_config() -> Value {
    let layers = 62;
    let full = |l: usize| (layers - 1 - l) % 4 == 0;
    let text = json!({
        "model_type": "muse_spark_text", "attention_bias": false, "attention_dropout": 0.0,
        "bos_token_id": 200000, "eos_token_id": 200001, "pad_token_id": 200018,
        "final_logit_softcapping": 20.0, "head_dim": 64, "hidden_act": "silu", "hidden_size": 8192,
        "initializer_range": 0.02, "intermediate_size": 16384,
        "layer_rope_theta": (0..layers).map(|l| if full(l) { json!(0) } else { json!(500000.0) }).collect::<Vec<_>>(),
        "layer_types": (0..layers).map(|l| if full(l) { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
        "max_position_embeddings": 1048576, "mlp_layer_types": vec!["sparse"; layers],
        "moe_hidden_size": 4096, "moe_intermediate_size": 4096, "num_attention_heads": 128,
        "num_experts_per_tok": 8, "num_hidden_layers": layers, "num_key_value_heads": 16,
        "num_local_experts": 256, "num_shared_experts": 0, "output_multiplier": 0.17677669529663687,
        "post_norm_eps": 1e-8, "qk_scale_factor": 5.4730064863875, "residual_gate_temperature": 0.3,
        "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "routed_scaling_factor": 1.0, "sliding_window": 2048, "tie_word_embeddings": false,
        "use_cache": true, "vocab_size": 202048,
    });
    json!({
        "architectures": ["MuseSparkForConditionalGeneration"], "model_type": "muse_spark",
        "audio_token_id": 200038, "image_token_id": 200092, "video_token_id": 200091, "dtype": "bfloat16",
        "quantization_config": {"bits": 4.0, "core_bits": 6.0, "head_bits": 6.0, "checkpoint_format": "exl3",
            "codebook": "mcg", "format": "exl3", "method": "exl3", "quant_method": "exl3", "lm_head": true,
            "per_module_metadata": "quantize_config.json:tensor_storage"},
        "text_config": text,
        "vision_config": {"model_type": "muse_spark_vision", "hidden_size": 1536, "num_hidden_layers": 50},
        "audio_config": {"model_type": "muse_spark_audio", "out_hidden_size": 8192},
    })
}

/// Muse Spark EXL3 K4 + Core-K6 headers: K6 attention q/k/v/o, pre/post expert
/// projections and head; BF16 norms, residual gates, output gate, embedding;
/// FP32 router. Routed experts (K4, split per expert) only on `expert_layers`.
pub fn muse_spark_tensors(expert_layers: &[usize]) -> (Vec<Tensor>, Vec<(String, usize, usize, usize)>) {
    let (h, q, kv, e, v) = (8192, 8192, 1024, 4096, 202048);
    let p = "model.language_model";
    let mut out = vec![t(format!("{p}.embed_tokens.weight"), "BF16", &[v, h]),
        t(format!("{p}.norm.weight"), "BF16", &[h])];
    // The K6 head is stored at whole 128-row blocks: 202,112 rows for 202,048 logical.
    let stored = v.next_multiple_of(128);
    let mut projections = vec![("lm_head".to_string(), 6, h, stored)];
    out.extend(exl3("lm_head", stored, h, 6));
    for layer in 0..62 {
        let b = format!("{p}.layers.{layer}");
        for norm in ["input_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            out.push(t(format!("{b}.{norm}.weight"), "BF16", &[h]));
        }
        for gate in ["post_attention_residual_gate", "post_feedforward_residual_gate"] {
            out.push(t(format!("{b}.{gate}.gate"), "BF16", &[h]));
        }
        out.push(t(format!("{b}.self_attn.gate_proj.weight"), "BF16", &[q, h]));
        for (proj, n, k) in [("q_proj", q, h), ("k_proj", kv, h), ("v_proj", kv, h), ("o_proj", h, q)] {
            let name = format!("{b}.self_attn.{proj}");
            out.extend(exl3(&name, n, k, 6));
            projections.push((name, 6, k, n));
        }
        for (proj, n, k) in [("pre_expert_proj", e, h), ("post_expert_proj", h, e)] {
            let name = format!("{b}.mlp.{proj}");
            out.extend(exl3(&name, n, k, 6));
            projections.push((name, 6, k, n));
        }
        out.push(t(format!("{b}.mlp.pre_expert_norm.weight"), "BF16", &[e]));
        out.push(t(format!("{b}.mlp.experts.post_expert_norm.weight"), "BF16", &[e]));
        out.push(t(format!("{b}.mlp.gate.weight"), "F32", &[256, h]));
        out.push(t(format!("{b}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
        if expert_layers.contains(&layer) {
            for expert in 0..256 {
                for (proj, n, k) in [("gate_proj", 4096, e), ("up_proj", 4096, e), ("down_proj", e, 4096)] {
                    let name = format!("{b}.mlp.experts.{expert}.{proj}");
                    out.extend(exl3(&name, n, k, 4));
                    projections.push((name, 4, k, n));
                }
            }
        }
    }
    out.push(t("model.vision_tower.patch_embedder.patch_embedding.weight", "BF16", &[1536, 3, 2, 14, 14]));
    out.push(t("model.vision_projection.weight", "BF16", &[8192, 4096]));
    out.push(t("model.audio_tower.proj.weight", "BF16", &[8192, 2048]));
    (out, projections)
}

/// One shard per layer (the 15K-entry expert headers of a layer stay below the
/// header bound), the index, `config.json` and `quantize_config.json`.
/// Routed experts are written for `expert_layers` only; the index still names
/// every layer's experts so the inventory is complete.
pub fn write_muse_spark_snapshot(dir: &Path, expert_layers: &[usize]) {
    write_muse_snapshot(dir, expert_layers, false, false);
}

pub fn write_muse_vision_snapshot(dir: &Path, expert_layers: &[usize]) {
    write_muse_snapshot(dir, expert_layers, true, false);
}

pub fn write_muse_media_snapshot(dir: &Path, expert_layers: &[usize]) {
    write_muse_snapshot(dir, expert_layers, true, true);
}

fn write_muse_snapshot(dir: &Path, expert_layers: &[usize], vision: bool, audio: bool) {
    let key = format!("muse-headers-v1-{expert_layers:?}-{vision}-{audio}");
    header_templates::snapshot(dir, &key, |root| write_muse_snapshot_uncached(root, expert_layers, vision, audio));
}

fn write_muse_snapshot_uncached(dir: &Path, expert_layers: &[usize], vision: bool, audio: bool) {
    let (mut tensors, mut projections) = muse_spark_tensors(expert_layers);
    tensors.retain(|tensor| !cuteafd_loader_io::media::muse_vision::is_tensor(&tensor.0)
        && !tensor.0.starts_with("model.audio_tower."));
    if vision {
        tensors.extend(cuteafd_loader_io::media::muse_vision::tensor_shapes().into_iter().map(|(name, shape)| t(name, "BF16", &shape)));
    }
    if audio {
        tensors.retain(|tensor| !tensor.0.starts_with("model.audio_tower."));
        tensors.extend(cuteafd_loader_io::media::pcm_audio::tensor_shapes().into_iter()
            .map(|(name, shape)| t(format!("model.audio_tower.{name}"), "BF16", &shape)));
    }
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in tensors {
        let shard = tensor.0.split(".layers.").nth(1).and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).map_or(0, |layer| layer + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in &shards {
        let file = format!("model-{index:05}.safetensors");
        write_safetensors(&dir.join(&file), tensors);
        for (name, ..) in tensors { weight_map.insert(name.clone(), Value::String(file.clone())); }
    }
    // Absent shards: experts of the other layers, indexed but not local.
    for layer in (0..62).filter(|layer| !expert_layers.contains(layer)) {
        let file = format!("model-experts-{layer:05}.safetensors");
        for expert in 0..256 {
            for (proj, n, k) in [("gate_proj", 4096, 4096), ("up_proj", 4096, 4096), ("down_proj", 4096, 4096)] {
                let name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}");
                for (tensor, ..) in exl3(&name, n, k, 4) { weight_map.insert(tensor, Value::String(file.clone())); }
                projections.push((name, 4, k, n));
            }
        }
    }
    // Text/admission fixtures carry classification sentinels, not bundled towers.
    let mut config = muse_spark_config();
    if audio {
        config["audio_config"] = json!({"model_type":"muse_spark_audio",
            "hidden_sizes":cuteafd_loader_io::media::pcm_audio::WIDTHS, "patch_sizes":cuteafd_loader_io::media::pcm_audio::PATCHES,
            "depths":[2,2,2,2], "num_hidden_layers":4, "conv_kernel_size":7,
            "mlp_ratio":4, "rms_norm_eps":1e-6, "hidden_act":"gelu", "out_hidden_size":8192});
        config["audio_token_id"] = json!(200038);
        fs::write(dir.join("processor_config.json"), json!({"feature_extractor":{"sampling_rate":24000,
            "samples_per_token":1920, "feature_size":1, "padding_value":0, "padding_side":"right"}}).to_string()).unwrap();
    } else { config.as_object_mut().unwrap().remove("audio_config"); }
    if vision {
        config["out_hidden_size"] = json!(6144);
        config["projector_hidden_size"] = json!(4096);
        config["projector_hidden_act"] = json!("gelu");
        config["vision_config"] = json!({"hidden_size":1536, "intermediate_size":8960,
            "num_attention_heads":16, "num_hidden_layers":50, "patch_size":14, "patch_temporal":2,
            "merge_size":2, "pos_emb_height":32, "pos_emb_width":32, "hidden_act":"gelu",
            "layer_norm_eps":1e-5, "rope_parameters":{"rope_type":"axial", "rope_theta":10000.0},
            "layer_types":vec!["window_attention";50]});
    } else { config.as_object_mut().unwrap().remove("vision_config"); }
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map": weight_map}).to_string()).unwrap();
    let mut compact = exl3_compact(4);
    for key in ["core_bits", "head_bits"] { compact[key] = json!(6.0); }
    compact["lm_head"] = json!(true);
    let mut manifest = exl3_manifest(&compact, &projections);
    // The quantizer records the head's logical and N128-padded stored extents.
    manifest["tensor_storage"]["lm_head"]["out_features"] = json!(202048);
    manifest["tensor_storage"]["lm_head"]["stored_out_features"] = json!(202112);
    manifest["tensor_storage"]["lm_head"]["in_features"] = json!(8192);
    write_quantize_config(dir, &manifest);
}

/// Official Step-5 geometry as sparse headers for shared planner/runtime tests.
pub fn step5_fixture(kind: &str) -> (Value, Vec<Tensor>) {
    let source: Value = serde_json::from_str(include_str!("../../../cuteafd-loader/src/plan/families/step5/fixtures/official-fp8.json")).unwrap();
    let mut config = source["config"].clone();
    if kind == "nvfp4" {
        config = serde_json::from_str(include_str!("../../../cuteafd-loader/src/plan/families/step5/fixtures/official-nvfp4-config.json")).unwrap();
    } else if kind == "bf16" {
        config.as_object_mut().unwrap().remove("quantization_config");
    }
    let mut tensors = Vec::new();
    for (name, value) in source["tensors"].as_object().unwrap() {
        let dtype = value[0].as_str().unwrap();
        let shape: Vec<usize> = value[1].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
        let dtype = match dtype { "BF16" => "BF16", "F32" => "F32", "F8_E4M3" => "F8_E4M3", _ => panic!("{dtype}") };
        if kind == "bf16" && name.ends_with("weight_scale_inv") { continue; }
        if kind == "nvfp4" && name.ends_with("weight_scale_inv") { continue; }
        if dtype == "F8_E4M3" && kind == "nvfp4" {
            let stem = name.strip_suffix(".weight").unwrap();
            let [e,n,k]: [usize;3] = shape.try_into().unwrap();
            tensors.push(t(name, "U8", &[e,n,k/2]));
            tensors.push(t(format!("{stem}.weight_scale"), "F8_E4M3", &[e,n,k/16]));
            tensors.push(t(format!("{stem}.weight_scale_2"), "F32", &[e]));
            tensors.push(t(format!("{stem}.input_scale"), "F32", &[e]));
        } else { tensors.push((name.clone(), if kind == "bf16" { "BF16" } else { dtype }, shape)); }
    }
    // Only originally quantized expert matrices widen in the BF16 root;
    // all release FP32 norms/router/index weights stay FP32.
    if kind == "bf16" {
        for (name,dtype,_) in &mut tensors {
            if source["tensors"][name.as_str()][0] == "F32" { *dtype = "F32"; }
        }
    }
    (config,tensors)
}

/// Published K4 expert/K6 core headers, shared by loader and daemon regressions.
pub fn write_step5_exl3_snapshot(dir: &Path) {
    write_step5_exl3_snapshot_layers(dir, &(3..91).collect::<Vec<_>>());
}

/// Preserve the full core geometry while including only requested routed layers.
pub fn write_step5_exl3_snapshot_layers(dir: &Path, expert_layers: &[usize]) {
    let key = format!("step5-headers-v1-{expert_layers:?}");
    header_templates::snapshot(dir, &key, |root| write_step5_exl3_snapshot_uncached(root, expert_layers));
}

fn write_step5_exl3_snapshot_uncached(dir: &Path, expert_layers: &[usize]) {
    fs::create_dir_all(dir).unwrap();
    let (mut config, tensors) = step5_fixture("bf16");
    let declaration = serde_json::json!({"quant_method": "exl3", "format": "exl3", "checkpoint_format": "exl3",
        "bits": 4.0, "core_bits": 6.0, "mtp_bits": 4.0, "head_bits": 6.0, "codebook": "mcg",
        "mcg_multiplier": 0xCBAC1FEDu64, "out_scales": "auto", "expert_bits": 4.0,
        "expert_bits_by_layer": {"88": 6.0, "89": 6.0, "90": 6.0},
        "per_module_metadata": "quantize_config.json:tensor_storage"});
    config["quantization_config"] = declaration.clone();
    let core = |name: &str| -> Option<usize> {
        if name == "lm_head.weight" { return Some(6); }
        let rest = name.strip_prefix("model.layers.")?;
        let (layer, leaf) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let quantized = matches!(leaf, "self_attn.q_proj.weight" | "self_attn.k_proj.weight"
            | "self_attn.v_proj.weight" | "self_attn.o_proj.weight")
            || leaf.starts_with("share_expert.") || leaf.starts_with("mlp.")
            || leaf == "eh_proj.weight" || leaf == "transformer.shared_head.output.weight";
        quantized.then_some(if layer >= 92 { 4 } else { 6 })
    };
    let mut out: Vec<Tensor> = Vec::new();
    let mut storage = serde_json::Map::new();
    let mut module = |out: &mut Vec<Tensor>, stem: &str, n: usize, k: usize, bits: usize| {
        out.extend(exl3(stem, n, k, bits));
        storage.insert(stem.to_owned(), serde_json::json!({"quant_format": "exl3", "bits_per_weight": bits,
            "mcg_multiplier": 0xCBAC1FEDu64, "in_features": k, "out_features": n, "stored_out_features": n,
            "stored_tensors": {
                format!("{stem}.trellis"): {"shape": [k / 16, n / 16, 16 * bits], "torch_dtype": "int16"},
                format!("{stem}.suh"): {"shape": [k], "torch_dtype": "float16"},
                format!("{stem}.svh"): {"shape": [n], "torch_dtype": "float16"},
                format!("{stem}.mcg"): {"shape": [], "torch_dtype": "int32"}}}));
    };
    for (name, dtype, shape) in tensors {
        if let Some(stem) = name.strip_suffix(".weight").filter(|_| shape.len() == 3 && name.contains(".moe.")) {
            let layer: usize = stem.split('.').nth(2).unwrap().parse().unwrap();
            if !expert_layers.contains(&layer) { continue; }
            let bits = if layer >= 88 { 6 } else { 4 };
            let (base, proj) = stem.rsplit_once('.').unwrap();
            for expert in 0..shape[0] {
                module(&mut out, &format!("{base}.experts.{expert}.{proj}"), shape[1], shape[2], bits);
            }
        } else if let Some(bits) = core(&name) {
            module(&mut out, name.strip_suffix(".weight").unwrap(), shape[0], shape[1], bits);
        } else {
            out.push((name, dtype, shape));
        }
    }
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in out {
        let shard = tensor.0.strip_prefix("model.layers.").and_then(|r| r.split('.').next())
            .and_then(|l| l.parse::<usize>().ok()).map_or(96, |l| l + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in shards {
        let file = format!("model-{index:05}-of-00096.safetensors");
        write_safetensors(&dir.join(&file), &tensors);
        for (name, ..) in tensors { weight_map.insert(name, Value::String(file.clone())); }
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map": weight_map})).unwrap()).unwrap();
    let mut manifest = declaration.as_object().unwrap().clone();
    for (key, value) in [("method", Value::from("exl3")), ("group_size", Value::from(-1)),
        ("desc_act", Value::from(false)), ("sym", Value::from(true)), ("lm_head", Value::from(true)),
        ("tensor_storage", Value::Object(storage)), ("kept_tensors", serde_json::json!({})),
        ("module_include", serde_json::json!([])), ("calibration", serde_json::json!({})),
        ("meta", serde_json::json!({}))] {
        manifest.insert(key.into(), value);
    }
    std::fs::write(dir.join("quantize_config.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
}

/// Installed native and expert package metadata for the Step-5 header fixture.
pub fn step5_native_manifest(dir: &std::path::Path) -> std::path::PathBuf {
    let ops = ["hidden_norm", "final_norm", "residual_bf16", "residual_f32", "swa_attention",
        "csa_attention", "region_compress", "region_scores", "region_selection", "region_commit",
        "sliding_commit", "attn_q", "attn_kv", "attn_gate", "attn_out", "router",
        "dense_gate_up", "dense_down", "shared_gate_up", "shared_down"];
    let programs = ["step5", "step52"].iter().flat_map(|prefix| ops.iter().map(move |op|
        serde_json::json!({"name": format!("{prefix}_{op}"), "capacity_rows": 4096}))).collect::<Vec<_>>();
    let path = dir.join("PROGRAMS.json");
    std::fs::write(&path, serde_json::to_vec(&serde_json::json!({"programs": programs,
        "capacities": {"max_context": 1048576}})).unwrap()).unwrap();
    install_step5_rtx_expert_packages(&path);
    path
}

/// The coordinator RTX expert packages every Step format onboards through:
/// fp8moe (FP8, NVFP4 W4A4, BF16 tails) TP1/TP2 scratch tables and the EXL3
/// rtx-tp1/rtx-tp2 trees, beside the program manifest as a WIP share holds them.
fn install_step5_rtx_expert_packages(manifest: &std::path::Path) {
    let root = manifest.parent().unwrap();
    for name in ["fp8-step5", "fp8-step5-nvfp4a4", "fp8-step5-bf16-weights"] {
        let package = root.join("fp8").join(name);
        for tp in ["tp1", "tp2"] { std::fs::create_dir_all(package.join(tp)).unwrap(); }
        let capacities = |scale: u64| [1u64, 16, 80, 256, 1024, 4096].map(|capacity|
            serde_json::json!({"capacity": capacity, "scratch_bytes": capacity * scale}));
        std::fs::write(package.join("manifest.json"), serde_json::to_vec(&serde_json::json!({"layouts": {
            "tp1": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities": capacities(65536)}, "tp2": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities": capacities(32768)}}})).unwrap()).unwrap();
    }
    install_step5_exl3_rtx_package(manifest);
}

pub fn install_step5_exl3_rtx_package(manifest: &std::path::Path) {
    for (tp, intermediate) in [(1, 1536), (2, 768)] {
    let root = manifest.parent().unwrap().join(format!("exl3/exl3-step5-k46/rtx-tp{tp}"));
    for capacity in crate::placement::inventory::exl3_capacities(4096) {
        let path = root.join(format!("m{capacity}"));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "capacity": capacity, "hidden": 4096, "experts": 352, "intermediate": intermediate, "top_k": 8,
            "bits": [4, 6], "activation": "silu_post_clamp", "swiglu_limit": 7.0,
            "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false}}
        })).unwrap()).unwrap();
    }
    }
}

/// The compact and full EXL3 K4 + Core-K6 metadata of a Mistral Large 4
/// publication (GLM 5.3 K4-Core-K6 contract).
pub fn mistral_large4_exl3_config(tensors: &[Tensor]) -> (Value, Value) {
    let compact = json!({"bits": 4.0, "checkpoint_format": "exl3", "core_bits": 6.0, "format": "exl3",
        "head_bits": 6.0, "per_module_metadata": "quantize_config.json:tensor_storage", "quant_method": "exl3",
        "native_quantization_config": mistral_large4_config()["quantization_config"]});
    let mut full = compact.clone();
    full.as_object_mut().unwrap().extend(json!({"codebook": "mcg", "desc_act": false, "group_size": -1,
        "lm_head": true, "method": "exl3", "out_scales": "auto", "sym": true}).as_object().unwrap().clone());
    let projections: Vec<(String, usize, usize, usize)> = tensors.iter().filter_map(|(name, _, shape)| {
        let stem = name.strip_suffix(".trellis")?;
        Some((stem.to_owned(), shape[2] / 16, shape[0] * 16, shape[1] * 16))
    }).collect();
    (compact, exl3_manifest(&full, &projections))
}

/// A Mistral Large 4 header snapshot in the release's own layout: config.json,
/// `consolidated-NNNNN.safetensors` shards (one per layer, sparse payloads)
/// and the index config.json's `transformers_weights` names.
/// Mistral Large 4's release config.json (@f12dabdc).
pub fn mistral_large4_config() -> Value {
    serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/mistral_large4/official-config.json")).unwrap()
}

/// Three complete indexed core views with private core shards and one shared backing.
pub fn write_mc_snapshot(dir: &Path, config: &Value, tensors: &[Tensor],
    shapes: &std::collections::BTreeMap<String, Vec<usize>>) {
    write_mc_snapshot_with_mtp(dir, config, tensors, shapes, &Default::default());
}

/// Repaired #2207 layout: BF16 original MTP core, unchanged shared K4 MTP
/// in both compact views. Routed experts remain outside the core inventory.
pub fn write_mc_snapshot_with_mtp(dir: &Path, config: &Value, tensors: &[Tensor],
    target: &std::collections::BTreeMap<String, Vec<usize>>,
    mtp: &std::collections::BTreeMap<String, Vec<usize>>) {
    write_mc_views(dir, config, tensors, target, mtp, &[], &[]);
}

// The drafter experts in #718 change both their names and their packing across
// views. They cannot be represented by the one-to-one dense-core conversion.
pub fn write_mc_views(dir: &Path, config: &Value, tensors: &[Tensor],
    target: &std::collections::BTreeMap<String, Vec<usize>>,
    mtp: &std::collections::BTreeMap<String, Vec<usize>>,
    native_draft: &[Tensor], compact_draft: &[Tensor]) {
    write_mc_views_rotated(dir, config, tensors, target, mtp, native_draft, compact_draft, false);
}

/// [`write_mc_views`]; a FITQ package (always format 2) stores its signs in rows of 128, or with `wide` in the
/// widths of [`fitq_wide_rotation`].
#[allow(clippy::too_many_arguments)]
pub fn write_mc_views_rotated(dir: &Path, config: &Value, tensors: &[Tensor],
    target: &std::collections::BTreeMap<String, Vec<usize>>,
    mtp: &std::collections::BTreeMap<String, Vec<usize>>,
    native_draft: &[Tensor], compact_draft: &[Tensor], wide: bool) {
    use sha2::{Digest, Sha256};
    use std::collections::{BTreeMap, BTreeSet};
    let shapes = target.iter().chain(mtp).map(|(name, shape)| (name.clone(), shape.clone())).collect::<BTreeMap<_, _>>();
    let format2 = wide;
    let stored = |tensors: &[Tensor]| tensors.iter().cloned().map(|t| if format2 { fitq_wide_tensor(t) } else { t }).collect::<Vec<_>>();
    let (native_draft, compact_draft) = (&stored(native_draft)[..], &stored(compact_draft)[..]);
    fs::create_dir_all(dir).unwrap();
    let core_stems = shapes.keys().map(|n| n.strip_suffix(".weight").unwrap_or(n)).collect::<BTreeSet<_>>();
    let mtp_stems = mtp.keys().map(|n| n.strip_suffix(".weight").unwrap_or(n)).collect::<BTreeSet<_>>();
    // A member is an exact dotted prefix, not an arbitrary string prefix.
    // This preserves the shared/private inventory without a tensor x core cross-product.
    let has_member_prefix = |stems: &BTreeSet<&str>, name: &str|
        name.match_indices('.').any(|(i, _)| stems.contains(&name[..i]));
    let shared = tensors.iter().filter(|(name, ..)|
        !core_stems.contains(name.as_str()) && !has_member_prefix(&core_stems, name))
        .cloned().collect::<Vec<_>>();
    let shared = stored(&shared);
    let shard = "shared-and-core.safetensors";
    let mut h = Sha256::new();
    let shared_names = shared.iter().map(|(name, ..)| name.as_str()).collect::<BTreeSet<_>>();
    for name in shared_names { h.update(format!("{name}\0{shard}\n")); }
    let shared_digest = format!("{:x}", h.finalize());
    let draft_names = compact_draft.iter().map(|t| t.0.as_str()).collect::<BTreeSet<_>>();
    let mut variants = Vec::new();
    let codebook = config.get("quantization_config")
        .and_then(|q| q.get("codebook"))
        .and_then(Value::as_str).unwrap_or("mcg");
    let fitq_f32 = codebook == "fitq"
        && config.get("quantization_config")
            .and_then(|q| q.get(FITQ_FORMAT_KEY))
            .and_then(Value::as_u64)
            == Some(FITQ_FORMAT_F32);
    for (view, bits, suffix) in [("original", 16, ""), ("k6-compact", 6, ".k6"), ("k8-compact", 8, ".k8")] {
        let index_name = format!("model{suffix}.safetensors.index.json");
        let config_name = format!("config{suffix}.json");
        let quant_name = format!("quantize_config{suffix}.json");
        let mut generated_core = Vec::new();
        let mut core = Vec::new();
        for (name, shape) in &shapes {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let target_bits = if mtp.contains_key(name) { 4 } else { bits };
            let generated = if bits == 16 { vec![t(name, "BF16", shape)] }
                else { exl3_codebook(&format!("{stem}{suffix}"), shape[0].next_multiple_of(128), shape[1], target_bits,
                    codebook) };
            for mut tensor in generated {
                // Views select the canonical module names but use private shards
                // for alternate payloads that share tensor names.
                tensor.0 = tensor.0.replace(&format!("{stem}{suffix}."), &format!("{stem}."));
                if fitq_f32 && tensor.0.ends_with(".fitq_srow") {
                    tensor.1 = "F32";
                }
                core.push(tensor.0.clone());
                generated_core.push(if format2 { fitq_wide_tensor(tensor) } else { tensor });
            }
        }
        let draft = if bits == 16 { native_draft } else { compact_draft };
        core.extend(draft.iter().map(|t| t.0.clone()));
        generated_core.extend_from_slice(draft);
        // The view needs the same ordered shared and private descriptors;
        // it does not need three owned copies of the shared expert inventory.
        let active = || shared.iter().chain(generated_core.iter());
        let core_shard = format!("core{suffix}.safetensors");
        let core_set = core.iter().collect::<std::collections::BTreeSet<_>>();
        let compact_mtp = |name: &str| bits != 16 && (has_member_prefix(&mtp_stems, name)
            || draft_names.contains(name));
        write_safetensors(&dir.join(&core_shard), &active().filter(|t|
            core_set.contains(&t.0) && !compact_mtp(&t.0)).cloned().collect::<Vec<_>>());
        if (bits != 16 && !mtp.is_empty()) || (bits == 8 && !compact_draft.is_empty()) {
            write_safetensors(&dir.join("compact-mtp.safetensors"), &active()
                .filter(|t| compact_mtp(&t.0)).cloned().collect::<Vec<_>>());
        }
        let weights: BTreeMap<_, _> = active().map(|(name, ..)| (name.clone(),
            if compact_mtp(name) { "compact-mtp.safetensors" }
            else if core_set.contains(name) { core_shard.as_str() } else { shard })).collect();
        let key = |width: usize| match (codebook, width) {
            ("fitq", 32) => cuteafd_loader_io::formats::exl3_storage::FITQ_FQ2,
            ("fitq", 40) => cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K2P5,
            ("fitq", 48) => cuteafd_loader_io::formats::exl3_storage::FITQ_FQ3,
            ("fitq", 56) => cuteafd_loader_io::formats::exl3_storage::FITQ_Q2K3P5,
            ("fitq", 72) => cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K4P5,
            ("fitq", 80) => cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5,
            ("fitq", 88) => cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5P5,
            ("fitq", 96) => cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6,
            _ => width / 16,
        };
        let projections = active().filter_map(|(name, _, shape)| name.strip_suffix(".trellis")
            .map(|stem| (stem.to_owned(), key(shape[2]), shape[0]*16, shape[1]*16))).collect::<Vec<_>>();
        let mut cfg = config.clone();
        let mut compact = exl3_compact(4);
        if let Some(source) = config.get("quantization_config").and_then(Value::as_object) {
            compact.as_object_mut().unwrap().extend(source.clone());
        }
        compact["per_module_metadata"] = json!(format!("{quant_name}:tensor_storage"));
        if codebook == "fitq" && compact.get(FITQ_FORMAT_KEY).is_none() {
            compact[FITQ_FORMAT_KEY] = json!(FITQ_FORMAT_ROTATION);
        }
        if bits == 16 && !mtp.is_empty() { compact.as_object_mut().unwrap().remove("mtp_bits"); }
        cfg["quantization_config"] = compact.clone();
        cfg["transformers_weights"] = json!(index_name);
        let mut quant = exl3_manifest(&compact, &projections);
        if format2 { fitq_wide_manifest(&mut quant); }
        if bits == 16 && !native_draft.is_empty() {
            // A retained-native manifest is exhaustive. Include every native header
            // in the selected view, not just the two original MTP stacks.
            let modules = projections.iter().map(|(stem, ..)| stem.as_str()).collect::<BTreeSet<_>>();
            for (name, dtype, shape) in active() {
                if !name.rsplit_once('.').is_some_and(|(stem, _)| modules.contains(stem)) {
                    quant["retained_native_tensors"][name] = json!({"dtype":dtype, "shape":shape});
                }
            }
        } else if !compact_draft.is_empty() {
            for (stem, _, k, n) in projections.iter().filter(|(stem, ..)| stem.starts_with("mtp.")) {
                quant["tensor_storage"][stem]["in_features"] = json!(k);
                quant["tensor_storage"][stem]["out_features"] = json!(n);
            }
        }
        let mut hashes = BTreeMap::new();
        for (name, value) in [(&config_name, cfg), (&quant_name, quant), (&index_name, json!({"weight_map":weights}))] {
            let bytes = serde_json::to_vec(&value).unwrap();
            hashes.insert(name.clone(), format!("{:x}", Sha256::digest(&bytes)));
            fs::write(dir.join(name), bytes).unwrap();
        }
        core.sort();
        let mut h = Sha256::new();
        h.update(format!("cuteafd-mc-view-v1\0{view}\0{shared_digest}\0"));
        for (name, digest) in &hashes { h.update(format!("{name}\0{digest}\n")); }
        variants.push(json!({"name":view, "index":index_name, "config":config_name, "quantize":quant_name,
            "core_bits":bits, "core_tensors":core, "metadata_sha256":hashes, "fingerprint":format!("{:x}", h.finalize())}));
    }
    let all: BTreeMap<String, Tensor> = shared.into_iter().map(|t| (t.0.clone(), t)).collect();
    write_safetensors(&dir.join(shard), &all.into_values().collect::<Vec<_>>());
    fs::write(dir.join("cuteafd-mc.json"), json!({"schema":"cuteafd-mc-v1",
        "source":{"repo":"test/source", "revision":"0123456789012345678901234567890123456789"},
        "original_core_dtype":"BF16", "shared_inventory_sha256":shared_digest, "variants":variants}).to_string()).unwrap();
}


/// Complete headers and sparse zero payloads, privately cloned from a gate template.
pub fn write_muse_spark_complete_headers(dir: &Path) {
    write_muse_spark_snapshot(dir, &(0..62).collect::<Vec<_>>());
}

pub fn write_step5_complete_headers(dir: &Path) { write_step5_exl3_snapshot(dir); }

/// Official `Amazon-FMR/Ergo` (MXFP4) configuration.
pub fn ergo_config() -> Value {
    json!({
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": 32768,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": null,
        "head_dim": 128,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "local_attention_window": 512,
        "max_position_embeddings": 1048576,
        "model_flavor": "55b",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": true,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 64,
        "num_dense_blocks": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "quantization_config": {"quant_method": "mxfp4"},
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 8192,
        "source_tp_size": 1,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "vocab_size": 262144
    })
}

/// Shared non-routed Ergo tensors (F32 embeddings/norms/gates, BF16 attention/L0/shared/head).
pub fn ergo_common_and_core_tensors() -> Vec<Tensor> {
    let (h, v, d, q, kv, e, i0, is) = (8192, 262144, 128, 8192, 1024, 256, 32768, 8192);
    let mut out = vec![
        t("tok_embeddings.weight", "F32", &[v, h]),
        t("norm.weight", "F32", &[h]),
        t("output.weight", "BF16", &[v, h]),
    ];
    for layer in 0..64 {
        let b = format!("layers.{layer}");
        for norm in ["attention_norm", "ffn_norm", "post_attention_norm", "post_ffn_norm"] {
            out.push(t(format!("{b}.{norm}.weight"), "F32", &[h]));
        }
        for gate in ["post_attention_residual", "post_ffn_residual"] {
            out.push(t(format!("{b}.{gate}.scale"), "F32", &[h]));
        }
        out.push(t(format!("{b}.attention.q_norm.weight"), "F32", &[d]));
        out.push(t(format!("{b}.attention.k_norm.weight"), "F32", &[d]));
        out.push(t(format!("{b}.attention.wqkv.weight"), "BF16", &[q + 2 * kv, h]));
        out.push(t(format!("{b}.attention.wo.weight"), "BF16", &[h, q]));
        if layer == 0 {
            out.push(t(format!("{b}.feed_forward.up.weight"), "BF16", &[i0, h]));
            out.push(t(format!("{b}.feed_forward.down.weight"), "BF16", &[h, i0]));
        } else {
            out.push(t(format!("{b}.feed_forward.gate_kernel"), "BF16", &[h, e]));
            out.push(t(format!("{b}.feed_forward.router_bias"), "F32", &[e]));
            out.push(t(format!("{b}.feed_forward.shared_up_proj"), "BF16", &[h, is]));
            out.push(t(format!("{b}.feed_forward.shared_down_proj"), "BF16", &[is, h]));
            out.push(t(format!("{b}.feed_forward.shared_expert_output_norm.scale"), "F32", &[h]));
            out.push(t(format!("{b}.feed_forward.expert_output_norm.scale"), "F32", &[e, h]));
        }
    }
    out
}

/// Complete official `Amazon-FMR/Ergo` header snapshot (stacked 3D MXFP4 on layers 1..63).
pub fn write_ergo_mxfp4_snapshot(dir: &Path) {
    header_templates::snapshot(dir, "ergo-mxfp4-headers-v1", write_ergo_mxfp4_snapshot_uncached);
}

fn write_ergo_mxfp4_snapshot_uncached(dir: &Path) {
    let mut all = ergo_common_and_core_tensors();
    for layer in 1..64 {
        let b = format!("layers.{layer}.feed_forward");
        all.push(t(format!("{b}.up_proj"), "U8", &[256, 4096, 4096]));
        all.push(t(format!("{b}.up_proj_scale"), "U8", &[256, 4096, 256]));
        all.push(t(format!("{b}.down_proj"), "U8", &[256, 8192, 2048]));
        all.push(t(format!("{b}.down_proj_scale"), "U8", &[256, 8192, 128]));
    }
    write_snapshot(dir, &ergo_config(), &all, Some(1));
}

/// Derived real native AOT declarations in `share/PROGRAMS.json` for Ergo
/// placement tests; the linked registry replaces legacy local packages.
pub fn write_ergo_installed_inventory(dir: &Path) -> std::path::PathBuf {
    let share = dir.join("share");
    fs::create_dir_all(&share).unwrap();
    // Header-only records taken from the CPU SM120 static core export. The
    // checkpoint/AOT contract test compares every retained field to the producer.
    let mut programs: Vec<serde_json::Value> = serde_json::from_str(
        include_str!("../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-projections.json")).unwrap();
    // The compact native FP8 path must use the actual CPU-exported fixed
    // W8A16 route, not an invented live-row-tiled declaration.
    programs.extend(serde_json::from_str::<Vec<serde_json::Value>>(
        include_str!("../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-fp8.json")).unwrap());
    // Exact E2 CPU SM120 W4A4 BF16 local partial declarations from
    // combined descriptor receipt at ec101ea80e69d9.
    let partials: Vec<serde_json::Value> = serde_json::from_str(
        include_str!("../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-mxfp4-partials.json")).unwrap();
    // The exporter writes an `ergo_mxfp4_a8_*` twin of each W4A4 record for
    // ERGO_EXPERT_ACTIVATIONS (default a8): the same ABI and geometry with
    // `activations: a8` and the A8 scratch.
    let a8: Vec<serde_json::Value> = partials.iter().map(|record| {
        let mut twin = record.clone();
        let slice = record["geometry"]["slice"].as_u64().unwrap() as usize;
        let capacity = record["capacity_rows"].as_u64().unwrap() as usize;
        twin["name"] = json!(record["name"].as_str().unwrap().replacen("ergo_mxfp4_", "ergo_mxfp4_a8_", 1));
        twin["geometry"]["activations"] = json!("a8");
        twin["params"]["activations"] = json!("a8");
        twin["scratch_bytes_at_capacity"]["scratch"] = json!(cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(
            slice, capacity, cuteafd_ffi::ergo::ExpertActivations::A8).unwrap());
        for receipt in ["prior_header_sha256", "prior_object_sha256", "prior_capacity"] {
            twin.as_object_mut().unwrap().remove(receipt);
        }
        twin
    }).collect();
    programs.extend(partials);
    programs.extend(a8);
    // Actual #4752 SM120 grouped K4 MUL1 AOT receipt, not legacy package claims.
    programs.extend(serde_json::from_str::<Vec<serde_json::Value>>(
        include_str!("../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-exl3-grouped.json")).unwrap());
    let trellis: serde_json::Value = serde_json::from_str(
        include_str!("../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json")).unwrap();
    programs.extend(trellis["programs"].as_array().unwrap().iter().cloned());
    let manifest = share.join("PROGRAMS.json");
    fs::write(
        &manifest,
        serde_json::to_vec(&json!({
            "programs": programs,
            "families": trellis["families"],
            "capacities": {"max_context": 1048576}
        }))
        .unwrap(),
    )
    .unwrap();
    manifest
}

/// The official Qwen4-35B-A3B `config.json` (7e689cc8) with an MC EXL3 declaration in place
/// of its FP8 `quantization_config`, as MCQ writes the original view (`codebook`: mcg, mul1
/// or fitq, `fitq-wide` for FITQ format 2; routed `bits`). The BF16 source and FP8 configs are identical apart from that section.
pub fn qwen4_moe_mc_config(codebook: &str, bits: usize) -> Value {
    let mut config: Value = serde_json::from_str(include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))
        .expect("qwen4_moe text config fixture");
    let excerpt: Value = serde_json::from_str(include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"))
        .expect("qwen4_moe FP8 excerpt fixture");
    config["vision_config"] = excerpt["vision_config"].clone();
    let rate = cuteafd_loader_io::formats::exl3_storage::bits_per_weight(bits);
    let declared = if rate.fract() == 0.0 { json!(rate as usize) } else { json!(rate) };
    let mut declaration = json!({"quant_method": "exl3", "format": "exl3", "checkpoint_format": "exl3", "bits": declared,
        "codebook": if codebook == "fitq-wide" { "fitq" } else { codebook }});
    if codebook.starts_with("fitq") { declaration[FITQ_FORMAT_KEY] = json!(FITQ_FORMAT_ROTATION); }
    if let Some(multiplier) = match codebook { "mul1" => Some(0x83DC_D12Du64), _ => None } {
        declaration["codebook_multiplier"] = json!(multiplier);
    }
    config["quantization_config"] = declaration;
    config
}

use cuteafd_loader_io::formats::exl3_storage::{FITQ_FORMAT_F32, FITQ_FORMAT_KEY, FITQ_FORMAT_ROTATION};

/// The routed layer whose experts the test packages of FITQ format 2 keep in 128-wide blocks: the width is
/// stated per matrix, so one model may hold layers of both.
pub const FITQ_WIDE_NARROW_LAYER: usize = 5;

/// The input rotation the test packages of FITQ format 2 store for the matrix `stem` of `k` inputs: the
/// hidden state's 2048 in one block, every other input in 128.
fn fitq_wide_rotation(stem: &str, k: usize) -> usize {
    if k == 2048 && !stem.contains(&format!("layers.{FITQ_WIDE_NARROW_LAYER}.mlp.experts.")) { 2048 } else { 128 }
}

/// `tensor` with its sign records in rows of the wide test rotation ([`fitq_wide_rotation`]).
fn fitq_wide_tensor(mut tensor: Tensor) -> Tensor {
    let features = tensor.2.iter().product::<usize>();
    let width = match tensor.0.rsplit_once('.') {
        Some((stem, "suh")) => fitq_wide_rotation(stem, features),
        Some((_, "svh")) => 128,
        _ => return tensor,
    };
    tensor.2 = vec![features / width, width];
    tensor
}

/// The storage records of a FITQ manifest rewritten to the wide test rotations.
fn fitq_wide_manifest(manifest: &mut Value) {
    for (stem, entry) in manifest["tensor_storage"].as_object_mut().unwrap() {
        let stored = entry["stored_tensors"].as_object_mut().unwrap();
        let mut widths = [0, 0];
        for (at, suffix) in ["suh", "svh"].into_iter().enumerate() {
            let record = &mut stored.get_mut(&format!("{stem}.{suffix}")).unwrap()["shape"];
            let features = record.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).product::<usize>();
            widths[at] = if at == 0 { fitq_wide_rotation(stem, features) } else { 128 };
            *record = json!([features / widths[at], widths[at]]);
        }
        entry["rotation"] = json!({"input": widths[0], "output": widths[1]});
    }
}

/// One EXL3 projection `[n, k]` at `bits` in `codebook` (mcg, mul1 or fitq: FITQ's
/// `.fitq` marker plus its `fitq_srow` F16 `[n]` row scale, its signs in rows of 128 as formats 2 and 3 store them).
pub fn exl3_codebook(name: &str, n: usize, k: usize, bits: usize, codebook: &str) -> Vec<Tensor> {
    match codebook {
        "mcg" => exl3(name, n, k, bits),
        "mul1" => exl3_mul1(name, n, k, bits),
        "fitq" => vec![
            t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, cuteafd_loader_io::formats::exl3_storage::trellis_width(bits)]),
            t(format!("{name}.suh"), "F16", &[k / 128, 128]),
            t(format!("{name}.svh"), "F16", &[n / 128, 128]),
            t(format!("{name}.fitq_srow"), "F16", &[n]),
            t(format!("{name}.fitq"), "I32", &[]),
        ],
        other => panic!("unknown EXL3 codebook {other}"),
    }
}

/// The dense_trellis_k6 row policies and their input/core/output programs for every whole
/// projection of a Qwen4 MoE compact core (`core`, the view's keep-list): one per
/// `(K, N, codebook, width)`, the LM head with F32 output. Merged into a test PROGRAMS.json
/// beside the qwen4moe kit (#610).
pub fn qwen4_moe_compact_programs(
    core: &std::collections::BTreeMap<String, crate::formats::trellis_core::CoreProjection>) -> Value {
    let mut policies = std::collections::BTreeMap::new();
    let mut programs = Vec::new();
    let fitq_srow_bytes = core.values().find(|p| p.codebook.is_fitq())
        .map(|p| p.codebook.row_scale_bytes(1));
    for (stem, projection) in core {
        let [n, k] = projection.shape;
        let bits = projection.width();
        let book = projection.codebook.native_name(projection.bits);
        let output = if stem == "lm_head" { "f32" } else { "bf16" };
        let rotation = projection.rotation;
        let wide = if rotation == 128 { String::new() } else { format!("_r{rotation}") };
        let shape = format!("qwen4moe_k{k}_n{n}_{book}_b{bits}_{output}{wide}");
        if policies.contains_key(&shape) { continue; }
        let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
        policies.insert(shape.clone(), json!({"shape":shape,"input_features":k,"output_features":n,
            "sharded_side":1,"codebook":book,"bits":bits,"native_input":routes[0],"native_program":routes[1],
            "output_program":routes[2]}));
        if rotation != 128 { policies.get_mut(&shape).unwrap()["rotation"] = json!(rotation); }
        let mut geometries = [json!({"features":k,"input_dtype":"bf16","max_rows":4096}),
            json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,
                "sharded_side":1,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
                "splits":k.div_ceil(1024),"ctas_per_sm":4}),
            json!({"features":n,"output_dtype":output,"max_rows":4096})];
        if rotation != 128 { geometries[0]["rotation"] = json!(rotation); }
        if fitq_srow_bytes == Some(4) { geometries[1]["fitq_srow_bytes"] = json!(4); }
        let pointers = [vec!["input", "suh", "rotated", "input_block_scales"],
            vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
            vec!["input", "svh", "output"]];
        for i in 0..3 {
            programs.push(json!({"name":format!("dense_trellis_k6_{}", routes[i]),"capacity_rows":4096,
                "geometry":geometries[i],
                "pointers":pointers[i].iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
                "scalars":vec![json!({"type":"int32"}); if i == 1 { 3 } else { 2 }],
                "scratch_bytes_at_capacity":if i == 1 { json!({"partial":4096*k.div_ceil(1024)*n*4}) } else { json!({}) }}));
        }
    }
    let mut family = json!({"abi_version":1, "row_policies":policies.into_values().collect::<Vec<_>>()});
    if fitq_srow_bytes == Some(4) { family["fitq_srow_bytes"] = json!(4); }
    json!({"families":{"dense_trellis_k6":family},"programs":programs})
}

/// The shared native block-FP8 projections (`native_attention_*`) an fp8-compact Qwen4 MoE
/// core binds (`core`, the converted keep-list): per `(K, N)` the decode GEMV stage (`m64`, and
/// `m128` with `wide`) and the prefill `m4096` stage in BF16, and the vocabulary head's F32
/// decode stages, each in the shared ABI with its one 256-byte scratch plane (#613).
pub fn qwen4_moe_fp8_programs(core: &std::collections::BTreeMap<String, [usize; 2]>, wide: bool) -> Value {
    use cuteafd_ffi::draft_projection::ProjectionOutput;
    let mut programs = std::collections::BTreeMap::new();
    for (stem, &[n, k]) in core {
        let head = stem == "lm_head";
        let output = if head { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 };
        let mut stages = vec![(64usize, 64usize)];
        if wide { stages.push((128, 128)); }
        if !head { stages.push((4096, 64)); }
        for (capacity, decode_rows) in stages {
            let name = format!("native_attention_n{n}_k{k}_m{capacity}{}", if head { "_f32" } else { "" });
            let pointers = ["x", "weight", "scales", "out", "scratch"].map(|name| json!({"name": name}));
            programs.insert(name.clone(), json!({"name": name, "capacity_rows": capacity,
                "pointers": pointers,
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": {"input_features": k, "output_features": n, "output_dtype": output.torch_dtype(),
                    "max_rows": capacity, "decode_rows": decode_rows, "scale_block": 128,
                    "storage": "row_major_e4m3", "reduction": format!("canonical_fp8_gemv{decode_rows}_w8a16")}}));
        }
    }
    json!({"families": {"native_attention": {"scale_block": 128, "decode_rows": 64}},
        "programs": programs.into_values().collect::<Vec<_>>()})
}

/// Release tensor headers. Only routed layer 1 includes experts unless `all`.
pub fn kimi_k3_tensors(all: bool) -> Vec<Tensor> {
    let cfg = kimi_k3_config();
    let kda: std::collections::BTreeSet<usize> = cfg["text_config"]["linear_attn_config"]["kda_layers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let mut out = Vec::new();
    let p = "language_model.model.";
    out.push(t(format!("{p}embed_tokens.weight"), "BF16", &[163840, 7168]));
    out.push(t("language_model.lm_head.weight", "BF16", &[163840, 7168]));
    for name in ["norm", "output_attn_res_norm"] { out.push(t(format!("{p}{name}.weight"), "BF16", &[7168])); }
    out.push(t(format!("{p}output_attn_res_proj.weight"), "BF16", &[1, 7168]));
    for layer in 0..93 {
        let b = format!("{p}layers.{layer}");
        for n in ["input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"] {
            out.push(t(format!("{b}.{n}.weight"), "BF16", &[7168]));
        }
        for n in ["self_attention_res_proj", "mlp_res_proj"] { out.push(t(format!("{b}.{n}.weight"), "BF16", &[1, 7168])); }
        let a = format!("{b}.self_attn");
        out.push(t(format!("{a}.g_proj.weight"), "BF16", &[12288, 7168]));
        out.push(t(format!("{a}.o_proj.weight"), "BF16", &[7168, 12288]));
        if kda.contains(&(layer + 1)) {
            for proj in ["q", "k", "v"] {
                out.push(t(format!("{a}.{proj}_proj.weight"), "BF16", &[12288, 7168]));
                out.push(t(format!("{a}.{proj}_conv1d.weight"), "F32", &[12288, 1, 4]));
            }
            out.push(t(format!("{a}.f_a_proj.weight"), "BF16", &[128, 7168]));
            out.push(t(format!("{a}.f_b_proj.weight"), "BF16", &[12288, 128]));
            out.push(t(format!("{a}.b_proj.weight"), "BF16", &[96, 7168]));
            out.push(t(format!("{a}.A_log"), "F32", &[128]));
            out.push(t(format!("{a}.dt_bias"), "F32", &[12288]));
            out.push(t(format!("{a}.o_norm.weight"), "F32", &[128]));
        } else {
            out.push(t(format!("{a}.q_a_proj.weight"), "BF16", &[1536, 7168]));
            out.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[1536]));
            out.push(t(format!("{a}.q_b_proj.weight"), "BF16", &[18432, 1536]));
            out.push(t(format!("{a}.kv_a_proj_with_mqa.weight"), "BF16", &[576, 7168]));
            out.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[512]));
            out.push(t(format!("{a}.kv_b_proj.weight"), "BF16", &[24576, 512]));
        }
        if layer == 0 {
            for (proj, n, k) in [("gate", 33792, 7168), ("up", 33792, 7168), ("down", 7168, 33792)] {
                out.push(t(format!("{b}.mlp.{proj}_proj.weight"), "BF16", &[n, k]));
            }
            continue;
        }
        let m = format!("{b}.block_sparse_moe");
        out.push(t(format!("{m}.gate.weight"), "BF16", &[896, 7168]));
        out.push(t(format!("{m}.gate.e_score_correction_bias"), "F32", &[896]));
        out.push(t(format!("{m}.routed_expert_down_proj.weight"), "BF16", &[3584, 7168]));
        out.push(t(format!("{m}.routed_expert_up_proj.weight"), "BF16", &[7168, 3584]));
        out.push(t(format!("{m}.routed_expert_norm.weight"), "BF16", &[3584]));
        for (proj, n, k) in [("gate", 6144, 7168), ("up", 6144, 7168), ("down", 7168, 6144)] {
            out.push(t(format!("{m}.shared_experts.{proj}_proj.weight"), "BF16", &[n, k]));
        }
        if all || layer == 1 {
            for e in 0..896 {
                for (w, n, k) in [("w1", 3072, 3584), ("w3", 3072, 3584), ("w2", 3584, 3072)] {
                    out.extend(exl3(&format!("{m}.experts.{e}.{w}"), n, k, 2));
                }
            }
        }
    }
    out.extend(cuteafd_loader_io::media::vision_contracts::kimi::VisionContract::from_config(&kimi_k3_config()).unwrap()
        .tensor_shapes().into_iter().map(|(name, shape)| t(name, "BF16", &shape)));
    out
}


/// Mistral Large 4's real header inventory (the official FP8 release @f12dabdc,
/// 56,563 tensors) from the checked-in templates, keeping the routed experts of
/// `expert_layers` only (`None`: every layer). `quantized`: the K4 experts + K6 core
/// publication form instead (wq, wkv_a padded to 640, wo, shared expert,
/// dense FFN and output at K6; wkv_b, indexer wk/weights_proj, norms, router,
/// embeddings, drafter and vision byte for byte; indexer wq_b kept FP8).
pub fn mistral_large4_tensors(expert_layers: Option<&[usize]>, quantized: bool) -> Vec<Tensor> {
    #[derive(serde::Deserialize)]
    struct Template { pattern: String, axes: Vec<Vec<usize>>, dtype: String, shape: Vec<usize> }
    let templates: Vec<Template> = serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/mistral_large4/official-tensors.json")).unwrap();
    let dtype = |d: &str| -> &'static str { match d { "BF16" => "BF16", "F32" => "F32", "F8_E4M3" => "F8_E4M3", other => panic!("{other}") } };
    let mut out = Vec::new();
    for template in templates {
        let mut names = vec![template.pattern.clone()];
        for axis in &template.axes {
            names = names.into_iter().flat_map(|name| axis.iter().map(move |i| name.replacen("{}", &i.to_string(), 1))).collect();
        }
        for name in names {
            if let Some((layer, _)) = name.strip_prefix("layers.").and_then(|r| r.split_once(".experts."))
                .and_then(|(l, rest)| Some((l.parse::<usize>().ok()?, rest))) {
                if expert_layers.is_some_and(|keep| !keep.contains(&layer)) { continue; }
            }
            out.push(t(name, dtype(&template.dtype), &template.shape));
        }
    }
    if !quantized { return out; }
    let core = |stem: &str| -> Option<bool> {
        if stem == "output" { return Some(false); }
        let rest = stem.strip_prefix("layers.")?.split_once('.')?.1;
        match rest {
            "attention.wq" | "attention.wo" | "shared_experts.w1" | "shared_experts.w2" | "shared_experts.w3"
            | "feed_forward.w1" | "feed_forward.w2" | "feed_forward.w3" => Some(false),
            "attention.wkv_a_with_mqa" => Some(true),
            _ if rest.starts_with("experts.") => Some(false),
            _ => None,
        }
    };
    let mut quantized = Vec::new();
    let mut shapes = std::collections::BTreeMap::new();
    for tensor in &out {
        if let Some(stem) = tensor.0.strip_suffix(".weight") { shapes.insert(stem.to_owned(), tensor.2.clone()); }
    }
    for tensor in out {
        let (stem, suffix) = crate::plan::format::split_stem(&tensor.0);
        let Some(pad) = core(stem) else { quantized.push(tensor); continue };
        if suffix == "qscale_weight" { continue; }
        let shape = &shapes[stem];
        let bits = if stem.contains(".experts.") { 4 } else { 6 };
        let n = if pad { shape[0].next_multiple_of(128) } else { shape[0] };
        quantized.extend(exl3(stem, n, shape[1], bits));
    }
    quantized
}


pub fn write_mistral_large4_snapshot(dir: &Path, expert_layers: Option<&[usize]>, quantized: bool) {
    let tensors = mistral_large4_tensors(expert_layers, quantized);
    let mut config: Value = serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/mistral_large4/official-config.json")).unwrap();
    if quantized {
        let (compact, manifest) = mistral_large4_exl3_config(&tensors);
        config["quantization_config"] = compact;
        write_quantize_config(dir, &manifest);
    }
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in tensors {
        let shard = tensor.0.strip_prefix("layers.").and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).map_or(0, |layer| layer + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in shards {
        let file = format!("consolidated-{index:05}.safetensors");
        write_safetensors(&dir.join(&file), &tensors);
        for (name, ..) in tensors { weight_map.insert(name, Value::String(file.clone())); }
    }
    fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    fs::write(dir.join("consolidated.safetensors.index.json"), json!({"weight_map": weight_map}).to_string()).unwrap();
    // The release's Mistral-format params.json: its mtp block describes the bundled drafter.
    fs::write(dir.join("params.json"), json!({"softmax_tanh_gating": 30.0, "mtp": {"n_layers": 3, "depth": 3,
        "ragged_attention": "2048,2048,2048", "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
        "dspark": {"markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific"}},
        // The release's vision_encoder block (@f12dabdc), which names the image markers.
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
            "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true, "adapter_bias": false}}).to_string()).unwrap();
    fs::write(dir.join("processor_config.json"),
        include_str!("../../../cuteafd-loader/src/families/mistral_large4/official-processor-config.json")).unwrap();
}


/// The installed `exl3-qwen4moe-k<tiers>[-mul1|-fitq]` RTX package beside `manifest`
/// (PROGRAMS.json): `rtx-tp1` (I512) and `rtx-tp2` (I256) BF16-input FP32-sum exports at every
/// capacity, plus `m<capacity>-a8` prefill siblings above the decode capacities exactly for the
/// FITQ t4/q4k6 package.
pub fn install_qwen4_moe_exl3_rtx_package(manifest: &Path, codebook: &str, bits: [usize; 2]) {
    use cuteafd_loader_io::formats::exl3_storage::FITQ_SPLIT_TIERS;
    let book = cuteafd_loader_io::Exl3Codebook::from_marker(codebook).expect("EXL3 codebook");
    let a8 = book.is_fitq() && bits == FITQ_SPLIT_TIERS;
    install_qwen4_moe_exl3_rtx_package_with_srow(manifest, codebook, bits, None, a8);
}

/// Like [`install_qwen4_moe_exl3_rtx_package`] with explicit `fitq_srow_bytes` (`None` omits the
/// key for legacy FP16 defaults; `Some(4)` stamps FITQ Format 3 FP32 row scales) and explicit A8
/// prefill sibling presence.
pub fn install_qwen4_moe_exl3_rtx_package_with_srow(
    manifest: &Path,
    codebook: &str,
    bits: [usize; 2],
    fitq_srow_bytes: Option<u64>,
    ship_a8: bool,
) {
    let book = cuteafd_loader_io::Exl3Codebook::from_marker(codebook).expect("EXL3 codebook");
    let package = book.package_name("qwen4moe", &bits);
    for (tp, intermediate) in [(1u64, 512u64), (2, 256)] {
        let root = manifest.parent().unwrap().join(format!("exl3/{package}/rtx-tp{tp}"));
        for capacity in crate::placement::inventory::exl3_capacities(4096) {
            let mut exports = vec![(format!("m{capacity}"), None)];
            if ship_a8 && capacity > u64::from(super::fitq_prefill::ROUTED_DECODE_ROWS) {
                exports.push((format!("m{capacity}-a8"), Some("a8")));
            }
            for (directory, activations) in exports {
                let path = root.join(directory);
                fs::create_dir_all(&path).unwrap();
                let mut value = json!({"capacity": capacity, "hidden": 2048, "experts": 256,
                    "intermediate": intermediate, "top_k": 8, "bits": bits, "output_dtype": "fp32",
                    "trellis_lut": {"bytes": 32}, "buffers": {"scratch": {"allocation": "scratch", "dtype": "f32",
                        "bytes": capacity * intermediate * if activations.is_some() { 3 } else { 2 },
                        "zero_on_create": false}}});
                if codebook != "mcg" { value["codebook"] = json!(codebook); }
                if let Some(srow) = fitq_srow_bytes { value["fitq_srow_bytes"] = json!(srow); }
                if let Some(activations) = activations { value["activations"] = json!(activations); }
                fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&value).unwrap()).unwrap();
            }
        }
    }
}
