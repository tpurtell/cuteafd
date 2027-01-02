use super::*;
use cuteafd_loader_plan::{plan, plan::testing::t, plan::testing::write_snapshot, plan::testing::Tensor, plan::ExpertPlacement, plan::PlanOptions};
#[cfg(test)]
use cuteafd_loader_plan::plan::RuntimeStatus;
#[cfg(test)]
use cuteafd_loader_io::{qwen::GdnOutputGate, qwen::HybridAttention};
use serde_json::{json, Value};

fn config(hidden: usize, intermediate: usize, heads: usize, values: usize, layers: usize) -> Value {
    json!({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "hidden_size": hidden, "intermediate_size": intermediate,
        "num_hidden_layers": layers, "vocab_size": 64, "num_attention_heads": heads, "num_key_value_heads": 4,
        "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": values,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "layer_types": (0..layers).map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(),
        "full_attention_interval": 4, "hidden_act": "silu", "attention_bias": false, "attn_output_gate": true,
        "output_gate_type": "swish", "mamba_ssm_dtype": "float32", "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144, "mtp_num_hidden_layers": 0, "tie_word_embeddings": false,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10], "mrope_interleaved": true}}})
}

fn tensors(fp8: bool) -> Vec<Tensor> {
    let mut out = vec![t("model.language_model.embed_tokens.weight", "BF16", &[64, 4096]),
        t("lm_head.weight", "BF16", &[64, 4096]), t("model.language_model.norm.weight", "BF16", &[4096])];
    for layer in 0..4 {
        let p = format!("model.language_model.layers.{layer}");
        for name in ["input_layernorm", "post_attention_layernorm"] {
            out.push(t(format!("{p}.{name}.weight"), "BF16", &[4096]));
        }
        let mut projection = |name: &str, n: usize, k: usize| {
            out.push(t(format!("{p}.{name}.weight"), if fp8 { "F8_E4M3" } else { "BF16" }, &[n, k]));
            if fp8 { out.push(t(format!("{p}.{name}.weight_scale_inv"), "BF16", &[n.div_ceil(128), k.div_ceil(128)])); }
        };
        projection("mlp.gate_proj", 12288, 4096);
        projection("mlp.up_proj", 12288, 4096);
        projection("mlp.down_proj", 4096, 12288);
        if layer == 3 {
            projection("self_attn.q_proj", 8192, 4096);
            projection("self_attn.k_proj", 1024, 4096);
            projection("self_attn.v_proj", 1024, 4096);
            projection("self_attn.o_proj", 4096, 4096);
            for name in ["q_norm", "k_norm"] { out.push(t(format!("{p}.self_attn.{name}.weight"), "BF16", &[256])); }
        } else {
            projection("linear_attn.in_proj_qkv", 8192, 4096);
            projection("linear_attn.in_proj_z", 4096, 4096);
            projection("linear_attn.out_proj", 4096, 4096);
            for name in ["in_proj_a", "in_proj_b"] { out.push(t(format!("{p}.linear_attn.{name}.weight"), "BF16", &[32, 4096])); }
            out.push(t(format!("{p}.linear_attn.conv1d.weight"), "BF16", &[8192, 1, 4]));
            out.push(t(format!("{p}.linear_attn.A_log"), "F32", &[32]));
            out.push(t(format!("{p}.linear_attn.dt_bias"), "BF16", &[32]));
            out.push(t(format!("{p}.linear_attn.norm.weight"), "F32", &[128]));
        }
    }
    out
}

pub fn native_planner_fixture() -> (tempfile::TempDir, PlanOptions, crate::placement::families::qwen3_5::NativeBuffers, Value) {
    use crate::placement::families::qwen3_5::NativeBuffers;
    let dir = tempfile::tempdir().unwrap();
    let raw = config(4096, 12288, 16, 32, 4);
    let cfg = Qwen35Config::from_hf(&raw).unwrap();
    write_snapshot(dir.path(), &raw, &tensors(false), None);
    let buffers = NativeBuffers::new(&cfg, 1024, 4, 10).unwrap();
    let mut programs = Vec::new();
    for (op, rows) in crate::placement::families::qwen3_5::native_program_inventory(false) {
        let mut pointers = match op {
            "norm" => vec!["x", "weight", "out"], "add" => vec!["a", "b", "out"],
            "gdn_commit" => vec!["state", "conv_state", "replay", "tables"],
            "gdn" => vec!["x", "w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out", "conv_state", "state", "slots", "seq_first", "out"],
            "attn_projection" => vec!["x", "w_in", "scratch"],
            "attn_post" => vec!["proj", "q_norm", "k_norm", "rope_positions", "kv_slots", "kv_cache", "query", "gate"],
            "full_gqa" => vec!["query", "kv_cache", "positions", "page_table", "out", "scratch"],
            "attn_o" => vec!["attn", "gate", "w_o", "out", "scratch"],
            "ffn" => vec!["x", "w_gate_up", "w_down", "out", "scratch"], _ => unreachable!(),
        };
        if op == "gdn" { if rows == 64 { pointers.push("replay"); } pointers.push("scratch"); }
        let scalars = match op { "gdn_commit" | "full_gqa" => 3, "gdn" if rows == 64 => 2, _ => 1 };
        let name = crate::placement::families::qwen3_5::native_program_name("qwen35", op, rows,
            cuteafd_core::GqaRowServingLayout::Bf16, false);
        let in_width = if op == "gdn" { 12352 } else { 10240 };
        programs.push(json!({"name":name, "capacity_rows":rows,
            "geometry":{"hidden":4096,"max_rows":rows,"eps":1e-6,"zero_centered":true,
                "key_heads":16,"value_heads":32,"head_dim":if op == "gdn" {128} else {256},
                "in_width":in_width,"output_gate":"silu","fp8_weights":false,"norm_dtype":"torch.float32",
                "channels":8192,"replay_rows":64,"replay_bytes":buffers.replay_per_layer,
                "heads":16,"kv_heads":4,"record_bytes":4096,"kv_format":"bf16","indexed":false,"rope_dim":64,
                "rope_theta":10000000.0,"page_rows":64,"max_splits":1,"causal":true,
                "empty_rows_zero":true,"width":4096,"intermediate":12288},
            "pointers":pointers.iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
            "scalars":(0..scalars).map(|_| json!({"type":"int32"})).collect::<Vec<_>>(),
            "scratch_bytes_at_capacity":if op == "attn_post" { json!({}) } else { json!({"scratch":1024}) }}));
    }
    let compact = programs.iter().filter(|entry| {
        let name = entry["name"].as_str().unwrap();
        name.contains("attn_post") || name.contains("full_gqa")
    }).cloned().map(|mut entry| {
        let name = entry["name"].as_str().unwrap();
        entry["name"] = json!(if name.ends_with("attn_post") { format!("{name}_kv_fp8") }
            else { name.replace("_m", "_kv_fp8_m") });
        entry["geometry"]["record_bytes"] = json!(2080);
        entry["geometry"]["kv_format"] = json!("fp8");
        entry
    }).collect::<Vec<_>>();
    programs.extend(compact);
    let manifest = dir.path().join("PROGRAMS.json");
    let exports = json!({"programs":programs});
    std::fs::write(&manifest, serde_json::to_vec(&exports).unwrap()).unwrap();
    let options = PlanOptions { placement: ExpertPlacement::Local, vision: plan::MediaMode::Off,
        audio: plan::MediaMode::Off, layout: Some(plan::layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], concurrency: 4, state_slots: Some(4), prefix_slots: Some(10), native_mtp_layers: 0,
            pool_tokens: Some(262144), workspace_manifest: Some(manifest.clone()),
            dense_qwen_kv: cuteafd_core::GqaRowServingLayout::Bf16, ..Default::default() }),
        ..Default::default() };
    (dir, options, buffers, exports)
}

#[test]
fn native_dspark_high_concurrency_admits_and_matches_anchor_only_inventory() {
    let (dir, mut options, _, _) = native_planner_fixture();
    let draft = tempfile::tempdir().unwrap();
    let config = json!({"architectures":["DSparkDraftModel"], "hidden_size":4096,
        "intermediate_size":8192,"num_hidden_layers":1,"num_attention_heads":32,
        "num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-6,
        "rope_parameters":{"rope_type":"default","rope_theta":10000.0},
        "vocab_size":64,"hidden_act":"silu","layer_types":["full_attention"],
        "sliding_window":null,"block_size":7,"markov_rank":256,"markov_head_type":"vanilla",
        "enable_confidence_head":true,"confidence_head_with_markov":true,
        "dflash_config":{"projector_type":"dspark","mask_token_id":63,"target_layer_ids":[0]}});
    std::fs::write(draft.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let cfg = cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::from_json(&config).unwrap();
    let tensors = std::cell::RefCell::new(Vec::new());
    cuteafd_loader_plan::formats::block_dspark::block_dspark_weight_recipe(&cfg,
        |name, shape| { tensors.borrow_mut().push(t(name, "BF16", shape)); Ok::<_, ()>(()) },
        |parts, cols| { for (name, rows) in parts { tensors.borrow_mut().push(t(*name, "BF16", &[*rows, cols])); } Ok(()) }).unwrap();
    let tensors = tensors.into_inner();
    cuteafd_loader_plan::plan::testing::write_safetensors(&draft.path().join("model.safetensors"), &tensors);
    use crate::placement::families::qwen3_5::DrafterBytes;
    use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
    let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("qwen3_5/dspark/gpu0",
        cuteafd_loader_plan::formats::block_dspark::block_dspark_arena_requests(draft.path(), GlmDraftRepresentation::Bf16Only).unwrap()).unwrap();
    let charge = DrafterBytes::block_dspark(draft.path(), &config, 17, 142, 262144, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
    assert_eq!(charge.weight_arena, Some(("qwen3_5/dspark/gpu0", arena.bytes() as u64)));
    assert_eq!(charge.weights.0, arena.payload_bytes() as u64);
    let checkpoint = plan::Checkpoint::open(dir.path()).unwrap();
    let target_cfg = Qwen35Config::from_hf(&checkpoint.config).unwrap();
    let target = weight_layout::target_arena(&checkpoint, &target_cfg, cuteafd_core::DType::F32,
        weight_layout::DenseFormat::Bf16).unwrap();
    for c in [17, 32, 33, 64] {
        let layout = options.layout.as_mut().unwrap();
        layout.concurrency = c;
        layout.state_slots = None;
        layout.prefix_slots = Some(0);
        layout.dense_qwen_drafter_snapshot = Some(draft.path().into());
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(report.fits && report.native_serving_admitted, "C{c}: {:?}", report.hints);
        assert_eq!(report.cache_requirements.as_ref().unwrap().concurrency as u64, c);
        let memory = report.memory_layout.unwrap();
        let supported = cuteafd_loader_plan::formats::block_dspark::supports_sequences(c as usize);
        assert_eq!(memory.notes.iter().any(|note| note.contains("anchor-only")), !supported);
        if supported {
            assert_eq!(memory.devices[0].items.iter().filter(|item| item.group == "weight arena")
                .map(|item| item.bytes).sum::<u64>(), (target.bytes() + arena.bytes()) as u64);
        } else {
            options.layout.as_mut().unwrap().dense_qwen_drafter_snapshot = None;
            let plain = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap().memory_layout.unwrap();
            assert_eq!(memory.devices, plain.devices);
            assert_eq!(memory.pool_tokens, plain.pool_tokens);
        }
    }
    let missing = tensors.into_iter().filter(|(name, _, _)| name != "layers.0.self_attn.q_proj.weight").collect::<Vec<_>>();
    cuteafd_loader_plan::plan::testing::write_safetensors(&draft.path().join("model.safetensors"), &missing);
    assert!(DrafterBytes::block_dspark(draft.path(), &config, 17, 142, 262144, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
}

#[test]
fn qwen38_dspark_and_mtp_fp8_admission_savings_and_format_fail_closed() {
    use crate::placement::families::qwen3_5::DrafterBytes;
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowKvLayout};

    // Qwen 3.8 DSpark release geometry: 5 layers, 8 KV heads, head_dim 128, 262,144 pool tokens (4096 pages).
    let draft = tempfile::tempdir().unwrap();
    let config = json!({"architectures":["DSparkDraftModel"], "hidden_size":5120,
        "intermediate_size":12288,"num_hidden_layers":5,"num_attention_heads":32,
        "num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-6,
        "rope_parameters":{"rope_type":"default","rope_theta":10000.0},
        "vocab_size":64,"hidden_act":"silu","layer_types":vec!["full_attention"; 5],
        "sliding_window":null,"block_size":7,"markov_rank":256,"markov_head_type":"vanilla",
        "enable_confidence_head":true,"confidence_head_with_markov":true,
        "dflash_config":{"projector_type":"dspark","mask_token_id":63,"target_layer_ids":[0,1,2,3,4]}});
    std::fs::write(draft.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let cfg = cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::from_json(&config).unwrap();
    let tensors = std::cell::RefCell::new(Vec::new());
    cuteafd_loader_plan::formats::block_dspark::block_dspark_weight_recipe(&cfg,
        |name, shape| { tensors.borrow_mut().push(t(name, "BF16", shape)); Ok::<_, ()>(()) },
        |parts, cols| { for (name, rows) in parts { tensors.borrow_mut().push(t(*name, "BF16", &[*rows, cols])); } Ok(()) }).unwrap();
    cuteafd_loader_plan::plan::testing::write_safetensors(&draft.path().join("model.safetensors"), &tensors.into_inner());

    let bf16 = DrafterBytes::block_dspark(draft.path(), &config, 16, 188, 262144, GqaPlaneKvLayout::Bf16).unwrap();
    let fp8 = DrafterBytes::block_dspark(draft.path(), &config, 16, 188, 262144, GqaPlaneKvLayout::Fp8).unwrap();
    let i8 = DrafterBytes::block_dspark(draft.path(), &config, 16, 188, 262144, GqaPlaneKvLayout::I8).unwrap();
    // One page in each K or V ring owns 64 aligned K1 records of eight 128-wide heads.
    assert_eq!(i8.pools, vec![64 * 1072; 5 * 2]);
    assert_eq!(i8.workspace_requests, fp8.workspace_requests);
    assert_eq!(i8.weights, fp8.weights);
    let pages: u64 = 262144 / 64;
    let bf16_pool_bytes: u64 = bf16.pools.iter().sum::<u64>() * pages;
    let fp8_pool_bytes: u64 = fp8.pools.iter().sum::<u64>() * pages;
    // 5 layers * 2 planes * 262144 * (2048 - 1056) = 2,600,468,480 B (~2.42 GiB saved).
    assert_eq!(bf16_pool_bytes, 5 * 2 * 262144 * 2048);
    assert_eq!(fp8_pool_bytes, 5 * 2 * 262144 * 1056);
    assert_eq!(bf16_pool_bytes - fp8_pool_bytes, 2_600_468_480);
    assert_eq!(bf16.weights, fp8.weights);

    // Native MTP (4 KV heads, head_dim 256, hidden 5120): 64 * (4096 - 2080) = 129,024 B/page saved.
    let mtp_dir = tempfile::tempdir().unwrap();
    let mtp_cfg = Qwen35Config { hidden: 5120, intermediate: 17408, vocab: 64,
        attention: vec![cuteafd_loader_io::qwen::HybridAttention::Full], heads: 24, kv_heads: 4, head_dim: 256,
        gdn: cuteafd_loader_io::qwen::GdnGeometry { key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: cuteafd_loader_io::qwen::GdnOutputGate::Silu },
        rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 1, tied_embeddings: false };
    let mut mtp_tensors = Vec::new();
    for (name, shape) in [
        ("mtp.layers.0.input_layernorm.weight", vec![5120]),
        ("mtp.layers.0.post_attention_layernorm.weight", vec![5120]),
        ("mtp.layers.0.mlp.down_proj.weight", vec![5120, 17408]),
        ("mtp.layers.0.mlp.gate_proj.weight", vec![17408, 5120]),
        ("mtp.layers.0.mlp.up_proj.weight", vec![17408, 5120]),
        ("mtp.layers.0.self_attn.q_proj.weight", vec![2 * 24 * 256, 5120]),
        ("mtp.layers.0.self_attn.k_proj.weight", vec![4 * 256, 5120]),
        ("mtp.layers.0.self_attn.v_proj.weight", vec![4 * 256, 5120]),
        ("mtp.layers.0.self_attn.q_norm.weight", vec![256]),
        ("mtp.layers.0.self_attn.k_norm.weight", vec![256]),
        ("mtp.layers.0.self_attn.o_proj.weight", vec![5120, 24 * 256]),
        ("mtp.fc.weight", vec![5120, 2 * 5120]),
        ("mtp.norm.weight", vec![5120]),
        ("mtp.pre_fc_norm_hidden.weight", vec![5120]),
        ("mtp.pre_fc_norm_embedding.weight", vec![5120]),
    ] {
        mtp_tensors.push(t(name, "BF16", &shape));
    }
    std::fs::write(mtp_dir.path().join("config.json"), b"{}").unwrap();
    cuteafd_loader_plan::plan::testing::write_safetensors(&mtp_dir.path().join("model.safetensors"), &mtp_tensors);
    let mtp_ckpt = plan::Checkpoint::open(mtp_dir.path()).unwrap();
    let mtp_bf16 = DrafterBytes::native_mtp(&mtp_ckpt, &mtp_cfg, GqaRowKvLayout::Bf16).unwrap();
    let mtp_fp8 = DrafterBytes::native_mtp(&mtp_ckpt, &mtp_cfg, GqaRowKvLayout::Fp8).unwrap();
    assert_eq!(mtp_bf16.pools, vec![64 * 4096, 5120 * 2]);
    assert_eq!(mtp_fp8.pools, vec![64 * 2080, 5120 * 2]);
    assert_eq!((mtp_bf16.pools[0] - mtp_fp8.pools[0]) * pages, 528_482_304);
    assert_eq!(mtp_bf16.weights, mtp_fp8.weights);
    drop(mtp_dir);

    // Unsupported formats fail closed before reaching admission.
    assert_eq!("i8".parse::<GqaPlaneKvLayout>().unwrap(), GqaPlaneKvLayout::I8);
    assert!(GqaPlaneKvLayout::I8.qwen_mtp().is_err());
    for bad in ["int8", "i4"] {
        assert!(bad.parse::<GqaPlaneKvLayout>().is_err(), "{bad} must fail closed");
        assert!(bad.parse::<GqaRowKvLayout>().is_err(), "{bad} must fail closed");
    }
}

#[test]
fn native_mtp_planner_validates_draft_kv_programs_and_shared_scratch() {
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
    let (dir, mut options, _, exports) = native_planner_fixture();
    let mut raw = config(4096, 12288, 16, 32, 4);
    raw["text_config"]["mtp_num_hidden_layers"] = json!(1);
    let mut weights = tensors(false);
    for (name, shape) in [
        ("mtp.layers.0.input_layernorm.weight", vec![4096]),
        ("mtp.layers.0.post_attention_layernorm.weight", vec![4096]),
        ("mtp.layers.0.mlp.down_proj.weight", vec![4096, 12288]),
        ("mtp.layers.0.mlp.gate_proj.weight", vec![12288, 4096]),
        ("mtp.layers.0.mlp.up_proj.weight", vec![12288, 4096]),
        ("mtp.layers.0.self_attn.q_proj.weight", vec![8192, 4096]),
        ("mtp.layers.0.self_attn.k_proj.weight", vec![1024, 4096]),
        ("mtp.layers.0.self_attn.v_proj.weight", vec![1024, 4096]),
        ("mtp.layers.0.self_attn.q_norm.weight", vec![256]),
        ("mtp.layers.0.self_attn.k_norm.weight", vec![256]),
        ("mtp.layers.0.self_attn.o_proj.weight", vec![4096, 4096]),
        ("mtp.fc.weight", vec![4096, 8192]),
        ("mtp.norm.weight", vec![4096]),
        ("mtp.pre_fc_norm_hidden.weight", vec![4096]),
        ("mtp.pre_fc_norm_embedding.weight", vec![4096]),
    ] {
        weights.push(t(name, "BF16", &shape));
    }
    write_snapshot(dir.path(), &raw, &weights, None);
    let manifest = options.layout.as_ref().unwrap().workspace_manifest.clone().unwrap();
    {
        let layout = options.layout.as_mut().unwrap();
        layout.dense_qwen_mtp = true;
        layout.dense_qwen_kv = GqaRowServingLayout::Bf16;
        layout.dense_qwen_draft_kv = Some(GqaPlaneKvLayout::Fp8);
    }

    // (a) Missing MTP program variant for draft_kv_format fails closed at plan time
    // even when every target KV program is present.
    let mut missing = exports.clone();
    missing["programs"].as_array_mut().unwrap()
        .retain(|entry| entry["name"] != "qwen35_full_gqa_kv_fp8_m64");
    std::fs::write(&manifest, serde_json::to_vec(&missing).unwrap()).unwrap();
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.fits && !refused.native_serving_admitted, "{:?}", refused.hints);
    assert!(refused.hints.iter().any(|hint| hint.what.contains("qwen35_full_gqa_kv_fp8_m64")
        || hint.how.contains("qwen35_full_gqa_kv_fp8_m64")), "{:?}", refused.hints);

    // (b) When draft_kv_format != target_kv_format and the MTP variant needs larger scratch,
    // shared target scratch (`planes.6`) is sized to max(target_scratch, mtp_scratch).
    let mut larger_mtp = exports.clone();
    for entry in larger_mtp["programs"].as_array_mut().unwrap() {
        if entry["name"] == "qwen35_full_gqa_kv_fp8_m64" {
            entry["scratch_bytes_at_capacity"] = json!({"scratch": 65536});
        }
    }
    std::fs::write(&manifest, serde_json::to_vec(&larger_mtp).unwrap()).unwrap();
    let fp8_mtp = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(fp8_mtp.fits && fp8_mtp.native_serving_admitted, "{:?}", fp8_mtp.hints);
    let scratch_group_bytes = |report: &plan::PlanReport| -> u64 {
        report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|item| item.group == "native step planes and scratch")
            .map(|item| item.bytes).sum()
    };

    // Matching target/MTP BF16 keeps target's 1024-byte scratch.
    options.layout.as_mut().unwrap().dense_qwen_draft_kv = Some(GqaPlaneKvLayout::Bf16);
    let bf16_mtp = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(bf16_mtp.fits && bf16_mtp.native_serving_admitted, "{:?}", bf16_mtp.hints);
    assert_eq!(scratch_group_bytes(&fp8_mtp) - scratch_group_bytes(&bf16_mtp), 65536 - 1024);

    // Direct planner callers omitting dense_qwen_draft_kv resolve bf16 for native MTP (and i8 for
    // external dSpark), while explicit Some(i8) with dense_qwen_mtp still fails closed.
    let dspark_default = plan::layout::LayoutOptions::default();
    assert_eq!(dspark_default.dense_qwen_draft_kv, None);
    assert_eq!(dspark_default.dense_qwen_draft_kv_format(), GqaPlaneKvLayout::I8);
    let mtp_default = plan::layout::LayoutOptions { dense_qwen_mtp: true, ..Default::default() };
    assert_eq!(mtp_default.dense_qwen_draft_kv_format(), GqaPlaneKvLayout::Bf16);

    options.layout.as_mut().unwrap().dense_qwen_draft_kv = None;
    let implicit_bf16_mtp = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(implicit_bf16_mtp.fits && implicit_bf16_mtp.native_serving_admitted, "{:?}", implicit_bf16_mtp.hints);
    assert_eq!(scratch_group_bytes(&implicit_bf16_mtp), scratch_group_bytes(&bf16_mtp));

    options.layout.as_mut().unwrap().dense_qwen_draft_kv = Some(GqaPlaneKvLayout::I8);
    let refused_i8_mtp = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused_i8_mtp.fits && !refused_i8_mtp.native_serving_admitted, "{:?}", refused_i8_mtp.hints);
    assert!(refused_i8_mtp.hints.iter().any(|hint| hint.what.contains("i8") || hint.how.contains("i8")),
        "{:?}", refused_i8_mtp.hints);
}

#[test]
fn native_planner_uses_export_contract_and_exact_dense_allocations() {
    let (dir, options, buffers, mut exports) = native_planner_fixture();
    let manifest = options.layout.as_ref().unwrap().workspace_manifest.as_ref().unwrap();
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(report.fits && report.placement_supported && report.native_serving_admitted);
    assert!(report.wip_launchable());
    assert!(report.executable());
    let deployment_options = plan::deployment::DeploymentOptions { rtx_gpus: 1, ..Default::default() };
    let deployment = plan::deployment::DeploymentSpec::from_report(&report, &deployment_options).unwrap();
    assert!(deployment.wip_launchable && deployment.executable);
    let memory = report.memory_layout.unwrap();
    assert_eq!(memory.pool_tokens, 262144, "{:?}", report.hints);
    assert_eq!(memory.devices.len(), 1);
    let checkpoint = plan::Checkpoint::open(dir.path()).unwrap();
    let cfg = Qwen35Config::from_hf(&checkpoint.config).unwrap();
    let arena = weight_layout::target_arena(&checkpoint, &cfg, cuteafd_core::DType::F32,
        weight_layout::DenseFormat::Bf16).unwrap();
    assert_eq!(memory.devices[0].items.iter().filter(|item| item.group == "weight arena")
        .map(|item| item.bytes).sum::<u64>(), arena.bytes() as u64);
    // The arena pays its own single tail; the view-less runtime owners pay one
    // shared SM120 backing forecast beside it.
    let tail = cuteafd_loader_placement::placement::planner::allocation_granularity_forecast(&[arena.bytes() as u64]).unwrap();
    let tails = memory.devices[0].items.iter()
        .filter(|item| item.group == cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP)
        .map(|item| (item.format.as_str(), item.bytes)).collect::<Vec<_>>();
    assert_eq!(tails.iter().find(|(source, _)| *source == format!("{}.tail (SM120 direct cudaMalloc, \
        driver/runtime13020 LAZY, #1454 2026-11-08, sizes-only forecast)", arena.id())).unwrap().1, tail);
    assert!(tails.iter().any(|(source, _)| source.starts_with("dense.runtime.tail")));
    assert!(memory.devices[0].items.iter().any(|item| item.group == "exact retained prefix marks"
        && item.bytes == buffers.prefix as u64));
    assert!(memory.notes.iter().any(|note| note.contains("bounded decode/verify graph reserve")));
    for ranks in 1..=8 {
        let mut spark_options = PlanOptions { placement: ExpertPlacement::Sparks { ranks }, ..options.clone() };
        spark_options.layout.as_mut().unwrap().spark_bytes = 121 << 30;
        let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &spark_options, crate::FAMILIES).unwrap();
        assert!(!refused.fits && !refused.placement_supported && !refused.native_serving_admitted
            && !refused.wip_launchable());
        assert!(refused.hints.iter().any(|hint| hint.what.contains("no Spark layout")));
        assert!(refused.memory_layout.unwrap().devices.is_empty());
    }
    exports["programs"][0]["geometry"]["zero_centered"] = json!(false);
    std::fs::write(&manifest, serde_json::to_vec(&exports).unwrap()).unwrap();
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.fits && !refused.placement_supported && !refused.native_serving_admitted
        && !refused.wip_launchable());
    assert!(refused.hints.iter().any(|hint| hint.what.contains("zero-centered")));
    assert!(refused.memory_layout.unwrap().devices.is_empty());
    exports["programs"][0]["geometry"]["zero_centered"] = json!(true);
    exports["programs"][0]["pointers"][0]["name"] = json!("wrong_input");
    std::fs::write(&manifest, serde_json::to_vec(&exports).unwrap()).unwrap();
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.fits && !refused.placement_supported && !refused.native_serving_admitted
        && !refused.wip_launchable());
    assert!(refused.hints.iter().any(|hint| hint.what.contains("pointer order")));
}

#[test]
fn native_planner_enforces_independent_checkpoint_weight_and_storage_limits() {
    use crate::placement::families::qwen3_5::NativeWeights;
    use cuteafd_core::DType;
    let (dir, mut options, _, _) = native_planner_fixture();
    let checkpoint = plan::Checkpoint::open(dir.path()).unwrap();
    let cfg = Qwen35Config::from_hf(&checkpoint.config).unwrap();
    let owners = NativeWeights::native(&checkpoint, &cfg, DType::F32).unwrap();
    let required = owners.layers.iter().sum::<u64>() + owners.embedding + owners.norm + owners.head;
    assert!(required > 0);
    options.coordinator_budget_bytes = required;
    let accepted = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(accepted.fits && accepted.native_serving_admitted, "{:?}", accepted.hints);
    assert_eq!(accepted.memory_layout.as_ref().unwrap().pool_tokens, 262144);

    options.coordinator_budget_bytes = required - 1;
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.fits && !refused.native_serving_admitted);
    let message = format!("rtx0 resident weights need {required} bytes, over the {} byte weight budget", required - 1);
    assert!(refused.hints.iter().any(|hint| hint.what.contains(&message)), "{:?}", refused.hints);

    // One byte short of the admitted owners must refuse rather than shrink the
    // fixed context, now that no opaque growth allowance pads the ledger.
    let accepted_bytes = accepted.memory_layout.as_ref().unwrap().devices[0].used_bytes();
    assert!(accepted_bytes > (1 << 20));
    options.coordinator_budget_bytes = required;
    options.layout.as_mut().unwrap().rtx_bytes = vec![accepted_bytes - 1];
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.fits && !refused.native_serving_admitted);
    assert!(!refused.hints.iter().any(|hint| hint.what.contains("resident weights need")), "{:?}", refused.hints);
    assert!(refused.hints.iter().any(|hint| hint.what.contains("native placement refused")), "{:?}", refused.hints);
}

#[test]
fn native_planner_resolves_zero_spark_prefill_contract() {
    let (dir, mut options, _, _) = native_planner_fixture();
    for explicit in [false, true] {
        let layout = options.layout.as_mut().unwrap();
        layout.prefill_rows = if explicit { 4096 } else { 0 };
        layout.prefill_unit_rows = explicit.then_some(4096);
        layout.prefill_span_rows = explicit.then_some(4096);
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(report.wip_launchable());
        assert_eq!(report.spark_ranks, 0);
        assert_eq!((report.prefill_unit_rows, report.prefill_waves,
            report.prefill_span_rows, report.prefill_transports),
            (Some(4096), Some(1), Some(4096), Some(0)));
        let deployment_options = plan::deployment::DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        let deployment = plan::deployment::DeploymentSpec::from_report(&report, &deployment_options).unwrap();
        assert_eq!((deployment.prefill_unit_rows, deployment.prefill_waves,
            deployment.prefill_span_rows), (4096, 1, 4096));
        assert!(deployment.peers.is_empty() && deployment.roles.is_empty());
    }
}

#[test]
fn native_planner_refuses_unimplemented_prefill_shapes() {
    let (dir, options, _, _) = native_planner_fixture();
    for (rows, unit, span, waves, lanes) in [
        (2048, None, None, 1, 0), (0, Some(2048), None, 1, 0),
        (0, None, Some(8192), 1, 0), (0, None, None, 2, 0),
        (0, None, None, 1, 2),
    ] {
        let mut options = options.clone();
        let layout = options.layout.as_mut().unwrap();
        layout.prefill_rows = rows;
        layout.prefill_unit_rows = unit;
        layout.prefill_span_rows = span;
        layout.prefill_waves = waves;
        layout.prefill_lanes = lanes;
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(!report.wip_launchable());
        assert!(report.hints.iter().any(|hint| hint.what.contains("prefill")));
    }
}

#[test]
fn dense_default_prefix_geometry_releases_retention_with_host() {
    use cuteafd_core::prefix::{mark_slots_for, mark_slots_with_host};
    use crate::placement::families::qwen3_5::NativeBuffers;
    for (name, hidden, intermediate, heads, values, layers, expected_mark) in [
        ("Qwen3.5-9B", 4096, 12288, 16, 32, 32, 51_511_296),
        ("Qwen3.8-27B", 5120, 17408, 24, 48, 64, 153_944_064),
    ] {
        let cfg = Qwen35Config::from_hf(&config(hidden, intermediate, heads, values, layers)).unwrap();
        let mark = NativeBuffers::new(&cfg, 0, 16, 0).unwrap().mark_bytes as u64;
        assert_eq!(mark, expected_mark);
        let old = mark_slots_for(16, 20, mark, 2 << 30);
        let staged = mark_slots_with_host(16, 20, mark, 2 << 30, true);
        assert_eq!((old, staged), (if layers == 32 { 41 } else { 13 }, 2));
        println!("{name}: C16 entries=20 mark_bytes={mark} slots={old}->{staged} arena_GiB={:.6}->{:.6} freed_GiB={:.6}",
            old as f64 * mark as f64 / (1u64 << 30) as f64,
            staged as f64 * mark as f64 / (1u64 << 30) as f64,
            (old - staged) as f64 * mark as f64 / (1u64 << 30) as f64);
    }
}

#[test]
fn native_planner_prefix_marks_follow_shared_host_rule() {
    use cuteafd_core::{memory_layout::Category, prefix::mark_slots_with_host};
    let (dir, mut options, buffers, _) = native_planner_fixture();
    for host in [false, true] {
        for entries in [0, 1, 20] {
            for lanes in [1, 16, 64] {
                let layout = options.layout.as_mut().unwrap();
                layout.prefix_slots = None;
                layout.concurrency = lanes;
                layout.host_cache_bytes = if host { None } else { Some(0) };
                layout.mimo_prefix_entries = entries;
                let expected = mark_slots_with_host(lanes, entries, buffers.mark_bytes as u64,
                    layout.mimo_prefix_mark_bytes, host);
                let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
                let memory = report.memory_layout.unwrap();
                let prefix = memory.devices[0].by_category().get(&Category::Prefix).copied().unwrap_or(0);
                assert_eq!(prefix, expected * buffers.mark_bytes as u64, "host={host}, entries={entries}, lanes={lanes}");
            }
        }
    }
    // Explicit arena overrides are unchanged by the automatic host-aware sizing.
    for host in [false, true] {
        let layout = options.layout.as_mut().unwrap();
        layout.host_cache_bytes = if host { None } else { Some(0) };
        layout.prefix_slots = Some(7);
        let memory = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap().memory_layout.unwrap();
        assert_eq!(memory.devices[0].by_category()[&Category::Prefix], 7 * buffers.mark_bytes as u64);
    }
}

#[test]
fn native_text_admission_disables_automatic_bundled_vision() {
    use plan::{MediaMode, Status, spec::Component};
    let (dir, mut options, _, _) = native_planner_fixture();
    let mut raw = config(4096, 12288, 16, 32, 4);
    raw["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
        "num_heads":16,"out_hidden_size":4096,"patch_size":16,"temporal_patch_size":2,
        "spatial_merge_size":2,"num_position_embeddings":2304,"in_channels":3,
        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
    let mut weights = tensors(false);
    let mut tower = |name: &str, shape: &[usize], bias: bool| {
        weights.push(t(format!("model.visual.{name}.weight"), "BF16", shape));
        if bias { weights.push(t(format!("model.visual.{name}.bias"), "BF16", &[shape[0]])); }
    };
    tower("patch_embed.proj", &[1152, 3, 2, 16, 16], true);
    tower("pos_embed", &[2304, 1152], false);
    tower("merger.norm", &[1152], true);
    tower("merger.linear_fc1", &[4608, 4608], true);
    tower("merger.linear_fc2", &[4096, 4608], true);
    for layer in 0..27 {
        for (name, shape) in [("norm1", vec![1152]), ("norm2", vec![1152]),
            ("attn.qkv", vec![3456, 1152]), ("attn.proj", vec![1152, 1152]),
            ("mlp.linear_fc1", vec![4304, 1152]), ("mlp.linear_fc2", vec![1152, 4304])] {
            tower(&format!("blocks.{layer}.{name}"), &shape, true);
        }
    }
    write_snapshot(dir.path(), &raw, &weights, None);
    options.vision = MediaMode::Auto;
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert_eq!(report.vision, MediaMode::Off);
    assert!(report.wip_launchable() && report.executable(), "{:?}", report.hints);
    let vision = report.components.iter().find(|c| c.component == Component::Vision).unwrap();
    assert_eq!(vision.status, Status::Disabled);
    assert_eq!(vision.rejected, 0);
    assert_eq!(vision.bytes, 0);
    assert!(report.disabled_media_bytes > 0 && report.encoder.is_none());
    let off = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions { vision: MediaMode::Off, ..options.clone() }, crate::FAMILIES).unwrap();
    assert_eq!(report.memory_layout.as_ref().unwrap().devices[0].used_bytes(),
        off.memory_layout.as_ref().unwrap().devices[0].used_bytes());
    assert_eq!(report.encoder_plan_hash, off.encoder_plan_hash);
    for vision in [MediaMode::Rtx(None), MediaMode::Spark(None)] {
        let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions { vision, ..options.clone() }, crate::FAMILIES).unwrap();
        assert!(!refused.wip_launchable() && !refused.native_serving_admitted);
        assert!(refused.hints.iter().any(|h| h.what.contains("media execution is not qualified")));
    }
}

#[test]
fn automatic_spark_count_retains_native_wip_zero_spark_candidate() {
    let (dir, options, _, _) = native_planner_fixture();
    let report = plan::plan_spark_count_of(&plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap(), &options, 2, None).unwrap();
    assert_eq!(report.spark_ranks, 0);
    assert!(report.native_serving_admitted && report.wip_launchable());
    assert!(report.executable());
    assert!(report.spark_count_warning.as_ref().unwrap().contains("using 0 Sparks"));
    let explicit = plan::plan_spark_count_of(&plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap(), &options, 2, Some(2)).unwrap();
    assert!(!explicit.wip_launchable() && !explicit.executable());
    assert!(explicit.hints.iter().any(|h| h.what.contains("counts that work: [0]")));
}

#[test]
fn dense_default_kv_is_compact_in_planner_and_cache_geometry() {
    use cuteafd_core::GqaRowServingLayout;
    assert_eq!(plan::layout::LayoutOptions::default().dense_qwen_kv, GqaRowServingLayout::I8);
    assert_eq!(cuteafd_loader_placement::serving_capacity::CacheOptions::default().dense_qwen_kv, GqaRowServingLayout::I8);
}

#[test]
fn head_output_is_bounded_for_every_state_slot_count() {
    use crate::{placement::families::qwen3_5::NativeBuffers, placement::families::qwen3_5::VERIFY_ROWS};
    let cfg = Qwen35Config::from_hf(&config(4096, 12288, 16, 32, 32)).unwrap();
    for slots in [1, 4, 16, 64] {
        let buffers = NativeBuffers::new(&cfg, 1024, slots, 10).unwrap();
        assert_eq!(buffers.head_rows, VERIFY_ROWS);
        assert_eq!(buffers.logits, VERIFY_ROWS * cfg.vocab * 4);
    }
}

#[test]
fn bounded_head_planner_equals_runtime_recipe_for_each_kv_format() {
    use crate::placement::families::qwen3_5::NativeBuffers;
    use cuteafd_core::GqaRowServingLayout;
    let (dir, mut options, _, _) = native_planner_fixture();
    let cfg = Qwen35Config::from_hf(&config(4096, 12288, 16, 32, 4)).unwrap();
    for kv in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8] {
        {
            let layout = options.layout.as_mut().unwrap();
            layout.dense_qwen_kv = kv;
            let buffers = NativeBuffers::new(&cfg, 1024, 4, 10).unwrap();
            let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
            assert!(report.wip_launchable(), "{:?}", report.hints);
            let memory = report.memory_layout.unwrap();
            assert_eq!(memory.pool_tokens, 262144);
            let device = &memory.devices[0];
            // The admitted owner groups are the executor's actual allocations.
            for (group, bytes) in [
                ("native step planes and scratch", buffers.planes.iter().sum::<usize>()),
                ("vocabulary head workspace", buffers.head),
                ("logits", buffers.logits),
                ("token ids", buffers.ids),
                ("GDN commit table", buffers.commit),
                ("exact retained prefix marks", buffers.prefix),
                ("block verify marks, logits and taps", buffers.verify.iter().sum::<usize>()),
            ] {
                let bytes_by_group = device.items.iter().filter(|item| item.group == group)
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(bytes_by_group, bytes as u64, "kv={kv}, {group}");
            }
            for (category, bytes) in [
                (cuteafd_core::memory_layout::Category::Kv, buffers.verify[0]),
                (cuteafd_core::memory_layout::Category::Workspace, buffers.verify[1..].iter().sum()),
            ] {
                let item = device.items.iter().find(|item| item.group == "block verify marks, logits and taps"
                    && item.category == category).unwrap();
                assert_eq!(item.bytes, bytes as u64, "kv={kv}, {category:?}");
            }

        }
    }
}

#[test]
fn dense_geometry_and_native_gate_sites() {
    for (h, i, heads, values, layers, kv, state) in [(4096, 12288, 16, 32, 32, 32768, 51511296),
        (5120, 17408, 24, 48, 64, 65536, 153944064)] {
        let cfg = Qwen35Config::from_hf(&config(h, i, heads, values, layers)).unwrap();
        assert_eq!(cfg.gdn.output_gate, GdnOutputGate::Silu);
        assert_eq!(cfg.full_kv_bytes_per_token(cuteafd_core::GqaRowServingLayout::Bf16), kv);
        assert_eq!(cfg.full_kv_bytes_per_token(cuteafd_core::GqaRowServingLayout::Fp8), kv / 4096 * 2080);
        use cuteafd_core::GqaRowServingLayout::{I8, I8I4, I4};
        for layout in [I8, I8I4, I4] {
            let width = layout.record_bytes(cfg.kv_heads, cfg.head_dim);
            assert_eq!(cfg.full_kv_bytes_per_token(layout), kv / 4096 * width);
            let variant = crate::serving_capacity::qwen35_graphs::variant(&cfg, false, layout);
            assert!(variant.contains(&format!("-kv{layout}-")));
            assert!(crate::serving_capacity::qwen35_graphs::layout(&variant).is_none());
        }
        assert_eq!(cfg.recurrent_state_bytes(), state);
        assert_eq!(cfg.attention[3], HybridAttention::Full);
    }
}

#[test]
fn malformed_config_is_not_a_flash_next_alias() {
    let base = config(4096, 12288, 16, 32, 4);
    for (field, value) in [("output_gate_type", json!("sigmoid")), ("hidden_act", json!("gelu")),
        ("num_key_value_heads", json!(3)), ("linear_conv_kernel_dim", json!(0)),
        ("linear_value_head_dim", json!(64)), ("attention_bias", json!(true)),
        ("mamba_ssm_dtype", json!("bfloat16")), ("layer_types", json!(["full_attention"])),
        ("mtp_num_hidden_layers", json!(-1)), ("mtp_num_hidden_layers", json!("1")),
        ("attn_output_gate", json!("true")), ("attention_dropout", json!("zero")),
        ("output_gate_type", json!(false)), ("mamba_ssm_dtype", json!(32)),
        ("tie_word_embeddings", json!("false")), ("mtp_use_dedicated_embeddings", json!(null))] {
        let mut bad = base.clone(); bad["text_config"][field] = value;
        assert!(Qwen35Config::from_hf(&bad).is_err(), "{field}");
    }
}

#[test]
fn bf16_and_native_block_fp8_headers_serve_and_stay_zero_spark() {
    for fp8 in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &config(4096, 12288, 16, 32, 4), &tensors(fp8), None);
        Qwen35Checkpoint::read(dir.path()).unwrap();
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions { placement: ExpertPlacement::Local, ..Default::default() }, crate::FAMILIES).unwrap();
        assert_eq!(report.family.as_deref(), Some("qwen3_5"));
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        assert_eq!(report.executable(), report.wip_launchable(), "{:?}", report.hints);
        assert_eq!(report.spark_ranks, 0);
        assert!(report.experts.is_none() && report.spec.as_ref().unwrap().moe.is_none());
        assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
        assert!(report.components.iter().all(|c| c.rejected == 0), "{:?}", report.components);
    }
}

#[test]
fn missing_or_malformed_projection_is_named() {
    let cfg = config(4096, 12288, 16, 32, 4);
    let dir = tempfile::tempdir().unwrap();
    let mut weights = tensors(false);
    let missing = "model.language_model.layers.0.mlp.up_proj.weight";
    weights.retain(|(name, ..)| name != missing);
    write_snapshot(dir.path(), &cfg, &weights, None);
    assert!(format!("{:#}", Qwen35Checkpoint::read(dir.path()).err().unwrap()).contains(missing));
    let mut weights = tensors(false);
    weights.iter_mut().find(|(name, ..)| name.ends_with("self_attn.q_proj.weight")).unwrap().2 = vec![4096, 4096];
    write_snapshot(dir.path(), &cfg, &weights, None);
    assert!(format!("{:#}", Qwen35Checkpoint::read(dir.path()).err().unwrap()).contains("q_proj.weight"));
    let mut weights = tensors(true);
    weights.iter_mut().find(|(name, ..)| name.ends_with("linear_attn.in_proj_a.weight")).unwrap().1 = "F8_E4M3".into();
    write_snapshot(dir.path(), &cfg, &weights, None);
    assert!(format!("{:#}", Qwen35Checkpoint::read(dir.path()).err().unwrap()).contains("in_proj_a"));
}


#[test]
fn native_compact_admission_keeps_fixed_slots_and_spends_half_the_pool_bytes() {
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_loader_placement::serving_capacity::CacheOptions;
    use cuteafd_core::memory_layout::Category;
    let (dir, mut options, _, _) = native_planner_fixture();
    let mut memories = Vec::new();
    for format in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8] {
        let layout = options.layout.as_mut().unwrap();
        layout.dense_qwen_kv = format;
        layout.pool_tokens = Some(2_097_152);
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(report.native_serving_admitted, "{:?}", report.hints);
        let memory = report.memory_layout.unwrap();
        assert_eq!(memory.pool_tokens, 2_097_152);
        assert!(memory.notes.iter().any(|n| n.contains("fixed slots and prefix marks do not grow")));
        memories.push(memory.devices[0].by_category());
        let cfg = Qwen35Config::from_hf(&config(4096, 12288, 16, 32, 32)).unwrap();
        let bytes = cfg.full_kv_bytes_per_token(format);
        assert_eq!(bytes, if format == GqaRowServingLayout::Bf16 { 32768 } else { 16640 });
        assert_eq!(CacheOptions { dense_qwen_kv: format, ..Default::default() }.dense_qwen_kv, format);
    }
    assert_eq!(memories[0][&Category::Prefix], memories[1][&Category::Prefix]);
    let before = memories[0].get(&Category::Kv).copied().unwrap();
    let after = memories[1].get(&Category::Kv).copied().unwrap();
    // Fixture has one GQA layer; the actual 9B checkpoint has eight.
    assert_eq!(before - after, 2_097_152 * (4096 - 2080));
}

#[test]
fn host_prefix_recipe_uses_the_live_geometry_and_explicit_quota() {
    use cuteafd_loader_placement::placement::planner::Phase;
    use crate::placement::families::qwen3_5::host_prefix_geometry;
    let (dir, mut options, buffers, _) = native_planner_fixture();
    let cfg = Qwen35Config::from_hf(&config(4096, 12288, 16, 32, 4)).unwrap();
    let geometry = host_prefix_geometry(&cfg, 4096, buffers.mark_bytes as u64, None);
    for quota in [Some(0), Some(1 << 30), None] {
        let layout = options.layout.as_mut().unwrap();
        layout.host_cache_bytes = quota;
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(report.fits, "{:?}", report.hints);
        let expected = if quota == Some(0) { 0 } else {
            geometry.resolve(quota, cfg.max_context as u64, 4, 128 << 30,
                geometry.chunk_bytes()).unwrap()
        };
        assert_eq!(report.host_budget_bytes, expected);
        let ledger = report.phase_ledger.unwrap();
        let ready = ledger.phases.iter().find(|row| row.budget == "host" && row.phase == Phase::Ready).unwrap();
        assert!(ready.owned >= expected);
    }
}


#[test]
fn native_two_rtx_uses_exact_contiguous_owners_and_one_backing_per_rank() {
    let (dir, mut options, _, _) = native_planner_fixture();
    options.layout.as_mut().unwrap().rtx_bytes = vec![96 << 30; 2];
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(report.fits && report.placement_supported, "{:?}", report.hints);
    assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    let ledger = report.phase_ledger.as_ref().unwrap();
    let memory = report.memory_layout.as_ref().unwrap();
    assert_eq!(memory.devices.len(), 2);
    let checkpoint = cuteafd_loader_placement::plan::checkpoint::Checkpoint::open(dir.path()).unwrap();
    let cfg = Qwen35Config::from_hf(&checkpoint.config).unwrap();
    let target = weight_layout::target_arena(&checkpoint, &cfg, cuteafd_core::DType::F32, weight_layout::DenseFormat::Bf16).unwrap();
    let backings = memory.devices.iter().flat_map(|device| &device.items)
        .filter(|item| item.group == "weight arena").collect::<Vec<_>>();
    assert_eq!(backings.len(), 2);
    assert!(backings.iter().all(|item| item.bytes > 0));
    assert!(backings.iter().map(|item| item.bytes).sum::<u64>() >= target.payload_bytes() as u64);
    let cache = report.cache_requirements.as_ref().unwrap().target_only_layouts.iter()
        .find(|layout| layout.ranks.len() == 2).unwrap();
    assert_eq!(cache.placement, cuteafd_loader_placement::serving_capacity::KvPlacement::PartitionedLayers);
    assert_eq!(cache.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>(),
        64 * cfg.full_kv_bytes_per_token(cuteafd_core::GqaRowServingLayout::Bf16) as u64);
    assert_eq!(cache.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>(), cfg.recurrent_state_bytes() as u64);
    assert!(!serde_json::to_string(ledger).unwrap().is_empty());
    for placement in [cuteafd_loader_placement::placement::AttentionPlacement::Heads, cuteafd_loader_placement::placement::AttentionPlacement::Context] {
        options.attention_placement = Some(placement);
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(!report.fits);
        assert!(report.hints.iter().any(|hint| hint.what.contains("unbuilt feature") && hint.how.contains("exports")), "{:?}", report.hints);
        assert!(report.memory_layout.as_ref().unwrap().devices.is_empty());
    }
}


#[test]
fn native_single_rtx_context_hint_never_claims_an_executable_context_layout() {
    let (dir, mut options, _, _) = native_planner_fixture();
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Context);
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.executable() && !refused.fits && !refused.placement_supported);
    assert!(refused.hints.iter().any(|hint| hint.what.contains("context attention")
        && hint.how.contains("partitioned KV") && hint.how.contains("#2133")), "{:?}", refused.hints);
    assert!(refused.memory_layout.as_ref().unwrap().devices.is_empty());
    options.attention_placement = None;
    let automatic = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(automatic.executable());
    assert_eq!(automatic.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Heads);
}

#[test]
fn public_plan_and_runtime_share_resolved_pool_with_optional_target_and_growth() {
    use cuteafd_loader_placement::placement::planner::*;
    use crate::{placement::families::qwen3_5, placement::families::qwen3_5::DenseFacts, placement::families::qwen3_5::NativeWeights};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let (dir, mut options, buffers, _) = native_planner_fixture();
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
    let cfg = Qwen35Config::from_hf(&checkpoint.config).unwrap();
    let weights = NativeWeights::native(&checkpoint, &cfg, cuteafd_core::DType::F32).unwrap();
    let arena = weight_layout::target_arena(&checkpoint, &cfg, cuteafd_core::DType::F32,
        weight_layout::DenseFormat::Bf16).unwrap();
    for capacity in [32 << 30, 96 << 30] {
        for target in [None, Some(524_288)] {
            for maximum in [None, Some(100_000_000)] {
                MemoryPolicy { kv_max: maximum, ..Default::default() }.scoped(|| {
                    let layout = options.layout.as_mut().unwrap();
                    layout.rtx_bytes = vec![capacity];
                    layout.pool_tokens = None;
                    layout.target_pool_tokens = target;
                    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
                    assert!(report.executable(), "{:?}", report.hints);
                    let physical_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
                    let budgets = qwen3_5::sampled_budgets(physical_bytes, physical_bytes, Some(capacity),
                        cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram).unwrap();
                    let runtime = qwen3_5::admit(Request { context: Context::resolve(cfg.max_context as u64, None),
                        pool: Pin::Auto, onboard: Pin::Auto, prefill: Pin::Auto, operation: Operation::Serving,
                        resident_weight_limit: None, spark_reply_formats: Default::default() }, budgets,
                        DenseFacts { target_pool: target, graph_variant: "fixture".into(), graphs_enabled: true,
                            cfg: &cfg, weights: &weights, target_arena: &arena, buffers: &buffers, slots: 4,
                            record_bytes: 4096, drafter: None, blas_head: serving::BlasHead::Native,
                            serving: None, host_prefix: serving::HostPrefixOwners { quota_bytes: 0, chunk_bytes: 0 },
                            verify_check: false }).unwrap();
                    let policy = report.phase_ledger.unwrap().pool_policy.unwrap();
                    assert_eq!(Some(policy), runtime.pool_policy);
                    let expected = target.unwrap_or(2 << 20);
                    assert_eq!(policy.target(), expected);
                    if maximum.is_some() { assert!(runtime.pool_tokens > expected); }
                });
            }
        }
    }
}

#[test]
fn split_decode_full_gqa_scratch_is_admitted_and_undersized_fails_closed() {
    let (dir, options, _, exports) = native_planner_fixture();
    let cfg = Qwen35Config::from_hf(&config(4096, 12288, 16, 32, 4)).unwrap();
    let manifest = options.layout.as_ref().unwrap().workspace_manifest.clone().unwrap();
    let required_scratch = crate::placement::families::qwen3_5::full_attention_scratch_bytes(&cfg, 64, 32).unwrap();
    assert_eq!(required_scratch, 33_554_432 + 131_072);

    let baseline = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(baseline.executable(), "{:?}", baseline.hints);
    let scratch_group = |report: &plan::PlanReport| -> u64 {
        report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|item| item.group == "native step planes and scratch")
            .map(|item| item.bytes).sum()
    };

    // Enabling 32-split per-row decode charges the exact split scratch inside `planes.6`.
    let mut split = exports.clone();
    for entry in split["programs"].as_array_mut().unwrap() {
        if entry["name"] == "qwen35_full_gqa_m64" {
            entry["geometry"]["max_splits"] = json!(32);
            entry["geometry"]["split_chunk"] = json!(512);
            entry["geometry"]["per_row_splits"] = json!(true);
            entry["scratch_bytes_at_capacity"] = json!({"scratch": required_scratch});
        }
    }
    std::fs::write(&manifest, serde_json::to_vec(&split).unwrap()).unwrap();
    let admitted = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(admitted.executable(), "{:?}", admitted.hints);
    assert_eq!(scratch_group(&admitted) - scratch_group(&baseline), required_scratch - 1024);

    // Undersized split scratch fails closed at admission.
    let mut undersized = split.clone();
    for entry in undersized["programs"].as_array_mut().unwrap() {
        if entry["name"] == "qwen35_full_gqa_m64" {
            entry["scratch_bytes_at_capacity"] = json!({"scratch": required_scratch - 1024});
        }
    }
    std::fs::write(&manifest, serde_json::to_vec(&undersized).unwrap()).unwrap();
    let refused = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!refused.executable() && !refused.native_serving_admitted, "{:?}", refused.hints);
}

#[test]
fn wave1_dense_qwen_1rtx_i4mr_plans_publicly_for_27b_and_9b_while_2rtx_uncertified_spark_i8i4mr_mtp_and_wide_decode_fail_closed() {
    use cuteafd_core::{GqaRowServingLayout, RHT128_SIGN_TABLES_OWNER};
    use crate::{placement::families::qwen3_5, placement::families::qwen3_5::NativeBuffers};
    use cuteafd_loader_placement::serving_capacity::CacheOptions;

    let build_dense_tensors = |hidden: usize, intermediate: usize, heads: usize, value_heads: usize| -> Vec<Tensor> {
        let q_width = heads * 256;
        let q_proj_out = 2 * q_width;
        let conv_channels = 16 * 128 * 2 + value_heads * 128;
        let gdn_v_width = value_heads * 128;
        let mut out = vec![
            t("model.language_model.embed_tokens.weight", "BF16", &[64, hidden]),
            t("lm_head.weight", "BF16", &[64, hidden]),
            t("model.language_model.norm.weight", "BF16", &[hidden]),
        ];
        for layer in 0..4 {
            let p = format!("model.language_model.layers.{layer}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                out.push(t(format!("{p}.{name}.weight"), "BF16", &[hidden]));
            }
            out.push(t(format!("{p}.mlp.gate_proj.weight"), "BF16", &[intermediate, hidden]));
            out.push(t(format!("{p}.mlp.up_proj.weight"), "BF16", &[intermediate, hidden]));
            out.push(t(format!("{p}.mlp.down_proj.weight"), "BF16", &[hidden, intermediate]));
            if layer == 3 {
                out.push(t(format!("{p}.self_attn.q_proj.weight"), "BF16", &[q_proj_out, hidden]));
                out.push(t(format!("{p}.self_attn.k_proj.weight"), "BF16", &[1024, hidden]));
                out.push(t(format!("{p}.self_attn.v_proj.weight"), "BF16", &[1024, hidden]));
                out.push(t(format!("{p}.self_attn.o_proj.weight"), "BF16", &[hidden, q_width]));
                for name in ["q_norm", "k_norm"] {
                    out.push(t(format!("{p}.self_attn.{name}.weight"), "BF16", &[256]));
                }
            } else {
                out.push(t(format!("{p}.linear_attn.in_proj_qkv.weight"), "BF16", &[conv_channels, hidden]));
                out.push(t(format!("{p}.linear_attn.in_proj_z.weight"), "BF16", &[gdn_v_width, hidden]));
                out.push(t(format!("{p}.linear_attn.out_proj.weight"), "BF16", &[hidden, gdn_v_width]));
                for name in ["in_proj_a", "in_proj_b"] {
                    out.push(t(format!("{p}.linear_attn.{name}.weight"), "BF16", &[value_heads, hidden]));
                }
                out.push(t(format!("{p}.linear_attn.conv1d.weight"), "BF16", &[conv_channels, 1, 4]));
                out.push(t(format!("{p}.linear_attn.A_log"), "F32", &[value_heads]));
                out.push(t(format!("{p}.linear_attn.dt_bias"), "BF16", &[value_heads]));
                out.push(t(format!("{p}.linear_attn.norm.weight"), "F32", &[128]));
            }
        }
        out
    };

    for (prefix, hidden, intermediate, heads, value_heads) in [
        ("qwen38", 5120usize, 17408usize, 24usize, 48usize),
        ("qwen35", 4096usize, 12288usize, 16usize, 32usize),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let raw = config(hidden, intermediate, heads, value_heads, 4);
        let cfg = Qwen35Config::from_hf(&raw).unwrap();
        write_snapshot(dir.path(), &raw, &build_dense_tensors(hidden, intermediate, heads, value_heads), None);
        let buffers = NativeBuffers::new_for_kv(&cfg, 1024, 4, 10, GqaRowServingLayout::I4mr).unwrap();
        let attn_in_width = 2 * (heads + 4) * 256;
        let attn_out_width = heads * 256;
        let gdn_channels = 16 * 128 * 2 + value_heads * 128;
        let gdn_in_width = gdn_channels + value_heads * 128 + 2 * value_heads;

        // Build a complete BF16 + i4mr (with reused base i4m sealers) manifest for this prefix.
        let mut programs = Vec::new();
        for (op, rows) in qwen3_5::native_program_inventory_for_kv(false, GqaRowServingLayout::I4mr) {
            let name = qwen3_5::native_program_name(prefix, op, rows, GqaRowServingLayout::I4mr, false);
            match op {
                "attn_post" => {
                    programs.push(json!({
                        "name": name, "family": prefix, "op": "attn_post",
                        "params": {"max_rows": rows, "kv_format": "i4mr"},
                        "capacity_rows": rows,
                        "geometry": {
                            "hidden": hidden, "max_rows": rows, "heads": heads, "kv_heads": 4, "head_dim": 256,
                            "in_width": attn_in_width, "indexed": false, "rope_dim": 64, "rope_theta": 10000000.0,
                            "eps": 1e-6, "zero_centered": true, "kv_format": "i4mr", "kv_cache": "i4mr",
                            "record_bytes": 1104, "page_rows": 64, "bms_version": 1, "kv_bms_page_version": 1,
                            "block_rows": 16, "header_bytes": 1056, "page_stride_bytes": 74880,
                            "staging_channels": 2048, "staging_row_bytes": 4096,
                            "rht_layout_version": 1, "base_layout": "i4m"
                        },
                        "pointers": [
                            {"name": "proj", "dtype": "bfloat16", "shape": format!("[rows,{attn_in_width}]"), "role": "in"},
                            {"name": "q_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                            {"name": "k_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                            {"name": "rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                            {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                            {"name": "kv_cache", "dtype": "uint8", "shape": "[pages,74880]", "role": "inout"},
                            {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "out"},
                            {"name": "gate", "dtype": "bfloat16", "shape": format!("[rows,{attn_out_width}]"), "role": "out"},
                            {"name": "staging", "dtype": "bfloat16", "shape": "[staging_slots,64,2048]", "role": "inout"},
                            {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                            {"name": "launch_rows", "dtype": "bfloat16", "shape": "[rows,2048]", "role": "out"},
                            {"name": "k_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                            {"name": "v_signs", "dtype": "int32", "shape": "[8]", "role": "in"}
                        ],
                        "scalars": [
                            {"name": "rows", "type": "int32"},
                            {"name": "staging_slot_stride", "type": "int64"},
                            {"name": "launch_rows_stride", "type": "int64"}
                        ],
                        "scratch_bytes_at_capacity": {}
                    }));
                }
                "full_gqa" => {
                    programs.push(json!({
                        "name": name, "family": prefix, "op": "full_gqa",
                        "params": {"max_rows": rows, "max_splits": 1, "kv_format": "i4mr"},
                        "capacity_rows": rows,
                        "geometry": {
                            "max_rows": rows, "heads": heads, "kv_heads": 4, "head_dim": 256,
                            "record_bytes": 1104, "kv_format": "i4mr", "indexed": false, "page_rows": 64,
                            "max_splits": 1, "split_chunk": 0, "per_row_splits": false, "causal": true,
                            "empty_rows_zero": true, "bms_version": 1, "kv_bms_page_version": 1,
                            "block_rows": 16, "header_bytes": 1056, "page_stride_bytes": 74880,
                            "rht_layout_version": 1, "base_layout": "i4m"
                        },
                        "pointers": [
                            {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "in"},
                            {"name": "kv_cache", "dtype": "uint8", "shape": "[pages,74880]", "role": "in"},
                            {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                            {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                            {"name": "out", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "out"},
                            {"name": "scratch", "dtype": "uint8", "shape": "[full_attention_scratch_bytes]", "role": "scratch"},
                            {"name": "v_signs", "dtype": "int32", "shape": "[8]", "role": "in"}
                        ],
                        "scalars": [
                            {"name": "rows", "type": "int32"},
                            {"name": "table_stride", "type": "int32"},
                            {"name": "splits", "type": "int32"}
                        ],
                        "scratch_bytes_at_capacity": {"scratch": 1024}
                    }));
                }
                "bms_seal" | "bms_seal_from" => {
                    let from_rows = op == "bms_seal_from";
                    let (ptrs, scs, mode) = cuteafd_core::bms_seal_abi(from_rows);
                    let cap = if from_rows { 4096usize } else { 64usize };
                    let src_shape = if from_rows { "[rows,2048]" } else { "[staging_slots,64,2048]" };
                    programs.push(json!({
                        "name": name, "family": prefix, "op": op,
                        "params": {"max_rows": cap, "kv_format": "i4m", "mode": mode},
                        "capacity_rows": cap,
                        "geometry": {
                            "kv_heads": 4, "k_dim": 256, "v_dim": 256, "kv_format": "i4m", "kv_cache": "i4m",
                            "bms_version": 1, "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16,
                            "record_bytes": 1104, "header_bytes": 1056, "page_stride_bytes": 74880,
                            "staging_channels": 2048, "staging_row_bytes": 4096, "mode": mode
                        },
                        "pointers": [
                            {"name": ptrs[0], "dtype": "bfloat16", "shape": src_shape, "role": "in"},
                            {"name": ptrs[1], "dtype": "uint8", "shape": "[pages,74880]", "role": "inout"},
                            {"name": ptrs[2], "dtype": "int32", "shape": "[count]", "role": "in"},
                            {"name": ptrs[3], "dtype": "int32", "shape": "[count]", "role": "in"}
                        ],
                        "scalars": scs.iter().map(|(n, ty)| json!({"name": n, "type": ty})).collect::<Vec<_>>(),
                        "scratch_bytes_at_capacity": {}
                    }));
                }
                _ => {
                    let (pointers, scalars, geometry, scratch) = match op {
                        "norm" => (vec!["x", "weight", "out"], vec!["int32"],
                            json!({"hidden":hidden,"eps":1e-6,"zero_centered":true}), json!({"scratch":1024})),
                        "add" => (vec!["a", "b", "out"], vec!["int32"], json!({"hidden":hidden,"width":hidden}), json!({"scratch":1024})),
                        "gdn_commit" => (vec!["state", "conv_state", "replay", "tables"], vec!["int32"; 3],
                            json!({"key_heads":16,"value_heads":value_heads,"channels":gdn_channels,"replay_rows":64,"replay_bytes":buffers.replay_per_layer}),
                            json!({"scratch":1024})),
                        "gdn" => {
                            let mut ptrs = vec!["x", "w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out", "conv_state", "state", "slots", "seq_first", "out"];
                            if rows == 64 { ptrs.push("replay"); }
                            ptrs.push("scratch");
                            (ptrs, vec!["int32"; if rows == 64 { 2 } else { 1 }],
                                json!({"hidden":hidden,"max_rows":rows,"key_heads":16,"value_heads":value_heads,"head_dim":128,
                                    "in_width":gdn_in_width,"eps":1e-6,"output_gate":"silu","fp8_weights":false,"norm_dtype":"torch.float32"}),
                                json!({"scratch":1024}))
                        }
                        "attn_projection" => (vec!["x", "w_in", "scratch"], vec!["int32"],
                            json!({"hidden":hidden,"max_rows":rows,"in_width":attn_in_width,"fp8_weights":false}), json!({"scratch":1024})),
                        "attn_o" => (vec!["attn", "gate", "w_o", "out", "scratch"], vec!["int32"],
                            json!({"hidden":hidden,"max_rows":rows,"width":attn_out_width,"heads":heads,"head_dim":256,"fp8_weights":false}), json!({"scratch":1024})),
                        "ffn" => (vec!["x", "w_gate_up", "w_down", "out", "scratch"], vec!["int32"],
                            json!({"hidden":hidden,"intermediate":intermediate,"max_rows":rows,"fp8_weights":false}), json!({"scratch":1024})),
                        other => unreachable!("unexpected op {other}"),
                    };
                    programs.push(json!({
                        "name": name, "capacity_rows": rows, "geometry": geometry,
                        "pointers": pointers.iter().map(|n| json!({"name": n})).collect::<Vec<_>>(),
                        "scalars": scalars.iter().map(|ty| json!({"type": ty})).collect::<Vec<_>>(),
                        "scratch_bytes_at_capacity": scratch,
                    }));
                }
            }
        }
        let manifest_path = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&json!({"programs": programs})).unwrap()).unwrap();

        let make_opts = |kv: GqaRowServingLayout, rtx_ranks: usize| -> PlanOptions {
            PlanOptions {
                placement: ExpertPlacement::Local,
                vision: plan::MediaMode::Off,
                audio: plan::MediaMode::Off,
                layout: Some(plan::layout::LayoutOptions {
                    rtx_bytes: vec![96 << 30; rtx_ranks],
                    concurrency: 4,
                    state_slots: Some(4),
                    prefix_slots: Some(10),
                    native_mtp_layers: 0,
                    workspace_manifest: Some(manifest_path.clone()),
                    dense_qwen_kv: kv,
                    host_memory: Some(plan::testing::SimulatedHost::raptor().host_ram),
                    ..Default::default()
                }),
                ..Default::default()
            }
        };

        // 1. Positive: 1xRTX i4mr plans cleanly with rht128-sign-tables charged and other_bytes == 0.
        let ok = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &make_opts(GqaRowServingLayout::I4mr, 1), crate::FAMILIES).unwrap();
        assert!(ok.executable() && ok.native_serving_admitted, "{prefix}: {:?}", ok.hints);
        let dev = &ok.memory_layout.as_ref().unwrap().devices[0];
        assert!(dev.items.iter().any(|item| item.group == RHT128_SIGN_TABLES_OWNER && item.bytes == 512), "{prefix}");
        assert!(dev.items.iter().all(|item| item.group != "other"), "{prefix}");

        // Cache geometry also succeeds on 1xRTX i4mr, and refuses 2xRTX and i8:i4mr.
        use cuteafd_loader_plan::plan::family::Family as _;
        let ckpt = plan::Checkpoint::open(dir.path()).unwrap();
        let model = crate::plan::families::qwen35::QWEN35.open(&ckpt).unwrap();
        assert!(model.cache_geometry(CacheOptions { coordinator_ranks: 1, dense_qwen_kv: GqaRowServingLayout::I4mr, ..Default::default() }).is_ok(), "{prefix}");
        assert!(model.cache_geometry(CacheOptions { coordinator_ranks: 2, dense_qwen_kv: GqaRowServingLayout::I4mr, ..Default::default() }).is_err(), "{prefix}");
        assert!(model.cache_geometry(CacheOptions { coordinator_ranks: 1, dense_qwen_kv: GqaRowServingLayout::I8I4mr, ..Default::default() }).is_err(), "{prefix}");

        // 2. Negative: 2xRTX i4mr stays strictly fail-closed (NeedsBmsRollout).
        let dual = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &make_opts(GqaRowServingLayout::I4mr, 2), crate::FAMILIES).unwrap();
        assert!(!dual.executable() && !dual.native_serving_admitted, "{prefix}: {:?}", dual.hints);
        assert!(dual.hints.iter().any(|h| h.what.contains("BMS page format") || h.how.contains("BMS page format")), "{prefix}: {:?}", dual.hints);

        // 3. Negative: Spark vision topology stays strictly fail-closed (no-Spark 1xRTX only).
        let mut spark_opts = make_opts(GqaRowServingLayout::I4mr, 1);
        spark_opts.vision = plan::MediaMode::Spark(Some(0));
        spark_opts.placement = ExpertPlacement::Sparks { ranks: 1 };
        let spark_rep = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &spark_opts, crate::FAMILIES).unwrap();
        assert!(!spark_rep.executable() && !spark_rep.native_serving_admitted, "{prefix} spark: {:?}", spark_rep.hints);
        assert!(spark_rep.hints.iter().any(|h| h.what.contains("BMS page format") || h.how.contains("BMS page format")), "{prefix} spark: {:?}", spark_rep.hints);

        // 4. Negative: i8:i4mr stays strictly fail-closed.
        let mixed = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &make_opts(GqaRowServingLayout::I8I4mr, 1), crate::FAMILIES).unwrap();
        assert!(!mixed.executable() && !mixed.native_serving_admitted, "{prefix}: {:?}", mixed.hints);

        // 5. Negative: i4mr + native MTP stays strictly fail-closed.
        let mut mtp_opts = make_opts(GqaRowServingLayout::I4mr, 1);
        mtp_opts.layout.as_mut().unwrap().dense_qwen_mtp = true;
        let mtp = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &mtp_opts, crate::FAMILIES).unwrap();
        assert!(!mtp.executable() && !mtp.native_serving_admitted, "{prefix}: {:?}", mtp.hints);
        assert!(mtp.hints.iter().any(|h| h.what.contains("refuses native MTP") || h.how.contains("refuses native MTP")), "{prefix}: {:?}", mtp.hints);

        // 6. Negative: i4mr + DECODE_ROWS > 64 stays strictly fail-closed.
        let mut wide_opts = make_opts(GqaRowServingLayout::I4mr, 1);
        wide_opts.decode_rows = Some(128);
        let wide_err = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &wide_opts, crate::FAMILIES).unwrap_err();
        assert!(format!("{wide_err:#}").contains("decode-rows") && format!("{wide_err:#}").contains("64"), "{prefix}: {wide_err:#}");
    }

    // 7. Negative: 9B with a bf16-only manifest (missing i4mr exports) fails closed with missing BMS exports.
    let (dir_9b_bf16, mut opts_9b_bf16, _, _) = native_planner_fixture();
    opts_9b_bf16.layout.as_mut().unwrap().dense_qwen_kv = GqaRowServingLayout::I4mr;
    let missing_rep = cuteafd_loader_plan::plan::testing::plan_with_families(dir_9b_bf16.path(), &opts_9b_bf16, crate::FAMILIES).unwrap();
    assert!(!missing_rep.executable() && !missing_rep.native_serving_admitted, "{:?}", missing_rep.hints);
    assert!(missing_rep.hints.iter().any(|h| h.what.contains("qwen35_attn_post_kv_i4mr") || h.how.contains("qwen35_attn_post_kv_i4mr")), "{:?}", missing_rep.hints);

    // 8. Negative: uncertified dense Qwen width (4B: H=2560, I=9216) with i4mr fails closed on both 1xRTX and 2xRTX.
    let dir_4b = tempfile::tempdir().unwrap();
    let raw_4b = config(2560, 9216, 16, 32, 4);
    write_snapshot(dir_4b.path(), &raw_4b, &build_dense_tensors(2560, 9216, 16, 32), None);
    let mut opts_4b = opts_9b_bf16;
    for rtx_ranks in [1, 2] {
        opts_4b.layout.as_mut().unwrap().rtx_bytes = vec![96 << 30; rtx_ranks];
        opts_4b.layout.as_mut().unwrap().dense_qwen_kv = GqaRowServingLayout::I4mr;
        let rep = cuteafd_loader_plan::plan::testing::plan_with_families(dir_4b.path(), &opts_4b, crate::FAMILIES).unwrap();
        assert!(!rep.executable() && !rep.native_serving_admitted, "4B {rtx_ranks}xRTX: {:?}", rep.hints);
        assert!(rep.hints.iter().any(|h| h.what.contains("BMS page format") || h.how.contains("BMS page format")), "{:?}", rep.hints);
    }
}
