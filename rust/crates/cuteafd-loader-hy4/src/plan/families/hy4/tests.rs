use super::*;
#[cfg(test)]
use crate::{families::hy4::execution::CacheLayout, families::hy4::execution::INDEX_PAGE_BYTES};
#[cfg(test)]
use crate::families::hy4::weight_layout::target_arenas;
use crate::families::hy4::Hy4Config;
#[cfg(test)]
use crate::families::hy4::IndexCacheSchedule;
use cuteafd_core::MlaKvLayout;
#[cfg(test)]
use crate::{families::hy4_common::core_split, families::hy4_common::PAGE_ROWS};
#[cfg(test)]
use crate::placement::families::hy4::HY4 as HY4_EXECUTOR;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_plan::{plan::testing::t, plan::testing::write_snapshot, plan::testing::Tensor, plan::PlanInput, plan::PlanOptions};

const GIB: u64 = 1 << 30;

fn hy4_bf16_snapshot() -> Option<std::path::PathBuf> {
    let hf = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .or_else(|| std::env::var_os("HF_HOME"))
        .map(std::path::PathBuf::from)?;
    let snap = hf.join(
        "hub/models--tencent--Hy4/snapshots/c10c0de5b6f850703fb0a90e65d1c32b558b9167",
    );
    snap.is_dir().then_some(snap)
}

fn hy4_config_json(exl3: bool) -> serde_json::Value {
    let indexer_types: Vec<&str> = (0..78)
        .map(|i| if i == 0 || (i >= 1 && (i - 1) % 4 == 0) { "full" } else { "shared" })
        .collect();
    let layer_types: Vec<&str> = vec!["deepseek_sparse_attention"; 78];
    let mlp_layer_types: Vec<&str> = (0..78).map(|i| if i == 0 { "dense" } else { "sparse" }).collect();
    let mut cfg: serde_json::Value = serde_json::from_str(r#"{
        "architectures": ["HYV4VLForConditionalGeneration"],
        "model_type": "hy_v4_vl",
        "vocab_size": 120832,
        "hidden_size": 6144,
        "num_hidden_layers": 78,
        "image_token_id": 120120,
        "video_token_id": 120124,
        "eos_token_id": 120025,
        "tie_word_embeddings": false,
        "dfly_enable_ihc": false,
        "dfly_mtp_fusion": "slot0",
        "dfly_target_index_topk": 2048,
        "dfly_context_local_window": null,
        "dfly_enable_hidden_correction": true,
        "dfly_num_hidden_layers": 5,
        "dfly_mlp_type": "dense",
        "dfly_mask_token_id": 120009,
        "dfly_target_index_layer": [61, 65, 69, 73, 77],
        "dfly_target_kv_layers": [61, 65, 69, 73, 77],
        "dfly_attn_causal": true,
        "dfly_block_size": 7,
        "text_config": {
            "model_type": "hy_v4",
            "vocab_size": 120832,
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "intermediate_size": 18432,
            "first_k_dense_replace": 1,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "attention_bias": false,
            "enable_ihc": true,
            "gated_mla": true,
            "gating_type": "elementwise",
            "enable_lm_head_fp32": true,
            "learnable_sink": true,
            "tie_word_embeddings": false,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "num_attention_heads": 64,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_head_dim": 256,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.827,
            "swiglu_limit": 10.0,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [12, 10, 10],
                "rope_theta": 10000000,
                "rope_type": "default"
            }
        }
    }"#).expect("valid json");
    cfg["text_config"]["indexer_types"] = serde_json::json!(indexer_types);
    cfg["text_config"]["layer_types"] = serde_json::json!(layer_types);
    cfg["text_config"]["mlp_layer_types"] = serde_json::json!(mlp_layer_types);
    if exl3 {
        cfg["quantization_config"] = serde_json::json!({
            "quant_method": "exl3",
            "format": "exl3",
            "checkpoint_format": "exl3",
            "bits": 4.0,
            "codebook": "mul1",
            "mul1_multiplier": 2212286765u64,
            "expert_bits": 4.0
        });
    }
    cfg
}

/// Build a synthetic header-only 78-layer Hy4 snapshot (either BF16 fused source
/// or EXL3 K4 MUL1 MC with optional compact K6/K8 core and optional bundled DFly2).
fn synthetic_hy4_snapshot(exl3: bool, compact_core_bits: Option<usize>) -> tempfile::TempDir {
    synthetic_hy4_snapshot_ext(exl3, compact_core_bits, false)
}

fn synthetic_hy4_snapshot_ext(
    exl3: bool,
    compact_core_bits: Option<usize>,
    include_dfly2: bool,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let key = format!("hy4-synth-v1-{exl3}-{compact_core_bits:?}-{include_dfly2}");
    cuteafd_loader_plan::plan::testing::snapshot_with_source(dir.path(), &key, include_bytes!("tests.rs"), |dest| {
        let cfg_json = hy4_config_json(exl3);
        let parsed = Hy4Config::from_hf(&cfg_json).unwrap();
        let (h, v, hc) = (parsed.hidden, parsed.vocab_size, parsed.hc_mult);
        let mut tensors: Vec<Tensor> = vec![
            t("model.embed_tokens.weight", "BF16", &[v, h]),
            t("model.norm.weight", "BF16", &[h]),
            t("model.hc_head.hc_head_fn", "F32", &[hc, hc * h]),
            t("model.hc_head.hc_head_base", "F32", &[hc]),
            t("model.hc_head.hc_head_scale", "F32", &[1]),
        ];

    let push_mat = |tensors: &mut Vec<Tensor>, stem: String, n: usize, k: usize, bits: Option<usize>| {
        if let Some(b) = bits {
            let stored_n = n.div_ceil(128) * 128;
            tensors.push(t(format!("{stem}.trellis"), "I16", &[k / 16, stored_n / 16, 16 * b]));
            tensors.push(t(format!("{stem}.suh"), "F16", &[k]));
            tensors.push(t(format!("{stem}.svh"), "F16", &[stored_n]));
            tensors.push(t(format!("{stem}.mul1"), "I32", &[]));
        } else {
            tensors.push(t(format!("{stem}.weight"), "BF16", &[n, k]));
        }
    };

    push_mat(&mut tensors, "lm_head".into(), v, h, compact_core_bits);

    for layer in 0..parsed.layers {
        let base = format!("model.layers.{layer}");
        tensors.push(t(format!("{base}.input_layernorm.weight"), "BF16", &[h]));
        tensors.push(t(format!("{base}.post_attention_layernorm.weight"), "BF16", &[h]));
        for tag in ["hc_attn_layer", "hc_mlp_layer"] {
            let p = format!("{base}.{tag}.hc_pre");
            tensors.push(t(format!("{p}.hc_fn"), "F32", &[2 * hc, hc * h]));
            tensors.push(t(format!("{p}.hc_base"), "F32", &[2 * hc]));
            tensors.push(t(format!("{p}.hc_scale"), "F32", &[2]));
        }
        let a = format!("{base}.self_attn");
        push_mat(&mut tensors, format!("{a}.q_a_proj"), parsed.q_lora_rank, h, compact_core_bits);
        tensors.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[parsed.q_lora_rank]));
        push_mat(
            &mut tensors,
            format!("{a}.q_b_proj"),
            parsed.heads * parsed.qk_head_dim(),
            parsed.q_lora_rank,
            compact_core_bits,
        );
        push_mat(
            &mut tensors,
            format!("{a}.kv_a_proj_with_mqa"),
            parsed.kv_lora_rank + parsed.qk_rope_dim,
            h,
            compact_core_bits,
        );
        tensors.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[parsed.kv_lora_rank]));
        push_mat(
            &mut tensors,
            format!("{a}.kv_b_proj"),
            parsed.heads * (parsed.qk_nope_dim + parsed.v_head_dim),
            parsed.kv_lora_rank,
            compact_core_bits,
        );
        push_mat(
            &mut tensors,
            format!("{a}.linear_gate"),
            parsed.heads * parsed.v_head_dim,
            h,
            compact_core_bits,
        );
        push_mat(
            &mut tensors,
            format!("{a}.o_proj"),
            h,
            parsed.heads * parsed.v_head_dim,
            compact_core_bits,
        );
        tensors.push(t(format!("{a}.learnable_sink_param"), "F32", &[parsed.heads]));

        if parsed.is_full_indexer(layer) {
            let (d, n) = (parsed.indexer_head_dim, parsed.indexer_heads);
            let ip = format!("{a}.indexer");
            tensors.push(t(format!("{ip}.wq_b.weight"), "BF16", &[n * d, parsed.q_lora_rank]));
            tensors.push(t(format!("{ip}.wk.weight"), "BF16", &[d, h]));
            tensors.push(t(format!("{ip}.k_norm.weight"), "BF16", &[d]));
            tensors.push(t(format!("{ip}.k_norm.bias"), "BF16", &[d]));
            tensors.push(t(format!("{ip}.weights_proj.weight"), "BF16", &[n, h]));
        }

        if parsed.dense_layer[layer] {
            push_mat(&mut tensors, format!("{base}.mlp.gate_proj"), parsed.intermediate, h, compact_core_bits);
            push_mat(&mut tensors, format!("{base}.mlp.up_proj"), parsed.intermediate, h, compact_core_bits);
            push_mat(&mut tensors, format!("{base}.mlp.down_proj"), h, parsed.intermediate, compact_core_bits);
        } else {
            let shared = parsed.moe_intermediate * parsed.shared_experts;
            tensors.push(t(format!("{base}.mlp.gate.weight"), "BF16", &[parsed.experts, h]));
            tensors.push(t(format!("{base}.mlp.gate.e_score_correction_bias"), "F32", &[parsed.experts]));
            push_mat(
                &mut tensors,
                format!("{base}.mlp.shared_experts.gate_proj"),
                shared,
                h,
                compact_core_bits,
            );
            push_mat(
                &mut tensors,
                format!("{base}.mlp.shared_experts.up_proj"),
                shared,
                h,
                compact_core_bits,
            );
            push_mat(
                &mut tensors,
                format!("{base}.mlp.shared_experts.down_proj"),
                h,
                shared,
                compact_core_bits,
            );
            if exl3 {
                let (eh, ei, bits) = (parsed.hidden, parsed.moe_intermediate, 4usize);
                for expert in 0..parsed.experts {
                    for (proj, n, k) in [("gate_proj", ei, eh), ("up_proj", ei, eh), ("down_proj", eh, ei)] {
                        let stem = format!("{base}.mlp.experts.{expert}.{proj}");
                        tensors.push(t(format!("{stem}.trellis"), "I16", &[k / 16, n / 16, 16 * bits]));
                        tensors.push(t(format!("{stem}.suh"), "F16", &[k]));
                        tensors.push(t(format!("{stem}.svh"), "F16", &[n]));
                        tensors.push(t(format!("{stem}.mul1"), "I32", &[]));
                    }
                }
            } else {
                tensors.push(t(
                    format!("{base}.mlp.experts.gate_up_proj"),
                    "BF16",
                    &[parsed.experts, 2 * parsed.moe_intermediate, parsed.hidden],
                ));
                tensors.push(t(
                    format!("{base}.mlp.experts.down_proj"),
                    "BF16",
                    &[parsed.experts, parsed.hidden, parsed.moe_intermediate],
                ));
            }
        }
    }

    if include_dfly2 {
        use crate::{families::hy4::draft::matrix_shapes, families::hy4::draft::PREFIX};
        for stage in 0..5 {
            for (suffix, shape) in matrix_shapes(&parsed) {
                tensors.push(t(format!("{PREFIX}{stage}.{suffix}.weight"), "BF16", &shape));
            }
            for (suffix, width) in [
                ("input_layernorm.weight", h),
                ("post_attention_layernorm.weight", h),
                ("self_attn.q_a_layernorm.weight", parsed.q_lora_rank),
                ("self_attn.kv_a_layernorm.weight", parsed.kv_lora_rank),
                ("self_attn.learnable_sink_param", parsed.heads),
            ] {
                tensors.push(t(format!("{PREFIX}{stage}.{suffix}"), "BF16", &[width]));
            }
        }
        for (suffix, shape) in [
            ("mtp_fusion.enorm.weight", vec![h]),
            ("mtp_fusion.hnorm.weight", vec![h]),
            ("mtp_fusion.gate", vec![h]),
            ("mtp_fusion.eh_proj.weight", vec![h, 2 * h]),
            ("hidden_correction.hidden_norm.weight", vec![h]),
            ("hidden_correction.embed_norm.weight", vec![h]),
            ("hidden_correction.gate_proj.weight", vec![h, 2 * h]),
            ("hidden_correction.up_proj.weight", vec![h, 2 * h]),
            ("hidden_correction.down_proj.weight", vec![h, h]),
            ("final_norm.weight", vec![h]),
        ] {
            tensors.push(t(format!("{PREFIX}{suffix}"), "BF16", &shape));
        }
    }

        write_snapshot(dest, &cfg_json, &tensors, None);
        if exl3 {
            let mut tensor_storage = serde_json::Map::new();
            for (name, _, shape) in &tensors {
                let Some(stem) = name.strip_suffix(".trellis") else {
                    continue;
                };
                let k = shape[0] * 16;
                let n = shape[1] * 16;
                let bits = shape[2] / 16;
                tensor_storage.insert(
                    stem.to_string(),
                    serde_json::json!({
                        "quant_format": "exl3",
                        "bits_per_weight": bits,
                        "mul1_multiplier": 2212286765u64,
                        "stored_tensors": {
                            format!("{stem}.trellis"): {"dtype": "int16", "shape": [shape[0], shape[1], shape[2]]},
                            format!("{stem}.suh"): {"dtype": "float16", "shape": [k]},
                            format!("{stem}.svh"): {"dtype": "float16", "shape": [n]},
                            format!("{stem}.mul1"): {"dtype": "int32", "shape": []},
                        }
                    }),
                );
            }
            let mut quant_cfg = cfg_json["quantization_config"].as_object().unwrap().clone();
            quant_cfg.insert("method".to_string(), serde_json::json!("exl3"));
            quant_cfg.insert("out_scales".to_string(), serde_json::json!("auto"));
            quant_cfg.insert("group_size".to_string(), serde_json::json!(-1));
            quant_cfg.insert("desc_act".to_string(), serde_json::json!(false));
            quant_cfg.insert("lm_head".to_string(), serde_json::json!(compact_core_bits.is_some()));
            quant_cfg.insert("tensor_storage".to_string(), serde_json::Value::Object(tensor_storage));
            std::fs::write(
                dest.join("quantize_config.json"),
                serde_json::to_vec(&serde_json::Value::Object(quant_cfg)).unwrap(),
            )
            .unwrap();
        }
    });
    dir
}

#[test]
fn hy4_family_descriptor_invariants() {
    assert_eq!(HY4.id(), "hy4");
    assert_eq!(HY4.runtime(), RuntimeStatus::Serving);
    assert!(HY4.expert_catalog());
    assert!(HY4.optional(Component::Vision));
    assert!(HY4.optional(Component::Speculator));
    assert!(!HY4.optional(Component::Attention));
    assert!(!HY4.optional(Component::Indexer));
    assert!(!HY4.optional(Component::RoutedExpert));
    assert_ne!(
        HY4_EXECUTOR.attention,
        AttentionPlacement::Heads,
        "2-GPU default must not replicate DSA KV"
    );
}

#[test]
fn hy4_config_index_cache_and_activation_contracts() {
    let cfg_json = hy4_config_json(false);
    let parsed = Hy4Config::from_hf(&cfg_json).expect("valid Hy4 config");
    parsed.release_geometry().expect("matches Hy4 release geometry");
    assert_eq!(parsed.qa_kva_eps, 1e-6);
    assert_eq!(parsed.rms_norm_eps, 1e-5);
    assert_eq!(parsed.index_cache.full_count(), 21);
    assert_eq!(parsed.index_cache.shared_count(), 57);
    assert!(parsed.is_full_indexer(0));
    assert!(parsed.is_full_indexer(1));
    assert!(!parsed.is_full_indexer(2));
    assert_eq!(parsed.index_source_layer(0), 0);
    assert_eq!(parsed.index_source_layer(1), 1);
    assert_eq!(parsed.index_source_layer(2), 1);
    assert_eq!(parsed.index_source_layer(3), 1);
    assert_eq!(parsed.index_source_layer(4), 1);
    assert_eq!(parsed.index_source_layer(5), 5);
    assert_eq!(parsed.index_source_layer(76), 73);
    assert_eq!(parsed.index_source_layer(77), 77);
    assert!(parsed.is_full_indexer(77));

    // SwiGLU clamp=10.0 on routed experts only; dense layer 0 and shared experts unclamped.
    assert_eq!(parsed.activation(0, false), cuteafd_core::FfnActivation::SiluBf16Product { limit: None });
    assert_eq!(parsed.activation(1, true), cuteafd_core::FfnActivation::SiluBf16Product { limit: None });
    assert_eq!(parsed.activation(1, false), cuteafd_core::FfnActivation::SiluBf16Product { limit: Some(10.0) });

    // Core splits
    assert_eq!(core_split("lm_head"), cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output);
    assert_eq!(core_split("model.layers.0.mlp.gate_proj"), cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output);
    assert_eq!(core_split("model.layers.0.mlp.down_proj"), cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input);
    assert_eq!(core_split("model.layers.1.mlp.gate"), cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole);

    // Reject invalid IndexCache schedule starting with "shared".
    assert!(IndexCacheSchedule::from_kinds(vec![crate::families::hy4::Hy4IndexerKind::Shared]).is_err());

    // Reject split-half RoPE (interleaved settled in #2550).
    let mut bad_rope = cfg_json.clone();
    bad_rope["text_config"]["rope_parameters"]["mrope_interleaved"] = serde_json::json!(false);
    assert!(Hy4Config::from_hf(&bad_rope).is_err());
}

#[test]
fn hy4_pages_only_cache_geometry_charges_21_full_indexers_and_zero_marks() {
    let dir = synthetic_hy4_snapshot(false, None);
    let checkpoint = Checkpoint::inventory(dir.path()).unwrap();
    let model = Model::open(&checkpoint).unwrap();

    // 1x RTX BF16 KV: 78 * 64 * 1152 + 21 * 8448 = 5,750,784 + 177,408 = 5,928,192 B/page.
    let geom_1x = model
        .cache_geometry(cuteafd_loader_placement::serving_capacity::CacheOptions {
            coordinator_ranks: 1,
            attention_placement: None,
            mla_kv: cuteafd_core::MlaKvLayout::Bf16,
            ..Default::default()
        })
        .unwrap()
        .unwrap();
    assert_eq!(geom_1x.logical_unit_rows, PAGE_ROWS as u64);
    assert_eq!(geom_1x.ranks.len(), 1);
    assert_eq!(
        geom_1x.ranks[0].persistent_unit_bytes,
        78 * 64 * 1152 + 21 * INDEX_PAGE_BYTES as u64
    );
    assert_eq!(geom_1x.ranks[0].active_state_per_sequence_bytes, 0);
    assert_eq!(geom_1x.ranks[0].retained_mark_bytes, 0);

    // 2x RTX ContextSplit FP8 KV: logical unit = 128 rows (64/GPU), zero KV replication.
    let geom_2x = model
        .cache_geometry(cuteafd_loader_placement::serving_capacity::CacheOptions {
            coordinator_ranks: 2,
            attention_placement: Some(AttentionPlacement::Context),
            mla_kv: cuteafd_core::MlaKvLayout::Fp8,
            ..Default::default()
        })
        .unwrap()
        .unwrap();
    assert_eq!(geom_2x.logical_unit_rows, 2 * PAGE_ROWS as u64);
    assert_eq!(geom_2x.placement, cuteafd_loader_placement::serving_capacity::KvPlacement::PartitionedContext);
    let expected_rank = CacheLayout::new(MlaKvLayout::Fp8, 78, 21)
        .unwrap()
        .persistent_unit_bytes()
        .unwrap();
    assert_eq!(geom_2x.ranks[0].persistent_unit_bytes, expected_rank);
    assert_eq!(geom_2x.ranks[1].persistent_unit_bytes, expected_rank);
}

/// Context and Heads allocate identical per-rank pages. Heads replicates every token.
#[test]
fn hy4_cache_geometry_sizes_pages_from_every_mla_record() {
    let dir = synthetic_hy4_snapshot(false, None);
    let checkpoint = Checkpoint::inventory(dir.path()).unwrap();
    let model = Model::open(&checkpoint).unwrap();
    for &format in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
        let geometry = |ranks, attention_placement| model.cache_geometry(cuteafd_loader_placement::serving_capacity::CacheOptions {
            coordinator_ranks: ranks, attention_placement, mla_kv: format, ..Default::default() }).unwrap().unwrap();
        assert_eq!(geometry(1, None).ranks[0].persistent_unit_bytes,
            78 * 64 * format.record_bytes() as u64 + 21 * INDEX_PAGE_BYTES as u64, "{format}");
        assert!(model.cache_geometry(cuteafd_loader_placement::serving_capacity::CacheOptions {
            coordinator_ranks: 2,
            attention_placement: Some(AttentionPlacement::Layers),
            mla_kv: format,
            ..Default::default()
        }).is_err(), "{format} must not publish an unexecutable layer partition");
        let context = geometry(2, Some(AttentionPlacement::Context));
        let expected = CacheLayout::new(format, 78, 21).unwrap().persistent_unit_bytes().unwrap();
        assert_eq!((context.ranks[0].persistent_unit_bytes, context.ranks[1].persistent_unit_bytes), (expected, expected), "{format}");
        let heads = geometry(2, Some(AttentionPlacement::Heads));
        assert_eq!(heads.placement, cuteafd_loader_placement::serving_capacity::KvPlacement::Replicated);
        assert_eq!(heads.logical_unit_rows, PAGE_ROWS as u64);
        assert_eq!(heads.ranks.len(), 2);
        assert!(heads.ranks.iter().all(|r| r.persistent_unit_bytes == expected), "{format}");
    }
    // 672/608/416/352 B records against FP8's 656 B.
    assert_eq!(CacheLayout::new(MlaKvLayout::I4RopeI8, 78, 21).unwrap().persistent_unit_bytes().unwrap(),
        78 * 64 * 352 + 21 * INDEX_PAGE_BYTES as u64);
}

#[test]
fn hy4_bf16_source_contract_and_arena_sizes_match_expectations() {
    let dir = synthetic_hy4_snapshot(false, None);
    let input = cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let report = input.plan(&PlanOptions::default()).unwrap();
    assert_eq!(report.family.as_deref(), Some("hy4"));
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.unclassified.is_empty(), "unclassified: {:?}", report.unclassified);
    for comp in &report.components {
        if comp.component == Component::RoutedExpert {
            assert_eq!(comp.rejected, 1, "BF16 routed experts should report only the catalog absence: {:?}", comp.rejections);
            assert!(
                comp.rejections[0].reason.contains("BF16 fused experts have no Spark/RTX package"),
                "unexpected routed rejection: {:?}",
                comp.rejections
            );
        } else {
            assert_eq!(
                comp.rejected, 0,
                "component {} rejected: {:?}",
                comp.component.label(),
                comp.rejections
            );
        }
    }

    let checkpoint = Checkpoint::inventory(dir.path()).unwrap();
    let model = Model::open(&checkpoint).unwrap();
    let modes_1x = crate::placement::families::hy4::layer_modes(&model.cfg, 1, AttentionPlacement::Context);
    let arenas_1x = target_arenas(&checkpoint, &model.cfg, &model.core, &modes_1x, 1).unwrap();
    let gib_1x = arenas_1x[0].arena.bytes() as f64 / GIB as f64;
    assert!((48.0..48.5).contains(&gib_1x), "1x BF16 target arena {gib_1x:.2} GiB");

    let modes_2x = crate::placement::families::hy4::layer_modes(&model.cfg, 2, AttentionPlacement::Context);
    let arenas_2x = target_arenas(&checkpoint, &model.cfg, &model.core, &modes_2x, 2).unwrap();
    let gib_2x = arenas_2x[0].arena.bytes() as f64 / GIB as f64;
    assert!((26.0..26.6).contains(&gib_2x), "2x ContextSplit BF16 target arena {gib_2x:.2} GiB");
}

#[test]
fn hy4_exl3_catalog_resolves_hy4_geometry_distinct_from_glm5() {
    // Full Spark EXL3 placement testing lands in Step 3 alongside the
    // spark-package-ranges.json `hy4:exl3` entry and placement-input republish (#2550).
    let dir_orig = synthetic_hy4_snapshot(true, None);
    let input_orig = PlanInput::open_with_families(dir_orig.path(), crate::FAMILIES).unwrap();
    let cat_geom = input_orig.expert_catalog().unwrap().routed_experts().geometry().unwrap();
    assert_eq!(cat_geom, cuteafd_core::ExpertGeometry::HY4);
    assert_eq!(cat_geom.family(), Some("hy4"));
    assert_eq!(cat_geom.swiglu_limit(), Some(10.0));
    assert!(!cat_geom.same_shape(&cuteafd_core::ExpertGeometry::GLM5));

    // Verify K6 compact core packed target arena shrinks as planned (~20.7 GiB 1x / ~11.9 GiB/GPU 2x).
    let dir_k6 = synthetic_hy4_snapshot(true, Some(6));
    let ckpt_k6 = Checkpoint::inventory(dir_k6.path()).unwrap();
    let model_k6 = Model::open(&ckpt_k6).unwrap();
    let modes_1x = crate::placement::families::hy4::layer_modes(&model_k6.cfg, 1, AttentionPlacement::Context);
    let arenas_1x = target_arenas(&ckpt_k6, &model_k6.cfg, &model_k6.core, &modes_1x, 1).unwrap();
    let gib_1x = arenas_1x[0].arena.bytes() as f64 / GIB as f64;
    assert!((20.4..21.2).contains(&gib_1x), "1x K6 target arena {gib_1x:.2} GiB");
    let modes_2x = crate::placement::families::hy4::layer_modes(&model_k6.cfg, 2, AttentionPlacement::Context);
    let arenas_2x = target_arenas(&ckpt_k6, &model_k6.cfg, &model_k6.core, &modes_2x, 2).unwrap();
    let gib_2x = arenas_2x[0].arena.bytes() as f64 / GIB as f64;
    assert!((11.6..12.3).contains(&gib_2x), "2x ContextSplit K6 target arena {gib_2x:.2} GiB");
}

#[test]
fn hy4_live_bf16_checkpoint_validates_all_2710_tensors() {
    let Some(snapshot) = hy4_bf16_snapshot() else {
        return;
    };
    let input = cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_with_families(&snapshot, crate::FAMILIES).expect("open live tencent/Hy4 snapshot");
    assert_eq!(crate::FAMILIES.iter().copied().find(|f| f.detect(input.checkpoint())).expect("detected family").id(), "hy4");
    let report = input.plan(&PlanOptions::default()).expect("plan live tencent/Hy4");
    assert_eq!(report.family.as_deref(), Some("hy4"));
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.unclassified.is_empty(), "unclassified: {:?}", report.unclassified);
    for comp in &report.components {
        if comp.component == Component::RoutedExpert {
            assert_eq!(
                comp.rejected, 1,
                "live tencent/Hy4 BF16 routed experts should report only the catalog absence: {:?}",
                comp.rejections
            );
            assert!(
                comp.rejections[0].reason.contains("BF16 fused experts have no Spark/RTX package"),
                "unexpected live routed rejection: {:?}",
                comp.rejections
            );
        } else {
            assert_eq!(
                comp.rejected, 0,
                "live tencent/Hy4 component {} rejected: {:?}",
                comp.component.label(),
                comp.rejections
            );
        }
    }
}

pub fn concurrency_matrix_snapshot() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = synthetic_hy4_snapshot(true, Some(8));
    let manifest = dir.path().join("share/PROGRAMS.json");
    std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    std::fs::write(&manifest, r#"{"programs":[]}"#).unwrap();
    for (tp, intermediate) in [(1usize, 2048usize), (2, 1024)] {
        let root = dir.path().join(format!("lib/exl3/exl3-hy4-k45-mul1/rtx-tp{tp}"));
        for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
            let path = root.join(format!("m{capacity}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(
                path.join("v41_exl3.json"),
                serde_json::to_vec(&serde_json::json!({
                    "capacity": capacity, "hidden": 6144, "experts": 256, "intermediate": intermediate, "top_k": 8,
                    "bits": [4, 5], "codebook": "mul1", "activation": "silu_post_clamp", "swiglu_limit": 10.0,
                    "input_format": "e4m3_k32", "trellis_lut": {"bytes": 4096}, "buffers": {
                        "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false}}
                }))
                .unwrap(),
            )
            .unwrap();
        }
    }
    (dir, manifest)
}

// Consolidated read-only contract suite sharing one immutable concurrency_matrix_snapshot().
#[test]
fn hy4_shared_inventory_planner_contracts() -> anyhow::Result<()> {
    let (dir, manifest) = concurrency_matrix_snapshot();
    let selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    check_hy4_integer_plans_need_installed_record_programs(dir.path(), &input);
    check_hy4_bf16_and_fp8_plans_reserve_nothing_for_integer_record_programs(dir.path(), &input);
    check_hy4_refuses_tp2_dflash_before_its_missing_programs(checkpoint, catalog, &model, &manifest)?;
    check_hy4_pre_weight_sample_admits_forecast_plan(checkpoint, catalog, &model, &manifest)?;
    check_hy4_bms_pages_need_programs_and_charge_staging(dir.path(), checkpoint, catalog, &model)?;
    Ok(())
}

fn check_hy4_integer_plans_need_installed_record_programs(root: &std::path::Path, input: &PlanInput) {
    use crate::families::hy4::records::all_record_programs;
    use crate::families::hy4_records::exported_manifest;
    let exported_entries = |format| exported_manifest(&all_record_programs(format))["programs"].as_array().unwrap().clone();
    use cuteafd_core::PhysicalKvLayout;
    let mut seq = 0usize;
    let mut plan = |gpus: usize, format: MlaKvLayout, programs: &[serde_json::Value]| {
        seq += 1;
        let path = root.join(format!("share/PROGRAMS-int-{seq}.json"));
        std::fs::write(&path, serde_json::json!({"programs": programs}).to_string()).unwrap();
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = gpus;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(path);
        layout.mla_kv = format;
        let opts = PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            vision: cuteafd_loader_plan::plan::MediaMode::Off, layout: Some(layout), ..Default::default() };
        let report = input.plan(&opts).unwrap();
        (report.placement_supported, format!("{:?}", report.hints))
    };
    for gpus in [1, 2] {
        let attention = if gpus == 1 { "hy4_mla_dsa_decode" } else { "hy42_mla_dsa_decode" };
        // BF16 and FP8 plan as before, whatever the manifest lists.
        for format in [if gpus == 1 { MlaKvLayout::Bf16 } else { MlaKvLayout::Fp8 }] {
            let (supported, hints) = plan(gpus, format, &[]);
            assert!(supported, "{gpus} GPUs {format:?}: {hints}");
        }
        for (case, &format) in MlaKvLayout::ALL.iter().filter(|format| format.int().is_some())
            .enumerate().filter(|(case, _)| case % 2 + 1 == gpus) {
            let tag = format.program_tag();
            let complete = exported_entries(format);
            let (supported, hints) = plan(gpus, format, &complete);
            assert!(supported, "{gpus} GPUs {format:?}: {hints}");
            // Today's set (FP8 only), one reader missing, and that reader compiled for FP8.
            let name = format!("{attention}_{tag}");
            let without = complete.iter().filter(|entry| entry["name"] != name.as_str()).cloned().collect::<Vec<_>>();
            let mut wrong = complete.clone();
            wrong.iter_mut().find(|entry| entry["name"] == name.as_str()).unwrap()["geometry"]["kv_cache"] = "fp8".into();
            for (programs, message) in [(exported_entries(MlaKvLayout::Fp8), "missing"), (without, "missing"),
                (wrong, "was compiled for")].into_iter().skip(usize::from(case >= 2)) {
                let (supported, hints) = plan(gpus, format, &programs);
                assert!(!supported && hints.contains(&name) && hints.contains(message), "{gpus} GPUs {format:?}: {hints}");
            }
        }
    }
}

fn check_hy4_bf16_and_fp8_plans_reserve_nothing_for_integer_record_programs(root: &std::path::Path, input: &PlanInput) {
    use crate::families::hy4::records::all_record_programs;
    use crate::families::hy4_records::exported_manifest;
    let exported_entries = |format| exported_manifest(&all_record_programs(format))["programs"].as_array().unwrap().clone();
    use cuteafd_core::PhysicalKvLayout;
    // Every integer program, each claiming more scratch than any card has.
    let mut integer = MlaKvLayout::ALL.iter().filter(|format| format.int().is_some())
        .flat_map(|format| exported_entries(*format)).collect::<Vec<serde_json::Value>>();
    assert_eq!(integer.len(), 40);
    for entry in &mut integer {
        entry["family"] = entry["name"].as_str().unwrap().split('_').next().unwrap().into();
        entry["scratch_bytes_at_capacity"] = serde_json::json!({"scratch": 1u64 << 40});
    }
    let int_path = root.join("share/PROGRAMS-float-int.json");
    let empty_path = root.join("share/PROGRAMS-float-empty.json");
    std::fs::write(&int_path, serde_json::json!({"programs": integer}).to_string()).unwrap();
    std::fs::write(&empty_path, serde_json::json!({"programs": []}).to_string()).unwrap();
    let plan = |gpus: usize, format: MlaKvLayout, path: &std::path::Path| {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = gpus;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(path.to_path_buf());
        layout.mla_kv = format;
        let opts = PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            vision: cuteafd_loader_plan::plan::MediaMode::Off, layout: Some(layout), ..Default::default() };
        let report = input.plan(&opts).unwrap();
        assert!(report.placement_supported, "{gpus} GPUs {format:?}: {:?}", report.hints);
        serde_json::to_string(&report.memory_layout.unwrap()).unwrap()
    };
    for (gpus, format) in [(1, MlaKvLayout::Bf16), (2, MlaKvLayout::Fp8)] {
        assert_eq!(plan(gpus, format, &int_path), plan(gpus, format, &empty_path), "{gpus} GPUs {format:?}");
    }
}

#[test]
fn hy4_compact_core_trellis_side_is_output_on_tp1_and_input_on_tp2() {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let dir = synthetic_hy4_snapshot(true, Some(8));
    let ckpt = cuteafd_loader_placement::plan::checkpoint::Checkpoint::inventory(dir.path()).unwrap();
    let model = Model::open(&ckpt).unwrap();
    let modes_1x = crate::placement::families::hy4::layer_modes(&model.cfg, 1, AttentionPlacement::Context);
    let modes_2x = crate::placement::families::hy4::layer_modes(&model.cfg, 2, AttentionPlacement::Context);
    let tp1 = target_arenas(&ckpt, &model.cfg, &model.core, &modes_1x, 1).unwrap();
    let tp2 = target_arenas(&ckpt, &model.cfg, &model.core, &modes_2x, 2).unwrap();
    for stem in [
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.shared_experts.down_proj",
    ] {
        assert_eq!(tp1[0].core[stem].side, TrellisSide::Output, "TP1 {stem}");
        assert_eq!(tp2[0].core[stem].side, TrellisSide::Input, "TP2 rank 0 {stem}");
        assert_eq!(tp2[1].core[stem].side, TrellisSide::Input, "TP2 rank 1 {stem}");
    }
}

#[test]
fn hy4_mul1_prefill_requires_matching_ranks_programs_and_rows() {
    use crate::families::hy4_common::prefill::TargetPrefill;
    use cuteafd_loader_placement::formats::mul1_prefill::{Precision, COUNTERS, ROUTE_MIN_ROWS, SCRATCH};
    let dir = synthetic_hy4_snapshot(true, Some(8));
    let ckpt = cuteafd_loader_placement::plan::checkpoint::Checkpoint::inventory(dir.path()).unwrap();
    let model = Model::open(&ckpt).unwrap();
    let modes_1x = crate::placement::families::hy4::layer_modes(&model.cfg, 1, AttentionPlacement::Context);
    let modes_2x = crate::placement::families::hy4::layer_modes(&model.cfg, 2, AttentionPlacement::Context);
    let tp1 = target_arenas(&ckpt, &model.cfg, &model.core, &modes_1x, 1).unwrap();
    let tp2 = target_arenas(&ckpt, &model.cfg, &model.core, &modes_2x, 2).unwrap();

    let core = &tp1[0].core;
    let abi: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../cuteafd-daemon-shared/src/shared/dense_trellis/v41_core_abi.json"
    )).unwrap();
    let manifest = serde_json::json!({"families": {"dense_trellis_k6": {
        "v41_programs": abi.as_object().unwrap().keys().collect::<Vec<_>>()
    }}});
    let rows = ROUTE_MIN_ROWS;
    let a8 = TargetPrefill::qualify(core, rows, 188, Precision::A8, &manifest).unwrap();
    let a16 = TargetPrefill::qualify(core, rows, 188, Precision::A16, &manifest).unwrap();
    assert_eq!(a8.chain_rows(1, rows, 128).unwrap(), 128);
    assert_eq!(a16.chain_rows(1, rows, 128).unwrap(), rows);
    assert!(a8.chain_rows(2, rows, 128).is_err());
    assert!(a8.chain_rows(1, rows + 1, 128).is_err());
    a8.check_target(core).unwrap();
    assert!(a8.check_target(&tp2[0].core).is_err());
    let split = TargetPrefill::qualify(&tp2[0].core, rows, 188, Precision::A8, &manifest).unwrap();
    split.check_target(&tp2[1].core).unwrap();
    assert_eq!(split.chain_rows(2, rows, 128).unwrap(), 128);
    assert!(split.chain_rows(1, rows, 128).is_err());
    assert_eq!(split.owner().bytes().unwrap().iter().map(|item| item.0).collect::<Vec<_>>(), [SCRATCH, COUNTERS]);
    assert!(TargetPrefill::qualify(core, rows, 188, Precision::A8, &serde_json::Value::Null).is_err());
    let owners = a8.owner().bytes().unwrap();
    assert_eq!(owners.iter().map(|item| item.0).collect::<Vec<_>>(), [SCRATCH, COUNTERS]);
    for &matrix in &a8.owner().matrices {
        assert_ne!(matrix.n, model.cfg.vocab_size);
        assert!(a8.owner().runs(matrix, 1));
        assert!(!a16.owner().runs(matrix, 1));
        assert_eq!(a16.owner().runs(matrix, rows), matrix.n >= matrix.k);
    }
}

#[test]
fn hy4_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan() {
    const CHILD: &str = "CUTEAFD_TEST_HY4_DECODE_GRAPHS_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let (dir, manifest) = concurrency_matrix_snapshot();
        let selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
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
            opts.placement = cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4);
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
                let glayout = crate::families::hy4::graph_reserve::Layout::resolve(1, 4, AttentionPlacement::Heads);
                // Default `auto` on qualified Hy4 (FP8 KV, 64 rows) charges the bucketed census
                // exactly when the workspace manifest proves the TP1 live twins (#648).
                let twins = crate::families::hy4_common::live_twins_proof(Some(manifest.as_path()), "hy4").is_ok();
                let expected = crate::families::hy4::graph_reserve::reserve_policy_for_rows(
                    glayout, 1, 0, crate::placement::families::hy4::DECODE_ROWS, true, twins).unwrap().bytes;
                let exact = crate::families::hy4::graph_reserve::reserve_policy(glayout, 1, 0, true).unwrap().bytes;
                assert!(if twins { expected < exact } else { expected == exact });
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
        cmd.args(["plan::families::hy4::tests::hy4_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan", "--exact", "--nocapture"])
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
    assert_eq!(off_layout, zero_reserve_layout, "Hy4 decode_graphs=off must match GPU_GRAPH_RESERVE=0 plan");
}

fn check_hy4_refuses_tp2_dflash_before_its_missing_programs(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
    manifest: &std::path::Path,
) -> anyhow::Result<()> {
    use crate::{families::hy4::admission, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest};
    use crate::placement::families::hy4 as hy4_place;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    // The manifest lists nothing, so an integer launch that reached the program check would name
    // missing programs instead.
    let refuse = |kv_format, gpus: usize, dfly2, tp2_dflash| admission::gather(&FactsRequest {
        checkpoint, catalog, cfg: &model.cfg, model_core: &model.core, kv_format, dfly2, tp2_dflash,
        manifest_path: Some(manifest), coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; gpus] },
        attention: AttentionPlacement::Heads, spark_ranks: 4, spark_bytes: vec![120 << 30; 4],
        prefill: PrefillShape { rows: 2048, waves: 3 }, decode_rows: hy4_place::DECODE_ROWS, context_tokens: 0,
        pool_tokens: None, target_pool_tokens: None, sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes: None,
        prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None, replies: cuteafd_core::spark_reply::SparkReplyFormats::default(), decode_graphs: true, decode_graph_buckets: Default::default(),
        expert_usage: false, resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1,
        media_cache_bytes: None,
    }).err().map(|refused| refused.what);
    for format in [MlaKvLayout::I8, MlaKvLayout::I4RopeI8, MlaKvLayout::Fp8] {
        for (gpus, dfly2) in [(1, true), (1, false), (2, false)] {
            assert_eq!(refuse(format, gpus, dfly2, true).as_deref(),
                Some("Hy4 TP2_DFLASH requires two coordinator GPUs and DFly2"), "{format:?} {gpus} GPUs, DFly2 {dfly2}");
        }
    }
    // Without TP2_DFLASH, the same launch is refused for its missing programs.
    for dfly2 in [true, false] {
        let what = refuse(MlaKvLayout::I8, 1, dfly2, false).expect("an empty manifest has no i8 programs");
        assert!(what.contains("this build has no Hy4 programs"), "DFly2 {dfly2}: {what}");
    }
    Ok(())
}

/// Synthetic EXL3 K4 MUL1 Hy4 snapshot that also carries the bundled 5-layer DFly2 tensors and a
/// PROGRAMS.json containing all 40 qualified integer MLA KV programs.
fn synthetic_hy4_snapshot_with_dfly2() -> (tempfile::TempDir, std::path::PathBuf) {
    use crate::families::hy4::records::all_record_programs;
    use crate::families::hy4_records::exported_manifest;
    use cuteafd_core::PhysicalKvLayout;

    let dir = synthetic_hy4_snapshot_ext(true, Some(8), true);
    let manifest = dir.path().join("share/PROGRAMS.json");
    std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    for (tp, intermediate) in [(1usize, 2048usize), (2, 1024)] {
        let root = dir.path().join(format!("lib/exl3/exl3-hy4-k45-mul1/rtx-tp{tp}"));
        for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
            let path = root.join(format!("m{capacity}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(
                path.join("v41_exl3.json"),
                serde_json::to_vec(&serde_json::json!({
                    "capacity": capacity, "hidden": 6144, "experts": 256, "intermediate": intermediate, "top_k": 8,
                    "bits": [4, 5], "codebook": "mul1", "activation": "silu_post_clamp", "swiglu_limit": 10.0,
                    "input_format": "e4m3_k32", "trellis_lut": {"bytes": 4096}, "buffers": {
                        "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false}}
                }))
                .unwrap(),
            )
            .unwrap();
        }
    }

    // Populate PROGRAMS.json with all 40 integer MLA KV programs.
    let all_int: Vec<serde_json::Value> = MlaKvLayout::ALL
        .iter()
        .copied()
        .filter(|layout| layout.int().is_some())
        .flat_map(|layout| exported_manifest(&all_record_programs(layout))["programs"].as_array().unwrap().clone())
        .collect();
    assert_eq!(all_int.len(), 40);
    std::fs::write(&manifest, serde_json::json!({"programs": all_int}).to_string()).unwrap();
    (dir, manifest)
}

// Consolidated DFly2 contract suite sharing one immutable synthetic_hy4_snapshot_with_dfly2().
#[test]
fn hy4_shared_dfly2_planner_contracts() -> anyhow::Result<()> {
    let (dir, manifest) = synthetic_hy4_snapshot_with_dfly2();
    let selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    check_hy4_integer_kv_refusal_matrix_and_early_require_installed(dir.path(), &manifest, &input, checkpoint, catalog, &model)?;
    check_hy4_target_and_dfly2_draft_resolve_matching_integer_kv_format(&manifest, checkpoint, catalog, &model)?;
    check_hy4_integer_plans_admit_unequal_2x_rtx_gpus(&manifest, &input)?;
    check_hy4_planner_wide_decode_128_refuses_narrow_manifest(dir.path(), &manifest, &input)?;
    Ok(())
}

fn check_hy4_integer_kv_refusal_matrix_and_early_require_installed(
    root: &std::path::Path,
    manifest: &std::path::Path,
    input: &PlanInput,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
) -> anyhow::Result<()> {
    use crate::{families::hy4::admission, families::hy4::admission::validate_kv_launch, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest};
    use crate::placement::families::hy4 as hy4_place;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    use cuteafd_core::PhysicalKvLayout;

    // 1. Complete refusal matrix: validate_kv_launch vs full PlanInput::plan agreement.
    let int_formats = [MlaKvLayout::I8, MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8];
    let float_formats = [MlaKvLayout::Fp8, MlaKvLayout::Bf16];

    for &fmt in MlaKvLayout::ALL {
        let is_int = fmt.int().is_some();
        for (gpus, req_att, resolved_att, dfly2, tp2_dflash, expected_refusal) in [
            // 1x RTX: all qualified (whole attention, with or without TP1 DFly2)
            (1usize, None, AttentionPlacement::Heads, false, false, None),
            (1, None, AttentionPlacement::Heads, true, false, None),
            (1, Some(AttentionPlacement::Heads), AttentionPlacement::Heads, true, false, None),
            // 2x RTX ContextSplit: qualified with SPECULATOR=off or TP2_DFLASH=on
            (2, None, AttentionPlacement::Context, false, false, None),
            (2, Some(AttentionPlacement::Context), AttentionPlacement::Context, false, false, None),
            (2, None, AttentionPlacement::Context, true, true, None),
            (2, Some(AttentionPlacement::Context), AttentionPlacement::Context, true, true, None),
            (2, Some(AttentionPlacement::Heads), AttentionPlacement::Heads, false, false, None),
            (2, Some(AttentionPlacement::Heads), AttentionPlacement::Heads, true, true, None),
            // The two-rank engine cannot execute whole-layer ownership in any format.
            (2, Some(AttentionPlacement::Layers), AttentionPlacement::Layers, false, false, Some("ATTENTION_PLACEMENT=layers")),
            (2, Some(AttentionPlacement::Layers), AttentionPlacement::Layers, true, true, Some("ATTENTION_PLACEMENT=layers")),
            // 2x RTX TP2_DFLASH=off + DFly2 + integer KV
            (2, None, AttentionPlacement::Context, true, false, is_int.then_some("TP2_DFLASH=off")),
            (2, Some(AttentionPlacement::Context), AttentionPlacement::Context, true, false, is_int.then_some("TP2_DFLASH=off")),
        ] {
            let direct = validate_kv_launch(fmt, gpus, resolved_att, dfly2, tp2_dflash);
            // Full planner witnesses cover both float/integer dispatch, while the
            // direct structural validator still checks every format and launch.
            if !matches!(fmt, MlaKvLayout::I8 | MlaKvLayout::Fp8)
                || req_att == Some(AttentionPlacement::Context)
                || (gpus == 1 && req_att.is_some())
                || (gpus == 2 && dfly2 && req_att.is_some() && resolved_att != AttentionPlacement::Heads) {
                match expected_refusal {
                    Some(setting) => {
                        let err = direct.expect_err("structural refusal");
                        assert!(err.what.contains(setting) && err.what.contains(&format!("MLA_KV_CACHE={fmt}")), "{}", err.what);
                    }
                    None => direct.unwrap_or_else(|e| panic!("unexpected structural refusal: {e}")),
                }
                continue;
            }
            let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
            host.gpu_count = gpus;
            let mut layout = host.layout();
            layout.workspace_manifest = Some(manifest.to_path_buf());
            layout.mla_kv = fmt;
            layout.tp2_dflash = tp2_dflash;
            let opts = PlanOptions {
                placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
                attention_placement: req_att,
                draft_ownership: Some(if dfly2 { DraftOwnership::BundledDfly2 } else { DraftOwnership::None }),
                vision: cuteafd_loader_plan::plan::MediaMode::Off,
                layout: Some(layout),
                ..Default::default()
            };
            let report = input.plan(&opts)?;
            let hints = format!("{:?}", report.hints);
            match expected_refusal {
                Some(setting) => {
                    let err = direct.expect_err(&format!("expected refusal for {fmt} {gpus}GPU {resolved_att:?} dfly2={dfly2} tp2={tp2_dflash}"));
                    assert!(err.what.contains(setting) && err.what.contains(&format!("MLA_KV_CACHE={fmt}")), "direct: {}", err.what);
                    assert!(!report.placement_supported, "plan should refuse {fmt} {setting}: {hints}");
                    if resolved_att == AttentionPlacement::Layers {
                        // Shared executor validation runs before the family sees a record format.
                        assert!(hints.contains("attention placement layers") && hints.contains("--attention-placement auto"), "{hints}");
                    } else {
                        assert!(hints.contains(setting) && hints.contains(&format!("MLA_KV_CACHE={fmt}")), "plan hints: {hints}");
                    }
                }
                None => {
                    direct.unwrap_or_else(|e| panic!("unexpected direct refusal for {fmt} {gpus}GPU {resolved_att:?} dfly2={dfly2} tp2={tp2_dflash}: {e}"));
                    assert!(report.placement_supported && report.fits, "plan should admit {fmt} {gpus}GPU {resolved_att:?} dfly2={dfly2} tp2={tp2_dflash}: {hints}");
                }
            }
        }
    }

    // 2. DECODE_ROWS=128 refuses narrow (m64-only) manifests fail-closed and admits only with
    // complete wide (m128) installed manifests; DECODE_ROWS > 128 remains structurally refused.
    for fmt in [MlaKvLayout::I8, MlaKvLayout::I4RopeI8] {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 2;
        let mut narrow_layout = host.layout();
        narrow_layout.workspace_manifest = Some(manifest.to_path_buf());
        narrow_layout.mla_kv = fmt;
        let narrow_64 = input.plan(&PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            decode_rows: Some(64),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(narrow_layout.clone()),
            ..Default::default()
        })?;
        assert!(narrow_64.placement_supported && narrow_64.fits, "DECODE_ROWS=64 must be admitted on narrow manifest for {fmt}: {:?}", narrow_64.hints);
        let narrow_128 = input.plan(&PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(narrow_layout.clone()),
            ..Default::default()
        })?;
        let narrow_hints = format!("{:?}", narrow_128.hints);
        assert!(
            !narrow_128.placement_supported && narrow_hints.contains("hy42_router_m128"),
            "DECODE_ROWS=128 must fail closed on narrow manifest for {fmt}: {narrow_hints}"
        );

        let wide_manifest = root.join(format!("share/wide-hy4-{}.json", fmt.program_tag()));
        let wide_json = crate::families::hy4_records::wide_hy4_manifest(
            fmt,
            crate::families::hy4_records::RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
            &[],
        );
        std::fs::write(&wide_manifest, wide_json.to_string())?;
        let mut wide_layout = narrow_layout;
        wide_layout.workspace_manifest = Some(wide_manifest);
        let admitted_opts = PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(wide_layout.clone()),
            ..Default::default()
        };
        let report = input.plan(&admitted_opts)?;
        assert!(report.placement_supported && report.fits, "DECODE_ROWS=128 must be admitted with wide manifest for {fmt}: {:?}", report.hints);
        let refused_opts = PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            decode_rows: Some(256),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(wide_layout),
            ..Default::default()
        };
        assert!(input.plan(&refused_opts).is_err(), "DECODE_ROWS=256 must be refused for {fmt}");
    }

    // 3. Early require_installed in admission::gather: missing programs refuse BEFORE downstream
    // Spark/target/draft inventory checks (even with intentionally inconsistent spark_bytes).
    let empty_manifest = root.join("share/empty-programs.json");
    std::fs::write(&empty_manifest, r#"{"programs":[]}"#)?;
    for fmt in int_formats {
        let refused = admission::gather(&FactsRequest {
            checkpoint, catalog, cfg: &model.cfg, model_core: &model.core,
            kv_format: fmt, dfly2: true, tp2_dflash: true, manifest_path: Some(&empty_manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; 2] },
            attention: AttentionPlacement::Context,
            // Deliberately mismatched spark_ranks vs spark_bytes to prove require_installed runs first!
            spark_ranks: 4, spark_bytes: vec![],
            prefill: PrefillShape { rows: 2048, waves: 3 }, decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0, pool_tokens: None, target_pool_tokens: None, sequences: 16,
            host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None,
            replies: cuteafd_core::spark_reply::SparkReplyFormats::default(), decode_graphs: true, decode_graph_buckets: Default::default(),
            expert_usage: false, resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1, media_cache_bytes: None,
        }).expect_err("empty manifest must refuse early");
        assert!(refused.what.contains("this build has no Hy4 programs"), "{fmt}: {}", refused.what);
    }
    // Float formats skip require_installed and proceed to normal validation.
    for fmt in float_formats {
        let refused = admission::gather(&FactsRequest {
            checkpoint, catalog, cfg: &model.cfg, model_core: &model.core,
            kv_format: fmt, dfly2: true, tp2_dflash: true, manifest_path: Some(&empty_manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; 2] },
            attention: AttentionPlacement::Context,
            spark_ranks: 4, spark_bytes: vec![],
            prefill: PrefillShape { rows: 2048, waves: 3 }, decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0, pool_tokens: None, target_pool_tokens: None, sequences: 16,
            host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None,
            replies: cuteafd_core::spark_reply::SparkReplyFormats::default(), decode_graphs: true, decode_graph_buckets: Default::default(),
            expert_usage: false, resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1, media_cache_bytes: None,
        }).expect_err("mismatched spark_bytes should be reached for float formats");
        assert!(refused.what.contains("Spark memory vector length"), "{fmt}: {}", refused.what);
    }
    Ok(())
}

fn check_hy4_target_and_dfly2_draft_resolve_matching_integer_kv_format(
    manifest: &std::path::Path,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
) -> anyhow::Result<()> {
    use crate::{families::hy4::admission, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest};
    use crate::placement::families::hy4 as hy4_place;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    use cuteafd_core::PhysicalKvLayout;

    // All record widths and both draft layouts remain represented without
    // multiplying the same allocation formula across the two axes.
    for (case, &fmt) in MlaKvLayout::ALL.iter().enumerate() {
        let (gpus, attention, tp2_dflash) = if case % 2 == 0 {
            (1, AttentionPlacement::Heads, false)
        } else { (2, AttentionPlacement::Context, true) };
        let inputs = admission::gather(&FactsRequest {
            checkpoint, catalog, cfg: &model.cfg, model_core: &model.core,
            kv_format: fmt, dfly2: true, tp2_dflash, manifest_path: Some(manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; gpus] },
            attention, spark_ranks: 4, spark_bytes: vec![120 << 30; 4],
            prefill: PrefillShape { rows: 2048, waves: 3 }, decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0, pool_tokens: None, target_pool_tokens: None, sequences: 16,
            host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None,
            replies: cuteafd_core::spark_reply::SparkReplyFormats::default(), decode_graphs: true, decode_graph_buckets: Default::default(),
            expert_usage: false, resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1, media_cache_bytes: None,
        })?;
        let draft = inputs.draft.as_ref().expect("DFly2 admission present");
        assert_eq!(inputs.kv_format, fmt);
        assert_eq!(draft.kv_format, fmt, "DFly2 draft KV format must match target ({gpus} GPU)");
        assert_eq!(draft.tp, gpus);
        // Verify DFly2 workspace KV staging actually scales with fmt.record_bytes().
        let rank0 = draft.rank(0).unwrap();
        let kv_view = rank0.workspace.views().get("kv").expect("kv view");
        let expected_kv_rows = 16 * (2048 + 7);
        assert_eq!(
            kv_view.bytes(),
            expected_kv_rows * fmt.record_bytes(),
            "DFly2 kv bytes must equal slots*(topk+block)*record_bytes for {fmt} ({gpus} GPU)"
        );
    }
    Ok(())
}

fn check_hy4_integer_plans_admit_unequal_2x_rtx_gpus(manifest: &std::path::Path, input: &PlanInput) -> anyhow::Result<()> {
    // Mirrors real host unequal RTX PRO 6000 totals (#68 / GLM Flash 2ebf06265e) plus a larger 8 GiB skew.
    for (i, fmt) in [MlaKvLayout::Fp8, MlaKvLayout::I8, MlaKvLayout::I4RopeI8, MlaKvLayout::Bf16].into_iter().enumerate() {
        let totals = if i % 2 == 0 { [96u64 << 30, 88u64 << 30] } else { [88u64 << 30, 96u64 << 30] };
        let dfly2 = i % 2 == 0;
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 2;
        let mut layout = host.layout();
        layout.rtx_bytes = totals.to_vec();
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.mla_kv = fmt;
        layout.tp2_dflash = dfly2;
        let opts = PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(6),
            draft_ownership: Some(if dfly2 { DraftOwnership::BundledDfly2 } else { DraftOwnership::None }),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        };
        let report = input.plan(&opts)?;
        assert!(
            report.placement_supported && report.fits,
            "unequal 2x RTX {totals:?} {fmt} dfly2={dfly2} refused: {:?}",
            report.hints
        );
        let memory = report.memory_layout.as_ref().expect("memory layout");
        assert!(memory.pool_tokens > 0, "{totals:?} {fmt} dfly2={dfly2}");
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
    Ok(())
}

fn check_hy4_pre_weight_sample_admits_forecast_plan(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
    manifest: &std::path::Path,
) -> anyhow::Result<()> {
    use crate::{families::hy4::admission, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest};
    use crate::placement::families::hy4 as hy4_place;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_loader_placement::{placement::sampled_baseline::testing::assert_charged_once, placement::sampled_baseline::testing::sampled};

    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    for (gpus, attention) in [(1usize, AttentionPlacement::Heads), (2, AttentionPlacement::Context)] {
        let planned = admission::gather(&FactsRequest {
            checkpoint, catalog, cfg: &model.cfg, model_core: &model.core,
            kv_format: MlaKvLayout::Fp8, dfly2: false, tp2_dflash: false, manifest_path: Some(manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; gpus] },
            attention, spark_ranks: 4, spark_bytes: vec![120 << 30; 4], prefill,
            decode_rows: hy4_place::DECODE_ROWS, context_tokens: 0, pool_tokens: None, target_pool_tokens: None,
            sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None, replies,
            decode_graphs: true, decode_graph_buckets: Default::default(), expert_usage: false, resident_weight_limit: None,
            vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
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
            let gpu = cuteafd_loader_placement::placement::planner::Location::coordinator(gpu);
            assert!(cuteafd_loader_placement::placement::planner::assert_pooled_small_rounding(&forecast.solved, gpu) > 0);
        }
        cuteafd_loader_placement::placement::sampled_baseline::testing::assert_ledger_gains_owner(&forecast.placement.items, &measured.placement.items, &samples);
    }
    Ok(())
}

/// BMS pages (#421): refused until the BMS programs ship, then charged once per GPU: the
/// open-page staging (`kv bms open pages`), the writer and seal operands with their pinned
/// uploads, and the open-page marks. Every other record admits exactly as before.
fn check_hy4_bms_pages_need_programs_and_charge_staging(
    root: &std::path::Path,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    model: &Model,
) -> anyhow::Result<()> {
    use crate::{families::hy4::admission, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest};
    use crate::families::hy4::records::record_programs;
    use crate::{families::hy4_records::exported_manifest, families::hy4_records::RecordScope};
    use crate::placement::families::hy4 as hy4_place;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_core::{PhysicalKvLayout, KV_BMS_STAGING_OWNER, KV_BMS_MLA_CHANNELS};

    let manifest = root.join("share/PROGRAMS-bms.json");
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let gather = |kv_format, gpus: usize, host_cache_bytes| admission::gather(&FactsRequest {
        checkpoint, catalog, cfg: &model.cfg, model_core: &model.core,
        kv_format, dfly2: false, tp2_dflash: false, manifest_path: Some(&manifest),
        coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; gpus] },
        attention: if gpus == 1 { AttentionPlacement::Heads } else { AttentionPlacement::Context },
        spark_ranks: 4, spark_bytes: vec![120 << 30; 4], prefill,
        decode_rows: hy4_place::DECODE_ROWS, context_tokens: 0, pool_tokens: None, target_pool_tokens: None,
        sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes, prefix_entries: 64,
        prefix_mark_budget: 2 << 30, prefix_slots: None, replies, decode_graphs: true, decode_graph_buckets: Default::default(), expert_usage: false,
        resident_weight_limit: None, vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
    });
    let scope = RecordScope { gpus: 1, context_split: false, draft_tp: None };
    for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        let tag = layout.program_tag();
        // Today's builds export no BMS kernels: refused, naming the missing seal.
        std::fs::write(&manifest, exported_manifest(&record_programs(MlaKvLayout::I4, scope)).to_string())?;
        let refused = gather(layout, 1, None).unwrap_err().what;
        assert!(refused.contains("needs BMS kernels") && refused.contains(&format!("hy4_mla_bms_seal_{tag}")), "{refused}");
        // Two GPUs (#483) are ContextSplit: refused the same way without their TP2 kernels.
        let refused = gather(layout, 2, None).unwrap_err().what;
        assert!(refused.contains("needs BMS kernels") && refused.contains(&format!("hy42_mla_bms_seal_{tag}")), "{refused}");
        let scope2 = RecordScope { gpus: 2, context_split: true, draft_tp: None };
        std::fs::write(&manifest, exported_manifest(&record_programs(layout, scope2)).to_string())?;
        let inputs = gather(layout, 2, None)?;
        let request = hy4_place::request(inputs.context, None, cuteafd_loader_placement::placement::Onboard::Auto, prefill,
            Operation::Serving, inputs.resident_weight_limit, replies);
        let admitted = inputs.admit(request)?;
        let items = admitted.placement.items.iter().flatten().collect::<Vec<_>>();
        let charged = |group: &str| items.iter().filter(|item| item.group == group).map(|item| item.bytes).collect::<Vec<_>>();
        // Each GPU holds every layer's parity pages: its own staging, writer operands and two seal
        // lists (its pool's and its gathered-prefill staging's), each with its pinned upload.
        assert_eq!(charged(KV_BMS_STAGING_OWNER), [16 * 78 * 64 * KV_BMS_MLA_CHANNELS as u64 * 2; 2]);
        assert_eq!(charged(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), [2 * (16 + 32) * 16; 2]);
        assert_eq!(charged("BMS writer latent, RoPE and staging slots").len(), 2);
        let pinned = admitted.solved.items(cuteafd_loader_placement::placement::planner::Location::PINNED)?;
        assert_eq!(pinned.iter().filter(|item| item.group == "BMS seal list upload").map(|item| item.bytes).sum::<u64>(),
            4 * (16 + 32) * 16);

        std::fs::write(&manifest, exported_manifest(&record_programs(layout, scope)).to_string())?;
        for host_cache_bytes in [None, Some(0)] {
            let inputs = gather(layout, 1, host_cache_bytes)?;
            // A positional mark is the open page of 78 layers; host retention stages a fixed few.
            let mark = 78 * 64 * KV_BMS_MLA_CHANNELS * 2;
            let slots = cuteafd_core::prefix::mark_slots_with_host(16, 64, mark as u64, 2 << 30, host_cache_bytes != Some(0)) as usize;
            assert!(slots > 0);
            assert_eq!(inputs.prefix_mark_slots, slots);
            let request = hy4_place::request(inputs.context, None, cuteafd_loader_placement::placement::Onboard::Auto, prefill,
                Operation::Serving, inputs.resident_weight_limit, replies);
            let admitted = inputs.admit(request)?;
            let items = admitted.placement.items.iter().flatten().collect::<Vec<_>>();
            let charged = |group: &str| items.iter().filter(|item| item.group == group).map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(charged(KV_BMS_STAGING_OWNER), [16 * mark as u64]);
            let owners = crate::families::hy4_bms::BmsOwners::new("hy4", 0, 78, 16, 64, 2048, 3)?;
            assert_eq!(charged("BMS writer latent, RoPE and staging slots"), [owners.operands.bytes() as u64]);
            // 16 request slots stage one open page each; the seal list covers them and the
            // 2048 / 64 pages a launch seals from its own rows, 16 B an entry.
            assert_eq!(owners.staging.slots, 16);
            assert_eq!(charged(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), [(16 + 32) * 16]);
            // Pinned host memory: the host ledger's.
            let pinned = admitted.solved.items(cuteafd_loader_placement::placement::planner::Location::PINNED)?;
            assert_eq!(pinned.iter().filter(|item| item.group == "BMS seal list upload")
                .map(|item| item.bytes).collect::<Vec<_>>(), [(16 + 32) * 16]);
            assert_eq!(pinned.iter().filter(|item| item.group == "BMS staging-slot uploads")
                .map(|item| item.bytes).collect::<Vec<_>>(), [owners.uploads.bytes() as u64]);
            assert_eq!(charged("exact retained BMS open-page prefix marks"), [(slots * mark) as u64]);
        }
    }
    // Inert: the K1 records charge none of it, and their pages keep 64 records.
    std::fs::write(&manifest, exported_manifest(&record_programs(MlaKvLayout::I4, scope)).to_string())?;
    let inputs = gather(MlaKvLayout::I4, 1, None)?;
    assert_eq!(inputs.prefix_mark_slots, 0);
    let request = hy4_place::request(inputs.context, None, cuteafd_loader_placement::placement::Onboard::Auto, prefill,
        Operation::Serving, inputs.resident_weight_limit, replies);
    let admitted = inputs.admit(request)?;
    assert!(admitted.placement.items.iter().flatten().all(|item| !item.group.contains("BMS") && item.group != KV_BMS_STAGING_OWNER));
    for &layout in MlaKvLayout::ALL {
        let cache = crate::families::hy4::execution::CacheLayout::new(layout, 78, 21)?;
        assert_eq!(cache.kv_page_bytes, 64 * layout.record_bytes(), "{layout:?}");
    }
    // BMS pages add four 272 B block headers per 64 records.
    assert_eq!(crate::families::hy4::execution::CacheLayout::new(MlaKvLayout::I4m, 78, 21)?.kv_page_bytes, 64 * 416 + 4 * 272);
    assert_eq!(crate::families::hy4::execution::CacheLayout::new(MlaKvLayout::I4mRopeI8, 78, 21)?.kv_page_bytes, 64 * 352 + 4 * 272);
    Ok(())
}

fn check_hy4_planner_wide_decode_128_refuses_narrow_manifest(
    root: &std::path::Path,
    narrow_manifest: &std::path::Path,
    input: &PlanInput,
) -> anyhow::Result<()> {
    use crate::{families::hy4_records::wide_hy4_manifest, families::hy4_records::RecordScope};

    for (gpus, kv) in [
        (1usize, MlaKvLayout::Bf16),
        (1, MlaKvLayout::I8),
        (2, MlaKvLayout::Fp8),
        (2, MlaKvLayout::I8),
    ] {
        let context_split = gpus == 2;
        let draft_tp = Some(gpus);
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = gpus;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(narrow_manifest.to_path_buf());
        layout.mla_kv = kv;
        layout.tp2_dflash = gpus == 2;

        // Narrow (m64-only) manifest accepted for decode_rows=64, refused for decode_rows=128 (incl. BF16 & FP8).
        let r64 = input.plan(&PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            draft_ownership: Some(DraftOwnership::BundledDfly2),
            decode_rows: Some(64),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout.clone()),
            ..Default::default()
        })?;
        assert!(r64.placement_supported && r64.fits, "gpus={gpus} kv={kv} m64: {:?}", r64.hints);

        let r128_narrow = input.plan(&PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            draft_ownership: Some(DraftOwnership::BundledDfly2),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout.clone()),
            ..Default::default()
        })?;
        let hints = format!("{:?}", r128_narrow.hints);
        assert!(
            !r128_narrow.placement_supported && hints.contains("manifest check refused"),
            "gpus={gpus} kv={kv} must refuse narrow manifest at decode_rows=128: {hints}"
        );

        // Complete wide (m128) manifest admitted for decode_rows=128.
        let wide_path = root.join(format!("share/wide-hy4-g{gpus}-{}.json", kv.program_tag()));
        let wide_json = wide_hy4_manifest(kv, RecordScope { gpus, context_split, draft_tp }, &[]);
        std::fs::write(&wide_path, wide_json.to_string())?;
        let mut wide_layout = layout.clone();
        wide_layout.workspace_manifest = Some(wide_path);
        let r128_wide = input.plan(&PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
            draft_ownership: Some(DraftOwnership::BundledDfly2),
            decode_rows: Some(128),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(wide_layout),
            ..Default::default()
        })?;
        assert!(r128_wide.placement_supported && r128_wide.fits, "gpus={gpus} kv={kv} wide m128: {:?}", r128_wide.hints);
    }

    // Offline no-manifest estimation still works for BF16/FP8 when no installed manifest is supplied.
    if !std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json").is_file() {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 1;
        let mut offline_layout = host.layout();
        offline_layout.workspace_manifest = None;
        offline_layout.mla_kv = MlaKvLayout::Fp8;
        let offline = input.plan(&PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(4),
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
fn hy4_kv_tier_off_spark_and_spark_ddr5_admission_and_zero_other_bytes() -> anyhow::Result<()> {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_core::remote_arena::{
        DMABUF_AFFINE_OVERALLOC_BYTES, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
    };

    let (dir, manifest) = synthetic_hy4_snapshot_with_dfly2();
    let selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        dir.path(),
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
    )?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;

    let make_opts = |sparks: usize, kv_tier: KvTierPlanMode, host_cache_bytes: Option<u64>| {
        let mut host = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor();
        host.gpu_count = 2;
        let mut layout = host.layout();
        layout.workspace_manifest = Some(manifest.clone());
        layout.mla_kv = MlaKvLayout::Fp8;
        layout.kv_tier = kv_tier;
        layout.host_cache_bytes = host_cache_bytes;
        layout.target_pool_tokens = Some(16_384);
        PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(sparks),
            draft_ownership: Some(DraftOwnership::None),
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(layout),
            ..Default::default()
        }
    };

    // 1. Default `KV_TIER=off`: zero Spark remote-arena KV items, positive default host cache.
    let off = input.plan(&make_opts(4, KvTierPlanMode::Off, None))?;
    assert!(off.placement_supported && off.fits, "off: {:?}", off.hints);
    let off_ml = off.memory_layout.as_ref().expect("off memory_layout");
    for d in off_ml.devices.iter().filter(|d| d.kind == DeviceKind::Spark) {
        assert!(
            d.items.iter().all(|i| i.group != OWNER_REMOTE_ARENA_KV && i.group != OWNER_REMOTE_ARENA_REGISTRATION),
            "KV_TIER=off must not attach Spark KV vault items"
        );
    }

    // 2. `KV_TIER=spark` (2xRTX + 4xSpark): zeroes coordinator host_budget_bytes, attaches
    //    exact `remote-arena/kv` + `remote-arena/registration` on every Spark rank (`other_bytes == 0`),
    //    and adds exact DMABUF_AFFINE_OVERALLOC_BYTES (8192 B) per KV pool on coordinator GPUs.
    let spark = input.plan(&make_opts(4, KvTierPlanMode::Spark, None))?;
    assert!(spark.placement_supported && spark.fits, "spark: {:?}", spark.hints);
    assert_eq!(spark.host_budget_bytes, 0, "pure KV_TIER=spark must reserve 0 coordinator DDR5 host cache");
    let spark_ml = spark.memory_layout.as_ref().expect("spark memory_layout");
    let spark_devs: Vec<_> = spark_ml.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
    assert_eq!(spark_devs.len(), 4);
    for d in &spark_devs {
        let kv_item = d.items.iter().find(|i| i.group == OWNER_REMOTE_ARENA_KV).expect("remote-arena/kv item");
        let reg_item = d.items.iter().find(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION).expect("remote-arena/registration item");
        assert_eq!(kv_item.category, Category::Prefix);
        assert_eq!(reg_item.category, Category::Transport);
        assert!(kv_item.bytes > 0 && reg_item.bytes > 0);
        let total_spark: u64 = d.items.iter().map(|i| i.bytes).sum();
        assert!(total_spark <= d.capacity_bytes, "spark{} overflow: {total_spark} > {}", d.index, d.capacity_bytes);
        assert!(d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")), "zero 'other' owners");
    }
    assert!(DMABUF_AFFINE_OVERALLOC_BYTES == 8192);

    // 3. `KV_TIER=spark-ddr5` (2xRTX + 4xSpark): retains BOTH Spark remote-arena/kv AND positive DDR5 host cache!
    let hybrid = input.plan(&make_opts(4, KvTierPlanMode::SparkDdr5, None))?;
    assert!(hybrid.placement_supported && hybrid.fits, "spark-ddr5: {:?}", hybrid.hints);
    assert!(hybrid.host_budget_bytes > 0, "KV_TIER=spark-ddr5 must preserve coordinator DDR5 host cache");
    let hybrid_ml = hybrid.memory_layout.as_ref().expect("spark-ddr5 memory_layout");
    for d in hybrid_ml.devices.iter().filter(|d| d.kind == DeviceKind::Spark) {
        assert!(d.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV));
        assert!(d.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION));
    }

    // 4. Fail-closed refusals: `spark` / `spark-ddr5` with 0 Sparks, or `spark-ddr5` with HOST_CACHE_BYTES=0.
    for mode in [KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
        let zero_sparks = input.plan(&make_opts(0, mode, None))?;
        assert!(!zero_sparks.placement_supported || !zero_sparks.fits, "{mode:?} with 0 Sparks must fail closed");
    }
    let zero_ddr5 = input.plan(&make_opts(4, KvTierPlanMode::SparkDdr5, Some(0)))?;
    assert!(!zero_ddr5.placement_supported || !zero_ddr5.fits, "spark-ddr5 with HOST_CACHE_BYTES=0 must fail closed");
    Ok(())
}

/// Review #5418 Finding 3 regression: for 2-GPU `AttentionPlacement::Layers`, `spark_kv_components`
/// must derive per-GPU bank counts from actual `LayerMode::Whole` ownership (39+39 KV layers and
/// 11+10 full-indexer layers for 78-layer Hy4), NOT advertise two full 78+21 replicas, and the
/// resulting Spark admission plan must keep `other_bytes == 0`.
#[test]
fn hy4_spark_kv_components_2gpu_layers_matches_per_gpu_split_and_zero_other_bytes(
) -> anyhow::Result<()> {
    use crate::families::hy4::admission::{self, Coordinator, FactsRequest};
    use crate::placement::families::hy4 as hy4_place;
    use cuteafd_core::memory_layout::{Category, DeviceKind, DeviceLayout};
    use cuteafd_core::remote_arena::{
        OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
    };
    use cuteafd_loader_placement::placement::planner::{
        Device, Domain, Location, Operation, PrefillShape,
    };
    use cuteafd_loader_placement::placement::{LayerMode, Onboard};

    let (dir, manifest) = synthetic_hy4_snapshot_with_dfly2();
    let selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        dir.path(),
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
    )?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let model = Model::open(checkpoint)?;
    let cfg = &model.cfg;

    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let gather = |gpus: usize, attention: AttentionPlacement| {
        admission::gather(&FactsRequest {
            checkpoint,
            catalog,
            cfg,
            model_core: &model.core,
            kv_format: MlaKvLayout::Fp8,
            dfly2: false,
            tp2_dflash: false,
            manifest_path: Some(&manifest),
            coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30; gpus] },
            attention,
            spark_ranks: 4,
            spark_bytes: vec![120 << 30; 4],
            prefill,
            decode_rows: hy4_place::DECODE_ROWS,
            context_tokens: 0,
            pool_tokens: None,
            target_pool_tokens: Some(16_384),
            sequences: 16,
            host: (512 << 30, 400 << 30),
            host_cache_bytes: Some(0),
            prefix_entries: 64,
            prefix_mark_budget: 0,
            prefix_slots: None,
            replies,
            decode_graphs: true,
            decode_graph_buckets: Default::default(),
            expert_usage: false,
            resident_weight_limit: None,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
        })
    };

    let cache = CacheLayout::new(MlaKvLayout::Fp8, cfg.layers, cfg.index_cache.full_count())?;
    let expected_kv_bytes = cache.kv_page_bytes as u64;
    let expected_idx_bytes = cache.index_page_bytes as u64;

    // 1. 1-GPU Uniform: single (78 KV, 21 idx) pair.
    let single = gather(1, AttentionPlacement::Heads)?;
    let single_comps = single.spark_kv_components()?;
    assert_eq!(
        single_comps.iter().map(|(b, p)| (*b, p.page_bytes)).collect::<Vec<_>>(),
        vec![(78, expected_kv_bytes), (21, expected_idx_bytes)]
    );

    // 2. 2-GPU ContextSplit (Parity): each physical page lives on 1 GPU -> single (78 KV, 21 idx).
    let ctx = gather(2, AttentionPlacement::Context)?;
    let ctx_comps = ctx.spark_kv_components()?;
    assert_eq!(
        ctx_comps.iter().map(|(b, p)| (*b, p.page_bytes)).collect::<Vec<_>>(),
        vec![(78, expected_kv_bytes), (21, expected_idx_bytes)]
    );

    // 3. 2-GPU Heads (Uniform): both GPUs hold full replicated KV + idx -> 2 x (78, 21).
    let heads = gather(2, AttentionPlacement::Heads)?;
    let heads_comps = heads.spark_kv_components()?;
    assert_eq!(
        heads_comps.iter().map(|(b, p)| (*b, p.page_bytes)).collect::<Vec<_>>(),
        vec![
            (78, expected_kv_bytes),
            (21, expected_idx_bytes),
            (78, expected_kv_bytes),
            (21, expected_idx_bytes),
        ]
    );

    // 4. 2-GPU Layers (Uniform): each GPU owns ONLY its `LayerMode::Whole` subset
    //    (GPU 0: layers 0..39 -> 39 KV + 11 full-indexer; GPU 1: layers 39..78 -> 39 KV + 10 full-indexer).
    let mut layers_inputs = heads.clone();
    layers_inputs.placement = AttentionPlacement::Layers;
    layers_inputs.modes = hy4_place::layer_modes(cfg, 2, AttentionPlacement::Layers);
    layers_inputs.dmabuf_kv = true;

    let expected_gpu0_kv = layers_inputs
        .modes
        .iter()
        .filter(|m| matches!(m, LayerMode::Whole { gpu: 0, .. }))
        .count() as u32;
    let expected_gpu1_kv = layers_inputs
        .modes
        .iter()
        .filter(|m| matches!(m, LayerMode::Whole { gpu: 1, .. }))
        .count() as u32;
    let expected_gpu0_idx = layers_inputs
        .modes
        .iter()
        .enumerate()
        .filter(|&(l, m)| matches!(m, LayerMode::Whole { gpu: 0, .. }) && cfg.is_full_indexer(l))
        .count() as u32;
    let expected_gpu1_idx = layers_inputs
        .modes
        .iter()
        .enumerate()
        .filter(|&(l, m)| matches!(m, LayerMode::Whole { gpu: 1, .. }) && cfg.is_full_indexer(l))
        .count() as u32;
    assert_eq!((expected_gpu0_kv, expected_gpu1_kv), (39, 39));
    assert_eq!((expected_gpu0_idx, expected_gpu1_idx), (11, 10));

    let layers_comps = layers_inputs.spark_kv_components()?;
    assert_eq!(
        layers_comps.iter().map(|(b, p)| (*b, p.page_bytes)).collect::<Vec<_>>(),
        vec![
            (expected_gpu0_kv, expected_kv_bytes),
            (expected_gpu0_idx, expected_idx_bytes),
            (expected_gpu1_kv, expected_kv_bytes),
            (expected_gpu1_idx, expected_idx_bytes),
        ]
    );

    // Total per-unit payload bytes under Layers equals 1x model (half of Heads's replicated 2x).
    let unit_bytes = |comps: &[(u32, cuteafd_core::remote_arena::KvBankPage)]| -> u64 {
        comps.iter().map(|(b, p)| u64::from(*b) * p.page_bytes).sum()
    };
    assert_eq!(unit_bytes(&layers_comps), unit_bytes(&single_comps));
    assert_eq!(unit_bytes(&heads_comps), 2 * unit_bytes(&layers_comps));

    // Solve the shared contract planner for 2-GPU Layers and run Spark KV-tier admission +
    // device ledger attachment, asserting exact component bank counts and `other_bytes == 0`.
    let solve_req = hy4_place::request(
        layers_inputs.context,
        None,
        Onboard::Auto,
        prefill,
        Operation::Serving,
        layers_inputs.resident_weight_limit,
        replies,
    );
    let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(
        solve_req,
        layers_inputs.budgets.clone(),
        &layers_inputs,
        &layers_inputs.pool,
        "Hy4",
    )?;
    let spark_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
        &solved,
        4,
        PAGE_ROWS as u16,
        &layers_comps,
        Some(16_384),
    )?;
    assert_eq!(
        spark_plan.component_layouts.iter().map(|l| l.group_banks()).collect::<Vec<_>>(),
        vec![expected_gpu0_kv, expected_gpu0_idx, expected_gpu1_kv, expected_gpu1_idx]
    );
    assert!(spark_plan.per_rank_arena_bytes > 0);
    assert!(spark_plan.per_rank_registration_bytes > 0);
    assert_eq!(spark_plan.spark_plan.per_rank_accounting.other_bytes(), 0);

    let mut spark_devices: Vec<DeviceLayout> = (0..4)
        .map(|rank| {
            let location = Location {
                device: Device::Spark(rank as u8),
                domain: Domain::Managed,
            };
            Ok::<_, anyhow::Error>(DeviceLayout {
                kind: DeviceKind::Spark,
                index: rank as u32,
                capacity_bytes: 120 << 30,
                worker_budget_bytes: 120 << 30,
                kv_tokens: 0,
                items: solved.items(location)?,
            })
        })
        .collect::<Result<_, _>>()?;
    cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut spark_devices, &spark_plan);
    for d in &spark_devices {
        let kv_item = d
            .items
            .iter()
            .find(|i| i.group == OWNER_REMOTE_ARENA_KV)
            .expect("remote-arena/kv item");
        let reg_item = d
            .items
            .iter()
            .find(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION)
            .expect("remote-arena/registration item");
        assert_eq!(kv_item.category, Category::Prefix);
        assert_eq!(reg_item.category, Category::Transport);
        assert_eq!(kv_item.bytes, spark_plan.per_rank_arena_bytes);
        assert_eq!(reg_item.bytes, spark_plan.per_rank_registration_bytes);
        assert!(d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
    }
    Ok(())
}
