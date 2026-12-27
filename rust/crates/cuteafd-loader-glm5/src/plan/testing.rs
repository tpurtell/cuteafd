//! Family-specific test fixtures for `cuteafd-loader-glm5`.
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
pub use cuteafd_loader_plan::plan::testing::*;

/// PROGRAMS.json entries (256-byte scratch each) for a GLM 5.3 native plan: the context split's
/// programs and the decode/prefill producers, attention, o_proj and dense/MoE FFNs of both shares.
pub fn glm5_native_programs() -> Value {
    use crate::placement::families::glm5 as glm;
    let mut names = glm::CONTEXT_PROGRAMS.iter().map(|name| format!("glm_{name}"))
        .chain(["glm_paged_staging_gather_kv".to_string()]).collect::<Vec<_>>();
    for (cap, mode) in [("m64", "decode"), ("m4096", "prefill")] {
        names.extend([format!("glm_index_producer_{cap}"), format!("glm_index_topk_{mode}_{cap}")]);
        for (prefix, moe, dense) in [("glm", 2048, 12288), ("glm2", 1024, 6144)] {
            names.extend([format!("{prefix}_producer_{cap}"), format!("{prefix}_sparse_mla_{mode}_{cap}"),
                format!("{prefix}_o_{cap}"), format!("{prefix}_ffn_i{moe}_{cap}"),
                format!("{prefix}_ffn_i{dense}_{cap}")]);
        }
    }
    names.extend(["glm_sparse_mla_partial_h0_s2_m64".into(), "glm_sparse_mla_partial_h32_s2_m64".into()]);
    json!({"programs": names.into_iter().map(|name|
        json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}})).collect::<Vec<_>>()})
}


/// A native K6 package manifest for `core`: one row policy and its three
/// dense_trellis_k6 programs per weight geometry, plus the stage programs each
/// variant's admission checks (GLM's `glm{,2}_stage_*`; Mistral Large 4's
/// `ml4_*`, its `ml42_*` head-split share and its context-split extras).
pub fn glm_k6_programs(cfg: &crate::families::glm5::GlmDsaConfig, core: &crate::families::glm5::core::CoreInventory)
    -> anyhow::Result<Value> {
    use anyhow::Context as _;
    use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
    use cuteafd_loader_placement::{formats::trellis_core::CoreWeightLayout};
    let mut weights = Vec::new();
    for ranks in [1, 2] { for owner in if ranks == 1 { vec![None] } else { vec![None, Some(0), Some(1)] } {
        for layer in 0..cfg.layers { weights.extend(core.layer_weights(cfg, layer, ranks, owner)?.into_iter()
            .flat_map(std::collections::BTreeMap::into_values)); }
    } }
    if let Some(head) = core.get_weight(cfg.head()) {
        weights.push(CoreWeightLayout::new(head, TrellisSide::Output, 0, 1)?);
    }
    let mut policies = std::collections::BTreeMap::new();
    let mut programs = std::collections::BTreeMap::new();
    for w in weights {
        let [n, k] = w.shape;
        let side = if w.side == TrellisSide::Input { 2 } else { 1 };
        let book = w.codebook.marker();
        let bits = w.bits;
        let shape = format!("k{k}_n{n}_s{side}_{book}_b{bits}");
        let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
        policies.insert(shape.clone(), json!({"shape":shape,"input_features":k,"output_features":n,
            "sharded_side":side,"codebook":book,"bits":bits,"native_input":routes[0],"native_program":routes[1],
            "output_program":routes[2]}));
        let output = if w.stem == cfg.head() { "f32" } else { "bf16" };
        let geometries = [json!({"features":k,"input_dtype":"bf16","max_rows":4096}),
            json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,
                "sharded_side":side,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
                "splits":k.div_ceil(1024),"ctas_per_sm":4}),
            json!({"features":n,"output_dtype":output,"max_rows":4096})];
        let pointers = [vec!["input", "suh", "rotated", "input_block_scales"],
            vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
            vec!["input", "svh", "output"]];
        for i in 0..3 {
            let name = format!("dense_trellis_k6_{}", routes[i]);
            programs.insert(name.clone(), json!({"name":name,"capacity_rows":4096,"geometry":geometries[i],
                "pointers":pointers[i].iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
                "scalars":vec![json!({"type":"int32"}); if i == 1 { 3 } else { 2 }],
                "scratch_bytes_at_capacity":if i == 1 { json!({"partial":4096*k.div_ceil(1024)*n*4}) } else { json!({}) }}));
        }
    }
    for ranks in [1, 2] { for owner in if ranks == 1 { vec![None] } else { vec![None, Some(0), Some(1)] } {
        for layer in 0..cfg.layers {
            for layouts in core.layer_native(cfg, layer, ranks, owner)? {
                for layout in layouts.into_values() {
                    use cuteafd_ffi::draft_projection::ProjectionOutput;
                    let [n, k] = layout.shape;
                    let output = crate::families::glm5::core::native_output(&layout);
                    for stage in if layout.fp8 { &[64, 4096][..] } else { &[4096][..] } {
                        let entry = if layout.fp8 {
                            let suffix = if output == ProjectionOutput::F32 { "_f32" } else { "" };
                            json!({"name":format!("native_attention_n{n}_k{k}_m{stage}{suffix}"),"capacity_rows":stage,
                                "pointers":[{"name":"x"},{"name":"weight"},{"name":"scales"},{"name":"out"},{"name":"scratch"}],
                                "scalars":[{"type":"int32"}],"scratch_bytes_at_capacity":{"scratch":256},
                                "geometry":{"input_features":k,"output_features":n,"output_dtype":output.torch_dtype(),
                                    "max_rows":stage,"decode_rows":64,"scale_block":128,"storage":"row_major_e4m3",
                                    "reduction":"canonical_fp8_gemv64_w8a16"}})
                        } else {
                            json!({"name":output.program_name(k,n),"capacity_rows":stage,
                                "pointers":[{"name":"x"},{"name":"w"},{"name":"out"}],"scalars":[{"type":"int32"}],
                                "scratch_bytes_at_capacity":{},"geometry":{"width":k,"outputs":n,
                                    "output_dtype":output.torch_dtype(),"reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]}})
                        };
                        programs.insert(entry["name"].as_str().unwrap().to_owned(), entry);
                    }
                }
            }
        }
    } }
    for (prefix, ranks) in [("glm", 1), ("glm2", 2)] {
        for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
            let name = format!("{prefix}_stage_swiglu_i{inter}");
            programs.insert(name.clone(), json!({"name":name}));
        }
        for cap in ["m64", "m4096"] { for stage in ["rank_pack", "absorb_bf16", "query_rope", "values_bf16",
            "absorb_bf16_context", "query_rope_context"] {
            let name = format!("{prefix}_stage_{stage}_{cap}");
            programs.insert(name.clone(), json!({"name":name}));
        } }
    }
    if cfg.variant.ml4().is_some() {
        // export_b12x_dsv4_aot --geometry ml4: whole-attention stages and their
        // 32-head share under a head split (`ml42_*`).
        let split = cfg.split_program_family().context("Mistral Large 4 head split family")?;
        let mut names = vec!["ml4_index_kw".to_string(), "ml4_norm".into(), "ml4_router_scores".into(),
            "ml4_expert_input_quant".into(), "ml4_index_topk_decode_m64".into(), "ml4_index_topk_prefill_m4096".into(),
            "ml4_sparse_mla_decode_m64".into(), "ml4_sparse_mla_nope_decode_m64".into(),
            "ml4_sparse_mla_prefill_m4096".into(), "ml4_sparse_mla_nope_prefill_m4096".into()];
        for ranks in [1, 2] {
            for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
                names.push(format!("ml4_swiglu_i{inter}"));
            }
        }
        for cap in ["m64", "m4096"] {
            names.extend([format!("ml4_values_{cap}"), format!("ml4_index_query_scale_{cap}"),
                format!("ml4_index_layer_norm_{cap}"), format!("ml4_index_q_{cap}"), format!("{split}_values_{cap}")]);
            for tag in ["", "_nope"] {
                for stage in ["query_scale", "rank_pack", "absorb", "index_post"] {
                    names.push(format!("ml4_{stage}{tag}_{cap}"));
                }
                names.extend([format!("{split}_query_scale{tag}_{cap}"), format!("{split}_absorb{tag}_{cap}")]);
            }
        }
        for name in names { programs.insert(name.clone(), json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}})); }
    }
    Ok(json!({"families":{"dense_trellis_k6":{"abi_version":1,
        "row_policies":policies.into_values().collect::<Vec<_>>()}},"programs":programs.into_values().collect::<Vec<_>>()}))
}


